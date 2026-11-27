#define _DEFAULT_SOURCE
#include "cheetah.h"
#include "compat.h"
#include <math.h>

void cheetah_rmsnorm_ex(float *out, const float *x, const float *weight, size_t n, float eps, bool zero_centered) {
    float ss = cheetah_dot_f32(x, x, n);
    float inv_rms = 1.0f / sqrtf(ss / (float)n + eps);
    for (size_t i = 0; i < n; i++) {
        float w = weight ? (zero_centered ? (1.0f + weight[i]) : weight[i]) : 1.0f;
        out[i] = x[i] * inv_rms * w;
    }
}

void cheetah_rmsnorm(float *out, const float *x, const float *weight, size_t n, float eps) {
    cheetah_rmsnorm_ex(out, x, weight, n, eps, false);
}

/* Qwen 3.5 - 3.8 Per-Head Query/Key RMSNorm (prevents massive activations & attention sink drift) */
void cheetah_apply_qk_norm(float *vec, int n_heads, int head_dim, const float *weight, float eps, bool zero_centered) {
    for (int h = 0; h < n_heads; h++) {
        float *vh = vec + h * head_dim;
        cheetah_rmsnorm_ex(vh, vh, weight, (size_t)head_dim, eps, zero_centered);
    }
}

/* Qwen 2.5 / 3.5 / 3.8 NeoX-style half-rotated RoPE */
void cheetah_apply_rope(float *q, float *k, int n_heads, int n_kv_heads, int head_dim, int pos, float theta) {
    int half = head_dim / 2;
    for (int d = 0; d < half; d++) {
        float freq = 1.0f / powf(theta, (float)(2 * d) / (float)head_dim);
        float angle = (float)pos * freq;
        float c = cosf(angle);
        float s = sinf(angle);

        for (int h = 0; h < n_heads; h++) {
            float *qh = q + h * head_dim;
            float q0 = qh[d];
            float q1 = qh[d + half];
            qh[d]        = q0 * c - q1 * s;
            qh[d + half] = q1 * c + q0 * s;
        }
        if (k) {
            for (int h = 0; h < n_kv_heads; h++) {
                float *kh = k + h * head_dim;
                float k0 = kh[d];
                float k1 = kh[d + half];
                kh[d]        = k0 * c - k1 * s;
                kh[d + half] = k1 * c + k0 * s;
            }
        }
    }
}

/*
 * Qwen 3.5 GatedDeltaNet Short Causal Conv1d (d_conv = 4) + SiLU activation:
 *   Applies depthwise 4-tap causal convolution over [t-3, t-2, t-1, t] for (q, k, v),
 *   updates the 3-step history buffer in-place, and applies SiLU(y) = y / (1 + exp(-y)).
 */
void cheetah_short_conv1d_silu_step(float *conv_hist3, const float *conv_w4,
                                    float *q, float *k, float *v, size_t q_dim, size_t kv_dim) {
    size_t total_ch = q_dim + 2u * kv_dim;
    float *h0 = conv_hist3;                 /* t - 3 */
    float *h1 = conv_hist3 + total_ch;      /* t - 2 */
    float *h2 = conv_hist3 + 2u * total_ch; /* t - 1 */

    for (size_t c = 0; c < total_ch; c++) {
        float x_cur = (c < q_dim) ? q[c] :
                      (c < q_dim + kv_dim) ? k[c - q_dim] :
                      v[c - q_dim - kv_dim];
        const float *w = conv_w4 ? (conv_w4 + c * 4u) : NULL;
        float w0 = w ? w[0] : 0.05f;
        float w1 = w ? w[1] : 0.15f;
        float w2 = w ? w[2] : 0.30f;
        float w3 = w ? w[3] : 0.50f;

        float y = w0 * h0[c] + w1 * h1[c] + w2 * h2[c] + w3 * x_cur;
        /* Shift causal 3-tap history window */
        h0[c] = h1[c];
        h1[c] = h2[c];
        h2[c] = x_cur;

        float silu_y = y / (1.0f + expf(-y));
        if (c < q_dim) q[c] = silu_y;
        else if (c < q_dim + kv_dim) k[c - q_dim] = silu_y;
        else v[c - q_dim - kv_dim] = silu_y;
    }
}

/*
 * Qwen 3.5 GatedDeltaNet Output RMSNormGated:
 *   att_o_h = RMSNorm(att_o_h, norm_w) * SiLU(z_h)
 */
void cheetah_rmsnorm_gated(float *att_o, const float *z_gate, const float *norm_w,
                           int n_heads, int head_dim, float eps, bool zero_centered) {
    for (int h = 0; h < n_heads; h++) {
        float *oh = att_o + h * head_dim;
        const float *zh = z_gate + h * head_dim;
        const float *nw = norm_w ? (norm_w + h * head_dim) : NULL;
        cheetah_rmsnorm_ex(oh, oh, nw, (size_t)head_dim, eps, zero_centered);
        for (int d = 0; d < head_dim; d++) {
            float z = zh[d];
            float silu_z = z / (1.0f + expf(-z));
            oh[d] *= silu_z;
        }
    }
}

/*
 * Qwen 3.5 - 3.8 Gated DeltaNet O(1) Recurrent Linear Attention Step:
 *   S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} * k_hat) (x) k_hat^T
 *   o_t = S_t * q_hat
 * State S per head has fixed size [head_dim x head_dim] — ZERO KV-cache growth over 128K+ tokens!
 */
void cheetah_gated_deltanet_step(float *state, const float *q, const float *k, const float *v,
                                 const float *alpha_decay, const float *beta_lr,
                                 float *out, int n_heads, int n_kv_heads, int head_dim) {
    int kv_mul = (n_kv_heads > 0) ? (n_heads / n_kv_heads) : 1;
    if (kv_mul < 1) kv_mul = 1;
    size_t mat_sz = (size_t)head_dim * (size_t)head_dim;

    for (int h = 0; h < n_heads; h++) {
        int kvh = h / kv_mul;
        float *S = state + (size_t)h * mat_sz;
        const float *qh = q + h * head_dim;
        const float *kh = k + kvh * head_dim;
        const float *vh = v + kvh * head_dim;
        float *oh = out + h * head_dim;

        /* L2-normalize key & query for stable delta rule recurrence */
        float knorm = sqrtf(cheetah_dot_f32(kh, kh, (size_t)head_dim) + 1e-6f);
        float qnorm = sqrtf(cheetah_dot_f32(qh, qh, (size_t)head_dim) + 1e-6f);
        float inv_k = 1.0f / knorm;
        float inv_q = 1.0f / qnorm;

        float alpha = alpha_decay ? (1.0f / (1.0f + expf(-alpha_decay[h]))) : 0.92f;
        float beta  = beta_lr     ? (1.0f / (1.0f + expf(-beta_lr[h])))     : 0.45f;

        for (int r = 0; r < head_dim; r++) {
            float *S_row = S + (size_t)r * (size_t)head_dim;
            /* Recall S_{t-1} * k_hat */
            float sk = 0.0f;
            for (int c = 0; c < head_dim; c++) {
                sk += S_row[c] * (kh[c] * inv_k);
            }
            float delta = beta * (vh[r] - alpha * sk);
            float o_val = 0.0f;
            for (int c = 0; c < head_dim; c++) {
                float s_new = alpha * S_row[c] + delta * (kh[c] * inv_k);
                S_row[c] = s_new;
                o_val += s_new * (qh[c] * inv_q);
            }
            oh[r] = o_val;
        }
    }
}

static void softmax_inplace(float *x, size_t n) {
    if (n == 0) return;
    float maxv = x[0];
    for (size_t i = 1; i < n; i++) {
        if (x[i] > maxv) maxv = x[i];
    }
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        x[i] = expf(x[i] - maxv);
        sum += x[i];
    }
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (size_t i = 0; i < n; i++) x[i] *= inv;
}

static const kora4_tensor_entry_t *find_kora4_tensor(const cheetah_qwen_model_t *m, const char *name) {
    for (uint64_t i = 0; i < m->cfg.tensor_count; i++) {
        if (strcmp(m->entries[i].name, name) == 0) {
            return &m->entries[i];
        }
    }
    return NULL;
}

static int stream_linear(cheetah_qwen_model_t *m, const char *tname,
                         const float *x, float *out, size_t out_rows, size_t in_cols,
                         cheetah_pager_stats_t *st) {
    const kora4_tensor_entry_t *ent = find_kora4_tensor(m, tname);
    if (!ent) {
        memset(out, 0, out_rows * sizeof(float));
        return -1;
    }
    const void *buf = cheetah_direct_ring_read_extent(&m->ring, ent->offset_4k, (size_t)ent->byte_len, st);
    if (!buf) return -1;

    if (ent->dtype == DTYPE_Q4_0) {
        cheetah_matvec_q4_0_nt((const cheetah_block_q4_0_t *)buf, x, out, out_rows, in_cols);
    } else {
        const float *wf = (const float *)buf;
        for (size_t r = 0; r < out_rows; r++) {
            out[r] = cheetah_dot_f32(wf + r * in_cols, x, in_cols);
        }
    }
    return 0;
}

static void add_bias_if_present(cheetah_qwen_model_t *m, const char *bname,
                                float *vec, size_t dim, cheetah_pager_stats_t *st) {
    const kora4_tensor_entry_t *ent = find_kora4_tensor(m, bname);
    if (!ent || ent->dtype != DTYPE_F32) return;
    size_t want = dim * sizeof(float);
    if (ent->byte_len < want) return;
    const float *b = (const float *)cheetah_direct_ring_read_extent(&m->ring, ent->offset_4k, want, st);
    if (!b) return;
    for (size_t i = 0; i < dim; i++) {
        vec[i] += b[i];
    }
}

static bool is_full_attention_layer(const kora4_header_t *cfg, uint32_t layer_idx) {
    if (cfg->full_attn_interval <= 1) return true;
    return ((layer_idx + 1u) % cfg->full_attn_interval) == 0;
}

void cheetah_qwen_reset_state(cheetah_qwen_model_t *m) {
    if (!m) return;
    m->kv.cur_pos = 0;
    if (m->deltanet_state && m->deltanet_bytes > 0) {
        memset(m->deltanet_state, 0, m->deltanet_bytes);
    }
    if (m->deltanet_conv_state && m->deltanet_conv_bytes > 0) {
        memset(m->deltanet_conv_state, 0, m->deltanet_conv_bytes);
    }
}

int cheetah_qwen_open(cheetah_qwen_model_t *m, const char *kora4_path, size_t ring_slot_bytes, bool direct_io) {
    memset(m, 0, sizeof(*m));
    int fd = open(kora4_path, O_RDONLY | O_BINARY);
    if (fd < 0) return -1;

    if (read(fd, &m->cfg, sizeof(m->cfg)) != (ssize_t)sizeof(m->cfg) || m->cfg.magic != KORA4_MAGIC) {
        close(fd);
        return -1;
    }
    size_t n_ent = (size_t)m->cfg.tensor_count;
    m->entries = (kora4_tensor_entry_t *)calloc(n_ent > 0 ? n_ent : 1, sizeof(*m->entries));
    if (!m->entries) { close(fd); return -1; }
    if (n_ent > 0 && cheetah_pread(fd, m->entries, n_ent * sizeof(*m->entries), m->cfg.table_offset) !=
                     (ssize_t)(n_ent * sizeof(*m->entries))) {
        free(m->entries);
        close(fd);
        return -1;
    }
    close(fd);

    /* Auto-size O_DIRECT ring slot to fit largest streamed layer tensor */
    size_t max_layer_bytes = ring_slot_bytes;
    for (size_t i = 0; i < n_ent; i++) {
        if (strcmp(m->entries[i].name, "model.embed_tokens.weight") == 0 ||
            strcmp(m->entries[i].name, "lm_head.weight") == 0) {
            continue;
        }
        if ((size_t)m->entries[i].byte_len > max_layer_bytes) {
            max_layer_bytes = (size_t)m->entries[i].byte_len;
        }
    }

    if (cheetah_direct_ring_open(&m->ring, kora4_path, max_layer_bytes, direct_io) != 0) {
        free(m->entries);
        m->entries = NULL;
        return -1;
    }

    int head_dim = (int)(m->cfg.hidden_dim / m->cfg.n_heads);
    if (cheetah_q8_kv_arena_init(&m->kv, (int)m->cfg.n_layers, (int)m->cfg.n_kv_heads, head_dim, 512) != 0) {
        cheetah_qwen_close(m);
        return -1;
    }

    /* Allocate O(1) Gated DeltaNet recurrent state + 3-tap Short Causal Conv1d state */
    if (m->cfg.full_attn_interval > 1) {
        size_t state_floats = (size_t)m->cfg.n_layers * (size_t)m->cfg.n_heads * (size_t)head_dim * (size_t)head_dim;
        m->deltanet_bytes = state_floats * sizeof(float);
        m->deltanet_state = (float *)calloc(state_floats, sizeof(float));

        size_t qkv_ch = (size_t)m->cfg.hidden_dim + 2u * (size_t)m->cfg.n_kv_heads * (size_t)head_dim;
        size_t conv_floats = (size_t)m->cfg.n_layers * 3u * qkv_ch;
        m->deltanet_conv_bytes = conv_floats * sizeof(float);
        m->deltanet_conv_state = (float *)calloc(conv_floats, sizeof(float));
        if (!m->deltanet_state || !m->deltanet_conv_state) {
            cheetah_qwen_close(m);
            return -1;
        }
    }

    size_t hdim = m->cfg.hidden_dim;
    size_t vocab = m->cfg.vocab_size;
    m->pinned_norm = (float *)calloc(hdim, sizeof(float));
    bool zc = (m->cfg.arch_flags & QWEN_FLAG_ZERO_CENTER_NORM) != 0;
    for (size_t i = 0; i < hdim; i++) m->pinned_norm[i] = zc ? 0.0f : 1.0f;

    /* Keep Q4_0 embed_tokens quantized in RAM (~85 MB instead of 544 MB on 152k vocab!) */
    const kora4_tensor_entry_t *emb = find_kora4_tensor(m, "model.embed_tokens.weight");
    if (emb) {
        const void *eb = cheetah_direct_ring_read_extent(&m->ring, emb->offset_4k, (size_t)emb->byte_len, NULL);
        if (eb) {
            if (emb->dtype == DTYPE_Q4_0) {
                m->pinned_embed_q4 = (cheetah_block_q4_0_t *)malloc((size_t)emb->byte_len);
                if (m->pinned_embed_q4) memcpy(m->pinned_embed_q4, eb, (size_t)emb->byte_len);
            } else if (emb->dtype == DTYPE_F32) {
                m->pinned_embed = (float *)calloc(vocab * hdim, sizeof(float));
                if (m->pinned_embed) memcpy(m->pinned_embed, eb, vocab * hdim * sizeof(float));
            }
        }
    }

    const kora4_tensor_entry_t *fnorm = find_kora4_tensor(m, "model.norm.weight");
    if (fnorm && fnorm->dtype == DTYPE_F32) {
        const void *nb = cheetah_direct_ring_read_extent(&m->ring, fnorm->offset_4k, (size_t)fnorm->byte_len, NULL);
        if (nb) memcpy(m->pinned_norm, nb, hdim * sizeof(float));
    }

    const kora4_tensor_entry_t *lmh = find_kora4_tensor(m, "lm_head.weight");
    if (lmh && lmh->dtype == DTYPE_Q4_0) {
        m->pinned_lm_head = (cheetah_block_q4_0_t *)malloc((size_t)lmh->byte_len);
        const void *lb = cheetah_direct_ring_read_extent(&m->ring, lmh->offset_4k, (size_t)lmh->byte_len, NULL);
        if (m->pinned_lm_head && lb) memcpy(m->pinned_lm_head, lb, (size_t)lmh->byte_len);
    } else if (m->pinned_embed_q4 && ((m->cfg.arch_flags & QWEN_FLAG_TIE_EMBED) != 0 || !lmh)) {
        /* tie_word_embeddings: alias lm_head directly to Q4_0 embed_tokens with 0 extra bytes! */
        m->pinned_lm_head = m->pinned_embed_q4;
        m->lm_head_aliased = true;
    }

    m->ready = true;
    return 0;
}

void cheetah_qwen_close(cheetah_qwen_model_t *m) {
    if (!m) return;
    cheetah_direct_ring_close(&m->ring);
    cheetah_q8_kv_arena_free(&m->kv);
    free(m->deltanet_state);
    free(m->deltanet_conv_state);
    free(m->entries);
    free(m->pinned_embed);
    free(m->pinned_embed_q4);
    free(m->pinned_norm);
    if (!m->lm_head_aliased) {
        free(m->pinned_lm_head);
    }
    memset(m, 0, sizeof(*m));
}

/*
 * Unified Qwen 2.5 & Qwen 3.5 - 3.8 Single-Token Forward Pass:
 * - Zero-centered or standard RMSNorm
 * - Per-head q_norm & k_norm (Qwen 3.5+)
 * - 3:1 Hybrid Token Mixing: Gated DeltaNet O(1) Linear Attention + Periodic Full GQA
 * - Routed Top-K MoE + Sigmoid-Gated Shared Expert
 * - Multi-Token Prediction (MTP) auxiliary speculative draft token output
 */
int cheetah_qwen_forward_token(cheetah_qwen_model_t *m, uint32_t token_id, int pos,
                               const uint32_t *allowed_tokens, size_t n_allowed,
                               float *out_logits, uint32_t *out_mtp_draft, cheetah_pager_stats_t *st) {
    if (!m || !m->ready || !out_logits) return -1;
    size_t H = m->cfg.hidden_dim;
    size_t F = m->cfg.ffn_dim;
    int n_heads = (int)m->cfg.n_heads;
    int n_kv = (int)m->cfg.n_kv_heads;
    int head_dim = (int)(H / (size_t)n_heads);
    size_t kv_dim = (size_t)n_kv * (size_t)head_dim;
    int kv_mul = n_heads / n_kv;
    bool zc_norm = (m->cfg.arch_flags & QWEN_FLAG_ZERO_CENTER_NORM) != 0;
    bool use_qknorm = (m->cfg.arch_flags & QWEN_FLAG_QK_NORM) != 0;
    bool use_shared_exp = (m->cfg.arch_flags & QWEN_FLAG_SHARED_EXPERT) != 0;
    bool use_mtp = (m->cfg.arch_flags & QWEN_FLAG_MTP) != 0 && m->cfg.mtp_heads > 0;

    if (token_id >= m->cfg.vocab_size) token_id = 0;
    if (out_mtp_draft) *out_mtp_draft = UINT32_MAX;

    float *x      = (float *)calloc(H, sizeof(float));
    float *xn     = (float *)calloc(H, sizeof(float));
    float *norm_w = (float *)calloc(H, sizeof(float));
    float *qkn_w  = (float *)calloc((size_t)head_dim, sizeof(float));
    float *q      = (float *)calloc(H, sizeof(float));
    float *k      = (float *)calloc(kv_dim, sizeof(float));
    float *v      = (float *)calloc(kv_dim, sizeof(float));
    float *alpha  = (float *)calloc((size_t)n_heads, sizeof(float));
    float *beta   = (float *)calloc((size_t)n_heads, sizeof(float));
    float *att_o  = (float *)calloc(H, sizeof(float));
    float *proj_o = (float *)calloc(H, sizeof(float));
    float *gate   = (float *)calloc(F, sizeof(float));
    float *up     = (float *)calloc(F, sizeof(float));
    float *ffn_o  = (float *)calloc(H, sizeof(float));
    float *scores = (float *)calloc((size_t)(pos + 1), sizeof(float));
    float *k_tmp  = (float *)calloc((size_t)head_dim, sizeof(float));
    float *v_tmp  = (float *)calloc((size_t)head_dim, sizeof(float));

    if (m->pinned_embed_q4) {
        size_t bpr = H / CHEETAH_Q4_BLOCK;
        const cheetah_block_q4_0_t *row_q4 = m->pinned_embed_q4 + (size_t)token_id * bpr;
        for (size_t b = 0; b < bpr; b++) {
            float *dst = x + b * CHEETAH_Q4_BLOCK;
            for (int j = 0; j < 16; j++) {
                dst[j]      = (float)((int)(row_q4[b].qs[j] & 0x0Fu) - 8) * row_q4[b].scale;
                dst[j + 16] = (float)((int)(row_q4[b].qs[j] >> 4) - 8) * row_q4[b].scale;
            }
        }
    } else if (m->pinned_embed) {
        memcpy(x, m->pinned_embed + (size_t)token_id * H, H * sizeof(float));
    }

    for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
        char tname[96];
        if ((l & 3u) == 0 && st && st->thermal_limit_mc > 0) {
            cheetah_thermal_pace(st->thermal_limit_mc, st);
        }

        /* 1. Input RMSNorm (supports Qwen 3.5+ Zero-Centered RMSNorm) */
        snprintf(tname, sizeof(tname), "model.layers.%u.input_layernorm.weight", l);
        const kora4_tensor_entry_t *ln1 = find_kora4_tensor(m, tname);
        if (ln1) {
            const void *nw = cheetah_direct_ring_read_extent(&m->ring, ln1->offset_4k, (size_t)ln1->byte_len, st);
            if (nw) memcpy(norm_w, nw, H * sizeof(float));
        } else {
            for (size_t i = 0; i < H; i++) norm_w[i] = zc_norm ? 0.0f : 1.0f;
        }
        cheetah_rmsnorm_ex(xn, x, norm_w, H, m->cfg.rms_eps, zc_norm);

        /* 2. QKV Projections + Optional QKV Bias (Qwen 2.5 real checkpoints) */
        snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.q_proj.weight", l);
        stream_linear(m, tname, xn, q, H, H, st);
        snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.q_proj.bias", l);
        add_bias_if_present(m, tname, q, H, st);

        snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.k_proj.weight", l);
        stream_linear(m, tname, xn, k, kv_dim, H, st);
        snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.k_proj.bias", l);
        add_bias_if_present(m, tname, k, kv_dim, st);

        snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.v_proj.weight", l);
        stream_linear(m, tname, xn, v, kv_dim, H, st);
        snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.v_proj.bias", l);
        add_bias_if_present(m, tname, v, kv_dim, st);

        /* 3. Qwen 3.5 - 3.8 Per-Head Query/Key RMSNorm (q_norm / k_norm) */
        if (use_qknorm) {
            snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.q_norm.weight", l);
            const kora4_tensor_entry_t *qn = find_kora4_tensor(m, tname);
            if (qn) {
                const void *qw = cheetah_direct_ring_read_extent(&m->ring, qn->offset_4k, (size_t)qn->byte_len, st);
                if (qw) memcpy(qkn_w, qw, (size_t)head_dim * sizeof(float));
                cheetah_apply_qk_norm(q, n_heads, head_dim, qkn_w, m->cfg.rms_eps, zc_norm);
            } else {
                cheetah_apply_qk_norm(q, n_heads, head_dim, NULL, m->cfg.rms_eps, false);
            }

            snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.k_norm.weight", l);
            const kora4_tensor_entry_t *kn = find_kora4_tensor(m, tname);
            if (kn) {
                const void *kw = cheetah_direct_ring_read_extent(&m->ring, kn->offset_4k, (size_t)kn->byte_len, st);
                if (kw) memcpy(qkn_w, kw, (size_t)head_dim * sizeof(float));
                cheetah_apply_qk_norm(k, n_kv, head_dim, qkn_w, m->cfg.rms_eps, zc_norm);
            } else {
                cheetah_apply_qk_norm(k, n_kv, head_dim, NULL, m->cfg.rms_eps, false);
            }
        }

        /* 4. Hybrid Token Mixing: Gated DeltaNet (Short Conv1d k=4 + Delta Rule + RMSNormGated) vs Full GQA */
        if (!is_full_attention_layer(&m->cfg, l) && m->deltanet_state && m->deltanet_conv_state) {
            size_t qkv_ch = H + 2u * kv_dim;
            float *conv_hist = m->deltanet_conv_state + (size_t)l * 3u * qkv_ch;
            const float *conv_w = NULL;
            snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.conv1d.weight", l);
            const kora4_tensor_entry_t *c_ent = find_kora4_tensor(m, tname);
            if (c_ent && c_ent->dtype == DTYPE_F32 && c_ent->byte_len >= qkv_ch * 4u * sizeof(float)) {
                conv_w = (const float *)cheetah_direct_ring_read_extent(&m->ring, c_ent->offset_4k, (size_t)c_ent->byte_len, st);
            }
            cheetah_short_conv1d_silu_step(conv_hist, conv_w, q, k, v, H, kv_dim);

            snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.a_proj.weight", l);
            bool has_a = (stream_linear(m, tname, xn, alpha, (size_t)n_heads, H, st) == 0);
            snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.b_proj.weight", l);
            bool has_b = (stream_linear(m, tname, xn, beta, (size_t)n_heads, H, st) == 0);

            size_t l_off = (size_t)l * (size_t)n_heads * (size_t)head_dim * (size_t)head_dim;
            cheetah_gated_deltanet_step(
                m->deltanet_state + l_off, q, k, v,
                has_a ? alpha : NULL, has_b ? beta : NULL,
                att_o, n_heads, n_kv, head_dim
            );

            /* Output RMSNormGated (z_proj + out_norm) */
            snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.z_proj.weight", l);
            if (stream_linear(m, tname, xn, proj_o, H, H, st) == 0) {
                snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.norm.weight", l);
                const kora4_tensor_entry_t *gn = find_kora4_tensor(m, tname);
                const float *gn_w = NULL;
                if (gn && gn->dtype == DTYPE_F32 && gn->byte_len >= H * sizeof(float)) {
                    gn_w = (const float *)cheetah_direct_ring_read_extent(&m->ring, gn->offset_4k, (size_t)gn->byte_len, st);
                    if (gn_w) memcpy(norm_w, gn_w, H * sizeof(float));
                    gn_w = norm_w;
                }
                cheetah_rmsnorm_gated(att_o, proj_o, gn_w, n_heads, head_dim, m->cfg.rms_eps, zc_norm);
            }
            if (st) st->deltanet_steps++;
        } else {
            cheetah_apply_rope(q, k, n_heads, n_kv, head_dim, pos, m->cfg.rope_theta);
            cheetah_q8_kv_store(&m->kv, (int)l, pos, k, v);

            memset(att_o, 0, H * sizeof(float));
            float inv_sqrt = 1.0f / sqrtf((float)head_dim);
            for (int h = 0; h < n_heads; h++) {
                int kvh = h / kv_mul;
                const float *qh = q + h * head_dim;
                float *oh = att_o + h * head_dim;
                for (int t = 0; t <= pos; t++) {
                    cheetah_q8_kv_load(&m->kv, (int)l, t, kvh, k_tmp, v_tmp);
                    scores[t] = cheetah_dot_f32(qh, k_tmp, (size_t)head_dim) * inv_sqrt;
                }
                softmax_inplace(scores, (size_t)(pos + 1));
                for (int t = 0; t <= pos; t++) {
                    cheetah_q8_kv_load(&m->kv, (int)l, t, kvh, k_tmp, v_tmp);
                    float w = scores[t];
                    for (int d = 0; d < head_dim; d++) {
                        oh[d] += w * v_tmp[d];
                    }
                }
            }
        }

        snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.o_proj.weight", l);
        stream_linear(m, tname, att_o, proj_o, H, H, st);
        for (size_t i = 0; i < H; i++) x[i] += proj_o[i];

        /* 5. Post-Attention RMSNorm */
        snprintf(tname, sizeof(tname), "model.layers.%u.post_attention_layernorm.weight", l);
        const kora4_tensor_entry_t *ln2 = find_kora4_tensor(m, tname);
        if (ln2) {
            const void *nw = cheetah_direct_ring_read_extent(&m->ring, ln2->offset_4k, (size_t)ln2->byte_len, st);
            if (nw) memcpy(norm_w, nw, H * sizeof(float));
        }
        cheetah_rmsnorm_ex(xn, x, norm_w, H, m->cfg.rms_eps, zc_norm);

        /* 6. FFN: Sparse Top-K MoE + Sigmoid-Gated Shared Expert (Qwen 3.5-3.8) OR Dense SwiGLU */
        if (m->cfg.n_experts > 1 && m->cfg.top_k_experts > 0) {
            int ne = (int)m->cfg.n_experts;
            int tk = (int)m->cfg.top_k_experts;
            float *rlogits = (float *)calloc((size_t)ne, sizeof(float));
            int *top_idx = (int *)calloc((size_t)tk, sizeof(int));
            float *top_w = (float *)calloc((size_t)tk, sizeof(float));

            snprintf(tname, sizeof(tname), "model.layers.%u.mlp.gate.weight", l);
            stream_linear(m, tname, xn, rlogits, (size_t)ne, H, st);
            cheetah_moe_select_topk(rlogits, ne, tk, top_idx);
            for (int e = 0; e < tk; e++) top_w[e] = rlogits[top_idx[e]];
            softmax_inplace(top_w, (size_t)tk);

            for (int e = 0; e < tk; e++) {
                int ex = top_idx[e];
                snprintf(tname, sizeof(tname), "model.layers.%u.mlp.experts.%d.gate_proj.weight", l, ex);
                stream_linear(m, tname, xn, gate, F, H, st);
                snprintf(tname, sizeof(tname), "model.layers.%u.mlp.experts.%d.up_proj.weight", l, ex);
                stream_linear(m, tname, xn, up, F, H, st);
                for (size_t i = 0; i < F; i++) {
                    gate[i] = (gate[i] / (1.0f + expf(-gate[i]))) * up[i];
                }
                snprintf(tname, sizeof(tname), "model.layers.%u.mlp.experts.%d.down_proj.weight", l, ex);
                stream_linear(m, tname, gate, ffn_o, H, F, st);
                for (size_t i = 0; i < H; i++) x[i] += top_w[e] * ffn_o[i];
            }

            /* Qwen 3.5 - 3.8 Sigmoid-Gated Shared Expert */
            if (use_shared_exp) {
                float sgate_logit = 0.0f;
                snprintf(tname, sizeof(tname), "model.layers.%u.mlp.shared_expert_gate.weight", l);
                if (stream_linear(m, tname, xn, &sgate_logit, 1, H, st) == 0) {
                    float sw = 1.0f / (1.0f + expf(-sgate_logit));
                    snprintf(tname, sizeof(tname), "model.layers.%u.mlp.shared_expert.gate_proj.weight", l);
                    stream_linear(m, tname, xn, gate, F, H, st);
                    snprintf(tname, sizeof(tname), "model.layers.%u.mlp.shared_expert.up_proj.weight", l);
                    stream_linear(m, tname, xn, up, F, H, st);
                    for (size_t i = 0; i < F; i++) {
                        gate[i] = (gate[i] / (1.0f + expf(-gate[i]))) * up[i];
                    }
                    snprintf(tname, sizeof(tname), "model.layers.%u.mlp.shared_expert.down_proj.weight", l);
                    stream_linear(m, tname, gate, ffn_o, H, F, st);
                    for (size_t i = 0; i < H; i++) x[i] += sw * ffn_o[i];
                }
            }

            free(rlogits);
            free(top_idx);
            free(top_w);
        } else {
            snprintf(tname, sizeof(tname), "model.layers.%u.mlp.gate_proj.weight", l);
            stream_linear(m, tname, xn, gate, F, H, st);
            snprintf(tname, sizeof(tname), "model.layers.%u.mlp.up_proj.weight", l);
            stream_linear(m, tname, xn, up, F, H, st);
            for (size_t i = 0; i < F; i++) {
                gate[i] = (gate[i] / (1.0f + expf(-gate[i]))) * up[i];
            }
            snprintf(tname, sizeof(tname), "model.layers.%u.mlp.down_proj.weight", l);
            stream_linear(m, tname, gate, ffn_o, H, F, st);
            for (size_t i = 0; i < H; i++) x[i] += ffn_o[i];
        }
    }

    /* 7. Final RMSNorm + FSM-Sliced lm_head Projection */
    cheetah_rmsnorm_ex(xn, x, m->pinned_norm, H, m->cfg.rms_eps, zc_norm);
    size_t V = m->cfg.vocab_size;
    size_t blocks_per_row = H / CHEETAH_Q4_BLOCK;

    if (allowed_tokens && n_allowed > 0 && m->pinned_lm_head) {
        for (size_t v_idx = 0; v_idx < V; v_idx++) out_logits[v_idx] = -1e30f;
        for (size_t a_idx = 0; a_idx < n_allowed; a_idx++) {
            uint32_t tid = allowed_tokens[a_idx];
            if (tid < V) {
                out_logits[tid] = cheetah_dot_q4_0_nt_f32(m->pinned_lm_head + (size_t)tid * blocks_per_row, xn, H);
            }
        }
    } else if (m->pinned_lm_head) {
        cheetah_matvec_q4_0_nt(m->pinned_lm_head, xn, out_logits, V, H);
    } else {
        stream_linear(m, "lm_head.weight", xn, out_logits, V, H, st);
    }

    /* 8. Qwen 3.5 - 3.8 Multi-Token Prediction (MTP) Speculative Draft Projection */
    if (use_mtp && out_mtp_draft && m->pinned_lm_head) {
        if (stream_linear(m, "mtp.0.proj.weight", xn, proj_o, H, H, st) == 0) {
            cheetah_rmsnorm_ex(proj_o, proj_o, m->pinned_norm, H, m->cfg.rms_eps, zc_norm);
            float best_score = -1e30f;
            uint32_t best_id = 0;
            size_t scan_n = (allowed_tokens && n_allowed > 0) ? n_allowed : V;
            for (size_t idx = 0; idx < scan_n; idx++) {
                uint32_t tid = (allowed_tokens && n_allowed > 0) ? allowed_tokens[idx] : (uint32_t)idx;
                if (tid < V) {
                    float sc = cheetah_dot_q4_0_nt_f32(m->pinned_lm_head + (size_t)tid * blocks_per_row, proj_o, H);
                    if (sc > best_score) {
                        best_score = sc;
                        best_id = tid;
                    }
                }
            }
            *out_mtp_draft = best_id;
            if (st) st->mtp_drafted_tokens++;
        }
    }

    free(x); free(xn); free(norm_w); free(qkn_w); free(q); free(k); free(v);
    free(alpha); free(beta); free(att_o); free(proj_o); free(gate); free(up);
    free(ffn_o); free(scores); free(k_tmp); free(v_tmp);
    return 0;
}

uint32_t cheetah_sample_top_p(const float *logits, size_t vocab_size, float temperature, float top_p, uint64_t *rng) {
    if (temperature <= 1e-4f || !rng) {
        size_t best = 0;
        for (size_t i = 1; i < vocab_size; i++) {
            if (logits[i] > logits[best]) best = i;
        }
        return (uint32_t)best;
    }

    float *probs = (float *)malloc(vocab_size * sizeof(float));
    if (!probs) return 0;
    float inv_t = 1.0f / temperature;
    float maxl = logits[0];
    for (size_t i = 1; i < vocab_size; i++) if (logits[i] > maxl) maxl = logits[i];

    float sum = 0.0f;
    for (size_t i = 0; i < vocab_size; i++) {
        probs[i] = (logits[i] > -1e20f) ? expf((logits[i] - maxl) * inv_t) : 0.0f;
        sum += probs[i];
    }
    if (sum <= 0.0f) { free(probs); return 0; }
    for (size_t i = 0; i < vocab_size; i++) probs[i] /= sum;

    if (top_p > 0.0f && top_p < 1.0f) {
        float cutoff = (1.0f - top_p) / (float)vocab_size;
        float nsum = 0.0f;
        for (size_t i = 0; i < vocab_size; i++) {
            if (probs[i] < cutoff) probs[i] = 0.0f;
            nsum += probs[i];
        }
        if (nsum > 0.0f) {
            for (size_t i = 0; i < vocab_size; i++) probs[i] /= nsum;
        }
    }

    uint64_t s = *rng;
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    *rng = s;
    float r = (float)((s * 2685821657736338717ULL) >> 40) / 16777216.0f;

    float cdf = 0.0f;
    uint32_t chosen = 0;
    for (size_t i = 0; i < vocab_size; i++) {
        cdf += probs[i];
        if (r <= cdf) { chosen = (uint32_t)i; break; }
    }
    free(probs);
    return chosen;
}

int cheetah_build_synthetic_qwen_moe_kora4(const char *path) {
    char st_tmp[256];
    snprintf(st_tmp, sizeof(st_tmp), "%s.tmp.safetensors", path);

    const char *names[] = {
        "model.embed_tokens.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.up_proj.weight",
        "model.layers.0.mlp.experts.0.down_proj.weight",
        "model.layers.0.mlp.experts.1.gate_proj.weight",
        "model.layers.0.mlp.experts.1.up_proj.weight",
        "model.layers.0.mlp.experts.1.down_proj.weight",
        "model.layers.0.mlp.experts.2.gate_proj.weight",
        "model.layers.0.mlp.experts.2.up_proj.weight",
        "model.layers.0.mlp.experts.2.down_proj.weight",
        "model.layers.0.mlp.experts.3.gate_proj.weight",
        "model.layers.0.mlp.experts.3.up_proj.weight",
        "model.layers.0.mlp.experts.3.down_proj.weight",
        "model.norm.weight",
        "lm_head.weight"
    };
    const int shapes[][2] = {
        {262, 32}, {1, 32}, {32, 32}, {16, 32}, {16, 32}, {32, 32}, {1, 32}, {4, 32},
        {64, 32}, {64, 32}, {32, 64},
        {64, 32}, {64, 32}, {32, 64},
        {64, 32}, {64, 32}, {32, 64},
        {64, 32}, {64, 32}, {32, 64},
        {1, 32}, {262, 32}
    };
    const int nt = (int)(sizeof(names) / sizeof(names[0]));

    char hdr[8192];
    size_t hp = 0;
    hp += (size_t)snprintf(hdr + hp, sizeof(hdr) - hp, "{");
    size_t off = 0;
    for (int i = 0; i < nt; i++) {
        size_t len = (size_t)shapes[i][0] * (size_t)shapes[i][1] * sizeof(float);
        hp += (size_t)snprintf(hdr + hp, sizeof(hdr) - hp,
            "%s\"%s\":{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[%zu,%zu]}",
            (i > 0) ? "," : "", names[i], shapes[i][0], shapes[i][1], off, off + len);
        off += len;
    }
    hp += (size_t)snprintf(hdr + hp, sizeof(hdr) - hp, "}");

    int fd = open(st_tmp, O_CREAT | O_TRUNC | O_WRONLY | O_BINARY, 0600);
    if (fd < 0) return -1;
    uint8_t hlen_le[8];
    uint64_t hlen = (uint64_t)hp;
    for (int i = 0; i < 8; i++) hlen_le[i] = (uint8_t)((hlen >> (i * 8)) & 0xFFu);
    if (write(fd, hlen_le, 8) != 8 || write(fd, hdr, hp) != (ssize_t)hp) {
        close(fd); unlink(st_tmp); return -1;
    }

    float *all_w = (float *)malloc(off);
    size_t nf = off / sizeof(float);
    for (size_t i = 0; i < nf; i++) all_w[i] = 0.02f * sinf((float)i * 0.13f + 0.5f);
    ssize_t wr = write(fd, all_w, off);
    free(all_w);
    close(fd);
    if (wr != (ssize_t)off) { unlink(st_tmp); return -1; }

    kora4_header_t meta;
    memset(&meta, 0, sizeof(meta));
    meta.n_layers = 1;
    meta.hidden_dim = 32;
    meta.ffn_dim = 64;
    meta.n_heads = 4;
    meta.n_kv_heads = 2;
    meta.vocab_size = 262;
    meta.n_experts = 4;
    meta.top_k_experts = 2;
    meta.arch_gen = 25;
    meta.full_attn_interval = 1;
    meta.rms_eps = 1e-6f;
    meta.rope_theta = 1000000.0f;

    const char *shards[1] = {st_tmp};
    int rc = cheetah_convert_safetensors_to_kora4(shards, 1, path, &meta);
    unlink(st_tmp);
    return rc;
}

/*
 * Build 4-layer Qwen 3.8 Hybrid Model (3 Gated DeltaNet layers + 1 Full GQA layer = 3:1 ratio,
 * q_norm/k_norm, Zero-Centered RMSNorm, Shared + Routed MoE, and MTP head)
 */
int cheetah_build_synthetic_qwen38_hybrid_kora4(const char *path) {
    char st_tmp[256];
    snprintf(st_tmp, sizeof(st_tmp), "%s.q38.safetensors", path);

    char *hdr = (char *)malloc(65536);
    if (!hdr) return -1;
    size_t hp = 0;
    hp += (size_t)snprintf(hdr + hp, 65536 - hp, "{");
    size_t off = 0;
    int comma = 0;

#define ADD_T(tname, r, c) do { \
    size_t _len = (size_t)(r) * (size_t)(c) * sizeof(float); \
    hp += (size_t)snprintf(hdr + hp, 65536 - hp, \
        "%s\"%s\":{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[%zu,%zu]}", \
        comma ? "," : "", (tname), (r), (c), off, off + _len); \
    off += _len; \
    comma = 1; \
} while (0)

    ADD_T("model.embed_tokens.weight", 262, 32);
    for (int l = 0; l < 4; l++) {
        char b[96];
        snprintf(b, sizeof(b), "model.layers.%d.input_layernorm.weight", l); ADD_T(b, 1, 32);
        snprintf(b, sizeof(b), "model.layers.%d.self_attn.q_proj.weight", l); ADD_T(b, 32, 32);
        snprintf(b, sizeof(b), "model.layers.%d.self_attn.k_proj.weight", l); ADD_T(b, 16, 32);
        snprintf(b, sizeof(b), "model.layers.%d.self_attn.v_proj.weight", l); ADD_T(b, 16, 32);
        snprintf(b, sizeof(b), "model.layers.%d.self_attn.q_norm.weight", l); ADD_T(b, 1, 8);
        snprintf(b, sizeof(b), "model.layers.%d.self_attn.k_norm.weight", l); ADD_T(b, 1, 8);
        if (l < 3) {
            snprintf(b, sizeof(b), "model.layers.%d.self_attn.conv1d.weight", l); ADD_T(b, 64, 4);
            snprintf(b, sizeof(b), "model.layers.%d.self_attn.a_proj.weight", l); ADD_T(b, 4, 32);
            snprintf(b, sizeof(b), "model.layers.%d.self_attn.b_proj.weight", l); ADD_T(b, 4, 32);
            snprintf(b, sizeof(b), "model.layers.%d.self_attn.z_proj.weight", l); ADD_T(b, 32, 32);
            snprintf(b, sizeof(b), "model.layers.%d.self_attn.norm.weight", l);   ADD_T(b, 1, 32);
        }
        snprintf(b, sizeof(b), "model.layers.%d.self_attn.o_proj.weight", l); ADD_T(b, 32, 32);
        snprintf(b, sizeof(b), "model.layers.%d.post_attention_layernorm.weight", l); ADD_T(b, 1, 32);
        snprintf(b, sizeof(b), "model.layers.%d.mlp.gate.weight", l); ADD_T(b, 4, 32);
        for (int e = 0; e < 4; e++) {
            snprintf(b, sizeof(b), "model.layers.%d.mlp.experts.%d.gate_proj.weight", l, e); ADD_T(b, 64, 32);
            snprintf(b, sizeof(b), "model.layers.%d.mlp.experts.%d.up_proj.weight", l, e);   ADD_T(b, 64, 32);
            snprintf(b, sizeof(b), "model.layers.%d.mlp.experts.%d.down_proj.weight", l, e); ADD_T(b, 32, 64);
        }
        snprintf(b, sizeof(b), "model.layers.%d.mlp.shared_expert_gate.weight", l);      ADD_T(b, 1, 32);
        snprintf(b, sizeof(b), "model.layers.%d.mlp.shared_expert.gate_proj.weight", l); ADD_T(b, 64, 32);
        snprintf(b, sizeof(b), "model.layers.%d.mlp.shared_expert.up_proj.weight", l);   ADD_T(b, 64, 32);
        snprintf(b, sizeof(b), "model.layers.%d.mlp.shared_expert.down_proj.weight", l); ADD_T(b, 32, 64);
    }
    ADD_T("model.norm.weight", 1, 32);
    ADD_T("lm_head.weight", 262, 32);
    ADD_T("mtp.0.proj.weight", 32, 32);
#undef ADD_T

    hp += (size_t)snprintf(hdr + hp, 65536 - hp, "}");

    int fd = open(st_tmp, O_CREAT | O_TRUNC | O_WRONLY | O_BINARY, 0600);
    if (fd < 0) { free(hdr); return -1; }
    uint8_t hlen_le[8];
    uint64_t hlen = (uint64_t)hp;
    for (int i = 0; i < 8; i++) hlen_le[i] = (uint8_t)((hlen >> (i * 8)) & 0xFFu);
    if (write(fd, hlen_le, 8) != 8 || write(fd, hdr, hp) != (ssize_t)hp) {
        free(hdr); close(fd); unlink(st_tmp); return -1;
    }
    free(hdr);

    float *all_w = (float *)malloc(off);
    size_t nf = off / sizeof(float);
    for (size_t i = 0; i < nf; i++) all_w[i] = 0.015f * cosf((float)i * 0.11f + 0.3f);
    ssize_t wr = write(fd, all_w, off);
    free(all_w);
    close(fd);
    if (wr != (ssize_t)off) { unlink(st_tmp); return -1; }

    kora4_header_t meta;
    memset(&meta, 0, sizeof(meta));
    meta.n_layers = 4;
    meta.hidden_dim = 32;
    meta.ffn_dim = 64;
    meta.n_heads = 4;
    meta.n_kv_heads = 2;
    meta.vocab_size = 262;
    meta.n_experts = 4;
    meta.top_k_experts = 2;
    meta.arch_gen = 38;
    meta.full_attn_interval = 4; /* 3 Gated DeltaNet + 1 Full GQA */
    meta.arch_flags = QWEN_FLAG_QK_NORM | QWEN_FLAG_ZERO_CENTER_NORM | QWEN_FLAG_SHARED_EXPERT | QWEN_FLAG_MTP;
    meta.mtp_heads = 1;
    meta.rms_eps = 1e-6f;
    meta.rope_theta = 1000000.0f;

    const char *shards[1] = {st_tmp};
    int rc = cheetah_convert_safetensors_to_kora4(shards, 1, path, &meta);
    unlink(st_tmp);
    return rc;
}
