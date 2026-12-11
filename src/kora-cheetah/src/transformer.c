#define _DEFAULT_SOURCE
#include "cheetah.h"
#include "compat.h"
#include <math.h>

#define KORA_PROF_MAX 4096
typedef struct { char name[96]; double energy; size_t bytes; } kora_prof_t;
static kora_prof_t g_prof[KORA_PROF_MAX];
static int g_prof_n;
static bool g_prof_on;

void cheetah_profile_begin(void) { g_prof_n = 0; g_prof_on = true; memset(g_prof, 0, sizeof(g_prof)); }
void cheetah_profile_end(void) { g_prof_on = false; }

static void prof_add(const char *name, const float *x, size_t values, size_t bytes) {
    if (!g_prof_on || !name || !x) return;
    double e = 0.0;
    for (size_t i = 0; i < values; i++) e += (double)x[i] * (double)x[i];
    for (int i = 0; i < g_prof_n; i++) {
        if (strcmp(g_prof[i].name, name) == 0) { g_prof[i].energy += e; return; }
    }
    if (g_prof_n < KORA_PROF_MAX) {
        snprintf(g_prof[g_prof_n].name, sizeof(g_prof[g_prof_n].name), "%s", name);
        g_prof[g_prof_n].energy = e;
        g_prof[g_prof_n].bytes = bytes;
        g_prof_n++;
    }
}

double cheetah_profile_energy(const char *name) {
    for (int i = 0; i < g_prof_n; i++) if (strcmp(g_prof[i].name, name) == 0) return g_prof[i].energy;
    return 0.0;
}

static void dequant_embed_row_f16(const cheetah_qwen_model_t *m, uint32_t token_id, float *dst, size_t H) {
    size_t bpr = H / CHEETAH_Q4_BLOCK;
    const cheetah_block_q4_0_f16_t *row = ((const cheetah_block_q4_0_f16_t *)m->pinned_embed_q4) + (size_t)token_id * bpr;
    for (size_t b = 0; b < bpr; b++) {
        float s = cheetah_f16_to_f32(row[b].scale_f16);
        for (int j = 0; j < 16; j++) {
            dst[b * CHEETAH_Q4_BLOCK + j]      = (float)((int)(row[b].qs[j] & 0x0Fu) - 8) * s;
            dst[b * CHEETAH_Q4_BLOCK + j + 16] = (float)((int)(row[b].qs[j] >> 4) - 8) * s;
        }
    }
}

static float lm_dot_row(const cheetah_qwen_model_t *m, size_t row, const float *x, size_t H) {
    size_t bpr = H / CHEETAH_Q4_BLOCK;
    if (m->lm_head_f16) {
        return cheetah_dot_q4_0_f16_nt_f32(((const cheetah_block_q4_0_f16_t *)m->pinned_lm_head) + row * bpr, x, H);
    }
    return cheetah_dot_q4_0_nt_f32(((const cheetah_block_q4_0_t *)m->pinned_lm_head) + row * bpr, x, H);
}

static void lm_matvec(const cheetah_qwen_model_t *m, const float *x, float *out, size_t rows, size_t cols) {
    if (m->lm_head_f16) {
        cheetah_matvec_q4_0_f16_nt((const cheetah_block_q4_0_f16_t *)m->pinned_lm_head, x, out, rows, cols);
    } else {
        cheetah_matvec_q4_0_nt((const cheetah_block_q4_0_t *)m->pinned_lm_head, x, out, rows, cols);
    }
}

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

/* Qwen 2.5 / 3.5 / 3.8 NeoX-style half-rotated RoPE (supports partial_rotary_factor) */
static void apply_rope_partial(float *q, float *k, int n_heads, int n_kv_heads, int head_dim, int rotary_dim, int pos, float theta) {
    if (rotary_dim <= 0 || rotary_dim > head_dim) rotary_dim = head_dim;
    int half = rotary_dim / 2;
    for (int d = 0; d < half; d++) {
        float freq = 1.0f / powf(theta, (float)(2 * d) / (float)rotary_dim);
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

void cheetah_apply_rope(float *q, float *k, int n_heads, int n_kv_heads, int head_dim, int pos, float theta) {
    apply_rope_partial(q, k, n_heads, n_kv_heads, head_dim, head_dim, pos, theta);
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

#define EXPERT_LRU_CAP 256

typedef struct {
    uint64_t offset_4k;
    size_t byte_len;
    uint64_t last_used;
    uint8_t *data;
} expert_lru_slot_t;

typedef struct {
    expert_lru_slot_t slots[EXPERT_LRU_CAP];
    size_t used_bytes;
    uint64_t tick;
} expert_lru_t;

static void expert_lru_free(cheetah_qwen_model_t *m) {
    expert_lru_t *ec = (expert_lru_t *)m->expert_cache;
    if (!ec) return;
    for (int i = 0; i < EXPERT_LRU_CAP; i++) {
        free(ec->slots[i].data);
    }
    free(ec);
    m->expert_cache = NULL;
}

static const void *expert_lru_get_or_load(cheetah_qwen_model_t *m, const kora4_tensor_entry_t *ent,
                                          cheetah_pager_stats_t *st) {
    if (!m->expert_cache) {
        m->expert_cache = calloc(1, sizeof(expert_lru_t));
    }
    expert_lru_t *ec = (expert_lru_t *)m->expert_cache;
    if (!ec) return cheetah_direct_ring_read_extent(&m->ring, ent->offset_4k, (size_t)ent->byte_len, st);

    ec->tick++;
    for (int i = 0; i < EXPERT_LRU_CAP; i++) {
        if (ec->slots[i].data && ec->slots[i].offset_4k == ent->offset_4k) {
            ec->slots[i].last_used = ec->tick;
            if (st) st->expert_cache_hits++;
            return ec->slots[i].data;
        }
    }
    if (st) st->expert_cache_misses++;
    const void *buf = cheetah_direct_ring_read_extent(&m->ring, ent->offset_4k, (size_t)ent->byte_len, st);
    if (!buf) return NULL;

    size_t budget = (st && st->mem_budget_bytes > 0) ? (st->mem_budget_bytes / 2u) : (64u * 1024u * 1024u);
    size_t blen = (size_t)ent->byte_len;
    if (blen > 0 && blen <= budget / 2u) {
        while (ec->used_bytes + blen > budget) {
            int lru_i = -1;
            uint64_t min_u = UINT64_MAX;
            for (int i = 0; i < EXPERT_LRU_CAP; i++) {
                if (ec->slots[i].data && ec->slots[i].last_used < min_u) {
                    min_u = ec->slots[i].last_used;
                    lru_i = i;
                }
            }
            if (lru_i < 0) break;
            ec->used_bytes -= ec->slots[lru_i].byte_len;
            free(ec->slots[lru_i].data);
            ec->slots[lru_i].data = NULL;
            ec->slots[lru_i].offset_4k = 0;
            ec->slots[lru_i].byte_len = 0;
        }
        int free_i = -1;
        uint64_t min_u = UINT64_MAX;
        for (int i = 0; i < EXPERT_LRU_CAP; i++) {
            if (!ec->slots[i].data) { free_i = i; break; }
            if (ec->slots[i].last_used < min_u) { min_u = ec->slots[i].last_used; free_i = i; }
        }
        if (free_i >= 0) {
            if (ec->slots[free_i].data) {
                ec->used_bytes -= ec->slots[free_i].byte_len;
                free(ec->slots[free_i].data);
            }
            uint8_t *copy = (uint8_t *)malloc(blen);
            if (copy) {
                memcpy(copy, buf, blen);
                ec->slots[free_i].offset_4k = ent->offset_4k;
                ec->slots[free_i].byte_len = blen;
                ec->slots[free_i].last_used = ec->tick;
                ec->slots[free_i].data = copy;
                ec->used_bytes += blen;
                return copy;
            }
            ec->slots[free_i].data = NULL;
        }
    }
    return buf;
}

static int stream_linear_batch(cheetah_qwen_model_t *m, const char *tname,
                               const float *x_batch, float *out_batch,
                               size_t n_tokens, size_t out_rows, size_t in_cols,
                               cheetah_pager_stats_t *st) {
    const kora4_tensor_entry_t *ent = find_kora4_tensor(m, tname);
    if (!ent) {
        memset(out_batch, 0, n_tokens * out_rows * sizeof(float));
        return -1;
    }
    const void *buf = (!m->ring.mmap_base && strstr(tname, ".experts.") != NULL)
        ? expert_lru_get_or_load(m, ent, st)
        : cheetah_direct_ring_read_extent(&m->ring, ent->offset_4k, (size_t)ent->byte_len, st);
    if (!buf) return -1;
    prof_add(tname, x_batch, n_tokens * in_cols, (size_t)ent->byte_len);

    if (ent->dtype == DTYPE_Q4_0) {
        cheetah_matbatch_q4_0_nt((const cheetah_block_q4_0_t *)buf, x_batch, out_batch, n_tokens, out_rows, in_cols);
    } else if (ent->dtype == DTYPE_Q4_0_F16) {
        cheetah_matbatch_q4_0_f16_nt((const cheetah_block_q4_0_f16_t *)buf, x_batch, out_batch, n_tokens, out_rows, in_cols);
    } else if (ent->dtype == DTYPE_Q3_NF) {
        cheetah_matbatch_q3_nf_nt((const cheetah_block_q3_nf_t *)buf, x_batch, out_batch, n_tokens, out_rows, in_cols);
    } else {
        const float *wf = (const float *)buf;
        for (size_t r = 0; r < out_rows; r++) {
            const float *w_row = wf + r * in_cols;
            for (size_t t = 0; t < n_tokens; t++) {
                out_batch[t * out_rows + r] = cheetah_dot_f32(w_row, x_batch + t * in_cols, in_cols);
            }
        }
    }
    return 0;
}

static int stream_linear(cheetah_qwen_model_t *m, const char *tname,
                         const float *x, float *out, size_t out_rows, size_t in_cols,
                         cheetah_pager_stats_t *st) {
    return stream_linear_batch(m, tname, x, out, 1, out_rows, in_cols, st);
}

static void add_bias_batch_if_present(cheetah_qwen_model_t *m, const char *bname,
                                      float *vec_batch, size_t n_tokens, size_t dim,
                                      cheetah_pager_stats_t *st) {
    const kora4_tensor_entry_t *ent = find_kora4_tensor(m, bname);
    if (!ent || ent->dtype != DTYPE_F32) return;
    size_t want = dim * sizeof(float);
    if (ent->byte_len < want) return;
    const float *b = (const float *)cheetah_direct_ring_read_extent(&m->ring, ent->offset_4k, want, st);
    if (!b) return;
    for (size_t t = 0; t < n_tokens; t++) {
        float *v = vec_batch + t * dim;
        for (size_t i = 0; i < dim; i++) v[i] += b[i];
    }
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
#ifdef __APPLE__
    cheetah_metal_reset_state();
#endif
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
#ifdef __APPLE__
    if (m->ring.mmap_base && !getenv("KORA_NO_METAL")) {
        cheetah_metal_register_mmap(m->ring.mmap_base, m->ring.mmap_size);
    }
#endif

    int head_dim = (int)(m->cfg.hidden_dim / m->cfg.n_heads);
    for (size_t i = 0; i < n_ent; i++) {
        if (strstr(m->entries[i].name, "self_attn.q_norm.weight") != NULL && m->entries[i].cols > 0) {
            head_dim = (int)m->entries[i].cols;
            break;
        }
    }
    m->attn_head_dim = head_dim;
    m->rotary_dim = (m->cfg.arch_gen == 38 && m->cfg.rope_theta >= 5000000.0f) ? (head_dim / 4) : head_dim;
    for (size_t i = 0; i < n_ent; i++) {
        if (strstr(m->entries[i].name, "self_attn.q_proj.weight") != NULL) {
            if (m->entries[i].rows == 2u * m->cfg.n_heads * (uint32_t)head_dim) {
                m->attn_output_gate = true;
            }
            break;
        }
    }
    const kora4_tensor_entry_t *alog0 = find_kora4_tensor(m, "model.layers.0.linear_attn.A_log");
    const kora4_tensor_entry_t *lnorm0 = find_kora4_tensor(m, "model.layers.0.linear_attn.norm.weight");
    const kora4_tensor_entry_t *lqkv0 = find_kora4_tensor(m, "model.layers.0.linear_attn.in_proj_qkv.weight");
    if (alog0 && lnorm0) {
        m->lin_heads = (int)alog0->cols;
        m->lin_head_dim = (int)lnorm0->cols;
        if (lqkv0 && m->lin_head_dim > 0) {
            int vdim = m->lin_heads * m->lin_head_dim;
            int kdim = ((int)lqkv0->rows - vdim) / 2;
            m->lin_k_heads = (kdim > 0) ? (kdim / m->lin_head_dim) : m->lin_heads;
        } else {
            m->lin_k_heads = m->lin_heads;
        }
    }

    int max_kv_seq = (m->cfg.hidden_dim >= 3072) ? 512 : 2048;
    if (cheetah_q8_kv_arena_init(&m->kv, (int)m->cfg.n_layers, (int)m->cfg.n_kv_heads, head_dim, max_kv_seq) != 0) {
        cheetah_qwen_close(m);
        return -1;
    }

    /* Allocate O(1) Gated DeltaNet recurrent state + 3-tap Short Causal Conv1d state */
    if (m->lin_heads > 0 && m->lin_head_dim > 0) {
        size_t state_floats = (size_t)m->cfg.n_layers * (size_t)m->lin_heads * (size_t)m->lin_head_dim * (size_t)m->lin_head_dim;
        m->deltanet_bytes = state_floats * sizeof(float);
        m->deltanet_state = (float *)calloc(state_floats, sizeof(float));

        size_t qkv_ch = (2u * (size_t)m->lin_k_heads + (size_t)m->lin_heads) * (size_t)m->lin_head_dim;
        size_t conv_floats = (size_t)m->cfg.n_layers * 3u * qkv_ch;
        m->deltanet_conv_bytes = conv_floats * sizeof(float);
        m->deltanet_conv_state = (float *)calloc(conv_floats, sizeof(float));
        if (!m->deltanet_state || !m->deltanet_conv_state) {
            cheetah_qwen_close(m);
            return -1;
        }
    } else if (m->cfg.full_attn_interval > 1) {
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

    /* Zero-copy alias Q4_0 embed_tokens directly into mmap when available (~342 MB RAM saved on 7B!) */
    const kora4_tensor_entry_t *emb = find_kora4_tensor(m, "model.embed_tokens.weight");
    if (emb) {
        if ((emb->dtype == DTYPE_Q4_0 || emb->dtype == DTYPE_Q4_0_F16) && m->ring.mmap_base != NULL &&
            (size_t)emb->offset_4k + (size_t)emb->byte_len <= m->ring.mmap_size) {
            m->pinned_embed_q4 = (cheetah_block_q4_0_t *)(m->ring.mmap_base + emb->offset_4k);
            m->embed_f16 = (emb->dtype == DTYPE_Q4_0_F16);
            m->embed_aliased = true;
        } else {
            const void *eb = cheetah_direct_ring_read_extent(&m->ring, emb->offset_4k, (size_t)emb->byte_len, NULL);
            if (eb) {
                if (emb->dtype == DTYPE_Q4_0 || emb->dtype == DTYPE_Q4_0_F16) {
                    m->embed_f16 = (emb->dtype == DTYPE_Q4_0_F16);
                    m->pinned_embed_q4 = (cheetah_block_q4_0_t *)malloc((size_t)emb->byte_len);
                    if (m->pinned_embed_q4) memcpy(m->pinned_embed_q4, eb, (size_t)emb->byte_len);
                } else if (emb->dtype == DTYPE_F32) {
                    m->pinned_embed = (float *)calloc(vocab * hdim, sizeof(float));
                    if (m->pinned_embed) memcpy(m->pinned_embed, eb, vocab * hdim * sizeof(float));
                }
            }
        }
    }

    const kora4_tensor_entry_t *fnorm = find_kora4_tensor(m, "model.norm.weight");
    if (fnorm && fnorm->dtype == DTYPE_F32) {
        const void *nb = cheetah_direct_ring_read_extent(&m->ring, fnorm->offset_4k, (size_t)fnorm->byte_len, NULL);
        if (nb) memcpy(m->pinned_norm, nb, hdim * sizeof(float));
    }

    const kora4_tensor_entry_t *lmh = find_kora4_tensor(m, "lm_head.weight");
    if (lmh && (lmh->dtype == DTYPE_Q4_0 || lmh->dtype == DTYPE_Q4_0_F16)) {
        m->lm_head_f16 = (lmh->dtype == DTYPE_Q4_0_F16);
        if (m->ring.mmap_base != NULL &&
            (size_t)lmh->offset_4k + (size_t)lmh->byte_len <= m->ring.mmap_size) {
            m->pinned_lm_head = (cheetah_block_q4_0_t *)(m->ring.mmap_base + lmh->offset_4k);
            m->lm_head_aliased = true;
        } else {
            m->pinned_lm_head = (cheetah_block_q4_0_t *)malloc((size_t)lmh->byte_len);
            const void *lb = cheetah_direct_ring_read_extent(&m->ring, lmh->offset_4k, (size_t)lmh->byte_len, NULL);
            if (m->pinned_lm_head && lb) memcpy(m->pinned_lm_head, lb, (size_t)lmh->byte_len);
        }
    } else if (m->pinned_embed_q4 && ((m->cfg.arch_flags & QWEN_FLAG_TIE_EMBED) != 0 || !lmh)) {
        /* tie_word_embeddings: alias lm_head directly to Q4_0 embed_tokens with 0 extra bytes! */
        m->pinned_lm_head = m->pinned_embed_q4;
        m->lm_head_f16 = m->embed_f16;
        m->lm_head_aliased = true;
    }

    m->ready = true;
#ifdef __APPLE__
    if (m->ring.mmap_base && !getenv("KORA_NO_METAL")) {
        cheetah_metal_prepare_model(m);
    }
#endif
    return 0;
}

void cheetah_qwen_close(cheetah_qwen_model_t *m) {
    if (!m) return;
#ifdef __APPLE__
    cheetah_metal_shutdown();
#endif
    cheetah_direct_ring_close(&m->ring);
    cheetah_q8_kv_arena_free(&m->kv);
    free(m->deltanet_state);
    free(m->deltanet_conv_state);
    free(m->entries);
    free(m->pinned_embed);
    if (!m->embed_aliased) {
        free(m->pinned_embed_q4);
    }
    free(m->pinned_norm);
    if (!m->lm_head_aliased) {
        free(m->pinned_lm_head);
    }
    free(m->keep_ids);
    free(m->sys_cache_ids);
    free(m->sys_k_q8);
    free(m->sys_v_q8);
    free(m->sys_k_scale);
    free(m->sys_v_scale);
    free(m->sys_deltanet_state);
    free(m->sys_deltanet_conv);
    expert_lru_free(m);
    memset(m, 0, sizeof(*m));
}

static bool is_cjk_cp(uint32_t cp) {
    return (cp >= 0x2E80u && cp <= 0x9FFFu) || (cp >= 0xAC00u && cp <= 0xD7AFu) ||
           (cp >= 0xF900u && cp <= 0xFAFFu) || (cp >= 0xFF00u && cp <= 0xFFEFu) ||
           (cp >= 0x0600u && cp <= 0x06FFu) || (cp >= 0x0E00u && cp <= 0x0E7Fu) ||
           (cp >= 0x20000u && cp <= 0x2FFFFu);
}

static bool token_is_cjk(const char *s, size_t len) {
    const unsigned char *p = (const unsigned char *)s, *end = p + len;
    while (p < end) {
        uint32_t cp; int n;
        if (*p < 0x80u) { p++; continue; }
        if ((*p & 0xE0u) == 0xC0u) { cp = *p & 0x1Fu; n = 1; }
        else if ((*p & 0xF0u) == 0xE0u) { cp = *p & 0x0Fu; n = 2; }
        else if ((*p & 0xF8u) == 0xF0u) { cp = *p & 0x07u; n = 3; }
        else return false;
        for (int i = 1; i <= n; i++) {
            if (p + i >= end || (p[i] & 0xC0u) != 0x80u) return false;
            cp = (cp << 6) | (p[i] & 0x3Fu);
        }
        if (is_cjk_cp(cp)) return true;
        p += n + 1;
    }
    return false;
}

void cheetah_qwen_build_vocab_mask(cheetah_qwen_model_t *m, const cheetah_bpe_t *bpe) {
    if (!m || !bpe || m->keep_ids) return;
    size_t V = m->cfg.vocab_size;
    m->keep_ids = (uint32_t *)malloc(V * sizeof(uint32_t));
    if (!m->keep_ids) return;
    char buf[256];
    size_t n = 0;
    for (size_t id = 0; id < V; id++) {
        bool keep = true;
        if (id < bpe->vocab_size && bpe->tokens[id]) {
            uint32_t one = (uint32_t)id;
            size_t len = cheetah_bpe_decode(bpe, &one, 1, buf, sizeof(buf));
            keep = !token_is_cjk(buf, len);
        }
        if (keep) m->keep_ids[n++] = (uint32_t)id;
    }
    m->n_keep = n;
    if (getenv("KORA_DEBUG")) fprintf(stderr, "[vocab-mask] keep=%zu / %zu\n", n, V);
}

/* lm_head over the RU/EN/Code subset only; skipped rows stay at -inf and their pages are never loaded */
static void lm_head_masked(cheetah_qwen_model_t *m, const float *xn, float *out_logits, cheetah_pager_stats_t *st) {
    size_t V = m->cfg.vocab_size, H = m->cfg.hidden_dim, bpr = H / CHEETAH_Q4_BLOCK;
    const kora4_tensor_entry_t *ent = find_kora4_tensor(m, "lm_head.weight");
    const void *w = m->pinned_lm_head;
    cheetah_dtype_t dt = m->lm_head_f16 ? DTYPE_Q4_0_F16 : DTYPE_Q4_0;
    if (!w && ent) {
        w = cheetah_direct_ring_read_extent(&m->ring, ent->offset_4k, (size_t)ent->byte_len, st);
        dt = (cheetah_dtype_t)ent->dtype;
    }
    if (!w) return;
    for (size_t v = 0; v < V; v++) out_logits[v] = -1e30f;
    for (size_t i = 0; i < m->n_keep; i++) {
        size_t id = m->keep_ids[i];
        out_logits[id] = (dt == DTYPE_Q3_NF)
            ? cheetah_dot_q3_nf_f32((const cheetah_block_q3_nf_t *)w + id * bpr, xn, H)
            : (dt == DTYPE_Q4_0_F16)
                ? cheetah_dot_q4_0_f16_nt_f32((const cheetah_block_q4_0_f16_t *)w + id * bpr, xn, H)
                : cheetah_dot_q4_0_nt_f32((const cheetah_block_q4_0_t *)w + id * bpr, xn, H);
    }
}

static int cmp_float_asc(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

/* Zero the weakest 50% of 32-wide SwiGLU blocks so Q3_NF down_proj skips them */
static void sparsify_swiglu_blocks(float *g, size_t F) {
    size_t nb = F / CHEETAH_Q4_BLOCK;
    float *mag = (float *)malloc(nb * sizeof(float) * 2);
    if (!mag) return;
    for (size_t b = 0; b < nb; b++) {
        float s = 0.0f;
        for (int j = 0; j < CHEETAH_Q4_BLOCK; j++) s += fabsf(g[b * CHEETAH_Q4_BLOCK + j]);
        mag[b] = mag[nb + b] = s;
    }
    qsort(mag + nb, nb, sizeof(float), cmp_float_asc);
    float thr = mag[nb + nb / 2];
    for (size_t b = 0; b < nb; b++) {
        if (mag[b] < thr) memset(g + b * CHEETAH_Q4_BLOCK, 0, CHEETAH_Q4_BLOCK * sizeof(float));
    }
    free(mag);
}

/* Exact Qwen3.5 GatedDeltaNet step for linear_attn layers */
static void qwen35_linear_attn_step(cheetah_qwen_model_t *m, uint32_t l, const float *xn, float *out,
                                    cheetah_pager_stats_t *st) {
    size_t H = m->cfg.hidden_dim;
    int nh = m->lin_heads, nkh = (m->lin_k_heads > 0 ? m->lin_k_heads : nh), hd = m->lin_head_dim;
    int kv_rep = (nkh > 0 && nh >= nkh) ? (nh / nkh) : 1;
    size_t kdim = (size_t)nkh * (size_t)hd;
    size_t vdim = (size_t)nh * (size_t)hd;
    size_t qkv_ch = 2u * kdim + vdim;

    float *qkv = (float *)calloc(qkv_ch, sizeof(float));
    float *z   = (float *)calloc(vdim, sizeof(float));
    float *a   = (float *)calloc((size_t)nh, sizeof(float));
    float *b   = (float *)calloc((size_t)nh, sizeof(float));
    float *vo  = (float *)calloc(vdim, sizeof(float));
    float *qh  = (float *)calloc((size_t)hd, sizeof(float));
    float *kh  = (float *)calloc((size_t)hd, sizeof(float));
    if (!qkv || !z || !a || !b || !vo || !qh || !kh) {
        free(qkv); free(z); free(a); free(b); free(vo); free(qh); free(kh);
        return;
    }

    char tname[128];
    snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.in_proj_qkv.weight", l);
    stream_linear(m, tname, xn, qkv, qkv_ch, H, st);
    snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.in_proj_z.weight", l);
    stream_linear(m, tname, xn, z, vdim, H, st);
    snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.in_proj_a.weight", l);
    stream_linear(m, tname, xn, a, (size_t)nh, H, st);
    snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.in_proj_b.weight", l);
    stream_linear(m, tname, xn, b, (size_t)nh, H, st);

    float *conv_hist = m->deltanet_conv_state + (size_t)l * 3u * qkv_ch;
    snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.conv1d.weight", l);
    const kora4_tensor_entry_t *ce = find_kora4_tensor(m, tname);
    const float *cw = (ce && ce->dtype == DTYPE_F32 && ce->byte_len >= qkv_ch * 4u * sizeof(float))
        ? (const float *)cheetah_direct_ring_read_extent(&m->ring, ce->offset_4k, (size_t)ce->byte_len, st) : NULL;
    cheetah_short_conv1d_silu_step(conv_hist, cw, qkv, qkv + vdim, qkv + vdim + kdim, vdim, kdim);

    snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.A_log", l);
    const kora4_tensor_entry_t *ae = find_kora4_tensor(m, tname);
    const float *A_log = ae ? (const float *)cheetah_direct_ring_read_extent(&m->ring, ae->offset_4k, (size_t)ae->byte_len, st) : NULL;
    snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.dt_bias", l);
    const kora4_tensor_entry_t *de = find_kora4_tensor(m, tname);
    const float *dt_bias = de ? (const float *)cheetah_direct_ring_read_extent(&m->ring, de->offset_4k, (size_t)de->byte_len, st) : NULL;

    float qscale = 1.0f / sqrtf((float)hd);
    size_t mat_sz = (size_t)hd * (size_t)hd;
    float *S_layer = m->deltanet_state + (size_t)l * (size_t)nh * mat_sz;

    for (int h = 0; h < nh; h++) {
        int kh_idx = h / kv_rep;
        const float *q_src = qkv + (size_t)kh_idx * (size_t)hd;
        const float *k_src = qkv + kdim + (size_t)kh_idx * (size_t)hd;
        const float *vh = qkv + 2u * kdim + (size_t)h * (size_t)hd;
        float *oh = vo + (size_t)h * (size_t)hd;
        float *S = S_layer + (size_t)h * mat_sz;

        float qn = 1.0f / sqrtf(cheetah_dot_f32(q_src, q_src, (size_t)hd) + 1e-6f);
        float kn = 1.0f / sqrtf(cheetah_dot_f32(k_src, k_src, (size_t)hd) + 1e-6f);
        for (int d = 0; d < hd; d++) { qh[d] = q_src[d] * qn * qscale; kh[d] = k_src[d] * kn; }

        float ax = a[h] + (dt_bias ? dt_bias[h] : 0.0f);
        float sp = (ax > 20.0f) ? ax : log1pf(expf(ax));
        float g = -(A_log ? expf(A_log[h]) : 1.0f) * sp;
        float alpha = expf(g);
        float beta = 1.0f / (1.0f + expf(-b[h]));

        for (int v_i = 0; v_i < hd; v_i++) {
            float *S_row = S + (size_t)v_i * (size_t)hd;
            float kv_mem = 0.0f;
            for (int k_i = 0; k_i < hd; k_i++) {
                S_row[k_i] *= alpha;
                kv_mem += S_row[k_i] * kh[k_i];
            }
            float delta = (vh[v_i] - kv_mem) * beta;
            float o_val = 0.0f;
            for (int k_i = 0; k_i < hd; k_i++) {
                float nv = S_row[k_i] + delta * kh[k_i];
                S_row[k_i] = nv;
                o_val += nv * qh[k_i];
            }
            oh[v_i] = o_val;
        }
    }

    snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.norm.weight", l);
    const kora4_tensor_entry_t *ne = find_kora4_tensor(m, tname);
    const float *nw = ne ? (const float *)cheetah_direct_ring_read_extent(&m->ring, ne->offset_4k, (size_t)ne->byte_len, st) : NULL;
    for (int h = 0; h < nh; h++) {
        cheetah_rmsnorm_ex(vo + (size_t)h * (size_t)hd, vo + (size_t)h * (size_t)hd, nw, (size_t)hd, m->cfg.rms_eps, false);
        for (int d = 0; d < hd; d++) {
            float zv = z[(size_t)h * (size_t)hd + (size_t)d];
            vo[(size_t)h * (size_t)hd + (size_t)d] *= zv / (1.0f + expf(-zv));
        }
    }

    snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.out_proj.weight", l);
    stream_linear(m, tname, vo, out, H, vdim, st);
    if (st) st->deltanet_steps++;

    free(qkv); free(z); free(a); free(b); free(vo); free(qh); free(kh);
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
#ifdef __APPLE__
    if (!allowed_tokens && (!(m->cfg.arch_flags & QWEN_FLAG_MTP) || m->cfg.mtp_heads == 0 || !find_kora4_tensor(m, "mtp.0.proj.weight")) &&
        cheetah_metal_forward_token(m, token_id, pos, out_logits)) {
        if (out_mtp_draft) *out_mtp_draft = UINT32_MAX;
        return 0;
    }
#endif
    size_t H = m->cfg.hidden_dim;
    size_t F = m->cfg.ffn_dim;
    int n_heads = (int)m->cfg.n_heads;
    int n_kv = (int)m->cfg.n_kv_heads;
    int head_dim = m->attn_head_dim > 0 ? m->attn_head_dim : (int)(H / (size_t)n_heads);
    int rotary_dim = m->rotary_dim > 0 ? m->rotary_dim : head_dim;
    size_t q_dim = (size_t)n_heads * (size_t)head_dim;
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
    float *q      = (float *)calloc(m->attn_output_gate ? (2u * q_dim) : q_dim, sizeof(float));
    float *q_gate = (float *)calloc(q_dim, sizeof(float));
    float *k      = (float *)calloc(kv_dim, sizeof(float));
    float *v      = (float *)calloc(kv_dim, sizeof(float));
    float *alpha  = (float *)calloc((size_t)n_heads, sizeof(float));
    float *beta   = (float *)calloc((size_t)n_heads, sizeof(float));
    float *att_o  = (float *)calloc(q_dim > H ? q_dim : H, sizeof(float));
    float *proj_o = (float *)calloc(q_dim > H ? q_dim : H, sizeof(float));
    float *gate   = (float *)calloc(F, sizeof(float));
    float *up     = (float *)calloc(F, sizeof(float));
    float *ffn_o  = (float *)calloc(H, sizeof(float));
    float *scores = (float *)calloc((size_t)(pos + 1), sizeof(float));
    float *k_tmp  = (float *)calloc((size_t)head_dim, sizeof(float));
    float *v_tmp  = (float *)calloc((size_t)head_dim, sizeof(float));

    if (m->pinned_embed_q4 && m->embed_f16) {
        dequant_embed_row_f16(m, token_id, x, H);
    } else if (m->pinned_embed_q4) {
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
        if (m->progress_cb) m->progress_cb(m->progress_ud, (int)l + 1, (int)m->cfg.n_layers);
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
        if (m->imatrix_xn) {
            float *ix = m->imatrix_xn + (size_t)l * H;
            for (size_t i = 0; i < H; i++) ix[i] += xn[i] * xn[i];
        }

        snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.in_proj_qkv.weight", l);
        if (m->lin_heads > 0 && find_kora4_tensor(m, tname) != NULL) {
            qwen35_linear_attn_step(m, l, xn, proj_o, st);
            for (size_t i = 0; i < H; i++) x[i] += proj_o[i];
        } else {
        /* 2. QKV Projections + Optional QKV Bias (Qwen 2.5 real checkpoints) */
        snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.q_proj.weight", l);
        if (m->attn_output_gate) {
            stream_linear(m, tname, xn, q, 2u * q_dim, H, st);
            for (int h = 0; h < n_heads; h++) {
                float *src = q + (size_t)h * 2u * (size_t)head_dim;
                memcpy(proj_o + (size_t)h * (size_t)head_dim, src, (size_t)head_dim * sizeof(float));
                memcpy(q_gate + (size_t)h * (size_t)head_dim, src + head_dim, (size_t)head_dim * sizeof(float));
            }
            memcpy(q, proj_o, q_dim * sizeof(float));
        } else {
            stream_linear(m, tname, xn, q, q_dim, H, st);
        }
        snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.q_proj.bias", l);
        add_bias_if_present(m, tname, q, q_dim, st);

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
            apply_rope_partial(q, k, n_heads, n_kv, head_dim, rotary_dim, pos, m->cfg.rope_theta);
            cheetah_q8_kv_store(&m->kv, (int)l, pos, k, v);

            memset(att_o, 0, q_dim * sizeof(float));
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
            if (m->attn_output_gate) {
                for (size_t i = 0; i < q_dim; i++) att_o[i] *= 1.0f / (1.0f + expf(-q_gate[i]));
            }
        }

        snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.o_proj.weight", l);
        stream_linear(m, tname, att_o, proj_o, H, q_dim, st);
        for (size_t i = 0; i < H; i++) x[i] += proj_o[i];
        }

        /* 5. Post-Attention RMSNorm */
        snprintf(tname, sizeof(tname), "model.layers.%u.post_attention_layernorm.weight", l);
        const kora4_tensor_entry_t *ln2 = find_kora4_tensor(m, tname);
        if (ln2) {
            const void *nw = cheetah_direct_ring_read_extent(&m->ring, ln2->offset_4k, (size_t)ln2->byte_len, st);
            if (nw) memcpy(norm_w, nw, H * sizeof(float));
        }
        cheetah_rmsnorm_ex(xn, x, norm_w, H, m->cfg.rms_eps, zc_norm);
        if (m->imatrix_xn) {
            float *ix = m->imatrix_xn + (size_t)l * H;
            for (size_t i = 0; i < H; i++) ix[i] += xn[i] * xn[i];
        }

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
            if (m->imatrix_ffn) {
                float *ifn = m->imatrix_ffn + (size_t)l * F;
                for (size_t i = 0; i < F; i++) ifn[i] += gate[i] * gate[i];
            }
            snprintf(tname, sizeof(tname), "model.layers.%u.mlp.down_proj.weight", l);
            const kora4_tensor_entry_t *dp = find_kora4_tensor(m, tname);
            if (dp && dp->dtype == DTYPE_Q3_NF && getenv("KORA_FFN_SPARSE")) sparsify_swiglu_blocks(gate, F);
            stream_linear(m, tname, gate, ffn_o, H, F, st);
            if (!m->ring.mmap_base && l + 1 < m->cfg.n_layers) {
                snprintf(tname, sizeof(tname), "model.layers.%u.input_layernorm.weight", l + 1);
                const kora4_tensor_entry_t *nln = find_kora4_tensor(m, tname);
                if (nln) cheetah_direct_ring_prefetch(&m->ring, nln->offset_4k, (size_t)nln->byte_len);
            }
            for (size_t i = 0; i < H; i++) x[i] += ffn_o[i];
        }
    }

    /* 7. Final RMSNorm + FSM-Sliced lm_head Projection */
    cheetah_rmsnorm_ex(xn, x, m->pinned_norm, H, m->cfg.rms_eps, zc_norm);
    size_t V = m->cfg.vocab_size;

    if (allowed_tokens && n_allowed > 0 && m->pinned_lm_head) {
        for (size_t v_idx = 0; v_idx < V; v_idx++) out_logits[v_idx] = -1e30f;
        for (size_t a_idx = 0; a_idx < n_allowed; a_idx++) {
            uint32_t tid = allowed_tokens[a_idx];
            if (tid < V) {
                out_logits[tid] = lm_dot_row(m, tid, xn, H);
            }
        }
    } else if (m->keep_ids) {
        lm_head_masked(m, xn, out_logits, st);
    } else if (m->pinned_lm_head) {
        lm_matvec(m, xn, out_logits, V, H);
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
                    float sc = lm_dot_row(m, tid, proj_o, H);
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

    if (m->imatrix_xn) m->imatrix_tokens++;
    free(x); free(xn); free(norm_w); free(qkn_w); free(q); free(q_gate); free(k); free(v);
    free(alpha); free(beta); free(att_o); free(proj_o); free(gate); free(up);
    free(ffn_o); free(scores); free(k_tmp); free(v_tmp);
    return 0;
}

static void qwen35_linear_attn_batch(cheetah_qwen_model_t *m, uint32_t l, const float *XN, float *out_buf,
                                     size_t n_tokens, cheetah_pager_stats_t *st) {
    size_t H = m->cfg.hidden_dim;
    int nh = m->lin_heads, nkh = (m->lin_k_heads > 0 ? m->lin_k_heads : nh), hd = m->lin_head_dim;
    int kv_rep = (nkh > 0 && nh >= nkh) ? (nh / nkh) : 1;
    size_t kdim = (size_t)nkh * (size_t)hd;
    size_t vdim = (size_t)nh * (size_t)hd;
    size_t qkv_ch = 2u * kdim + vdim;

    float *QKV = (float *)calloc(n_tokens * qkv_ch, sizeof(float));
    float *Z   = (float *)calloc(n_tokens * vdim, sizeof(float));
    float *A   = (float *)calloc(n_tokens * (size_t)nh, sizeof(float));
    float *B   = (float *)calloc(n_tokens * (size_t)nh, sizeof(float));
    float *VO  = (float *)calloc(n_tokens * vdim, sizeof(float));
    float *qh  = (float *)calloc((size_t)hd, sizeof(float));
    float *kh  = (float *)calloc((size_t)hd, sizeof(float));
    if (!QKV || !Z || !A || !B || !VO || !qh || !kh) {
        free(QKV); free(Z); free(A); free(B); free(VO); free(qh); free(kh);
        return;
    }

    char tname[128];
    snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.in_proj_qkv.weight", l);
    stream_linear_batch(m, tname, XN, QKV, n_tokens, qkv_ch, H, st);
    snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.in_proj_z.weight", l);
    stream_linear_batch(m, tname, XN, Z, n_tokens, vdim, H, st);
    snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.in_proj_a.weight", l);
    stream_linear_batch(m, tname, XN, A, n_tokens, (size_t)nh, H, st);
    snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.in_proj_b.weight", l);
    stream_linear_batch(m, tname, XN, B, n_tokens, (size_t)nh, H, st);

    float *conv_hist = m->deltanet_conv_state + (size_t)l * 3u * qkv_ch;
    snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.conv1d.weight", l);
    const kora4_tensor_entry_t *ce = find_kora4_tensor(m, tname);
    const float *cw = (ce && ce->dtype == DTYPE_F32 && ce->byte_len >= qkv_ch * 4u * sizeof(float))
        ? (const float *)cheetah_direct_ring_read_extent(&m->ring, ce->offset_4k, (size_t)ce->byte_len, st) : NULL;
    snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.A_log", l);
    const kora4_tensor_entry_t *ae = find_kora4_tensor(m, tname);
    const float *A_log = ae ? (const float *)cheetah_direct_ring_read_extent(&m->ring, ae->offset_4k, (size_t)ae->byte_len, st) : NULL;
    snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.dt_bias", l);
    const kora4_tensor_entry_t *de = find_kora4_tensor(m, tname);
    const float *dt_bias = de ? (const float *)cheetah_direct_ring_read_extent(&m->ring, de->offset_4k, (size_t)de->byte_len, st) : NULL;
    snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.norm.weight", l);
    const kora4_tensor_entry_t *ne = find_kora4_tensor(m, tname);
    const float *nw = ne ? (const float *)cheetah_direct_ring_read_extent(&m->ring, ne->offset_4k, (size_t)ne->byte_len, st) : NULL;

    float qscale = 1.0f / sqrtf((float)hd);
    size_t mat_sz = (size_t)hd * (size_t)hd;
    float *S_layer = m->deltanet_state + (size_t)l * (size_t)nh * mat_sz;

    for (size_t t = 0; t < n_tokens; t++) {
        float *qkv = QKV + t * qkv_ch;
        const float *z = Z + t * vdim;
        const float *a = A + t * (size_t)nh;
        const float *b = B + t * (size_t)nh;
        float *vo = VO + t * vdim;

        cheetah_short_conv1d_silu_step(conv_hist, cw, qkv, qkv + vdim, qkv + vdim + kdim, vdim, kdim);
        for (int h = 0; h < nh; h++) {
            int kh_idx = h / kv_rep;
            const float *q_src = qkv + (size_t)kh_idx * (size_t)hd;
            const float *k_src = qkv + kdim + (size_t)kh_idx * (size_t)hd;
            const float *vh = qkv + 2u * kdim + (size_t)h * (size_t)hd;
            float *oh = vo + (size_t)h * (size_t)hd;
            float *S = S_layer + (size_t)h * mat_sz;

            float qn = 1.0f / sqrtf(cheetah_dot_f32(q_src, q_src, (size_t)hd) + 1e-6f);
            float kn = 1.0f / sqrtf(cheetah_dot_f32(k_src, k_src, (size_t)hd) + 1e-6f);
            for (int d = 0; d < hd; d++) { qh[d] = q_src[d] * qn * qscale; kh[d] = k_src[d] * kn; }

            float ax = a[h] + (dt_bias ? dt_bias[h] : 0.0f);
            float sp = (ax > 20.0f) ? ax : log1pf(expf(ax));
            float g = -(A_log ? expf(A_log[h]) : 1.0f) * sp;
            float alpha = expf(g);
            float beta = 1.0f / (1.0f + expf(-b[h]));

            for (int v_i = 0; v_i < hd; v_i++) {
                float *S_row = S + (size_t)v_i * (size_t)hd;
                float kv_mem = 0.0f;
                for (int k_i = 0; k_i < hd; k_i++) { S_row[k_i] *= alpha; kv_mem += S_row[k_i] * kh[k_i]; }
                float delta = (vh[v_i] - kv_mem) * beta;
                float o_val = 0.0f;
                for (int k_i = 0; k_i < hd; k_i++) {
                    float nv = S_row[k_i] + delta * kh[k_i];
                    S_row[k_i] = nv;
                    o_val += nv * qh[k_i];
                }
                oh[v_i] = o_val;
            }
            cheetah_rmsnorm_ex(oh, oh, nw, (size_t)hd, m->cfg.rms_eps, false);
            for (int d = 0; d < hd; d++) {
                float zv = z[(size_t)h * (size_t)hd + (size_t)d];
                oh[d] *= zv / (1.0f + expf(-zv));
            }
        }
        if (st) st->deltanet_steps++;
    }

    snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.out_proj.weight", l);
    stream_linear_batch(m, tname, VO, out_buf, n_tokens, H, vdim, st);

    free(QKV); free(Z); free(A); free(B); free(VO); free(qh); free(kh);
}

/*
 * Batched Prompt Prefill (GEMM): streams each weight tensor ONCE from RAM/SSD across all
 * n_tokens prompt tokens simultaneously, cutting memory/disk bandwidth & TTFT by 4-8x!
 */
int cheetah_qwen_prefill_batch(cheetah_qwen_model_t *m, const uint32_t *token_ids, size_t n_tokens,
                               int start_pos, float *out_last_logits, uint32_t *out_mtp_draft,
                               cheetah_pager_stats_t *st) {
    if (!m || !m->ready || !token_ids || n_tokens == 0 || !out_last_logits) return -1;
    if (n_tokens == 1 || m->cfg.n_experts > 1 || (m->ring.mmap_base && !m->imatrix_xn && !getenv("KORA_NO_METAL"))) {
        /* Fallback to token-by-token for single token or sparse routed MoE */
        for (size_t t = 0; t < n_tokens; t++) {
            cheetah_qwen_forward_token(m, token_ids[t], start_pos + (int)t, NULL, 0,
                                       out_last_logits, out_mtp_draft, st);
        }
        return 0;
    }

    size_t H = m->cfg.hidden_dim;
    size_t F = m->cfg.ffn_dim;
    int n_heads = (int)m->cfg.n_heads;
    int n_kv = (int)m->cfg.n_kv_heads;
    int head_dim = m->attn_head_dim > 0 ? m->attn_head_dim : (int)(H / (size_t)n_heads);
    int rotary_dim = m->rotary_dim > 0 ? m->rotary_dim : head_dim;
    size_t q_dim = (size_t)n_heads * (size_t)head_dim;
    size_t kv_dim = (size_t)n_kv * (size_t)head_dim;
    int kv_mul = n_heads / n_kv;
    bool zc_norm = (m->cfg.arch_flags & QWEN_FLAG_ZERO_CENTER_NORM) != 0;
    bool use_qknorm = (m->cfg.arch_flags & QWEN_FLAG_QK_NORM) != 0;
    if (out_mtp_draft) *out_mtp_draft = UINT32_MAX;

    float *X      = (float *)calloc(n_tokens * H, sizeof(float));
    float *XN     = (float *)calloc(n_tokens * H, sizeof(float));
    float *norm_w = (float *)calloc(H, sizeof(float));
    float *qkn_w  = (float *)calloc((size_t)head_dim, sizeof(float));
    float *Q      = (float *)calloc(n_tokens * (m->attn_output_gate ? 2u * q_dim : q_dim), sizeof(float));
    float *Q_GATE = (float *)calloc(m->attn_output_gate ? (n_tokens * q_dim) : 1u, sizeof(float));
    float *K      = (float *)calloc(n_tokens * kv_dim, sizeof(float));
    float *V      = (float *)calloc(n_tokens * kv_dim, sizeof(float));
    float *ATT_O  = (float *)calloc(n_tokens * (q_dim > H ? q_dim : H), sizeof(float));
    float *PROJ_O = (float *)calloc(n_tokens * (q_dim > H ? q_dim : H), sizeof(float));
    float *GATE   = (float *)calloc(n_tokens * F, sizeof(float));
    float *UP     = (float *)calloc(n_tokens * F, sizeof(float));
    float *FFN_O  = (float *)calloc(n_tokens * H, sizeof(float));
    float *scores = (float *)calloc((size_t)(start_pos + (int)n_tokens + 1), sizeof(float));
    float *k_tmp  = (float *)calloc((size_t)head_dim, sizeof(float));
    float *v_tmp  = (float *)calloc((size_t)head_dim, sizeof(float));

    /* 0. Batch dequantize embeddings for all n_tokens */
    size_t bpr = H / CHEETAH_Q4_BLOCK;
    for (size_t t = 0; t < n_tokens; t++) {
        uint32_t tid = token_ids[t] < m->cfg.vocab_size ? token_ids[t] : 0;
        float *xt = X + t * H;
        if (m->pinned_embed_q4 && m->embed_f16) {
            dequant_embed_row_f16(m, tid, xt, H);
        } else if (m->pinned_embed_q4) {
            const cheetah_block_q4_0_t *row_q4 = m->pinned_embed_q4 + (size_t)tid * bpr;
            for (size_t b = 0; b < bpr; b++) {
                float *dst = xt + b * CHEETAH_Q4_BLOCK;
                for (int j = 0; j < 16; j++) {
                    dst[j]      = (float)((int)(row_q4[b].qs[j] & 0x0Fu) - 8) * row_q4[b].scale;
                    dst[j + 16] = (float)((int)(row_q4[b].qs[j] >> 4) - 8) * row_q4[b].scale;
                }
            }
        } else if (m->pinned_embed) {
            memcpy(xt, m->pinned_embed + (size_t)tid * H, H * sizeof(float));
        }
    }

    for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
        if (m->progress_cb) m->progress_cb(m->progress_ud, (int)l + 1, (int)m->cfg.n_layers);
        char tname[96];
        if ((l & 3u) == 0 && st && st->thermal_limit_mc > 0) {
            cheetah_thermal_pace(st->thermal_limit_mc, st);
        }

        snprintf(tname, sizeof(tname), "model.layers.%u.input_layernorm.weight", l);
        const kora4_tensor_entry_t *ln1 = find_kora4_tensor(m, tname);
        if (ln1) {
            const void *nw = cheetah_direct_ring_read_extent(&m->ring, ln1->offset_4k, (size_t)ln1->byte_len, st);
            if (nw) memcpy(norm_w, nw, H * sizeof(float));
        } else {
            for (size_t i = 0; i < H; i++) norm_w[i] = zc_norm ? 0.0f : 1.0f;
        }
        for (size_t t = 0; t < n_tokens; t++) {
            cheetah_rmsnorm_ex(XN + t * H, X + t * H, norm_w, H, m->cfg.rms_eps, zc_norm);
        }

        snprintf(tname, sizeof(tname), "model.layers.%u.linear_attn.in_proj_qkv.weight", l);
        if (m->lin_heads > 0 && find_kora4_tensor(m, tname) != NULL) {
            qwen35_linear_attn_batch(m, l, XN, PROJ_O, n_tokens, st);
            for (size_t i = 0; i < n_tokens * H; i++) X[i] += PROJ_O[i];
        } else {
        /* Stream Q, K, V matrices ONCE for all n_tokens! */
        snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.q_proj.weight", l);
        if (m->attn_output_gate) {
            stream_linear_batch(m, tname, XN, Q, n_tokens, 2u * q_dim, H, st);
            for (size_t t = 0; t < n_tokens; t++) {
                float *src_t = Q + t * 2u * q_dim;
                float *dst_q = PROJ_O + t * q_dim;
                float *dst_g = Q_GATE + t * q_dim;
                for (int h = 0; h < n_heads; h++) {
                    memcpy(dst_q + (size_t)h * (size_t)head_dim, src_t + (size_t)h * 2u * (size_t)head_dim, (size_t)head_dim * sizeof(float));
                    memcpy(dst_g + (size_t)h * (size_t)head_dim, src_t + ((size_t)h * 2u + 1u) * (size_t)head_dim, (size_t)head_dim * sizeof(float));
                }
            }
            memcpy(Q, PROJ_O, n_tokens * q_dim * sizeof(float));
        } else {
            stream_linear_batch(m, tname, XN, Q, n_tokens, q_dim, H, st);
        }
        snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.q_proj.bias", l);
        add_bias_batch_if_present(m, tname, Q, n_tokens, q_dim, st);

        snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.k_proj.weight", l);
        stream_linear_batch(m, tname, XN, K, n_tokens, kv_dim, H, st);
        snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.k_proj.bias", l);
        add_bias_batch_if_present(m, tname, K, n_tokens, kv_dim, st);

        snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.v_proj.weight", l);
        stream_linear_batch(m, tname, XN, V, n_tokens, kv_dim, H, st);
        snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.v_proj.bias", l);
        add_bias_batch_if_present(m, tname, V, n_tokens, kv_dim, st);

        if (use_qknorm) {
            snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.q_norm.weight", l);
            const kora4_tensor_entry_t *qn = find_kora4_tensor(m, tname);
            const void *qw = qn ? cheetah_direct_ring_read_extent(&m->ring, qn->offset_4k, (size_t)qn->byte_len, st) : NULL;
            if (qw) memcpy(qkn_w, qw, (size_t)head_dim * sizeof(float));
            for (size_t t = 0; t < n_tokens; t++) {
                cheetah_apply_qk_norm(Q + t * q_dim, n_heads, head_dim, qw ? qkn_w : NULL, m->cfg.rms_eps, qw ? zc_norm : false);
            }
            snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.k_norm.weight", l);
            const kora4_tensor_entry_t *kn = find_kora4_tensor(m, tname);
            const void *kw = kn ? cheetah_direct_ring_read_extent(&m->ring, kn->offset_4k, (size_t)kn->byte_len, st) : NULL;
            if (kw) memcpy(qkn_w, kw, (size_t)head_dim * sizeof(float));
            for (size_t t = 0; t < n_tokens; t++) {
                cheetah_apply_qk_norm(K + t * kv_dim, n_kv, head_dim, kw ? qkn_w : NULL, m->cfg.rms_eps, kw ? zc_norm : false);
            }
        }

        if (!is_full_attention_layer(&m->cfg, l) && m->deltanet_state && m->deltanet_conv_state) {
            size_t qkv_ch = H + 2u * kv_dim;
            float *conv_hist = m->deltanet_conv_state + (size_t)l * 3u * qkv_ch;
            size_t l_off = (size_t)l * (size_t)n_heads * (size_t)head_dim * (size_t)head_dim;
            for (size_t t = 0; t < n_tokens; t++) {
                cheetah_short_conv1d_silu_step(conv_hist, NULL, Q + t * H, K + t * kv_dim, V + t * kv_dim, H, kv_dim);
                cheetah_gated_deltanet_step(m->deltanet_state + l_off, Q + t * H, K + t * kv_dim, V + t * kv_dim,
                                            NULL, NULL, ATT_O + t * H, n_heads, n_kv, head_dim);
                if (st) st->deltanet_steps++;
            }
        } else {
            memset(ATT_O, 0, n_tokens * q_dim * sizeof(float));
            float inv_sqrt = 1.0f / sqrtf((float)head_dim);
            for (size_t t = 0; t < n_tokens; t++) {
                int pos = start_pos + (int)t;
                float *qt = Q + t * q_dim;
                float *kt = K + t * kv_dim;
                float *vt = V + t * kv_dim;
                float *ot = ATT_O + t * q_dim;
                apply_rope_partial(qt, kt, n_heads, n_kv, head_dim, rotary_dim, pos, m->cfg.rope_theta);
                cheetah_q8_kv_store(&m->kv, (int)l, pos, kt, vt);
                for (int h = 0; h < n_heads; h++) {
                    int kvh = h / kv_mul;
                    const float *qh = qt + h * head_dim;
                    float *oh = ot + h * head_dim;
                    for (int p = 0; p <= pos; p++) {
                        cheetah_q8_kv_load(&m->kv, (int)l, p, kvh, k_tmp, v_tmp);
                        scores[p] = cheetah_dot_f32(qh, k_tmp, (size_t)head_dim) * inv_sqrt;
                    }
                    softmax_inplace(scores, (size_t)(pos + 1));
                    for (int p = 0; p <= pos; p++) {
                        cheetah_q8_kv_load(&m->kv, (int)l, p, kvh, k_tmp, v_tmp);
                        float w = scores[p];
                        for (int d = 0; d < head_dim; d++) oh[d] += w * v_tmp[d];
                    }
                }
            }
            if (m->attn_output_gate) {
                for (size_t i = 0; i < n_tokens * q_dim; i++) ATT_O[i] *= 1.0f / (1.0f + expf(-Q_GATE[i]));
            }
        }

        snprintf(tname, sizeof(tname), "model.layers.%u.self_attn.o_proj.weight", l);
        stream_linear_batch(m, tname, ATT_O, PROJ_O, n_tokens, H, q_dim, st);
        for (size_t i = 0; i < n_tokens * H; i++) X[i] += PROJ_O[i];
        }

        snprintf(tname, sizeof(tname), "model.layers.%u.post_attention_layernorm.weight", l);
        const kora4_tensor_entry_t *ln2 = find_kora4_tensor(m, tname);
        if (ln2) {
            const void *nw = cheetah_direct_ring_read_extent(&m->ring, ln2->offset_4k, (size_t)ln2->byte_len, st);
            if (nw) memcpy(norm_w, nw, H * sizeof(float));
        }
        for (size_t t = 0; t < n_tokens; t++) {
            cheetah_rmsnorm_ex(XN + t * H, X + t * H, norm_w, H, m->cfg.rms_eps, zc_norm);
        }

        /* Stream FFN: Batched Token-to-Expert Grouping for MoE OR Dense SwiGLU */
        if (m->cfg.n_experts > 1 && m->cfg.top_k_experts > 0) {
            int ne = (int)m->cfg.n_experts;
            int tk = (int)m->cfg.top_k_experts;
            float *rlogits = (float *)calloc(n_tokens * (size_t)ne, sizeof(float));
            int *tok_exp = (int *)calloc(n_tokens * (size_t)tk, sizeof(int));
            float *tok_w = (float *)calloc(n_tokens * (size_t)tk, sizeof(float));
            size_t *grp_tok = (size_t *)calloc(n_tokens, sizeof(size_t));
            float *grp_w = (float *)calloc(n_tokens, sizeof(float));
            float *x_grp = (float *)malloc(n_tokens * H * sizeof(float));

            snprintf(tname, sizeof(tname), "model.layers.%u.mlp.gate.weight", l);
            stream_linear_batch(m, tname, XN, rlogits, n_tokens, (size_t)ne, H, st);
            for (size_t t = 0; t < n_tokens; t++) {
                cheetah_moe_select_topk(rlogits + t * (size_t)ne, ne, tk, tok_exp + t * (size_t)tk);
                for (int k = 0; k < tk; k++) {
                    tok_w[t * (size_t)tk + (size_t)k] = rlogits[t * (size_t)ne + (size_t)tok_exp[t * (size_t)tk + (size_t)k]];
                }
                softmax_inplace(tok_w + t * (size_t)tk, (size_t)tk);
            }

            /* Group all tokens routed to expert e so each expert weight is read ONCE per batch */
            for (int e = 0; e < ne; e++) {
                size_t cnt = 0;
                for (size_t t = 0; t < n_tokens; t++) {
                    for (int k = 0; k < tk; k++) {
                        if (tok_exp[t * (size_t)tk + (size_t)k] == e) {
                            grp_tok[cnt] = t;
                            grp_w[cnt] = tok_w[t * (size_t)tk + (size_t)k];
                            memcpy(x_grp + cnt * H, XN + t * H, H * sizeof(float));
                            cnt++;
                        }
                    }
                }
                if (cnt == 0) continue;
                snprintf(tname, sizeof(tname), "model.layers.%u.mlp.experts.%d.gate_proj.weight", l, e);
                stream_linear_batch(m, tname, x_grp, GATE, cnt, F, H, st);
                snprintf(tname, sizeof(tname), "model.layers.%u.mlp.experts.%d.up_proj.weight", l, e);
                stream_linear_batch(m, tname, x_grp, UP, cnt, F, H, st);
                for (size_t i = 0; i < cnt * F; i++) {
                    GATE[i] = (GATE[i] / (1.0f + expf(-GATE[i]))) * UP[i];
                }
                snprintf(tname, sizeof(tname), "model.layers.%u.mlp.experts.%d.down_proj.weight", l, e);
                stream_linear_batch(m, tname, GATE, FFN_O, cnt, H, F, st);
                for (size_t g = 0; g < cnt; g++) {
                    float w = grp_w[g];
                    float *xd = X + grp_tok[g] * H;
                    const float *fo = FFN_O + g * H;
                    for (size_t i = 0; i < H; i++) xd[i] += w * fo[i];
                }
            }

            if ((m->cfg.arch_flags & QWEN_FLAG_SHARED_EXPERT) != 0) {
                float *sg_logits = (float *)calloc(n_tokens, sizeof(float));
                snprintf(tname, sizeof(tname), "model.layers.%u.mlp.shared_expert_gate.weight", l);
                if (stream_linear_batch(m, tname, XN, sg_logits, n_tokens, 1, H, st) == 0) {
                    snprintf(tname, sizeof(tname), "model.layers.%u.mlp.shared_expert.gate_proj.weight", l);
                    stream_linear_batch(m, tname, XN, GATE, n_tokens, F, H, st);
                    snprintf(tname, sizeof(tname), "model.layers.%u.mlp.shared_expert.up_proj.weight", l);
                    stream_linear_batch(m, tname, XN, UP, n_tokens, F, H, st);
                    for (size_t i = 0; i < n_tokens * F; i++) {
                        GATE[i] = (GATE[i] / (1.0f + expf(-GATE[i]))) * UP[i];
                    }
                    snprintf(tname, sizeof(tname), "model.layers.%u.mlp.shared_expert.down_proj.weight", l);
                    stream_linear_batch(m, tname, GATE, FFN_O, n_tokens, H, F, st);
                    for (size_t t = 0; t < n_tokens; t++) {
                        float sw = 1.0f / (1.0f + expf(-sg_logits[t]));
                        float *xd = X + t * H;
                        const float *fo = FFN_O + t * H;
                        for (size_t i = 0; i < H; i++) xd[i] += sw * fo[i];
                    }
                }
                free(sg_logits);
            }
            free(rlogits); free(tok_exp); free(tok_w); free(grp_tok); free(grp_w); free(x_grp);
        } else {
            snprintf(tname, sizeof(tname), "model.layers.%u.mlp.gate_proj.weight", l);
            stream_linear_batch(m, tname, XN, GATE, n_tokens, F, H, st);
            snprintf(tname, sizeof(tname), "model.layers.%u.mlp.up_proj.weight", l);
            stream_linear_batch(m, tname, XN, UP, n_tokens, F, H, st);
            for (size_t i = 0; i < n_tokens * F; i++) {
                GATE[i] = (GATE[i] / (1.0f + expf(-GATE[i]))) * UP[i];
            }
            snprintf(tname, sizeof(tname), "model.layers.%u.mlp.down_proj.weight", l);
            stream_linear_batch(m, tname, GATE, FFN_O, n_tokens, H, F, st);
            for (size_t i = 0; i < n_tokens * H; i++) X[i] += FFN_O[i];
        }
    }

    /* Project only the final token's hidden state through lm_head (saves (n_tokens-1) * 152K projections!) */
    const float *last_x = X + (n_tokens - 1u) * H;
    float *last_xn = XN;
    cheetah_rmsnorm_ex(last_xn, last_x, m->pinned_norm, H, m->cfg.rms_eps, zc_norm);
    size_t V_sz = m->cfg.vocab_size;
    if (m->keep_ids) {
        lm_head_masked(m, last_xn, out_last_logits, st);
    } else if (m->pinned_lm_head) {
        lm_matvec(m, last_xn, out_last_logits, V_sz, H);
    } else {
        stream_linear(m, "lm_head.weight", last_xn, out_last_logits, V_sz, H, st);
    }

    free(X); free(XN); free(norm_w); free(qkn_w); free(Q); free(Q_GATE); free(K); free(V);
    free(ATT_O); free(PROJ_O); free(GATE); free(UP); free(FFN_O);
    free(scores); free(k_tmp); free(v_tmp);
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
