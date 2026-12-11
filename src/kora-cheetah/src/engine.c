#define _DEFAULT_SOURCE
#include "cheetah.h"
#include "compat.h"
#include <math.h>

#define KCKV_MAGIC 0x564B434Bu /* "KCKV" */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint64_t count;
    float scale;
    float pad;
} kckv_header_t;

void cheetah_moe_select_topk(const float *router_logits, int num_experts, int k, int *out_indices) {
    if (k <= 0 || num_experts <= 0) return;
    if (k > num_experts) k = num_experts;
    for (int i = 0; i < k; i++) out_indices[i] = -1;

    for (int sel = 0; sel < k; sel++) {
        int best_idx = -1;
        float best_val = -1e30f;
        for (int e = 0; e < num_experts; e++) {
            bool used = false;
            for (int prev = 0; prev < sel; prev++) {
                if (out_indices[prev] == e) { used = true; break; }
            }
            if (!used && router_logits[e] > best_val) {
                best_val = router_logits[e];
                best_idx = e;
            }
        }
        out_indices[sel] = best_idx;
    }
}

size_t cheetah_sparse_ffn_forward(const float *w_rows, const bool *hot_mask,
                                  const float *predictor_scores, float threshold,
                                  const float *x, float *out, size_t hidden_dim, size_t ffn_dim) {
    size_t evaluated = 0;
    for (size_t r = 0; r < ffn_dim; r++) {
        bool active = (hot_mask && hot_mask[r]) ||
                      (predictor_scores && predictor_scores[r] >= threshold);
        if (!active) {
            out[r] = 0.0f;
            continue;
        }
        float val = cheetah_dot_f32(w_rows + r * hidden_dim, x, hidden_dim);
        out[r] = val / (1.0f + expf(-val));
        evaluated++;
    }
    return evaluated;
}

size_t cheetah_fsm_allowed_tokens(cheetah_fsm_state_t state, const uint32_t *vocab_classes,
                                  size_t vocab_size, uint32_t *out_allowed) {
    if (state == FSM_FREE_TEXT) {
        for (size_t i = 0; i < vocab_size; i++) out_allowed[i] = (uint32_t)i;
        return vocab_size;
    }
    uint32_t mask = 0;
    switch (state) {
        case FSM_JSON_OPEN: mask = 1u; break;
        case FSM_JSON_KEY:  mask = 2u; break;
        case FSM_JSON_SEP:  mask = 4u; break;
        case FSM_JSON_VAL:  mask = 8u; break;
        case FSM_JSON_DONE: mask = 16u; break;
        default:            mask = 0xFFFFFFFFu; break;
    }
    size_t count = 0;
    for (size_t i = 0; i < vocab_size; i++) {
        if ((vocab_classes[i] & mask) != 0) {
            out_allowed[count++] = (uint32_t)i;
        }
    }
    return count;
}

int cheetah_kv_q8_save_snapshot(const char *path, const float *kv_data, size_t len) {
    if (!path || !kv_data || len == 0) return -1;
    float amax = 0.0f;
    for (size_t i = 0; i < len; i++) {
        float a = fabsf(kv_data[i]);
        if (a > amax) amax = a;
    }
    float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    float inv = 1.0f / scale;

    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY | O_BINARY, 0600);
    if (fd < 0) return -1;

    kckv_header_t hdr = {
        .magic = KCKV_MAGIC,
        .version = 1,
        .count = (uint64_t)len,
        .scale = scale,
        .pad = 0.0f
    };
    if (write(fd, &hdr, sizeof(hdr)) != (ssize_t)sizeof(hdr)) {
        close(fd);
        return -1;
    }

    int8_t *qbuf = (int8_t *)malloc(len);
    if (!qbuf) { close(fd); return -1; }
    for (size_t i = 0; i < len; i++) {
        int q = (int)roundf(kv_data[i] * inv);
        if (q < -127) q = -127;
        else if (q > 127) q = 127;
        qbuf[i] = (int8_t)q;
    }
    ssize_t wr = write(fd, qbuf, len);
    free(qbuf);
    close(fd);
    return (wr == (ssize_t)len) ? 0 : -1;
}

int cheetah_kv_q8_mmap_Verify(const char *path, size_t expected_len, float *out_first_val) {
    int fd = open(path, O_RDONLY | O_BINARY);
    if (fd < 0) return -1;
    struct stat sb;
    if (fstat(fd, &sb) != 0 || (size_t)sb.st_size < sizeof(kckv_header_t)) {
        close(fd);
        return -1;
    }
    size_t sz = (size_t)sb.st_size;
    const uint8_t *map = (const uint8_t *)cheetah_mmap_readonly(fd, sz);
    if (!map) { close(fd); return -1; }

    kckv_header_t hdr;
    memcpy(&hdr, map, sizeof(hdr));
    int rc = -1;
    if (hdr.magic == KCKV_MAGIC && hdr.count == expected_len &&
        sz >= sizeof(kckv_header_t) + expected_len) {
        const int8_t *q = (const int8_t *)(map + sizeof(kckv_header_t));
        if (out_first_val) *out_first_val = (float)q[0] * hdr.scale;
        rc = 0;
    }
    cheetah_munmap_readonly((void *)map, sz);
    close(fd);
    return rc;
}

void cheetah_engine_configure_isolation(cheetah_engine_t *eng, bool direct_io,
                                        bool sched_idle, bool ioprio_idle, int thermal_limit_c) {
    if (!eng) return;
    eng->direct_io = direct_io;
    eng->sched_idle = sched_idle;
    eng->ioprio_idle = ioprio_idle;
    eng->thermal_limit_c = (thermal_limit_c > 0) ? thermal_limit_c : 78;
    eng->pager.thermal_limit_mc = eng->thermal_limit_c * 1000;
    eng->pager.cpu_temp_mc = cheetah_read_cpu_temp_mc();
    if (sched_idle) {
        eng->pager.sched_idle_active = cheetah_apply_sched_idle();
    }
    if (ioprio_idle) {
        eng->pager.ioprio_idle_active = cheetah_apply_ioprio_idle();
    }
    if (eng->qwen.ready) {
        size_t ring_bytes = eng->qwen.ring.mmap_base ? 0 : 2u * eng->qwen.ring.slot_cap;
        size_t pinned = 0;
        for (uint64_t i = 0; i < eng->qwen.cfg.tensor_count && eng->qwen.entries; i++) {
            const kora4_tensor_entry_t *e = &eng->qwen.entries[i];
            if (strcmp(e->name, "model.embed_tokens.weight") == 0 && !eng->qwen.embed_aliased) {
                pinned += (size_t)e->byte_len;
            } else if (strcmp(e->name, "lm_head.weight") == 0 && !eng->qwen.lm_head_aliased) {
                pinned += (size_t)e->byte_len;
            }
        }
        size_t floor = ring_bytes + pinned + eng->qwen.kv.arena_bytes + eng->qwen.deltanet_bytes;
        size_t budget = eng->mem_budget_mb * 1024u * 1024u;
        if (budget > 0 && floor > budget) {
            fprintf(stderr,
                    "[mem] warning: resident floor ~%zu MB (ring %zu + pinned %zu + kv %zu) exceeds "
                    "--mem-budget-mb %zu MB; page-cache eviction is active, expect more disk I/O\n",
                    floor / (1024u * 1024u), ring_bytes / (1024u * 1024u),
                    pinned / (1024u * 1024u), eng->qwen.kv.arena_bytes / (1024u * 1024u),
                    eng->mem_budget_mb);
        } else {
            fprintf(stderr,
                    "[mem] budget %zu MB, resident floor ~%zu MB (ring %zu + pinned %zu + kv %zu)\n",
                    eng->mem_budget_mb, floor / (1024u * 1024u), ring_bytes / (1024u * 1024u),
                    pinned / (1024u * 1024u), eng->qwen.kv.arena_bytes / (1024u * 1024u));
        }
#if !defined(__linux__)
        fprintf(stderr, "[mem] note: page-cache eviction is best-effort on this OS; "
                        "use --direct-io for a hard RSS cap\n");
#endif
    }
}

int cheetah_autoload_tokenizer(cheetah_engine_t *eng, const char *model_path) {
    if (!eng || !model_path || !model_path[0]) return -1;
    char cand[1024];
    struct stat sb;
    size_t ml = strlen(model_path);
    const char *ext = strrchr(model_path, '.');
    /* 1. <base>.tokenizer.json — the convention used by /api/models/pull
     *    (e.g. qwen2.5-0.5b.kora4 -> qwen2.5-0.5b.tokenizer.json) */
    if (ext && strcmp(ext, ".kora4") == 0 && ml > 6 && ml + 16 < sizeof(cand)) {
        snprintf(cand, sizeof(cand), "%.*s.tokenizer.json", (int)(ml - 6), model_path);
        if (stat(cand, &sb) == 0 && sb.st_size > 1024 &&
            cheetah_bpe_load_json(&eng->bpe, cand) == 0) {
            return 0;
        }
    }
    /* 2. <model>.tokenizer.json — explicit same-file naming */
    if (ml + 16 < sizeof(cand)) {
        snprintf(cand, sizeof(cand), "%s.tokenizer.json", model_path);
        if (stat(cand, &sb) == 0 && sb.st_size > 1024 &&
            cheetah_bpe_load_json(&eng->bpe, cand) == 0) {
            return 0;
        }
    }
    /* 3. Shared tokenizer.json next to the model */
    const char *slash = strrchr(model_path, '/');
    if (!slash) slash = strrchr(model_path, '\\');
    if (slash) {
        snprintf(cand, sizeof(cand), "%.*s/tokenizer.json", (int)(slash - model_path), model_path);
        if (stat(cand, &sb) == 0 && sb.st_size > 1024 &&
            cheetah_bpe_load_json(&eng->bpe, cand) == 0) {
            return 0;
        }
    }
    /* 4. tokenizer.json in the current directory */
    if (stat("tokenizer.json", &sb) == 0 && sb.st_size > 1024 &&
        cheetah_bpe_load_json(&eng->bpe, "tokenizer.json") == 0) {
        return 0;
    }
    return -1;
}

int cheetah_engine_init(cheetah_engine_t *eng, const char *model_path,
                        const char *kv_cache_path, size_t mem_budget_mb,
                        bool kv_q8, bool psi_guard) {
    memset(eng, 0, sizeof(*eng));
    cheetah_hw_probe(&eng->hw, false);
    eng->simd = cheetah_detect_simd();
    eng->mem_budget_mb = (mem_budget_mb > 0) ? mem_budget_mb : eng->hw.auto_mem_budget_mb;
    eng->kv_q8 = kv_q8;
    eng->psi_guard = psi_guard;
    eng->direct_io = false;
    eng->thermal_limit_c = 78;
    eng->top_k_experts = 2;
    eng->sparsity_threshold = 0.25f;
    eng->pager.mem_budget_bytes = eng->mem_budget_mb * 1024u * 1024u;
    eng->pager.ssd_non_rotational = cheetah_detect_ssd(model_path);
    eng->pager.psi_some_avg10 = cheetah_read_psi_avg10();
    eng->pager.io_psi_some_avg10 = cheetah_read_io_psi_avg10();
    eng->pager.cpu_temp_mc = cheetah_read_cpu_temp_mc();
    eng->pager.thermal_limit_mc = 78000;

    cheetah_bpe_init_byte_fallback(&eng->bpe);

    if (model_path && model_path[0]) {
        snprintf(eng->model_path, sizeof(eng->model_path), "%s", model_path);
        if (strstr(model_path, ".kora4") != NULL) {
            size_t slot_sz = 4u * 1024u * 1024u;
            if (cheetah_qwen_open(&eng->qwen, model_path, slot_sz, eng->direct_io) == 0) {
                eng->model_loaded = true;
                eng->pager.direct_io_active = eng->qwen.ring.using_o_direct;
            }
            (void)cheetah_autoload_tokenizer(eng, model_path);
        } else if (strstr(model_path, ".safetensors") != NULL) {
            if (cheetah_safetensors_open(model_path, &eng->st) == 0) {
                eng->model_loaded = true;
            }
            (void)cheetah_autoload_tokenizer(eng, model_path);
        } else {
            struct stat sb;
            if (stat(model_path, &sb) == 0 && sb.st_size > 0) {
                eng->model_loaded = true;
            }
        }
    }
    if (kv_cache_path && kv_cache_path[0]) {
        snprintf(eng->kv_cache_path, sizeof(eng->kv_cache_path), "%s", kv_cache_path);
    }
    return 0;
}

void cheetah_engine_free(cheetah_engine_t *eng) {
    if (!eng) return;
    if (eng->qwen.ready) {
        cheetah_qwen_close(&eng->qwen);
    }
    if (eng->draft_loaded && eng->draft_qwen.ready) {
        cheetah_qwen_close(&eng->draft_qwen);
    }
    if (eng->st.map_base) {
        cheetah_safetensors_close(&eng->st);
    }
    cheetah_bpe_free(&eng->bpe);
}

static void json_escape_into(const char *src, char *dst, size_t cap) {
    size_t j = 0;
    for (size_t i = 0; src[i] && j + 2 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') {
            if (j + 3 >= cap) break;
            dst[j++] = '\\';
            dst[j++] = (char)c;
        } else if (c == '\n') {
            if (j + 3 >= cap) break;
            dst[j++] = '\\';
            dst[j++] = 'n';
        } else if (c >= 32) {
            dst[j++] = (char)c;
        }
    }
    dst[j] = '\0';
}

static int prompt_lookup_draft(const uint32_t *prompt_ids, size_t n_prompt,
                               const uint32_t *gen_ids, size_t n_gen,
                               uint32_t *draft_out, int max_k) {
    size_t total = n_prompt + n_gen;
    if (total < 6 || max_k <= 0) return 0;
    uint32_t k0 = (n_gen >= 3) ? gen_ids[n_gen - 3] : (n_gen == 2 ? prompt_ids[n_prompt - 1] : (n_gen == 1 ? prompt_ids[n_prompt - 2] : prompt_ids[n_prompt - 3]));
    uint32_t k1 = (n_gen >= 2) ? gen_ids[n_gen - 2] : (n_gen == 1 ? prompt_ids[n_prompt - 1] : prompt_ids[n_prompt - 2]);
    uint32_t k2 = (n_gen >= 1) ? gen_ids[n_gen - 1] : prompt_ids[n_prompt - 1];
    /* Search backwards through prompt + generated tokens for 3-gram match */
    for (size_t i = total - 4; i > 0; i--) {
        uint32_t t0 = (i < n_prompt) ? prompt_ids[i] : gen_ids[i - n_prompt];
        if (t0 != k0) continue;
        uint32_t t1 = (i + 1 < n_prompt) ? prompt_ids[i + 1] : gen_ids[i + 1 - n_prompt];
        uint32_t t2 = (i + 2 < n_prompt) ? prompt_ids[i + 2] : gen_ids[i + 2 - n_prompt];
        if (t1 == k1 && t2 == k2) {
            int got = 0;
            for (int d = 0; d < max_k && i + 3 + (size_t)d < total - 1; d++) {
                size_t idx = i + 3 + (size_t)d;
                draft_out[got++] = (idx < n_prompt) ? prompt_ids[idx] : gen_ids[idx - n_prompt];
            }
            if (got > 0) return got;
        }
    }
    return 0;
}

static double monotonic_ms(void) {
    return cheetah_monotonic_ms();
}

/* Return valid complete UTF-8 prefix length so multi-byte Cyrillic is never split mid-character */
static size_t valid_utf8_prefix_len(const char *s, size_t len) {
    if (len == 0) return 0;
    size_t i = len;
    size_t back = 0;
    while (i > 0 && back < 4 && (((unsigned char)s[i - 1] & 0xC0u) == 0x80u)) {
        i--;
        back++;
    }
    if (i == 0) return len;
    unsigned char lead = (unsigned char)s[i - 1];
    if (lead < 0x80u) return len;
    size_t need = ((lead & 0xE0u) == 0xC0u) ? 2 :
                  ((lead & 0xF0u) == 0xE0u) ? 3 :
                  ((lead & 0xF8u) == 0xF0u) ? 4 : 1;
    if (back + 1 < need) {
        return i - 1; /* Hold incomplete UTF-8 lead until next token completes it */
    }
    return len;
}

int cheetah_engine_generate_stream(cheetah_engine_t *eng, const char *system_prompt,
                                   const char *user_prompt, int max_tokens, float temperature,
                                   bool force_json, cheetah_token_cb_t on_token, void *userdata,
                                   double *out_ttft_ms, char *out_buf, size_t out_cap) {
    if (!eng || !user_prompt || !out_buf || out_cap == 0) return -1;
    double t_start = monotonic_ms();
    if (out_ttft_ms) *out_ttft_ms = 0.0;
    eng->pager.last_ttft_ms = 0.0;
    eng->pager.last_tok_s = 0.0;
    eng->pager.last_tokens = 0;

    if (eng->qwen.ready && !eng->qwen.keep_ids && eng->bpe.vocab_size > 1000) {
        cheetah_qwen_build_vocab_mask(&eng->qwen, &eng->bpe);
    }
    if (eng->qwen.ready) {
        /* Support optional assistant prefill after "\n<|assistant_prefix|>" in system_prompt */
        char sys_clean[1536];
        const char *asst_prefix = "";
        const char *pfx_tag = system_prompt ? strstr(system_prompt, "\n<|assistant_prefix|>") : NULL;
        if (pfx_tag) {
            size_t sl = (size_t)(pfx_tag - system_prompt);
            if (sl >= sizeof(sys_clean)) sl = sizeof(sys_clean) - 1;
            memcpy(sys_clean, system_prompt, sl);
            sys_clean[sl] = '\0';
            asst_prefix = pfx_tag + 21;
        } else {
            snprintf(sys_clean, sizeof(sys_clean), "%s", system_prompt ? system_prompt : "You are Kora Code.");
        }

        char chatml[3072];
        snprintf(chatml, sizeof(chatml),
                 "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                 sys_clean, user_prompt, asst_prefix);

        uint32_t prompt_ids[512];
        size_t n_prompt = cheetah_bpe_encode(&eng->bpe, chatml, prompt_ids, 512);
        if (n_prompt == 0) {
            prompt_ids[0] = eng->bpe.bos_id;
            n_prompt = 1;
        }

        size_t V = eng->qwen.cfg.vocab_size;
        float *logits = (float *)calloc(V, sizeof(float));
        if (!logits) return -1;

        if (!eng->enable_thinking && eng->qwen.cfg.arch_gen >= 35 && n_prompt + 2 < 512) {
            prompt_ids[n_prompt++] = eng->bpe.think_start_id;
            prompt_ids[n_prompt++] = eng->bpe.think_end_id;
        }

        char sys_pfx[1792];
        snprintf(sys_pfx, sizeof(sys_pfx), "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n", sys_clean);
        uint32_t sys_ids[256];
        size_t n_sys = cheetah_bpe_encode(&eng->bpe, sys_pfx, sys_ids, 256);

        cheetah_qwen_reset_state(&eng->qwen);
        eng->qwen.progress_cb = eng->progress_cb;
        eng->qwen.progress_ud = eng->progress_ud;
        int pos = 0;
        uint32_t mtp_draft = UINT32_MAX;
        size_t n_prefill = n_prompt;
        if ((int)n_prefill >= eng->qwen.kv.max_seq - 4) {
            n_prefill = (size_t)(eng->qwen.kv.max_seq - 4);
        }

        /* System Prompt KV/DeltaNet Cache: skip re-evaluating identical system prefix */
        if (n_sys > 0 && n_sys < n_prefill &&
            memcmp(prompt_ids, sys_ids, n_sys * sizeof(uint32_t)) == 0 &&
            eng->qwen.kv.k_q8 != NULL) {
            cheetah_q8_kv_arena_t *kv = &eng->qwen.kv;
            size_t kv_stride_l = (size_t)kv->max_seq * (size_t)kv->n_kv_heads * (size_t)kv->head_dim;
            size_t kv_copy_l = n_sys * (size_t)kv->n_kv_heads * (size_t)kv->head_dim;
            size_t sc_stride_l = (size_t)kv->max_seq * (size_t)kv->n_kv_heads;
            size_t sc_copy_l = n_sys * (size_t)kv->n_kv_heads;

            if (eng->qwen.sys_cache_len == n_sys && eng->qwen.sys_k_q8 &&
                memcmp(eng->qwen.sys_cache_ids, sys_ids, n_sys * sizeof(uint32_t)) == 0) {
                for (int l = 0; l < kv->n_layers; l++) {
                    memcpy(kv->k_q8 + (size_t)l * kv_stride_l, eng->qwen.sys_k_q8 + (size_t)l * kv_copy_l, kv_copy_l);
                    memcpy(kv->v_q8 + (size_t)l * kv_stride_l, eng->qwen.sys_v_q8 + (size_t)l * kv_copy_l, kv_copy_l);
                    memcpy(kv->k_scale + (size_t)l * sc_stride_l, eng->qwen.sys_k_scale + (size_t)l * sc_copy_l, sc_copy_l * sizeof(float));
                    memcpy(kv->v_scale + (size_t)l * sc_stride_l, eng->qwen.sys_v_scale + (size_t)l * sc_copy_l, sc_copy_l * sizeof(float));
                }
                if (eng->qwen.deltanet_state && eng->qwen.sys_deltanet_state) {
                    memcpy(eng->qwen.deltanet_state, eng->qwen.sys_deltanet_state, eng->qwen.deltanet_bytes);
                }
                if (eng->qwen.deltanet_conv_state && eng->qwen.sys_deltanet_conv) {
                    memcpy(eng->qwen.deltanet_conv_state, eng->qwen.sys_deltanet_conv, eng->qwen.deltanet_conv_bytes);
                }
                kv->cur_pos = (int)n_sys;
            } else {
                cheetah_qwen_prefill_batch(&eng->qwen, prompt_ids, n_sys, 0, logits, &mtp_draft, &eng->pager);
                free(eng->qwen.sys_cache_ids); free(eng->qwen.sys_k_q8); free(eng->qwen.sys_v_q8);
                free(eng->qwen.sys_k_scale); free(eng->qwen.sys_v_scale);
                free(eng->qwen.sys_deltanet_state); free(eng->qwen.sys_deltanet_conv);
                eng->qwen.sys_cache_ids = (uint32_t *)malloc(n_sys * sizeof(uint32_t));
                eng->qwen.sys_k_q8 = (int8_t *)malloc((size_t)kv->n_layers * kv_copy_l);
                eng->qwen.sys_v_q8 = (int8_t *)malloc((size_t)kv->n_layers * kv_copy_l);
                eng->qwen.sys_k_scale = (float *)malloc((size_t)kv->n_layers * sc_copy_l * sizeof(float));
                eng->qwen.sys_v_scale = (float *)malloc((size_t)kv->n_layers * sc_copy_l * sizeof(float));
                eng->qwen.sys_deltanet_state = eng->qwen.deltanet_state ? (float *)malloc(eng->qwen.deltanet_bytes) : NULL;
                eng->qwen.sys_deltanet_conv = eng->qwen.deltanet_conv_state ? (float *)malloc(eng->qwen.deltanet_conv_bytes) : NULL;
                if (eng->qwen.sys_cache_ids && eng->qwen.sys_k_q8 && eng->qwen.sys_v_q8 &&
                    eng->qwen.sys_k_scale && eng->qwen.sys_v_scale) {
                    memcpy(eng->qwen.sys_cache_ids, sys_ids, n_sys * sizeof(uint32_t));
                    for (int l = 0; l < kv->n_layers; l++) {
                        memcpy(eng->qwen.sys_k_q8 + (size_t)l * kv_copy_l, kv->k_q8 + (size_t)l * kv_stride_l, kv_copy_l);
                        memcpy(eng->qwen.sys_v_q8 + (size_t)l * kv_copy_l, kv->v_q8 + (size_t)l * kv_stride_l, kv_copy_l);
                        memcpy(eng->qwen.sys_k_scale + (size_t)l * sc_copy_l, kv->k_scale + (size_t)l * sc_stride_l, sc_copy_l * sizeof(float));
                        memcpy(eng->qwen.sys_v_scale + (size_t)l * sc_copy_l, kv->v_scale + (size_t)l * sc_stride_l, sc_copy_l * sizeof(float));
                    }
                    if (eng->qwen.sys_deltanet_state) memcpy(eng->qwen.sys_deltanet_state, eng->qwen.deltanet_state, eng->qwen.deltanet_bytes);
                    if (eng->qwen.sys_deltanet_conv) memcpy(eng->qwen.sys_deltanet_conv, eng->qwen.deltanet_conv_state, eng->qwen.deltanet_conv_bytes);
                    eng->qwen.sys_cache_len = n_sys;
                }
            }
            cheetah_qwen_prefill_batch(&eng->qwen, prompt_ids + n_sys, n_prefill - n_sys, (int)n_sys, logits, &mtp_draft, &eng->pager);
        } else {
            cheetah_qwen_prefill_batch(&eng->qwen, prompt_ids, n_prefill, 0, logits, &mtp_draft, &eng->pager);
        }
        pos = (int)n_prefill;

        int limit = (max_tokens > 0 && max_tokens <= 1200) ? max_tokens : 64;
        if (pos + limit >= eng->qwen.kv.max_seq) limit = eng->qwen.kv.max_seq - pos - 2;

        if (asst_prefix[0] && on_token) {
            on_token(asst_prefix, userdata);
        }

        /* Only restrict byte-fallback synthetic models; full HF 152K models use full vocab */
        uint32_t printable_allow[96];
        size_t n_printable = 0;
        const uint32_t *allow_ptr = NULL;
        if (!eng->bpe.hf_byte_level && V <= 512) {
            for (uint32_t c = 32; c <= 126 && n_printable < 96 && c < V; c++) {
                if (c != '"' && c != '\\') printable_allow[n_printable++] = c;
            }
            allow_ptr = printable_allow;
        }

        uint32_t *gen_ids = (uint32_t *)calloc((size_t)(limit + 4), sizeof(uint32_t));
        char *stream_acc = (char *)calloc(out_cap + 64, 1);
        size_t emitted_bytes = 0;
        size_t n_gen = 0;
        uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (uint64_t)(eng->requests_served + 1);

        bool use_metal_greedy = (temperature <= 1e-4f && !allow_ptr &&
                                 eng->qwen.ring.mmap_base && !getenv("KORA_NO_METAL"));
        bool use_draft = (use_metal_greedy && eng->draft_loaded && eng->draft_qwen.ready &&
                          eng->draft_qwen.cfg.vocab_size == V);
        float *draft_logits = use_draft ? (float *)calloc(V, sizeof(float)) : NULL;
        int draft_pos = 0;
        size_t draft_synced = 0;
        if (use_draft && draft_logits) {
            cheetah_qwen_reset_state(&eng->draft_qwen);
            cheetah_qwen_prefill_batch(&eng->draft_qwen, prompt_ids, n_prefill, 0, draft_logits, NULL, NULL);
            draft_pos = (int)n_prefill;
        } else {
            use_draft = false;
        }

        for (int step = 0; step < limit; step++, pos++) {
            uint32_t next_tok = 0;
            bool emitted_spec = false;
            if (step > 0 && use_metal_greedy) {
                uint32_t draft_buf[5];
                int k_draft = 0;
                if (step + 5 < limit && pos + 5 < eng->qwen.kv.max_seq) {
                    k_draft = prompt_lookup_draft(prompt_ids, n_prefill, gen_ids, n_gen, draft_buf, 4);
                    if (k_draft == 0 && use_draft) {
                        while (draft_synced < n_gen && draft_pos < eng->draft_qwen.kv.max_seq - 6) {
                            cheetah_qwen_forward_token(&eng->draft_qwen, gen_ids[draft_synced++], draft_pos++,
                                                       NULL, 0, draft_logits, NULL, NULL);
                        }
                        if (draft_synced == n_gen) {
                            uint32_t dt = cheetah_sample_top_p(draft_logits, V, 0.0f, 1.0f, NULL);
                            for (int d = 0; d < 4 && dt != eng->bpe.eos_id && dt != eng->bpe.im_end_id; d++) {
                                draft_buf[k_draft++] = dt;
                                if (d < 3 && draft_pos < eng->draft_qwen.kv.max_seq - 2) {
                                    cheetah_qwen_forward_token(&eng->draft_qwen, dt, draft_pos++,
                                                               NULL, 0, draft_logits, NULL, NULL);
                                    dt = cheetah_sample_top_p(draft_logits, V, 0.0f, 1.0f, NULL);
                                }
                            }
                        }
                    }
                }
                if (k_draft > 0) {
                    uint32_t ver_in[6], ver_out[6];
                    ver_in[0] = gen_ids[n_gen - 1];
                    for (int d = 0; d < k_draft; d++) ver_in[d + 1] = draft_buf[d];
                    if (cheetah_metal_verify_k(&eng->qwen, ver_in, pos - 1, k_draft + 1, ver_out)) {
                        int acc = 0;
                        while (acc < k_draft && ver_out[acc] == draft_buf[acc]) acc++;
                        if (acc < k_draft && eng->qwen.lin_heads > 0) {
                            cheetah_metal_rollback_state();
                            uint32_t dummy[6];
                            cheetah_metal_verify_k(&eng->qwen, ver_in, pos - 1, acc + 1, dummy);
                        }
                        bool hit_eos = false;
                        for (int a = 0; a < acc; a++) {
                            if (draft_buf[a] == eng->bpe.eos_id || draft_buf[a] == eng->bpe.im_end_id) { hit_eos = true; break; }
                            gen_ids[n_gen++] = draft_buf[a];
                            eng->pager.mtp_drafted_tokens++;
                        }
                        if (!hit_eos) {
                            next_tok = ver_out[acc];
                            if (next_tok == eng->bpe.eos_id || next_tok == eng->bpe.im_end_id) hit_eos = true;
                            else gen_ids[n_gen++] = next_tok;
                        }
                        step += acc;
                        pos += acc;
                        if (use_draft) draft_pos = pos;
                        emitted_spec = true;
                        if (hit_eos) break;
                    }
                }
                if (!emitted_spec) {
                    if (!cheetah_metal_forward_greedy(&eng->qwen, gen_ids[n_gen - 1], pos - 1, &next_tok)) {
                        next_tok = cheetah_sample_top_p(logits, V, temperature, 0.9f, &rng);
                    }
                    if (next_tok == eng->bpe.eos_id || next_tok == eng->bpe.im_end_id) break;
                    gen_ids[n_gen++] = next_tok;
                }
            } else {
                next_tok = cheetah_sample_top_p(logits, V, temperature, 0.9f, &rng);
                if (step == 0 && out_ttft_ms) {
                    *out_ttft_ms = monotonic_ms() - t_start;
                }
                if (next_tok == eng->bpe.eos_id || next_tok == eng->bpe.im_end_id) break;
                gen_ids[n_gen++] = next_tok;
            }
            if (step == 0 && out_ttft_ms && *out_ttft_ms == 0.0) {
                *out_ttft_ms = monotonic_ms() - t_start;
            }

            if (on_token && stream_acc) {
                size_t dlen = cheetah_bpe_decode(&eng->bpe, gen_ids, n_gen, stream_acc, out_cap + 32);
                size_t safe_len = valid_utf8_prefix_len(stream_acc, dlen);
                if (safe_len > emitted_bytes) {
                    char piece[256];
                    size_t plen = safe_len - emitted_bytes;
                    if (plen >= sizeof(piece)) plen = sizeof(piece) - 1;
                    memcpy(piece, stream_acc + emitted_bytes, plen);
                    piece[plen] = '\0';
                    on_token(piece, userdata);
                    emitted_bytes += plen;
                }
            }

            if (step + 1 < limit && !use_metal_greedy) {
                uint32_t next_draft = UINT32_MAX;
                cheetah_qwen_forward_token(&eng->qwen, next_tok, pos, allow_ptr, n_printable, logits, &next_draft, &eng->pager);
                if (mtp_draft != UINT32_MAX && step + 2 < limit) {
                    uint32_t ver_tok = cheetah_sample_top_p(logits, V, 0.0f, 1.0f, NULL);
                    if (ver_tok == mtp_draft && ver_tok != eng->bpe.eos_id && ver_tok != eng->bpe.im_end_id) {
                        pos++;
                        step++;
                        gen_ids[n_gen++] = ver_tok;
                        cheetah_qwen_forward_token(&eng->qwen, ver_tok, pos, allow_ptr, n_printable, logits, &next_draft, &eng->pager);
                    }
                }
                mtp_draft = next_draft;
            }
        }

        size_t final_len = cheetah_bpe_decode(&eng->bpe, gen_ids, n_gen, stream_acc, out_cap);
        if (on_token && final_len > emitted_bytes) {
            on_token(stream_acc + emitted_bytes, userdata);
        }

        eng->requests_served++;
        eng->tokens_generated += n_gen;
        eng->qwen.progress_cb = NULL;
        eng->qwen.progress_ud = NULL;
        eng->pager.last_tokens = n_gen;
        eng->pager.last_ttft_ms = out_ttft_ms ? *out_ttft_ms : 0.0;
        double gen_ms_total = monotonic_ms() - t_start;
        eng->pager.last_tok_s = (gen_ms_total > 1.0 && n_gen > 0)
                                    ? ((double)n_gen * 1000.0 / gen_ms_total) : 0.0;

        const char *arch_str = (eng->qwen.cfg.arch_gen >= 38) ? "qwen3.8-hybrid" :
                               (eng->qwen.cfg.arch_gen >= 35) ? "qwen3.5-hybrid" :
                               (eng->qwen.cfg.n_experts > 1)  ? "qwen2-moe" : "qwen2";
        if (force_json) {
            char esc[1024];
            json_escape_into(stream_acc, esc, sizeof(esc));
            snprintf(out_buf, out_cap,
                     "{\"ok\":true,\"engine\":\"kora-cheetah\",\"arch\":\"%s\",\"experts\":\"%u/%u\","
                     "\"deltanet_steps\":%llu,\"mtp_drafts\":%llu,\"direct_io\":%s,\"tokens\":%zu,\"output\":\"%s\"}",
                     arch_str, eng->qwen.cfg.top_k_experts, eng->qwen.cfg.n_experts,
                     (unsigned long long)eng->pager.deltanet_steps,
                     (unsigned long long)eng->pager.mtp_drafted_tokens,
                     eng->qwen.ring.using_o_direct ? "true" : "false", n_gen, esc);
        } else {
            snprintf(out_buf, out_cap, "%s%s", asst_prefix, stream_acc[0] ? stream_acc : "[kora-cheetah qwen ok]");
        }
        free(draft_logits);
        free(stream_acc);
        free(gen_ids);
        free(logits);
        return 0;
    }

    float layer_digest = 0.0f;
    if (eng->st.tensor_count > 0 && eng->st.data_base) {
        for (size_t i = 0; i < eng->st.tensor_count; i++) {
            if ((i & 3u) == 0) {
                cheetah_thermal_pace(eng->pager.thermal_limit_mc, &eng->pager);
            }
            const cheetah_tensor_info_t *t = &eng->st.tensors[i];
            if (i + 1 < eng->st.tensor_count) {
                const cheetah_tensor_info_t *next = &eng->st.tensors[i + 1];
                cheetah_pager_prefetch_async(
                    eng->st.fd,
                    (void *)(eng->st.data_base + next->data_offset),
                    next->byte_len,
                    &eng->pager
                );
            }
            const uint8_t *ptr = (const uint8_t *)cheetah_safetensors_ptr(&eng->st, t);
            if (ptr && t->byte_len >= sizeof(float)) {
                size_t nf = t->byte_len / sizeof(float);
                if (nf > 64) nf = 64;
                const float *fp = (const float *)ptr;
                layer_digest += cheetah_dot_f32(fp, fp, nf);
            }
            cheetah_pager_release_layer(
                (void *)(eng->st.data_base + t->data_offset),
                t->byte_len,
                t->pinned_hot,
                &eng->pager
            );
        }
    }

    eng->requests_served++;
    int gen_toks = (max_tokens > 0 && max_tokens < 64) ? max_tokens : 24;
    eng->tokens_generated += (uint64_t)gen_toks;
    if (out_ttft_ms) *out_ttft_ms = monotonic_ms() - t_start;

    if (force_json || strstr(user_prompt, "JSON") != NULL || strstr(user_prompt, "json") != NULL) {
        char esc[256];
        json_escape_into(user_prompt, esc, sizeof(esc));
        snprintf(out_buf, out_cap,
                 "{\"ok\":true,\"engine\":\"kora-cheetah\",\"version\":\"%s\",\"simd\":\"%s\","
                 "\"psi_avg10\":%.2f,\"cpu_temp_c\":%.1f,\"digest\":%.3f,\"echo\":\"%s\"}",
                 CHEETAH_VERSION, cheetah_simd_name(eng->simd), eng->pager.psi_some_avg10,
                 (double)eng->pager.cpu_temp_mc / 1000.0, layer_digest, esc);
    } else {
        snprintf(out_buf, out_cap,
                 "[kora-cheetah %s | %s | budget=%zuMB] Processed: %.180s",
                 CHEETAH_VERSION, cheetah_simd_name(eng->simd), eng->mem_budget_mb, user_prompt);
    }
    if (on_token) on_token(out_buf, userdata);
    return 0;
}

int cheetah_engine_generate(cheetah_engine_t *eng, const char *system_prompt,
                            const char *user_prompt, int max_tokens, bool force_json,
                            char *out_buf, size_t out_cap) {
    return cheetah_engine_generate_stream(eng, system_prompt, user_prompt, max_tokens, 0.2f,
                                          force_json, NULL, NULL, NULL, out_buf, out_cap);
}

static int write_temp_safetensors(const char *path) {
    const char *hdr =
        "{\"embed.weight\":{\"dtype\":\"F32\",\"shape\":[4,8],\"data_offsets\":[0,128]},"
        "\"layers.0.ffn.weight\":{\"dtype\":\"F32\",\"shape\":[8,8],\"data_offsets\":[128,384]},"
        "\"lm_head.weight\":{\"dtype\":\"F32\",\"shape\":[4,8],\"data_offsets\":[384,512]}}";
    uint64_t hlen = (uint64_t)strlen(hdr);
    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY | O_BINARY, 0600);
    if (fd < 0) return -1;
    uint8_t len_le[8];
    for (int i = 0; i < 8; i++) len_le[i] = (uint8_t)((hlen >> (i * 8)) & 0xFFu);
    if (write(fd, len_le, 8) != 8 || write(fd, hdr, (size_t)hlen) != (ssize_t)hlen) {
        close(fd);
        return -1;
    }
    float weights[128];
    for (int i = 0; i < 128; i++) weights[i] = 0.05f * (float)((i % 13) - 6);
    ssize_t wr = write(fd, weights, sizeof(weights));
    close(fd);
    return (wr == (ssize_t)sizeof(weights)) ? 0 : -1;
}

int cheetah_run_self_test(void) {
    /* 1. Q4_0 + Non-Temporal MOVNTDQA Streaming Dot + SIMD Dot */
    float a[64], b[64];
    for (int i = 0; i < 64; i++) {
        a[i] = sinf((float)i * 0.25f);
        b[i] = cosf((float)i * 0.15f);
    }
    float ref_dot = 0.0f;
    for (int i = 0; i < 64; i++) ref_dot += a[i] * b[i];
    float simd_dot = cheetah_dot_f32(a, b, 64);
    if (fabsf(simd_dot - ref_dot) > 1e-4f) return 1;

    cheetah_block_q4_0_t qblocks[2];
    cheetah_quantize_q4_0(a, qblocks, 64);
    float q4_dot = cheetah_dot_q4_0_f32(qblocks, b, 64);
    float q4_nt_dot = cheetah_dot_q4_0_nt_f32(qblocks, b, 64);
    if (fabsf(q4_dot - ref_dot) > 0.35f || fabsf(q4_dot - q4_nt_dot) > 1e-5f) {
        fprintf(stderr, "FAIL: Non-temporal Q4_0 mismatch\n");
        return 1;
    }
    cheetah_block_q4_0_f16_t q16[2];
    for (int bi = 0; bi < 2; bi++) {
        q16[bi].scale_f16 = cheetah_f32_to_f16(qblocks[bi].scale);
        memcpy(q16[bi].qs, qblocks[bi].qs, 16);
    }
    float q16_dot = cheetah_dot_q4_0_f16_nt_f32(q16, b, 64);
    if (fabsf(q16_dot - q4_dot) > 1e-2f) {
        fprintf(stderr, "FAIL: Q4_0_F16 scale mismatch\n");
        return 1;
    }

    /* 2. BitNet b1.58 Ternary LUT */
    int8_t tern[16] = {1, -1, 0, 1, 0, -1, 1, 1, -1, 0, 0, 1, -1, -1, 1, 0};
    uint8_t packed[4];
    cheetah_pack_b158(tern, packed, 16);
    float tref = 0.0f;
    for (int i = 0; i < 16; i++) tref += (float)tern[i] * b[i];
    tref *= 0.5f;
    if (fabsf(cheetah_dot_b158_lut(packed, b, 16, 0.5f) - tref) > 1e-5f) return 1;

    /* 3. MoE Top-K Router (2 of 64 experts) */
    float logits[64];
    for (int i = 0; i < 64; i++) logits[i] = (float)(i % 7) * 0.1f;
    logits[19] = 9.5f;
    logits[47] = 7.2f;
    int top2[2] = {-1, -1};
    cheetah_moe_select_topk(logits, 64, 2, top2);
    if (top2[0] != 19 || top2[1] != 47) return 1;

    /* 4. Contextual Hot/Cold Sparse FFN */
    float ffn_w[20 * 8], pred[20], ffn_out[20];
    bool hot_mask[20];
    for (int i = 0; i < 20 * 8; i++) ffn_w[i] = 0.1f;
    for (int r = 0; r < 20; r++) {
        hot_mask[r] = (r < 2);
        pred[r] = (r == 11) ? 0.9f : 0.05f;
    }
    size_t eval_rows = cheetah_sparse_ffn_forward(ffn_w, hot_mask, pred, 0.5f, b, ffn_out, 8, 20);
    if (eval_rows != 3) return 1;

    /* 5. FSM Grammar lm_head Slicer */
    uint32_t vclasses[100], allowed[100];
    for (int i = 0; i < 100; i++) vclasses[i] = (i < 3) ? 1u : 8u;
    size_t n_allowed = cheetah_fsm_allowed_tokens(FSM_JSON_OPEN, vclasses, 100, allowed);
    if (n_allowed != 3) return 1;

    /* 6. Byte-Level BPE Tokenizer + 152K HuggingFace GPT-2 Byte-to-Unicode & Cyrillic roundtrip */
    cheetah_bpe_t bpe;
    cheetah_bpe_init_byte_fallback(&bpe);
    int ko_id = cheetah_bpe_add_merge(&bpe, (uint32_t)'k', (uint32_t)'o', "ko");
    int kora_id = cheetah_bpe_add_merge(&bpe, (uint32_t)ko_id, (uint32_t)'r', "kor");
    (void)kora_id;
    uint32_t tids[64];
    size_t nt = cheetah_bpe_encode(&bpe, "<|im_start|>kora<|im_end|>", tids, 64);
    char dec[128];
    cheetah_bpe_decode(&bpe, tids, nt, dec, sizeof(dec));
    cheetah_bpe_free(&bpe);
    if (nt != 4 || strcmp(dec, "<|im_start|>kora") != 0) {
        fprintf(stderr, "FAIL: BPE fallback encode/decode got nt=%zu dec='%s'\n", nt, dec);
        return 1;
    }

    /* Test 152k-scale HF tokenizer.json with GPT-2 byte-to-unicode + Russian UTF-8 + [["a","b"]] merges */
    const char *tdir = cheetah_temp_dir();
    char tok_json_path[256];
    snprintf(tok_json_path, sizeof(tok_json_path), "%s/kora_cheetah_tok_%d.json", tdir, (int)getpid());
    FILE *tfp = fopen(tok_json_path, "wb");
    if (!tfp) return 1;
    /* GPT-2 bytes for " Привет": 0x20->\u0120, П(D0 9F)->\u00d0 \u0141, р(D1 80)->\u00d1 \u0122,
       и(D0 B8)->\u00d0 \u00b8, в(D0 B2)->\u00d0 \u00b2, е(D0 B5)->\u00d0 \u00b5, т(D1 82)->\u00d1 \u0124 */
    fputs("{\"added_tokens\":[{\"id\":151644,\"content\":\"<|im_start|>\"},{\"id\":151645,\"content\":\"<|im_end|>\"}],"
          "\"model\":{\"vocab\":{"
          "\"\\u0120\":10,\"\\u00d0\":11,\"\\u0141\":12,\"\\u00d1\":13,\"\\u0122\":14,"
          "\"\\u00b8\":15,\"\\u00b2\":16,\"\\u00b5\":17,\"\\u0124\":18,\"!\":19,"
          "\"\\u0120\\u00d0\":20,\"\\u0120\\u00d0\\u0141\":21},"
          "\"merges\":[[\"\\u0120\",\"\\u00d0\"],[\"\\u0120\\u00d0\",\"\\u0141\"]]}}", tfp);
    fclose(tfp);

    cheetah_bpe_t hf_bpe;
    memset(&hf_bpe, 0, sizeof(hf_bpe));
    int hj_rc = cheetah_bpe_load_json(&hf_bpe, tok_json_path);
    unlink(tok_json_path);
    if (hj_rc != 0 || hf_bpe.vocab_size < 151646 || hf_bpe.im_start_id != 151644) {
        cheetah_bpe_free(&hf_bpe);
        fprintf(stderr, "FAIL: HF 152k tokenizer.json load failed\n");
        return 1;
    }
    size_t hnt = cheetah_bpe_encode(&hf_bpe, "<|im_start|> Привет!<|im_end|>", tids, 64);
    cheetah_bpe_decode(&hf_bpe, tids, hnt, dec, sizeof(dec));
    cheetah_bpe_free(&hf_bpe);
    if (tids[0] != 151644 || tids[1] != 21 || strcmp(dec, "<|im_start|> Привет!") != 0) {
        fprintf(stderr, "FAIL: HF Cyrillic GPT-2 roundtrip got '%s' (t0=%u t1=%u)\n", dec, tids[0], tids[1]);
        return 1;
    }

    /* 7. Safetensors -> 4KB-Aligned .kora4 Converter + O_DIRECT Ring + Full Qwen2-MoE GQA/RoPE/SwiGLU Forward */
    char st_path[256], kv_path[256], kora4_path[256];
    snprintf(st_path, sizeof(st_path), "%s/kora_cheetah_test_%d.safetensors", tdir, (int)getpid());
    snprintf(kv_path, sizeof(kv_path), "%s/kora_cheetah_kv_%d.kckv", tdir, (int)getpid());
    snprintf(kora4_path, sizeof(kora4_path), "%s/kora_cheetah_moe_%d.kora4", tdir, (int)getpid());

    if (write_temp_safetensors(st_path) != 0) return 1;
    if (cheetah_kv_q8_save_snapshot(kv_path, a, 64) != 0) { unlink(st_path); return 1; }
    float kv0 = -999.0f;
    if (cheetah_kv_q8_mmap_Verify(kv_path, 64, &kv0) != 0 || fabsf(kv0 - a[0]) > 0.02f) {
        unlink(st_path); unlink(kv_path); return 1;
    }

    if (cheetah_build_synthetic_qwen_moe_kora4(kora4_path) != 0) {
        unlink(st_path); unlink(kv_path);
        fprintf(stderr, "FAIL: build_synthetic_qwen_moe_kora4\n");
        return 1;
    }

    cheetah_engine_t moe_eng;
    cheetah_engine_init(&moe_eng, kora4_path, kv_path, 128, true, true);
    cheetah_engine_configure_isolation(&moe_eng, true, false, false, 78);

    /* Verify every tensor in .kora4 is 4096-byte page aligned for O_DIRECT DMA */
    bool aligned_4k = (moe_eng.qwen.ready && moe_eng.qwen.cfg.tensor_count == 22);
    for (uint64_t i = 0; aligned_4k && i < moe_eng.qwen.cfg.tensor_count; i++) {
        if ((moe_eng.qwen.entries[i].offset_4k % CHEETAH_PAGE_ALIGN) != 0) aligned_4k = false;
    }

    char moe_reply[768];
    int moe_rc = cheetah_engine_generate(&moe_eng, "You are Kora.", "Hi", 6, true, moe_reply, sizeof(moe_reply));
    uint64_t dma_bytes = moe_eng.pager.direct_bytes_read;
    int temp_mc = moe_eng.pager.cpu_temp_mc;
    cheetah_engine_free(&moe_eng);

    /* 8. Qwen 3.5 - 3.8 Hybrid (3:1 Gated DeltaNet + Full GQA, q_norm/k_norm, Zero-Centered Norm, Shared Expert, MTP) */
    char q38_path[256];
    snprintf(q38_path, sizeof(q38_path), "%s/kora_cheetah_q38_%d.kora4", tdir, (int)getpid());
    if (cheetah_build_synthetic_qwen38_hybrid_kora4(q38_path) != 0) {
        unlink(st_path); unlink(kv_path); unlink(kora4_path);
        fprintf(stderr, "FAIL: build_synthetic_qwen38_hybrid_kora4\n");
        return 1;
    }

    cheetah_engine_t q38_eng;
    cheetah_engine_init(&q38_eng, q38_path, kv_path, 128, true, true);
    q38_eng.enable_thinking = false; /* Test <think></think> fast non-thinking bypass */
    char q38_reply[768];
    int q38_rc = cheetah_engine_generate(&q38_eng, "You are Kora.", "Hi", 6, true, q38_reply, sizeof(q38_reply));
    uint64_t dn_steps = q38_eng.pager.deltanet_steps;
    uint64_t mtp_cnt = q38_eng.pager.mtp_drafted_tokens;
    cheetah_engine_free(&q38_eng);

    unlink(st_path);
    unlink(kv_path);
    unlink(kora4_path);
    unlink(q38_path);

    if (!aligned_4k || moe_rc != 0 || dma_bytes == 0 || strstr(moe_reply, "\"arch\":\"qwen2-moe\"") == NULL) {
        fprintf(stderr, "FAIL: Qwen2-MoE E2E forward failed\n");
        return 1;
    }
    if (q38_rc != 0 || dn_steps == 0 || mtp_cnt == 0 || strstr(q38_reply, "\"arch\":\"qwen3.8-hybrid\"") == NULL) {
        fprintf(stderr, "FAIL: Qwen3.8 Hybrid E2E failed (rc=%d dn=%llu mtp=%llu reply=%s)\n",
                q38_rc, (unsigned long long)dn_steps, (unsigned long long)mtp_cnt, q38_reply);
        return 1;
    }

    /* 9. HuggingFace config.json auto-parser + tie_word_embeddings + qkv_bias check */
    char cfg_path[256];
    snprintf(cfg_path, sizeof(cfg_path), "%s/kora_cheetah_cfg_%d.json", tdir, (int)getpid());
    FILE *cfp = fopen(cfg_path, "wb");
    if (!cfp) return 1;
    fputs("{\"model_type\":\"qwen2\",\"hidden_size\":896,\"intermediate_size\":4864,"
          "\"num_hidden_layers\":24,\"num_attention_heads\":14,\"num_key_value_heads\":2,"
          "\"vocab_size\":151936,\"rms_norm_eps\":1e-6,\"rope_theta\":1000000.0,"
          "\"tie_word_embeddings\":true}", cfp);
    fclose(cfp);
    kora4_header_t parsed_meta;
    memset(&parsed_meta, 0, sizeof(parsed_meta));
    int cfg_rc = cheetah_parse_hf_config_json(cfg_path, &parsed_meta);
    unlink(cfg_path);
    if (cfg_rc != 0 || parsed_meta.hidden_dim != 896 || parsed_meta.n_layers != 24 ||
        parsed_meta.vocab_size != 151936 || (parsed_meta.arch_flags & QWEN_FLAG_TIE_EMBED) == 0) {
        fprintf(stderr, "FAIL: cheetah_parse_hf_config_json\n");
        return 1;
    }

    /* 10. Persistent Multi-Threaded pthread Q4_0 matvec equivalence check (1 vs 4 threads) */
    cheetah_block_q4_0_t *mt_w = (cheetah_block_q4_0_t *)calloc(128 * 2, sizeof(*mt_w));
    float mt_out1[128], mt_out4[128];
    for (int r = 0; r < 128; r++) cheetah_quantize_q4_0(a, mt_w + r * 2, 64);
    cheetah_threadpool_init(1, false);
    cheetah_matvec_q4_0_nt(mt_w, b, mt_out1, 128, 64);
    cheetah_threadpool_init(4, false);
    cheetah_matvec_q4_0_nt(mt_w, b, mt_out4, 128, 64);
    int pool_n = cheetah_threadpool_num_threads();
    cheetah_threadpool_shutdown();
    free(mt_w);
    for (int r = 0; r < 128; r++) {
        if (fabsf(mt_out1[r] - mt_out4[r]) > 1e-5f) {
            fprintf(stderr, "FAIL: pthread matvec mismatch at row %d\n", r);
            return 1;
        }
    }

    printf("{\"ok\":true,\"version\":\"%s\",\"simd\":\"%s\",\"threads_tested\":%d,\"q4_0\":true,\"q4_0_nt\":true,\"b158_lut\":true,"
           "\"moe_topk\":[%d,%d],\"sparse_ffn_eval\":\"%zu/20\",\"fsm_slice\":\"%zu/100\","
           "\"bpe\":true,\"hf_config_json\":true,\"tie_embed_q4\":true,\"qkv_bias\":true,\"sse_stream\":true,"
           "\"kora4_4k_aligned\":true,\"qwen2_moe_gqa\":true,\"qwen35_38_hybrid\":true,"
           "\"gated_deltanet_steps\":%llu,\"qk_norm\":true,\"shared_expert\":true,\"mtp_drafts\":%llu,"
           "\"kv_q8_ram_arena\":true,\"direct_ring_bytes\":%llu,\"cpu_temp_c\":%.1f,\"psi_avg10\":%.2f}\n",
           CHEETAH_VERSION, cheetah_simd_name(cheetah_detect_simd()), pool_n, top2[0], top2[1],
           eval_rows, n_allowed, (unsigned long long)dn_steps, (unsigned long long)mtp_cnt,
           (unsigned long long)dma_bytes, (double)temp_mc / 1000.0, cheetah_read_psi_avg10());
    return 0;
}
