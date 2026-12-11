#ifndef KORA_CHEETAH_H
#define KORA_CHEETAH_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#define CHEETAH_VERSION "2.4.0"
#define CHEETAH_MAX_TENSORS 4096
#define CHEETAH_Q4_BLOCK 32
#define CHEETAH_PAGE_ALIGN 4096u
#define KORA4_MAGIC 0x34524F4Bu /* "KOR4" */

/* Qwen 3.5 - 3.8 Next-Gen Hybrid Architecture Feature Flags */
#define QWEN_FLAG_QK_NORM          (1u << 0) /* Per-head q_norm & k_norm before RoPE / DeltaNet */
#define QWEN_FLAG_ZERO_CENTER_NORM (1u << 1) /* Zero-centered RMSNorm: x * rrms * (1.0 + w) */
#define QWEN_FLAG_SHARED_EXPERT    (1u << 2) /* Sigmoid-gated shared_expert alongside routed MoE */
#define QWEN_FLAG_MTP              (1u << 3) /* Multi-Token Prediction auxiliary speculative head */
#define QWEN_FLAG_TIE_EMBED        (1u << 4) /* tie_word_embeddings: lm_head shares Q4_0 embed_tokens */

typedef enum {
    DTYPE_F32   = 0,
    DTYPE_F16   = 1,
    DTYPE_BF16  = 2,
    DTYPE_Q4_0  = 3, /* 4-bit block-32 quantized (20 bytes/32 weights) */
    DTYPE_I2_S  = 4, /* BitNet b1.58 ternary {-1, 0, +1} packed 4 weights/byte */
    DTYPE_Q3_NF = 5, /* 3-bit NormalFloat + FP16 scale block-32 (14 bytes/32 weights, 30% smaller!) */
    DTYPE_Q4_0_F16 = 6 /* Q4_0 with FP16 block scale: 18 bytes/32 weights (10% smaller) */
} cheetah_dtype_t;

typedef enum {
    SIMD_SCALAR = 0,
    SIMD_SSE42  = 1,
    SIMD_AVX2   = 2,
    SIMD_NEON   = 3
} cheetah_simd_t;

typedef struct {
    float scale;
    uint8_t qs[16];
} cheetah_block_q4_0_t;

typedef struct {
    uint16_t scale_f16;
    uint8_t qs[12];
} cheetah_block_q3_nf_t;

typedef struct {
    uint16_t scale_f16;
    uint8_t qs[16];
} cheetah_block_q4_0_f16_t;

typedef struct {
    char name[128];
    cheetah_dtype_t dtype;
    size_t shape[4];
    int ndim;
    size_t data_offset;
    size_t byte_len;
    bool pinned_hot;
} cheetah_tensor_info_t;

typedef struct {
    int fd;
    uint8_t *map_base;
    size_t map_size;
    size_t header_size;
    uint8_t *data_base;
    size_t tensor_count;
    cheetah_tensor_info_t tensors[CHEETAH_MAX_TENSORS];
} cheetah_safetensors_t;

typedef struct {
    double psi_some_avg10;
    double io_psi_some_avg10;
    int cpu_temp_mc;
    int thermal_limit_mc;
    size_t mem_budget_bytes;
    size_t resident_bytes;
    size_t cachestat_resident_pages;
    size_t cachestat_evicted_pages;
    bool cachestat_supported;
    bool ssd_non_rotational;
    bool direct_io_active;
    bool sched_idle_active;
    bool ioprio_idle_active;
    uint64_t prefetch_calls;
    uint64_t cold_evictions;
    uint64_t hard_evictions;
    uint64_t direct_bytes_read;
    uint64_t thermal_pauses;
    uint64_t deltanet_steps;
    uint64_t mtp_drafted_tokens;
    uint64_t expert_cache_hits;
    uint64_t expert_cache_misses;
    double last_ttft_ms;
    double last_tok_s;
    size_t last_tokens;
} cheetah_pager_stats_t;

/* 1. O_DIRECT 4KB-Aligned Double Ring Buffer (zero Linux Page Cache pollution) */
typedef struct {
    int fd;
    bool using_o_direct;
    uint8_t *mmap_base;
    size_t mmap_size;
    size_t slot_cap;
    uint8_t *slots[2];
    int active_slot;
    const uint8_t *last_ptr; /* last mmap extent handed out, evictable under --mem-budget-mb */
    size_t last_len;
    uint8_t *oversize_buf; /* one-off load buffer (embeddings/lm_head) kept out of the ring */
    size_t oversize_cap;
    uint64_t prefetch_off;
    size_t prefetch_len;
    int prefetch_slot;
    void *prefetch_ctx;
} cheetah_direct_ring_t;

/* 2. Pure-RAM Q8 KV-Cache Arena (only allocates for full-attention layers in Qwen 3.5-3.8!) */
typedef struct {
    int n_layers;
    int n_kv_heads;
    int head_dim;
    int max_seq;
    int cur_pos;
    int8_t *k_q8;
    int8_t *v_q8;
    float *k_scale;
    float *v_scale;
    size_t arena_bytes;
} cheetah_q8_kv_arena_t;

/* 3. 4KB Extent-Aligned .kora4 Streaming Container (v2 supports Qwen 2.5 & Qwen 3.5 - 3.8) */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layers;
    uint32_t hidden_dim;
    uint32_t ffn_dim;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t vocab_size;
    uint32_t n_experts;
    uint32_t top_k_experts;
    uint32_t arch_gen;           /* 25 = Qwen2.5, 35 = Qwen3.5, 38 = Qwen3.8 */
    uint32_t full_attn_interval; /* 0/1 = all GQA; 4 = 3:1 Gated DeltaNet + Full GQA */
    uint32_t arch_flags;         /* QWEN_FLAG_QK_NORM | ZERO_CENTER_NORM | SHARED_EXPERT | MTP */
    uint32_t mtp_heads;          /* Auxiliary Multi-Token Prediction heads (0..4) */
    float rms_eps;
    float rope_theta;
    uint64_t tensor_count;
    uint64_t table_offset;
} kora4_header_t;

typedef struct {
    char name[96];
    uint32_t dtype;
    uint32_t rows;
    uint32_t cols;
    uint32_t reserved;
    uint64_t offset_4k; /* Guaranteed multiple of 4096 for O_DIRECT DMA */
    uint64_t byte_len;
} kora4_tensor_entry_t;

/* 4. Dynamic 152K+ Byte-Level BPE Tokenizer (GPT-2 Byte-to-Unicode + O(1) Hash Tables) */
typedef struct {
    char **tokens;
    size_t vocab_size;
    size_t vocab_cap;
    bool hf_byte_level;

    /* O(1) FNV-1a string -> token_id open-addressed hash table */
    uint32_t *str_ht_ids;
    size_t str_ht_cap;

    /* O(1) ((uint64_t)left<<32 | right) -> (rank, out_id) hash table */
    uint64_t *pair_ht_keys;
    uint32_t *pair_ht_ranks;
    uint32_t *pair_ht_outs;
    size_t pair_ht_cap;
    size_t merge_count;

    /* GPT-2 byte <-> unicode codepoint tables */
    uint16_t byte_to_cp[256];
    int16_t cp_to_byte[512];
    uint32_t byte_tok_ids[256];

    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t im_start_id;
    uint32_t im_end_id;
    uint32_t think_start_id;
    uint32_t think_end_id;
} cheetah_bpe_t;

/* 5. Complete Qwen 2.5 / Qwen 3.5 - 3.8 Hybrid (Gated DeltaNet + GQA + Shared/Routed MoE + MTP) */
typedef struct {
    kora4_header_t cfg;
    kora4_tensor_entry_t *entries;
    cheetah_direct_ring_t ring;
    cheetah_q8_kv_arena_t kv;
    float *deltanet_state;      /* Fixed O(1) recurrent state [n_layers * n_heads * head_dim * head_dim] */
    size_t deltanet_bytes;
    float *deltanet_conv_state; /* Short causal Conv1d (d_conv=4) 3-tap history [n_layers * 3 * (H + 2*kv_dim)] */
    size_t deltanet_conv_bytes;
    float *pinned_embed;                /* Used only for tiny unquantized F32 embeddings */
    cheetah_block_q4_0_t *pinned_embed_q4; /* Compact Q4_0 embeddings (~6.4x less RAM on 152k vocab) */
    bool embed_aliased;                 /* True when pinned_embed_q4 aliases mmap_base (0 extra RAM) */
    bool embed_f16;                     /* pinned_embed_q4 points at cheetah_block_q4_0_f16_t */
    float *pinned_norm;
    cheetah_block_q4_0_t *pinned_lm_head;
    bool lm_head_aliased;               /* True when lm_head shares pinned_embed_q4 or mmap_base (0 extra RAM) */
    bool lm_head_f16;                   /* pinned_lm_head points at cheetah_block_q4_0_f16_t */
    uint32_t *keep_ids;                 /* RU/EN/Code vocab subset: CJK lm_head rows are never touched */
    size_t n_keep;
    int attn_head_dim;                  /* Explicit head_dim (e.g. 256 in Qwen3.5 even if H/n_heads=128) */
    int rotary_dim;                     /* Partial RoPE dims (e.g. 64 when partial_rotary_factor=0.25) */
    int lin_heads;                      /* Qwen3.5 linear_attn num_v_heads (e.g. 16 or 32) */
    int lin_k_heads;                    /* Qwen3.5 linear_attn num_k_heads (e.g. 16) */
    int lin_head_dim;                   /* Qwen3.5 linear_attn head_dim (e.g. 128) */
    bool attn_output_gate;              /* Qwen3.5 q_proj outputs [q, gate] (2 * n_heads * head_dim) */
    float *imatrix_xn;                  /* Optional calibration buffer [n_layers * hidden_dim] */
    float *imatrix_ffn;                 /* Optional calibration buffer [n_layers * ffn_dim] */
    uint64_t imatrix_tokens;
    uint32_t *sys_cache_ids;            /* Cached system-prompt prefix token IDs */
    size_t sys_cache_len;
    int8_t *sys_k_q8;
    int8_t *sys_v_q8;
    float *sys_k_scale;
    float *sys_v_scale;
    float *sys_deltanet_state;
    float *sys_deltanet_conv;
    void *expert_cache;                 /* Hot-Expert LRU RAM cache for --direct-io MoE */
    bool ready;
    void (*progress_cb)(void *ud, int done, int total);
    void *progress_ud;
} cheetah_qwen_model_t;

typedef enum {
    FSM_FREE_TEXT = 0,
    FSM_JSON_OPEN = 1,
    FSM_JSON_KEY  = 2,
    FSM_JSON_SEP  = 3,
    FSM_JSON_VAL  = 4,
    FSM_JSON_DONE = 5
} cheetah_fsm_state_t;

typedef struct {
    char os_name[32];
    char arch_name[32];
    char simd_name[32];
    char gpu_name[64];
    bool has_metal;
    bool has_sdot;
    int cpu_cores;
    int recommended_threads;
    size_t total_ram_mb;
    size_t avail_ram_mb;
    size_t auto_mem_budget_mb;
    bool recommend_direct_io;
    char recommended_quant[32];
    double mem_bw_gb_s;
} cheetah_hw_profile_t;

typedef struct {
    char model_path[512];
    char kv_cache_path[512];
    char tokenizer_path[512];
    char workspace_dir[512];
    char cloud_api_url[256];
    char cloud_api_key[256];
    char cloud_model[128];
    bool use_cloud_tier2;
    size_t mem_budget_mb;
    bool kv_q8;
    bool psi_guard;
    bool direct_io;
    bool sched_idle;
    bool ioprio_idle;
    bool enable_thinking;
    int thermal_limit_c;
    int top_k_experts;
    float sparsity_threshold;
    cheetah_simd_t simd;
    cheetah_safetensors_t st;
    cheetah_qwen_model_t qwen;
    cheetah_qwen_model_t draft_qwen;
    cheetah_bpe_t bpe;
    bool model_loaded;
    bool draft_loaded;
    cheetah_pager_stats_t pager;
    cheetah_hw_profile_t hw;
    uint64_t requests_served;
    uint64_t tokens_generated;
    void (*progress_cb)(void *ud, int done, int total);
    void *progress_ud;
} cheetah_engine_t;

/* SIMD, Thread Pool, Non-Temporal Stream Loads & Quantized Kernels (src/kernels.c) */
cheetah_simd_t cheetah_detect_simd(void);
const char *cheetah_simd_name(cheetah_simd_t mode);
void cheetah_threadpool_init(int n_threads, bool sched_idle);
void cheetah_threadpool_shutdown(void);
int cheetah_threadpool_num_threads(void);
float cheetah_bf16_to_f32(uint16_t v);
float cheetah_f16_to_f32(uint16_t v);
uint16_t cheetah_f32_to_f16(float f);
void cheetah_quantize_q4_0(const float *src, cheetah_block_q4_0_t *dst, size_t n);
void cheetah_quantize_q3_nf(const float *src, cheetah_block_q3_nf_t *dst, size_t n);
void cheetah_quantize_q3_nf_imatrix(const float *src, cheetah_block_q3_nf_t *dst, size_t n,
                                    const float *col_imp, size_t cols);
int cheetah_compress_kora4_imatrix(const char *in_kora4_path, const char *out_kora4_path, const char *tok_path);
void cheetah_hw_probe(cheetah_hw_profile_t *out, bool run_bw_test);
float cheetah_dot_f32(const float *a, const float *b, size_t n);
float cheetah_dot_q4_0_f32(const cheetah_block_q4_0_t *blocks, const float *x, size_t n);
float cheetah_dot_q4_0_nt_f32(const cheetah_block_q4_0_t *blocks, const float *x, size_t n);
float cheetah_dot_q4_0_f16_f32(const cheetah_block_q4_0_f16_t *blocks, const float *x, size_t n);
float cheetah_dot_q4_0_f16_nt_f32(const cheetah_block_q4_0_f16_t *blocks, const float *x, size_t n);
void cheetah_matvec_q4_0_f16_nt(const cheetah_block_q4_0_f16_t *w, const float *x, float *out,
                                size_t rows, size_t cols);
void cheetah_matbatch_q4_0_f16_nt(const cheetah_block_q4_0_f16_t *w, const float *x_batch, float *out_batch,
                                  size_t n_tokens, size_t rows, size_t cols);
int cheetah_repack_q4_f16(const char *in_path, const char *out_path);
void cheetah_profile_begin(void);
void cheetah_profile_end(void);
double cheetah_profile_energy(const char *name);
int cheetah_quantize_map(const char *in_path, const char *out_path, const char *map_path);
float cheetah_dot_q3_nf_f32(const cheetah_block_q3_nf_t *blocks, const float *x, size_t n);
void cheetah_matvec_q4_0_nt(const cheetah_block_q4_0_t *w, const float *x, float *out,
                            size_t rows, size_t cols);
void cheetah_matbatch_q4_0_nt(const cheetah_block_q4_0_t *w, const float *x_batch, float *out_batch,
                              size_t n_tokens, size_t rows, size_t cols);
void cheetah_matbatch_q3_nf_nt(const cheetah_block_q3_nf_t *w, const float *x_batch, float *out_batch,
                               size_t n_tokens, size_t rows, size_t cols);
#ifdef __APPLE__
bool cheetah_metal_init(void);
const char *cheetah_metal_device_name(void);
void cheetah_metal_shutdown(void);
bool cheetah_metal_register_mmap(const void *base, size_t size);
bool cheetah_metal_prepare_model(cheetah_qwen_model_t *m);
void cheetah_metal_reset_state(void);
bool cheetah_metal_forward_token(cheetah_qwen_model_t *m, uint32_t token_id, int pos, float *out_logits);
bool cheetah_metal_forward_greedy(cheetah_qwen_model_t *m, uint32_t token_id, int pos, uint32_t *out_best_id);
bool cheetah_metal_verify_k(cheetah_qwen_model_t *m, const uint32_t *tokens, int start_pos, int k, uint32_t *out_best_ids);
void cheetah_metal_rollback_state(void);
bool cheetah_metal_matbatch(const void *w, cheetah_dtype_t dtype, const float *x_batch, float *out_batch,
                          size_t n_tokens, size_t rows, size_t cols);
#else
static inline bool cheetah_metal_init(void) { return false; }
static inline const char *cheetah_metal_device_name(void) { return "none"; }
static inline void cheetah_metal_shutdown(void) {}
static inline bool cheetah_metal_register_mmap(const void *base, size_t size) { (void)base; (void)size; return false; }
static inline bool cheetah_metal_prepare_model(cheetah_qwen_model_t *m) { (void)m; return false; }
static inline void cheetah_metal_reset_state(void) {}
static inline bool cheetah_metal_forward_token(cheetah_qwen_model_t *m, uint32_t token_id, int pos, float *out_logits) { (void)m; (void)token_id; (void)pos; (void)out_logits; return false; }
static inline bool cheetah_metal_forward_greedy(cheetah_qwen_model_t *m, uint32_t token_id, int pos, uint32_t *out_best_id) { (void)m; (void)token_id; (void)pos; (void)out_best_id; return false; }
static inline bool cheetah_metal_verify_k(cheetah_qwen_model_t *m, const uint32_t *tokens, int start_pos, int k, uint32_t *out_best_ids) { (void)m; (void)tokens; (void)start_pos; (void)k; (void)out_best_ids; return false; }
static inline void cheetah_metal_rollback_state(void) {}
static inline bool cheetah_metal_matbatch(const void *w, cheetah_dtype_t dtype, const float *x_batch, float *out_batch,
                                          size_t n_tokens, size_t rows, size_t cols) {
    (void)w; (void)dtype; (void)x_batch; (void)out_batch; (void)n_tokens; (void)rows; (void)cols;
    return false;
}
#endif
int cheetah_compress_kora4_smart(const char *in_kora4_path, const char *out_kora4_path);
void cheetah_pack_b158(const int8_t *ternary, uint8_t *packed, size_t n);
float cheetah_dot_b158_lut(const uint8_t *packed_ternary, const float *x, size_t n, float scale);

/* Adaptive PSI + cachestat() + Async Prefetch Pager (src/pager.c) */
double cheetah_read_psi_avg10(void);
double cheetah_read_io_psi_avg10(void);
bool cheetah_detect_ssd(const char *path);
bool cheetah_probe_cachestat(int fd, size_t offset, size_t len,
                             size_t *out_resident_pages, size_t *out_evicted_pages);
void cheetah_pager_prefetch_async(int fd, void *addr, size_t len, cheetah_pager_stats_t *st);
void cheetah_pager_release_layer(void *addr, size_t len, bool pinned_hot, cheetah_pager_stats_t *st);

/* Zero-Side-Effect Isolation: O_DIRECT Ring, SCHED_IDLE, IOPRIO_IDLE, Thermal, KORA4 (src/zero_impact.c) */
bool cheetah_apply_sched_idle(void);
bool cheetah_apply_ioprio_idle(void);
int cheetah_read_cpu_temp_mc(void);
bool cheetah_thermal_pace(int limit_mc, cheetah_pager_stats_t *st);
int cheetah_direct_ring_open(cheetah_direct_ring_t *ring, const char *path, size_t slot_cap, bool want_direct);
void cheetah_direct_ring_close(cheetah_direct_ring_t *ring);
const void *cheetah_direct_ring_read_extent(cheetah_direct_ring_t *ring, uint64_t aligned_offset,
                                            size_t byte_len, cheetah_pager_stats_t *st);
void cheetah_direct_ring_prefetch(cheetah_direct_ring_t *ring, uint64_t aligned_offset, size_t byte_len);
int cheetah_q8_kv_arena_init(cheetah_q8_kv_arena_t *kv, int n_layers, int n_kv_heads, int head_dim, int max_seq);
void cheetah_q8_kv_arena_free(cheetah_q8_kv_arena_t *kv);
void cheetah_q8_kv_store(cheetah_q8_kv_arena_t *kv, int layer, int pos, const float *k, const float *v);
void cheetah_q8_kv_load(const cheetah_q8_kv_arena_t *kv, int layer, int pos, int kv_head,
                        float *k_out, float *v_out);
int cheetah_parse_hf_config_json(const char *config_json_path, kora4_header_t *meta);
int cheetah_convert_safetensors_to_kora4(const char * const *shard_paths, int n_shards,
                                         const char *out_kora4_path, const kora4_header_t *meta);

/* Byte-Level BPE Tokenizer (src/tokenizer.c) */
void cheetah_bpe_init_byte_fallback(cheetah_bpe_t *bpe);
int cheetah_bpe_load_json(cheetah_bpe_t *bpe, const char *json_path);
void cheetah_bpe_free(cheetah_bpe_t *bpe);
int cheetah_bpe_add_merge(cheetah_bpe_t *bpe, uint32_t left, uint32_t right, const char *merged_str);
size_t cheetah_bpe_encode(const cheetah_bpe_t *bpe, const char *text, uint32_t *out_ids, size_t max_ids);
size_t cheetah_bpe_decode(const cheetah_bpe_t *bpe, const uint32_t *ids, size_t n_ids,
                          char *out_text, size_t out_cap);

/* Complete Qwen 2.5 & Qwen 3.5 - 3.8 Forward Graph (src/transformer.c) */
void cheetah_rmsnorm(float *out, const float *x, const float *weight, size_t n, float eps);
void cheetah_rmsnorm_ex(float *out, const float *x, const float *weight, size_t n, float eps, bool zero_centered);
void cheetah_apply_qk_norm(float *vec, int n_heads, int head_dim, const float *weight, float eps, bool zero_centered);
void cheetah_apply_rope(float *q, float *k, int n_heads, int n_kv_heads, int head_dim, int pos, float theta);
void cheetah_short_conv1d_silu_step(float *conv_hist3, const float *conv_w4,
                                    float *q, float *k, float *v, size_t q_dim, size_t kv_dim);
void cheetah_rmsnorm_gated(float *att_o, const float *z_gate, const float *norm_w,
                           int n_heads, int head_dim, float eps, bool zero_centered);
void cheetah_gated_deltanet_step(float *state, const float *q, const float *k, const float *v,
                                 const float *alpha_decay, const float *beta_lr,
                                 float *out, int n_heads, int n_kv_heads, int head_dim);
void cheetah_qwen_reset_state(cheetah_qwen_model_t *m);
int cheetah_qwen_open(cheetah_qwen_model_t *m, const char *kora4_path, size_t ring_slot_bytes, bool direct_io);
void cheetah_qwen_close(cheetah_qwen_model_t *m);
void cheetah_qwen_build_vocab_mask(cheetah_qwen_model_t *m, const cheetah_bpe_t *bpe);
int cheetah_qwen_forward_token(cheetah_qwen_model_t *m, uint32_t token_id, int pos,
                               const uint32_t *allowed_tokens, size_t n_allowed,
                               float *out_logits, uint32_t *out_mtp_draft, cheetah_pager_stats_t *st);
int cheetah_qwen_prefill_batch(cheetah_qwen_model_t *m, const uint32_t *token_ids, size_t n_tokens,
                               int start_pos, float *out_last_logits, uint32_t *out_mtp_draft,
                               cheetah_pager_stats_t *st);
uint32_t cheetah_sample_top_p(const float *logits, size_t vocab_size, float temperature, float top_p, uint64_t *rng);
int cheetah_build_synthetic_qwen_moe_kora4(const char *path);
int cheetah_build_synthetic_qwen38_hybrid_kora4(const char *path);

/* Zero-Materialization Safetensors Loader (src/safetensors.c) */
int cheetah_safetensors_open(const char *path, cheetah_safetensors_t *st);
void cheetah_safetensors_close(cheetah_safetensors_t *st);
const cheetah_tensor_info_t *cheetah_safetensors_find(const cheetah_safetensors_t *st, const char *name);
const void *cheetah_safetensors_ptr(const cheetah_safetensors_t *st, const cheetah_tensor_info_t *t);

/* Engine & Self-Test (src/engine.c) */
int cheetah_engine_init(cheetah_engine_t *eng, const char *model_path,
                        const char *kv_cache_path, size_t mem_budget_mb,
                        bool kv_q8, bool psi_guard);
void cheetah_engine_configure_isolation(cheetah_engine_t *eng, bool direct_io,
                                        bool sched_idle, bool ioprio_idle, int thermal_limit_c);
void cheetah_engine_free(cheetah_engine_t *eng);
int cheetah_autoload_tokenizer(cheetah_engine_t *eng, const char *model_path);
void cheetah_moe_select_topk(const float *router_logits, int num_experts, int k, int *out_indices);
size_t cheetah_sparse_ffn_forward(const float *w_rows, const bool *hot_mask,
                                  const float *predictor_scores, float threshold,
                                  const float *x, float *out, size_t hidden_dim, size_t ffn_dim);
size_t cheetah_fsm_allowed_tokens(cheetah_fsm_state_t state, const uint32_t *vocab_classes,
                                  size_t vocab_size, uint32_t *out_allowed);
int cheetah_kv_q8_save_snapshot(const char *path, const float *kv_data, size_t len);
int cheetah_kv_q8_mmap_Verify(const char *path, size_t expected_len, float *out_first_val);
typedef void (*cheetah_token_cb_t)(const char *utf8_piece, void *userdata);

int cheetah_engine_generate(cheetah_engine_t *eng, const char *system_prompt,
                            const char *user_prompt, int max_tokens, bool force_json,
                            char *out_buf, size_t out_cap);
int cheetah_engine_generate_stream(cheetah_engine_t *eng, const char *system_prompt,
                                   const char *user_prompt, int max_tokens, float temperature,
                                   bool force_json, cheetah_token_cb_t on_token, void *userdata,
                                   double *out_ttft_ms, char *out_buf, size_t out_cap);
int cheetah_run_self_test(void);

/* OpenAI HTTP + MCP Server (src/server.c) */
int cheetah_serve_http(cheetah_engine_t *eng, const char *host, int port, int idle_ttl_sec);
int cheetah_serve_mcp_stdio(cheetah_engine_t *eng);

#endif /* KORA_CHEETAH_H */
