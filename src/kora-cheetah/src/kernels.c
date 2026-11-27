#define _DEFAULT_SOURCE
#include "cheetah.h"
#include "compat.h"
#include <math.h>
#include <pthread.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

cheetah_simd_t cheetah_detect_simd(void) {
#if defined(__aarch64__)
    return SIMD_NEON;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx2")) {
        return SIMD_AVX2;
    }
    if (__builtin_cpu_supports("sse4.2")) {
        return SIMD_SSE42;
    }
    return SIMD_SCALAR;
#else
    return SIMD_SCALAR;
#endif
}

const char *cheetah_simd_name(cheetah_simd_t mode) {
    switch (mode) {
        case SIMD_AVX2:  return "avx2";
        case SIMD_SSE42: return "sse4.2";
        case SIMD_NEON:  return "neon";
        default:         return "scalar";
    }
}

float cheetah_bf16_to_f32(uint16_t v) {
    uint32_t bits = ((uint32_t)v) << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

float cheetah_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

#if !defined(__aarch64__)
static float dot_f32_scalar(const float *a, const float *b, size_t n) {
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        sum0 += a[i] * b[i];
        sum1 += a[i + 1] * b[i + 1];
        sum2 += a[i + 2] * b[i + 2];
        sum3 += a[i + 3] * b[i + 3];
    }
    float total = (sum0 + sum1) + (sum2 + sum3);
    for (; i < n; i++) {
        total += a[i] * b[i];
    }
    return total;
}
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("sse4.2")))
static float dot_f32_sse42(const float *a, const float *b, size_t n) {
    __m128 acc = _mm_setzero_ps();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    }
    float tmp[4];
    _mm_storeu_ps(tmp, acc);
    float sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

__attribute__((target("avx2,fma")))
static float dot_f32_avx2(const float *a, const float *b, size_t n) {
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, acc);
    float sum = ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) + ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}
#endif

float cheetah_dot_f32(const float *a, const float *b, size_t n) {
#if defined(__aarch64__)
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(acc);
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    cheetah_simd_t mode = cheetah_detect_simd();
    if (mode == SIMD_AVX2) return dot_f32_avx2(a, b, n);
    if (mode == SIMD_SSE42) return dot_f32_sse42(a, b, n);
    return dot_f32_scalar(a, b, n);
#else
    return dot_f32_scalar(a, b, n);
#endif
}

void cheetah_quantize_q4_0(const float *src, cheetah_block_q4_0_t *dst, size_t n) {
    size_t nb = n / CHEETAH_Q4_BLOCK;
    for (size_t b = 0; b < nb; b++) {
        const float *xb = src + b * CHEETAH_Q4_BLOCK;
        float amax = 0.0f;
        for (int i = 0; i < CHEETAH_Q4_BLOCK; i++) {
            float av = fabsf(xb[i]);
            if (av > amax) amax = av;
        }
        float d = amax / 7.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].scale = d;
        for (int j = 0; j < 16; j++) {
            int v0 = (int)roundf(xb[j] * id) + 8;
            int v1 = (int)roundf(xb[j + 16] * id) + 8;
            if (v0 < 0) v0 = 0; else if (v0 > 15) v0 = 15;
            if (v1 < 0) v1 = 0; else if (v1 > 15) v1 = 15;
            dst[b].qs[j] = (uint8_t)(v0 | (v1 << 4));
        }
    }
}

float cheetah_dot_q4_0_f32(const cheetah_block_q4_0_t *blocks, const float *x, size_t n) {
    size_t nb = n / CHEETAH_Q4_BLOCK;
    float total = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        const float *xb = x + b * CHEETAH_Q4_BLOCK;
        const uint8_t *qs = blocks[b].qs;
        float block_sum = 0.0f;
        for (int j = 0; j < 16; j++) {
            int q0 = (int)(qs[j] & 0x0Fu) - 8;
            int q1 = (int)(qs[j] >> 4) - 8;
            block_sum += (float)q0 * xb[j] + (float)q1 * xb[j + 16];
        }
        total += block_sum * blocks[b].scale;
    }
    return total;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
/* Non-temporal streaming load (MOVNTDQA) prevents weight streaming from evicting OS UI L2/L3 cache */
__attribute__((target("sse4.2")))
static void nt_load_16b(const uint8_t *src, uint8_t dst[16]) {
    uintptr_t addr = (uintptr_t)src;
    if ((addr & 15u) == 0) {
        __m128i v = _mm_stream_load_si128((__m128i *)addr);
        _mm_storeu_si128((__m128i *)dst, v);
    } else {
        memcpy(dst, src, 16);
    }
}

__attribute__((target("avx2,fma")))
static float dot_q4_0_avx2(const cheetah_block_q4_0_t *blocks, const float *x, size_t nb) {
    __m256 acc = _mm256_setzero_ps();
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i eight   = _mm256_set1_epi32(8);

    for (size_t b = 0; b < nb; b++) {
        const float *xb = x + b * CHEETAH_Q4_BLOCK;
        uint8_t qs_buf[16];
        nt_load_16b(blocks[b].qs, qs_buf);
        __m128i raw = _mm_loadu_si128((const __m128i *)qs_buf);
        __m128i lo8 = _mm_and_si128(raw, mask_lo);
        __m128i hi8 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);

        __m256 vscale = _mm256_set1_ps(blocks[b].scale);

        __m256 q_lo0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo8), eight));
        __m256 q_lo1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo8, 8)), eight));
        __m256 q_hi0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi8), eight));
        __m256 q_hi1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi8, 8)), eight));

        __m256 bsum = _mm256_mul_ps(q_lo0, _mm256_loadu_ps(xb + 0));
        bsum = _mm256_fmadd_ps(q_lo1, _mm256_loadu_ps(xb + 8), bsum);
        bsum = _mm256_fmadd_ps(q_hi0, _mm256_loadu_ps(xb + 16), bsum);
        bsum = _mm256_fmadd_ps(q_hi1, _mm256_loadu_ps(xb + 24), bsum);
        acc = _mm256_fmadd_ps(bsum, vscale, acc);
    }

    float tmp[8];
    _mm256_storeu_ps(tmp, acc);
    return ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) + ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
}
#endif

float cheetah_dot_q4_0_nt_f32(const cheetah_block_q4_0_t *blocks, const float *x, size_t n) {
    size_t nb = n / CHEETAH_Q4_BLOCK;
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int16x8_t eight16  = vdupq_n_s16(8);

    for (size_t b = 0; b < nb; b++) {
        __builtin_prefetch(blocks[b].qs, 0, 0);
        const float *xb = x + b * CHEETAH_Q4_BLOCK;
        uint8x16_t raw = vld1q_u8(blocks[b].qs);
        uint8x16_t lo8 = vandq_u8(raw, mask_lo);
        uint8x16_t hi8 = vshrq_n_u8(raw, 4);

        int16x8_t lo_a = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(lo8))), eight16);
        int16x8_t lo_b = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(lo8))), eight16);
        int16x8_t hi_a = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(hi8))), eight16);
        int16x8_t hi_b = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(hi8))), eight16);

        float32x4_t s0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_a))),  vld1q_f32(xb + 0));
        float32x4_t s1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_a))), vld1q_f32(xb + 4));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_b))),  vld1q_f32(xb + 8));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_b))), vld1q_f32(xb + 12));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_a))),  vld1q_f32(xb + 16));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_a))), vld1q_f32(xb + 20));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_b))),  vld1q_f32(xb + 24));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_b))), vld1q_f32(xb + 28));

        float32x4_t vsc = vdupq_n_f32(blocks[b].scale);
        acc0 = vfmaq_f32(acc0, s0, vsc);
        acc1 = vfmaq_f32(acc1, s1, vsc);
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    cheetah_simd_t mode = cheetah_detect_simd();
    if (mode == SIMD_AVX2) {
        return dot_q4_0_avx2(blocks, x, nb);
    }
    float total = 0.0f;
    bool has_sse42 = (mode != SIMD_SCALAR);
    for (size_t b = 0; b < nb; b++) {
        const float *xb = x + b * CHEETAH_Q4_BLOCK;
        uint8_t qs_local[16];
        if (has_sse42) nt_load_16b(blocks[b].qs, qs_local);
        else memcpy(qs_local, blocks[b].qs, 16);
        float block_sum = 0.0f;
        for (int j = 0; j < 16; j++) {
            int q0 = (int)(qs_local[j] & 0x0Fu) - 8;
            int q1 = (int)(qs_local[j] >> 4) - 8;
            block_sum += (float)q0 * xb[j] + (float)q1 * xb[j + 16];
        }
        total += block_sum * blocks[b].scale;
    }
    return total;
#else
    return cheetah_dot_q4_0_f32(blocks, x, n);
#endif
}

/* Persistent N-1 core pthread pool for zero-overhead parallel Q4_0 matvec */
#define MAX_POOL_THREADS 16

typedef struct {
    int n_threads;
    bool initialized;
    bool stop;
    bool sched_idle;
    pthread_t workers[MAX_POOL_THREADS];
    int worker_ids[MAX_POOL_THREADS];
    pthread_mutex_t mtx;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    uint64_t job_gen;
    int pending_workers;
    const cheetah_block_q4_0_t *w;
    const float *x;
    float *out;
    size_t rows;
    size_t cols;
} cheetah_pool_t;

static cheetah_pool_t g_pool = {.n_threads = 1, .initialized = false};

static void compute_matvec_slice(const cheetah_block_q4_0_t *w, const float *x, float *out,
                                 size_t rows, size_t cols, int tid, int nthreads) {
    size_t blocks_per_row = cols / CHEETAH_Q4_BLOCK;
    size_t chunk = (rows + (size_t)nthreads - 1u) / (size_t)nthreads;
    size_t r0 = (size_t)tid * chunk;
    size_t r1 = r0 + chunk;
    if (r1 > rows) r1 = rows;
    for (size_t r = r0; r < r1; r++) {
        out[r] = cheetah_dot_q4_0_nt_f32(w + r * blocks_per_row, x, cols);
    }
}

static void *pool_worker_fn(void *arg) {
    int tid = *(int *)arg;
    if (g_pool.sched_idle) {
        cheetah_apply_sched_idle();
    }
    uint64_t seen_gen = 0;
    pthread_mutex_lock(&g_pool.mtx);
    for (;;) {
        while (!g_pool.stop && g_pool.job_gen == seen_gen) {
            pthread_cond_wait(&g_pool.cv_start, &g_pool.mtx);
        }
        if (g_pool.stop) {
            pthread_mutex_unlock(&g_pool.mtx);
            break;
        }
        seen_gen = g_pool.job_gen;
        const cheetah_block_q4_0_t *w = g_pool.w;
        const float *x = g_pool.x;
        float *out = g_pool.out;
        size_t rows = g_pool.rows;
        size_t cols = g_pool.cols;
        int nt = g_pool.n_threads;
        pthread_mutex_unlock(&g_pool.mtx);

        compute_matvec_slice(w, x, out, rows, cols, tid, nt);

        pthread_mutex_lock(&g_pool.mtx);
        g_pool.pending_workers--;
        if (g_pool.pending_workers == 0) {
            pthread_cond_signal(&g_pool.cv_done);
        }
    }
    return NULL;
}

void cheetah_threadpool_shutdown(void) {
    if (!g_pool.initialized) return;
    pthread_mutex_lock(&g_pool.mtx);
    g_pool.stop = true;
    pthread_cond_broadcast(&g_pool.cv_start);
    pthread_mutex_unlock(&g_pool.mtx);
    for (int i = 1; i < g_pool.n_threads; i++) {
        pthread_join(g_pool.workers[i], NULL);
    }
    pthread_mutex_destroy(&g_pool.mtx);
    pthread_cond_destroy(&g_pool.cv_start);
    pthread_cond_destroy(&g_pool.cv_done);
    g_pool.initialized = false;
    g_pool.n_threads = 1;
}

void cheetah_threadpool_init(int n_threads, bool sched_idle) {
    cheetah_threadpool_shutdown();
    if (n_threads <= 0) {
        long cores = cheetah_num_cores();
        n_threads = (cores > 2) ? (int)(cores - 1) : ((cores == 2) ? 2 : 1);
    }
    if (n_threads > MAX_POOL_THREADS) n_threads = MAX_POOL_THREADS;
    g_pool.n_threads = n_threads;
    g_pool.sched_idle = sched_idle;
    if (n_threads <= 1) return;

    pthread_mutex_init(&g_pool.mtx, NULL);
    pthread_cond_init(&g_pool.cv_start, NULL);
    pthread_cond_init(&g_pool.cv_done, NULL);
    g_pool.stop = false;
    g_pool.job_gen = 0;
    g_pool.pending_workers = 0;
    g_pool.initialized = true;

    for (int i = 1; i < n_threads; i++) {
        g_pool.worker_ids[i] = i;
        if (pthread_create(&g_pool.workers[i], NULL, pool_worker_fn, &g_pool.worker_ids[i]) != 0) {
            g_pool.n_threads = i;
            break;
        }
    }
}

int cheetah_threadpool_num_threads(void) {
    return g_pool.n_threads > 0 ? g_pool.n_threads : 1;
}

void cheetah_matvec_q4_0_nt(const cheetah_block_q4_0_t *w, const float *x, float *out,
                            size_t rows, size_t cols) {
    if (!g_pool.initialized || g_pool.n_threads <= 1 || rows < 32) {
        compute_matvec_slice(w, x, out, rows, cols, 0, 1);
        return;
    }

    pthread_mutex_lock(&g_pool.mtx);
    g_pool.w = w;
    g_pool.x = x;
    g_pool.out = out;
    g_pool.rows = rows;
    g_pool.cols = cols;
    g_pool.pending_workers = g_pool.n_threads - 1;
    g_pool.job_gen++;
    pthread_cond_broadcast(&g_pool.cv_start);
    pthread_mutex_unlock(&g_pool.mtx);

    /* Main thread executes slice 0 concurrently */
    compute_matvec_slice(w, x, out, rows, cols, 0, g_pool.n_threads);

    pthread_mutex_lock(&g_pool.mtx);
    while (g_pool.pending_workers > 0) {
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mtx);
    }
    pthread_mutex_unlock(&g_pool.mtx);
}

/* Pack ternary {-1, 0, +1} into 2 bits per weight (0=-1, 1=0, 2=+1), 4 weights per byte */
void cheetah_pack_b158(const int8_t *ternary, uint8_t *packed, size_t n) {
    size_t bytes = (n + 3) / 4;
    for (size_t i = 0; i < bytes; i++) {
        uint8_t b = 0;
        for (size_t k = 0; k < 4; k++) {
            size_t idx = i * 4 + k;
            int8_t w = (idx < n) ? ternary[idx] : 0;
            uint8_t code = (w < 0) ? 0u : ((w > 0) ? 2u : 1u);
            b |= (uint8_t)(code << (k * 2));
        }
        packed[i] = b;
    }
}

/* Multiplication-free BitNet b1.58 LUT kernel: inner loop uses pure addition/subtraction */
float cheetah_dot_b158_lut(const uint8_t *packed_ternary, const float *x, size_t n, float scale) {
    float acc = 0.0f;
    size_t i = 0;
    size_t full_groups = n / 4;
    for (size_t g = 0; g < full_groups; g++, i += 4) {
        uint8_t code_byte = packed_ternary[g];
        /* Build 4-element group sum without FPU multiplication */
        for (int k = 0; k < 4; k++) {
            uint8_t c = (code_byte >> (k * 2)) & 0x03u;
            if (c == 2u) {
                acc += x[i + k];
            } else if (c == 0u) {
                acc -= x[i + k];
            }
        }
    }
    if (i < n) {
        uint8_t code_byte = packed_ternary[full_groups];
        for (int k = 0; i + k < n; k++) {
            uint8_t c = (code_byte >> (k * 2)) & 0x03u;
            if (c == 2u) acc += x[i + k];
            else if (c == 0u) acc -= x[i + k];
        }
    }
    return acc * scale;
}
