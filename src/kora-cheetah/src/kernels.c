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
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    /* Hardware FP16->FP32: one vcvt on Apple Silicon / ARMv8.2+. */
    float16x4_t hv = vreinterpret_f16_u16(vdup_n_u16(h));
    return vgetq_lane_f32(vcvt_f32_f16(hv), 0);
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    if (exp - 1u < 30u) { /* fast path: normal numbers (all Q4 scales) */
        uint32_t bits = sign | ((exp + 112u) << 23) | (mant << 13);
        float out;
        memcpy(&out, &bits, sizeof(out));
        return out;
    }
    uint32_t bits;
    if (exp == 0 && mant == 0) bits = sign;
    else if (exp == 0) {
        exp = 1;
        while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
        mant &= 0x03FFu;
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    } else bits = sign | 0x7F800000u | (mant << 13);
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

uint16_t cheetah_f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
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

__attribute__((target("avx2,fma,f16c")))
static float dot_q4_0_f16_avx2(const cheetah_block_q4_0_f16_t *blocks, const float *x, size_t nb) {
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
        __m256 vscale = _mm256_set1_ps(_cvtsh_ss(blocks[b].scale_f16));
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

float cheetah_dot_q4_0_f16_f32(const cheetah_block_q4_0_f16_t *blocks, const float *x, size_t n) {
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
        total += block_sum * cheetah_f16_to_f32(blocks[b].scale_f16);
    }
    return total;
}
float cheetah_dot_q4_0_f16_nt_f32(const cheetah_block_q4_0_f16_t *blocks, const float *x, size_t n) {
    size_t nb = n / CHEETAH_Q4_BLOCK;
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int16x8_t eight16 = vdupq_n_s16(8);
    for (size_t b = 0; b < nb; b++) {
        __builtin_prefetch(blocks[b + (b + 4 < nb ? 4 : 0)].qs, 0, 0);
        const float *xb = x + b * CHEETAH_Q4_BLOCK;
        uint8x16_t raw = vld1q_u8(blocks[b].qs);
        uint8x16_t lo8 = vandq_u8(raw, mask_lo);
        uint8x16_t hi8 = vshrq_n_u8(raw, 4);
        int16x8_t lo_a = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(lo8))), eight16);
        int16x8_t lo_b = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(lo8))), eight16);
        int16x8_t hi_a = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(hi8))), eight16);
        int16x8_t hi_b = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(hi8))), eight16);
        float32x4_t r0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_a))),  vld1q_f32(xb + 0));
        float32x4_t r1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_a))), vld1q_f32(xb + 4));
        r0 = vfmaq_f32(r0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_b))),  vld1q_f32(xb + 8));
        r1 = vfmaq_f32(r1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_b))), vld1q_f32(xb + 12));
        r0 = vfmaq_f32(r0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_a))),  vld1q_f32(xb + 16));
        r1 = vfmaq_f32(r1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_a))), vld1q_f32(xb + 20));
        r0 = vfmaq_f32(r0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_b))),  vld1q_f32(xb + 24));
        r1 = vfmaq_f32(r1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_b))), vld1q_f32(xb + 28));
        float vsc = cheetah_f16_to_f32(blocks[b].scale_f16);
        acc0 = vfmaq_f32(acc0, r0, vdupq_n_f32(vsc));
        acc1 = vfmaq_f32(acc1, r1, vdupq_n_f32(vsc));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (cheetah_detect_simd() == SIMD_AVX2) return dot_q4_0_f16_avx2(blocks, x, nb);
    return cheetah_dot_q4_0_f16_f32(blocks, x, n);
#else
    return cheetah_dot_q4_0_f16_f32(blocks, x, n);
#endif
}


void cheetah_matvec_q4_0_f16_nt(const cheetah_block_q4_0_f16_t *w, const float *x, float *out,
                                size_t rows, size_t cols) {
    cheetah_matbatch_q4_0_f16_nt(w, x, out, 1, rows, cols);
}

/*
 * 3-bit NormalFloat (Q3_NF): 8 Gaussian-Laplace optimal levels with exact 0.0f
 * Packed 32 weights -> 12 bytes (96 bits) + 2-byte FP16 scale = 14 bytes/32 weights (3.5 bits/weight).
 */
static const float k_q3_nf_lut[8] = {
    -1.0000f, -0.5850f, -0.2950f, -0.0950f,
     0.0000f,  0.1650f,  0.4400f,  1.0000f
};

void cheetah_quantize_q3_nf_imatrix(const float *src, cheetah_block_q3_nf_t *dst, size_t n,
                                    const float *col_imp, size_t cols) {
    if (!col_imp || cols == 0) {
        cheetah_quantize_q3_nf(src, dst, n);
        return;
    }
    size_t nb = n / CHEETAH_Q4_BLOCK;
    size_t bpr = cols / CHEETAH_Q4_BLOCK;
    const float mults[4] = {0.74f, 0.84f, 0.92f, 1.00f};
    for (size_t b = 0; b < nb; b++) {
        const float *xb = src + b * CHEETAH_Q4_BLOCK;
        const float *ib = col_imp + (b % bpr) * CHEETAH_Q4_BLOCK;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float av = fabsf(xb[i]);
            if (av > amax) amax = av;
        }
        if (amax < 1e-12f) {
            memset(&dst[b], 0, sizeof(dst[b]));
            continue;
        }
        int best_q[32];
        float best_scale = amax;
        float best_err = 1e30f;
        for (int m = 0; m < 4; m++) {
            float sc = amax * mults[m];
            float inv = 1.0f / sc;
            int qtmp[32];
            float num = 0.0f, den = 0.0f;
            for (int i = 0; i < 32; i++) {
                float v = xb[i] * inv;
                int bc = 4;
                float be = fabsf(v - k_q3_nf_lut[4]);
                for (int c = 0; c < 8; c++) {
                    float e = fabsf(v - k_q3_nf_lut[c]);
                    if (e < be) { be = e; bc = c; }
                }
                qtmp[i] = bc;
                float w = ib[i] + 1e-4f;
                num += w * xb[i] * k_q3_nf_lut[bc];
                den += w * k_q3_nf_lut[bc] * k_q3_nf_lut[bc];
            }
            float sc_opt = (den > 1e-12f) ? (num / den) : sc;
            if (sc_opt <= 0.0f) sc_opt = sc;
            float err = 0.0f;
            for (int i = 0; i < 32; i++) {
                float d = xb[i] - sc_opt * k_q3_nf_lut[qtmp[i]];
                err += (ib[i] + 1e-4f) * d * d;
            }
            if (err < best_err) {
                best_err = err;
                best_scale = sc_opt;
                memcpy(best_q, qtmp, sizeof(best_q));
            }
        }
        dst[b].scale_f16 = cheetah_f32_to_f16(best_scale);
        for (int g = 0; g < 4; g++) {
            uint32_t bits24 = 0;
            for (int k = 0; k < 8; k++) {
                bits24 |= ((uint32_t)best_q[g * 8 + k] & 7u) << (k * 3);
            }
            dst[b].qs[g * 3 + 0] = (uint8_t)(bits24 & 0xFFu);
            dst[b].qs[g * 3 + 1] = (uint8_t)((bits24 >> 8) & 0xFFu);
            dst[b].qs[g * 3 + 2] = (uint8_t)((bits24 >> 16) & 0xFFu);
        }
    }
}

void cheetah_quantize_q3_nf(const float *src, cheetah_block_q3_nf_t *dst, size_t n) {
    size_t nb = n / CHEETAH_Q4_BLOCK;
    for (size_t b = 0; b < nb; b++) {
        const float *xb = src + b * CHEETAH_Q4_BLOCK;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float av = fabsf(xb[i]);
            if (av > amax) amax = av;
        }
        dst[b].scale_f16 = cheetah_f32_to_f16(amax);
        float inv = (amax > 1e-12f) ? (1.0f / amax) : 0.0f;
        for (int g = 0; g < 4; g++) {
            uint32_t bits24 = 0;
            for (int k = 0; k < 8; k++) {
                float v = xb[g * 8 + k] * inv;
                int best = 4;
                float best_err = fabsf(v - k_q3_nf_lut[4]);
                for (int c = 0; c < 8; c++) {
                    float err = fabsf(v - k_q3_nf_lut[c]);
                    if (err < best_err) { best_err = err; best = c; }
                }
                bits24 |= ((uint32_t)best & 7u) << (k * 3);
            }
            dst[b].qs[g * 3 + 0] = (uint8_t)(bits24 & 0xFFu);
            dst[b].qs[g * 3 + 1] = (uint8_t)((bits24 >> 8) & 0xFFu);
            dst[b].qs[g * 3 + 2] = (uint8_t)((bits24 >> 16) & 0xFFu);
        }
    }
}

float cheetah_dot_q3_nf_f32(const cheetah_block_q3_nf_t *blocks, const float *x, size_t n) {
    size_t nb = n / CHEETAH_Q4_BLOCK;
#if defined(__aarch64__)
    float32x4_t tot0 = vdupq_n_f32(0.0f);
    float32x4_t tot1 = vdupq_n_f32(0.0f);
    for (size_t b = 0; b < nb; b++) {
        __builtin_prefetch(&blocks[b + 2], 0, 0);
        float scale = cheetah_f16_to_f32(blocks[b].scale_f16);
        if (scale == 0.0f) continue;
        const float *xb = x + b * CHEETAH_Q4_BLOCK;
        const uint8_t *qs = blocks[b].qs;
        float32x4_t b0 = vdupq_n_f32(0.0f);
        float32x4_t b1 = vdupq_n_f32(0.0f);
        for (int g = 0; g < 4; g++) {
            uint32_t bits24 = (uint32_t)qs[g * 3 + 0] |
                              ((uint32_t)qs[g * 3 + 1] << 8) |
                              ((uint32_t)qs[g * 3 + 2] << 16);
            float w_arr[8] = {
                k_q3_nf_lut[(bits24 >>  0) & 7u], k_q3_nf_lut[(bits24 >>  3) & 7u],
                k_q3_nf_lut[(bits24 >>  6) & 7u], k_q3_nf_lut[(bits24 >>  9) & 7u],
                k_q3_nf_lut[(bits24 >> 12) & 7u], k_q3_nf_lut[(bits24 >> 15) & 7u],
                k_q3_nf_lut[(bits24 >> 18) & 7u], k_q3_nf_lut[(bits24 >> 21) & 7u]
            };
            const float *xg = xb + g * 8;
            b0 = vfmaq_f32(b0, vld1q_f32(w_arr + 0), vld1q_f32(xg + 0));
            b1 = vfmaq_f32(b1, vld1q_f32(w_arr + 4), vld1q_f32(xg + 4));
        }
        float32x4_t vsc = vdupq_n_f32(scale);
        tot0 = vfmaq_f32(tot0, b0, vsc);
        tot1 = vfmaq_f32(tot1, b1, vsc);
    }
    return vaddvq_f32(vaddq_f32(tot0, tot1));
#else
    float total = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        float scale = cheetah_f16_to_f32(blocks[b].scale_f16);
        if (scale == 0.0f) continue;
        const float *xb = x + b * CHEETAH_Q4_BLOCK;
        const uint8_t *qs = blocks[b].qs;
        float bsum = 0.0f;
        for (int g = 0; g < 4; g++) {
            uint32_t bits24 = (uint32_t)qs[g * 3 + 0] |
                              ((uint32_t)qs[g * 3 + 1] << 8) |
                              ((uint32_t)qs[g * 3 + 2] << 16);
            const float *xg = xb + g * 8;
            bsum += k_q3_nf_lut[(bits24 >>  0) & 7u] * xg[0] +
                    k_q3_nf_lut[(bits24 >>  3) & 7u] * xg[1] +
                    k_q3_nf_lut[(bits24 >>  6) & 7u] * xg[2] +
                    k_q3_nf_lut[(bits24 >>  9) & 7u] * xg[3] +
                    k_q3_nf_lut[(bits24 >> 12) & 7u] * xg[4] +
                    k_q3_nf_lut[(bits24 >> 15) & 7u] * xg[5] +
                    k_q3_nf_lut[(bits24 >> 18) & 7u] * xg[6] +
                    k_q3_nf_lut[(bits24 >> 21) & 7u] * xg[7];
        }
        total += bsum * scale;
    }
    return total;
#endif
}

/* Persistent N-1 core pthread pool for zero-overhead parallel Q4_0 / Q3_NF matvec */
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
    const void *w;
    cheetah_dtype_t dtype;
    const float *x;
    const int8_t *xq;
    const float *xs;
    float *out;
    size_t n_tokens;
    size_t rows;
    size_t cols;
} cheetah_pool_t;

static cheetah_pool_t g_pool = {.n_threads = 1, .initialized = false};

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
static void quantize_x_q8_for_sdot(const float *x_batch, int8_t *xq, float *xs, size_t n_tokens, size_t cols) {
    size_t nb = cols / CHEETAH_Q4_BLOCK;
    for (size_t t = 0; t < n_tokens; t++) {
        const float *xt = x_batch + t * cols;
        int8_t *qt = xq + t * cols;
        float *st = xs + t * nb;
        for (size_t b = 0; b < nb; b++) {
            const float *xb = xt + b * 32;
            float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(vld1q_f32(xb+0)), vabsq_f32(vld1q_f32(xb+4))),
                                       vmaxq_f32(vabsq_f32(vld1q_f32(xb+8)), vabsq_f32(vld1q_f32(xb+12))));
            float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(vld1q_f32(xb+16)), vabsq_f32(vld1q_f32(xb+20))),
                                       vmaxq_f32(vabsq_f32(vld1q_f32(xb+24)), vabsq_f32(vld1q_f32(xb+28))));
            float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
            float sc = amax / 127.0f;
            float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
            st[b] = sc;
            float32x4_t vinv = vdupq_n_f32(inv);
            for (int k = 0; k < 32; k += 8) {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + k), vinv));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + k + 4), vinv));
                int16x8_t i16 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                vst1_s8(qt + b * 32 + k, vqmovn_s16(i16));
            }
        }
    }
}

static float dot_q4_sdot(const uint8_t *qs_base, size_t stride, const int8_t *xq, const float *xs,
                         size_t nb, bool is_f16) {
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t eight8   = vdupq_n_s8(8);
    float total = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        const uint8_t *blk = qs_base + b * stride;
        __builtin_prefetch(blk + stride * 2, 0, 0);
        float w_sc;
        const uint8_t *qs;
        if (is_f16) {
            const cheetah_block_q4_0_f16_t *p = (const cheetah_block_q4_0_f16_t *)blk;
            w_sc = cheetah_f16_to_f32(p->scale_f16);
            qs = p->qs;
        } else {
            const cheetah_block_q4_0_t *p = (const cheetah_block_q4_0_t *)blk;
            w_sc = p->scale;
            qs = p->qs;
        }
        uint8x16_t raw = vld1q_u8(qs);
        int8x16_t lo8 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_lo)), eight8);
        int8x16_t hi8 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), eight8);
        int32x4_t acc = vdotq_s32(vdupq_n_s32(0), lo8, vld1q_s8(xq + b * 32));
        acc = vdotq_s32(acc, hi8, vld1q_s8(xq + b * 32 + 16));
        total += (float)vaddvq_s32(acc) * (w_sc * xs[b]);
    }
    return total;
}
#endif

static void compute_matbatch_slice(const void *w_raw, cheetah_dtype_t dtype, const float *x_batch,
                                   const int8_t *xq, const float *xs, float *out_batch,
                                   size_t n_tokens, size_t rows, size_t cols, int tid, int nthreads) {
    size_t blocks_per_row = cols / CHEETAH_Q4_BLOCK;
    size_t chunk = (rows + (size_t)nthreads - 1u) / (size_t)nthreads;
    size_t r0 = (size_t)tid * chunk;
    size_t r1 = r0 + chunk;
    if (r1 > rows) r1 = rows;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (xq && xs && (dtype == DTYPE_Q4_0 || dtype == DTYPE_Q4_0_F16)) {
        bool is_f16 = (dtype == DTYPE_Q4_0_F16);
        size_t bsz = is_f16 ? sizeof(cheetah_block_q4_0_f16_t) : sizeof(cheetah_block_q4_0_t);
        const uint8_t *wb = (const uint8_t *)w_raw;
        for (size_t r = r0; r < r1; r++) {
            const uint8_t *w_row = wb + r * blocks_per_row * bsz;
            for (size_t t = 0; t < n_tokens; t++) {
                out_batch[t * rows + r] = dot_q4_sdot(w_row, bsz, xq + t * cols, xs + t * blocks_per_row, blocks_per_row, is_f16);
            }
        }
        return;
    }
#endif
    if (dtype == DTYPE_Q4_0_F16) {
        const cheetah_block_q4_0_f16_t *w16 = (const cheetah_block_q4_0_f16_t *)w_raw;
        for (size_t r = r0; r < r1; r++) {
            const cheetah_block_q4_0_f16_t *w_row = w16 + r * blocks_per_row;
            for (size_t t = 0; t < n_tokens; t++) {
                out_batch[t * rows + r] = cheetah_dot_q4_0_f16_nt_f32(w_row, x_batch + t * cols, cols);
            }
        }
    } else if (dtype == DTYPE_Q3_NF) {
        const cheetah_block_q3_nf_t *w3 = (const cheetah_block_q3_nf_t *)w_raw;
        for (size_t r = r0; r < r1; r++) {
            const cheetah_block_q3_nf_t *w_row = w3 + r * blocks_per_row;
            for (size_t t = 0; t < n_tokens; t++) {
                out_batch[t * rows + r] = cheetah_dot_q3_nf_f32(w_row, x_batch + t * cols, cols);
            }
        }
    } else {
        const cheetah_block_q4_0_t *w = (const cheetah_block_q4_0_t *)w_raw;
        for (size_t r = r0; r < r1; r++) {
            const cheetah_block_q4_0_t *w_row = w + r * blocks_per_row;
            for (size_t t = 0; t < n_tokens; t++) {
                out_batch[t * rows + r] = cheetah_dot_q4_0_nt_f32(w_row, x_batch + t * cols, cols);
            }
        }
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
        const void *w = g_pool.w;
        cheetah_dtype_t dtype = g_pool.dtype;
        const float *x = g_pool.x;
        const int8_t *xq = g_pool.xq;
        const float *xs = g_pool.xs;
        float *out = g_pool.out;
        size_t n_toks = g_pool.n_tokens > 0 ? g_pool.n_tokens : 1;
        size_t rows = g_pool.rows;
        size_t cols = g_pool.cols;
        int nt = g_pool.n_threads;
        pthread_mutex_unlock(&g_pool.mtx);

        compute_matbatch_slice(w, dtype, x, xq, xs, out, n_toks, rows, cols, tid, nt);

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

static void dispatch_matbatch_generic(const void *w, cheetah_dtype_t dtype, const float *x_batch, float *out_batch,
                                      size_t n_tokens, size_t rows, size_t cols) {
    if (n_tokens == 0) return;
#ifdef __APPLE__
    if (cheetah_metal_matbatch(w, dtype, x_batch, out_batch, n_tokens, rows, cols)) {
        return;
    }
#endif
    int8_t *xq = NULL;
    float *xs = NULL;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    int8_t xq_stack[16384];
    float xs_stack[512];
    if ((dtype == DTYPE_Q4_0 || dtype == DTYPE_Q4_0_F16) && rows >= 64 && (cols % 32u) == 0) {
        size_t nb = cols / 32u;
        xq = (n_tokens * cols <= sizeof(xq_stack)) ? xq_stack : (int8_t *)malloc(n_tokens * cols);
        xs = (n_tokens * nb <= 512u) ? xs_stack : (float *)malloc(n_tokens * nb * sizeof(float));
        if (xq && xs) quantize_x_q8_for_sdot(x_batch, xq, xs, n_tokens, cols);
    }
#endif
    if (!g_pool.initialized || g_pool.n_threads <= 1 || rows < 32) {
        compute_matbatch_slice(w, dtype, x_batch, xq, xs, out_batch, n_tokens, rows, cols, 0, 1);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        if (xq && xq != xq_stack) free(xq);
        if (xs && xs != xs_stack) free(xs);
#endif
        return;
    }

    pthread_mutex_lock(&g_pool.mtx);
    g_pool.w = w;
    g_pool.dtype = dtype;
    g_pool.x = x_batch;
    g_pool.xq = xq;
    g_pool.xs = xs;
    g_pool.out = out_batch;
    g_pool.n_tokens = n_tokens;
    g_pool.rows = rows;
    g_pool.cols = cols;
    g_pool.pending_workers = g_pool.n_threads - 1;
    g_pool.job_gen++;
    pthread_cond_broadcast(&g_pool.cv_start);
    pthread_mutex_unlock(&g_pool.mtx);

    compute_matbatch_slice(w, dtype, x_batch, xq, xs, out_batch, n_tokens, rows, cols, 0, g_pool.n_threads);

    pthread_mutex_lock(&g_pool.mtx);
    while (g_pool.pending_workers > 0) {
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mtx);
    }
    pthread_mutex_unlock(&g_pool.mtx);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (xq && xq != xq_stack) free(xq);
    if (xs && xs != xs_stack) free(xs);
#endif
}

void cheetah_matbatch_q4_0_nt(const cheetah_block_q4_0_t *w, const float *x_batch, float *out_batch,
                              size_t n_tokens, size_t rows, size_t cols) {
    dispatch_matbatch_generic(w, DTYPE_Q4_0, x_batch, out_batch, n_tokens, rows, cols);
}

void cheetah_matbatch_q4_0_f16_nt(const cheetah_block_q4_0_f16_t *w, const float *x_batch, float *out_batch,
                                  size_t n_tokens, size_t rows, size_t cols) {
    dispatch_matbatch_generic(w, DTYPE_Q4_0_F16, x_batch, out_batch, n_tokens, rows, cols);
}

void cheetah_matbatch_q3_nf_nt(const cheetah_block_q3_nf_t *w, const float *x_batch, float *out_batch,
                               size_t n_tokens, size_t rows, size_t cols) {
    dispatch_matbatch_generic(w, DTYPE_Q3_NF, x_batch, out_batch, n_tokens, rows, cols);
}

void cheetah_matvec_q4_0_nt(const cheetah_block_q4_0_t *w, const float *x, float *out,
                            size_t rows, size_t cols) {
    cheetah_matbatch_q4_0_nt(w, x, out, 1, rows, cols);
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
