#ifdef __APPLE__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "cheetah.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_pso_q4_f16 = nil;
static id<MTLComputePipelineState> g_pso_q4_f32 = nil;
static id<MTLComputePipelineState> g_pso_q3_nf  = nil;
static id<MTLComputePipelineState> g_pso_f32_mv = nil;
static id<MTLComputePipelineState> g_pso_embed  = nil;
static id<MTLComputePipelineState> g_pso_rmsnorm = nil;
static id<MTLComputePipelineState> g_pso_swiglu = nil;
static id<MTLComputePipelineState> g_pso_add    = nil;
static id<MTLComputePipelineState> g_pso_gqa    = nil;
static id<MTLComputePipelineState> g_pso_conv   = nil;
static id<MTLComputePipelineState> g_pso_delta  = nil;
static id<MTLComputePipelineState> g_pso_argmax = nil;
static id<MTLComputePipelineState> g_pso_gate_up_f16 = nil;
static id<MTLComputePipelineState> g_pso_qkv_f16 = nil;
static id<MTLComputePipelineState> g_pso_argmax_k = nil;
static id<MTLComputePipelineState> g_pso_moe_topk = nil;
static id<MTLComputePipelineState> g_pso_moe_mv = nil;
static id<MTLComputePipelineState> g_pso_moe_acc = nil;

static id<MTLBuffer> g_mmap_buf = nil;
static const uint8_t *g_mmap_base = NULL;
static size_t g_mmap_size = 0;

static id<MTLBuffer> g_x_buf = nil;
static size_t g_x_cap = 0;
static id<MTLBuffer> g_out_buf = nil;
static size_t g_out_cap = 0;

/* Persistent 1-CommandBuffer GPU decode state */
typedef struct {
    uint32_t off;
    uint32_t dtype;
    uint32_t rows;
    uint32_t cols;
} MTensorRef;

typedef struct {
    bool is_linear;
    MTensorRef ln1, ln2;
    /* self_attn */
    MTensorRef q_proj, q_bias, k_proj, k_bias, v_proj, v_bias, o_proj, q_norm, k_norm;
    /* linear_attn */
    MTensorRef in_qkv, in_z, in_a, in_b, conv1d, a_log, dt_bias, lin_norm, out_proj;
    /* mlp */
    MTensorRef gate_proj, up_proj, down_proj;
    /* moe */
    MTensorRef moe_gate, sh_gate_w, sh_gate, sh_up, sh_down;
} MLayerDesc;

typedef struct {
    uint32_t gate_off;
    uint32_t up_off;
    uint32_t down_off;
    uint32_t gate_dt;
} MExpertRef;

static bool g_model_ready = false;
static const cheetah_qwen_model_t *g_target_model = NULL;
static uint32_t g_n_layers = 0;
static MLayerDesc g_layers[64];
static MTensorRef g_emb, g_fnorm, g_lmh;
static id<MTLBuffer> g_bx, g_bxn, g_bq, g_bk, g_bv, g_bvo, g_batt, g_bproj, g_bgate, g_bup, g_bffn, g_blogits, g_bargmax;
static id<MTLBuffer> g_bz, g_ba, g_bb, g_bkv_k, g_bkv_v, g_bdn_s, g_bdn_c;
static id<MTLBuffer> g_bmoe_tbl, g_bmoe_rlogits, g_bmoe_idx, g_bmoe_w, g_bsh_gate;
static id<MTLBuffer> g_bdn_s_ckpt, g_bdn_c_ckpt;
static id<MTLBuffer> g_kx, g_kxn, g_kq, g_kk, g_kv, g_kvo, g_katt, g_kproj, g_kgate, g_kup, g_kffn, g_kz, g_ka, g_kb, g_klogits, g_kargmax;
static uint32_t g_k_cap = 0;

static const char *k_metal_src =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct block_q4_f16 { half scale; uchar qs[16]; };\n"
"struct block_q4_f32 { float scale; uchar qs[16]; };\n"
"struct block_q3_nf  { half scale; uchar qs[12]; };\n"
"\n"
"constant float k_q3_lut[8] = {\n"
"    -1.0000f, -0.5850f, -0.2950f, -0.0950f,\n"
"     0.0000f,  0.1650f,  0.4400f,  1.0000f\n"
"};\n"
"\n"
"kernel void matbatch_q4_f16(\n"
"    device const uchar *w_base [[buffer(0)]],\n"
"    device const float *x_batch [[buffer(1)]],\n"
"    device float *out_batch [[buffer(2)]],\n"
"    constant uint4 &dims [[buffer(3)]],\n"
"    device const float *bias [[buffer(4)]],\n"
"    uint2 gid [[threadgroup_position_in_grid]],\n"
"    uint lane [[thread_index_in_simdgroup]])\n"
"{\n"
"    uint rows = dims.x, cols = dims.y, w_off = dims.w, r0 = gid.x * 4u, gid_t = gid.y;\n"
"    if (r0 >= rows) return;\n"
"    uint bpr = cols >> 5;\n"
"    device const block_q4_f16 *wb = (device const block_q4_f16 *)(w_base + w_off);\n"
"    device const float *x = x_batch + (size_t)gid_t * cols;\n"
"    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
"    bool r1_ok = (r0 + 1u < rows), r2_ok = (r0 + 2u < rows), r3_ok = (r0 + 3u < rows);\n"
"    device const block_q4_f16 *w0 = wb + (size_t)r0 * bpr;\n"
"    device const block_q4_f16 *w1 = r1_ok ? (w0 + bpr) : w0;\n"
"    device const block_q4_f16 *w2 = r2_ok ? (w1 + bpr) : w0;\n"
"    device const block_q4_f16 *w3 = r3_ok ? (w2 + bpr) : w0;\n"
"    for (uint b = lane; b < bpr; b += 32) {\n"
"        device const float4 *xf = (device const float4 *)(x + (b << 5));\n"
"        float4 xl0 = xf[0], xl1 = xf[1], xl2 = xf[2], xl3 = xf[3];\n"
"        float4 xh0 = xf[4], xh1 = xf[5], xh2 = xf[6], xh3 = xf[7];\n"
"        #define Q4F16_ROW(wp, acc) { \\\n"
"            float sc = float((wp)[b].scale); \\\n"
"            device const ushort *qp = (device const ushort *)((wp)[b].qs); \\\n"
"            ushort u0 = qp[0], u1 = qp[1], u2 = qp[2], u3 = qp[3], u4 = qp[4], u5 = qp[5], u6 = qp[6], u7 = qp[7]; \\\n"
"            uchar4 q0 = uchar4(u0 & 0xFFu, u0 >> 8, u1 & 0xFFu, u1 >> 8); \\\n"
"            uchar4 q1 = uchar4(u2 & 0xFFu, u2 >> 8, u3 & 0xFFu, u3 >> 8); \\\n"
"            uchar4 q2 = uchar4(u4 & 0xFFu, u4 >> 8, u5 & 0xFFu, u5 >> 8); \\\n"
"            uchar4 q3 = uchar4(u6 & 0xFFu, u6 >> 8, u7 & 0xFFu, u7 >> 8); \\\n"
"            float bs = dot(float4(int4(q0 & 0x0Fu) - 8), xl0) + dot(float4(int4(q0 >> 4) - 8), xh0) \\\n"
"                     + dot(float4(int4(q1 & 0x0Fu) - 8), xl1) + dot(float4(int4(q1 >> 4) - 8), xh1) \\\n"
"                     + dot(float4(int4(q2 & 0x0Fu) - 8), xl2) + dot(float4(int4(q2 >> 4) - 8), xh2) \\\n"
"                     + dot(float4(int4(q3 & 0x0Fu) - 8), xl3) + dot(float4(int4(q3 >> 4) - 8), xh3); \\\n"
"            acc += bs * sc; \\\n"
"        }\n"
"        Q4F16_ROW(w0, acc0);\n"
"        if (r1_ok) Q4F16_ROW(w1, acc1);\n"
"        if (r2_ok) Q4F16_ROW(w2, acc2);\n"
"        if (r3_ok) Q4F16_ROW(w3, acc3);\n"
"        #undef Q4F16_ROW\n"
"    }\n"
"    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);\n"
"    if (lane == 0) {\n"
"        size_t ob = (size_t)gid_t * rows + r0;\n"
"        out_batch[ob] = acc0 + (bias ? bias[r0] : 0.0f);\n"
"        if (r1_ok) out_batch[ob + 1u] = acc1 + (bias ? bias[r0 + 1u] : 0.0f);\n"
"        if (r2_ok) out_batch[ob + 2u] = acc2 + (bias ? bias[r0 + 2u] : 0.0f);\n"
"        if (r3_ok) out_batch[ob + 3u] = acc3 + (bias ? bias[r0 + 3u] : 0.0f);\n"
"    }\n"
"}\n"
"\n"
"kernel void matbatch_q4_f32(\n"
"    device const uchar *w_base [[buffer(0)]],\n"
"    device const float *x_batch [[buffer(1)]],\n"
"    device float *out_batch [[buffer(2)]],\n"
"    constant uint4 &dims [[buffer(3)]],\n"
"    device const float *bias [[buffer(4)]],\n"
"    uint2 gid [[threadgroup_position_in_grid]],\n"
"    uint lane [[thread_index_in_simdgroup]])\n"
"{\n"
"    uint rows = dims.x, cols = dims.y, w_off = dims.w, r0 = gid.x * 4u, gid_t = gid.y;\n"
"    if (r0 >= rows) return;\n"
"    uint bpr = cols >> 5;\n"
"    device const block_q4_f32 *wb = (device const block_q4_f32 *)(w_base + w_off);\n"
"    device const float *x = x_batch + (size_t)gid_t * cols;\n"
"    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
"    bool r1_ok = (r0 + 1u < rows), r2_ok = (r0 + 2u < rows), r3_ok = (r0 + 3u < rows);\n"
"    device const block_q4_f32 *w0 = wb + (size_t)r0 * bpr;\n"
"    device const block_q4_f32 *w1 = r1_ok ? (w0 + bpr) : w0;\n"
"    device const block_q4_f32 *w2 = r2_ok ? (w1 + bpr) : w0;\n"
"    device const block_q4_f32 *w3 = r3_ok ? (w2 + bpr) : w0;\n"
"    for (uint b = lane; b < bpr; b += 32) {\n"
"        device const float4 *xf = (device const float4 *)(x + (b << 5));\n"
"        float4 xl0 = xf[0], xl1 = xf[1], xl2 = xf[2], xl3 = xf[3];\n"
"        float4 xh0 = xf[4], xh1 = xf[5], xh2 = xf[6], xh3 = xf[7];\n"
"        #define Q4F32_ROW(wp, acc) { \\\n"
"            float sc = (wp)[b].scale; \\\n"
"            device const uchar4 *qp = (device const uchar4 *)((wp)[b].qs); \\\n"
"            uchar4 q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3]; \\\n"
"            float bs = dot(float4(int4(q0 & 0x0Fu) - 8), xl0) + dot(float4(int4(q0 >> 4) - 8), xh0) \\\n"
"                     + dot(float4(int4(q1 & 0x0Fu) - 8), xl1) + dot(float4(int4(q1 >> 4) - 8), xh1) \\\n"
"                     + dot(float4(int4(q2 & 0x0Fu) - 8), xl2) + dot(float4(int4(q2 >> 4) - 8), xh2) \\\n"
"                     + dot(float4(int4(q3 & 0x0Fu) - 8), xl3) + dot(float4(int4(q3 >> 4) - 8), xh3); \\\n"
"            acc += bs * sc; \\\n"
"        }\n"
"        Q4F32_ROW(w0, acc0);\n"
"        if (r1_ok) Q4F32_ROW(w1, acc1);\n"
"        if (r2_ok) Q4F32_ROW(w2, acc2);\n"
"        if (r3_ok) Q4F32_ROW(w3, acc3);\n"
"        #undef Q4F32_ROW\n"
"    }\n"
"    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);\n"
"    if (lane == 0) {\n"
"        size_t ob = (size_t)gid_t * rows + r0;\n"
"        out_batch[ob] = acc0 + (bias ? bias[r0] : 0.0f);\n"
"        if (r1_ok) out_batch[ob + 1u] = acc1 + (bias ? bias[r0 + 1u] : 0.0f);\n"
"        if (r2_ok) out_batch[ob + 2u] = acc2 + (bias ? bias[r0 + 2u] : 0.0f);\n"
"        if (r3_ok) out_batch[ob + 3u] = acc3 + (bias ? bias[r0 + 3u] : 0.0f);\n"
"    }\n"
"}\n"
"\n"
"kernel void matbatch_q3_nf(\n"
"    device const uchar *w_base [[buffer(0)]],\n"
"    device const float *x_batch [[buffer(1)]],\n"
"    device float *out_batch [[buffer(2)]],\n"
"    constant uint4 &dims [[buffer(3)]],\n"
"    device const float *bias [[buffer(4)]],\n"
"    uint2 gid [[threadgroup_position_in_grid]],\n"
"    uint lane [[thread_index_in_simdgroup]])\n"
"{\n"
"    uint rows = dims.x, cols = dims.y, w_off = dims.w, r = gid.x, gid_t = gid.y;\n"
"    if (r >= rows) return;\n"
"    uint bpr = cols >> 5;\n"
"    device const block_q3_nf *w_row = (device const block_q3_nf *)(w_base + w_off) + (size_t)r * bpr;\n"
"    device const float *x = x_batch + (size_t)gid_t * cols;\n"
"    float acc = 0.0f;\n"
"    for (uint b = lane; b < bpr; b += 32) {\n"
"        float sc = float(w_row[b].scale);\n"
"        if (sc == 0.0f) continue;\n"
"        device const uchar *qs = w_row[b].qs;\n"
"        device const float *xb = x + (b << 5);\n"
"        float bs = 0.0f;\n"
"        for (uint g = 0; g < 4; g++) {\n"
"            uint bits24 = uint(qs[g*3]) | (uint(qs[g*3+1]) << 8) | (uint(qs[g*3+2]) << 16);\n"
"            device const float *xg = xb + (g << 3);\n"
"            bs += k_q3_lut[(bits24 >>  0) & 7u] * xg[0] + k_q3_lut[(bits24 >>  3) & 7u] * xg[1] +\n"
"                  k_q3_lut[(bits24 >>  6) & 7u] * xg[2] + k_q3_lut[(bits24 >>  9) & 7u] * xg[3] +\n"
"                  k_q3_lut[(bits24 >> 12) & 7u] * xg[4] + k_q3_lut[(bits24 >> 15) & 7u] * xg[5] +\n"
"                  k_q3_lut[(bits24 >> 18) & 7u] * xg[6] + k_q3_lut[(bits24 >> 21) & 7u] * xg[7];\n"
"        }\n"
"        acc += bs * sc;\n"
"    }\n"
"    acc = simd_sum(acc);\n"
"    if (lane == 0) out_batch[(size_t)gid_t * rows + r] = acc + (bias ? bias[r] : 0.0f);\n"
"}\n"
"\n"
"kernel void argmax_k(\n"
"    device const float *logits [[buffer(0)]],\n"
"    device uint *out_id [[buffer(1)]],\n"
"    constant uint &V [[buffer(2)]],\n"
"    uint lid [[thread_index_in_threadgroup]])\n"
"{\n"
"    float best_v = -1e30f;\n"
"    uint best_i = 0;\n"
"    for (uint i = lid; i < V; i += 256) {\n"
"        float v = logits[i];\n"
"        if (v > best_v) { best_v = v; best_i = i; }\n"
"    }\n"
"    threadgroup float sv[256];\n"
"    threadgroup uint si[256];\n"
"    sv[lid] = best_v; si[lid] = best_i;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = 128; s > 0; s >>= 1) {\n"
"        if (lid < s && sv[lid + s] > sv[lid]) { sv[lid] = sv[lid + s]; si[lid] = si[lid + s]; }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    if (lid == 0) out_id[0] = si[0];\n"
"}\n"
"\n"
"kernel void argmax_batch_k(\n"
"    device const float *logits_batch [[buffer(0)]],\n"
"    device uint *out_ids [[buffer(1)]],\n"
"    constant uint &V [[buffer(2)]],\n"
"    uint t [[threadgroup_position_in_grid]],\n"
"    uint lid [[thread_index_in_threadgroup]])\n"
"{\n"
"    device const float *logits = logits_batch + (size_t)t * V;\n"
"    float best_v = -1e30f;\n"
"    uint best_i = 0;\n"
"    for (uint i = lid; i < V; i += 256) {\n"
"        float v = logits[i];\n"
"        if (v > best_v) { best_v = v; best_i = i; }\n"
"    }\n"
"    threadgroup float sv[256];\n"
"    threadgroup uint si[256];\n"
"    sv[lid] = best_v; si[lid] = best_i;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = 128; s > 0; s >>= 1) {\n"
"        if (lid < s && sv[lid + s] > sv[lid]) { sv[lid] = sv[lid + s]; si[lid] = si[lid + s]; }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    if (lid == 0) out_ids[t] = si[0];\n"
"}\n"
"\n"
"kernel void gate_up_swiglu_q4_f16(\n"
"    device const uchar *w_base [[buffer(0)]],\n"
"    device const float *x_batch [[buffer(1)]],\n"
"    device float *out_batch [[buffer(2)]],\n"
"    constant uint4 &dims [[buffer(3)]], /* x=rows(F), y=cols(H), z=gate_off, w=up_off */\n"
"    uint2 gid [[threadgroup_position_in_grid]],\n"
"    uint lane [[thread_index_in_simdgroup]])\n"
"{\n"
"    uint rows = dims.x, cols = dims.y, gate_off = dims.z, up_off = dims.w;\n"
"    uint r0 = gid.x * 4u, gid_t = gid.y;\n"
"    if (r0 >= rows) return;\n"
"    uint bpr = cols >> 5;\n"
"    device const block_q4_f16 *wg = (device const block_q4_f16 *)(w_base + gate_off) + (size_t)r0 * bpr;\n"
"    device const block_q4_f16 *wu = (device const block_q4_f16 *)(w_base + up_off) + (size_t)r0 * bpr;\n"
"    device const float *x = x_batch + (size_t)gid_t * cols;\n"
"    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;\n"
"    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;\n"
"    bool r1_ok = (r0 + 1u < rows), r2_ok = (r0 + 2u < rows), r3_ok = (r0 + 3u < rows);\n"
"    for (uint b = lane; b < bpr; b += 32) {\n"
"        device const float4 *xf = (device const float4 *)(x + (b << 5));\n"
"        float4 xl0 = xf[0], xl1 = xf[1], xl2 = xf[2], xl3 = xf[3];\n"
"        float4 xh0 = xf[4], xh1 = xf[5], xh2 = xf[6], xh3 = xf[7];\n"
"        #define GU_ROW(wp, acc) { \\\n"
"            float sc = float((wp)[b].scale); \\\n"
"            device const ushort *qp = (device const ushort *)((wp)[b].qs); \\\n"
"            ushort s0 = qp[0], s1 = qp[1], s2 = qp[2], s3 = qp[3], s4 = qp[4], s5 = qp[5], s6 = qp[6], s7 = qp[7]; \\\n"
"            uchar4 q0 = uchar4(s0 & 0xFFu, s0 >> 8, s1 & 0xFFu, s1 >> 8); \\\n"
"            uchar4 q1 = uchar4(s2 & 0xFFu, s2 >> 8, s3 & 0xFFu, s3 >> 8); \\\n"
"            uchar4 q2 = uchar4(s4 & 0xFFu, s4 >> 8, s5 & 0xFFu, s5 >> 8); \\\n"
"            uchar4 q3 = uchar4(s6 & 0xFFu, s6 >> 8, s7 & 0xFFu, s7 >> 8); \\\n"
"            float bs = dot(float4(int4(q0 & 0x0Fu) - 8), xl0) + dot(float4(int4(q0 >> 4) - 8), xh0) \\\n"
"                     + dot(float4(int4(q1 & 0x0Fu) - 8), xl1) + dot(float4(int4(q1 >> 4) - 8), xh1) \\\n"
"                     + dot(float4(int4(q2 & 0x0Fu) - 8), xl2) + dot(float4(int4(q2 >> 4) - 8), xh2) \\\n"
"                     + dot(float4(int4(q3 & 0x0Fu) - 8), xl3) + dot(float4(int4(q3 >> 4) - 8), xh3); \\\n"
"            acc += bs * sc; \\\n"
"        }\n"
"        GU_ROW(wg, g0); GU_ROW(wu, u0);\n"
"        if (r1_ok) { GU_ROW(wg + bpr, g1); GU_ROW(wu + bpr, u1); }\n"
"        if (r2_ok) { GU_ROW(wg + 2u * bpr, g2); GU_ROW(wu + 2u * bpr, u2); }\n"
"        if (r3_ok) { GU_ROW(wg + 3u * bpr, g3); GU_ROW(wu + 3u * bpr, u3); }\n"
"        #undef GU_ROW\n"
"    }\n"
"    g0 = simd_sum(g0); u0 = simd_sum(u0);\n"
"    g1 = simd_sum(g1); u1 = simd_sum(u1);\n"
"    g2 = simd_sum(g2); u2 = simd_sum(u2);\n"
"    g3 = simd_sum(g3); u3 = simd_sum(u3);\n"
"    if (lane == 0) {\n"
"        size_t ob = (size_t)gid_t * rows + r0;\n"
"        out_batch[ob] = (g0 / (1.0f + exp(-g0))) * u0;\n"
"        if (r1_ok) out_batch[ob + 1u] = (g1 / (1.0f + exp(-g1))) * u1;\n"
"        if (r2_ok) out_batch[ob + 2u] = (g2 / (1.0f + exp(-g2))) * u2;\n"
"        if (r3_ok) out_batch[ob + 3u] = (g3 / (1.0f + exp(-g3))) * u3;\n"
"    }\n"
"}\n"
"\n"
"kernel void qkv_q4_f16(\n"
"    device const uchar *w_base [[buffer(0)]],\n"
"    device const float *x_batch [[buffer(1)]],\n"
"    device float *out_q [[buffer(2)]],\n"
"    device float *out_k [[buffer(3)]],\n"
"    device float *out_v [[buffer(4)]],\n"
"    constant uint4 &dims0 [[buffer(5)]], /* x=cols(H), y=q_rows, z=k_rows, w=v_rows */\n"
"    constant uint4 &offs  [[buffer(6)]], /* x=q_off, y=k_off, z=v_off, w=unused */\n"
"    constant uint4 &boffs [[buffer(7)]], /* x=qb_off, y=kb_off, z=vb_off, w=unused */\n"
"    uint2 gid [[threadgroup_position_in_grid]],\n"
"    uint lane [[thread_index_in_simdgroup]])\n"
"{\n"
"    uint cols = dims0.x, qr = dims0.y, kr = dims0.z, vr = dims0.w;\n"
"    uint q_tgs = (qr + 3u) >> 2, k_tgs = (kr + 3u) >> 2;\n"
"    uint w_off, b_off, rows, r0, gid_t = gid.y;\n"
"    device float *out_dst;\n"
"    if (gid.x < q_tgs) {\n"
"        r0 = gid.x * 4u; rows = qr; w_off = offs.x; b_off = boffs.x; out_dst = out_q;\n"
"    } else if (gid.x < q_tgs + k_tgs) {\n"
"        r0 = (gid.x - q_tgs) * 4u; rows = kr; w_off = offs.y; b_off = boffs.y; out_dst = out_k;\n"
"    } else {\n"
"        r0 = (gid.x - q_tgs - k_tgs) * 4u; rows = vr; w_off = offs.z; b_off = boffs.z; out_dst = out_v;\n"
"    }\n"
"    if (r0 >= rows) return;\n"
"    uint bpr = cols >> 5;\n"
"    device const block_q4_f16 *w0 = (device const block_q4_f16 *)(w_base + w_off) + (size_t)r0 * bpr;\n"
"    device const float *x = x_batch + (size_t)gid_t * cols;\n"
"    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
"    bool r1_ok = (r0 + 1u < rows), r2_ok = (r0 + 2u < rows), r3_ok = (r0 + 3u < rows);\n"
"    for (uint b = lane; b < bpr; b += 32) {\n"
"        device const float4 *xf = (device const float4 *)(x + (b << 5));\n"
"        float4 xl0 = xf[0], xl1 = xf[1], xl2 = xf[2], xl3 = xf[3];\n"
"        float4 xh0 = xf[4], xh1 = xf[5], xh2 = xf[6], xh3 = xf[7];\n"
"        #define QKV_ROW(wp, acc) { \\\n"
"            float sc = float((wp)[b].scale); \\\n"
"            device const ushort *qp = (device const ushort *)((wp)[b].qs); \\\n"
"            ushort s0 = qp[0], s1 = qp[1], s2 = qp[2], s3 = qp[3], s4 = qp[4], s5 = qp[5], s6 = qp[6], s7 = qp[7]; \\\n"
"            uchar4 q0 = uchar4(s0 & 0xFFu, s0 >> 8, s1 & 0xFFu, s1 >> 8); \\\n"
"            uchar4 q1 = uchar4(s2 & 0xFFu, s2 >> 8, s3 & 0xFFu, s3 >> 8); \\\n"
"            uchar4 q2 = uchar4(s4 & 0xFFu, s4 >> 8, s5 & 0xFFu, s5 >> 8); \\\n"
"            uchar4 q3 = uchar4(s6 & 0xFFu, s6 >> 8, s7 & 0xFFu, s7 >> 8); \\\n"
"            float bs = dot(float4(int4(q0 & 0x0Fu) - 8), xl0) + dot(float4(int4(q0 >> 4) - 8), xh0) \\\n"
"                     + dot(float4(int4(q1 & 0x0Fu) - 8), xl1) + dot(float4(int4(q1 >> 4) - 8), xh1) \\\n"
"                     + dot(float4(int4(q2 & 0x0Fu) - 8), xl2) + dot(float4(int4(q2 >> 4) - 8), xh2) \\\n"
"                     + dot(float4(int4(q3 & 0x0Fu) - 8), xl3) + dot(float4(int4(q3 >> 4) - 8), xh3); \\\n"
"            acc += bs * sc; \\\n"
"        }\n"
"        QKV_ROW(w0, acc0);\n"
"        if (r1_ok) QKV_ROW(w0 + bpr, acc1);\n"
"        if (r2_ok) QKV_ROW(w0 + 2u * bpr, acc2);\n"
"        if (r3_ok) QKV_ROW(w0 + 3u * bpr, acc3);\n"
"        #undef QKV_ROW\n"
"    }\n"
"    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);\n"
"    if (lane == 0) {\n"
"        device const float *bias = b_off ? (device const float *)(w_base + b_off) : nullptr;\n"
"        size_t ob = (size_t)gid_t * rows + r0;\n"
"        out_dst[ob] = acc0 + (bias ? bias[r0] : 0.0f);\n"
"        if (r1_ok) out_dst[ob + 1u] = acc1 + (bias ? bias[r0 + 1u] : 0.0f);\n"
"        if (r2_ok) out_dst[ob + 2u] = acc2 + (bias ? bias[r0 + 2u] : 0.0f);\n"
"        if (r3_ok) out_dst[ob + 3u] = acc3 + (bias ? bias[r0 + 3u] : 0.0f);\n"
"    }\n"
"}\n"
"\n"
"kernel void matvec_f32(\n"
"    device const uchar *w_base [[buffer(0)]],\n"
"    device const float *x [[buffer(1)]],\n"
"    device float *out [[buffer(2)]],\n"
"    constant uint4 &dims [[buffer(3)]],\n"
"    uint r [[threadgroup_position_in_grid]],\n"
"    uint lane [[thread_index_in_simdgroup]])\n"
"{\n"
"    uint rows = dims.x, cols = dims.y, w_off = dims.w;\n"
"    if (r >= rows) return;\n"
"    device const float *w_row = (device const float *)(w_base + w_off) + (size_t)r * cols;\n"
"    float acc = 0.0f;\n"
"    for (uint c = lane; c < cols; c += 32) acc += w_row[c] * x[c];\n"
"    acc = simd_sum(acc);\n"
"    if (lane == 0) out[r] = acc;\n"
"}\n"
"\n"
"kernel void embed_dequant(\n"
"    device const uchar *w_base [[buffer(0)]],\n"
"    device float *out [[buffer(1)]],\n"
"    constant uint4 &p [[buffer(2)]], /* x=H, y=tid, z=dtype, w=off */\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    uint H = p.x, tid = p.y, dt = p.z, off = p.w;\n"
"    if (i >= H) return;\n"
"    uint bpr = H >> 5, b = i >> 5, r = i & 31u;\n"
"    if (dt == 5 || dt == 6) { /* DTYPE_Q4_0_F16 == 6 */\n"
"        device const block_q4_f16 *blk = (device const block_q4_f16 *)(w_base + off) + (size_t)tid * bpr + b;\n"
"        uchar q = blk->qs[r & 15u];\n"
"        int qv = (r < 16u) ? int(q & 0x0Fu) - 8 : int(q >> 4) - 8;\n"
"        out[i] = float(qv) * float(blk->scale);\n"
"    } else if (dt == 3) {\n"
"        device const block_q4_f32 *blk = (device const block_q4_f32 *)(w_base + off) + (size_t)tid * bpr + b;\n"
"        uchar q = blk->qs[r & 15u];\n"
"        int qv = (r < 16u) ? int(q & 0x0Fu) - 8 : int(q >> 4) - 8;\n"
"        out[i] = float(qv) * blk->scale;\n"
"    } else {\n"
"        device const float *fp = (device const float *)(w_base + off) + (size_t)tid * H;\n"
"        out[i] = fp[i];\n"
"    }\n"
"}\n"
"\n"
"kernel void rmsnorm_k(\n"
"    device const float *x [[buffer(0)]],\n"
"    device const uchar *w_base [[buffer(1)]],\n"
"    device float *out [[buffer(2)]],\n"
"    constant uint4 &p [[buffer(3)]], /* x=H, y=w_off, z=zc, w=eps_bits */\n"
"    uint lid [[thread_index_in_threadgroup]],\n"
"    uint simd_lane [[thread_index_in_simdgroup]],\n"
"    uint simd_id [[simdgroup_index_in_threadgroup]])\n"
"{\n"
"    uint H = p.x, w_off = p.y, zc = p.z;\n"
"    float eps = as_type<float>(p.w);\n"
"    float ss = 0.0f;\n"
"    for (uint i = lid; i < H; i += 256) ss += x[i] * x[i];\n"
"    ss = simd_sum(ss);\n"
"    threadgroup float smem[8];\n"
"    if (simd_lane == 0) smem[simd_id] = ss;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (lid == 0) {\n"
"        float tot = 0.0f;\n"
"        for (uint s = 0; s < 8; s++) tot += smem[s];\n"
"        smem[0] = rsqrt(tot / float(H) + eps);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float inv = smem[0];\n"
"    device const float *w = w_off ? (device const float *)(w_base + w_off) : nullptr;\n"
"    for (uint i = lid; i < H; i += 256) {\n"
"        float wt = w ? (zc ? (1.0f + w[i]) : w[i]) : 1.0f;\n"
"        out[i] = x[i] * inv * wt;\n"
"    }\n"
"}\n"
"\n"
"kernel void swiglu_k(device float *g [[buffer(0)]], device const float *u [[buffer(1)]], constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    if (i < n) { float x = g[i]; g[i] = (x / (1.0f + exp(-x))) * u[i]; }\n"
"}\n"
"\n"
"kernel void vec_add_k(device float *x [[buffer(0)]], device const float *y [[buffer(1)]], constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    if (i < n) x[i] += y[i];\n"
"}\n"
"\n"
"kernel void moe_topk_k(\n"
"    device const float *rlogits [[buffer(0)]],\n"
"    device uint *out_idx [[buffer(1)]],\n"
"    device float *out_w [[buffer(2)]],\n"
"    constant uint2 &p [[buffer(3)]], /* x=n_experts, y=top_k */\n"
"    uint tid [[thread_position_in_grid]])\n"
"{\n"
"    if (tid > 0) return;\n"
"    uint ne = p.x, tk = p.y;\n"
"    float maxv = -1e30f;\n"
"    for (uint k = 0; k < tk; k++) {\n"
"        uint best_e = 0;\n"
"        float best_v = -1e30f;\n"
"        for (uint e = 0; e < ne; e++) {\n"
"            bool used = false;\n"
"            for (uint j = 0; j < k; j++) if (out_idx[j] == e) { used = true; break; }\n"
"            if (!used && rlogits[e] > best_v) { best_v = rlogits[e]; best_e = e; }\n"
"        }\n"
"        out_idx[k] = best_e;\n"
"        out_w[k] = best_v;\n"
"        if (best_v > maxv) maxv = best_v;\n"
"    }\n"
"    float sum = 0.0f;\n"
"    for (uint k = 0; k < tk; k++) { out_w[k] = exp(out_w[k] - maxv); sum += out_w[k]; }\n"
"    float inv = sum > 0.0f ? (1.0f / sum) : 1.0f;\n"
"    for (uint k = 0; k < tk; k++) out_w[k] *= inv;\n"
"}\n"
"\n"
"kernel void moe_matvec_k(\n"
"    device const uchar *w_base [[buffer(0)]],\n"
"    device const float *x [[buffer(1)]],\n"
"    device float *out [[buffer(2)]],\n"
"    device const uint *moe_idx [[buffer(3)]],\n"
"    device const uint4 *moe_tbl [[buffer(4)]], /* x=gate_off, y=up_off, z=down_off, w=dt */\n"
"    constant uint4 &dims [[buffer(5)]], /* x=rows, y=cols, z=layer*ne, w=(slot<<2)|role */\n"
"    uint gid [[threadgroup_position_in_grid]],\n"
"    uint lane [[thread_index_in_simdgroup]])\n"
"{\n"
"    uint rows = dims.x, cols = dims.y, tbl_base = dims.z, slot = dims.w >> 2, role = dims.w & 3u;\n"
"    uint r0 = gid * 4u;\n"
"    if (r0 >= rows) return;\n"
"    uint e = moe_idx[slot];\n"
"    uint4 ref = moe_tbl[tbl_base + e];\n"
"    uint w_off = (role == 0u) ? ref.x : ((role == 1u) ? ref.y : ref.z);\n"
"    uint dt = ref.w;\n"
"    if (!w_off) return;\n"
"    uint bpr = cols >> 5;\n"
"    bool r1_ok = (r0 + 1u < rows), r2_ok = (r0 + 2u < rows), r3_ok = (r0 + 3u < rows);\n"
"    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
"    if (dt == 6u) {\n"
"        device const block_q4_f16 *w0 = (device const block_q4_f16 *)(w_base + w_off) + (size_t)r0 * bpr;\n"
"        for (uint b = lane; b < bpr; b += 32) {\n"
"            device const float4 *xf = (device const float4 *)(x + (b << 5));\n"
"            float4 xl0 = xf[0], xl1 = xf[1], xl2 = xf[2], xl3 = xf[3];\n"
"            float4 xh0 = xf[4], xh1 = xf[5], xh2 = xf[6], xh3 = xf[7];\n"
"            #define MF16_ROW(wp, acc) { \\\n"
"                float sc = float((wp)[b].scale); \\\n"
"                device const ushort *qp = (device const ushort *)((wp)[b].qs); \\\n"
"                ushort s0 = qp[0], s1 = qp[1], s2 = qp[2], s3 = qp[3], s4 = qp[4], s5 = qp[5], s6 = qp[6], s7 = qp[7]; \\\n"
"                uchar4 q0 = uchar4(s0 & 0xFFu, s0 >> 8, s1 & 0xFFu, s1 >> 8); \\\n"
"                uchar4 q1 = uchar4(s2 & 0xFFu, s2 >> 8, s3 & 0xFFu, s3 >> 8); \\\n"
"                uchar4 q2 = uchar4(s4 & 0xFFu, s4 >> 8, s5 & 0xFFu, s5 >> 8); \\\n"
"                uchar4 q3 = uchar4(s6 & 0xFFu, s6 >> 8, s7 & 0xFFu, s7 >> 8); \\\n"
"                float bs = dot(float4(int4(q0 & 0x0Fu) - 8), xl0) + dot(float4(int4(q0 >> 4) - 8), xh0) \\\n"
"                         + dot(float4(int4(q1 & 0x0Fu) - 8), xl1) + dot(float4(int4(q1 >> 4) - 8), xh1) \\\n"
"                         + dot(float4(int4(q2 & 0x0Fu) - 8), xl2) + dot(float4(int4(q2 >> 4) - 8), xh2) \\\n"
"                         + dot(float4(int4(q3 & 0x0Fu) - 8), xl3) + dot(float4(int4(q3 >> 4) - 8), xh3); \\\n"
"                acc += bs * sc; \\\n"
"            }\n"
"            MF16_ROW(w0, acc0);\n"
"            if (r1_ok) MF16_ROW(w0 + bpr, acc1);\n"
"            if (r2_ok) MF16_ROW(w0 + 2u * bpr, acc2);\n"
"            if (r3_ok) MF16_ROW(w0 + 3u * bpr, acc3);\n"
"            #undef MF16_ROW\n"
"        }\n"
"    } else {\n"
"        device const block_q4_f32 *w0 = (device const block_q4_f32 *)(w_base + w_off) + (size_t)r0 * bpr;\n"
"        for (uint b = lane; b < bpr; b += 32) {\n"
"            device const float4 *xf = (device const float4 *)(x + (b << 5));\n"
"            float4 xl0 = xf[0], xl1 = xf[1], xl2 = xf[2], xl3 = xf[3];\n"
"            float4 xh0 = xf[4], xh1 = xf[5], xh2 = xf[6], xh3 = xf[7];\n"
"            #define MF32_ROW(wp, acc) { \\\n"
"                float sc = (wp)[b].scale; \\\n"
"                device const uchar4 *qp = (device const uchar4 *)((wp)[b].qs); \\\n"
"                uchar4 q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3]; \\\n"
"                float bs = dot(float4(int4(q0 & 0x0Fu) - 8), xl0) + dot(float4(int4(q0 >> 4) - 8), xh0) \\\n"
"                         + dot(float4(int4(q1 & 0x0Fu) - 8), xl1) + dot(float4(int4(q1 >> 4) - 8), xh1) \\\n"
"                         + dot(float4(int4(q2 & 0x0Fu) - 8), xl2) + dot(float4(int4(q2 >> 4) - 8), xh2) \\\n"
"                         + dot(float4(int4(q3 & 0x0Fu) - 8), xl3) + dot(float4(int4(q3 >> 4) - 8), xh3); \\\n"
"                acc += bs * sc; \\\n"
"            }\n"
"            MF32_ROW(w0, acc0);\n"
"            if (r1_ok) MF32_ROW(w0 + bpr, acc1);\n"
"            if (r2_ok) MF32_ROW(w0 + 2u * bpr, acc2);\n"
"            if (r3_ok) MF32_ROW(w0 + 3u * bpr, acc3);\n"
"            #undef MF32_ROW\n"
"        }\n"
"    }\n"
"    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);\n"
"    if (lane == 0) {\n"
"        out[r0] = acc0;\n"
"        if (r1_ok) out[r0 + 1u] = acc1;\n"
"        if (r2_ok) out[r0 + 2u] = acc2;\n"
"        if (r3_ok) out[r0 + 3u] = acc3;\n"
"    }\n"
"}\n"
"\n"
"kernel void moe_acc_k(\n"
"    device float *x [[buffer(0)]],\n"
"    device const float *y [[buffer(1)]],\n"
"    device const float *w_buf [[buffer(2)]],\n"
"    constant uint2 &p [[buffer(3)]], /* x=n, y=slot (or 0xFFFFFFFF for sigmoid(w_buf[0])) */\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i >= p.x) return;\n"
"    float w = (p.y == 0xFFFFFFFFu) ? (1.0f / (1.0f + exp(-w_buf[0]))) : w_buf[p.y];\n"
"    x[i] += w * y[i];\n"
"}\n"
"\n"
"kernel void gqa_step_k(\n"
"    device float *q_buf [[buffer(0)]],\n"
"    device float *k_buf [[buffer(1)]],\n"
"    device const float *v_buf [[buffer(2)]],\n"
"    device float *att_o [[buffer(3)]],\n"
"    device half *kv_k [[buffer(4)]],\n"
"    device half *kv_v [[buffer(5)]],\n"
"    device const uchar *w_base [[buffer(6)]],\n"
"    constant uint4 &p0 [[buffer(7)]], /* x=n_heads, y=n_kv, z=head_dim, w=rotary_dim */\n"
"    constant uint4 &p1 [[buffer(8)]], /* x=pos, y=max_seq, z=layer, w=flags (bit0=qknorm,bit1=zc,bit2=outgate) */\n"
"    constant uint4 &p2 [[buffer(9)]], /* x=qn_off, y=kn_off, z=theta_bits, w=eps_bits */\n"
"    uint h [[threadgroup_position_in_grid]],\n"
"    uint lane [[thread_index_in_simdgroup]])\n"
"{\n"
"    uint n_heads = p0.x, n_kv = p0.y, hd = p0.z, rdim = p0.w;\n"
"    uint pos = p1.x, max_seq = p1.y, layer = p1.z, flags = p1.w;\n"
"    uint qn_off = p2.x, kn_off = p2.y;\n"
"    float theta = as_type<float>(p2.z), eps = as_type<float>(p2.w);\n"
"    if (h >= n_heads) return;\n"
"\n"
"    uint kv_mul = n_heads / n_kv;\n"
"    uint kvh = h / kv_mul;\n"
"    bool use_qkn = (flags & 1u) != 0, zc = (flags & 2u) != 0, outgate = (flags & 4u) != 0;\n"
"    uint q_stride = outgate ? (2u * hd) : hd;\n"
"    device float *qh = q_buf + h * q_stride;\n"
"    device float *kh = k_buf + kvh * hd;\n"
"    device const float *vh = v_buf + kvh * hd;\n"
"\n"
"    if (use_qkn) {\n"
"        float qss = 0.0f;\n"
"        for (uint d = lane; d < hd; d += 32) qss += qh[d] * qh[d];\n"
"        float qinv = rsqrt(simd_sum(qss) / float(hd) + eps);\n"
"        device const float *qw = qn_off ? (device const float *)(w_base + qn_off) : nullptr;\n"
"        for (uint d = lane; d < hd; d += 32) {\n"
"            float wt = qw ? (zc ? (1.0f + qw[d]) : qw[d]) : 1.0f;\n"
"            qh[d] = qh[d] * qinv * wt;\n"
"        }\n"
"        if (h % kv_mul == 0) {\n"
"            float kss = 0.0f;\n"
"            for (uint d = lane; d < hd; d += 32) kss += kh[d] * kh[d];\n"
"            float kinv = rsqrt(simd_sum(kss) / float(hd) + eps);\n"
"            device const float *kw = kn_off ? (device const float *)(w_base + kn_off) : nullptr;\n"
"            for (uint d = lane; d < hd; d += 32) {\n"
"                float wt = kw ? (zc ? (1.0f + kw[d]) : kw[d]) : 1.0f;\n"
"                kh[d] = kh[d] * kinv * wt;\n"
"            }\n"
"        }\n"
"    }\n"
"    uint half_r = rdim >> 1;\n"
"    for (uint d = lane; d < half_r; d += 32) {\n"
"        float ang = float(pos) / pow(theta, float(2u * d) / float(rdim));\n"
"        float c = cos(ang), s = sin(ang);\n"
"        float q0 = qh[d], q1 = qh[d + half_r];\n"
"        qh[d] = q0 * c - q1 * s; qh[d + half_r] = q1 * c + q0 * s;\n"
"        if (h % kv_mul == 0) {\n"
"            float k0 = kh[d], k1 = kh[d + half_r];\n"
"            kh[d] = k0 * c - k1 * s; kh[d + half_r] = k1 * c + k0 * s;\n"
"        }\n"
"    }\n"
"    simdgroup_barrier(mem_flags::mem_device);\n"
"    size_t kv_base = ((size_t)layer * max_seq * n_kv + (size_t)pos * n_kv + kvh) * hd;\n"
"    if (h % kv_mul == 0) {\n"
"        for (uint d = lane; d < hd; d += 32) {\n"
"            kv_k[kv_base + d] = half(kh[d]);\n"
"            kv_v[kv_base + d] = half(vh[d]);\n"
"        }\n"
"    }\n"
"    simdgroup_barrier(mem_flags::mem_device);\n"
"\n"
"    float inv_sqrt = rsqrt(float(hd));\n"
"    threadgroup float scores[2048];\n"
"    float max_sc = -1e30f;\n"
"    for (uint t = 0; t <= pos; t++) {\n"
"        size_t tk_off = ((size_t)layer * max_seq * n_kv + (size_t)t * n_kv + kvh) * hd;\n"
"        float dot = 0.0f;\n"
"        for (uint d = lane; d < hd; d += 32) dot += qh[d] * float(kv_k[tk_off + d]);\n"
"        dot = simd_sum(dot) * inv_sqrt;\n"
"        if (lane == 0) { scores[t] = dot; if (dot > max_sc) max_sc = dot; }\n"
"    }\n"
"    max_sc = simd_broadcast(max_sc, 0);\n"
"    float sum_exp = 0.0f;\n"
"    for (uint t = lane; t <= pos; t += 32) {\n"
"        float e = exp(scores[t] - max_sc);\n"
"        scores[t] = e;\n"
"        sum_exp += e;\n"
"    }\n"
"    sum_exp = simd_sum(sum_exp);\n"
"    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;\n"
"    device float *oh = att_o + h * hd;\n"
"    for (uint d = lane; d < hd; d += 32) {\n"
"        float acc = 0.0f;\n"
"        for (uint t = 0; t <= pos; t++) {\n"
"            size_t tv_off = ((size_t)layer * max_seq * n_kv + (size_t)t * n_kv + kvh) * hd;\n"
"            acc += (scores[t] * inv_sum) * float(kv_v[tv_off + d]);\n"
"        }\n"
"        if (outgate) acc *= 1.0f / (1.0f + exp(-qh[hd + d]));\n"
"        oh[d] = acc;\n"
"    }\n"
"}\n"
"\n"
"kernel void conv1d_silu_k(\n"
"    device float *qkv [[buffer(0)]],\n"
"    device float *conv_hist [[buffer(1)]],\n"
"    device const uchar *w_base [[buffer(2)]],\n"
"    constant uint4 &p [[buffer(3)]], /* x=qkv_ch, y=cw_off, z=layer, w=0 */\n"
"    uint c [[thread_position_in_grid]])\n"
"{\n"
"    uint ch = p.x, cw_off = p.y, layer = p.z;\n"
"    if (c >= ch) return;\n"
"    device float *hist = conv_hist + (size_t)layer * 3u * ch;\n"
"    float x0 = hist[c], x1 = hist[ch + c], x2 = hist[2u * ch + c], x3 = qkv[c];\n"
"    device const float *cw = cw_off ? ((device const float *)(w_base + cw_off) + c * 4u) : nullptr;\n"
"    float y = cw ? (cw[0]*x0 + cw[1]*x1 + cw[2]*x2 + cw[3]*x3) : (0.05f*x0 + 0.15f*x1 + 0.30f*x2 + 0.50f*x3);\n"
"    hist[c] = x1; hist[ch + c] = x2; hist[2u * ch + c] = x3;\n"
"    qkv[c] = y / (1.0f + exp(-y));\n"
"}\n"
"\n"
"kernel void deltanet_step_k(\n"
"    device const float *qkv [[buffer(0)]],\n"
"    device const float *z_buf [[buffer(1)]],\n"
"    device const float *a_buf [[buffer(2)]],\n"
"    device const float *b_buf [[buffer(3)]],\n"
"    device float *vo [[buffer(4)]],\n"
"    device half *S_all [[buffer(5)]],\n"
"    device const uchar *w_base [[buffer(6)]],\n"
"    constant uint4 &p0 [[buffer(7)]], /* x=nh, y=nkh, z=hd, w=layer */\n"
"    constant uint4 &p1 [[buffer(8)]], /* x=alog_off, y=dt_off, z=nw_off, w=eps_bits */\n"
"    uint h [[threadgroup_position_in_grid]],\n"
"    uint d [[thread_index_in_threadgroup]],\n"
"    uint simd_lane [[thread_index_in_simdgroup]],\n"
"    uint simd_id [[simdgroup_index_in_threadgroup]])\n"
"{\n"
"    uint nh = p0.x, nkh = p0.y, hd = p0.z, layer = p0.w;\n"
"    if (h >= nh || d >= hd) return;\n"
"    uint kv_rep = nh / nkh, kh_idx = h / kv_rep;\n"
"    size_t kdim = (size_t)nkh * hd;\n"
"    device const float *q_src = qkv + (size_t)kh_idx * hd;\n"
"    device const float *k_src = qkv + kdim + (size_t)kh_idx * hd;\n"
"    device const float *vh = qkv + 2u * kdim + (size_t)h * hd;\n"
"\n"
"    float qv = q_src[d], kv = k_src[d];\n"
"    float qss = simd_sum(qv * qv), kss = simd_sum(kv * kv);\n"
"    threadgroup float sq[4], sk[4], q_sh[128], k_sh[128];\n"
"    if (simd_lane == 0) { sq[simd_id] = qss; sk[simd_id] = kss; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (d == 0) {\n"
"        float qt = sq[0]+sq[1]+sq[2]+sq[3], kt = sk[0]+sk[1]+sk[2]+sk[3];\n"
"        sq[0] = rsqrt(qt + 1e-6f) * rsqrt(float(hd));\n"
"        sk[0] = rsqrt(kt + 1e-6f);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    q_sh[d] = qv * sq[0];\n"
"    k_sh[d] = kv * sk[0];\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    device const float *A_log = p1.x ? (device const float *)(w_base + p1.x) : nullptr;\n"
"    device const float *dt_b  = p1.y ? (device const float *)(w_base + p1.y) : nullptr;\n"
"    float ax = a_buf[h] + (dt_b ? dt_b[h] : 0.0f);\n"
"    float sp = (ax > 20.0f) ? ax : log(1.0f + exp(ax));\n"
"    float alpha = exp(-(A_log ? exp(A_log[h]) : 1.0f) * sp);\n"
"    float beta = 1.0f / (1.0f + exp(-b_buf[h]));\n"
"\n"
"    device half *S_row = S_all + ((size_t)layer * nh + h) * hd * hd + (size_t)d * hd;\n"
"    float kv_mem = 0.0f;\n"
"    for (uint k_i = 0; k_i < hd; k_i++) {\n"
"        float sv = float(S_row[k_i]) * alpha;\n"
"        S_row[k_i] = half(sv);\n"
"        kv_mem += sv * k_sh[k_i];\n"
"    }\n"
"    float delta = (vh[d] - kv_mem) * beta;\n"
"    float o_val = 0.0f;\n"
"    for (uint k_i = 0; k_i < hd; k_i++) {\n"
"        float nv = float(S_row[k_i]) + delta * k_sh[k_i];\n"
"        S_row[k_i] = half(nv);\n"
"        o_val += nv * q_sh[k_i];\n"
"    }\n"
"    float oss = simd_sum(o_val * o_val);\n"
"    if (simd_lane == 0) sq[simd_id] = oss;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (d == 0) sq[0] = rsqrt((sq[0]+sq[1]+sq[2]+sq[3]) / float(hd) + as_type<float>(p1.w));\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    device const float *nw = p1.z ? (device const float *)(w_base + p1.z) : nullptr;\n"
"    float zv = z_buf[(size_t)h * hd + d];\n"
"    vo[(size_t)h * hd + d] = (o_val * sq[0] * (nw ? nw[d] : 1.0f)) * (zv / (1.0f + exp(-zv)));\n"
"}\n";

bool cheetah_metal_init(void) {
    if (g_dev) return true;
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) return false;
        g_queue = [g_dev newCommandQueue];
        if (!g_queue) return false;

        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:k_metal_src];
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "[metal] shader compile failed: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        g_pso_q4_f16 = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"matbatch_q4_f16"] error:&err];
        g_pso_q4_f32 = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"matbatch_q4_f32"] error:&err];
        g_pso_q3_nf  = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"matbatch_q3_nf"]  error:&err];
        g_pso_f32_mv = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"matvec_f32"] error:&err];
        g_pso_embed  = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"embed_dequant"] error:&err];
        g_pso_rmsnorm = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rmsnorm_k"] error:&err];
        g_pso_swiglu = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"swiglu_k"] error:&err];
        g_pso_add    = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"vec_add_k"] error:&err];
        g_pso_gqa    = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gqa_step_k"] error:&err];
        g_pso_conv   = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"conv1d_silu_k"] error:&err];
        g_pso_delta  = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"deltanet_step_k"] error:&err];
        g_pso_argmax = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"argmax_k"] error:&err];
        g_pso_gate_up_f16 = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gate_up_swiglu_q4_f16"] error:&err];
        g_pso_qkv_f16 = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qkv_q4_f16"] error:&err];
        g_pso_argmax_k = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"argmax_batch_k"] error:&err];
        g_pso_moe_topk = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_topk_k"] error:&err];
        g_pso_moe_mv   = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_matvec_k"] error:&err];
        g_pso_moe_acc  = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_acc_k"] error:&err];
        if (!g_pso_q4_f16 || !g_pso_q4_f32 || !g_pso_q3_nf || !g_pso_gqa || !g_pso_delta || !g_pso_argmax) return false;
    }
    return true;
}

const char *cheetah_metal_device_name(void) {
    if (!cheetah_metal_init() || !g_dev) return "none";
    return [[g_dev name] UTF8String];
}

void cheetah_metal_shutdown(void) {
    g_model_ready = false;
    g_target_model = NULL;
    g_mmap_buf = nil; g_mmap_base = NULL; g_mmap_size = 0;
    g_x_buf = nil; g_out_buf = nil; g_x_cap = 0; g_out_cap = 0;
    g_bx = g_bxn = g_bq = g_bk = g_bv = g_bvo = g_batt = g_bproj = g_bgate = g_bup = g_bffn = g_blogits = g_bargmax = nil;
    g_bz = g_ba = g_bb = g_bkv_k = g_bkv_v = g_bdn_s = g_bdn_c = g_bdn_s_ckpt = g_bdn_c_ckpt = nil;
    g_kx = g_kxn = g_kq = g_kk = g_kv = g_kvo = g_katt = g_kproj = g_kgate = g_kup = g_kffn = g_kz = g_ka = g_kb = g_klogits = g_kargmax = nil;
    g_bmoe_tbl = g_bmoe_rlogits = g_bmoe_idx = g_bmoe_w = g_bsh_gate = nil;
    g_k_cap = 0;
}

static MTensorRef find_t(const cheetah_qwen_model_t *m, const char *name) {
    MTensorRef r = {0, 0, 0, 0};
    for (uint64_t i = 0; i < m->cfg.tensor_count; i++) {
        if (strcmp(m->entries[i].name, name) == 0) {
            r.off = (uint32_t)m->entries[i].offset_4k;
            r.dtype = m->entries[i].dtype;
            r.rows = m->entries[i].rows;
            r.cols = m->entries[i].cols;
            return r;
        }
    }
    return r;
}

bool cheetah_metal_register_mmap(const void *base, size_t size) {
    if (!base || size == 0) return false;
    if (!cheetah_metal_init()) return false;
    @autoreleasepool {
        size_t pgz = (size_t)getpagesize();
        if (((uintptr_t)base % pgz) != 0) return false;
        size_t aligned = (size + pgz - 1u) & ~(pgz - 1u);
        g_mmap_buf = [g_dev newBufferWithBytesNoCopy:(void *)base length:aligned options:MTLResourceStorageModeShared deallocator:nil];
        if (!g_mmap_buf) return false;
        g_mmap_base = (const uint8_t *)base;
        g_mmap_size = size;
        fprintf(stderr, "[metal] GPU %s zero-copy active (%.1f MB)\n", [[g_dev name] UTF8String], (double)size / (1024.0 * 1024.0));
    }
    return true;
}

bool cheetah_metal_prepare_model(cheetah_qwen_model_t *m) {
    g_model_ready = false;
    if (!g_dev || !g_mmap_buf || !m || m->cfg.n_layers > 64 || m->imatrix_xn) return false;
    if (m->cfg.vocab_size > 262144 || m->kv.max_seq > 2048) return false;
    @autoreleasepool {
        g_n_layers = m->cfg.n_layers;
        g_emb = find_t(m, "model.embed_tokens.weight");
        g_fnorm = find_t(m, "model.norm.weight");
        g_lmh = find_t(m, "lm_head.weight");
        if (!g_lmh.off) g_lmh = g_emb;
        if (!g_emb.off || !g_lmh.off) return false;

        char tn[128];
        for (uint32_t l = 0; l < g_n_layers; l++) {
            MLayerDesc *ld = &g_layers[l];
            memset(ld, 0, sizeof(*ld));
            snprintf(tn, sizeof(tn), "model.layers.%u.input_layernorm.weight", l); ld->ln1 = find_t(m, tn);
            snprintf(tn, sizeof(tn), "model.layers.%u.post_attention_layernorm.weight", l); ld->ln2 = find_t(m, tn);
            snprintf(tn, sizeof(tn), "model.layers.%u.mlp.gate_proj.weight", l); ld->gate_proj = find_t(m, tn);
            snprintf(tn, sizeof(tn), "model.layers.%u.mlp.up_proj.weight", l); ld->up_proj = find_t(m, tn);
            snprintf(tn, sizeof(tn), "model.layers.%u.mlp.down_proj.weight", l); ld->down_proj = find_t(m, tn);
            snprintf(tn, sizeof(tn), "model.layers.%u.mlp.gate.weight", l); ld->moe_gate = find_t(m, tn);
            snprintf(tn, sizeof(tn), "model.layers.%u.mlp.shared_expert_gate.weight", l); ld->sh_gate_w = find_t(m, tn);
            snprintf(tn, sizeof(tn), "model.layers.%u.mlp.shared_expert.gate_proj.weight", l); ld->sh_gate = find_t(m, tn);
            snprintf(tn, sizeof(tn), "model.layers.%u.mlp.shared_expert.up_proj.weight", l); ld->sh_up = find_t(m, tn);
            snprintf(tn, sizeof(tn), "model.layers.%u.mlp.shared_expert.down_proj.weight", l); ld->sh_down = find_t(m, tn);
            snprintf(tn, sizeof(tn), "model.layers.%u.linear_attn.in_proj_qkv.weight", l); ld->in_qkv = find_t(m, tn);
            if (ld->in_qkv.off) {
                ld->is_linear = true;
                snprintf(tn, sizeof(tn), "model.layers.%u.linear_attn.in_proj_z.weight", l); ld->in_z = find_t(m, tn);
                snprintf(tn, sizeof(tn), "model.layers.%u.linear_attn.in_proj_a.weight", l); ld->in_a = find_t(m, tn);
                snprintf(tn, sizeof(tn), "model.layers.%u.linear_attn.in_proj_b.weight", l); ld->in_b = find_t(m, tn);
                snprintf(tn, sizeof(tn), "model.layers.%u.linear_attn.conv1d.weight", l); ld->conv1d = find_t(m, tn);
                snprintf(tn, sizeof(tn), "model.layers.%u.linear_attn.A_log", l); ld->a_log = find_t(m, tn);
                snprintf(tn, sizeof(tn), "model.layers.%u.linear_attn.dt_bias", l); ld->dt_bias = find_t(m, tn);
                snprintf(tn, sizeof(tn), "model.layers.%u.linear_attn.norm.weight", l); ld->lin_norm = find_t(m, tn);
                snprintf(tn, sizeof(tn), "model.layers.%u.linear_attn.out_proj.weight", l); ld->out_proj = find_t(m, tn);
            } else {
                snprintf(tn, sizeof(tn), "model.layers.%u.self_attn.q_proj.weight", l); ld->q_proj = find_t(m, tn);
                snprintf(tn, sizeof(tn), "model.layers.%u.self_attn.q_proj.bias", l); ld->q_bias = find_t(m, tn);
                snprintf(tn, sizeof(tn), "model.layers.%u.self_attn.k_proj.weight", l); ld->k_proj = find_t(m, tn);
                snprintf(tn, sizeof(tn), "model.layers.%u.self_attn.k_proj.bias", l); ld->k_bias = find_t(m, tn);
                snprintf(tn, sizeof(tn), "model.layers.%u.self_attn.v_proj.weight", l); ld->v_proj = find_t(m, tn);
                snprintf(tn, sizeof(tn), "model.layers.%u.self_attn.v_proj.bias", l); ld->v_bias = find_t(m, tn);
                snprintf(tn, sizeof(tn), "model.layers.%u.self_attn.o_proj.weight", l); ld->o_proj = find_t(m, tn);
                snprintf(tn, sizeof(tn), "model.layers.%u.self_attn.q_norm.weight", l); ld->q_norm = find_t(m, tn);
                snprintf(tn, sizeof(tn), "model.layers.%u.self_attn.k_norm.weight", l); ld->k_norm = find_t(m, tn);
                if (!ld->q_proj.off || !ld->o_proj.off) return false;
            }
        }
        size_t H = m->cfg.hidden_dim, F = m->cfg.ffn_dim, V = m->cfg.vocab_size;
        int hd = m->attn_head_dim > 0 ? m->attn_head_dim : (int)(H / m->cfg.n_heads);
        size_t q_dim = (size_t)m->cfg.n_heads * (size_t)hd;
        size_t kv_dim = (size_t)m->cfg.n_kv_heads * (size_t)hd;
        size_t q_alloc = m->attn_output_gate ? (2u * q_dim) : q_dim;
        size_t lin_v = m->lin_heads > 0 ? (size_t)m->lin_heads * (size_t)m->lin_head_dim : 1u;
        size_t lin_k = m->lin_k_heads > 0 ? (size_t)m->lin_k_heads * (size_t)m->lin_head_dim : lin_v;
        size_t qkv_ch = 2u * lin_k + lin_v;
        if (q_alloc > qkv_ch) qkv_ch = q_alloc;

        g_bx      = [g_dev newBufferWithLength:H * 4 options:MTLResourceStorageModePrivate];
        g_bxn     = [g_dev newBufferWithLength:H * 4 options:MTLResourceStorageModePrivate];
        g_bq      = [g_dev newBufferWithLength:qkv_ch * 4 options:MTLResourceStorageModePrivate];
        g_bk      = [g_dev newBufferWithLength:kv_dim * 4 options:MTLResourceStorageModePrivate];
        g_bv      = [g_dev newBufferWithLength:kv_dim * 4 options:MTLResourceStorageModePrivate];
        g_bvo     = [g_dev newBufferWithLength:lin_v * 4 options:MTLResourceStorageModePrivate];
        g_batt    = [g_dev newBufferWithLength:(q_dim > H ? q_dim : H) * 4 options:MTLResourceStorageModePrivate];
        g_bproj   = [g_dev newBufferWithLength:H * 4 options:MTLResourceStorageModePrivate];
        g_bgate   = [g_dev newBufferWithLength:F * 4 options:MTLResourceStorageModePrivate];
        g_bup     = [g_dev newBufferWithLength:F * 4 options:MTLResourceStorageModePrivate];
        g_bffn    = [g_dev newBufferWithLength:H * 4 options:MTLResourceStorageModePrivate];
        g_blogits = [g_dev newBufferWithLength:V * 4 options:MTLResourceStorageModeShared];
        g_bargmax = [g_dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        g_bz      = [g_dev newBufferWithLength:lin_v * 4 options:MTLResourceStorageModePrivate];
        g_ba      = [g_dev newBufferWithLength:(m->lin_heads > 0 ? m->lin_heads : 1) * 4 options:MTLResourceStorageModePrivate];
        g_bb      = [g_dev newBufferWithLength:(m->lin_heads > 0 ? m->lin_heads : 1) * 4 options:MTLResourceStorageModePrivate];
        size_t kv_bytes = (size_t)m->cfg.n_layers * (size_t)m->kv.max_seq * kv_dim * 2u;
        g_bkv_k   = [g_dev newBufferWithLength:kv_bytes options:MTLResourceStorageModePrivate];
        g_bkv_v   = [g_dev newBufferWithLength:kv_bytes options:MTLResourceStorageModePrivate];
        if (m->lin_heads > 0) {
            g_bdn_s = [g_dev newBufferWithLength:m->deltanet_bytes / 2u options:MTLResourceStorageModePrivate];
            g_bdn_c = [g_dev newBufferWithLength:m->deltanet_conv_bytes options:MTLResourceStorageModePrivate];
            cheetah_metal_reset_state();
        }
        if (m->cfg.n_experts > 1 && m->cfg.top_k_experts > 0) {
            uint32_t ne = m->cfg.n_experts, tk = m->cfg.top_k_experts;
            size_t tbl_sz = (size_t)g_n_layers * (size_t)ne * sizeof(MExpertRef);
            g_bmoe_tbl     = [g_dev newBufferWithLength:tbl_sz options:MTLResourceStorageModeShared];
            g_bmoe_rlogits = [g_dev newBufferWithLength:ne * 4 options:MTLResourceStorageModePrivate];
            g_bmoe_idx     = [g_dev newBufferWithLength:tk * 4 options:MTLResourceStorageModePrivate];
            g_bmoe_w       = [g_dev newBufferWithLength:tk * 4 options:MTLResourceStorageModePrivate];
            g_bsh_gate     = [g_dev newBufferWithLength:4 options:MTLResourceStorageModePrivate];
            if (!g_bmoe_tbl || !g_bmoe_rlogits || !g_bmoe_idx || !g_bmoe_w) return false;
            MExpertRef *tbl = (MExpertRef *)[g_bmoe_tbl contents];
            memset(tbl, 0, tbl_sz);
            for (uint32_t l = 0; l < g_n_layers; l++) {
                for (uint32_t e = 0; e < ne; e++) {
                    snprintf(tn, sizeof(tn), "model.layers.%u.mlp.experts.%u.gate_proj.weight", l, e);
                    MTensorRef eg = find_t(m, tn);
                    snprintf(tn, sizeof(tn), "model.layers.%u.mlp.experts.%u.up_proj.weight", l, e);
                    MTensorRef eu = find_t(m, tn);
                    snprintf(tn, sizeof(tn), "model.layers.%u.mlp.experts.%u.down_proj.weight", l, e);
                    MTensorRef ed = find_t(m, tn);
                    MExpertRef *er = &tbl[(size_t)l * ne + e];
                    er->gate_off = eg.off; er->up_off = eu.off; er->down_off = ed.off; er->gate_dt = eg.dtype;
                }
            }
        }
        g_model_ready = (g_bx && g_blogits && g_bargmax && g_bkv_k && g_bkv_v);
        if (g_model_ready) g_target_model = m;
    }
    return g_model_ready;
}

void cheetah_metal_reset_state(void) {
    if (!g_dev || (!g_bdn_s && !g_bdn_c)) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        if (g_bdn_s) [bl fillBuffer:g_bdn_s range:NSMakeRange(0, [g_bdn_s length]) value:0];
        if (g_bdn_c) [bl fillBuffer:g_bdn_c range:NSMakeRange(0, [g_bdn_c length]) value:0];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

static void enc_mv(id<MTLComputeCommandEncoder> enc, MTensorRef t, id<MTLBuffer> bx, id<MTLBuffer> bout, MTensorRef bias) {
    id<MTLComputePipelineState> pso = (t.dtype == DTYPE_Q4_0_F16) ? g_pso_q4_f16 :
                                      (t.dtype == DTYPE_Q4_0) ? g_pso_q4_f32 :
                                      (t.dtype == DTYPE_Q3_NF) ? g_pso_q3_nf : g_pso_f32_mv;
    [enc setComputePipelineState:pso];
    [enc setBuffer:g_mmap_buf offset:0 atIndex:0];
    [enc setBuffer:bx offset:0 atIndex:1];
    [enc setBuffer:bout offset:0 atIndex:2];
    uint32_t dims[4] = {t.rows, t.cols, 1, t.off};
    [enc setBytes:dims length:sizeof(dims) atIndex:3];
    if (pso != g_pso_f32_mv) {
        if (bias.off) [enc setBuffer:g_mmap_buf offset:bias.off atIndex:4];
        else [enc setBuffer:nil offset:0 atIndex:4];
    }
    uint32_t tg_x = (pso == g_pso_q4_f16 || pso == g_pso_q4_f32) ? ((t.rows + 3u) >> 2) : t.rows;
    [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static bool metal_forward_core(cheetah_qwen_model_t *m, uint32_t token_id, int pos, float *out_logits, uint32_t *out_best_id) {
    if (!g_model_ready || !m || m != g_target_model || pos >= m->kv.max_seq || m->imatrix_xn) return false;
    if (m->cfg.full_attn_interval > 1 && m->lin_heads == 0) return false;
    uint32_t H = m->cfg.hidden_dim, F = m->cfg.ffn_dim, V = m->cfg.vocab_size;
    bool zc = (m->cfg.arch_flags & QWEN_FLAG_ZERO_CENTER_NORM) != 0;
    bool qkn = (m->cfg.arch_flags & QWEN_FLAG_QK_NORM) != 0;
    uint32_t eps_b, th_b;
    memcpy(&eps_b, &m->cfg.rms_eps, 4);
    memcpy(&th_b, &m->cfg.rope_theta, 4);
    MTensorRef nobias = {0, 0, 0, 0};

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:g_pso_embed];
        [enc setBuffer:g_mmap_buf offset:0 atIndex:0];
        [enc setBuffer:g_bx offset:0 atIndex:1];
        uint32_t ep[4] = {H, token_id < V ? token_id : 0, g_emb.dtype, g_emb.off};
        [enc setBytes:ep length:sizeof(ep) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        for (uint32_t l = 0; l < g_n_layers; l++) {
            const MLayerDesc *ld = &g_layers[l];
            [enc setComputePipelineState:g_pso_rmsnorm];
            [enc setBuffer:g_bx offset:0 atIndex:0];
            [enc setBuffer:g_mmap_buf offset:0 atIndex:1];
            [enc setBuffer:g_bxn offset:0 atIndex:2];
            uint32_t rp1[4] = {H, ld->ln1.off, zc ? 1u : 0u, eps_b};
            [enc setBytes:rp1 length:sizeof(rp1) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (ld->is_linear) {
                uint32_t nh = (uint32_t)m->lin_heads, nkh = (uint32_t)m->lin_k_heads, hd = (uint32_t)m->lin_head_dim;
                uint32_t qkv_ch = (2u * nkh + nh) * hd;
                enc_mv(enc, ld->in_qkv, g_bxn, g_bq, nobias);
                enc_mv(enc, ld->in_z,   g_bxn, g_bz, nobias);
                enc_mv(enc, ld->in_a,   g_bxn, g_ba, nobias);
                enc_mv(enc, ld->in_b,   g_bxn, g_bb, nobias);

                [enc setComputePipelineState:g_pso_conv];
                [enc setBuffer:g_bq offset:0 atIndex:0];
                [enc setBuffer:g_bdn_c offset:0 atIndex:1];
                [enc setBuffer:g_mmap_buf offset:0 atIndex:2];
                uint32_t cp[4] = {qkv_ch, ld->conv1d.off, l, 0};
                [enc setBytes:cp length:sizeof(cp) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(qkv_ch, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:g_pso_delta];
                [enc setBuffer:g_bq offset:0 atIndex:0];
                [enc setBuffer:g_bz offset:0 atIndex:1];
                [enc setBuffer:g_ba offset:0 atIndex:2];
                [enc setBuffer:g_bb offset:0 atIndex:3];
                [enc setBuffer:g_bvo offset:0 atIndex:4];
                [enc setBuffer:g_bdn_s offset:0 atIndex:5];
                [enc setBuffer:g_mmap_buf offset:0 atIndex:6];
                uint32_t dp0[4] = {nh, nkh, hd, l};
                uint32_t dp1[4] = {ld->a_log.off, ld->dt_bias.off, ld->lin_norm.off, eps_b};
                [enc setBytes:dp0 length:sizeof(dp0) atIndex:7];
                [enc setBytes:dp1 length:sizeof(dp1) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];

                enc_mv(enc, ld->out_proj, g_bvo, g_bproj, nobias);
            } else {
                if (g_pso_qkv_f16 && ld->q_proj.dtype == DTYPE_Q4_0_F16 &&
                    ld->k_proj.dtype == DTYPE_Q4_0_F16 && ld->v_proj.dtype == DTYPE_Q4_0_F16) {
                    [enc setComputePipelineState:g_pso_qkv_f16];
                    [enc setBuffer:g_mmap_buf offset:0 atIndex:0];
                    [enc setBuffer:g_bxn offset:0 atIndex:1];
                    [enc setBuffer:g_bq offset:0 atIndex:2];
                    [enc setBuffer:g_bk offset:0 atIndex:3];
                    [enc setBuffer:g_bv offset:0 atIndex:4];
                    uint32_t qd[4] = {ld->q_proj.cols, ld->q_proj.rows, ld->k_proj.rows, ld->v_proj.rows};
                    uint32_t qo[4] = {ld->q_proj.off, ld->k_proj.off, ld->v_proj.off, 0};
                    uint32_t qb[4] = {ld->q_bias.off, ld->k_bias.off, ld->v_bias.off, 0};
                    [enc setBytes:qd length:sizeof(qd) atIndex:5];
                    [enc setBytes:qo length:sizeof(qo) atIndex:6];
                    [enc setBytes:qb length:sizeof(qb) atIndex:7];
                    uint32_t tgs = ((ld->q_proj.rows + 3u) >> 2) + ((ld->k_proj.rows + 3u) >> 2) + ((ld->v_proj.rows + 3u) >> 2);
                    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    enc_mv(enc, ld->q_proj, g_bxn, g_bq, ld->q_bias);
                    enc_mv(enc, ld->k_proj, g_bxn, g_bk, ld->k_bias);
                    enc_mv(enc, ld->v_proj, g_bxn, g_bv, ld->v_bias);
                }

                uint32_t hd = (uint32_t)(m->attn_head_dim > 0 ? m->attn_head_dim : (int)(H / m->cfg.n_heads));
                uint32_t rd = (uint32_t)(m->rotary_dim > 0 ? m->rotary_dim : (int)hd);
                uint32_t flags = (qkn ? 1u : 0u) | (zc ? 2u : 0u) | (m->attn_output_gate ? 4u : 0u);
                [enc setComputePipelineState:g_pso_gqa];
                [enc setBuffer:g_bq offset:0 atIndex:0];
                [enc setBuffer:g_bk offset:0 atIndex:1];
                [enc setBuffer:g_bv offset:0 atIndex:2];
                [enc setBuffer:g_batt offset:0 atIndex:3];
                [enc setBuffer:g_bkv_k offset:0 atIndex:4];
                [enc setBuffer:g_bkv_v offset:0 atIndex:5];
                [enc setBuffer:g_mmap_buf offset:0 atIndex:6];
                uint32_t gp0[4] = {m->cfg.n_heads, m->cfg.n_kv_heads, hd, rd};
                uint32_t gp1[4] = {(uint32_t)pos, (uint32_t)m->kv.max_seq, l, flags};
                uint32_t gp2[4] = {ld->q_norm.off, ld->k_norm.off, th_b, eps_b};
                [enc setBytes:gp0 length:sizeof(gp0) atIndex:7];
                [enc setBytes:gp1 length:sizeof(gp1) atIndex:8];
                [enc setBytes:gp2 length:sizeof(gp2) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(m->cfg.n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                enc_mv(enc, ld->o_proj, g_batt, g_bproj, nobias);
            }

            [enc setComputePipelineState:g_pso_add];
            [enc setBuffer:g_bx offset:0 atIndex:0];
            [enc setBuffer:g_bproj offset:0 atIndex:1];
            [enc setBytes:&H length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:g_pso_rmsnorm];
            [enc setBuffer:g_bx offset:0 atIndex:0];
            [enc setBuffer:g_mmap_buf offset:0 atIndex:1];
            [enc setBuffer:g_bxn offset:0 atIndex:2];
            uint32_t rp2[4] = {H, ld->ln2.off, zc ? 1u : 0u, eps_b};
            [enc setBytes:rp2 length:sizeof(rp2) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (ld->moe_gate.off && g_bmoe_tbl && g_pso_moe_topk && g_pso_moe_mv && g_pso_moe_acc) {
                uint32_t ne = m->cfg.n_experts, tk = m->cfg.top_k_experts;
                enc_mv(enc, ld->moe_gate, g_bxn, g_bmoe_rlogits, nobias);
                [enc setComputePipelineState:g_pso_moe_topk];
                [enc setBuffer:g_bmoe_rlogits offset:0 atIndex:0];
                [enc setBuffer:g_bmoe_idx offset:0 atIndex:1];
                [enc setBuffer:g_bmoe_w offset:0 atIndex:2];
                uint32_t tp[2] = {ne, tk};
                [enc setBytes:tp length:sizeof(tp) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                for (uint32_t s = 0; s < tk; s++) {
                    uint32_t d_g[4] = {F, H, l * ne, (s << 2) | 0u};
                    uint32_t d_u[4] = {F, H, l * ne, (s << 2) | 1u};
                    uint32_t d_d[4] = {H, F, l * ne, (s << 2) | 2u};
                    [enc setComputePipelineState:g_pso_moe_mv];
                    [enc setBuffer:g_mmap_buf offset:0 atIndex:0];
                    [enc setBuffer:g_bxn offset:0 atIndex:1];
                    [enc setBuffer:g_bgate offset:0 atIndex:2];
                    [enc setBuffer:g_bmoe_idx offset:0 atIndex:3];
                    [enc setBuffer:g_bmoe_tbl offset:0 atIndex:4];
                    [enc setBytes:d_g length:sizeof(d_g) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((F + 3u) >> 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc setBuffer:g_bup offset:0 atIndex:2];
                    [enc setBytes:d_u length:sizeof(d_u) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((F + 3u) >> 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc setComputePipelineState:g_pso_swiglu];
                    [enc setBuffer:g_bgate offset:0 atIndex:0];
                    [enc setBuffer:g_bup offset:0 atIndex:1];
                    [enc setBytes:&F length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(F, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    [enc setComputePipelineState:g_pso_moe_mv];
                    [enc setBuffer:g_mmap_buf offset:0 atIndex:0];
                    [enc setBuffer:g_bgate offset:0 atIndex:1];
                    [enc setBuffer:g_bffn offset:0 atIndex:2];
                    [enc setBuffer:g_bmoe_idx offset:0 atIndex:3];
                    [enc setBuffer:g_bmoe_tbl offset:0 atIndex:4];
                    [enc setBytes:d_d length:sizeof(d_d) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((H + 3u) >> 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc setComputePipelineState:g_pso_moe_acc];
                    [enc setBuffer:g_bx offset:0 atIndex:0];
                    [enc setBuffer:g_bffn offset:0 atIndex:1];
                    [enc setBuffer:g_bmoe_w offset:0 atIndex:2];
                    uint32_t ap[2] = {H, s};
                    [enc setBytes:ap length:sizeof(ap) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                if (ld->sh_gate_w.off && ld->sh_gate.off && ld->sh_up.off && ld->sh_down.off) {
                    enc_mv(enc, ld->sh_gate_w, g_bxn, g_bsh_gate, nobias);
                    enc_mv(enc, ld->sh_gate, g_bxn, g_bgate, nobias);
                    enc_mv(enc, ld->sh_up, g_bxn, g_bup, nobias);
                    [enc setComputePipelineState:g_pso_swiglu];
                    [enc setBuffer:g_bgate offset:0 atIndex:0];
                    [enc setBuffer:g_bup offset:0 atIndex:1];
                    [enc setBytes:&F length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(F, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    enc_mv(enc, ld->sh_down, g_bgate, g_bffn, nobias);
                    [enc setComputePipelineState:g_pso_moe_acc];
                    [enc setBuffer:g_bx offset:0 atIndex:0];
                    [enc setBuffer:g_bffn offset:0 atIndex:1];
                    [enc setBuffer:g_bsh_gate offset:0 atIndex:2];
                    uint32_t sap[2] = {H, 0xFFFFFFFFu};
                    [enc setBytes:sap length:sizeof(sap) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            } else {
            if (g_pso_gate_up_f16 && ld->gate_proj.dtype == DTYPE_Q4_0_F16 && ld->up_proj.dtype == DTYPE_Q4_0_F16) {
                [enc setComputePipelineState:g_pso_gate_up_f16];
                [enc setBuffer:g_mmap_buf offset:0 atIndex:0];
                [enc setBuffer:g_bxn offset:0 atIndex:1];
                [enc setBuffer:g_bgate offset:0 atIndex:2];
                uint32_t gud[4] = {ld->gate_proj.rows, ld->gate_proj.cols, ld->gate_proj.off, ld->up_proj.off};
                [enc setBytes:gud length:sizeof(gud) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((ld->gate_proj.rows + 3u) >> 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                enc_mv(enc, ld->gate_proj, g_bxn, g_bgate, nobias);
                enc_mv(enc, ld->up_proj,   g_bxn, g_bup,   nobias);
                [enc setComputePipelineState:g_pso_swiglu];
                [enc setBuffer:g_bgate offset:0 atIndex:0];
                [enc setBuffer:g_bup offset:0 atIndex:1];
                [enc setBytes:&F length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(F, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            enc_mv(enc, ld->down_proj, g_bgate, g_bffn, nobias);
            [enc setComputePipelineState:g_pso_add];
            [enc setBuffer:g_bx offset:0 atIndex:0];
            [enc setBuffer:g_bffn offset:0 atIndex:1];
            [enc setBytes:&H length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        }

        [enc setComputePipelineState:g_pso_rmsnorm];
        [enc setBuffer:g_bx offset:0 atIndex:0];
        [enc setBuffer:g_mmap_buf offset:0 atIndex:1];
        [enc setBuffer:g_bxn offset:0 atIndex:2];
        uint32_t rpf[4] = {H, g_fnorm.off, zc ? 1u : 0u, eps_b};
        [enc setBytes:rpf length:sizeof(rpf) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        enc_mv(enc, g_lmh, g_bxn, g_blogits, nobias);
        if (out_best_id) {
            [enc setComputePipelineState:g_pso_argmax];
            [enc setBuffer:g_blogits offset:0 atIndex:0];
            [enc setBuffer:g_bargmax offset:0 atIndex:1];
            [enc setBytes:&V length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (out_best_id) *out_best_id = *(const uint32_t *)[g_bargmax contents];
        else if (out_logits) memcpy(out_logits, [g_blogits contents], (size_t)V * sizeof(float));
    }
    return true;
}

bool cheetah_metal_forward_token(cheetah_qwen_model_t *m, uint32_t token_id, int pos, float *out_logits) {
    return out_logits ? metal_forward_core(m, token_id, pos, out_logits, NULL) : false;
}

bool cheetah_metal_forward_greedy(cheetah_qwen_model_t *m, uint32_t token_id, int pos, uint32_t *out_best_id) {
    return out_best_id ? metal_forward_core(m, token_id, pos, NULL, out_best_id) : false;
}

static void enc_mv_k(id<MTLComputeCommandEncoder> enc, MTensorRef t, id<MTLBuffer> bx, id<MTLBuffer> bout, MTensorRef bias, uint32_t k) {
    id<MTLComputePipelineState> pso = (t.dtype == DTYPE_Q4_0_F16) ? g_pso_q4_f16 :
                                      (t.dtype == DTYPE_Q4_0) ? g_pso_q4_f32 :
                                      (t.dtype == DTYPE_Q3_NF) ? g_pso_q3_nf : g_pso_f32_mv;
    [enc setComputePipelineState:pso];
    [enc setBuffer:g_mmap_buf offset:0 atIndex:0];
    [enc setBuffer:bx offset:0 atIndex:1];
    [enc setBuffer:bout offset:0 atIndex:2];
    uint32_t dims[4] = {t.rows, t.cols, k, t.off};
    [enc setBytes:dims length:sizeof(dims) atIndex:3];
    if (pso != g_pso_f32_mv) {
        if (bias.off) [enc setBuffer:g_mmap_buf offset:bias.off atIndex:4];
        else [enc setBuffer:nil offset:0 atIndex:4];
    }
    uint32_t tg_x = (pso == g_pso_q4_f16 || pso == g_pso_q4_f32) ? ((t.rows + 3u) >> 2) : t.rows;
    [enc dispatchThreadgroups:MTLSizeMake(tg_x, k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void cheetah_metal_rollback_state(void) {
    if (!g_dev || !g_bdn_s || !g_bdn_s_ckpt) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:g_bdn_s_ckpt sourceOffset:0 toBuffer:g_bdn_s destinationOffset:0 size:[g_bdn_s length]];
        if (g_bdn_c && g_bdn_c_ckpt) {
            [bl copyFromBuffer:g_bdn_c_ckpt sourceOffset:0 toBuffer:g_bdn_c destinationOffset:0 size:[g_bdn_c length]];
        }
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

bool cheetah_metal_verify_k(cheetah_qwen_model_t *m, const uint32_t *tokens, int start_pos, int k_in, uint32_t *out_best_ids) {
    if (!g_model_ready || !m || m != g_target_model || m->cfg.n_experts > 1 || !tokens || !out_best_ids || k_in <= 0 || k_in > 6) return false;
    if (start_pos + k_in >= m->kv.max_seq || m->imatrix_xn) return false;
    if (m->cfg.full_attn_interval > 1 && m->lin_heads == 0) return false;
    uint32_t k = (uint32_t)k_in;
    uint32_t H = m->cfg.hidden_dim, F = m->cfg.ffn_dim, V = m->cfg.vocab_size;
    int hd_a = m->attn_head_dim > 0 ? m->attn_head_dim : (int)(H / m->cfg.n_heads);
    size_t q_dim = (size_t)m->cfg.n_heads * (size_t)hd_a;
    size_t kv_dim = (size_t)m->cfg.n_kv_heads * (size_t)hd_a;
    size_t q_alloc = m->attn_output_gate ? (2u * q_dim) : q_dim;
    size_t lin_v = m->lin_heads > 0 ? (size_t)m->lin_heads * (size_t)m->lin_head_dim : 1u;
    size_t lin_k = m->lin_k_heads > 0 ? (size_t)m->lin_k_heads * (size_t)m->lin_head_dim : lin_v;
    size_t qkv_ch = 2u * lin_k + lin_v;
    if (q_alloc > qkv_ch) qkv_ch = q_alloc;
    size_t att_dim = (q_dim > H ? q_dim : H);
    size_t lin_h_cnt = (m->lin_heads > 0 ? (size_t)m->lin_heads : 1u);

    @autoreleasepool {
        if (g_k_cap < k) {
            uint32_t cap = 6;
            g_kx      = [g_dev newBufferWithLength:cap * H * 4 options:MTLResourceStorageModePrivate];
            g_kxn     = [g_dev newBufferWithLength:cap * H * 4 options:MTLResourceStorageModePrivate];
            g_kq      = [g_dev newBufferWithLength:cap * qkv_ch * 4 options:MTLResourceStorageModePrivate];
            g_kk      = [g_dev newBufferWithLength:cap * kv_dim * 4 options:MTLResourceStorageModePrivate];
            g_kv      = [g_dev newBufferWithLength:cap * kv_dim * 4 options:MTLResourceStorageModePrivate];
            g_kvo     = [g_dev newBufferWithLength:cap * lin_v * 4 options:MTLResourceStorageModePrivate];
            g_katt    = [g_dev newBufferWithLength:cap * att_dim * 4 options:MTLResourceStorageModePrivate];
            g_kproj   = [g_dev newBufferWithLength:cap * H * 4 options:MTLResourceStorageModePrivate];
            g_kgate   = [g_dev newBufferWithLength:cap * F * 4 options:MTLResourceStorageModePrivate];
            g_kup     = [g_dev newBufferWithLength:cap * F * 4 options:MTLResourceStorageModePrivate];
            g_kffn    = [g_dev newBufferWithLength:cap * H * 4 options:MTLResourceStorageModePrivate];
            g_kz      = [g_dev newBufferWithLength:cap * lin_v * 4 options:MTLResourceStorageModePrivate];
            g_ka      = [g_dev newBufferWithLength:cap * lin_h_cnt * 4 options:MTLResourceStorageModePrivate];
            g_kb      = [g_dev newBufferWithLength:cap * lin_h_cnt * 4 options:MTLResourceStorageModePrivate];
            g_klogits = [g_dev newBufferWithLength:cap * V * 4 options:MTLResourceStorageModePrivate];
            g_kargmax = [g_dev newBufferWithLength:cap * 4 options:MTLResourceStorageModeShared];
            if (g_bdn_s && !g_bdn_s_ckpt) g_bdn_s_ckpt = [g_dev newBufferWithLength:[g_bdn_s length] options:MTLResourceStorageModePrivate];
            if (g_bdn_c && !g_bdn_c_ckpt) g_bdn_c_ckpt = [g_dev newBufferWithLength:[g_bdn_c length] options:MTLResourceStorageModePrivate];
            if (!g_kx || !g_klogits || !g_kargmax) return false;
            g_k_cap = cap;
        }

        bool zc = (m->cfg.arch_flags & QWEN_FLAG_ZERO_CENTER_NORM) != 0;
        bool qkn = (m->cfg.arch_flags & QWEN_FLAG_QK_NORM) != 0;
        uint32_t eps_b, th_b;
        memcpy(&eps_b, &m->cfg.rms_eps, 4);
        memcpy(&th_b, &m->cfg.rope_theta, 4);
        MTensorRef nobias = {0, 0, 0, 0};

        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        if (g_bdn_s && g_bdn_s_ckpt) {
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:g_bdn_s sourceOffset:0 toBuffer:g_bdn_s_ckpt destinationOffset:0 size:[g_bdn_s length]];
            if (g_bdn_c && g_bdn_c_ckpt) {
                [bl copyFromBuffer:g_bdn_c sourceOffset:0 toBuffer:g_bdn_c_ckpt destinationOffset:0 size:[g_bdn_c length]];
            }
            [bl endEncoding];
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (uint32_t t = 0; t < k; t++) {
            [enc setComputePipelineState:g_pso_embed];
            [enc setBuffer:g_mmap_buf offset:0 atIndex:0];
            [enc setBuffer:g_kx offset:(size_t)t * H * 4 atIndex:1];
            uint32_t ep[4] = {H, tokens[t] < V ? tokens[t] : 0, g_emb.dtype, g_emb.off};
            [enc setBytes:ep length:sizeof(ep) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        for (uint32_t l = 0; l < g_n_layers; l++) {
            const MLayerDesc *ld = &g_layers[l];
            for (uint32_t t = 0; t < k; t++) {
                [enc setComputePipelineState:g_pso_rmsnorm];
                [enc setBuffer:g_kx offset:(size_t)t * H * 4 atIndex:0];
                [enc setBuffer:g_mmap_buf offset:0 atIndex:1];
                [enc setBuffer:g_kxn offset:(size_t)t * H * 4 atIndex:2];
                uint32_t rp1[4] = {H, ld->ln1.off, zc ? 1u : 0u, eps_b};
                [enc setBytes:rp1 length:sizeof(rp1) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            if (ld->is_linear) {
                uint32_t nh = (uint32_t)m->lin_heads, nkh = (uint32_t)m->lin_k_heads, hd = (uint32_t)m->lin_head_dim;
                uint32_t qkv_ch_l = (2u * nkh + nh) * hd;
                enc_mv_k(enc, ld->in_qkv, g_kxn, g_kq, nobias, k);
                enc_mv_k(enc, ld->in_z,   g_kxn, g_kz, nobias, k);
                enc_mv_k(enc, ld->in_a,   g_kxn, g_ka, nobias, k);
                enc_mv_k(enc, ld->in_b,   g_kxn, g_kb, nobias, k);
                for (uint32_t t = 0; t < k; t++) {
                    [enc setComputePipelineState:g_pso_conv];
                    [enc setBuffer:g_kq offset:(size_t)t * qkv_ch * 4 atIndex:0];
                    [enc setBuffer:g_bdn_c offset:0 atIndex:1];
                    [enc setBuffer:g_mmap_buf offset:0 atIndex:2];
                    uint32_t cp[4] = {qkv_ch_l, ld->conv1d.off, l, 0};
                    [enc setBytes:cp length:sizeof(cp) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(qkv_ch_l, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    [enc setComputePipelineState:g_pso_delta];
                    [enc setBuffer:g_kq offset:(size_t)t * qkv_ch * 4 atIndex:0];
                    [enc setBuffer:g_kz offset:(size_t)t * lin_v * 4 atIndex:1];
                    [enc setBuffer:g_ka offset:(size_t)t * lin_h_cnt * 4 atIndex:2];
                    [enc setBuffer:g_kb offset:(size_t)t * lin_h_cnt * 4 atIndex:3];
                    [enc setBuffer:g_kvo offset:(size_t)t * lin_v * 4 atIndex:4];
                    [enc setBuffer:g_bdn_s offset:0 atIndex:5];
                    [enc setBuffer:g_mmap_buf offset:0 atIndex:6];
                    uint32_t dp0[4] = {nh, nkh, hd, l};
                    uint32_t dp1[4] = {ld->a_log.off, ld->dt_bias.off, ld->lin_norm.off, eps_b};
                    [enc setBytes:dp0 length:sizeof(dp0) atIndex:7];
                    [enc setBytes:dp1 length:sizeof(dp1) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
                }
                enc_mv_k(enc, ld->out_proj, g_kvo, g_kproj, nobias, k);
            } else {
                if (g_pso_qkv_f16 && ld->q_proj.dtype == DTYPE_Q4_0_F16 &&
                    ld->k_proj.dtype == DTYPE_Q4_0_F16 && ld->v_proj.dtype == DTYPE_Q4_0_F16) {
                    [enc setComputePipelineState:g_pso_qkv_f16];
                    [enc setBuffer:g_mmap_buf offset:0 atIndex:0];
                    [enc setBuffer:g_kxn offset:0 atIndex:1];
                    [enc setBuffer:g_kq offset:0 atIndex:2];
                    [enc setBuffer:g_kk offset:0 atIndex:3];
                    [enc setBuffer:g_kv offset:0 atIndex:4];
                    uint32_t qd[4] = {ld->q_proj.cols, ld->q_proj.rows, ld->k_proj.rows, ld->v_proj.rows};
                    uint32_t qo[4] = {ld->q_proj.off, ld->k_proj.off, ld->v_proj.off, 0};
                    uint32_t qb[4] = {ld->q_bias.off, ld->k_bias.off, ld->v_bias.off, 0};
                    [enc setBytes:qd length:sizeof(qd) atIndex:5];
                    [enc setBytes:qo length:sizeof(qo) atIndex:6];
                    [enc setBytes:qb length:sizeof(qb) atIndex:7];
                    uint32_t tgs = ((ld->q_proj.rows + 3u) >> 2) + ((ld->k_proj.rows + 3u) >> 2) + ((ld->v_proj.rows + 3u) >> 2);
                    [enc dispatchThreadgroups:MTLSizeMake(tgs, k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    enc_mv_k(enc, ld->q_proj, g_kxn, g_kq, ld->q_bias, k);
                    enc_mv_k(enc, ld->k_proj, g_kxn, g_kk, ld->k_bias, k);
                    enc_mv_k(enc, ld->v_proj, g_kxn, g_kv, ld->v_bias, k);
                }
                uint32_t hd = (uint32_t)hd_a;
                uint32_t rd = (uint32_t)(m->rotary_dim > 0 ? m->rotary_dim : (int)hd);
                uint32_t flags = (qkn ? 1u : 0u) | (zc ? 2u : 0u) | (m->attn_output_gate ? 4u : 0u);
                for (uint32_t t = 0; t < k; t++) {
                    [enc setComputePipelineState:g_pso_gqa];
                    [enc setBuffer:g_kq offset:(size_t)t * q_alloc * 4 atIndex:0];
                    [enc setBuffer:g_kk offset:(size_t)t * kv_dim * 4 atIndex:1];
                    [enc setBuffer:g_kv offset:(size_t)t * kv_dim * 4 atIndex:2];
                    [enc setBuffer:g_katt offset:(size_t)t * att_dim * 4 atIndex:3];
                    [enc setBuffer:g_bkv_k offset:0 atIndex:4];
                    [enc setBuffer:g_bkv_v offset:0 atIndex:5];
                    [enc setBuffer:g_mmap_buf offset:0 atIndex:6];
                    uint32_t gp0[4] = {m->cfg.n_heads, m->cfg.n_kv_heads, hd, rd};
                    uint32_t gp1[4] = {(uint32_t)(start_pos + (int)t), (uint32_t)m->kv.max_seq, l, flags};
                    uint32_t gp2[4] = {ld->q_norm.off, ld->k_norm.off, th_b, eps_b};
                    [enc setBytes:gp0 length:sizeof(gp0) atIndex:7];
                    [enc setBytes:gp1 length:sizeof(gp1) atIndex:8];
                    [enc setBytes:gp2 length:sizeof(gp2) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(m->cfg.n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                enc_mv_k(enc, ld->o_proj, g_katt, g_kproj, nobias, k);
            }

            uint32_t kH = k * H;
            [enc setComputePipelineState:g_pso_add];
            [enc setBuffer:g_kx offset:0 atIndex:0];
            [enc setBuffer:g_kproj offset:0 atIndex:1];
            [enc setBytes:&kH length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(kH, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            for (uint32_t t = 0; t < k; t++) {
                [enc setComputePipelineState:g_pso_rmsnorm];
                [enc setBuffer:g_kx offset:(size_t)t * H * 4 atIndex:0];
                [enc setBuffer:g_mmap_buf offset:0 atIndex:1];
                [enc setBuffer:g_kxn offset:(size_t)t * H * 4 atIndex:2];
                uint32_t rp2[4] = {H, ld->ln2.off, zc ? 1u : 0u, eps_b};
                [enc setBytes:rp2 length:sizeof(rp2) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            if (g_pso_gate_up_f16 && ld->gate_proj.dtype == DTYPE_Q4_0_F16 && ld->up_proj.dtype == DTYPE_Q4_0_F16) {
                [enc setComputePipelineState:g_pso_gate_up_f16];
                [enc setBuffer:g_mmap_buf offset:0 atIndex:0];
                [enc setBuffer:g_kxn offset:0 atIndex:1];
                [enc setBuffer:g_kgate offset:0 atIndex:2];
                uint32_t gud[4] = {ld->gate_proj.rows, ld->gate_proj.cols, ld->gate_proj.off, ld->up_proj.off};
                [enc setBytes:gud length:sizeof(gud) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((ld->gate_proj.rows + 3u) >> 2, k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                uint32_t kF = k * F;
                enc_mv_k(enc, ld->gate_proj, g_kxn, g_kgate, nobias, k);
                enc_mv_k(enc, ld->up_proj,   g_kxn, g_kup,   nobias, k);
                [enc setComputePipelineState:g_pso_swiglu];
                [enc setBuffer:g_kgate offset:0 atIndex:0];
                [enc setBuffer:g_kup offset:0 atIndex:1];
                [enc setBytes:&kF length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(kF, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            enc_mv_k(enc, ld->down_proj, g_kgate, g_kffn, nobias, k);
            [enc setComputePipelineState:g_pso_add];
            [enc setBuffer:g_kx offset:0 atIndex:0];
            [enc setBuffer:g_kffn offset:0 atIndex:1];
            [enc setBytes:&kH length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(kH, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        for (uint32_t t = 0; t < k; t++) {
            [enc setComputePipelineState:g_pso_rmsnorm];
            [enc setBuffer:g_kx offset:(size_t)t * H * 4 atIndex:0];
            [enc setBuffer:g_mmap_buf offset:0 atIndex:1];
            [enc setBuffer:g_kxn offset:(size_t)t * H * 4 atIndex:2];
            uint32_t rpf[4] = {H, g_fnorm.off, zc ? 1u : 0u, eps_b};
            [enc setBytes:rpf length:sizeof(rpf) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        enc_mv_k(enc, g_lmh, g_kxn, g_klogits, nobias, k);
        [enc setComputePipelineState:g_pso_argmax_k];
        [enc setBuffer:g_klogits offset:0 atIndex:0];
        [enc setBuffer:g_kargmax offset:0 atIndex:1];
        [enc setBytes:&V length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(k, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        memcpy(out_best_ids, [g_kargmax contents], (size_t)k * sizeof(uint32_t));
    }
    return true;
}

bool cheetah_metal_matbatch(const void *w, cheetah_dtype_t dtype, const float *x_batch, float *out_batch,
                          size_t n_tokens, size_t rows, size_t cols) {
    if (!g_dev || !g_mmap_buf || !g_mmap_base || n_tokens == 0 || rows == 0 || cols == 0) return false;
    if (n_tokens == 1 && rows < 32768) return false;
    if (rows * cols * n_tokens < (size_t)512 * 1024) return false;

    const uint8_t *wp = (const uint8_t *)w;
    if (wp < g_mmap_base || wp >= g_mmap_base + g_mmap_size) return false;
    size_t w_off = (size_t)(wp - g_mmap_base);
    if (w_off > 0xFFFFFFFFu) return false;

    id<MTLComputePipelineState> pso = nil;
    if (dtype == DTYPE_Q4_0_F16) pso = g_pso_q4_f16;
    else if (dtype == DTYPE_Q4_0) pso = g_pso_q4_f32;
    else if (dtype == DTYPE_Q3_NF) pso = g_pso_q3_nf;
    else return false;

    size_t x_bytes = n_tokens * cols * sizeof(float);
    size_t out_bytes = n_tokens * rows * sizeof(float);

    @autoreleasepool {
        if (!g_x_buf || g_x_cap < x_bytes) {
            size_t cap = x_bytes < (1u << 20) ? (1u << 20) : x_bytes;
            g_x_buf = [g_dev newBufferWithLength:cap options:MTLResourceStorageModeShared];
            g_x_cap = cap;
        }
        if (!g_out_buf || g_out_cap < out_bytes) {
            size_t cap = out_bytes < (2u << 20) ? (2u << 20) : out_bytes;
            g_out_buf = [g_dev newBufferWithLength:cap options:MTLResourceStorageModeShared];
            g_out_cap = cap;
        }
        if (!g_x_buf || !g_out_buf) return false;

        memcpy([g_x_buf contents], x_batch, x_bytes);

        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:g_mmap_buf offset:0 atIndex:0];
        [enc setBuffer:g_x_buf    offset:0 atIndex:1];
        [enc setBuffer:g_out_buf  offset:0 atIndex:2];
        uint32_t dims[4] = {(uint32_t)rows, (uint32_t)cols, (uint32_t)n_tokens, (uint32_t)w_off};
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc setBuffer:nil offset:0 atIndex:4];

        uint32_t tg_x = (pso == g_pso_q4_f16 || pso == g_pso_q4_f32) ? ((uint32_t)(rows + 3u) >> 2) : (uint32_t)rows;
        [enc dispatchThreadgroups:MTLSizeMake(tg_x, n_tokens, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        memcpy(out_batch, [g_out_buf contents], out_bytes);
    }
    return true;
}
#endif
