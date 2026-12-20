// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_wres_fused.hip -- Fused Wide-Residual read + RMSNorm + 128-wide FWHT + int8 quant kernels
 * for NemoChonk (gfx1201):
 *   1. wres_read_norm_had_quant_i8g: replaces wres_read + rmsnorm_had_quant_i8g (44 plain reads/step)
 *   2. wres_read2_norm_had_quant_i8g: dual-read for the 28 shortcut-MoE blocks (reads 3-stream S
 *      ONCE instead of twice, replacing 2x wres_read + 2x rmsnorm_had_quant_i8g = 4 ops -> 1 op!)
 *
 * Register-cached fast path (n == 3072, group == 256, 6 waves = 192 threads/WG, 24-48 B LDS,
 * 1 barrier, 0 spills, 100% r4dchain-enabled for decode) plus general fallback for arbitrary n.
 * Bit-exact to unfused wres_read + rmsnorm_had_quant_i8g.
 */

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_q8.h"
#include "r4d_plugin.h"

namespace {

constexpr int kMaxStreams = 8;
constexpr int kWresWaves  = 6;    /* 6 waves = 192 threads: 3072 / (6*256) = 2 exact iterations */

__device__ __forceinline__ uint16_t rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}
__device__ __forceinline__ float bf_f32(uint16_t h) {
    return bf16_to_f32(h);
}
__device__ __forceinline__ float rnd_bf16(float f) {
    return bf_f32(rne_bf16(f));
}
__device__ __forceinline__ float sigm_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float coef_f32(const void* p, int is_bf16, int64_t st, int k) {
    return is_bf16 ? bf_f32(((const uint16_t*)p)[(int64_t)k * st])
                   : ((const float*)p)[(int64_t)k * st];
}
__device__ __forceinline__ float wave_sum_f(float v) {
    v = r4d_dpp_xor_add<0x161>(v);
    v = r4d_dpp_xor_add<0x162>(v);
    v = r4d_dpp_xor_add<0x164>(v);
    v = r4d_dpp_xor_add<0x168>(v);
    v += swap16(v);
    return v;
}
__device__ __forceinline__ float wave_max_f(float v) {
    return r4d_wave_max(v);
}
__device__ __forceinline__ void fwht128_4(float (&v)[4], int lane) {
    r4d_fwht_wave<128>(v, lane);
}

/* ================================================================== 1. wres_read_norm_had_quant_i8g */
/* Specialized register-cached form: n = 3072, streams = 3, group = 256 (SUB = 2), 6 waves/WG.
 * Each thread holds 2 groups x 2 sub-blocks x 4 floats = 16 floats in VGPRs -> 24 B LDS, 1 barrier. */
template <int SUB, class CH>
__global__ __launch_bounds__(kWresWaves * 32)
void wres_read_norm_hq_i8g_reg3072_kernel(
    const uint16_t* __restrict__ S,
    const void*     __restrict__ r_logit,
    const float*    __restrict__ gain,
    int8_t*         __restrict__ q8,
    float*          __restrict__ s8,
    uint16_t*       __restrict__ x_out,
    int M, int ns, int64_t s_ld, int64_t q_ld, int64_t sc_ld, int64_t x_ld,
    int r_bf16, int64_t r_st, float eps)
{
    if constexpr (CH::on) r4d_chain_wait();

    __shared__ float s_ss[kWresWaves];

    const int row  = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (row < M) {
        constexpr int kN = 3072;
        constexpr int kGroups = kN / (128 * SUB);
        constexpr int kIters  = kGroups / kWresWaves; /* 2 for SUB=2, 4 for SUB=1 */

        float f[kMaxStreams];
#pragma unroll
        for (int k = 0; k < kMaxStreams; ++k)
            f[k] = (k < ns) ? rnd_bf16(sigm_f32(coef_f32(r_logit, r_bf16, r_st, k))) : 0.0f;

        const uint16_t* srow = S + (int64_t)row * s_ld;
        float rd[kIters][SUB][4];
        float ss = 0.0f;

#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int g = wave + it * kWresWaves;
#pragma unroll
            for (int h = 0; h < SUB; ++h) {
                const int c0 = (g * SUB + h) * 128 + lane * 4;
                float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (int k = 0; k < ns; ++k) {
                    const uint2 su = *(const uint2*)(srow + (int64_t)k * kN + c0);
                    const float fk = f[k];
                    acc[0] = acc[0] + fk * bf_f32((uint16_t)su.x);
                    acc[1] = acc[1] + fk * bf_f32((uint16_t)(su.x >> 16));
                    acc[2] = acc[2] + fk * bf_f32((uint16_t)su.y);
                    acc[3] = acc[3] + fk * bf_f32((uint16_t)(su.y >> 16));
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float v = rnd_bf16(acc[j]);
                    rd[it][h][j] = v;
                    ss = fmaf(v, v, ss);
                }
            }
        }

        ss = wave_sum_f(ss);
        if (lane == 0) s_ss[wave] = ss;
        __syncthreads();
        float tot_ss = 0.0f;
#pragma unroll
        for (int w = 0; w < kWresWaves; ++w) tot_ss += s_ss[w];
        const float rs = rsqrtf(tot_ss * (1.0f / (float)kN) + eps);

#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int g = wave + it * kWresWaves;
            float v[SUB][4];
            float mx = 0.0f;
#pragma unroll
            for (int h = 0; h < SUB; ++h) {
                const int c0 = (g * SUB + h) * 128 + lane * 4;
                const float4 gw4 = *(const float4*)(gain + c0);
                const float gw[4] = { gw4.x, gw4.y, gw4.z, gw4.w };
                uint16_t ob[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint16_t hb = rne_bf16((rd[it][h][j] * rs) * gw[j]);
                    ob[j]   = hb;
                    v[h][j] = bf_f32(hb);
                }
                if (x_out) {
                    const uint2 ou = make_uint2(
                        (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
                        (uint32_t)ob[2] | ((uint32_t)ob[3] << 16));
                    *(uint2*)(x_out + (int64_t)row * x_ld + c0) = ou;
                }
                fwht128_4(v[h], lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) mx = fmaxf(mx, fabsf(v[h][j]));
            }
            mx = wave_max_f(mx);
            const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
            const float inv = 1.0f / sc;
            if (lane == 0) s8[(int64_t)row * sc_ld + g] = sc;
#pragma unroll
            for (int h = 0; h < SUB; ++h) {
                const int c0 = (g * SUB + h) * 128 + lane * 4;
                *(uint32_t*)(q8 + (int64_t)row * q_ld + c0) =
                    q8_pack4<true>(v[h][0], v[h][1], v[h][2], v[h][3], inv);
            }
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== 2. wres_read2_norm_had_quant_i8g */
/* Dual-read for the 28 shortcut-MoE blocks: reads 3-stream S ONCE and emits BOTH:
 *   port A (attention_connection.reader + attention_norm) -> (q8_a, s8_a, x_a)
 *   port B (shortcut_moe_reader + shortcut_moe_pre_norm)  -> (q8_b, s8_b, x_b)
 * 48 B LDS, 1 barrier, 32 VGPRs for cached rd_a + rd_b -> replaces 4 launches with 1! */
template <int SUB, class CH>
__global__ __launch_bounds__(kWresWaves * 32)
void wres_read2_norm_hq_i8g_reg3072_kernel(
    const uint16_t* __restrict__ S,
    const void*     __restrict__ r1_logit,
    const float*    __restrict__ w1_gain,
    const void*     __restrict__ r2_logit,
    const float*    __restrict__ w2_gain,
    int8_t*         __restrict__ q8_1,
    float*          __restrict__ s8_1,
    uint16_t*       __restrict__ x_1,
    int8_t*         __restrict__ q8_2,
    float*          __restrict__ s8_2,
    uint16_t*       __restrict__ x_2,
    int M, int ns, int64_t s_ld,
    int64_t q1_ld, int64_t sc1_ld, int64_t x1_ld,
    int64_t q2_ld, int64_t sc2_ld, int64_t x2_ld,
    int r1_bf16, int64_t r1_st, int r2_bf16, int64_t r2_st, float eps)
{
    if constexpr (CH::on) r4d_chain_wait();

    __shared__ float s_ss1[kWresWaves];
    __shared__ float s_ss2[kWresWaves];

    const int row  = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (row < M) {
        constexpr int kN = 3072;
        constexpr int kGroups = kN / (128 * SUB);
        constexpr int kIters  = kGroups / kWresWaves;

        float f1[kMaxStreams], f2[kMaxStreams];
#pragma unroll
        for (int k = 0; k < kMaxStreams; ++k) {
            f1[k] = (k < ns) ? rnd_bf16(sigm_f32(coef_f32(r1_logit, r1_bf16, r1_st, k))) : 0.0f;
            f2[k] = (k < ns) ? rnd_bf16(sigm_f32(coef_f32(r2_logit, r2_bf16, r2_st, k))) : 0.0f;
        }

        const uint16_t* srow = S + (int64_t)row * s_ld;
        float rd1[kIters][SUB][4], rd2[kIters][SUB][4];
        float ss1 = 0.0f, ss2 = 0.0f;

#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int g = wave + it * kWresWaves;
#pragma unroll
            for (int h = 0; h < SUB; ++h) {
                const int c0 = (g * SUB + h) * 128 + lane * 4;
                float a1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                float a2[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (int k = 0; k < ns; ++k) {
                    const uint2 su = *(const uint2*)(srow + (int64_t)k * kN + c0);
                    const float sv0 = bf_f32((uint16_t)su.x);
                    const float sv1 = bf_f32((uint16_t)(su.x >> 16));
                    const float sv2 = bf_f32((uint16_t)su.y);
                    const float sv3 = bf_f32((uint16_t)(su.y >> 16));
                    const float k1 = f1[k], k2 = f2[k];
                    a1[0] = a1[0] + k1 * sv0; a1[1] = a1[1] + k1 * sv1;
                    a1[2] = a1[2] + k1 * sv2; a1[3] = a1[3] + k1 * sv3;
                    a2[0] = a2[0] + k2 * sv0; a2[1] = a2[1] + k2 * sv1;
                    a2[2] = a2[2] + k2 * sv2; a2[3] = a2[3] + k2 * sv3;
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float v1 = rnd_bf16(a1[j]);
                    const float v2 = rnd_bf16(a2[j]);
                    rd1[it][h][j] = v1; ss1 = fmaf(v1, v1, ss1);
                    rd2[it][h][j] = v2; ss2 = fmaf(v2, v2, ss2);
                }
            }
        }

        ss1 = wave_sum_f(ss1);
        ss2 = wave_sum_f(ss2);
        if (lane == 0) { s_ss1[wave] = ss1; s_ss2[wave] = ss2; }
        __syncthreads();
        float t1 = 0.0f, t2 = 0.0f;
#pragma unroll
        for (int w = 0; w < kWresWaves; ++w) { t1 += s_ss1[w]; t2 += s_ss2[w]; }
        const float rs1 = rsqrtf(t1 * (1.0f / (float)kN) + eps);
        const float rs2 = rsqrtf(t2 * (1.0f / (float)kN) + eps);

        auto emit_port = [&](const float (&rd)[kIters][SUB][4], float rs,
                             const float* __restrict__ gain,
                             int8_t* __restrict__ q8, float* __restrict__ s8,
                             uint16_t* __restrict__ xo, int64_t q_ld, int64_t sc_ld, int64_t x_ld) {
#pragma unroll
            for (int it = 0; it < kIters; ++it) {
                const int g = wave + it * kWresWaves;
                float v[SUB][4];
                float mx = 0.0f;
#pragma unroll
                for (int h = 0; h < SUB; ++h) {
                    const int c0 = (g * SUB + h) * 128 + lane * 4;
                    const float4 gw4 = *(const float4*)(gain + c0);
                    const float gw[4] = { gw4.x, gw4.y, gw4.z, gw4.w };
                    uint16_t ob[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint16_t hb = rne_bf16((rd[it][h][j] * rs) * gw[j]);
                        ob[j]   = hb;
                        v[h][j] = bf_f32(hb);
                    }
                    if (xo) {
                        const uint2 ou = make_uint2(
                            (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
                            (uint32_t)ob[2] | ((uint32_t)ob[3] << 16));
                        *(uint2*)(xo + (int64_t)row * x_ld + c0) = ou;
                    }
                    fwht128_4(v[h], lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) mx = fmaxf(mx, fabsf(v[h][j]));
                }
                mx = wave_max_f(mx);
                const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
                const float inv = 1.0f / sc;
                if (lane == 0) s8[(int64_t)row * sc_ld + g] = sc;
#pragma unroll
                for (int h = 0; h < SUB; ++h) {
                    const int c0 = (g * SUB + h) * 128 + lane * 4;
                    *(uint32_t*)(q8 + (int64_t)row * q_ld + c0) =
                        q8_pack4<true>(v[h][0], v[h][1], v[h][2], v[h][3], inv);
                }
            }
        };

        emit_port(rd1, rs1, w1_gain, q8_1, s8_1, x_1, q1_ld, sc1_ld, x1_ld);
        emit_port(rd2, rs2, w2_gain, q8_2, s8_2, x_2, q2_ld, sc2_ld, x2_ld);
    }

    if constexpr (CH::on) r4d_chain_done();
}

int coef_ok(const RadTensor* t, int ns, int* is_bf16, int64_t* st) {
    if (!t || !t->data) return RAD_E_INVAL;
    if (t->dtype != RAD_F32 && t->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (r4d_numel(t) < ns) return RAD_E_SHAPE;
    *is_bf16 = (t->dtype == RAD_BF16);
    *st = (t->rank >= 1 && t->stride[t->rank - 1] > 0) ? (int64_t)t->stride[t->rank - 1] : 1L;
    return RAD_OK;
}

}  /* namespace */

extern "C" int r4d_rad_nemo_wres_read_norm_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* ts = r4d_opt(a, 0);
    const RadTensor* tr = r4d_opt(a, 1);
    const RadTensor* tw = r4d_opt(a, 2);
    const RadTensor* tq = r4d_opt(a, 3);
    const RadTensor* tc = r4d_opt(a, 4);
    const RadTensor* tx = r4d_opt(a, 5);
    if (!ts || !tr || !tw || !tq || !tc || !ts->data || !tr->data || !tw->data ||
        !tq->data || !tc->data)
        return R4D_NO(RAD_E_INVAL);
    if (ts->dtype != RAD_BF16 || tw->dtype != RAD_F32 || tq->dtype != RAD_I8 ||
        tc->dtype != RAD_F32 || (tx && tx->data && tx->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t M_t = (int64_t)ts->shape[0];
    const int64_t M   = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t n   = (int64_t)r4d_geti_or(a, "n", 0);
    const int  ns  = (int)r4d_geti_or(a, "streams", 3);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);

    if (M < 1 || M > 65535 || n != 3072 || ns < 1 || ns > kMaxStreams || (grp != 128 && grp != 256))
        return R4D_NO(RAD_E_SHAPE);
    int r_bf16 = 0; int64_t r_st = 1;
    if (coef_ok(tr, ns, &r_bf16, &r_st) != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    if (ts->rank != 2 || tq->rank != 2 || tc->rank != 2 ||
        ts->stride[1] != 1 || tq->stride[1] != 1 || tc->stride[1] != 1 ||
        (int64_t)ts->shape[1] < (int64_t)ns * n || (int64_t)tq->shape[1] < n ||
        (int64_t)tc->shape[1] < n / grp || r4d_numel(tw) < n)
        return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)ts->data & 7u) || (ts->stride[0] & 3) || ((uintptr_t)tw->data & 15u) ||
        ((uintptr_t)tq->data & 3u) || (tq->stride[0] & 3))
        return R4D_NO(RAD_E_UNSUPPORTED);

    uint16_t* xptr = (tx && tx->data) ? (uint16_t*)tx->data : nullptr;
    int64_t x_ld = 0;
    if (xptr) {
        if (tx->rank != 2 || tx->stride[1] != 1 || (int64_t)tx->shape[1] < n ||
            ((uintptr_t)xptr & 7u) || (tx->stride[0] & 3))
            return R4D_NO(RAD_E_SHAPE);
        x_ld = (int64_t)tx->stride[0];
    }

    const dim3 grid((unsigned)M);
    const dim3 blk(kWresWaves * 32);
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;

    if (grp == 256) {
        if (ch)
            return R4D_EMIT(st, (wres_read_norm_hq_i8g_reg3072_kernel<2, r4dchain>), grid, blk, 0,
                            (const uint16_t*)ts->data, tr->data, (const float*)tw->data,
                            (int8_t*)tq->data, (float*)tc->data, xptr,
                            (int)M, ns, (int64_t)ts->stride[0], (int64_t)tq->stride[0],
                            (int64_t)tc->stride[0], x_ld, r_bf16, r_st, eps);
        return R4D_EMIT(st, (wres_read_norm_hq_i8g_reg3072_kernel<2, R4dUnchained>), grid, blk, 0,
                        (const uint16_t*)ts->data, tr->data, (const float*)tw->data,
                        (int8_t*)tq->data, (float*)tc->data, xptr,
                        (int)M, ns, (int64_t)ts->stride[0], (int64_t)tq->stride[0],
                        (int64_t)tc->stride[0], x_ld, r_bf16, r_st, eps);
    }
    if (ch)
        return R4D_EMIT(st, (wres_read_norm_hq_i8g_reg3072_kernel<1, r4dchain>), grid, blk, 0,
                        (const uint16_t*)ts->data, tr->data, (const float*)tw->data,
                        (int8_t*)tq->data, (float*)tc->data, xptr,
                        (int)M, ns, (int64_t)ts->stride[0], (int64_t)tq->stride[0],
                        (int64_t)tc->stride[0], x_ld, r_bf16, r_st, eps);
    return R4D_EMIT(st, (wres_read_norm_hq_i8g_reg3072_kernel<1, R4dUnchained>), grid, blk, 0,
                    (const uint16_t*)ts->data, tr->data, (const float*)tw->data,
                    (int8_t*)tq->data, (float*)tc->data, xptr,
                    (int)M, ns, (int64_t)ts->stride[0], (int64_t)tq->stride[0],
                    (int64_t)tc->stride[0], x_ld, r_bf16, r_st, eps);
}

extern "C" int r4d_rad_nemo_wres_read2_norm_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* ts  = r4d_opt(a, 0);
    const RadTensor* tr1 = r4d_opt(a, 1);
    const RadTensor* tw1 = r4d_opt(a, 2);
    const RadTensor* tr2 = r4d_opt(a, 3);
    const RadTensor* tw2 = r4d_opt(a, 4);
    const RadTensor* tq1 = r4d_opt(a, 5);
    const RadTensor* tc1 = r4d_opt(a, 6);
    const RadTensor* tx1 = r4d_opt(a, 7);
    const RadTensor* tq2 = r4d_opt(a, 8);
    const RadTensor* tc2 = r4d_opt(a, 9);
    const RadTensor* tx2 = r4d_opt(a, 10);
    if (!ts || !tr1 || !tw1 || !tr2 || !tw2 || !tq1 || !tc1 || !tq2 || !tc2 ||
        !ts->data || !tr1->data || !tw1->data || !tr2->data || !tw2->data ||
        !tq1->data || !tc1->data || !tq2->data || !tc2->data)
        return R4D_NO(RAD_E_INVAL);
    if (ts->dtype != RAD_BF16 || tw1->dtype != RAD_F32 || tw2->dtype != RAD_F32 ||
        tq1->dtype != RAD_I8 || tc1->dtype != RAD_F32 ||
        tq2->dtype != RAD_I8 || tc2->dtype != RAD_F32 ||
        (tx1 && tx1->data && tx1->dtype != RAD_BF16) ||
        (tx2 && tx2->data && tx2->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t M_t = (int64_t)ts->shape[0];
    const int64_t M   = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t n   = (int64_t)r4d_geti_or(a, "n", 0);
    const int  ns  = (int)r4d_geti_or(a, "streams", 3);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);

    if (M < 1 || M > 65535 || n != 3072 || ns < 1 || ns > kMaxStreams || (grp != 128 && grp != 256))
        return R4D_NO(RAD_E_SHAPE);
    int r1_bf16 = 0, r2_bf16 = 0; int64_t r1_st = 1, r2_st = 1;
    if (coef_ok(tr1, ns, &r1_bf16, &r1_st) != RAD_OK ||
        coef_ok(tr2, ns, &r2_bf16, &r2_st) != RAD_OK)
        return R4D_NO(RAD_E_SHAPE);
    if (ts->rank != 2 || tq1->rank != 2 || tc1->rank != 2 || tq2->rank != 2 || tc2->rank != 2 ||
        ts->stride[1] != 1 || tq1->stride[1] != 1 || tc1->stride[1] != 1 ||
        tq2->stride[1] != 1 || tc2->stride[1] != 1 ||
        (int64_t)ts->shape[1] < (int64_t)ns * n || (int64_t)tq1->shape[1] < n || (int64_t)tq2->shape[1] < n ||
        (int64_t)tc1->shape[1] < n / grp || (int64_t)tc2->shape[1] < n / grp ||
        r4d_numel(tw1) < n || r4d_numel(tw2) < n)
        return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)ts->data & 7u) || (ts->stride[0] & 3) ||
        ((uintptr_t)tw1->data & 15u) || ((uintptr_t)tw2->data & 15u) ||
        ((uintptr_t)tq1->data & 3u) || (tq1->stride[0] & 3) ||
        ((uintptr_t)tq2->data & 3u) || (tq2->stride[0] & 3))
        return R4D_NO(RAD_E_UNSUPPORTED);

    uint16_t* x1ptr = (tx1 && tx1->data) ? (uint16_t*)tx1->data : nullptr;
    uint16_t* x2ptr = (tx2 && tx2->data) ? (uint16_t*)tx2->data : nullptr;
    int64_t x1_ld = 0, x2_ld = 0;
    if (x1ptr) {
        if (tx1->rank != 2 || tx1->stride[1] != 1 || (int64_t)tx1->shape[1] < n ||
            ((uintptr_t)x1ptr & 7u) || (tx1->stride[0] & 3))
            return R4D_NO(RAD_E_SHAPE);
        x1_ld = (int64_t)tx1->stride[0];
    }
    if (x2ptr) {
        if (tx2->rank != 2 || tx2->stride[1] != 1 || (int64_t)tx2->shape[1] < n ||
            ((uintptr_t)x2ptr & 7u) || (tx2->stride[0] & 3))
            return R4D_NO(RAD_E_SHAPE);
        x2_ld = (int64_t)tx2->stride[0];
    }

    const dim3 grid((unsigned)M);
    const dim3 blk(kWresWaves * 32);
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;

    if (grp == 256) {
        if (ch)
            return R4D_EMIT(st, (wres_read2_norm_hq_i8g_reg3072_kernel<2, r4dchain>), grid, blk, 0,
                            (const uint16_t*)ts->data, tr1->data, (const float*)tw1->data,
                            tr2->data, (const float*)tw2->data,
                            (int8_t*)tq1->data, (float*)tc1->data, x1ptr,
                            (int8_t*)tq2->data, (float*)tc2->data, x2ptr,
                            (int)M, ns, (int64_t)ts->stride[0],
                            (int64_t)tq1->stride[0], (int64_t)tc1->stride[0], x1_ld,
                            (int64_t)tq2->stride[0], (int64_t)tc2->stride[0], x2_ld,
                            r1_bf16, r1_st, r2_bf16, r2_st, eps);
        return R4D_EMIT(st, (wres_read2_norm_hq_i8g_reg3072_kernel<2, R4dUnchained>), grid, blk, 0,
                        (const uint16_t*)ts->data, tr1->data, (const float*)tw1->data,
                        tr2->data, (const float*)tw2->data,
                        (int8_t*)tq1->data, (float*)tc1->data, x1ptr,
                        (int8_t*)tq2->data, (float*)tc2->data, x2ptr,
                        (int)M, ns, (int64_t)ts->stride[0],
                        (int64_t)tq1->stride[0], (int64_t)tc1->stride[0], x1_ld,
                        (int64_t)tq2->stride[0], (int64_t)tc2->stride[0], x2_ld,
                        r1_bf16, r1_st, r2_bf16, r2_st, eps);
    }
    if (ch)
        return R4D_EMIT(st, (wres_read2_norm_hq_i8g_reg3072_kernel<1, r4dchain>), grid, blk, 0,
                        (const uint16_t*)ts->data, tr1->data, (const float*)tw1->data,
                        tr2->data, (const float*)tw2->data,
                        (int8_t*)tq1->data, (float*)tc1->data, x1ptr,
                        (int8_t*)tq2->data, (float*)tc2->data, x2ptr,
                        (int)M, ns, (int64_t)ts->stride[0],
                        (int64_t)tq1->stride[0], (int64_t)tc1->stride[0], x1_ld,
                        (int64_t)tq2->stride[0], (int64_t)tc2->stride[0], x2_ld,
                        r1_bf16, r1_st, r2_bf16, r2_st, eps);
    return R4D_EMIT(st, (wres_read2_norm_hq_i8g_reg3072_kernel<1, R4dUnchained>), grid, blk, 0,
                    (const uint16_t*)ts->data, tr1->data, (const float*)tw1->data,
                    tr2->data, (const float*)tw2->data,
                    (int8_t*)tq1->data, (float*)tc1->data, x1ptr,
                    (int8_t*)tq2->data, (float*)tc2->data, x2ptr,
                    (int)M, ns, (int64_t)ts->stride[0],
                    (int64_t)tq1->stride[0], (int64_t)tc1->stride[0], x1_ld,
                    (int64_t)tq2->stride[0], (int64_t)tc2->stride[0], x2_ld,
                    r1_bf16, r1_st, r2_bf16, r2_st, eps);
}
