// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_relu2_quant.hip: Fused clamped ReLU^2 + FWHT128 + symmetric int8 activation quantization
 * (group=128/256) for NemoChonk. Uses zero LDS, zero barriers, and level-2 r4dchain support. */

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

__device__ __forceinline__ uint16_t rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}
__device__ __forceinline__ float bf_f32(uint16_t h) {
    return bf16_to_f32(h);
}
__device__ __forceinline__ float rnd_bf16(float f) {
    return bf_f32(rne_bf16(f));
}
__device__ __forceinline__ float fast_tanh_pos(float x) {
    if (x < 0.004f) return x;
#if __has_builtin(__builtin_amdgcn_exp2f) && __has_builtin(__builtin_amdgcn_rcpf)
    const float e = __builtin_amdgcn_exp2f(x * (-2.8853900817779268147f));
    return (1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e);
#else
    return tanhf(x);
#endif
}
__device__ __forceinline__ float relu2c_f32(float v, float limit, float inv_lim, int round_clamp) {
    if (v <= 0.0f) return 0.0f;
    float t = limit * fast_tanh_pos(inv_lim != 0.0f ? (v * inv_lim) : (v / limit));
    if (round_clamp) t = rnd_bf16(t);
    if (!(t >= 0.0f) && !(t != t)) t = 0.0f;
    return t * t;
}
__device__ __forceinline__ void fwht128_4(float (&v)[4], int lane) {
    r4d_fwht_wave<128>(v, lane);
}

/* ================================================================== 1. relu2_clamped_had_quant_i8g */
/* Zero-LDS, zero-barrier: 1 wave32 processes SUB (= group/128) consecutive 128-wide blocks.
 * 4 waves/WG grid-stride over all (row, group) pairs so arbitrary M (up to 65535+) works in 1D grid. */
constexpr int kRqWaves = 4;

template <int SUB, class CH>
__global__ __launch_bounds__(kRqWaves * 32)
void relu2_clamped_had_quant_i8g_kernel(
    const uint16_t* __restrict__ x,
    int8_t*         __restrict__ q8,
    float*          __restrict__ s8,
    uint16_t*       __restrict__ x_out,
    int64_t rows, int n_groups,
    int64_t x_ld, int64_t q_ld, int64_t s_ld, int64_t xo_ld,
    float limit, float inv_lim, int round_clamp)
{
    if constexpr (CH::on) r4d_chain_wait_vec();

    const int lane = (int)(threadIdx.x & 31u);
    const int wave = (int)(threadIdx.x >> 5);
    const int64_t total = rows * (int64_t)n_groups;
    const int64_t stride = (int64_t)gridDim.x * kRqWaves;

    for (int64_t idx = (int64_t)blockIdx.x * kRqWaves + wave; idx < total; idx += stride) {
        const int64_t row = idx / n_groups;
        const int  g   = (int)(idx - row * n_groups);

        float v[SUB][4];
        float mx = 0.0f;
#pragma unroll
        for (int h = 0; h < SUB; ++h) {
            const int c0 = (g * SUB + h) * 128 + lane * 4;
            const uint2 xu = *(const uint2*)(x + row * x_ld + c0);
            const uint16_t xb[4] = { (uint16_t)xu.x, (uint16_t)(xu.x >> 16),
                                     (uint16_t)xu.y, (uint16_t)(xu.y >> 16) };
            uint16_t ob[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint16_t rb = rne_bf16(relu2c_f32(bf_f32(xb[k]), limit, inv_lim, round_clamp));
                ob[k]   = rb;
                v[h][k] = bf_f32(rb);
            }
            if (x_out) {
                const uint2 ou = make_uint2(
                    (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
                    (uint32_t)ob[2] | ((uint32_t)ob[3] << 16));
                *(uint2*)(x_out + row * xo_ld + c0) = ou;
            }
            fwht128_4(v[h], lane);
#pragma unroll
            for (int k = 0; k < 4; ++k) mx = fmaxf(mx, fabsf(v[h][k]));
        }
        mx = r4d_wave_max(mx);

        const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
        const float inv = 1.0f / sc;
        if (lane == 0) s8[row * s_ld + g] = sc;
#pragma unroll
        for (int h = 0; h < SUB; ++h) {
            const int c0 = (g * SUB + h) * 128 + lane * 4;
            const uint32_t pk = q8_pack4<true>(v[h][0], v[h][1], v[h][2], v[h][3], inv);
            *(uint32_t*)(q8 + row * q_ld + c0) = pk;
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

unsigned grid_waves(int64_t total_waves, bool ch) {
    const int64_t wgs = (total_waves + kRqWaves - 1) / kRqWaves;
    const uint32_t cl = (uint32_t)(wgs < 1 ? 1 : (wgs > 16384 ? 16384 : wgs));
    return ch ? cl : r4d_cliff_rows(cl, 1u, (uint32_t)kRqWaves);
}

float exact_inv_pow2(float limit) {
    if (limit > 0.0f && (limit == 16.0f || limit == 8.0f || limit == 32.0f || limit == 4.0f))
        return 1.0f / limit;
    return 0.0f;
}

}  /* namespace */

extern "C" int r4d_rad_nemo_relu2_clamped_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* tx  = r4d_opt(a, 0);
    const RadTensor* tq  = r4d_opt(a, 1);
    const RadTensor* ts  = r4d_opt(a, 2);
    const RadTensor* txo = r4d_opt(a, 3);
    if (!tx || !tq || !ts || !tx->data || !tq->data || !ts->data) return R4D_NO(RAD_E_INVAL);
    if (tx->dtype != RAD_BF16 || tq->dtype != RAD_I8 || ts->dtype != RAD_F32 ||
        (txo && txo->data && txo->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t n   = (int64_t)r4d_geti_or(a, "n", tx->rank >= 1 ? (int64_t)tx->shape[tx->rank - 1] : 0);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    const float limit = (float)r4d_getf(a, "limit", 16.0);
    const int round_c = (int)r4d_geti_or(a, "round", 0);

    if ((grp != 128 && grp != 256) || n < grp || (n % grp) != 0 || !(limit > 0.0f))
        return R4D_NO(RAD_E_SHAPE);
    long long xr = 0, qr = 0, sr = 0;
    const long long x_ld = r4d_rows_pitch_ge(tx, n, &xr);
    const long long q_ld = r4d_rows_pitch_ge(tq, n, &qr);
    const long long s_ld = r4d_rows_pitch_ge(ts, n / grp, &sr);
    if (x_ld < n || q_ld < n || s_ld < n / grp || xr < 1 || qr < 1 || sr < 1)
        return R4D_NO(RAD_E_SHAPE);
    const int64_t M = std::min<int64_t>((int64_t)xr, (int64_t)r4d_geti_or(a, "M", xr));
    if (M < 1 || qr < M || sr < M) return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)tx->data & 7u) || (x_ld & 3) ||
        ((uintptr_t)tq->data & 3u) || (q_ld & 3))
        return R4D_NO(RAD_E_UNSUPPORTED);

    uint16_t* xoptr = (txo && txo->data) ? (uint16_t*)txo->data : nullptr;
    int64_t xo_ld = 0;
    if (xoptr) {
        long long xor_ = 0;
        const long long xop = r4d_rows_pitch_ge(txo, n, &xor_);
        if (xop < n || xor_ < M || ((uintptr_t)xoptr & 7u) || (xop & 3))
            return R4D_NO(RAD_E_SHAPE);
        xo_ld = (int64_t)xop;
    }

    const int n_groups = (int)(n / grp);
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const dim3 grid(grid_waves(M * (int64_t)n_groups, ch));
    const dim3 blk(kRqWaves * 32);
    const float inv_lim = exact_inv_pow2(limit);
    const hipStream_t st = (hipStream_t)s;

    if (grp == 256) {
        if (ch)
            return R4D_EMIT(st, (relu2_clamped_had_quant_i8g_kernel<2, r4dchain>), grid, blk, 0,
                            (const uint16_t*)tx->data, (int8_t*)tq->data, (float*)ts->data, xoptr,
                            M, n_groups, (int64_t)x_ld, (int64_t)q_ld,
                            (int64_t)s_ld, xo_ld, limit, inv_lim, round_c);
        return R4D_EMIT(st, (relu2_clamped_had_quant_i8g_kernel<2, R4dUnchained>), grid, blk, 0,
                        (const uint16_t*)tx->data, (int8_t*)tq->data, (float*)ts->data, xoptr,
                        M, n_groups, (int64_t)x_ld, (int64_t)q_ld,
                        (int64_t)s_ld, xo_ld, limit, inv_lim, round_c);
    }
    if (ch)
        return R4D_EMIT(st, (relu2_clamped_had_quant_i8g_kernel<1, r4dchain>), grid, blk, 0,
                        (const uint16_t*)tx->data, (int8_t*)tq->data, (float*)ts->data, xoptr,
                        M, n_groups, (int64_t)x_ld, (int64_t)q_ld,
                        (int64_t)s_ld, xo_ld, limit, inv_lim, round_c);
    return R4D_EMIT(st, (relu2_clamped_had_quant_i8g_kernel<1, R4dUnchained>), grid, blk, 0,
                    (const uint16_t*)tx->data, (int8_t*)tq->data, (float*)ts->data, xoptr,
                    M, n_groups, (int64_t)x_ld, (int64_t)q_ld,
                    (int64_t)s_ld, xo_ld, limit, inv_lim, round_c);
}
