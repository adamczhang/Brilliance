// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_relu2_quant.hip -- Fused clamped ReLU^2 + activation quantization kernels for NemoChonk:
 *   1. relu2_clamped_had_quant_i8g: relu2_clamped -> 128-wide FWHT -> symmetric int8 (g=128/256)
 *      Replaces relu2_clamped + had_quant_act_i8g across 12 dense + 30 shared FFNs (42 launches/step).
 *   2. relu2_clamped_quant_fp8: relu2_clamped -> per-32 UE8M0 E4M3 FP8 quantization
 *      Replaces relu2_clamped + quant_act_fp8(ue8m0, g=32) across 18 MXFP4 MoE layers (18 launches/step).
 *
 * Both kernels are zero-LDS, zero-barrier, 100% chained (r4dchain) for decode, and bit-exact to
 * the unfused pairs.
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

__device__ __forceinline__ uint16_t rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}
__device__ __forceinline__ float bf_f32(uint16_t h) {
    return bf16_to_f32(h);
}
__device__ __forceinline__ float rnd_bf16(float f) {
    return bf_f32(rne_bf16(f));
}
__device__ __forceinline__ float relu2c_f32(float v, float limit, float inv_lim, int round_clamp) {
    float t = limit * tanhf(inv_lim != 0.0f ? (v * inv_lim) : (v / limit));
    if (round_clamp) t = rnd_bf16(t);
    if (!(t >= 0.0f) && !(t != t)) t = 0.0f;
    return t * t;
}
__device__ __forceinline__ void fwht128_4(float (&v)[4], int lane) {
    r4d_fwht_wave<128>(v, lane);
}

__device__ __forceinline__ float ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    const uint32_t bits = __float_as_uint(raw);
    uint32_t e = (bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0u);
    if (e > 0x7f000000u) e = 0x7f000000u;
    return __uint_as_float(e);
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
    if constexpr (CH::on) r4d_chain_wait();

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

__device__ __forceinline__ int32_t live_rows_vec(const int32_t* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

/* ================================================================== 2. relu2_clamped_quant_fp8 (g=32) */
/* Four 8-lane sub-groups per wave32: each wave processes 4 groups of 32 elements (= 128 elements)
 * per iteration with coalesced 8-byte bf16 loads and 4-byte E4M3 stores, zero LDS, zero barriers.
 * Optional `live` pointer (`eoff + live_idx`) skips dead padded rows under EP (50% savings at TP2,
 * 75% at TP4) using a vector-path atomic load so chain_scalar_audit stays 0 violations. */
template <bool UE8M0, class CH>
__global__ __launch_bounds__(kRqWaves * 32)
void relu2_clamped_quant_fp8_g32_kernel(
    const uint16_t* __restrict__ x,
    uint8_t*        __restrict__ q,
    float*          __restrict__ s,
    uint16_t*       __restrict__ x_out,
    const int32_t*  __restrict__ live_ptr,
    int64_t rows, int n_blocks128,
    int64_t x_ld, int64_t q_ld, int64_t s_ld, int64_t xo_ld,
    float limit, float inv_lim, int round_clamp)
{
    if constexpr (CH::on) r4d_chain_wait();

    int64_t eff_rows = rows;
    if (live_ptr) {
        const int64_t lv = (int64_t)live_rows_vec(live_ptr);
        if (lv < eff_rows) eff_rows = (lv > 0) ? lv : 0;
    }

    const int lane   = (int)(threadIdx.x & 31u);
    const int wave   = (int)(threadIdx.x >> 5);
    const int sub_g  = lane >> 3;       /* 0..3 (which 32-elem group within this 128-elem block) */
    const int sub_ln = lane & 7;        /* 0..7 (4 elems/lane -> 32 elems/sub-group) */
    const int64_t total = eff_rows * (int64_t)n_blocks128;
    const int64_t stride = (int64_t)gridDim.x * kRqWaves;

    for (int64_t idx = (int64_t)blockIdx.x * kRqWaves + wave; idx < total; idx += stride) {
        const int64_t row = idx / n_blocks128;
        const int  b128 = (int)(idx - row * n_blocks128);
        const int  c0   = b128 * 128 + lane * 4;

        const uint2 xu = *(const uint2*)(x + row * x_ld + c0);
        const uint16_t xb[4] = { (uint16_t)xu.x, (uint16_t)(xu.x >> 16),
                                 (uint16_t)xu.y, (uint16_t)(xu.y >> 16) };
        float v[4];
        uint16_t ob[4];
        float mx = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint16_t rb = rne_bf16(relu2c_f32(bf_f32(xb[k]), limit, inv_lim, round_clamp));
            ob[k] = rb;
            v[k]  = bf_f32(rb);
            mx    = fmaxf(mx, fabsf(v[k]));
        }
        if (x_out) {
            const uint2 ou = make_uint2(
                (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
                (uint32_t)ob[2] | ((uint32_t)ob[3] << 16));
            *(uint2*)(x_out + row * xo_ld + c0) = ou;
        }

        /* 8-lane sub-group max (xor 1, 2, 4 stays within [8*sub_g .. 8*sub_g + 7]). */
        mx = r4d_xor_max<8>(mx);

        const float raw = mx * (1.0f / 448.0f);
        const float sc  = (mx > 0.0f) ? (UE8M0 ? ue8m0_ceil(raw) : raw) : 1.0f;
        const float inv = 1.0f / sc;

        if (sub_ln == 0) s[row * s_ld + b128 * 4 + sub_g] = sc;

        int pk = 0;
        pk = __builtin_amdgcn_cvt_pk_fp8_f32(
            fminf(fmaxf(v[0] * inv, -448.0f), 448.0f),
            fminf(fmaxf(v[1] * inv, -448.0f), 448.0f), pk, false);
        pk = __builtin_amdgcn_cvt_pk_fp8_f32(
            fminf(fmaxf(v[2] * inv, -448.0f), 448.0f),
            fminf(fmaxf(v[3] * inv, -448.0f), 448.0f), pk, true);
        *(uint32_t*)(q + row * q_ld + c0) = (uint32_t)pk;
    }

    if constexpr (CH::on) r4d_chain_done();
}

unsigned grid_waves(int64_t total_waves) {
    const int64_t wgs = (total_waves + kRqWaves - 1) / kRqWaves;
    return (unsigned)(wgs < 1 ? 1 : (wgs > 16384 ? 16384 : wgs));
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

    const int64_t M_t = (int64_t)tx->shape[0];
    const int64_t M   = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t n   = (int64_t)r4d_geti_or(a, "n", (int64_t)tx->shape[1]);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    const float limit = (float)r4d_getf(a, "limit", 16.0);
    const int round_c = (int)r4d_geti_or(a, "round", 0);

    if (M < 1 || (grp != 128 && grp != 256) || n < grp || (n % grp) != 0 || !(limit > 0.0f))
        return R4D_NO(RAD_E_SHAPE);
    if (tx->rank != 2 || tq->rank != 2 || ts->rank != 2 ||
        tx->stride[1] != 1 || tq->stride[1] != 1 || ts->stride[1] != 1 ||
        (int64_t)tx->shape[1] < n || (int64_t)tq->shape[1] < n || (int64_t)ts->shape[1] < n / grp)
        return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)tx->data & 7u) || (tx->stride[0] & 3) ||
        ((uintptr_t)tq->data & 3u) || (tq->stride[0] & 3))
        return R4D_NO(RAD_E_UNSUPPORTED);

    uint16_t* xoptr = (txo && txo->data) ? (uint16_t*)txo->data : nullptr;
    int64_t xo_ld = 0;
    if (xoptr) {
        if (txo->rank != 2 || txo->stride[1] != 1 || (int64_t)txo->shape[1] < n ||
            ((uintptr_t)xoptr & 7u) || (txo->stride[0] & 3))
            return R4D_NO(RAD_E_SHAPE);
        xo_ld = (int64_t)txo->stride[0];
    }

    const int n_groups = (int)(n / grp);
    const dim3 grid(grid_waves(M * (int64_t)n_groups));
    const dim3 blk(kRqWaves * 32);
    const float inv_lim = exact_inv_pow2(limit);
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;

    if (grp == 256) {
        if (ch)
            return R4D_EMIT(st, (relu2_clamped_had_quant_i8g_kernel<2, r4dchain>), grid, blk, 0,
                            (const uint16_t*)tx->data, (int8_t*)tq->data, (float*)ts->data, xoptr,
                            M, n_groups, (int64_t)tx->stride[0], (int64_t)tq->stride[0],
                            (int64_t)ts->stride[0], xo_ld, limit, inv_lim, round_c);
        return R4D_EMIT(st, (relu2_clamped_had_quant_i8g_kernel<2, R4dUnchained>), grid, blk, 0,
                        (const uint16_t*)tx->data, (int8_t*)tq->data, (float*)ts->data, xoptr,
                        M, n_groups, (int64_t)tx->stride[0], (int64_t)tq->stride[0],
                        (int64_t)ts->stride[0], xo_ld, limit, inv_lim, round_c);
    }
    if (ch)
        return R4D_EMIT(st, (relu2_clamped_had_quant_i8g_kernel<1, r4dchain>), grid, blk, 0,
                        (const uint16_t*)tx->data, (int8_t*)tq->data, (float*)ts->data, xoptr,
                        M, n_groups, (int64_t)tx->stride[0], (int64_t)tq->stride[0],
                        (int64_t)ts->stride[0], xo_ld, limit, inv_lim, round_c);
    return R4D_EMIT(st, (relu2_clamped_had_quant_i8g_kernel<1, R4dUnchained>), grid, blk, 0,
                    (const uint16_t*)tx->data, (int8_t*)tq->data, (float*)ts->data, xoptr,
                    M, n_groups, (int64_t)tx->stride[0], (int64_t)tq->stride[0],
                    (int64_t)ts->stride[0], xo_ld, limit, inv_lim, round_c);
}

extern "C" int r4d_rad_nemo_relu2_clamped_quant_fp8(const RadArgs* a, RadStream s) {
    const RadTensor* tx   = r4d_opt(a, 0);
    const RadTensor* tq   = r4d_opt(a, 1);
    const RadTensor* ts   = r4d_opt(a, 2);
    const RadTensor* txo  = r4d_opt(a, 3);
    const RadTensor* tlv  = r4d_opt(a, 4);
    if (!tx || !tq || !ts || !tx->data || !tq->data || !ts->data) return R4D_NO(RAD_E_INVAL);
    if (tx->dtype != RAD_BF16 || tq->dtype != RAD_F8E4M3 || ts->dtype != RAD_F32 ||
        (txo && txo->data && txo->dtype != RAD_BF16) ||
        (tlv && tlv->data && tlv->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t M_t = (int64_t)tx->shape[0];
    const int64_t M   = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t n   = (int64_t)r4d_geti_or(a, "n", (int64_t)tx->shape[1]);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 32);
    const int  ue8 = (int)r4d_geti_or(a, "ue8m0", 1);
    const float limit = (float)r4d_getf(a, "limit", 16.0);
    const int round_c = (int)r4d_geti_or(a, "round", 1);

    if (M < 1 || grp != 32 || n < 128 || (n & 127) != 0 || !(limit > 0.0f))
        return R4D_NO(RAD_E_SHAPE);
    if (tx->rank != 2 || tq->rank != 2 || ts->rank != 2 ||
        tx->stride[1] != 1 || tq->stride[1] != 1 || ts->stride[1] != 1 ||
        (int64_t)tx->shape[1] < n || (int64_t)tq->shape[1] < n || (int64_t)ts->shape[1] < n / 32)
        return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)tx->data & 7u) || (tx->stride[0] & 3) ||
        ((uintptr_t)tq->data & 3u) || (tq->stride[0] & 3))
        return R4D_NO(RAD_E_UNSUPPORTED);

    uint16_t* xoptr = (txo && txo->data) ? (uint16_t*)txo->data : nullptr;
    int64_t xo_ld = 0;
    if (xoptr) {
        if (txo->rank != 2 || txo->stride[1] != 1 || (int64_t)txo->shape[1] < n ||
            ((uintptr_t)xoptr & 7u) || (txo->stride[0] & 3))
            return R4D_NO(RAD_E_SHAPE);
        xo_ld = (int64_t)txo->stride[0];
    }
    const int32_t* lvptr = nullptr;
    if (tlv && tlv->data) {
        if (r4d_numel(tlv) < 1) return R4D_NO(RAD_E_SHAPE);
        lvptr = (const int32_t*)tlv->data;
    }

    const int n_b128 = (int)(n / 128);
    const dim3 grid(grid_waves(M * (int64_t)n_b128));
    const dim3 blk(kRqWaves * 32);
    const float inv_lim = exact_inv_pow2(limit);
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;

    if (ue8) {
        if (ch)
            return R4D_EMIT(st, (relu2_clamped_quant_fp8_g32_kernel<true, r4dchain>), grid, blk, 0,
                            (const uint16_t*)tx->data, (uint8_t*)tq->data, (float*)ts->data, xoptr,
                            lvptr, M, n_b128, (int64_t)tx->stride[0], (int64_t)tq->stride[0],
                            (int64_t)ts->stride[0], xo_ld, limit, inv_lim, round_c);
        return R4D_EMIT(st, (relu2_clamped_quant_fp8_g32_kernel<true, R4dUnchained>), grid, blk, 0,
                        (const uint16_t*)tx->data, (uint8_t*)tq->data, (float*)ts->data, xoptr,
                        lvptr, M, n_b128, (int64_t)tx->stride[0], (int64_t)tq->stride[0],
                        (int64_t)ts->stride[0], xo_ld, limit, inv_lim, round_c);
    }
    if (ch)
        return R4D_EMIT(st, (relu2_clamped_quant_fp8_g32_kernel<false, r4dchain>), grid, blk, 0,
                        (const uint16_t*)tx->data, (uint8_t*)tq->data, (float*)ts->data, xoptr,
                        lvptr, M, n_b128, (int64_t)tx->stride[0], (int64_t)tq->stride[0],
                        (int64_t)ts->stride[0], xo_ld, limit, inv_lim, round_c);
    return R4D_EMIT(st, (relu2_clamped_quant_fp8_g32_kernel<false, R4dUnchained>), grid, blk, 0,
                    (const uint16_t*)tx->data, (uint8_t*)tq->data, (float*)ts->data, xoptr,
                    lvptr, M, n_b128, (int64_t)tx->stride[0], (int64_t)tq->stride[0],
                    (int64_t)ts->stride[0], xo_ld, limit, inv_lim, round_c);
}
