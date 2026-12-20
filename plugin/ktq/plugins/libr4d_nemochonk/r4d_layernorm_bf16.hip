// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_layernorm_bf16.hip -- Chained RDNA 4 LayerNorm (dtype=bf16, M <= 64) for NemoChonk SDSA
 * indexer norms (`q_input_norm`, `k_norm`, n=128) and general short-batch LayerNorm.
 *
 * Eliminates all 18+ unchained libgeneric layernorm_bf16 launches per decode/verify/MTP step.
 * Fast path for n == 128 uses 1 wave32 per row (4 elems/lane), zero LDS, zero barriers.
 * Exact stock ABI 51 `layernorm` schema (biased variance, optional bias `b`, f32 accumulation).
 */

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

__device__ __forceinline__ float ldx_bf16(const uint16_t* p, uint32_t i) {
    return bf16_to_f32(p[i]);
}
__device__ __forceinline__ float ldx_f32(const float* p, uint32_t i) {
    return p[i];
}
template <bool WF32>
__device__ __forceinline__ float ldw_any(const void* p, uint32_t i) {
    if constexpr (WF32) return ((const float*)p)[i];
    return bf16_to_f32(((const uint16_t*)p)[i]);
}
__device__ __forceinline__ float wave_sum_f(float v) {
    v = r4d_dpp_xor_add<0x161>(v);
    v = r4d_dpp_xor_add<0x162>(v);
    v = r4d_dpp_xor_add<0x164>(v);
    v = r4d_dpp_xor_add<0x168>(v);
    v += swap16(v);
    return v;
}

/* Zero-LDS, zero-barrier 1-wave fast path for n == 128 (4 elems/lane, coalesced vector IO). */
template <bool WF32, bool XF32, class CH>
__global__ __launch_bounds__(32)
void layernorm_n128_kernel(
    const void* __restrict__ x,
    const void* __restrict__ w,
    const void* __restrict__ b,
    uint16_t*   __restrict__ y,
    float eps, uint32_t x_ld, uint32_t y_ld)
{
    if constexpr (CH::on) r4d_chain_wait();

    const uint32_t m = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t c0 = lane * 4u;

    float v[4];
    if constexpr (XF32) {
        const float* xr = (const float*)x + (size_t)m * x_ld;
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = xr[c0 + (uint32_t)k];
    } else {
        const uint16_t* xr = (const uint16_t*)x + (size_t)m * x_ld;
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = bf16_to_f32(xr[c0 + (uint32_t)k]);
    }

    float s = v[0] + v[1] + v[2] + v[3];
    const float mean = wave_sum_f(s) * (1.0f / 128.0f);

    float d[4];
    float vv = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        d[k] = v[k] - mean;
        vv = fmaf(d[k], d[k], vv);
    }
    const float inv = rsqrtf(wave_sum_f(vv) * (1.0f / 128.0f) + eps);

    uint16_t* yr = y + (size_t)m * y_ld;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t c = c0 + (uint32_t)k;
        float out = d[k] * inv * ldw_any<WF32>(w, c);
        if (b) out += ldw_any<WF32>(b, c);
        yr[c] = (uint16_t)(bf16_hi_rne_nan(out) >> 16);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* General 4-wave LayerNorm (matches stock libgeneric layernorm_bf16 two-pass biased variance). */
constexpr uint32_t kLnThr = 128;

template <bool WF32, bool XF32, class CH>
__global__ __launch_bounds__(kLnThr)
void layernorm_gen_kernel(
    const void* __restrict__ x,
    const void* __restrict__ w,
    const void* __restrict__ b,
    uint16_t*   __restrict__ y,
    uint32_t n, float eps, uint32_t x_ld, uint32_t y_ld)
{
    if constexpr (CH::on) r4d_chain_wait();

    __shared__ float lds[kLnThr / 32];
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    auto read_x = [&](uint32_t i) -> float {
        if constexpr (XF32) return ldx_f32((const float*)x + (size_t)m * x_ld, i);
        return ldx_bf16((const uint16_t*)x + (size_t)m * x_ld, i);
    };

    float s = 0.0f;
    for (uint32_t i = tid; i < n; i += kLnThr) s += read_x(i);
    s = wave_sum_f(s);
    if (lane == 0) lds[wave] = s;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (uint32_t q = 0; q < kLnThr / 32; ++q) tot += lds[q];
    const float mean = tot / (float)n;

    float v = 0.0f;
    for (uint32_t i = tid; i < n; i += kLnThr) {
        const float d = read_x(i) - mean;
        v = fmaf(d, d, v);
    }
    v = wave_sum_f(v);
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float vtot = 0.0f;
#pragma unroll
    for (uint32_t q = 0; q < kLnThr / 32; ++q) vtot += lds[q];
    const float inv = rsqrtf(vtot / (float)n + eps);

    uint16_t* yr = y + (size_t)m * y_ld;
    for (uint32_t i = tid; i < n; i += kLnThr) {
        float out = (read_x(i) - mean) * inv * ldw_any<WF32>(w, i);
        if (b) out += ldw_any<WF32>(b, i);
        yr[i] = (uint16_t)(bf16_hi_rne_nan(out) >> 16);
    }

    if constexpr (CH::on) r4d_chain_done();
}

}  /* namespace */

extern "C" int r4d_rad_nemo_layernorm_bf16(const RadArgs* a, RadStream s) {
    const RadTensor* tx = r4d_opt(a, 0);
    const RadTensor* tw = r4d_opt(a, 1);
    const RadTensor* tb = r4d_opt(a, 2);
    const RadTensor* ty = r4d_opt(a, 3);
    if (!tx || !tw || !ty || !tx->data || !tw->data || !ty->data) return R4D_NO(RAD_E_INVAL);
    if ((tx->dtype != RAD_BF16 && tx->dtype != RAD_F32) || ty->dtype != RAD_BF16 ||
        (tw->dtype != RAD_F32 && tw->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    const void* bptr = (tb && tb->data) ? tb->data : nullptr;
    if (bptr && tb->dtype != tw->dtype) return R4D_NO(RAD_E_DTYPE);

    const int64_t n = (int64_t)r4d_geti_or(a, "n", (tx->rank >= 1) ? (int64_t)tx->shape[tx->rank - 1] : 0);
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    int64_t M_x = 1, x_ld = n;
    if (tx->rank == 1) {
        if (tx->stride[0] != 1 || (int64_t)tx->shape[0] < n) return R4D_NO(RAD_E_SHAPE);
    } else if (tx->rank == 2) {
        if (tx->stride[1] != 1 || (int64_t)tx->shape[1] < n) return R4D_NO(RAD_E_SHAPE);
        M_x = (int64_t)tx->shape[0];
        x_ld = (int64_t)tx->stride[0];
    } else {
        return R4D_NO(RAD_E_SHAPE);
    }
    int64_t M_y = 1, y_ld = n;
    if (ty->rank == 1) {
        if (ty->stride[0] != 1 || (int64_t)ty->shape[0] < n) return R4D_NO(RAD_E_SHAPE);
    } else if (ty->rank == 2) {
        if (ty->stride[1] != 1 || (int64_t)ty->shape[1] < n) return R4D_NO(RAD_E_SHAPE);
        M_y = (int64_t)ty->shape[0];
        y_ld = (int64_t)ty->stride[0];
    } else {
        return R4D_NO(RAD_E_SHAPE);
    }
    const int64_t M = std::min<int64_t>(M_x, (int64_t)r4d_geti_or(a, "M", M_x));
    if (M < 1 || M > 64 || M_y < M || r4d_numel(tw) < n || (bptr && r4d_numel(tb) < n))
        return R4D_NO(RAD_E_SHAPE);

    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    const bool wf32 = (tw->dtype == RAD_F32);
    const bool xf32 = (tx->dtype == RAD_F32);
    const bool ch   = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;

    if (n == 128) {
#define LN128_EMIT(WF, XF)                                                                         \
    do {                                                                                           \
        if (ch)                                                                                    \
            return R4D_EMIT(st, (layernorm_n128_kernel<WF, XF, r4dchain>), dim3((uint32_t)M),      \
                            dim3(32), 0, tx->data, tw->data, bptr, (uint16_t*)ty->data, eps,       \
                            (uint32_t)x_ld, (uint32_t)y_ld);                                       \
        return R4D_EMIT(st, (layernorm_n128_kernel<WF, XF, R4dUnchained>), dim3((uint32_t)M),      \
                        dim3(32), 0, tx->data, tw->data, bptr, (uint16_t*)ty->data, eps,           \
                        (uint32_t)x_ld, (uint32_t)y_ld);                                           \
    } while (0)
        if (wf32 && !xf32) LN128_EMIT(true, false);
        if (wf32 &&  xf32) LN128_EMIT(true, true);
        if (!wf32 && !xf32) LN128_EMIT(false, false);
        LN128_EMIT(false, true);
#undef LN128_EMIT
    }

#define LNGEN_EMIT(WF, XF)                                                                         \
    do {                                                                                           \
        if (ch)                                                                                    \
            return R4D_EMIT(st, (layernorm_gen_kernel<WF, XF, r4dchain>), dim3((uint32_t)M),       \
                            dim3(kLnThr), 0, tx->data, tw->data, bptr, (uint16_t*)ty->data,        \
                            (uint32_t)n, eps, (uint32_t)x_ld, (uint32_t)y_ld);                     \
        return R4D_EMIT(st, (layernorm_gen_kernel<WF, XF, R4dUnchained>), dim3((uint32_t)M),       \
                        dim3(kLnThr), 0, tx->data, tw->data, bptr, (uint16_t*)ty->data,            \
                        (uint32_t)n, eps, (uint32_t)x_ld, (uint32_t)y_ld);                         \
    } while (0)
    if (wf32 && !xf32) LNGEN_EMIT(true, false);
    if (wf32 &&  xf32) LNGEN_EMIT(true, true);
    if (!wf32 && !xf32) LNGEN_EMIT(false, false);
    LNGEN_EMIT(false, true);
#undef LNGEN_EMIT
}
