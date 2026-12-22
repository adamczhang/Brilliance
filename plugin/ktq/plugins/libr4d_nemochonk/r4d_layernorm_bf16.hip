// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_layernorm_bf16.hip: Chained RDNA 4 LayerNorm (dtype=bf16, M <= 64) for NemoChonk SDSA
 * indexer norms (`q_input_norm`, `k_norm`, n=128) and general short-batch LayerNorm.
 *
 * Replaces unchained libgeneric layernorm_bf16 launches on decode, verify, and MTP steps.
 * The n == 128 fast path uses one wave32 per row (4 elements/lane) with zero LDS and zero barriers.
 * Matches the stock ABI 52 `layernorm` schema (biased variance, optional bias `b`, f32 accumulation).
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
    if constexpr (CH::on) r4d_chain_wait_vec();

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
        if ((((uintptr_t)xr) & 7u) == 0u) {
            const uint2 u = *(const uint2*)(xr + c0);
            v[0] = bf16_to_f32((uint16_t)(u.x & 0xffffu));
            v[1] = bf16_to_f32((uint16_t)(u.x >> 16));
            v[2] = bf16_to_f32((uint16_t)(u.y & 0xffffu));
            v[3] = bf16_to_f32((uint16_t)(u.y >> 16));
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) v[k] = bf16_to_f32(xr[c0 + (uint32_t)k]);
        }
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
    uint16_t ob[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t c = c0 + (uint32_t)k;
        float out = d[k] * inv * ldw_any<WF32>(w, c);
        if (b) out += ldw_any<WF32>(b, c);
        ob[k] = (uint16_t)(bf16_hi_rne_nan(out) >> 16);
    }
    if ((((uintptr_t)yr) & 7u) == 0u) {
        *(uint2*)(yr + c0) = make_uint2((uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
                                        (uint32_t)ob[2] | ((uint32_t)ob[3] << 16));
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) yr[c0 + (uint32_t)k] = ob[k];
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
    if constexpr (CH::on) r4d_chain_wait_vec();

    __shared__ float lds_s[kLnThr / 32];
    __shared__ float lds_v[kLnThr / 32];
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n4 = n & ~3u;
    const uint16_t* const xr_bf = (!XF32) ? ((const uint16_t*)x + (size_t)m * x_ld) : nullptr;
    uint16_t* const yr = y + (size_t)m * y_ld;
    const bool vx = (!XF32) && ((((uintptr_t)xr_bf) & 7u) == 0u);
    const bool vy = ((((uintptr_t)yr) & 7u) == 0u);

    auto read_x = [&](uint32_t i) -> float {
        if constexpr (XF32) return ldx_f32((const float*)x + (size_t)m * x_ld, i);
        return ldx_bf16(xr_bf, i);
    };

    float s = 0.0f;
    if (!XF32 && vx) {
        for (uint32_t i = tid * 4u; i < n4; i += kLnThr * 4u) {
            const uint2 u = *(const uint2*)(xr_bf + i);
            s += bf16_to_f32((uint16_t)(u.x & 0xffffu));
            s += bf16_to_f32((uint16_t)(u.x >> 16));
            s += bf16_to_f32((uint16_t)(u.y & 0xffffu));
            s += bf16_to_f32((uint16_t)(u.y >> 16));
        }
        for (uint32_t i = n4 + tid; i < n; i += kLnThr) s += ldx_bf16(xr_bf, i);
    } else {
        for (uint32_t i = tid; i < n; i += kLnThr) s += read_x(i);
    }
    s = wave_sum_f(s);
    if (lane == 0) lds_s[wave] = s;
    lds_barrier();
    float tot = 0.0f;
#pragma unroll
    for (uint32_t q = 0; q < kLnThr / 32; ++q) tot += lds_s[q];
    const float mean = tot / (float)n;

    float v = 0.0f;
    if (!XF32 && vx) {
        for (uint32_t i = tid * 4u; i < n4; i += kLnThr * 4u) {
            const uint2 u = *(const uint2*)(xr_bf + i);
            const float d0 = bf16_to_f32((uint16_t)(u.x & 0xffffu)) - mean;
            const float d1 = bf16_to_f32((uint16_t)(u.x >> 16)) - mean;
            const float d2 = bf16_to_f32((uint16_t)(u.y & 0xffffu)) - mean;
            const float d3 = bf16_to_f32((uint16_t)(u.y >> 16)) - mean;
            v = fmaf(d0, d0, v);
            v = fmaf(d1, d1, v);
            v = fmaf(d2, d2, v);
            v = fmaf(d3, d3, v);
        }
        for (uint32_t i = n4 + tid; i < n; i += kLnThr) {
            const float d = ldx_bf16(xr_bf, i) - mean;
            v = fmaf(d, d, v);
        }
    } else {
        for (uint32_t i = tid; i < n; i += kLnThr) {
            const float d = read_x(i) - mean;
            v = fmaf(d, d, v);
        }
    }
    v = wave_sum_f(v);
    if (lane == 0) lds_v[wave] = v;
    lds_barrier();
    float vtot = 0.0f;
#pragma unroll
    for (uint32_t q = 0; q < kLnThr / 32; ++q) vtot += lds_v[q];
    const float inv = rsqrtf(vtot / (float)n + eps);

    if (!XF32 && vx && vy) {
        for (uint32_t i = tid * 4u; i < n4; i += kLnThr * 4u) {
            const uint2 u = *(const uint2*)(xr_bf + i);
            const float x0 = bf16_to_f32((uint16_t)(u.x & 0xffffu));
            const float x1 = bf16_to_f32((uint16_t)(u.x >> 16));
            const float x2 = bf16_to_f32((uint16_t)(u.y & 0xffffu));
            const float x3 = bf16_to_f32((uint16_t)(u.y >> 16));
            float o0 = (x0 - mean) * inv * ldw_any<WF32>(w, i + 0u);
            float o1 = (x1 - mean) * inv * ldw_any<WF32>(w, i + 1u);
            float o2 = (x2 - mean) * inv * ldw_any<WF32>(w, i + 2u);
            float o3 = (x3 - mean) * inv * ldw_any<WF32>(w, i + 3u);
            if (b) {
                o0 += ldw_any<WF32>(b, i + 0u);
                o1 += ldw_any<WF32>(b, i + 1u);
                o2 += ldw_any<WF32>(b, i + 2u);
                o3 += ldw_any<WF32>(b, i + 3u);
            }
            const uint16_t h0 = (uint16_t)(bf16_hi_rne_nan(o0) >> 16);
            const uint16_t h1 = (uint16_t)(bf16_hi_rne_nan(o1) >> 16);
            const uint16_t h2 = (uint16_t)(bf16_hi_rne_nan(o2) >> 16);
            const uint16_t h3 = (uint16_t)(bf16_hi_rne_nan(o3) >> 16);
            *(uint2*)(yr + i) = make_uint2((uint32_t)h0 | ((uint32_t)h1 << 16),
                                           (uint32_t)h2 | ((uint32_t)h3 << 16));
        }
        for (uint32_t i = n4 + tid; i < n; i += kLnThr) {
            float out = (ldx_bf16(xr_bf, i) - mean) * inv * ldw_any<WF32>(w, i);
            if (b) out += ldw_any<WF32>(b, i);
            yr[i] = (uint16_t)(bf16_hi_rne_nan(out) >> 16);
        }
    } else {
        for (uint32_t i = tid; i < n; i += kLnThr) {
            float out = (read_x(i) - mean) * inv * ldw_any<WF32>(w, i);
            if (b) out += ldw_any<WF32>(b, i);
            yr[i] = (uint16_t)(bf16_hi_rne_nan(out) >> 16);
        }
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
    long long M_x = 0, M_y = 0;
    const long long x_ld = r4d_rows_pitch_ge(tx, n, &M_x);
    const long long y_ld = r4d_rows_pitch_ge(ty, n, &M_y);
    if (x_ld < n || y_ld < n || x_ld > 0xffffffffLL || y_ld > 0xffffffffLL || M_x < 1 || M_y < 1)
        return R4D_NO(RAD_E_SHAPE);
    const int64_t M = std::min<int64_t>((int64_t)M_x, (int64_t)r4d_geti_or(a, "M", M_x));
    if (M < 1 || M > 65535 || M_y < M || r4d_numel(tw) < n || (bptr && r4d_numel(tb) < n))
        return R4D_NO(RAD_E_SHAPE);

    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    const bool wf32 = (tw->dtype == RAD_F32);
    const bool xf32 = (tx->dtype == RAD_F32);
    const bool ch   = (r4d_geti_or(a, "chain", 0) != 0) && (M <= 64);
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
