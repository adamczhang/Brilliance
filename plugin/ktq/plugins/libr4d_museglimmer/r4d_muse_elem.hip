// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_muse_elem.hip -- chained RDNA 4 elementwise and single-card sandwich norm kernels for
 * Muse Glimmer 1.0 / 1.5 (gfx1201):
 *   - muse_sigmoid_mul:   y = bf16(a * bf16(sigmoid(g)))  (fuses op_sig + op_mul when aq_o is off)
 *   - muse_post_norm_add: x = bf16(x + bf16(rmsnorm(branch, w_post, wadd, eps)))
 *   - muse_sandwich_norm: x = bf16(x + bf16(rmsnorm(branch, w_post, wadd, post_eps)));
 *                         h = bf16(rmsnorm(x, w_pre, wadd, pre_eps))  (3 ops -> 1 at T=2..16!)
 *
 * Every kernel uses 256-lane ascending-wave sum-of-squares (bit-exact with stock rmsnorm) and
 * zero dynamic LDS (zero spills, full occupancy).
 */
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

constexpr uint32_t kElemThr   = 256u;
constexpr uint32_t kElemWaves = kElemThr / 32u;

/* ---- muse_sigmoid_mul ----------------------------------------------------------------------- */

template <bool VEC8>
__device__ __forceinline__ void muse_sigmoid_mul_body(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ g, uint16_t* __restrict__ y,
    uint32_t M, uint32_t n, uint32_t a_ld, uint32_t g_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint16_t* const ar = a + (size_t)m * a_ld;
    const uint16_t* const gr = g + (size_t)m * g_ld;
    uint16_t* const yr       = y + (size_t)m * y_ld;
    if constexpr (VEC8) {
        const uint32_t ng8 = n >> 3;
        const uint4* const a4 = reinterpret_cast<const uint4*>(ar);
        const uint4* const g4 = reinterpret_cast<const uint4*>(gr);
        uint4* const y4       = reinterpret_cast<uint4*>(yr);
        for (uint32_t q = threadIdx.x; q < ng8; q += kElemThr) {
            const uint4 va = a4[q];
            const uint4 vg = g4[q];
            const uint32_t da[4] = { va.x, va.y, va.z, va.w };
            const uint32_t dg[4] = { vg.x, vg.y, vg.z, vg.w };
            uint32_t dy[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float s0 = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + expf(-bf16w_lo(dg[k])))));
                const float s1 = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + expf(-bf16w_hi(dg[k])))));
                dy[k] = bf16x2_rne_nan(bf16w_lo(da[k]) * s0, bf16w_hi(da[k]) * s1);
            }
            y4[q] = make_uint4(dy[0], dy[1], dy[2], dy[3]);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < n; i += kElemThr) {
            const float s = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + expf(-bf16_to_f32(gr[i])))));
            yr[i] = f32_to_bf16(bf16_to_f32(ar[i]) * s);
        }
    }
}

template <bool VEC8, class CH>
__global__ __launch_bounds__(kElemThr) void muse_sigmoid_mul_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ g, uint16_t* __restrict__ y,
    uint32_t M, uint32_t n, uint32_t a_ld, uint32_t g_ld, uint32_t y_ld) {
    if constexpr (CH::on) r4d_chain_wait();
    muse_sigmoid_mul_body<VEC8>(a, g, y, M, n, a_ld, g_ld, y_ld);
    if constexpr (CH::on) r4d_chain_done();
}

/* ---- muse_post_norm_add / muse_sandwich_norm ------------------------------------------------ */

__device__ __forceinline__ float muse_gain_at(const void* w, uint32_t i, int wf32) {
    return wf32 ? reinterpret_cast<const float*>(w)[i]
                : bf16_to_f32(reinterpret_cast<const uint16_t*>(w)[i]);
}

template <bool WITH_PRE>
__device__ __forceinline__ void muse_sandwich_norm_body(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ br,
    const void* __restrict__ w_post, const void* __restrict__ w_pre,
    uint16_t* __restrict__ h_out,
    uint32_t M, uint32_t n, uint32_t x_ld, uint32_t br_ld, uint32_t h_ld,
    float post_eps, float pre_eps, float wadd, int wp_f32, int wg_f32) {
    __shared__ float s_lds[kElemWaves];
    const uint32_t m = blockIdx.x;
    if (m >= M) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    uint16_t* const xr       = x + (size_t)m * x_ld;
    const uint16_t* const brr = br + (size_t)m * br_ld;
    uint16_t* const hr       = WITH_PRE ? (h_out + (size_t)m * h_ld) : nullptr;

    /* Pass 1: exact 256-lane sum-of-squares of branch for post_norm(post_eps). */
    float ss1 = 0.0f;
    for (uint32_t i = tid; i < n; i += kElemThr) {
        const float v = bf16_to_f32(brr[i]);
        ss1 += v * v;
    }
    ss1 = r4d_wave_sum(ss1);
    if (lane == 0u) s_lds[wave] = ss1;
    lds_barrier();
    float tot1 = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kElemWaves; ++w) tot1 += s_lds[w];
    const float inv1 = rsqrtf(tot1 / (float)n + post_eps);

    /* Pass 2: post_norm(br) + x -> x_new stored in-place; accumulate ss2 for next pre_norm. */
    float ss2 = 0.0f;
    for (uint32_t i = tid; i < n; i += kElemThr) {
        const float gp = muse_gain_at(w_post, i, wp_f32) + wadd;
        const uint16_t post_h = f32_to_bf16((bf16_to_f32(brr[i]) * inv1) * gp);
        const uint16_t xn_h   = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(post_h));
        xr[i] = xn_h;
        if constexpr (WITH_PRE) {
            const float v = bf16_to_f32(xn_h);
            ss2 += v * v;
        }
    }

    if constexpr (WITH_PRE) {
        /* Barrier before writing h_out ensures every thread finished reading brr when h_out == br. */
        ss2 = r4d_wave_sum(ss2);
        lds_barrier();
        if (lane == 0u) s_lds[wave] = ss2;
        lds_barrier();
        float tot2 = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < kElemWaves; ++w) tot2 += s_lds[w];
        const float inv2 = rsqrtf(tot2 / (float)n + pre_eps);

        /* Pass 3: pre_norm(x_new, w_pre, pre_eps) -> h_out. */
        for (uint32_t i = tid; i < n; i += kElemThr) {
            const float gg = muse_gain_at(w_pre, i, wg_f32) + wadd;
            hr[i] = f32_to_bf16((bf16_to_f32(xr[i]) * inv2) * gg);
        }
    }
}

template <bool WITH_PRE, class CH>
__global__ __launch_bounds__(kElemThr) void muse_sandwich_norm_kernel(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ br,
    const void* __restrict__ w_post, const void* __restrict__ w_pre,
    uint16_t* __restrict__ h_out,
    uint32_t M, uint32_t n, uint32_t x_ld, uint32_t br_ld, uint32_t h_ld,
    float post_eps, float pre_eps, float wadd, int wp_f32, int wg_f32) {
    if constexpr (CH::on) r4d_chain_wait();
    muse_sandwich_norm_body<WITH_PRE>(x, br, w_post, w_pre, h_out, M, n, x_ld, br_ld, h_ld,
                                      post_eps, pre_eps, wadd, wp_f32, wg_f32);
    if constexpr (CH::on) r4d_chain_done();
}

}  /* namespace */

extern "C" int r4d_rad_muse_sigmoid_mul(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return R4D_NO(RAD_E_INVAL);
    const RadTensor* ta = r4d_opt(a, 0);
    const RadTensor* tg = r4d_opt(a, 1);
    const RadTensor* ty = r4d_opt(a, 2);
    if (!ta || !tg || !ty || !ta->data || !tg->data || !ty->data) return R4D_NO(RAD_E_INVAL);
    if (ta->dtype != RAD_BF16 || tg->dtype != RAD_BF16 || ty->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);

    const long long n = r4d_geti_or(a, "n", 0);
    if (n < 1) return R4D_NO(RAD_E_SHAPE);
    long long Ma = 0, Mg = 0, My = 0;
    const long long a_ld = r4d_rows_pitch(ta, n, &Ma);
    const long long g_ld = r4d_rows_pitch(tg, n, &Mg);
    const long long y_ld = r4d_rows_pitch(ty, n, &My);
    if (a_ld < 0 || g_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (Ma < 1 || Mg != Ma || My != Ma) return R4D_NO(RAD_E_SHAPE);

    const bool vec8 = ((n & 7) == 0) && ((a_ld & 7) == 0) && ((g_ld & 7) == 0) && ((y_ld & 7) == 0) &&
                      (((uintptr_t)ta->data & 15u) == 0u) &&
                      (((uintptr_t)tg->data & 15u) == 0u) &&
                      (((uintptr_t)ty->data & 15u) == 0u);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t g_rows = r4d_cliff_rows((uint32_t)Ma, 1u, kElemWaves);

#define EMIT_SM(V_, CH_)                                                                       \
    R4D_EMIT(stream, (muse_sigmoid_mul_kernel<V_, CH_>), dim3(g_rows), dim3(kElemThr), 0,      \
             (const uint16_t*)ta->data, (const uint16_t*)tg->data, (uint16_t*)ty->data,        \
             (uint32_t)Ma, (uint32_t)n, (uint32_t)a_ld, (uint32_t)g_ld, (uint32_t)y_ld)
    if (vec8) return chain ? EMIT_SM(true, r4dchain)  : EMIT_SM(true, R4dUnchained);
    return           chain ? EMIT_SM(false, r4dchain) : EMIT_SM(false, R4dUnchained);
#undef EMIT_SM
}

static int launch_sandwich_elem(const RadArgs* a, RadStream stream, bool with_pre) {
    if (!a || a->n_t < (with_pre ? 5 : 3)) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tx  = r4d_opt(a, 0);
    const RadTensor* tbr = r4d_opt(a, 1);
    const RadTensor* twp = r4d_opt(a, 2);
    const RadTensor* twg = with_pre ? r4d_opt(a, 3) : nullptr;
    const RadTensor* th  = with_pre ? r4d_opt(a, 4) : nullptr;
    if (!tx || !tbr || !twp || !tx->data || !tbr->data || !twp->data) return R4D_NO(RAD_E_INVAL);
    if (with_pre && (!twg || !th || !twg->data || !th->data)) return R4D_NO(RAD_E_INVAL);
    if (tx->dtype != RAD_BF16 || tbr->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (twp->dtype != RAD_F32 && twp->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (with_pre && ((twg->dtype != RAD_F32 && twg->dtype != RAD_BF16) || th->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const long long n = r4d_geti_or(a, "n", 0);
    if (n < 1 || r4d_numel(twp) != n || (with_pre && r4d_numel(twg) != n))
        return R4D_NO(RAD_E_SHAPE);

    long long Mx = 0, Mb = 0, Mh = 0;
    const long long x_ld  = r4d_rows_pitch(tx, n, &Mx);
    const long long br_ld = r4d_rows_pitch(tbr, n, &Mb);
    const long long h_ld  = with_pre ? r4d_rows_pitch(th, n, &Mh) : 0;
    if (x_ld < 0 || br_ld < 0 || (with_pre && h_ld < 0)) return R4D_NO(RAD_E_STRIDE);
    if (Mx < 1 || Mb != Mx || (with_pre && Mh != Mx)) return R4D_NO(RAD_E_SHAPE);

    const float post_eps = (float)r4d_getf(a, with_pre ? "post_eps" : "eps", 1e-8);
    const float pre_eps  = (float)r4d_getf(a, "pre_eps", 1e-5);
    const float wadd     = (float)r4d_getf(a, "wadd", 1.0);
    if (!(post_eps > 0.0f) || (with_pre && !(pre_eps > 0.0f))) return R4D_NO(RAD_E_INVAL);

    const int wp_f32 = twp->dtype == RAD_F32 ? 1 : 0;
    const int wg_f32 = (with_pre && twg->dtype == RAD_F32) ? 1 : 0;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t g_rows = r4d_cliff_rows((uint32_t)Mx, 1u, kElemWaves);

#define EMIT_SW(P_, CH_)                                                                       \
    R4D_EMIT(stream, (muse_sandwich_norm_kernel<P_, CH_>), dim3(g_rows), dim3(kElemThr), 0,    \
             (uint16_t*)tx->data, (const uint16_t*)tbr->data, twp->data,                       \
             with_pre ? twg->data : nullptr, with_pre ? (uint16_t*)th->data : nullptr,         \
             (uint32_t)Mx, (uint32_t)n, (uint32_t)x_ld, (uint32_t)br_ld, (uint32_t)h_ld,       \
             post_eps, pre_eps, wadd, wp_f32, wg_f32)
    if (with_pre) return chain ? EMIT_SW(true, r4dchain)  : EMIT_SW(true, R4dUnchained);
    return               chain ? EMIT_SW(false, r4dchain) : EMIT_SW(false, R4dUnchained);
#undef EMIT_SW
}

extern "C" int r4d_rad_muse_post_norm_add(const RadArgs* a, RadStream stream) {
    return launch_sandwich_elem(a, stream, false);
}

extern "C" int r4d_rad_muse_sandwich_norm(const RadArgs* a, RadStream stream) {
    return launch_sandwich_elem(a, stream, true);
}
