// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_muse_elem.hip -- chained vectorized RDNA 4 elementwise and single-card sandwich norm kernels
 * for Meta Muse Glimmer 1.0 / 1.5 (gfx1201):
 *   - muse_sigmoid_mul:   y = bf16(a * bf16(sigmoid(g)))  (standalone fallback when aq_o is on)
 *   - muse_post_norm_add: x = bf16(x + bf16(rmsnorm(branch, w_post, wadd, eps)))
 *   - muse_sandwich_norm:     x = bf16(x + bf16(rmsnorm(branch, w_post, wadd, post_eps)));
 *                             h = bf16(rmsnorm(x, w_pre, wadd, pre_eps))
 *   - muse_sandwich_norm_rot: same sandwich + multi-plane suh FWHT128 -> aq_f16 (optional h_out)
 *
 * Fast path (n <= 8192, n % 8 == 0, 16-byte aligned, covering Muse Glimmer n=6656):
 *   - 128-bit uint4/float4 loads and stores (8 bf16 elements per transaction)
 *   - Register-staged branch and x_new (4 uint4s = 16 VGPRs per thread), cutting HBM reads in half
 *   - Zero dynamic LDS, zero spills, r4d_chain_wait_vec() (no redundant s_dcache_inv)
 */
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

constexpr uint32_t kElemThr   = 256u;
constexpr uint32_t kElemWaves = kElemThr / 32u;
constexpr uint32_t kMaxVec    = 4u;   /* up to 256 * 4 * 8 = 8192 elements register-staged */

/* ---- helpers -------------------------------------------------------------------------------- */

__device__ __forceinline__ void load_gain8(const void* __restrict__ w, uint32_t q, int wf32,
                                           float (&g)[8]) {
    if (wf32) {
        const float4* const w4 = reinterpret_cast<const float4*>(w);
        const float4 lo = w4[2u * q];
        const float4 hi = w4[2u * q + 1u];
        g[0] = lo.x; g[1] = lo.y; g[2] = lo.z; g[3] = lo.w;
        g[4] = hi.x; g[5] = hi.y; g[6] = hi.z; g[7] = hi.w;
    } else {
        const uint4 v = reinterpret_cast<const uint4*>(w)[q];
        g[0] = bf16w_lo(v.x); g[1] = bf16w_hi(v.x);
        g[2] = bf16w_lo(v.y); g[3] = bf16w_hi(v.y);
        g[4] = bf16w_lo(v.z); g[5] = bf16w_hi(v.z);
        g[6] = bf16w_lo(v.w); g[7] = bf16w_hi(v.w);
    }
}

__device__ __forceinline__ float sumsq_u4(uint4 v) {
    const float f0 = bf16w_lo(v.x), f1 = bf16w_hi(v.x);
    const float f2 = bf16w_lo(v.y), f3 = bf16w_hi(v.y);
    const float f4 = bf16w_lo(v.z), f5 = bf16w_hi(v.z);
    const float f6 = bf16w_lo(v.w), f7 = bf16w_hi(v.w);
    return ((f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3)) +
           ((f4 * f4 + f5 * f5) + (f6 * f6 + f7 * f7));
}

__device__ __forceinline__ float muse_gain_at(const void* w, uint32_t i, int wf32) {
    return wf32 ? reinterpret_cast<const float*>(w)[i]
                : bf16_to_f32(reinterpret_cast<const uint16_t*>(w)[i]);
}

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
                const float s0 = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + __expf(-bf16w_lo(dg[k])))));
                const float s1 = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + __expf(-bf16w_hi(dg[k])))));
                dy[k] = bf16x2_rne_nan(bf16w_lo(da[k]) * s0, bf16w_hi(da[k]) * s1);
            }
            y4[q] = make_uint4(dy[0], dy[1], dy[2], dy[3]);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < n; i += kElemThr) {
            const float s = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + __expf(-bf16_to_f32(gr[i])))));
            yr[i] = f32_to_bf16(bf16_to_f32(ar[i]) * s);
        }
    }
}

template <bool VEC8, class CH>
__global__ __launch_bounds__(kElemThr) void muse_sigmoid_mul_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ g, uint16_t* __restrict__ y,
    uint32_t M, uint32_t n, uint32_t a_ld, uint32_t g_ld, uint32_t y_ld) {
    if constexpr (CH::on) r4d_chain_wait_vec();
    muse_sigmoid_mul_body<VEC8>(a, g, y, M, n, a_ld, g_ld, y_ld);
    if constexpr (CH::on) r4d_chain_done();
}

/* ---- muse_post_norm_add / muse_sandwich_norm ------------------------------------------------ */

template <bool WITH_PRE, bool VEC8>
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
    uint16_t* const xr        = x + (size_t)m * x_ld;
    const uint16_t* const brr = br + (size_t)m * br_ld;
    uint16_t* const hr        = WITH_PRE ? (h_out + (size_t)m * h_ld) : nullptr;

    if constexpr (VEC8) {
        const uint32_t wpr = n >> 3;
        const uint4* const br4 = reinterpret_cast<const uint4*>(brr);
        uint4* const x4        = reinterpret_cast<uint4*>(xr);
        uint4* const h4        = WITH_PRE ? reinterpret_cast<uint4*>(hr) : nullptr;

        /* Pass 1: single 128-bit read of branch staged into registers + sum-of-squares. */
        uint4 v_reg[kMaxVec];
        float ss1 = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < kMaxVec; ++k) {
            const uint32_t q = tid + k * kElemThr;
            if (q < wpr) {
                const uint4 vb = br4[q];
                v_reg[k] = vb;
                ss1 += sumsq_u4(vb);
            }
        }
        ss1 = r4d_wave_sum(ss1);
        if (lane == 0u) s_lds[wave] = ss1;
        lds_barrier();
        float tot1 = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < kElemWaves; ++w) tot1 += s_lds[w];
        const float inv1 = rsqrtf(tot1 / (float)n + post_eps);

        /* Pass 2: post_norm(v_reg) + x -> x_new stored in-place and staged back into v_reg. */
        float ss2 = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < kMaxVec; ++k) {
            const uint32_t q = tid + k * kElemThr;
            if (q < wpr) {
                float gp[8];
                load_gain8(w_post, q, wp_f32, gp);
                const uint4 vx = x4[q];
                const uint4 vb = v_reg[k];
                const uint32_t db[4] = { vb.x, vb.y, vb.z, vb.w };
                const uint32_t dx[4] = { vx.x, vx.y, vx.z, vx.w };
                uint32_t dn[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float p0 = bf16_to_f32(f32_to_bf16((bf16w_lo(db[j]) * inv1) * (gp[2 * j] + wadd)));
                    const float p1 = bf16_to_f32(f32_to_bf16((bf16w_hi(db[j]) * inv1) * (gp[2 * j + 1] + wadd)));
                    dn[j] = bf16x2_rne_nan(bf16w_lo(dx[j]) + p0, bf16w_hi(dx[j]) + p1);
                }
                const uint4 vxn = make_uint4(dn[0], dn[1], dn[2], dn[3]);
                x4[q] = vxn;
                if constexpr (WITH_PRE) {
                    v_reg[k] = vxn;
                    ss2 += sumsq_u4(vxn);
                }
            }
        }

        if constexpr (WITH_PRE) {
            ss2 = r4d_wave_sum(ss2);
            lds_barrier();
            if (lane == 0u) s_lds[wave] = ss2;
            lds_barrier();
            float tot2 = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < kElemWaves; ++w) tot2 += s_lds[w];
            const float inv2 = rsqrtf(tot2 / (float)n + pre_eps);

            /* Pass 3: pre_norm(v_reg, w_pre, pre_eps) -> h_out (zero re-read of x). */
#pragma unroll
            for (uint32_t k = 0; k < kMaxVec; ++k) {
                const uint32_t q = tid + k * kElemThr;
                if (q < wpr) {
                    float gg[8];
                    load_gain8(w_pre, q, wg_f32, gg);
                    const uint4 vx = v_reg[k];
                    const uint32_t dx[4] = { vx.x, vx.y, vx.z, vx.w };
                    uint32_t dh[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        dh[j] = bf16x2_rne_nan((bf16w_lo(dx[j]) * inv2) * (gg[2 * j] + wadd),
                                               (bf16w_hi(dx[j]) * inv2) * (gg[2 * j + 1] + wadd));
                    }
                    h4[q] = make_uint4(dh[0], dh[1], dh[2], dh[3]);
                }
            }
        }
    } else {
        /* Scalar fallback for arbitrary n > 8192 or unaligned pointers. */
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
            ss2 = r4d_wave_sum(ss2);
            lds_barrier();
            if (lane == 0u) s_lds[wave] = ss2;
            lds_barrier();
            float tot2 = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < kElemWaves; ++w) tot2 += s_lds[w];
            const float inv2 = rsqrtf(tot2 / (float)n + pre_eps);

            for (uint32_t i = tid; i < n; i += kElemThr) {
                const float gg = muse_gain_at(w_pre, i, wg_f32) + wadd;
                hr[i] = f32_to_bf16((bf16_to_f32(xr[i]) * inv2) * gg);
            }
        }
    }
}

template <bool WITH_PRE, bool VEC8, class CH>
__global__ __launch_bounds__(kElemThr) void muse_sandwich_norm_kernel(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ br,
    const void* __restrict__ w_post, const void* __restrict__ w_pre,
    uint16_t* __restrict__ h_out,
    uint32_t M, uint32_t n, uint32_t x_ld, uint32_t br_ld, uint32_t h_ld,
    float post_eps, float pre_eps, float wadd, int wp_f32, int wg_f32) {
    if constexpr (CH::on) r4d_chain_wait_vec();
    muse_sandwich_norm_body<WITH_PRE, VEC8>(x, br, w_post, w_pre, h_out, M, n, x_ld, br_ld, h_ld,
                                            post_eps, pre_eps, wadd, wp_f32, wg_f32);
    if constexpr (CH::on) r4d_chain_done();
}

/* ---- muse_sandwich_norm_rot (local 128-bit single-read sandwich + multi-plane FWHT128) ------ */

struct MuseElemRotArgs {
    const uint16_t* suh[4];
    uint16_t*       aq_out;
    uint32_t        aq_ld;
    int             planes;
};

template <bool VEC8>
__device__ __forceinline__ void muse_elem_rot_epilogue(
    const uint16_t* __restrict__ xn_src, const void* __restrict__ w_pre,
    uint16_t* __restrict__ hr, const MuseElemRotArgs& rot,
    uint32_t row, uint32_t n, float inv2, float wadd, int wg_f32, uint32_t lane, uint32_t wave) {
    uint16_t* const aqr = rot.aq_out + (size_t)row * rot.aq_ld;
    const uint32_t n_blks = n >> 7;
    for (uint32_t blk = wave; blk < n_blks; blk += kElemWaves) {
        const uint32_t off = (blk << 7) + (lane << 2);
        const uint2 vx = *reinterpret_cast<const uint2*>(xn_src + off);
        float gg[4];
        if (wg_f32) {
            if constexpr (VEC8) {
                const float4 g4 = *reinterpret_cast<const float4*>(
                    reinterpret_cast<const float*>(w_pre) + off);
                gg[0] = g4.x; gg[1] = g4.y; gg[2] = g4.z; gg[3] = g4.w;
            } else {
                const float* const gp = reinterpret_cast<const float*>(w_pre) + off;
                gg[0] = gp[0]; gg[1] = gp[1]; gg[2] = gp[2]; gg[3] = gp[3];
            }
        } else {
            const uint2 g2 = *reinterpret_cast<const uint2*>(
                reinterpret_cast<const uint16_t*>(w_pre) + off);
            gg[0] = bf16w_lo(g2.x); gg[1] = bf16w_hi(g2.x);
            gg[2] = bf16w_lo(g2.y); gg[3] = bf16w_hi(g2.y);
        }
        const uint2 h2 = make_uint2(
            bf16x2_rne_nan((bf16w_lo(vx.x) * inv2) * (gg[0] + wadd),
                           (bf16w_hi(vx.x) * inv2) * (gg[1] + wadd)),
            bf16x2_rne_nan((bf16w_lo(vx.y) * inv2) * (gg[2] + wadd),
                           (bf16w_hi(vx.y) * inv2) * (gg[3] + wadd)));
        if (hr) *reinterpret_cast<uint2*>(hr + off) = h2;

        const uint2 s0 = *reinterpret_cast<const uint2*>(rot.suh[0] + off);
        const uint2 r0 = r4d_rotate128_bf16_x4(h2, s0, (int)lane);
        *reinterpret_cast<uint2*>(aqr + off) = r0;
        uint2 s_prev = s0, r_prev = r0;
#pragma unroll
        for (int p = 1; p < 4; ++p) {
            if (p < rot.planes) {
                const uint2 sp = *reinterpret_cast<const uint2*>(rot.suh[p] + off);
                uint2 rp;
                if (__builtin_amdgcn_ballot_w32((sp.x != s0.x) || (sp.y != s0.y)) == 0u) {
                    rp = r0;
                } else if (__builtin_amdgcn_ballot_w32((sp.x != s_prev.x) || (sp.y != s_prev.y)) == 0u) {
                    rp = r_prev;
                } else {
                    rp = r4d_rotate128_bf16_x4(h2, sp, (int)lane);
                }
                s_prev = sp;
                r_prev = rp;
                *reinterpret_cast<uint2*>(aqr + (size_t)p * n + off) = rp;
            }
        }
    }
}

template <bool VEC8>
__device__ __forceinline__ void muse_sandwich_norm_rot_body(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ br,
    const void* __restrict__ w_post, const void* __restrict__ w_pre,
    uint16_t* __restrict__ h_out, MuseElemRotArgs rot,
    uint32_t M, uint32_t n, uint32_t x_ld, uint32_t br_ld, uint32_t h_ld,
    float post_eps, float pre_eps, float wadd, int wp_f32, int wg_f32) {
    extern __shared__ unsigned char s_dyn[];
    __shared__ float s_lds[kElemWaves];
    const uint32_t m = blockIdx.x;
    if (m >= M) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    uint16_t* const xr        = x + (size_t)m * x_ld;
    const uint16_t* const brr = br + (size_t)m * br_ld;
    uint16_t* const hr        = h_out ? (h_out + (size_t)m * h_ld) : nullptr;
    uint16_t* const s_xn      = (n <= 16384u) ? reinterpret_cast<uint16_t*>(s_dyn) : nullptr;

    if constexpr (VEC8) {
        const uint32_t wpr = n >> 3;
        const uint4* const br4 = reinterpret_cast<const uint4*>(brr);
        uint4* const x4        = reinterpret_cast<uint4*>(xr);
        uint4* const s_xn4     = reinterpret_cast<uint4*>(s_xn);

        uint4 v_reg[kMaxVec];
        float ss1 = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < kMaxVec; ++k) {
            const uint32_t q = tid + k * kElemThr;
            if (q < wpr) {
                const uint4 vb = br4[q];
                v_reg[k] = vb;
                ss1 += sumsq_u4(vb);
            }
        }
        ss1 = r4d_wave_sum(ss1);
        if (lane == 0u) s_lds[wave] = ss1;
        lds_barrier();
        float tot1 = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < kElemWaves; ++w) tot1 += s_lds[w];
        const float inv1 = rsqrtf(tot1 / (float)n + post_eps);

        float ss2 = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < kMaxVec; ++k) {
            const uint32_t q = tid + k * kElemThr;
            if (q < wpr) {
                float gp[8];
                load_gain8(w_post, q, wp_f32, gp);
                const uint4 vx = x4[q];
                const uint4 vb = v_reg[k];
                const uint32_t db[4] = { vb.x, vb.y, vb.z, vb.w };
                const uint32_t dx[4] = { vx.x, vx.y, vx.z, vx.w };
                uint32_t dn[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float p0 = bf16_to_f32(f32_to_bf16((bf16w_lo(db[j]) * inv1) * (gp[2 * j] + wadd)));
                    const float p1 = bf16_to_f32(f32_to_bf16((bf16w_hi(db[j]) * inv1) * (gp[2 * j + 1] + wadd)));
                    dn[j] = bf16x2_rne_nan(bf16w_lo(dx[j]) + p0, bf16w_hi(dx[j]) + p1);
                }
                const uint4 vxn = make_uint4(dn[0], dn[1], dn[2], dn[3]);
                x4[q] = vxn;
                s_xn4[q] = vxn;
                ss2 += sumsq_u4(vxn);
            }
        }
        ss2 = r4d_wave_sum(ss2);
        lds_barrier();
        if (lane == 0u) s_lds[wave] = ss2;
        lds_barrier();
        float tot2 = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < kElemWaves; ++w) tot2 += s_lds[w];
        const float inv2 = rsqrtf(tot2 / (float)n + pre_eps);

        muse_elem_rot_epilogue<true>(s_xn, w_pre, hr, rot, m, n, inv2, wadd, wg_f32, lane, wave);
    } else {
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

        float ss2 = 0.0f;
        for (uint32_t i = tid; i < n; i += kElemThr) {
            const float gp = muse_gain_at(w_post, i, wp_f32) + wadd;
            const uint16_t post_h = f32_to_bf16((bf16_to_f32(brr[i]) * inv1) * gp);
            const uint16_t xn_h   = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(post_h));
            xr[i] = xn_h;
            if (s_xn) s_xn[i] = xn_h;
            const float v = bf16_to_f32(xn_h);
            ss2 += v * v;
        }
        ss2 = r4d_wave_sum(ss2);
        if (!s_xn) __threadfence_block();
        lds_barrier();
        if (lane == 0u) s_lds[wave] = ss2;
        lds_barrier();
        float tot2 = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < kElemWaves; ++w) tot2 += s_lds[w];
        const float inv2 = rsqrtf(tot2 / (float)n + pre_eps);

        muse_elem_rot_epilogue<false>(s_xn ? s_xn : xr, w_pre, hr, rot, m, n, inv2, wadd, wg_f32, lane, wave);
    }
}

template <bool VEC8, class CH>
__global__ __launch_bounds__(kElemThr) void muse_sandwich_norm_rot_kernel(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ br,
    const void* __restrict__ w_post, const void* __restrict__ w_pre,
    uint16_t* __restrict__ h_out, MuseElemRotArgs rot,
    uint32_t M, uint32_t n, uint32_t x_ld, uint32_t br_ld, uint32_t h_ld,
    float post_eps, float pre_eps, float wadd, int wp_f32, int wg_f32) {
    if constexpr (CH::on) r4d_chain_wait_vec();
    muse_sandwich_norm_rot_body<VEC8>(x, br, w_post, w_pre, h_out, rot, M, n, x_ld, br_ld, h_ld,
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
    const bool vec8  = (n <= (long long)(kElemThr * kMaxVec * 8u)) &&
                       ((n & 7) == 0) && ((x_ld & 7) == 0) && ((br_ld & 7) == 0) &&
                       (!with_pre || (h_ld & 7) == 0) &&
                       (((uintptr_t)tx->data & 15u) == 0u) &&
                       (((uintptr_t)tbr->data & 15u) == 0u) &&
                       (((uintptr_t)twp->data & 15u) == 0u) &&
                       (!with_pre || ((((uintptr_t)twg->data & 15u) == 0u) &&
                                      (((uintptr_t)th->data & 15u) == 0u)));
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t g_rows = r4d_cliff_rows((uint32_t)Mx, 1u, kElemWaves);

#define EMIT_SW(P_, V_, CH_)                                                                   \
    R4D_EMIT(stream, (muse_sandwich_norm_kernel<P_, V_, CH_>), dim3(g_rows), dim3(kElemThr), 0,\
             (uint16_t*)tx->data, (const uint16_t*)tbr->data, twp->data,                       \
             with_pre ? twg->data : nullptr, with_pre ? (uint16_t*)th->data : nullptr,         \
             (uint32_t)Mx, (uint32_t)n, (uint32_t)x_ld, (uint32_t)br_ld, (uint32_t)h_ld,       \
             post_eps, pre_eps, wadd, wp_f32, wg_f32)
    if (with_pre) {
        if (vec8) return chain ? EMIT_SW(true, true, r4dchain)  : EMIT_SW(true, true, R4dUnchained);
        return           chain ? EMIT_SW(true, false, r4dchain) : EMIT_SW(true, false, R4dUnchained);
    }
    if (vec8) return chain ? EMIT_SW(false, true, r4dchain)  : EMIT_SW(false, true, R4dUnchained);
    return           chain ? EMIT_SW(false, false, r4dchain) : EMIT_SW(false, false, R4dUnchained);
#undef EMIT_SW
}

extern "C" int r4d_rad_muse_post_norm_add(const RadArgs* a, RadStream stream) {
    return launch_sandwich_elem(a, stream, false);
}

extern "C" int r4d_rad_muse_sandwich_norm(const RadArgs* a, RadStream stream) {
    return launch_sandwich_elem(a, stream, true);
}

extern "C" int r4d_rad_muse_sandwich_norm_rot(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tx  = r4d_opt(a, 0);
    const RadTensor* tbr = r4d_opt(a, 1);
    const RadTensor* twp = r4d_opt(a, 2);
    const RadTensor* twg = r4d_opt(a, 3);
    const RadTensor* taq = r4d_opt(a, 8);
    const RadTensor* th  = (a->n_t > 9) ? r4d_opt(a, 9) : nullptr;
    if (!tx || !tbr || !twp || !twg || !taq ||
        !tx->data || !tbr->data || !twp->data || !twg->data || !taq->data)
        return R4D_NO(RAD_E_INVAL);
    if (tx->dtype != RAD_BF16 || tbr->dtype != RAD_BF16 || taq->dtype != RAD_F16)
        return R4D_NO(RAD_E_DTYPE);
    if ((twp->dtype != RAD_F32 && twp->dtype != RAD_BF16) ||
        (twg->dtype != RAD_F32 && twg->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    const bool has_h = (th && th->data != nullptr);
    if (has_h && th->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);

    const long long n      = r4d_geti_or(a, "n", 0);
    const long long planes = r4d_geti_or(a, "planes", 1);
    if (n < 128 || (n & 127) != 0 || planes < 1 || planes > 4 ||
        r4d_numel(twp) != n || r4d_numel(twg) != n)
        return R4D_NO(RAD_E_SHAPE);

    long long Mx = 0, Mb = 0, Mh = 0;
    const long long x_ld  = r4d_rows_pitch(tx, n, &Mx);
    const long long br_ld = r4d_rows_pitch(tbr, n, &Mb);
    const long long h_ld  = has_h ? r4d_rows_pitch(th, n, &Mh) : 0;
    if (x_ld < 0 || br_ld < 0 || (has_h && h_ld < 0)) return R4D_NO(RAD_E_STRIDE);
    if (Mx < 1 || Mb != Mx || (has_h && Mh != Mx)) return R4D_NO(RAD_E_SHAPE);

    MuseElemRotArgs rot{};
    rot.planes = (int)planes;
    for (int p = 0; p < rot.planes; ++p) {
        const RadTensor* ts = r4d_opt(a, 4 + p);
        if (!ts || !ts->data) return R4D_NO(RAD_E_INVAL);
        if (ts->dtype != RAD_F16 || !r4d_contig(ts)) return R4D_NO(RAD_E_DTYPE);
        if (r4d_numel(ts) != n) return R4D_NO(RAD_E_SHAPE);
        if (!rad_ptr_aligned(ts->data, 8)) return R4D_NO(RAD_E_ALIGN);
        rot.suh[p] = (const uint16_t*)ts->data;
    }
    for (int p = rot.planes; p < 4; ++p) rot.suh[p] = rot.suh[0];
    if (taq->rank != 2 || taq->stride[1] != 1 || taq->shape[0] < Mx ||
        taq->shape[1] < planes * n || taq->stride[0] < planes * n)
        return R4D_NO(RAD_E_SHAPE);
    if (!rad_ptr_aligned(taq->data, 16) || (taq->stride[0] & 7) != 0)
        return R4D_NO(RAD_E_ALIGN);
    if (!rad_ptr_aligned(tx->data, 8) || (x_ld & 3) != 0 || !rad_ptr_aligned(twg->data, 8))
        return R4D_NO(RAD_E_ALIGN);
    if (has_h && (!rad_ptr_aligned(th->data, 8) || (h_ld & 3) != 0))
        return R4D_NO(RAD_E_ALIGN);
    rot.aq_out = (uint16_t*)taq->data;
    rot.aq_ld  = (uint32_t)taq->stride[0];

    const float post_eps = (float)r4d_getf(a, "post_eps", 1e-8);
    const float pre_eps  = (float)r4d_getf(a, "pre_eps", 1e-5);
    const float wadd     = (float)r4d_getf(a, "wadd", 1.0);
    if (!(post_eps > 0.0f) || !(pre_eps > 0.0f)) return R4D_NO(RAD_E_INVAL);

    const int  wp_f32 = twp->dtype == RAD_F32 ? 1 : 0;
    const int  wg_f32 = twg->dtype == RAD_F32 ? 1 : 0;
    const bool vec8   = (n <= (long long)(kElemThr * kMaxVec * 8u)) &&
                        ((x_ld & 7) == 0) && ((br_ld & 7) == 0) &&
                        (((uintptr_t)tx->data & 15u) == 0u) &&
                        (((uintptr_t)tbr->data & 15u) == 0u) &&
                        (((uintptr_t)twp->data & 15u) == 0u) &&
                        (((uintptr_t)twg->data & 15u) == 0u);
    const bool chain      = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t g_rows = r4d_cliff_rows((uint32_t)Mx, 1u, kElemWaves);
    const uint32_t lds    = (n <= 16384LL) ? (uint32_t)(n * 2LL) : 0u;
    uint16_t* const h_ptr = has_h ? (uint16_t*)th->data : nullptr;

#define EMIT_SWR(V_, CH_)                                                                      \
    R4D_EMIT(stream, (muse_sandwich_norm_rot_kernel<V_, CH_>), dim3(g_rows), dim3(kElemThr),   \
             lds, (uint16_t*)tx->data, (const uint16_t*)tbr->data, twp->data, twg->data,       \
             h_ptr, rot, (uint32_t)Mx, (uint32_t)n, (uint32_t)x_ld, (uint32_t)br_ld,           \
             (uint32_t)h_ld, post_eps, pre_eps, wadd, wp_f32, wg_f32)
    if (vec8) return chain ? EMIT_SWR(true, r4dchain)  : EMIT_SWR(true, R4dUnchained);
    return           chain ? EMIT_SWR(false, r4dchain) : EMIT_SWR(false, R4dUnchained);
#undef EMIT_SWR
}
