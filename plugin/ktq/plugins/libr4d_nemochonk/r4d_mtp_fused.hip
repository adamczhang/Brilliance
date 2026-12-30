// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_mtp_fused.hip: Chained single-pass RDNA 4 MTP junction and RMSNorm kernels (n = 3072, 5632).
 *
 *   1. mtp_enorm_hnorm_had_quant_i8g (n = 3072, 5632):
 *      Fuses RMSNorm(embedding; en), RMSNorm(hidden; hn), concat, FWHT128, and int8 quantization
 *      into one 2*M-block chained launch with zero concat HBM traffic.
 *
 *   2. mtp_join_dual_norm_had_quant_i8g (n = 3072):
 *      Fuses optional proposal-row gather, r1 = x0 + branch, and dual RMSNorm/FWHT128/i8g
 *      for both FFN and router ports into one M-block chained launch.
 *
 *   3. mtp_join_norm_had_quant_i8g (n = 3072, 5632):
 *      Single-port sequential MTP join (shortcut_moe=0): optional proposal-row gather,
 *      r1 = x0 + branch, and RMSNorm/FWHT128/i8g in one M-block chained launch.
 *
 *   4. rmsnorm_had_quant_i8g (n = 3072, 5632, M <= 64):
 *      Runs single-pass 12-wave (n=3072) or 11-wave 2-sub (n=5632) register-cached RMSNorm,
 *      FWHT128, and symmetric int8 quantization.
 */

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_q8.h"
#include "r4d_plugin.h"
#include "r4d_flash_nrank_decl.h"

namespace {

constexpr uint32_t kMtpN            = 3072u;
constexpr uint32_t kMtpThreads      = 384u; /* 12 wave32s x 8 elems/thread = 3072 */
constexpr int      kMtpWaves        = 12;
constexpr uint32_t kMtpFlashN       = 5632u;
constexpr int      kMtpFlashWaves   = 11; /* 11 wave32s x 2 sub-chunks x 8 elems/thread = 5632 */

bool mtp_chain_unbounded() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_CHAIN_UNBOUNDED");
        return !(e && e[0] == '0' && !e[1]);
    }();
    return on;
}

__device__ __forceinline__ uint16_t mtp_rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}

__device__ __forceinline__ float mtp_bf_f32(uint16_t h) {
    return bf16_to_f32(h);
}

__device__ __forceinline__ float mtp_wave_sum_f(float v) {
    v = r4d_dpp_xor_add<0x161>(v);
    v = r4d_dpp_xor_add<0x162>(v);
    v = r4d_dpp_xor_add<0x164>(v);
    v = r4d_dpp_xor_add<0x168>(v);
    v += swap16(v);
    return v;
}

__device__ __forceinline__ float mtp_halfwave_max_f(float v) {
    return r4d_xor_max<16>(v);
}

__device__ __forceinline__ float mtp_wave_max_f(float v) {
    return r4d_wave_max(v);
}

__device__ __forceinline__ void mtp_fwht128_8(float (&v)[8], int lane) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i]     = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
    r4d_fwht_xstage<8, 1>(v, lane);
    r4d_fwht_xstage<8, 2>(v, lane);
    r4d_fwht_xstage<8, 4>(v, lane);
    r4d_fwht_xstage<8, 8>(v, lane);
}

template <int SUB>
__device__ __forceinline__ void mtp_emit_port(
    const float (&x)[8], float rs, const float* __restrict__ gain,
    int8_t* __restrict__ q8, float* __restrict__ s8, uint16_t* __restrict__ xo,
    uint32_t row, uint32_t c0, int sub_wave, int lane,
    uint32_t col_off, uint32_t grp_off, int64_t q_ld, int64_t sc_ld, int64_t x_ld)
{
    const float4 g0 = *(const float4*)(gain + c0);
    const float4 g1 = *(const float4*)(gain + c0 + 4u);
    const float gw[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };

    float v[8];
    uint16_t ob[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint16_t hb = mtp_rne_bf16((x[j] * rs) * gw[j]);
        ob[j] = hb;
        v[j]  = mtp_bf_f32(hb);
    }
    if (xo) {
        *(uint4*)(xo + (int64_t)row * x_ld + c0) = make_uint4(
            (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
            (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
            (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
            (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
    }

    mtp_fwht128_8(v, lane);
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(v[j]));
    mx = (SUB == 2) ? mtp_wave_max_f(mx) : mtp_halfwave_max_f(mx);
    const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
    const float inv = 1.0f / sc;
    if constexpr (SUB == 2) {
        if (lane == 0) s8[(int64_t)row * sc_ld + grp_off + sub_wave] = sc;
    } else {
        if ((lane & 15) == 0) s8[(int64_t)row * sc_ld + grp_off + sub_wave * 2 + (lane >> 4)] = sc;
    }
    const uint32_t pk0 = q8_pack4<true>(v[0], v[1], v[2], v[3], inv);
    const uint32_t pk1 = q8_pack4<true>(v[4], v[5], v[6], v[7], inv);
    *(uint2*)(q8 + (int64_t)row * q_ld + col_off + c0) = make_uint2(pk0, pk1);
}

/* =================================================== 1. mtp_enorm_hnorm_had_quant_i8g */

template <uint32_t kN, int kWaves, int SUB, class CH>
__global__ __launch_bounds__(kWaves * 32)
void mtp_enorm_hnorm_had_quant_i8g_kernel(
    const uint16_t* __restrict__ emb,
    const uint16_t* __restrict__ hid,
    const float*    __restrict__ en,
    const float*    __restrict__ hn,
    int8_t*         __restrict__ q8,
    float*          __restrict__ s8,
    uint32_t M,
    int64_t emb_ld, int64_t hid_ld, int64_t q_ld, int64_t sc_ld, float eps)
{
    constexpr int      kSub      = (int)(kN / ((uint32_t)kWaves * 256u));
    constexpr uint32_t kSubWaves = (uint32_t)(kWaves * kSub);
    static_assert((uint32_t)(kWaves * kSub) * 256u == kN, "kWaves * kSub * 256 must equal kN");
    if constexpr (CH::on) r4d_chain_wait_vec();

    __shared__ float s_ss[kWaves];

    const uint32_t lin  = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t half = lin & 1u; /* 0 = emb/en, 1 = hid/hn */
    const uint32_t by   = lin >> 1u;
    const uint32_t ny   = gridDim.x >> 1u;
    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);
    const float*    const gain    = half ? hn : en;
    const uint32_t col_off = half ? kN : 0u;
    const uint32_t grp_off = half ? (SUB == 2 ? kSubWaves : (2u * kSubWaves)) : 0u;

    for (uint32_t row = by; row < M; row += ny) {
        const uint16_t* const src = half ? (hid + (int64_t)row * hid_ld) : (emb + (int64_t)row * emb_ld);
        float x[kSub][8];
        float ss = 0.0f;
#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) {
            const uint32_t c0 = ((uint32_t)(wave * kSub + sub) * 32u + (uint32_t)lane) * 8u;
            const uint4 in = *(const uint4*)(src + c0);
            const uint32_t w[4] = { in.x, in.y, in.z, in.w };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = mtp_bf_f32((uint16_t)w[i]);
                const float b = mtp_bf_f32((uint16_t)(w[i] >> 16));
                x[sub][2 * i]     = a;
                x[sub][2 * i + 1] = b;
                ss = fmaf(a, a, ss);
                ss = fmaf(b, b, ss);
            }
        }
        ss = mtp_wave_sum_f(ss);
        if (lane == 0) s_ss[wave] = ss;
        lds_barrier();
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < kWaves; ++i) tot += s_ss[i];
        const float rs = rsqrtf(tot * (1.0f / (float)kN) + eps);

#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) {
            const int sub_wave = wave * kSub + sub;
            const uint32_t c0 = ((uint32_t)sub_wave * 32u + (uint32_t)lane) * 8u;
            mtp_emit_port<SUB>(x[sub], rs, gain, q8, s8, nullptr, row, c0, sub_wave, lane,
                               col_off, grp_off, q_ld, sc_ld, 0);
        }
        if (row + ny < M) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================== 2. mtp_join_dual_norm_had_quant_i8g */

template <int SUB, class CH>
__global__ __launch_bounds__(kMtpThreads)
void mtp_join_dual_norm_had_quant_i8g_kernel(
    const uint16_t* __restrict__ x0,
    const uint16_t* __restrict__ br,
    const int32_t*  __restrict__ ids, /* optional proposal row gather indices */
    const float*    __restrict__ fn,
    const float*    __restrict__ sn,
    uint16_t*       __restrict__ r1,
    int8_t*         __restrict__ fq8,
    float*          __restrict__ fs8,
    uint16_t*       __restrict__ fx,  /* optional */
    int8_t*         __restrict__ rq8,
    float*          __restrict__ rs8,
    uint16_t*       __restrict__ rx,  /* optional (required for BF16 router) */
    uint32_t M,
    int64_t x0_ld, int64_t br_ld, int64_t r1_ld,
    int64_t fq_ld, int64_t fs_ld, int64_t fx_ld,
    int64_t rq_ld, int64_t rs_ld, int64_t rx_ld, float eps)
{
    if constexpr (CH::on) r4d_chain_wait_vec();

    __shared__ float s_ss_r[kMtpWaves];
    __shared__ float s_ss_x[kMtpWaves];

    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);

    for (uint32_t row = blockIdx.x; row < M; row += gridDim.x) {
        const uint32_t src = ids ? (uint32_t)__hip_atomic_load(&ids[row], __ATOMIC_RELAXED,
                                                               __HIP_MEMORY_SCOPE_AGENT)
                                 : row;

        const uint4 xv = *(const uint4*)(x0 + (int64_t)src * x0_ld + tid * 8u);
        const uint4 bv = *(const uint4*)(br + (int64_t)src * br_ld + tid * 8u);
        const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
        const uint32_t bw[4] = { bv.x, bv.y, bv.z, bv.w };

        float xf[8], rf[8];
        uint32_t ro[4];
        float ssr = 0.0f, ssx = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float x_lo = mtp_bf_f32((uint16_t)xw[i]);
            const float x_hi = mtp_bf_f32((uint16_t)(xw[i] >> 16));
            const float b_lo = mtp_bf_f32((uint16_t)bw[i]);
            const float b_hi = mtp_bf_f32((uint16_t)(bw[i] >> 16));
            const uint16_t r_lo = mtp_rne_bf16(x_lo + b_lo);
            const uint16_t r_hi = mtp_rne_bf16(x_hi + b_hi);
            ro[i] = (uint32_t)r_lo | ((uint32_t)r_hi << 16);
            const float rv0 = mtp_bf_f32(r_lo);
            const float rv1 = mtp_bf_f32(r_hi);
            xf[2 * i]     = x_lo;
            xf[2 * i + 1] = x_hi;
            rf[2 * i]     = rv0;
            rf[2 * i + 1] = rv1;
            ssx = fmaf(x_lo, x_lo, ssx);
            ssx = fmaf(x_hi, x_hi, ssx);
            ssr = fmaf(rv0, rv0, ssr);
            ssr = fmaf(rv1, rv1, ssr);
        }
        *(uint4*)(r1 + (int64_t)row * r1_ld + tid * 8u) = make_uint4(ro[0], ro[1], ro[2], ro[3]);

        ssr = mtp_wave_sum_f(ssr);
        ssx = mtp_wave_sum_f(ssx);
        if (lane == 0) {
            s_ss_r[wave] = ssr;
            s_ss_x[wave] = ssx;
        }
        lds_barrier();

        float tr = 0.0f, tx = 0.0f;
#pragma unroll
        for (int i = 0; i < kMtpWaves; ++i) {
            tr += s_ss_r[i];
            tx += s_ss_x[i];
        }
        const float inv_r = rsqrtf(tr * (1.0f / (float)kMtpN) + eps);
        const float inv_x = rsqrtf(tx * (1.0f / (float)kMtpN) + eps);

        mtp_emit_port<SUB>(rf, inv_r, fn, fq8, fs8, fx, row, tid * 8u, wave, lane, 0u, 0u, fq_ld, fs_ld, fx_ld);
        mtp_emit_port<SUB>(xf, inv_x, sn, rq8, rs8, rx, row, tid * 8u, wave, lane, 0u, 0u, rq_ld, rs_ld, rx_ld);
        if (row + gridDim.x < M) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* =================================================== 3. mtp_join_norm_had_quant_i8g */

/* Single-port sequential MTP join (shortcut_moe=0, n = 3072 | 5632, group = 128 | 256).
 * Computes r1[row] = rnd_bf16(x0[src] + br[src]), then RMSNorm(r1; fn, eps) -> optional fx,
 * FWHT128 -> (fq8, fs8). ids[row] uses an atomic global_load (vector path), so r4d_chain_wait_vec()
 * is safe. */
template <uint32_t kN, int kWaves, int SUB, class CH>
__global__ __launch_bounds__(kWaves * 32)
void mtp_join_norm_had_quant_i8g_kernel(
    const uint16_t* __restrict__ x0,
    const uint16_t* __restrict__ br,
    const int32_t*  __restrict__ ids, /* optional proposal row gather indices */
    const float*    __restrict__ fn,
    uint16_t*       __restrict__ r1,
    int8_t*         __restrict__ fq8,
    float*          __restrict__ fs8,
    uint16_t*       __restrict__ fx,  /* optional */
    uint32_t M,
    int64_t x0_ld, int64_t br_ld, int64_t r1_ld,
    int64_t fq_ld, int64_t fs_ld, int64_t fx_ld, float eps)
{
    constexpr int kSub = (int)(kN / ((uint32_t)kWaves * 256u));
    static_assert((uint32_t)(kWaves * kSub) * 256u == kN, "kWaves * kSub * 256 must equal kN");
    if constexpr (CH::on) r4d_chain_wait_vec();

    __shared__ float s_ss_r[kWaves];

    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);

    for (uint32_t row = blockIdx.x; row < M; row += gridDim.x) {
        const uint32_t src = ids ? (uint32_t)__hip_atomic_load(&ids[row], __ATOMIC_RELAXED,
                                                               __HIP_MEMORY_SCOPE_AGENT)
                                 : row;

        float rf[kSub][8];
        float ssr = 0.0f;
#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) {
            const uint32_t c0 = ((uint32_t)(wave * kSub + sub) * 32u + (uint32_t)lane) * 8u;
            const uint4 xv = *(const uint4*)(x0 + (int64_t)src * x0_ld + c0);
            const uint4 bv = *(const uint4*)(br + (int64_t)src * br_ld + c0);
            const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
            const uint32_t bw[4] = { bv.x, bv.y, bv.z, bv.w };
            uint32_t ro[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float x_lo = mtp_bf_f32((uint16_t)xw[i]);
                const float x_hi = mtp_bf_f32((uint16_t)(xw[i] >> 16));
                const float b_lo = mtp_bf_f32((uint16_t)bw[i]);
                const float b_hi = mtp_bf_f32((uint16_t)(bw[i] >> 16));
                const uint16_t r_lo = mtp_rne_bf16(x_lo + b_lo);
                const uint16_t r_hi = mtp_rne_bf16(x_hi + b_hi);
                ro[i] = (uint32_t)r_lo | ((uint32_t)r_hi << 16);
                const float rv0 = mtp_bf_f32(r_lo);
                const float rv1 = mtp_bf_f32(r_hi);
                rf[sub][2 * i]     = rv0;
                rf[sub][2 * i + 1] = rv1;
                ssr = fmaf(rv0, rv0, ssr);
                ssr = fmaf(rv1, rv1, ssr);
            }
            *(uint4*)(r1 + (int64_t)row * r1_ld + c0) = make_uint4(ro[0], ro[1], ro[2], ro[3]);
        }

        ssr = mtp_wave_sum_f(ssr);
        if (lane == 0) s_ss_r[wave] = ssr;
        lds_barrier();

        float tr = 0.0f;
#pragma unroll
        for (int i = 0; i < kWaves; ++i) tr += s_ss_r[i];
        const float inv_r = rsqrtf(tr * (1.0f / (float)kN) + eps);

#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) {
            const int sub_wave = wave * kSub + sub;
            const uint32_t c0 = ((uint32_t)sub_wave * 32u + (uint32_t)lane) * 8u;
            mtp_emit_port<SUB>(rf[sub], inv_r, fn, fq8, fs8, fx, row, c0, sub_wave, lane,
                               0u, 0u, fq_ld, fs_ld, fx_ld);
        }
        if (row + gridDim.x < M) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* =================================================== 4. rmsnorm_had_quant_i8g (n=3072|5632) */

/* Single-pass register-cached rmsnorm_had_quant_i8g (n=3072|5632, M <= 64, group=128|256).
 * Replaces multi-pass rmsnorm_had_quant_i8g on MTP attn_norm. */
template <uint32_t kN, int kWaves, bool WF32, int SUB, class CH>
__global__ __launch_bounds__(kWaves * 32)
void nemo_rmsnorm_had_quant_i8g_kernel(
    const uint16_t* __restrict__ x,
    uint16_t*       __restrict__ resid,
    const void*     __restrict__ gain,
    int8_t*         __restrict__ q8,
    float*          __restrict__ s8,
    uint16_t*       __restrict__ xo,
    uint32_t M,
    float eps, float wadd,
    int64_t x_ld, int64_t r_ld, int64_t q_ld, int64_t sc_ld, int64_t xo_ld)
{
    constexpr int kSub = (int)(kN / ((uint32_t)kWaves * 256u));
    static_assert((uint32_t)(kWaves * kSub) * 256u == kN, "kWaves * kSub * 256 must equal kN");
    if constexpr (CH::on) r4d_chain_wait_vec();

    __shared__ float s_ss[kWaves];

    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);

    for (uint32_t row = blockIdx.x; row < M; row += gridDim.x) {
        float xf[kSub][8];
        float ss = 0.0f;
#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) {
            const uint32_t c0 = ((uint32_t)(wave * kSub + sub) * 32u + (uint32_t)lane) * 8u;
            const uint4 xv = *(const uint4*)(x + (int64_t)row * x_ld + c0);
            const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
            if (resid) {
                const uint4 rv = *(const uint4*)(resid + (int64_t)row * r_ld + c0);
                const uint32_t rw[4] = { rv.x, rv.y, rv.z, rv.w };
                uint32_t ro[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint16_t h0 = mtp_rne_bf16(mtp_bf_f32((uint16_t)xw[i]) + mtp_bf_f32((uint16_t)rw[i]));
                    const uint16_t h1 = mtp_rne_bf16(mtp_bf_f32((uint16_t)(xw[i] >> 16)) + mtp_bf_f32((uint16_t)(rw[i] >> 16)));
                    ro[i] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                    const float a = mtp_bf_f32(h0), b = mtp_bf_f32(h1);
                    xf[sub][2 * i] = a; xf[sub][2 * i + 1] = b;
                    ss = fmaf(a, a, ss);
                    ss = fmaf(b, b, ss);
                }
                *(uint4*)(resid + (int64_t)row * r_ld + c0) = make_uint4(ro[0], ro[1], ro[2], ro[3]);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float a = mtp_bf_f32((uint16_t)xw[i]);
                    const float b = mtp_bf_f32((uint16_t)(xw[i] >> 16));
                    xf[sub][2 * i] = a; xf[sub][2 * i + 1] = b;
                    ss = fmaf(a, a, ss);
                    ss = fmaf(b, b, ss);
                }
            }
        }

        ss = mtp_wave_sum_f(ss);
        if (lane == 0) s_ss[wave] = ss;
        lds_barrier();
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < kWaves; ++i) tot += s_ss[i];
        const float rs = rsqrtf(tot * (1.0f / (float)kN) + eps);

#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) {
            const int sub_wave = wave * kSub + sub;
            const uint32_t c0 = ((uint32_t)sub_wave * 32u + (uint32_t)lane) * 8u;
            float gw[8];
            if constexpr (WF32) {
                const float4 g0 = *(const float4*)((const float*)gain + c0);
                const float4 g1 = *(const float4*)((const float*)gain + c0 + 4u);
                gw[0] = g0.x + wadd; gw[1] = g0.y + wadd; gw[2] = g0.z + wadd; gw[3] = g0.w + wadd;
                gw[4] = g1.x + wadd; gw[5] = g1.y + wadd; gw[6] = g1.z + wadd; gw[7] = g1.w + wadd;
            } else {
                const uint4 gu = *(const uint4*)((const uint16_t*)gain + c0);
                const uint32_t gww[4] = { gu.x, gu.y, gu.z, gu.w };
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    gw[2 * i]     = mtp_bf_f32((uint16_t)gww[i]) + wadd;
                    gw[2 * i + 1] = mtp_bf_f32((uint16_t)(gww[i] >> 16)) + wadd;
                }
            }

            float v[8];
            uint16_t ob[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint16_t hb = mtp_rne_bf16((xf[sub][j] * rs) * gw[j]);
                ob[j] = hb;
                v[j]  = mtp_bf_f32(hb);
            }
            if (xo) {
                *(uint4*)(xo + (int64_t)row * xo_ld + c0) = make_uint4(
                    (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
                    (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
                    (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
                    (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
            }

            mtp_fwht128_8(v, lane);
            float mx = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(v[j]));
            mx = (SUB == 2) ? mtp_wave_max_f(mx) : mtp_halfwave_max_f(mx);
            const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
            const float inv = 1.0f / sc;
            if constexpr (SUB == 2) {
                if (lane == 0) s8[(int64_t)row * sc_ld + sub_wave] = sc;
            } else {
                if ((lane & 15) == 0) s8[(int64_t)row * sc_ld + sub_wave * 2 + (lane >> 4)] = sc;
            }
            const uint32_t pk0 = q8_pack4<true>(v[0], v[1], v[2], v[3], inv);
            const uint32_t pk1 = q8_pack4<true>(v[4], v[5], v[6], v[7], inv);
            *(uint2*)(q8 + (int64_t)row * q_ld + c0) = make_uint2(pk0, pk1);
        }
        if (row + gridDim.x < M) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

}  /* namespace */

extern "C" int r4d_rad_nemo_mtp_enorm_hnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 6) return R4D_NO(RAD_E_INVAL);
    const RadTensor* temb = r4d_opt(a, 0);
    const RadTensor* thid = r4d_opt(a, 1);
    const RadTensor* ten  = r4d_opt(a, 2);
    const RadTensor* thn  = r4d_opt(a, 3);
    const RadTensor* tq   = r4d_opt(a, 4);
    const RadTensor* ts   = r4d_opt(a, 5);
    if (!temb || !thid || !ten || !thn || !tq || !ts ||
        !temb->data || !thid->data || !ten->data || !thn->data || !tq->data || !ts->data)
        return R4D_NO(RAD_E_INVAL);
    if (temb->dtype != RAD_BF16 || thid->dtype != RAD_BF16 ||
        ten->dtype != RAD_F32 || thn->dtype != RAD_F32 ||
        tq->dtype != RAD_I8 || ts->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);

    const int64_t n   = (int64_t)r4d_geti_or(a, "n", kMtpN);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    if ((n != (int64_t)kMtpN && n != (int64_t)kMtpFlashN) || (grp != 128 && grp != 256))
        return R4D_NO(RAD_E_SHAPE);
    const int64_t M = std::min<int64_t>((int64_t)temb->shape[0], (int64_t)r4d_geti_or(a, "M", (int64_t)temb->shape[0]));
    if (M < 1 || M > 65535) return R4D_NO(RAD_E_SHAPE);
    if (temb->rank != 2 || thid->rank != 2 || tq->rank != 2 || ts->rank != 2 ||
        temb->stride[1] != 1 || thid->stride[1] != 1 || tq->stride[1] != 1 || ts->stride[1] != 1 ||
        (int64_t)temb->shape[1] < n || (int64_t)thid->shape[1] < n ||
        (int64_t)tq->shape[1] < 2 * n || (int64_t)ts->shape[1] < (2 * n) / grp ||
        r4d_numel(ten) < n || r4d_numel(thn) < n ||
        ((uintptr_t)temb->data & 15u) || ((uintptr_t)thid->data & 15u) ||
        ((uintptr_t)ten->data & 15u) || ((uintptr_t)thn->data & 15u) ||
        ((uintptr_t)tq->data & 7u) || (temb->stride[0] & 7) || (thid->stride[0] & 7) ||
        (tq->stride[0] & 7))
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const bool ch_cap = ch && !mtp_chain_unbounded();
    const hipStream_t st = (hipStream_t)s;
#define MTP_EH_EMIT(N_, W_, SUB_, CH_) \
    R4D_EMIT(st, (mtp_enorm_hnorm_had_quant_i8g_kernel<N_, W_, SUB_, CH_>), \
             dim3(2u * (ch_cap ? std::min<uint32_t>((uint32_t)M, 192u / (uint32_t)(W_)) : (uint32_t)M)), \
             dim3((unsigned)((W_) * 32)), 0, \
             (const uint16_t*)temb->data, (const uint16_t*)thid->data, \
             (const float*)ten->data, (const float*)thn->data, \
             (int8_t*)tq->data, (float*)ts->data, (uint32_t)M, \
             (int64_t)temb->stride[0], (int64_t)thid->stride[0], (int64_t)tq->stride[0], (int64_t)ts->stride[0], eps)
    if (n == (int64_t)kMtpFlashN) {
        if (grp == 256)
            return ch ? MTP_EH_EMIT(kMtpFlashN, kMtpFlashWaves, 2, r4dchain)
                      : MTP_EH_EMIT(kMtpFlashN, kMtpFlashWaves, 2, R4dUnchained);
        return ch ? MTP_EH_EMIT(kMtpFlashN, kMtpFlashWaves, 1, r4dchain)
                  : MTP_EH_EMIT(kMtpFlashN, kMtpFlashWaves, 1, R4dUnchained);
    }
    if (grp == 256)
        return ch ? MTP_EH_EMIT(kMtpN, kMtpWaves, 2, r4dchain)
                  : MTP_EH_EMIT(kMtpN, kMtpWaves, 2, R4dUnchained);
    return ch ? MTP_EH_EMIT(kMtpN, kMtpWaves, 1, r4dchain)
              : MTP_EH_EMIT(kMtpN, kMtpWaves, 1, R4dUnchained);
#undef MTP_EH_EMIT
}

extern "C" int r4d_rad_nemo_mtp_join_dual_norm_had_quant_i8g(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 12) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tx0  = r4d_opt(a, 0);
    const RadTensor* tbr  = r4d_opt(a, 1);
    const RadTensor* tids = r4d_opt(a, 2); /* optional */
    const RadTensor* tfn  = r4d_opt(a, 3);
    const RadTensor* tsn  = r4d_opt(a, 4);
    const RadTensor* tr1  = r4d_opt(a, 5);
    const RadTensor* tfq  = r4d_opt(a, 6);
    const RadTensor* tfs  = r4d_opt(a, 7);
    const RadTensor* tfx  = r4d_opt(a, 8);  /* optional */
    const RadTensor* trq  = r4d_opt(a, 9);
    const RadTensor* trs  = r4d_opt(a, 10);
    const RadTensor* trx  = r4d_opt(a, 11); /* optional */
    if (!tx0 || !tbr || !tfn || !tsn || !tr1 || !tfq || !tfs || !trq || !trs ||
        !tx0->data || !tbr->data || !tfn->data || !tsn->data || !tr1->data ||
        !tfq->data || !tfs->data || !trq->data || !trs->data)
        return R4D_NO(RAD_E_INVAL);
    if (tx0->dtype != RAD_BF16 || tbr->dtype != RAD_BF16 || tr1->dtype != RAD_BF16 ||
        tfn->dtype != RAD_F32 || tsn->dtype != RAD_F32 ||
        tfq->dtype != RAD_I8 || tfs->dtype != RAD_F32 ||
        trq->dtype != RAD_I8 || trs->dtype != RAD_F32 ||
        (tids && tids->data && tids->dtype != RAD_I32) ||
        (tfx && tfx->data && tfx->dtype != RAD_BF16) ||
        (trx && trx->data && trx->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t n   = (int64_t)r4d_geti_or(a, "n", kMtpN);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    if (n != (int64_t)kMtpN || (grp != 128 && grp != 256)) return R4D_NO(RAD_E_SHAPE);
    const int64_t M_r1 = (int64_t)tr1->shape[0];
    const int64_t M    = std::min<int64_t>(M_r1, (int64_t)r4d_geti_or(a, "M", M_r1));
    if (M < 1 || M > 65535) return R4D_NO(RAD_E_SHAPE);
    if (tx0->rank != 2 || tbr->rank != 2 || tr1->rank != 2 ||
        tfq->rank != 2 || tfs->rank != 2 || trq->rank != 2 || trs->rank != 2 ||
        tx0->stride[1] != 1 || tbr->stride[1] != 1 || tr1->stride[1] != 1 ||
        tfq->stride[1] != 1 || tfs->stride[1] != 1 || trq->stride[1] != 1 || trs->stride[1] != 1 ||
        (int64_t)tx0->shape[1] < n || (int64_t)tbr->shape[1] < n || (int64_t)tr1->shape[1] < n ||
        (int64_t)tfq->shape[1] < n || (int64_t)tfs->shape[1] < n / grp ||
        (int64_t)trq->shape[1] < n || (int64_t)trs->shape[1] < n / grp ||
        r4d_numel(tfn) < n || r4d_numel(tsn) < n ||
        ((uintptr_t)tx0->data & 15u) || ((uintptr_t)tbr->data & 15u) || ((uintptr_t)tr1->data & 15u) ||
        ((uintptr_t)tfn->data & 15u) || ((uintptr_t)tsn->data & 15u) ||
        ((uintptr_t)tfq->data & 7u) || ((uintptr_t)trq->data & 7u) ||
        (tx0->stride[0] & 7) || (tbr->stride[0] & 7) || (tr1->stride[0] & 7) ||
        (tfq->stride[0] & 7) || (trq->stride[0] & 7))
        return R4D_NO(RAD_E_SHAPE);

    uint16_t* fx_p = (tfx && tfx->data) ? (uint16_t*)tfx->data : nullptr;
    int64_t fx_ld = 0;
    if (fx_p) {
        if (tfx->rank != 2 || tfx->stride[1] != 1 || (int64_t)tfx->shape[1] < n ||
            ((uintptr_t)fx_p & 15u) || (tfx->stride[0] & 7))
            return R4D_NO(RAD_E_SHAPE);
        fx_ld = (int64_t)tfx->stride[0];
    }
    uint16_t* rx_p = (trx && trx->data) ? (uint16_t*)trx->data : nullptr;
    int64_t rx_ld = 0;
    if (rx_p) {
        if (trx->rank != 2 || trx->stride[1] != 1 || (int64_t)trx->shape[1] < n ||
            ((uintptr_t)rx_p & 15u) || (trx->stride[0] & 7))
            return R4D_NO(RAD_E_SHAPE);
        rx_ld = (int64_t)trx->stride[0];
    }
    const int32_t* ids_p = (tids && tids->data) ? (const int32_t*)tids->data : nullptr;
    if (ids_p && (r4d_numel(tids) < M || !r4d_contig(tids))) return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const bool ch_cap = ch && !mtp_chain_unbounded();
    const hipStream_t st = (hipStream_t)s;
#define MTP_JN_EMIT(SUB_, CH_) \
    R4D_EMIT(st, (mtp_join_dual_norm_had_quant_i8g_kernel<SUB_, CH_>), \
             dim3(ch_cap ? std::min<uint32_t>((uint32_t)M, 384u / (uint32_t)kMtpWaves) : (uint32_t)M), \
             dim3(kMtpThreads), 0, \
             (const uint16_t*)tx0->data, (const uint16_t*)tbr->data, ids_p, \
             (const float*)tfn->data, (const float*)tsn->data, \
             (uint16_t*)tr1->data, \
             (int8_t*)tfq->data, (float*)tfs->data, fx_p, \
             (int8_t*)trq->data, (float*)trs->data, rx_p, (uint32_t)M, \
             (int64_t)tx0->stride[0], (int64_t)tbr->stride[0], (int64_t)tr1->stride[0], \
             (int64_t)tfq->stride[0], (int64_t)tfs->stride[0], fx_ld, \
             (int64_t)trq->stride[0], (int64_t)trs->stride[0], rx_ld, eps)
    if (grp == 256) return ch ? MTP_JN_EMIT(2, r4dchain) : MTP_JN_EMIT(2, R4dUnchained);
    return ch ? MTP_JN_EMIT(1, r4dchain) : MTP_JN_EMIT(1, R4dUnchained);
#undef MTP_JN_EMIT
}

extern "C" int r4d_rad_nemo_mtp_join_norm_had_quant_i8g(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 7) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tx0  = r4d_opt(a, 0);
    const RadTensor* tbr  = r4d_opt(a, 1);
    const RadTensor* tids = r4d_opt(a, 2); /* optional */
    const RadTensor* tfn  = r4d_opt(a, 3);
    const RadTensor* tr1  = r4d_opt(a, 4);
    const RadTensor* tfq  = r4d_opt(a, 5);
    const RadTensor* tfs  = r4d_opt(a, 6);
    const RadTensor* tfx  = (a->n_t > 7) ? r4d_opt(a, 7) : nullptr; /* optional */
    if (!tx0 || !tbr || !tfn || !tr1 || !tfq || !tfs ||
        !tx0->data || !tbr->data || !tfn->data || !tr1->data || !tfq->data || !tfs->data)
        return R4D_NO(RAD_E_INVAL);
    if (tx0->dtype != RAD_BF16 || tbr->dtype != RAD_BF16 || tr1->dtype != RAD_BF16 ||
        tfn->dtype != RAD_F32 || tfq->dtype != RAD_I8 || tfs->dtype != RAD_F32 ||
        (tids && tids->data && tids->dtype != RAD_I32) ||
        (tfx && tfx->data && tfx->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t n   = (int64_t)r4d_geti_or(a, "n", kMtpN);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    if ((n != (int64_t)kMtpN && n != (int64_t)kMtpFlashN) || (grp != 128 && grp != 256) || !(eps > 0.0f))
        return R4D_NO(RAD_E_SHAPE);
    const int64_t M_r1 = (int64_t)tr1->shape[0];
    const int64_t M    = std::min<int64_t>(M_r1, (int64_t)r4d_geti_or(a, "M", M_r1));
    if (M < 1 || M > 65535) return R4D_NO(RAD_E_SHAPE);
    if (tx0->rank != 2 || tbr->rank != 2 || tr1->rank != 2 ||
        tfq->rank != 2 || tfs->rank != 2 ||
        tx0->stride[1] != 1 || tbr->stride[1] != 1 || tr1->stride[1] != 1 ||
        tfq->stride[1] != 1 || tfs->stride[1] != 1 ||
        (int64_t)tx0->shape[1] < n || (int64_t)tbr->shape[1] < n || (int64_t)tr1->shape[1] < n ||
        (int64_t)tfq->shape[1] < n || (int64_t)tfs->shape[1] < n / grp ||
        (int64_t)tfq->shape[0] < M || (int64_t)tfs->shape[0] < M ||
        r4d_numel(tfn) < n ||
        ((uintptr_t)tx0->data & 15u) || ((uintptr_t)tbr->data & 15u) || ((uintptr_t)tr1->data & 15u) ||
        ((uintptr_t)tfn->data & 15u) || ((uintptr_t)tfq->data & 7u) ||
        (tx0->stride[0] & 7) || (tbr->stride[0] & 7) || (tr1->stride[0] & 7) ||
        (tfq->stride[0] & 7))
        return R4D_NO(RAD_E_SHAPE);

    const int32_t* ids_p = (tids && tids->data) ? (const int32_t*)tids->data : nullptr;
    if (ids_p) {
        if (r4d_numel(tids) < M || !r4d_contig(tids)) return R4D_NO(RAD_E_SHAPE);
    } else if ((int64_t)tx0->shape[0] < M || (int64_t)tbr->shape[0] < M) {
        return R4D_NO(RAD_E_SHAPE);
    }
    uint16_t* fx_p = (tfx && tfx->data) ? (uint16_t*)tfx->data : nullptr;
    int64_t fx_ld = 0;
    if (fx_p) {
        if (tfx->rank != 2 || tfx->stride[1] != 1 || (int64_t)tfx->shape[0] < M ||
            (int64_t)tfx->shape[1] < n || ((uintptr_t)fx_p & 15u) || (tfx->stride[0] & 7))
            return R4D_NO(RAD_E_SHAPE);
        fx_ld = (int64_t)tfx->stride[0];
    }

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const bool ch_cap = ch && !mtp_chain_unbounded();
    const hipStream_t st = (hipStream_t)s;
#define MTP_JN1_EMIT(N_, W_, SUB_, CH_) \
    R4D_EMIT(st, (mtp_join_norm_had_quant_i8g_kernel<N_, W_, SUB_, CH_>), \
             dim3(ch_cap ? std::min<uint32_t>((uint32_t)M, 384u / (uint32_t)(W_)) : (uint32_t)M), \
             dim3((unsigned)((W_) * 32)), 0, \
             (const uint16_t*)tx0->data, (const uint16_t*)tbr->data, ids_p, \
             (const float*)tfn->data, (uint16_t*)tr1->data, \
             (int8_t*)tfq->data, (float*)tfs->data, fx_p, (uint32_t)M, \
             (int64_t)tx0->stride[0], (int64_t)tbr->stride[0], (int64_t)tr1->stride[0], \
             (int64_t)tfq->stride[0], (int64_t)tfs->stride[0], fx_ld, eps)
    if (n == (int64_t)kMtpFlashN) {
        if (grp == 256)
            return ch ? MTP_JN1_EMIT(kMtpFlashN, kMtpFlashWaves, 2, r4dchain)
                      : MTP_JN1_EMIT(kMtpFlashN, kMtpFlashWaves, 2, R4dUnchained);
        return ch ? MTP_JN1_EMIT(kMtpFlashN, kMtpFlashWaves, 1, r4dchain)
                  : MTP_JN1_EMIT(kMtpFlashN, kMtpFlashWaves, 1, R4dUnchained);
    }
    if (grp == 256)
        return ch ? MTP_JN1_EMIT(kMtpN, kMtpWaves, 2, r4dchain)
                  : MTP_JN1_EMIT(kMtpN, kMtpWaves, 2, R4dUnchained);
    return ch ? MTP_JN1_EMIT(kMtpN, kMtpWaves, 1, r4dchain)
              : MTP_JN1_EMIT(kMtpN, kMtpWaves, 1, R4dUnchained);
#undef MTP_JN1_EMIT
}

extern "C" int r4d_rad_nemo_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tx  = r4d_opt(a, 0);
    const RadTensor* tr  = r4d_opt(a, 1); /* optional residual */
    const RadTensor* tw  = r4d_opt(a, 2);
    const RadTensor* tq  = r4d_opt(a, 3);
    const RadTensor* ts  = r4d_opt(a, 4);
    const RadTensor* txo = (a->n_t > 5) ? r4d_opt(a, 5) : nullptr; /* optional out_bf16 */
    if (!tx || !tw || !tq || !ts || !tx->data || !tw->data || !tq->data || !ts->data)
        return R4D_NO(RAD_E_INVAL);
    if (tx->dtype != RAD_BF16 || (tw->dtype != RAD_F32 && tw->dtype != RAD_BF16) ||
        tq->dtype != RAD_I8 || ts->dtype != RAD_F32 ||
        (tr && tr->data && tr->dtype != RAD_BF16) ||
        (txo && txo->data && txo->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t n    = (int64_t)r4d_geti_or(a, "n", kMtpN);
    const int64_t grp  = (int64_t)r4d_geti_or(a, "group", 256);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    if ((n != (int64_t)kMtpN && n != (int64_t)kMtpFlashN) || (grp != 128 && grp != 256) || !(eps > 0.0f))
        return R4D_NO(RAD_E_SHAPE);

    long long xr = 0, qr = 0, sr = 0;
    const long long x_ld  = r4d_rows_pitch(tx, n, &xr);
    const long long q_ld  = r4d_rows_pitch(tq, n, &qr);
    const long long sc_ld = r4d_rows_pitch(ts, n / grp, &sr);
    if (x_ld < n || q_ld < n || sc_ld < n / grp) return R4D_NO(RAD_E_STRIDE);
    const int64_t M = std::min<int64_t>((int64_t)xr, (int64_t)r4d_geti_or(a, "M", (long long)xr));
    if (M < 1 || M > 64 || qr < M || sr < M || r4d_numel(tw) < n) return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)tx->data & 15u) || (x_ld & 7) ||
        ((uintptr_t)tw->data & 15u) ||
        ((uintptr_t)tq->data & 7u)  || (q_ld & 7))
        return R4D_NO(RAD_E_ALIGN);

    uint16_t* r_p = (tr && tr->data) ? (uint16_t*)tr->data : nullptr;
    long long r_ld = 0;
    if (r_p) {
        long long rr = 0;
        r_ld = r4d_rows_pitch(tr, n, &rr);
        if (r_ld < n || rr < M || ((uintptr_t)r_p & 15u) || (r_ld & 7))
            return R4D_NO(RAD_E_ALIGN);
    }
    uint16_t* xo_p = (txo && txo->data) ? (uint16_t*)txo->data : nullptr;
    long long xo_ld = 0;
    if (xo_p) {
        long long xor_ = 0;
        xo_ld = r4d_rows_pitch(txo, n, &xor_);
        if (xo_ld < n || xor_ < M || ((uintptr_t)xo_p & 15u) || (xo_ld & 7))
            return R4D_NO(RAD_E_ALIGN);
    }

    const bool wf32 = (tw->dtype == RAD_F32);
    const bool ch   = r4d_geti_or(a, "chain", 0) != 0;
    const bool ch_cap = ch && !mtp_chain_unbounded();
    const hipStream_t st = (hipStream_t)s;

#define RMSHQ_EMIT(N_, W_, WF_, SUB_, CH_) \
    R4D_EMIT(st, (nemo_rmsnorm_had_quant_i8g_kernel<N_, W_, WF_, SUB_, CH_>), \
             dim3(ch_cap ? std::min<uint32_t>((uint32_t)M, 384u / (uint32_t)(W_)) : (uint32_t)M), \
             dim3((unsigned)((W_) * 32)), 0, \
             (const uint16_t*)tx->data, r_p, tw->data, \
             (int8_t*)tq->data, (float*)ts->data, xo_p, (uint32_t)M, \
             eps, wadd, (int64_t)x_ld, (int64_t)r_ld, (int64_t)q_ld, (int64_t)sc_ld, (int64_t)xo_ld)

    if (n == (int64_t)kMtpFlashN) {
        if (wf32) {
            if (grp == 256)
                return ch ? RMSHQ_EMIT(kMtpFlashN, kMtpFlashWaves, true, 2, r4dchain)
                          : RMSHQ_EMIT(kMtpFlashN, kMtpFlashWaves, true, 2, R4dUnchained);
            return ch ? RMSHQ_EMIT(kMtpFlashN, kMtpFlashWaves, true, 1, r4dchain)
                      : RMSHQ_EMIT(kMtpFlashN, kMtpFlashWaves, true, 1, R4dUnchained);
        }
        if (grp == 256)
            return ch ? RMSHQ_EMIT(kMtpFlashN, kMtpFlashWaves, false, 2, r4dchain)
                      : RMSHQ_EMIT(kMtpFlashN, kMtpFlashWaves, false, 2, R4dUnchained);
        return ch ? RMSHQ_EMIT(kMtpFlashN, kMtpFlashWaves, false, 1, r4dchain)
                  : RMSHQ_EMIT(kMtpFlashN, kMtpFlashWaves, false, 1, R4dUnchained);
    }
    if (wf32) {
        if (grp == 256)
            return ch ? RMSHQ_EMIT(kMtpN, kMtpWaves, true, 2, r4dchain)
                      : RMSHQ_EMIT(kMtpN, kMtpWaves, true, 2, R4dUnchained);
        return ch ? RMSHQ_EMIT(kMtpN, kMtpWaves, true, 1, r4dchain)
                  : RMSHQ_EMIT(kMtpN, kMtpWaves, true, 1, R4dUnchained);
    }
    if (grp == 256)
        return ch ? RMSHQ_EMIT(kMtpN, kMtpWaves, false, 2, r4dchain)
                  : RMSHQ_EMIT(kMtpN, kMtpWaves, false, 2, R4dUnchained);
    return ch ? RMSHQ_EMIT(kMtpN, kMtpWaves, false, 1, r4dchain)
              : RMSHQ_EMIT(kMtpN, kMtpWaves, false, 1, R4dUnchained);
#undef RMSHQ_EMIT
}
