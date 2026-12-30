// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_mqa_sparse_pair_h256.hip: Multi-row lockstep-merge sparse MQA prefill kernel
 * for NemoChonk (`nemo_mqa_attn_sparse`, head_dim=256, block_size=16, kv_dtype=fp8_ds, M >= 65).
 *
 * Design highlights:
 *   1. Per-wave LDS for Q (16 KiB/WG across 2 waves) and zero __syncthreads() calls.
 *      Each wave32 independently handles all 256 dims and 16 (query_row, head) pairs.
 *   2. Full 16x16x16 WMMA utilization across TP1, TP2, TP4, and 32-head shapes:
 *      - heads=8  (TP2): BQ=2 pairs 2 consecutive query rows x 8 heads = 16 Q rows/wave.
 *      - heads=4  (TP4): BQ=4 packs 4 consecutive query rows x 4 heads = 16 Q rows/wave.
 *      - heads=16 (TP1): BQ=1 packs 1 query row x 16 heads = 16 Q rows/wave.
 *      - heads=32 (hg=1): BQ=1 2-wave/WG barrier-free (16 heads/wave, 32 KiB LDS with staged accumulators)
 *        default via RADIANCE_NEMO_MQA_H32_BQ1=1, with BQ=2 split-D=128 fallback (=0).
 *   3. Inline wave32 lockstep slot merge deduplicates shared top-k slots across paired query rows
 *      in registers, with a fast path when 16 consecutive slots match.
 *   4. Hardware global_load_tr_b128 reads FP8 E4M3 V directly into transposed WMMA A-fragments
 *      in registers with zero LDS transpose and zero VGPR spills.
 */

#include <hip/hip_runtime.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cstdlib>
#include <cstring>

#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_dt16.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"
#include "r4d_q8.h"
#include "r4d_plugin.h"

namespace {

constexpr int kD          = 256;
constexpr int kBs         = 16;
constexpr int kFp8Row     = 2 * kD + 4 * (2 * kD / 128);  /* 528 bytes */
constexpr int kWavesPerWg = 2;                            /* 64 threads = 2 independent waves, 32 KiB LDS/WG with staged accumulators */
constexpr float kLog2E    = 1.4426950408889634f;

struct MqaArgs {
    const uint16_t* q;
    const uint8_t*  kv;
    const int32_t*  slots;
    const int32_t*  len;
    uint16_t*       out;
    int8_t*         oq;
    float*          os;
    int64_t q_r, q_h, o_r, o_h, oq_r, os_r, kv_p, kv_t, sl_r, sl_c, ln_s;
    int  rows, heads, max_sel, max_slots, oq_g;
    float sscale;
};
static_assert((sizeof(MqaArgs) % 8u) == 0u,
              "MqaArgs must have zero tail padding for replay memcmp");

__device__ __forceinline__ float bperm_f(int src_lane, float v) {
    return __int_as_float(__builtin_amdgcn_ds_bpermute(src_lane << 2, __float_as_int(v)));
}

/* Unpack 8 FP8 E4M3 bytes (uint2) to a BF16x8 WMMA fragment via hardware v_cvt_pk_f32_fp8. */
__device__ __forceinline__ v8bf fp8x8_to_v8bf(uint2 w) {
    const uint32_t a = DT16<0>::pkv(__builtin_amdgcn_cvt_pk_f32_fp8((int)w.x, false));
    const uint32_t b = DT16<0>::pkv(__builtin_amdgcn_cvt_pk_f32_fp8((int)w.x, true));
    const uint32_t c = DT16<0>::pkv(__builtin_amdgcn_cvt_pk_f32_fp8((int)w.y, false));
    const uint32_t d = DT16<0>::pkv(__builtin_amdgcn_cvt_pk_f32_fp8((int)w.y, true));
    return DT16<0>::mk(make_uint2(a, b), make_uint2(c, d));
}

/* Unpack even OR odd dims of a load_tr_b128 result into a single BF16x8 WMMA A-fragment. */
template <bool ODD>
__device__ __forceinline__ v8bf unpack_vtr_fp8_half(v8s tr) {
    union { v8s v; uint32_t w[4]; } u;
    u.v = tr;
    uint32_t out[4];
    constexpr uint32_t kPerm = ODD ? 0x0c0c0301u : 0x0c0c0200u;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t x = __builtin_amdgcn_perm(0u, u.w[q], kPerm);
        out[q] = DT16<0>::pkv(__builtin_amdgcn_cvt_pk_f32_fp8((int)x, false));
    }
    return DT16<0>::mk(make_uint2(out[0], out[1]), make_uint2(out[2], out[3]));
}

/* Load Q into per-wave bank-conflict-free LDS (zero __syncthreads(), frees 64 VGPRs -> 0 spills). */
__device__ __forceinline__ void mqa_stage_q_lds(
    uint32_t (&sq)[16][4][32], const uint16_t* qp, int lane, int h)
{
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        const uint4 u = *(const uint4*)(qp + 16 * t + 8 * h);
        sq[t][0][lane] = u.x;
        sq[t][1][lane] = u.y;
        sq[t][2][lane] = u.z;
        sq[t][3][lane] = u.w;
        sched_barrier();
    }
}

__device__ __forceinline__ v8bf mqa_load_q_lds(const uint32_t (&sq)[16][4][32], int g, int lane) {
    return DT16<0>::mk(make_uint2(sq[g][0][lane], sq[g][1][lane]),
                       make_uint2(sq[g][2][lane], sq[g][3][lane]));
}

/* Guard WMMA output/accumulator against ROCm 7.2 LLVM sinking v_wmma_f32_16x16x16_bf16
 * into divergent lane guards (e.g. if (valid_row) when H <= 8; upstream PR #1501). */
__device__ __forceinline__ v8f wmma_exec_guard(v8f v) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(v));
#endif
    return v;
}

__device__ __forceinline__ v8f mqa_ld_v8f(const float* p) {
    const float4 a = *(const float4*)(p + 0);
    const float4 b = *(const float4*)(p + 4);
    return (v8f){ a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
}

__device__ __forceinline__ void mqa_st_v8f(float* p, v8f v) {
    *(float4*)(p + 0) = make_float4(v[0], v[1], v[2], v[3]);
    *(float4*)(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}

/* Process one 16-key step with zero barriers, 2-ahead K/V prefetch, and 0 VGPR spills.
 * Holds acc[0..7] (dims 0..127) in registers and stages acc[8..15] (dims 128..255) in
 * per-wave dynamic LDS so all 16-row sparse MQA kernels stay <= 192 VGPRs with 0 spills. */
__device__ __forceinline__ void mqa_step_16keys_fp8(
    const MqaArgs& a, int my_sl, uint32_t my_mask,
    const uint32_t (&sq)[16][4][32], v8f (&acc)[8], float (*acc_hi)[32][8], float& m_ref, float& l_i,
    int lane, int c, int h)
{
    const uint8_t* kptr = a.kv + (size_t)(my_sl >> 4) * (size_t)a.kv_p
                        + (size_t)(my_sl & 15) * (size_t)a.kv_t;

    const float4 sc4 = *(const float4*)(kptr + 2 * kD);

    /* QK half 0 (dims 0..127), 2-ahead K prefetch. */
    v8f s = (v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    {
        uint2 k_pre[2];
        k_pre[0] = *(const uint2*)(kptr + 8 * h);
        k_pre[1] = *(const uint2*)(kptr + 16 + 8 * h);
#pragma unroll
        for (int g = 0; g < 8; g += 2) {
            uint2 k_nxt[2];
            if (g + 2 < 8) {
                k_nxt[0] = *(const uint2*)(kptr + 16 * (g + 2) + 8 * h);
                k_nxt[1] = *(const uint2*)(kptr + 16 * (g + 3) + 8 * h);
            }
            const v8bf kf0 = fp8x8_to_v8bf(k_pre[0]);
            const v8bf kf1 = fp8x8_to_v8bf(k_pre[1]);
            const v8bf q0  = mqa_load_q_lds(sq, g + 0, lane);
            const v8bf q1  = mqa_load_q_lds(sq, g + 1, lane);
            sched_barrier();
            s = DT16<0>::wmma(kf0, q0, s);
            s = DT16<0>::wmma(kf1, q1, s);
            if (g + 2 < 8) { k_pre[0] = k_nxt[0]; k_pre[1] = k_nxt[1]; }
        }
        s = wmma_exec_guard(s);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) s[e] *= bperm_f(8 * h + e, sc4.x);

    /* QK half 1 (dims 128..255), 2-ahead K prefetch, folded into `s`. */
    {
        v8f s1 = (v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        uint2 k_pre[2];
        k_pre[0] = *(const uint2*)(kptr + 128 + 8 * h);
        k_pre[1] = *(const uint2*)(kptr + 144 + 8 * h);
#pragma unroll
        for (int g = 8; g < 16; g += 2) {
            uint2 k_nxt[2];
            if (g + 2 < 16) {
                k_nxt[0] = *(const uint2*)(kptr + 16 * (g + 2) + 8 * h);
                k_nxt[1] = *(const uint2*)(kptr + 16 * (g + 3) + 8 * h);
            }
            const v8bf kf0 = fp8x8_to_v8bf(k_pre[0]);
            const v8bf kf1 = fp8x8_to_v8bf(k_pre[1]);
            const v8bf q0  = mqa_load_q_lds(sq, g + 0, lane);
            const v8bf q1  = mqa_load_q_lds(sq, g + 1, lane);
            sched_barrier();
            s1 = DT16<0>::wmma(kf0, q0, s1);
            s1 = DT16<0>::wmma(kf1, q1, s1);
            if (g + 2 < 16) { k_pre[0] = k_nxt[0]; k_pre[1] = k_nxt[1]; }
        }
        s1 = wmma_exec_guard(s1);
        const uint32_t half_mask = (h == 0) ? (my_mask & 0xFFu) : ((my_mask >> 8) & 0xFFu);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float k1 = bperm_f(8 * h + e, sc4.y);
            const float sc = (s[e] + s1[e] * k1) * a.sscale;
            s[e] = ((half_mask >> e) & 1u) ? sc : -INFINITY;
        }
    }

    /* Online log2 softmax: wave-uniform branch ONLY (no divergent inner if). */
    float smax = s[0];
#pragma unroll
    for (int e = 1; e < 8; ++e) smax = fmaxf(smax, s[e]);

    if (wave_any(smax > m_ref)) {
        const float rmax  = fmaxf(smax, swap16_fi(smax));
        const float mnew  = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
        const float alpha = ex2(m_ref - mnew);
#pragma unroll
        for (int dt = 0; dt < 8; ++dt)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            v8f v = mqa_ld_v8f(acc_hi[dt][lane]);
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] *= alpha;
            mqa_st_v8f(acc_hi[dt][lane], v);
        }
        l_i *= alpha;
        m_ref = mnew;
    }

    /* Compute raw softmax probabilities and pack pf0 (sV0) + pf1 (sV1) branchlessly. */
    const uint32_t half_mask = (h == 0) ? (my_mask & 0xFFu) : ((my_mask >> 8) & 0xFFu);
    uint32_t pw0[4], pw1[4];
    float lsum = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int e0 = 2 * q, e1 = 2 * q + 1;
        const bool ok0 = ((half_mask >> e0) & 1u) != 0u;
        const bool ok1 = ((half_mask >> e1) & 1u) != 0u;
        const float p0 = ok0 ? ex2(s[e0] - m_ref) : 0.0f;
        const float p1 = ok1 ? ex2(s[e1] - m_ref) : 0.0f;
        lsum += p0 + p1;
        const float v0_0 = bperm_f(8 * h + e0, sc4.z);
        const float v0_1 = bperm_f(8 * h + e1, sc4.z);
        const float v1_0 = bperm_f(8 * h + e0, sc4.w);
        const float v1_1 = bperm_f(8 * h + e1, sc4.w);
        pw0[q] = DT16<0>::pk(ok0 ? (p0 * v0_0) : 0.0f, ok1 ? (p1 * v0_1) : 0.0f);
        pw1[q] = DT16<0>::pk(ok0 ? (p0 * v1_0) : 0.0f, ok1 ? (p1 * v1_1) : 0.0f);
    }
    l_i += lsum;
    const v8bf pf0 = DT16<0>::mk(make_uint2(pw0[0], pw0[1]), make_uint2(pw0[2], pw0[3]));
    const v8bf pf1 = DT16<0>::mk(make_uint2(pw1[0], pw1[1]), make_uint2(pw1[2], pw1[3]));

    /* PV: 8x global_load_tr_b128 directly from FP8 V cache (2-ahead double buffering). */
    const int v_sl = __builtin_amdgcn_ds_bpermute((8 * h + (c & 7)) << 2, my_sl);
    const uint8_t* vptr = a.kv + (size_t)(v_sl >> 4) * (size_t)a.kv_p
                        + (size_t)(v_sl & 15) * (size_t)a.kv_t
                        + kD + ((c & 8) ? 16 : 0);

    v8s tr0 = load_tr_b128(vptr);
    v8s tr1 = load_tr_b128(vptr + 32);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const v8s tr_cur = (p & 1) ? tr1 : tr0;
        if (p + 2 < 8) {
            if (p & 1) tr1 = load_tr_b128(vptr + 32 * (p + 2));
            else       tr0 = load_tr_b128(vptr + 32 * (p + 2));
        }
        const v8bf pf = (p < 4) ? pf0 : pf1;
        const v8bf ve = unpack_vtr_fp8_half<false>(tr_cur);
        const v8bf vo = unpack_vtr_fp8_half<true>(tr_cur);
        sched_barrier();
        if (p < 4) {
            acc[2 * p + 0] = DT16<0>::wmma(ve, pf, acc[2 * p + 0]);
            acc[2 * p + 1] = DT16<0>::wmma(vo, pf, acc[2 * p + 1]);
        } else {
            const int hi_i = 2 * (p - 4);
            v8f a0 = mqa_ld_v8f(acc_hi[hi_i + 0][lane]);
            v8f a1 = mqa_ld_v8f(acc_hi[hi_i + 1][lane]);
            a0 = DT16<0>::wmma(ve, pf, a0);
            a1 = DT16<0>::wmma(vo, pf, a1);
            mqa_st_v8f(acc_hi[hi_i + 0][lane], a0);
            mqa_st_v8f(acc_hi[hi_i + 1][lane], a1);
        }
    }
}

/* Rotate both 128-wide bf16-rounded halves of one D=256 head and emit symmetric int8 codes
 * and f32 scale(s) at group 128 or 256, matching stock had_quant_act_i8g bit for bit. */
__device__ __forceinline__ void mqa_emit_had_i8g_head(
    float v0[4], float v1[4], int lane, int head,
    int8_t* q_row, float* s_row, int oq_g)
{
    r4d_fwht_wave<128>(v0, lane);
    r4d_fwht_wave<128>(v1, lane);
    int8_t* qp = q_row + (int64_t)head * kD;
    const float m0 = fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3])));
    const float m1 = fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3])));
    if (oq_g == 256) {
        const float m   = r4d_wave_max(fmaxf(m0, m1));
        const float sc  = m > 0.0f ? m * (1.0f / q8_top<true>()) : 1.0f;
        if (lane == 0) s_row[head] = sc;
        const float inv = 1.0f / sc;
        *(uint32_t*)(qp + lane * 4)       = q8_pack4<true>(v0[0], v0[1], v0[2], v0[3], inv);
        *(uint32_t*)(qp + 128 + lane * 4) = q8_pack4<true>(v1[0], v1[1], v1[2], v1[3], inv);
    } else {
        const float wm0 = r4d_wave_max(m0);
        const float wm1 = r4d_wave_max(m1);
        const float sc0 = wm0 > 0.0f ? wm0 * (1.0f / q8_top<true>()) : 1.0f;
        const float sc1 = wm1 > 0.0f ? wm1 * (1.0f / q8_top<true>()) : 1.0f;
        if (lane == 0) {
            s_row[head * 2 + 0] = sc0;
            s_row[head * 2 + 1] = sc1;
        }
        *(uint32_t*)(qp + lane * 4)       = q8_pack4<true>(v0[0], v0[1], v0[2], v0[3], 1.0f / sc0);
        *(uint32_t*)(qp + 128 + lane * 4) = q8_pack4<true>(v1[0], v1[1], v1[2], v1[3], 1.0f / sc1);
    }
}

/* Write normalized BF16 output directly from WMMA accumulators (coalesced 16-byte stores),
 * and when o_q/o_scale are bound, reuse the dead per-wave s_q LDS (zero __syncthreads()) to
 * emit Hadamard-128 rotated int8 codes and f32 scales bit-identical to had_quant_act_i8g. */
template <int HSHIFT, int NREG, class Q>
__device__ __forceinline__ void mqa_store_out_impl(
    const MqaArgs& a, v8f (&acc)[NREG], const float (*acc_hi)[32][8], float l_i,
    Q& sq, int r0, int tok, int hi, bool valid_row, int lane, int c, int h)
{
    sched_barrier();
    /* Keep all register-resident PV WMMA accumulators materialized under full EXEC. */
#pragma unroll
    for (int dt = 0; dt < NREG; ++dt) acc[dt] = wmma_exec_guard(acc[dt]);
    const float lt  = l_i + swap16_fi(l_i);
    const float inv = (lt > 0.0f) ? (1.0f / lt) : 0.0f;
    uint16_t* op = a.out + (int64_t)tok * a.o_r + (int64_t)hi * a.o_h;
    uint32_t* s_out = &sq[0][0][0];
    const bool emit_oq = (a.oq != nullptr);
    if (!valid_row && !emit_oq) return;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        v8f ae, ao;
        if constexpr (NREG == 16) {
            ae = acc[2 * p + 0];
            ao = acc[2 * p + 1];
        } else {
            ae = (p < 4) ? acc[2 * p + 0] : mqa_ld_v8f(acc_hi[2 * (p - 4) + 0][lane]);
            ao = (p < 4) ? acc[2 * p + 1] : mqa_ld_v8f(acc_hi[2 * (p - 4) + 1][lane]);
        }
        const uint4 w0 = make_uint4(
            DT16<0>::pk(ae[0] * inv, ao[0] * inv),
            DT16<0>::pk(ae[1] * inv, ao[1] * inv),
            DT16<0>::pk(ae[2] * inv, ao[2] * inv),
            DT16<0>::pk(ae[3] * inv, ao[3] * inv));
        const uint4 w1 = make_uint4(
            DT16<0>::pk(ae[4] * inv, ao[4] * inv),
            DT16<0>::pk(ae[5] * inv, ao[5] * inv),
            DT16<0>::pk(ae[6] * inv, ao[6] * inv),
            DT16<0>::pk(ae[7] * inv, ao[7] * inv));
        const int d_sub = 32 * p + 16 * h;
        if (valid_row) {
            *(uint4*)(op + d_sub + 0) = w0;
            *(uint4*)(op + d_sub + 8) = w1;
        }
        if (emit_oq) {
            uint32_t* sd = s_out + c * 128 + (d_sub >> 1);
            *(uint4*)(sd + 0) = w0;
            *(uint4*)(sd + 4) = w1;
        }
        sched_barrier();
    }
    if (!emit_oq) return;
    /* All 16 (tok, head) rows stay inside one wave32; drain this wave's LDS stores without a WG barrier. */
    asm volatile("s_wait_dscnt 0" ::: "memory");
    constexpr int kHeadMask = (1 << HSHIFT) - 1;
    for (int row = 0; row < 16; ++row) {
        const int r_tok = r0 + (row >> HSHIFT);
        if (r_tok >= a.rows) break;
        const int r_hi = row & kHeadMask;
        const uint32_t* rb = s_out + row * 128;
        const uint2 u0 = *(const uint2*)(rb + lane * 2);
        const uint2 u1 = *(const uint2*)(rb + 64 + lane * 2);
        float v0[4] = { bf16w_lo(u0.x), bf16w_hi(u0.x), bf16w_lo(u0.y), bf16w_hi(u0.y) };
        float v1[4] = { bf16w_lo(u1.x), bf16w_hi(u1.x), bf16w_lo(u1.y), bf16w_hi(u1.y) };
        mqa_emit_had_i8g_head(v0, v1, lane, r_hi, a.oq + (int64_t)r_tok * a.oq_r,
                              a.os + (int64_t)r_tok * a.os_r, a.oq_g);
    }
}

template <int HSHIFT, class Q>
__device__ __forceinline__ void mqa_store_out(
    const MqaArgs& a, v8f (&acc)[8], const float (*acc_hi)[32][8], float l_i,
    Q& sq, int r0, int tok, int hi, bool valid_row, int lane, int c, int h)
{
    mqa_store_out_impl<HSHIFT, 8>(a, acc, acc_hi, l_i, sq, r0, tok, hi, valid_row, lane, c, h);
}

template <int HSHIFT, class Q>
__device__ __forceinline__ void mqa_store_out(
    const MqaArgs& a, v8f (&acc)[16], float l_i,
    Q& sq, int r0, int tok, int hi, bool valid_row, int lane, int c, int h)
{
    mqa_store_out_impl<HSHIFT, 16>(a, acc, nullptr, l_i, sq, r0, tok, hi, valid_row, lane, c, h);
}

__device__ __forceinline__ int load_slot_clamped(
    const int32_t* sl_row, int64_t sl_c, int idx, int live)
{
    return (idx < live) ? sl_row[(int64_t)idx * sl_c] : -1;
}

/* ============================================================================
 * Kernel 1: BQ=2 Paired-Row Sparse MQA Prefill (heads=8, TP2)
 * ============================================================================ */
struct alignas(16) MqaPerWgSmem {
    alignas(16) uint32_t s_q[kWavesPerWg][16][4][32];
    alignas(16) float    s_acc_hi[kWavesPerWg][8][32][8];
};

__global__ __launch_bounds__(kWavesPerWg * 32) __attribute__((amdgpu_waves_per_eu(8)))
void nemo_mqa_sparse_bq2_h256_kernel(const MqaArgs a) {
    extern __shared__ __align__(16) unsigned char s_raw[];
    auto& sm       = *reinterpret_cast<MqaPerWgSmem*>(s_raw);
    auto& s_q      = sm.s_q;
    auto& s_acc_hi = sm.s_acc_hi;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int c    = lane & 15;
    const int h    = lane >> 4;

    const int pair = __builtin_amdgcn_readfirstlane((int)blockIdx.x * kWavesPerWg + warp);
    const int r0   = 2 * pair;
    const int r1   = r0 + 1;
    if (r0 >= a.rows) return;
    const bool has1 = (r1 < a.rows);

    const int raw0 = __builtin_amdgcn_readfirstlane(a.len[(int64_t)r0 * a.ln_s]);
    const int raw1 = has1 ? __builtin_amdgcn_readfirstlane(a.len[(int64_t)r1 * a.ln_s]) : 0;
    const int len0 = min(max(raw0, 0), a.max_sel);
    const int len1 = min(max(raw1, 0), a.max_sel);

    const int qi         = c >> 3;        /* 0 for r0, 1 for r1 */
    const int hi         = c & 7;         /* 0..7 */
    const int tok        = (qi == 0) ? r0 : (has1 ? r1 : r0);
    const bool valid_row = (qi == 0) ? true : has1;

    mqa_stage_q_lds(s_q[warp], a.q + (int64_t)tok * a.q_r + (int64_t)hi * a.q_h, lane, h);

    v8f acc[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        acc[dt] = (v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        mqa_st_v8f(s_acc_hi[warp][dt][lane], acc[dt]);
    }
    float m_ref = -3.0e38f;
    float l_i   = 0.0f;

    if (len0 > 0 || len1 > 0) {
        const int32_t* sl0 = a.slots + (int64_t)r0 * a.sl_r;
        const int32_t* sl1 = has1 ? (a.slots + (int64_t)r1 * a.sl_r) : sl0;

        int i0 = 0, i1 = 0;
        int base0 = 0, base1 = 0;
        int w0 = load_slot_clamped(sl0, a.sl_c, lane, len0);
        int w1 = has1 ? load_slot_clamped(sl1, a.sl_c, lane, len1) : -2;

        while (i0 < len0 || i1 < len1) {
            if (i0 - base0 >= 16 && i0 < len0) {
                base0 = i0;
                w0 = load_slot_clamped(sl0, a.sl_c, base0 + lane, len0);
            }
            if (i1 - base1 >= 16 && i1 < len1) {
                base1 = i1;
                w1 = load_slot_clamped(sl1, a.sl_c, base1 + lane, len1);
            }

            int my_sl = 0;
            uint32_t m0 = 0u, m1 = 0u;
            const int off0_s = i0 - base0;
            const int off1_s = i1 - base1;
            const bool aligned_fast =
                has1 && off0_s == 0 && off1_s == 0 && (i0 + 16 <= len0) && (i1 + 16 <= len1);
            if (aligned_fast && __all(lane >= 16 || w0 == w1)) {
                const int sl_c = __builtin_amdgcn_ds_bpermute(c << 2, w0);
                const bool ok_c = (sl_c >= 0 && sl_c < a.max_slots);
                const uint32_t vmask = (uint32_t)(__ballot(lane < 16 && ok_c) & 0xFFFFu);
                my_sl = ok_c ? sl_c : 0;
                m0 = vmask;
                m1 = vmask;
                i0 += 16;
                i1 += 16;
            } else {
#pragma nounroll
                for (int k = 0; k < 16; ++k) {
                    int picked = -1;
                    bool b0 = false, b1 = false;
                    if (i0 < len0 && i1 < len1) {
                        const int off0 = i0 - base0;
                        const int off1 = i1 - base1;
                        const int p0 = __builtin_amdgcn_readlane(w0, off0);
                        const int p1 = __builtin_amdgcn_readlane(w1, off1);
                        if (p0 == p1) {
                            picked = p0; b0 = true; b1 = true;
                            ++i0; ++i1;
                        } else {
                            const uint32_t hit1 = (uint32_t)__ballot(
                                lane > off1 && (base1 + lane) < len1 && w1 == p0);
                            const uint32_t hit0 = (uint32_t)__ballot(
                                lane > off0 && (base0 + lane) < len0 && w0 == p1);
                            const int d1 = hit1 ? (__ffs((int)hit1) - 1 - off1) : 64;
                            const int d0 = hit0 ? (__ffs((int)hit0) - 1 - off0) : 64;
                            if ((d1 < 64 && d1 <= d0) || (d1 == 64 && d0 == 64 && i0 > i1)) {
                                picked = p1; b1 = true; ++i1;
                            } else {
                                picked = p0; b0 = true; ++i0;
                            }
                        }
                    } else if (i0 < len0) {
                        picked = __builtin_amdgcn_readlane(w0, i0 - base0);
                        b0 = true; ++i0;
                    } else if (i1 < len1) {
                        picked = __builtin_amdgcn_readlane(w1, i1 - base1);
                        b1 = true; ++i1;
                    }
                    const bool ok = (picked >= 0 && picked < a.max_slots);
                    if (c == k) my_sl = ok ? picked : 0;
                    if (ok && b0) m0 |= (1u << k);
                    if (ok && b1) m1 |= (1u << k);
                    if (i0 - base0 >= 16 && i0 < len0) {
                        base0 = i0;
                        w0 = load_slot_clamped(sl0, a.sl_c, base0 + lane, len0);
                    }
                    if (i1 - base1 >= 16 && i1 < len1) {
                        base1 = i1;
                        w1 = load_slot_clamped(sl1, a.sl_c, base1 + lane, len1);
                    }
                }
            }

            const uint32_t my_mask = (qi == 0) ? m0 : m1;
            mqa_step_16keys_fp8(a, my_sl, my_mask, s_q[warp], acc, s_acc_hi[warp], m_ref, l_i, lane, c, h);
        }
    }

    mqa_store_out<3>(a, acc, s_acc_hi[warp], l_i, s_q[warp], r0, tok, hi, valid_row, lane, c, h);
}

/* ============================================================================
 * Kernel 2: BQ=4 Quad-Row Sparse MQA Prefill (heads=4, TP4)
 * ============================================================================ */
__global__ __launch_bounds__(kWavesPerWg * 32) __attribute__((amdgpu_waves_per_eu(8)))
void nemo_mqa_sparse_bq4_h256_kernel(const MqaArgs a) {
    extern __shared__ __align__(16) unsigned char s_raw[];
    auto& sm       = *reinterpret_cast<MqaPerWgSmem*>(s_raw);
    auto& s_q      = sm.s_q;
    auto& s_acc_hi = sm.s_acc_hi;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int c    = lane & 15;
    const int h    = lane >> 4;

    const int quad = __builtin_amdgcn_readfirstlane((int)blockIdx.x * kWavesPerWg + warp);
    const int r0   = 4 * quad;
    if (r0 >= a.rows) return;

    const int qi         = c >> 2;        /* 0..3 */
    const int hi         = c & 3;         /* 0..3 */
    const bool valid_row = (r0 + qi) < a.rows;
    const int tok        = valid_row ? (r0 + qi) : r0;

    int len[4];
    const int32_t* slp[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const bool ok = (r0 + q) < a.rows;
        const int raw = ok ? __builtin_amdgcn_readfirstlane(a.len[(int64_t)(r0 + q) * a.ln_s]) : 0;
        len[q] = min(max(raw, 0), a.max_sel);
        slp[q] = a.slots + (int64_t)(ok ? (r0 + q) : r0) * a.sl_r;
    }

    mqa_stage_q_lds(s_q[warp], a.q + (int64_t)tok * a.q_r + (int64_t)hi * a.q_h, lane, h);

    v8f acc[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        acc[dt] = (v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        mqa_st_v8f(s_acc_hi[warp][dt][lane], acc[dt]);
    }
    float m_ref = -3.0e38f;
    float l_i   = 0.0f;

    int idx[4]  = { 0, 0, 0, 0 };
    int base[4] = { 0, 0, 0, 0 };
    int win[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) win[q] = load_slot_clamped(slp[q], a.sl_c, lane, len[q]);

    while (idx[0] < len[0] || idx[1] < len[1] || idx[2] < len[2] || idx[3] < len[3]) {
        int my_sl = 0;
        uint32_t mq[4] = { 0u, 0u, 0u, 0u };
#pragma nounroll
        for (int k = 0; k < 16; ++k) {
            int p[4];
            int best = INT_MAX;
            bool any = false;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (idx[q] < len[q]) {
                    p[q] = __builtin_amdgcn_readlane(win[q], idx[q] - base[q]);
                    if (!any || p[q] < best) { best = p[q]; any = true; }
                } else {
                    p[q] = -1;
                }
            }
            if (!any) break;
            const bool ok = (best >= 0 && best < a.max_slots);
            if (c == k) my_sl = ok ? best : 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (idx[q] < len[q] && p[q] == best) {
                    if (ok) mq[q] |= (1u << k);
                    ++idx[q];
                    if (idx[q] - base[q] >= 16 && idx[q] < len[q]) {
                        base[q] = idx[q];
                        win[q] = load_slot_clamped(slp[q], a.sl_c, base[q] + lane, len[q]);
                    }
                }
            }
        }
        const uint32_t my_mask = (qi == 0) ? mq[0] : (qi == 1) ? mq[1] : (qi == 2) ? mq[2] : mq[3];
        mqa_step_16keys_fp8(a, my_sl, my_mask, s_q[warp], acc, s_acc_hi[warp], m_ref, l_i, lane, c, h);
    }

    mqa_store_out<2>(a, acc, s_acc_hi[warp], l_i, s_q[warp], r0, tok, hi, valid_row, lane, c, h);
}

/* ============================================================================
 * Kernel 3: BQ=1 Single-Row Per-Wave-LDS Sparse MQA Prefill (heads=16, TP1)
 * ============================================================================ */
__global__ __launch_bounds__(kWavesPerWg * 32) __attribute__((amdgpu_waves_per_eu(8)))
void nemo_mqa_sparse_bq1_h256_kernel(const MqaArgs a) {
    /* Windows keeps BF16 query fragments and the same accumulator layout as BQ2. */
    extern __shared__ __align__(16) unsigned char s_raw[];
    auto& sm       = *reinterpret_cast<MqaPerWgSmem*>(s_raw);
    auto& s_q      = sm.s_q;
    auto& s_acc_hi = sm.s_acc_hi;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int c    = lane & 15;
    const int h    = lane >> 4;

    const int r0 = __builtin_amdgcn_readfirstlane((int)blockIdx.x * kWavesPerWg + warp);
    if (r0 >= a.rows) return;
    const int len0 = min(max(__builtin_amdgcn_readfirstlane(a.len[(int64_t)r0 * a.ln_s]), 0), a.max_sel);

    mqa_stage_q_lds(s_q[warp], a.q + (int64_t)r0 * a.q_r + (int64_t)c * a.q_h, lane, h);

    v8f acc[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        acc[dt] = (v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        mqa_st_v8f(s_acc_hi[warp][dt][lane], acc[dt]);
    }
    float m_ref = -3.0e38f;
    float l_i   = 0.0f;

    const int32_t* sl0 = a.slots + (int64_t)r0 * a.sl_r;
    for (int k0 = 0; k0 < len0; k0 += 16) {
        const int raw_sl = load_slot_clamped(sl0, a.sl_c, k0 + c, len0);
        const bool ok_c  = (raw_sl >= 0 && raw_sl < a.max_slots);
        const uint32_t my_mask = (uint32_t)(__ballot(lane < 16 && ok_c) & 0xFFFFu);
        const int my_sl = ok_c ? raw_sl : 0;
        mqa_step_16keys_fp8(a, my_sl, my_mask, s_q[warp], acc, s_acc_hi[warp], m_ref, l_i, lane, c, h);
    }

    mqa_store_out<4>(a, acc, s_acc_hi[warp], l_i, s_q[warp], r0, r0, c, true, lane, c, h);
}

/* ============================================================================
 * Kernel 4: H=32 Single-WG (hg=1) BQ=2 Split-D=128 Sparse MQA Prefill
 * ============================================================================ */

/* Stage one 16-head x 128-dim Q tile into bank-conflict-free per-wave LDS. */
__device__ __forceinline__ void mqa_stage_q_lds_h128(
    uint32_t (&sq)[8][4][32], const uint16_t* qp, int lane, int h)
{
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const uint4 u = *(const uint4*)(qp + 16 * g + 8 * h);
        sq[g][0][lane] = u.x;
        sq[g][1][lane] = u.y;
        sq[g][2][lane] = u.z;
        sq[g][3][lane] = u.w;
        sched_barrier();
    }
}

__device__ __forceinline__ v8bf mqa_load_q_lds_h128(
    const uint32_t (&sq)[8][4][32], int g, int lane)
{
    return DT16<0>::mk(make_uint2(sq[g][0][lane], sq[g][1][lane]),
                       make_uint2(sq[g][2][lane], sq[g][3][lane]));
}

/* One 16-key split-D=128 step for H=32 (2 M-tiles per wave, 2 halves per query row).
 * Waves with my_mask == 0 skip all memory/WMMA work and still execute both WG barriers. */
__device__ __forceinline__ void mqa_step_16keys_fp8_h32(
    const MqaArgs& a, int my_sl, uint32_t my_mask,
    const uint32_t (&sq0)[8][4][32], const uint32_t (&sq1)[8][4][32],
    float (&s_qk)[2][2][2][8][32],
    v8f (&acc0)[8], v8f (&acc1_lo)[4], float (*acc1_hi)[32][8],
    float& m_ref0, float& l_i0, float& m_ref1, float& l_i1,
    int pair, int half, int lane, int c, int h)
{
    v8f s0_h = (v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    v8f s1_h = (v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    float v_sc = 0.0f;

    if (my_mask != 0u) {
        const uint8_t* kptr = a.kv + (size_t)(my_sl >> 4) * (size_t)a.kv_p
                            + (size_t)(my_sl & 15) * (size_t)a.kv_t;
        const float4 sc4  = *(const float4*)(kptr + 2 * kD);
        const float  k_sc = (half == 0) ? sc4.x : sc4.y;
        v_sc              = (half == 0) ? sc4.z : sc4.w;

        const uint8_t* kptr_h = kptr + 128 * half;
        uint2 k_pre[2];
        k_pre[0] = *(const uint2*)(kptr_h + 8 * h);
        k_pre[1] = *(const uint2*)(kptr_h + 16 + 8 * h);
#pragma unroll
        for (int g = 0; g < 8; g += 2) {
            uint2 k_nxt[2];
            if (g + 2 < 8) {
                k_nxt[0] = *(const uint2*)(kptr_h + 16 * (g + 2) + 8 * h);
                k_nxt[1] = *(const uint2*)(kptr_h + 16 * (g + 3) + 8 * h);
            }
            const v8bf kf0 = fp8x8_to_v8bf(k_pre[0]);
            const v8bf kf1 = fp8x8_to_v8bf(k_pre[1]);
            const v8bf q00 = mqa_load_q_lds_h128(sq0, g + 0, lane);
            const v8bf q10 = mqa_load_q_lds_h128(sq0, g + 1, lane);
            sched_barrier();
            s0_h = DT16<0>::wmma(kf0, q00, s0_h);
            s0_h = DT16<0>::wmma(kf1, q10, s0_h);
            const v8bf q01 = mqa_load_q_lds_h128(sq1, g + 0, lane);
            const v8bf q11 = mqa_load_q_lds_h128(sq1, g + 1, lane);
            sched_barrier();
            s1_h = DT16<0>::wmma(kf0, q01, s1_h);
            s1_h = DT16<0>::wmma(kf1, q11, s1_h);
            if (g + 2 < 8) { k_pre[0] = k_nxt[0]; k_pre[1] = k_nxt[1]; }
        }
        /* Materialize QK WMMAs before scaling and LDS publish (PR #1501 sink guard). */
        s0_h = wmma_exec_guard(s0_h);
        s1_h = wmma_exec_guard(s1_h);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float ks = bperm_f(8 * h + e, k_sc);
            s0_h[e] *= ks;
            s1_h[e] *= ks;
            s_qk[pair][half][0][e][lane] = s0_h[e];
            s_qk[pair][half][1][e][lane] = s1_h[e];
        }
    }

    lds_barrier();

    if (my_mask != 0u) {
        const uint32_t half_mask = (h == 0) ? (my_mask & 0xFFu) : ((my_mask >> 8) & 0xFFu);
        const int other = half ^ 1;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const bool ok = ((half_mask >> e) & 1u) != 0u;
            const float sc0 = (s0_h[e] + s_qk[pair][other][0][e][lane]) * a.sscale;
            const float sc1 = (s1_h[e] + s_qk[pair][other][1][e][lane]) * a.sscale;
            s0_h[e] = ok ? sc0 : -INFINITY;
            s1_h[e] = ok ? sc1 : -INFINITY;
        }

        /* Online log2 softmax for M-tile 0 (heads 0..15). */
        float smax0 = s0_h[0];
#pragma unroll
        for (int e = 1; e < 8; ++e) smax0 = fmaxf(smax0, s0_h[e]);
        if (wave_any(smax0 > m_ref0)) {
            const float rmax0  = fmaxf(smax0, swap16_fi(smax0));
            const float mnew0  = fmaxf(fmaxf(m_ref0, rmax0), -3.0e38f);
            const float alpha0 = ex2(m_ref0 - mnew0);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc0[dt][e] *= alpha0;
            l_i0 *= alpha0;
            m_ref0 = mnew0;
        }

        /* Online log2 softmax for M-tile 1 (heads 16..31). */
        float smax1 = s1_h[0];
#pragma unroll
        for (int e = 1; e < 8; ++e) smax1 = fmaxf(smax1, s1_h[e]);
        if (wave_any(smax1 > m_ref1)) {
            const float rmax1  = fmaxf(smax1, swap16_fi(smax1));
            const float mnew1  = fmaxf(fmaxf(m_ref1, rmax1), -3.0e38f);
            const float alpha1 = ex2(m_ref1 - mnew1);
#pragma unroll
            for (int dt = 0; dt < 4; ++dt)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc1_lo[dt][e] *= alpha1;
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                v8f v = mqa_ld_v8f(acc1_hi[dt][lane]);
#pragma unroll
                for (int e = 0; e < 8; ++e) v[e] *= alpha1;
                mqa_st_v8f(acc1_hi[dt][lane], v);
            }
            l_i1 *= alpha1;
            m_ref1 = mnew1;
        }

        /* Pack P * sV_half for both M-tiles using this half's V scale (sc4.z or sc4.w). */
        uint32_t pw0[4], pw1[4];
        float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int e0 = 2 * q, e1 = 2 * q + 1;
            const bool ok0 = ((half_mask >> e0) & 1u) != 0u;
            const bool ok1 = ((half_mask >> e1) & 1u) != 0u;
            const float vs0 = bperm_f(8 * h + e0, v_sc);
            const float vs1 = bperm_f(8 * h + e1, v_sc);
            const float p00 = ok0 ? ex2(s0_h[e0] - m_ref0) : 0.0f;
            const float p01 = ok1 ? ex2(s0_h[e1] - m_ref0) : 0.0f;
            const float p10 = ok0 ? ex2(s1_h[e0] - m_ref1) : 0.0f;
            const float p11 = ok1 ? ex2(s1_h[e1] - m_ref1) : 0.0f;
            lsum0 += p00 + p01;
            lsum1 += p10 + p11;
            pw0[q] = DT16<0>::pk(ok0 ? (p00 * vs0) : 0.0f, ok1 ? (p01 * vs1) : 0.0f);
            pw1[q] = DT16<0>::pk(ok0 ? (p10 * vs0) : 0.0f, ok1 ? (p11 * vs1) : 0.0f);
        }
        l_i0 += lsum0;
        l_i1 += lsum1;
        const v8bf pf0 = DT16<0>::mk(make_uint2(pw0[0], pw0[1]), make_uint2(pw0[2], pw0[3]));
        const v8bf pf1 = DT16<0>::mk(make_uint2(pw1[0], pw1[1]), make_uint2(pw1[2], pw1[3]));

        /* PV: 4x global_load_tr_b128 for this 128-dim half, 1-ahead to stay <= 192 VGPRs with 0 spills. */
        const int v_sl = __builtin_amdgcn_ds_bpermute((8 * h + (c & 7)) << 2, my_sl);
        const uint8_t* vptr = a.kv + (size_t)(v_sl >> 4) * (size_t)a.kv_p
                            + (size_t)(v_sl & 15) * (size_t)a.kv_t
                            + kD + 128 * half + ((c & 8) ? 16 : 0);

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const v8s tr_cur = load_tr_b128(vptr + 32 * g);
            const v8bf ve = unpack_vtr_fp8_half<false>(tr_cur);
            const v8bf vo = unpack_vtr_fp8_half<true>(tr_cur);
            sched_barrier();
            acc0[2 * g + 0] = DT16<0>::wmma(ve, pf0, acc0[2 * g + 0]);
            acc0[2 * g + 1] = DT16<0>::wmma(vo, pf0, acc0[2 * g + 1]);
            if (g < 2) {
                acc1_lo[2 * g + 0] = DT16<0>::wmma(ve, pf1, acc1_lo[2 * g + 0]);
                acc1_lo[2 * g + 1] = DT16<0>::wmma(vo, pf1, acc1_lo[2 * g + 1]);
            } else {
                const int hi_i = 2 * (g - 2);
                v8f a0 = mqa_ld_v8f(acc1_hi[hi_i + 0][lane]);
                v8f a1 = mqa_ld_v8f(acc1_hi[hi_i + 1][lane]);
                a0 = DT16<0>::wmma(ve, pf1, a0);
                a1 = DT16<0>::wmma(vo, pf1, a1);
                mqa_st_v8f(acc1_hi[hi_i + 0][lane], a0);
                mqa_st_v8f(acc1_hi[hi_i + 1][lane], a1);
            }
        }
    }

    lds_barrier();
}

/* Transpose one 16-head x 128-dim M-tile through dead per-wave s_q LDS for coalesced BF16
 * output stores and optional bit-exact FWHT128 + symmetric int8 quantization. */
__device__ __forceinline__ void mqa_store_tile_h32(
    const MqaArgs& a, const v8f (&acc)[8], float l_i,
    uint32_t* s_out, float (&s_amax)[2][2],
    int r_tok, bool valid_pair, int pair, int half, int h_base,
    int lane, int c, int h)
{
    constexpr int kOutStride = 68;  /* 64 dwords (128 bf16) + 4-dword pad -> 0 bank conflicts, 16B aligned */
    const bool emit_oq        = (a.oq != nullptr);
    const bool need_g256_sync = emit_oq && (a.oq_g == 256);

    if (valid_pair) {
        const float lt  = l_i + swap16_fi(l_i);
        const float inv = (lt > 0.0f) ? (1.0f / lt) : 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const v8f ae = acc[2 * p + 0];
            const v8f ao = acc[2 * p + 1];
            const uint4 w0 = make_uint4(
                DT16<0>::pk(ae[0] * inv, ao[0] * inv),
                DT16<0>::pk(ae[1] * inv, ao[1] * inv),
                DT16<0>::pk(ae[2] * inv, ao[2] * inv),
                DT16<0>::pk(ae[3] * inv, ao[3] * inv));
            const uint4 w1 = make_uint4(
                DT16<0>::pk(ae[4] * inv, ao[4] * inv),
                DT16<0>::pk(ae[5] * inv, ao[5] * inv),
                DT16<0>::pk(ae[6] * inv, ao[6] * inv),
                DT16<0>::pk(ae[7] * inv, ao[7] * inv));
            uint32_t* sd = s_out + c * kOutStride + 16 * p + 8 * h;
            *(uint4*)(sd + 0) = w0;
            *(uint4*)(sd + 4) = w1;
            sched_barrier();
        }
        asm volatile("s_wait_dscnt 0" ::: "memory");
    }

    if (!valid_pair && !need_g256_sync) return;

    uint16_t* const out_row = valid_pair ? (a.out + (int64_t)r_tok * a.o_r) : nullptr;
    int8_t*   const oq_row  = (valid_pair && emit_oq) ? (a.oq + (int64_t)r_tok * a.oq_r) : nullptr;
    float*    const os_row  = (valid_pair && emit_oq) ? (a.os + (int64_t)r_tok * a.os_r) : nullptr;

#pragma nounroll
    for (int row = 0; row < 16; ++row) {
        const int head = h_base + row;
        float v[4] = { 0.f, 0.f, 0.f, 0.f };
        float wm = 0.0f;
        if (valid_pair) {
            const uint2 u = *(const uint2*)(s_out + row * kOutStride + lane * 2);
            *(uint2*)(out_row + (int64_t)head * a.o_h + 128 * half + lane * 4) = u;
            if (emit_oq) {
                v[0] = bf16w_lo(u.x);
                v[1] = bf16w_hi(u.x);
                v[2] = bf16w_lo(u.y);
                v[3] = bf16w_hi(u.y);
                r4d_fwht_wave<128>(v, lane);
                const float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                      fmaxf(fabsf(v[2]), fabsf(v[3])));
                wm = r4d_wave_max(m);
            }
        }
        if (need_g256_sync) {
            if (lane == 0) s_amax[pair][half] = wm;
            lds_barrier();
            const float m_both = fmaxf(wm, s_amax[pair][half ^ 1]);
            lds_barrier();
            if (valid_pair) {
                const float sc  = (m_both > 0.0f) ? (m_both * (1.0f / q8_top<true>())) : 1.0f;
                const float inv = 1.0f / sc;
                if (half == 0 && lane == 0) os_row[head] = sc;
                *(uint32_t*)(oq_row + (int64_t)head * kD + 128 * half + lane * 4) =
                    q8_pack4<true>(v[0], v[1], v[2], v[3], inv);
            }
        } else if (emit_oq && valid_pair) {
            const float sc  = (wm > 0.0f) ? (wm * (1.0f / q8_top<true>())) : 1.0f;
            const float inv = 1.0f / sc;
            if (lane == 0) os_row[head * 2 + half] = sc;
            *(uint32_t*)(oq_row + (int64_t)head * kD + 128 * half + lane * 4) =
                q8_pack4<true>(v[0], v[1], v[2], v[3], inv);
        }
    }
    if (valid_pair) {
        asm volatile("s_wait_dscnt 0" ::: "memory");
    }
}

__device__ __forceinline__ void mqa_store_out_h32(
    const MqaArgs& a, v8f (&acc0)[8], float l_i0,
    v8f (&acc1_lo)[4], const float (*acc1_hi)[32][8], float l_i1,
    uint32_t* s_out, float (&s_amax)[2][2],
    int r_tok, bool valid_pair, int pair, int half, int lane, int c, int h)
{
    sched_barrier();
    /* Keep all register-resident PV WMMA accumulators materialized under full EXEC. */
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) acc0[dt] = wmma_exec_guard(acc0[dt]);
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) acc1_lo[dt] = wmma_exec_guard(acc1_lo[dt]);
    mqa_store_tile_h32(a, acc0, l_i0, s_out, s_amax,
                       r_tok, valid_pair, pair, half, 0, lane, c, h);
    v8f acc1[8];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) acc1[dt] = acc1_lo[dt];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) acc1[4 + dt] = mqa_ld_v8f(acc1_hi[dt][lane]);
    mqa_store_tile_h32(a, acc1, l_i1, s_out, s_amax,
                       r_tok, valid_pair, pair, half, 16, lane, c, h);
}

struct alignas(16) MqaH32Bq2Smem {
    alignas(16) uint32_t s_q[4][2][8][4][32];
    alignas(16) union {
        float s_qk[2][2][2][8][32];
        float s_amax[2][2];
    } s_comm;
    alignas(16) float s_acc1_hi[4][4][32][8];
};
static_assert(sizeof(MqaH32Bq2Smem) <= 65536u, "MqaH32Bq2Smem exceeds 64 KiB LDS");

__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(8)))
void nemo_mqa_sparse_h32_bq2_h256_kernel(const MqaArgs a) {
    extern __shared__ __align__(16) unsigned char s_raw[];
    auto& sm        = *reinterpret_cast<MqaH32Bq2Smem*>(s_raw);
    auto& s_q       = sm.s_q;
    auto& s_comm    = sm.s_comm;
    auto& s_acc1_hi = sm.s_acc1_hi;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int c    = lane & 15;
    const int h    = lane >> 4;
    const int pair = warp >> 1;  /* 0: r0, 1: r1 */
    const int half = warp & 1;   /* 0: dims 0..127, 1: dims 128..255 */

    const int r0 = 2 * (int)blockIdx.x;
    const int r1 = r0 + 1;
    if (r0 >= a.rows) return;
    const bool has1       = (r1 < a.rows);
    const int  r_tok      = (pair == 0) ? r0 : r1;
    const bool valid_pair = (pair == 0) ? true : has1;

    const int raw0 = __builtin_amdgcn_readfirstlane(a.len[(int64_t)r0 * a.ln_s]);
    const int raw1 = has1 ? __builtin_amdgcn_readfirstlane(a.len[(int64_t)r1 * a.ln_s]) : 0;
    const int len0 = min(max(raw0, 0), a.max_sel);
    const int len1 = min(max(raw1, 0), a.max_sel);

    if (valid_pair) {
        const uint16_t* const q_base = a.q + (int64_t)r_tok * a.q_r + 128 * half;
        mqa_stage_q_lds_h128(s_q[warp][0], q_base + (int64_t)c * a.q_h, lane, h);
        mqa_stage_q_lds_h128(s_q[warp][1], q_base + (int64_t)(16 + c) * a.q_h, lane, h);
    }

    v8f acc0[8], acc1_lo[4];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt)
        acc0[dt] = (v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        acc1_lo[dt] = (v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        mqa_st_v8f(s_acc1_hi[warp][dt][lane], acc1_lo[dt]);
    }
    float m_ref0 = -3.0e38f, l_i0 = 0.0f;
    float m_ref1 = -3.0e38f, l_i1 = 0.0f;

    if (len0 > 0 || len1 > 0) {
        const int32_t* sl0 = a.slots + (int64_t)r0 * a.sl_r;
        const int32_t* sl1 = has1 ? (a.slots + (int64_t)r1 * a.sl_r) : sl0;

        int i0 = 0, i1 = 0;
        int base0 = 0, base1 = 0;
        int w0 = load_slot_clamped(sl0, a.sl_c, lane, len0);
        int w1 = has1 ? load_slot_clamped(sl1, a.sl_c, lane, len1) : -2;

        while (i0 < len0 || i1 < len1) {
            if (i0 - base0 >= 16 && i0 < len0) {
                base0 = i0;
                w0 = load_slot_clamped(sl0, a.sl_c, base0 + lane, len0);
            }
            if (i1 - base1 >= 16 && i1 < len1) {
                base1 = i1;
                w1 = load_slot_clamped(sl1, a.sl_c, base1 + lane, len1);
            }

            int my_sl = 0;
            uint32_t mask0 = 0u, mask1 = 0u;
            const int off0_s = i0 - base0;
            const int off1_s = i1 - base1;
            const bool aligned_fast =
                has1 && off0_s == 0 && off1_s == 0 && (i0 + 16 <= len0) && (i1 + 16 <= len1);
            if (aligned_fast && __all(lane >= 16 || w0 == w1)) {
                const int sl_c = __builtin_amdgcn_ds_bpermute(c << 2, w0);
                const bool ok_c = (sl_c >= 0 && sl_c < a.max_slots);
                const uint32_t vmask = (uint32_t)(__ballot(lane < 16 && ok_c) & 0xFFFFu);
                my_sl = ok_c ? sl_c : 0;
                mask0 = vmask;
                mask1 = vmask;
                i0 += 16;
                i1 += 16;
            } else {
#pragma nounroll
                for (int k = 0; k < 16; ++k) {
                    int picked = -1;
                    bool b0 = false, b1 = false;
                    if (i0 < len0 && i1 < len1) {
                        const int off0 = i0 - base0;
                        const int off1 = i1 - base1;
                        const int p0 = __builtin_amdgcn_readlane(w0, off0);
                        const int p1 = __builtin_amdgcn_readlane(w1, off1);
                        if (p0 == p1) {
                            picked = p0; b0 = true; b1 = true;
                            ++i0; ++i1;
                        } else {
                            const uint32_t hit1 = (uint32_t)__ballot(
                                lane > off1 && (base1 + lane) < len1 && w1 == p0);
                            const uint32_t hit0 = (uint32_t)__ballot(
                                lane > off0 && (base0 + lane) < len0 && w0 == p1);
                            const int d1 = hit1 ? (__ffs((int)hit1) - 1 - off1) : 64;
                            const int d0 = hit0 ? (__ffs((int)hit0) - 1 - off0) : 64;
                            if ((d1 < 64 && d1 <= d0) || (d1 == 64 && d0 == 64 && i0 > i1)) {
                                picked = p1; b1 = true; ++i1;
                            } else {
                                picked = p0; b0 = true; ++i0;
                            }
                        }
                    } else if (i0 < len0) {
                        picked = __builtin_amdgcn_readlane(w0, i0 - base0);
                        b0 = true; ++i0;
                    } else if (i1 < len1) {
                        picked = __builtin_amdgcn_readlane(w1, i1 - base1);
                        b1 = true; ++i1;
                    }
                    const bool ok = (picked >= 0 && picked < a.max_slots);
                    if (c == k) my_sl = ok ? picked : 0;
                    if (ok && b0) mask0 |= (1u << k);
                    if (ok && b1) mask1 |= (1u << k);
                    if (i0 - base0 >= 16 && i0 < len0) {
                        base0 = i0;
                        w0 = load_slot_clamped(sl0, a.sl_c, base0 + lane, len0);
                    }
                    if (i1 - base1 >= 16 && i1 < len1) {
                        base1 = i1;
                        w1 = load_slot_clamped(sl1, a.sl_c, base1 + lane, len1);
                    }
                }
            }

            const uint32_t my_mask =
                (uint32_t)__builtin_amdgcn_readfirstlane((int)((pair == 0) ? mask0 : mask1));
            mqa_step_16keys_fp8_h32(a, my_sl, my_mask,
                                    s_q[warp][0], s_q[warp][1], s_comm.s_qk,
                                    acc0, acc1_lo, s_acc1_hi[warp], m_ref0, l_i0, m_ref1, l_i1,
                                    pair, half, lane, c, h);
        }
    }

    mqa_store_out_h32(a, acc0, l_i0, acc1_lo, s_acc1_hi[warp], l_i1,
                      &s_q[warp][0][0][0][0], s_comm.s_amax,
                      r_tok, valid_pair, pair, half, lane, c, h);
}

/* ============================================================================
 * Kernel 5: H=16 BQ=2 Split-D=128 Sparse MQA Prefill (Nano TP1, M >= 2)
 * ============================================================================ */

/* One 16-key split-D=128 step for H=16 (1 M-tile of 16 heads per wave, 2 halves per query row).
 * Waves with my_mask == 0 skip all memory/WMMA work and still execute both WG barriers. */
__device__ __forceinline__ void mqa_step_16keys_fp8_h16(
    const MqaArgs& a, int my_sl, uint32_t my_mask,
    const uint32_t (&sq)[8][4][32],
    float (&s_qk)[2][2][8][32],
    v8f (&acc)[8], float& m_ref, float& l_i,
    int pair, int half, int lane, int c, int h)
{
    v8f s_h = (v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    float v_sc = 0.0f;

    if (my_mask != 0u) {
        const uint8_t* kptr = a.kv + (size_t)(my_sl >> 4) * (size_t)a.kv_p
                            + (size_t)(my_sl & 15) * (size_t)a.kv_t;
        const float4 sc4  = *(const float4*)(kptr + 2 * kD);
        const float  k_sc = (half == 0) ? sc4.x : sc4.y;
        v_sc              = (half == 0) ? sc4.z : sc4.w;

        const uint8_t* kptr_h = kptr + 128 * half;
        uint2 k_pre[2];
        k_pre[0] = *(const uint2*)(kptr_h + 8 * h);
        k_pre[1] = *(const uint2*)(kptr_h + 16 + 8 * h);
#pragma unroll
        for (int g = 0; g < 8; g += 2) {
            uint2 k_nxt[2];
            if (g + 2 < 8) {
                k_nxt[0] = *(const uint2*)(kptr_h + 16 * (g + 2) + 8 * h);
                k_nxt[1] = *(const uint2*)(kptr_h + 16 * (g + 3) + 8 * h);
            }
            const v8bf kf0 = fp8x8_to_v8bf(k_pre[0]);
            const v8bf kf1 = fp8x8_to_v8bf(k_pre[1]);
            const v8bf q0  = mqa_load_q_lds_h128(sq, g + 0, lane);
            const v8bf q1  = mqa_load_q_lds_h128(sq, g + 1, lane);
            sched_barrier();
            s_h = DT16<0>::wmma(kf0, q0, s_h);
            s_h = DT16<0>::wmma(kf1, q1, s_h);
            if (g + 2 < 8) { k_pre[0] = k_nxt[0]; k_pre[1] = k_nxt[1]; }
        }
        /* Materialize QK WMMAs before scaling and LDS publish (PR #1501 sink guard). */
        s_h = wmma_exec_guard(s_h);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float ks = bperm_f(8 * h + e, k_sc);
            s_h[e] *= ks;
            s_qk[pair][half][e][lane] = s_h[e];
        }
    }

    lds_barrier();

    if (my_mask != 0u) {
        const uint32_t half_mask = (h == 0) ? (my_mask & 0xFFu) : ((my_mask >> 8) & 0xFFu);
        const int other = half ^ 1;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const bool ok = ((half_mask >> e) & 1u) != 0u;
            const float sc = (s_h[e] + s_qk[pair][other][e][lane]) * a.sscale;
            s_h[e] = ok ? sc : -INFINITY;
        }

        /* Online log2 softmax for the 16 heads of this query row. */
        float smax = s_h[0];
#pragma unroll
        for (int e = 1; e < 8; ++e) smax = fmaxf(smax, s_h[e]);
        if (wave_any(smax > m_ref)) {
            const float rmax  = fmaxf(smax, swap16_fi(smax));
            const float mnew  = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
            const float alpha = ex2(m_ref - mnew);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
            l_i *= alpha;
            m_ref = mnew;
        }

        /* Pack P * sV_half using this half's V scale (sc4.z or sc4.w). */
        uint32_t pw[4];
        float lsum = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int e0 = 2 * q, e1 = 2 * q + 1;
            const bool ok0 = ((half_mask >> e0) & 1u) != 0u;
            const bool ok1 = ((half_mask >> e1) & 1u) != 0u;
            const float vs0 = bperm_f(8 * h + e0, v_sc);
            const float vs1 = bperm_f(8 * h + e1, v_sc);
            const float p0 = ok0 ? ex2(s_h[e0] - m_ref) : 0.0f;
            const float p1 = ok1 ? ex2(s_h[e1] - m_ref) : 0.0f;
            lsum += p0 + p1;
            pw[q] = DT16<0>::pk(ok0 ? (p0 * vs0) : 0.0f, ok1 ? (p1 * vs1) : 0.0f);
        }
        l_i += lsum;
        const v8bf pf = DT16<0>::mk(make_uint2(pw[0], pw[1]), make_uint2(pw[2], pw[3]));

        /* PV: 4x global_load_tr_b128 for this 128-dim half (2-ahead double buffering). */
        const int v_sl = __builtin_amdgcn_ds_bpermute((8 * h + (c & 7)) << 2, my_sl);
        const uint8_t* vptr = a.kv + (size_t)(v_sl >> 4) * (size_t)a.kv_p
                            + (size_t)(v_sl & 15) * (size_t)a.kv_t
                            + kD + 128 * half + ((c & 8) ? 16 : 0);

        v8s tr0 = load_tr_b128(vptr);
        v8s tr1 = load_tr_b128(vptr + 32);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const v8s tr_cur = (g & 1) ? tr1 : tr0;
            if (g + 2 < 4) {
                if (g & 1) tr1 = load_tr_b128(vptr + 32 * (g + 2));
                else       tr0 = load_tr_b128(vptr + 32 * (g + 2));
            }
            const v8bf ve = unpack_vtr_fp8_half<false>(tr_cur);
            const v8bf vo = unpack_vtr_fp8_half<true>(tr_cur);
            sched_barrier();
            acc[2 * g + 0] = DT16<0>::wmma(ve, pf, acc[2 * g + 0]);
            acc[2 * g + 1] = DT16<0>::wmma(vo, pf, acc[2 * g + 1]);
        }
    }

    lds_barrier();
}

union alignas(16) MqaH16Bq2Smem {
    struct {
        uint32_t s_q[4][8][4][32];
        float    s_qk[2][2][8][32];
    } main;
    struct {
        uint32_t s_out[4][16 * 68];
        float    s_amax[2][2];
    } ep;
};

__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(8)))
void nemo_mqa_sparse_h16_bq2_h256_kernel(const MqaArgs a) {
    /* 20 KiB total LDS (main: 16 KiB Q + 4 KiB QK; ep: 17,424 B output transpose + g256 amax). */
    extern __shared__ __align__(16) unsigned char s_raw[];
    auto& smem = *reinterpret_cast<MqaH16Bq2Smem*>(s_raw);

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int c    = lane & 15;
    const int h    = lane >> 4;
    const int pair = warp >> 1;  /* 0: r0, 1: r1 */
    const int half = warp & 1;   /* 0: dims 0..127, 1: dims 128..255 */

    const int r0 = 2 * (int)blockIdx.x;
    const int r1 = r0 + 1;
    if (r0 >= a.rows) return;
    const bool has1       = (r1 < a.rows);
    const int  r_tok      = (pair == 0) ? r0 : r1;
    const bool valid_pair = (pair == 0) ? true : has1;

    const int raw0 = __builtin_amdgcn_readfirstlane(a.len[(int64_t)r0 * a.ln_s]);
    const int raw1 = has1 ? __builtin_amdgcn_readfirstlane(a.len[(int64_t)r1 * a.ln_s]) : 0;
    const int len0 = min(max(raw0, 0), a.max_sel);
    const int len1 = min(max(raw1, 0), a.max_sel);

    if (valid_pair) {
        const uint16_t* const q_base = a.q + (int64_t)r_tok * a.q_r + 128 * half;
        mqa_stage_q_lds_h128(smem.main.s_q[warp], q_base + (int64_t)c * a.q_h, lane, h);
    }

    v8f acc[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) acc[dt] = (v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    float m_ref = -3.0e38f;
    float l_i   = 0.0f;

    if (len0 > 0 || len1 > 0) {
        const int32_t* sl0 = a.slots + (int64_t)r0 * a.sl_r;
        const int32_t* sl1 = has1 ? (a.slots + (int64_t)r1 * a.sl_r) : sl0;

        int i0 = 0, i1 = 0;
        int base0 = 0, base1 = 0;
        int w0 = load_slot_clamped(sl0, a.sl_c, lane, len0);
        int w1 = has1 ? load_slot_clamped(sl1, a.sl_c, lane, len1) : -2;

        while (i0 < len0 || i1 < len1) {
            if (i0 - base0 >= 16 && i0 < len0) {
                base0 = i0;
                w0 = load_slot_clamped(sl0, a.sl_c, base0 + lane, len0);
            }
            if (i1 - base1 >= 16 && i1 < len1) {
                base1 = i1;
                w1 = load_slot_clamped(sl1, a.sl_c, base1 + lane, len1);
            }

            int my_sl = 0;
            uint32_t mask0 = 0u, mask1 = 0u;
            const int off0_s = i0 - base0;
            const int off1_s = i1 - base1;
            const bool aligned_fast =
                has1 && off0_s == 0 && off1_s == 0 && (i0 + 16 <= len0) && (i1 + 16 <= len1);
            if (aligned_fast && __all(lane >= 16 || w0 == w1)) {
                const int sl_c = __builtin_amdgcn_ds_bpermute(c << 2, w0);
                const bool ok_c = (sl_c >= 0 && sl_c < a.max_slots);
                const uint32_t vmask = (uint32_t)(__ballot(lane < 16 && ok_c) & 0xFFFFu);
                my_sl = ok_c ? sl_c : 0;
                mask0 = vmask;
                mask1 = vmask;
                i0 += 16;
                i1 += 16;
            } else {
#pragma nounroll
                for (int k = 0; k < 16; ++k) {
                    int picked = -1;
                    bool b0 = false, b1 = false;
                    if (i0 < len0 && i1 < len1) {
                        const int off0 = i0 - base0;
                        const int off1 = i1 - base1;
                        const int p0 = __builtin_amdgcn_readlane(w0, off0);
                        const int p1 = __builtin_amdgcn_readlane(w1, off1);
                        if (p0 == p1) {
                            picked = p0; b0 = true; b1 = true;
                            ++i0; ++i1;
                        } else {
                            const uint32_t hit1 = (uint32_t)__ballot(
                                lane > off1 && (base1 + lane) < len1 && w1 == p0);
                            const uint32_t hit0 = (uint32_t)__ballot(
                                lane > off0 && (base0 + lane) < len0 && w0 == p1);
                            const int d1 = hit1 ? (__ffs((int)hit1) - 1 - off1) : 64;
                            const int d0 = hit0 ? (__ffs((int)hit0) - 1 - off0) : 64;
                            if ((d1 < 64 && d1 <= d0) || (d1 == 64 && d0 == 64 && i0 > i1)) {
                                picked = p1; b1 = true; ++i1;
                            } else {
                                picked = p0; b0 = true; ++i0;
                            }
                        }
                    } else if (i0 < len0) {
                        picked = __builtin_amdgcn_readlane(w0, i0 - base0);
                        b0 = true; ++i0;
                    } else if (i1 < len1) {
                        picked = __builtin_amdgcn_readlane(w1, i1 - base1);
                        b1 = true; ++i1;
                    }
                    const bool ok = (picked >= 0 && picked < a.max_slots);
                    if (c == k) my_sl = ok ? picked : 0;
                    if (ok && b0) mask0 |= (1u << k);
                    if (ok && b1) mask1 |= (1u << k);
                    if (i0 - base0 >= 16 && i0 < len0) {
                        base0 = i0;
                        w0 = load_slot_clamped(sl0, a.sl_c, base0 + lane, len0);
                    }
                    if (i1 - base1 >= 16 && i1 < len1) {
                        base1 = i1;
                        w1 = load_slot_clamped(sl1, a.sl_c, base1 + lane, len1);
                    }
                }
            }

            const uint32_t my_mask =
                (uint32_t)__builtin_amdgcn_readfirstlane((int)((pair == 0) ? mask0 : mask1));
            mqa_step_16keys_fp8_h16(a, my_sl, my_mask,
                                    smem.main.s_q[warp], smem.main.s_qk,
                                    acc, m_ref, l_i,
                                    pair, half, lane, c, h);
        }
    }

    sched_barrier();
    /* Keep all 8 PV WMMA accumulators materialized under full EXEC before union reuse / store. */
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) acc[dt] = wmma_exec_guard(acc[dt]);
    lds_barrier();
    mqa_store_tile_h32(a, acc, l_i, smem.ep.s_out[warp], smem.ep.s_amax,
                       r_tok, valid_pair, pair, half, 0, lane, c, h);
}

/* Write normalized BF16 output for one 16-head slice of a single query row (r0, heads
 * h_base..h_base+15) directly from WMMA accumulators, and when o_q/o_scale are bound, reuse
 * dead per-wave s_q LDS (zero __syncthreads()) for Hadamard-128 + symmetric int8 quantization.
 * Uses unsigned uint32_t row index widened via size_t (zero-extend, no s_ashr_i32 on ttmp9). */
__device__ __forceinline__ void mqa_store_out_h32_bq1(
    const MqaArgs& a, v8f (&acc)[8], const float (*acc_hi)[32][8], float l_i,
    uint32_t (&sq)[16][4][32], uint32_t r0, int h_base, int lane, int c, int h)
{
    sched_barrier();
    /* Keep all 8 register-resident PV WMMA accumulators materialized under full EXEC. */
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) acc[dt] = wmma_exec_guard(acc[dt]);
    const float lt  = l_i + swap16_fi(l_i);
    const float inv = (lt > 0.0f) ? (1.0f / lt) : 0.0f;
    const size_t r0_z = (size_t)r0;
    uint16_t* const op    = a.out + r0_z * (size_t)a.o_r + (size_t)(h_base + c) * (size_t)a.o_h;
    uint32_t* const s_out = &sq[0][0][0];
    const bool emit_oq    = (a.oq != nullptr);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const v8f ae = (p < 4) ? acc[2 * p + 0] : mqa_ld_v8f(acc_hi[2 * (p - 4) + 0][lane]);
        const v8f ao = (p < 4) ? acc[2 * p + 1] : mqa_ld_v8f(acc_hi[2 * (p - 4) + 1][lane]);
        const uint4 w0 = make_uint4(
            DT16<0>::pk(ae[0] * inv, ao[0] * inv),
            DT16<0>::pk(ae[1] * inv, ao[1] * inv),
            DT16<0>::pk(ae[2] * inv, ao[2] * inv),
            DT16<0>::pk(ae[3] * inv, ao[3] * inv));
        const uint4 w1 = make_uint4(
            DT16<0>::pk(ae[4] * inv, ao[4] * inv),
            DT16<0>::pk(ae[5] * inv, ao[5] * inv),
            DT16<0>::pk(ae[6] * inv, ao[6] * inv),
            DT16<0>::pk(ae[7] * inv, ao[7] * inv));
        const int d_sub = 32 * p + 16 * h;
        *(uint4*)(op + d_sub + 0) = w0;
        *(uint4*)(op + d_sub + 8) = w1;
        if (emit_oq) {
            uint32_t* sd = s_out + c * 128 + (d_sub >> 1);
            *(uint4*)(sd + 0) = w0;
            *(uint4*)(sd + 4) = w1;
        }
        sched_barrier();
    }
    if (!emit_oq) return;
    /* All 16 heads stay inside one wave32; drain this wave's LDS stores without a WG barrier. */
    asm volatile("s_wait_dscnt 0" ::: "memory");
    int8_t* const oq_row = a.oq + r0_z * (size_t)a.oq_r;
    float*  const os_row = a.os + r0_z * (size_t)a.os_r;
    for (int row = 0; row < 16; ++row) {
        const uint32_t* rb = s_out + row * 128;
        const uint2 u0 = *(const uint2*)(rb + lane * 2);
        const uint2 u1 = *(const uint2*)(rb + 64 + lane * 2);
        float v0[4] = { bf16w_lo(u0.x), bf16w_hi(u0.x), bf16w_lo(u0.y), bf16w_hi(u0.y) };
        float v1[4] = { bf16w_lo(u1.x), bf16w_hi(u1.x), bf16w_lo(u1.y), bf16w_hi(u1.y) };
        mqa_emit_had_i8g_head(v0, v1, lane, h_base + row, oq_row, os_row, a.oq_g);
    }
}

/* ============================================================================
 * Kernel 6: H=32 BQ=1 Barrier-Free High-Occupancy Sparse MQA Prefill
 * (1 query row/WG, 2 waves/WG x 16 heads/wave, 16,384 B LDS -> 4 WGs/CU = 8 waves/CU)
 * ============================================================================ */
struct alignas(16) MqaH32Bq1Smem {
    alignas(16) uint32_t s_q[2][16][4][32];
    alignas(16) float    s_acc_hi[2][8][32][8];
};

__global__ __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(8)))
void nemo_mqa_sparse_h32_bq1_h256_kernel(const MqaArgs a) {
    extern __shared__ __align__(16) unsigned char s_raw[];
    auto& sm       = *reinterpret_cast<MqaH32Bq1Smem*>(s_raw);
    auto& s_q      = sm.s_q;
    auto& s_acc_hi = sm.s_acc_hi;
    const uint32_t r0 = blockIdx.x;
    if (r0 >= (uint32_t)a.rows) return;

    const int tid    = (int)threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = __builtin_amdgcn_readfirstlane(tid >> 5); /* 0: heads 0..15, 1: heads 16..31 */
    const int c      = lane & 15;
    const int h      = lane >> 4;
    const int h_base = warp * 16;
    const size_t r0_z = (size_t)r0;

    const int len0 =
        min(max(__builtin_amdgcn_readfirstlane(a.len[r0_z * (size_t)a.ln_s]), 0), a.max_sel);

    mqa_stage_q_lds(s_q[warp],
                    a.q + r0_z * (size_t)a.q_r + (size_t)(h_base + c) * (size_t)a.q_h, lane, h);

    v8f acc[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        acc[dt] = (v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        mqa_st_v8f(s_acc_hi[warp][dt][lane], acc[dt]);
    }
    float m_ref = -3.0e38f;
    float l_i   = 0.0f;

    const int32_t* const sl0 = a.slots + r0_z * (size_t)a.sl_r;
    for (int k0 = 0; k0 < len0; k0 += 16) {
        const int raw_sl = load_slot_clamped(sl0, a.sl_c, k0 + c, len0);
        const bool ok_c  = (raw_sl >= 0 && raw_sl < a.max_slots);
        const uint32_t my_mask = (uint32_t)(__ballot(lane < 16 && ok_c) & 0xFFFFu);
        const int my_sl = ok_c ? raw_sl : 0;
        mqa_step_16keys_fp8(a, my_sl, my_mask, s_q[warp], acc, s_acc_hi[warp], m_ref, l_i, lane, c, h);
    }

    mqa_store_out_h32_bq1(a, acc, s_acc_hi[warp], l_i, s_q[warp], r0, h_base, lane, c, h);
}

bool mqa_h32_bq1_on() {
    /* Barrier-free 16 KiB LDS BQ=1 default (4 WGs/CU, 2 waves/WG share KV in L1);
     * RADIANCE_NEMO_MQA_H32_BQ1=0 falls back to split-D BQ=2 for A/B benching. */
    const char* e = std::getenv("RADIANCE_NEMO_MQA_H32_BQ1");
    return !(e && e[0] == '0' && e[1] == '\0');
}

bool mqa_h16_bq2_on() {
    /* Silicon A/B on gfx1201 showed barrier-free BQ=1 beats split-D BQ=2 by 2.85x..3.46x
     * at H=16 (16 heads already fill all 16 WMMA M-rows). Keep BQ=2 opt-in via env. */
    const char* e = std::getenv("RADIANCE_NEMO_MQA_H16_BQ2");
    return e && e[0] == '1' && e[1] == '\0';
}

bool head_mat(const RadTensor* t, int64_t rows, int64_t heads, int64_t* rs, int64_t* hs) {
    if (!t || t->dtype != RAD_BF16 || t->shape[0] < rows) return false;
    if (t->rank == 3) {
        if (t->shape[1] != heads || t->shape[2] != kD || t->stride[2] != 1 ||
            t->stride[1] < kD || t->stride[0] < heads * t->stride[1])
            return false;
        *rs = (int64_t)t->stride[0];
        *hs = (int64_t)t->stride[1];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] != heads * kD || t->stride[1] != 1 || t->stride[0] < heads * kD) return false;
        *rs = (int64_t)t->stride[0];
        *hs = kD;
        return true;
    }
    return false;
}

}  /* namespace */

extern "C" int r4d_rad_nemo_mqa_sparse_pair_h256(const RadArgs* a, RadStream s) {
    const RadTensor* q     = r4d_opt(a, 0);
    const RadTensor* kv    = r4d_opt(a, 1);
    const RadTensor* slots = r4d_opt(a, 2);
    const RadTensor* len   = r4d_opt(a, 3);
    const RadTensor* out   = r4d_opt(a, 4);
    const RadTensor* oq    = (a->n_t > 5) ? r4d_opt(a, 5) : nullptr;
    const RadTensor* os    = (a->n_t > 6) ? r4d_opt(a, 6) : nullptr;
    if (oq && !oq->data) oq = nullptr;
    if (os && !os->data) os = nullptr;
    if (!q || !kv || !slots || !len || !out) return R4D_NO(RAD_E_INVAL);
    if ((oq != nullptr) != (os != nullptr)) return R4D_NO(RAD_E_INVAL);

    const int64_t M_t   = q->rank >= 2 ? (int64_t)q->shape[0] : 0;
    const int64_t M     = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t heads = (int64_t)r4d_geti_or(a, "heads", 0);
    const int64_t D     = (int64_t)r4d_geti_or(a, "head_dim", 0);
    const int64_t bs    = (int64_t)r4d_geti_or(a, "block_size", 0);
    const float scale = (float)r4d_getf(a, "scale", 0.0);
    const char* kvd  = r4d_gets(a, "kv_dtype");
    const char* dt   = r4d_gets(a, "dtype");

    if (!kvd || std::strcmp(kvd, "fp8_ds") != 0) return R4D_NO(RAD_E_UNSUPPORTED);
    if (dt && *dt && std::strcmp(dt, "bf16") != 0) return R4D_NO(RAD_E_UNSUPPORTED);
    if (q->dtype != RAD_BF16 || out->dtype != RAD_BF16 || kv->dtype != RAD_U8 ||
        slots->dtype != RAD_I32 || len->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);
    if (M < 1 || M > 65535 ||
        (heads != 4 && heads != 8 && heads != 16 && heads != 32) || D != kD || bs != kBs)
        return R4D_NO(RAD_E_SHAPE);
    if (!std::isfinite(scale) || scale <= 0.0f) return R4D_NO(RAD_E_INVAL);

    int64_t q_r = 0, q_h = 0, o_r = 0, o_h = 0, oq_r = 0, os_r = 0;
    int oq_g = 0;
    if (!head_mat(q, M, heads, &q_r, &q_h) || !head_mat(out, M, heads, &o_r, &o_h))
        return R4D_NO(RAD_E_SHAPE);
    if (oq) {
        if (oq->dtype != RAD_I8 || os->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
        const int64_t qcols = heads * kD, sc128 = heads * (kD / 128), sc256 = heads * (kD / 256);
        if (oq->rank == 2) {
            if (oq->shape[0] < M || oq->shape[1] != qcols || oq->stride[1] != 1 ||
                oq->stride[0] < qcols)
                return R4D_NO(RAD_E_SHAPE);
            oq_r = (int64_t)oq->stride[0];
        } else if (oq->rank == 3) {
            if (oq->shape[0] < M || oq->shape[1] != heads || oq->shape[2] != kD ||
                oq->stride[2] != 1 || oq->stride[1] != kD || oq->stride[0] < qcols)
                return R4D_NO(RAD_E_SHAPE);
            oq_r = (int64_t)oq->stride[0];
        } else {
            return R4D_NO(RAD_E_SHAPE);
        }
        if (os->rank == 2) {
            if (os->shape[0] < M || os->stride[1] != 1 || os->stride[0] < os->shape[1])
                return R4D_NO(RAD_E_SHAPE);
            if (os->shape[1] == sc128) oq_g = 128;
            else if (os->shape[1] == sc256) oq_g = 256;
            else return R4D_NO(RAD_E_SHAPE);
            os_r = (int64_t)os->stride[0];
        } else if (os->rank == 3) {
            if (os->shape[0] < M || os->shape[1] != heads || os->stride[2] != 1)
                return R4D_NO(RAD_E_SHAPE);
            if (os->shape[2] == kD / 128) oq_g = 128;
            else if (os->shape[2] == kD / 256) oq_g = 256;
            else return R4D_NO(RAD_E_SHAPE);
            const int64_t ngrp = kD / oq_g;
            if (os->stride[1] != ngrp || os->stride[0] < heads * ngrp) return R4D_NO(RAD_E_SHAPE);
            os_r = (int64_t)os->stride[0];
        } else {
            return R4D_NO(RAD_E_SHAPE);
        }
        if (((uintptr_t)oq->data & 3u) || (oq_r & 3) || ((uintptr_t)os->data & 3u))
            return R4D_NO(RAD_E_UNSUPPORTED);
    }
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < kFp8Row || kv->stride[3] != 1 || kv->stride[2] < kFp8Row ||
        kv->stride[0] < bs * kv->stride[2] || (int64_t)kv->shape[0] * bs > INT_MAX)
        return R4D_NO(RAD_E_SHAPE);
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < 1 ||
        slots->shape[1] > INT_MAX || slots->stride[1] < 1 ||
        slots->stride[0] < slots->shape[1] * slots->stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (len->rank != 1 || len->shape[0] < M || len->stride[0] < 1) return R4D_NO(RAD_E_SHAPE);

    if (((uintptr_t)kv->data & 15u) || (kv->stride[0] & 15) || (kv->stride[2] & 15) ||
        ((uintptr_t)q->data & 15u) || (q_r & 7) || (q_h & 7) ||
        ((uintptr_t)out->data & 15u) || (o_r & 7) || (o_h & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);

    MqaArgs m;
    std::memset(&m, 0, sizeof(m));
    m.q = (const uint16_t*)q->data;
    m.kv = (const uint8_t*)kv->data;
    m.slots = (const int32_t*)slots->data;
    m.len = (const int32_t*)len->data;
    m.out = (uint16_t*)out->data;
    if (oq) {
        m.oq   = (int8_t*)oq->data;
        m.os   = (float*)os->data;
        m.oq_r = oq_r;
        m.os_r = os_r;
        m.oq_g = oq_g;
    }
    m.q_r = q_r; m.q_h = q_h; m.o_r = o_r; m.o_h = o_h;
    m.kv_p = (int64_t)kv->stride[0];
    m.kv_t = (int64_t)kv->stride[2];
    m.sl_r = (int64_t)slots->stride[0]; m.sl_c = (int64_t)slots->stride[1];
    m.ln_s = (int64_t)len->stride[0];
    m.rows = (int)M;
    m.heads = (int)heads;
    m.max_sel = (int)slots->shape[1];
    m.max_slots = (int)((int64_t)kv->shape[0] * bs);
    m.sscale = scale * kLog2E;

    const hipStream_t st = (hipStream_t)s;
    if (heads == 8) {
        const int64_t pairs = (M + 1) / 2;
        const dim3 grid((unsigned)((pairs + kWavesPerWg - 1) / kWavesPerWg), 1u, 1u);
        return R4D_EMIT(st, nemo_mqa_sparse_bq2_h256_kernel, grid, dim3(kWavesPerWg * 32), (uint32_t)sizeof(MqaPerWgSmem), m);
    } else if (heads == 4) {
        const int64_t quads = (M + 3) / 4;
        const dim3 grid((unsigned)((quads + kWavesPerWg - 1) / kWavesPerWg), 1u, 1u);
        return R4D_EMIT(st, nemo_mqa_sparse_bq4_h256_kernel, grid, dim3(kWavesPerWg * 32), (uint32_t)sizeof(MqaPerWgSmem), m);
    } else if (heads == 32) {
        if (mqa_h32_bq1_on()) {
            const dim3 grid((unsigned)M, 1u, 1u);
            return R4D_EMIT(st, nemo_mqa_sparse_h32_bq1_h256_kernel, grid, dim3(64u), (uint32_t)sizeof(MqaH32Bq1Smem), m);
        }
        const dim3 grid((unsigned)((M + 1) / 2), 1u, 1u);
        return R4D_EMIT(st, nemo_mqa_sparse_h32_bq2_h256_kernel, grid, dim3(128u), (uint32_t)sizeof(MqaH32Bq2Smem), m);
    } else if (heads == 16 && M >= 2 && mqa_h16_bq2_on()) {
        const dim3 grid((unsigned)((M + 1) / 2), 1u, 1u);
        return R4D_EMIT(st, nemo_mqa_sparse_h16_bq2_h256_kernel, grid, dim3(128u), (uint32_t)sizeof(MqaH16Bq2Smem), m);
    }
    const dim3 grid((unsigned)((M + kWavesPerWg - 1) / kWavesPerWg), 1u, 1u);
    return R4D_EMIT(st, nemo_mqa_sparse_bq1_h256_kernel, grid, dim3(kWavesPerWg * 32), (uint32_t)sizeof(MqaPerWgSmem), m);
}
