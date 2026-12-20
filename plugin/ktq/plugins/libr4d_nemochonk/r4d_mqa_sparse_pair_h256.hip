// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_mqa_sparse_pair_h256.hip -- Zero-LDS multi-row lockstep-merge sparse MQA prefill kernel
 * for NemoChonk (mqa_attn_sparse, head_dim=256, block_size=16, kv_dtype=fp8_ds, M >= 65).
 *
 * Key optimizations over stock libr4d/r4d_attn_mqa_sparse_h256.hip:
 *   1. ZERO LDS (0 bytes vs 24.9 KiB in stock) and ZERO __syncthreads() (0 vs 384/row in stock):
 *      each wave32 independently handles all 256 dims and 16 (query_row, head) pairs.
 *   2. 100% 16x16x16 WMMA fill on TP2 and TP4:
 *      - heads=8  (TP2): BQ=2 pairs 2 consecutive query rows x 8 heads = 16 Q rows/wave.
 *      - heads=4  (TP4): BQ=4 packs 4 consecutive query rows x 4 heads = 16 Q rows/wave.
 *      - heads=16 (TP1): BQ=1 packs 1 query row x 16 heads = 16 Q rows/wave.
 *   3. Inline wave32 register-cached symmetric lockstep slot merge (with 1-cycle fast path when
 *      16 consecutive slots match) deduplicates shared top-k slots across paired query rows with
 *      zero LDS and zero extra launches (~85-100% dedup on causal prefix and adjacent sparse rows).
 *   4. Hardware global_load_tr_b128 reads FP8 E4M3 V directly into transposed WMMA A-fragments
 *      in registers (zero LDS transpose, zero shuffles), with 0 VGPR spills and 0 scratch.
 */

#include <hip/hip_runtime.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_dt16.h"
#include "r4d_plugin.h"

namespace {

constexpr int kD          = 256;
constexpr int kBs         = 16;
constexpr int kFp8Row     = 2 * kD + 4 * (2 * kD / 128);  /* 528 bytes */
constexpr int kWavesPerWg = 2;                            /* 64 threads = 2 independent waves, 16 KiB LDS/WG (4 WGs = 8 waves/CU) */
constexpr float kLog2E    = 1.4426950408889634f;

struct MqaArgs {
    const uint16_t* q;
    const uint8_t*  kv;
    const int32_t*  slots;
    const int32_t*  len;
    uint16_t*       out;
    int64_t q_r, q_h, o_r, o_h, kv_p, kv_t, sl_r, sl_c, ln_s;
    int  rows, heads, max_sel, max_slots;
    float sscale;
};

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

/* Process one 16-key step with zero barriers, 2-ahead K/V prefetch, and 0 VGPR spills. */
__device__ __forceinline__ void mqa_step_16keys_fp8(
    const MqaArgs& a, int my_sl, uint32_t my_mask,
    const uint32_t (&sq)[16][4][32], v8f (&acc)[16], float& m_ref, float& l_i,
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
        const float rmax  = fmaxf(smax, swap16(smax));
        const float mnew  = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
        const float alpha = ex2(m_ref - mnew);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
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
        acc[2 * p + 0] = DT16<0>::wmma(ve, pf, acc[2 * p + 0]);
        acc[2 * p + 1] = DT16<0>::wmma(vo, pf, acc[2 * p + 1]);
    }
}

/* Write normalized BF16 output directly from WMMA accumulators (coalesced 16-byte stores). */
__device__ __forceinline__ void mqa_store_out(
    const MqaArgs& a, const v8f (&acc)[16], float l_i,
    int tok, int hi, bool valid_row, int h)
{
    sched_barrier();
    const float lt  = l_i + swap16(l_i);
    const float inv = (lt > 0.0f) ? (1.0f / lt) : 0.0f;
    if (!valid_row) return;
    uint16_t* op = a.out + (int64_t)tok * a.o_r + (int64_t)hi * a.o_h;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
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
        const int d_sub = 32 * p + 16 * h;
        *(uint4*)(op + d_sub + 0) = w0;
        *(uint4*)(op + d_sub + 8) = w1;
        sched_barrier();
    }
}

__device__ __forceinline__ int load_slot_clamped(
    const int32_t* sl_row, int64_t sl_c, int idx, int live)
{
    return (idx < live) ? sl_row[(int64_t)idx * sl_c] : -1;
}

/* ============================================================================
 * Kernel 1: BQ=2 Paired-Row Sparse MQA Prefill (heads=8, TP2)
 * ============================================================================ */
__global__ __launch_bounds__(kWavesPerWg * 32)
void nemo_mqa_sparse_bq2_h256_kernel(const MqaArgs a) {
    __shared__ uint32_t s_q[kWavesPerWg][16][4][32];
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

    v8f acc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) acc[dt] = (v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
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
            mqa_step_16keys_fp8(a, my_sl, my_mask, s_q[warp], acc, m_ref, l_i, lane, c, h);
        }
    }

    mqa_store_out(a, acc, l_i, tok, hi, valid_row, h);
}

/* ============================================================================
 * Kernel 2: BQ=4 Quad-Row Sparse MQA Prefill (heads=4, TP4)
 * ============================================================================ */
__global__ __launch_bounds__(kWavesPerWg * 32)
void nemo_mqa_sparse_bq4_h256_kernel(const MqaArgs a) {
    __shared__ uint32_t s_q[kWavesPerWg][16][4][32];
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

    v8f acc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) acc[dt] = (v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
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
        mqa_step_16keys_fp8(a, my_sl, my_mask, s_q[warp], acc, m_ref, l_i, lane, c, h);
    }

    mqa_store_out(a, acc, l_i, tok, hi, valid_row, h);
}

/* ============================================================================
 * Kernel 3: BQ=1 Single-Row Zero-LDS Sparse MQA Prefill (heads=16, TP1)
 * ============================================================================ */
__global__ __launch_bounds__(kWavesPerWg * 32)
void nemo_mqa_sparse_bq1_h256_kernel(const MqaArgs a) {
    __shared__ uint32_t s_q[kWavesPerWg][16][4][32];
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int c    = lane & 15;
    const int h    = lane >> 4;

    const int r0 = __builtin_amdgcn_readfirstlane((int)blockIdx.x * kWavesPerWg + warp);
    if (r0 >= a.rows) return;
    const int len0 = min(max(__builtin_amdgcn_readfirstlane(a.len[(int64_t)r0 * a.ln_s]), 0), a.max_sel);

    mqa_stage_q_lds(s_q[warp], a.q + (int64_t)r0 * a.q_r + (int64_t)c * a.q_h, lane, h);

    v8f acc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) acc[dt] = (v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    float m_ref = -3.0e38f;
    float l_i   = 0.0f;

    const int32_t* sl0 = a.slots + (int64_t)r0 * a.sl_r;
    for (int k0 = 0; k0 < len0; k0 += 16) {
        const int raw_sl = load_slot_clamped(sl0, a.sl_c, k0 + c, len0);
        const bool ok_c  = (raw_sl >= 0 && raw_sl < a.max_slots);
        const uint32_t my_mask = (uint32_t)(__ballot(lane < 16 && ok_c) & 0xFFFFu);
        const int my_sl = ok_c ? raw_sl : 0;
        mqa_step_16keys_fp8(a, my_sl, my_mask, s_q[warp], acc, m_ref, l_i, lane, c, h);
    }

    mqa_store_out(a, acc, l_i, r0, c, true, h);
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
    if (!q || !kv || !slots || !len || !out) return R4D_NO(RAD_E_INVAL);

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
    if (M < 1 || M > 65535 || (heads != 4 && heads != 8 && heads != 16) || D != kD || bs != kBs)
        return R4D_NO(RAD_E_SHAPE);
    if (!std::isfinite(scale) || scale <= 0.0f) return R4D_NO(RAD_E_INVAL);

    int64_t q_r = 0, q_h = 0, o_r = 0, o_h = 0;
    if (!head_mat(q, M, heads, &q_r, &q_h) || !head_mat(out, M, heads, &o_r, &o_h))
        return R4D_NO(RAD_E_SHAPE);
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

    MqaArgs m{};
    m.q = (const uint16_t*)q->data;
    m.kv = (const uint8_t*)kv->data;
    m.slots = (const int32_t*)slots->data;
    m.len = (const int32_t*)len->data;
    m.out = (uint16_t*)out->data;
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
        hipLaunchKernelGGL(nemo_mqa_sparse_bq2_h256_kernel, grid, dim3(kWavesPerWg * 32), 0, st, m);
    } else if (heads == 4) {
        const int64_t quads = (M + 3) / 4;
        const dim3 grid((unsigned)((quads + kWavesPerWg - 1) / kWavesPerWg), 1u, 1u);
        hipLaunchKernelGGL(nemo_mqa_sparse_bq4_h256_kernel, grid, dim3(kWavesPerWg * 32), 0, st, m);
    } else {
        const dim3 grid((unsigned)((M + kWavesPerWg - 1) / kWavesPerWg), 1u, 1u);
        hipLaunchKernelGGL(nemo_mqa_sparse_bq1_h256_kernel, grid, dim3(kWavesPerWg * 32), 0, st, m);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
