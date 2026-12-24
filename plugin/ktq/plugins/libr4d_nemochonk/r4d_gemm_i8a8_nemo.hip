// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (no __HIP__ guard, always defined in a .hip file: gpu_kernel_audit).
/* r4d_gemm_i8a8_nemo.hip -- Chained CU-multiple paired K-parallel int8 WMMA decode GEMMs
 * (gfx1201, dtype = "i8a8h", group = 128 or IQ8R group = 256, M = 1..32):
 *
 *   - Exact 64- or 128-WG grids (exact multiple of 64 CUs, waves <= 384, blocks <= 128,
 *     selectable via RADIANCE_NEMO_KPAR2_BLOCKS=64|128; default 128 for N >= 2048, 64 for N < 2048,
 *     clamped to N/16 when N < 1024 so N in {512, 768, 896} launch zero idle blocks).
 *   - IQ8R (group = 256, stock r4d.i8h.w.frag64 + r4d.iq8r.s.t16 layouts) and extended g=128
 *     for M <= 16 (single 16-row WMMA tile, nt = 1).
 *   - Pre-wait static weight prefetch (Rule-1 clean NEMO_CHAIN_PREWAIT_FLUSH() before kernarg reads)
 *     paired with r4d_chain_wait_vec() in both kpar2 and all four relu2_had_i8g kernels.
 *   - Chained gemm_nt_q_relu2_had_i8g for M <= 16, K in {3072, 5632},
 *     N in {896, 1024, 1792, 2048, 2816, 3072, 4096, 5632, 6144, 12288}, group in {128, 256}:
 *     32-col/blk KW=4 for N <= 2048, 64-col/blk KW=6 for N in {2816, 3072, 4096},
 *     and 128-col/blk KW=6 zero-scratch (out_g=128) / 2-block/group (out_g=256) for N >= 5632.
 *
 * Weight layout tags ("r4d.i8h.w.frag64", "r4d.i8.s.t16", "r4d.iq8r.s.t16") match stock v2.11.0
 * libr4d byte-for-byte so decode and prefill share one weight allocation.
 */

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <type_traits>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_flash_compute_decl.h"
#include "r4d_q8.h"
#include "r4d_plugin.h"

/* Entry scalar D-cache flush for pre-wait weight preload under GFX12 kernarg-ring reuse.
 * Splits the entry basic block on an opaque uniform SGPR predicate so LLVM sinks all
 * kernarg s_loads from s[0:1] behind s_dcache_inv + s_wait_kmcnt 0x0 (Rule 1). */
#if !defined(R4D_CHAIN_SURVEY_NO_SCALAR)
#if defined(__GFX12__)
#define NEMO_CHAIN_PREWAIT_FLUSH()                                             \
    do {                                                                       \
        r4d_chain_flush_scalar();                                              \
        unsigned r4d_z_ = 0u;                                                  \
        asm volatile("" : "+s"(r4d_z_));                                       \
        if (__builtin_expect(r4d_z_ != 0u, 0)) return;                         \
    } while (0)
#else
#define NEMO_CHAIN_PREWAIT_FLUSH() do { r4d_chain_flush_scalar(); } while (0)
#endif
#else
#define NEMO_CHAIN_PREWAIT_FLUSH() do {} while (0)
#endif

namespace {

constexpr uint32_t kWave      = 32u;
constexpr uint32_t kBlock128  = 128u;
constexpr uint32_t kSuperK    = 64u;
constexpr uint32_t kTileBytes = 1024u;
constexpr uint32_t kLaneBytes = 32u;
constexpr int      kRbBias    = 0x4B400000;
constexpr float    kRbBiasF   = 12582912.0f;
constexpr uint32_t kR2MaxCtr  = 64u * 64u; /* 64 groups spaced 256 B apart (16 KiB) */

typedef int      i2v      __attribute__((ext_vector_type(2)));
typedef int      i8v      __attribute__((ext_vector_type(8)));
typedef float    f8v      __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4_a8 __attribute__((ext_vector_type(4), aligned(8)));

struct Stage8 {
    r4d_u32x4 v;
    r4d_u32x4 w;
};

struct Relu2CtrInst {
    unsigned int* ctr = nullptr;
};

__device__ __forceinline__ f8v mma_i8(i2v a, i2v b, f8v c) {
    return __builtin_bit_cast(f8v, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                                       true, a, true, b, __builtin_bit_cast(i8v, c), false));
}

__device__ __forceinline__ f8v acc_zero() {
    f8v z;
#pragma unroll
    for (int i = 0; i < 8; ++i) z[i] = 0.0f;
    return z;
}

__device__ __forceinline__ f8v rb_bias_init() {
    i8v b;
#pragma unroll
    for (int i = 0; i < 8; ++i) b[i] = kRbBias;
    return __builtin_bit_cast(f8v, b);
}

__device__ __forceinline__ float acc_i32(float x) {
    return (float)__builtin_bit_cast(int, x);
}

__device__ __forceinline__ uint32_t frag_c(uint32_t lane) {
    return lane & 15u;
}

__device__ __forceinline__ uint32_t acc_row(uint32_t lane) {
    return (lane >> 4) * 8u;
}

__device__ __forceinline__ i2v frag_of(const Stage8& s, uint32_t t) {
    const uint32_t lo = (t == 0u) ? s.v[0] : (t == 1u) ? s.v[2] : (t == 2u) ? s.w[0] : s.w[2];
    const uint32_t hi = (t == 0u) ? s.v[1] : (t == 1u) ? s.v[3] : (t == 2u) ? s.w[1] : s.w[3];
    i2v f;
    f[0] = (int)lo;
    f[1] = (int)hi;
    return f;
}

__device__ __forceinline__ void kpar_unpack_b(const r4d_u32x4 (&v)[4], uint32_t h, i2v (&bf)[8]) {
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t s0 = h ? v[p][0] : v[p][2];
        const uint32_t s1 = h ? v[p][1] : v[p][3];
        const uint32_t r0 = r4d_xor_lane_u32<16>(s0);
        const uint32_t r1 = r4d_xor_lane_u32<16>(s1);
        bf[2u * p][0]      = (int)(h ? r0 : v[p][0]);
        bf[2u * p][1]      = (int)(h ? r1 : v[p][1]);
        bf[2u * p + 1u][0] = (int)(h ? v[p][2] : r0);
        bf[2u * p + 1u][1] = (int)(h ? v[p][3] : r1);
    }
}

template <bool INIT>
__device__ __forceinline__ void kpar_fold_128(f8v& dst, const f8v& raw, const r4d_u32x4& q,
                                              float as) {
#pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        const float s0 = __uint_as_float(q[t] << 16) * as;
        const float s1 = __uint_as_float(q[t] & 0xFFFF0000u) * as;
        const float r0 = raw[2u * t] - kRbBiasF;
        const float r1 = raw[2u * t + 1u] - kRbBiasF;
        dst[2u * t]      = __builtin_fmaf(r0, s0, INIT ? 0.0f : dst[2u * t]);
        dst[2u * t + 1u] = __builtin_fmaf(r1, s1, INIT ? 0.0f : dst[2u * t + 1u]);
    }
}

__device__ __forceinline__ void kpar_fold_256(f8v& dst, const f8v& raw, const r4d_u32x4& q,
                                              float as) {
#pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        const float s0 = __uint_as_float(q[t] << 16) * as;
        const float s1 = __uint_as_float(q[t] & 0xFFFF0000u) * as;
        dst[2u * t]      = __builtin_fmaf(acc_i32(raw[2u * t]),      s0, dst[2u * t]);
        dst[2u * t + 1u] = __builtin_fmaf(acc_i32(raw[2u * t + 1u]), s1, dst[2u * t + 1u]);
    }
}

__device__ __forceinline__ void nemo_aload(const uint8_t* abase, uint32_t u, uint32_t aoff,
                                           Stage8 (&a)[2]) {
    const uint8_t* const base = abase + (size_t)(2u * u) * kTileBytes;
#pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        const uint8_t* const src = base + (size_t)p * kTileBytes + aoff;
        a[p].v = __builtin_nontemporal_load((const r4d_u32x4*)src);
        a[p].w = __builtin_nontemporal_load((const r4d_u32x4*)(src + 16));
    }
}

__device__ __forceinline__ r4d_u32x4 nemo_saload(const uint16_t* sabase, uint32_t g,
                                                 uint32_t saoff) {
    const uint8_t* const sa_g = (const uint8_t*)(sabase + (size_t)g * 16u);
    return *(const r4d_u32x4*)(sa_g + saoff);
}

__device__ __forceinline__ float nemo_fast_tanh_pos(float x) {
    if (x < 0.004f) return x;
#if __has_builtin(__builtin_amdgcn_exp2f)
    const float e = __builtin_amdgcn_exp2f(x * (-2.8853900817779268147f));
#else
    const float e = exp2f(x * (-2.8853900817779268147f));
#endif
#if __has_builtin(__builtin_amdgcn_rcpf)
    return (1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e);
#else
    return (1.0f - e) / (1.0f + e);
#endif
}

__device__ __forceinline__ float nemo_i8_relu2c(float v, float limit, float inv, int round_clamp) {
    if (v <= 0.0f) return 0.0f;
    const float x = (inv != 0.0f) ? (v * inv) : (v / limit);
    float t = limit * nemo_fast_tanh_pos(x);
    if (round_clamp) t = __uint_as_float(bf16_hi_rne_nan(t) & 0xFFFF0000u);
    if (!(t >= 0.0f) && !(t != t)) t = 0.0f;
    return t * t;
}

/* Paired 2-tile-per-wave accumulation supporting SB = 128 and SB = 256 (IQ8R).
 * When WAIT_CH::on is true, static tile-0 weights and scales preload before r4d_chain_wait_vec(),
 * while activation loads (Bp/Sb) and tile-1 weights issue strictly after the acquire. */
template <uint32_t KW, uint32_t NT, uint32_t SB, bool SINGLE, class WAIT_CH = R4dUnchained>
__device__ __forceinline__ void nemo_kpar2_accum_sb(
    const uint8_t*  __restrict__ Ap,
    const uint16_t* __restrict__ Sa,
    const int8_t*   __restrict__ Bp,
    const float*    __restrict__ Sb,
    uint32_t cols, uint32_t M, uint32_t b_ld, uint32_t sb_ld,
    uint32_t rt0, uint32_t kw_id, uint32_t lane,
    f8v (&out0)[NT], f8v (&out1)[NT])
{
    static_assert(SB == 128u || SB == 256u, "SB must be 128 or 256");
    static_assert(!SINGLE || SB == 128u, "SINGLE specialized for SB == 128");
    const uint32_t ngrp   = cols / SB;
    const uint32_t ksuper = cols / kSuperK;
    const uint32_t col    = frag_c(lane);
    const uint32_t h      = lane >> 4;
    const uint32_t aoff   = lane * kLaneBytes;
    const uint32_t saoff  = acc_row(lane) * (uint32_t)sizeof(uint16_t);

    uint32_t xoff[NT];
    uint32_t xsoff[NT];
#pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
        const uint32_t tok = min(j * 16u + col, M - 1u);
        xoff[j]  = tok * b_ld + h * 16u;
        xsoff[j] = tok * sb_ld;
    }

    const uint32_t u_rt0  = __builtin_amdgcn_readfirstlane(rt0);
    const uint8_t*  const abase0  = Ap + (size_t)u_rt0 * ksuper * kTileBytes;
    const uint8_t*  const abase1  = abase0 + (size_t)ksuper * kTileBytes;
    const uint16_t* const sabase0 = Sa + (size_t)u_rt0 * ngrp * 16u;
    const uint16_t* const sabase1 = sabase0 + (size_t)ngrp * 16u;

    auto bload = [&](uint32_t j, uint32_t u, r4d_u32x4 (&b)[4]) {
        const uint8_t* const base = (const uint8_t*)Bp + (size_t)u * kBlock128;
#pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const u32x4_a8 ld = *(const u32x4_a8*)(base + xoff[j] + p * 32u);
            b[p] = r4d_u32x4{ ld[0], ld[1], ld[2], ld[3] };
        }
    };
    auto sbload = [&](uint32_t g, float (&as)[NT]) {
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j)
            as[j] = Sb[(size_t)xsoff[j] + g];
    };

    if constexpr (SINGLE) {
        constexpr uint32_t kBQ = (NT > 1u) ? 2u : 1u;
        Stage8 a0[2], a1[2];
        r4d_u32x4 bq[kBQ][4];
        float asc[NT];
        nemo_aload(abase0, kw_id, aoff, a0);
        const r4d_u32x4 q0 = nemo_saload(sabase0, kw_id, saoff);
        if constexpr (WAIT_CH::on) r4d_chain_wait_vec();
        nemo_aload(abase1, kw_id, aoff, a1);
        const r4d_u32x4 q1 = nemo_saload(sabase1, kw_id, saoff);
        bload(0u, kw_id, bq[0]);
        sbload(kw_id, asc);
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            if constexpr (NT > 1u) {
                if (j + 1u < NT) bload(j + 1u, kw_id, bq[(j + 1u) & 1u]);
            }
            i2v bf[8];
            kpar_unpack_b(bq[j & 1u], h, bf);
            f8v r0 = rb_bias_init();
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks)
                r0 = mma_i8(frag_of(a0[ks >> 2], ks & 3u), bf[ks], r0);
            kpar_fold_128<true>(out0[j], r0, q0, asc[j]);
            f8v r1 = rb_bias_init();
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks)
                r1 = mma_i8(frag_of(a1[ks >> 2], ks & 3u), bf[ks], r1);
            kpar_fold_128<true>(out1[j], r1, q1, asc[j]);
        }
        return;
    }

    if constexpr (SB == 128u) {
        Stage8 abuf[2][2];
        r4d_u32x4 bq[2][4];
        r4d_u32x4 qbuf[2];
        float asbuf[2][NT];
        nemo_aload(abase0, kw_id, aoff, abuf[0]);
        qbuf[0] = nemo_saload(sabase0, kw_id, saoff);
        if constexpr (WAIT_CH::on) r4d_chain_wait_vec();
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            out0[j] = acc_zero();
            out1[j] = acc_zero();
        }
        bload(0u, kw_id, bq[0]);
        sbload(kw_id, asbuf[0]);
        nemo_aload(abase1, kw_id, aoff, abuf[1]);
        qbuf[1] = nemo_saload(sabase1, kw_id, saoff);

        auto step_g = [&](auto par_c, uint32_t g, uint32_t gn, bool has_next) {
            constexpr uint32_t P  = decltype(par_c)::value;
            constexpr uint32_t PN = P ^ 1u;
#pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
                const uint32_t bj  = (P * NT + j) & 1u;
                const uint32_t bjn = bj ^ 1u;
                if constexpr (NT > 1u) {
                    if (j + 1u < NT) bload(j + 1u, g, bq[bjn]);
                }
                i2v bf[8];
                kpar_unpack_b(bq[bj], h, bf);
                f8v r0 = rb_bias_init();
#pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks)
                    r0 = mma_i8(frag_of(abuf[0][ks >> 2], ks & 3u), bf[ks], r0);
                kpar_fold_128<false>(out0[j], r0, qbuf[0], asbuf[P][j]);
                if (has_next && j + 1u == NT) {
                    nemo_aload(abase0, gn, aoff, abuf[0]);
                    qbuf[0] = nemo_saload(sabase0, gn, saoff);
                    bload(0u, gn, bq[bjn]);
                    sbload(gn, asbuf[PN]);
                }
                f8v r1 = rb_bias_init();
#pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks)
                    r1 = mma_i8(frag_of(abuf[1][ks >> 2], ks & 3u), bf[ks], r1);
                kpar_fold_128<false>(out1[j], r1, qbuf[1], asbuf[P][j]);
                if (has_next && j + 1u == NT) {
                    nemo_aload(abase1, gn, aoff, abuf[1]);
                    qbuf[1] = nemo_saload(sabase1, gn, saoff);
                }
            }
        };

        uint32_t g = kw_id;
        while (g < ngrp) {
            const uint32_t g1 = g + KW;
            step_g(std::integral_constant<uint32_t, 0u>{}, g, g1, g1 < ngrp);
            if (g1 >= ngrp) break;
            const uint32_t g2 = g1 + KW;
            step_g(std::integral_constant<uint32_t, 1u>{}, g1, g2, g2 < ngrp);
            g = g2;
        }
        return;
    }

    /* SB == 256 (IQ8R): int32 accumulation over both 128-K halves, folded once per 256-K group.
     * In-place overwrite of ac0/ac1 after each half's final NT tile keeps VGPRs under 240 (6w/EU). */
    Stage8 ac0[2], ac1[2];
    r4d_u32x4 bq[2][4];
    r4d_u32x4 q0, q1;
    float asc[NT];
    nemo_aload(abase0, 2u * kw_id, aoff, ac0);
    q0 = nemo_saload(sabase0, kw_id, saoff);
    if constexpr (WAIT_CH::on) r4d_chain_wait_vec();
#pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
        out0[j] = acc_zero();
        out1[j] = acc_zero();
    }
    bload(0u, 2u * kw_id, bq[0]);
    sbload(kw_id, asc);
    nemo_aload(abase1, 2u * kw_id, aoff, ac1);
    q1 = nemo_saload(sabase1, kw_id, saoff);

    for (uint32_t g = kw_id; g < ngrp; g += KW) {
        const uint32_t gn     = g + KW;
        const bool     has_gn = (gn < ngrp);
        f8v raw0[NT], raw1[NT];
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            raw0[j] = acc_zero();
            raw1[j] = acc_zero();
        }
        r4d_u32x4 q0n = {}, q1n = {};
        float asn[NT];

#pragma unroll
        for (uint32_t h_u = 0u; h_u < 2u; ++h_u) {
            const uint32_t u          = 2u * g + h_u;
            const bool     has_next_u = (h_u == 0u) || has_gn;
            const uint32_t next_u     = (h_u == 0u) ? (u + 1u) : (2u * gn);
#pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
                const uint32_t bj  = j & 1u;
                const uint32_t bjn = bj ^ 1u;
                if constexpr (NT > 1u) {
                    if (j + 1u < NT) bload(j + 1u, u, bq[bjn]);
                }
                i2v bf[8];
                kpar_unpack_b(bq[bj], h, bf);
#pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks)
                    raw0[j] = mma_i8(frag_of(ac0[ks >> 2], ks & 3u), bf[ks], raw0[j]);
                if (has_next_u && j + 1u == NT) {
                    nemo_aload(abase0, next_u, aoff, ac0);
                    if (h_u == 1u) q0n = nemo_saload(sabase0, gn, saoff);
                }
#pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks)
                    raw1[j] = mma_i8(frag_of(ac1[ks >> 2], ks & 3u), bf[ks], raw1[j]);
                if (has_next_u && j + 1u == NT) {
                    nemo_aload(abase1, next_u, aoff, ac1);
                    bload(0u, next_u, bq[bjn]);
                    if (h_u == 1u) {
                        q1n = nemo_saload(sabase1, gn, saoff);
                        sbload(gn, asn);
                    }
                }
            }
            if constexpr (NT == 1u) {
                if (has_next_u) {
#pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) bq[0][p] = bq[1][p];
                }
            }
        }
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            kpar_fold_256(out0[j], raw0[j], q0, asc[j]);
            kpar_fold_256(out1[j], raw1[j], q1, asc[j]);
        }
        if (has_gn) {
            q0 = q0n;
            q1 = q1n;
#pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) asc[j] = asn[j];
        }
    }
}

/* Single 16-row tile accumulation (remainder tiles of CU-multiple 64/128-WG grids). */
template <uint32_t KW, uint32_t NT, uint32_t SB, bool SINGLE, class WAIT_CH = R4dUnchained>
__device__ __forceinline__ void nemo_kpar1_accum_sb(
    const uint8_t*  __restrict__ Ap,
    const uint16_t* __restrict__ Sa,
    const int8_t*   __restrict__ Bp,
    const float*    __restrict__ Sb,
    uint32_t cols, uint32_t M, uint32_t b_ld, uint32_t sb_ld,
    uint32_t rt, uint32_t kw_id, uint32_t lane,
    f8v (&out)[NT])
{
    static_assert(SB == 128u || SB == 256u, "SB must be 128 or 256");
    static_assert(!SINGLE || SB == 128u, "SINGLE specialized for SB == 128");
    const uint32_t ngrp   = cols / SB;
    const uint32_t ksuper = cols / kSuperK;
    const uint32_t col    = frag_c(lane);
    const uint32_t h      = lane >> 4;
    const uint32_t aoff   = lane * kLaneBytes;
    const uint32_t saoff  = acc_row(lane) * (uint32_t)sizeof(uint16_t);

    uint32_t xoff[NT];
    uint32_t xsoff[NT];
#pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
        const uint32_t tok = min(j * 16u + col, M - 1u);
        xoff[j]  = tok * b_ld + h * 16u;
        xsoff[j] = tok * sb_ld;
    }

    const uint32_t u_rt   = __builtin_amdgcn_readfirstlane(rt);
    const uint8_t*  const abase  = Ap + (size_t)u_rt * ksuper * kTileBytes;
    const uint16_t* const sabase = Sa + (size_t)u_rt * ngrp * 16u;

    auto bload = [&](uint32_t j, uint32_t u, r4d_u32x4 (&b)[4]) {
        const uint8_t* const base = (const uint8_t*)Bp + (size_t)u * kBlock128;
#pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const u32x4_a8 ld = *(const u32x4_a8*)(base + xoff[j] + p * 32u);
            b[p] = r4d_u32x4{ ld[0], ld[1], ld[2], ld[3] };
        }
    };
    auto sbload = [&](uint32_t g, float (&as)[NT]) {
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j)
            as[j] = Sb[(size_t)xsoff[j] + g];
    };

    if constexpr (SINGLE) {
        constexpr uint32_t kBQ = (NT > 1u) ? 2u : 1u;
        Stage8 a0[2];
        r4d_u32x4 bq[kBQ][4];
        float asc[NT];
        nemo_aload(abase, kw_id, aoff, a0);
        const r4d_u32x4 q0 = nemo_saload(sabase, kw_id, saoff);
        if constexpr (WAIT_CH::on) r4d_chain_wait_vec();
        bload(0u, kw_id, bq[0]);
        sbload(kw_id, asc);
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            if constexpr (NT > 1u) {
                if (j + 1u < NT) bload(j + 1u, kw_id, bq[(j + 1u) & 1u]);
            }
            i2v bf[8];
            kpar_unpack_b(bq[j & 1u], h, bf);
            f8v r0 = rb_bias_init();
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks)
                r0 = mma_i8(frag_of(a0[ks >> 2], ks & 3u), bf[ks], r0);
            kpar_fold_128<true>(out[j], r0, q0, asc[j]);
        }
        return;
    }

    constexpr uint32_t kUG = SB / kBlock128;
    Stage8 ac[2];
    r4d_u32x4 bq[2][4];
    r4d_u32x4 qc;
    float asc[NT];
    nemo_aload(abase, kw_id * kUG, aoff, ac);
    qc = nemo_saload(sabase, kw_id, saoff);
    if constexpr (WAIT_CH::on) r4d_chain_wait_vec();
#pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) out[j] = acc_zero();
    bload(0u, kw_id * kUG, bq[0]);
    sbload(kw_id, asc);

    for (uint32_t g = kw_id; g < ngrp; g += KW) {
        const uint32_t gn     = g + KW;
        const bool     has_gn = (gn < ngrp);
        f8v raw[NT];
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j)
            raw[j] = (SB == 128u) ? rb_bias_init() : acc_zero();
        r4d_u32x4 qn = {};
        float asn[NT];

#pragma unroll
        for (uint32_t h_u = 0u; h_u < kUG; ++h_u) {
            const uint32_t u          = g * kUG + h_u;
            const bool     has_next_u = (h_u + 1u < kUG) || has_gn;
            const uint32_t next_u     = (h_u + 1u < kUG) ? (u + 1u) : (gn * kUG);
#pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
                const uint32_t bj  = j & 1u;
                const uint32_t bjn = bj ^ 1u;
                if constexpr (NT > 1u) {
                    if (j + 1u < NT) bload(j + 1u, u, bq[bjn]);
                }
                i2v bf[8];
                kpar_unpack_b(bq[bj], h, bf);
#pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks)
                    raw[j] = mma_i8(frag_of(ac[ks >> 2], ks & 3u), bf[ks], raw[j]);
                if (has_next_u && j + 1u == NT) {
                    nemo_aload(abase, next_u, aoff, ac);
                    bload(0u, next_u, bq[bjn]);
                    if (h_u + 1u == kUG) {
                        qn = nemo_saload(sabase, gn, saoff);
                        sbload(gn, asn);
                    }
                }
            }
            if constexpr (NT == 1u) {
                if (has_next_u) {
#pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) bq[0][p] = bq[1][p];
                }
            }
        }
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            if constexpr (SB == 128u) kpar_fold_128<false>(out[j], raw[j], qc, asc[j]);
            else                      kpar_fold_256(out[j], raw[j], qc, asc[j]);
        }
        if (has_gn) {
            qc = qn;
#pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) asc[j] = asn[j];
        }
    }
}

template <uint32_t KW, uint32_t NT>
__device__ __forceinline__ void nemo_reduce_store_pair(
    float4 (&s_red)[KW - 1u][2][2][kWave],
    const f8v (&out0)[NT], const f8v (&out1)[NT],
    uint16_t* __restrict__ C, uint32_t rows, uint32_t M,
    uint32_t rt0, uint32_t wave, uint32_t lane, bool tail_barrier)
{
    const uint32_t col    = frag_c(lane);
    const uint32_t r0base = rt0 * 16u + acc_row(lane);
#pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
        if (wave != 0u) {
            s_red[wave - 1u][0][0][lane] =
                make_float4(out0[j][0], out0[j][1], out0[j][2], out0[j][3]);
            s_red[wave - 1u][0][1][lane] =
                make_float4(out0[j][4], out0[j][5], out0[j][6], out0[j][7]);
        }
        if (wave != 1u) {
            const uint32_t slot = (wave == 0u) ? 0u : (wave - 1u);
            s_red[slot][1][0][lane] =
                make_float4(out1[j][0], out1[j][1], out1[j][2], out1[j][3]);
            s_red[slot][1][1][lane] =
                make_float4(out1[j][4], out1[j][5], out1[j][6], out1[j][7]);
        }
        lds_barrier();

        if (wave < 2u) {
            const f8v mine = (wave == 0u) ? out0[j] : out1[j];
            float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t w = 0u; w < KW; ++w) {
                float4 v0, v1;
                if (w == wave) {
                    v0 = make_float4(mine[0], mine[1], mine[2], mine[3]);
                    v1 = make_float4(mine[4], mine[5], mine[6], mine[7]);
                } else {
                    const uint32_t slot = (w < wave) ? w : (w - 1u);
                    v0 = s_red[slot][wave][0][lane];
                    v1 = s_red[slot][wave][1][lane];
                }
                a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
                a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
            }
            const uint32_t tok = j * 16u + col;
            if (tok < M) {
                const uint32_t coff = tok * rows + r0base + wave * 16u;
                *(uint4*)(C + coff) =
                    make_uint4(bf16x2_rne(a0.x, a0.y), bf16x2_rne(a0.z, a0.w),
                               bf16x2_rne(a1.x, a1.y), bf16x2_rne(a1.z, a1.w));
            }
        }
        if (j + 1u < NT || tail_barrier) lds_barrier();
    }
}

template <uint32_t KW, uint32_t NT>
__device__ __forceinline__ void nemo_reduce_store_one(
    float4 (&s_red)[KW - 1u][2][2][kWave],
    const f8v (&out0)[NT],
    uint16_t* __restrict__ C, uint32_t rows, uint32_t M,
    uint32_t rt, uint32_t wave, uint32_t lane, bool tail_barrier)
{
    const uint32_t col    = frag_c(lane);
    const uint32_t r0base = rt * 16u + acc_row(lane);
#pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
        if (wave != 0u) {
            s_red[wave - 1u][0][0][lane] =
                make_float4(out0[j][0], out0[j][1], out0[j][2], out0[j][3]);
            s_red[wave - 1u][0][1][lane] =
                make_float4(out0[j][4], out0[j][5], out0[j][6], out0[j][7]);
        }
        lds_barrier();

        if (wave == 0u) {
            float4 a0 = make_float4(0.0f + out0[j][0], 0.0f + out0[j][1],
                                    0.0f + out0[j][2], 0.0f + out0[j][3]);
            float4 a1 = make_float4(0.0f + out0[j][4], 0.0f + out0[j][5],
                                    0.0f + out0[j][6], 0.0f + out0[j][7]);
#pragma unroll
            for (uint32_t w = 1u; w < KW; ++w) {
                const float4 v0 = s_red[w - 1u][0][0][lane];
                const float4 v1 = s_red[w - 1u][0][1][lane];
                a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
                a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
            }
            const uint32_t tok = j * 16u + col;
            if (tok < M) {
                const uint32_t coff = tok * rows + r0base;
                *(uint4*)(C + coff) =
                    make_uint4(bf16x2_rne(a0.x, a0.y), bf16x2_rne(a0.z, a0.w),
                               bf16x2_rne(a1.x, a1.y), bf16x2_rne(a1.z, a1.w));
            }
        }
        if (j + 1u < NT || tail_barrier) lds_barrier();
    }
}

/* CU-multiple paired+tail K-parallel kernel (grid = 64 or 128, waves <= 384, SB in {128, 256}). */
template <uint32_t KW, uint32_t NT, uint32_t SB, bool SINGLE, bool PRELOAD, class CH>
__global__ __launch_bounds__(KW * kWave) __attribute__((amdgpu_waves_per_eu(6, 6)))
void nemo_gemm_i8_kpar2_dyn_kernel(
    const uint8_t*  __restrict__ Ap,
    const uint16_t* __restrict__ Sa,
    const int8_t*   __restrict__ Bp,
    const float*    __restrict__ Sb,
    uint16_t*       __restrict__ C,
    uint32_t n_rows, uint32_t c_ld, uint32_t cols, uint32_t M,
    uint32_t b_ld, uint32_t sb_ld)
{
    static_assert(KW == 2u || KW == 3u || KW == 4u || KW == 6u, "KW must be 2, 3, 4, or 6");
    static_assert(!PRELOAD || CH::on, "PRELOAD requires chained launch");
    if constexpr (CH::on) {
        if constexpr (PRELOAD) NEMO_CHAIN_PREWAIT_FLUSH();
        else                   r4d_chain_wait_vec();
    }

    uint32_t bx      = blockIdx.x;
    uint32_t grid_n  = gridDim.x;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+s"(bx), "+s"(grid_n));
#endif
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & (kWave - 1u);
    const uint32_t wave    = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t n_tiles = n_rows >> 4;
    const uint32_t q_pairs = n_tiles / (2u * grid_n);
    const uint32_t base    = q_pairs * 2u * grid_n;
    const uint32_t rem     = n_tiles - base;
    const uint32_t rem_p   = (rem > grid_n) ? (rem - grid_n) : 0u;
    const bool     has_rem = (rem > grid_n) || (bx < rem);

    __shared__ float4 s_red[KW - 1u][2][2][kWave];

    if constexpr (PRELOAD && CH::on) {
        const bool first_is_pair = (q_pairs > 0u) || (rem > grid_n && bx < rem_p);
        const bool first_is_one  = (q_pairs == 0u) &&
                                   ((rem > grid_n && bx >= rem_p) || (rem <= grid_n && bx < rem));
        if (first_is_pair) {
            const uint32_t rt0 = bx * 2u;
            f8v out0[NT], out1[NT];
            nemo_kpar2_accum_sb<KW, NT, SB, SINGLE, CH>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                        rt0, wave, lane, out0, out1);
            const bool more = (q_pairs > 1u) || (q_pairs > 0u && has_rem);
            nemo_reduce_store_pair<KW, NT>(s_red, out0, out1, C, c_ld, M, rt0, wave, lane, more);
        } else if (first_is_one) {
            const uint32_t rt = rem_p + bx;
            f8v out0[NT];
            nemo_kpar1_accum_sb<KW, NT, SB, SINGLE, CH>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                        rt, wave, lane, out0);
            nemo_reduce_store_one<KW, NT>(s_red, out0, C, c_ld, M, rt, wave, lane, false);
        } else {
            r4d_chain_wait_vec();
        }

        if (q_pairs > 0u) {
            for (uint32_t pi = 1u; pi < q_pairs; ++pi) {
                const uint32_t rt0 = (pi * grid_n + bx) * 2u;
                f8v out0[NT], out1[NT];
                nemo_kpar2_accum_sb<KW, NT, SB, SINGLE>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                        rt0, wave, lane, out0, out1);
                const bool more = (pi + 1u < q_pairs) || has_rem;
                nemo_reduce_store_pair<KW, NT>(s_red, out0, out1, C, c_ld, M, rt0, wave, lane, more);
            }
            if (rem > grid_n) {
                if (bx < rem_p) {
                    const uint32_t rt0 = base + bx * 2u;
                    f8v out0[NT], out1[NT];
                    nemo_kpar2_accum_sb<KW, NT, SB, SINGLE>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                            rt0, wave, lane, out0, out1);
                    nemo_reduce_store_pair<KW, NT>(s_red, out0, out1, C, c_ld, M, rt0, wave, lane, false);
                } else {
                    const uint32_t rt = base + rem_p + bx;
                    f8v out0[NT];
                    nemo_kpar1_accum_sb<KW, NT, SB, SINGLE>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                            rt, wave, lane, out0);
                    nemo_reduce_store_one<KW, NT>(s_red, out0, C, c_ld, M, rt, wave, lane, false);
                }
            } else if (bx < rem) {
                const uint32_t rt = base + bx;
                f8v out0[NT];
                nemo_kpar1_accum_sb<KW, NT, SB, SINGLE>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                        rt, wave, lane, out0);
                nemo_reduce_store_one<KW, NT>(s_red, out0, C, c_ld, M, rt, wave, lane, false);
            }
        }
    } else {
        for (uint32_t pi = 0u; pi < q_pairs; ++pi) {
            const uint32_t rt0 = (pi * grid_n + bx) * 2u;
            f8v out0[NT], out1[NT];
            nemo_kpar2_accum_sb<KW, NT, SB, SINGLE>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                    rt0, wave, lane, out0, out1);
            const bool more = (pi + 1u < q_pairs) || has_rem;
            nemo_reduce_store_pair<KW, NT>(s_red, out0, out1, C, c_ld, M, rt0, wave, lane, more);
        }

        if (rem > grid_n) {
            if (bx < rem_p) {
                const uint32_t rt0 = base + bx * 2u;
                f8v out0[NT], out1[NT];
                nemo_kpar2_accum_sb<KW, NT, SB, SINGLE>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                        rt0, wave, lane, out0, out1);
                nemo_reduce_store_pair<KW, NT>(s_red, out0, out1, C, c_ld, M, rt0, wave, lane, false);
            } else {
                const uint32_t rt = base + rem_p + bx;
                f8v out0[NT];
                nemo_kpar1_accum_sb<KW, NT, SB, SINGLE>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                        rt, wave, lane, out0);
                nemo_reduce_store_one<KW, NT>(s_red, out0, C, c_ld, M, rt, wave, lane, false);
            }
        } else if (bx < rem) {
            const uint32_t rt = base + bx;
            f8v out0[NT];
            nemo_kpar1_accum_sb<KW, NT, SB, SINGLE>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                    rt, wave, lane, out0);
            nemo_reduce_store_one<KW, NT>(s_red, out0, C, c_ld, M, rt, wave, lane, false);
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* =================================================== gemm_nt_q_relu2_had_i8g (M<=16) */

template <uint32_t KW>
__device__ __forceinline__ void nemo_reduce_relu2_pair(
    float4 (&s_red)[KW - 1u][2][2][kWave],
    const f8v& out0, const f8v& out1,
    uint16_t* __restrict__ H_grp, uint32_t h_col_off, uint32_t h_row_stride,
    uint16_t* __restrict__ Yb, uint32_t y_ld, bool yb_vec,
    uint32_t r0base, uint32_t M, uint32_t wave, uint32_t lane,
    float limit, float inv_limit, int round_clamp, bool tail_barrier)
{
    const uint32_t col = frag_c(lane);
    if (wave != 0u) {
        s_red[wave - 1u][0][0][lane] = make_float4(out0[0], out0[1], out0[2], out0[3]);
        s_red[wave - 1u][0][1][lane] = make_float4(out0[4], out0[5], out0[6], out0[7]);
    }
    if (wave != 1u) {
        const uint32_t slot = (wave == 0u) ? 0u : (wave - 1u);
        s_red[slot][1][0][lane] = make_float4(out1[0], out1[1], out1[2], out1[3]);
        s_red[slot][1][1][lane] = make_float4(out1[4], out1[5], out1[6], out1[7]);
    }
    lds_barrier();

    if (wave < 2u) {
        const uint32_t tok = col;
        if (tok < M) {
            const f8v mine = (wave == 0u) ? out0 : out1;
            float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t w = 0u; w < KW; ++w) {
                float4 v0, v1;
                if (w == wave) {
                    v0 = make_float4(mine[0], mine[1], mine[2], mine[3]);
                    v1 = make_float4(mine[4], mine[5], mine[6], mine[7]);
                } else {
                    const uint32_t slot = (w < wave) ? w : (w - 1u);
                    v0 = s_red[slot][wave][0][lane];
                    v1 = s_red[slot][wave][1][lane];
                }
                a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
                a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
            }
            const float xv[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
            uint32_t hi[8];
#pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                const float xf = __uint_as_float(bf16_hi_rne(xv[t]) & 0xFFFF0000u);
                hi[t] = (xf <= 0.0f) ? 0u
                                     : bf16_hi_rne_nan(nemo_i8_relu2c(xf, limit, inv_limit,
                                                                      round_clamp));
            }
            const uint4 v4 = make_uint4(bf16_pack_hi(hi[0], hi[1]), bf16_pack_hi(hi[2], hi[3]),
                                        bf16_pack_hi(hi[4], hi[5]), bf16_pack_hi(hi[6], hi[7]));
            *(uint4*)(H_grp + (size_t)tok * h_row_stride + h_col_off + wave * 16u) = v4;
            if (yb_vec) {
                *(uint4*)(Yb + (size_t)tok * y_ld + r0base + wave * 16u) = v4;
            } else if (Yb) {
                const uint32_t rbase = r0base + wave * 16u;
                const uint32_t w4[4] = { v4.x, v4.y, v4.z, v4.w };
#pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    Yb[(size_t)tok * y_ld + rbase + 2u * t]      = (uint16_t)(w4[t] & 0xFFFFu);
                    Yb[(size_t)tok * y_ld + rbase + 2u * t + 1u] = (uint16_t)(w4[t] >> 16);
                }
            }
        }
    }
    if (tail_barrier) lds_barrier();
}

template <uint32_t SUB>
__device__ __forceinline__ void nemo_fwht_quant_group(
    const uint16_t* __restrict__ h_grp,
    uint8_t* __restrict__ Q, float* __restrict__ S,
    uint32_t grp, uint32_t M, uint32_t q_ld, uint32_t s_ld,
    uint32_t wave, uint32_t kw, uint32_t lane)
{
    constexpr uint32_t kGWidth = 128u * SUB;
    const uint32_t j0 = grp * kGWidth;
    const uint32_t c0 = lane * 4u;
    for (uint32_t tok = wave; tok < M; tok += kw) {
        float v[SUB][4];
        float mx = 0.0f;
#pragma unroll
        for (uint32_t hh = 0u; hh < SUB; ++hh) {
            const uint2 r = *(const uint2*)(h_grp + (size_t)tok * kGWidth + hh * 128u + c0);
            v[hh][0] = __uint_as_float((r.x & 0xFFFFu) << 16);
            v[hh][1] = __uint_as_float(r.x & 0xFFFF0000u);
            v[hh][2] = __uint_as_float((r.y & 0xFFFFu) << 16);
            v[hh][3] = __uint_as_float(r.y & 0xFFFF0000u);
            r4d_fwht_wave<128>(v[hh], (int)lane);
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) mx = fmaxf(mx, fabsf(v[hh][k]));
        }
        mx = r4d_wave_max(mx);
        const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
        const float inv = 1.0f / sc;
        if (lane == 0u) S[(size_t)tok * s_ld + grp] = sc;
#pragma unroll
        for (uint32_t hh = 0u; hh < SUB; ++hh) {
            *(uint32_t*)(Q + (size_t)tok * q_ld + j0 + hh * 128u + c0) =
                q8_pack4<true>(v[hh][0], v[hh][1], v[hh][2], v[hh][3], inv);
        }
    }
}

/* N in {896, 1024, 1792, 2048}: 28/32/56/64 blocks x KW=4 (112..256 waves <= 384), 32 cols/block.
 * Decouples IN_SB (128 or 256 IQ8R input scale group) from OUT_SUB (1=g128, 2=g256 output). */
template <uint32_t IN_SB, uint32_t OUT_SUB, bool PRELOAD, class CH>
__global__ __launch_bounds__(4u * kWave) __attribute__((amdgpu_waves_per_eu(6, 6)))
void nemo_gemm_i8_kpar2_r2_n2048_kernel(
    const uint8_t*  __restrict__ Ap,
    const uint16_t* __restrict__ Sa,
    const int8_t*   __restrict__ Bp,
    const float*    __restrict__ Sb,
    uint16_t*       __restrict__ H,
    uint16_t*       __restrict__ Yb,
    uint8_t*        __restrict__ Q,
    float*          __restrict__ S,
    unsigned int*   __restrict__ ctr,
    uint32_t cols, uint32_t M,
    uint32_t b_ld, uint32_t sb_ld, uint32_t q_ld, uint32_t s_ld, uint32_t y_ld,
    float limit, float inv_limit, int round_clamp)
{
    constexpr uint32_t kKW    = 4u;
    constexpr uint32_t kOutSB = 128u * OUT_SUB;
    constexpr uint32_t kGB    = 4u * OUT_SUB; /* 4 blocks/group (g=128) or 8 blocks/group (g=256) */
    static_assert(!PRELOAD || CH::on, "PRELOAD requires chained launch");
    if constexpr (CH::on) {
        if constexpr (PRELOAD) NEMO_CHAIN_PREWAIT_FLUSH();
        else                   r4d_chain_wait_vec();
    }

    uint32_t bx   = blockIdx.x;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+s"(bx));
#endif
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t rt0  = bx * 2u;

    __shared__ __attribute__((aligned(16))) union {
        float4   red[kKW - 1u][2][2][kWave];
        unsigned last;
    } smem;

    using WaitCh = typename std::conditional<PRELOAD && CH::on, CH, R4dUnchained>::type;
    f8v out0[1], out1[1];
    nemo_kpar2_accum_sb<kKW, 1u, IN_SB, false, WaitCh>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                       rt0, wave, lane, out0, out1);

    const uint32_t grp    = (OUT_SUB == 1u) ? (bx >> 2) : (bx >> 3);
    const uint32_t sub    = bx & (kGB - 1u);
    const uint32_t r0base = rt0 * 16u + acc_row(lane);
    const uint32_t h_off  = sub * 32u + acc_row(lane);
    const bool     yb_vec = Yb && ((y_ld & 7u) == 0u) && ((((uintptr_t)Yb) & 15u) == 0u);
    uint16_t* const h_grp = H + (size_t)grp * M * kOutSB;

    nemo_reduce_relu2_pair<kKW>(smem.red, out0[0], out1[0], h_grp, h_off, kOutSB,
                                Yb, y_ld, yb_vec, r0base, M, wave, lane,
                                limit, inv_limit, round_clamp, false);

    if (wave < 2u) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#ifdef __HIP_DEVICE_COMPILE__
        asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
    }
    lds_barrier();
    if (tid == 0u) {
        const bool last =
            __hip_atomic_fetch_add(&ctr[grp * 64u], 1u, __ATOMIC_ACQ_REL,
                                   __HIP_MEMORY_SCOPE_AGENT) + 1u == kGB;
        if (last)
            __hip_atomic_store(&ctr[grp * 64u], 0u, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
        smem.last = last ? 1u : 0u;
    }
    lds_barrier();
    if (smem.last && wave < M) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        nemo_fwht_quant_group<OUT_SUB>(h_grp, Q, S, grp, M, q_ld, s_ld, wave, kKW, lane);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* N in {5632, 6144, 12288}, out_group = 128: 44/48 blocks x KW=6 (264/288 waves), zero atomics/scratch. */
template <uint32_t IN_SB, bool PRELOAD, class CH>
__global__ __launch_bounds__(6u * kWave) __attribute__((amdgpu_waves_per_eu(6, 6)))
void nemo_gemm_i8_kpar2_r2_n6144_g128_kernel(
    const uint8_t*  __restrict__ Ap,
    const uint16_t* __restrict__ Sa,
    const int8_t*   __restrict__ Bp,
    const float*    __restrict__ Sb,
    uint16_t*       __restrict__ Yb,
    uint8_t*        __restrict__ Q,
    float*          __restrict__ S,
    uint32_t n_128, uint32_t cols, uint32_t M,
    uint32_t b_ld, uint32_t sb_ld, uint32_t q_ld, uint32_t s_ld, uint32_t y_ld,
    float limit, float inv_limit, int round_clamp)
{
    constexpr uint32_t kKW = 6u;
    static_assert(!PRELOAD || CH::on, "PRELOAD requires chained launch");
    if constexpr (CH::on) {
        if constexpr (PRELOAD) NEMO_CHAIN_PREWAIT_FLUSH();
        else                   r4d_chain_wait_vec();
    }

    uint32_t bx     = blockIdx.x;
    uint32_t grid_n = gridDim.x;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+s"(bx), "+s"(grid_n));
#endif
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);

    __shared__ __align__(16) float4   s_red[kKW - 1u][2][2][kWave];
    __shared__ __align__(16) uint16_t s_h[16][128];

    const bool     yb_vec = Yb && ((y_ld & 7u) == 0u) && ((((uintptr_t)Yb) & 15u) == 0u);
    const uint32_t arow   = acc_row(lane);

    /* Pass 0 (g128 = bx): peels pi == 0 for Rule-1-safe pre-wait weight preload. */
    {
        const uint32_t rt_fst = bx * 8u;
        if constexpr (PRELOAD && CH::on) {
            {
                f8v out0[1], out1[1];
                nemo_kpar2_accum_sb<kKW, 1u, IN_SB, false, CH>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                               rt_fst, wave, lane, out0, out1);
                nemo_reduce_relu2_pair<kKW>(s_red, out0[0], out1[0], &s_h[0][0], arow, 128u,
                                            Yb, y_ld, yb_vec, rt_fst * 16u + arow, M, wave, lane,
                                            limit, inv_limit, round_clamp, true);
            }
#pragma unroll 1
            for (uint32_t pi = 1u; pi < 4u; ++pi) {
                const uint32_t rt0 = rt_fst + pi * 2u;
                f8v out0[1], out1[1];
                nemo_kpar2_accum_sb<kKW, 1u, IN_SB, false>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                           rt0, wave, lane, out0, out1);
                nemo_reduce_relu2_pair<kKW>(s_red, out0[0], out1[0], &s_h[0][0], pi * 32u + arow, 128u,
                                            Yb, y_ld, yb_vec, rt0 * 16u + arow, M, wave, lane,
                                            limit, inv_limit, round_clamp, true);
            }
        } else {
#pragma unroll 1
            for (uint32_t pi = 0u; pi < 4u; ++pi) {
                const uint32_t rt0 = rt_fst + pi * 2u;
                f8v out0[1], out1[1];
                nemo_kpar2_accum_sb<kKW, 1u, IN_SB, false>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                           rt0, wave, lane, out0, out1);
                nemo_reduce_relu2_pair<kKW>(s_red, out0[0], out1[0], &s_h[0][0], pi * 32u + arow, 128u,
                                            Yb, y_ld, yb_vec, rt0 * 16u + arow, M, wave, lane,
                                            limit, inv_limit, round_clamp, true);
            }
        }
        if (wave < M) {
            nemo_fwht_quant_group<1u>(&s_h[0][0], Q, S, bx, M, q_ld, s_ld, wave, kKW, lane);
        }
    }

    /* Extra passes for wide TP1 N=12288 (n_128=96 over 48 blocks -> 2 passes, 288 waves). */
    for (uint32_t g128 = bx + grid_n; g128 < n_128; g128 += grid_n) {
        lds_barrier();
        const uint32_t rt_fst = g128 * 8u;
#pragma unroll 1
        for (uint32_t pi = 0u; pi < 4u; ++pi) {
            const uint32_t rt0 = rt_fst + pi * 2u;
            f8v out0[1], out1[1];
            nemo_kpar2_accum_sb<kKW, 1u, IN_SB, false>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                       rt0, wave, lane, out0, out1);
            nemo_reduce_relu2_pair<kKW>(s_red, out0[0], out1[0], &s_h[0][0], pi * 32u + arow, 128u,
                                        Yb, y_ld, yb_vec, rt0 * 16u + arow, M, wave, lane,
                                        limit, inv_limit, round_clamp, true);
        }
        if (wave < M) {
            nemo_fwht_quant_group<1u>(&s_h[0][0], Q, S, g128, M, q_ld, s_ld, wave, kKW, lane);
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* N in {5632, 6144, 12288}, out_group = 256: 44/48 blocks x KW=6 (264/288 waves), 2 blocks/group. */
template <uint32_t IN_SB, bool PRELOAD, class CH>
__global__ __launch_bounds__(6u * kWave) __attribute__((amdgpu_waves_per_eu(6, 6)))
void nemo_gemm_i8_kpar2_r2_n6144_g256_kernel(
    const uint8_t*  __restrict__ Ap,
    const uint16_t* __restrict__ Sa,
    const int8_t*   __restrict__ Bp,
    const float*    __restrict__ Sb,
    uint16_t*       __restrict__ H,
    uint16_t*       __restrict__ Yb,
    uint8_t*        __restrict__ Q,
    float*          __restrict__ S,
    unsigned int*   __restrict__ ctr,
    uint32_t n_128, uint32_t cols, uint32_t M,
    uint32_t b_ld, uint32_t sb_ld, uint32_t q_ld, uint32_t s_ld, uint32_t y_ld,
    float limit, float inv_limit, int round_clamp)
{
    constexpr uint32_t kKW = 6u;
    static_assert(!PRELOAD || CH::on, "PRELOAD requires chained launch");
    if constexpr (CH::on) {
        if constexpr (PRELOAD) NEMO_CHAIN_PREWAIT_FLUSH();
        else                   r4d_chain_wait_vec();
    }

    uint32_t bx     = blockIdx.x;
    uint32_t grid_n = gridDim.x;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+s"(bx), "+s"(grid_n));
#endif
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & (kWave - 1u);
    const uint32_t wave   = __builtin_amdgcn_readfirstlane(tid >> 5);

    __shared__ __attribute__((aligned(16))) union {
        float4   red[kKW - 1u][2][2][kWave];
        unsigned last;
    } smem;

    const bool     yb_vec = Yb && ((y_ld & 7u) == 0u) && ((((uintptr_t)Yb) & 15u) == 0u);
    const uint32_t arow   = acc_row(lane);

    auto finish_g256 = [&](uint32_t grp, uint16_t* h_grp) __attribute__((always_inline)) {
        if (wave < 2u) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#ifdef __HIP_DEVICE_COMPILE__
            asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
        }
        lds_barrier();
        if (tid == 0u) {
            const bool last =
                __hip_atomic_fetch_add(&ctr[grp * 64u], 1u, __ATOMIC_ACQ_REL,
                                       __HIP_MEMORY_SCOPE_AGENT) + 1u == 2u;
            if (last)
                __hip_atomic_store(&ctr[grp * 64u], 0u, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
            smem.last = last ? 1u : 0u;
        }
        lds_barrier();
        if (smem.last && wave < M) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            nemo_fwht_quant_group<2u>(h_grp, Q, S, grp, M, q_ld, s_ld, wave, kKW, lane);
        }
    };

    /* Pass 0 (g128 = bx): peels pi == 0 for Rule-1-safe pre-wait weight preload. */
    {
        const uint32_t rt_fst = bx * 8u;
        const uint32_t grp    = bx >> 1;
        const uint32_t sub    = bx & 1u;
        uint16_t* const h_grp = H + (size_t)grp * M * 256u;
        if constexpr (PRELOAD && CH::on) {
            {
                f8v out0[1], out1[1];
                nemo_kpar2_accum_sb<kKW, 1u, IN_SB, false, CH>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                               rt_fst, wave, lane, out0, out1);
                nemo_reduce_relu2_pair<kKW>(smem.red, out0[0], out1[0],
                                            h_grp, sub * 128u + arow, 256u,
                                            Yb, y_ld, yb_vec, rt_fst * 16u + arow, M, wave, lane,
                                            limit, inv_limit, round_clamp, true);
            }
#pragma unroll 1
            for (uint32_t pi = 1u; pi < 4u; ++pi) {
                const uint32_t rt0 = rt_fst + pi * 2u;
                f8v out0[1], out1[1];
                nemo_kpar2_accum_sb<kKW, 1u, IN_SB, false>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                           rt0, wave, lane, out0, out1);
                nemo_reduce_relu2_pair<kKW>(smem.red, out0[0], out1[0],
                                            h_grp, sub * 128u + pi * 32u + arow, 256u,
                                            Yb, y_ld, yb_vec, rt0 * 16u + arow, M, wave, lane,
                                            limit, inv_limit, round_clamp, pi < 3u);
            }
        } else {
#pragma unroll 1
            for (uint32_t pi = 0u; pi < 4u; ++pi) {
                const uint32_t rt0 = rt_fst + pi * 2u;
                f8v out0[1], out1[1];
                nemo_kpar2_accum_sb<kKW, 1u, IN_SB, false>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                           rt0, wave, lane, out0, out1);
                nemo_reduce_relu2_pair<kKW>(smem.red, out0[0], out1[0],
                                            h_grp, sub * 128u + pi * 32u + arow, 256u,
                                            Yb, y_ld, yb_vec, rt0 * 16u + arow, M, wave, lane,
                                            limit, inv_limit, round_clamp, pi < 3u);
            }
        }
        finish_g256(grp, h_grp);
    }

    /* Extra passes for wide TP1 N=12288 (groups 24..47 disjoint from pass 0 groups 0..23). */
    for (uint32_t g128 = bx + grid_n; g128 < n_128; g128 += grid_n) {
        lds_barrier();
        const uint32_t rt_fst = g128 * 8u;
        const uint32_t grp    = g128 >> 1;
        const uint32_t sub    = g128 & 1u;
        uint16_t* const h_grp = H + (size_t)grp * M * 256u;
#pragma unroll 1
        for (uint32_t pi = 0u; pi < 4u; ++pi) {
            const uint32_t rt0 = rt_fst + pi * 2u;
            f8v out0[1], out1[1];
            nemo_kpar2_accum_sb<kKW, 1u, IN_SB, false>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                       rt0, wave, lane, out0, out1);
            nemo_reduce_relu2_pair<kKW>(smem.red, out0[0], out1[0],
                                        h_grp, sub * 128u + pi * 32u + arow, 256u,
                                        Yb, y_ld, yb_vec, rt0 * 16u + arow, M, wave, lane,
                                        limit, inv_limit, round_clamp, pi < 3u);
        }
        finish_g256(grp, h_grp);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* 64-col/block KW=6 kernel for N in {2816, 3072, 4096} (44/48/64 blocks x 6 waves <= 384):
 * out_g=128 uses 2 blocks/group (kGB=2); out_g=256 uses 4 blocks/group (kGB=4). */
template <uint32_t IN_SB, uint32_t OUT_SUB, bool PRELOAD, class CH>
__global__ __launch_bounds__(6u * kWave) __attribute__((amdgpu_waves_per_eu(6, 6)))
void nemo_gemm_i8_kpar2_r2_p2_kernel(
    const uint8_t*  __restrict__ Ap,
    const uint16_t* __restrict__ Sa,
    const int8_t*   __restrict__ Bp,
    const float*    __restrict__ Sb,
    uint16_t*       __restrict__ H,
    uint16_t*       __restrict__ Yb,
    uint8_t*        __restrict__ Q,
    float*          __restrict__ S,
    unsigned int*   __restrict__ ctr,
    uint32_t cols, uint32_t M,
    uint32_t b_ld, uint32_t sb_ld, uint32_t q_ld, uint32_t s_ld, uint32_t y_ld,
    float limit, float inv_limit, int round_clamp)
{
    constexpr uint32_t kKW    = 6u;
    constexpr uint32_t kOutSB = 128u * OUT_SUB;
    constexpr uint32_t kGB    = 2u * OUT_SUB;
    static_assert(!PRELOAD || CH::on, "PRELOAD requires chained launch");
    if constexpr (CH::on) {
        if constexpr (PRELOAD) NEMO_CHAIN_PREWAIT_FLUSH();
        else                   r4d_chain_wait_vec();
    }

    uint32_t bx     = blockIdx.x;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+s"(bx));
#endif
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & (kWave - 1u);
    const uint32_t wave   = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t rt_fst = bx * 4u;

    __shared__ __attribute__((aligned(16))) union {
        float4   red[kKW - 1u][2][2][kWave];
        unsigned last;
    } smem;

    const uint32_t grp    = (OUT_SUB == 1u) ? (bx >> 1) : (bx >> 2);
    const uint32_t sub    = bx & (kGB - 1u);
    const bool     yb_vec = Yb && ((y_ld & 7u) == 0u) && ((((uintptr_t)Yb) & 15u) == 0u);
    const uint32_t arow   = acc_row(lane);
    uint16_t* const h_grp = H + (size_t)grp * M * kOutSB;
    if constexpr (PRELOAD && CH::on) {
        {
            f8v out0[1], out1[1];
            nemo_kpar2_accum_sb<kKW, 1u, IN_SB, false, CH>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                           rt_fst, wave, lane, out0, out1);
            nemo_reduce_relu2_pair<kKW>(smem.red, out0[0], out1[0],
                                        h_grp, sub * 64u + arow, kOutSB,
                                        Yb, y_ld, yb_vec, rt_fst * 16u + arow, M, wave, lane,
                                        limit, inv_limit, round_clamp, true);
        }
        {
            const uint32_t rt0 = rt_fst + 2u;
            f8v out0[1], out1[1];
            nemo_kpar2_accum_sb<kKW, 1u, IN_SB, false>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                       rt0, wave, lane, out0, out1);
            nemo_reduce_relu2_pair<kKW>(smem.red, out0[0], out1[0],
                                        h_grp, sub * 64u + 32u + arow, kOutSB,
                                        Yb, y_ld, yb_vec, rt0 * 16u + arow, M, wave, lane,
                                        limit, inv_limit, round_clamp, false);
        }
    } else {
#pragma unroll 1
        for (uint32_t pi = 0u; pi < 2u; ++pi) {
            const uint32_t rt0 = rt_fst + pi * 2u;
            f8v out0[1], out1[1];
            nemo_kpar2_accum_sb<kKW, 1u, IN_SB, false>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                                       rt0, wave, lane, out0, out1);
            nemo_reduce_relu2_pair<kKW>(smem.red, out0[0], out1[0],
                                        h_grp, sub * 64u + pi * 32u + arow, kOutSB,
                                        Yb, y_ld, yb_vec, rt0 * 16u + arow, M, wave, lane,
                                        limit, inv_limit, round_clamp, pi < 1u);
        }
    }

    if (wave < 2u) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#ifdef __HIP_DEVICE_COMPILE__
        asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
    }
    lds_barrier();
    if (tid == 0u) {
        const bool last =
            __hip_atomic_fetch_add(&ctr[grp * 64u], 1u, __ATOMIC_ACQ_REL,
                                   __HIP_MEMORY_SCOPE_AGENT) + 1u == kGB;
        if (last)
            __hip_atomic_store(&ctr[grp * 64u], 0u, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
        smem.last = last ? 1u : 0u;
    }
    lds_barrier();
    if (smem.last && wave < M) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        nemo_fwht_quant_group<OUT_SUB>(h_grp, Q, S, grp, M, q_ld, s_ld, wave, kKW, lane);
    }

    if constexpr (CH::on) r4d_chain_done();
}

bool i8_chain_unbounded() {
    const char* e = std::getenv("RADIANCE_CHAIN_UNBOUNDED");
    return !(e && e[0] == '0' && !e[1]);
}

int env_kpar2_blocks() {
    const char* e = std::getenv("RADIANCE_NEMO_KPAR2_BLOCKS");
    if (!e || !*e) return 0;
    const int n = std::atoi(e);
    return (n == 64 || n == 128) ? n : 0;
}

int env_kpar2_kw() {
    const char* e = std::getenv("RADIANCE_NEMO_KPAR2_KW");
    if (!e || !*e) return 0;
    const int k = std::atoi(e);
    return (k == 2 || k == 3 || k == 4 || k == 6) ? k : 0;
}

bool env_kpar2_preload() {
    const char* e = std::getenv("RADIANCE_NEMO_I8KPAR2_PRELOAD");
    return !(e && e[0] == '0' && !e[1]);
}

int nemo_kpar2_pick_local(long long N, long long K, long long group,
                          int allow_ext, int allow_iq8r, int blocks_pref,
                          int* out_np, int* out_kw, int* out_grid) {
    if (r4d_nemo_i8_kpar2_pick_flash(N, K, group, allow_ext, allow_iq8r, blocks_pref,
                                     out_np, out_kw, out_grid)) {
        if (out_grid && *out_grid > (int)(N / 16)) *out_grid = (int)(N / 16);
        return 1;
    }
    if (group != 128 && group != 256) return 0;
    if (group == 128 && !allow_ext) return 0;
    if (group == 256 && !allow_iq8r) return 0;
    if (N == 512 || (N == 768 && group == 256)) {
        const long long kmin = (group == 128) ? 384 : 1024;
        if (K < kmin || K > 12288 || (K % group) != 0) return 0;
        const long long ngrp = K / group;
        const int grid = (int)(N / 16); /* 32 (N=512) or 48 (N=768), zero idle blocks */
        const int kw   = (ngrp == 22) ? 2 : (((ngrp % 6) == 0) ? 6 : (((ngrp % 4) == 0) ? 4 : 3));
        if ((!i8_chain_unbounded() && grid * kw > 384) || ngrp < (long long)kw) return 0;
        if (out_np)   *out_np   = 1;
        if (out_kw)   *out_kw   = kw;
        if (out_grid) *out_grid = grid;
        return 1;
    }
    return 0;
}

}  /* namespace */

extern "C" int r4d_rad_nemo_gemm_i8a8_kpar2(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return R4D_NO(RAD_E_INVAL);
    const long long w_rb = r4d_geti_or(a, "w_rb", 0);
    if (r4d_geti_or(a, "pb1", 0) > 0 || r4d_geti_or(a, "pb2", 0) > 0 ||
        (w_rb != 0 && w_rb != 1))
        return R4D_NO(RAD_E_UNSUPPORTED);

    const RadTensor* at = r4d_opt(a, 0);
    const RadTensor* as = r4d_opt(a, 1);
    const RadTensor* wt = r4d_opt(a, 2);
    const RadTensor* ws = r4d_opt(a, 3);
    const RadTensor* yt = r4d_opt(a, 4);
    if (!at || !as || !wt || !ws || !yt ||
        !at->data || !as->data || !wt->data || !ws->data || !yt->data)
        return R4D_NO(RAD_E_INVAL);
    if (at->dtype != RAD_I8 || as->dtype != RAD_F32 ||
        wt->dtype != RAD_I8 || ws->dtype != RAD_BF16 || yt->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);

    const char* dt = r4d_gets(a, "dtype");
    if (dt && std::strcmp(dt, "i8a8h") != 0) return R4D_NO(RAD_E_UNSUPPORTED);
    const long long grp = r4d_geti_or(a, "group", 128);
    if (grp != 128 && grp != 256) return R4D_NO(RAD_E_SHAPE);

    if (wt->rank != 2 || ws->rank != 2) return R4D_NO(RAD_E_SHAPE);
    const long long N = r4d_geti_or(a, "N", (long long)wt->shape[0]);
    const long long K = r4d_geti_or(a, "K", (long long)wt->shape[1]);
    static const bool allow_ext = [] {
        const char* e = std::getenv("RADIANCE_NEMO_I8KPAR2_EXT");
        return !(e && e[0] == '0' && !e[1]);
    }();
    const char* e_iq8r = std::getenv("RADIANCE_NEMO_I8KPAR2_IQ8R");
    const bool allow_iq8r = !(e_iq8r && e_iq8r[0] == '0' && !e_iq8r[1]);
    int np = 0, kw = 0, grid_n = 0;
    if (!nemo_kpar2_pick_local(N, K, grp, allow_ext ? 1 : 0, allow_iq8r ? 1 : 0,
                               env_kpar2_blocks(), &np, &kw, &grid_n) ||
        (long long)wt->shape[0] != N || (long long)wt->shape[1] != K)
        return R4D_NO(RAD_E_SHAPE);
    (void)np;
    const long long nkb = K / grp;
    if ((long long)ws->shape[0] != N ||
        ((long long)ws->shape[1] != nkb && (long long)ws->shape[1] != K))
        return R4D_NO(RAD_E_SHAPE);

    long long ar = 0, asr = 0, yr = 0;
    const long long ap  = r4d_rows_pitch_ge(at, K, &ar);
    const long long asp = r4d_rows_pitch_ge(as, nkb, &asr);
    const long long yp  = r4d_rows_pitch_ge(yt, N, &yr);
    if (ap < K || asp < nkb || yp < N || ap > 0xffffffffLL || asp > 0xffffffffLL ||
        yp > 0xffffffffLL || ar < 1 || asr < 1 || yr < 1)
        return R4D_NO(RAD_E_STRIDE);

    const long long M = std::min<long long>(yr, r4d_geti_or(a, "M", yr));
    if (M < 1 || M > 32 || ar < M || asr < M) return R4D_NO(RAD_E_SHAPE);
    const bool tall_ok = (grp == 128) &&
                         ((N == 3072 && (K == 384 || K == 768)) ||
                          (N == 5632 && (K == 384 || K == 640)));
    if (M > 16 && !tall_ok) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(at->data, 8) || (ap & 7) || !r4d_aligned(wt->data, 16) ||
        !r4d_aligned(ws->data, 16) || !r4d_aligned(yt->data, 16) || (yp & 7))
        return R4D_NO(RAD_E_ALIGN);

    static const bool allow_chain = [] {
        const char* e = std::getenv("RADIANCE_NEMO_I8KPAR2_CHAIN");
        return !(e && e[0] == '0' && !e[1]);
    }();
    const uint32_t nt   = (M <= 16) ? 1u : 2u;
    const int kw_env    = env_kpar2_kw();
    if (kw_env > 0 && nkb >= (long long)kw_env &&
        (i8_chain_unbounded() || (long long)grid_n * kw_env <= 384) &&
        (nt == 1u || kw_env == 3 || kw_env == 6)) {
        kw = kw_env;
    }
    const bool ch       = allow_chain && (r4d_geti_or(a, "chain", 0) != 0) &&
                          (i8_chain_unbounded() || (long long)grid_n * kw <= 384);
    const bool preload  = ch && env_kpar2_preload();
    const bool is_sgl   = (grp == 128) && (K / grp == (long long)kw);
    const dim3 grid((uint32_t)grid_n);
    const dim3 blk((uint32_t)kw * kWave);
    const hipStream_t st = (hipStream_t)stream;

#define NEMO_I8D_EMIT(KW_, NT_, SB_, SG_, PRE_, CH_)                                             \
    R4D_EMIT(st, (nemo_gemm_i8_kpar2_dyn_kernel<KW_, NT_, SB_, SG_, PRE_, CH_>), grid, blk, 0,   \
             (const uint8_t*)wt->data, (const uint16_t*)ws->data,                                \
             (const int8_t*)at->data, (const float*)as->data, (uint16_t*)yt->data,               \
             (uint32_t)N, (uint32_t)yp, (uint32_t)K, (uint32_t)M, (uint32_t)ap, (uint32_t)asp)
#define NEMO_I8D_DISP(KW_, NT_, SB_, SG_)                                                        \
    (ch ? (preload ? NEMO_I8D_EMIT(KW_, NT_, SB_, SG_, true,  r4dchain)                          \
                   : NEMO_I8D_EMIT(KW_, NT_, SB_, SG_, false, r4dchain))                         \
        : NEMO_I8D_EMIT(KW_, NT_, SB_, SG_, false, R4dUnchained))
#define NEMO_I8D_NT1(KW_, SB_, SG_)                                                              \
    do {                                                                                         \
        if (nt != 1u) return R4D_NO(RAD_E_SHAPE);                                                \
        return NEMO_I8D_DISP(KW_, 1u, SB_, SG_);                                                 \
    } while (0)
#define NEMO_I8D_NT(KW_, SB_, SG_)                                                               \
    do {                                                                                         \
        if (nt == 1u) return NEMO_I8D_DISP(KW_, 1u, SB_, SG_);                                   \
        return NEMO_I8D_DISP(KW_, 2u, SB_, SG_);                                                 \
    } while (0)

    if (grp == 256) {
        if (kw == 6) NEMO_I8D_NT1(6u, 256u, false);
        if (kw == 4) NEMO_I8D_NT1(4u, 256u, false);
        if (kw == 2) NEMO_I8D_NT1(2u, 256u, false);
        NEMO_I8D_NT1(3u, 256u, false);
    }
    if (is_sgl) {
        if (kw == 6) NEMO_I8D_NT(6u, 128u, true);
        if (kw == 3) NEMO_I8D_NT(3u, 128u, true);
    }
    if (kw == 6) NEMO_I8D_NT(6u, 128u, false);
    if (kw == 4) NEMO_I8D_NT1(4u, 128u, false);
    if (kw == 2) NEMO_I8D_NT1(2u, 128u, false);
    NEMO_I8D_NT(3u, 128u, false);
#undef NEMO_I8D_NT
#undef NEMO_I8D_NT1
#undef NEMO_I8D_DISP
#undef NEMO_I8D_EMIT
}

extern "C" int r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_init(const RadParam* /*p*/, int /*n_p*/,
                                                         int /*rank*/, int /*world_size*/,
                                                         void** out_inst) {
    if (!out_inst) return RAD_E_INVAL;
    auto* inst = new (std::nothrow) Relu2CtrInst();
    if (!inst) return RAD_E_NOMEM;
    if (hipMalloc(&inst->ctr, (size_t)kR2MaxCtr * sizeof(unsigned int)) != hipSuccess) {
        delete inst;
        return RAD_E_NOMEM;
    }
    if (hipMemset(inst->ctr, 0, (size_t)kR2MaxCtr * sizeof(unsigned int)) != hipSuccess) {
        (void)hipFree(inst->ctr);
        delete inst;
        return RAD_E_DEVICE;
    }
    *out_inst = inst;
    return RAD_OK;
}

extern "C" void r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_fini(void* inst) {
    auto* p = static_cast<Relu2CtrInst*>(inst);
    if (!p) return;
    if (p->ctr) (void)hipFree(p->ctr);
    delete p;
}

extern "C" int64_t r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_scratch(const RadArgs* a) {
    const long long M       = r4d_geti_or(a, "M", 0);
    const long long N       = r4d_geti_or(a, "N", 0);
    const long long in_grp  = r4d_geti_or(a, "group", 128);
    long long out_grp       = r4d_geti_or(a, "out_group", 0);
    if (out_grp == 0 && a && a->n_t > 5) {
        const RadTensor* qs = r4d_opt(a, 5);
        const long long qs_cols = (qs && qs->rank == 2) ? (long long)qs->shape[1] : 0;
        if (qs_cols > 0 && N > 0 && (N % qs_cols) == 0 &&
            (N / qs_cols == 128 || N / qs_cols == 256))
            out_grp = N / qs_cols;
    }
    if (out_grp == 0) out_grp = in_grp;
    if (M < 1 || N < 1 || ((N == 6144 || N == 5632 || N == 12288) && out_grp == 128)) return 0;
    return (int64_t)(((M * N * 2) + 255) & ~255LL);
}

extern "C" int r4d_rad_nemo_gemm_i8a8_relu2_had_i8g(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 6) return R4D_NO(RAD_E_INVAL);
    const RadTensor* at = r4d_opt(a, 0);
    const RadTensor* as = r4d_opt(a, 1);
    const RadTensor* wt = r4d_opt(a, 2);
    const RadTensor* ws = r4d_opt(a, 3);
    const RadTensor* qt = r4d_opt(a, 4);
    const RadTensor* qs = r4d_opt(a, 5);
    const RadTensor* yb = (a->n_t > 6) ? r4d_opt(a, 6) : nullptr;
    if (!at || !as || !wt || !ws || !qt || !qs ||
        !at->data || !as->data || !wt->data || !ws->data || !qt->data || !qs->data)
        return R4D_NO(RAD_E_INVAL);
    if (at->dtype != RAD_I8 || as->dtype != RAD_F32 || wt->dtype != RAD_I8 ||
        ws->dtype != RAD_BF16 || qt->dtype != RAD_I8 || qs->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if (yb && yb->data && yb->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);

    const char* dt = r4d_gets(a, "dtype");
    if (dt && std::strcmp(dt, "i8a8h") != 0) return R4D_NO(RAD_E_UNSUPPORTED);
    const long long N      = r4d_geti_or(a, "N", 0);
    const long long K      = r4d_geti_or(a, "K", 0);
    const long long in_grp = r4d_geti_or(a, "group", 128);
    long long out_grp      = r4d_geti_or(a, "out_group", 0);
    if (out_grp == 0) {
        const long long qs_cols = (qs->rank == 2) ? (long long)qs->shape[1] : 0;
        if (qs_cols > 0 && N > 0 && (N % qs_cols) == 0 &&
            (N / qs_cols == 128 || N / qs_cols == 256))
            out_grp = N / qs_cols;
        else
            out_grp = in_grp;
    }
    const double limit  = r4d_getf(a, "limit", 0.0);
    const int round_c   = (r4d_geti_or(a, "round", 0) != 0) ? 1 : 0;
    const bool ok_nano  = (K == 3072 && (N == 1024 || N == 2048 || N == 3072 ||
                                         N == 4096 || N == 6144 || N == 12288));
    const bool ok_flash = (K == 5632 && (N == 896 || N == 1792 || N == 2816 || N == 5632));
    if ((!ok_nano && !ok_flash) ||
        (in_grp != 128 && in_grp != 256) || (K % in_grp) != 0 ||
        (out_grp != 128 && out_grp != 256) || (N % out_grp) != 0 ||
        !std::isfinite(limit) || !(limit > 0.0))
        return R4D_NO(RAD_E_SHAPE);
    if (wt->rank != 2 || ws->rank != 2 ||
        (long long)wt->shape[0] != N || (long long)wt->shape[1] != K ||
        (long long)ws->shape[0] != N ||
        ((long long)ws->shape[1] != K / in_grp && (long long)ws->shape[1] != K))
        return R4D_NO(RAD_E_SHAPE);

    long long ar = 0, asr = 0, qr = 0, qsr = 0, yr = 0;
    const long long nkb  = K / in_grp;
    const long long ngb  = N / out_grp;
    const long long a_ld = r4d_rows_pitch_ge(at, K, &ar);
    const long long sa_l = r4d_rows_pitch_ge(as, nkb, &asr);
    const long long q_ld = r4d_rows_pitch_ge(qt, N, &qr);
    const long long s_ld = r4d_rows_pitch_ge(qs, ngb, &qsr);
    uint16_t* yptr = (yb && yb->data) ? (uint16_t*)yb->data : nullptr;
    const long long y_ld = yptr ? r4d_rows_pitch_ge(yb, N, &yr) : 0;
    if (a_ld < K || sa_l < nkb || q_ld < N || s_ld < ngb || (yptr && y_ld < N) ||
        ar < 1 || asr < 1 || qr < 1 || qsr < 1 || (yptr && yr < 1))
        return R4D_NO(RAD_E_STRIDE);
    const long long M = std::min<long long>(ar, r4d_geti_or(a, "M", ar));
    if (M < 1 || M > 16 || asr < M || qr < M || qsr < M || (yptr && yr < M))
        return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(at->data, 8) || (a_ld & 7) || !r4d_aligned(wt->data, 16) ||
        !r4d_aligned(ws->data, 16) || !r4d_aligned(qt->data, 4) || (q_ld & 3))
        return R4D_NO(RAD_E_ALIGN);

    const float lf = (float)limit;
    int ex = 0;
    const float inv_lim = (std::frexp(lf, &ex) == 0.5f && ex > -125 && ex < 126)
        ? std::ldexp(1.0f, 1 - ex)
        : 0.0f;

    const bool ch      = (r4d_geti_or(a, "chain", 0) != 0);
    const bool preload = ch && env_kpar2_preload();
    const hipStream_t st = (hipStream_t)stream;

    if ((N == 5632 || N == 6144 || N == 12288) && out_grp == 128) {
        const uint32_t n_128 = (uint32_t)(N / 128); /* 44 (5632), 48 (6144), 96 (12288) */
        const uint32_t gblks = (n_128 > 48u) ? 48u : n_128;
#define NEMO_R2_G128(ISB_, PRE_, CH_)                                                            \
    R4D_EMIT(st, (nemo_gemm_i8_kpar2_r2_n6144_g128_kernel<ISB_, PRE_, CH_>),                     \
             dim3(gblks), dim3(6u * kWave), 0,                                                   \
             (const uint8_t*)wt->data, (const uint16_t*)ws->data,                                \
             (const int8_t*)at->data, (const float*)as->data,                                    \
             yptr, (uint8_t*)qt->data, (float*)qs->data,                                         \
             n_128, (uint32_t)K, (uint32_t)M,                                                    \
             (uint32_t)a_ld, (uint32_t)sa_l, (uint32_t)q_ld, (uint32_t)s_ld,                     \
             (uint32_t)y_ld, lf, inv_lim, round_c)
#define NEMO_R2_G128_D(ISB_)                                                                     \
    (ch ? (preload ? NEMO_R2_G128(ISB_, true,  r4dchain)                                         \
                   : NEMO_R2_G128(ISB_, false, r4dchain))                                        \
        : NEMO_R2_G128(ISB_, false, R4dUnchained))
        if (in_grp == 256) return NEMO_R2_G128_D(256u);
        return NEMO_R2_G128_D(128u);
#undef NEMO_R2_G128_D
#undef NEMO_R2_G128
    }

    const long long need = ((M * N * 2) + 255) & ~255LL;
    if (!a->scratch || (long long)a->scratch_bytes < need) return R4D_NO(RAD_E_SCRATCH);
    const Relu2CtrInst* inst = static_cast<const Relu2CtrInst*>(a->instance);
    if (!inst || !inst->ctr) return R4D_NO(RAD_E_DEVICE);

    if (N == 5632 || N == 6144 || N == 12288) {
        const uint32_t n_128 = (uint32_t)(N / 128); /* 44 (5632), 48 (6144), 96 (12288) */
        const uint32_t gblks = (n_128 > 48u) ? 48u : n_128;
#define NEMO_R2_G256(ISB_, PRE_, CH_)                                                            \
    R4D_EMIT(st, (nemo_gemm_i8_kpar2_r2_n6144_g256_kernel<ISB_, PRE_, CH_>),                     \
             dim3(gblks), dim3(6u * kWave), 0,                                                   \
             (const uint8_t*)wt->data, (const uint16_t*)ws->data,                                \
             (const int8_t*)at->data, (const float*)as->data,                                    \
             (uint16_t*)a->scratch, yptr, (uint8_t*)qt->data, (float*)qs->data,                  \
             inst->ctr, n_128, (uint32_t)K, (uint32_t)M,                                         \
             (uint32_t)a_ld, (uint32_t)sa_l, (uint32_t)q_ld, (uint32_t)s_ld,                     \
             (uint32_t)y_ld, lf, inv_lim, round_c)
#define NEMO_R2_G256_D(ISB_)                                                                     \
    (ch ? (preload ? NEMO_R2_G256(ISB_, true,  r4dchain)                                         \
                   : NEMO_R2_G256(ISB_, false, r4dchain))                                        \
        : NEMO_R2_G256(ISB_, false, R4dUnchained))
        if (in_grp == 256) return NEMO_R2_G256_D(256u);
        return NEMO_R2_G256_D(128u);
#undef NEMO_R2_G256_D
#undef NEMO_R2_G256
    }

    if (N == 2816 || N == 3072 || N == 4096) {
        const uint32_t gblks = (uint32_t)(N / 64); /* 44 (2816), 48 (3072), 64 (4096) */
#define NEMO_R2_P2(ISB_, OSUB_, PRE_, CH_)                                                       \
    R4D_EMIT(st, (nemo_gemm_i8_kpar2_r2_p2_kernel<ISB_, OSUB_, PRE_, CH_>),                      \
             dim3(gblks), dim3(6u * kWave), 0,                                                   \
             (const uint8_t*)wt->data, (const uint16_t*)ws->data,                                \
             (const int8_t*)at->data, (const float*)as->data,                                    \
             (uint16_t*)a->scratch, yptr, (uint8_t*)qt->data, (float*)qs->data,                  \
             inst->ctr, (uint32_t)K, (uint32_t)M,                                                \
             (uint32_t)a_ld, (uint32_t)sa_l, (uint32_t)q_ld, (uint32_t)s_ld,                     \
             (uint32_t)y_ld, lf, inv_lim, round_c)
#define NEMO_R2_P2_D(ISB_, OSUB_)                                                                \
    (ch ? (preload ? NEMO_R2_P2(ISB_, OSUB_, true,  r4dchain)                                    \
                   : NEMO_R2_P2(ISB_, OSUB_, false, r4dchain))                                   \
        : NEMO_R2_P2(ISB_, OSUB_, false, R4dUnchained))
        if (in_grp == 256) {
            if (out_grp == 256) return NEMO_R2_P2_D(256u, 2u);
            return NEMO_R2_P2_D(256u, 1u);
        }
        if (out_grp == 256) return NEMO_R2_P2_D(128u, 2u);
        return NEMO_R2_P2_D(128u, 1u);
#undef NEMO_R2_P2_D
#undef NEMO_R2_P2
    }

    const uint32_t gblks = (uint32_t)(N / 32); /* 28 (896), 32 (1024), 56 (1792), 64 (2048) */
#define NEMO_R2_N2K(ISB_, OSUB_, PRE_, CH_)                                                      \
    R4D_EMIT(st, (nemo_gemm_i8_kpar2_r2_n2048_kernel<ISB_, OSUB_, PRE_, CH_>),                   \
             dim3(gblks), dim3(4u * kWave), 0,                                                   \
             (const uint8_t*)wt->data, (const uint16_t*)ws->data,                                \
             (const int8_t*)at->data, (const float*)as->data,                                    \
             (uint16_t*)a->scratch, yptr, (uint8_t*)qt->data, (float*)qs->data,                  \
             inst->ctr, (uint32_t)K, (uint32_t)M,                                                \
             (uint32_t)a_ld, (uint32_t)sa_l, (uint32_t)q_ld, (uint32_t)s_ld,                     \
             (uint32_t)y_ld, lf, inv_lim, round_c)
#define NEMO_R2_N2K_D(ISB_, OSUB_)                                                               \
    (ch ? (preload ? NEMO_R2_N2K(ISB_, OSUB_, true,  r4dchain)                                   \
                   : NEMO_R2_N2K(ISB_, OSUB_, false, r4dchain))                                  \
        : NEMO_R2_N2K(ISB_, OSUB_, false, R4dUnchained))
    if (in_grp == 256) {
        if (out_grp == 256) return NEMO_R2_N2K_D(256u, 2u);
        return NEMO_R2_N2K_D(256u, 1u);
    }
    if (out_grp == 256) return NEMO_R2_N2K_D(128u, 2u);
    return NEMO_R2_N2K_D(128u, 1u);
#undef NEMO_R2_N2K_D
#undef NEMO_R2_N2K
}
