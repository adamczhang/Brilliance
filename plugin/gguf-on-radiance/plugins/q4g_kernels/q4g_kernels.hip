// MODIFIED for Brilliance: keep exact GGUF kernels and plain HIP launches. Omit int8 experiments and chain records.
/* q4g_kernels.hip -- gemm_nt_ggml, moe_gemm_ggml and embed_lookup_ggml over the GGUF block types
 * Radiance (2.9.0 to 2.11.0) has no kernel for: q4_K, iq4_xs, iq2_s, iq3_s, iq2_xs, iq1_m, q3_K, q4_0, q5_0 and Q2_0;
 * and logits_gemm_ggml over them.
 *
 * A cut-down copy of Radiance 2.9.0's libr4d/r4d_ds41_ggml.hip (Apache-2.0, LICENSE.radiance). Kept:
 * its weight-streaming (gemv) and tiled kernels, embedding gather and launch code. Changed: the
 * block types and their decoders. Left out: the grouped decode kernel, the WMMA and multi-row forms,
 * and logits_gemm_ggml (the head of this model is a type the stock library serves).
 * Added by gguf-on-radiance: gg_gemv_x_kernel and gg_gemv_w4_kernel, q4g_rerank_kernel (q6_K / q8_0
 * head, q4g_rerank.h) and q4g_ssm_regroup at the end. q4g_gemv_body.inc is gg_gemv_kernel's body,
 * moved out of this file. */
#include <hip/hip_runtime.h>
#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "q4g_wmma.h"
#include "q4g_sb2.h"
#include "q4g_rerank.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

// Match the upstream exact build. Keep -ffp-contract=off on the target too.
#if defined(__FAST_MATH__) || defined(Q4G_FMA) || defined(Q4G_I8)
#error "q4g requires exact arithmetic without fast math, Q4G_FMA or Q4G_I8"
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace {
__device__ __forceinline__ uint32_t gg_ballot32(bool p) {
    return (uint32_t)__builtin_amdgcn_ballot_w32(p);
}

#include "q4g_dev.h"

/* ================================================================== the types
 *
 * Per type: QK values and BB bytes a block, UPB 32-value units a block, NR raw dwords a unit,
 * TB bytes of LDS table. load() reads unit u of the block at `b` into raw dwords; goff(u, G) is
 * where group G (8 consecutive values) of the unit starts in the block; dec<G>() turns the raw
 * dwords into the group's eight f32 values, each by llama.cpp's formula. */
template <int T> struct Gg;

template <bool NT = false>
__device__ __forceinline__ uint32_t gg_u8(const uint8_t* p) {
    if constexpr (NT) return __builtin_nontemporal_load((const __attribute__((address_space(1))) uint8_t*)(const void*)p);
    else return *(const __attribute__((address_space(1))) uint8_t*)(const void*)p;
}

/* Q4_K: d, dmin, scales[12], qs[128]. Chunk j of 64: values 0..31 are the low nibbles with scale
 * 2j, values 32..63 the high nibbles with scale 2j + 1; y = d * sc * nibble - dmin * m. A unit is
 * one l-range of 8 (l0 = 8 (u & 3)) over the chunk pair jp = u >> 2, as stock Q5_K's. */
template <> struct Gg<GG_Q4_K> {
    static constexpr int QK = 256, BB = 144, UPB = 8, NR = 8, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        const int jp = u >> 2, l0 = 8 * (u & 3);
        r[0] = gg_d32a2<NT>(b);
        r[1] = gg_d32a2<NT>(b + 4);
        r[2] = gg_d32a2<NT>(b + 8);
        r[3] = gg_d32a2<NT>(b + 12);
        r[4] = gg_d32a2<NT>(b + 16 + 64 * jp + l0);
        r[5] = gg_d32a2<NT>(b + 20 + 64 * jp + l0);
        r[6] = gg_d32a2<NT>(b + 48 + 64 * jp + l0);
        r[7] = gg_d32a2<NT>(b + 52 + 64 * jp + l0);
    }
    __device__ static __forceinline__ int goff(int u, int g) {
        return 128 * (u >> 2) + 64 * (g >> 1) + 32 * (g & 1) + 8 * (u & 3);
    }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void*, float* w) {
        constexpr int JL = G >> 1, HI = G & 1;
        const int jp = u >> 2;
        const float d = gg_h2f(r[0] & 0xffffu), dmin = gg_h2f(r[0] >> 16);
        const uint32_t qa = gg_byte(r[1], G), qb = gg_byte(r[2], G), qc = gg_byte(r[3], G);
        const uint32_t sc = jp ? ((qc & 0xFu) | ((qa >> 6) << 4)) : (qa & 63u);
        const uint32_t mn = jp ? ((qc >> 4) | ((qb >> 6) << 4)) : (qb & 63u);
        const float d1 = d * (float)sc, m1 = dmin * (float)mn;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t qlb = gg_byte(r[4 + 2 * JL + t / 4], t % 4);
            w[t] = d1 * (float)(int)(HI ? (qlb >> 4) : (qlb & 0xFu)) - m1;
        }
    }
};

/* IQ4_XS: d, scales_h (u16), scales_l[4], qs[128]. Sub-block ib of 32: ls = its nibble of scales_l
 * | its two bits of scales_h << 4; y[j] = d (ls - 32) kv[qs[j] & 15], y[j + 16] with qs[j] >> 4. */
template <> struct Gg<GG_IQ4_XS> {
    static constexpr int QK = 256, BB = 136, UPB = 8, NR = 6, TB = 64;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_d32a2<NT>(b);
        r[1] = gg_d32a2<NT>(b + 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) r[2 + i] = gg_d32a2<NT>(b + 8 + 16 * u + 4 * i);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void* tab, float* w) {
        const float* kv = (const float*)tab;
        const uint32_t lo = (gg_byte(r[1], u >> 1) >> (4 * (u & 1))) & 0xFu;
        const uint32_t hi = ((r[0] >> 16) >> (2 * u)) & 3u;
        const float dl = gg_h2f(r[0] & 0xffffu) * (float)((int)(lo | (hi << 4)) - 32);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t by = gg_byte(r[2 + 2 * (G & 1) + t / 4], t % 4);
            w[t] = dl * kv[G >= 2 ? (by >> 4) : (by & 0xFu)];
        }
    }
};

/* IQ2_S: d, qs[64] (32 index bytes, then 32 sign bytes), qh[8], scales[8]. Sub-block ib, group l:
 * grid index qs[4 ib + l] | bits 2l..2l+1 of qh[ib] << 8; signs qs[32 + 4 ib + l], bit t for value
 * t; db = d (0.5 + n) 0.25 with n the low nibble of scales[ib] for l 0..1, the high for 2..3. */
template <> struct Gg<GG_IQ2_S> {
    static constexpr int QK = 256, BB = 82, UPB = 8, NR = 4, TB = 8192;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<NT>(b);
        r[1] = gg_d32a2<NT>(b + 2 + 4 * u);
        r[2] = gg_d32a2<NT>(b + 34 + 4 * u);
        r[3] = gg_u8<NT>(b + 66 + u) | (gg_u8<NT>(b + 74 + u) << 8);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const uint32_t qh = r[3] & 0xffu, sc = r[3] >> 8;
        const float db = gg_h2f(r[0]) * (0.5f + (float)(G < 2 ? (sc & 0xFu) : (sc >> 4))) * 0.25f;
        const uint32_t gi = gg_byte(r[1], G) | (((qh >> (2 * G)) & 3u) << 8);
        const uint32_t lo = grid[2 * gi], hi = grid[2 * gi + 1];
        const uint32_t sg = gg_byte(r[2], G);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float m = db * (float)gg_byte(t < 4 ? lo : hi, t % 4);
            w[t] = ((sg >> t) & 1u) ? -m : m;
        }
    }
};

/* IQ2_S in two-block super-blocks (q4g_sb2.h, Q4G_IQ2S_SB2=1): 16 units a 164-byte super-block, each unit's four
 * words naturally aligned. load fills r[] with exactly the bits Gg<GG_IQ2_S>::load reads from the 82-byte blocks
 * (r[0] the block's d, r[1] the unit's qs word, r[2] its sign word, r[3] qh[u] | scales[u] << 8), so dec, goff and
 * the table are Gg<GG_IQ2_S>'s and every value is the same. */
template <> struct Gg<GG_IQ2_S2> : Gg<GG_IQ2_S> {
    static constexpr int QK = 512, BB = 164, UPB = 16;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<NT>(b + 160 + 2 * (u >> 3));
        r[1] = gg_d32<NT>(b + 4 * u);
        r[2] = gg_d32<NT>(b + 64 + 4 * u);
        r[3] = gg_u16<NT>(b + 128 + 2 * u);
    }
};

/* IQ3_S: d, qs[64], qh[8], signs[32], scales[4]. Sub-block ib, group l (8 values): two grid indices
 * qs[8 ib + 2l], qs[8 ib + 2l + 1], ninth bits 2l and 2l+1 of qh[ib]; signs[4 ib + l], bit t for
 * value t; db = d (1 + 2 n) with n sub-block ib's nibble of scales[ib / 2]. */
template <> struct Gg<GG_IQ3_S> {
    static constexpr int QK = 256, BB = 110, UPB = 8, NR = 4, TB = 2048;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<NT>(b) | (gg_u8<NT>(b + 66 + u) << 16) | (gg_u8<NT>(b + 106 + (u >> 1)) << 24);
        r[1] = gg_d32a2<NT>(b + 2 + 8 * u);
        r[2] = gg_d32a2<NT>(b + 6 + 8 * u);
        r[3] = gg_d32a2<NT>(b + 74 + 4 * u);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const uint32_t qh = (r[0] >> 16) & 0xffu;
        const uint32_t n = ((r[0] >> 24) >> (4 * (u & 1))) & 0xFu;
        const float db = gg_h2f(r[0] & 0xffffu) * (float)(int)(1 + 2 * n);
        const uint32_t cw = r[1 + (G >> 1)];
        const uint32_t g0 = grid[gg_byte(cw, 2 * (G & 1)) | (((qh >> (2 * G)) & 1u) << 8)];
        const uint32_t g1 = grid[gg_byte(cw, 2 * (G & 1) + 1) | (((qh >> (2 * G + 1)) & 1u) << 8)];
        const uint32_t sg = gg_byte(r[3], G);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float m = db * (float)gg_byte(t < 4 ? g0 : g1, t % 4);
            w[t] = ((sg >> t) & 1u) ? -m : m;
        }
    }
};

/* Q2_0: d, qs[16]; 64 values, value j in bits 2 (j % 4) of qs[j / 4]; y = (code - 1) d. */
template <> struct Gg<GG_Q2_0> {
    static constexpr int QK = 64, BB = 18, UPB = 2, NR = 3, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<NT>(b);
        r[1] = gg_d32a2<NT>(b + 2 + 8 * u);
        r[2] = gg_d32a2<NT>(b + 6 + 8 * u);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void*, float* w) {
        const float d = gg_h2f(r[0]);
        const uint32_t cw = r[1 + (G >> 1)] >> (16 * (G & 1));
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = (float)((int)((cw >> (2 * t)) & 3u) - 1) * d;
    }
};

/* IQ4_NL: d, qs[16]. y[j] = d * kvalues[qs[j] & 15], y[j + 16] = d * kvalues[qs[j] >> 4]. */
template <> struct Gg<GG_IQ4_NL> {
    static constexpr int QK = 32, BB = 18, UPB = 1, NR = 5, TB = 64;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int, uint32_t* r) {
        r[0] = gg_u16<NT>(b);
#pragma unroll
        for (int i = 0; i < 4; ++i) r[1 + i] = gg_d32a2<NT>(b + 2 + 4 * i);
    }
    __device__ static __forceinline__ int goff(int, int g) { return 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void* tab, float* w) {
        const float* kv = (const float*)tab;
        const float d = gg_h2f(r[0]);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t by = gg_byte(r[1 + 2 * (G & 1) + t / 4], t % 4);
            w[t] = d * kv[G >= 2 ? (by >> 4) : (by & 0xFu)];
        }
    }
};

/* K56 (Q4G_GV_K56, off by default; docs/attempts, 18 Dec): stock's q5_K and q6_K dense decode rows served here, so their launch (rows a
 * wave) can be set. The two types exactly as libr4d/r4d_ds41_ggml.hip decodes them (Radiance 2.10.1,
 * Apache-2.0, LICENSE.radiance): the same loads into the same raw dwords and the same per-value formula, so a row's
 * sum is the same bits. Only the NT template parameter is added, as on this file's other types.
 *
 * Q5_K: d, dmin, scales[12], qh[32], qs[128]. Chunk j of 64: d1 = d * sc, m1 = dmin * m from
 * scale_min_k4(2j + hi); y = d1 * (nibble + 16 * qh bit (2j + hi)) - m1. A unit is one l-range of
 * 8 (l0 = 8 (u & 3)) over the chunk pair jp = u >> 2: groups (j = 2jp + G/2, hi = G & 1). */
template <> struct Gg<GG_Q5_K> {
    static constexpr int QK = 256, BB = 176, UPB = 8, NR = 10, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        const int jp = u >> 2, l0 = 8 * (u & 3);
        r[0] = gg_d32<NT>(b);
        r[1] = gg_d32<NT>(b + 4);
        r[2] = gg_d32<NT>(b + 8);
        r[3] = gg_d32<NT>(b + 12);
        r[4] = gg_d32<NT>(b + 16 + l0);
        r[5] = gg_d32<NT>(b + 20 + l0);
        r[6] = gg_d32<NT>(b + 48 + 64 * jp + l0);
        r[7] = gg_d32<NT>(b + 52 + 64 * jp + l0);
        r[8] = gg_d32<NT>(b + 80 + 64 * jp + l0);
        r[9] = gg_d32<NT>(b + 84 + 64 * jp + l0);
    }
    __device__ static __forceinline__ int goff(int u, int g) {
        return 128 * (u >> 2) + 64 * (g >> 1) + 32 * (g & 1) + 8 * (u & 3);
    }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void*, float* w) {
        constexpr int JL = G >> 1, HI = G & 1;
        const int jp = u >> 2;
        const float d = gg_h2f(r[0] & 0xffffu), dmin = gg_h2f(r[0] >> 16);
        const uint32_t qa = gg_byte(r[1], G), qb = gg_byte(r[2], G), qc = gg_byte(r[3], G);
        const uint32_t sc = jp ? ((qc & 0xFu) | ((qa >> 6) << 4)) : (qa & 63u);
        const uint32_t mn = jp ? ((qc >> 4) | ((qb >> 6) << 4)) : (qb & 63u);
        const float d1 = d * (float)sc, m1 = dmin * (float)mn;
        const int hs = 4 * jp + G;            /* the qh bit: 2j + hi */
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t qlb = gg_byte(r[6 + 2 * JL + t / 4], t % 4);
            const uint32_t q = HI ? (qlb >> 4) : (qlb & 0xFu);
            const uint32_t hb = (gg_byte(r[4 + t / 4], t % 4) >> hs) & 1u;
            w[t] = d1 * (float)(int)(q + (hb << 4)) - m1;
        }
    }
};

/* Q6_K (K56, as above): ql[128], qh[64], scales[16] (int8), d. Half h of 128: y[l + 32q] =
 * d * sc[is + 2q] * (q6 - 32), q6 = ql nibble | 2 qh bits << 4. A unit is one l-range of 8
 * (l0 = 8 (u & 3)) of half h = u >> 2 over the four quarters q (the groups). */
template <> struct Gg<GG_Q6_K> {
    static constexpr int QK = 256, BB = 210, UPB = 8, NR = 9, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        const int h = u >> 2, l0 = 8 * (u & 3);
        r[0] = gg_d32a2<NT>(b + 64 * h + l0);
        r[1] = gg_d32a2<NT>(b + 64 * h + l0 + 4);
        r[2] = gg_d32a2<NT>(b + 64 * h + 32 + l0);
        r[3] = gg_d32a2<NT>(b + 64 * h + 36 + l0);
        r[4] = gg_d32a2<NT>(b + 128 + 32 * h + l0);
        r[5] = gg_d32a2<NT>(b + 132 + 32 * h + l0);
        r[6] = gg_d32a2<NT>(b + 192 + 8 * h);
        r[7] = gg_d32a2<NT>(b + 196 + 8 * h);
        r[8] = gg_u16<NT>(b + 208);
    }
    __device__ static __forceinline__ int goff(int u, int g) {
        return 128 * (u >> 2) + 32 * g + 8 * (u & 3);
    }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void*, float* w) {
        const int is = (u & 3) >> 1;
        const int sc = gg_sbyte(G < 2 ? r[6] : r[7], 2 * (G & 1) + is);
        const float ds = gg_h2f(r[8]) * (float)sc;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t qlb = gg_byte(r[(G & 1) * 2 + t / 4], t % 4);
            const uint32_t nib = G >= 2 ? (qlb >> 4) : (qlb & 0xFu);
            const uint32_t hb = (gg_byte(r[4 + t / 4], t % 4) >> (2 * G)) & 3u;
            w[t] = ds * (float)((int)(nib | (hb << 4)) - 32);
        }
    }
};

/* The types ISTA-DASLab's Q2_0, IQ2_XS and IQ3_XXS builds add to the two first served (Dec 2026).
 *
 * IQ2_XXS: d, qs[32] u16. Sub-block ib: aux0 = four grid indices, aux1 = 4 x 7 sign bits and the scale; db = d (0.5 +
 * (aux1 >> 28)) 0.25. Radiance's own Gg<GG_IQ2_XXS> (libr4d/r4d_ds41_ggml.hip, Apache-2.0): its rows serve the prompt and
 * the steps past the int8 kernel's; this copy is the int8 kernel's loads and the checks' exact form. */
template <> struct Gg<GG_IQ2_XXS> {
    static constexpr int QK = 256, BB = 66, UPB = 8, NR = 3, TB = 2048;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<NT>(b);
        r[1] = gg_d32a2<NT>(b + 2 + 8 * u);
        r[2] = gg_d32a2<NT>(b + 6 + 8 * u);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const float db = gg_h2f(r[0]) * (0.5f + (float)(r[2] >> 28)) * 0.25f;
        const uint32_t gi = gg_byte(r[1], G);
        const uint32_t lo = grid[2 * gi], hi = grid[2 * gi + 1];
        const uint32_t sx = (r[2] >> (7 * G)) & 127u;
        const uint32_t sg = sx | ((__builtin_popcount(sx) & 1u) << 7);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float m = db * (float)gg_byte(t < 4 ? lo : hi, t % 4);
            w[t] = ((sg >> t) & 1u) ? -m : m;
        }
    }
};

/* IQ2_XS: d, qs[32] u16, scales[8]. Group l of sub-block ib is qs[4 ib + l]: nine bits of grid index, seven of signs
 * (the eighth their parity); db = d (0.5 + n) 0.25, n the low nibble of scales[ib] for l 0..1, the high for 2..3. */
template <> struct Gg<GG_IQ2_XS> {
    static constexpr int QK = 256, BB = 74, UPB = 8, NR = 3, TB = 4096;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<NT>(b) | (gg_u8<NT>(b + 66 + u) << 16);
        r[1] = gg_d32a2<NT>(b + 2 + 8 * u);
        r[2] = gg_d32a2<NT>(b + 6 + 8 * u);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const float db = gg_h2f(r[0] & 0xffffu) * (0.5f + (float)((r[0] >> (G < 2 ? 16 : 20)) & 0xFu)) * 0.25f;
        const uint32_t q = (r[1 + (G >> 1)] >> (16 * (G & 1))) & 0xffffu;
        const uint32_t lo = grid[2 * (q & 511u)], hi = grid[2 * (q & 511u) + 1];
        const uint32_t sx = q >> 9, sg = sx | ((__builtin_popcount(sx) & 1u) << 7);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float m = db * (float)gg_byte(t < 4 ? lo : hi, t % 4);
            w[t] = ((sg >> t) & 1u) ? -m : m;
        }
    }
};

/* IQ1_M: qs[32], qh[16], four u16 of scales. Group l of sub-block ib: grid index qs[4 ib + l] | three bits of its qh
 * nibble << 8, the nibble's fourth bit the sign of delta = +-0.125; dl = d (2 s + 1), s three bits of the scale word
 * ib / 2 for each 16 values; y = dl (grid + delta). d is spread over the four scale words' top nibbles. The table holds
 * grid + 1 (0, 1, 2), so grid + delta = byte + (delta - 1), exact either way. */
template <> struct Gg<GG_IQ1_M> {
    static constexpr int QK = 256, BB = 56, UPB = 8, NR = 4, TB = 16384;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_d32a2<NT>(b + 48);
        r[1] = gg_d32a2<NT>(b + 52);
        r[2] = gg_d32a2<NT>(b + 4 * u);
        r[3] = gg_u16<NT>(b + 32 + 2 * u);
    }
    __device__ static __forceinline__ uint32_t d16(uint32_t s01, uint32_t s23) {
        return ((s01 >> 12) & 0xFu) | ((s01 >> 24) & 0xF0u) | ((s23 >> 4) & 0xF00u) | ((s23 >> 16) & 0xF000u);
    }
    /* The six scale bits of sub-block u: s of its first 16 values, then of its last. */
    __device__ static __forceinline__ uint32_t sc6(const uint32_t* r, int u) {
        return ((u < 4 ? r[0] : r[1]) >> (16 * ((u >> 1) & 1) + 6 * (u & 1))) & 63u;
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const float dl = gg_h2f(d16(r[0], r[1])) * (float)(int)(2 * ((sc6(r, u) >> (G < 2 ? 0 : 3)) & 7u) + 1);
        const uint32_t h = (r[3] >> (4 * G)) & 15u;
        const float c = (h & 8u) ? -1.125f : -0.875f;
        const uint32_t gi = gg_byte(r[2], G) | ((h & 7u) << 8);
        const uint32_t lo = grid[2 * gi], hi = grid[2 * gi + 1];
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = dl * ((float)gg_byte(t < 4 ? lo : hi, t % 4) + c);
    }
};

/* Q3_K: hmask[32], qs[64], scales[12], d. Value l of 32-value run s (of 4) of half j: two bits of qs[32 j + l] at 2 s, the
 * third bit 4 j + s of hmask[l]; y = d (sc - 32) (q - 4), a six-bit sc each 16 values. A unit is one l-range of 8
 * (l0 = 8 (u & 3)) over the four runs of half j = u >> 2, as the other K-quants' units here. */
template <> struct Gg<GG_Q3_K> {
    static constexpr int QK = 256, BB = 110, UPB = 8, NR = 8, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        const int j = u >> 2, l0 = 8 * (u & 3);
        r[0] = gg_d32a2<NT>(b + l0);
        r[1] = gg_d32a2<NT>(b + l0 + 4);
        r[2] = gg_d32a2<NT>(b + 32 + 32 * j + l0);
        r[3] = gg_d32a2<NT>(b + 36 + 32 * j + l0);
        r[4] = gg_d32a2<NT>(b + 96);
        r[5] = gg_d32a2<NT>(b + 100);
        r[6] = gg_d32a2<NT>(b + 104);
        r[7] = gg_u16<NT>(b + 108);
    }
    /* The scale of run G's l-half `lh`, half j: s = 8 j + 2 G + lh of sixteen; words r[0..2] are scales[12]. */
    __device__ static __forceinline__ int sc(const uint32_t* r, int j, int k) {
        const uint32_t lo = (gg_byte(r[k >> 2], k & 3) >> (4 * j)) & 15u;
        const uint32_t hi = (gg_byte(r[2], k & 3) >> (4 * j + 2 * (k >> 2))) & 3u;
        return (int)(lo | (hi << 4)) - 32;
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 128 * (u >> 2) + 32 * g + 8 * (u & 3); }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void*, float* w) {
        const int j = u >> 2;
        const float dl = gg_h2f(r[7]) * (float)sc(r + 4, j, 2 * G + ((u & 3) >> 1));
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t q = (gg_byte(r[2 + t / 4], t % 4) >> (2 * G)) & 3u;
            const uint32_t h = (gg_byte(r[t / 4], t % 4) >> (4 * j + G)) & 1u;
            w[t] = dl * (float)((int)(q + 4u * h) - 4);
        }
    }
};

/* Q4_0: d, qs[16]: IQ4_NL's layout with the plain levels, y = (q - 8) d. */
template <> struct Gg<GG_Q4_0> {
    static constexpr int QK = 32, BB = 18, UPB = 1, NR = 5, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int, uint32_t* r) {
        r[0] = gg_u16<NT>(b);
#pragma unroll
        for (int i = 0; i < 4; ++i) r[1 + i] = gg_d32a2<NT>(b + 2 + 4 * i);
    }
    __device__ static __forceinline__ int goff(int, int g) { return 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void*, float* w) {
        const float d = gg_h2f(r[0]);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t by = gg_byte(r[1 + 2 * (G & 1) + t / 4], t % 4);
            w[t] = (float)((int)(G >= 2 ? (by >> 4) : (by & 0xFu)) - 8) * d;
        }
    }
};

/* Q5_0: d, qh[4], qs[16]: Q4_0's nibbles with a fifth bit, bit k of qh for value k; y = (q - 16) d. */
template <> struct Gg<GG_Q5_0> {
    static constexpr int QK = 32, BB = 22, UPB = 1, NR = 6, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int, uint32_t* r) {
        r[0] = gg_u16<NT>(b);
#pragma unroll
        for (int i = 0; i < 5; ++i) r[1 + i] = gg_d32a2<NT>(b + 2 + 4 * i);
    }
    __device__ static __forceinline__ int goff(int, int g) { return 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void*, float* w) {
        const float d = gg_h2f(r[0]);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t by = gg_byte(r[2 + 2 * (G & 1) + t / 4], t % 4);
            const uint32_t q = (G >= 2 ? (by >> 4) : (by & 0xFu)) | (((r[1] >> (8 * G + t)) & 1u) << 4);
            w[t] = (float)((int)q - 16) * d;
        }
    }
};
template <> struct Gg<GG_Q2_0U> : Gg<GG_Q2_0> {};

/* The float logical form: 32 values a unit, read as they are. */
template <> struct Gg<GG_F32> {
    static constexpr int QK = 32, BB = 128, UPB = 1, NR = 32, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int, uint32_t* r) {
#pragma unroll
        for (int i = 0; i < 32; ++i) r[i] = gg_d32<NT>(b + 4 * i);
    }
    __device__ static __forceinline__ int goff(int, int g) { return 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void*, float* w) {
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = __uint_as_float(r[8 * G + t]);
    }
};

/* The type's table into LDS at `lds`, by the whole block; the caller barriers. */
template <int T>
__device__ __forceinline__ void gg_load_table(uint8_t* lds) {
    constexpr int TB = Gg<T>::TB;
    if constexpr (TB > 0) {
        const r4d_u32x4* src = (T == GG_IQ2_S || T == GG_IQ2_S2) ? (const r4d_u32x4*)(const void*)kGgIq2sGrid
                             : (T == GG_IQ3_S)   ? (const r4d_u32x4*)(const void*)kGgIq3sGrid
                             : (T == GG_IQ2_XXS) ? (const r4d_u32x4*)(const void*)kQgIq2xxsGrid
                             : (T == GG_IQ2_XS)  ? (const r4d_u32x4*)(const void*)kQgIq2xsGrid
                             : (T == GG_IQ1_M)   ? (const r4d_u32x4*)(const void*)kQgIq1GridP1
                                                 : (const r4d_u32x4*)(const void*)kGgIq4nlValues;
        r4d_u32x4* dst = (r4d_u32x4*)lds;
        for (int i = (int)threadIdx.x; i < TB / 16; i += (int)blockDim.x) dst[i] = src[i];
    }
}

/* Eight bf16 activations widened to f32 (exact). `al`: the address is 16-byte aligned. */
__device__ __forceinline__ void gg_x8(const uint16_t* p, bool al, float* v) {
    uint32_t q[4];
    if (al) {
        const r4d_u32x4 t = *(gg_gu128)(const void*)p;
        q[0] = t[0]; q[1] = t[1]; q[2] = t[2]; q[3] = t[3];
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) q[i] = ldg_u16(p + 2 * i) | (ldg_u16(p + 2 * i + 1) << 16);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) { v[2 * i] = bf16w_lo(q[i]); v[2 * i + 1] = bf16w_hi(q[i]); }
}

/* The same eight bf16 as four bf16-pair dwords, unconverted. */
__device__ __forceinline__ void gg_x8raw(const uint16_t* p, bool al, uint32_t* q) {
    if (al) {
        const r4d_u32x4 t = *(gg_gu128)(const void*)p;
        q[0] = t[0]; q[1] = t[1]; q[2] = t[2]; q[3] = t[3];
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) q[i] = ldg_u16(p + 2 * i) | (ldg_u16(p + 2 * i + 1) << 16);
    }
}

/* ================================================================== gemv (decode) */
constexpr int kGgWaves = 8;
constexpr int kGgThreads = 256;
constexpr int kGgXM = 8;                 /* activation rows a pass */
constexpr int kGgDecodeRows = 48;        /* gemm_nt_ggml / logits_gemm_ggml: rows the decode kernel takes */
constexpr int kGgMaxExpert = 1024;

struct GgGemvArgs {
    const uint16_t* x;
    long long x_ld;                      /* elements */
    const uint8_t* w;                    /* plain weight, or stacked experts */
    const uint8_t* const* wtab;          /* expert table (device pointers), or null */
    long long w_ld;                      /* bytes a weight row */
    long long w_es;                      /* bytes an expert (stacked) */
    void* y;
    long long y_ld;
    const int32_t* sorted;
    const int32_t* off;
    int M;                               /* GEMM: activation rows; MoE: output rows T */
    int N, K;
    int XM;                              /* activation rows a pass, <= kGgXM */
    int XLM;                             /* rows whose whole K fits the LDS buffer (0..XM) */
    int XR;                              /* floats a whole staged row (K plus its pad) */
    int KC;                              /* values a chunk when the pass's rows do not fit whole */
    int rgpi;                            /* row groups a work item */
    int ipe;                             /* work items an expert (GEMM: in all) */
    int n_expert, top_k, a_sorted, AR, x_al;
    int live_off, x_off;                 /* LDS byte offsets of the live list and the rows */
};

/* A staged row: its values with 4 floats of pad after every 32, so the eight lanes of a block's
 * sub-blocks read different banks. */
__device__ __forceinline__ int gg_xphys(int kk) { return kk + ((kk >> 5) << 2); }

/* ---- G3's folds (plan items B5, B4, B3), each behind its own switch, off by default (see the ops at the end).
 * A folded launch stages its activations from where the op in front of it would have read them, computed as that op
 * computes them, so the GEMM sees the same bf16 values in the same order and its sums are the same bits. XF picks the
 * staging (gg_xf8): 0 is the plain read every base kernel keeps. The folded kernels take GgFoldArgs, which extends
 * GgGemvArgs, so the base kernels' arguments do not change. */
constexpr int kXfNone = 0, kXfRegroup = 1, kXfSilu = 2, kXfAct = 3;
/* B13: two dense GEMMs over the same x and shape in one launch (the shared expert's gate and up): work items
 * [0, ipe) are the first's row groups, [ipe, 2 ipe) the second's, each computed exactly as its own launch would. */
constexpr int kXfPair = 4;
/* B8: a bit beside the fold, the weight reads hinted non-temporal (gg_u16 and the rest, NT). */
constexpr int kXfKind = 7, kXfNt = 8;
struct GgFoldArgs : GgGemvArgs {
    int hv, ng, R;                       /* B5: head_v, n_group (the K heads), n_head_v / n_group */
    const uint16_t* x2;                  /* B4: the up plane (x is the gate), its row pitch and 16-byte alignment */
    long long x2_ld;
    int x2_al;
    const uint8_t* w2;                   /* B13: the second weight (same type, shape and row pitch) and its output */
    void* y2;
};

/* B5: where column c of the regrouped row sits in the delta net's own order (q4g_ssm_regroup): head p = r * ng + k
 * of the regrouped row is head k * R + r of the input. Eight values from c (a multiple of 8) stay in one head. */
__device__ __forceinline__ int gg_regroup_col(const GgFoldArgs& F, int c) {
    const int p = c / F.hv, d = c - p * F.hv, r = p / F.ng, k = p - r * F.ng;
    return (k * F.R + r) * F.hv + d;
}

/* B3: eight values of libr4d's silu_mul over a [gate | up] row (r4d_model_bf16.hip silu_mul_body: the gate's SiLU
 * times up in f32, rounded to bf16 once), from gate column p - xrow and up K columns on; widened exactly. */
__device__ __forceinline__ void gg_silu_x8(const uint16_t* p, int K, bool al, float* v) {
    float gt[8], up[8];
    gg_x8(p, al, gt);
    gg_x8(p + K, al, up);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float g = gt[t];
        v[t] = bf16_to_f32(f32_to_bf16((g / (1.0f + expf(-g))) * up[t]));
    }
}

/* Eight staged values from column c of a row (`xrow`, pass row `row`), as the folded op in front computes them. */
template <int XF>
__device__ __forceinline__ void gg_xf8(const GgGemvArgs& A, const uint16_t* xrow, int row, int c, float* v) {
    const GgFoldArgs& F = static_cast<const GgFoldArgs&>(A);
    (void)row;
    if constexpr (XF == kXfRegroup) gg_x8(xrow + gg_regroup_col(F, c), A.x_al != 0, v);
    if constexpr (XF == kXfSilu) gg_silu_x8(xrow + c, A.K, A.x_al != 0, v);
    if constexpr (XF == kXfAct) {
        /* B4: libr4d's act_mul with act silu (r4d_encoder_bf16.hip act_of<0>, act_mul_kernel): the SiLU of the gate
         * rounded to bf16, times the up value, rounded to bf16; the bf16 widened exactly, as gg_x8 widens it. */
        float gt[8], up[8];
        gg_x8(xrow + c, A.x_al != 0, gt);
        gg_x8(F.x2 + (long long)row * F.x2_ld + c, F.x2_al != 0, up);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float g = bf16_to_f32(f32_to_bf16(gt[t] / (1.0f + expf(-gt[t]))));
            v[t] = bf16_to_f32(f32_to_bf16(g * up[t]));
        }
    }
}

/* The activation row a pass row reads (null: a dropped slot, a row of zeros). */
template <bool MOE>
__device__ __forceinline__ const uint16_t* gg_xrow(const GgGemvArgs& A, int i) {
    int row;
    if constexpr (MOE) row = gg_moe_tok(A.sorted, i, A.top_k, A.a_sorted, A.AR);
    else row = i;
    return row >= 0 ? A.x + (long long)row * A.x_ld : nullptr;
}

/* Values [k0, k1) of rows p0 .. p0 + mc - 1 widened into LDS by the block, `xr` floats a row. */
template <bool MOE, int XF = kXfNone, int NTH = kGgThreads>
__device__ __forceinline__ void gg_stage(const GgGemvArgs& A, float* xs, int p0, int mc, int k0,
                                         int k1, int xr) {
    const int c8n = (k1 - k0) >> 3;
    for (int idx = (int)threadIdx.x; idx < mc * c8n; idx += NTH) {
        const int m = idx / c8n, kk = (idx - m * c8n) << 3;
        const uint16_t* xrow = gg_xrow<MOE>(A, p0 + m);
        float v[8];
        if (xrow) {
            if constexpr (XF == kXfNone) gg_x8(xrow + k0 + kk, A.x_al != 0, v);
            else gg_xf8<XF>(A, xrow, p0 + m, k0 + kk, v);
        } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) v[t] = 0.0f;
        }
        float* d = xs + m * xr + gg_xphys(kk);
        *(float4*)d = make_float4(v[0], v[1], v[2], v[3]);
        *(float4*)(d + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }
}

/* One unit of RPW rows into the sums; the staged rows hold values from kb on, xr floats a row. */
template <int T, int RPW>
__device__ __forceinline__ void gg_unit(const uint32_t (&raw)[RPW][Gg<T>::NR], int U,
                                        const float* xs, int xr, int kb, int mc, const void* tab,
                                        const bool (&ok)[RPW], float (&acc)[RPW][kGgXM]) {
    using Q = Gg<T>;
    const int b = U / Q::UPB, u = U - b * Q::UPB;
    gg_for<4>([&](auto gi) {
        constexpr int G = decltype(gi)::value;
        const int kk = b * Q::QK + Q::goff(u, G) - kb;
        float w[RPW][8];
#pragma unroll
        for (int r = 0; r < RPW; ++r)
            if (ok[r]) Q::template dec<G>(raw[r], u, tab, w[r]);
#pragma unroll
        for (int m = 0; m < kGgXM; ++m) {
            if (m < mc) {
                const float* xp = xs + m * xr + gg_xphys(kk);
                const float4 a = *(const float4*)xp;
                const float4 c = *(const float4*)(xp + 4);
                const float xv[8] = { a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w };
#pragma unroll
                for (int r = 0; r < RPW; ++r)
                    if (ok[r]) {
#pragma unroll
                        for (int t = 0; t < 8; ++t) acc[r][m] += xv[t] * w[r][t];
                    }
            }
        }
    });
}

/* Units [U0, U1) of rows n0.. into the sums: lane = unit mod 32 (U0 a multiple of 32), UF units
 * a lane in flight (eight for the three-word I-quant units, two for the K-quants' and q8_0's). A
 * lane's units and their order are the same whether K is staged whole or in chunks of a multiple
 * of 32 units, so the bits do not depend on M or on the path. */
template <int T, int RPW, bool NT = false>
__device__ __forceinline__ void gg_row(const GgGemvArgs& A, const uint8_t* wb, const float* xs,
                                       int xr, int kb, int U0, int U1, int n0, int mc, int lane,
                                       const void* tab, float (&acc)[RPW][kGgXM]) {
    using Q = Gg<T>;
    constexpr int UF = Q::NR <= 4 ? (RPW == 1 ? 8 : 4) : 2;
    bool ok[RPW];
    const uint8_t* wr[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        ok[r] = n0 + r < A.N;
        wr[r] = wb + (long long)(ok[r] ? n0 + r : 0) * A.w_ld;
    }
    for (int U = U0 + lane; U < U1; U += 32 * UF) {
        uint32_t raw[UF][RPW][Q::NR];
        gg_for<UF>([&](auto fi) {
            constexpr int F = decltype(fi)::value;
            const int V = U + 32 * F;
            if (V < U1) {
                const int b = V / Q::UPB;
#pragma unroll
                for (int r = 0; r < RPW; ++r)
                    if (ok[r]) Q::template load<NT>(wr[r] + (long long)b * Q::BB, V - b * Q::UPB, raw[F][r]);
            }
        });
        gg_for<UF>([&](auto fi) {
            constexpr int F = decltype(fi)::value;
            const int V = U + 32 * F;
            if (V < U1) gg_unit<T, RPW>(raw[F], V, xs, xr, kb, mc, tab, ok, acc);
        });
    }
}

/* ---- B6: the dense decode rows' loads issued earlier (Q4G_GV_EARLY, plan item 4).
 *
 * PF, a bit set, picks where the loads of gg_row issue; the arithmetic is gg_row's and gg_stage's to the bit:
 *   bit 0 (early): the block's first weight load group, the type's LDS table and the first pass's staged
 *     activations are all loaded before any of them is stored or decoded, then one barrier. Today the three wait
 *     one behind the other (table, barrier, staging, barrier, weights).
 *   bit 1 (next): in gg_row_pf each load group after the first issues before the group in front of it decodes.
 * PF 0 is the kernel as it was. Every value is loaded from the same address as before, of memory no launch writes
 * during a decode step (weights) or that this launch only reads (x, the tables), and is decoded, widened and summed
 * by the same code in the same order, so the outputs are the same bits. The only other loads are in-bounds reads
 * whose results are never used (gg_ldgrp_all, gg_stage_ld). Dense rows only (MOE false). */
template <int T, int RPW>
constexpr int kGgUF = Gg<T>::NR <= 4 ? (RPW == 1 ? 8 : 4) : 2;      /* gg_row's UF */

/* The same group with every load issued: a unit past U1 reads unit U1 - 1 and a row past N row 0 (gg_rowptr), and
 * neither is decoded. With no load behind a branch the compiler knows how many are in flight and waits for the ones
 * it needs (s_wait_loadcnt N), not for all. U1 >= 1. */
template <int T, int RPW, bool NT = false>
__device__ __forceinline__ void gg_ldgrp_all(const uint8_t* const (&wr)[RPW], int U, int U1,
                                             uint32_t (&raw)[kGgUF<T, RPW>][RPW][Gg<T>::NR]) {
    using Q = Gg<T>;
    gg_for<kGgUF<T, RPW>>([&](auto fi) {
        constexpr int F = decltype(fi)::value;
        const int V = min(U + 32 * F, U1 - 1);
        const int b = V / Q::UPB;
#pragma unroll
        for (int r = 0; r < RPW; ++r) Q::template load<NT>(wr[r] + (long long)b * Q::BB, V - b * Q::UPB, raw[F][r]);
    });
}

/* A lane's load group at U of rows n0.. (units U + 32 F < U1), exactly as gg_row's loop body loads it. */
template <int T, int RPW, bool NT = false>
__device__ __forceinline__ void gg_ldgrp(const uint8_t* const (&wr)[RPW], const bool (&ok)[RPW], int U, int U1,
                                         uint32_t (&raw)[kGgUF<T, RPW>][RPW][Gg<T>::NR]) {
    using Q = Gg<T>;
    gg_for<kGgUF<T, RPW>>([&](auto fi) {
        constexpr int F = decltype(fi)::value;
        const int V = U + 32 * F;
        if (V < U1) {
            const int b = V / Q::UPB;
#pragma unroll
            for (int r = 0; r < RPW; ++r)
                if (ok[r]) Q::template load<NT>(wr[r] + (long long)b * Q::BB, V - b * Q::UPB, raw[F][r]);
        }
    });
}

template <int T, int RPW>
__device__ __forceinline__ void gg_rowptr(const GgGemvArgs& A, const uint8_t* wb, int n0, bool (&ok)[RPW],
                                          const uint8_t* (&wr)[RPW]) {
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        ok[r] = n0 + r < A.N;
        wr[r] = wb + (long long)(ok[r] ? n0 + r : 0) * A.w_ld;
    }
}

/* gg_row with its loads moved (PF above): `pre` is the first group, already loaded by gg_ldgrp with this U0 + lane,
 * U1, n0 and wb, when `use_pre`. Same units, same gg_unit calls in the same order. */
template <int T, int RPW, int PF, bool NT = false>
__device__ __forceinline__ void gg_row_pf(const GgGemvArgs& A, const uint8_t* wb, const float* xs, int xr, int kb,
                                          int U0, int U1, int n0, int mc, int lane, const void* tab,
                                          float (&acc)[RPW][kGgXM],
                                          const uint32_t (&pre)[kGgUF<T, RPW>][RPW][Gg<T>::NR], bool use_pre) {
    using Q = Gg<T>;
    constexpr int UF = kGgUF<T, RPW>;
    bool ok[RPW];
    const uint8_t* wr[RPW];
    gg_rowptr<T, RPW>(A, wb, n0, ok, wr);
    int U = U0 + lane;
    if (U >= U1) return;                              /* gg_row's loop would not run */
    uint32_t raw[UF][RPW][Q::NR];
    if (use_pre) {
#pragma unroll
        for (int f = 0; f < UF; ++f)
#pragma unroll
            for (int r = 0; r < RPW; ++r)
#pragma unroll
                for (int i = 0; i < Q::NR; ++i) raw[f][r][i] = pre[f][r][i];
    } else {
        gg_ldgrp<T, RPW, NT>(wr, ok, U, U1, raw);
    }
    auto dec = [&](int Ud, const uint32_t (&rw)[UF][RPW][Q::NR]) {
        gg_for<UF>([&](auto fi) {
            constexpr int F = decltype(fi)::value;
            const int V = Ud + 32 * F;
            if (V < U1) gg_unit<T, RPW>(rw[F], V, xs, xr, kb, mc, tab, ok, acc);
        });
    };
    for (;;) {
        const int Un = U + 32 * UF;
        if constexpr ((PF & 2) != 0) {
            if (Un < U1) {
                uint32_t nx[UF][RPW][Q::NR];
                gg_ldgrp_all<T, RPW, NT>(wr, Un, U1, nx);   /* the next group in flight while this one decodes */
                dec(U, raw);
#pragma unroll
                for (int f = 0; f < UF; ++f)
#pragma unroll
                    for (int r = 0; r < RPW; ++r)
#pragma unroll
                        for (int i = 0; i < Q::NR; ++i) raw[f][r][i] = nx[f][r][i];
                U = Un;
                continue;
            }
            dec(U, raw);
            break;
        } else {
            dec(U, raw);
            if (Un >= U1) break;
            U = Un;
            gg_ldgrp<T, RPW, NT>(wr, ok, U, U1, raw);
        }
    }
}

/* At most 4 x 16 bytes of activations a thread: a pass's staged values, whole or its first chunk, are mc * c8n <=
 * 1024 eight-value pieces (gg_xbuf: mc x (K + K / 8) <= 9216 floats, or xm x (KC + KC / 8) <= 9216). */
constexpr int kGgPreX = 4;

/* gg_stage's loads for values [0, k1) of rows 0 .. mc - 1 (dense: every row present), into registers; a piece past
 * the end reads piece 0 again and is not stored (every load issued, as gg_ldgrp_all). */
template <int XF = kXfNone>
__device__ __forceinline__ void gg_stage_ld(const GgGemvArgs& A, int mc, int k1, uint32_t (&q)[kGgPreX][4]) {
    static_assert(XF == kXfNone || XF == kXfRegroup, "B6's early staging: plain or regrouped reads");
    const int c8n = k1 >> 3;
    const uint16_t* p[kGgPreX];
#pragma unroll
    for (int j = 0; j < kGgPreX; ++j) {
        int idx = (int)threadIdx.x + j * kGgThreads;
        idx = idx < mc * c8n ? idx : 0;
        const int m = idx / c8n, kk = (idx - m * c8n) << 3;
        if constexpr (XF == kXfNone) p[j] = A.x + (long long)m * A.x_ld + kk;
        else p[j] = A.x + (long long)m * A.x_ld + gg_regroup_col(static_cast<const GgFoldArgs&>(A), kk);
    }
    /* gg_x8raw's alignment test once for all four, so the loads issue back to back with no wait between them. */
    if (A.x_al != 0) {
#pragma unroll
        for (int j = 0; j < kGgPreX; ++j) gg_x8raw(p[j], true, q[j]);
    } else {
#pragma unroll
        for (int j = 0; j < kGgPreX; ++j) gg_x8raw(p[j], false, q[j]);
    }
}

/* ... and their stores, as gg_stage stores them (gg_x8's widening: exact). */
__device__ __forceinline__ void gg_stage_st(float* xs, int mc, int k1, int xr, const uint32_t (&q)[kGgPreX][4]) {
    const int c8n = k1 >> 3;
#pragma unroll
    for (int j = 0; j < kGgPreX; ++j) {
        const int idx = (int)threadIdx.x + j * kGgThreads;
        if (idx < mc * c8n) {
            const int m = idx / c8n, kk = (idx - m * c8n) << 3;
            float v[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) { v[2 * i] = bf16w_lo(q[j][i]); v[2 * i + 1] = bf16w_hi(q[j][i]); }
            float* d = xs + m * xr + gg_xphys(kk);
            *(float4*)d = make_float4(v[0], v[1], v[2], v[3]);
            *(float4*)(d + 4) = make_float4(v[4], v[5], v[6], v[7]);
        }
    }
}

/* The type's LDS table (gg_load_table) split into its load and its store: at most one 16-byte piece a thread for
 * the dense types (TB <= 4096). */
template <int T>
__device__ __forceinline__ r4d_u32x4 gg_table_ld() {
    constexpr int TB = Gg<T>::TB;
    r4d_u32x4 v = { 0u, 0u, 0u, 0u };
    if constexpr (TB > 0) {
        static_assert(TB / 16 <= kGgThreads, "one piece a thread");
        const r4d_u32x4* src = (T == GG_IQ2_S)   ? (const r4d_u32x4*)(const void*)kGgIq2sGrid
                             : (T == GG_IQ3_S)   ? (const r4d_u32x4*)(const void*)kGgIq3sGrid
                             : (T == GG_IQ2_XXS) ? (const r4d_u32x4*)(const void*)kQgIq2xxsGrid
                             : (T == GG_IQ2_XS)  ? (const r4d_u32x4*)(const void*)kQgIq2xsGrid
                             : (T == GG_IQ1_M)   ? (const r4d_u32x4*)(const void*)kQgIq1GridP1
                                                 : (const r4d_u32x4*)(const void*)kGgIq4nlValues;
        v = src[(int)threadIdx.x < TB / 16 ? threadIdx.x : 0];   /* every thread loads; TB / 16 of them store */
    }
    return v;
}
template <int T>
__device__ __forceinline__ void gg_table_st(uint8_t* lds, r4d_u32x4 v) {
    constexpr int TB = Gg<T>::TB;
    if constexpr (TB > 0)
        if ((int)threadIdx.x < TB / 16) ((r4d_u32x4*)lds)[threadIdx.x] = v;
}

/* PF: B6's load placement (above), dense rows only; 0 is the kernel as it was. */
template <int T, int RPW, bool MOE, typename OT, int PF = 0>
__global__ __launch_bounds__(kGgThreads) void gg_gemv_kernel(GgGemvArgs A) {
    constexpr int XF = kXfNone;
    constexpr int GW = kGgWaves;                    /* waves a block (B18's kernel below has 4) */
#include "q4g_gemv_body.inc"
}

/* B18 (Q4G_GV_W4): the plain dense rows, one row a wave, in four-wave blocks (launched with 128 threads). Its own
 * kernel, so gg_gemv_kernel's instantiations keep their names and code. Each row keeps its one wave, its lanes and
 * its unit order, so its sums are the same bits. */
template <int T>
__global__ __launch_bounds__(4 * 32) void gg_gemv_w4_kernel(GgGemvArgs A) {
    constexpr int RPW = 1, PF = 0, XF = kXfNone, GW = 4;
    constexpr bool MOE = false;
    using OT = uint16_t;
#include "q4g_gemv_body.inc"
}

/* The folded forms (XF above): the same body over GgFoldArgs. */
template <int T, int RPW, bool MOE, typename OT, int PF, int XF>
__global__ __launch_bounds__(kGgThreads) void gg_gemv_x_kernel(GgFoldArgs A) {
    constexpr int GW = kGgWaves;
#include "q4g_gemv_body.inc"
}

/* ================================================================== tiled (prefill) */
constexpr int kTN = 128, kTP = 132;   /* tile columns (weight rows), LDS row floats of Ws */

/* BM activation rows x 128 weight rows a block. BM 128: 8 x 8 outputs a thread; BM 32: 4 x 4. Each
 * output is the same chain at either height (slabs in order, the slab's 32 values in order), so
 * the bits do not depend on BM. */
template <int T, int BM, bool MOE, typename OT>
__global__ __launch_bounds__(kGgThreads) void gg_tiled_kernel(GgTiledArgs A) {
    using Q = Gg<T>;
    static_assert(BM == 32 || BM == 128, "a tile is 32 or 128 rows");
    constexpr int TM = BM == 128 ? 8 : 4, TN = BM == 128 ? 8 : 4;
    constexpr int TXN = kTN / TN;                   /* threads across the columns */
    constexpr int XP = BM + 4;                      /* LDS row floats of Xs */
    extern __shared__ __attribute__((aligned(16))) uint8_t gg_smem[];
    __shared__ int s_e, s_r0, s_r1;
    __shared__ int s_tok[BM];
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    gg_load_table<T>(gg_smem);
    const void* tab = gg_smem;
    float* Ws = (float*)(gg_smem + A.tab_bytes);  /* [32][kTP]: slab value, weight row */
    float* Xs = Ws + 32 * kTP;                      /* [32][XP]: slab value, activation row */
    int e = 0, r0, r1;
    if constexpr (MOE) {
        /* Slot blockIdx.x -> (expert, its tile): the experts' tile counts scanned a wave of 32 at
         * a time. */
        if (wave == 0) {
            if (lane == 0) s_e = -1;
            const uint32_t slot = blockIdx.x;
            uint32_t base = 0;
            for (int e0 = 0; e0 < A.n_expert; e0 += 32) {
                const int ee = e0 + lane;
                int s = 0, t = 0;
                if (ee < A.n_expert) gg_range(A.off, ee, A.n_expert, A.M, &s, &t);
                const uint32_t tiles = (uint32_t)((t - s + BM - 1) / BM);
                const uint32_t inc = r4d_wave_prefix_u32(tiles, lane);
                const uint32_t tot = (uint32_t)__builtin_amdgcn_readlane((int)inc, 31);
                if (slot < base + tot) {
                    if (slot >= base + inc - tiles && slot < base + inc) {
                        s_e = ee;
                        s_r0 = s + (int)(slot - (base + inc - tiles)) * BM;
                        s_r1 = min(s_r0 + BM, t);
                    }
                    break;
                }
                base += tot;
            }
        }
        __syncthreads();
        e = s_e;
        if (e < 0) return;
        r0 = s_r0;
        r1 = s_r1;
    } else {
        r0 = (int)blockIdx.x * BM;
        r1 = min(r0 + BM, A.M);
    }
    if (tid < BM) {
        const int i = r0 + tid;
        int tk = -1;
        if (i < r1) {
            if constexpr (MOE) tk = gg_moe_tok(A.sorted, i, A.top_k, A.a_sorted, A.AR);
            else tk = i;
        }
        s_tok[tid] = tk;
    }
    __syncthreads();

    const int n0 = (int)blockIdx.y * kTN;
    const uint8_t* wb = A.w;
    if constexpr (MOE) wb = A.wtab ? A.wtab[e] : A.w + (long long)e * A.w_es;
    const int S = A.K / Q::QK * Q::UPB;
    /* Waves 0..3 decode a weight row each a slab, the next BM threads widen an activation row
     * each. */
    const bool wrole = tid < kTN;
    const bool xrole = tid >= kTN && tid < kTN + BM;
    const int ri = wrole ? tid : (xrole ? tid - kTN : 0);
    const bool nok = n0 + ri < A.N;
    const uint8_t* wrow = wb + (long long)(nok ? n0 + ri : 0) * A.w_ld;
    const int tokr = xrole ? s_tok[ri] : -1;
    const uint16_t* xrow = A.x + (long long)(tokr >= 0 ? tokr : 0) * A.x_ld;
    /* One prefetch register set for both roles: a unit's raw words, or four groups of eight bf16
     * (four dwords each), so the live set across the slab's multiply-adds is the larger, not the
     * sum. */
    constexpr int PF = Q::NR > 16 ? Q::NR : 16;
    uint32_t pf[PF];
    auto prefetch = [&](int s) {
        const int b = s / Q::UPB, u = s - b * Q::UPB;
        if (wrole) {
            if (nok) Q::load(wrow + (long long)b * Q::BB, u, pf);
        } else if (tokr >= 0) {
            gg_for<4>([&](auto gi) {
                constexpr int G = decltype(gi)::value;
                gg_x8raw(xrow + b * Q::QK + Q::goff(u, G), A.x_al != 0, pf + 4 * G);
            });
        }
    };
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    const int ty = tid / TXN, tx = tid % TXN;
    prefetch(0);
    for (int s = 0; s < S; ++s) {
        const int u = s - (s / Q::UPB) * Q::UPB;
        if (wrole) {
            gg_for<4>([&](auto gi) {
                constexpr int G = decltype(gi)::value;
                float w[8];
                if (nok) {
                    Q::template dec<G>(pf, u, tab, w);
                } else {
#pragma unroll
                    for (int t = 0; t < 8; ++t) w[t] = 0.0f;
                }
#pragma unroll
                for (int t = 0; t < 8; ++t) Ws[(8 * G + t) * kTP + ri] = w[t];
            });
        } else if (xrole) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint32_t q = tokr >= 0 ? pf[i] : 0u;
                Xs[(2 * i) * XP + ri] = bf16w_lo(q);
                Xs[(2 * i + 1) * XP + ri] = bf16w_hi(q);
            }
        }
        lds_barrier();
        if (s + 1 < S) prefetch(s + 1);
#pragma unroll 2
        for (int kk = 0; kk < 32; ++kk) {
            float av[TM], bv[TN];
#pragma unroll
            for (int i = 0; i < TM; i += 4) {
                const float4 v = *(const float4*)(Xs + kk * XP + ty * TM + i);
                av[i] = v.x; av[i + 1] = v.y; av[i + 2] = v.z; av[i + 3] = v.w;
            }
#pragma unroll
            for (int j = 0; j < TN; j += 4) {
                const float4 v = *(const float4*)(Ws + kk * kTP + tx * TN + j);
                bv[j] = v.x; bv[j + 1] = v.y; bv[j + 2] = v.z; bv[j + 3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += av[i] * bv[j];
        }
        lds_barrier();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int lr = ty * TM + i, row = r0 + lr;
        if (row >= r1) continue;
        const bool live_row = s_tok[lr] >= 0;
        OT* yr = (OT*)A.y + (long long)row * A.y_ld;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + tx * TN + j;
            if (n < A.N) gg_put(yr + n, live_row ? acc[i][j] : 0.0f);
        }
    }
}

/* ================================================================== embed_lookup */
template <int T>
__global__ __launch_bounds__(kGgThreads) void gg_embed_kernel(const int32_t* tok, const uint8_t* w,
                                                              long long w_ld, uint16_t* x,
                                                              long long x_ld, int M, int E, int V,
                                                              long long voff, float mult) {
    using Q = Gg<T>;
    extern __shared__ __attribute__((aligned(16))) uint8_t gg_smem[];
    gg_load_table<T>(gg_smem);
    __syncthreads();
    const void* tab = gg_smem;
    const int nU = E / Q::QK * Q::UPB;
    for (int m = (int)blockIdx.x; m < M; m += (int)gridDim.x) {
        const long long id = (long long)tok[m] - voff;
        uint16_t* xr = x + (long long)m * x_ld;
        if (id < 0 || id >= V) {
            for (int k = (int)threadIdx.x; k < E; k += kGgThreads) xr[k] = 0;
            continue;
        }
        const uint8_t* wr = w + id * w_ld;
        for (int U = (int)threadIdx.x; U < nU; U += kGgThreads) {
            const int b = U / Q::UPB, u = U - b * Q::UPB;
            uint32_t raw[Q::NR];
            Q::load(wr + (long long)b * Q::BB, u, raw);
            gg_for<4>([&](auto gi) {
                constexpr int G = decltype(gi)::value;
                float v[8];
                Q::template dec<G>(raw, u, tab, v);
                uint16_t* d = xr + b * Q::QK + Q::goff(u, G);
#pragma unroll
                for (int t = 0; t < 8; ++t) gg_put(d + t, v[t] * mult);
            });
        }
    }
}

/* ================================================================== host side */
struct GgType {
    const char* name;
    int t, qk, bb, tb;
};
constexpr GgType kGgTypes[] = {
    { "q4_K", GG_Q4_K, 256, 144, 0 },    { "iq4_xs", GG_IQ4_XS, 256, 136, 64 },
    { "iq2_s", GG_IQ2_S, 256, 82, 8192 }, { "iq3_s", GG_IQ3_S, 256, 110, 2048 },
    { "q2_0", GG_Q2_0, 64, 18, 0 },      { "iq4_nl", GG_IQ4_NL, 32, 18, 64 },
    /* K56: only a row Q4G_GV_K56 adds names these types (q4g_plugin.cpp), and only on gg_gemm's decode band. */
    { "q5_K", GG_Q5_K, 256, 176, 0 },    { "q6_K", GG_Q6_K, 256, 210, 0 },
    { "iq2_xxs", GG_IQ2_XXS, 256, 66, 2048 }, { "iq2_xs", GG_IQ2_XS, 256, 74, 4096 },
    { "iq1_m", GG_IQ1_M, 256, 56, 16384 },    { "q3_K", GG_Q3_K, 256, 110, 0 },
    { "q4_0", GG_Q4_0, 32, 18, 0 },      { "q5_0", GG_Q5_0, 32, 22, 0 },
};
const GgType* gg_type(const char* s) {
    if (!s) return nullptr;
    for (const GgType& t : kGgTypes)
        if (!std::strcmp(t.name, s)) return &t;
    return nullptr;
}
int gg_tab_bytes(int t) {
    switch (t) {
    case GG_IQ4_XS: return Gg<GG_IQ4_XS>::TB;
    case GG_IQ2_S: return Gg<GG_IQ2_S>::TB;
    case GG_IQ2_S2: return Gg<GG_IQ2_S2>::TB;
    case GG_IQ3_S: return Gg<GG_IQ3_S>::TB;
    case GG_IQ4_NL: return Gg<GG_IQ4_NL>::TB;
    case GG_IQ2_XXS: return Gg<GG_IQ2_XXS>::TB;
    case GG_IQ2_XS: return Gg<GG_IQ2_XS>::TB;
    case GG_IQ1_M: return Gg<GG_IQ1_M>::TB;
    default: return 0;
    }
}
long long gg_r16(long long v) { return (v + 15) / 16 * 16; }

/* The activation rows staged whole in LDS: a row is K floats plus a pad of 4 every 32 (XR), and
 * as many rows as fit 36 KiB, at most `xm` (0 when one row does not fit). Past that a pass's rows
 * are staged in chunks of KC values, a multiple of 1024 (32 units of 32), as many as fit the same
 * 36 KiB for `xm` rows. Returns the buffer's floats. */
long long gg_xbuf(int xm, long long K, int* xlm, int* xr, int* kc) {
    *xr = (int)(K + K / 8);
    const long long f = 9216 / (K + K / 8);
    *xlm = (int)(f < xm ? f : xm);
    long long c = 9216 / ((long long)xm * 1152);
    if (c < 1) c = 1;
    const long long kr = (K + 1023) / 1024 * 1024;
    *kc = (int)(1024LL * c < kr ? 1024LL * c : kr);
    const long long whole = (long long)*xlm * *xr, chunk = (long long)xm * (*kc + *kc / 8);
    return *xlm >= xm ? whole : (whole > chunk ? whole : chunk);
}

bool gg_inner1(const RadTensor* t) { return t->rank < 2 || t->shape[t->rank - 1] == 1 || t->stride[t->rank - 1] == 1; }
bool gg_al16(const void* p, long long ld) { return ((uintptr_t)p & 15u) == 0 && ld % 8 == 0; }

template <int T>
int gg_launch_gemv_t(RadStream s, int rpw, bool moe, bool f32out, const GgGemvArgs& A, unsigned grid,
                     unsigned lds, int pf) {
    /* B6: the dense bf16 rows of the three types at one row a wave (M = 1, 2: decode and a depth-1 verify), with
     * their loads moved (gg_gemv_kernel's PF). M >= 3 keeps the base kernel and its register count. */
    if constexpr (T == GG_Q4_K || T == GG_IQ4_XS || T == GG_IQ4_NL) {
        if (pf != 0 && rpw == 1 && !moe && !f32out) {
#define GG_PF_X(P) R4D_EMIT(s, (gg_gemv_kernel<T, 1, false, uint16_t, P>), dim3(grid), dim3(kGgThreads), lds, A)
            switch (pf) {
            case 1: return GG_PF_X(1);
            case 2: return GG_PF_X(2);
            default: return GG_PF_X(3);
            }
#undef GG_PF_X
        }
    }
    /* B14 (Q4G_GV_ROWS=3): the plain dense iq4_nl rows, three a wave; 2 takes the RPW 2 kernel below. */
    if constexpr (T == GG_IQ4_NL)
        if (rpw == 3 && !moe && !f32out)
            return R4D_EMIT(s, (gg_gemv_kernel<T, 3, false, uint16_t>), dim3(grid), dim3(kGgThreads), lds, A);
    if (moe) {
        if (rpw == 2 && T != GG_F32)
            return R4D_EMIT(s, (gg_gemv_kernel<T, (T == GG_F32 ? 1 : 2), true, uint16_t>), dim3(grid), dim3(kGgThreads), lds, A);
        return R4D_EMIT(s, (gg_gemv_kernel<T, 1, true, uint16_t>), dim3(grid), dim3(kGgThreads), lds, A);
    }
    if (f32out) {
        if (rpw == 2 && T != GG_F32)
            return R4D_EMIT(s, (gg_gemv_kernel<T, (T == GG_F32 ? 1 : 2), false, float>), dim3(grid), dim3(kGgThreads), lds, A);
        return R4D_EMIT(s, (gg_gemv_kernel<T, 1, false, float>), dim3(grid), dim3(kGgThreads), lds, A);
    }
    /* RPW (Q4G_GV_RPW_M3=4): four weight rows a wave on the plain dense rows; gg_gemm asks for it only there. */
    if (rpw == 4 && T != GG_F32)
        return R4D_EMIT(s, (gg_gemv_kernel<T, (T == GG_F32 ? 1 : 4), false, uint16_t>), dim3(grid), dim3(kGgThreads), lds, A);
    if (rpw == 2 && T != GG_F32)
        return R4D_EMIT(s, (gg_gemv_kernel<T, (T == GG_F32 ? 1 : 2), false, uint16_t>), dim3(grid), dim3(kGgThreads), lds, A);
    return R4D_EMIT(s, (gg_gemv_kernel<T, 1, false, uint16_t>), dim3(grid), dim3(kGgThreads), lds, A);
}

template <int T>
int gg_launch_tiled_t(RadStream s, int bm, bool moe, bool f32out, const GgTiledArgs& A, dim3 grid,
                      unsigned lds) {
    if (bm == 32) {
        if (moe) return R4D_EMIT(s, (gg_tiled_kernel<T, 32, true, uint16_t>), grid, dim3(kGgThreads), lds, A);
        if (f32out) return R4D_EMIT(s, (gg_tiled_kernel<T, 32, false, float>), grid, dim3(kGgThreads), lds, A);
        return R4D_EMIT(s, (gg_tiled_kernel<T, 32, false, uint16_t>), grid, dim3(kGgThreads), lds, A);
    }
    if (moe) return R4D_EMIT(s, (gg_tiled_kernel<T, 128, true, uint16_t>), grid, dim3(kGgThreads), lds, A);
    if (f32out) return R4D_EMIT(s, (gg_tiled_kernel<T, 128, false, float>), grid, dim3(kGgThreads), lds, A);
    return R4D_EMIT(s, (gg_tiled_kernel<T, 128, false, uint16_t>), grid, dim3(kGgThreads), lds, A);
}

int gg_launch_gemv(RadStream s, int ty, int rpw, bool moe, bool f32out, const GgGemvArgs& A,
                   unsigned grid, unsigned lds, int pf = 0) {
#define GG_CALL_GEMV(T) gg_launch_gemv_t<T>(s, rpw, moe, f32out, A, grid, lds, pf)
    switch (ty) {
    case GG_Q4_K: return GG_CALL_GEMV(GG_Q4_K);
    case GG_IQ4_XS: return GG_CALL_GEMV(GG_IQ4_XS);
    case GG_IQ2_S: return GG_CALL_GEMV(GG_IQ2_S);
    case GG_IQ2_S2: return GG_CALL_GEMV(GG_IQ2_S2);
    case GG_IQ3_S: return GG_CALL_GEMV(GG_IQ3_S);
    case GG_Q2_0: return GG_CALL_GEMV(GG_Q2_0);
    case GG_IQ4_NL: return GG_CALL_GEMV(GG_IQ4_NL);
    case GG_Q5_K: return GG_CALL_GEMV(GG_Q5_K);
    case GG_Q6_K: return GG_CALL_GEMV(GG_Q6_K);
    case GG_IQ2_XXS: return GG_CALL_GEMV(GG_IQ2_XXS);
    case GG_IQ2_XS: return GG_CALL_GEMV(GG_IQ2_XS);
    case GG_IQ1_M: return GG_CALL_GEMV(GG_IQ1_M);
    case GG_Q3_K: return GG_CALL_GEMV(GG_Q3_K);
    case GG_Q4_0: return GG_CALL_GEMV(GG_Q4_0);
    case GG_Q5_0: return GG_CALL_GEMV(GG_Q5_0);
    case GG_F32: return GG_CALL_GEMV(GG_F32);
    default: return R4D_NO(RAD_E_DTYPE);
    }
#undef GG_CALL_GEMV
}

/* B8 switches, read once at load (off by default): Q4G_NT_DENSE=1 the dense decode rows (and B5's and
 * B4's folded ones), Q4G_NT_MOE=1 the expert decode kernels (including B3's
 * folded form), each with every weight read hinted non-temporal. */
int q4g_nt_flag(const char* n, const char* what) {
    const char* e = std::getenv(n);
    const int on = e && std::atoi(e) == 1 ? 1 : 0;
    if (on) std::fprintf(stderr, "q4g: %s=1: %s weight reads hinted non-temporal\n", n, what);
    return on;
}
static const int q4g_nt_dense = q4g_nt_flag("Q4G_NT_DENSE", "dense decode");
static const int q4g_nt_moe = q4g_nt_flag("Q4G_NT_MOE", "expert decode");
/* The types gg_launch_x dispatches. */
inline bool gg_x_type(int ty) {
    return ty == GG_Q4_K || ty == GG_IQ4_XS || ty == GG_IQ2_S || ty == GG_IQ3_S || ty == GG_Q2_0 || ty == GG_IQ4_NL;
}

/* The folded forms (gg_gemv_x_kernel), bf16 out. PF as gg_launch_gemv_t's, for the forms whose staging B6's early
 * loads can take (gg_stage_ld: plain or regrouped). */
template <int T, int XF>
int gg_launch_x_t(RadStream s, int rpw, bool moe, const GgFoldArgs& A, unsigned grid, unsigned lds, int pf) {
    constexpr int XK = XF & kXfKind;
    if constexpr ((T == GG_Q4_K || T == GG_IQ4_XS || T == GG_IQ4_NL) && (XK == kXfRegroup || XK == kXfNone || XK == kXfPair)) {
        if (pf != 0 && rpw == 1 && !moe) {
#define GG_PF_XF(P) R4D_EMIT(s, (gg_gemv_x_kernel<T, 1, false, uint16_t, P, XF>), dim3(grid), dim3(kGgThreads), lds, A)
            switch (pf) {
            case 1: return GG_PF_XF(1);
            case 2: return GG_PF_XF(2);
            default: return GG_PF_XF(3);
            }
#undef GG_PF_XF
        }
    }
    if constexpr (XK != kXfPair) {   /* B13 is dense rows only */
        if (moe) {
            if (rpw == 2) return R4D_EMIT(s, (gg_gemv_x_kernel<T, 2, true, uint16_t, 0, XF>), dim3(grid), dim3(kGgThreads), lds, A);
            return R4D_EMIT(s, (gg_gemv_x_kernel<T, 1, true, uint16_t, 0, XF>), dim3(grid), dim3(kGgThreads), lds, A);
        }
    }
    if (rpw == 2) return R4D_EMIT(s, (gg_gemv_x_kernel<T, 2, false, uint16_t, 0, XF>), dim3(grid), dim3(kGgThreads), lds, A);
    return R4D_EMIT(s, (gg_gemv_x_kernel<T, 1, false, uint16_t, 0, XF>), dim3(grid), dim3(kGgThreads), lds, A);
}

/* The six block types a folded dense op takes (the plugin's own dense rows' types and iq4_nl). */
template <int XF>
int gg_launch_x(RadStream s, int ty, int rpw, bool moe, const GgFoldArgs& A, unsigned grid, unsigned lds,
                int pf) {
#define GG_CALL_X(T) gg_launch_x_t<T, XF>(s, rpw, moe, A, grid, lds, pf)
    switch (ty) {
    case GG_Q4_K: return GG_CALL_X(GG_Q4_K);
    case GG_IQ4_XS: return GG_CALL_X(GG_IQ4_XS);
    case GG_IQ2_S: return GG_CALL_X(GG_IQ2_S);
    case GG_IQ3_S: return GG_CALL_X(GG_IQ3_S);
    case GG_Q2_0: return GG_CALL_X(GG_Q2_0);
    case GG_IQ4_NL: return GG_CALL_X(GG_IQ4_NL);
    case GG_IQ2_S2:   /* B10's iq2_s experts (moe only): B3's silu down and B8's hinted reads */
        if constexpr ((XF & kXfKind) == kXfNone || (XF & kXfKind) == kXfSilu) return GG_CALL_X(GG_IQ2_S2);
        return R4D_NO(RAD_E_DTYPE);
    default: return R4D_NO(RAD_E_DTYPE);
    }
#undef GG_CALL_X
}

int gg_launch_tiled(RadStream s, int ty, int bm, bool moe, bool f32out, const GgTiledArgs& A,
                    dim3 grid, unsigned lds) {
#define GG_CALL_TILED(T) gg_launch_tiled_t<T>(s, bm, moe, f32out, A, grid, lds)
    switch (ty) {
    case GG_Q4_K: return GG_CALL_TILED(GG_Q4_K);
    case GG_IQ4_XS: return GG_CALL_TILED(GG_IQ4_XS);
    case GG_IQ2_S: return GG_CALL_TILED(GG_IQ2_S);
    case GG_IQ2_S2: return GG_CALL_TILED(GG_IQ2_S2);
    case GG_IQ3_S: return GG_CALL_TILED(GG_IQ3_S);
    case GG_Q2_0: return GG_CALL_TILED(GG_Q2_0);
    case GG_IQ4_NL: return GG_CALL_TILED(GG_IQ4_NL);
    case GG_IQ2_XS: return GG_CALL_TILED(GG_IQ2_XS);
    case GG_IQ1_M: return GG_CALL_TILED(GG_IQ1_M);
    case GG_Q3_K: return GG_CALL_TILED(GG_Q3_K);
    case GG_Q4_0: return GG_CALL_TILED(GG_Q4_0);
    case GG_Q5_0: return GG_CALL_TILED(GG_Q5_0);
    case GG_F32: return GG_CALL_TILED(GG_F32);
    default: return R4D_NO(RAD_E_DTYPE);
    }
#undef GG_CALL_TILED
}

int gg_launch_embed(RadStream s, int ty, const int32_t* tok, const uint8_t* w, long long w_ld,
                    uint16_t* x, long long x_ld, int M, int E, int V, long long voff, float mult) {
    const unsigned grid = (unsigned)(M < 4096 ? M : 4096);
    const unsigned lds = (unsigned)gg_r16(gg_tab_bytes(ty));
#define GG_CALL_EMBED(T) \
    R4D_EMIT(s, (gg_embed_kernel<T>), dim3(grid), dim3(kGgThreads), lds, tok, w, w_ld, x, x_ld, M, E, V, voff, mult)
    switch (ty) {
    case GG_Q4_K: return GG_CALL_EMBED(GG_Q4_K);
    case GG_IQ4_XS: return GG_CALL_EMBED(GG_IQ4_XS);
    case GG_IQ2_S: return GG_CALL_EMBED(GG_IQ2_S);
    case GG_IQ3_S: return GG_CALL_EMBED(GG_IQ3_S);
    case GG_Q2_0: return GG_CALL_EMBED(GG_Q2_0);
    case GG_IQ2_XS: return GG_CALL_EMBED(GG_IQ2_XS);
    case GG_IQ1_M: return GG_CALL_EMBED(GG_IQ1_M);
    case GG_Q3_K: return GG_CALL_EMBED(GG_Q3_K);
    case GG_F32: return GG_CALL_EMBED(GG_F32);
    default: return R4D_NO(RAD_E_DTYPE);
    }
#undef GG_CALL_EMBED
}

/* The weight operand of a linear: native blocks (u8, [N, K] declared or [N, row bytes]) or the
 * float logical form [N, K]. Sets the kernel type and the row stride in bytes. */
int gg_weight2(const RadTensor* w, const GgType* gt, long long N, long long K, int* ty, long long* ld) {
    if (!w || !w->data || w->rank != 2 || w->shape[0] != N) return R4D_NO(RAD_E_SHAPE);
    const long long rb = K / gt->qk * gt->bb;
    if (w->dtype == RAD_U8) {
        if (w->shape[1] != rb && w->shape[1] != K) return R4D_NO(RAD_E_SHAPE);
        if ((uintptr_t)w->data & 1u) return R4D_NO(RAD_E_STRIDE);
        *ty = gt->t;
        *ld = rb;
        return RAD_OK;
    }
    if (w->dtype == RAD_F32) {
        if (w->shape[1] != K || !gg_inner1(w) || ((uintptr_t)w->data & 3u)) return R4D_NO(RAD_E_SHAPE);
        *ty = GG_F32;
        *ld = (long long)w->stride[0] * 4;
        return RAD_OK;
    }
    return R4D_NO(RAD_E_DTYPE);
}

/* B6 switches, read once at load (off by default):
 *   Q4G_GV_EARLY=1  bit 0: each dense row block's first loads (weights, table, activations) issue together
 *   Q4G_GV_NEXT=1   bit 1: each weight load group after the first issues before the one in front of it decodes
 *   Q4G_GV_TYPES=q4_K,iq4_xs,iq4_nl (default all three): which types take them.
 */
}  /* namespace */
static const int q4g_gv_pf = (std::getenv("Q4G_GV_EARLY") && std::atoi(std::getenv("Q4G_GV_EARLY")) ? 1 : 0) |
                (std::getenv("Q4G_GV_NEXT") && std::atoi(std::getenv("Q4G_GV_NEXT")) ? 2 : 0);
/* B14 (Q4G_GV_ROWS, plan 0m item 4; off by default, read once at load): the dense iq4_nl decode rows (M = 1, 2) with 32
 * units a row or fewer (K <= 1024; the shared expert's down, K = 640, is 20 units, so lanes 20-31 sit idle) take 2 or
 * 3 rows a wave. Every row keeps lane = unit, its units in the same order
 * through the same gg_unit, and the same r4d_wave_sum, so its outputs are the same bits; the M >= 3 rows already run 2
 * rows a wave through the same code. Plain rows only: B4, B5, B13 and B8 (Q4G_NT_DENSE) keep one row a wave, and B6
 * (Q4G_GV_EARLY / NEXT) does not apply to rows this takes. Any other value is 1, the kernel as it was. */
static int q4g_gv_rows_env() {
    const char* e = std::getenv("Q4G_GV_ROWS");
    const int r = e ? std::atoi(e) : 1;
    if (r != 2 && r != 3) return 1;
    std::fprintf(stderr, "q4g: Q4G_GV_ROWS=%d: dense iq4_nl decode rows at K <= 1024 take %d rows a wave\n", r, r);
    return r;
}
static const int q4g_gv_rows = q4g_gv_rows_env();
/* RPW1 (Q4G_GV_RPW=1, docs/attempts 18 Dec; off by default, read once at load): the dense decode rows keep one weight row a
 * wave at 3 or more token rows, where the kernel otherwise takes two on wide weights (N >= 2048). The 17 Dec traces put
 * the dense rows 22-48 % slower a call at 3 token rows than at 2 for the same weight bytes, the switch to two rows a
 * wave included. Each weight row keeps lane = unit, its units in the same order through the same gg_unit and the same
 * wave sum, so its outputs are the same bits (the RPW template parameter only groups rows a wave). */
static int q4g_gv_rpw_env() {
    const char* e = std::getenv("Q4G_GV_RPW");
    if (!e || std::atoi(e) != 1) return 0;
    std::fprintf(stderr, "q4g: Q4G_GV_RPW=1: dense decode rows keep one weight row a wave at every token count\n");
    return 1;
}
static const int q4g_gv_rpw1 = q4g_gv_rpw_env();
/* RPW (Q4G_GV_RPW_M2 = 1 or 2, Q4G_GV_RPW_M3 = 1, 2 or 4; read once at load): weight rows a wave on the plain dense
 * decode rows of wide weights (N >= 2048) at 2 token rows and at 3 or more. Defaults 1 and 2, the kernel's rule
 * (Q4G_GV_RPW=1 above sets M3 to 1). The 18 Dec bench (tests/gemv_so_bench.cpp) showed the cost a call growing with
 * the token rows, and two rows a wave beating one at 3+ by 3-35 %: each staged activation read from LDS serves
 * RPW weight rows. Same bits, as for RPW1. The folded rows (kXf*) and the f32 rows keep the rule. */
static int q4g_gv_rpw_m(const char* name, int dflt, int a, int b, int c) {
    const char* e = std::getenv(name);
    if (!e) return dflt;
    const int v = std::atoi(e);
    if (v != a && v != b && v != c) return dflt;
    std::fprintf(stderr, "q4g: %s=%d: dense decode rows of wide weights take %d weight rows a wave\n", name, v, v);
    return v;
}
static const int q4g_gv_rpw_m2 = q4g_gv_rpw_m("Q4G_GV_RPW_M2", 1, 1, 2, 2);
static const int q4g_gv_rpw_m3 = q4g_gv_rpw1 ? 1 : q4g_gv_rpw_m("Q4G_GV_RPW_M3", 2, 1, 2, 4);
/* B18 (Q4G_GV_W4=1, plan 0m item 11; off by default, read once at load): the plain dense decode rows (M = 1, 2) of q4_K,
 * iq4_xs and iq4_nl with N <= 1024 (the shared expert's N = 640 gate and up: 80 eight-wave blocks on 64 compute units)
 * launch four-wave blocks instead, 160 of them, so the load spreads more evenly. Each row keeps its wave, its lanes,
 * its units in the same order through the same gg_unit and the same r4d_wave_sum, so its outputs are the same bits.
 * One row a wave only, with B6 (Q4G_GV_EARLY / NEXT) off for the type, and not for B4, B5, B13 or B8's forms. */
static int q4g_gv_w4_env() {
    const char* e = std::getenv("Q4G_GV_W4");
    if (!e || std::atoi(e) != 1) return 0;
    std::fprintf(stderr, "q4g: Q4G_GV_W4=1: dense decode rows at N <= 1024 in four-wave blocks\n");
    return 1;
}
static const int q4g_gv_w4 = q4g_gv_w4_env();
namespace {
int q4g_gv_pf_for(int ty) {
    if (!q4g_gv_pf || !(ty == GG_Q4_K || ty == GG_IQ4_XS || ty == GG_IQ4_NL)) return 0;
    static const char* const e = std::getenv("Q4G_GV_TYPES");
    if (e && !std::strstr(e, ty == GG_Q4_K ? "q4_K" : ty == GG_IQ4_XS ? "iq4_xs" : "iq4_nl")) return 0;
    return q4g_gv_pf;
}

/* gemm_nt_ggml: y[M, N] = x[M, K] . w[N, K]^T. `xf`: a folded op's staging (gg_xf8), decode band only. */
int gg_gemm(const RadArgs* a, RadStream s, const char* nN, const char* nK, bool logits, bool gemv, int xf = kXfNone) {
    /* B4's op (q4g_gemm_nt_ggml_act) has the up plane at operand 2 and y at 3; B13's (q4g_gemm_nt_ggml_pair) the second
     * weight at 2, y at 3 and the second y at 4. */
    const int yi = (xf == kXfAct || xf == kXfPair) ? 3 : 2;
    if (!a || a->n_t < yi + 1 + (xf == kXfPair ? 1 : 0)) return R4D_NO(RAD_E_INVAL);
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *y = r4d_opt(a, yi);
    if (!x || !w || !y || !x->data || !w->data || !y->data) return R4D_NO(RAD_E_INVAL);
    const GgType* gt = gg_type(r4d_gets(a, "type"));
    if (!gt) return R4D_NO(RAD_E_DTYPE);
    const long long N = r4d_geti_or(a, nN, 0), K = r4d_geti_or(a, nK, 0);
    if (N <= 0 || K <= 0 || K % gt->qk || N > 0x7fffffffLL || K > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    /* x is [rows..., K] and y [rows..., N]: the engine passes views with more than two axes. */
    if (x->dtype != RAD_BF16 || y->dtype != (logits ? (uint32_t)RAD_F32 : (uint32_t)RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    long long M = 0, My = 0;
    const long long xp = r4d_rows_pitch(x, K, &M), yp = r4d_rows_pitch(y, N, &My);
    const long long Mb = r4d_geti_or(a, "M", 0);
    if (xp < 0 || yp < 0 || M <= 0 || M > 0x7fffffffLL || (Mb > 0 && M > Mb) || My < M) {
        if (r4d_trace_on())
            std::fprintf(stderr, "[q4g] gemm N=%lld K=%lld: x rank %u %lldx%lld pitch %lld, y rank %u "
                         "%lldx%lldx%lld pitch %lld\n", N, K, x->rank, (long long)x->shape[0],
                         (long long)x->shape[1], xp, y->rank, (long long)y->shape[0],
                         (long long)y->shape[1], (long long)y->shape[2], yp);
        return R4D_NO(RAD_E_SHAPE);
    }
    int ty = 0;
    long long w_ld = 0;
    const int rc = gg_weight2(w, gt, N, K, &ty, &w_ld);
    if (rc != RAD_OK) return rc;
    const long long x_ld = M > 1 ? xp : K, y_ld = M > 1 ? yp : N;
    /* B13: the second weight and output, held to the first's type, row pitch and output pitch, so every row is
     * computed as its own launch computes it. */
    const RadTensor *w2 = nullptr, *y2 = nullptr;
    if (xf == kXfPair) {
        w2 = r4d_opt(a, 2); y2 = r4d_opt(a, 4);
        if (logits || !w2 || !y2 || !w2->data || !y2->data || y2->dtype != RAD_BF16) return R4D_NO(RAD_E_INVAL);
        int ty2 = 0;
        long long w_ld2 = 0, My2 = 0;
        const int rc2 = gg_weight2(w2, gt, N, K, &ty2, &w_ld2);
        if (rc2 != RAD_OK) return rc2;
        const long long yp2 = r4d_rows_pitch(y2, N, &My2);
        if (ty2 != ty || w_ld2 != w_ld || yp2 < 0 || My2 < M || (M > 1 ? yp2 : N) != y_ld) return R4D_NO(RAD_E_SHAPE);
    }
    const int x_al = gg_al16(x->data, x_ld) ? 1 : 0;
    const long long tb = gg_r16(gg_tab_bytes(ty));
    /* Every pass of up to kGgDecodeRows rows runs the decode kernel, whichever row (gemv or tiled)
     * the engine picked: a row's outputs are then the same bits whatever else is in the pass
     * (decode, a speculative verify pass and a short prefill agree); the tiled kernel sums in
     * another order. */
    (void)gemv;
    if (M <= kGgDecodeRows) {
        GgGemvArgs A{};
        A.x = (const uint16_t*)x->data; A.x_ld = x_ld;
        A.w = (const uint8_t*)w->data; A.wtab = nullptr; A.w_ld = w_ld; A.w_es = 0;
        A.y = y->data; A.y_ld = y_ld;
        A.M = (int)M; A.N = (int)N; A.K = (int)K;
        A.XM = (int)(M < kGgXM ? M : kGgXM);
        const long long xbuf = gg_xbuf(A.XM, K, &A.XLM, &A.XR, &A.KC);
        int rpw = (M >= 3 && ty != GG_F32 && (N + 15) / 16 >= 128 && !q4g_gv_rpw1) ? 2 : 1;
        /* RPW: the plain rows only (the folds and the f32 rows launch RPW 1 or 2 kernels). */
        if (ty != GG_F32 && (N + 15) / 16 >= 128 && xf == kXfNone && !logits && !q4g_nt_dense) {
            if (M == 2) rpw = q4g_gv_rpw_m2;
            else if (M >= 3) rpw = q4g_gv_rpw_m3;
        }
        /* B14: Q4G_GV_ROWS rows a wave for the plain iq4_nl rows of 32 units or fewer (see q4g_gv_rows). */
        if (rpw == 1 && q4g_gv_rows > 1 && ty == GG_IQ4_NL && xf == kXfNone && !logits && !q4g_nt_dense && K <= 1024)
            rpw = q4g_gv_rows;
        /* B18: four-wave blocks (see q4g_gv_w4). */
        const bool w4 = q4g_gv_w4 && rpw == 1 && xf == kXfNone && !logits && !q4g_nt_dense && N <= 1024 &&
                        (ty == GG_Q4_K || ty == GG_IQ4_XS || ty == GG_IQ4_NL) && q4g_gv_pf_for(ty) == 0;
        const int gw = w4 ? 4 : 8;
        const long long nrg = (N + gw * rpw - 1) / (gw * rpw);
        A.rgpi = 1; A.ipe = (int)nrg;
        A.x_al = x_al;
        A.live_off = (int)tb; A.x_off = (int)tb;
        const long long lds = tb + xbuf * 4;
        /* A block per row group, not capped: a decode pass over more blocks is faster than one capped at 256
         * blocks, and a cap of 64 is clearly slower. The rows are independent, so the bits do not change. */
        const unsigned grid = (unsigned)nrg;
        if (xf == kXfRegroup) {
            /* B5: x is the delta net's output in its own head order; each staged piece is read from where
             * q4g_ssm_regroup would have taken it. */
            const long long hv = r4d_geti_or(a, "head_v", 0), nh = r4d_geti_or(a, "n_head_v", 0);
            const long long ng = r4d_geti_or(a, "n_group", 0);
            if (logits || hv <= 0 || hv % 8 || nh <= 0 || ng <= 0 || nh % ng || hv * nh != K) return R4D_NO(RAD_E_SHAPE);
            GgFoldArgs F{};
            static_cast<GgGemvArgs&>(F) = A;
            F.hv = (int)hv; F.ng = (int)ng; F.R = (int)(nh / ng);
            return q4g_nt_dense ? gg_launch_x<kXfRegroup | kXfNt>(s, ty, rpw, false, F, grid, (unsigned)lds, q4g_gv_pf_for(ty))
                                : gg_launch_x<kXfRegroup>(s, ty, rpw, false, F, grid, (unsigned)lds, q4g_gv_pf_for(ty));
        }
        if (xf == kXfAct) {
            /* B4: x is the gate and operand 2 the up plane, each [M, K]; act_mul is folded into the staging. */
            const RadTensor* u = r4d_opt(a, 2);
            const char* act = r4d_gets(a, "act");
            if (logits || !u || !u->data || u->dtype != RAD_BF16 || !act || std::strcmp(act, "silu"))
                return R4D_NO(RAD_E_UNSUPPORTED);
            long long Mu = 0;
            const long long up = r4d_rows_pitch(u, K, &Mu);
            if (up < 0 || Mu < M) return R4D_NO(RAD_E_SHAPE);
            GgFoldArgs F{};
            static_cast<GgGemvArgs&>(F) = A;
            F.x2 = (const uint16_t*)u->data;
            F.x2_ld = M > 1 ? up : K;
            F.x2_al = gg_al16(u->data, F.x2_ld) ? 1 : 0;
            return q4g_nt_dense ? gg_launch_x<kXfAct | kXfNt>(s, ty, rpw, false, F, grid, (unsigned)lds, 0)
                                : gg_launch_x<kXfAct>(s, ty, rpw, false, F, grid, (unsigned)lds, 0);
        }
        if (xf == kXfPair) {
            /* B13: twice the work items, the second half over w2 into y2. */
            GgFoldArgs F{};
            static_cast<GgGemvArgs&>(F) = A;
            F.w2 = (const uint8_t*)w2->data; F.y2 = y2->data;
            return q4g_nt_dense ? gg_launch_x<kXfPair | kXfNt>(s, ty, rpw, false, F, 2 * grid, (unsigned)lds, q4g_gv_pf_for(ty))
                                : gg_launch_x<kXfPair>(s, ty, rpw, false, F, 2 * grid, (unsigned)lds, q4g_gv_pf_for(ty));
        }
        if (q4g_nt_dense && !logits && gg_x_type(ty)) {
            /* B8: the same kernel with its weight reads hinted non-temporal. */
            GgFoldArgs F{};
            static_cast<GgGemvArgs&>(F) = A;
            return gg_launch_x<kXfNt>(s, ty, rpw, false, F, grid, (unsigned)lds, q4g_gv_pf_for(ty));
        }
        if (w4) {
#define GG_W4(T) R4D_EMIT(s, (gg_gemv_w4_kernel<T>), dim3(grid), dim3(128), (unsigned)lds, A)
            if (ty == GG_Q4_K) return GG_W4(GG_Q4_K);
            if (ty == GG_IQ4_XS) return GG_W4(GG_IQ4_XS);
            return GG_W4(GG_IQ4_NL);
#undef GG_W4
        }
        return gg_launch_gemv(s, ty, rpw, false, logits, A, grid, (unsigned)lds, logits ? 0 : q4g_gv_pf_for(ty));
    }
    if (xf != kXfNone) return R4D_NO(RAD_E_SHAPE);   /* the folded ops take the decode band only */
    GgTiledArgs A{};
    A.x = (const uint16_t*)x->data; A.x_ld = x_ld;
    A.w = (const uint8_t*)w->data; A.wtab = nullptr; A.w_ld = w_ld; A.w_es = 0;
    A.y = y->data; A.y_ld = y_ld;
    A.M = (int)M; A.N = (int)N; A.K = (int)K;
    A.x_al = x_al; A.tab_bytes = (int)tb;
    if (x_al && q4g_wm_ok(ty, A.K)) return q4g_launch_wm(s, ty, false, logits, A);
    const long long gy = (N + kTN - 1) / kTN;
    if (gy > 65535) return R4D_NO(RAD_E_SHAPE);
    const int bm = M <= 64 ? 32 : 128;
    const dim3 grid((unsigned)((M + bm - 1) / bm), (unsigned)gy);
    return gg_launch_tiled(s, ty, bm, false, logits, A, grid, (unsigned)(tb + 32 * (kTP + bm + 4) * 4));
}

/* moe_gemm_ggml: y[i] = a[row(i)] . w[e(i)]^T over the expert-sorted rows. */
int gg_moe(const RadArgs* a, RadStream s, bool gemv, int xf = kXfNone) {
    if (!a || a->n_t < 5) return R4D_NO(RAD_E_INVAL);
    const RadTensor *A_ = r4d_opt(a, 0), *W = r4d_opt(a, 1), *so = r4d_opt(a, 2), *of = r4d_opt(a, 3),
                    *Y = r4d_opt(a, 4);
    if (!A_ || !W || !so || !of || !Y || !A_->data || !W->data || !so->data || !of->data || !Y->data)
        return R4D_NO(RAD_E_INVAL);
    const GgType* gt = gg_type(r4d_gets(a, "type"));
    if (!gt) return R4D_NO(RAD_E_DTYPE);
    const long long N = r4d_geti_or(a, "N", 0), K = r4d_geti_or(a, "K", 0);
    const long long ne = r4d_geti_or(a, "n_expert", 0), top_k = r4d_geti_or(a, "top_k", 0);
    const char* ord = r4d_gets(a, "a_order");
    const bool a_sorted = ord && !std::strcmp(ord, "sorted");
    if (ord && !a_sorted && std::strcmp(ord, "token")) return R4D_NO(RAD_E_UNSUPPORTED);
    if (N <= 0 || K <= 0 || K % gt->qk || ne <= 0 || ne > kGgMaxExpert || top_k <= 0 ||
        N > 0x7fffffffLL || K > 0x7fffffffLL)
        return R4D_NO(RAD_E_SHAPE);
    /* B3's op (q4g_moe_gemm_ggml_silu) reads [gate | up] rows, 2 K wide. */
    const long long AK = xf == kXfSilu ? 2 * K : K;
    if (A_->rank != 2 || A_->dtype != RAD_BF16 || A_->shape[1] != AK || !gg_inner1(A_)) return R4D_NO(RAD_E_SHAPE);
    if (Y->rank != 2 || Y->dtype != RAD_BF16 || Y->shape[1] != N || !gg_inner1(Y)) return R4D_NO(RAD_E_SHAPE);
    const long long T = Y->shape[0], AR = A_->shape[0];
    if (T <= 0 || AR <= 0 || T > 0x7fffffffLL || AR > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    if ((so->dtype != RAD_I32 && so->dtype != RAD_U32) || (of->dtype != RAD_I32 && of->dtype != RAD_U32) ||
        !r4d_contig(so) || !r4d_contig(of))
        return R4D_NO(RAD_E_DTYPE);
    if (r4d_numel(so) < T || r4d_numel(of) < ne + 1) return R4D_NO(RAD_E_SHAPE);
    if (W->rank != 3 || W->shape[0] < ne || W->shape[1] != N) return R4D_NO(RAD_E_SHAPE);
    const long long rb = K / gt->qk * gt->bb;
    int ty = 0;
    long long w_ld = 0, w_es = 0;
    const bool table = W->stride[0] == 0;
    if (W->dtype == RAD_U8) {
        if (W->shape[2] != rb && W->shape[2] != K) return R4D_NO(RAD_E_SHAPE);
        ty = gt->t;
        w_ld = rb;
        w_es = N * rb;
        if (!table && ((uintptr_t)W->data & 1u)) return R4D_NO(RAD_E_STRIDE);
    } else if (W->dtype == RAD_F32) {
        if (W->shape[2] != K || W->stride[2] != 1) return R4D_NO(RAD_E_SHAPE);
        ty = GG_F32;
        w_ld = (long long)W->stride[1] * 4;
        w_es = (long long)W->stride[0] * 4;
    } else {
        return R4D_NO(RAD_E_DTYPE);
    }
    const long long x_ld = AR > 1 ? A_->stride[0] : AK, y_ld = T > 1 ? Y->stride[0] : N;
    /* Q4G_IQ2S_SB2 (q4g_sb2.h): the layout hook stored these experts as super-blocks; `ty` stays iq2_s for every
     * choice below (bands, switches, names) and `lt` is only the kernel instantiation launched. */
    const bool sb2 = ty == GG_IQ2_S && q4g_sb2::applies(true, "iq2_s", K);
    const int lt = sb2 ? GG_IQ2_S2 : ty;
    const long long tb = gg_r16(gg_tab_bytes(ty));
    const long long tokens = a_sorted ? (T + top_k - 1) / top_k : AR;
    const long long L = ne < T ? ne : T;       /* experts that can have rows */
    /* One kernel for the decode band whichever row (gemv or tiled) the engine picked, so a token's
     * outputs are the same bits whatever else is in the pass. */
    (void)gemv;
    if (tokens <= 16) {
        GgGemvArgs A{};
        A.x = (const uint16_t*)A_->data; A.x_ld = x_ld;
        A.w = table ? nullptr : (const uint8_t*)W->data;
        A.wtab = table ? (const uint8_t* const*)W->data : nullptr;
        A.w_ld = w_ld; A.w_es = w_es;
        A.y = Y->data; A.y_ld = y_ld;
        A.sorted = (const int32_t*)so->data; A.off = (const int32_t*)of->data;
        A.M = (int)T; A.N = (int)N; A.K = (int)K;
        /* An expert's run is at most a row a token under a valid routing (top-k picks distinct
         * experts); a longer one takes more passes. */
        A.XM = (int)(tokens < kGgXM ? (tokens < 1 ? 1 : tokens) : kGgXM);
        const long long xbuf = gg_xbuf(A.XM, K, &A.XLM, &A.XR, &A.KC);
        /* Two weight rows a wave on wide experts of the multi-word unit types (twice the loads in
         * flight); the I-quants' three-word units already keep eight in flight a lane. */
        const int rpw = ((ty == GG_Q4_K || ty == GG_IQ4_XS) && N >= 1024) ? 2 : 1;
        const long long nrg = (N + 8 * rpw - 1) / (8 * rpw);
        long long rgpi = (L * nrg + 255) / 256;
        if (rgpi < 1) rgpi = 1;
        const long long ipe = (nrg + rgpi - 1) / rgpi;
        A.rgpi = (int)rgpi; A.ipe = (int)ipe;
        A.n_expert = (int)ne; A.top_k = (int)top_k; A.a_sorted = a_sorted ? 1 : 0; A.AR = (int)AR;
        A.x_al = gg_al16(A_->data, x_ld) ? 1 : 0;
        A.live_off = (int)tb;
        A.x_off = (int)(tb + gg_r16(ne * 4));
        const long long lds = A.x_off + xbuf * 4;
        const long long items = L * ipe;
        const unsigned grid = (unsigned)(items < 256 ? items : 256);
        if (xf == kXfSilu || (q4g_nt_moe && gg_x_type(ty))) {
            GgFoldArgs F{};
            static_cast<GgGemvArgs&>(F) = A;
            if (xf == kXfSilu)
                return q4g_nt_moe ? gg_launch_x<kXfSilu | kXfNt>(s, lt, rpw, true, F, grid, (unsigned)lds, 0)
                                  : gg_launch_x<kXfSilu>(s, lt, rpw, true, F, grid, (unsigned)lds, 0);
            return gg_launch_x<kXfNt>(s, lt, rpw, true, F, grid, (unsigned)lds, 0);   /* B8 */
        }
        return gg_launch_gemv(s, lt, rpw, true, false, A, grid, (unsigned)lds);
    }
    if (xf != kXfNone) return R4D_NO(RAD_E_SHAPE);   /* the folded ops take the decode band only */
    GgTiledArgs A{};
    A.x = (const uint16_t*)A_->data; A.x_ld = x_ld;
    A.w = table ? nullptr : (const uint8_t*)W->data;
    A.wtab = table ? (const uint8_t* const*)W->data : nullptr;
    A.w_ld = w_ld; A.w_es = w_es;
    A.y = Y->data; A.y_ld = y_ld;
    A.sorted = (const int32_t*)so->data; A.off = (const int32_t*)of->data;
    A.M = (int)T; A.N = (int)N; A.K = (int)K;
    A.n_expert = (int)ne; A.top_k = (int)top_k; A.a_sorted = a_sorted ? 1 : 0; A.AR = (int)AR;
    A.x_al = gg_al16(A_->data, x_ld) ? 1 : 0;
    A.tab_bytes = (int)tb;
    if (A.x_al && q4g_wm_ok(ty, A.K)) return q4g_launch_wm(s, lt, true, false, A);
    /* 32-row tiles while the experts' runs average under 64 rows (prefill over many experts). */
    const int bm = T < 64 * L ? 32 : 128;
    const long long gx = (T + bm - 1) / bm + L, gy = (N + kTN - 1) / kTN;
    if (gy > 65535 || gx > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    return gg_launch_tiled(s, lt, bm, true, false, A, dim3((unsigned)gx, (unsigned)gy),
                           (unsigned)(tb + 32 * (kTP + bm + 4) * 4));
}

/* ================================================================== q4g_ssm_regroup
 *
 * y[M, n_head_v * head_v] from x of the same shape: head p = r * n_group + k of y takes head
 * k * (n_head_v / n_group) + r of x. */
__global__ __launch_bounds__(256) void q4g_regroup_kernel(const uint16_t* x, long long x_ld,
                                                          uint16_t* y, long long y_ld, int M,
                                                          int head_v, int n_head_v, int n_group) {
    const int p = (int)blockIdx.x, m = (int)blockIdx.y;
    const int per = n_head_v / n_group;
    const int from = (p % n_group) * per + p / n_group;
    if (m < M) {
        for (int i = (int)threadIdx.x; i < head_v; i += 256)
            y[(long long)m * y_ld + (long long)p * head_v + i] =
                x[(long long)m * x_ld + (long long)from * head_v + i];
    }
}

/* ================================================================== logit_rerank over GGUF blocks
 *
 * One block a row m: the R candidate ids of idx_in[m] are read into LDS first (idx_in and idx may
 * be one buffer: the MTP block reranks in place), then group g of 256 / Rp threads (Rp: R rounded up
 * to a power of two) takes candidate g's dot product with x[m], its lanes striding the row; the
 * group's partial sums are added in LDS as a tree (a fixed order, so a row's value is the same on
 * every launch). Thread 0 pads the ids outside this rank's rows and sorts (q4g_rerank.h). */
template <int T>
__global__ __launch_bounds__(256) void q4g_rerank_kernel(const uint16_t* x, long long x_ld,
                                                         const uint8_t* w, long long w_ld,
                                                         const int32_t* idx_in, long long in_ld,
                                                         int32_t* idx, long long idx_ld, float* val,
                                                         long long val_ld, int M, int R, int lg,
                                                         int K, long long voff, long long V) {
    __shared__ int   sid[q4g_rr::RMAX];
    __shared__ float sval[q4g_rr::RMAX];
    __shared__ float red[256];
    const int m = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (m < M) {
        if (tid < R) sid[tid] = idx_in[(long long)m * in_ld + tid];
        __syncthreads();
        const int G = 256 >> lg, g = tid >> (8 - lg), lane = tid & (G - 1);
        float acc = 0.f;
        if (g < R) {
            const int id = sid[g];
            if (q4g_rr::in_rows(id, voff, V)) {
                const uint16_t* xr = x + (long long)m * x_ld;
                const uint8_t* row = w + ((long long)id - voff) * w_ld;
                for (int j = lane; j < K; j += G)
                    acc += q4g_rr::bf16_to_f32(xr[j]) * q4g_rr::row_elem<T>(row, j);
            }
        }
        red[tid] = acc;
        __syncthreads();
        for (int s = G >> 1; s > 0; s >>= 1) {
            if (lane < s) red[tid] += red[tid + s];
            __syncthreads();
        }
        if (tid == 0) {
            for (int c = 0; c < R; ++c) {
                if (q4g_rr::in_rows(sid[c], voff, V)) {
                    sval[c] = red[c * G];
                } else {
                    sid[c] = -1;
                    sval[c] = -__builtin_huge_valf();
                }
            }
            q4g_rr::sort_pairs(sid, sval, R);
        }
        __syncthreads();
        if (tid < R) {
            idx[(long long)m * idx_ld + tid] = sid[tid];
            val[(long long)m * val_ld + tid] = sval[tid];
        }
    }
}

int q4g_rerank_launch(RadStream s, int ty, const uint16_t* x, long long x_ld, const uint8_t* w,
                      long long w_ld, const int32_t* in, long long in_ld, int32_t* idx, long long idx_ld,
                      float* val, long long val_ld, int M, int R, int lg, int K, long long voff,
                      long long V) {
    if (ty == q4g_rr::Q6_K)
        return R4D_EMIT(s, (q4g_rerank_kernel<q4g_rr::Q6_K>), dim3((unsigned)M), dim3(256), 0, x,
                        x_ld, w, w_ld, in, in_ld, idx, idx_ld, val, val_ld, M, R, lg, K, voff, V);
    if (ty == q4g_rr::Q5_K)
        return R4D_EMIT(s, (q4g_rerank_kernel<q4g_rr::Q5_K>), dim3((unsigned)M), dim3(256), 0, x,
                        x_ld, w, w_ld, in, in_ld, idx, idx_ld, val, val_ld, M, R, lg, K, voff, V);
    if (ty == q4g_rr::IQ4_XS)
        return R4D_EMIT(s, (q4g_rerank_kernel<q4g_rr::IQ4_XS>), dim3((unsigned)M), dim3(256), 0, x,
                        x_ld, w, w_ld, in, in_ld, idx, idx_ld, val, val_ld, M, R, lg, K, voff, V);
    return R4D_EMIT(s, (q4g_rerank_kernel<q4g_rr::Q8_0>), dim3((unsigned)M), dim3(256), 0, x, x_ld,
                    w, w_ld, in, in_ld, idx, idx_ld, val, val_ld, M, R, lg, K, voff, V);
}

}  // namespace

extern "C" int q4g_gemm_nt_ggml(const RadArgs* a, RadStream s) { return gg_gemm(a, s, "N", "K", false, true); }
/* logits_gemm_ggml: the same rows into f32 logits (the IQ2_XS build's iq4_xs head). */
extern "C" int q4g_logits_gemm_ggml(const RadArgs* a, RadStream s) { return gg_gemm(a, s, "n_vocab", "n_embd", true, true); }
extern "C" int q4g_moe_gemm_ggml(const RadArgs* a, RadStream s) { return gg_moe(a, s, true); }
/* B5 (q4g_gemm_nt_ggml_regroup): ssm_out over the delta net's output as it stands, the regroup folded into the
 * staging. The same y, to the bit, as q4g_ssm_regroup then gemm_nt_ggml's decode rows. */
/* B13 (q4g_gemm_nt_ggml_pair): y = x . w^T and y2 = x . w2^T in one launch, each the same bits as its own gemm_nt_ggml
 * decode launch. */
extern "C" int q4g_gemm_nt_ggml_pair(const RadArgs* a, RadStream s) {
    return gg_gemm(a, s, "N", "K", false, true, kXfPair);
}
extern "C" int q4g_gemm_nt_ggml_regroup(const RadArgs* a, RadStream s) {
    return gg_gemm(a, s, "N", "K", false, true, kXfRegroup);
}
/* B4 (q4g_gemm_nt_ggml_act): the shared expert's down over act_mul(gate, up) computed in its staging, act silu. The
 * same y, to the bit, as act_mul then gemm_nt_ggml's decode rows, where libr4d's act_mul is the formula in gg_xf8. */
extern "C" int q4g_gemm_nt_ggml_act(const RadArgs* a, RadStream s) {
    return gg_gemm(a, s, "N", "K", false, true, kXfAct);
}
/* B3 (q4g_moe_gemm_ggml_silu): the routed down over silu_mul of the expert gate_up's [gate | up] rows, computed in its
 * staging (sorted rows, as moe_gemm_ggml's down reads them). The same y, to the bit, as silu_mul then moe_gemm_ggml's
 * decode band. */
extern "C" int q4g_moe_gemm_ggml_silu(const RadArgs* a, RadStream s) { return gg_moe(a, s, true, kXfSilu); }

/* embed_lookup_ggml: the id's row dequantised, times `mult`, rounded once. A negative id or one
 * outside [vocab_offset, vocab_offset + n_vocab) writes a zero row (libref also refuses an id past
 * the vocabulary on a rank holding all of it, which a device launch cannot see). */
extern "C" int q4g_embed_lookup_ggml(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return R4D_NO(RAD_E_INVAL);
    const RadTensor *tok = r4d_opt(a, 0), *w = r4d_opt(a, 1), *x = r4d_opt(a, 2);
    if (!tok || !w || !x || !tok->data || !w->data || !x->data) return R4D_NO(RAD_E_INVAL);
    const GgType* gt = gg_type(r4d_gets(a, "type"));
    if (!gt) return R4D_NO(RAD_E_DTYPE);
    const long long E = r4d_geti_or(a, "n_embd", 0), V = r4d_geti_or(a, "n_vocab", 0);
    const long long voff = r4d_geti_or(a, "vocab_offset", 0);
    if (E <= 0 || V <= 0 || voff < 0 || E % gt->qk || E > 0x7fffffffLL || V > 0x7fffffffLL)
        return R4D_NO(RAD_E_SHAPE);
    if (tok->dtype != RAD_I32 || !r4d_contig(tok)) return R4D_NO(RAD_E_DTYPE);
    if (x->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (!w->data || w->rank != 2 || w->shape[0] < V) return R4D_NO(RAD_E_SHAPE);
    const long long rb = E / gt->qk * gt->bb;
    int ty = 0;
    long long w_ld = 0;
    if (w->dtype == RAD_U8) {
        if (w->shape[1] != rb && w->shape[1] != E) return R4D_NO(RAD_E_SHAPE);
        if ((uintptr_t)w->data & 1u) return R4D_NO(RAD_E_STRIDE);
        ty = gt->t;
        w_ld = rb;
    } else if (w->dtype == RAD_F32) {
        if (w->shape[1] != E || !gg_inner1(w)) return R4D_NO(RAD_E_SHAPE);
        ty = GG_F32;
        w_ld = (long long)w->stride[0] * 4;
    } else {
        return R4D_NO(RAD_E_DTYPE);
    }
    long long M = 0;
    const long long x_ld = r4d_rows_pitch(x, E, &M);
    if (x_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || M > 0x7fffffffLL || r4d_numel(tok) < M) return R4D_NO(RAD_E_SHAPE);
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    return gg_launch_embed(s, ty, (const int32_t*)tok->data, (const uint8_t*)w->data, w_ld,
                           (uint16_t*)x->data, x_ld, (int)M, (int)E, (int)V, voff, mult);
}

extern "C" int q4g_ssm_regroup(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 2) return R4D_NO(RAD_E_INVAL);
    const RadTensor *x = r4d_opt(a, 0), *y = r4d_opt(a, 1);
    if (!x || !y || !x->data || !y->data) return R4D_NO(RAD_E_INVAL);
    const long long hv = r4d_geti_or(a, "head_v", 0), nh = r4d_geti_or(a, "n_head_v", 0);
    const long long ng = r4d_geti_or(a, "n_group", 0), cap = r4d_geti_or(a, "M", 0);
    if (hv <= 0 || nh <= 0 || ng <= 0 || nh % ng) return R4D_NO(RAD_E_SHAPE);
    const long long K = hv * nh;
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    long long Mx = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(x, K, &Mx), y_ld = r4d_rows_pitch(y, K, &My);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    const long long M = Mx < My ? Mx : My;
    if (M <= 0 || M > 65535 || (cap > 0 && M > cap)) return R4D_NO(RAD_E_SHAPE);
    return R4D_EMIT(s, (q4g_regroup_kernel), dim3((unsigned)nh, (unsigned)M), dim3(256), 0,
                    (const uint16_t*)x->data, x_ld, (uint16_t*)y->data, y_ld, (int)M, (int)hv,
                    (int)nh, (int)ng);
}

/* logit_rerank over a GGUF head (q4g_rerank.h). Operands: x [M, n_embd] bf16, head (the weight, u8
 * [rows, n_embd / QK * BB] llama.cpp blocks, or the same bytes declared [rows, n_embd]), idx_in
 * [M, R] i32, idx [M, R] i32, val [M, R] f32, pairs (a vocab-parallel head's; not served here:
 * the MTP head runs at one rank). */
extern "C" int q4g_logit_rerank_ggml(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return R4D_NO(RAD_E_INVAL);
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *in = r4d_opt(a, 2), *ix = r4d_opt(a, 3),
                    *vl = r4d_opt(a, 4), *pr = a->n_t > 5 ? r4d_opt(a, 5) : nullptr;
    if (!x || !w || !in || !ix || !vl || !x->data || !w->data || !in->data || !ix->data || !vl->data)
        return R4D_NO(RAD_E_INVAL);
    if (pr && pr->data) return R4D_NO(RAD_E_UNSUPPORTED);
    const char* tn = r4d_gets(a, "type");
    int ty = -1, qk = 0, bb = 0;
    if (tn && !std::strcmp(tn, "q6_K")) {
        ty = q4g_rr::Q6_K; qk = q4g_rr::Blk<q4g_rr::Q6_K>::QK; bb = q4g_rr::Blk<q4g_rr::Q6_K>::BB;
    } else if (tn && !std::strcmp(tn, "q8_0")) {
        ty = q4g_rr::Q8_0; qk = q4g_rr::Blk<q4g_rr::Q8_0>::QK; bb = q4g_rr::Blk<q4g_rr::Q8_0>::BB;
    } else if (tn && !std::strcmp(tn, "q5_K")) {
        ty = q4g_rr::Q5_K; qk = q4g_rr::Blk<q4g_rr::Q5_K>::QK; bb = q4g_rr::Blk<q4g_rr::Q5_K>::BB;
    } else if (tn && !std::strcmp(tn, "iq4_xs")) {
        ty = q4g_rr::IQ4_XS; qk = q4g_rr::Blk<q4g_rr::IQ4_XS>::QK; bb = q4g_rr::Blk<q4g_rr::IQ4_XS>::BB;
    } else {
        return R4D_NO(RAD_E_DTYPE);
    }
    const long long K = r4d_geti_or(a, "n_embd", 0), V = r4d_geti_or(a, "n_vocab", 0);
    const long long R = r4d_geti_or(a, "R", 0), voff = r4d_geti_or(a, "vocab_off", 0);
    if (K <= 0 || K % qk || K > 0x7fffffffLL || V <= 0 || voff < 0 || R < 1 || R > q4g_rr::RMAX)
        return R4D_NO(RAD_E_SHAPE);
    if (x->dtype != RAD_BF16 || in->dtype != RAD_I32 || ix->dtype != RAD_I32 || vl->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    /* The head as the engine hands it over: u8 blocks, [rows, row bytes] as the layout stores it
     * or [rows, n_embd] as the model declares it (gg_weight2 takes both). Rows past V are another
     * rank's or padding. */
    const long long rb = K / qk * bb;
    if (w->dtype != RAD_U8 || w->rank != 2 || w->shape[0] < V || (w->shape[1] != rb && w->shape[1] != K))
        return R4D_NO(RAD_E_SHAPE);
    long long M = 0, Mi = 0, Mo = 0, Mv = 0;
    const long long x_ld = r4d_rows_pitch(x, K, &M), in_ld = r4d_rows_pitch(in, R, &Mi);
    const long long ix_ld = r4d_rows_pitch(ix, R, &Mo), vl_ld = r4d_rows_pitch(vl, R, &Mv);
    if (x_ld < 0 || in_ld < 0 || ix_ld < 0 || vl_ld < 0) return R4D_NO(RAD_E_STRIDE);
    const long long cap = r4d_geti_or(a, "M", 0);
    if (M <= 0 || M > 0x7fffffffLL || Mi < M || Mo < M || Mv < M || (cap > 0 && M > cap))
        return R4D_NO(RAD_E_SHAPE);
    int lg = 0;
    while ((1LL << lg) < R) ++lg;
    const long long w_ld = rb;
    return q4g_rerank_launch(s, ty, (const uint16_t*)x->data, x_ld, (const uint8_t*)w->data,
                                           w_ld, (const int32_t*)in->data, in_ld, (int32_t*)ix->data, ix_ld,
                                           (float*)vl->data, vl_ld, (int)M, (int)R, lg, (int)K, voff, V);
}
