// MODIFIED for Brilliance: use HIP and SDK headers directly and keep the schedule setting private.
/* q4g_wmma.hip -- the large-M (prefill) rows of q4g_kernels on v_wmma_f32_16x16x16_bf16.
 *
 * The kernel and its comment below are Radiance 2.9.0's libr4d/r4d_ds41_ggml.hip (Apache-2.0,
 * LICENSE.radiance), unchanged but for an odd slab count; the per-type decoders are ours. */
#include <hip/hip_runtime.h>
#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "q4g_wmma.h"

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

#include "q4g_dev.h"

/* Radiance 2.9.0's description of this kernel:
 *
 *
 * The large-M rows on v_wmma_f32_16x16x16_bf16 with the scale factored out. libref's weight value
 * is d * s * g with d the f16 widened exactly, s the block's sub-scale and g a small grid integer;
 * the WMMA sees only bf16-exact operands -- the bf16 activation and an unscaled grid value -- so
 * every product is exact, a scale group of them sums in f32 (P), and the group's f32 scale
 * multiplies P once into the f32 accumulator (fma). Each weight value is libref's exactly; only
 * the order and rounding of the sum differ (no decode-band pass reaches these rows).
 *   IQ1_S:   (2 s + 1) (g + delta) = (2 s + 1) (8 g +- 1) / 8 is an odd integer <= 135 over 8,
 *            exact in bf16, so the sub-scale folds into the value and d applies once a slab.
 *   IQ2_XXS: +-grid (8, 25, 43); db = d (0.5 + s) 0.25 once a 32-value sub-block.
 *   Q8_0:    q (int8); d once a block.
 *   Q6_K:    q - 32; d sc once a 16-value group.
 *   Q5_K:    q (0..31); d1 once a 32-value group, and - m1 (sum x) from the staged rows' group sums.
 * Fragments (wave32, gfx12): A lane L is row L % 16, B lane L column L % 16, each lane half 8 K
 * values -- which 8 is the kernel's choice as long as A and B agree; here a lane half takes 8
 * consecutive values of one scale group, so a B fragment is one decoded unit group. D lane L is
 * column L % 16, rows 8 (L / 16) + e.
 *
 * MoE (gg_wm_kernel): a block is one expert's BM = 16 MT sorted rows (as the tiled kernel assigns
 * them) by 256 weight rows; wave w owns 32 weight rows (two 16-column tiles) and decodes their
 * blocks straight into B fragments: the I-quants by four v_perm_b32 from an LDS selector table
 * (each grid entry's 8 values as byte selectors into a two-dword pool of the bf16 values), the next
 * slab's raw words prefetched. The activation slab (BM rows x 128 values) is staged in LDS; 16-row
 * tiles with no live row skip their WMMAs, and a tile of dead rows only writes its zeros. */

constexpr int kWmS = 128;            /* values a slab */
constexpr int kWmXP = kWmS + 8;      /* bf16 a staged activation row: 272 bytes, rows 4 banks apart */
constexpr int kWmBN = 256;           /* weight rows a block: 8 waves x 2 tiles of 16 */

typedef __bf16 gg_v8bf __attribute__((ext_vector_type(8)));
typedef float gg_v8f __attribute__((ext_vector_type(8)));

__device__ __forceinline__ gg_v8f gg_wmma(r4d_u32x4 a, r4d_u32x4 b, gg_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(gg_v8bf, a),
                                                             __builtin_bit_cast(gg_v8bf, b), c);
}
/* Keep eight values computed here (an empty asm reading and writing each, one VGPR apiece). */
__device__ __forceinline__ void gg_pin8(gg_v8f& v) {
    float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3], a4 = v[4], a5 = v[5], a6 = v[6], a7 = v[7];
    asm volatile("" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3), "+v"(a4), "+v"(a5), "+v"(a6), "+v"(a7));
    v[0] = a0; v[1] = a1; v[2] = a2; v[3] = a3; v[4] = a4; v[5] = a5; v[6] = a6; v[7] = a7;
}
/* A wave-uniform pointer in SGPRs (for the scalar prefetch). */
__device__ __forceinline__ const uint8_t* gg_sptr(const uint8_t* p) {
    const uint64_t u = (uint64_t)p;
    const uint32_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)u);
    const uint32_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(u >> 32));
    return (const uint8_t*)(((uint64_t)hi << 32) | lo);
}
/* libref's products with an infinite d mix signs (and zeros): NaN. */
__device__ __forceinline__ float gg_wm_fin(float s) { return __builtin_isinf(s) ? __builtin_nanf("") : s; }

template <int T> struct Wq;

/* Common: no staged activation sums (XG 0), no min term. A type with XG > 0 has its staged rows'
 * sums over XG-value groups, times XGK, in LDS: they start each chain (C), and Q5_K's min term
 * reads them again. */
struct WqBase {
    static constexpr int XG = 0, MINS = 0, CINIT = 0, ROLL = 0, GUARD = 0;
    /* Raw words loaded a slab ahead into a second set (bit k: word k); ROLL types reload the
     * others in place after their last use (reload<J>), which leaves a word whose next-slab first
     * use comes soon after its last use too little time to arrive -- those go early. */
    static constexpr uint32_t EARLY = 0xffffffffu;
    /* B fragments a K step ahead (decoded behind the previous step's WMMAs); the wide K-quant
     * blocks (Q6_K, Q5_K) decode in their own step: the second fragment set and the inits it
     * keeps live cost them a block a WGP (> 240 VGPRs). */
    static constexpr int PIPE = 1;
    /* A K step's LDS table reads, issued a step ahead of its decode (none for the K-quants). */
    struct Pf {};
    template <int J>
    __device__ static __forceinline__ void pre(const uint32_t*, int, const uint8_t*, Pf&) {}
    template <int J>
    __device__ static __forceinline__ void reload(const uint8_t*, int, int, uint32_t*) {}
    static constexpr float XGK = 0.0f;
    __device__ static __forceinline__ float mins(const uint32_t*, int, int) { return 0.0f; }
};

/* Two f32 values exact in bf16 as a bf16 pair, `a` low. */
__device__ __forceinline__ uint32_t gg_wm_pk(float a, float b) {
    return __builtin_amdgcn_perm(__float_as_uint(b), __float_as_uint(a), 0x07060302u);
}
/* 256 sign masks by sign byte: 0x8000 in the bf16 of value t when bit t is set. */
__device__ __forceinline__ void gg_wm_signs(uint8_t* lds) {
    for (int i = (int)threadIdx.x; i < 256; i += (int)blockDim.x) {
        r4d_u32x4 v;
#pragma unroll
        for (int p = 0; p < 4; ++p) v[p] = (((i >> (2 * p)) & 1u) << 15) | (((i >> (2 * p + 1)) & 1u) << 31);
        ((r4d_u32x4*)(void*)lds)[i] = v;
    }
}

/* ================================================================== our types
 *
 * Values are Gg<T>::dec's in q4g_kernels.hip (llama.cpp's formulas); here the grid value goes to
 * the WMMA as bf16 and the scale is applied to the group's f32 sum. */

/* IQ2_S. Slab s is half s & 1 of block s >> 1; K step J is sub-block J >> 1, group 2 (J & 1) + h.
 * The scale nibble changes every 16 values, so every K step. Table: the 1024 grid entries as byte
 * selectors (8 / 25 / 43 -> 0 / 1 / 2) into the pools below, then 256 sign masks by sign byte. */
template <> struct Wq<GG_IQ2_S> : WqBase {
    static constexpr int RAW = 11, SPG = 1, TB = 1024 * 8 + 256 * 16;
    static constexpr uint32_t LO = 0x002CC800u, HI = 0x00424141u;   /* bf16 8, 25, 43 */
    __device__ static __forceinline__ int xoff(int J, int h) { return 16 * J + 8 * h; }
    __device__ static __forceinline__ void load(const uint8_t* row, int s, int, uint32_t* r) {
        const uint8_t* b = row + (long long)(s >> 1) * 82;
        const int u0 = 4 * (s & 1);
        r[0] = gg_u16(b);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            r[1 + 2 * i] = *(gg_gu32a2)(const void*)(b + 2 + 4 * (u0 + i));
            r[2 + 2 * i] = *(gg_gu32a2)(const void*)(b + 34 + 4 * (u0 + i));
        }
        r[9] = *(gg_gu32a2)(const void*)(b + 66 + u0);
        r[10] = *(gg_gu32a2)(const void*)(b + 74 + u0);
    }
    __device__ static __forceinline__ float scale(const uint32_t* r, int q, int) {
        const uint32_t n = (r[10] >> (4 * q)) & 15u;
        return gg_wm_fin(gg_h2f(r[0])) * (0.5f + (float)n) * 0.25f;
    }
    struct Pf { gg_u32x2 g; r4d_u32x4 sm; };
    template <int J>
    __device__ static __forceinline__ void pre(const uint32_t* r, int h, const uint8_t* tab, Pf& f) {
        constexpr int SB = J >> 1;
        const int G = 2 * (J & 1) + h;
        const uint32_t qh = gg_byte(r[9], SB);
        const uint32_t gi = gg_byte(r[1 + 2 * SB], G) | (((qh >> (2 * G)) & 3u) << 8);
        f.g = *(const gg_u32x2*)(const void*)(tab + 8 * gi);
        f.sm = *(const r4d_u32x4*)(const void*)(tab + 8192 + 16 * gg_byte(r[2 + 2 * SB], G));
    }
    template <int J>
    __device__ static __forceinline__ r4d_u32x4 bfrag(const uint32_t*, int, const Pf& f, int) {
        r4d_u32x4 b;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const uint32_t gw = w ? f.g.y : f.g.x;
            const uint32_t lo = __builtin_amdgcn_perm(LO, LO, gw), hi = __builtin_amdgcn_perm(HI, HI, gw);
            b[2 * w] = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
            b[2 * w + 1] = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
        }
        return b ^ f.sm;
    }
    __device__ static __forceinline__ void table(uint8_t* lds) {
        const int tid = (int)threadIdx.x;
        for (int i = tid; i < 1024; i += (int)blockDim.x) {
            const uint64_t g = kGgIq2sGrid[i];
            gg_u32x2 v;
            uint32_t w[2] = { 0u, 0u };
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const uint32_t by = (uint32_t)(g >> (8 * p)) & 0xffu;
                w[p / 4] |= (by == 8u ? 0u : by == 25u ? 1u : 2u) << (8 * (p % 4));
            }
            v.x = w[0];
            v.y = w[1];
            ((gg_u32x2*)(void*)lds)[i] = v;
        }
        gg_wm_signs(lds + 8192);
    }
};

/* IQ2_S in two-block super-blocks (q4g_sb2.h, Q4G_IQ2S_SB2=1). Slab s is units 4 (s & 3) .. + 3 of super-block
 * s >> 2, which are sub-blocks 4 (s & 1) .. + 3 of block s >> 1: the words Wq<GG_IQ2_S>::load reads, bit for bit
 * (r[9] the four qh bytes, r[10] the four scale bytes, gathered from the unit's interleaved qh|sc halves), so every
 * other part is Wq<GG_IQ2_S>'s. */
template <> struct Wq<GG_IQ2_S2> : Wq<GG_IQ2_S> {
    __device__ static __forceinline__ void load(const uint8_t* row, int s, int, uint32_t* r) {
        const uint8_t* b = row + (long long)(s >> 2) * 164;
        const int w0 = 4 * (s & 3);
        r[0] = gg_u16(b + 160 + 2 * ((s >> 1) & 1));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            r[1 + 2 * i] = gg_d32(b + 4 * (w0 + i));
            r[2 + 2 * i] = gg_d32(b + 64 + 4 * (w0 + i));
        }
        const uint32_t p0 = gg_d32(b + 128 + 2 * w0), p1 = gg_d32(b + 132 + 2 * w0);   /* q0 s0 q1 s1 | q2 s2 q3 s3 */
        r[9] = __builtin_amdgcn_perm(p1, p0, 0x06040200u);
        r[10] = __builtin_amdgcn_perm(p1, p0, 0x07050301u);
    }
};

/* IQ4_NL. Slab s is blocks 4s .. 4s + 3 (d, qs[16]; value j the low nibble of qs[j], value j + 16
 * the high one). K step J is the low (J & 1 = 0) or high nibbles of qs[8h .. 8h + 7] of block J >> 1.
 * The sixteen levels as bf16 byte pools in registers: no table. */
constexpr uint32_t gg_wm_pool(int first, int shift) {
    constexpr int kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    uint32_t w = 0;
    for (int i = 0; i < 4; ++i)
        w |= ((__builtin_bit_cast(uint32_t, (float)kv[first + i]) >> (16 + shift)) & 0xffu) << (8 * i);
    return w;
}
template <> struct Wq<GG_IQ4_NL> : WqBase {
    static constexpr int RAW = 12, SPG = 2, TB = 0;
    __device__ static __forceinline__ int xoff(int J, int h) { return 32 * (J >> 1) + 16 * (J & 1) + 8 * h; }
    __device__ static __forceinline__ void load(const uint8_t* row, int s, int h, uint32_t* r) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t* b = row + (long long)(4 * s + i) * 18;
            r[3 * i] = gg_u16(b);
            const gg_u32x2 q = *(gg_gu64a2)(const void*)(b + 2 + 8 * h);
            r[3 * i + 1] = q.x;
            r[3 * i + 2] = q.y;
        }
    }
    __device__ static __forceinline__ float scale(const uint32_t* r, int q, int) { return gg_wm_fin(gg_h2f(r[3 * q])); }
    template <int J>
    __device__ static __forceinline__ r4d_u32x4 bfrag(const uint32_t* r, int, const Pf&, int) {
        constexpr uint32_t L0 = gg_wm_pool(0, 0), L1 = gg_wm_pool(4, 0), L2 = gg_wm_pool(8, 0), L3 = gg_wm_pool(12, 0);
        constexpr uint32_t H0 = gg_wm_pool(0, 8), H1 = gg_wm_pool(4, 8), H2 = gg_wm_pool(8, 8), H3 = gg_wm_pool(12, 8);
        r4d_u32x4 b;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const uint32_t nib = (r[3 * (J >> 1) + 1 + w] >> (4 * (J & 1))) & 0x0F0F0F0Fu;
            const uint32_t sel = nib & 0x07070707u, m = ((nib >> 3) & 0x01010101u) * 0xFFu;
            const uint32_t lo = (__builtin_amdgcn_perm(L3, L2, sel) & m) | (__builtin_amdgcn_perm(L1, L0, sel) & ~m);
            const uint32_t hi = (__builtin_amdgcn_perm(H3, H2, sel) & m) | (__builtin_amdgcn_perm(H1, H0, sel) & ~m);
            b[2 * w] = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
            b[2 * w + 1] = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
        }
        return b;
    }
    __device__ static __forceinline__ void table(uint8_t*) {}
};

/* IQ3_S. Slab s is half s & 1 of block s >> 1; K step J is sub-block J >> 1, group 2 (J & 1) + h;
 * one scale a sub-block. Table: the 512 grid entries as four bf16, then 256 sign masks. */
template <> struct Wq<GG_IQ3_S> : WqBase {
    static constexpr int RAW = 14, SPG = 2, TB = 512 * 8 + 256 * 16;
    __device__ static __forceinline__ int xoff(int J, int h) { return 16 * J + 8 * h; }
    __device__ static __forceinline__ void load(const uint8_t* row, int s, int, uint32_t* r) {
        const uint8_t* b = row + (long long)(s >> 1) * 110;
        const int u0 = 4 * (s & 1);
        r[0] = gg_u16(b) | (gg_u16(b + 106 + 2 * (s & 1)) << 16);
        r[1] = *(gg_gu32a2)(const void*)(b + 66 + u0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const gg_u32x2 q = *(gg_gu64a2)(const void*)(b + 2 + 8 * (u0 + i));
            r[2 + 3 * i] = q.x;
            r[3 + 3 * i] = q.y;
            r[4 + 3 * i] = *(gg_gu32a2)(const void*)(b + 74 + 4 * (u0 + i));
        }
    }
    __device__ static __forceinline__ float scale(const uint32_t* r, int q, int) {
        const uint32_t n = (r[0] >> (16 + 4 * q)) & 15u;
        return gg_wm_fin(gg_h2f(r[0] & 0xffffu)) * (float)(int)(1u + 2u * n);
    }
    struct Pf { gg_u32x2 g0, g1; r4d_u32x4 sm; };
    template <int J>
    __device__ static __forceinline__ void pre(const uint32_t* r, int h, const uint8_t* tab, Pf& f) {
        constexpr int SB = J >> 1;
        const int G = 2 * (J & 1) + h;
        const uint32_t cw = G < 2 ? r[2 + 3 * SB] : r[3 + 3 * SB];
        const uint32_t qh = gg_byte(r[1], SB);
        const uint32_t gi0 = gg_byte(cw, 2 * (G & 1)) | (((qh >> (2 * G)) & 1u) << 8);
        const uint32_t gi1 = gg_byte(cw, 2 * (G & 1) + 1) | (((qh >> (2 * G + 1)) & 1u) << 8);
        f.g0 = *(const gg_u32x2*)(const void*)(tab + 8 * gi0);
        f.g1 = *(const gg_u32x2*)(const void*)(tab + 8 * gi1);
        f.sm = *(const r4d_u32x4*)(const void*)(tab + 4096 + 16 * gg_byte(r[4 + 3 * SB], G));
    }
    template <int J>
    __device__ static __forceinline__ r4d_u32x4 bfrag(const uint32_t*, int, const Pf& f, int) {
        r4d_u32x4 b;
        b[0] = f.g0.x;
        b[1] = f.g0.y;
        b[2] = f.g1.x;
        b[3] = f.g1.y;
        return b ^ f.sm;
    }
    __device__ static __forceinline__ void table(uint8_t* lds) {
        const int tid = (int)threadIdx.x;
        for (int i = tid; i < 512; i += (int)blockDim.x) {
            const uint32_t g = kGgIq3sGrid[i];
            gg_u32x2 v;
            v.x = gg_wm_pk((float)gg_byte(g, 0), (float)gg_byte(g, 1));
            v.y = gg_wm_pk((float)gg_byte(g, 2), (float)gg_byte(g, 3));
            ((gg_u32x2*)(void*)lds)[i] = v;
        }
        gg_wm_signs(lds + 4096);
    }
};

/* Q2_0. Slab s is blocks 2s, 2s + 1; K step J is values 16 (J & 3) + 8h .. + 7 of block J >> 2, so
 * two bytes of qs. Table: a byte's four values (code - 1) as bf16. */
template <> struct Wq<GG_Q2_0> : WqBase {
    static constexpr int RAW = 10, SPG = 4, TB = 256 * 8;
    __device__ static __forceinline__ int xoff(int J, int h) { return 16 * J + 8 * h; }
    __device__ static __forceinline__ void load(const uint8_t* row, int s, int, uint32_t* r) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint8_t* b = row + (long long)(2 * s + i) * 18;
            r[5 * i] = gg_u16(b);
            const gg_u32x2 q0 = *(gg_gu64a2)(const void*)(b + 2);
            const gg_u32x2 q1 = *(gg_gu64a2)(const void*)(b + 10);
            r[5 * i + 1] = q0.x;
            r[5 * i + 2] = q0.y;
            r[5 * i + 3] = q1.x;
            r[5 * i + 4] = q1.y;
        }
    }
    __device__ static __forceinline__ float scale(const uint32_t* r, int q, int) { return gg_wm_fin(gg_h2f(r[5 * q])); }
    struct Pf { gg_u32x2 g0, g1; };
    template <int J>
    __device__ static __forceinline__ void pre(const uint32_t* r, int h, const uint8_t* tab, Pf& f) {
        const uint32_t cw = r[5 * (J >> 2) + 1 + (J & 3)];
        f.g0 = *(const gg_u32x2*)(const void*)(tab + 8 * gg_byte(cw, 2 * h));
        f.g1 = *(const gg_u32x2*)(const void*)(tab + 8 * gg_byte(cw, 2 * h + 1));
    }
    template <int J>
    __device__ static __forceinline__ r4d_u32x4 bfrag(const uint32_t*, int, const Pf& f, int) {
        r4d_u32x4 b;
        b[0] = f.g0.x;
        b[1] = f.g0.y;
        b[2] = f.g1.x;
        b[3] = f.g1.y;
        return b;
    }
    __device__ static __forceinline__ void table(uint8_t* lds) {
        const int tid = (int)threadIdx.x;
        for (int i = tid; i < 256; i += (int)blockDim.x) {
            gg_u32x2 v;
            v.x = gg_wm_pk((float)((i & 3) - 1), (float)(((i >> 2) & 3) - 1));
            v.y = gg_wm_pk((float)(((i >> 4) & 3) - 1), (float)(((i >> 6) & 3) - 1));
            ((gg_u32x2*)(void*)lds)[i] = v;
        }
    }
};

/* Four bf16 byte pools of sixteen levels picked by each nibble of `nib` (one a byte) as two bf16
 * pairs: LV(i) is level i. */
constexpr int gg_wm_q4(int i) { return i; }
template <int (*LV)(int)>
constexpr uint32_t gg_wm_pool_of(int first, int shift) {
    uint32_t w = 0;
    for (int i = 0; i < 4; ++i)
        w |= ((__builtin_bit_cast(uint32_t, (float)LV(first + i)) >> (16 + shift)) & 0xffu) << (8 * i);
    return w;
}
template <int (*LV)(int)>
__device__ __forceinline__ void gg_wm_nib(uint32_t nib, uint32_t* out) {
    constexpr uint32_t L0 = gg_wm_pool_of<LV>(0, 0), L1 = gg_wm_pool_of<LV>(4, 0);
    constexpr uint32_t L2 = gg_wm_pool_of<LV>(8, 0), L3 = gg_wm_pool_of<LV>(12, 0);
    constexpr uint32_t H0 = gg_wm_pool_of<LV>(0, 8), H1 = gg_wm_pool_of<LV>(4, 8);
    constexpr uint32_t H2 = gg_wm_pool_of<LV>(8, 8), H3 = gg_wm_pool_of<LV>(12, 8);
    const uint32_t sel = nib & 0x07070707u, m = ((nib >> 3) & 0x01010101u) * 0xFFu;
    const uint32_t lo = (__builtin_amdgcn_perm(L3, L2, sel) & m) | (__builtin_amdgcn_perm(L1, L0, sel) & ~m);
    const uint32_t hi = (__builtin_amdgcn_perm(H3, H2, sel) & m) | (__builtin_amdgcn_perm(H1, H0, sel) & ~m);
    out[0] = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
    out[1] = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
}
constexpr int gg_wm_nl(int i) {
    constexpr int kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    return kv[i];
}

/* Q4_K, after stock's Q5_K: the nibble goes to the WMMA as is, d sc scales the group's sum and the
 * min term is -dmin m times the staged rows' 32-value group sums. Slab s is chunks 2c, 2c + 1 of
 * block s >> 1 (c = s & 1); K step J is scale group J >> 1 = (chunk jl, nibble half), l-half J & 1.
 * ql pair i = (chunk 2c + (i >> 1), l-half i & 1). */
template <> struct Wq<GG_Q4_K> : WqBase {
    static constexpr int RAW = 12, SPG = 2, TB = 0, XG = 32, MINS = 1, ROLL = 1, GUARD = 1, PIPE = 0;
    static constexpr uint32_t EARLY = 0x00fu;   /* d / dmin and scales */
    static constexpr float XGK = 1.0f;
    __device__ static __forceinline__ int xoff(int J, int h) { return 16 * J + 8 * h; }
    __device__ static __forceinline__ void lql(const uint8_t* b, int c, int h, int i, uint32_t* r) {
        const gg_u32x2 q = *(gg_gu64a2)(const void*)(b + 16 + 32 * (2 * c + (i >> 1)) + 16 * (i & 1) + 8 * h);
        r[4 + 2 * i] = q.x;
        r[5 + 2 * i] = q.y;
    }
    __device__ static __forceinline__ void load(const uint8_t* row, int s, int h, uint32_t* r) {
        const uint8_t* b = row + (long long)(s >> 1) * 144;
#pragma unroll
        for (int i = 0; i < 4; ++i) r[i] = *(gg_gu32a2)(const void*)(b + 4 * i);
#pragma unroll
        for (int i = 0; i < 4; ++i) lql(b, s & 1, h, i, r);
    }
    template <int J>
    __device__ static __forceinline__ void reload(const uint8_t* row, int s, int h, uint32_t* r) {
        const uint8_t* b = row + (long long)(s >> 1) * 144;
        if constexpr (J == 2 || J == 3) lql(b, s & 1, h, J - 2, r);
        if constexpr (J >= 6) lql(b, s & 1, h, J - 4, r);
    }
    __device__ static __forceinline__ float scale(const uint32_t* r, int g, int s) {
        const uint32_t qa = gg_byte(r[1], g), qc = gg_byte(r[3], g);
        const uint32_t sc = (s & 1) ? ((qc & 0xFu) | ((qa >> 6) << 4)) : (qa & 63u);
        return gg_wm_fin(gg_h2f(r[0] & 0xffffu)) * (float)sc;
    }
    __device__ static __forceinline__ float mins(const uint32_t* r, int g, int s) {
        const uint32_t qb = gg_byte(r[2], g), qc = gg_byte(r[3], g);
        const uint32_t mn = (s & 1) ? ((qc >> 4) | ((qb >> 6) << 4)) : (qb & 63u);
        return -(gg_wm_fin(gg_h2f(r[0] >> 16)) * (float)mn);
    }
    template <int J>
    __device__ static __forceinline__ r4d_u32x4 bfrag(const uint32_t* r, int, const Pf&, int) {
        constexpr int G = J >> 1, QL = 4 + 2 * (2 * (G >> 1) + (J & 1)), HI = G & 1;
        r4d_u32x4 b;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t p[2];
            gg_wm_nib<gg_wm_q4>((r[QL + w] >> (4 * HI)) & 0x0F0F0F0Fu, p);
            b[2 * w] = p[0];
            b[2 * w + 1] = p[1];
        }
        return b;
    }
    __device__ static __forceinline__ void table(uint8_t*) {}
};

/* IQ4_XS: IQ4_NL's levels with one scale a 32-value sub-block, d (ls - 32). Slab s is sub-blocks
 * 4 (s & 1) .. + 3 of block s >> 1; K steps as IQ4_NL's. */
template <> struct Wq<GG_IQ4_XS> : WqBase {
    static constexpr int RAW = 10, SPG = 2, TB = 0;
    __device__ static __forceinline__ int xoff(int J, int h) { return 32 * (J >> 1) + 16 * (J & 1) + 8 * h; }
    __device__ static __forceinline__ void load(const uint8_t* row, int s, int h, uint32_t* r) {
        const uint8_t* b = row + (long long)(s >> 1) * 136;
        r[0] = *(gg_gu32a2)(const void*)b;
        r[1] = *(gg_gu32a2)(const void*)(b + 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const gg_u32x2 q = *(gg_gu64a2)(const void*)(b + 8 + 16 * (4 * (s & 1) + i) + 8 * h);
            r[2 + 2 * i] = q.x;
            r[3 + 2 * i] = q.y;
        }
    }
    __device__ static __forceinline__ float scale(const uint32_t* r, int q, int s) {
        const int u = 4 * (s & 1) + q;
        const uint32_t lo = (gg_byte(r[1], u >> 1) >> (4 * (u & 1))) & 15u;
        const uint32_t hi = ((r[0] >> 16) >> (2 * u)) & 3u;
        return gg_wm_fin(gg_h2f(r[0] & 0xffffu)) * (float)((int)(lo | (hi << 4)) - 32);
    }
    template <int J>
    __device__ static __forceinline__ r4d_u32x4 bfrag(const uint32_t* r, int, const Pf&, int) {
        r4d_u32x4 b;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t p[2];
            gg_wm_nib<gg_wm_nl>((r[2 + 2 * (J >> 1) + w] >> (4 * (J & 1))) & 0x0F0F0F0Fu, p);
            b[2 * w] = p[0];
            b[2 * w + 1] = p[1];
        }
        return b;
    }
    __device__ static __forceinline__ void table(uint8_t*) {}
};

/* The seven sign bits `sx` of a group of eight and their parity (iq2_xxs, iq2_xs), spread so that sq << (15 - 2 p) has the
 * sign of value 2 p at bit 15 and of 2 p + 1 at bit 31 (Radiance's form: no sign table, one LDS read a fragment fewer). */
__device__ __forceinline__ uint32_t gg_wm_sq(uint32_t sx) {
    const uint32_t sg = sx | ((uint32_t)__builtin_popcount(sx) << 7);
    return sg | (sg << 15);
}

/* IQ2_XS. Slab s is half s & 1 of block s >> 1; K step J is sub-block J >> 1, group 2 (J & 1) + h. The scale nibble changes
 * every 16 values, so every K step, as IQ2_S'. Table: the 512 grid entries as byte selectors into IQ2_S' pools. */
template <> struct Wq<GG_IQ2_XS> : WqBase {
    static constexpr int RAW = 10, SPG = 1, TB = 512 * 8;
    __device__ static __forceinline__ int xoff(int J, int h) { return 16 * J + 8 * h; }
    __device__ static __forceinline__ void load(const uint8_t* row, int s, int, uint32_t* r) {
        const uint8_t* b = row + (long long)(s >> 1) * 74;
        const int u0 = 4 * (s & 1);
        r[0] = gg_u16(b);
        r[1] = *(gg_gu32a2)(const void*)(b + 66 + u0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const gg_u32x2 q = *(gg_gu64a2)(const void*)(b + 2 + 8 * (u0 + i));
            r[2 + 2 * i] = q.x;
            r[3 + 2 * i] = q.y;
        }
    }
    __device__ static __forceinline__ float scale(const uint32_t* r, int q, int) {
        return gg_wm_fin(gg_h2f(r[0])) * (0.5f + (float)((r[1] >> (4 * q)) & 15u)) * 0.25f;
    }
    struct Pf { gg_u32x2 g; uint32_t sq; };
    template <int J>
    __device__ static __forceinline__ void pre(const uint32_t* r, int h, const uint8_t* tab, Pf& f) {
        const uint32_t q = (r[2 + J] >> (16 * h)) & 0xffffu;
        f.g = *(const gg_u32x2*)(const void*)(tab + 8 * (q & 511u));
        f.sq = gg_wm_sq(q >> 9);
    }
    template <int J>
    __device__ static __forceinline__ r4d_u32x4 bfrag(const uint32_t*, int, const Pf& f, int) {
        constexpr uint32_t M = 0x80008000u, LO = Wq<GG_IQ2_S>::LO, HI = Wq<GG_IQ2_S>::HI;
        r4d_u32x4 b;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const uint32_t gw = w ? f.g.y : f.g.x;
            const uint32_t lo = __builtin_amdgcn_perm(LO, LO, gw), hi = __builtin_amdgcn_perm(HI, HI, gw);
            b[2 * w] = __builtin_amdgcn_perm(hi, lo, 0x05010400u) | (M & (f.sq << (15 - 4 * w)));
            b[2 * w + 1] = __builtin_amdgcn_perm(hi, lo, 0x07030602u) | (M & (f.sq << (13 - 4 * w)));
        }
        return b;
    }
    __device__ static __forceinline__ void table(uint8_t* lds) {
        for (int i = (int)threadIdx.x; i < 512; i += (int)blockDim.x) {
            const uint64_t g = kQgIq2xsGrid[i];
            uint32_t w[2] = { 0u, 0u };
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const uint32_t by = (uint32_t)(g >> (8 * p)) & 0xffu;
                w[p / 4] |= (by == 8u ? 0u : by == 25u ? 1u : 2u) << (8 * (p % 4));
            }
            gg_u32x2 v;
            v.x = w[0];
            v.y = w[1];
            ((gg_u32x2*)(void*)lds)[i] = v;
        }
    }
};

/* Eight bf16 levels LV(0..7) picked by four selector bytes, as two bf16 pairs. */
template <int (*LV)(int)>
__device__ __forceinline__ void gg_wm_oct(uint32_t sel, uint32_t* out) {
    constexpr uint32_t L0 = gg_wm_pool_of<LV>(0, 0), L1 = gg_wm_pool_of<LV>(4, 0);
    constexpr uint32_t H0 = gg_wm_pool_of<LV>(0, 8), H1 = gg_wm_pool_of<LV>(4, 8);
    const uint32_t lo = __builtin_amdgcn_perm(L1, L0, sel), hi = __builtin_amdgcn_perm(H1, H0, sel);
    out[0] = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
    out[1] = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
}
constexpr int gg_wm_m4(int i) { return i - 4; }
constexpr int gg_wm_m8(int i) { return i - 8; }
constexpr int gg_wm_m16(int i) { return i - 16; }
/* iq1_m's values times eight, 8 g +- 1 for the grid byte b = g + 1: levels 0..2 with delta +1/8, 4..6 with -1/8. */
constexpr int gg_wm_i1(int i) { return (i & 3) == 3 ? 0 : 8 * ((i & 3) - 1) + (i < 4 ? 1 : -1); }

/* IQ1_M. Slab s is sub-blocks 4 (s & 1) .. + 3 of block s >> 1; K step J is sub-block J >> 1, group 2 (J & 1) + h. The value
 * 8 (g + delta) is exact in bf16 and the eighth joins the scale, which changes every 16 values. Table: the 2048 grid
 * entries plus one, a byte a value. */
template <> struct Wq<GG_IQ1_M> : WqBase {
    static constexpr int RAW = 8, SPG = 1, TB = 2048 * 8;
    __device__ static __forceinline__ int xoff(int J, int h) { return 16 * J + 8 * h; }
    __device__ static __forceinline__ void load(const uint8_t* row, int s, int, uint32_t* r) {
        const uint8_t* b = row + (long long)(s >> 1) * 56;
        const int c = s & 1;
        const gg_u32x2 sc = *(gg_gu64a2)(const void*)(b + 48), qh = *(gg_gu64a2)(const void*)(b + 32 + 8 * c);
        const gg_u32x2 q0 = *(gg_gu64a2)(const void*)(b + 16 * c), q1 = *(gg_gu64a2)(const void*)(b + 16 * c + 8);
        r[0] = sc.x;
        r[1] = sc.y;
        r[2] = q0.x;
        r[3] = q0.y;
        r[4] = q1.x;
        r[5] = q1.y;
        r[6] = qh.x;
        r[7] = qh.y;
    }
    __device__ static __forceinline__ float scale(const uint32_t* r, int q, int s) {
        const uint32_t a = r[0], b = r[1];
        const uint32_t d = ((a >> 12) & 0xFu) | ((a >> 24) & 0xF0u) | ((b >> 4) & 0xF00u) | ((b >> 16) & 0xF000u);
        const uint32_t n = ((s & 1 ? b : a) >> (16 * (q >> 2) + 3 * (q & 3))) & 7u;
        return gg_wm_fin(gg_h2f(d)) * (float)(int)(2u * n + 1u) * 0.125f;
    }
    struct Pf { gg_u32x2 g; uint32_t dl; };
    template <int J>
    __device__ static __forceinline__ void pre(const uint32_t* r, int h, const uint8_t* tab, Pf& f) {
        constexpr int SB = J >> 1;
        const int G = 2 * (J & 1) + h;
        const uint32_t n = (r[6 + (SB >> 1)] >> (16 * (SB & 1) + 4 * G)) & 15u;
        f.g = *(const gg_u32x2*)(const void*)(tab + 8 * (gg_byte(r[2 + SB], G) | ((n & 7u) << 8)));
        f.dl = (n & 8u) ? 0x04040404u : 0u;
    }
    template <int J>
    __device__ static __forceinline__ r4d_u32x4 bfrag(const uint32_t*, int, const Pf& f, int) {
        r4d_u32x4 b;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t p[2];
            gg_wm_oct<gg_wm_i1>((w ? f.g.y : f.g.x) | f.dl, p);
            b[2 * w] = p[0];
            b[2 * w + 1] = p[1];
        }
        return b;
    }
    __device__ static __forceinline__ void table(uint8_t* lds) {
        for (int i = (int)threadIdx.x; i < 2048; i += (int)blockDim.x) ((uint64_t*)(void*)lds)[i] = kQgIq1GridP1[i];
    }
};

/* Q3_K. Slab s is half j = s & 1 of block s >> 1; K step J is run J >> 1, l-half J & 1, one six-bit scale each. Values
 * q - 4 from the two low bits and the high bit of hmask. */
template <> struct Wq<GG_Q3_K> : WqBase {
    static constexpr int RAW = 12, SPG = 1, TB = 0;
    __device__ static __forceinline__ int xoff(int J, int h) { return 16 * J + 8 * h; }
    __device__ static __forceinline__ void load(const uint8_t* row, int s, int h, uint32_t* r) {
        const uint8_t* b = row + (long long)(s >> 1) * 110;
#pragma unroll
        for (int i = 0; i < 2; ++i) {                        /* l-half i */
            const gg_u32x2 m = *(gg_gu64a2)(const void*)(b + 16 * i + 8 * h);
            const gg_u32x2 q = *(gg_gu64a2)(const void*)(b + 32 + 32 * (s & 1) + 16 * i + 8 * h);
            r[4 * i] = q.x;
            r[4 * i + 1] = q.y;
            r[4 * i + 2] = m.x;
            r[4 * i + 3] = m.y;
        }
        r[8] = *(gg_gu32a2)(const void*)(b + 96);
        r[9] = *(gg_gu32a2)(const void*)(b + 100);
        r[10] = *(gg_gu32a2)(const void*)(b + 104);
        r[11] = gg_u16(b + 108);
    }
    __device__ static __forceinline__ float scale(const uint32_t* r, int k, int s) {
        const int j = s & 1;
        const uint32_t lo = (gg_byte(r[8 + (k >> 2)], k & 3) >> (4 * j)) & 15u;
        const uint32_t hi = (gg_byte(r[10], k & 3) >> (4 * j + 2 * (k >> 2))) & 3u;
        return gg_wm_fin(gg_h2f(r[11])) * (float)((int)(lo | (hi << 4)) - 32);
    }
    template <int J>
    __device__ static __forceinline__ r4d_u32x4 bfrag(const uint32_t* r, int, const Pf&, int s) {
        constexpr int R = J >> 1, Q = 4 * (J & 1);
        r4d_u32x4 b;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t p[2];
            const uint32_t lo = (r[Q + w] >> (2 * R)) & 0x03030303u;
            const uint32_t hi = (r[Q + 2 + w] >> (4 * (s & 1) + R)) & 0x01010101u;
            gg_wm_oct<gg_wm_m4>(lo | (hi << 2), p);
            b[2 * w] = p[0];
            b[2 * w + 1] = p[1];
        }
        return b;
    }
    __device__ static __forceinline__ void table(uint8_t*) {}
};

/* Q4_0: IQ4_NL's blocks and K steps with the levels q - 8. */
template <> struct Wq<GG_Q4_0> : Wq<GG_IQ4_NL> {
    template <int J>
    __device__ static __forceinline__ r4d_u32x4 bfrag(const uint32_t* r, int, const Pf&, int) {
        r4d_u32x4 b;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t p[2];
            gg_wm_nib<gg_wm_m8>((r[3 * (J >> 1) + 1 + w] >> (4 * (J & 1))) & 0x0F0F0F0Fu, p);
            b[2 * w] = p[0];
            b[2 * w + 1] = p[1];
        }
        return b;
    }
};

/* Q5_0: Q4_0's with a fifth bit a value (bit k of qh), the levels q - 16: the nibble's level in each half of the range, then
 * the half the bit names. */
template <> struct Wq<GG_Q5_0> : WqBase {
    static constexpr int RAW = 16, SPG = 2, TB = 0;
    __device__ static __forceinline__ int xoff(int J, int h) { return 32 * (J >> 1) + 16 * (J & 1) + 8 * h; }
    __device__ static __forceinline__ void load(const uint8_t* row, int s, int h, uint32_t* r) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t* b = row + (long long)(4 * s + i) * 22;
            const gg_u32x2 q = *(gg_gu64a2)(const void*)(b + 6 + 8 * h);
            r[4 * i] = gg_u16(b);
            r[4 * i + 1] = q.x;
            r[4 * i + 2] = q.y;
            r[4 * i + 3] = *(gg_gu32a2)(const void*)(b + 2);
        }
    }
    __device__ static __forceinline__ float scale(const uint32_t* r, int q, int) { return gg_wm_fin(gg_h2f(r[4 * q])); }
    template <int J>
    __device__ static __forceinline__ r4d_u32x4 bfrag(const uint32_t* r, int h, const Pf&, int) {
        const uint32_t hb = r[4 * (J >> 1) + 3] >> (16 * (J & 1) + 8 * h);
        r4d_u32x4 b;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t a[2], c[2];
            const uint32_t nib = (r[4 * (J >> 1) + 1 + w] >> (4 * (J & 1))) & 0x0F0F0F0Fu;
            gg_wm_nib<gg_wm_m16>(nib, a);
            gg_wm_nib<gg_wm_q4>(nib, c);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t k = hb >> (4 * w + 2 * p);
                const uint32_t m = ((k & 1u) ? 0xffffu : 0u) | ((k & 2u) ? 0xffff0000u : 0u);
                b[2 * w + p] = (c[p] & m) | (a[p] & ~m);
            }
        }
        return b;
    }
    __device__ static __forceinline__ void table(uint8_t*) {}
};

/* gg_wm_sgb_kernel, SGB (Q4G_WMMA_SGB, plan 0m item 8; 0 is the kernel as it was): each step's schedule, set with
 * __builtin_amdgcn_sched_group_barrier inside the step's region (the step still ends at its sched_barrier, so no step's
 * reads move into another). Form 1: the step's LDS A-fragment reads, each followed by that row tile's two WMMAs, so a
 * read is not drained before the first WMMA. Form 2: as form 1, with up to four plain vector instructions (the next
 * fragment's decode) placed after each WMMA. Only the order of instructions changes, not any sum or its order. */
template <int T, int MT, bool MOE, typename OT>
__global__ __launch_bounds__(256) void gg_wm_kernel(GgTiledArgs A) {
    constexpr int SGB = 0;
#include "q4g_wm_body.inc"
}
template <int T, int MT, bool MOE, typename OT, int SGB>
__global__ __launch_bounds__(256) void gg_wm_sgb_kernel(GgTiledArgs A) {
    static_assert(SGB == 1 || SGB == 2, "the SGB forms");
#include "q4g_wm_body.inc"
}

constexpr int kWmMT = 3;                 /* 16-row tiles a block */
}  /* namespace */
/* Q4G_WMMA_SGB=1 or 2 (read once at load; anything else is 0): gg_wm_kernel's SGB form. */
static int q4g_wmma_sgb_env() {
    const char* e = std::getenv("Q4G_WMMA_SGB");
    const int v = e ? std::atoi(e) : 0;
    if (v != 1 && v != 2) return 0;
    std::fprintf(stderr, "q4g: Q4G_WMMA_SGB=%d: matrix-core prompt rows with set step schedules\n", v);
    return v;
}
static const int q4g_wmma_sgb = q4g_wmma_sgb_env();
namespace {

template <int T>
int gg_launch_wm_t(RadStream s, bool moe, bool f32out, const GgTiledArgs& A, dim3 grid) {
    constexpr int BM = 16 * kWmMT;
    constexpr int XGE = Wq<T>::XG > 0 ? kWmS / (Wq<T>::XG > 0 ? Wq<T>::XG : 1) * BM : 0;
    const unsigned lds = (unsigned)(Wq<T>::TB + 2 * BM * kWmXP * 2 + 2 * XGE * 4);
    if (q4g_wmma_sgb == 1) {
        if (moe) return R4D_EMIT(s, (gg_wm_sgb_kernel<T, kWmMT, true, uint16_t, 1>), grid, dim3(256), lds, A);
        if (f32out) return R4D_EMIT(s, (gg_wm_sgb_kernel<T, kWmMT, false, float, 1>), grid, dim3(256), lds, A);
        return R4D_EMIT(s, (gg_wm_sgb_kernel<T, kWmMT, false, uint16_t, 1>), grid, dim3(256), lds, A);
    }
    if (q4g_wmma_sgb == 2) {
        if (moe) return R4D_EMIT(s, (gg_wm_sgb_kernel<T, kWmMT, true, uint16_t, 2>), grid, dim3(256), lds, A);
        if (f32out) return R4D_EMIT(s, (gg_wm_sgb_kernel<T, kWmMT, false, float, 2>), grid, dim3(256), lds, A);
        return R4D_EMIT(s, (gg_wm_sgb_kernel<T, kWmMT, false, uint16_t, 2>), grid, dim3(256), lds, A);
    }
    if (moe) return R4D_EMIT(s, (gg_wm_kernel<T, kWmMT, true, uint16_t>), grid, dim3(256), lds, A);
    if (f32out) return R4D_EMIT(s, (gg_wm_kernel<T, kWmMT, false, float>), grid, dim3(256), lds, A);
    return R4D_EMIT(s, (gg_wm_kernel<T, kWmMT, false, uint16_t>), grid, dim3(256), lds, A);
}

}  /* namespace */

/* Q4G_NO_WMMA: "1" turns every matrix-core row off, a list ("iq3_s,q2_0") only those types'. */
static bool wm_off(int ty) {
    static const char* const e = std::getenv("Q4G_NO_WMMA");
    if (!e || !*e || !std::strcmp(e, "0")) return false;
    const char* name = ty == GG_IQ2_S ? "iq2_s" : ty == GG_IQ3_S ? "iq3_s" : ty == GG_Q2_0 ? "q2_0"
                     : ty == GG_Q4_K ? "q4_K" : ty == GG_IQ4_XS ? "iq4_xs" : ty == GG_IQ2_XS ? "iq2_xs"
                     : ty == GG_IQ1_M ? "iq1_m" : ty == GG_Q3_K ? "q3_K" : ty == GG_Q4_0 ? "q4_0"
                     : ty == GG_Q5_0 ? "q5_0" : "iq4_nl";
    return !std::strcmp(e, "1") || std::strstr(e, name) != nullptr;
}

bool q4g_wm_ok(int ty, int K) {
    if (K % kWmS || wm_off(ty)) return false;
    switch (ty) {
    case GG_IQ2_S: return K % 256 == 0;
    case GG_IQ4_NL: return true;
    case GG_IQ3_S: return K % 256 == 0;
    case GG_Q2_0: return true;
    case GG_Q4_0:
    case GG_Q5_0: return true;
    case GG_IQ2_XS:
    case GG_IQ1_M:
    case GG_Q3_K:
    case GG_Q4_K:
    case GG_IQ4_XS: return K % 256 == 0;
    default: return false;
    }
}

int q4g_launch_wm(RadStream s, int ty, bool moe, bool f32out, const GgTiledArgs& A) {
    constexpr int BM = 16 * kWmMT;
    /* At most one partial block an expert. */
    const dim3 grid((unsigned)((A.M + BM - 1) / BM + (moe ? A.n_expert : 0)), (unsigned)((A.N + kWmBN - 1) / kWmBN));
    if (grid.y > 65535u) return R4D_NO(RAD_E_SHAPE);
    switch (ty) {
    case GG_IQ2_S: return gg_launch_wm_t<GG_IQ2_S>(s, moe, f32out, A, grid);
    case GG_IQ2_S2: return gg_launch_wm_t<GG_IQ2_S2>(s, moe, f32out, A, grid);
    case GG_IQ4_NL: return gg_launch_wm_t<GG_IQ4_NL>(s, moe, f32out, A, grid);
    case GG_IQ3_S: return gg_launch_wm_t<GG_IQ3_S>(s, moe, f32out, A, grid);
    case GG_Q2_0: return gg_launch_wm_t<GG_Q2_0>(s, moe, f32out, A, grid);
    case GG_Q4_K: return gg_launch_wm_t<GG_Q4_K>(s, moe, f32out, A, grid);
    case GG_IQ4_XS: return gg_launch_wm_t<GG_IQ4_XS>(s, moe, f32out, A, grid);
    case GG_IQ2_XS: return gg_launch_wm_t<GG_IQ2_XS>(s, moe, f32out, A, grid);
    case GG_IQ1_M: return gg_launch_wm_t<GG_IQ1_M>(s, moe, f32out, A, grid);
    case GG_Q3_K: return gg_launch_wm_t<GG_Q3_K>(s, moe, f32out, A, grid);
    case GG_Q4_0: return gg_launch_wm_t<GG_Q4_0>(s, moe, f32out, A, grid);
    case GG_Q5_0: return gg_launch_wm_t<GG_Q5_0>(s, moe, f32out, A, grid);
    default: return R4D_NO(RAD_E_DTYPE);
    }
}
