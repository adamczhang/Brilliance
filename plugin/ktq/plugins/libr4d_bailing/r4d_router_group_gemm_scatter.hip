// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance kernels/libr4d and radiance-ktq libr4d_nemochonk.
/* r4d_router_group_gemm_scatter.hip -- RDNA 4 (gfx1201) level-2 chained fused BF16/F32 router
 * GEMM + group-limited sigmoid routing + stable single-workgroup counting scatter (+ optional
 * ungated shared-arm gate fill and inverse slot map) for M <= 64 and n_expert <= 512.
 *
 * Dispatch paths:
 *   - M = 1..8: persistent 4-wave/WG direct v_dot2_f32_bf16 (BF16 weights) or float4 FMA (F32
 *     weights) GEMV over <= 64 WGs (<= 256 waves <= 384 chain_room; <= 128 WGs when unchained or
 *     RADIANCE_CHAIN_UNBOUNDED=1), agent-scope arrival counter, and last-WG group top-k + scatter.
 *   - M = 9..64: split-K WMMA v_wmma_f32_16x16x16_bf16_w32_gfx12 (exact BF16 or 2-BF16 Ozaki F32)
 *     at 8 waves/WG capped to <= 48 WGs (<= 384 waves) when chained by default, reusing LDS for
 *     the last-WG group top-k + stable scatter.
 */
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

namespace {

constexpr uint32_t  kWave         = 32u;
constexpr uint32_t  kMaxExpert    = 512u;
constexpr uint32_t  kMaxProtect   = 8u;
constexpr uint32_t  kScatterSmall = 1024u;
constexpr uint32_t  kScatterCh    = 256u;   /* M <= 8, top_k <= 32 -> 7.1 KiB LDS */
constexpr long long kMaxM         = 64;
constexpr uint32_t  kRgKU         = 8u;

struct BsgProtect {
    uint32_t n;
    uint16_t e[kMaxProtect];
};

/* Compact bit-packed geometry (8 SGPRs total instead of 17) to keep 0 SGPR spills across OWN=16. */
struct BsgGeom {
    uint32_t p0;  /* M[0..7], n_expert[8..17], n_local[18..27], norm[28], bias_bf16[29] */
    uint32_t p1;  /* top_k[0..5], n_group[6..11], topk_group[12..17], sk_shift[18..20], tpb[21..27] */
    uint32_t K, lg_ld, gate_ld, gs_rcp;
    int32_t  base;
    float    route_scale;
};

__device__ __forceinline__ uint32_t bsg_M(const BsgGeom& g)        { return g.p0 & 0xffu; }
__device__ __forceinline__ uint32_t bsg_ne(const BsgGeom& g)       { return (g.p0 >> 8) & 0x3ffu; }
__device__ __forceinline__ uint32_t bsg_nl(const BsgGeom& g)       { return (g.p0 >> 18) & 0x3ffu; }
__device__ __forceinline__ uint32_t bsg_norm(const BsgGeom& g)     { return (g.p0 >> 28) & 1u; }
__device__ __forceinline__ uint32_t bsg_bias_bf(const BsgGeom& g)  { return (g.p0 >> 29) & 1u; }
__device__ __forceinline__ uint32_t bsg_k(const BsgGeom& g)        { return g.p1 & 0x3fu; }
__device__ __forceinline__ uint32_t bsg_ng(const BsgGeom& g)       { return (g.p1 >> 6) & 0x3fu; }
__device__ __forceinline__ uint32_t bsg_kg(const BsgGeom& g)       { return (g.p1 >> 12) & 0x3fu; }
__device__ __forceinline__ uint32_t bsg_sk_shift(const BsgGeom& g) { return (g.p1 >> 18) & 0x7u; }
__device__ __forceinline__ uint32_t bsg_tpb(const BsgGeom& g)      { return (g.p1 >> 21) & 0x7fu; }

__device__ __forceinline__ int32_t bsg_sort_place(int32_t e, uint32_t n_local,
                                                  const BsgProtect& p) {
    if (p.n == 0u) return e;
    int32_t below = 0;
    int32_t hit   = -1;
#pragma unroll
    for (uint32_t j = 0u; j < kMaxProtect; ++j) {
        if (j < p.n) {
            const int32_t pe = (int32_t)p.e[j];
            if (pe == e) hit = (int32_t)(n_local - p.n + j);
            below += (pe < e) ? 1 : 0;
        }
    }
    return hit >= 0 ? hit : (e - below);
}

inline int bsg_protect_of(const RadArgs* a, long long n_local, BsgProtect* p) {
    std::memset(p, 0, sizeof(*p));
    const char* s = r4d_gets(a, "protect");
    if (!s || !*s) return RAD_OK;
    long long prev = -1;
    while (*s) {
        char* end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (end == s || v <= prev || v >= n_local || p->n >= kMaxProtect)
            return R4D_NO(RAD_E_SHAPE);
        p->e[p->n++] = (uint16_t)v;
        prev = v;
        s = end;
        if (*s == ',') ++s;
        else if (*s) return R4D_NO(RAD_E_SHAPE);
    }
    return RAD_OK;
}

template <uint32_t NW, uint32_t CAP = kScatterSmall>
struct BsgScatterLds {
    static constexpr uint32_t kTiles = (kMaxExpert + NW * kWave - 1u) / (NW * kWave);
    int32_t e[CAP];
    int32_t cnt[kMaxExpert + 1u];
    union {
        struct {
            int32_t tk[CAP];
            int32_t run[CAP];
            int32_t off[kMaxExpert + 1u];
            int32_t wt[kTiles][NW];
        } sc;
        struct {
            float bias[kMaxExpert];
            float rank[NW][kMaxExpert];
        } rg;
    } u;
};

template <uint32_t NW, uint32_t CAP>
__device__ __forceinline__ void bsg_scatter_small_place(
    int32_t* __restrict__ sorted, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint32_t T, uint32_t n_local, BsgScatterLds<NW, CAP>& sl, int32_t* __restrict__ inv) {
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;

    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e >= 0) sl.u.sc.tk[i] = atomicAdd(&sl.cnt[e], 1);
        else if (inv) inv[i] = -1;
    }
    lds_barrier();

    int32_t carry = 0;
    for (uint32_t b = 0u, t = 0u; b < n_local; b += NW * kWave, ++t) {
        const uint32_t e = b + tid;
        const int32_t  v = (e < n_local) ? sl.cnt[e] : 0;
        const int32_t  x = (int32_t)r4d_wave_prefix_u32((uint32_t)v, (int)lane);
        if (lane == kWave - 1u) sl.u.sc.wt[t][wave] = x;
        lds_barrier();
        int32_t below = 0, tot = 0;
#pragma unroll
        for (uint32_t k = 0u; k < NW; ++k) {
            const int32_t c = sl.u.sc.wt[t][k];
            below += (k < wave) ? c : 0;
            tot   += c;
        }
        if (e < n_local) {
            const int32_t o = carry + below + x - v;
            sl.u.sc.off[e] = o;
            off[e]    = o;
            cnt[e]    = v;
        }
        carry += tot;
    }
    if (tid == 0u) off[n_local] = carry;
    lds_barrier();

    for (uint32_t i = (uint32_t)carry + tid; i < T; i += blockDim.x) sorted[i] = -1;
    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e >= 0) sl.u.sc.run[sl.u.sc.off[e] + sl.u.sc.tk[i]] = (int32_t)i;
    }
    lds_barrier();
    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e < 0) continue;
        const int32_t o = sl.u.sc.off[e], n = sl.cnt[e];
        int32_t rank = 0;
        for (int32_t k = 0; k < n; ++k) rank += (sl.u.sc.run[o + k] < (int32_t)i) ? 1 : 0;
        sorted[o + rank] = (int32_t)i;
        if (inv) inv[i] = o + rank;
    }
}

__device__ __forceinline__ unsigned long long bsg_rank_key(float rank, uint32_t e) {
    uint32_t u = __float_as_uint(rank);
    if (u == 0x80000000u) u = 0u;
    const uint32_t k = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return (rank == rank) ? (((unsigned long long)k << 32) | (uint32_t)~e) : 0ull;
}

__device__ __forceinline__ unsigned long long bsg_wave_max_u64(unsigned long long b) {
    unsigned long long o;
    o = r4d_xor_lane_u64<16>(b); b = b > o ? b : o;
    o = r4d_xor_lane_u64<8>(b);  b = b > o ? b : o;
    o = r4d_xor_lane_u64<4>(b);  b = b > o ? b : o;
    o = r4d_xor_lane_u64<2>(b);  b = b > o ? b : o;
    o = r4d_xor_lane_u64<1>(b);  b = b > o ? b : o;
    return b;
}

template <int N>
__device__ __forceinline__ void bsg_top2_merge(float& t0, float& t1) {
    const float o0 = r4d_xor_lane<N>(t0), o1 = r4d_xor_lane<N>(t1);
    const float hi = fmaxf(t0, o0), lo = fmaxf(fminf(t0, o0), fmaxf(t1, o1));
    t0 = hi;
    t1 = lo;
}

__device__ __forceinline__ uint32_t bsg_router_group_row(
    const float* __restrict__ logits,
    const float* __restrict__ s_bias,
    float* __restrict__ w_rank,
    int32_t* __restrict__ ids,
    float* __restrict__ weights,
    uint32_t lg_ld, uint32_t r, uint32_t ne, uint32_t k,
    uint32_t ng, uint32_t kg, uint32_t gs_rcp,
    uint32_t norm, float factor, uint32_t lane) {
    const float* const row = logits + (size_t)r * (size_t)lg_ld;
#pragma unroll 1
    for (uint32_t e = lane; e < ne; e += 32u) {
        const float x  = __hip_atomic_load(&row[e], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const float pv = 1.0f / (1.0f + __expf(-x));
        w_rank[e]      = pv + s_bias[e];
    }

    float group = -INFINITY;
    for (uint32_t grp = 0u; grp < ng; ++grp) {
        float t0 = -INFINITY, t1 = -INFINITY;
#pragma unroll 1
        for (uint32_t e = lane; e < ne; e += 32u) {
            const uint32_t eg = (e * gs_rcp) >> 22;
            const float    v  = (eg == grp) ? w_rank[e] : -INFINITY;
            const float    hi = fmaxf(t0, v);
            t1 = fmaxf(t1, fminf(t0, v));
            t0 = hi;
        }
        bsg_top2_merge<16>(t0, t1);
        bsg_top2_merge<8>(t0, t1);
        bsg_top2_merge<4>(t0, t1);
        bsg_top2_merge<2>(t0, t1);
        bsg_top2_merge<1>(t0, t1);
        if (lane == grp) group = t0 + t1;
    }

    const unsigned long long gkey =
        (lane < ng && group > -INFINITY) ? bsg_rank_key(group, lane) : 0ull;
    uint32_t kept = 0u;
    unsigned long long below = ~0ull;
    for (uint32_t j = 0u; j < kg; ++j) {
        const unsigned long long best = bsg_wave_max_u64(gkey < below ? gkey : 0ull);
        if (best != 0ull) kept |= 1u << ((~(uint32_t)best) & 31u);
        below = best;
    }

    unsigned long long mine = 0ull;
    below = ~0ull;
    for (uint32_t j = 0u; j < k; ++j) {
        unsigned long long best = 0ull;
#pragma unroll 1
        for (uint32_t e = lane; e < ne; e += 32u) {
            const uint32_t eg = (e * gs_rcp) >> 22;
            const unsigned long long ki =
                (((kept >> (eg & 31u)) & 1u) != 0u) ? bsg_rank_key(w_rank[e], e) : 0ull;
            const unsigned long long c = ki < below ? ki : 0ull;
            best = c > best ? c : best;
        }
        best = bsg_wave_max_u64(best);
        if (lane == j) mine = best;
        below = best;
    }

    const uint32_t e = (mine != 0ull) ? ~(uint32_t)mine : 0u;
    const float xsel = (lane < k && e < ne)
                           ? __hip_atomic_load(&row[e], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
                           : 0.0f;
    const float chosen = (lane < k && e < ne) ? (1.0f / (1.0f + __expf(-xsel))) : 0.0f;
    float total = 0.0f;
    for (uint32_t j = 0u; j < k; ++j) total += __shfl(chosen, (int)j, 32);
    const float mult = norm ? (factor / (total + 1e-20f)) : factor;
    if (lane < k) {
        const size_t slot = (size_t)r * (size_t)k + (size_t)lane;
        ids[slot]     = (int32_t)e;
        weights[slot] = chosen * mult;
    }
    return e;
}

/* ----------------------------------------------------------- BF16 dot2 & WMMA helpers */

typedef __bf16 bsg_v2bf __attribute__((ext_vector_type(2)));
typedef __bf16 bsg_v8bf __attribute__((ext_vector_type(8)));
typedef float  bsg_v8f  __attribute__((ext_vector_type(8)));
typedef uint32_t bsg_v2u __attribute__((ext_vector_type(2)));
typedef uint32_t bsg_v4u __attribute__((ext_vector_type(4)));
typedef float    bsg_v4f __attribute__((ext_vector_type(4)));
typedef unsigned long long bsg_v2u64 __attribute__((ext_vector_type(2)));

typedef const __attribute__((address_space(1))) unsigned long long* bsg_gu2;
typedef const __attribute__((address_space(1))) bsg_v4u* bsg_gu4;
typedef const __attribute__((address_space(1))) bsg_v2u* bsg_gu2_32;
typedef const __attribute__((address_space(1))) bsg_v4f* bsg_gf4;

__device__ __forceinline__ float bsg_bfdot2(uint32_t a, uint32_t b, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bsg_v2bf, a),
                                           __builtin_bit_cast(bsg_v2bf, b), acc, false);
}

__device__ __forceinline__ bsg_v8f bsg_mma(bsg_v8bf a, bsg_v8bf b, bsg_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ bsg_v8bf bsg_fragU(bsg_gu2 p, uint32_t u) {
    bsg_v2u64 w;
    w[0] = p[4u * u];
    w[1] = p[4u * u + 2u];
    return __builtin_bit_cast(bsg_v8bf, w);
}

__device__ __forceinline__ size_t bsg_rowGo(uint32_t rowstride, uint32_t row0,
                                            uint32_t lim, uint32_t lane) {
    uint32_t r = row0 + (lane & 15u);
    if (r > lim) r = lim;
    return (size_t)r * (size_t)rowstride + (size_t)(4u * (lane >> 4));
}

__device__ __forceinline__ void bsg_split_f32_pair(float f0, float f1,
                                                   uint32_t* hw, uint32_t* lw) {
    const uint32_t h0 = bf16_hi_rne_nan(f0);
    const uint32_t h1 = bf16_hi_rne_nan(f1);
    const uint32_t l0 = bf16_hi_rne_nan(f0 - __uint_as_float(h0 & 0xffff0000u));
    const uint32_t l1 = bf16_hi_rne_nan(f1 - __uint_as_float(h1 & 0xffff0000u));
    *hw = bf16_pack_hi(h0, h1);
    *lw = bf16_pack_hi(l0, l1);
}

__device__ __forceinline__ void bsg_frag_f32_2bf(const float* p,
                                                 bsg_v8bf* hi_out, bsg_v8bf* lo_out) {
    const bsg_v4f a = *(bsg_gf4)(p + 0);
    const bsg_v4f b = *(bsg_gf4)(p + 8);
    uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
    uint32_t l0 = 0u, l1 = 0u, l2 = 0u, l3 = 0u;
    bsg_split_f32_pair(a[0], a[1], &h0, &l0);
    bsg_split_f32_pair(a[2], a[3], &h1, &l1);
    bsg_split_f32_pair(b[0], b[1], &h2, &l2);
    bsg_split_f32_pair(b[2], b[3], &h3, &l3);
    const bsg_v4u hw = { h0, h1, h2, h3 };
    const bsg_v4u lw = { l0, l1, l2, l3 };
    *hi_out = __builtin_bit_cast(bsg_v8bf, hw);
    *lo_out = __builtin_bit_cast(bsg_v8bf, lw);
}

template <bool W_F32>
__device__ __forceinline__ bsg_v8f bsg_item(const uint16_t* __restrict__ A,
                                            const void* __restrict__ W,
                                            uint32_t M, uint32_t K, uint32_t N,
                                            uint32_t n0, uint32_t m0,
                                            uint32_t ks, uint32_t Ks, uint32_t lane) {
    const uint32_t ksteps = Ks >> 4;
    const size_t   kbase  = (size_t)ks * (size_t)Ks;
    bsg_v8f acc = (bsg_v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    if (n0 < N) {
        const size_t woff = bsg_rowGo(K, n0, N - 1u, lane) + kbase;
        const size_t aoff = bsg_rowGo(K, m0, M - 1u, lane) + kbase;
        bsg_gu2 pa = (bsg_gu2)(const unsigned long long*)(A + aoff);
        if constexpr (W_F32) {
            const float* pw = (const float*)W + woff;
            for (uint32_t s = 0u; s < ksteps; ++s) {
                const bsg_v8bf af = bsg_fragU(pa, 0u);
                bsg_v8bf bh, bl;
                bsg_frag_f32_2bf(pw, &bh, &bl);
                acc = bsg_mma(af, bh, acc);
                acc = bsg_mma(af, bl, acc);
                pw += 16u;
                pa += 4u;
            }
        } else {
            bsg_gu2 pw = (bsg_gu2)(const unsigned long long*)((const uint16_t*)W + woff);
            uint32_t s = 0u;
            for (; s + kRgKU <= ksteps; s += kRgKU) {
#pragma unroll
                for (uint32_t u = 0u; u < kRgKU; ++u) {
                    const bsg_v8bf b = bsg_fragU(pw, u);
                    acc = bsg_mma(bsg_fragU(pa, u), b, acc);
                }
                pw += kRgKU * 4u;
                pa += kRgKU * 4u;
            }
            for (; s < ksteps; ++s) {
                const bsg_v8bf b = bsg_fragU(pw, 0u);
                pw += 4u;
                acc = bsg_mma(bsg_fragU(pa, 0u), b, acc);
                pa += 4u;
            }
        }
    }
    return acc;
}

/* ----------------------------------------------------------- Path 1: Decode GEMV (M = 1..8) */

template <uint32_t RM, bool W_F32, class CH>
__global__ __launch_bounds__(4u * kWave, 2)
void bailing_router_decode_kernel(
    const uint16_t* __restrict__ A,
    const void*     __restrict__ W,
    const void*     __restrict__ bias,
    float*          __restrict__ lg,
    int32_t*        __restrict__ ids,
    float*          __restrict__ ew,
    int32_t*        __restrict__ sorted,
    int32_t*        __restrict__ off,
    int32_t*        __restrict__ cnt,
    uint16_t*       __restrict__ gate,
    int32_t*        __restrict__ inv,
    unsigned int*   __restrict__ ctr,
    BsgGeom g,
    BsgProtect prot) {
    if constexpr (CH::on) r4d_chain_wait();

    __shared__ BsgScatterLds<4u, kScatterCh> sl;
    __shared__ unsigned int s_arrived;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t e_step = gridDim.x * 4u;
    const uint32_t M      = bsg_M(g);
    const uint32_t ne     = bsg_ne(g);

    for (uint32_t e = blockIdx.x * 4u + wave; e < ne; e += e_step) {
        float acc0[RM], acc1[RM];
#pragma unroll
        for (uint32_t m = 0u; m < RM; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
        }

        if constexpr (W_F32) {
            const float* const wrow = (const float*)W + (size_t)e * (size_t)g.K;
            for (uint32_t k0 = lane * 4u; k0 < g.K; k0 += 128u) {
                const bsg_v4f wv = *(bsg_gf4)(wrow + k0);
#pragma unroll
                for (uint32_t m = 0u; m < RM; ++m) {
                    const uint32_t rm = (RM <= 4u) ? m : (m < M ? m : (M - 1u));
                    const bsg_v2u av = *(bsg_gu2_32)(A + (size_t)rm * (size_t)g.K + (size_t)k0);
                    acc0[m] = fmaf(bf16w_lo(av[0]), wv[0], acc0[m]);
                    acc1[m] = fmaf(bf16w_hi(av[0]), wv[1], acc1[m]);
                    acc0[m] = fmaf(bf16w_lo(av[1]), wv[2], acc0[m]);
                    acc1[m] = fmaf(bf16w_hi(av[1]), wv[3], acc1[m]);
                }
            }
        } else {
            const uint16_t* const wrow = (const uint16_t*)W + (size_t)e * (size_t)g.K;
            uint32_t k0 = lane * 8u;
            if constexpr (RM <= 4u) {
                for (; k0 + 256u < g.K; k0 += 512u) {
                    const bsg_v4u wv0 = *(bsg_gu4)(wrow + k0);
                    const bsg_v4u wv1 = *(bsg_gu4)(wrow + k0 + 256u);
                    const uint16_t* arow = A + k0;
#pragma unroll
                    for (uint32_t m = 0u; m < RM; ++m) {
                        const bsg_v4u av0 = *(bsg_gu4)(arow);
                        const bsg_v4u av1 = *(bsg_gu4)(arow + 256u);
                        acc0[m] = bsg_bfdot2(av0[0], wv0[0], acc0[m]);
                        acc1[m] = bsg_bfdot2(av0[1], wv0[1], acc1[m]);
                        acc0[m] = bsg_bfdot2(av0[2], wv0[2], acc0[m]);
                        acc1[m] = bsg_bfdot2(av0[3], wv0[3], acc1[m]);
                        acc0[m] = bsg_bfdot2(av1[0], wv1[0], acc0[m]);
                        acc1[m] = bsg_bfdot2(av1[1], wv1[1], acc1[m]);
                        acc0[m] = bsg_bfdot2(av1[2], wv1[2], acc0[m]);
                        acc1[m] = bsg_bfdot2(av1[3], wv1[3], acc1[m]);
                        arow += g.K;
                    }
                }
            }
            for (; k0 < g.K; k0 += 256u) {
                const bsg_v4u wv0 = *(bsg_gu4)(wrow + k0);
                const uint16_t* arow = A + k0;
#pragma unroll
                for (uint32_t m = 0u; m < RM; ++m) {
                    const bsg_v4u av0 = *(bsg_gu4)(arow);
                    acc0[m] = bsg_bfdot2(av0[0], wv0[0], acc0[m]);
                    acc1[m] = bsg_bfdot2(av0[1], wv0[1], acc1[m]);
                    acc0[m] = bsg_bfdot2(av0[2], wv0[2], acc0[m]);
                    acc1[m] = bsg_bfdot2(av0[3], wv0[3], acc1[m]);
                    if ((m + 1u) < M) arow += g.K;
                }
            }
        }

#pragma unroll
        for (uint32_t m = 0u; m < RM; ++m) {
            if (RM <= 4u || m < M) {
                const float s = r4d_wave_sum(acc0[m] + acc1[m]);
                if (lane == 0u) lg[(size_t)m * (size_t)g.lg_ld + (size_t)e] = s;
            }
        }
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    lds_barrier();
    if (tid == 0u)
        s_arrived = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    lds_barrier();
    if (s_arrived + 1u == gridDim.x) {
        if (tid == 0u) __hip_atomic_store(ctr, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const uint32_t nl = bsg_nl(g);
        const uint32_t tk = bsg_k(g);
        const uint32_t bbf = bsg_bias_bf(g);
        for (uint32_t le = tid; le < nl; le += blockDim.x) sl.cnt[le] = 0;
        for (uint32_t e0 = tid; e0 < ne; e0 += blockDim.x) {
            sl.u.rg.bias[e0] = !bias ? 0.0f
                                     : bbf ? bf16_to_f32(((const uint16_t*)bias)[e0])
                                           : ((const float*)bias)[e0];
        }
        lds_barrier();
        for (uint32_t r = wave; r < M; r += 4u) {
            const uint32_t e = bsg_router_group_row(
                lg, sl.u.rg.bias, sl.u.rg.rank[wave], ids, ew, g.lg_ld, r, ne, tk, bsg_ng(g),
                bsg_kg(g), g.gs_rcp, bsg_norm(g), g.route_scale, lane);
            if (lane < tk) {
                const int32_t le = (int32_t)e - g.base;
                sl.e[r * tk + lane] =
                    (le >= 0 && le < (int32_t)nl)
                        ? bsg_sort_place(le, nl, prot)
                        : -1;
            }
            if (gate && lane == 0u) gate[(size_t)r * (size_t)g.gate_ld] = (uint16_t)0x3f80u;
        }
        lds_barrier();
        bsg_scatter_small_place<4u, kScatterCh>(sorted, off, cnt, M * tk, nl, sl, inv);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* ----------------------------------------------------------- Path 2: Split-K WMMA (M = 9..64) */

template <bool W_F32, class CH>
__global__ __launch_bounds__(8u * kWave)
void bailing_router_wmma_kernel(
    const uint16_t* __restrict__ A,
    const void*     __restrict__ W,
    const void*     __restrict__ bias,
    float*          __restrict__ lg,
    int32_t*        __restrict__ ids,
    float*          __restrict__ ew,
    int32_t*        __restrict__ sorted,
    int32_t*        __restrict__ off,
    int32_t*        __restrict__ cnt,
    uint16_t*       __restrict__ gate,
    int32_t*        __restrict__ inv,
    unsigned int*   __restrict__ ctr,
    BsgGeom g,
    BsgProtect prot,
    uint32_t nrb) {
    if constexpr (CH::on) r4d_chain_wait();

    constexpr uint32_t kNW = 8u;
    extern __shared__ __align__(16) unsigned char bsg_smem[];
    __shared__ unsigned int s_arrived;
    float* const red = reinterpret_cast<float*>(bsg_smem);

    const uint32_t tid      = threadIdx.x;
    const uint32_t wave     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t M        = bsg_M(g);
    const uint32_t ne       = bsg_ne(g);
    const uint32_t sk_shift = bsg_sk_shift(g);
    const uint32_t SK       = 1u << sk_shift;
    const uint32_t skm      = SK - 1u;
    const uint32_t nti      = bsg_tpb(g);
    const uint32_t ks       = g.K >> sk_shift;
    const uint32_t lin      = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const uint32_t nt0      = (lin % nrb) * nti;
    const uint32_t m0       = (lin / nrb) * 16u;
    const uint32_t items    = nti * SK;

    for (uint32_t it = wave; it < items; it += kNW) {
        const uint32_t j  = it >> sk_shift;
        const uint32_t ks_i = it & skm;
        const bsg_v8f acc = bsg_item<W_F32>(A, W, M, g.K, ne,
                                            (nt0 + j) * 16u, m0, ks_i, ks, lane);
        float* const slot = red + (size_t)it * 256u;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) slot[e * kWave + lane] = acc[e];
    }
    lds_barrier();

    for (uint32_t idx = tid; idx < nti * 256u; idx += kNW * kWave) {
        const uint32_t j = idx >> 8;
        const uint32_t o = idx & 255u;
        float v = 0.0f;
        for (uint32_t s = 0u; s < SK; ++s)
            v += red[((size_t)j * (size_t)SK + (size_t)s) * 256u + (size_t)o];
        const uint32_t l = o & 31u;
        const uint32_t n = (nt0 + j) * 16u + (l & 15u);
        const uint32_t m = m0 + 8u * (l >> 4) + (o >> 5);
        if (n < ne && m < M)
            lg[(size_t)m * (size_t)g.lg_ld + (size_t)n] = v;
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    lds_barrier();
    if (tid == 0u)
        s_arrived = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    lds_barrier();
    if (s_arrived + 1u == gridDim.x) {
        if (tid == 0u) __hip_atomic_store(ctr, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

        BsgScatterLds<kNW, kScatterSmall>& sl =
            *reinterpret_cast<BsgScatterLds<kNW, kScatterSmall>*>(bsg_smem);
        const uint32_t nl = bsg_nl(g);
        const uint32_t tk = bsg_k(g);
        const uint32_t bbf = bsg_bias_bf(g);
        for (uint32_t le = tid; le < nl; le += blockDim.x) sl.cnt[le] = 0;
        for (uint32_t e0 = tid; e0 < ne; e0 += blockDim.x) {
            sl.u.rg.bias[e0] = !bias ? 0.0f
                                     : bbf ? bf16_to_f32(((const uint16_t*)bias)[e0])
                                           : ((const float*)bias)[e0];
        }
        lds_barrier();
        for (uint32_t r = wave; r < M; r += kNW) {
            const uint32_t e = bsg_router_group_row(
                lg, sl.u.rg.bias, sl.u.rg.rank[wave], ids, ew, g.lg_ld, r, ne, tk, bsg_ng(g),
                bsg_kg(g), g.gs_rcp, bsg_norm(g), g.route_scale, lane);
            if (lane < tk) {
                const int32_t le = (int32_t)e - g.base;
                sl.e[r * tk + lane] =
                    (le >= 0 && le < (int32_t)nl)
                        ? bsg_sort_place(le, nl, prot)
                        : -1;
            }
            if (gate && lane == 0u) gate[(size_t)r * (size_t)g.gate_ld] = (uint16_t)0x3f80u;
        }
        lds_barrier();
        bsg_scatter_small_place<kNW, kScatterSmall>(sorted, off, cnt, M * tk, nl, sl, inv);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* ----------------------------------------------------------- Per-instance counter pool */

constexpr uint32_t kBsgCtrStride = 16u;
constexpr uint32_t kBsgCtrSlots  = 4096u;

struct BsgCtrBlock {
    unsigned int* base = nullptr;
    uint32_t next = 0u;
    uint32_t live = 0u;
    std::vector<uint32_t> free_slots;
};

struct BsgInst {
    int dev = 0;
    uint32_t slot = 0u;
    unsigned int* ctr = nullptr;
};

std::mutex g_bsg_mu;
std::map<int, BsgCtrBlock> g_bsg_blocks;

inline bool bsg_chain_unbounded() {
    const char* e = std::getenv("RADIANCE_CHAIN_UNBOUNDED");
    return !(e && e[0] == '0' && !e[1]);
}

}  /* namespace */

extern "C" int r4d_rad_bailing_router_sigmoid_gemm_group_topk_scatter_init(
    const RadParam*, int, int, int, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
    std::lock_guard<std::mutex> lk(g_bsg_mu);
    BsgCtrBlock& blk = g_bsg_blocks[dev];
    if (!blk.base) {
        const size_t bytes = (size_t)kBsgCtrSlots * (size_t)kBsgCtrStride * sizeof(unsigned int);
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) return RAD_E_NOMEM;
        if (hipMemset(p, 0, bytes) != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
            (void)hipFree(p);
            return RAD_E_DEVICE;
        }
        blk.base = static_cast<unsigned int*>(p);
        blk.next = 0u;
        blk.live = 0u;
        blk.free_slots.clear();
    }
    uint32_t slot = 0u;
    if (!blk.free_slots.empty()) {
        slot = blk.free_slots.back();
        blk.free_slots.pop_back();
    } else {
        if (blk.next >= kBsgCtrSlots) return RAD_E_FULL;
        slot = blk.next++;
    }
    BsgInst* in = new BsgInst;
    in->dev  = dev;
    in->slot = slot;
    in->ctr  = blk.base + (size_t)slot * (size_t)kBsgCtrStride;
    ++blk.live;
    *out = in;
    return RAD_OK;
}

extern "C" void r4d_rad_bailing_router_sigmoid_gemm_group_topk_scatter_fini(void* inst) {
    BsgInst* in = static_cast<BsgInst*>(inst);
    if (!in) return;
    std::lock_guard<std::mutex> lk(g_bsg_mu);
    auto it = g_bsg_blocks.find(in->dev);
    if (it != g_bsg_blocks.end() && it->second.live > 0u) {
        it->second.free_slots.push_back(in->slot);
        if (--it->second.live == 0u) {
            int prev = 0;
            const bool moved = hipGetDevice(&prev) == hipSuccess && prev != in->dev &&
                               hipSetDevice(in->dev) == hipSuccess;
            (void)hipFree(it->second.base);
            if (moved) (void)hipSetDevice(prev);
            g_bsg_blocks.erase(it);
        }
    }
    delete in;
}

extern "C" int r4d_rad_bailing_router_sigmoid_gemm_group_topk_scatter(const RadArgs* a,
                                                                      RadStream stream) {
    if (!a || a->n_t < 9) return R4D_NO(RAD_E_INVAL);
    const RadTensor* x      = r4d_opt(a, 0);
    const RadTensor* wr     = r4d_opt(a, 1);
    const RadTensor* bias   = r4d_opt(a, 2);
    const RadTensor* lg     = r4d_opt(a, 3);
    const RadTensor* ids    = r4d_opt(a, 4);
    const RadTensor* ew     = r4d_opt(a, 5);
    const RadTensor* sorted = r4d_opt(a, 6);
    const RadTensor* off    = r4d_opt(a, 7);
    const RadTensor* cnt    = r4d_opt(a, 8);
    const RadTensor* gate   = a->n_t > 9  ? r4d_opt(a, 9)  : nullptr;
    const RadTensor* inv    = a->n_t > 10 ? r4d_opt(a, 10) : nullptr;
    if (!x || !wr || !lg || !ids || !ew || !sorted || !off || !cnt)
        return R4D_NO(RAD_E_INVAL);

    const long long ne   = r4d_geti_or(a, "n_expert", 0);
    const long long nl   = r4d_geti_or(a, "n_local", ne);
    const long long k    = r4d_geti_or(a, "top_k", 0);
    const long long ng   = r4d_geti_or(a, "n_group", 0);
    const long long kg   = r4d_geti_or(a, "topk_group", 0);
    const long long base = r4d_geti_or(a, "expert_base", 0);
    const float factor   = (float)r4d_getf(a, "route_scale", 0.0);
    if (ne < 2 || ne > (long long)kMaxExpert || nl < 1 || nl > ne ||
        base < 0 || base + nl > ne || k < 1 || k > (long long)kWave ||
        ng < 1 || ng > (long long)kWave || (ne % ng) != 0 || (ne / ng) < 2 ||
        kg < 1 || kg > ng || k > kg * (ne / ng) ||
        !std::isfinite(factor) || factor <= 0.0f) {
        return R4D_NO(RAD_E_SHAPE);
    }

    const bool w_f32    = (wr->dtype == RAD_F32);
    const bool bias_f32 = bias && (bias->dtype == RAD_F32);
    const bool bias_bf  = bias && (bias->dtype == RAD_BF16);
    if (x->dtype != RAD_BF16 || (!w_f32 && wr->dtype != RAD_BF16) ||
        (bias && !bias_f32 && !bias_bf) || lg->dtype != RAD_F32 ||
        ids->dtype != RAD_I32 || ew->dtype != RAD_F32 ||
        sorted->dtype != RAD_I32 || off->dtype != RAD_I32 || cnt->dtype != RAD_I32 ||
        (gate && gate->dtype != RAD_BF16) || (inv && inv->dtype != RAD_I32)) {
        return R4D_NO(RAD_E_DTYPE);
    }

    long long M = 0, K = 0;
    if (r4d_rows_of(x, &M, &K) != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(x) || !r4d_contig(wr)) return R4D_NO(RAD_E_STRIDE);
    if (r4d_geti_or(a, "K", K) != K) return R4D_NO(RAD_E_SHAPE);
    if (M < 1 || M > kMaxM || K < 16 || (K % 16) != 0) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(x->data, 16u) || !r4d_aligned(wr->data, 16u)) return R4D_NO(RAD_E_ALIGN);
    if (r4d_numel(wr) < ne * K) return R4D_NO(RAD_E_SHAPE);
    if (bias && (!r4d_contig(bias) || r4d_numel(bias) < ne)) return R4D_NO(RAD_E_SHAPE);
    if (lg->rank != 2 || lg->shape[0] < M || lg->shape[1] != ne ||
        lg->stride[1] != 1 || lg->stride[0] < ne) {
        return R4D_NO(RAD_E_SHAPE);
    }

    const long long T = M * k;
    if (T > (long long)kScatterSmall) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(ids) || !r4d_contig(ew) || !r4d_contig(sorted) ||
        !r4d_contig(off) || !r4d_contig(cnt)) {
        return R4D_NO(RAD_E_STRIDE);
    }
    if (r4d_numel(ids) < T || r4d_numel(ew) < T || r4d_numel(sorted) < T ||
        r4d_numel(off) < nl + 1 || r4d_numel(cnt) < nl ||
        (inv && (!r4d_contig(inv) || r4d_numel(inv) < T))) {
        return R4D_NO(RAD_E_SHAPE);
    }

    long long grows = 0;
    const long long gp = gate ? r4d_rows_pitch(gate, 1, &grows) : 0;
    if (gate && (gp < 1 || grows < M)) return R4D_NO(RAD_E_SHAPE);

    BsgProtect prot{};
    const int prc = bsg_protect_of(a, nl, &prot);
    if (prc != RAD_OK) return prc;

    const BsgInst* const inst = static_cast<const BsgInst*>(a->instance);
    if (!inst || !inst->ctr) return R4D_NO(RAD_E_STATE);
    unsigned int* const ctr = inst->ctr;

    const uint32_t gs     = (uint32_t)(ne / ng);
    const uint32_t gs_rcp = ((1u << 22) + gs - 1u) / gs;
    const uint32_t norm   = (r4d_geti_or(a, "norm", 1) != 0) ? 1u : 0u;
    const bool chain      = r4d_geti_or(a, "chain", 0) != 0;
    const bool unbounded  = bsg_chain_unbounded();

    BsgGeom g{};
    g.p0          = ((uint32_t)M & 0xffu)
                  | (((uint32_t)ne & 0x3ffu) << 8)
                  | (((uint32_t)nl & 0x3ffu) << 18)
                  | ((norm & 1u) << 28)
                  | ((bias_bf ? 1u : 0u) << 29);
    g.p1          = ((uint32_t)k & 0x3fu)
                  | (((uint32_t)ng & 0x3fu) << 6)
                  | (((uint32_t)kg & 0x3fu) << 12);
    g.K           = (uint32_t)K;
    g.lg_ld       = (uint32_t)lg->stride[0];
    g.gate_ld     = gate ? (uint32_t)gp : 1u;
    g.gs_rcp      = gs_rcp;
    g.base        = (int32_t)base;
    g.route_scale = factor;

    const void*     const bias_ptr = bias ? bias->data : nullptr;
    uint16_t*       const gate_ptr = gate ? static_cast<uint16_t*>(gate->data) : nullptr;
    int32_t*        const inv_ptr  = inv  ? static_cast<int32_t*>(inv->data) : nullptr;

    /* Path 1: M <= 8 persistent direct GEMV (<= 64 WGs = 256 waves when chained by default;
     * <= 128 WGs when unchained or RADIANCE_CHAIN_UNBOUNDED=1). */
    if (M <= 8) {
        const uint32_t max_wgs = (chain && !unbounded) ? 64u : 128u;
        const uint32_t wgs     = std::min<uint32_t>(max_wgs, (uint32_t)((ne + 3) / 4));
        const dim3 ggrid(wgs, 1u, 1u);
#define BSG_DEC_E(RM_, WF_, CH_)                                                                \
    return R4D_EMIT(stream, (bailing_router_decode_kernel<RM_, WF_, CH_>),                      \
                    ggrid, dim3(4u * kWave), 0u,                                                \
                    static_cast<const uint16_t*>(x->data), wr->data, bias_ptr,                  \
                    static_cast<float*>(lg->data), static_cast<int32_t*>(ids->data),            \
                    static_cast<float*>(ew->data), static_cast<int32_t*>(sorted->data),         \
                    static_cast<int32_t*>(off->data), static_cast<int32_t*>(cnt->data),         \
                    gate_ptr, inv_ptr, ctr, g, prot)
#define BSG_DEC_M(RM_)                                       \
    do {                                                     \
        if (w_f32) {                                         \
            if (chain) BSG_DEC_E(RM_, true,  r4dchain);      \
            BSG_DEC_E(RM_, true,  R4dUnchained);             \
        }                                                    \
        if (chain) BSG_DEC_E(RM_, false, r4dchain);          \
        BSG_DEC_E(RM_, false, R4dUnchained);                 \
    } while (0)
        if      (M == 1) BSG_DEC_M(1u);
        else if (M == 2) BSG_DEC_M(2u);
        else if (M == 3) BSG_DEC_M(3u);
        else if (M == 4) BSG_DEC_M(4u);
        else             BSG_DEC_M(8u);
#undef BSG_DEC_M
#undef BSG_DEC_E
    }

    /* Path 2: M = 9..64 split-K WMMA (8 waves/WG, <= 48 WGs = 384 waves when chained by default;
     * <= 128 WGs when unchained or RADIANCE_CHAIN_UNBOUNDED=1). */
    const uint32_t ntiles  = (uint32_t)((ne + 15) / 16);
    const uint32_t mtiles  = (uint32_t)((M + 15) / 16);
    const uint32_t max_blk = (chain && !unbounded) ? 48u : 128u;
    const uint32_t max_nrb = std::max<uint32_t>(1u, max_blk / mtiles);
    const uint32_t tpb     = (ntiles + max_nrb - 1u) / max_nrb;
    const uint32_t nrb     = (ntiles + tpb - 1u) / tpb;

    uint32_t sk = 1u, sk_shift = 0u;
    const uint32_t sk_cands[4]   = { 8u, 4u, 2u, 1u };
    const uint32_t sk_shifts[4]  = { 3u, 2u, 1u, 0u };
    for (int i = 0; i < 4; ++i) {
        const uint32_t c = sk_cands[i];
        if (tpb * c <= 32u && (K % ((long long)c * 16LL)) == 0) {
            sk       = c;
            sk_shift = sk_shifts[i];
            break;
        }
    }
    g.p1 |= ((sk_shift & 0x7u) << 18) | ((tpb & 0x7fu) << 21);

    const size_t red_lds  = (size_t)tpb * (size_t)sk * 256u * sizeof(float);
    const size_t sort_lds = sizeof(BsgScatterLds<8u, kScatterSmall>);
    const uint32_t lds    = (uint32_t)std::max(red_lds, sort_lds);
    if ((uint64_t)nrb * (uint64_t)mtiles > 0x7FFFFFFFULL) return R4D_NO(RAD_E_SHAPE);
    const dim3 wgrid(nrb * mtiles);

#define BSG_WMMA_E(WF_, CH_)                                                                    \
    return R4D_EMIT(stream, (bailing_router_wmma_kernel<WF_, CH_>),                             \
                    wgrid, dim3(8u * kWave), lds,                                               \
                    static_cast<const uint16_t*>(x->data), wr->data, bias_ptr,                  \
                    static_cast<float*>(lg->data), static_cast<int32_t*>(ids->data),            \
                    static_cast<float*>(ew->data), static_cast<int32_t*>(sorted->data),         \
                    static_cast<int32_t*>(off->data), static_cast<int32_t*>(cnt->data),         \
                    gate_ptr, inv_ptr, ctr, g, prot, nrb)
    if (w_f32) {
        if (chain) BSG_WMMA_E(true,  r4dchain);
        BSG_WMMA_E(true,  R4dUnchained);
    }
    if (chain) BSG_WMMA_E(false, r4dchain);
    BSG_WMMA_E(false, R4dUnchained);
#undef BSG_WMMA_E
}
