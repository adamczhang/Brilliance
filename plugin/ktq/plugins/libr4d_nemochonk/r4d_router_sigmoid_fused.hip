// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (64-bit row offsets, RAD_E_DEVICE, bounds checks).
// Derived from StillDeadcode/radiance kernels/libr4d/r4d_moe.hip, r4d_moe_sort.h, and r4d_ds41_elem.hip.
// r4d_router_sigmoid_fused.hip: Level-2 chained fused sigmoid router for NemoChonk (gfx12xx).
// Computes BF16/F32 router GEMM, sigmoid scores, bias-assisted top-k selection, renormalized
// unbiased F32 weights scaled by route_scale, and stable counting scatter in one launch (M <= 64).

#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_flash_compute_decl.h"
#include "r4d_plugin.h"

namespace {

constexpr uint32_t  kWave         = 32;
constexpr uint32_t  kMaxExpert    = 512;
constexpr uint32_t  kScatterSmall = 1024;
constexpr uint32_t  kScatterCh    = 256;   /* M <= 8, top_k <= 32 -> 7.1 KiB LDS */
constexpr uint32_t  kScatterTiny  = 160;   /* M <= 5, top_k <= 32 -> 2.6 KiB LDS */
constexpr long long kRgMaxM       = 64;
constexpr int       kRgKU         = 8;
constexpr int       kFlatTileTarget = 128;

#define NEMO_ROUTER_CHK() do {                                                      \
    hipError_t e_ = hipGetLastError();                                              \
    if (e_ != hipSuccess) return RAD_E_DEVICE;                                        \
} while (0)

template <uint32_t NW, uint32_t CAP = kScatterSmall>
struct SigmScatterLds {
    static constexpr uint32_t kTiles = (kMaxExpert + NW * kWave - 1) / (NW * kWave);
    int32_t e[CAP];
    int32_t tk[CAP];
    int32_t run[CAP];
    int32_t cnt[kMaxExpert + 1];
    int32_t off[kMaxExpert + 1];
    int32_t wt[kTiles][NW];
};

__device__ __forceinline__ int32_t wave_incl_scan_i32(int32_t x, uint32_t lane) {
    x += __builtin_amdgcn_update_dpp(0, x, 0x111, 0xF, 0xF, true);
    x += __builtin_amdgcn_update_dpp(0, x, 0x112, 0xF, 0xF, true);
    x += __builtin_amdgcn_update_dpp(0, x, 0x114, 0xF, 0xF, true);
    x += __builtin_amdgcn_update_dpp(0, x, 0x118, 0xF, 0xF, true);
    const int32_t lo = __builtin_amdgcn_readlane(x, 15);
    return lane >= 16u ? x + lo : x;
}

template <uint32_t NW, uint32_t CAP>
__device__ __forceinline__ void sigm_scatter_small_place(
    int32_t* __restrict__ sorted, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint32_t T, uint32_t n_local, SigmScatterLds<NW, CAP>& sl,
    int32_t* __restrict__ inv = nullptr)
{
    const uint32_t tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;

    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e >= 0) sl.tk[i] = atomicAdd(&sl.cnt[e], 1);
        else if (inv) inv[i] = -1;
    }
    lds_barrier();

    int32_t carry = 0;
    for (uint32_t b = 0, t = 0; b < n_local; b += NW * kWave, ++t) {
        const uint32_t e = b + tid;
        const int32_t  v = (e < n_local) ? sl.cnt[e] : 0;
        const int32_t  x = wave_incl_scan_i32(v, lane);
        if (lane == kWave - 1) sl.wt[t][wave] = x;
        lds_barrier();
        int32_t below = 0, tot = 0;
#pragma unroll
        for (uint32_t k = 0; k < NW; ++k) {
            const int32_t c = sl.wt[t][k];
            below += (k < wave) ? c : 0;
            tot   += c;
        }
        if (e < n_local) {
            const int32_t o = carry + below + x - v;
            sl.off[e] = o;
            off[e]    = o;
            cnt[e]    = v;
        }
        carry += tot;
    }
    if (tid == 0) off[n_local] = carry;
    lds_barrier();

    for (uint32_t i = (uint32_t)carry + tid; i < T; i += blockDim.x) sorted[i] = -1;
    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e >= 0) sl.run[sl.off[e] + sl.tk[i]] = (int32_t)i;
    }
    lds_barrier();
    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e < 0) continue;
        const int32_t o = sl.off[e], n = sl.cnt[e];
        int32_t rank = 0;
        for (int32_t k = 0; k < n; ++k) rank += sl.run[o + k] < (int32_t)i;
        sorted[o + rank] = (int32_t)i;
        if (inv) inv[i] = o + rank;
    }
}

/* Exact order-preserving key matching r4d_ds41_elem.hip / libref:
 * top 32 bits = monotone IEEE-754 f32 order map, low 32 bits = ~expert so ties go to lower id. */
__device__ __forceinline__ unsigned long long sigm_rank_key(float rank, int e) {
    uint32_t u = __float_as_uint(rank);
    if (u == 0x80000000u) u = 0;
    const uint32_t k = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return rank > -INFINITY ? (((unsigned long long)k << 32) | (uint32_t)~e) : 0ull;
}

__device__ __forceinline__ unsigned long long sigm_wave_max_u64(unsigned long long b) {
    unsigned long long o;
    o = r4d_xor_lane_u64<16>(b); b = b > o ? b : o;
    o = r4d_xor_lane_u64<8>(b);  b = b > o ? b : o;
    o = r4d_xor_lane_u64<4>(b);  b = b > o ? b : o;
    o = r4d_xor_lane_u64<2>(b);  b = b > o ? b : o;
    o = r4d_xor_lane_u64<1>(b);  b = b > o ? b : o;
    return b;
}

template <int OWN>
__device__ __forceinline__ void router_sigmoid_topk_row(
    const float* __restrict__ lg, const float* __restrict__ bias,
    int32_t* __restrict__ ids, float* __restrict__ ew, int32_t* __restrict__ sl_e,
    uint32_t m, uint32_t n_expert, uint32_t n_local, uint32_t top_k, uint32_t lg_ld,
    int32_t norm, int32_t base, float route_scale, int32_t bias_logit, uint32_t lane)
{
    const float* row = lg + (size_t)m * lg_ld;
    float p[OWN];
    unsigned long long key[OWN];
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const uint32_t e  = lane + 32u * (uint32_t)i;
        const uint32_t ec = e < n_expert ? e : 0u;
        const float x  = __hip_atomic_load(&row[ec], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const float bv = bias[ec];
        const float pv = e < n_expert ? (1.0f / (1.0f + __expf(-x))) : 0.0f;
        p[i]   = pv;
        key[i] = e < n_expert ? sigm_rank_key((bias_logit ? x : pv) + bv, (int)e) : 0ull;
    }

    unsigned long long below = ~0ull, mine = 0ull;
    for (uint32_t j = 0; j < top_k; ++j) {
        unsigned long long best = 0ull;
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const unsigned long long c = key[i] < below ? key[i] : 0ull;
            best = c > best ? c : best;
        }
        best = sigm_wave_max_u64(best);
        if (lane == j) mine = best;
        below = best;
    }

    const int e = mine ? (int)~(uint32_t)mine : 0;
    float chosen = 0.0f;
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const float v = __shfl(p[i], e & 31, 32);
        if ((e >> 5) == i) chosen = v;
    }
    float total = 0.0f;
    for (uint32_t j = 0; j < top_k; ++j)
        total += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(chosen), (int)j));
    const float mult = norm ? (route_scale / (total + 1e-20f)) : route_scale;

    if (lane < top_k) {
        const size_t slot = (size_t)m * top_k + lane;
        ids[slot] = e;
        ew[slot]  = chosen * mult;
        if (sl_e) {
            const int32_t le = e - base;
            sl_e[slot] = (mine != 0ull && le >= 0 && le < (int32_t)n_local) ? le : -1;
        }
    }
}

/* ------------------------------------------------------------------ WMMA BF16 -> F32 GEMM */

typedef __bf16 srg_v2bf __attribute__((ext_vector_type(2)));
typedef __bf16 srg_v8bf __attribute__((ext_vector_type(8)));
typedef float  srg_v8f  __attribute__((ext_vector_type(8)));
typedef __attribute__((address_space(1))) const unsigned long long* srg_gu2;

__device__ __forceinline__ float srg_bfdot2(uint32_t a, uint32_t b, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(srg_v2bf, a),
                                           __builtin_bit_cast(srg_v2bf, b), acc, false);
}

__device__ __forceinline__ srg_v8f srg_mma(srg_v8bf a, srg_v8bf b, srg_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ srg_v8bf srg_fragU(srg_gu2 p, int u) {
    union { unsigned long long w[2]; srg_v8bf f; } x;
    x.w[0] = p[4 * u];
    x.w[1] = p[4 * u + 2];
    return x.f;
}

__device__ __forceinline__ size_t srg_rowGo(size_t rowstride, int row0, int lim, int lane) {
    int r = row0 + (lane & 15);
    r = r < lim ? r : lim;
    return (unsigned)r * rowstride + 4u * (unsigned)(lane >> 4);
}

__device__ __forceinline__ uint16_t srg_rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}

__device__ __forceinline__ void srg_frag_f32_2bf(
    const float* p, srg_v8bf* hi_out, srg_v8bf* lo_out)
{
    const float4 a = *(const float4*)(p + 0);
    const float4 b = *(const float4*)(p + 8);
    const float v[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    uint32_t hw[4], lw[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float f0 = v[2 * q + 0], f1 = v[2 * q + 1];
        const uint16_t h0 = srg_rne_bf16(f0), h1 = srg_rne_bf16(f1);
        const uint16_t l0 = srg_rne_bf16(f0 - bf16_to_f32(h0));
        const uint16_t l1 = srg_rne_bf16(f1 - bf16_to_f32(h1));
        hw[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
        lw[q] = (uint32_t)l0 | ((uint32_t)l1 << 16);
    }
    union { uint32_t w[4]; srg_v8bf f; } uh, ul;
    uh.w[0] = hw[0]; uh.w[1] = hw[1]; uh.w[2] = hw[2]; uh.w[3] = hw[3];
    ul.w[0] = lw[0]; ul.w[1] = lw[1]; ul.w[2] = lw[2]; ul.w[3] = lw[3];
    *hi_out = uh.f;
    *lo_out = ul.f;
}

template <bool W_F32>
__device__ __forceinline__ srg_v8f srg_item(const uint16_t* __restrict__ A,
                                            const void* __restrict__ W, int M, int K, int N,
                                            int n0, int m0, int ks, int SK, int lane) {
    const int Ks = K / SK, ksteps = Ks / 16, kbase = ks * Ks;
    srg_v8f acc = (srg_v8f)(0.f);
    const size_t woff = srg_rowGo((unsigned)K, n0, N - 1, lane) + (unsigned)kbase;
    const size_t aoff = srg_rowGo((unsigned)K, m0, M - 1, lane) + (unsigned)kbase;
    if (n0 < N) {
        srg_gu2 pa = (srg_gu2)(const unsigned long long*)(A + aoff);
        if constexpr (W_F32) {
            const float* pw = (const float*)W + woff;
            for (int s = 0; s < ksteps; ++s) {
                const srg_v8bf af = srg_fragU(pa, 0);
                srg_v8bf bh, bl;
                srg_frag_f32_2bf(pw, &bh, &bl);
                acc = srg_mma(af, bh, acc);
                acc = srg_mma(af, bl, acc);
                pw += 16;
                pa += 4;
            }
        } else {
            srg_gu2 pw = (srg_gu2)(const unsigned long long*)((const uint16_t*)W + woff);
            int s = 0;
            for (; s + kRgKU <= ksteps; s += kRgKU) {
#pragma unroll
                for (int u = 0; u < kRgKU; u++) {
                    const srg_v8bf b = srg_fragU(pw, u);
                    acc = srg_mma(srg_fragU(pa, u), b, acc);
                }
                pw += kRgKU * 4;
                pa += kRgKU * 4;
            }
            for (; s < ksteps; s++) {
                const srg_v8bf b = srg_fragU(pw, 0);
                pw += 4;
                acc = srg_mma(srg_fragU(pa, 0), b, acc);
                pa += 4;
            }
        }
    }
    return acc;
}

struct SrgGeom {
    uint32_t M, K, n_expert, n_local, top_k, lg_ld;
    int32_t  norm, base, bias_logit;
    float    route_scale;
    uint32_t sk, tpb, nrb;
};

template <int OWN, uint32_t NW, bool W_F32, class CH>
__global__ __launch_bounds__(NW * kWave)
void router_sigmoid_gemm_topk_scatter_kernel(
    const uint16_t* __restrict__ A,
    const void*     __restrict__ W,
    const float*    __restrict__ bias,
    float*          __restrict__ lg,
    int32_t*        __restrict__ ids,
    float*          __restrict__ ew,
    int32_t*        __restrict__ sorted,
    int32_t*        __restrict__ off,
    int32_t*        __restrict__ cnt,
    unsigned int*   __restrict__ ctr,
    SrgGeom g)
{
    if constexpr (CH::on) r4d_chain_wait();

    extern __shared__ __align__(16) unsigned char srg_smem[];
    float* const red = (float*)srg_smem;
    const uint32_t tid = threadIdx.x, wave = tid / kWave, lane = tid % kWave;

    const int      SK  = (int)g.sk;
    const uint32_t nti = g.tpb;
    const uint32_t nt0 = blockIdx.x * g.tpb;
    const int      m0  = (int)(blockIdx.y * 16u);

    const uint32_t items = nti * (uint32_t)SK;
    for (uint32_t it = wave; it < items; it += NW) {
        const uint32_t j = it / (uint32_t)SK, ks = it % (uint32_t)SK;
        const srg_v8f acc = srg_item<W_F32>(A, W, (int)g.M, (int)g.K, (int)g.n_expert,
                                            (int)((nt0 + j) * 16u), m0, (int)ks, SK, (int)lane);
        float* const slot = red + (size_t)it * 256;
#pragma unroll
        for (int e = 0; e < 8; e++) slot[e * (int)kWave + (int)lane] = acc[e];
    }
    lds_barrier();

    for (uint32_t idx = tid; idx < nti * 256u; idx += NW * kWave) {
        const uint32_t j = idx >> 8, o = idx & 255u;
        float v = 0.f;
        for (int s = 0; s < SK; s++) v += red[((size_t)j * (size_t)SK + (size_t)s) * 256 + o];
        const uint32_t l = o & 31u;
        const int n = (int)((nt0 + j) * 16u + (l & 15u));
        const int m = m0 + (int)(8u * (l >> 4) + (o >> 5));
        if (n < (int)g.n_expert && m < (int)g.M)
            lg[(size_t)m * g.lg_ld + (size_t)n] = v;
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    lds_barrier();
    __shared__ unsigned int s_arrived;
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    lds_barrier();
    if (s_arrived + 1u == gridDim.x * gridDim.y) {
        if (tid == 0) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

        SigmScatterLds<NW>& sl = *reinterpret_cast<SigmScatterLds<NW>*>(srg_smem);
        for (uint32_t e = tid; e < g.n_local; e += blockDim.x) sl.cnt[e] = 0;
        for (uint32_t m = wave; m < g.M; m += NW) {
            router_sigmoid_topk_row<OWN>(lg, bias, ids, ew, sl.e, m, g.n_expert, g.n_local,
                                         g.top_k, g.lg_ld, g.norm, g.base, g.route_scale,
                                         g.bias_logit, lane);
        }
        lds_barrier();
        sigm_scatter_small_place(sorted, off, cnt, g.M * g.top_k, g.n_local, sl);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* Chained 64-WG x 4-wave (256 <= 384 chain_room) persistent decode/verify router for M = 1..8
 * and n_expert <= 512 (BF16 v_dot2_f32_bf16 or F32 float4). One WG per CU across all 64 CUs,
 * striding across experts (2 experts/wave at E=512) with zero LDS K-reduction, one agent-scope
 * arrival counter, and last-WG sigmoid top-k + counting scatter. */
template <int RM, bool W_F32, class CH>
__global__ __launch_bounds__(4 * kWave, 4)
void router_sigmoid_chained_decode_kernel(
    const uint16_t* __restrict__ A,
    const void*     __restrict__ W,
    const float*    __restrict__ bias,
    float*          __restrict__ lg,
    int32_t*        __restrict__ ids,
    float*          __restrict__ ew,
    int32_t*        __restrict__ sorted,
    int32_t*        __restrict__ off,
    int32_t*        __restrict__ cnt,
    unsigned int*   __restrict__ ctr,
    SrgGeom g)
{
    if constexpr (CH::on) r4d_chain_wait();

    __shared__ SigmScatterLds<4, kScatterCh> sl;
    __shared__ unsigned int s_arrived;

    using srg_v4u = uint32_t __attribute__((ext_vector_type(4)));
    using srg_v2u = uint32_t __attribute__((ext_vector_type(2)));
    using srg_v4f = float __attribute__((ext_vector_type(4)));
    using srg_gu4 = const __attribute__((address_space(1))) srg_v4u*;
    using srg_gu2_32 = const __attribute__((address_space(1))) srg_v2u*;
    using srg_gf4 = const __attribute__((address_space(1))) srg_v4f*;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t e_step = gridDim.x * 4u;

    for (uint32_t e = blockIdx.x * 4u + wave; e < g.n_expert; e += e_step) {
        float acc0[RM], acc1[RM];
#pragma unroll
        for (int m = 0; m < RM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

        if constexpr (W_F32) {
            const float* const wrow = (const float*)W + (size_t)e * (size_t)g.K;
            for (uint32_t k0 = lane * 4u; k0 < g.K; k0 += 128u) {
                const srg_v4f wv = *(srg_gf4)(wrow + k0);
#pragma unroll
                for (int m = 0; m < RM; ++m) {
                    const uint32_t rm = (RM <= 4) ? (uint32_t)m : min((uint32_t)m, g.M - 1u);
                    const srg_v2u av = *(srg_gu2_32)(A + (size_t)rm * (size_t)g.K + k0);
                    acc0[m] = fmaf(bf16_to_f32((uint16_t)(av[0] & 0xffffu)), wv[0], acc0[m]);
                    acc1[m] = fmaf(bf16_to_f32((uint16_t)(av[0] >> 16)),     wv[1], acc1[m]);
                    acc0[m] = fmaf(bf16_to_f32((uint16_t)(av[1] & 0xffffu)), wv[2], acc0[m]);
                    acc1[m] = fmaf(bf16_to_f32((uint16_t)(av[1] >> 16)),     wv[3], acc1[m]);
                }
            }
        } else {
            const uint16_t* const wrow = (const uint16_t*)W + (size_t)e * (size_t)g.K;
            uint32_t k0 = lane * 8u;
            if constexpr (RM <= 4) {
                for (; k0 + 256u < g.K; k0 += 512u) {
                    const srg_v4u wv0 = *(srg_gu4)(wrow + k0);
                    const srg_v4u wv1 = *(srg_gu4)(wrow + k0 + 256u);
                    const uint16_t* arow = A + k0;
#pragma unroll
                    for (int m = 0; m < RM; ++m) {
                        const srg_v4u av0 = *(srg_gu4)(arow);
                        const srg_v4u av1 = *(srg_gu4)(arow + 256u);
                        acc0[m] = srg_bfdot2(av0[0], wv0[0], acc0[m]);
                        acc1[m] = srg_bfdot2(av0[1], wv0[1], acc1[m]);
                        acc0[m] = srg_bfdot2(av0[2], wv0[2], acc0[m]);
                        acc1[m] = srg_bfdot2(av0[3], wv0[3], acc1[m]);
                        acc0[m] = srg_bfdot2(av1[0], wv1[0], acc0[m]);
                        acc1[m] = srg_bfdot2(av1[1], wv1[1], acc1[m]);
                        acc0[m] = srg_bfdot2(av1[2], wv1[2], acc0[m]);
                        acc1[m] = srg_bfdot2(av1[3], wv1[3], acc1[m]);
                        arow += g.K;
                    }
                }
            }
            for (; k0 < g.K; k0 += 256u) {
                const srg_v4u wv0 = *(srg_gu4)(wrow + k0);
                const uint16_t* arow = A + k0;
#pragma unroll
                for (int m = 0; m < RM; ++m) {
                    const srg_v4u av0 = *(srg_gu4)(arow);
                    acc0[m] = srg_bfdot2(av0[0], wv0[0], acc0[m]);
                    acc1[m] = srg_bfdot2(av0[1], wv0[1], acc1[m]);
                    acc0[m] = srg_bfdot2(av0[2], wv0[2], acc0[m]);
                    acc1[m] = srg_bfdot2(av0[3], wv0[3], acc1[m]);
                    if ((uint32_t)(m + 1) < g.M) arow += g.K;
                }
            }
        }

#pragma unroll
        for (int m = 0; m < RM; ++m) {
            if (RM <= 4 || (uint32_t)m < g.M) {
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
        if (tid == 0u) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        for (uint32_t le = tid; le < g.n_local; le += blockDim.x) sl.cnt[le] = 0;
        for (uint32_t m = wave; m < g.M; m += 4u) {
            router_sigmoid_topk_row<16>(lg, bias, ids, ew, sl.e, m, g.n_expert, g.n_local,
                                        g.top_k, g.lg_ld, g.norm, g.base, g.route_scale,
                                        g.bias_logit, lane);
        }
        lds_barrier();
        sigm_scatter_small_place(sorted, off, cnt, g.M * g.top_k, g.n_local, sl);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* 100%-occupancy 128/256-WG direct v_dot2_f32_bf16 GEMV + sigmoid bias top-k + scatter for BF16
 * router weights at decode/verify heights (M = 1..5, K % 512 == 0). Each WG owns EPWG experts
 * with 2-way K-split and 2x K-unroll so 32-48 16B HBM weight loads stay in flight per CU. */
template <int RM, uint32_t EPWG, class CH>
__global__ __launch_bounds__((2u * EPWG) * kWave, EPWG == 2u ? 4 : 2)
void router_sigmoid_bf16_dot2_kernel(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W,
    const float*    __restrict__ bias,
    float*          __restrict__ lg,
    int32_t*        __restrict__ ids,
    float*          __restrict__ ew,
    int32_t*        __restrict__ sorted,
    int32_t*        __restrict__ off,
    int32_t*        __restrict__ cnt,
    unsigned int*   __restrict__ ctr,
    SrgGeom g)
{
    if constexpr (CH::on) r4d_chain_wait();

    constexpr uint32_t kNW = 2u * EPWG;
    __shared__ SigmScatterLds<kNW, kScatterTiny> sl;
    __shared__ float s_kred[EPWG][RM];
    __shared__ unsigned int s_arrived;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t el   = wave >> 1;
    const uint32_t kh   = wave & 1u;
    const uint32_t e    = blockIdx.x * EPWG + el;

    float acc0[RM], acc1[RM];
#pragma unroll
    for (int m = 0; m < RM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    if (e < g.n_expert) {
        const uint32_t half_k = g.K >> 1;
        const uint32_t k_beg  = kh * half_k + lane * 8u;
        const uint32_t k_end  = (kh + 1u) * half_k;
        const uint16_t* const wrow = W + (size_t)e * (size_t)g.K;
        uint32_t k0 = k_beg;
        for (; k0 + 256u < k_end; k0 += 512u) {
            const uint4 wv0 = *(const uint4*)(wrow + k0);
            const uint4 wv1 = *(const uint4*)(wrow + k0 + 256u);
#pragma unroll
            for (int m = 0; m < RM; ++m) {
                const uint16_t* const arow = A + (size_t)m * (size_t)g.K;
                const uint4 av0 = *(const uint4*)(arow + k0);
                const uint4 av1 = *(const uint4*)(arow + k0 + 256u);
                acc0[m] = srg_bfdot2(av0.x, wv0.x, acc0[m]);
                acc1[m] = srg_bfdot2(av0.y, wv0.y, acc1[m]);
                acc0[m] = srg_bfdot2(av0.z, wv0.z, acc0[m]);
                acc1[m] = srg_bfdot2(av0.w, wv0.w, acc1[m]);
                acc0[m] = srg_bfdot2(av1.x, wv1.x, acc0[m]);
                acc1[m] = srg_bfdot2(av1.y, wv1.y, acc1[m]);
                acc0[m] = srg_bfdot2(av1.z, wv1.z, acc0[m]);
                acc1[m] = srg_bfdot2(av1.w, wv1.w, acc1[m]);
            }
        }
        for (; k0 < k_end; k0 += 256u) {
            const uint4 wv0 = *(const uint4*)(wrow + k0);
#pragma unroll
            for (int m = 0; m < RM; ++m) {
                const uint4 av0 = *(const uint4*)(A + (size_t)m * (size_t)g.K + k0);
                acc0[m] = srg_bfdot2(av0.x, wv0.x, acc0[m]);
                acc1[m] = srg_bfdot2(av0.y, wv0.y, acc1[m]);
                acc0[m] = srg_bfdot2(av0.z, wv0.z, acc0[m]);
                acc1[m] = srg_bfdot2(av0.w, wv0.w, acc1[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < RM; ++m) {
            const float s = r4d_wave_sum(acc0[m] + acc1[m]);
            acc0[m] = s;
            if (kh == 1u && lane == 0u) s_kred[el][m] = s;
        }
    }
    lds_barrier();
    if (e < g.n_expert && kh == 0u && lane == 0u) {
#pragma unroll
        for (int m = 0; m < RM; ++m)
            lg[(size_t)m * (size_t)g.lg_ld + (size_t)e] = acc0[m] + s_kred[el][m];
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    lds_barrier();
    if (tid == 0u)
        s_arrived = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    lds_barrier();
    if (s_arrived + 1u == gridDim.x) {
        if (tid == 0u) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        for (uint32_t le = tid; le < g.n_local; le += blockDim.x) sl.cnt[le] = 0;
        for (uint32_t m = wave; m < g.M; m += kNW) {
            router_sigmoid_topk_row<16>(lg, bias, ids, ew, sl.e, m, g.n_expert, g.n_local,
                                        g.top_k, g.lg_ld, g.norm, g.base, g.route_scale,
                                        g.bias_logit, lane);
        }
        lds_barrier();
        sigm_scatter_small_place(sorted, off, cnt, g.M * g.top_k, g.n_local, sl);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* Fast direct float4/uint4-FMA GEMV + sigmoid bias top-k + scatter for F32 or BF16 router weights
 * at decode heights (M = 1..5). Uses 8 waves/WG (64 WGs at E=512 -> 1-pass 256-thread scatter and
 * half the L2 atomic contention), tiny 2.6 KiB LDS, dual-issue accumulators, and single agent
 * release fence before ctr atomicAdd. */
template <int RM, bool W_F32, class CH>
__global__ __launch_bounds__(8 * kWave, 2)
void router_sigmoid_gemv_topk_scatter_kernel(
    const uint16_t* __restrict__ A,
    const void*     __restrict__ W,
    const float*    __restrict__ bias,
    float*          __restrict__ lg,
    int32_t*        __restrict__ ids,
    float*          __restrict__ ew,
    int32_t*        __restrict__ sorted,
    int32_t*        __restrict__ off,
    int32_t*        __restrict__ cnt,
    unsigned int*   __restrict__ ctr,
    SrgGeom g)
{
    if constexpr (CH::on) r4d_chain_wait();

    __shared__ SigmScatterLds<8, kScatterTiny> sl;
    __shared__ unsigned int s_arrived;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t e    = blockIdx.x * 8u + wave;

    if (e < g.n_expert) {
        float acc0[RM], acc1[RM];
#pragma unroll
        for (int m = 0; m < RM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

        if constexpr (W_F32) {
            const float* const wrow = (const float*)W + (size_t)e * (size_t)g.K;
            for (uint32_t k0 = lane * 4u; k0 < g.K; k0 += 128u) {
                const float4 wv = *(const float4*)(wrow + k0);
#pragma unroll
                for (int m = 0; m < RM; ++m) {
                    const uint2 av = *(const uint2*)(A + (size_t)m * (size_t)g.K + k0);
                    acc0[m] = fmaf(bf16_to_f32((uint16_t)(av.x & 0xffffu)), wv.x, acc0[m]);
                    acc1[m] = fmaf(bf16_to_f32((uint16_t)(av.x >> 16)),     wv.y, acc1[m]);
                    acc0[m] = fmaf(bf16_to_f32((uint16_t)(av.y & 0xffffu)), wv.z, acc0[m]);
                    acc1[m] = fmaf(bf16_to_f32((uint16_t)(av.y >> 16)),     wv.w, acc1[m]);
                }
            }
        } else {
            const uint16_t* const wrow = (const uint16_t*)W + (size_t)e * (size_t)g.K;
            for (uint32_t k0 = lane * 8u; k0 < g.K; k0 += 256u) {
                const uint4 wv = *(const uint4*)(wrow + k0);
                const float w0 = bf16_to_f32((uint16_t)(wv.x & 0xffffu));
                const float w1 = bf16_to_f32((uint16_t)(wv.x >> 16));
                const float w2 = bf16_to_f32((uint16_t)(wv.y & 0xffffu));
                const float w3 = bf16_to_f32((uint16_t)(wv.y >> 16));
                const float w4 = bf16_to_f32((uint16_t)(wv.z & 0xffffu));
                const float w5 = bf16_to_f32((uint16_t)(wv.z >> 16));
                const float w6 = bf16_to_f32((uint16_t)(wv.w & 0xffffu));
                const float w7 = bf16_to_f32((uint16_t)(wv.w >> 16));
#pragma unroll
                for (int m = 0; m < RM; ++m) {
                    const uint4 av = *(const uint4*)(A + (size_t)m * (size_t)g.K + k0);
                    acc0[m] = fmaf(bf16_to_f32((uint16_t)(av.x & 0xffffu)), w0, acc0[m]);
                    acc1[m] = fmaf(bf16_to_f32((uint16_t)(av.x >> 16)),     w1, acc1[m]);
                    acc0[m] = fmaf(bf16_to_f32((uint16_t)(av.y & 0xffffu)), w2, acc0[m]);
                    acc1[m] = fmaf(bf16_to_f32((uint16_t)(av.y >> 16)),     w3, acc1[m]);
                    acc0[m] = fmaf(bf16_to_f32((uint16_t)(av.z & 0xffffu)), w4, acc0[m]);
                    acc1[m] = fmaf(bf16_to_f32((uint16_t)(av.z >> 16)),     w5, acc1[m]);
                    acc0[m] = fmaf(bf16_to_f32((uint16_t)(av.w & 0xffffu)), w6, acc0[m]);
                    acc1[m] = fmaf(bf16_to_f32((uint16_t)(av.w >> 16)),     w7, acc1[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < RM; ++m) {
            const float s = r4d_wave_sum(acc0[m] + acc1[m]);
            if (lane == 0u) lg[(size_t)m * (size_t)g.lg_ld + (size_t)e] = s;
        }
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    lds_barrier();
    if (tid == 0u)
        s_arrived = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    lds_barrier();
    if (s_arrived + 1u == gridDim.x) {
        if (tid == 0u) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        for (uint32_t le = tid; le < g.n_local; le += blockDim.x) sl.cnt[le] = 0;
        for (uint32_t m = wave; m < g.M; m += 8u) {
            router_sigmoid_topk_row<16>(lg, bias, ids, ew, sl.e, m, g.n_expert, g.n_local,
                                        g.top_k, g.lg_ld, g.norm, g.base, g.route_scale,
                                        g.bias_logit, lane);
        }
        lds_barrier();
        sigm_scatter_small_place(sorted, off, cnt, g.M * g.top_k, g.n_local, sl);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* Standalone chained sigmoid top-k supporting score-space (bias_logit=0) and logit-space
 * (bias_logit=1) selection for arbitrary M (prefill and decode). Zero LDS, 1 wave/row. */
template <int OWN, class CH>
__global__ __launch_bounds__(4 * kWave)
void router_sigmoid_topk_only_kernel(
    const float* __restrict__ lg,
    const float* __restrict__ bias,
    int32_t*     __restrict__ ids,
    float*       __restrict__ ew,
    uint32_t M, uint32_t n_expert, uint32_t top_k, uint32_t lg_ld,
    int32_t norm, float route_scale, int32_t bias_logit)
{
    if constexpr (CH::on) r4d_chain_wait();
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t stride = gridDim.x * 4u;
    for (uint32_t m = blockIdx.x * 4u + wave; m < M; m += stride) {
        router_sigmoid_topk_row<OWN>(lg, bias, ids, ew, nullptr, m, n_expert, 0u,
                                     top_k, lg_ld, norm, 0, route_scale, bias_logit, lane);
    }
    if constexpr (CH::on) r4d_chain_done();
}

/* Single-WG chained sigmoid top-k + stable counting scatter (matches stock operand layout +
 * bias_logit). Optional sgate is filled with 1.0bf16 and optional inv receives inverse sort map. */
template <int OWN, uint32_t NW, uint32_t CAP, class CH>
__global__ __launch_bounds__(NW * kWave)
void router_sigmoid_topk_scatter_kernel(
    const float* __restrict__ lg,
    const float* __restrict__ bias,
    int32_t*     __restrict__ ids,
    float*       __restrict__ ew,
    int32_t*     __restrict__ sorted,
    int32_t*     __restrict__ off,
    int32_t*     __restrict__ cnt,
    uint16_t*    __restrict__ sgate,
    int32_t*     __restrict__ inv,
    uint32_t M, uint32_t n_expert, uint32_t n_local, uint32_t top_k,
    uint32_t lg_ld, uint32_t sgate_ld,
    int32_t norm, int32_t base, float route_scale, int32_t bias_logit)
{
    if constexpr (CH::on) r4d_chain_wait();
    __shared__ SigmScatterLds<NW, CAP> sl;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    for (uint32_t le = tid; le < n_local; le += blockDim.x) sl.cnt[le] = 0;
    if (sgate) {
        for (uint32_t m = tid; m < M; m += blockDim.x)
            sgate[(size_t)m * (size_t)sgate_ld] = (uint16_t)0x3F80u;
    }
    for (uint32_t m = wave; m < M; m += NW) {
        router_sigmoid_topk_row<OWN>(lg, bias, ids, ew, sl.e, m, n_expert, n_local,
                                     top_k, lg_ld, norm, base, route_scale, bias_logit, lane);
    }
    lds_barrier();
    sigm_scatter_small_place(sorted, off, cnt, M * top_k, n_local, sl, inv);
    if constexpr (CH::on) r4d_chain_done();
}

inline int pick_sk_flat(long long n_tiles, long long K) {
    static const int ladder[] = { 1, 2, 4, 5, 8, 10, 16, 20 };
    int best = 1;
    for (int s : ladder) {
        if ((K % ((long long)s * 16LL)) != 0) continue;
        best = s;
        if (n_tiles > 0 && n_tiles * s >= (long long)kFlatTileTarget) return s;
    }
    return best;
}

constexpr uint32_t kSrgCtrStride = 16;
constexpr uint32_t kSrgCtrSlots  = 4096;

struct SrgCtrBlock {
    unsigned int* base = nullptr;
    uint32_t next = 0;
    uint32_t live = 0;
};
struct SrgInst {
    int dev = 0;
    unsigned int* ctr = nullptr;
};
std::mutex g_srg_mu;
std::map<int, SrgCtrBlock> g_srg_blocks;

inline bool router_chain_unbounded() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_CHAIN_UNBOUNDED");
        return !(e && e[0] == '0' && !e[1]);
    }();
    return on;
}

}  /* namespace */

extern "C" int r4d_rad_nemo_router_sigmoid_gemm_topk_scatter_init(
    const RadParam*, int, int, int, void** out)
{
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
    std::lock_guard<std::mutex> lk(g_srg_mu);
    SrgCtrBlock& blk = g_srg_blocks[dev];
    if (!blk.base) {
        const size_t bytes = (size_t)kSrgCtrSlots * kSrgCtrStride * sizeof(unsigned int);
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) return RAD_E_NOMEM;
        if (hipMemset(p, 0, bytes) != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
            (void)hipFree(p);
            return RAD_E_DEVICE;
        }
        blk.base = (unsigned int*)p;
        blk.next = 0;
    }
    if (blk.next >= kSrgCtrSlots) return RAD_E_FULL;
    SrgInst* in = new SrgInst;
    in->dev = dev;
    in->ctr = blk.base + (size_t)blk.next * kSrgCtrStride;
    ++blk.next;
    ++blk.live;
    *out = in;
    return RAD_OK;
}

extern "C" void r4d_rad_nemo_router_sigmoid_gemm_topk_scatter_fini(void* inst) {
    SrgInst* in = (SrgInst*)inst;
    if (!in) return;
    std::lock_guard<std::mutex> lk(g_srg_mu);
    auto it = g_srg_blocks.find(in->dev);
    if (it != g_srg_blocks.end() && it->second.live > 0 && --it->second.live == 0) {
        int prev = 0;
        const bool moved = hipGetDevice(&prev) == hipSuccess && prev != in->dev &&
                           hipSetDevice(in->dev) == hipSuccess;
        (void)hipFree(it->second.base);
        if (moved) (void)hipSetDevice(prev);
        g_srg_blocks.erase(it);
    }
    delete in;
}

extern "C" int r4d_rad_nemo_router_sigmoid_gemm_topk_scatter(const RadArgs* a, RadStream stream) {
    const RadTensor* x      = r4d_opt(a, 0);
    const RadTensor* wr     = r4d_opt(a, 1);
    const RadTensor* bias   = r4d_opt(a, 2);
    const RadTensor* lg     = r4d_opt(a, 3);
    const RadTensor* ids    = r4d_opt(a, 4);
    const RadTensor* ew     = r4d_opt(a, 5);
    const RadTensor* sorted = r4d_opt(a, 6);
    const RadTensor* off    = r4d_opt(a, 7);
    const RadTensor* cnt    = r4d_opt(a, 8);
    if (!x || !wr || !bias || !lg || !ids || !ew || !sorted || !off || !cnt)
        return R4D_NO(RAD_E_INVAL);
    if (!x->data || !wr->data || !bias->data || !lg->data || !ids->data || !ew->data ||
        !sorted->data || !off->data || !cnt->data)
        return R4D_NO(RAD_E_INVAL);

    const long long n_expert = r4d_geti_or(a, "n_expert", 0);
    const long long n_local  = r4d_geti_or(a, "n_local", n_expert);
    const long long top_k    = r4d_geti_or(a, "top_k", 0);
    const long long norm       = r4d_geti_or(a, "norm", 1);
    const long long base       = r4d_geti_or(a, "expert_base", 0);
    const long long bias_logit = r4d_geti_or(a, "bias_logit", 0);
    const float route_scale    = (float)r4d_getf(a, "route_scale", 1.0);
    if (n_expert <= 0 || n_expert > (long long)kMaxExpert || top_k <= 0 || top_k > n_expert ||
        top_k > (long long)kWave || n_local <= 0 || n_local > n_expert ||
        base < 0 || base > n_expert - n_local || (bias_logit != 0 && bias_logit != 1) ||
        !std::isfinite(route_scale) || route_scale <= 0.0f)
        return R4D_NO(RAD_E_SHAPE);

    const bool w_f32 = (wr->dtype == RAD_F32);
    if (x->dtype != RAD_BF16 || (!w_f32 && wr->dtype != RAD_BF16) || bias->dtype != RAD_F32 ||
        lg->dtype != RAD_F32 || ew->dtype != RAD_F32 ||
        ids->dtype != RAD_I32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32 ||
        cnt->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);

    long long M = 0, K = 0;
    if (r4d_rows_of(x, &M, &K) != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(x) || !r4d_contig(wr) || !r4d_contig(bias)) return R4D_NO(RAD_E_STRIDE);
    if (r4d_geti_or(a, "K", K) != K) return R4D_NO(RAD_E_SHAPE);
    if (M < 1 || M > kRgMaxM || K < 16 || K > INT_MAX || (K % 16) != 0) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(x->data, 16) || !r4d_aligned(wr->data, 16)) return R4D_NO(RAD_E_ALIGN);
    if (r4d_numel(wr) < n_expert * K || r4d_numel(bias) < n_expert) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(lg) || r4d_numel(lg) < M * n_expert) return R4D_NO(RAD_E_STRIDE);

    const long long T = M * top_k;
    if (T > (long long)kScatterSmall) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(ids) || !r4d_contig(ew) || !r4d_contig(sorted) || !r4d_contig(off) ||
        !r4d_contig(cnt))
        return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(ids) < T || r4d_numel(ew) < T || r4d_numel(sorted) < T ||
        r4d_numel(off) < n_local + 1 || r4d_numel(cnt) < n_local)
        return R4D_NO(RAD_E_SHAPE);

    const SrgInst* const inst = (const SrgInst*)a->instance;
    if (!inst || !inst->ctr) return R4D_NO(RAD_E_STATE);
    unsigned int* const ctr = inst->ctr;

    const long long ntiles = (n_expert + 15) / 16;
    const uint32_t nw = M <= 16 ? 8u : 16u;
    int sk = 1;
    for (int cand : { 16, 12, 10, 8, 6, 5, 4, 2, 1 }) {
        if (cand <= (int)nw && (K % ((long long)cand * 16LL)) == 0) {
            sk = cand;
            break;
        }
    }
    long long tpb = (ntiles >= 16) ? 1LL : ((long long)nw / (long long)sk);
    if (tpb < 1) tpb = 1;
    if (tpb > ntiles) tpb = ntiles;
    const long long nrb = (ntiles + tpb - 1) / tpb;
    size_t lds = (size_t)(tpb * sk) * 256 * sizeof(float);
    const size_t sort_lds = nw == 8 ? sizeof(SigmScatterLds<8>) : sizeof(SigmScatterLds<16>);
    lds = std::max(lds, sort_lds);

    SrgGeom g{};
    g.M           = (uint32_t)M;
    g.K           = (uint32_t)K;
    g.n_expert    = (uint32_t)n_expert;
    g.n_local     = (uint32_t)n_local;
    g.top_k       = (uint32_t)top_k;
    g.lg_ld       = (uint32_t)n_expert;
    g.norm        = (int32_t)norm;
    g.base        = (int32_t)base;
    g.bias_logit  = (int32_t)bias_logit;
    g.route_scale = route_scale;
    g.sk          = (uint32_t)sk;
    g.tpb         = (uint32_t)tpb;
    g.nrb         = (uint32_t)nrb;
    const dim3 grid((unsigned)nrb, (unsigned)((M + 15) / 16));

    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    int emit_rc = RAD_OK;

    static const bool use_chain64 = [] {
        const char* e = std::getenv("RADIANCE_NEMO_ROUTER_CHAIN64");
        return !(e && e[0] == '0' && !e[1]);
    }();
    if (M <= 8 && (chain || use_chain64) &&
        ((w_f32 && (K % 4) == 0) || (!w_f32 && (K % 8) == 0))) {
        const unsigned wgs = std::min<unsigned>(64u, (unsigned)((n_expert + 3) / 4));
        const dim3 ggrid(wgs, 1u, 1u); /* <= 64 WGs x 4 waves = 256 <= 384 chain_room */
#define NEMO_SRG_CH(RM_, WF_, CH_)                                                               \
    emit_rc = R4D_EMIT(stream, (router_sigmoid_chained_decode_kernel<RM_, WF_, CH_>),            \
                       ggrid, dim3(4u * kWave), 0,                                               \
                       (const uint16_t*)x->data, wr->data,                                       \
                       (const float*)bias->data, (float*)lg->data,                               \
                       (int32_t*)ids->data, (float*)ew->data, (int32_t*)sorted->data,            \
                       (int32_t*)off->data, (int32_t*)cnt->data, ctr, g)
#define NEMO_SRG_CHM(RM_)                                                                        \
    do {                                                                                         \
        if (w_f32) {                                                                             \
            if (chain) NEMO_SRG_CH(RM_, true,  r4dchain);                                        \
            else       NEMO_SRG_CH(RM_, true,  R4dUnchained);                                    \
        } else {                                                                                 \
            if (chain) NEMO_SRG_CH(RM_, false, r4dchain);                                        \
            else       NEMO_SRG_CH(RM_, false, R4dUnchained);                                    \
        }                                                                                        \
    } while (0)
        if      (M == 1) NEMO_SRG_CHM(1);
        else if (M == 2) NEMO_SRG_CHM(2);
        else if (M == 3) NEMO_SRG_CHM(3);
        else if (M == 4) NEMO_SRG_CHM(4);
        else             NEMO_SRG_CHM(8);
#undef NEMO_SRG_CHM
#undef NEMO_SRG_CH
        if (emit_rc != RAD_OK) return emit_rc;
        NEMO_ROUTER_CHK();
        return RAD_OK;
    }

    if (M <= 5 && !w_f32 && (K % 512) == 0 && n_expert >= 128) {
        static const bool use_128 = [] {
            const char* e128 = std::getenv("RADIANCE_NEMO_ROUTER_W128");
            return !(e128 && e128[0] == '0' && !e128[1]);
        }();
        const dim3 ggrid((unsigned)(use_128 ? ((n_expert + 3) / 4) : ((n_expert + 1) / 2)), 1u, 1u);
#define NEMO_SRG_D2(RM_, EP_, CH_)                                                               \
    emit_rc = R4D_EMIT(stream, (router_sigmoid_bf16_dot2_kernel<RM_, EP_, CH_>),                 \
                       ggrid, dim3((2u * (EP_)) * kWave), 0,                                     \
                       (const uint16_t*)x->data, (const uint16_t*)wr->data,                      \
                       (const float*)bias->data, (float*)lg->data,                               \
                       (int32_t*)ids->data, (float*)ew->data, (int32_t*)sorted->data,            \
                       (int32_t*)off->data, (int32_t*)cnt->data, ctr, g)
#define NEMO_SRG_D2M(RM_)                                                                        \
    do {                                                                                         \
        if (use_128) {                                                                           \
            if (chain) NEMO_SRG_D2(RM_, 4u, r4dchain);                                           \
            else       NEMO_SRG_D2(RM_, 4u, R4dUnchained);                                       \
        } else {                                                                                 \
            if (chain) NEMO_SRG_D2(RM_, 2u, r4dchain);                                           \
            else       NEMO_SRG_D2(RM_, 2u, R4dUnchained);                                       \
        }                                                                                        \
    } while (0)
        if      (M == 1) NEMO_SRG_D2M(1);
        else if (M == 2) NEMO_SRG_D2M(2);
        else if (M == 3) NEMO_SRG_D2M(3);
        else if (M == 4) NEMO_SRG_D2M(4);
        else             NEMO_SRG_D2M(5);
#undef NEMO_SRG_D2M
#undef NEMO_SRG_D2
        if (emit_rc != RAD_OK) return emit_rc;
        NEMO_ROUTER_CHK();
        return RAD_OK;
    }

    if (M <= 5 && ((w_f32 && (K % 4) == 0) || (!w_f32 && (K % 8) == 0))) {
        const dim3 ggrid((unsigned)((n_expert + 7) / 8), 1u, 1u);
#define NEMO_SRG_V(RM_, WF_, CH_)                                                                \
    emit_rc = R4D_EMIT(stream, (router_sigmoid_gemv_topk_scatter_kernel<RM_, WF_, CH_>),         \
                       ggrid, dim3(8u * kWave), 0,                                               \
                       (const uint16_t*)x->data, wr->data,                                       \
                       (const float*)bias->data, (float*)lg->data,                               \
                       (int32_t*)ids->data, (float*)ew->data, (int32_t*)sorted->data,            \
                       (int32_t*)off->data, (int32_t*)cnt->data, ctr, g)
#define NEMO_SRG_VM(RM_)                                                                         \
    do {                                                                                         \
        if (w_f32) {                                                                             \
            if (chain) NEMO_SRG_V(RM_, true,  r4dchain);                                         \
            else       NEMO_SRG_V(RM_, true,  R4dUnchained);                                     \
        } else {                                                                                 \
            if (chain) NEMO_SRG_V(RM_, false, r4dchain);                                         \
            else       NEMO_SRG_V(RM_, false, R4dUnchained);                                     \
        }                                                                                        \
    } while (0)
        if      (M == 1) NEMO_SRG_VM(1);
        else if (M == 2) NEMO_SRG_VM(2);
        else if (M == 3) NEMO_SRG_VM(3);
        else if (M == 4) NEMO_SRG_VM(4);
        else             NEMO_SRG_VM(5);
#undef NEMO_SRG_VM
#undef NEMO_SRG_V
        if (emit_rc != RAD_OK) return emit_rc;
        NEMO_ROUTER_CHK();
        return RAD_OK;
    }

    const bool ch_wmma = chain && (router_chain_unbounded() ||
                                   ((unsigned)grid.x * (unsigned)grid.y * nw <= 384u));
#define NEMO_SRG_E(OWN, NWV, WF, CH_)                                                           \
    emit_rc = R4D_EMIT(stream, (router_sigmoid_gemm_topk_scatter_kernel<OWN, NWV, WF, CH_>),    \
                       grid, dim3((NWV) * kWave), lds,                                          \
                       (const uint16_t*)x->data, wr->data,                                      \
                       (const float*)bias->data, (float*)lg->data,                              \
                       (int32_t*)ids->data, (float*)ew->data, (int32_t*)sorted->data,           \
                       (int32_t*)off->data, (int32_t*)cnt->data, ctr, g)
#define NEMO_SRG_L(OWN, NWV)                                                                    \
    do {                                                                                        \
        if (w_f32) {                                                                            \
            if (ch_wmma) NEMO_SRG_E(OWN, NWV, true,  r4dchain);                                 \
            else         NEMO_SRG_E(OWN, NWV, true,  R4dUnchained);                             \
        } else {                                                                                \
            if (ch_wmma) NEMO_SRG_E(OWN, NWV, false, r4dchain);                                 \
            else         NEMO_SRG_E(OWN, NWV, false, R4dUnchained);                             \
        }                                                                                       \
    } while (0)
    if (n_expert <= (long long)(8 * kWave)) {
        if (nw == 8) NEMO_SRG_L(8, 8);
        else         NEMO_SRG_L(8, 16);
    } else {
        if (nw == 8) NEMO_SRG_L(16, 8);
        else         NEMO_SRG_L(16, 16);
    }
#undef NEMO_SRG_L
#undef NEMO_SRG_E

    if (emit_rc != RAD_OK) return emit_rc;
    NEMO_ROUTER_CHK();
    return RAD_OK;
}

extern "C" int r4d_rad_nemo_router_sigmoid_topk(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return R4D_NO(RAD_E_INVAL);
    const RadTensor* lg   = r4d_opt(a, 0);
    const RadTensor* bias = r4d_opt(a, 1);
    const RadTensor* ids  = r4d_opt(a, 2);
    const RadTensor* ew   = r4d_opt(a, 3);
    if (!lg || !bias || !ids || !ew || !lg->data || !bias->data || !ids->data || !ew->data)
        return R4D_NO(RAD_E_INVAL);
    if (lg->dtype != RAD_F32 || bias->dtype != RAD_F32 || ids->dtype != RAD_I32 ||
        ew->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);

    const long long n_expert   = r4d_geti_or(a, "n_expert", 0);
    const long long top_k      = r4d_geti_or(a, "top_k", 0);
    const long long norm       = r4d_geti_or(a, "norm", 1);
    const long long bias_logit = r4d_geti_or(a, "bias_logit", 0);
    const float route_scale    = (float)r4d_getf(a, "route_scale", 1.0);
    if (n_expert <= 0 || n_expert > (long long)kMaxExpert || top_k <= 0 || top_k > n_expert ||
        top_k > (long long)kWave || (bias_logit != 0 && bias_logit != 1) ||
        !std::isfinite(route_scale) || route_scale <= 0.0f)
        return R4D_NO(RAD_E_SHAPE);

    if (lg->rank != 2 || lg->stride[1] != 1 || lg->shape[1] < n_expert ||
        r4d_numel(bias) < n_expert)
        return R4D_NO(RAD_E_SHAPE);
    const long long M_lg = lg->shape[0];
    const long long M    = std::min<long long>(M_lg, r4d_geti_or(a, "M", M_lg));
    if (M < 1) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(ids) || !r4d_contig(ew) || r4d_numel(ids) < M * top_k ||
        r4d_numel(ew) < M * top_k)
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    long long wgs = (M + 3) / 4;
    if (wgs > 16384) wgs = 16384;
    if (ch && !router_chain_unbounded() && wgs > 96) wgs = 96; /* 96 * 4 = 384 stock cap */
    const dim3 grid((unsigned)wgs);
    const hipStream_t st = (hipStream_t)stream;

    int rc = RAD_OK;
    if (n_expert <= (long long)(8 * kWave)) {
        rc = ch ? R4D_EMIT(st, (router_sigmoid_topk_only_kernel<8, r4dchain>),
                           grid, dim3(4u * kWave), 0,
                           (const float*)lg->data, (const float*)bias->data,
                           (int32_t*)ids->data, (float*)ew->data,
                           (uint32_t)M, (uint32_t)n_expert, (uint32_t)top_k,
                           (uint32_t)lg->stride[0], (int32_t)norm, route_scale,
                           (int32_t)bias_logit)
                : R4D_EMIT(st, (router_sigmoid_topk_only_kernel<8, R4dUnchained>),
                           grid, dim3(4u * kWave), 0,
                           (const float*)lg->data, (const float*)bias->data,
                           (int32_t*)ids->data, (float*)ew->data,
                           (uint32_t)M, (uint32_t)n_expert, (uint32_t)top_k,
                           (uint32_t)lg->stride[0], (int32_t)norm, route_scale,
                           (int32_t)bias_logit);
    } else {
        rc = ch ? R4D_EMIT(st, (router_sigmoid_topk_only_kernel<16, r4dchain>),
                           grid, dim3(4u * kWave), 0,
                           (const float*)lg->data, (const float*)bias->data,
                           (int32_t*)ids->data, (float*)ew->data,
                           (uint32_t)M, (uint32_t)n_expert, (uint32_t)top_k,
                           (uint32_t)lg->stride[0], (int32_t)norm, route_scale,
                           (int32_t)bias_logit)
                : R4D_EMIT(st, (router_sigmoid_topk_only_kernel<16, R4dUnchained>),
                           grid, dim3(4u * kWave), 0,
                           (const float*)lg->data, (const float*)bias->data,
                           (int32_t*)ids->data, (float*)ew->data,
                           (uint32_t)M, (uint32_t)n_expert, (uint32_t)top_k,
                           (uint32_t)lg->stride[0], (int32_t)norm, route_scale,
                           (int32_t)bias_logit);
    }
    if (rc != RAD_OK) return rc;
    NEMO_ROUTER_CHK();
    return RAD_OK;
}

extern "C" int r4d_rad_nemo_router_sigmoid_topk_scatter(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7) return R4D_NO(RAD_E_INVAL);
    const char* prot = r4d_gets(a, "protect");
    if (prot && *prot) return R4D_NO(RAD_E_UNSUPPORTED);

    const RadTensor* lg     = r4d_opt(a, 0);
    const RadTensor* bias   = r4d_opt(a, 1);
    const RadTensor* ids    = r4d_opt(a, 2);
    const RadTensor* ew     = r4d_opt(a, 3);
    const RadTensor* sorted = r4d_opt(a, 4);
    const RadTensor* off    = r4d_opt(a, 5);
    const RadTensor* cnt    = r4d_opt(a, 6);
    const RadTensor* sgate  = (a->n_t > 7) ? r4d_opt(a, 7) : nullptr;
    const RadTensor* inv    = (a->n_t > 8) ? r4d_opt(a, 8) : nullptr;
    if (sgate && !sgate->data) sgate = nullptr;
    if (inv   && !inv->data)   inv   = nullptr;

    if (!lg || !bias || !ids || !ew || !sorted || !off || !cnt ||
        !lg->data || !bias->data || !ids->data || !ew->data ||
        !sorted->data || !off->data || !cnt->data)
        return R4D_NO(RAD_E_INVAL);
    if (lg->dtype != RAD_F32 || bias->dtype != RAD_F32 || ids->dtype != RAD_I32 ||
        ew->dtype != RAD_F32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32 ||
        cnt->dtype != RAD_I32 || (sgate && sgate->dtype != RAD_BF16) ||
        (inv && inv->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);

    const long long n_expert   = r4d_geti_or(a, "n_expert", 0);
    const long long n_local    = r4d_geti_or(a, "n_local", n_expert);
    const long long top_k      = r4d_geti_or(a, "top_k", 0);
    const long long norm       = r4d_geti_or(a, "norm", 1);
    const long long base       = r4d_geti_or(a, "expert_base", 0);
    const long long bias_logit = r4d_geti_or(a, "bias_logit", 0);
    const float route_scale    = (float)r4d_getf(a, "route_scale", 1.0);
    if (n_expert <= 0 || n_expert > (long long)kMaxExpert || top_k <= 0 || top_k > n_expert ||
        top_k > (long long)kWave || n_local <= 0 || n_local > n_expert ||
        base < 0 || base + n_local > n_expert || (bias_logit != 0 && bias_logit != 1) ||
        !std::isfinite(route_scale) || route_scale <= 0.0f)
        return R4D_NO(RAD_E_SHAPE);

    if (lg->rank != 2 || lg->stride[1] != 1 || lg->shape[1] < n_expert ||
        r4d_numel(bias) < n_expert)
        return R4D_NO(RAD_E_SHAPE);
    const long long M_lg = lg->shape[0];
    const long long M    = std::min<long long>(M_lg, r4d_geti_or(a, "M", M_lg));
    const long long T    = M * top_k;
    if (M < 1 || T > (long long)kScatterSmall) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(ids) || !r4d_contig(ew) || !r4d_contig(sorted) ||
        !r4d_contig(off) || !r4d_contig(cnt) ||
        r4d_numel(ids) < T || r4d_numel(ew) < T || r4d_numel(sorted) < T ||
        r4d_numel(off) < n_local + 1 || r4d_numel(cnt) < n_local)
        return R4D_NO(RAD_E_SHAPE);

    uint32_t sgate_ld = 1u;
    if (sgate) {
        if (sgate->rank == 2) {
            if (sgate->shape[0] < M || sgate->shape[1] < 1) return R4D_NO(RAD_E_SHAPE);
            sgate_ld = (uint32_t)sgate->stride[0];
        } else if (sgate->rank == 1) {
            if (sgate->shape[0] < M || sgate->stride[0] < 1) return R4D_NO(RAD_E_SHAPE);
            sgate_ld = (uint32_t)sgate->stride[0];
        } else {
            return R4D_NO(RAD_E_SHAPE);
        }
    }
    if (inv && (!r4d_contig(inv) || r4d_numel(inv) < T)) return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)stream;
    const uint32_t lg_ld = (uint32_t)lg->stride[0];
    uint16_t* const sg_ptr  = sgate ? (uint16_t*)sgate->data : nullptr;
    int32_t*  const inv_ptr = inv ? (int32_t*)inv->data : nullptr;
    int emit_rc = RAD_OK;

#define NEMO_SRTS_EMIT(OWN_, NW_, CAP_)                                                          \
    emit_rc = ch                                                                                 \
        ? R4D_EMIT(st, (router_sigmoid_topk_scatter_kernel<OWN_, NW_, CAP_, r4dchain>),          \
                   dim3(1u), dim3((NW_) * kWave), 0,                                             \
                   (const float*)lg->data, (const float*)bias->data,                             \
                   (int32_t*)ids->data, (float*)ew->data, (int32_t*)sorted->data,                \
                   (int32_t*)off->data, (int32_t*)cnt->data, sg_ptr, inv_ptr,                    \
                   (uint32_t)M, (uint32_t)n_expert, (uint32_t)n_local, (uint32_t)top_k,          \
                   lg_ld, sgate_ld, (int32_t)norm, (int32_t)base, route_scale,                   \
                   (int32_t)bias_logit)                                                          \
        : R4D_EMIT(st, (router_sigmoid_topk_scatter_kernel<OWN_, NW_, CAP_, R4dUnchained>),      \
                   dim3(1u), dim3((NW_) * kWave), 0,                                             \
                   (const float*)lg->data, (const float*)bias->data,                             \
                   (int32_t*)ids->data, (float*)ew->data, (int32_t*)sorted->data,                \
                   (int32_t*)off->data, (int32_t*)cnt->data, sg_ptr, inv_ptr,                    \
                   (uint32_t)M, (uint32_t)n_expert, (uint32_t)n_local, (uint32_t)top_k,          \
                   lg_ld, sgate_ld, (int32_t)norm, (int32_t)base, route_scale,                   \
                   (int32_t)bias_logit)

    const bool small_e = (n_expert <= (long long)(8 * kWave));
    if (T <= (long long)kScatterTiny) {
        if (small_e) NEMO_SRTS_EMIT(8,  8u, kScatterTiny);
        else         NEMO_SRTS_EMIT(16, 8u, kScatterTiny);
    } else if (M <= 8) {
        if (small_e) NEMO_SRTS_EMIT(8,  8u, kScatterSmall);
        else         NEMO_SRTS_EMIT(16, 8u, kScatterSmall);
    } else {
        if (small_e) NEMO_SRTS_EMIT(8,  16u, kScatterSmall);
        else         NEMO_SRTS_EMIT(16, 16u, kScatterSmall);
    }
#undef NEMO_SRTS_EMIT

    if (emit_rc != RAD_OK) return emit_rc;
    NEMO_ROUTER_CHK();
    return RAD_OK;
}
