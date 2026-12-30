// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_router_group_scatter.hip -- RDNA 4 (gfx1201) chained group-limited sigmoid routing +
 * single-workgroup stable scatter (+ optional ungated shared gate fill and inverse slot map).
 *
 * Bit-for-bit equivalent to stock libgeneric router_sigmoid_group_topk + moe_scatter[_inv]
 * (+ optional fill(1.0 bf16)) in one chained launch for M * top_k <= 1024.
 * Computes rank keys on the fly from rank[OWN] + kept bitmask instead of holding a 64-bit
 * key[OWN] array in VGPRs so 512-expert (OWN=16) 1024-thread workgroups stay at 0 spills.
 */
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr uint32_t kWave         = 32;
constexpr uint32_t kMaxExpert    = 512;
constexpr uint32_t kMaxProtect   = 8;
constexpr uint32_t kScatterSmall = 1024;

struct Protect {
    uint32_t n;
    uint16_t e[kMaxProtect];
};

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ int32_t sort_place(int32_t e, uint32_t n_local, const Protect& p) {
    if (p.n == 0) return e;
    int32_t below = 0;
    int32_t hit   = -1;
#pragma unroll
    for (uint32_t j = 0; j < kMaxProtect; ++j) {
        if (j < p.n) {
            const int32_t pe = (int32_t)p.e[j];
            if (pe == e) hit = (int32_t)(n_local - p.n + j);
            below += pe < e;
        }
    }
    return hit >= 0 ? hit : (e - below);
}

inline int protect_of(const RadArgs* a, long long n_local, Protect* p) {
    std::memset(p, 0, sizeof(*p));
    const char* s = r4d_gets(a, "protect");
    if (!s) return RAD_OK;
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

template <uint32_t NW>
struct ScatterLds {
    static constexpr uint32_t kTiles = (kMaxExpert + NW * kWave - 1) / (NW * kWave);
    int16_t  e[kScatterSmall];
    uint16_t tk[kScatterSmall];
    uint16_t run[kScatterSmall];
    int32_t  cnt[kMaxExpert + 1];
    int32_t  off[kMaxExpert + 1];
    int32_t  wt[kTiles][NW];
};

template <uint32_t NW, bool INV>
__device__ __forceinline__ void scatter_small_place(
    int32_t* __restrict__ sorted, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint32_t T, uint32_t n_expert, ScatterLds<NW>& sl, int32_t* __restrict__ inv) {
    const uint32_t tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;

    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = (int32_t)sl.e[i];
        if (e >= 0) sl.tk[i] = (uint16_t)atomicAdd(&sl.cnt[e], 1);
    }
    lds_barrier();

    int32_t carry = 0;
    for (uint32_t b = 0, t = 0; b < n_expert; b += NW * kWave, ++t) {
        const uint32_t e = b + tid;
        const int32_t  v = (e < n_expert) ? sl.cnt[e] : 0;
        const int32_t  x = (int32_t)r4d_wave_prefix_u32((uint32_t)v, (int)lane);
        if (lane == kWave - 1) sl.wt[t][wave] = x;
        lds_barrier();
        int32_t below = 0, tot = 0;
#pragma unroll
        for (uint32_t k = 0; k < NW; ++k) {
            const int32_t c = sl.wt[t][k];
            below += (k < wave) ? c : 0;
            tot   += c;
        }
        if (e < n_expert) {
            const int32_t o = carry + below + x - v;
            sl.off[e] = o;
            off[e]    = o;
            cnt[e]    = v;
        }
        carry += tot;
    }
    if (tid == 0) off[n_expert] = carry;
    lds_barrier();

    for (uint32_t i = (uint32_t)carry + tid; i < T; i += blockDim.x) sorted[i] = -1;
    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = (int32_t)sl.e[i];
        if (e >= 0) sl.run[sl.off[e] + (int32_t)sl.tk[i]] = (uint16_t)i;
    }
    lds_barrier();
    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = (int32_t)sl.e[i];
        if (e < 0) {
            if constexpr (INV) inv[i] = -1;
            continue;
        }
        const int32_t o = sl.off[e], n = sl.cnt[e];
        int32_t rank = 0;
        for (int32_t k = 0; k < n; ++k) rank += (uint32_t)sl.run[o + k] < i;
        sorted[o + rank] = (int32_t)i;
        if constexpr (INV) inv[i] = o + rank;
    }
}

__device__ __forceinline__ unsigned long long router_rank_key(float rank, int e) {
    uint32_t u = __float_as_uint(rank);
    if (u == 0x80000000u) u = 0;
    const uint32_t k = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return rank == rank ? ((unsigned long long)k << 32) | (uint32_t)~e : 0ull;
}

__device__ __forceinline__ unsigned long long router_wave_max(unsigned long long b) {
    unsigned long long o;
    o = r4d_xor_lane_u64<16>(b); b = b > o ? b : o;
    o = r4d_xor_lane_u64<8>(b);  b = b > o ? b : o;
    o = r4d_xor_lane_u64<4>(b);  b = b > o ? b : o;
    o = r4d_xor_lane_u64<2>(b);  b = b > o ? b : o;
    o = r4d_xor_lane_u64<1>(b);  b = b > o ? b : o;
    return b;
}

template <int N>
__device__ __forceinline__ void router_top2_merge(float& t0, float& t1) {
    const float o0 = r4d_xor_lane<N>(t0), o1 = r4d_xor_lane<N>(t1);
    const float hi = fmaxf(t0, o0), lo = fmaxf(fminf(t0, o0), fmaxf(t1, o1));
    t0 = hi;
    t1 = lo;
}

template <int OWN>
__device__ __forceinline__ int router_sigmoid_group_row(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int* __restrict__ ids, float* __restrict__ weights,
    int64_t lp, int64_t bp, int64_t ip, int64_t wp,
    int r, int ne, int k, int ng, int kg, int norm, float factor, int lane) {
    const int gs = ne / ng;
    float p[OWN], rank[OWN];
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const int e = lane + 32 * i, s = e < ne ? e : 0;
        p[i]    = 1.0f / (1.0f + expf(-logits[(int64_t)r * lp + s]));
        rank[i] = e < ne ? p[i] + bias[(int64_t)s * bp] : -INFINITY;
    }
    float group = -INFINITY;
    for (int g = 0; g < ng; ++g) {
        float t0 = -INFINITY, t1 = -INFINITY;
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const int e = lane + 32 * i;
            if (e < ne && e / gs == g) {
                const float v = rank[i];
                if (v > t0) {
                    t1 = t0;
                    t0 = v;
                } else if (v > t1) {
                    t1 = v;
                }
            }
        }
        router_top2_merge<16>(t0, t1);
        router_top2_merge<8>(t0, t1);
        router_top2_merge<4>(t0, t1);
        router_top2_merge<2>(t0, t1);
        router_top2_merge<1>(t0, t1);
        if (lane == g) group = t0 + t1;
    }
    const unsigned long long gkey =
        (lane < ng && group > -INFINITY) ? router_rank_key(group, lane) : 0ull;
    unsigned kept = 0;
    unsigned long long below = ~0ull;
    for (int j = 0; j < kg; ++j) {
        const unsigned long long best = router_wave_max(gkey < below ? gkey : 0ull);
        if (best) kept |= 1u << (int)~(uint32_t)best;
        below = best;
    }
    unsigned long long mine = 0;
    below = ~0ull;
    for (int j = 0; j < k; ++j) {
        unsigned long long best = 0;
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const int e = lane + 32 * i;
            const unsigned long long ki =
                (e < ne && ((kept >> (e / gs)) & 1u)) ? router_rank_key(rank[i], e) : 0ull;
            const unsigned long long c = ki < below ? ki : 0ull;
            best = c > best ? c : best;
        }
        best = router_wave_max(best);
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
    for (int j = 0; j < k; ++j) total += __shfl(chosen, j, 32);
    const float mult = norm ? factor / (total + 1e-20f) : factor;
    if (lane < k) {
        ids[(int64_t)r * ip + lane]     = e;
        weights[(int64_t)r * wp + lane] = chosen * mult;
    }
    return e;
}

template <int OWN, uint32_t NW, bool INV, class CH>
__global__ void __launch_bounds__(NW * 32)
router_sigmoid_group_scatter_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int* __restrict__ ids, float* __restrict__ weights,
    int32_t* __restrict__ sorted, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint16_t* __restrict__ gate, int32_t* __restrict__ inv,
    int64_t lp, int64_t bp, int64_t ip, int64_t wp, int64_t gp,
    int m, int ne, int n_local, int k, int ng, int kg, int norm, float factor, int base,
    Protect prot) {
    if (CH::on) r4d_chain_wait();
    __shared__ ScatterLds<NW> sl;
    const int lane = (int)(threadIdx.x & 31), wave = (int)(threadIdx.x >> 5);
    for (int e = (int)threadIdx.x; e < n_local; e += (int)(NW * 32)) sl.cnt[e] = 0;
    for (int r = wave; r < m; r += (int)NW) {
        const int e = router_sigmoid_group_row<OWN>(logits, bias, ids, weights, lp, bp, ip, wp,
                                                    r, ne, k, ng, kg, norm, factor, lane) - base;
        if (lane < k) {
            sl.e[r * k + lane] =
                (int16_t)((e >= 0 && e < n_local) ? sort_place(e, (uint32_t)n_local, prot) : -1);
        }
        if (gate && !lane) gate[(int64_t)r * gp] = f32_to_bf16(1.0f);
    }
    lds_barrier();
    scatter_small_place<NW, INV>(sorted, off, cnt, (uint32_t)(m * k), (uint32_t)n_local, sl, inv);
    if (CH::on) r4d_chain_done();
}

}  // namespace

extern "C" int r4d_rad_router_sigmoid_group_topk_scatter(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7) return R4D_NO(RAD_E_INVAL);
    const auto &lg = a->t[0], &bias = a->t[1], &ids = a->t[2], &w = a->t[3];
    const RadTensor *sorted = &a->t[4], *off = &a->t[5], *cnt = &a->t[6];
    const RadTensor* gate = a->n_t > 7 ? r4d_opt(a, 7) : nullptr;
    const RadTensor* inv  = a->n_t > 8 ? r4d_opt(a, 8) : nullptr;

    const int64_t ne   = (int64_t)r4d_geti_or(a, "n_expert", 0);
    const int64_t k    = (int64_t)r4d_geti_or(a, "top_k", 0);
    const int64_t ng   = (int64_t)r4d_geti_or(a, "n_group", 0);
    const int64_t kg   = (int64_t)r4d_geti_or(a, "topk_group", 0);
    const int64_t nl   = (int64_t)r4d_geti_or(a, "n_local", ne);
    const int64_t base = (int64_t)r4d_geti_or(a, "expert_base", 0);
    const float factor = (float)r4d_getf(a, "route_scale", 0.0);

    if (lg.dtype != RAD_F32 || bias.dtype != RAD_F32 || ids.dtype != RAD_I32 ||
        w.dtype != RAD_F32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32 ||
        cnt->dtype != RAD_I32 || (gate && gate->dtype != RAD_BF16) ||
        (inv && inv->dtype != RAD_I32)) {
        return R4D_NO(RAD_E_DTYPE);
    }
    if (ne < 2 || ne > (int64_t)kMaxExpert || k < 1 || k > 32 || ng < 1 || ng > 32 ||
        (ne % ng) != 0 || (ne / ng) < 2 || kg < 1 || kg > ng || k > kg * (ne / ng) ||
        !std::isfinite(factor) || factor <= 0.0f ||
        !lg.data || !bias.data || !ids.data || !w.data || !sorted->data || !off->data ||
        !cnt->data || lg.rank != 2 || lg.shape[0] < 1 || lg.shape[1] != ne ||
        bias.rank != 1 || bias.shape[0] != ne || ids.rank != 2 || w.rank != 2 ||
        ids.shape[0] != lg.shape[0] || w.shape[0] != lg.shape[0] || ids.shape[1] != k ||
        w.shape[1] != k || lg.stride[1] != 1 || ids.stride[1] != 1 || w.stride[1] != 1 ||
        lg.stride[0] < ne || ids.stride[0] < k || w.stride[0] < k || bias.stride[0] < 1) {
        return R4D_NO(RAD_E_SHAPE);
    }

    const int64_t m = (int64_t)lg.shape[0], T = m * k;
    if (T > (int64_t)kScatterSmall || nl < 1 || nl > ne || base < 0 || base + nl > ne ||
        !r4d_contig(sorted) || !r4d_contig(off) || !r4d_contig(cnt) || r4d_numel(sorted) < T ||
        r4d_numel(off) < nl + 1 || r4d_numel(cnt) < nl ||
        (inv && (!r4d_contig(inv) || r4d_numel(inv) < T))) {
        return R4D_NO(RAD_E_SHAPE);
    }

    long long grows = 0;
    const long long gp = gate ? r4d_rows_pitch(gate, 1, &grows) : 0;
    if (gate && (gp < 1 || grows < m)) return R4D_NO(RAD_E_SHAPE);

    Protect prot;
    const int prc = protect_of(a, nl, &prot);
    if (prc != RAD_OK) return prc;

    const int norm   = (int)(r4d_geti_or(a, "norm", 0) != 0);
    const int nw     = m <= 8 ? 8 : m <= 16 ? 16 : 32;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;

#define R4D_RSGS_C(OWN, NW, INV, CH)                                                                \
    return R4D_EMIT(stream, (router_sigmoid_group_scatter_kernel<OWN, NW, INV, CH>),                \
                    dim3(1), dim3((NW) * 32), 0, (const float*)lg.data, (const float*)bias.data,    \
                    (int*)ids.data, (float*)w.data, (int32_t*)sorted->data, (int32_t*)off->data,    \
                    (int32_t*)cnt->data, gate ? (uint16_t*)gate->data : (uint16_t*)nullptr,         \
                    inv ? (int32_t*)inv->data : (int32_t*)nullptr, (int64_t)lg.stride[0],              \
                    (int64_t)bias.stride[0], (int64_t)ids.stride[0], (int64_t)w.stride[0], (int64_t)gp,         \
                    (int)m, (int)ne, (int)nl, (int)k, (int)ng, (int)kg, norm, factor, (int)base,    \
                    prot)
#define R4D_RSGS_I(OWN, NW, INV)                       \
    do {                                               \
        if (chain) R4D_RSGS_C(OWN, NW, INV, r4dchain); \
        R4D_RSGS_C(OWN, NW, INV, R4dUnchained);        \
    } while (0)
#define R4D_RSGS(OWN, NW)                    \
    do {                                     \
        if (inv) R4D_RSGS_I(OWN, NW, true);  \
        R4D_RSGS_I(OWN, NW, false);          \
    } while (0)

    if (ne <= 9 * 32) {
        if (nw == 8)  R4D_RSGS(9, 8u);
        if (nw == 16) R4D_RSGS(9, 16u);
        R4D_RSGS(9, 32u);
    }
    if (nw == 8)  R4D_RSGS(16, 8u);
    if (nw == 16) R4D_RSGS(16, 16u);
    R4D_RSGS(16, 32u);
#undef R4D_RSGS
#undef R4D_RSGS_I
#undef R4D_RSGS_C
}
