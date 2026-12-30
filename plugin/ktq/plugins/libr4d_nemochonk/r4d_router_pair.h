// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* Two rows ranked by one wave at once, stage by stage side by side, where a workgroup has more rows than waves: while one row's step waits for its result the other row's is issued, and both trips to LDS are
 * one. The same ranking as router_sigmoid_topk_row_ranked's short way (r4d_router_sigmoid_fused.hip has the pieces and includes this behind them). */
#pragma once

/* x[r], m[r]: a row's logits and number; bv: the biases, minus infinity where there is no such expert; lds[r]: a corner of LDS a row. le[r]: the lane's chosen expert as this card counts them, or -1.
 * False, and nothing written outside LDS, if more than 32 experts of a row reach its threshold: the caller then ranks the rows one by one. */
template <int OWN>
__device__ __forceinline__ bool sigm_rank_pair(
    const float* const (&x)[2], const float (&bv)[OWN], const uint32_t (&m)[2], SigmRankLds* const (&lds)[2],
    int32_t* __restrict__ ids, float* __restrict__ ew, int32_t* __restrict__ sl_e, uint32_t n_local, uint32_t top_k,
    int32_t norm, int32_t base, float route_scale, int32_t bias_logit, uint32_t lane, int32_t (&le)[2])
{
    float key[2][OWN], ftop[2] = { -INFINITY, -INFINITY };
#pragma unroll
    for (int i = 0; i < OWN; ++i)
#pragma unroll
        for (int r = 0; r < 2; ++r) key[r][i] = sigm_fast(x[r][i]) + bv[i];
    if (__builtin_expect(bias_logit != 0, 0)) {
#pragma unroll
        for (int i = 0; i < OWN; ++i)
#pragma unroll
            for (int r = 0; r < 2; ++r) key[r][i] = x[r][i] + bv[i];
    }
#pragma unroll
    for (int i = 0; i < OWN; ++i)
#pragma unroll
        for (int r = 0; r < 2; ++r) ftop[r] = __builtin_fmaxf(ftop[r], key[r][i]);

    uint32_t top[2], oth[2], T[2];
    float    fT[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) { top[r] = sigm_key32(ftop[r]); oth[r] = r4d_xor_lane_u32<16>(top[r]); }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const uint32_t above = sigm_above_ror(top[r], top[r]) + (uint32_t)(oth[r] > top[r]) + sigm_above_ror(oth[r], top[r]);
        T[r] = above < top_k ? top[r] : ~0u;
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        T[r]  = ~sigm_wave_max_u32(~T[r]);
        T[r]  = T[r] > 0x00800000u ? T[r] : 0x00800000u;
        fT[r] = sigm_floor(T[r]);
    }

    uint32_t in[2][OWN], at[2][OWN], n[2] = { 0, 0 };
#pragma unroll
    for (int i = 0; i < OWN; ++i)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            in[r][i] = (uint32_t)__ballot(key[r][i] >= fT[r]);
            at[r][i] = n[r];
            n[r] += (uint32_t)__builtin_popcount(in[r][i]);
        }
    if (n[0] > kWave || n[1] > kWave) return false;

#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int i = 0; i < OWN; ++i)
            if (key[r][i] >= fT[r]) {
                const uint32_t d = at[r][i] + (uint32_t)__builtin_popcount(in[r][i] & ((1u << lane) - 1u));
                lds[r]->kx[d] = sigm_v2u{ __float_as_uint(bv[i]), __float_as_uint(x[r][i]) };
                lds[r]->e[d]  = lane + 32u * (uint32_t)i;
            }
    sigm_lds_settle();      /* the wave's own corners: no barrier */
    sigm_v2u c[2];
    uint32_t ce[2], v[2], k[2];
    float    p[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) { c[r] = lds[r]->kx[lane]; ce[r] = lds[r]->e[lane]; }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float cx = __uint_as_float(c[r][1]);
        p[r] = sigm_exact(cx);
        v[r] = lane < n[r] ? sigm_key32((bias_logit ? cx : p[r]) + __uint_as_float(c[r][0])) : 0u;
    }
    if (__builtin_expect(n[0] <= 16u && n[1] <= 16u, 1)) {      /* mostly a dozen each */
#pragma unroll
        for (int r = 0; r < 2; ++r) k[r] = sigm_before_16(v[r], lane);
    } else {      /* a row of 16 or fewer finds only zeros in the other lanes */
#pragma unroll
        for (int r = 0; r < 2; ++r) k[r] = sigm_before_row(v[r]);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint32_t w = r4d_xor_lane_u32<16>(v[r]) + (lane >> 4);
            k[r] += (uint32_t)(w > v[r]) + sigm_above_ror(w, v[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r)
        if (lane < n[r] && k[r] < top_k) lds[r]->kx[k[r]] = sigm_v2u{ __float_as_uint(p[r]), ce[r] };
    sigm_lds_settle();
    sigm_v2u b[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) b[r] = lds[r]->kx[lane];

    float chosen[2], total[2] = { 0.0f, 0.0f };
    bool  mine[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        mine[r] = lane < n[r] && lane < top_k;
        /* a slot without an expert gets expert 0 */
        const float x0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x[r][0]), 0));
        chosen[r] = mine[r] ? __uint_as_float(b[r][0]) : sigm_exact(x0);
    }
    for (uint32_t j = 0; j < top_k; ++j)
#pragma unroll
        for (int r = 0; r < 2; ++r) total[r] += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(chosen[r]), (int)j));
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float mult = norm ? (route_scale / (total[r] + 1e-20f)) : route_scale;
        le[r] = -1;
        if (lane < top_k) {
            const size_t  slot = (size_t)m[r] * top_k + lane;
            const uint32_t e = mine[r] ? b[r][1] : 0u;
            const int32_t l = (int32_t)e - base;
            const bool here = mine[r] && l >= 0 && l < (int32_t)n_local;
            ids[slot]  = (int32_t)e;
            ew[slot]   = chosen[r] * mult;
            sl_e[slot] = here ? (int32_t)((uint32_t)l | (m[r] << 16)) : -1;
            if (here) le[r] = l;
        }
    }
    return true;
}
