// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* Pair the two heads of each 128-wide transform without a second output trip.
 * A wave exchanges its 64 bf16 outputs through one atomic cell.  The later wave
 * has both halves in registers and does the transform and quantizer itself; a
 * crossed exchange falls back to the counter path.  Cells and counters are
 * zero before and after every launch and live behind the pair counters. */
#pragma once

constexpr int kGdpMeetTok = 6;
__host__ __device__ __forceinline__ long long gdp_meet_cells(long long pairs) { return (pairs + 31) / 32 * 32; }
__host__ __device__ __forceinline__ long long gdp_meet_words(long long pairs) { return gdp_meet_cells(pairs) + pairs * kGdpMeetTok * 33; }

__device__ __forceinline__ uint32_t gdp_meet_swap(uint32_t* p, uint32_t v) {
#if defined(__HIP__)
    return __hip_atomic_exchange(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return __atomic_exchange_n(p, v, __ATOMIC_SEQ_CST);
#endif
}

/* A dead head pair has zero outputs and unit scales; only its even head writes. */
__device__ __forceinline__ void gdp_meet_dead(const NemoGdpFusedKarg k, int h, int b0, int len, int w, int waves, int lane) {
    if (h & 1) return;
    for (int t = b0 + w; t < b0 + len; t += waves) {
        *(uint32_t*)(k->oq + (int64_t)t * k->oqp + (int64_t)(h >> 1) * 128 + lane * 4) = 0u;
        if (lane == 0) k->os[(int64_t)t * k->osp + (h >> 1)] = 1.0f;
    }
}

/* One wave, all lanes: token ti of this one-chunk step and its packed outputs. */
template <bool DATA>
__device__ __forceinline__ void gdp_meet(const NemoGdpFusedKarg k, int h, int s, int t, int ti, int lane, uint32_t y) {
    const int half = k->H >> 1, p = h >> 1;
    const int64_t pairs = (int64_t)k->N * half, at = ((int64_t)s * half + p) * kGdpMeetTok + ti;
    uint32_t* const cells = k->pair_ctr + gdp_meet_cells(pairs);
    uint32_t other = 0u;
    bool have = false;
    if constexpr (DATA) {
        uint32_t* const cell = cells + at * 32 + lane;
        const uint32_t got = gdp_meet_swap(cell, ~(y == 0xffffffffu ? 0xfffffffeu : y));
        const uint32_t found = (uint32_t)__ballot(got != 0u);
        if (found == 0u) return;
        if (got != 0u) __hip_atomic_store(cell, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        other = ~got;
        have = found == 0xffffffffu;
    }
    if (!have) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        uint32_t* const ctr = cells + pairs * kGdpMeetTok * 32 + at;
        uint32_t before = 0u;
        if (lane == 0) {
            before = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (before != 0u) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        if (__builtin_amdgcn_readfirstlane((int)before) == 0) return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const uint16_t* const o = k->o + (int64_t)t * k->op + (int64_t)(h ^ 1) * 64 + lane * 2;
        if (k->o_aligned) other = *(const uint32_t*)o;
        else other = ldg_u16(o) | (ldg_u16(o + 1) << 16);
    }
    const uint32_t lo = (h & 1) ? other : y, hi = (h & 1) ? y : other;
    const float a0 = bf16w_lo(lo), a1 = bf16w_hi(lo), b0 = bf16w_lo(hi), b1 = bf16w_hi(hi);
    float u[2] = { a0 + b0, a1 + b1 }, v[2] = { a0 - b0, a1 - b1 };
    r4d_fwht_wave<64>(u, lane);
    r4d_fwht_wave<64>(v, lane);
    const float m = r4d_wave_max(fmaxf(fmaxf(fabsf(u[0]), fabsf(u[1])), fmaxf(fabsf(v[0]), fabsf(v[1]))));
    const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
    if (lane == 0) k->os[(int64_t)t * k->osp + p] = sc;
    const uint32_t q = q8_pack4<true>(u[0], u[1], v[0], v[1], 1.0f / sc);
    int8_t* const d = k->oq + (int64_t)t * k->oqp + (int64_t)p * 128 + lane * 2;
    if (k->o_aligned) {
        *(uint16_t*)d = (uint16_t)q;
        *(uint16_t*)(d + 64) = (uint16_t)(q >> 16);
    } else {
        d[0] = (int8_t)(q & 0xffu);
        d[1] = (int8_t)((q >> 8) & 0xffu);
        d[64] = (int8_t)((q >> 16) & 0xffu);
        d[65] = (int8_t)((q >> 24) & 0xffu);
    }
}
