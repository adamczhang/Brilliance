// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_common.h -- shared RDNA 4 (gfx1201) device helpers for libr4d_museglimmer. */
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

/* f32 <-> bf16 helpers matching stock libr4d / libgeneric bit-for-bit. */
__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float((uint32_t)h << 16);
}

__device__ __forceinline__ float bf16w_lo(uint32_t w) {
    return __uint_as_float(w << 16);
}

__device__ __forceinline__ float bf16w_hi(uint32_t w) {
    return __uint_as_float(w & 0xffff0000u);
}

/* f32 -> bf16 RTNE keeping NaNs quieted, in the high 16 bits of a 32-bit word. */
__device__ __forceinline__ uint32_t bf16_hi_rne_nan(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
    const uint32_t q = u | 0x400000u;
    return f != f ? q : r;
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}

__device__ __forceinline__ uint32_t bf16_pack_hi(uint32_t lo, uint32_t hi) {
    return __builtin_amdgcn_perm(hi, lo, 0x07060302u);
}

__device__ __forceinline__ uint32_t bf16x2_rne_nan(float lo, float hi) {
    return bf16_pack_hi(bf16_hi_rne_nan(lo), bf16_hi_rne_nan(hi));
}

/* Software f32 -> E4M3-fn matching stock libgeneric gen_f32_to_e4m3 bit-for-bit. */
__device__ __forceinline__ uint32_t muse_f32_to_e4m3(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    const uint32_t s = (u >> 24) & 0x80u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return s | 0x7fu;
    if (a >= 0x43e00000u) return s | 0x7eu;
    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -10) return s;
    if (e < -6) {
        const int sh = -6 - e + 20;
        m |= 0x800000u;
        const uint32_t lo = m & ((1u << sh) - 1u);
        uint32_t q = m >> sh;
        const uint32_t half = 1u << (sh - 1);
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return s | q;
    }
    uint32_t q = m >> 20;
    const uint32_t lo = m & 0xfffffu;
    if (lo > 0x80000u || (lo == 0x80000u && (q & 1u))) ++q;
    int ee = e + 7;
    if (q == 0x8u) { q = 0; ++ee; }
    if (ee > 15 || (ee == 15 && q >= 7u)) return s | 0x7eu;
    return s | ((uint32_t)ee << 3) | q;
}

/* Exchange lane ^ N without the LDS crossbar (row_xmask DPP16 for N < 16, v_permlanex16 for 16).
 * Requires all 32 lanes active (EXEC == 0xFFFFFFFF). */
template <int N>
__device__ __forceinline__ uint32_t r4d_xor_lane_u32(uint32_t v) {
    static_assert(N >= 1 && N <= 16 && (N & (N - 1)) == 0, "lane xor within wave32");
    if constexpr (N < 16)
        return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x160 | N, 0xf, 0xf, true);
    else
        return (uint32_t)__builtin_amdgcn_permlanex16((int)v, (int)v, 0x76543210u, 0xFEDCBA98u,
                                                      false, false);
}

template <int N>
__device__ __forceinline__ float r4d_xor_lane(float v) {
    return __uint_as_float(r4d_xor_lane_u32<N>(__float_as_uint(v)));
}

/* Wave32 butterfly reductions matching stock libr4d wave reduction order (16, 8, 4, 2, 1). */
__device__ __forceinline__ float r4d_wave_sum(float v) {
    v += r4d_xor_lane<16>(v);
    v += r4d_xor_lane<8>(v);
    v += r4d_xor_lane<4>(v);
    v += r4d_xor_lane<2>(v);
    v += r4d_xor_lane<1>(v);
    return v;
}

__device__ __forceinline__ float r4d_wave_max(float v) {
    v = fmaxf(v, r4d_xor_lane<16>(v));
    v = fmaxf(v, r4d_xor_lane<8>(v));
    v = fmaxf(v, r4d_xor_lane<4>(v));
    v = fmaxf(v, r4d_xor_lane<2>(v));
    v = fmaxf(v, r4d_xor_lane<1>(v));
    return v;
}

/* Workgroup barrier scoped to LDS only, avoiding gfx12 global_inv L0/L1 invalidates. */
__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

/* Pad grid rows past the gfx1201 2048-wave cliff when needed. */
static inline uint32_t r4d_cliff_rows(uint32_t rows, uint32_t blocks_per_row,
                                      uint32_t waves_per_block) {
    const uint64_t waves = (uint64_t)rows * blocks_per_row * waves_per_block;
    if (waves <= 2048ull || waves > 2200ull) return rows;
    const uint64_t step = (uint64_t)blocks_per_row * waves_per_block;
    return (uint32_t)((2208ull + step - 1ull) / step);
}
