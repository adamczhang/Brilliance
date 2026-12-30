// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
// Shared device-side helpers for libr4d_hy4flash on RDNA 4 (gfx1201).
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

typedef short v8s __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float r4d_pick(bool c, float x, float y) { return c ? x : y; }

__device__ __forceinline__ v8s load_tr_b128(const void* p) {
    return __builtin_amdgcn_global_load_tr_b128_v8i16(
        (__attribute__((address_space(1))) v8s*)const_cast<void*>(p));
}

// f32 -> bf16, round-to-nearest-even, in software: gfx1201 has no v_cvt_pk_bf16_f32.
__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// And back: a shift, since every bf16 is exactly a float.
__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __builtin_bit_cast(float, (uint32_t)h << 16);
}

// f32 -> bf16 rounded to nearest even, as the high half of a word whose low half is not zero.
__device__ __forceinline__ uint32_t bf16_hi_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    return u + 0x7fffu + ((u >> 16) & 1u);
}

// Rounds as (__hip_bfloat16)f does: a NaN stays NaN, quieted; everything else rounds to nearest
// even. Kept in whole 32-bit registers for uniform LLVM 22/24 codegen.
__device__ __forceinline__ uint32_t bf16_hi_rne_nan(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t r = u + 0x7fffu + ((u >> 16) & 1u), q = u | 0x400000u;
    return f != f ? q : r;
}

// Two such words as one bf16 pair, `lo`'s high half in the low half: one byte permute.
__device__ __forceinline__ uint32_t bf16_pack_hi(uint32_t lo, uint32_t hi) {
    return __builtin_amdgcn_perm(hi, lo, 0x07060302u);
}

// Two floats as a bf16 pair (`lo` in the low half), rounded as f32_to_bf16 rounds.
__device__ __forceinline__ uint32_t bf16x2_rne(float lo, float hi) {
    return bf16_pack_hi(bf16_hi_rne(lo), bf16_hi_rne(hi));
}

// Two floats as a bf16 pair, rounded as (__hip_bfloat16) rounds.
__device__ __forceinline__ uint32_t bf16x2_rne_nan(float lo, float hi) {
    return bf16_pack_hi(bf16_hi_rne_nan(lo), bf16_hi_rne_nan(hi));
}

// A bf16 pair word's two values as floats: a shift and a mask, no conversion.
__device__ __forceinline__ float bf16w_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16w_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// `lane ^ N` without the LDS pipe: DPP16 ROW_XMASK for N < 16 and v_permlanex16 for N = 16.
// Requires all 32 lanes of the wave to be active.
template <int N>
__device__ __forceinline__ uint32_t r4d_xor_lane_u32(uint32_t v) {
    static_assert(N >= 1 && N <= 16 && (N & (N - 1)) == 0, "a lane xor within the wave");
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

template <int N>
__device__ __forceinline__ unsigned long long r4d_xor_lane_u64(unsigned long long v) {
    const uint32_t lo = r4d_xor_lane_u32<N>((uint32_t)v);
    const uint32_t hi = r4d_xor_lane_u32<N>((uint32_t)(v >> 32));
    return ((unsigned long long)hi << 32) | lo;
}

__device__ __forceinline__ float swap16(float x) { return r4d_xor_lane<16>(x); }

template <int CTRL>
__device__ __forceinline__ float r4d_dpp_xor_add(float v) {
    return v + __builtin_bit_cast(float,
        __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), CTRL, 0xF, 0xF, true));
}

__device__ __forceinline__ float r4d_wave_sum(float v) {
    v += swap16(v);                        /* xor 16 -- crosses the two rows of sixteen */
    v = r4d_dpp_xor_add<0x168>(v);         /* xor  8 -- row_xmask from here down */
    v = r4d_dpp_xor_add<0x164>(v);         /* xor  4 */
    v = r4d_dpp_xor_add<0x162>(v);         /* xor  2 */
    v = r4d_dpp_xor_add<0x161>(v);         /* xor  1 */
    return v;
}

template <int W>
__device__ __forceinline__ float r4d_xor_sum(float v) {
    static_assert(W >= 1 && W <= 32 && (W & (W - 1)) == 0, "a power-of-two group within the wave");
    if constexpr (W >= 32) v += r4d_xor_lane<16>(v);
    if constexpr (W >= 16) v += r4d_xor_lane<8>(v);
    if constexpr (W >= 8)  v += r4d_xor_lane<4>(v);
    if constexpr (W >= 4)  v += r4d_xor_lane<2>(v);
    if constexpr (W >= 2)  v += r4d_xor_lane<1>(v);
    return v;
}

template <int W>
__device__ __forceinline__ float r4d_xor_max(float v) {
    static_assert(W >= 1 && W <= 32 && (W & (W - 1)) == 0, "a power-of-two group within the wave");
    if constexpr (W >= 32) v = fmaxf(v, r4d_xor_lane<16>(v));
    if constexpr (W >= 16) v = fmaxf(v, r4d_xor_lane<8>(v));
    if constexpr (W >= 8)  v = fmaxf(v, r4d_xor_lane<4>(v));
    if constexpr (W >= 4)  v = fmaxf(v, r4d_xor_lane<2>(v));
    if constexpr (W >= 2)  v = fmaxf(v, r4d_xor_lane<1>(v));
    return v;
}

__device__ __forceinline__ float r4d_wave_max(float v) { return r4d_xor_max<32>(v); }

/* Inclusive wave32 prefix and suffix sums in registers using DPP row shifts. */
__device__ __forceinline__ uint32_t r4d_wave_prefix_u32(uint32_t x, int lane) {
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x111, 0xF, 0xF, true);   /* row_shr:1 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x112, 0xF, 0xF, true);   /* row_shr:2 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x114, 0xF, 0xF, true);   /* row_shr:4 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x118, 0xF, 0xF, true);   /* row_shr:8 */
    const uint32_t lo = (uint32_t)__builtin_amdgcn_readlane((int)x, 15);
    return lane >= 16 ? x + lo : x;
}

__device__ __forceinline__ uint32_t r4d_wave_suffix_u32(uint32_t x, int lane) {
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x101, 0xF, 0xF, true);   /* row_shl:1 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x102, 0xF, 0xF, true);   /* row_shl:2 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x104, 0xF, 0xF, true);   /* row_shl:4 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x108, 0xF, 0xF, true);   /* row_shl:8 */
    const uint32_t hi = (uint32_t)__builtin_amdgcn_readlane((int)x, 16);
    return lane < 16 ? x + hi : x;
}

// Workgroup barrier scoped to LDS only, avoiding gfx12 global_inv L0/L1 invalidates.
__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Canonical 256-lane sum-of-squares partition matching stock libr4d rmsnorm.
constexpr uint32_t kR4dSumLanes = 256;

template <typename T, typename F>
__device__ __forceinline__ float r4d_lanes_sumsq(const T* row, uint32_t n, F f) {
    float ss = 0.0f;
    if (threadIdx.x >= kR4dSumLanes) return ss;
    uint32_t i = threadIdx.x;
    for (; i + 7 * kR4dSumLanes < n; i += 8 * kR4dSumLanes) {
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = f(row[i + k * kR4dSumLanes]);
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
    }
    for (; i < n; i += kR4dSumLanes) { const float v = f(row[i]); ss += v * v; }
    return ss;
}

// Padding / cliff helpers and streamed KV slot claim.

// Streamed KV store claim: claim the block's identity slot on its first row.
__device__ __forceinline__ bool r4d_kv_stream_first(const int32_t* __restrict__ slot,
                                                    uint32_t tok, int32_t s, uint32_t off) {
    return off == 0u || (tok >= off && slot[tok - off] == s - (int32_t)off);
}

__device__ __forceinline__ int32_t r4d_kv_stream_claim(int32_t* __restrict__ res,
                                                       int32_t* __restrict__ slot_block,
                                                       uint32_t blk, uint32_t slots, int32_t rs,
                                                       bool first) {
    if (!slot_block || !first || (rs >= 0 && (uint32_t)rs < slots) || blk >= slots) return rs;
    const int32_t own = atomicCAS(&slot_block[blk], -1, (int32_t)blk);
    if (own != -1 && own != (int32_t)blk) return rs;
    const int32_t r = atomicCAS(&res[blk], -1, (int32_t)blk);
    if (r == -1 || r == (int32_t)blk) return (int32_t)blk;
    if (own == -1) atomicCAS(&slot_block[blk], (int32_t)blk, -1);
    return r;
}

// Pad row grids out of the R9700 (64 CUs x 2 SIMDs x 16 = 2048 waves) full-card residency cliff.
constexpr uint32_t kR4dCliffWaves  = 2048;
constexpr uint32_t kR4dCliffWindow = 32;
__host__ __device__ __forceinline__ uint32_t r4d_cliff_rows(uint32_t rows, uint32_t per_row,
                                                            uint32_t waves) {
    if ((uint64_t)per_row * waves % kR4dCliffWaves == 0) return rows;
    uint32_t r = rows;
    for (int i = 0; i < 64; ++i, ++r) {
        const uint64_t w = (uint64_t)r * per_row * waves % kR4dCliffWaves;
        if (w != 0 && w <= kR4dCliffWaves - kR4dCliffWindow) return r;
    }
    return rows;
}
