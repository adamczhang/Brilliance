// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
// Shared device helpers for 16x16x16 FP8/INT8 WMMA (r4d_dsa.hip) and E4M3 decode
// (r4d_quant_act_fp8.hip) on RDNA 4 (gfx1201).
#pragma once
#include "r4d_common.h"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace r4d_fp8 {

typedef int   i2v __attribute__((ext_vector_type(2)));   // fp8/i8 A or B, 2 VGPRs
typedef float f8v __attribute__((ext_vector_type(8)));   // f32 accumulator, 8 VGPRs
typedef int   i8v __attribute__((ext_vector_type(8)));   // i32 accumulator, 8 VGPRs

__device__ __forceinline__ f8v mma(i2v a, i2v b, f8v c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

template <bool I8>
__device__ __forceinline__ f8v mma8(i2v a, i2v b, f8v c) {
    if constexpr (I8)
        return __builtin_bit_cast(f8v, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                                           true, a, true, b, __builtin_bit_cast(i8v, c), false));
    else
        return mma(a, b, c);
}

template <bool I8>
__device__ __forceinline__ float acc_val(float x) {
    if constexpr (I8) return (float)__builtin_bit_cast(int, x);
    else return x;
}

__device__ __forceinline__ uint32_t frag_c (uint32_t lane) { return lane & 15u; }
__device__ __forceinline__ uint32_t frag_k0(uint32_t lane) { return (lane >> 4) * 8u; }

__device__ __forceinline__ f8v acc_zero() {
    f8v z;
#pragma unroll
    for (int j = 0; j < 8; ++j) z[j] = 0.0f;
    return z;
}

// E4M3 -> f32: hardware v_cvt_f32_fp8 with exact subnormal-preserving software fallback.
__device__ __forceinline__ float e4m3(uint32_t b) {
#if __has_builtin(__builtin_amdgcn_cvt_f32_fp8)
    return __builtin_amdgcn_cvt_f32_fp8(b, 0);
#else
    const uint32_t sign = (b & 0x80u) << 24;
    const uint32_t ex   = (b >> 3) & 0x0Fu;
    const uint32_t mn   = b & 0x07u;
    const float nrm = __uint_as_float(((ex + 120u) << 23) | (mn << 20));
    const float sub = (float)mn * (1.0f / 512.0f);
    return __uint_as_float(__float_as_uint(ex ? nrm : sub) | sign);
#endif
}

template <uint32_t FK>
__device__ __forceinline__ constexpr uint32_t lds_pitch() { return FK + 8u; }

template <uint32_t FK>
__device__ __forceinline__ i2v frag(const uint8_t* __restrict__ lds, uint32_t row0, uint32_t k0,
                                    uint32_t lane) {
    const uint32_t row = row0 + frag_c(lane);
    const uint32_t k = k0 + frag_k0(lane);
    const uint2 v = *(const uint2*)(lds + (size_t)row * lds_pitch<FK>() + k);
    i2v f;
    f[0] = (int)v.x;
    f[1] = (int)v.y;
    return f;
}

}  // namespace r4d_fp8
