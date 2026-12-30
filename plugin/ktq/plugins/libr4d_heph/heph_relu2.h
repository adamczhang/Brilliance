// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* heph_relu2.h -- up's clamped relu^2 from a table in LDS. The function takes a bf16 to a bf16, so it has few arguments: a job works out the 2,048 that matter once, with the same operations as before, beside its
 * first weights' trip, and then looks its outputs up. Everything the table does not hold takes the arithmetic, so the outputs are the same bit for bit. */
#pragma once
#include "heph_decode.hip.h"

namespace {
typedef unsigned short relu2_pair __attribute__((ext_vector_type(2)));
constexpr int kRelu2Codes = 2048;      /* 16 binades of bf16: codes lo .. lo + 2047, from limit x 2^-15 to just below 2 limit */

/* the arguments' first code; it and those below it read as 0 (entry 0) */
__device__ __forceinline__ int relu2_lo(float limit) { return max((int)(__float_as_uint(limit) >> 16) - (kRelu2Codes - 128), 0); }
/* Under a group whose largest output is this or more, what lies at or below code lo is 0 in E4M3: v <= V gives at most V^2, the scale is at least largest / 448, and all up to 2^-10 rounds to 0. 2^19 > 448 x 2^10. */
__device__ __forceinline__ float relu2_hides(int lo) { const float v = __uint_as_float((uint32_t)lo << 16); return fmaxf(v * v * 524288.0f, 1e-30f); }

/* 8 outputs a lane, 32 a group of 4 lanes: done(the group's scale, the lane's codes). False, for the whole wave and without done, where an argument lies past the table (NaN too), or below it in a group too
 * small to hide that. */
template <class F> __device__ __forceinline__ bool relu2_table(const hu4& in, const uint16_t* tab, int lo, float hides, F&& done) {
    relu2_pair x[4];
    const relu2_pair base = { (unsigned short)lo, (unsigned short)lo };
#pragma unroll
    for (int k = 0; k < 4; ++k) x[k] = __builtin_elementwise_sub_sat(__builtin_bit_cast(relu2_pair, (uint32_t)in[k]), base);
    const uint32_t top = __builtin_bit_cast(uint32_t, __builtin_elementwise_max(__builtin_elementwise_max(x[0], x[1]), __builtin_elementwise_max(x[2], x[3])));
    if (__builtin_amdgcn_ballot_w32(((top | top >> 16) & 0xffffu) >= (uint32_t)kRelu2Codes) != 0u) return false;      /* a power of two: the OR of two codes reaches it only if one does */
    uint32_t y[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t at = __builtin_bit_cast(uint32_t, x[k] + x[k]);      /* in bytes, both at once */
        y[2 * k] = *reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(tab) + (at & 0xffffu)); y[2 * k + 1] = *reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(tab) + (at >> 16));
    }
    uint32_t m = max(max(max(y[0], y[1]), max(y[2], y[3])), max(max(y[4], y[5]), max(y[6], y[7])));      /* none is negative: their order is that of the bits */
    m = max(m, r4d_xor_lane_u32<2>(m));
    m = max(m, r4d_xor_lane_u32<1>(m));
    const float am = __uint_as_float(m << 16);
    if (__builtin_amdgcn_ballot_w32(am < hides) != 0u) {
        int lost = 0;      /* an argument other than 0 that reads as entry 0 */
#pragma unroll
        for (int k = 0; k < 4; ++k) lost |= (int)(x[k][0] == 0) & (int)((in[k] & 0xffffu) != 0u) | (int)(x[k][1] == 0) & (int)(in[k] >> 16 != 0u);
        if (__builtin_amdgcn_ballot_w32((int)(am < hides) & lost) != 0u) return false;
    }
    const float sc = m != 0u ? ue8m0_ceil(am * (1.0f / 448.0f)) : 1.0f, inv = ue8m0_inv(sc);
    /* no clamp: 0 <= v <= am, and am / sc <= 448 */
    auto pack = [&](const uint32_t* v) {
        const int p = __builtin_amdgcn_cvt_pk_fp8_f32(__uint_as_float(v[0] << 16) * inv, __uint_as_float(v[1] << 16) * inv, 0, false);
        return (uint32_t)__builtin_amdgcn_cvt_pk_fp8_f32(__uint_as_float(v[2] << 16) * inv, __uint_as_float(v[3] << 16) * inv, p, true);
    };
    done(sc, uint2{ pack(y), pack(y + 4) });
    return true;
}
}  // namespace
