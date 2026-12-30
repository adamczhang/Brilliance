// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* heph_turned.h -- prefill products with the weights as WMMA's first operand. The product then comes out transposed: a lane holds one ROW of the job (lane & 15) and, in its eight registers, eight neighbouring
 * COLUMNS (from (lane >> 4) * 8 on). So a row's activation scale is one register a lane, which the lane loads itself, instead of eight registers read from LDS; and a lane ends a column block with
 * eight neighbouring outputs of one row, which is what memory wants: no turn, no trip through LDS, no barrier. The sums are the same, term by term. */
#pragma once
#include "heph_decode.hip.h"
#include "heph_dual.h"
#include "heph_relu2.h"

namespace {
/* sum[r] = fma(x[r], s, sum[r]) for r = 0 .. 7, as dual_fma8. Both halves of a dual instruction read the one register s, which gfx12 allows (its assembler too; two different registers of one bank it refuses). */
__device__ __forceinline__ void dual_fma8(dual8& sum, dual8 x, float s) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm(HEPH_DUAL_MACROS
        ".macro heph_one i, a\nv_dual_fmac_f32 v[.Lheph_s+\\i], v[.Lheph_x+\\i], \\a :: v_dual_fmac_f32 v[.Lheph_s+\\i+1], v[.Lheph_x+\\i+1], \\a\n.endm\n"
        "heph_first .Lheph_s, %0\nheph_first .Lheph_x, %1\n"
        "s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_2)\n"
        "heph_one 0, %2\nheph_one 2, %2\nheph_one 4, %2\nheph_one 6, %2\n"
        ".purgem heph_one\n.purgem heph_pair\n.purgem heph_first"
        : "+v"(sum) : "v"(x), "v"(s));
#else
    for (int r = 0; r < 8; ++r) sum[r] = fmaf(x[r], s, sum[r]);
#endif
}

/* relu2_table (heph_relu2.h) for a group of 32 columns that lies 16 in a lane (two runs of eight: in0, in1) and 16 in lane ^ 16. False, for the whole wave, where the table does not do. */
__device__ __forceinline__ bool relu2_table_turned(const hu4& in0, const hu4& in1, const uint16_t* tab, int lo, float hides, float& sc, uint2 (&q)[2]) {
    const relu2_pair base = { (unsigned short)lo, (unsigned short)lo };
    relu2_pair x[8], t = { 0, 0 };
#pragma unroll
    for (int k = 0; k < 8; ++k) { x[k] = __builtin_elementwise_sub_sat(__builtin_bit_cast(relu2_pair, (uint32_t)(k < 4 ? in0 : in1)[k & 3]), base); t = __builtin_elementwise_max(t, x[k]); }
    const uint32_t top = __builtin_bit_cast(uint32_t, t);
    if (__builtin_amdgcn_ballot_w32(((top | top >> 16) & 0xffffu) >= (uint32_t)kRelu2Codes) != 0u) return false;
    uint32_t y[16], m = 0u;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t at = __builtin_bit_cast(uint32_t, x[k] + x[k]);      /* in bytes, both at once */
        y[2 * k] = *reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(tab) + (at & 0xffffu)); y[2 * k + 1] = *reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(tab) + (at >> 16));
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) m = max(max(m, y[2 * k]), y[2 * k + 1]);
    m = max(m, r4d_xor_lane_u32<16>(m));
    const float am = __uint_as_float(m << 16);
    if (__builtin_amdgcn_ballot_w32(am < hides) != 0u) {
        int lost = 0;      /* an argument other than 0 that reads as entry 0 */
#pragma unroll
        for (int k = 0; k < 8; ++k) { const uint32_t v = (k < 4 ? in0 : in1)[k & 3]; lost |= (int)(x[k][0] == 0) & (int)((v & 0xffffu) != 0u) | (int)(x[k][1] == 0) & (int)(v >> 16 != 0u); }
        if (__builtin_amdgcn_ballot_w32((int)(am < hides) & lost) != 0u) return false;
    }
    sc = m != 0u ? ue8m0_ceil(am * (1.0f / 448.0f)) : 1.0f;
    const float inv = ue8m0_inv(sc);
    auto pack = [&](const uint32_t* v) {
        const int p = __builtin_amdgcn_cvt_pk_fp8_f32(__uint_as_float(v[0] << 16) * inv, __uint_as_float(v[1] << 16) * inv, 0, false);
        return (uint32_t)__builtin_amdgcn_cvt_pk_fp8_f32(__uint_as_float(v[2] << 16) * inv, __uint_as_float(v[3] << 16) * inv, p, true);
    };
    q[0] = uint2{ pack(y), pack(y + 4) }; q[1] = uint2{ pack(y + 8), pack(y + 12) };
    return true;
}
}  // namespace
