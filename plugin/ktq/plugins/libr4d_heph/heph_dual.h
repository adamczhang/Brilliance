// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* heph_dual.h -- the scaled sums of a WMMA fragment, two a cycle. The build keeps the compiler from forming dual instructions (VOPD), so the pairs are written here, where the registers meet the encoding's rules by
 * themselves: registers r and r + 1 of a tuple lie in different banks, and of two neighbouring destinations one is even and one is odd. */
#pragma once
#include "heph_decode.hip.h"

namespace {
typedef float dual8 __attribute__((ext_vector_type(8)));
typedef float dual4 __attribute__((ext_vector_type(4)));

/* The assembler's names for a tuple's registers: heph_first sets \n to the 8 of an operand printed as v[8:15]. The macros go away at the end of each statement. */
#define HEPH_DUAL_MACROS \
    ".macro heph_first n, reg\n.set \\n, 0\n.set .Lheph_go, 1\n.irpc c,\"\\reg\"\n.ifc \"\\c\",\":\"\n.set .Lheph_go, 0\n.endif\n.if .Lheph_go\n.irpc d,0123456789\n.ifc \"\\c\",\"\\d\"\n.set \\n, \\n * 10 + \\d\n.endif\n.endr\n.endif\n.endr\n.endm\n" \
    ".macro heph_pair i, a, j\nv_dual_fmac_f32 v[.Lheph_s+\\i], v[.Lheph_x+\\i], v[\\a+\\j] :: v_dual_fmac_f32 v[.Lheph_s+\\i+1], v[.Lheph_x+\\i+1], v[\\a+\\j+1]\n.endm\n"

/* sum[r] = fma(x[r], a[r], sum[r]) for r = 0 .. 7, a = lo then hi: four instructions, the same operation and rounding as fmaf */
__device__ __forceinline__ void dual_fma8(dual8& sum, dual8 x, dual4 lo, dual4 hi) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm(HEPH_DUAL_MACROS
        "heph_first .Lheph_s, %0\nheph_first .Lheph_x, %1\nheph_first .Lheph_l, %2\nheph_first .Lheph_h, %3\n"
        "s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_2)\n"      /* x comes from the WMMA right before: other waves issue meanwhile */
        "heph_pair 0, .Lheph_l, 0\nheph_pair 2, .Lheph_l, 2\nheph_pair 4, .Lheph_h, 0\nheph_pair 6, .Lheph_h, 2\n"
        ".purgem heph_pair\n.purgem heph_first"
        : "+v"(sum) : "v"(x), "v"(lo), "v"(hi));
#else
    for (int r = 0; r < 8; ++r) sum[r] = fmaf(x[r], r < 4 ? lo[r] : hi[r - 4], sum[r]);
#endif
}
/* f where c (the same in every lane), else g, as two ifs whose conditions the compiler does not see to be one. As an if / else it keeps the sums from before for g while f runs, and so updates copies: every
 * sum is moved there and back around each stage's products. */
template <class F, class G> __device__ __forceinline__ void in_place_either(bool c, F&& f, G&& g) {
    int other = uni((int)!c);
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(other));
#endif
    if (c) f();
    if (other) g();
}
}  // namespace
