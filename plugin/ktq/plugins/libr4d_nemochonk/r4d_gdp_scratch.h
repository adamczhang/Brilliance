// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* r4d_gdp_scratch.h: the split-V recurrence's scratch (r4d_gdp_update_rsplit.hip): its layout, its size, and which form a launch takes.
 *
 * The scratch is an argument of the launch and no operand, so radiance knows nothing of it: a recorded pass replays the address it had. It therefore has its final size when the op is set up and never moves. A
 * launch that would need more takes a form that needs less (gdp_vs_form), never a larger buffer. */
#pragma once

#if defined(__HIP__) || defined(__HIPCC__)
#define GDP_HD __host__ __device__ __forceinline__
#else
#define GDP_HD static inline
#endif

/* Cooperative split-V scratch layout (all offsets 16 B aligned), th = rows x heads, nh = sequences x heads:
 *   [0 .. th*64)                           float    vs_u[T][H][64]
 *   [off_ab .. off_ab + th*40)             float    ab_part[T][H][5][8]
 *   [off_kq .. off_kq + th*320)            uint16_t kq_g[T][H][5][128]
 *   [off_r .. off_r + align4(th*5))        float    r_g[T][H][5]
 *   [off_hist .. off_hist + nh*960)        uint16_t qk_hist_g[N*H][3][5][128]
 * The plain split form uses vs_u alone. */
constexpr int kVsCoopMaxV = 5;      /* a query and up to four keys */

GDP_HD long long gdp_vs_coop_off_ab(long long th) { return th * 64LL; }
GDP_HD long long gdp_vs_coop_off_kq(long long th) { return th * (64LL + (long long)kVsCoopMaxV * 8LL); }
GDP_HD long long gdp_vs_coop_off_r(long long th) { return th * (64LL + (long long)kVsCoopMaxV * (8LL + 64LL)); }
GDP_HD long long gdp_vs_coop_off_hist(long long th) {
    return gdp_vs_coop_off_r(th) + ((th * (long long)kVsCoopMaxV + 3LL) & ~3LL);
}
GDP_HD long long gdp_vs_coop_total_floats(long long th, long long nh) {
    return gdp_vs_coop_off_hist(th) + nh * (3LL * (long long)kVsCoopMaxV * 64LL);
}
GDP_HD long long gdp_vs_plain_floats(long long th) { return th * 64LL; }

/* The split into slices of V, by default: up to so many rows, and heads times sequences. */
constexpr long long kVsMaxRows = 48, kVsMaxHeads8 = 16, kVsMaxHeads4 = 32;
static inline int gdp_vs_auto(long long T, long long nh) {
    if (T > kVsMaxRows || nh > kVsMaxHeads4) return 1;
    return nh <= kVsMaxHeads8 ? 8 : 4;
}
/* Floats for an op of H heads: the cooperative form at every step gdp_vs_auto splits. H <= 0: not known. */
static inline long long gdp_vs_scratch_floats(long long H) {
    if (H <= 0) H = kVsMaxHeads4;
    if (H > kVsMaxHeads4) return 64;      /* never split by default */
    return gdp_vs_coop_total_floats(kVsMaxRows * H, kVsMaxHeads4 / H * H);
}
/* What a launch of T rows runs in a scratch of `cap` floats. In: the split asked for and whether the cooperative form is; out: what fits (vs 1: not split). */
static inline void gdp_vs_form(long long T, long long N, long long H, long long cap, int* vs, bool* coop) {
    if (*vs > 1 && *coop && gdp_vs_coop_total_floats(T * H, N * H) > cap) *coop = false;
    if (*vs > 1 && !*coop && gdp_vs_plain_floats(T * H) > cap) *vs = 1;
}
