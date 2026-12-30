// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* r4d_gdp_window.h: the convolution's window a channel at a time. A channel's rows lie side by side (16 bf16, 32 bytes), its neighbour's 32 bytes on, so a load or store of ONE bf16 a lane touches a cache line a lane.
 * A step reads three rows of 8,448 channels a user and writes two more than it has: with one bf16 an instruction that was 12 loads and 4 (2 + rows) stores a key and wave. Here a channel's three rows come with
 * one load of 8 bytes, and all it stores leaves in one to three stores (16, 8, 4, 2 bytes). For windows without gaps (cs2 1) of 8 rows or more; the same bytes are written, none behind them.
 * Included by r4d_gdp_update_rsplit.hip, inside its namespace. */

typedef uint2 gdp_u32x2_a2 __attribute__((aligned(2)));
typedef r4d_u32x4 gdp_u32x4_a2 __attribute__((aligned(2)));

/* where the 8 bytes with rows coff .. coff + 2 start: never past the channel's end */
__device__ __forceinline__ int gdp_win_from(int coff, int cslen) { return min(coff, cslen - 4); }

/* a channel's rows coff .. coff + 2 to the front of its 8 bytes */
__device__ __forceinline__ uint2 gdp_win_front(uint2 v, int coff, int cslen) {
    gdp_arrive(v);
    const uint64_t u = (((uint64_t)v.y << 32) | v.x) >> (16 * (coff - gdp_win_from(coff, cslen)));
    return make_uint2((uint32_t)u, (uint32_t)(u >> 32));
}
__device__ __forceinline__ uint32_t gdp_lo_lo(uint32_t a, uint32_t b) { return __builtin_amdgcn_perm(b, a, 0x05040100u); }
__device__ __forceinline__ uint32_t gdp_hi_hi(uint32_t a, uint32_t b) { return __builtin_amdgcn_perm(b, a, 0x07060302u); }

/* rows a, b, .. of two channels in a word each (low half: the first channel) -> n of them of ONE channel (HI: the second) to p; n is the same in every lane, at most 8 */
template <bool HI, int R>
__device__ __forceinline__ void gdp_win_put(uint16_t* p, const uint32_t (&row)[R], int n) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t a = row[min(2 * i, R - 1)], b = row[min(2 * i + 1, R - 1)];
        w[i] = HI ? gdp_hi_hi(a, b) : gdp_lo_lo(a, b);
    }
    if (n >= 8) { *(gdp_u32x4_a2*)p = (r4d_u32x4){ w[0], w[1], w[2], w[3] }; return; }
    if (n & 4) *(gdp_u32x2_a2*)p = make_uint2(w[0], w[1]);
    if (n & 2) *(gdp_u32_a2*)(p + (n & 4)) = (n & 4) ? w[2] : w[0];
    if (n & 1) p[n & 6] = (uint16_t)((n & 4) ? ((n & 2) ? w[3] : w[2]) : ((n & 2) ? w[1] : w[0]));
}
