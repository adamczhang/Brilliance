// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* heph_share.h -- the eight waves of a workgroup finish together: each begins with its own part of the launch's work, and one that is done takes units from the end of the part with the most left.
 * Work is counted in units (32 columns of a live expert), the live experts one after another. A part is [lo, lo + len); one word holds how many units have gone from its front (low half, to its owner) and from its end
 * (high half, to others), so one atomic add is a claim: what it returns says which units, if any, the claim still found. Nobody waits for anybody. A half never overflows: a part has far below 2^13 units, and others
 * only ask where they have just seen two units or more. */
#pragma once
#include "heph_decode.hip.h"

namespace {
struct Parts { int lo[8], len[8]; uint32_t gone[8]; };
struct Share {
    Parts& p; int me, lo, len;
    bool own = true;      /* my part may have units left */
    __device__ __forceinline__ Share(Parts& parts, int wave8, int from, int to) : p(parts), me(wave8), lo(from), len(max(to - from, 0)) {
        if (((int)threadIdx.x & 31) == 0) { p.lo[me] = lo; p.len[me] = len; p.gone[me] = 0; }
        lds_barrier();
    }
    __device__ __forceinline__ static int left(int n, int g) { return n - (g & 0xffff) - (int)((uint32_t)g >> 16); }
    __device__ __forceinline__ int add(int part, int v) {
        uint32_t g = 0;
        if (((int)threadIdx.x & 31) == 0) g = __hip_atomic_fetch_add(&p.gone[part], (uint32_t)v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        return uni((int)g);
    }
    /* up to n more units of my part, next to those I took before; at: the first of them */
    __device__ __forceinline__ int take(int n, int& at) {
        const int g = add(me, n), got = min(n, max(left(len, g), 0));
        at = lo + (g & 0xffff);
        if (got < n) own = false;
        return got;
    }
    /* a quarter of the fullest part, from its end: its owner is still busy with the rest when I am done */
    __device__ __forceinline__ int help(int& at) {
        const int k = (int)threadIdx.x & 7, l = left(p.len[k], (int)__hip_atomic_load(&p.gone[k], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP)), most = uni((int)r4d_wave_max((float)max(l, 0)));
        if (most < 2) return 0;
        const int v = uni(__builtin_ctz((uint32_t)__ballot(l == most))) & 7, n = (most + 2) >> 2, g = add(v, n << 16), got = min(n, max(left(uni(p.len[v]), g), 0));
        at = uni(p.lo[v]) + uni(p.len[v]) - (int)((uint32_t)g >> 16) - got;
        return got;
    }
};
}  // namespace
