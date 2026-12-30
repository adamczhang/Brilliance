// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* heph_row_loops.h -- the loops for one to four rows of an expert with one loop less, for the instruction cache: two compute units share 32 KB, and the card fetches at most the first 255 lines of 128 bytes of a kernel
 * ahead. Three rows run in the loop for four, whose last row then has no source, repeats a row's reads and is not written. */
#pragma once
#include "heph_decode.hip.h"

namespace {
/* f(NR, have) for n = have rows in the loop for NR. The compiler lays the loops out from the last test to the first: the most frequent one, one row, lies next to the kernel's start. */
template <class F> __device__ __forceinline__ void with_rows_124(int n, F&& f) {
    if (n >= 3) { f(Int<4>{}, n); return; }
    if (n == 2) { f(Int<2>{}, 2); return; }
    f(Int<1>{}, 1);
}
}  // namespace
