// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance kernels/libr4d, modified for KTQ.
// r4d_fwht.h -- wave-local fast Walsh-Hadamard transform in registers without LDS or barriers.
//
// Mapping: one wave32 holds a HAD-wide block with VPL = HAD / 32 contiguous values per lane,
// so lane l holds indices l * VPL .. l * VPL + VPL - 1. Cross-lane stages use DPP xor exchanges
// (masks 1, 2, 4, 8, 16). The transform is unnormalized; the caller folds 1 / sqrt(HAD) into the
// paired weight scale.
#pragma once
#include <hip/hip_runtime.h>
#include "r4d_common.h"

template <int VPL, int MASK>
__device__ __forceinline__ void r4d_fwht_xstage(float* v, int lane) {
    const unsigned int sm = (lane & MASK) ? 0x80000000u : 0u;
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const float o = r4d_xor_lane<MASK>(v[j]);
        v[j] = __int_as_float(__float_as_int(v[j]) ^ sm) + o;
    }
}

/* Unnormalized in-register FWHT of a HAD-wide block held VPL = HAD / 32 values per lane. */
template <int HAD>
__device__ __forceinline__ void r4d_fwht_wave(float* v, int lane) {
    static_assert(HAD >= 32 && (HAD & (HAD - 1)) == 0, "HAD must be a power of two >= 32");
    constexpr int VPL = HAD / 32;
#pragma unroll
    for (int h = 1; h < VPL; h <<= 1) {
#pragma unroll
        for (int j = 0; j < VPL; ++j) {
            if ((j & h) == 0) {
                const float a = v[j], b = v[j + h];
                v[j]     = a + b;
                v[j + h] = a - b;
            }
        }
    }
    r4d_fwht_xstage<VPL, 1>(v, lane);
    r4d_fwht_xstage<VPL, 2>(v, lane);
    r4d_fwht_xstage<VPL, 4>(v, lane);
    r4d_fwht_xstage<VPL, 8>(v, lane);
    r4d_fwht_xstage<VPL, 16>(v, lane);
}
