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

/* The same transform of a block held by part of a wave: VPL contiguous values per lane and LPG
 * adjacent lanes (a power of two, HAD = VPL * LPG, lane-major from a lane multiple of LPG). */
template <int VPL, int LPG>
__device__ __forceinline__ void r4d_fwht_part(float* v, int lane) {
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
    if constexpr (LPG > 1)  r4d_fwht_xstage<VPL, 1>(v, lane);
    if constexpr (LPG > 2)  r4d_fwht_xstage<VPL, 2>(v, lane);
    if constexpr (LPG > 4)  r4d_fwht_xstage<VPL, 4>(v, lane);
    if constexpr (LPG > 8)  r4d_fwht_xstage<VPL, 8>(v, lane);
    if constexpr (LPG > 16) r4d_fwht_xstage<VPL, 16>(v, lane);
}

template <int NT>
__device__ __forceinline__ void r4d_fwht_tile(v8f* v, int lane) {
    static_assert(NT >= 1 && !(NT & (NT - 1)), "NT tiles is a power of two");
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if ((j & h) == 0) {
                    const float a = v[t][j], b = v[t][j + h];
                    v[t][j]     = a + b;
                    v[t + h][j] = a - b;
                }
#pragma unroll
    for (int t = 0; t < NT; ++t) r4d_fwht_xstage<8, 16>((float*)&v[t], lane);
#pragma unroll
    for (int h = 1; h < NT; h <<= 1)
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if ((t & h) == 0)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float a = v[t][j], b = v[t + h][j];
                    v[t][j]     = a + b;
                    v[t + h][j] = a - b;
                }
}
