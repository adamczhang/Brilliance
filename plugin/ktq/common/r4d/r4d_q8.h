// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance kernels/libr4d, modified for KTQ.
// r4d_q8.h -- block-scaled 8-bit activation quantizers (E4M3 FP8 and int8) for HyperConn reads.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include "r4d_common.h"
#include "r4d_fwht.h"

template <bool I8>
__device__ __forceinline__ constexpr float q8_top() {
    return I8 ? 127.0f : 448.0f;
}

template <bool I8>
__device__ __forceinline__ uint32_t q8_pack4(float a, float b, float c, float d, float inv) {
    if constexpr (I8) {
        const int ia = (int)rintf(fminf(fmaxf(a * inv, -127.0f), 127.0f));
        const int ib = (int)rintf(fminf(fmaxf(b * inv, -127.0f), 127.0f));
        const int ic = (int)rintf(fminf(fmaxf(c * inv, -127.0f), 127.0f));
        const int id = (int)rintf(fminf(fmaxf(d * inv, -127.0f), 127.0f));
        return ((uint32_t)ia & 0xFFu) | (((uint32_t)ib & 0xFFu) << 8) |
               (((uint32_t)ic & 0xFFu) << 16) | (((uint32_t)id & 0xFFu) << 24);
    } else {
        int pk = 0;
        pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(a * inv, -448.0f), 448.0f),
                                             fminf(fmaxf(b * inv, -448.0f), 448.0f), pk, false);
        pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(c * inv, -448.0f), 448.0f),
                                             fminf(fmaxf(d * inv, -448.0f), 448.0f), pk, true);
        return (uint32_t)pk;
    }
}

// 128-wide Hadamard followed by per-(row, 128) symmetric int8 quantization over a bf16 row staged
// in LDS. The caller publishes `row` behind a barrier first.
template <uint32_t THR>
__device__ __forceinline__ void q8_row_had_i8g(const uint16_t* row, signed char* __restrict__ q,
                                               float* __restrict__ s, uint32_t n) {
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
    for (uint32_t kb = wave; kb < n / 128u; kb += THR / 32u) {
        const uint32_t c0 = kb * 128u + lane * 4u;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __uint_as_float((uint32_t)row[c0 + j] << 16);
        r4d_fwht_wave<128>(v, (int)lane);
        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        m = r4d_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / q8_top<true>()) : 1.0f;
        if (lane == 0) s[kb] = sc;
        *(uint32_t*)(q + c0) = q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / sc);
    }
}
