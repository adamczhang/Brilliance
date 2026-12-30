/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ. */
// ktqi_a8q.hip.h -- the A8 activation quantiser's per-wave pieces (ktqi_a8.h's arithmetic on rotate128_math's values):
// what ktqi_a8_prep.hip's actq / AQ kernels and the mad GEMV (ktqi_mad.hip.h) share, so a row's int8 values are the
// same bytes on every path.
#pragma once
#include "ktqr4d_common.hip.h"
#include "ktqi_a8.h"

// The lane's four rotated halves as two v2h. NB: each dword is copied out of the vector before the bit cast:
// __builtin_bit_cast(v2h, v[1]) on an ext_vector element reads the vector's first element under the card's ROCm
// clang (core-10.1, 24.0.0git: the cast takes the base's address), so features 2, 3 came back as 0, 1.
static __device__ __forceinline__ void halves4(v2u v, v2h* a, v2h* b) {
  const unsigned w0 = v[0], w1 = v[1];
  *a = __builtin_bit_cast(v2h, w0);
  *b = __builtin_bit_cast(v2h, w1);
}

static __device__ __forceinline__ float amax4(v2u v) {
  v2h a, b;
  halves4(v, &a, &b);
  return fmaxf(fmaxf(fabsf((float)a[0]), fabsf((float)a[1])), fmaxf(fabsf((float)b[0]), fabsf((float)b[1])));
}

static __device__ __forceinline__ float wave_max(float m) {   // every lane gets the wave's max
  m = fmaxf(m, dpp_f<0x161>(m));
  m = fmaxf(m, dpp_f<0x162>(m));
  m = fmaxf(m, dpp_f<0x164>(m));
  m = fmaxf(m, dpp_f<0x168>(m));
  return fmaxf(m, x16_f(m));
}

static __device__ __forceinline__ unsigned quant4(v2u v, float inv) {
  v2h a, b;
  halves4(v, &a, &b);
  auto qbyte = [&](float x) -> unsigned {
    float q = x * inv;
    q = q < -127.0f ? -127.0f : (q > 127.0f ? 127.0f : q);
    return __float_as_uint(q + 12582912.0f);
  };
  const unsigned q0 = qbyte((float)a[0]);
  const unsigned q1 = qbyte((float)a[1]);
  const unsigned q2 = qbyte((float)b[0]);
  const unsigned q3 = qbyte((float)b[1]);
  const unsigned p01 = __builtin_amdgcn_perm(q1, q0, 0x0C0C0400u);
  const unsigned p23 = __builtin_amdgcn_perm(q3, q2, 0x04000C0Cu);
  return p01 | p23;
}

