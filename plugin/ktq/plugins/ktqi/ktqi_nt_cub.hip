// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ.
// ktqi_nt_cub.hip -- dense KTQ kernels of the research codebook cub (ktqi_decode.h), K4.5 .. K8: nt_pass's forms and T2's
// decode pass; the prep and T2 GEMM kernels are ktqi_nt_mad_int.hip's (codebook-free).
#include "ktqi_nt.hip.h"

extern "C" int ktqi_launch_nt_cub(const KtqiGemm* a, int npw, void* stream) {
  constexpr int CB = KTQI_DEV_CB_CUB;
  if (!ktqi_cb_rate_ok(KTQI_CB_CUB, a->m)) return RAD_E_DTYPE;
  switch (a->m) {
    case 80: return ktqi_launch_t<RateInt<5, CB>>(a, npw, stream);
    case 96: return ktqi_launch_t<RateInt<6, CB>>(a, npw, stream);
    case 112: return ktqi_launch_t<RateInt<7, CB>>(a, npw, stream);
    case 128: return ktqi_launch_t<RateInt<8, CB>>(a, npw, stream);
    default:
      if (a->m < 86) return ktqi_launch_t<RateFrac<CB, 0, false>>(a, npw, stream);
      return ktqi_launch_t<RateFrac<CB, 2, true>>(a, npw, stream);
  }
}
