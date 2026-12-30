// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// ktqi_fp8_gemm.hip -- RDNA 4 FP8 two-pass prefill GEMM over one column chunk's fp8_e4m3 plane and
// per-(row, 128-K) scales (ktqi_fp8_tile.hip.h). Separate TU from ktqr4d_common.hip.h.
#include <cstring>
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "rad_types.h"
#include "ktqi_fp8_tile.hip.h"
#include "ktqi_fp8.h"
#include "ktqi_fp8_dev.h"
#include "ktqi_chain.hip.h"

static_assert(sizeof(ktqi_fp8_tile::Tile) <= RAD_CHAIN_KARG_OFF, "ktqi_fp8_tile::Tile must fit before RAD_CHAIN_KARG_OFF");

template <bool I8 = false, class CH = R4dUnchained>
__global__ __launch_bounds__(ktqi_fp8_tile::kPWaves * ktqi_fp8_tile::kWave) __attribute__((amdgpu_waves_per_eu(6, 6)))
void ktqi_fp8_gemm_kernel(ktqi_fp8_tile::Tile p) {
  if constexpr (CH::on) r4d_chain_wait();
  ktqi_fp8_tile::ktq_fp8_body<2, I8>(p);
  if constexpr (CH::on) r4d_chain_done();
}

extern "C" int ktqi_fp8_gemm(const KtqiFp8Args* a, void* stream) {
  using namespace ktqi_fp8_tile;
  if (!a || a->M < 1 || a->K % 128 || a->N % 128 || a->c0 % 128 || a->nc % 128 || a->nc < 128 ||
      a->c0 + a->nc > a->N || (a->mats == 2 && a->N % 256) || (a->y_pitch * (a->y_dt == 1 ? 4 : 2)) % 16)
    return RAD_E_SHAPE;
  if (a->a_ld && (a->a_ld < a->K || a->a_ld % 16)) return RAD_E_SHAPE;
  if (a->y_dt < 0 || a->y_dt > 2) return RAD_E_DTYPE;
  Tile p;
  std::memset(&p, 0, sizeof p);
  p.A = a->aq;
  p.Sa = a->sa;
  p.W = a->wq;
  p.Ws = a->ws;
  p.svh = (const uint16_t*)a->svh;
  p.y = a->y;
  p.a_ld = a->a_ld ? (uint64_t)a->a_ld : (uint64_t)a->K;
  p.a_ms = a->a_ld ? (uint64_t)a->a_ms : (uint64_t)a->M * a->K;
  p.sa_ld = a->a_ld ? (uint64_t)a->sa_ld : (uint64_t)(a->K / 128);
  p.sa_ms = a->a_ld ? (uint64_t)a->sa_ms : (uint64_t)a->M * (a->K / 128);
  p.M = (uint32_t)a->M;
  p.K = (uint32_t)a->K;
  p.N = (uint32_t)a->N;
  p.c0 = (uint32_t)a->c0;
  p.nc = (uint32_t)a->nc;
  p.mats = (uint32_t)a->mats;
  p.y_pitch = (uint32_t)a->y_pitch;
  p.y_dt = (uint32_t)a->y_dt;
  p.softcap = a->softcap;
  p.group_m = fp8_group_m(p.K, p.mats);
  p.C = 0.08838834764831845f;   // 1 / sqrt(128)
  const unsigned gm128 = (unsigned)((a->M + kPBM - 1) / kPBM);
  const unsigned gn = (unsigned)(a->nc / kPBN);
  const uint64_t total = (uint64_t)gm128 * (uint64_t)gn;
  if (total == 0ull || total > 0x7FFFFFFFull) return RAD_E_SHAPE;
  p.gm = gm128;
  p.gn = gn;
  const bool ch = a->chain != 0 && a->M <= KTQI_CHAIN_MAX_M;
  void* args[] = {&p};
  // Always dispatch the 8-wave PWA=2 kernel on a 1D grid (0 VGPR spills, zero ttmp7/blockIdx.y)
  // to avoid gfx1201 CWSR preemption and TTMP7 2D-grid faults (Radiance 2.14.0 parity).
  const unsigned grid_x = cliff_rows((unsigned)total, 1u, kPWaves);
  const dim3 grid(grid_x, 1u, 1u);
  const void* fn128 = a->i8 ? (ch ? (const void*)ktqi_fp8_gemm_kernel<true, r4dchain>
                                  : (const void*)ktqi_fp8_gemm_kernel<true, R4dUnchained>)
                            : (ch ? (const void*)ktqi_fp8_gemm_kernel<false, r4dchain>
                                  : (const void*)ktqi_fp8_gemm_kernel<false, R4dUnchained>);
  return hipLaunchKernel(fn128, grid, dim3(kPWaves * kWave), args, 0,
                         (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
