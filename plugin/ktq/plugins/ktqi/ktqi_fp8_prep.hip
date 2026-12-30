// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// ktqi_fp8_prep.hip -- RDNA 4 FP8 (E4M3) two-pass prefill producer passes (ktqi_fp8.h):
//   - ktqi_fp8_actq: rotate128_math + per-(row, group) absmax -> fp8_e4m3 + f32 scales
//   - ktqi_fp8_wdec: codebook-generic plan.decode(wd) + per-(row, 128-K) absmax -> fp8_e4m3 plane + f32 scales
//   - ktqi_fp8_gemmd: fused cooperative block wdec + 16x16x16 FP8 WMMA GEMM
#include <hip/hip_runtime.h>
#include <stdint.h>

#include <cstring>

#include "ktqr4d_common.hip.h"
#include "ktqi_rate.hip.h"
#include "ktqi_a8_dev.h"
#include "ktqi_a8q.hip.h"
#include "ktqi_fp8.h"
#include "ktqi_fp8_dev.h"
#include "ktqi_fp8_tile.hip.h"
#include "ktqi_pin.h"
#include "ktqi_slot_table.h"
#include "ktqi_chain.hip.h"

static_assert(sizeof(KtqiFp8Args) <= RAD_CHAIN_KARG_OFF, "KtqiFp8Args must fit before RAD_CHAIN_KARG_OFF");

static __device__ __forceinline__ uint32_t fp8_pack4_f16(v2u v, float inv) {
  v2h h0, h1;
  halves4(v, &h0, &h1);
  int pk = 0;
  pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf((float)h0[0] * inv, -448.0f), 448.0f),
                                       fminf(fmaxf((float)h0[1] * inv, -448.0f), 448.0f), pk, false);
  pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf((float)h1[0] * inv, -448.0f), 448.0f),
                                       fminf(fmaxf((float)h1[1] * inv, -448.0f), 448.0f), pk, true);
  return (uint32_t)pk;
}

// ============================================================================= actq (FP8 E4M3)
template <int NB>
static __device__ __forceinline__ void ktqi_fp8_actq_body(KtqiFp8Args a) {
  const int lane = (int)threadIdx.x % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x / WAVE32);
  const int G = a.K / a.group, nbg = a.group / 128, nkb = a.K / 128;
  const long long task = (long long)blockIdx.x * 8 + wave, per = (long long)a.M * G;
  if (task >= per * a.mats) return;
  const int mat = (int)(task / per), row = (int)(task % per / G), g = (int)(task % G);
  const unsigned short* const xr = (const unsigned short*)a.x + (size_t)row * a.x_pitch;
  const _Float16* const su = (const _Float16*)(mat ? a.suh1 : a.suh);
  const bool f16 = a.x_bf16 == 0;
  const int kb0 = g * nbg;
  unsigned* const qo = (unsigned*)(a.aq + ((size_t)mat * a.M + row) * a.K) + kb0 * 32 + lane;
  float* const so = a.sa + ((size_t)mat * a.M + row) * nkb + kb0;
  auto rot = [&](int b) {
    const v2u x = *(const v2u*)(xr + (size_t)(kb0 + b) * 128 + 4 * lane);
    const v2u s = *(const v2u*)(su + (size_t)(kb0 + b) * 128 + 4 * lane);
    return rotate128_math(x, s, f16, lane);
  };
  if constexpr (NB > 0) {
    v2u v[NB];
    float m = 0.0f;
#pragma unroll
    for (int b = 0; b < NB; b++) { v[b] = rot(b); m = fmaxf(m, amax4(v[b])); }
    m = wave_max(m);
    const float inv = ktqi_fp8_inv(m), sc = ktqi_fp8_scale(m);
#pragma unroll
    for (int b = 0; b < NB; b++) {
      qo[b * 32] = fp8_pack4_f16(v[b], inv);
      if (lane == 0) so[b] = sc;
    }
  } else {
    float m = 0.0f;
    for (int b = 0; b < nbg; b++) m = fmaxf(m, amax4(rot(b)));
    m = wave_max(m);
    const float inv = ktqi_fp8_inv(m), sc = ktqi_fp8_scale(m);
    for (int b = 0; b < nbg; b++) {
      qo[b * 32] = fp8_pack4_f16(rot(b), inv);
      if (lane == 0) so[b] = sc;
    }
  }
}

template <int NB, class CH = R4dUnchained>
__global__ void __launch_bounds__(256) ktqi_fp8_actq_kernel(KtqiFp8Args a) {
  if constexpr (CH::on) r4d_chain_wait();
  ktqi_fp8_actq_body<NB>(a);
  if constexpr (CH::on) r4d_chain_done();
}

extern "C" int ktqi_fp8_actq(const KtqiFp8Args* a, void* stream) {
  if (!a || a->M < 1 || a->K % 128 || a->group < 128 || a->group % 128 || a->K % a->group) return RAD_E_SHAPE;
  if (a->mats == 2 && !a->suh1) return RAD_E_INVAL;
  if (a->i8) {
    KtqiA8Args a8;
    std::memset(&a8, 0, sizeof a8);
    a8.x = a->x;
    a8.suh = a->suh;
    a8.suh1 = a->suh1;
    a8.aq = (int8_t*)a->aq;
    a8.sa = a->sa;
    a8.x_pitch = a->x_pitch;
    a8.M = a->M;
    a8.K = a->K;
    a8.group = a->group;
    a8.mats = a->mats;
    a8.x_bf16 = a->x_bf16;
    a8.chain = a->chain;
    return ktqi_a8_actq(&a8, stream);
  }
  const long long tasks = (long long)a->mats * a->M * (a->K / a->group);
  if ((tasks + 7) / 8 > 0x7FFFFFFFLL) return RAD_E_SHAPE;
  const bool ch = a->chain != 0 && a->M <= KTQI_CHAIN_MAX_M;
  const void* fn;
  switch (a->group / 128) {
    case 1: fn = ch ? (const void*)ktqi_fp8_actq_kernel<1, r4dchain> : (const void*)ktqi_fp8_actq_kernel<1, R4dUnchained>; break;
    case 2: fn = ch ? (const void*)ktqi_fp8_actq_kernel<2, r4dchain> : (const void*)ktqi_fp8_actq_kernel<2, R4dUnchained>; break;
    case 4: fn = ch ? (const void*)ktqi_fp8_actq_kernel<4, r4dchain> : (const void*)ktqi_fp8_actq_kernel<4, R4dUnchained>; break;
    case 8: fn = ch ? (const void*)ktqi_fp8_actq_kernel<8, r4dchain> : (const void*)ktqi_fp8_actq_kernel<8, R4dUnchained>; break;
    default: fn = ch ? (const void*)ktqi_fp8_actq_kernel<0, r4dchain> : (const void*)ktqi_fp8_actq_kernel<0, R4dUnchained>; break;
  }
  KtqiFp8Args q;
  std::memcpy(&q, a, sizeof q);
  void* args[] = {&q};
  const unsigned gx = ktqi_cliff_rows((unsigned)((tasks + 7) / 8), 1u, 8u);
  return hipLaunchKernel(fn, dim3(gx), dim3(256), args, 0, (hipStream_t)stream) == hipSuccess
             ? RAD_OK : RAD_E_DEVICE;
}

// ============================================================================= wdec (codebook-generic -> fp8_e4m3 | int8)
// One wave decodes a (16-row tile rt of chunk, 128-K block kb) via plan.decode(wd):
// 8 tiles of 16x16 FP16 values, computes exact per-row absmax across all 128 K-elements
// (lane ^ 16 exchange), stores f32 scale ws[kb][rt*16 + row], and packs to fp8_e4m3 or signed int8 fragment plane wq.
// Bit-exact RNE int8 pack via IEEE-754 0x4B400000 (1.5 * 2^23) bias add + v_perm_b32 (fallback for tiny amax).
static __device__ __forceinline__ unsigned i8_pack4_h(const v8h& hv, int base, float inv) {
  auto qbyte = [&](float v) -> unsigned {
    float q = v * inv;
    q = q < -127.0f ? -127.0f : (q > 127.0f ? 127.0f : q);
    return __float_as_uint(q + 12582912.0f);
  };
  const unsigned q0 = qbyte((float)hv[base + 0]);
  const unsigned q1 = qbyte((float)hv[base + 1]);
  const unsigned q2 = qbyte((float)hv[base + 2]);
  const unsigned q3 = qbyte((float)hv[base + 3]);
  const unsigned p01 = __builtin_amdgcn_perm(q1, q0, 0x0C0C0400u);
  const unsigned p23 = __builtin_amdgcn_perm(q3, q2, 0x04000C0Cu);
  return p01 | p23;
}

// Packed FP16 RNE int8 pack: in fp16 [1024, 2047], 1 ULP == 1.0, so v_pk_fma_f16(v, inv_h, 1152.0) clamped to
// [1025, 1279] yields exact RNE integers 1152 + q (bit-exact with host f32 rintf(v * inv_h) since 11+11=22<=24 bits).
static __device__ __forceinline__ unsigned i8_pack4_f16(const v8h& hv, int base, _Float16 inv_h) {
  const v2h p0 = {hv[base + 0], hv[base + 1]};
  const v2h p1 = {hv[base + 2], hv[base + 3]};
  const v2h iv = {inv_h, inv_h};
  const v2h c1152 = {(_Float16)1152.0f, (_Float16)1152.0f};
  const v2h c1025 = {(_Float16)1025.0f, (_Float16)1025.0f};
  const v2h c1279 = {(_Float16)1279.0f, (_Float16)1279.0f};
  const v2h q0 = __builtin_elementwise_minnum(__builtin_elementwise_maxnum(__builtin_elementwise_fma(p0, iv, c1152), c1025), c1279);
  const v2h q1 = __builtin_elementwise_minnum(__builtin_elementwise_maxnum(__builtin_elementwise_fma(p1, iv, c1152), c1025), c1279);
  return ktqi_pack8(__builtin_bit_cast(unsigned, q0), __builtin_bit_cast(unsigned, q1));
}

static __device__ __forceinline__ float amax8_h(const v8h& hv) {
  v2u a, b;
  const uint4 u = __builtin_bit_cast(uint4, hv);
  a[0] = u.x & 0x7FFF7FFFu;
  a[1] = u.y & 0x7FFF7FFFu;
  b[0] = u.z & 0x7FFF7FFFu;
  b[1] = u.w & 0x7FFF7FFFu;
  return fmaxf(amax4(a), amax4(b));
}

template <class R, bool I8 = false>
static __device__ __forceinline__ void wdec_fp8_block(const KtqiFp8Args& a, const R& plan, int rt, int kb, int lane) {
  constexpr int NW = R::NW;
  const int WORDS = R::words(a.m);
  const int ntiles = a.N / 16, ksuper = a.K / 64;
  const gu8 codes = (gu8)(const unsigned char*)a.codes;
  const size_t tn = (size_t)a.c0 / 16 + rt;
  v8h wf[8];
  float amax = 0.0f;
#pragma unroll
  for (int t = 0; t < 8; t++) {
    const gu8 tb = codes + (((size_t)(8 * kb + t)) * ntiles + tn) * WORDS * 4;
    unsigned wd[2][NW];
    if constexpr (R::K4) {
      const unsigned m_ = *(gu32)(tb + 4u * (unsigned)plan.woff[0][0]);
      const unsigned z_ = *(gu32)(tb + 4u * (unsigned)plan.woff[0][1]);
      const unsigned q_ = *(gu32)(tb + 4u * (unsigned)plan.woff[1][NW - 1]);
      wd[0][0] = m_; wd[0][1] = z_; wd[1][0] = z_; wd[1][1] = q_;
    } else {
#pragma unroll
      for (int r = 0; r < 2; r++)
#pragma unroll
        for (int x = 0; x < NW; x++) {
          if constexpr (R::JOIN) {
            if (r == 0 && x == 1) { wd[0][1] = 0u; continue; }
          }
          if constexpr (R::JOIN3) {
            if (r == 0 && x == 2) { wd[0][2] = 0u; continue; }
          }
          wd[r][x] = *(gu32)(tb + 4u * (unsigned)plan.woff[r][x]);
        }
    }
    wf[t] = plan.template decode<I8>(wd);
    amax = fmaxf(amax, amax8_h(wf[t]));
  }
  amax = fmaxf(amax, x16_f(amax));
  float inv = 0.0f, sc = 0.0f;
  _Float16 inv_h = (_Float16)0.0f;
  bool use_f16_pack = false;
  if constexpr (I8) {
    const float step = ktqi_dq_step<R::CBV>();
    inv = ktqi_a8_inv(amax);
    use_f16_pack = (inv <= KTQI_I8W_FP16_MAX_INV);
    if (use_f16_pack) {
      inv_h = (_Float16)inv;
      sc = inv_h > (_Float16)0.0f ? (1.0f / (float)inv_h) * step : 0.0f;
    } else {
      sc = ktqi_a8_scale(amax) * step;
    }
  } else {
    inv = ktqi_fp8_inv(amax);
    sc  = ktqi_fp8_scale(amax);
  }
  if (lane < 16) a.ws[(size_t)kb * a.nc + (size_t)rt * 16 + lane] = sc;
#pragma unroll
  for (int su = 0; su < 2; su++) {
    unsigned o[8];
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const v8h hv = wf[su * 4 + t];
      unsigned d0, d1;
      if constexpr (I8) {
        if (use_f16_pack) {
          d0 = i8_pack4_f16(hv, 0, inv_h);
          d1 = i8_pack4_f16(hv, 4, inv_h);
        } else {
          d0 = i8_pack4_h(hv, 0, inv);
          d1 = i8_pack4_h(hv, 4, inv);
        }
      } else {
        int pk0 = 0, pk1 = 0;
        pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf((float)hv[0] * inv, -448.0f), 448.0f),
                                              fminf(fmaxf((float)hv[1] * inv, -448.0f), 448.0f), pk0, false);
        pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf((float)hv[2] * inv, -448.0f), 448.0f),
                                              fminf(fmaxf((float)hv[3] * inv, -448.0f), 448.0f), pk0, true);
        pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf((float)hv[4] * inv, -448.0f), 448.0f),
                                              fminf(fmaxf((float)hv[5] * inv, -448.0f), 448.0f), pk1, false);
        pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf((float)hv[6] * inv, -448.0f), 448.0f),
                                              fminf(fmaxf((float)hv[7] * inv, -448.0f), 448.0f), pk1, true);
        d0 = (unsigned)pk0;
        d1 = (unsigned)pk1;
      }
      const int send = (int)ktqi_fp8_wdec_send(lane, d0, d1);
      const unsigned recv = (unsigned)__builtin_amdgcn_permlanex16(send, send, 0x76543210, (int)0xFEDCBA98, false, false);
      unsigned lo, hi;
      ktqi_fp8_wdec_frag(lane, d0, d1, recv, &lo, &hi);
      o[2 * t] = lo;
      o[2 * t + 1] = hi;
    }
    unsigned char* const dst = (unsigned char*)a.wq + ((size_t)rt * ksuper + (size_t)(2 * kb + su)) * 1024 + lane * 32;
    *(v4u*)dst = (v4u){o[0], o[1], o[2], o[3]};
    *(v4u*)(dst + 16) = (v4u){o[4], o[5], o[6], o[7]};
  }
}

template <class R, bool I8 = false>
static __device__ __forceinline__ void ktqi_fp8_wdec_body(KtqiFp8Args a) {
  const int lane = (int)threadIdx.x % WAVE32;
  const int ntc = a.nc / 16, nkb = a.K / 128;
  const size_t st = (size_t)blockIdx.x * 8 + threadIdx.x / WAVE32;
  if (st >= (size_t)ntc * nkb) return;
  const int rt = (int)(st % ntc), kb = (int)(st / ntc);
  const R plan(lane, a.m);
  wdec_fp8_block<R, I8>(a, plan, rt, kb, lane);
}

template <class R, bool I8 = false, class CH = R4dUnchained>
__global__ void __launch_bounds__(256) ktqi_fp8_wdec_kernel(KtqiFp8Args a) {
  if constexpr (CH::on) r4d_chain_wait();
  ktqi_fp8_wdec_body<R, I8>(a);
  if constexpr (CH::on) r4d_chain_done();
}

template <class R>
static int fp8_wdec_go(const KtqiFp8Args* a, void* stream) {
  const size_t st = (size_t)(a->nc / 16) * (a->K / 128);
  KtqiFp8Args q;
  std::memcpy(&q, a, sizeof q);
  void* args[] = {&q};
  const unsigned nb = ktqi_cliff_rows((unsigned)((st + 7) / 8), 1u, 8u);
  const bool ch = a->chain != 0 && a->M <= KTQI_CHAIN_MAX_M;
  const void* fn = a->i8 ? (ch ? (const void*)ktqi_fp8_wdec_kernel<R, true, r4dchain>
                               : (const void*)ktqi_fp8_wdec_kernel<R, true, R4dUnchained>)
                         : (ch ? (const void*)ktqi_fp8_wdec_kernel<R, false, r4dchain>
                               : (const void*)ktqi_fp8_wdec_kernel<R, false, R4dUnchained>);
  return hipLaunchKernel(fn, dim3(nb), dim3(256), args, 0,
                         (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

template <int CB>
static int fp8_wdec_cb(const KtqiFp8Args* a, void* stream) {
  const int m = a->m;
  if (!ktqi_cb_rate_ok(CB == KTQI_DEV_CB_CUB ? KTQI_CB_CUB : KTQI_CB_MAD, m)) return RAD_E_DTYPE;
  if constexpr (CB == KTQI_DEV_CB_MAD) {
    if (m % 16 == 0) switch (m / 16) {
      case 1: return fp8_wdec_go<RateInt<1, CB>>(a, stream);
      case 2: return fp8_wdec_go<RateInt<2, CB>>(a, stream);
      case 3: return fp8_wdec_go<RateInt<3, CB>>(a, stream);
      case 4: return fp8_wdec_go<RateInt<4, CB>>(a, stream);
      default: break;
    }
    if (m < 16) return fp8_wdec_go<RateFrac<CB, 1>>(a, stream);
    if (m < 64 && m % 16 != 0) return fp8_wdec_go<RateFrac<CB, 0, true>>(a, stream);
  }
  if (m % 16 == 0) switch (m / 16) {
    case 5: return fp8_wdec_go<RateInt<5, CB>>(a, stream);
    case 6: return fp8_wdec_go<RateInt<6, CB>>(a, stream);
    case 7: return fp8_wdec_go<RateInt<7, CB>>(a, stream);
    default: return fp8_wdec_go<RateInt<8, CB>>(a, stream);
  }
  if (m < 86) return fp8_wdec_go<RateFrac<CB, 0, false>>(a, stream);
  return fp8_wdec_go<RateFrac<CB, 2, true>>(a, stream);
}

extern "C" int ktqi_fp8_wdec(const KtqiFp8Args* a, void* stream) {
  if (!a || a->K % 128 || a->N % 128 || a->c0 % 128 || a->nc % 128 || a->nc < 128 || a->c0 + a->nc > a->N)
    return RAD_E_SHAPE;
  const int m = a->m;
  if (m < 2 || m > 128 || m % 2) return RAD_E_DTYPE;
  if ((size_t)(a->nc / 16) * (a->K / 128) / 8 + 1 > 0x7FFFFFFFu) return RAD_E_SHAPE;
  if (a->cb == KTQI_DEV_CB_MAD) return fp8_wdec_cb<KTQI_DEV_CB_MAD>(a, stream);
  if (a->cb == KTQI_DEV_CB_CUB) return fp8_wdec_cb<KTQI_DEV_CB_CUB>(a, stream);
  return RAD_E_UNSUPPORTED;
}

// ============================================================================= fused FP8 / INT8 GEMM (gemmd)
template <class R, uint32_t PWA, bool I8 = false>
static __device__ __forceinline__ void ktqi_fp8_gemmd_body(ktqi_fp8_tile::Tile p, KtqiFp8Args a, unsigned* ctl) {
  constexpr int kWaves = (int)(PWA * ktqi_fp8_tile::kPWW);
  uint32_t bm, bn;
  if (!ktqi_fp8_tile::raster1d(bm, bn, p.gm, p.gn, p.group_m)) return;
  unsigned* const c = ctl + 3u * bn;
  __shared__ unsigned s_v;
  const int tid = (int)threadIdx.x, lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32), nkb = a.K / 128;
  const R plan(lane, a.m);
  for (;;) {
    if (wave == 0) {
      unsigned v = __builtin_amdgcn_readfirstlane(__hip_atomic_load(c + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
      if (v < 8u)
        v = __builtin_amdgcn_readfirstlane(
            __hip_atomic_fetch_add(c, lane == 0 ? 1u : 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
      s_v = v < 8u ? v : 8u;
    }
    __syncthreads();
    const unsigned st = __builtin_amdgcn_readfirstlane(s_v);
    __syncthreads();
    if (st >= 8u) break;
    const int rt = (int)(bn * 8u + st);
    for (int kb = wave; kb < nkb; kb += kWaves) wdec_fp8_block<R, I8>(a, plan, rt, kb, lane);
    __threadfence();
    __syncthreads();
    if (wave == 0) __hip_atomic_fetch_add(c + 1, lane == 0 ? 1u : 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  }
  if (tid == 0)
    while (__hip_atomic_load(c + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < 8u) __builtin_amdgcn_s_sleep(2);
  __syncthreads();
  __threadfence();
  ktqi_fp8_tile::ktq_fp8_body_at<PWA, I8>(p, bm, bn);
  __syncthreads();
  if (threadIdx.x == 0 && __hip_atomic_fetch_add(c + 2, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == p.gm - 1u) {
    __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(c + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(c + 2, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
}

template <class R, bool I8 = false>
__global__ __launch_bounds__(ktqi_fp8_tile::kPWaves * ktqi_fp8_tile::kWave)
__attribute__((amdgpu_waves_per_eu(6, 6)))
void ktqi_fp8_gemmd_kernel(ktqi_fp8_tile::Tile p, KtqiFp8Args a, unsigned* ctl) {
  ktqi_fp8_gemmd_body<R, 2, I8>(p, a, ctl);
}

#define KTQI_FP8D_SLOTS 256
#define KTQI_FP8D_CTL (3 * 4096)
static __device__ unsigned ktqi_fp8d_ctl[KTQI_FP8D_SLOTS * KTQI_FP8D_CTL];
static KtqiSlotTable<KTQI_FP8D_SLOTS, 2048, 1024> g_fp8d_ctl_tab;
static unsigned* ktqi_fp8d_ctl_for(void* stream, const void* key) {
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return nullptr;
  return g_fp8d_ctl_tab.lookup_or_alloc(dev, stream, key, KTQI_FP8D_CTL, []() -> unsigned* {
    void* base = nullptr;
    if (hipGetSymbolAddress(&base, HIP_SYMBOL(ktqi_fp8d_ctl)) != hipSuccess || !base) return nullptr;
    return (unsigned*)base;
  });
}

extern "C" void ktqi_fp8_freed(const void* base, int64_t bytes) {
  g_fp8d_ctl_tab.freed(base, bytes);
}

template <class R>
static int fp8_gemmd_go(const KtqiFp8Args* a, unsigned* ctl, void* stream) {
  using namespace ktqi_fp8_tile;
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
  /* Cap gemmd raster group_m to the 8 decoded strips per weight tile so excess WGs do not spin-wait. */
  const uint32_t gm_raw = fp8_group_m(p.K, p.mats);
  p.group_m = gm_raw > 8u ? 8u : gm_raw;
  p.C = 0.08838834764831845f;
  const unsigned gm128 = (unsigned)((a->M + kPBM - 1) / kPBM);
  const unsigned gn = (unsigned)(a->nc / kPBN);
  const uint64_t total = (uint64_t)gm128 * (uint64_t)gn;
  if (total == 0ull || total > 0x7FFFFFFFull) return RAD_E_SHAPE;
  p.gm = gm128;
  p.gn = gn;
  KtqiFp8Args q;
  std::memcpy(&q, a, sizeof q);
  void* args[] = {&p, &q, &ctl};
  // Always dispatch the 8-wave PWA=2 kernel on a 1D grid (0 VGPR spills, zero ttmp7/blockIdx.y)
  // to avoid gfx1201 CWSR preemption and TTMP7 2D-grid faults (Radiance 2.14.0 parity).
  const unsigned grid_x = ktqi_cliff_rows((unsigned)total, 1u, kPWaves);
  const dim3 grid(grid_x, 1u, 1u);
  const void* fn128 = a->i8 ? (const void*)ktqi_fp8_gemmd_kernel<R, true>
                            : (const void*)ktqi_fp8_gemmd_kernel<R, false>;
  return hipLaunchKernel(fn128, grid, dim3(kPWaves * kWave), args, 0,
                         (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

template <int CB>
static int fp8_gemmd_cb(const KtqiFp8Args* a, unsigned* ctl, void* stream) {
  const int m = a->m;
  if (!ktqi_cb_rate_ok(CB == KTQI_DEV_CB_CUB ? KTQI_CB_CUB : KTQI_CB_MAD, m)) return RAD_E_DTYPE;
  if constexpr (CB == KTQI_DEV_CB_MAD) {
    if (m % 16 == 0) switch (m / 16) {
      case 1: return fp8_gemmd_go<RateInt<1, CB>>(a, ctl, stream);
      case 2: return fp8_gemmd_go<RateInt<2, CB>>(a, ctl, stream);
      case 3: return fp8_gemmd_go<RateInt<3, CB>>(a, ctl, stream);
      case 4: return fp8_gemmd_go<RateInt<4, CB>>(a, ctl, stream);
      default: break;
    }
    if (m < 16) return fp8_gemmd_go<RateFrac<CB, 1>>(a, ctl, stream);
    if (m < 64 && m % 16 != 0) return fp8_gemmd_go<RateFrac<CB, 0, true>>(a, ctl, stream);
  }
  if (m % 16 == 0) switch (m / 16) {
    case 5: return fp8_gemmd_go<RateInt<5, CB>>(a, ctl, stream);
    case 6: return fp8_gemmd_go<RateInt<6, CB>>(a, ctl, stream);
    case 7: return fp8_gemmd_go<RateInt<7, CB>>(a, ctl, stream);
    default: return fp8_gemmd_go<RateInt<8, CB>>(a, ctl, stream);
  }
  if (m < 86) return fp8_gemmd_go<RateFrac<CB, 0, false>>(a, ctl, stream);
  return fp8_gemmd_go<RateFrac<CB, 2, true>>(a, ctl, stream);
}

extern "C" int ktqi_fp8_gemmd(const KtqiFp8Args* a, void* stream) {
  if (ktqi_pins[KTQI_PIN_A8_FUSE_OFF] || !a || (a->cb != KTQI_DEV_CB_MAD && a->cb != KTQI_DEV_CB_CUB))
    return RAD_E_UNSUPPORTED;
  if (!ktqi_cb_rate_ok(a->cb == KTQI_DEV_CB_CUB ? KTQI_CB_CUB : KTQI_CB_MAD, a->m)) return RAD_E_DTYPE;
  if (a->chain != 0 && a->M <= KTQI_CHAIN_MAX_M) return RAD_E_UNSUPPORTED;
  if (a->M < 1 || a->K % 128 || a->N % 128 || a->c0 % 128 || a->nc % 128 || a->nc < 128 || a->c0 + a->nc > a->N ||
      (a->mats == 2 && a->N % 256) || (a->y_pitch * (a->y_dt == 1 ? 4 : 2)) % 16 || a->y_dt < 0 || a->y_dt > 2)
    return RAD_E_SHAPE;
  if (a->a_ld && (a->a_ld < a->K || a->a_ld % 16)) return RAD_E_SHAPE;
  if (a->nc / 128 > 4096) return RAD_E_UNSUPPORTED;
  if (a->M <= 128) return RAD_E_UNSUPPORTED;
  if (a->K > 8192 && a->M <= 4 * (int)ktqi_fp8_tile::kPBM) return RAD_E_UNSUPPORTED;
  /* For FP8 E4M3 keep unfused split at very large M; for scaled INT8 (I8=true, waves_per_eu(6,6)
   * with packed FP16 weight quant), fused gemmd runs through M=4096 to avoid HBM plane round-trips. */
  if (!a->i8 && (a->M >= 4096 || (a->m >= 86 && a->M >= 2048))) return RAD_E_UNSUPPORTED;
  unsigned* const ctl = ktqi_fp8d_ctl_for(stream, a->y);
  if (!ctl) return RAD_E_UNSUPPORTED;
  if (a->cb == KTQI_DEV_CB_CUB) return fp8_gemmd_cb<KTQI_DEV_CB_CUB>(a, ctl, stream);
  return fp8_gemmd_cb<KTQI_DEV_CB_MAD>(a, ctl, stream);
}
