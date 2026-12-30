// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ.
// ktqi_rerank.hip -- ktqi_rerank's device row (include/ktqi_rerank.h): the drafter's candidates scored against the
// ktqi head where ktqi_dense's layout put it (k-major tiles), then re-sorted.
//
// Fast RDNA 4 (gfx1201, wave32) execution (0-ULP bit-exact with rerank_ref.c):
//   1. rr_rotate_kern (when c.xr scratch is provided): rotates each input row mi once into [M, K] f16 instead of
//      repeating the K-wide Hadamard rotation R times per row across every candidate workgroup.
//   2. rr_build_cones_kern + rr_score_cone (when c.cone_work scratch is provided, M*R <= 16384, N/128 <= 4096):
//      groups all valid (mi, r) candidates across the entire batch by their 128-row Hadamard cone b = s >> 7 into
//      up to Q = 8 queries per task, then scores tasks with 1 WG per task (cliff-padded) using:
//        - 2-stage register VMEM prefetch (step+1 and step+2 raw_buffer_load_b32 in flight across wave_lds_fence),
//        - wave-distributed [8][16] FP16 activation loads (2 VGPRs/lane via compile-time v_readlane_b32),
//        - 1x weight fetch and 1x MAD trellis decode amortized across up to 8 candidate queries.
//   3. rr_score fallback (when scratch is absent or geometry exceeds cone limits): 2-stage VMEM pipelined 1-WG/pair.
//   4. rr_sort32 / rr_sort: single-wave register shuffle sort (0 LDS, 0 barriers) for R <= 32, LDS sort for R <= 256.
#include <cstring>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

#include "ktqi_rerank_dev.h"
#include "ktqi_rerank.h"
#include "ktqi_decode.h"
#include "ktqi_chain.hip.h"
#include "rad_abi.h"

static_assert(sizeof(KtqiRerankCall) <= RAD_CHAIN_KARG_OFF,
              "KtqiRerankCall must fit before RAD_CHAIN_KARG_OFF");

namespace {

constexpr float  kRS               = 0.08838834764831845f;   // 1 / sqrt(128)
constexpr size_t kWaveTileLdsBytes = 8u * 2u * 2u * 64u * sizeof(unsigned);   // 8192 B
constexpr size_t kPartLdsBytes     = 136u * sizeof(float);                    //  544 B (128 partials + 4 wave sums, padded)
constexpr int    kConeSubWords     = 80;                                      // 64 words + 16 pad (80 % 32 == 16 banks: 0 sub=0/1 conflicts)
constexpr int    kConeStageWords   = 2 * kConeSubWords;                       // 160 words per double-buffer stage
constexpr int    kConeWaveWords    = 2 * kConeStageWords;                     // 320 words per wave (2560 B per 2-wave strip-pair WG)
constexpr unsigned kSp4MaxWgs      = 512u;                                    // 512 x 2-wave WGs = 1024 waves (full 64-CU RDNA 4 residency)

struct KtqiConeTask {
  uint32_t cone_b;
  uint32_t nq;
  uint16_t mi[KTQI_RR_CONE_Q];
  uint16_t r_idx[KTQI_RR_CONE_Q];
  uint32_t s_row[KTQI_RR_CONE_Q];
};
static_assert(sizeof(KtqiConeTask) == 72, "KtqiConeTask size must match ktqi_rerank_cone_bytes");

struct KtqiConeHdr {
  uint32_t n_tasks;
  uint32_t next_task;
  uint32_t pad[6];
};
static_assert(sizeof(KtqiConeHdr) == 32, "KtqiConeHdr must be 32 bytes");

struct KtqiConePtrs {
  KtqiConeHdr*  hdr;
  int32_t*      item_cone;
  uint32_t*     item_ord;
  uint32_t*     item_s;
  KtqiConeTask* tasks;
  float*        sp_part;
};

__host__ __device__ __forceinline__ KtqiConePtrs cone_ptrs(void* base, int64_t mr) {
  unsigned char* p = (unsigned char*)base;
  KtqiConePtrs o;
  o.hdr       = (KtqiConeHdr*)p;
  p += sizeof(KtqiConeHdr);
  o.item_cone = (int32_t*)p;
  p += (size_t)mr * sizeof(int32_t);
  o.item_ord  = (uint32_t*)p;
  p += (size_t)mr * sizeof(uint32_t);
  o.item_s    = (uint32_t*)p;
  p += (size_t)mr * sizeof(uint32_t);
  o.tasks     = (KtqiConeTask*)p;
  p += (size_t)mr * sizeof(KtqiConeTask);
  o.sp_part   = (float*)p;
  return o;
}

/* Step past RDNA 4's 2048-wave scheduling cliff ([2017..2048] mod 2048). */
static inline unsigned rr_cliff_rows(unsigned gx, unsigned gy_gz, unsigned wg_waves) {
  if (gx == 0u || gy_gz == 0u || wg_waves == 0u) return gx;
  const uint64_t total = (uint64_t)gx * (uint64_t)gy_gz * (uint64_t)wg_waves;
  const uint64_t rem = total % 2048ull;
  if (rem == 0ull || rem >= 2017ull) {
    const uint64_t min_extra_waves = (rem == 0ull) ? 1ull : (2049ull - rem);
    const uint64_t waves_per_gx = (uint64_t)gy_gz * (uint64_t)wg_waves;
    const uint64_t add_gx = (min_extra_waves + waves_per_gx - 1ull) / waves_per_gx;
    if ((uint64_t)gx + add_gx <= 65535ull) return (unsigned)((uint64_t)gx + add_gx);
  }
  return gx;
}

__device__ __forceinline__ void lds_barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  asm volatile("s_wait_dscnt 0" ::: "memory");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ void wave_lds_fence() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
  asm volatile("s_wait_dscnt 0" ::: "memory");
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
}

__device__ __forceinline__ const void* rr_uniform_ptr(const void* p) {
  const uintptr_t u = (uintptr_t)p;
  const uint32_t lo = __builtin_amdgcn_readfirstlane((uint32_t)u);
  const uint32_t hi = __builtin_amdgcn_readfirstlane((uint32_t)(u >> 32));
  return (const void*)(((uintptr_t)hi << 32) | (uintptr_t)lo);
}

__device__ __forceinline__ float h2f(uint16_t b) { return (float)__builtin_bit_cast(_Float16, b); }
__device__ __forceinline__ uint16_t f2h(float f) { return __builtin_bit_cast(uint16_t, (_Float16)f); }

__device__ __forceinline__ void unpack_xf16(uint4 x0, uint4 x1, float (&xf)[16]) {
  xf[0]  = h2f((uint16_t)(x0.x & 0xFFFFu)); xf[1]  = h2f((uint16_t)(x0.x >> 16));
  xf[2]  = h2f((uint16_t)(x0.y & 0xFFFFu)); xf[3]  = h2f((uint16_t)(x0.y >> 16));
  xf[4]  = h2f((uint16_t)(x0.z & 0xFFFFu)); xf[5]  = h2f((uint16_t)(x0.z >> 16));
  xf[6]  = h2f((uint16_t)(x0.w & 0xFFFFu)); xf[7]  = h2f((uint16_t)(x0.w >> 16));
  xf[8]  = h2f((uint16_t)(x1.x & 0xFFFFu)); xf[9]  = h2f((uint16_t)(x1.x >> 16));
  xf[10] = h2f((uint16_t)(x1.y & 0xFFFFu)); xf[11] = h2f((uint16_t)(x1.y >> 16));
  xf[12] = h2f((uint16_t)(x1.z & 0xFFFFu)); xf[13] = h2f((uint16_t)(x1.z >> 16));
  xf[14] = h2f((uint16_t)(x1.w & 0xFFFFu)); xf[15] = h2f((uint16_t)(x1.w >> 16));
}

template <int QI, int RT>
__device__ __forceinline__ float rr_x_at(uint2 my_x) {
  static_assert(QI >= 0 && QI < 8 && RT >= 0 && RT < 16, "wave-distributed xr bounds");
  constexpr int src_lane = (QI << 2) | (RT >> 2);
  const uint32_t pair = (uint32_t)__builtin_amdgcn_readlane(
      (int)((RT & 2) ? my_x.y : my_x.x), src_lane);
  return h2f((uint16_t)((RT & 1) ? (pair >> 16) : (pair & 0xFFFFu)));
}

// ktq_tile_to_pos: tile row r (k axis), column c (n axis) -> ring position
__device__ __forceinline__ int tile_pos(int r, int c) {
  const int lane = 4 * (c % 8) + (r % 8) / 2;
  const int j = 4 * (c / 8) + ((r & 1) | ((r >> 3) << 1));
  return 8 * lane + j;
}

// A state's value: mad's grid index q or cub's unscaled w (the step/scale is applied after the sum).
template <int CB>
__device__ __forceinline__ float value_of(unsigned state) {
  if constexpr (CB == KTQI_CB_CUB) {
    const _Float16 v = (_Float16)(short)__builtin_amdgcn_udot4(
        (state & 0xFFFFu) * KTQI_CUB_A, KTQI_CUB_DOT, (unsigned)-KTQI_CUB_OFF, false);
    const _Float16 a = v * __builtin_bit_cast(_Float16, (unsigned short)KTQI_CUB_S1);
    const _Float16 a2 = a * a;
    return (float)__builtin_elementwise_fma(a2, a, a);
  } else {
    static_assert(CB == KTQI_CB_MAD, "the rerank row serves mad or cub");
    const unsigned h = ((state & 0xFFFFu) * KTQI_MAD_A + KTQI_MAD_B) & 0x3F3F3F3Fu;
    return (float)((int)__builtin_amdgcn_sad_u8(h, 0u, 0u) - 126);
  }
}

__device__ __forceinline__ bool rr_valid(int64_t g, const KtqiRerankCall& c) {
  const int64_t l = g - c.voff;
  if (g < 0 || l < 0 || l >= c.N) return false;
  const int64_t own_n  = c.own_n > 0 ? c.own_n : c.N;
  const int64_t own_lo = c.own_n > 0 ? c.own_off : c.voff;
  const int64_t ol = g - own_lo;
  return ol >= 0 && ol < own_n;
}

// Row mi's rotated activation into xr (f16 bits, K): wave w takes blocks w, w + 8, ..; lane holds features 4 lane ..
// 4 lane + 3 (rotate128_math's arithmetic: f16(x suh), the stages h = 1, 2 in the lane, 4 .. 64 by shuffles, f16(v RS)).
__device__ __forceinline__ void rr_rotate(const KtqiRerankCall& c, int64_t mi, uint16_t* xr, int lane, int wave) {
  const unsigned short* xb = (const unsigned short*)c.x + mi * c.x_pitch;
  for (int64_t blk = wave; blk < c.K / 128; blk += 8) {
    float v[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int64_t k = blk * 128 + 4 * lane + q;
      const unsigned short xv16 = xb[k];
      const float xv = c.x_f16 ? h2f(xv16) : __builtin_bit_cast(float, (unsigned)xv16 << 16);
      v[q] = h2f(f2h(__fmul_rn(xv, h2f(c.suh[k]))));
    }
    {
      const float a = v[0], b = v[1], cc = v[2], d = v[3];
      v[0] = __fadd_rn(a, b); v[1] = __fsub_rn(a, b); v[2] = __fadd_rn(cc, d); v[3] = __fsub_rn(cc, d);
      const float e0 = v[0], e1 = v[1];
      v[0] = __fadd_rn(e0, v[2]); v[1] = __fadd_rn(e1, v[3]); v[2] = __fsub_rn(e0, v[2]); v[3] = __fsub_rn(e1, v[3]);
    }
#pragma unroll
    for (int sb = 1; sb < 32; sb <<= 1) {
      const bool hi = (lane & sb) != 0;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float o = __shfl_xor(v[q], sb, 32);
        v[q] = hi ? __fsub_rn(o, v[q]) : __fadd_rn(v[q], o);
      }
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) xr[blk * 128 + 4 * lane + q] = f2h(__fmul_rn(v[q], kRS));
  }
}

// The rotation alone, row blockIdx.x into out [M][K] (tests: device == host rotation).
__global__ __launch_bounds__(256) void rr_rotate_only(KtqiRerankCall c, uint16_t* out) {
  uint32_t bx = (uint32_t)blockIdx.x;
#ifdef __HIP_DEVICE_COMPILE__
  asm volatile("" : "+s"(bx));
#endif
  const int t = (int)threadIdx.x;
  if ((int64_t)bx < c.M)
    rr_rotate(c, (int64_t)bx, out + (int64_t)bx * c.K, t & 31, t >> 5);
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(256) void rr_rotate_kern(KtqiRerankCall c) {
  if constexpr (CH::on) r4d_chain_wait();
  uint32_t bx = (uint32_t)blockIdx.x;
#ifdef __HIP_DEVICE_COMPILE__
  asm volatile("" : "+s"(bx));
#endif
  const int t = (int)threadIdx.x;
  if ((int64_t)bx < c.M)
    rr_rotate(c, (int64_t)bx, c.xr + (int64_t)bx * c.K, t & 31, t >> 5);
  if constexpr (CH::on) r4d_chain_done();
}

// Single-workgroup LDS histogram + prefix-sum bucketizer grouping all valid (mi, r) candidates by cone b = s >> 7.
__device__ __forceinline__ void rr_build_cones_body(const KtqiRerankCall& c) {
  __shared__ uint32_t s_cnt[KTQI_RR_MAX_CONES];
  __shared__ uint32_t s_off[KTQI_RR_MAX_CONES];
  __shared__ uint32_t s_wsum[8];

  const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int R = (int)c.R;
  const int mr = (int)(c.M * c.R);
  const int n_cones = (int)(c.N >> 7);
  KtqiConePtrs cp = cone_ptrs(c.cone_work, (int64_t)mr);

  for (int b = tid; b < n_cones; b += 256) s_cnt[b] = 0u;
  lds_barrier();

  for (int idx = tid; idx < mr; idx += 256) {
    const int mi = idx / R;
    const int r  = idx - mi * R;
    const int64_t g = c.idx_in[(int64_t)mi * c.in_pitch + r];
    if (!rr_valid(g, c)) {
      c.val[(int64_t)mi * c.val_pitch + r] = -INFINITY;
      cp.item_cone[idx] = -1;
    } else {
      const int64_t s = ktqi_rerank_row(g - c.voff, c.N, c.r16);
      const int b = (int)(s >> 7);
      const uint32_t ord = atomicAdd(&s_cnt[b], 1u);
      cp.item_cone[idx] = b;
      cp.item_ord[idx]  = ord;
      cp.item_s[idx]    = (uint32_t)s;
    }
  }
  lds_barrier();

  uint32_t running = 0u;
  for (int base = 0; base < n_cones; base += 256) {
    const int b = base + tid;
    const uint32_t cnt = (b < n_cones) ? s_cnt[b] : 0u;
    const uint32_t ntb = (cnt + (KTQI_RR_CONE_Q - 1u)) >> 3;
    uint32_t x = ntb;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const uint32_t y = (uint32_t)__shfl_up((int)x, d, 32);
      if (lane >= d) x += y;
    }
    if (lane == 31) s_wsum[wave] = x;
    lds_barrier();

    uint32_t wbefore = 0u;
    uint32_t chunk_tot = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const uint32_t sw = s_wsum[w];
      if (w < wave) wbefore += sw;
      chunk_tot += sw;
    }
    const uint32_t excl = running + wbefore + x - ntb;
    if (b < n_cones) {
      s_off[b] = excl;
      for (uint32_t k = 0u; k < ntb; ++k) {
        const uint32_t rem = cnt - (k << 3);
        cp.tasks[excl + k].cone_b = (uint32_t)b;
        cp.tasks[excl + k].nq     = rem < (uint32_t)KTQI_RR_CONE_Q ? rem : (uint32_t)KTQI_RR_CONE_Q;
      }
    }
    running += chunk_tot;
    lds_barrier();
  }

  if (tid == 0) {
    cp.hdr->n_tasks   = running;
    cp.hdr->next_task = 0u;
  }
  lds_barrier();

  for (int idx = tid; idx < mr; idx += 256) {
    const int b = cp.item_cone[idx];
    if (b >= 0) {
      const int mi = idx / R;
      const int r  = idx - mi * R;
      const uint32_t ord  = cp.item_ord[idx];
      const uint32_t tidx = s_off[b] + (ord >> 3);
      const uint32_t slot = ord & 7u;
      cp.tasks[tidx].mi[slot]    = (uint16_t)mi;
      cp.tasks[tidx].r_idx[slot] = (uint16_t)r;
      cp.tasks[tidx].s_row[slot] = cp.item_s[idx];
    }
  }
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(256) void rr_build_cones_kern(KtqiRerankCall c) {
  if constexpr (CH::on) r4d_chain_wait();
  rr_build_cones_body(c);
  if constexpr (CH::on) r4d_chain_done();
}

template <int NQ, int RT, int CB, bool SUB1>
__device__ __forceinline__ void rr_cone_rt_step(
    const unsigned* tw, unsigned pw, unsigned slt_pair, uint2 my_x, float (&acc)[8]) {
  const unsigned wa = pw & 0xFFu;
  const unsigned wb = (pw >> 8) & 0xFFu;
  const unsigned sh = pw >> 16;
  unsigned state = __builtin_amdgcn_alignbit(tw[wa], tw[wb], sh) & 0xFFFFu;
  if constexpr (SUB1) {
    const unsigned slt = (RT & 1) ? (slt_pair >> 16) : (slt_pair & 0xFFFFu);
    state ^= slt;
  }
  const float wv = value_of<CB>(state);
  if constexpr (NQ >= 1) acc[0] = fmaf(wv, rr_x_at<0, RT>(my_x), acc[0]);
  if constexpr (NQ >= 2) acc[1] = fmaf(wv, rr_x_at<1, RT>(my_x), acc[1]);
  if constexpr (NQ >= 3) acc[2] = fmaf(wv, rr_x_at<2, RT>(my_x), acc[2]);
  if constexpr (NQ >= 4) acc[3] = fmaf(wv, rr_x_at<3, RT>(my_x), acc[3]);
  if constexpr (NQ >= 5) acc[4] = fmaf(wv, rr_x_at<4, RT>(my_x), acc[4]);
  if constexpr (NQ >= 6) acc[5] = fmaf(wv, rr_x_at<5, RT>(my_x), acc[5]);
  if constexpr (NQ >= 7) acc[6] = fmaf(wv, rr_x_at<6, RT>(my_x), acc[6]);
  if constexpr (NQ >= 8) acc[7] = fmaf(wv, rr_x_at<7, RT>(my_x), acc[7]);
}

template <int NQ, int NW, int CB, bool SUB1>
__device__ __forceinline__ void rr_cone_kloop(
    __amdgpu_buffer_rsrc_t trs, const unsigned (&voff)[4], unsigned* my_w,
    const uint16_t* my_xr_row, const unsigned (&plan_w)[16], const unsigned (&plan_s)[8],
    size_t strip_pair_base, int64_t nt, int W, int nsteps, int hf, int ct, int elem4,
    float (&acc)[8]) {
  static_assert(NW >= 2 && NW <= 4, "tile dword loads per lane must be 2, 3, or 4");
  auto tile_soff = [&](int step) -> unsigned {
    const int tk = ((step >> 2) << 3) + (hf << 2) + (step & 3);
    return __builtin_amdgcn_readfirstlane(
        (unsigned)(((size_t)tk * (size_t)nt + strip_pair_base) * (size_t)W * 4u));
  };

  // 2-stage register VMEM prefetch: step 0 into bank-padded LDS, step 1 into ld_p0, step+2 issued into ld_p1 each iter.
  {
    const unsigned soff0 = tile_soff(0);
    unsigned ld0[NW];
#pragma unroll
    for (int q = 0; q < NW; ++q)
      ld0[q] = __builtin_amdgcn_raw_buffer_load_b32(trs, voff[q], soff0, 0);
#pragma unroll
    for (int q = 0; q < NW; ++q) my_w[ct + 16 * q] = ld0[q];
    wave_lds_fence();
  }

  unsigned ld_p0[NW];
  {
    const int s1 = (1 < nsteps) ? 1 : 0;
    const unsigned soff1 = tile_soff(s1);
#pragma unroll
    for (int q = 0; q < NW; ++q)
      ld_p0[q] = __builtin_amdgcn_raw_buffer_load_b32(trs, voff[q], soff1, 0);
  }
  uint2 my_x_cur = *(const uint2*)(my_xr_row + 16 * (hf << 2) + elem4);

  for (int step = 0; step < nsteps; ++step) {
    const int s2 = (step + 2 < nsteps) ? (step + 2) : (nsteps - 1);
    const unsigned soff2 = tile_soff(s2);
    unsigned ld_p1[NW];
#pragma unroll
    for (int q = 0; q < NW; ++q)
      ld_p1[q] = __builtin_amdgcn_raw_buffer_load_b32(trs, voff[q], soff2, 0);

    const int nxt = (step + 1 < nsteps) ? (step + 1) : step;
    const int tk_nxt = ((nxt >> 2) << 3) + (hf << 2) + (nxt & 3);
    const uint2 my_x_nxt = *(const uint2*)(my_xr_row + 16 * tk_nxt + elem4);

    const unsigned* const tw = my_w + (step & 1) * kConeStageWords;
    const unsigned s_unused = 0u;
    rr_cone_rt_step<NQ, 0,  CB, SUB1>(tw, plan_w[0],  SUB1 ? plan_s[0] : s_unused, my_x_cur, acc);
    rr_cone_rt_step<NQ, 1,  CB, SUB1>(tw, plan_w[1],  SUB1 ? plan_s[0] : s_unused, my_x_cur, acc);
    rr_cone_rt_step<NQ, 2,  CB, SUB1>(tw, plan_w[2],  SUB1 ? plan_s[1] : s_unused, my_x_cur, acc);
    rr_cone_rt_step<NQ, 3,  CB, SUB1>(tw, plan_w[3],  SUB1 ? plan_s[1] : s_unused, my_x_cur, acc);
    rr_cone_rt_step<NQ, 4,  CB, SUB1>(tw, plan_w[4],  SUB1 ? plan_s[2] : s_unused, my_x_cur, acc);
    rr_cone_rt_step<NQ, 5,  CB, SUB1>(tw, plan_w[5],  SUB1 ? plan_s[2] : s_unused, my_x_cur, acc);
    rr_cone_rt_step<NQ, 6,  CB, SUB1>(tw, plan_w[6],  SUB1 ? plan_s[3] : s_unused, my_x_cur, acc);
    rr_cone_rt_step<NQ, 7,  CB, SUB1>(tw, plan_w[7],  SUB1 ? plan_s[3] : s_unused, my_x_cur, acc);
    rr_cone_rt_step<NQ, 8,  CB, SUB1>(tw, plan_w[8],  SUB1 ? plan_s[4] : s_unused, my_x_cur, acc);
    rr_cone_rt_step<NQ, 9,  CB, SUB1>(tw, plan_w[9],  SUB1 ? plan_s[4] : s_unused, my_x_cur, acc);
    rr_cone_rt_step<NQ, 10, CB, SUB1>(tw, plan_w[10], SUB1 ? plan_s[5] : s_unused, my_x_cur, acc);
    rr_cone_rt_step<NQ, 11, CB, SUB1>(tw, plan_w[11], SUB1 ? plan_s[5] : s_unused, my_x_cur, acc);
    rr_cone_rt_step<NQ, 12, CB, SUB1>(tw, plan_w[12], SUB1 ? plan_s[6] : s_unused, my_x_cur, acc);
    rr_cone_rt_step<NQ, 13, CB, SUB1>(tw, plan_w[13], SUB1 ? plan_s[6] : s_unused, my_x_cur, acc);
    rr_cone_rt_step<NQ, 14, CB, SUB1>(tw, plan_w[14], SUB1 ? plan_s[7] : s_unused, my_x_cur, acc);
    rr_cone_rt_step<NQ, 15, CB, SUB1>(tw, plan_w[15], SUB1 ? plan_s[7] : s_unused, my_x_cur, acc);

    unsigned* const dst_w = my_w + ((step + 1) & 1) * kConeStageWords;
#pragma unroll
    for (int q = 0; q < NW; ++q) {
      dst_w[ct + 16 * q] = ld_p0[q];
      ld_p0[q] = ld_p1[q];
    }
    my_x_cur = my_x_nxt;
    wave_lds_fence();
  }
}

template <int NW, int CB, bool SUB1>
__device__ __forceinline__ void rr_cone_dispatch_nq(
    uint32_t nq, __amdgpu_buffer_rsrc_t trs, const unsigned (&voff)[4], unsigned* my_w,
    const uint16_t* my_xr_row, const unsigned (&plan_w)[16], const unsigned (&plan_s)[8],
    size_t strip_pair_base, int64_t nt, int W, int nsteps, int hf, int ct, int elem4,
    float (&acc)[8]) {
  if (nq <= 1u) {
    rr_cone_kloop<1, NW, CB, SUB1>(trs, voff, my_w, my_xr_row, plan_w, plan_s,
                                   strip_pair_base, nt, W, nsteps, hf, ct, elem4, acc);
  } else if (nq <= 2u) {
    rr_cone_kloop<2, NW, CB, SUB1>(trs, voff, my_w, my_xr_row, plan_w, plan_s,
                                   strip_pair_base, nt, W, nsteps, hf, ct, elem4, acc);
  } else if (nq <= 4u) {
    rr_cone_kloop<4, NW, CB, SUB1>(trs, voff, my_w, my_xr_row, plan_w, plan_s,
                                   strip_pair_base, nt, W, nsteps, hf, ct, elem4, acc);
  } else {
    rr_cone_kloop<8, NW, CB, SUB1>(trs, voff, my_w, my_xr_row, plan_w, plan_s,
                                   strip_pair_base, nt, W, nsteps, hf, ct, elem4, acc);
  }
}

// 64-thread (2-wave) persistent strip-pair cone scorer: each work unit scores one (task, sp) pair (sp in 0..3 = 32 rows
// across hf=0 and hf=1), eliminating sub=0/1 LDS bank conflicts (kConeSubWords=80) and balancing all 64 CUs even at small M.
template <int NW, int CB, bool SUB1>
__device__ __forceinline__ void rr_score_cone_sp4_body(const KtqiRerankCall& c) {
  __shared__ unsigned     w_lds[2 * kConeWaveWords];   // 2560 B bank-padded wave-private double-buffered tiles
  __shared__ float        part[8][32];                 // 1024 B intra-strip-pair hf=1 -> hf=0 reduction for up to 8 queries
  __shared__ KtqiConeTask s_task;
  __shared__ uint32_t     s_ntasks;
  __shared__ uint32_t     s_widx;

  const int t = (int)threadIdx.x, lane = t & 31;
  const int hf = __builtin_amdgcn_readfirstlane(t >> 5);
  const int sub = (lane >> 4) & 1, ct = lane & 15;
  const int q_lane = lane >> 2, elem4 = (lane & 3) << 2;

  const int W = c.m >> 1;
  const int64_t K = c.K, nt = c.N / 16, mr = c.M * c.R;
  const int ka = c.m >> 4, nb = c.m & 15, RB = 16 * c.m;
  KtqiConePtrs cp = cone_ptrs(c.cone_work, mr);

  if (t == 0) s_ntasks = cp.hdr->n_tasks;
  lds_barrier();
  const uint32_t n_tasks = __builtin_amdgcn_readfirstlane(s_ntasks);
  if (n_tasks == 0u) return;
  const uint32_t total_units = n_tasks << 2;

  unsigned plan_w[16];
  unsigned plan_s[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) plan_s[q] = 0u;
#pragma unroll
  for (int rt = 0; rt < 16; ++rt) {
    const int p = tile_pos(rt, ct), q = p & 15;
    const int S = ka * (p + 1) + (p >> 4) * nb + (((q + 1) * nb) >> 4);
    int start = S - 16;
    if (start < 0) start += RB;
    const int a = start >> 5;
    const unsigned s48 = 48u - (unsigned)(start & 31);
    const unsigned wa = (unsigned)a;
    const unsigned wb = s48 >= 32u ? (unsigned)a : (unsigned)(a + 1 == W ? 0 : a + 1);
    const unsigned sh = s48 >= 32u ? s48 - 32u : s48;
    plan_w[rt] = wa | (wb << 8) | (sh << 16);
    if constexpr (SUB1) {
      const int d = ka + ((((q + 1) * nb) >> 4) - ((q * nb) >> 4));
      const unsigned slt = d ? 0u : ((0x9E37u * (unsigned)(q + 1)) & 0xFFFFu);
      plan_s[rt >> 1] |= (rt & 1) ? (slt << 16) : slt;
    }
  }

  const __amdgpu_buffer_rsrc_t trs =
      __builtin_amdgcn_make_buffer_rsrc((void*)rr_uniform_ptr(c.tiles), (short)0, 0x7fffffff, 0x31004000);
  unsigned voff[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int idx_q = (ct + 16 * q < W) ? (ct + 16 * q) : 0;
    voff[q] = (unsigned)(sub * W + idx_q) * 4u;
  }
  unsigned* const my_w = w_lds + hf * kConeWaveWords + sub * kConeSubWords;
  const int nsteps = (int)(K >> 7) * 4;
  const float step_scale = h2f(CB == KTQI_CB_CUB ? KTQI_CUB_S : 0x26EE);

  for (;;) {
    if (t == 0) {
      const uint32_t w = atomicAdd(&cp.hdr->next_task, 1u);
      s_widx = w;
      if (w < total_units) s_task = cp.tasks[w >> 2];
    }
    lds_barrier();
    const uint32_t widx = __builtin_amdgcn_readfirstlane(s_widx);
    if (widx >= total_units) break;
    const uint32_t tidx = widx >> 2;
    const int sp = (int)(widx & 3u);

    const uint32_t nq = __builtin_amdgcn_readfirstlane(s_task.nq);
    const size_t strip_pair_base = (size_t)((size_t)s_task.cone_b * 8u + 2u * (unsigned)sp);
    const uint16_t my_mi = (uint32_t)q_lane < nq ? s_task.mi[q_lane] : s_task.mi[0];
    const uint16_t* const my_xr_row = c.xr + (int64_t)my_mi * K;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    rr_cone_dispatch_nq<NW, CB, SUB1>(nq, trs, voff, my_w, my_xr_row, plan_w, plan_s,
                                      strip_pair_base, nt, W, nsteps, hf, ct, elem4, acc);

    if (hf) {
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        if ((uint32_t)q < nq) part[q][lane] = acc[q];
      }
    }
    lds_barrier();
    if (!hf) {
      float* const dst_sp = cp.sp_part + (size_t)tidx * 32u + (size_t)sp;
      for (uint32_t q = 0u; q < nq; ++q) {
        const int j = (int)(s_task.s_row[q] & 127u);
        float z = __fmul_rn(__fadd_rn(acc[q], part[q][lane]), step_scale);
#pragma unroll
        for (int h = 1; h <= 16; h <<= 1) {
          const float peer = __shfl_down(z, h, 32);
          z = (j & h) ? __fsub_rn(z, peer) : __fadd_rn(z, peer);
        }
        if (lane == 0) dst_sp[(size_t)q * 4u] = z;
      }
    }
    lds_barrier();
  }
}

template <int NW, int CB, bool SUB1, class CH = R4dUnchained>
__global__ __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(8, 8))) void rr_score_cone_sp4(KtqiRerankCall c) {
  if constexpr (CH::on) r4d_chain_wait();
  rr_score_cone_sp4_body<NW, CB, SUB1>(c);
  if constexpr (CH::on) r4d_chain_done();
}

__device__ __forceinline__ void rr_fold_cones_body(const KtqiRerankCall& c, uint32_t bx) {
  const KtqiConePtrs cp = cone_ptrs(c.cone_work, c.M * c.R);
  const uint32_t n_tasks = cp.hdr->n_tasks;
  const uint32_t gid = bx * 256u + (uint32_t)threadIdx.x;
  const uint32_t tidx = gid >> 3;
  const uint32_t q = gid & 7u;
  if (tidx >= n_tasks) return;
  const KtqiConeTask* __restrict__ tk = &cp.tasks[tidx];
  if (q >= tk->nq) return;
  const uint32_t s_q = tk->s_row[q];
  const int j = (int)(s_q & 127u);
  const float* const p4 = cp.sp_part + (size_t)tidx * 32u + (size_t)q * 4u;
  const float u0 = (j & 32) ? __fsub_rn(p4[0], p4[1]) : __fadd_rn(p4[0], p4[1]);
  const float u1 = (j & 32) ? __fsub_rn(p4[2], p4[3]) : __fadd_rn(p4[2], p4[3]);
  const float u  = (j & 64) ? __fsub_rn(u0, u1)       : __fadd_rn(u0, u1);
  c.val[(int64_t)tk->mi[q] * c.val_pitch + (int64_t)tk->r_idx[q]] =
      __fmul_rn(__fmul_rn(u, kRS), h2f(c.svh[s_q]));
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(256) void rr_fold_cones_kern(KtqiRerankCall c) {
  if constexpr (CH::on) r4d_chain_wait();
  uint32_t bx = (uint32_t)blockIdx.x;
#ifdef __HIP_DEVICE_COMPILE__
  asm volatile("" : "+s"(bx));
#endif
  rr_fold_cones_body(c, bx);
  if constexpr (CH::on) r4d_chain_done();
}

// Fallback 1-WG-per-(r, m) scorer (used when scratch is absent or geometry exceeds cone limits), with 2-stage VMEM prefetch.
template <int CB, bool EXT_XR, bool SUB1>
__device__ __forceinline__ void rr_score_body(const KtqiRerankCall& c, uint32_t rx, uint32_t my,
                                              unsigned char* lds_raw) {
  const int64_t r = (int64_t)rx, mi = (int64_t)my;
  if (r >= c.R || mi >= c.M) return;
  const int t = (int)threadIdx.x, lane = t & 31;
  const int wave = __builtin_amdgcn_readfirstlane(t >> 5);
  const int64_t g = c.idx_in[mi * c.in_pitch + r];
  if (!rr_valid(g, c)) {
    if (t == 0) c.val[mi * c.val_pitch + r] = -INFINITY;
    return;
  }

  const int W = c.m >> 1;
  const int64_t K = c.K, nt = c.N / 16;
  const uint16_t* xr_row = nullptr;
  unsigned* w_lds = nullptr;
  if constexpr (EXT_XR) {
    xr_row = c.xr + mi * K;
    w_lds = (unsigned*)lds_raw;
  } else {
    uint16_t* xr_lds = (uint16_t*)lds_raw;
    rr_rotate(c, mi, xr_lds, lane, wave);
    lds_barrier();
    xr_row = xr_lds;
    w_lds = (unsigned*)(lds_raw + ((K * 2 + 15) / 16) * 16);
  }
  float* const part = (float*)((unsigned char*)w_lds + kWaveTileLdsBytes);

  const int64_t s = ktqi_rerank_row(g - c.voff, c.N, c.r16), b = s >> 7;
  const int j = (int)(s & 127);
  const int i = t & 127, hf = wave >> 2, sub = (lane >> 4) & 1, ct = lane & 15;
  const int ka = c.m >> 4, nb = c.m & 15, RB = 16 * c.m;

  unsigned plan_w[16];
  [[maybe_unused]] unsigned plan_s[8];
  if constexpr (SUB1) {
#pragma unroll
    for (int q = 0; q < 8; ++q) plan_s[q] = 0u;
  }
#pragma unroll
  for (int rt = 0; rt < 16; ++rt) {
    const int p = tile_pos(rt, ct), q = p & 15;
    const int S = ka * (p + 1) + (p >> 4) * nb + (((q + 1) * nb) >> 4);
    int start = S - 16;
    if (start < 0) start += RB;
    const int a = start >> 5;
    const unsigned s48 = 48u - (unsigned)(start & 31);
    const unsigned wa = (unsigned)a;
    const unsigned wb = s48 >= 32u ? (unsigned)a : (unsigned)(a + 1 == W ? 0 : a + 1);
    const unsigned sh = s48 >= 32u ? s48 - 32u : s48;
    plan_w[rt] = wa | (wb << 8) | (sh << 16);
    if constexpr (SUB1) {
      const int d = ka + ((((q + 1) * nb) >> 4) - ((q * nb) >> 4));
      const unsigned slt = d ? 0u : ((0x9E37u * (unsigned)(q + 1)) & 0xFFFFu);
      plan_s[rt >> 1] |= (rt & 1) ? (slt << 16) : slt;
    }
  }

  const __amdgpu_buffer_rsrc_t trs =
      __builtin_amdgcn_make_buffer_rsrc((void*)rr_uniform_ptr(c.tiles), (short)0, 0x7fffffff, 0x31004000);
  const size_t strip_pair_base = (size_t)(b * 8 + 2 * (wave & 3));
  unsigned voff[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int idx_q = (ct + 16 * q < W) ? (ct + 16 * q) : 0;
    voff[q] = (unsigned)(sub * W + idx_q) * 4u;
  }

  unsigned* const my_w = w_lds + wave * 256 + sub * 64;
  const int nsteps = (int)(K >> 7) * 4;

  auto tile_soff = [&](int step) -> unsigned {
    const int tk = ((step >> 2) << 3) + (hf << 2) + (step & 3);
    return __builtin_amdgcn_readfirstlane(
        (unsigned)(((size_t)tk * (size_t)nt + strip_pair_base) * (size_t)W * 4u));
  };

  {
    const unsigned soff0 = tile_soff(0);
    unsigned ld0[4];
#pragma unroll
    for (int q = 0; q < 4; ++q)
      ld0[q] = __builtin_amdgcn_raw_buffer_load_b32(trs, voff[q], soff0, 0);
#pragma unroll
    for (int q = 0; q < 4; ++q) my_w[ct + 16 * q] = ld0[q];
    wave_lds_fence();
  }

  unsigned ld_p0[4];
  {
    const int s1 = (1 < nsteps) ? 1 : 0;
    const unsigned soff1 = tile_soff(s1);
#pragma unroll
    for (int q = 0; q < 4; ++q)
      ld_p0[q] = __builtin_amdgcn_raw_buffer_load_b32(trs, voff[q], soff1, 0);
  }
  uint4 x0_cur{}, x1_cur{};
  if constexpr (EXT_XR) {
    const int tk0 = hf << 2;
    const uint4* xp0 = (const uint4*)(xr_row + 16 * tk0);
    x0_cur = xp0[0];
    x1_cur = xp0[1];
  }

  float acc = 0.0f;
  for (int step = 0; step < nsteps; ++step) {
    const int s2 = (step + 2 < nsteps) ? (step + 2) : (nsteps - 1);
    const unsigned soff2 = tile_soff(s2);
    unsigned ld_p1[4];
#pragma unroll
    for (int q = 0; q < 4; ++q)
      ld_p1[q] = __builtin_amdgcn_raw_buffer_load_b32(trs, voff[q], soff2, 0);

    uint4 x0_nxt{}, x1_nxt{};
    if constexpr (EXT_XR) {
      const int nxt = (step + 1 < nsteps) ? (step + 1) : step;
      const int tk_nxt = ((nxt >> 2) << 3) + (hf << 2) + (nxt & 3);
      const uint4* xpn = (const uint4*)(xr_row + 16 * tk_nxt);
      x0_nxt = xpn[0];
      x1_nxt = xpn[1];
    } else {
      const int tk_cur = ((step >> 2) << 3) + (hf << 2) + (step & 3);
      const uint4* xpc = (const uint4*)(xr_row + 16 * tk_cur);
      x0_cur = xpc[0];
      x1_cur = xpc[1];
    }

    float xf[16];
    unpack_xf16(x0_cur, x1_cur, xf);
    const unsigned* const tw = my_w + (step & 1) * 128;
#pragma unroll
    for (int rt = 0; rt < 16; ++rt) {
      const unsigned pw = plan_w[rt];
      const unsigned wa = pw & 0xFFu;
      const unsigned wb = (pw >> 8) & 0xFFu;
      const unsigned sh = pw >> 16;
      unsigned state = __builtin_amdgcn_alignbit(tw[wa], tw[wb], sh) & 0xFFFFu;
      if constexpr (SUB1) {
        const unsigned slt = (rt & 1) ? (plan_s[rt >> 1] >> 16) : (plan_s[rt >> 1] & 0xFFFFu);
        state ^= slt;
      }
      acc = fmaf(value_of<CB>(state), xf[rt], acc);
    }

    unsigned* const dst_w = my_w + ((step + 1) & 1) * 128;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      dst_w[ct + 16 * q] = ld_p0[q];
      ld_p0[q] = ld_p1[q];
    }
    if constexpr (EXT_XR) {
      x0_cur = x0_nxt;
      x1_cur = x1_nxt;
    }
    wave_lds_fence();
  }

  if (hf) part[i] = acc;
  lds_barrier();
  if (!hf) {
    float z = __fmul_rn(__fadd_rn(acc, part[i]), h2f(CB == KTQI_CB_CUB ? KTQI_CUB_S : 0x26EE));
#pragma unroll
    for (int h = 1; h <= 16; h <<= 1) {
      const float peer = __shfl_down(z, h, 32);
      z = (j & h) ? __fsub_rn(z, peer) : __fadd_rn(z, peer);
    }
    if (lane == 0) part[128 + wave] = z;
  }
  lds_barrier();
  if (t == 0) {
    const float u0 = (j & 32) ? __fsub_rn(part[128], part[129]) : __fadd_rn(part[128], part[129]);
    const float u1 = (j & 32) ? __fsub_rn(part[130], part[131]) : __fadd_rn(part[130], part[131]);
    const float u  = (j & 64) ? __fsub_rn(u0, u1)               : __fadd_rn(u0, u1);
    c.val[mi * c.val_pitch + r] = __fmul_rn(__fmul_rn(u, kRS), h2f(c.svh[s]));
  }
}

template <int CB, bool EXT_XR, bool SUB1, class CH = R4dUnchained>
__global__ __launch_bounds__(256) void rr_score(KtqiRerankCall c) {
  if constexpr (CH::on) r4d_chain_wait();
  const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
  const uint32_t ur = __builtin_amdgcn_readfirstlane((uint32_t)c.R);
  uint32_t bx = (ur == 32u) ? (lin & 31u) : (lin % ur);
  uint32_t by = (ur == 32u) ? (lin >> 5) : (lin / ur);
#ifdef __HIP_DEVICE_COMPILE__
  asm volatile("" : "+s"(bx), "+s"(by));
#endif
  extern __shared__ unsigned char lds_raw[];
  rr_score_body<CB, EXT_XR, SUB1>(c, bx, by, lds_raw);
  if constexpr (CH::on) r4d_chain_done();
}

__device__ __forceinline__ bool better(float va, int ia, int ca, float vb, int ib, int cb) {
  if (va != va) va = -INFINITY;
  if (vb != vb) vb = -INFINITY;
  return va > vb || (va == vb && (ia < ib || (ia == ib && ca < cb)));
}

// Single-wave register sort for R <= 32 (zero LDS, zero barriers, safe in-place idx == idx_in).
__device__ __forceinline__ void rr_sort32_body(const KtqiRerankCall& c, uint32_t bx) {
  const int64_t mi = (int64_t)bx;
  if (mi >= c.M) return;
  const int t = (int)threadIdx.x, R = (int)c.R;
  int my_id = -1;
  int my_ok = 0;
  float my_v = -INFINITY;
  if (t < R) {
    const int64_t gi = c.idx_in[mi * c.in_pitch + t];
    my_id = (int)gi;
    my_ok = rr_valid(gi, c) ? 1 : 0;
    my_v  = c.val[mi * c.val_pitch + t];
  }
  const unsigned ok_mask = __builtin_amdgcn_ballot_w32(my_ok != 0);
  const int nv = __popc(ok_mask);
  int rank = -1;
  if (my_ok) {
    rank = 0;
    for (int d = 0; d < R; ++d) {
      const float dv = __shfl(my_v, d, 32);
      const int   di = __shfl(my_id, d, 32);
      if (d != t && ((ok_mask >> d) & 1u) && better(dv, di, d, my_v, my_id, t)) ++rank;
    }
  }
  if (rank >= 0) {
    c.idx[mi * c.idx_pitch + rank] = my_id;
    c.val[mi * c.val_pitch + rank] = my_v;
    if (c.pairs) {
      float* p = c.pairs + (mi * c.R + rank) * 2;
      p[0] = __builtin_bit_cast(float, my_id);
      p[1] = my_v;
    }
  }
  if (t >= nv && t < R) {
    c.idx[mi * c.idx_pitch + t] = -1;
    c.val[mi * c.val_pitch + t] = -INFINITY;
    if (c.pairs) {
      float* p = c.pairs + (mi * c.R + t) * 2;
      p[0] = __builtin_bit_cast(float, -1);
      p[1] = -INFINITY;
    }
  }
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(32) void rr_sort32(KtqiRerankCall c) {
  if constexpr (CH::on) r4d_chain_wait();
  uint32_t bx = (uint32_t)blockIdx.x;
#ifdef __HIP_DEVICE_COMPILE__
  asm volatile("" : "+s"(bx));
#endif
  rr_sort32_body(c, bx);
  if constexpr (CH::on) r4d_chain_done();
}

__device__ __forceinline__ void rr_sort_body(const KtqiRerankCall& c, uint32_t bx) {
  const int64_t mi = (int64_t)bx;
  if (mi >= c.M) return;
  __shared__ float v[KTQI_RERANK_MAX_R];
  __shared__ int id[KTQI_RERANK_MAX_R], ok[KTQI_RERANK_MAX_R];
  __shared__ int nv;
  const int t = (int)threadIdx.x, R = (int)c.R;
  if (t == 0) nv = 0;
  if (t < R) {
    const int64_t gi = c.idx_in[mi * c.in_pitch + t];
    id[t] = (int)gi;
    ok[t] = rr_valid(gi, c);
    v[t] = c.val[mi * c.val_pitch + t];
  }
  __syncthreads();
  int rank = -1;
  if (t < R && ok[t]) {
    rank = 0;
    for (int d = 0; d < R; ++d)
      if (d != t && ok[d] && better(v[d], id[d], d, v[t], id[t], t)) ++rank;
    atomicAdd(&nv, 1);
  }
  __syncthreads();
  if (rank >= 0) {
    c.idx[mi * c.idx_pitch + rank] = id[t];
    c.val[mi * c.val_pitch + rank] = v[t];
    if (c.pairs) {
      float* p = c.pairs + (mi * c.R + rank) * 2;
      p[0] = __builtin_bit_cast(float, id[t]);
      p[1] = v[t];
    }
  }
  if (t >= nv && t < R) {
    c.idx[mi * c.idx_pitch + t] = -1;
    c.val[mi * c.val_pitch + t] = -INFINITY;
    if (c.pairs) {
      float* p = c.pairs + (mi * c.R + t) * 2;
      p[0] = __builtin_bit_cast(float, -1);
      p[1] = -INFINITY;
    }
  }
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(256) void rr_sort(KtqiRerankCall c) {
  if constexpr (CH::on) r4d_chain_wait();
  uint32_t bx = (uint32_t)blockIdx.x;
#ifdef __HIP_DEVICE_COMPILE__
  asm volatile("" : "+s"(bx));
#endif
  rr_sort_body(c, bx);
  if constexpr (CH::on) r4d_chain_done();
}

template <int CB, class CH>
const void* rr_pick_score(bool ext_xr, bool sub1) {
  if (ext_xr) return sub1 ? (const void*)rr_score<CB, true, true, CH>
                          : (const void*)rr_score<CB, true, false, CH>;
  return sub1 ? (const void*)rr_score<CB, false, true, CH>
              : (const void*)rr_score<CB, false, false, CH>;
}

template <int CB, class CH>
const void* rr_pick_score_cone_sp4(int W, bool sub1) {
  if (W <= 32) {
    return sub1 ? (const void*)rr_score_cone_sp4<2, CB, true, CH>
                : (const void*)rr_score_cone_sp4<2, CB, false, CH>;
  }
  if (W <= 48) {
    return sub1 ? (const void*)rr_score_cone_sp4<3, CB, true, CH>
                : (const void*)rr_score_cone_sp4<3, CB, false, CH>;
  }
  return sub1 ? (const void*)rr_score_cone_sp4<4, CB, true, CH>
              : (const void*)rr_score_cone_sp4<4, CB, false, CH>;
}

}  // namespace

extern "C" int ktqi_rerank_rotate_rows(const KtqiRerankCall* c, uint16_t* out, void* stream) {
  if (!c || !out || c->M < 1 || c->K % 128) return RAD_E_SHAPE;
  KtqiRerankCall arg;
  std::memcpy(&arg, c, sizeof arg);
  uint16_t* dst = out;
  void* kargs[] = {&arg, &dst};
  const unsigned gx = rr_cliff_rows((unsigned)c->M, 1u, 8u);
  return hipLaunchKernel((const void*)rr_rotate_only, dim3(gx), dim3(256), kargs, 0,
                         (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int ktqi_launch_rerank(const KtqiRerankCall* c, void* stream) {
  if (!c || c->M < 0 || c->R < 1 || c->R > KTQI_RERANK_MAX_R || c->K % 128 || c->N % 128 || !ktqi_cb_rate_ok(c->cb, c->m))
    return RAD_E_SHAPE;
  if (c->M == 0) return RAD_OK;
  if (c->M > 65535) return RAD_E_SHAPE;
  if (c->cb != KTQI_CB_MAD && c->cb != KTQI_CB_CUB) return RAD_E_INVAL;

  const hipStream_t st = (hipStream_t)stream;
  const bool use_chain = c->chain != 0 && c->M <= KTQI_CHAIN_MAX_M;
  const bool ext_xr = c->xr != nullptr;
  const bool sub1 = c->m < 16;
  const int64_t mr = c->M * c->R;
  const int64_t n_cones = c->N / 128;
  const bool use_cones = ext_xr && c->cone_work != nullptr &&
                         n_cones <= KTQI_RR_MAX_CONES &&
                         c->M <= KTQI_RR_MAX_ITEMS / c->R &&
                         c->M > 1 && mr >= 64;

  KtqiRerankCall arg;
  std::memcpy(&arg, c, sizeof arg);
  void* kargs[] = {&arg};

  if (ext_xr) {
    const void* rot_fn = use_chain ? (const void*)rr_rotate_kern<r4dchain>
                                   : (const void*)rr_rotate_kern<R4dUnchained>;
    const unsigned rgx = rr_cliff_rows((unsigned)c->M, 1u, 8u);
    if (hipLaunchKernel(rot_fn, dim3(rgx), dim3(256), kargs, 0, st) != hipSuccess)
      return RAD_E_DEVICE;
  }

  if (use_cones) {
    const void* build_fn = use_chain ? (const void*)rr_build_cones_kern<r4dchain>
                                     : (const void*)rr_build_cones_kern<R4dUnchained>;
    if (hipLaunchKernel(build_fn, dim3(1u), dim3(256), kargs, 0, st) != hipSuccess)
      return RAD_E_DEVICE;

    const int64_t max_tasks = mr < (n_cones + mr / KTQI_RR_CONE_Q) ? mr : (n_cones + mr / KTQI_RR_CONE_Q);
    const uint64_t max_units = (uint64_t)(max_tasks > 0 ? max_tasks : 1) * 4ull;
    unsigned sp4_gx = (unsigned)(max_units < (uint64_t)kSp4MaxWgs ? max_units : (uint64_t)kSp4MaxWgs);
    sp4_gx = rr_cliff_rows(sp4_gx, 1u, 2u);
    const int W = c->m >> 1;
    const void* cone_fn = (c->cb == KTQI_CB_CUB)
        ? (use_chain ? rr_pick_score_cone_sp4<KTQI_CB_CUB, r4dchain>(W, false)
                     : rr_pick_score_cone_sp4<KTQI_CB_CUB, R4dUnchained>(W, false))
        : (use_chain ? rr_pick_score_cone_sp4<KTQI_CB_MAD, r4dchain>(W, sub1)
                     : rr_pick_score_cone_sp4<KTQI_CB_MAD, R4dUnchained>(W, sub1));
    if (hipLaunchKernel(cone_fn, dim3(sp4_gx), dim3(64), kargs, 0, st) != hipSuccess)
      return RAD_E_DEVICE;

    const uint64_t max_qslots = (uint64_t)(max_tasks > 0 ? max_tasks : 1) * (uint64_t)KTQI_RR_CONE_Q;
    unsigned fold_gx = (unsigned)((max_qslots + 255ull) / 256ull);
    fold_gx = rr_cliff_rows(fold_gx, 1u, 8u);
    const void* fold_fn = use_chain ? (const void*)rr_fold_cones_kern<r4dchain>
                                    : (const void*)rr_fold_cones_kern<R4dUnchained>;
    if (hipLaunchKernel(fold_fn, dim3(fold_gx), dim3(256), kargs, 0, st) != hipSuccess)
      return RAD_E_DEVICE;
  } else {
    const size_t xr_lds = ext_xr ? 0u : (size_t)((c->K * 2 + 15) / 16) * 16;
    const size_t lds = xr_lds + kWaveTileLdsBytes + kPartLdsBytes;
    if (lds > 65536) return RAD_E_SHAPE;
    const void* score_fn = (c->cb == KTQI_CB_CUB)
        ? (use_chain ? rr_pick_score<KTQI_CB_CUB, r4dchain>(ext_xr, false)
                     : rr_pick_score<KTQI_CB_CUB, R4dUnchained>(ext_xr, false))
        : (use_chain ? rr_pick_score<KTQI_CB_MAD, r4dchain>(ext_xr, sub1)
                     : rr_pick_score<KTQI_CB_MAD, R4dUnchained>(ext_xr, sub1));
    const unsigned sgx1d = rr_cliff_rows((unsigned)(c->R * c->M), 1u, 8u);
    if (hipLaunchKernel(score_fn, dim3(sgx1d), dim3(256), kargs, lds, st) != hipSuccess)
      return RAD_E_DEVICE;
  }

  if (c->R <= 32) {
    const void* sort32_fn = use_chain ? (const void*)rr_sort32<r4dchain>
                                      : (const void*)rr_sort32<R4dUnchained>;
    const unsigned sort_gx = rr_cliff_rows((unsigned)c->M, 1u, 1u);
    return hipLaunchKernel(sort32_fn, dim3(sort_gx), dim3(32), kargs, 0, st) == hipSuccess
               ? RAD_OK : RAD_E_DEVICE;
  }
  const void* sort_fn = use_chain ? (const void*)rr_sort<r4dchain>
                                  : (const void*)rr_sort<R4dUnchained>;
  const unsigned sort_gx = rr_cliff_rows((unsigned)c->M, 1u, 8u);
  return hipLaunchKernel(sort_fn, dim3(sort_gx), dim3(256), kargs, 0, st) == hipSuccess
             ? RAD_OK : RAD_E_DEVICE;
}
