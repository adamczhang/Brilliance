/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Dylan Johnston
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * SPDX-FileCopyrightText: Copyright 2026 rkcth
 * SPDX-FileCopyrightText: Copyright 2026 Nunze
 * Derived from Dyluhn/radiance-exl3, modified for KTQ. */
// ktqi_moe.hip.h -- Routed-expert GEMM kernels (moe_ktq_gate_up, moe_ktq_up, moe_ktq_down,
// moe_ktq_gate_up_mod4, moe_ktq_up_mod4, moe_ktq_down_mod4, moe_ktq_down_gather; include/ktqi_moe_abi.h) on gfx1201.
// Parameterizes trellis decode by rate policy R (ktqi_rate.hip.h) so this file stays codebook-free.
// Included by ktqi_moe_mad_int.hip and ktqi_moe_mad_frac.hip, which instantiate and export launches.
//
// LINEAGE. radiance-exl3's exl3r4d MoE library (Dylan Johnston, Apache-2.0; skeleton tcclaviger's libr4d fork), as this
// fork carried it until 9ddc84aa cut it to the dense linear, and as mikoskinen/r9700-exact-serving and
// Dad_Vibes/radiance-ds4.1-vibes (exl3/kernels/exl3r4d) continued it. Kept, function for function, through the device
// code that survived the cut (ktqr4d_common.hip.h): rotate128, the transposed wmma(weight, activation) with decode in
// registers, the 128-point output rotation (had16_lane, had_tiles), EPI 1 (h = f16(silu(gate) * up), and its h_rot
// rotation by down's suh), EPI 2 (bf16 y), WTAB addressing (planes_of: a pointer an expert a plane, two parity
// classes), a workgroup owning one expert's run. moe_pass below is that library's moe_pass in the form the dense
// linear's nt_pass kept (buffer loads, PF stages, MT tiles a workgroup).
//
// WHAT IS DIFFERENT FROM THAT LIBRARY:
//   * the weight is the ktqi record at any rate (R), not an integer-K uK plane with K a template int and three
//     codebooks; the mad-only shortcuts of the dense decode form (DQ: grid indices into the WMMA) are NOT used here,
//     so a codebook is exactly R::decode;
//   * UNITS vs direct LDS run resolution: in prefill (rw != 16), a small kernel (ktqi_moe_units_kernel) turns
//     expert_offset into a table of units once a launch and zeroes unowned rows; in decode (rw == 16), each
//     workgroup resolves its unit directly from expert_offset in LDS without launching ktqi_moe_units_kernel, and
//     blockIdx.y == 0 zeroes unowned rows per column block;
//   * two forms only: DECODE (a pass of <= 16 tokens: one 16-row tile per workgroup, ktqi_moe_prep_kernel rotates rows
//     once per active unit when rot != 0 and down with h_rot = 1 skips prep) and PREFILL (KTQI_MOE_MT tiles per
//     workgroup, rows rotated once by ktqi_moe_prep_kernel). Not ported: fused gate_up_down, prep_gu / a_rot,
//     staged / stream K loops, and persistent (WGB / WGQ / PDN) launches.
//
// THE ARITHMETIC of a row is the dense linear's (ktqi_nt.hip.h nt_pass): the same rotate128, the same decode, one
// WMMA a 16 k in ascending order from zero, epilogue_block. gate_up: EPI 1 (MATS 2); down: EPI 2 with EPIC.
#pragma once
#include <hip/hip_runtime.h>
#include <atomic>
#include <cstring>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "ktqr4d_common.hip.h"
#include "ktqi_rate.hip.h"
#include "ktqi_a8q.hip.h"
#include "ktqi_moe_dev.h"
#include "ktqi_chain.hip.h"

#ifndef KTQR4D_NT
#define KTQR4D_NT 1
#endif

static inline bool ktqi_chain_unbounded() {
  static std::atomic<int> cached{-1};
  int v = cached.load(std::memory_order_relaxed);
  if (v < 0) {
    const char* s = getenv("RADIANCE_CHAIN_UNBOUNDED");
    v = (s && s[0] == '0' && !s[1]) ? 0 : 1;
    cached.store(v, std::memory_order_relaxed);
  }
  return v != 0;
}

static_assert(sizeof(KtqiMoe) <= RAD_CHAIN_KARG_OFF, "KtqiMoe must fit before RAD_CHAIN_KARG_OFF");
static_assert(sizeof(KtqiMoe) <= 512, "KtqiMoe + implicit kernargs must fit in 768 B AQL slot");

#ifndef KTQI_MOE_NPW     // column tiles a wave: gate_up 16 waves a workgroup (two matrices), down 4
#define KTQI_MOE_NPW 2
#endif
#ifndef KTQI_MOE_PF      // load stages of the K loop
#define KTQI_MOE_PF 2
#endif
#ifndef KTQI_MOE_DOT_PF  // the same for moe_dot_pass at one matrix (up, down)
#define KTQI_MOE_DOT_PF 4
#endif
#ifndef KTQI_MOE_DOT_ROWS
#define KTQI_MOE_DOT_ROWS 2
#endif
#define KTQI_MOE_KCTR_N 4096
#define KTQI_MOE_DOT_LDS 8448   // moe_dot_pass's staged activations, B: 16 blocks of 128 K, every byte replicated to a dword
#define KTQI_MOE_SSUH_SLOTS 256
#define KTQI_MOE_SSUH_GEN_IDX (KTQI_MOE_SSUH_SLOTS * 8)

extern "C" unsigned* ktqi_kctr_for_shared(void* stream, const void* key);
#ifdef KTQI_MOE_SHARED_IMPL
#include "ktqi_slot_table.h"
static __device__ unsigned ktqi_moe_ssuh_state[KTQI_MOE_SSUH_SLOTS * 8];
static __device__ unsigned* ktqi_moe_ssuh_host_base = nullptr;
static KtqiSlotTable<KTQI_MOE_SSUH_SLOTS, 2048, 1024> g_moe_ssuh_tab;
static std::mutex g_moe_ssuh_host_mu;
static std::atomic<unsigned*> g_moe_ssuh_dev_base[64]{};
static std::atomic<unsigned*> g_moe_ssuh_host_cpu[64]{};
static bool g_moe_ssuh_host_failed[64]{};

static void ktqi_moe_ssuh_ensure_host(int dev) {
  if (g_moe_ssuh_host_cpu[dev].load(std::memory_order_acquire)) return;
  std::lock_guard<std::mutex> lk(g_moe_ssuh_host_mu);
  if (g_moe_ssuh_host_cpu[dev].load(std::memory_order_relaxed) || g_moe_ssuh_host_failed[dev]) return;
  void* hptr = nullptr;
  const size_t bytes = ((size_t)KTQI_MOE_SSUH_GEN_IDX + 1u) * sizeof(unsigned);
  unsigned flags = hipHostMallocMapped;
#ifdef hipHostMallocCoherent
  flags |= hipHostMallocCoherent;
#endif
  if (hipHostMalloc(&hptr, bytes, flags) != hipSuccess || !hptr) {
    g_moe_ssuh_host_failed[dev] = true;
    return;
  }
  void* dptr = nullptr;
  if (hipHostGetDevicePointer(&dptr, hptr, 0) != hipSuccess || !dptr) {
    (void)hipHostFree(hptr);
    g_moe_ssuh_host_failed[dev] = true;
    return;
  }
  memset(hptr, 0, bytes);
  ((unsigned*)hptr)[KTQI_MOE_SSUH_GEN_IDX] = 1u;
  unsigned* const hgpu = (unsigned*)dptr;
  if (hipMemcpyToSymbol(HIP_SYMBOL(ktqi_moe_ssuh_host_base), &hgpu, sizeof(hgpu)) != hipSuccess) {
    (void)hipHostFree(hptr);
    g_moe_ssuh_host_failed[dev] = true;
    return;
  }
  g_moe_ssuh_host_cpu[dev].store((unsigned*)hptr, std::memory_order_release);
}

extern "C" unsigned* ktqi_moe_ssuh_slot_for_shared(void* stream, const void* key) {
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return nullptr;
  ktqi_moe_ssuh_ensure_host(dev);
  if (!g_moe_ssuh_host_cpu[dev].load(std::memory_order_acquire)) return nullptr;
  return g_moe_ssuh_tab.lookup_or_alloc(dev, stream, key, 8, [dev]() -> unsigned* {
    unsigned* db = g_moe_ssuh_dev_base[dev].load(std::memory_order_relaxed);
    if (!db) {
      void* base = nullptr;
      if (hipGetSymbolAddress(&base, HIP_SYMBOL(ktqi_moe_ssuh_state)) != hipSuccess || !base) return nullptr;
      db = (unsigned*)base;
      g_moe_ssuh_dev_base[dev].store(db, std::memory_order_release);
    }
    return db;
  });
}
extern "C" void ktqi_moe_ssuh_freed(const void* base, int64_t bytes) {
  g_moe_ssuh_tab.freed_cb(base, bytes, [](int, int) {});
  /* Bump the coherent device-readable generation counter in host-mapped memory rather than
   * mutating KtqiMoe.ew_pitch (byte 504), keeping graph-captured prefill kernargs invariant. */
  for (int d = 0; d < 64; ++d) {
    unsigned* const hcpu = g_moe_ssuh_host_cpu[d].load(std::memory_order_acquire);
    if (!hcpu) continue;
    if (__atomic_add_fetch(&hcpu[KTQI_MOE_SSUH_GEN_IDX], 1u, __ATOMIC_RELEASE) == 0u)
      __atomic_add_fetch(&hcpu[KTQI_MOE_SSUH_GEN_IDX], 1u, __ATOMIC_RELEASE);
  }
}

static __device__ __forceinline__ uint32_t ktqi_moe_ssuh_cur_gen() {
  unsigned* const hbase = ktqi_moe_ssuh_host_base;
  if (!hbase) return 0u;
  return __hip_atomic_load(&hbase[KTQI_MOE_SSUH_GEN_IDX], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

static __device__ __forceinline__ void ktqi_moe_ssuh_sigs(
    const KtqiMoe& q, uint32_t gen, uint64_t& sig0, uint64_t& sig1, uint64_t& sig2) {
  const Ktqr4dGemm& p = q.q.g;
  const int ne = p.n_expert;
  const int nc_raw = p.n_class;
  if (nc_raw < 0) {
    const KargKtqr4dRk& R = ktqi_karg_rk<Ktqr4dGemm>();
    const int nc = R.n_chunks;
    sig0 = 0x524B535355480001ull;
    sig1 = ((uint64_t)(uint32_t)nc << 32) | (uint64_t)(uint32_t)R.chunk_exp;
#pragma unroll
    for (int ci = 0; ci < 8; ++ci) {
      if (ci < nc) {
        const uint64_t mix = (uint64_t)(ci + 1) * 0x9E3779B97F4A7C15ull;
        const uint64_t up = (uint64_t)(uintptr_t)R.up_blob[ci];
        sig0 ^= up * mix;
        sig1 ^= (up >> 7) * mix;
      }
    }
    sig2 = ((uint64_t)gen << 32) |
           (((uint64_t)(uint32_t)ne & 0xFFFFu) << 16) |
           ((uint64_t)(uint32_t)(R.fixed_dim >> 7) & 0xFFFFu);
    return;
  }
  const KargKtqr4dCls& C0 = ktqi_karg_cls<Ktqr4dGemm>(0);
  sig0 = (uint64_t)(uintptr_t)C0.suh ^ ((uint64_t)C0.suh_s0 << 48);
  sig1 = (uint64_t)(uintptr_t)C0.suh1 ^ ((uint64_t)C0.suh1_s0 << 48) ^ ((uint64_t)(unsigned)q.gate_up << 47);
#pragma unroll
  for (int c = 1; c < 4; ++c) {
    if (c < nc_raw) {
      const KargKtqr4dCls& C = ktqi_karg_cls<Ktqr4dGemm>(c);
      const uint64_t mix = (uint64_t)(c + 1) * 0x9E3779B97F4A7C15ull;
      sig0 ^= ((uint64_t)(uintptr_t)C.suh ^ (uint64_t)C.suh_s0) * mix;
      sig1 ^= ((uint64_t)(uintptr_t)C.suh1 ^ (uint64_t)C.suh1_s0) * mix;
    }
  }
  sig2 = ((uint64_t)gen << 32) |
         (((uint64_t)(uint32_t)ne & 0xFFFFu) << 16) |
         ((uint64_t)(uint32_t)(C0.cols >> 7) & 0xFFFFu);
}

static void ktqi_moe_ssuh_sigs_host(
    const KtqiMoe& q, uint32_t gen, uint64_t& sig0, uint64_t& sig1, uint64_t& sig2) {
  const Ktqr4dGemm& p = q.q.g;
  const int ne = p.n_expert;
  const int nc_raw = p.n_class;
  if (nc_raw < 0) {
    const Ktqr4dRk& R = p.rk;
    const int nc = R.n_chunks;
    sig0 = 0x524B535355480001ull;
    sig1 = ((uint64_t)(uint32_t)nc << 32) | (uint64_t)(uint32_t)R.chunk_exp;
    for (int ci = 0; ci < 8; ++ci) {
      if (ci < nc) {
        const uint64_t mix = (uint64_t)(ci + 1) * 0x9E3779B97F4A7C15ull;
        const uint64_t up = (uint64_t)(uintptr_t)R.up_blob[ci];
        sig0 ^= up * mix;
        sig1 ^= (up >> 7) * mix;
      }
    }
    sig2 = ((uint64_t)gen << 32) |
           (((uint64_t)(uint32_t)ne & 0xFFFFu) << 16) |
           ((uint64_t)(uint32_t)(R.fixed_dim >> 7) & 0xFFFFu);
    return;
  }
  const Ktqr4dCls& C0 = p.cls[0];
  sig0 = (uint64_t)(uintptr_t)C0.suh ^ ((uint64_t)C0.suh_s0 << 48);
  sig1 = (uint64_t)(uintptr_t)C0.suh1 ^ ((uint64_t)C0.suh1_s0 << 48) ^ ((uint64_t)(unsigned)q.gate_up << 47);
  for (int c = 1; c < 4; ++c) {
    if (c < nc_raw) {
      const Ktqr4dCls& C = p.cls[c];
      const uint64_t mix = (uint64_t)(c + 1) * 0x9E3779B97F4A7C15ull;
      sig0 ^= ((uint64_t)(uintptr_t)C.suh ^ (uint64_t)C.suh_s0) * mix;
      sig1 ^= ((uint64_t)(uintptr_t)C.suh1 ^ (uint64_t)C.suh1_s0) * mix;
    }
  }
  sig2 = ((uint64_t)gen << 32) |
         (((uint64_t)(uint32_t)ne & 0xFFFFu) << 16) |
         ((uint64_t)(uint32_t)(C0.cols >> 7) & 0xFFFFu);
}

/* Lock-free host seqlock lookup of the GPU-probed SSUH verdict for dev_slot:
 * returns 0 (cold/updating -> dual-launch), 1 (per-expert suh -> single non-SSUH launch),
 * or 2 (shared suh -> single SSUH launch). Never synchronizes the stream. */
extern "C" int ktqi_moe_ssuh_host_verdict_shared(const KtqiMoe* q, const unsigned* dev_slot) {
  if (!q || !dev_slot) return 0;
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return 0;
  unsigned* const db = g_moe_ssuh_dev_base[dev].load(std::memory_order_acquire);
  unsigned* const hcpu = g_moe_ssuh_host_cpu[dev].load(std::memory_order_acquire);
  if (!db || !hcpu) return 0;
  const ptrdiff_t elem_off = dev_slot - db;
  if (elem_off < 0 || elem_off >= (ptrdiff_t)(KTQI_MOE_SSUH_SLOTS * 8) || (elem_off & 7) != 0) return 0;
  const uint32_t cur_gen = __atomic_load_n(&hcpu[KTQI_MOE_SSUH_GEN_IDX], __ATOMIC_ACQUIRE);
  if (cur_gen == 0u) return 0;
  uint64_t sig0 = 0, sig1 = 0, sig2 = 0;
  ktqi_moe_ssuh_sigs_host(*q, cur_gen, sig0, sig1, sig2);
  const unsigned* const hslot = hcpu + elem_off;
  const unsigned s1 = __atomic_load_n(&hslot[7], __ATOMIC_ACQUIRE);
  if (s1 == 0u || (s1 & 1u) != 0u) return 0;
  const uint64_t r0 = (uint64_t)__atomic_load_n(&hslot[0], __ATOMIC_RELAXED) |
                      ((uint64_t)__atomic_load_n(&hslot[1], __ATOMIC_RELAXED) << 32);
  const uint64_t r1 = (uint64_t)__atomic_load_n(&hslot[2], __ATOMIC_RELAXED) |
                      ((uint64_t)__atomic_load_n(&hslot[3], __ATOMIC_RELAXED) << 32);
  const uint64_t r2 = (uint64_t)__atomic_load_n(&hslot[4], __ATOMIC_RELAXED) |
                      ((uint64_t)__atomic_load_n(&hslot[5], __ATOMIC_RELAXED) << 32);
  const unsigned rst = __atomic_load_n(&hslot[6], __ATOMIC_RELAXED);
  std::atomic_thread_fence(std::memory_order_acquire);
  const unsigned s2 = __atomic_load_n(&hslot[7], __ATOMIC_ACQUIRE);
  if (s1 != s2 || r0 != sig0 || r1 != sig1 || r2 != sig2) return 0;
  return (rst == 1u || rst == 2u) ? (int)rst : 0;
}

#else
extern "C" unsigned* ktqi_moe_ssuh_slot_for_shared(void* stream, const void* key);
extern "C" int ktqi_moe_ssuh_host_verdict_shared(const KtqiMoe* q, const unsigned* dev_slot);
#endif

/* Agent-scope coherent read of the cached shared-suh state (2 = all experts and suh1 bitwise equal). */
static __device__ __forceinline__ bool ktqi_moe_ssuh_is_shared(const KtqiMoe& q) {
  unsigned* const sf = ktqi_moe_ssuh_flag(&q);
  if (!sf) return false;
  const unsigned st = __hip_atomic_load(&sf[6], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
  return __builtin_amdgcn_readfirstlane((int)st) == 2;
}

typedef __attribute__((address_space(1))) const int32_t* gi32;
typedef __attribute__((address_space(1))) const float* gf32;
typedef __attribute__((address_space(1))) const uint16_t* gu16;
typedef __attribute__((address_space(1))) const v4f* gv4f;
typedef __attribute__((address_space(1))) const v4u* gv4u;
typedef int32_t v2i __attribute__((ext_vector_type(2)));
typedef int32_t v4i __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) const v4i* gv4i;

/* Map routed slot index f to token index f / top_k via precomputed reciprocal inv_k (0 when top_k == 1). */
static __device__ __forceinline__ uint32_t moe_slot_token(uint32_t f, uint32_t inv_k) {
  return inv_k ? __umulhi(f, inv_k) : f;
}

/* Resolve workgroup unit u directly from off[0 .. ne] using extern LDS (NWAVES + 4 ints).
 * Every workgroup hits the same uniform barriers before returning false for u >= total_units
 * and after reading s_sel so faster waves cannot overwrite LDS before slower waves read s_sel. */
template <int NTH>
static __device__ __forceinline__ bool ktqi_moe_find_unit_raw(const int32_t* off_raw, int ne, int T, int rw,
                                                               int max_units, int u, float* lds, int& e_out,
                                                               int& rc_out, int& r1_out) {
  static_assert(NTH % WAVE32 == 0, "NTH must be a multiple of WAVE32");
  constexpr int NWAVES = NTH / WAVE32;
  const int tid = (int)threadIdx.x;
  const int lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  const gi32 off_ptr = (gi32)ktqi_uniform_ptr(off_raw);
  int* s_wave = (int*)lds;
  int* s_sel = s_wave + NWAVES;
  if (ne <= NTH) {
    const int o0 = (tid < ne) ? min(max(off_ptr[tid], 0), T) : 0;
    const int next_o0 = __builtin_amdgcn_ds_bpermute(((lane + 1) & 31) << 2, o0);
    int o1 = o0;
    if (tid < ne) {
      const int raw1 = (lane < WAVE32 - 1 && tid + 1 < ne) ? next_o0 : off_ptr[tid + 1];
      o1 = min(max(raw1, o0), T);
    }
    const int sum = (tid < ne && o1 > o0) ? ((rw == 16) ? ((o1 - o0 + 15) >> 4) : ((o1 - o0 + rw - 1) / rw)) : 0;
    const int inc = ktqi_wave_prefix_i32(sum, lane);
    if (lane == WAVE32 - 1) s_wave[wave] = inc;
    lds_barrier();
    int wbase = 0, total_units = 0;
#pragma unroll
    for (int w = 0; w < NWAVES; w++) {
      const int sw = s_wave[w];
      total_units += sw;
      if (w < wave) wbase += sw;
    }
    total_units = __builtin_amdgcn_readfirstlane(min(total_units, max_units));
    const int my_start = wbase + inc - sum;
    if (u < total_units && u >= my_start && u < my_start + sum) {
      const int rem = u - my_start;
      const int rc = o0 + (rw == 16 ? (rem << 4) : rem * rw);
      s_sel[0] = tid;
      s_sel[1] = rc;
      s_sel[2] = min(rc + rw, o1);
    }
    lds_barrier();
    if (u >= total_units) return false;
    e_out = __builtin_amdgcn_readfirstlane(s_sel[0]);
    rc_out = __builtin_amdgcn_readfirstlane(s_sel[1]);
    r1_out = __builtin_amdgcn_readfirstlane(s_sel[2]);
    lds_barrier();
    return true;
  }
  if (ne == NTH * 2) {
    const int e0 = tid * 2;
    int o0 = 0, o1 = 0;
    if (((uintptr_t)off_ptr & 7u) == 0u) {
      const v2i v = *(const __attribute__((address_space(1))) v2i*)(off_ptr + e0);
      o0 = min(max(v[0], 0), T);
      o1 = min(max(v[1], o0), T);
    } else {
      o0 = min(max(off_ptr[e0], 0), T);
      o1 = min(max(off_ptr[e0 + 1], o0), T);
    }
    const int next_o0 = __builtin_amdgcn_ds_bpermute(((lane + 1) & 31) << 2, o0);
    const int raw2 = (lane < WAVE32 - 1) ? next_o0 : off_ptr[e0 + 2];
    const int o2 = min(max(raw2, o1), T);
    const int c0 = (o1 > o0) ? ((rw == 16) ? ((o1 - o0 + 15) >> 4) : ((o1 - o0 + rw - 1) / rw)) : 0;
    const int c1 = (o2 > o1) ? ((rw == 16) ? ((o2 - o1 + 15) >> 4) : ((o2 - o1 + rw - 1) / rw)) : 0;
    const int sum = c0 + c1;
    const int inc = ktqi_wave_prefix_i32(sum, lane);
    if (lane == WAVE32 - 1) s_wave[wave] = inc;
    lds_barrier();
    int wbase = 0, total_units = 0;
#pragma unroll
    for (int w = 0; w < NWAVES; w++) {
      const int sw = s_wave[w];
      total_units += sw;
      if (w < wave) wbase += sw;
    }
    total_units = __builtin_amdgcn_readfirstlane(min(total_units, max_units));
    const int my_start = wbase + inc - sum;
    if (u < total_units && u >= my_start && u < my_start + sum) {
      const int rem = u - my_start;
      if (rem < c0) {
        const int rc = o0 + (rw == 16 ? (rem << 4) : rem * rw);
        s_sel[0] = e0;
        s_sel[1] = rc;
        s_sel[2] = min(rc + rw, o1);
      } else {
        const int r2 = rem - c0;
        const int rc = o1 + (rw == 16 ? (r2 << 4) : r2 * rw);
        s_sel[0] = e0 + 1;
        s_sel[1] = rc;
        s_sel[2] = min(rc + rw, o2);
      }
    }
    lds_barrier();
    if (u >= total_units) return false;
    e_out = __builtin_amdgcn_readfirstlane(s_sel[0]);
    rc_out = __builtin_amdgcn_readfirstlane(s_sel[1]);
    r1_out = __builtin_amdgcn_readfirstlane(s_sel[2]);
    lds_barrier();
    return true;
  }
  if (ne == NTH * 4) {
    const int e0 = tid * 4;
    int o0 = 0, o1 = 0, o2 = 0, o3 = 0;
    if (((uintptr_t)off_ptr & 15u) == 0u) {
      const v4i v = *(const __attribute__((address_space(1))) v4i*)(off_ptr + e0);
      o0 = min(max(v[0], 0), T);
      o1 = min(max(v[1], o0), T);
      o2 = min(max(v[2], o1), T);
      o3 = min(max(v[3], o2), T);
    } else {
      o0 = min(max(off_ptr[e0], 0), T);
      o1 = min(max(off_ptr[e0 + 1], o0), T);
      o2 = min(max(off_ptr[e0 + 2], o1), T);
      o3 = min(max(off_ptr[e0 + 3], o2), T);
    }
    const int next_o0 = __builtin_amdgcn_ds_bpermute(((lane + 1) & 31) << 2, o0);
    const int raw4 = (lane < WAVE32 - 1) ? next_o0 : off_ptr[e0 + 4];
    const int o4 = min(max(raw4, o3), T);
    const int c0 = (o1 > o0) ? ((rw == 16) ? ((o1 - o0 + 15) >> 4) : ((o1 - o0 + rw - 1) / rw)) : 0;
    const int c1 = (o2 > o1) ? ((rw == 16) ? ((o2 - o1 + 15) >> 4) : ((o2 - o1 + rw - 1) / rw)) : 0;
    const int c2 = (o3 > o2) ? ((rw == 16) ? ((o3 - o2 + 15) >> 4) : ((o3 - o2 + rw - 1) / rw)) : 0;
    const int c3 = (o4 > o3) ? ((rw == 16) ? ((o4 - o3 + 15) >> 4) : ((o4 - o3 + rw - 1) / rw)) : 0;
    const int sum = c0 + c1 + c2 + c3;
    const int inc = ktqi_wave_prefix_i32(sum, lane);
    if (lane == WAVE32 - 1) s_wave[wave] = inc;
    lds_barrier();
    int wbase = 0, total_units = 0;
#pragma unroll
    for (int w = 0; w < NWAVES; w++) {
      const int sw = s_wave[w];
      total_units += sw;
      if (w < wave) wbase += sw;
    }
    total_units = __builtin_amdgcn_readfirstlane(min(total_units, max_units));
    const int my_start = wbase + inc - sum;
    if (u < total_units && u >= my_start && u < my_start + sum) {
      int rem = u - my_start;
      int es = e0, pa = o0, pb = o1;
      if (rem >= c0) {
        rem -= c0;
        if (rem < c1) { es = e0 + 1; pa = o1; pb = o2; }
        else {
          rem -= c1;
          if (rem < c2) { es = e0 + 2; pa = o2; pb = o3; }
          else { rem -= c2; es = e0 + 3; pa = o3; pb = o4; }
        }
      }
      const int rc = pa + (rw == 16 ? (rem << 4) : rem * rw);
      s_sel[0] = es;
      s_sel[1] = rc;
      s_sel[2] = min(rc + rw, pb);
    }
    lds_barrier();
    if (u >= total_units) return false;
    e_out = __builtin_amdgcn_readfirstlane(s_sel[0]);
    rc_out = __builtin_amdgcn_readfirstlane(s_sel[1]);
    r1_out = __builtin_amdgcn_readfirstlane(s_sel[2]);
    lds_barrier();
    return true;
  }
  const int C = (ne + NTH - 1) / NTH;
  const int e0 = tid * C;
  int sum = 0;
  int prev_o = (e0 < ne) ? min(max(off_ptr[e0], 0), T) : 0;
  for (int i = 0; i < C; i++) {
    const int e = e0 + i;
    if (e >= ne) break;
    const int o1 = min(max(off_ptr[e + 1], prev_o), T);
    const int len = o1 - prev_o;
    if (len > 0) sum += (rw == 16) ? ((len + 15) >> 4) : ((len + rw - 1) / rw);
    prev_o = o1;
  }
  const int inc = ktqi_wave_prefix_i32(sum, lane);
  if (lane == WAVE32 - 1) s_wave[wave] = inc;
  lds_barrier();
  int wbase = 0;
  int total_units = 0;
#pragma unroll
  for (int w = 0; w < NWAVES; w++) {
    const int sw = s_wave[w];
    total_units += sw;
    if (w < wave) wbase += sw;
  }
  total_units = __builtin_amdgcn_readfirstlane(min(total_units, max_units));
  const int my_start = wbase + inc - sum;
  if (u < total_units && u >= my_start && u < my_start + sum) {
    int rem = u - my_start;
    int prev = min(max(off_ptr[e0], 0), T);
    for (int i = 0; i < C; i++) {
      const int e = e0 + i;
      if (e >= ne) break;
      const int o1 = min(max(off_ptr[e + 1], prev), T);
      const int len = o1 - prev;
      const int cnt = len > 0 ? ((rw == 16) ? ((len + 15) >> 4) : ((len + rw - 1) / rw)) : 0;
      if (rem < cnt) {
        const int rc = prev + (rw == 16 ? (rem << 4) : rem * rw);
        s_sel[0] = e;
        s_sel[1] = rc;
        s_sel[2] = min(rc + rw, o1);
        break;
      }
      rem -= cnt;
      prev = o1;
    }
  }
  lds_barrier();
  if (u >= total_units) return false;
  e_out = __builtin_amdgcn_readfirstlane(s_sel[0]);
  rc_out = __builtin_amdgcn_readfirstlane(s_sel[1]);
  r1_out = __builtin_amdgcn_readfirstlane(s_sel[2]);
  lds_barrier();
  return true;
}

/* Shared 1-WG compact decode unit table predicate (WS E >= 256, rw == 16, T <= 64).
 * Packs (expert << 16) | (row0 << 4) | (nrows - 1) into units[1 + u] (nrows in 1..16). */
static __host__ __device__ __forceinline__ bool ktqi_moe_use_dec_utable(const KtqiMoe& q) {
  return q.rw == 16 && q.q.g.n_class >= 0 && !ktqi_moe_acc_gather(&q) &&
         q.q.g.n_expert >= 256 && q.q.g.T <= 64 && q.units != nullptr;
}

static __device__ __forceinline__ bool ktqi_moe_read_dec_unit(
    const int32_t* units_raw, uint32_t u, int& e_out, int& rc_out, int& r1_out) {
  const gu32 u_ptr = (gu32)ktqi_uniform_ptr(units_raw);
  const uint32_t nu = (uint32_t)__builtin_amdgcn_readfirstlane((int)u_ptr[0]);
  if (u >= nu) return false;
  const uint32_t packed = (uint32_t)__builtin_amdgcn_readfirstlane((int)u_ptr[1u + u]);
  e_out = (int)(packed >> 16);
  rc_out = (int)((packed >> 4) & 0xFFFu);
  r1_out = rc_out + (int)((packed & 0xFu) + 1u);
  return true;
}

/* Unpack one active compact ragged tile t into (u, cb0, expert, rc, r1). */
static __device__ __forceinline__ bool ktqi_moe_rk_tile_unpack(
    const KtqiMoe& q, uint32_t t, uint32_t cbg, uint32_t& u_out, int& cb0_out,
    int& e_out, int& rc_out, int& r1_out) {
  const Ktqr4dGemm& p = q.q.g;
  const gi32 u_ptr = (gi32)ktqi_uniform_ptr(q.units);
  uint32_t cb_idx = 0u;
  if (p.n_class == -1) {
    const gu32 tlist = (gu32)ktqi_uniform_ptr(q.units + KTQI_MOE_UNIT_HEAD + 4u * (uint32_t)q.max_units);
    const uint32_t entry = (uint32_t)__builtin_amdgcn_readfirstlane((int)tlist[t]);
    u_out = entry >> 16;
    cb_idx = entry & 0xFFFFu;
  } else {
    const uint32_t gx = (uint32_t)(((uint32_t)(p.y_cols >> 7) + cbg - 1u) / cbg);
    u_out = (uint32_t)__builtin_amdgcn_readfirstlane((int)(t / gx));
    cb_idx = t - u_out * gx;
  }
  cb0_out = __builtin_amdgcn_readfirstlane((int)(cb_idx * cbg));
  const gi32 un = u_ptr + KTQI_MOE_UNIT_HEAD + 4u * u_out;
  e_out = __builtin_amdgcn_readfirstlane(un[0]);
  rc_out = __builtin_amdgcn_readfirstlane(un[1]);
  r1_out = __builtin_amdgcn_readfirstlane(un[2]);
  return r1_out > rc_out;
}

template <int NTH>
static __device__ __forceinline__ bool ktqi_moe_find_unit(const Ktqr4dGemm& p, int rw, int max_units, int u,
                                                           float* lds, int& e_out, int& rc_out, int& r1_out) {
  return ktqi_moe_find_unit_raw<NTH>(p.off, p.n_expert, p.T, rw, max_units, u, lds, e_out, rc_out, r1_out);
}

/* Zero trailing unowned rows [offN, T) for column block cb on blockIdx.y == 0;
 * rows [0, off0) belong to an earlier cohort and are left untouched. */
template <int NTH>
static __device__ __forceinline__ void ktqi_moe_zero_unowned_raw(const int32_t* off_raw, int ne, int T, void* y_raw,
                                                                  int64_t y_pitch, int cb) {
  constexpr int NWAVES = NTH / WAVE32;
  const gi32 off_ptr = (gi32)ktqi_uniform_ptr(off_raw);
  const int off0 = min(max(__builtin_amdgcn_readfirstlane(off_ptr[0]), 0), T);
  const int offN = min(max(__builtin_amdgcn_readfirstlane(off_ptr[ne]), off0), T);
  const int tid = (int)threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  const int lane = tid % WAVE32;
  unsigned short* ybase = (unsigned short*)ktqi_uniform_ptr(y_raw) + (size_t)cb * 128;
  const size_t yp = (size_t)y_pitch;
  for (int r = offN + wave; r < T; r += NWAVES)
    *(v2u*)(ybase + (size_t)r * yp + 4 * lane) = (v2u)(0u);
}

template <int NTH>
static __device__ __forceinline__ void ktqi_moe_zero_unowned(const Ktqr4dGemm& p, int cb) {
  if (p.n_class == -1) return;  // up_ragged b_xih trailing unowned rows are never read by down_ragged
  ktqi_moe_zero_unowned_raw<NTH>(p.off, p.n_expert, p.T, p.y, p.y_pitch, cb);
}

#ifdef KTQI_MOE_SHARED_IMPL
// ----------------------------------------------------------------------------- the unit table, and the zero rows
// Workgroup 0: units from expert_offset -- each thread counts its experts' units, an LDS prefix gives its first slot,
// it writes them. Workgroups 1..: trailing rows [off[n_expert], T) zeroed for down / non-ragged ops (up_ragged b_xih
// skips trailing zeroing because down_ragged only reads rows < off[n_expert]; rows < off[0] belong to an earlier cohort).
static __device__ __forceinline__ void ktqi_moe_units_body(const KtqiMoe& q) {
  const Ktqr4dGemm& p = q.q.g;
  const int tid = (int)threadIdx.x;
  const int ne = p.n_expert, rw = q.rw;
  if (blockIdx.x > 0) {
    if (ktqi_moe_acc_gather(&q)) {
      if (ktqi_moe_acc_zero(&q)) {
        const size_t total4 = ((size_t)ktqi_moe_M_tok(&q) * (size_t)p.y_cols) >> 2;
        const size_t stride4 = (size_t)(gridDim.x - 1u) * 256u;
        v4u* const acc4 = (v4u*)ktqi_uniform_ptr(ktqi_moe_acc_i32(&q));
        for (size_t idx4 = ((size_t)blockIdx.x - 1u) * 256u + (size_t)tid; idx4 < total4; idx4 += stride4)
          acc4[idx4] = (v4u)(0u);
      }
      return;
    }
    if (q.up && p.n_class == -1) return;
    const gi32 off_ptr = (gi32)ktqi_uniform_ptr(p.off);
    const int o0 = max(0, min(__builtin_amdgcn_readfirstlane(off_ptr[0]), p.T));
    const int o1 = max(o0, min(__builtin_amdgcn_readfirstlane(off_ptr[ne]), p.T));
    if ((o0 == 0 && o1 == p.T) || o1 >= p.T) return;
    const int l = tid % WAVE32;
    const int wave = tid / WAVE32;
    const int row_step = (int)(gridDim.x - 1u) * 8;
    for (int row = o1 + ((int)blockIdx.x - 1) * 8 + wave; row < p.T; row += row_step) {
      unsigned short* yr = (unsigned short*)p.y + (size_t)row * p.y_pitch;
      for (int c = 0; c < p.y_cols; c += 128) *(v2u*)(yr + c + 4 * l) = (v2u)(0u);
    }
    return;
  }
  if (ktqi_moe_acc_zero(&q) && tid == 0) *(unsigned*)ktqi_uniform_ptr(ktqi_moe_ovf(&q)) = 0u;
  const int32_t cb_step_i = p.n_class < 0 ? p.rk.cb_step : 0;
  const bool rk_up_wl = (p.n_class == -1) && (cb_step_i > 0);
  const bool rk_dn_wl = (p.n_class == -2) && (cb_step_i > 0);
  typedef const __attribute__((address_space(1))) KtqiRkExp* GRkExp;
  __shared__ const KtqiRkExp* s_rk_meta[8];
  if (rk_up_wl) {
    if (tid == 0) {
      const KargKtqr4dRk& R = ktqi_karg_rk<Ktqr4dGemm>();
      const int nc = R.n_chunks;
      typedef const __attribute__((address_space(1))) KtqiRkHeader* GRkHdr;
#pragma unroll
      for (int ci = 0; ci < 8; ++ci) {
        if (ci < nc) {
          const unsigned char* const base = (const unsigned char*)R.up_blob[ci];
          s_rk_meta[ci] = (const KtqiRkExp*)(base + ((GRkHdr)base)->meta_off);
        } else {
          s_rk_meta[ci] = nullptr;
        }
      }
    }
    __syncthreads();
  }
  const gi32 off_ptr = (gi32)ktqi_uniform_ptr(p.off);
  const int C = (ne + 255) / 256;
  int sum = 0;
  for (int i = 0; i < C; i++) {
    const int e = tid * C + i;
    if (e < ne) {
      const int o = max(0, min(off_ptr[e], p.T));
      const int o1 = max(o, min(off_ptr[e + 1], p.T));
      const int len = o1 - o;
      if (len > 0) sum += (len + rw - 1) / rw;
    }
  }
  const int lane = tid % WAVE32;
  const int wave = tid / WAVE32;
  const int inc = ktqi_wave_prefix_i32(sum, lane);
  __shared__ int s_wave[8];
  __shared__ int s_total_u;
  if (lane == WAVE32 - 1) s_wave[wave] = inc;
  __syncthreads();
  int wbase = 0;
#pragma unroll
  for (int w = 0; w < 8; w++) wbase += w < wave ? s_wave[w] : 0;
  int base = wbase + inc - sum;
  if (tid == 255) {
    const int tu = min(base + sum, q.max_units);
    q.units[0] = tu;
    s_total_u = tu;
    if (rk_dn_wl) {
      const uint32_t ncb = (uint32_t)(p.y_cols >> 7);
      const uint32_t step = (uint32_t)cb_step_i;
      const uint32_t gx = (ncb + step - 1u) / step;
      q.units[1] = (int32_t)((uint32_t)tu * gx);
      q.units[2] = 0;
      q.units[3] = 0;
    } else if (!rk_up_wl) {
      q.units[1] = 0;
      q.units[2] = 0;
      q.units[3] = 0;
    }
  }
  for (int i = 0; i < C; i++) {
    const int e = tid * C + i;
    if (e >= ne) break;
    const int o = max(0, min(off_ptr[e], p.T));
    const int o1 = max(o, min(off_ptr[e + 1], p.T));
    int ntiles_e = 0;
    if (rk_up_wl && o1 > o) {
      const int ce = p.rk.chunk_exp;
      const int ci = (ce == 64) ? (e >> 6) : (e / ce);
      const int el = e - ci * ce;
      const uint32_t W_e = ((GRkExp)s_rk_meta[ci])[(uint32_t)el].W;
      const uint32_t ncb_e = W_e >> 7;
      const uint32_t ncb_max = (uint32_t)(p.y_cols >> 7);
      const uint32_t step = (uint32_t)cb_step_i;
      const uint32_t gx_max = (ncb_max + step - 1u) / step;
      uint32_t nt = (ncb_e + step - 1u) / step;
      if (nt > gx_max) nt = gx_max;
      ntiles_e = (int)nt;
    }
    for (int r = o; r < o1; r += rw) {
      if (base >= q.max_units) break;   // a malformed offset table: never past the scratch
      int* u = q.units + KTQI_MOE_UNIT_HEAD + 4u * (uint32_t)base;
      u[0] = e;
      u[1] = r;
      u[2] = min(r + rw, o1);
      u[3] = ntiles_e;
      base++;
    }
  }
  if (rk_up_wl) {
    __threadfence_block();
    __syncthreads();
    const uint32_t total_u = (uint32_t)s_total_u;
    uint32_t* const tlist = (uint32_t*)(q.units + KTQI_MOE_UNIT_HEAD + 4u * (uint32_t)q.max_units);
    uint32_t running = 0u;
    for (uint32_t u0 = 0u; u0 < total_u; u0 += 256u) {
      const uint32_t ui = u0 + (uint32_t)tid;
      const int nt = (ui < total_u) ? q.units[KTQI_MOE_UNIT_HEAD + 4u * ui + 3u] : 0;
      const int inc_t = ktqi_wave_prefix_i32(nt, lane);
      if (lane == WAVE32 - 1) s_wave[wave] = inc_t;
      __syncthreads();
      int wb_t = 0;
#pragma unroll
      for (int w = 0; w < 8; w++) wb_t += (w < wave) ? s_wave[w] : 0;
      const uint32_t tbase = running + (uint32_t)(wb_t + inc_t - nt);
      if (ui < total_u) {
        const uint32_t hi = ui << 16;
        for (uint32_t k = 0u; k < (uint32_t)nt; ++k) tlist[tbase + k] = hi | k;
      }
      int chunk_tot = 0;
#pragma unroll
      for (int w = 0; w < 8; w++) chunk_tot += s_wave[w];
      running += (uint32_t)chunk_tot;
      __syncthreads();
    }
    if (tid == 0) {
      q.units[1] = (int32_t)running;
      q.units[2] = 0;
      q.units[3] = 0;
    }
  }
  unsigned* const ssuh_fl = ktqi_moe_ssuh_flag(&q);
  if (ssuh_fl && ne > 0) {
    uint64_t* const st = (uint64_t*)ssuh_fl;
    __shared__ unsigned s_ssuh_chk;
    __shared__ uint32_t s_ssuh_gen;
    if (tid == 0) {
      const uint32_t cur_gen = ktqi_moe_ssuh_cur_gen();
      uint64_t sig0, sig1, sig2;
      ktqi_moe_ssuh_sigs(q, cur_gen, sig0, sig1, sig2);
      const unsigned cur_st = __hip_atomic_load(&ssuh_fl[6], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
      const uint64_t diff_sig = (st[0] ^ sig0) | (st[1] ^ sig1) | (st[2] ^ sig2);
      const bool sig_eq = (((uint32_t)diff_sig) | ((uint32_t)(diff_sig >> 32))) == 0u;
      const bool hit = (cur_gen != 0u) && (cur_st == 1u || cur_st == 2u) && sig_eq;
      s_ssuh_chk = hit ? 0u : 1u;
      s_ssuh_gen = cur_gen;
    }
    __syncthreads();
    if (s_ssuh_chk) {
      __shared__ unsigned s_diff;
      if (tid == 0) s_diff = 0u;
      __syncthreads();
      const Planes w0 = planes_of(p, 0);
      const int nw32 = w0.cols >> 1;
      const gu32 ref = (gu32)ktqi_uniform_ptr(w0.suh);
      unsigned diff = 0u;
      if (q.gate_up) {
        const gu32 s1 = (gu32)ktqi_uniform_ptr(w0.suh1);
        for (int i = tid; i < nw32; i += 256) diff |= (s1[i] ^ ref[i]);
      }
      if (diff) atomicOr(&s_diff, 1u);
      __syncthreads();
      if (s_diff == 0u) {
        for (int e = 1; e < ne; ++e) {
          const Planes we = planes_of(p, e);
          if (we.cols != w0.cols) {
            diff = 1u;
            break;
          }
          const gu32 s0 = (gu32)ktqi_uniform_ptr(we.suh);
          for (int i = tid; i < nw32; i += 256) diff |= (s0[i] ^ ref[i]);
          if (q.gate_up) {
            const gu32 s1 = (gu32)ktqi_uniform_ptr(we.suh1);
            for (int i = tid; i < nw32; i += 256) diff |= (s1[i] ^ ref[i]);
          }
          if (diff) break;
        }
        if (diff) atomicOr(&s_diff, 1u);
        __syncthreads();
      }
      if (tid == 0) {
        uint64_t sig0, sig1, sig2;
        ktqi_moe_ssuh_sigs(q, s_ssuh_gen, sig0, sig1, sig2);
        const unsigned new_st = s_diff == 0u ? 2u : 1u;
        st[0] = sig0;
        st[1] = sig1;
        st[2] = sig2;
        ssuh_fl[7] = 0u;
        __hip_atomic_store(&ssuh_fl[6], new_st, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        unsigned* const hbase = ktqi_moe_ssuh_host_base;
        const ptrdiff_t elem_off = ssuh_fl - ktqi_moe_ssuh_state;
        if (hbase && elem_off >= 0 && elem_off < (ptrdiff_t)(KTQI_MOE_SSUH_SLOTS * 8) && (elem_off & 7) == 0) {
          unsigned* const hslot = hbase + elem_off;
          const unsigned prev_seq = __hip_atomic_load(&hslot[7], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          const unsigned odd_seq = (prev_seq & ~1u) + 1u;
          unsigned even_seq = odd_seq + 1u;
          if (even_seq == 0u) even_seq = 2u;
          __hip_atomic_store(&hslot[7], odd_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
          __hip_atomic_store(&hslot[0], (unsigned)sig0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          __hip_atomic_store(&hslot[1], (unsigned)(sig0 >> 32), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          __hip_atomic_store(&hslot[2], (unsigned)sig1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          __hip_atomic_store(&hslot[3], (unsigned)(sig1 >> 32), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          __hip_atomic_store(&hslot[4], (unsigned)sig2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          __hip_atomic_store(&hslot[5], (unsigned)(sig2 >> 32), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          __hip_atomic_store(&hslot[6], new_st, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          __hip_atomic_store(&hslot[7], even_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
      }
    }
  }
}

template <class CH = R4dUnchained>
__global__ void __launch_bounds__(256) ktqi_moe_units_kernel(KtqiMoe q) {
  if constexpr (CH::on) r4d_chain_wait();
  ktqi_moe_units_body(q);
  if constexpr (CH::on) r4d_chain_done();
}

/* Single-WG active-expert decode unit table builder for high-expert WS MoE (E >= 256, T <= 64).
 * Scans off[0..E] once and writes u_out[0] = n_units, u_out[1 + u] = (e << 16) | (r0 << 4) | (nr - 1). */
static __device__ __forceinline__ void ktqi_moe_build_decode_units_body(const KtqiMoe& q) {
  const Ktqr4dGemm& p = q.q.g;
  const int tid = (int)threadIdx.x;
  const int lane = tid % WAVE32;
  const int wave = tid / WAVE32;
  const int ne = p.n_expert;
  const int T = p.T;
  const gi32 off_ptr = (gi32)ktqi_uniform_ptr(p.off);
  uint32_t* const u_out = (uint32_t*)ktqi_uniform_ptr(q.units);
  __shared__ int s_wave[8];
  if (ne == 512) {
    const int e0 = tid * 2;
    int o0 = 0, o1 = 0;
    if (((uintptr_t)off_ptr & 7u) == 0u) {
      const v2i v = *(const __attribute__((address_space(1))) v2i*)(off_ptr + e0);
      o0 = min(max(v[0], 0), T);
      o1 = min(max(v[1], o0), T);
    } else {
      o0 = min(max(off_ptr[e0], 0), T);
      o1 = min(max(off_ptr[e0 + 1], o0), T);
    }
    const int next_o0 = __builtin_amdgcn_ds_bpermute(((lane + 1) & 31) << 2, o0);
    const int raw2 = (lane < WAVE32 - 1) ? next_o0 : off_ptr[e0 + 2];
    const int o2 = min(max(raw2, o1), T);
    const int c0 = (o1 > o0) ? ((o1 - o0 + 15) >> 4) : 0;
    const int c1 = (o2 > o1) ? ((o2 - o1 + 15) >> 4) : 0;
    const int sum = c0 + c1;
    const int inc = ktqi_wave_prefix_i32(sum, lane);
    if (lane == WAVE32 - 1) s_wave[wave] = inc;
    lds_barrier();
    int wbase = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) wbase += (w < wave) ? s_wave[w] : 0;
    int base = wbase + inc - sum;
    if (tid == 255) u_out[0] = (uint32_t)min(base + sum, q.max_units);
    for (int r = o0; r < o1; r += 16) {
      if (base >= q.max_units) break;
      const int nr = min(16, o1 - r);
      u_out[1 + base] = ((uint32_t)e0 << 16) | ((uint32_t)r << 4) | (uint32_t)(nr - 1);
      ++base;
    }
    for (int r = o1; r < o2; r += 16) {
      if (base >= q.max_units) break;
      const int nr = min(16, o2 - r);
      u_out[1 + base] = ((uint32_t)(e0 + 1) << 16) | ((uint32_t)r << 4) | (uint32_t)(nr - 1);
      ++base;
    }
    return;
  }
  const int C = (ne + 255) / 256;
  const int e0 = tid * C;
  int sum = 0;
  int prev = (e0 < ne) ? min(max(off_ptr[e0], 0), T) : 0;
  for (int i = 0; i < C; ++i) {
    const int e = e0 + i;
    if (e >= ne) break;
    const int o1 = min(max(off_ptr[e + 1], prev), T);
    if (o1 > prev) sum += (o1 - prev + 15) >> 4;
    prev = o1;
  }
  const int inc = ktqi_wave_prefix_i32(sum, lane);
  if (lane == WAVE32 - 1) s_wave[wave] = inc;
  lds_barrier();
  int wbase = 0;
#pragma unroll
  for (int w = 0; w < 8; ++w) wbase += (w < wave) ? s_wave[w] : 0;
  int base = wbase + inc - sum;
  if (tid == 255) u_out[0] = (uint32_t)min(base + sum, q.max_units);
  prev = (e0 < ne) ? min(max(off_ptr[e0], 0), T) : 0;
  for (int i = 0; i < C; ++i) {
    const int e = e0 + i;
    if (e >= ne) break;
    const int o1 = min(max(off_ptr[e + 1], prev), T);
    for (int r = prev; r < o1; r += 16) {
      if (base >= q.max_units) break;
      const int nr = min(16, o1 - r);
      u_out[1 + base] = ((uint32_t)e << 16) | ((uint32_t)r << 4) | (uint32_t)(nr - 1);
      ++base;
    }
    prev = o1;
  }
}

template <class CH = R4dUnchained>
__global__ void __launch_bounds__(256) ktqi_moe_build_decode_units_kernel(KtqiMoe q) {
  if constexpr (CH::on) r4d_chain_wait();
  ktqi_moe_build_decode_units_body(q);
  if constexpr (CH::on) r4d_chain_done();
}
#endif

/* The input rotation of a unit's rows (executed by ktqi_moe_prep_kernel). */
template <int MATS, bool TOK_X = (MATS == 2)>
static __device__ __forceinline__ void moe_rotate(const Ktqr4dGemm& p, const Planes& w, int rc, int nrows, int wave,
                                                  int nwaves, int lane, uint32_t inv_k) {
  constexpr int NB = 4;
  typedef const __attribute__((address_space(1))) v2u* gv2;
  const int blocks = w.cols / 128, per_row = MATS * blocks, tasks = nrows * per_row;
  const gu8 xb = (gu8)ktqi_uniform_ptr(p.x);
  const gi32 sorted = (gi32)ktqi_uniform_ptr(p.sorted);
  _Float16* xo = (_Float16*)ktqi_uniform_ptr(p.xr);
  for (int t0 = wave; t0 < tasks; t0 += NB * nwaves) {
    int bi[NB], bm[NB], bk[NB], bt[NB];
    v2u bx[NB], bs[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) {
      const int t1 = t0 + b * nwaves, tsk = t1 < tasks ? t1 : t0;
      bi[b] = tsk / per_row;
      const int rem = tsk - bi[b] * per_row;
      bm[b] = rem / blocks;
      bk[b] = rem - bm[b] * blocks;
      bt[b] = sorted[rc + bi[b]];
    }
#pragma unroll
    for (int b = 0; b < NB; b++) {
      const int xrow = bt[b] >= 0
          ? (TOK_X ? (int)min(moe_slot_token((uint32_t)bt[b], inv_k), (uint32_t)(p.n_tok - 1)) : rc + bi[b])
          : 0;
      bx[b] = *(gv2)(xb + ((size_t)xrow * p.x_pitch + bk[b] * 128 + 4 * lane) * 2);
      bs[b] = *(gv2)((gu8)(const unsigned char*)(bm[b] ? w.suh1 : w.suh) + (size_t)(bk[b] * 128 + 4 * lane) * 2);
    }
#pragma unroll
    for (int b = 0; b < NB; b++)
      if (t0 + b * nwaves < tasks) {   // wave-uniform
        const v2u o = bt[b] >= 0 ? rotate128_math(bx[b], bs[b], p.x_bf16 == 0, lane) : (v2u)(0u);
        *(v2u*)(xo + (size_t)(rc + bi[b]) * p.xr_pitch + bm[b] * w.cols + bk[b] * 128 + 4 * lane) = o;
      }
  }
}

#ifdef KTQI_MOE_SHARED_IMPL
template <int MATS, bool TOK_X, bool ROT, bool CAN_DOT, bool USE_I8>
static __device__ __forceinline__ void ktqi_moe_prep_unit(const KtqiMoe& q, int e, int rc, int r1) {
  const Ktqr4dGemm& p = q.q.g;
  const int nrows = r1 - rc;
  if (nrows <= 0) return;
  const Planes w = planes_of(p, e);
  const int lane = (int)threadIdx.x % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x / WAVE32);
  const bool do_dot = CAN_DOT && (nrows <= KTQI_MOE_DOT_ROWS);
  if (do_dot || USE_I8) {
    typedef const __attribute__((address_space(1))) v2u* gv2;
    const int K = w.cols, nkb = K / 128;
    const size_t RB = (size_t)(CAN_DOT ? KTQI_MAD_ROW_BYTES(K) : KTQI_A8_ROW_BYTES(K));
    const gu8 xb = (gu8)ktqi_uniform_ptr(p.x);
    const gi32 sorted = (gi32)ktqi_uniform_ptr(p.sorted);
    unsigned char* const xr_base = (unsigned char*)ktqi_uniform_ptr(p.xr);
    if constexpr (USE_I8 && ROT) {
      if (!do_dot) {
        if (nrows >= 8) {
          /* Fused I8 prefill prep (MATS == 1 or 2): wave-per-row with next-block prefetch. */
          for (int bi = wave; bi < nrows; bi += 256 / WAVE32) {
            const int row = rc + bi;
            const int bt = __builtin_amdgcn_readfirstlane(sorted[row]);
            unsigned char* const rb0 = xr_base + (size_t)row * q.xr_stride;
            [[maybe_unused]] unsigned char* const rb1 = rb0 + RB;
            if (bt < 0) {
              for (int kb = 0; kb < nkb; kb++) {
                *(unsigned*)(rb0 + (size_t)(kb * 128 + 4 * lane)) = 0u;
                if constexpr (MATS == 2) *(unsigned*)(rb1 + (size_t)(kb * 128 + 4 * lane)) = 0u;
                if (lane == 0) {
                  ((float*)(rb0 + (size_t)K))[kb] = 0.0f;
                  if constexpr (MATS == 2) ((float*)(rb1 + (size_t)K))[kb] = 0.0f;
                }
              }
              continue;
            }
            const int xrow = TOK_X ? (int)min(moe_slot_token((uint32_t)bt, q.inv_k), (uint32_t)(p.n_tok - 1)) : row;
            const gu8 xrow_p = xb + (size_t)xrow * p.x_pitch * 2;
            v2u xv = *(gv2)(xrow_p + (size_t)(4 * lane) * 2);
            for (int kb = 0; kb < nkb; kb++) {
              const v2u xv_cur = xv;
              if (kb + 1 < nkb) xv = *(gv2)(xrow_p + (size_t)((kb + 1) * 128 + 4 * lane) * 2);
              const v2u sv0 = *(gv2)((gu8)(const unsigned char*)w.suh + (size_t)(kb * 128 + 4 * lane) * 2);
              const v2u v0 = rotate128_math(xv_cur, sv0, p.x_bf16 == 0, lane);
              const float m0 = wave_max(amax4(v0));
              *(unsigned*)(rb0 + (size_t)(kb * 128 + 4 * lane)) = quant4(v0, ktqi_a8_inv(m0));
              if (lane == 0) ((float*)(rb0 + (size_t)K))[kb] = ktqi_a8_scale(m0);
              if constexpr (MATS == 2) {
                const v2u sv1 = *(gv2)((gu8)(const unsigned char*)w.suh1 + (size_t)(kb * 128 + 4 * lane) * 2);
                const v2u v1 = rotate128_math(xv_cur, sv1, p.x_bf16 == 0, lane);
                const float m1 = wave_max(amax4(v1));
                *(unsigned*)(rb1 + (size_t)(kb * 128 + 4 * lane)) = quant4(v1, ktqi_a8_inv(m1));
                if (lane == 0) ((float*)(rb1 + (size_t)K))[kb] = ktqi_a8_scale(m1);
              }
            }
          }
        } else {
          /* Small-nrows I8 prep (MATS == 1 or 2): distribute nrows * nkb across all 8 waves. */
          const int ftasks = nrows * nkb;
          for (int t = wave; t < ftasks; t += 256 / WAVE32) {
            const int bi = t / nkb;
            const int kb = t - bi * nkb;
            const int row = rc + bi;
            const int bt = __builtin_amdgcn_readfirstlane(sorted[row]);
            unsigned char* const rb0 = xr_base + (size_t)row * q.xr_stride;
            [[maybe_unused]] unsigned char* const rb1 = rb0 + RB;
            if (bt < 0) {
              *(unsigned*)(rb0 + (size_t)(kb * 128 + 4 * lane)) = 0u;
              if constexpr (MATS == 2) *(unsigned*)(rb1 + (size_t)(kb * 128 + 4 * lane)) = 0u;
              if (lane == 0) {
                ((float*)(rb0 + (size_t)K))[kb] = 0.0f;
                if constexpr (MATS == 2) ((float*)(rb1 + (size_t)K))[kb] = 0.0f;
              }
              continue;
            }
            const int xrow = TOK_X ? (int)min(moe_slot_token((uint32_t)bt, q.inv_k), (uint32_t)(p.n_tok - 1)) : row;
            const v2u xv = *(gv2)(xb + ((size_t)xrow * p.x_pitch + kb * 128 + 4 * lane) * 2);
            const v2u sv0 = *(gv2)((gu8)(const unsigned char*)w.suh + (size_t)(kb * 128 + 4 * lane) * 2);
            const v2u v0 = rotate128_math(xv, sv0, p.x_bf16 == 0, lane);
            const float m0 = wave_max(amax4(v0));
            *(unsigned*)(rb0 + (size_t)(kb * 128 + 4 * lane)) = quant4(v0, ktqi_a8_inv(m0));
            if (lane == 0) ((float*)(rb0 + (size_t)K))[kb] = ktqi_a8_scale(m0);
            if constexpr (MATS == 2) {
              const v2u sv1 = *(gv2)((gu8)(const unsigned char*)w.suh1 + (size_t)(kb * 128 + 4 * lane) * 2);
              const v2u v1 = rotate128_math(xv, sv1, p.x_bf16 == 0, lane);
              const float m1 = wave_max(amax4(v1));
              *(unsigned*)(rb1 + (size_t)(kb * 128 + 4 * lane)) = quant4(v1, ktqi_a8_inv(m1));
              if (lane == 0) ((float*)(rb1 + (size_t)K))[kb] = ktqi_a8_scale(m1);
            }
          }
        }
        return;
      }
    }
    const int per_row = MATS * nkb, tasks = nrows * per_row;
    for (int t = wave; t < tasks; t += 256 / WAVE32) {
      const int bi = t / per_row;
      const int rem = t - bi * per_row;
      const int bm = rem / nkb;
      const int kb = rem - bm * nkb;
      const int row = rc + bi;
      const int bt = __builtin_amdgcn_readfirstlane(sorted[row]);
      unsigned char* const rb = xr_base + (size_t)row * q.xr_stride + (size_t)bm * RB;
      if (bt < 0) {
        if (do_dot) {
          *(v4u*)(rb + (size_t)(kb * 128 + 4 * lane) * 4) = (v4u)(0u);
          if (lane == 0) ((float*)(rb + (size_t)4 * K))[kb] = 0.0f;
          if (lane < 2) ((int*)(rb + (size_t)4 * K + (size_t)4 * nkb))[2 * kb + lane] = 0;
        } else {
          *(unsigned*)(rb + (size_t)(kb * 128 + 4 * lane)) = 0u;
          if (lane == 0) ((float*)(rb + (size_t)K))[kb] = 0.0f;
        }
        continue;
      }
      v2u v;
      if constexpr (ROT) {
        const int xrow = TOK_X ? (int)min(moe_slot_token((uint32_t)bt, q.inv_k), (uint32_t)(p.n_tok - 1)) : row;
        const v2u xv = *(gv2)(xb + ((size_t)xrow * p.x_pitch + kb * 128 + 4 * lane) * 2);
        const v2u sv = *(gv2)((gu8)(const unsigned char*)(bm ? w.suh1 : w.suh) + (size_t)(kb * 128 + 4 * lane) * 2);
        v = rotate128_math(xv, sv, p.x_bf16 == 0, lane);
      } else {
        v = *(gv2)(xb + ((size_t)row * p.x_pitch + kb * 128 + 4 * lane) * 2);
      }
      const float m = wave_max(amax4(v));
      const float inv = ktqi_a8_inv(m), sc = ktqi_a8_scale(m);
      const unsigned q4 = quant4(v, inv);
      if (do_dot) {
        v4u o;
#pragma unroll
        for (int f = 0; f < 4; f++) o[f] = ((q4 >> (8 * f)) & 0xFFu) * 0x01010101u;
        *(v4u*)(rb + (size_t)(kb * 128 + 4 * lane) * 4) = o;
        const int s4 = ktqi_mad_half_sum_i32(
            __builtin_amdgcn_sudot4(true, (int)q4, true, 0x01010101, 0, false));
        if (lane == 0) ((float*)(rb + (size_t)4 * K))[kb] = sc;
        if (lane < 2) ((int*)(rb + (size_t)4 * K + (size_t)4 * nkb))[2 * kb + lane] = 126 * s4;
      } else {
        *(unsigned*)(rb + (size_t)(kb * 128 + 4 * lane)) = q4;
        if (lane == 0) ((float*)(rb + (size_t)K))[kb] = sc;
      }
    }
    return;
  }
  if constexpr (ROT) {
    moe_rotate<MATS, TOK_X>(p, w, rc, nrows, wave, 256 / WAVE32, lane, q.inv_k);
  }
}

/* One workgroup a unit (or grid-stride over units on prefill): quantises runs to a8g128 (xb, sa, bias)
 * for dot_run and/or (aq, sa) for i8 WMMA, and rotates longer runs into f16 p.xr when ROT is true. */
template <int MATS, bool TOK_X, bool ROT, bool DIRECT, bool CAN_DOT, bool USE_I8>
static __device__ __forceinline__ void ktqi_moe_prep_body(const KtqiMoe& q, float* lds, uint32_t bx) {
  const Ktqr4dGemm& p = q.q.g;
  if constexpr (USE_I8 && ROT && !DIRECT && !CAN_DOT) {
    if (ktqi_moe_ssuh_is_shared(q)) {
      typedef const __attribute__((address_space(1))) v2u* gv2;
      const Planes w0 = planes_of(p, 0);
      const int K = w0.cols, nkb = K / 128;
      const size_t RB = (size_t)KTQI_A8_ROW_BYTES(K);
      const gu8 xb = (gu8)ktqi_uniform_ptr(p.x);
      const gu8 suh_p = (gu8)(const unsigned char*)ktqi_uniform_ptr(w0.suh);
      unsigned char* const xr_base = (unsigned char*)ktqi_uniform_ptr(p.xr);
      const int lane = (int)threadIdx.x % WAVE32;
      const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x / WAVE32);
      const uint32_t total = (uint32_t)p.n_tok * (uint32_t)nkb;
      const uint32_t stride = (uint32_t)gridDim.x * (256u / (uint32_t)WAVE32);
      for (uint32_t task = bx * (256u / (uint32_t)WAVE32) + (uint32_t)wave; task < total; task += stride) {
        const uint32_t tok = task / (uint32_t)nkb;
        const uint32_t kb = task - tok * (uint32_t)nkb;
        const v2u xv = *(gv2)(xb + ((size_t)tok * p.x_pitch + (size_t)kb * 128u + 4u * (uint32_t)lane) * 2u);
        const v2u sv = *(gv2)(suh_p + ((size_t)kb * 128u + 4u * (uint32_t)lane) * 2u);
        const v2u v0 = rotate128_math(xv, sv, p.x_bf16 == 0, lane);
        const float m0 = wave_max(amax4(v0));
        unsigned char* const rb = xr_base + (size_t)tok * RB;
        *(unsigned*)(rb + ((size_t)kb * 128u + 4u * (uint32_t)lane)) = quant4(v0, ktqi_a8_inv(m0));
        if (lane == 0) ((float*)(rb + (size_t)K))[kb] = ktqi_a8_scale(m0);
      }
      return;
    }
  }
  if constexpr (DIRECT) {
    const int u = (int)bx;
    int e = 0, rc = 0, r1 = 0;
    if (ktqi_moe_use_dec_utable(q)) {
      if (!ktqi_moe_read_dec_unit(q.units, (uint32_t)u, e, rc, r1)) return;
    } else {
      if (!ktqi_moe_find_unit<256>(p, q.rw, q.max_units, u, lds, e, rc, r1)) return;
    }
    ktqi_moe_prep_unit<MATS, TOK_X, ROT, CAN_DOT, USE_I8>(q, e, rc, r1);
  } else {
    const gi32 u_ptr = (gi32)ktqi_uniform_ptr(q.units);
    const uint32_t nu = (uint32_t)__builtin_amdgcn_readfirstlane(u_ptr[0]);
    for (uint32_t u = bx; u < nu; u += (uint32_t)gridDim.x) {
      const gi32 un = u_ptr + KTQI_MOE_UNIT_HEAD + 4u * u;
      const int e = __builtin_amdgcn_readfirstlane(un[0]);
      const int rc = __builtin_amdgcn_readfirstlane(un[1]);
      const int r1 = __builtin_amdgcn_readfirstlane(un[2]);
      ktqi_moe_prep_unit<MATS, TOK_X, ROT, CAN_DOT, USE_I8>(q, e, rc, r1);
    }
  }
}

template <int MATS, bool TOK_X, bool ROT, bool DIRECT, bool CAN_DOT, bool USE_I8, class CH = R4dUnchained>
__global__ void __launch_bounds__(256) ktqi_moe_prep_kernel(KtqiMoe q) {
  if constexpr (CH::on) r4d_chain_wait();
  uint32_t bx = (uint32_t)blockIdx.x;
#ifdef __HIP_DEVICE_COMPILE__
  asm volatile("" : "+s"(bx));
#endif
  extern __shared__ float lds[];
  ktqi_moe_prep_body<MATS, TOK_X, ROT, DIRECT, CAN_DOT, USE_I8>(q, lds, bx);
  if constexpr (CH::on) r4d_chain_done();
}
#else
extern "C" int ktqi_moe_units_prep_go_ssuh(const KtqiMoe* a, void* stream);
#endif

#ifdef KTQI_MOE_SHARED_IMPL
template <bool ROT, bool DIRECT, bool CAN_DOT, bool USE_I8, class CH>
static const void* moe_prep_fn_ch(bool gate_up, bool up) {
  if (gate_up) return (const void*)ktqi_moe_prep_kernel<2, true, ROT, DIRECT, CAN_DOT, USE_I8, CH>;
  if (up) return (const void*)ktqi_moe_prep_kernel<1, true, ROT, DIRECT, CAN_DOT, USE_I8, CH>;
  return (const void*)ktqi_moe_prep_kernel<1, false, ROT, DIRECT, CAN_DOT, USE_I8, CH>;
}

template <bool ROT, bool DIRECT, bool CAN_DOT, bool USE_I8>
static const void* moe_prep_fn(bool gate_up, bool up, bool chain) {
  return chain ? moe_prep_fn_ch<ROT, DIRECT, CAN_DOT, USE_I8, r4dchain>(gate_up, up)
               : moe_prep_fn_ch<ROT, DIRECT, CAN_DOT, USE_I8, R4dUnchained>(gate_up, up);
}

template <bool DIRECT>
static const void* moe_prep_pick(bool gate_up, bool up, bool rot, bool can_dot, bool use_i8, bool chain) {
  if (can_dot && use_i8)
    return rot ? moe_prep_fn<true, DIRECT, true, true>(gate_up, up, chain)
               : moe_prep_fn<false, DIRECT, true, true>(gate_up, up, chain);
  if (can_dot)
    return rot ? moe_prep_fn<true, DIRECT, true, false>(gate_up, up, chain)
               : moe_prep_fn<false, DIRECT, true, false>(gate_up, up, chain);
  if (use_i8)
    return rot ? moe_prep_fn<true, DIRECT, false, true>(gate_up, up, chain)
               : moe_prep_fn<false, DIRECT, false, true>(gate_up, up, chain);
  return moe_prep_fn<true, DIRECT, false, false>(gate_up, up, chain);
}

extern "C" int ktqi_moe_units_prep_go_ssuh(const KtqiMoe* a, void* stream) {
  const Ktqr4dGemm& g = a->q.g;
  const bool gate_up = a->gate_up != 0, up = a->up != 0, decode = a->rw == 16, rot = a->rot != 0;
  const bool can_dot = a->moe_mode == KTQI_MOE_MODE_AUTO || a->moe_mode == KTQI_MOE_MODE_DOT;
  const bool use_i8 = a->moe_mode == KTQI_MOE_MODE_AUTO || a->moe_mode == KTQI_MOE_MODE_I8;
  const bool acc_gather = ktqi_moe_acc_gather(a);
  const bool skip_prep =
      (!rot && a->h_a8 != 0 && (a->moe_mode == KTQI_MOE_MODE_AUTO || a->moe_mode == KTQI_MOE_MODE_I8)) ||
      (decode && (gate_up || up) && a->moe_mode == KTQI_MOE_MODE_F16) ||
      (decode && up && rot && a->moe_mode == KTQI_MOE_MODE_AUTO && g.T > KTQI_MOE_DOT_ROWS);
  const bool need_prep = !skip_prep && (can_dot || use_i8 || rot);
  const bool rk_dec_wl = decode && g.n_class < 0 && g.rk.cb_step > 0;
  const bool dec_utable = ktqi_moe_use_dec_utable(*a);
  const int64_t m_est = ((int64_t)g.T + g.top_k - 1) / g.top_k;
  const bool use_chain = a->chain != 0 && m_est <= KTQI_MOE_CHAIN_MAX_M;
  const bool chain_unbounded = use_chain && ktqi_chain_unbounded();
  if (decode && !need_prep && !acc_gather && !rk_dec_wl && !dec_utable) return RAD_OK;
  KtqiMoe q;
  std::memcpy(&q, a, sizeof q);
  void* args[] = {&q};
  const hipStream_t st = (hipStream_t)stream;
  if (!decode || acc_gather || rk_dec_wl) {
    const bool skip_trail_zero = up && g.n_class == -1;
    unsigned zero_wgs = acc_gather
        ? (ktqi_moe_acc_zero(a)
               ? (unsigned)((((size_t)ktqi_moe_M_tok(a) * (size_t)g.y_cols) / 4u + 255u) / 256u)
               : 0u)
        : (skip_trail_zero ? 0u : (unsigned)((g.T + 7) / 8));
    if (acc_gather) {
      if (zero_wgs > 256u) zero_wgs = 256u;
    } else {
      if (zero_wgs > 64u) zero_wgs = 64u;
    }
    const unsigned u_wgs = 1u + zero_wgs;
    const void* uf = (use_chain && (chain_unbounded || u_wgs <= 48u))
                         ? (const void*)ktqi_moe_units_kernel<r4dchain>
                         : (const void*)ktqi_moe_units_kernel<R4dUnchained>;
    if (hipLaunchKernel(uf, dim3(u_wgs), dim3(256), args, 0, st) != hipSuccess) return RAD_E_DEVICE;
  } else if (dec_utable) {
    const void* duf = use_chain ? (const void*)ktqi_moe_build_decode_units_kernel<r4dchain>
                                : (const void*)ktqi_moe_build_decode_units_kernel<R4dUnchained>;
    if (hipLaunchKernel(duf, dim3(1), dim3(256), args, 0, st) != hipSuccess) return RAD_E_DEVICE;
  }
  if (need_prep) {
    unsigned raw_wgs = (unsigned)a->max_units;
    if (!decode && g.n_class < 0 && raw_wgs > 1024u) raw_wgs = 1024u;
    unsigned prep_wgs = ktqi_cliff_rows(raw_wgs, 1u, 8u);
    if (prep_wgs == 0u) prep_wgs = 1u;
    const bool prep_chain = use_chain && (chain_unbounded || prep_wgs <= 48u);
    const bool prep_direct = decode && !rk_dec_wl;
    const void* pf = prep_direct ? moe_prep_pick<true>(gate_up, up, rot, can_dot, use_i8, prep_chain)
                                 : moe_prep_pick<false>(gate_up, up, rot, can_dot, use_i8, prep_chain);
    const size_t smem = (prep_direct && !dec_utable) ? (size_t)(256 / WAVE32 + 4) * sizeof(int) : 0u;
    if (hipLaunchKernel(pf, dim3(prep_wgs), dim3(256), args, smem, st) != hipSuccess) return RAD_E_DEVICE;
  }
  return RAD_OK;
}

/* Finalize deterministic int32 fixed-point accumulator (moe_ktq_down_gather):
 * 1 block of 256 threads per token row. Reads acc_i32[tok, 8*q..+7], replays any sparse
 * overflow entries when *ovf_cnt > 0, adds optional shared expert (sh * gate), writes optional
 * BF16 y, and fuses optional HyperConn hc_write (hc_h[s] += inj[s] * y) directly from registers. */
static __device__ __forceinline__ float dng_bf2f(uint16_t b) {
  return __builtin_bit_cast(float, (unsigned)b << 16);
}
static __device__ __forceinline__ uint16_t dng_f2bf_fast(float f) {
  return f32_to_bf16(f);
}

template <bool USE_LDS_INJ, int STRIDE>
static __device__ __forceinline__ void ktqi_moe_acc_finalize_row(
    const KtqiMoeFinalize& f, int tok, int q0, const float* s_inj) {
  typedef const __attribute__((address_space(1))) KtqiMoeOvf* GOvf;
  const unsigned raw_ovf = __builtin_amdgcn_readfirstlane(*(gu32)ktqi_uniform_ptr(f.ovf));
  const unsigned n_ovf = raw_ovf < KTQI_MOE_OVF_MAX ? raw_ovf : KTQI_MOE_OVF_MAX;
  const GOvf ovf_buf = (GOvf)((const unsigned char*)ktqi_uniform_ptr(f.ovf) + KTQI_MOE_OVF_HDR_BYTES);

  float gate = 0.0f;
  gu16 sh_row = nullptr;
  if (f.sh) {
    sh_row = (gu16)ktqi_uniform_ptr(f.sh) + (size_t)tok * (size_t)f.sh_pitch;
    if (f.sg) {
      const float g0 = dng_bf2f(((gu16)ktqi_uniform_ptr(f.sg))[(size_t)tok * (size_t)f.sg_pitch]);
      gate = f.sig ? (1.0f / (1.0f + expf(-g0))) : g0;
    } else {
      gate = 1.0f;
    }
  }
  const gi32 acc_row = (gi32)ktqi_uniform_ptr(f.acc_i32) + (size_t)tok * (size_t)f.N;
  uint16_t* const y_row = f.y ? (f.y + (size_t)tok * (size_t)f.y_pitch) : nullptr;
  uint16_t* const h_row = (f.hc > 0 && f.inj && f.hc_h) ? (f.hc_h + (size_t)tok * (size_t)f.hc_pitch) : nullptr;

  const int wpr = f.N >> 3;
  for (int q = q0; q < wpr; q += STRIDE) {
    const int c0 = q << 3;
    const v4i a0 = *(gv4i)(acc_row + c0);
    const v4i a1 = *(gv4i)(acc_row + c0 + 4);
    float yv[8] = {
      (float)a0[0] * KTQI_MOE_ACC_INV_SCALE, (float)a0[1] * KTQI_MOE_ACC_INV_SCALE,
      (float)a0[2] * KTQI_MOE_ACC_INV_SCALE, (float)a0[3] * KTQI_MOE_ACC_INV_SCALE,
      (float)a1[0] * KTQI_MOE_ACC_INV_SCALE, (float)a1[1] * KTQI_MOE_ACC_INV_SCALE,
      (float)a1[2] * KTQI_MOE_ACC_INV_SCALE, (float)a1[3] * KTQI_MOE_ACC_INV_SCALE,
    };
    if (n_ovf > 0u) {
      double ovf_sum[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      for (unsigned oi = 0u; oi < n_ovf; ++oi) {
        if (ovf_buf[oi].tok == tok) {
          const int dc = ovf_buf[oi].col - c0;
          if ((unsigned)dc < 8u) ovf_sum[dc] += (double)ovf_buf[oi].val;
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) yv[e] = (float)((double)yv[e] + ovf_sum[e]);
    }
    uint16_t yb[8];
    if (sh_row) {
      const v4u sp = *(gv4u)(sh_row + c0);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const uint16_t s0 = (uint16_t)(sp[e] & 0xFFFFu);
        const uint16_t s1 = (uint16_t)(sp[e] >> 16);
        const uint16_t p0 = dng_f2bf_fast(dng_bf2f(s0) * gate);
        const uint16_t p1 = dng_f2bf_fast(dng_bf2f(s1) * gate);
        const uint16_t g0 = dng_f2bf_fast(yv[2 * e]);
        const uint16_t g1 = dng_f2bf_fast(yv[2 * e + 1]);
        yb[2 * e]     = dng_f2bf_fast(dng_bf2f(p0) + dng_bf2f(g0));
        yb[2 * e + 1] = dng_f2bf_fast(dng_bf2f(p1) + dng_bf2f(g1));
      }
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) yb[e] = dng_f2bf_fast(yv[e]);
    }
    v4u ypk;
#pragma unroll
    for (int e = 0; e < 4; ++e) ypk[e] = (unsigned)yb[2 * e] | ((unsigned)yb[2 * e + 1] << 16);
    if (y_row) *(v4u*)(y_row + c0) = ypk;
    if (h_row) {
      float yf[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) yf[e] = dng_bf2f(yb[e]);
      for (int s = 0; s < f.hc; ++s) {
        float p_inj;
        if constexpr (USE_LDS_INJ) {
          p_inj = s_inj[s];
        } else {
          p_inj = dng_bf2f(((gu16)ktqi_uniform_ptr(f.inj))[(size_t)tok * (size_t)f.inj_pitch + s]);
        }
        uint16_t* const hs = h_row + (size_t)s * (size_t)f.N + c0;
        const v4u hp = *(gv4u)hs;
        v4u ho;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float h0 = dng_bf2f((uint16_t)(hp[e] & 0xFFFFu));
          const float h1 = dng_bf2f((uint16_t)(hp[e] >> 16));
          const uint16_t o0 = dng_f2bf_fast(h0 + p_inj * yf[2 * e]);
          const uint16_t o1 = dng_f2bf_fast(h1 + p_inj * yf[2 * e + 1]);
          ho[e] = (unsigned)o0 | ((unsigned)o1 << 16);
        }
        *(v4u*)hs = ho;
      }
    }
  }
}

__global__ void __launch_bounds__(256) ktqi_moe_acc_finalize_kernel(KtqiMoeFinalize f) {
  const int tok = (int)blockIdx.x;
  if (tok >= f.M) return;
  const int tid = (int)threadIdx.x;
  __shared__ float s_inj[8];
  if (f.hc > 0 && f.inj && tid < f.hc)
    s_inj[tid] = dng_bf2f(f.inj[(size_t)tok * (size_t)f.inj_pitch + tid]);
  if (f.hc > 0 && f.inj) __syncthreads();
  ktqi_moe_acc_finalize_row<true, 256>(f, tok, tid, s_inj);
}

/* One wave32 per token row for 256 <= N < 2048 (for N=768, wpr=96: 3 coalesced iterations,
 * 0 idle threads, 0 LDS, 0 barriers, and 8x fewer blocks at M >= 512). */
template <int ROWS_PER_BLK>
__global__ void __launch_bounds__(ROWS_PER_BLK * WAVE32)
ktqi_moe_acc_finalize_w32_kernel(KtqiMoeFinalize f) {
  const int tid = (int)threadIdx.x;
  const int wave = ROWS_PER_BLK > 1 ? (tid / WAVE32) : 0;
  const int lane = ROWS_PER_BLK > 1 ? (tid % WAVE32) : tid;
  const uint32_t tok = (uint32_t)blockIdx.x * (uint32_t)ROWS_PER_BLK + (uint32_t)wave;
  if (tok >= (uint32_t)f.M) return;
  ktqi_moe_acc_finalize_row<false, WAVE32>(f, (int)tok, lane, nullptr);
}

extern "C" int ktqi_launch_moe_finalize(const KtqiMoeFinalize* f, void* stream) {
  if (!f || f->M < 1 || f->N < 128 || (f->N % 128) != 0) return RAD_E_SHAPE;
  KtqiMoeFinalize q;
  std::memcpy(&q, f, sizeof q);
  void* args[] = {&q};
  if (f->N >= 256 && f->N < 2048) {
    if (f->M >= 512) {
      const unsigned gx = ktqi_cliff_rows((unsigned)((f->M + 7) / 8), 1u, 8u);
      if (hipLaunchKernel((const void*)ktqi_moe_acc_finalize_w32_kernel<8>, dim3(gx), dim3(8 * WAVE32),
                          args, 0, (hipStream_t)stream) != hipSuccess)
        return RAD_E_DEVICE;
    } else {
      if (hipLaunchKernel((const void*)ktqi_moe_acc_finalize_w32_kernel<1>, dim3((unsigned)f->M), dim3(WAVE32),
                          args, 0, (hipStream_t)stream) != hipSuccess)
        return RAD_E_DEVICE;
    }
    return RAD_OK;
  }
  const unsigned gx = ktqi_cliff_rows((unsigned)f->M, 1u, 8u);
  if (hipLaunchKernel((const void*)ktqi_moe_acc_finalize_kernel, dim3(gx), dim3(256), args, 0,
                      (hipStream_t)stream) != hipSuccess)
    return RAD_E_DEVICE;
  return RAD_OK;
}
#endif

// ----------------------------------------------------------------------------- one unit x one 128-column block
// The workgroup: 8 MATS / NPW waves, wave c holding local tiles c NPW .. c NPW + NPW - 1 of the block's 8 MATS (gate's
// 8, then up's 8); MT 16-row tiles of the unit's rows [rc, r1).
template <class R, int NPW, int MATS, int MT, bool TOK_X = (MATS == 2), bool RELU2 = false, bool KS = false, bool ACC_OUT = false>
static __device__ __forceinline__ void moe_pass(const Ktqr4dGemm& p, const Planes& w, int cb, int rc, int r1, float* lds,
                                                int m, bool rot_in, uint32_t inv_k = 0u, int unit_id = 0, int ksn = 1,
                                                float* kpart = nullptr, unsigned* kctr = nullptr, int z_slice = -1,
                                                const void* ew = nullptr, int ew_pitch = 0, bool ew_f32 = false,
                                                int32_t* acc_i32 = nullptr, void* ovf = nullptr, int M_tok = 0,
                                                bool one_row_dot2 = false) {
  static_assert(!KS || MT == 1, "moe_pass K-split is decode (MT=1) only");
  static_assert(!ACC_OUT || (!KS && MATS == 1 && !RELU2), "ACC_OUT is unsplit down only");
  constexpr int NW = R::NW;
  /* Keep f16-mode moe_pass on exact codebook fp16 weights (DQ=false) so gate_up activation
   * (gelu_tanh/silu) stays within the strict 1/256 (1 bf16 ULP) bound against moe_ref.c;
   * production auto/dot/i8 paths use moe_dot_pass (sudot4) and moe_i8_pass (i8 WMMA). */
  constexpr bool DQ = false;
  const int WORDS = R::words(m);
  constexpr bool FUSE_ROT = (MT == 1 && TOK_X);
  static_assert(!FUSE_ROT || NPW == 2, "FUSE_ROT assumes 4 waves/matrix (NPW == 2)");
  constexpr int PF = (MT == 1) ? 3 : KTQI_MOE_PF;
  const int tid = (int)threadIdx.x, lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  const int col_local = wave;
  const int h = lane >> 4, nl = lane & 15;
  const int width = MATS == 2 ? w.rows / 2 : w.rows;   // the output's columns
  if (cb * 128 >= width) {
    if constexpr (!ACC_OUT) {
      if ((!KS || z_slice == 0) && cb * 128 < p.y_cols) {
        const gi32 sorted_d = (gi32)ktqi_uniform_ptr(p.sorted);
        uint16_t* const y16 = (uint16_t*)p.y;
        const int c0 = cb * 128, c1 = min(c0 + 128, p.y_cols);
        for (int r = rc; r < r1; ++r)
          if (sorted_d[r] < 0)
            for (int c = c0 + tid; c < c1; c += (int)blockDim.x) y16[(size_t)r * p.y_pitch + c] = 0;
      }
    }
    return;
  }
  const int ntiles = w.rows / 16, ksteps = w.cols / 16, nkb = w.cols / 128;
  /* Per-expert K-split skip on ragged down: pruned experts with W_e < 2560 (nkb < 20) run unsplit on z=0. */
  const bool do_ks = KS && !(p.n_class == -2 && nkb < 20);
  int kb0 = 0, kb1 = nkb;
  const int z = do_ks ? z_slice : 0;
  if constexpr (KS) {
    if (!do_ks) {
      if (z_slice != 0) return;
    } else {
      kb0 = nkb * z / ksn;
      kb1 = nkb * (z + 1) / ksn;
    }
  }
  const int ks0 = do_ks ? kb0 * 8 : 0;
  const int kps = do_ks ? (kb1 - kb0) * 8 : ksteps;
  const int vl = col_local * NPW;
  const int mat = vl / 8;
  const int nt0 = mat * (width / 16) + cb * 8 + vl % 8;

  const R plan(lane, m);
  const unsigned* wexp = w.codes;
  const size_t kbytes = (size_t)ntiles * WORDS * 4;

  // Tile t's rows: rc + 16 t + nl; a row past the run reads the run's first row (valid memory) and is not stored.
  const gi32 sorted = (gi32)ktqi_uniform_ptr(p.sorted);
  const void* xr_base = rot_in ? p.xr : p.x;
  const int64_t xr_el_pitch = rot_in ? p.xr_pitch : p.x_pitch;
  int row[MT];
  bool in_run[MT], live[MT];
  unsigned avo[MT];
#pragma unroll
  for (int t = 0; t < MT; t++) {
    row[t] = rc + KTQ_BLOCK * t + nl;
    in_run[t] = row[t] < r1;
    live[t] = in_run[t] && sorted[in_run[t] ? row[t] : rc] >= 0;
    avo[t] = (unsigned)((size_t)(in_run[t] ? row[t] : rc) * xr_el_pitch + 4 * h) * 2;
  }
  const gu8 abase = (gu8)(const unsigned char*)((const _Float16*)xr_base + (size_t)mat * w.cols + (size_t)ks0 * 16);

  v8f acc[MT][NPW];
#pragma unroll
  for (int t = 0; t < MT; t++)
#pragma unroll
    for (int j = 0; j < NPW; j++) acc[t][j] = (v8f)(0.f);

  const __amdgpu_buffer_rsrc_t wrs =
      __builtin_amdgcn_make_buffer_rsrc((void*)ktqi_uniform_ptr(wexp), (short)0, 0x7fffffff, 0x31004000);
  const unsigned bso = (unsigned)(((size_t)ks0 * ntiles + nt0) * WORDS * 4);
  [[maybe_unused]] const unsigned bwm = 4u * (unsigned)plan.woff[0][0];
  [[maybe_unused]] const unsigned bw0 = 4u * (unsigned)plan.woff[0][1];
  [[maybe_unused]] const unsigned bwp = 4u * (unsigned)plan.woff[1][NW - 1];

  // Plain weight loads (kAux=0): avoids L1/L2 bypass on overlapping 128-B cache lines across adjacent tiles/lanes.
  constexpr int kAux = 0;

  v8h svp[epi_opw<NPW, MATS>()][MATS];
  svh_early<NPW, MATS>(w, col_local, lane, cb, svp);

#define MOE_LOAD_W(ks, W_)                                                           \
  do {                                                                               \
    const unsigned so_ = bso + (unsigned)(ks) * (unsigned)kbytes;                    \
    _Pragma("unroll") for (int j = 0; j < NPW; j++) {                                \
      if constexpr (R::K4) {                                                         \
        const unsigned m_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwm + j * WORDS * 4, so_, kAux); \
        const unsigned z_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bw0 + j * WORDS * 4, so_, kAux); \
        const unsigned q_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwp + j * WORDS * 4, so_, kAux); \
        W_[j][0][0] = m_; W_[j][0][1] = z_; W_[j][1][0] = z_; W_[j][1][1] = q_;      \
      } else {                                                                       \
        _Pragma("unroll") for (int r = 0; r < 2; r++)                                \
          _Pragma("unroll") for (int x = 0; x < NW; x++) {                           \
            if constexpr (R::JOIN) {                                                 \
              if (r == 0 && x == 1) { W_[j][0][1] = 0u; continue; }                  \
            }                                                                        \
            if constexpr (R::JOIN3) {                                                \
              if (r == 0 && x == 2) { W_[j][0][2] = 0u; continue; }                  \
            }                                                                        \
            W_[j][r][x] = __builtin_amdgcn_raw_buffer_load_b32(wrs, 4u * (unsigned)plan.woff[r][x] + j * WORDS * 4, so_, kAux); \
          }                                                                          \
      }                                                                              \
    }                                                                                \
  } while (0)

  if constexpr (FUSE_ROT) {
    // Fuse rotate128 cooperatively into double-buffered XOR-swizzled LDS (2 stages x MATS x 16 x 128 halfs = 16 KiB
    // for MATS=2, 8 KiB for MATS=1). Swizzle chunk ^ (row & 15) is bank-conflict-free on both 8-B stores
    // and 8-B frag_lds reads across all nrows 1..16, keeping gate_up within 16 KiB (4 WGs/CU = 8 waves/SIMD).
    constexpr int kMatHalfs = 16 * 128;
    constexpr int kStageHalfs = MATS * kMatHalfs;
    const int nkb_s = kb1 - kb0;
    const int nrows = r1 - rc;
    const int w_mat = wave & 3;
    const int lrow = in_run[0] ? nl : 0;
    const int rsw = lrow & 15;
    typedef const __attribute__((address_space(1))) v2u* gv2;
    const gu8 xb = (gu8)ktqi_uniform_ptr(p.x);
    const gu8 suh_ptr = (gu8)(const unsigned char*)ktqi_uniform_ptr(mat ? w.suh1 : w.suh);
    auto stage_rot = [&](int kb, int st) {
      if (w_mat >= nrows) return;
      _Float16* const dst_mat = ((_Float16*)lds) + st * kStageHalfs + mat * kMatHalfs;
      const v2u sv = *(gv2)(suh_ptr + (size_t)(kb * 128 + 4 * lane) * 2);
      for (int bi = w_mat; bi < nrows; bi += 4) {
        const int bt = __builtin_amdgcn_readfirstlane(sorted[rc + bi]);
        v2u o = (v2u)(0u);
        if (bt >= 0) {
          const int xrow = (int)min(moe_slot_token((uint32_t)bt, inv_k), (uint32_t)(p.n_tok - 1));
          const v2u xv = *(gv2)(xb + ((size_t)xrow * p.x_pitch + kb * 128 + 4 * lane) * 2);
          o = rotate128_math(xv, sv, p.x_bf16 == 0, lane);
        }
        const int sc = lane ^ (bi & 15);
        *(v2u*)(dst_mat + bi * 128 + 4 * sc) = o;
      }
    };
    if (nkb_s > 0) {
      unsigned wb[2][NPW][2][NW];
      stage_rot(kb0, 0);
      MOE_LOAD_W(0, wb[0]);
      if (1 < kps) MOE_LOAD_W(1, wb[1]);
      lds_barrier();
      for (int g = 0; g < nkb_s; g++) {
        const int cur = g & 1, nxt = cur ^ 1;
        const _Float16* const src_row = ((const _Float16*)lds) + cur * kStageHalfs + mat * kMatHalfs + lrow * 128;
        // Prefetch next 128-K block's suh + first row's x into VGPRs so global latency hides behind all 8 WMMA steps.
        v2u nxv = (v2u)(0u), nsv = (v2u)(0u);
        int nbt = -1;
        if (g + 1 < nkb_s && w_mat < nrows) {
          const int nkb_i = kb0 + g + 1;
          nsv = *(gv2)(suh_ptr + (size_t)(nkb_i * 128 + 4 * lane) * 2);
          nbt = __builtin_amdgcn_readfirstlane(sorted[rc + w_mat]);
          if (nbt >= 0) {
            const int xrow = (int)min(moe_slot_token((uint32_t)nbt, inv_k), (uint32_t)(p.n_tok - 1));
            nxv = *(gv2)(xb + ((size_t)xrow * p.x_pitch + nkb_i * 128 + 4 * lane) * 2);
          }
        }
#pragma unroll
        for (int u = 0; u < 8; u++) {
          const int ks = g * 8 + u;
          const int c0 = (4 * u + h) ^ rsw, c1 = (4 * u + h + 2) ^ rsw;
          const v2ull ax = {*(const unsigned long long*)(src_row + 4 * c0),
                            *(const unsigned long long*)(src_row + 4 * c1)};
          const v8h af = __builtin_bit_cast(v8h, ax);
          v8h wf[NPW];
#pragma unroll
          for (int j = 0; j < NPW; j++) wf[j] = plan.template decode<DQ>(wb[u & 1][j]);
          if (ks + 2 < kps) MOE_LOAD_W(ks + 2, wb[u & 1]);
#pragma unroll
          for (int j = 0; j < NPW; j++) acc[0][j] = mma(wf[j], af, acc[0][j]);
        }
        if (g + 1 < nkb_s) {
          if (w_mat < nrows) {
            const int nkb_i = kb0 + g + 1;
            _Float16* const dst_mat = ((_Float16*)lds) + nxt * kStageHalfs + mat * kMatHalfs;
            const v2u o0 = nbt >= 0 ? rotate128_math(nxv, nsv, p.x_bf16 == 0, lane) : (v2u)(0u);
            *(v2u*)(dst_mat + w_mat * 128 + 4 * (lane ^ (w_mat & 15))) = o0;
            for (int bi = w_mat + 4; bi < nrows; bi += 4) {
              const int bt = __builtin_amdgcn_readfirstlane(sorted[rc + bi]);
              v2u o = (v2u)(0u);
              if (bt >= 0) {
                const int xrow = (int)min(moe_slot_token((uint32_t)bt, inv_k), (uint32_t)(p.n_tok - 1));
                const v2u xv = *(gv2)(xb + ((size_t)xrow * p.x_pitch + nkb_i * 128 + 4 * lane) * 2);
                o = rotate128_math(xv, nsv, p.x_bf16 == 0, lane);
              }
              *(v2u*)(dst_mat + bi * 128 + 4 * (lane ^ (bi & 15))) = o;
            }
          }
          lds_barrier();
        }
      }
      lds_barrier();
    }
  } else {
    const __amdgpu_buffer_rsrc_t ars =
        __builtin_amdgcn_make_buffer_rsrc((void*)ktqi_uniform_ptr((const void*)abase), (short)0, 0x7fffffff, 0x31004000);
#define MOE_LOAD(ks, W_, A_)                                                         \
  do {                                                                               \
    MOE_LOAD_W(ks, W_);                                                              \
    _Pragma("unroll") for (int t = 0; t < MT; t++) {                                 \
      const v2u x0_ = __builtin_amdgcn_raw_buffer_load_b64(ars, avo[t], (unsigned)(ks) * 32u, 0);       \
      const v2u x1_ = __builtin_amdgcn_raw_buffer_load_b64(ars, avo[t] + 16u, (unsigned)(ks) * 32u, 0); \
      const v4u x4_ = {x0_[0], x0_[1], x1_[0], x1_[1]};                              \
      A_[t] = __builtin_bit_cast(v8h, x4_);                                          \
    }                                                                                \
  } while (0)
#define MOE_COMPUTE(W_, A_)                                                          \
  do {                                                                               \
    _Pragma("unroll") for (int j = 0; j < NPW; j++) {                                \
      const v8h wf = plan.template decode<DQ>(W_[j]);   /* THE CODEBOOK HOOK */      \
      _Pragma("unroll") for (int t = 0; t < MT; t++) acc[t][j] = mma(wf, A_[t], acc[t][j]); \
    }                                                                                \
  } while (0)

    // The loads are unconditional (the step index clamps to the last one); guard empty KS slices (kps == 0).
    if (kps > 0) {
      auto run_wmma = [&]() {
        unsigned wb[PF][NPW][2][NW];
        v8h ab[PF][MT];
#pragma unroll
        for (int u = 0; u < PF - 1; u++) MOE_LOAD(u < kps ? u : kps - 1, wb[u], ab[u]);
        int ks = 0;
        for (; ks + PF <= kps; ks += PF) {
#pragma unroll
          for (int u = 0; u < PF; u++) {
            const int ls = ks + u + PF - 1 < kps ? ks + u + PF - 1 : kps - 1;
            MOE_LOAD(ls, wb[(u + PF - 1) % PF], ab[(u + PF - 1) % PF]);
            MOE_COMPUTE(wb[u], ab[u]);
          }
        }
#pragma unroll
        for (int u = 0; u < PF - 1; u++)
          if (ks + u < kps) MOE_COMPUTE(wb[u], ab[u]);
      };
      if constexpr (MT == 1) {
        // Brilliance: upstream takes this branch for every one-row unit. Its last bits differ from run_wmma's, so a
        // token's sum would depend on whether another row of the pass shares the expert. Off by default (moe.c).
        if (one_row_dot2 && __builtin_amdgcn_readfirstlane(r1 - rc) == 1) {
          float dacc[NPW];
#pragma unroll
          for (int j = 0; j < NPW; j++) dacc[j] = 0.f;
          unsigned wb[PF][NPW][2][NW];
          v8h ab[PF];
          auto load1 = [&](int ks_i, unsigned (&W_)[NPW][2][NW], v8h& A_) {
            MOE_LOAD_W(ks_i, W_);
            const v2u x0_ = __builtin_amdgcn_raw_buffer_load_b64(ars, avo[0], (unsigned)ks_i * 32u, 0);
            const v2u x1_ = __builtin_amdgcn_raw_buffer_load_b64(ars, avo[0] + 16u, (unsigned)ks_i * 32u, 0);
            const v4u x4_ = {x0_[0], x0_[1], x1_[0], x1_[1]};
            A_ = __builtin_bit_cast(v8h, x4_);
          };
          auto comp1 = [&](const unsigned (&W_)[NPW][2][NW], v8h A_) {
#pragma unroll
            for (int j = 0; j < NPW; j++) {
              const v8h wf = plan.template decode<DQ>(W_[j]);
              float d_ = dacc[j];
#pragma unroll
              for (int e = 0; e < 8; e += 2)
                d_ = __builtin_amdgcn_fdot2((v2h){wf[e], wf[e + 1]}, (v2h){A_[e], A_[e + 1]}, d_, false);
              dacc[j] = d_;
            }
          };
#pragma unroll
          for (int u = 0; u < PF - 1; u++) load1(u < kps ? u : kps - 1, wb[u], ab[u]);
          int ks = 0;
          for (; ks + PF <= kps; ks += PF) {
#pragma unroll
            for (int u = 0; u < PF; u++) {
              const int ls = ks + u + PF - 1 < kps ? ks + u + PF - 1 : kps - 1;
              load1(ls, wb[(u + PF - 1) % PF], ab[(u + PF - 1) % PF]);
              comp1(wb[u], ab[u]);
            }
          }
#pragma unroll
          for (int u = 0; u < PF - 1; u++)
            if (ks + u < kps) comp1(wb[u], ab[u]);
#pragma unroll
          for (int j = 0; j < NPW; j++) {
            const float c = dacc[j] + __shfl_xor(dacc[j], 16, WAVE32);
#pragma unroll
            for (int e = 0; e < 8; e++) acc[0][j][e] = __shfl(c, 8 * h + e, WAVE32);
          }
        } else {
          run_wmma();
        }
      } else {
        run_wmma();
      }
    }
#undef MOE_LOAD
#undef MOE_COMPUTE
  }
#undef MOE_LOAD_W

  if constexpr (DQ) {
    const float step = (float)__builtin_bit_cast(_Float16, (unsigned short)KTQI_I8_STEP);
#pragma unroll
    for (int t = 0; t < MT; t++)
#pragma unroll
      for (int j = 0; j < NPW; j++) acc[t][j] *= step;
  }

  if constexpr (KS) {
    if (do_ks) {
      // Deterministic K-split reduction: each slice writes MATS * 16 * 128 floats to kpart; the last
      // arriving workgroup resets kctr[slot], acquires partials, sums slices 0..ksn-1 in order, and runs epilogue.
      const int ncb = p.y_cols / 128;
      const int slot = unit_id * ncb + cb;
      constexpr size_t kSliceElems = (size_t)MATS * 16 * 128;
      float* const kp = (float*)ktqi_uniform_ptr(kpart);
      unsigned* const kc = (unsigned*)ktqi_uniform_ptr(kctr);
      float* const pz = kp + ((size_t)slot * ksn + (size_t)z) * kSliceElems;
#pragma unroll
      for (int j = 0; j < NPW; j++) {
        if (in_run[0]) {
          float* const d = pz + ((size_t)(wave * NPW + j) * 16 + nl) * 16 + 8 * h;
          *(v4f*)d = (v4f){acc[0][j][0], acc[0][j][1], acc[0][j][2], acc[0][j][3]};
          *(v4f*)(d + 4) = (v4f){acc[0][j][4], acc[0][j][5], acc[0][j][6], acc[0][j][7]};
        }
      }
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
      __syncthreads();
      if (tid == 0)
        ((unsigned*)lds)[0] = __hip_atomic_fetch_add(&kc[slot], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
      __syncthreads();
      const unsigned arrived = (unsigned)__builtin_amdgcn_readfirstlane((int)((unsigned*)lds)[0]);
      __syncthreads();
      if (arrived != (unsigned)ksn - 1u) return;
      if (tid == 0) __hip_atomic_store(&kc[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#pragma unroll
      for (int j = 0; j < NPW; j++) {
        v8f s = (v8f)(0.f);
        if (in_run[0]) {
          for (int z2 = 0; z2 < ksn; z2++) {
            const gf32 d = (gf32)(kp + ((size_t)slot * ksn + (size_t)z2) * kSliceElems +
                                  ((size_t)(wave * NPW + j) * 16 + nl) * 16 + 8 * h);
            const v4f a = *(gv4f)d, b = *(gv4f)(d + 4);
            s += (v8f){a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
          }
        }
        acc[0][j] = s;
      }
    }
  }

#pragma unroll
  for (int t = 0; t < MT; t++) {
    const int slot = ACC_OUT ? (in_run[t] ? sorted[row[t]] : -1) : -1;
    if (t + 1 < MT) {
      epilogue_block<NPW, MATS, true, false, true, RELU2, true, ACC_OUT>(
          p, w, acc[t], col_local, 0, lane, cb, row[t], in_run[t], live[t], lds, svp, 0,
          ew, ew_pitch, ew_f32, acc_i32, ovf, inv_k, M_tok, slot);
    } else {
      epilogue_block<NPW, MATS, true, false, true, RELU2, false, ACC_OUT>(
          p, w, acc[t], col_local, 0, lane, cb, row[t], in_run[t], live[t], lds, svp, 0,
          ew, ew_pitch, ew_f32, acc_i32, ovf, inv_k, M_tok, slot);
    }
  }
}

template <class R, int NPW, int MATS, int MT, bool DIRECT, bool TOK_X = (MATS == 2), bool RELU2 = false, bool KS = false, int DNG = 1, bool ACC_OUT = false>
static __device__ __forceinline__ void ktqi_moe_gemm_body(const KtqiMoe& q, float* lds, int bx, int by, int bz) {
  const Ktqr4dGemm& p = q.q.g;
  const bool can_dot = q.moe_mode == KTQI_MOE_MODE_AUTO || q.moe_mode == KTQI_MOE_MODE_DOT;
  int u = by;
  const int ncb = p.y_cols / 128;
  int cb0 = bx * DNG;
  int z_cur = bz;
  int e = 0, rc = 0, r1 = 0;
  if constexpr (DIRECT) {
    constexpr int NTH = 8 * MATS / NPW * WAVE32;
    bool rk_done = false;
    if constexpr (MATS == 1 && DNG == 1) {
      if (p.n_class < 0 && p.rk.cb_step > 0) {
        const gi32 u_ptr = (gi32)ktqi_uniform_ptr(q.units);
        const uint32_t n_tiles = (uint32_t)__builtin_amdgcn_readfirstlane(u_ptr[1]);
        const uint32_t ksn_u = KS ? (uint32_t)q.q.ksn : 1u;
        const uint32_t n_total = n_tiles * ksn_u;
        const uint32_t t_raw = (uint32_t)bx;
        if (t_raw >= n_total) return;
        const uint32_t t = KS ? (t_raw / ksn_u) : t_raw;
        z_cur = KS ? (int)(t_raw - t * ksn_u) : 0;
        uint32_t u_cur = 0u;
        if (!ktqi_moe_rk_tile_unpack(q, t, 1u, u_cur, cb0, e, rc, r1)) return;
        u = (int)u_cur;
        rk_done = true;
      }
    }
    if (!rk_done) {
      if constexpr (!ACC_OUT) {
        if (!can_dot && by == 0 && (!KS || bz == 0)) {
          if constexpr (DNG == 1) {
            ktqi_moe_zero_unowned<NTH>(p, cb0);
          } else {
#pragma unroll
            for (int g = 0; g < DNG; ++g)
              if (cb0 + g < ncb) ktqi_moe_zero_unowned<NTH>(p, cb0 + g);
          }
        }
      }
      if (ktqi_moe_use_dec_utable(q)) {
        if (!ktqi_moe_read_dec_unit(q.units, (uint32_t)u, e, rc, r1)) return;
      } else {
        if (!ktqi_moe_find_unit<NTH>(p, q.rw, q.max_units, u, lds, e, rc, r1)) return;
      }
    }
  } else {
    const gi32 u_ptr = (gi32)ktqi_uniform_ptr(q.units);
    if (u >= __builtin_amdgcn_readfirstlane(u_ptr[0])) return;
    const gi32 un = u_ptr + KTQI_MOE_UNIT_HEAD + 4 * u;
    e = __builtin_amdgcn_readfirstlane(un[0]);
    rc = __builtin_amdgcn_readfirstlane(un[1]);
    r1 = __builtin_amdgcn_readfirstlane(un[2]);
  }
  if (can_dot && (r1 - rc) <= KTQI_MOE_DOT_ROWS) return;
  const Planes w = planes_of(p, e);
  if constexpr (DNG == 1) {
    moe_pass<R, NPW, MATS, MT, TOK_X, RELU2, KS, ACC_OUT>(
        p, w, cb0, rc, r1, lds, q.q.m, q.rot != 0, q.inv_k, u, q.q.ksn, q.q.part, q.q.kctr, z_cur,
        ktqi_moe_ew(&q), ktqi_moe_ew_pitch(&q), ktqi_moe_ew_f32(&q), ktqi_moe_acc_i32(&q),
        ktqi_moe_ovf(&q), ktqi_moe_M_tok(&q), q.one_row_dot2 != 0);
  } else {
    for (int g = 0; g < DNG; ++g) {
      if (cb0 + g >= ncb) break;
      moe_pass<R, NPW, MATS, MT, TOK_X, RELU2, KS, ACC_OUT>(
          p, w, cb0 + g, rc, r1, lds, q.q.m, q.rot != 0, q.inv_k, u, q.q.ksn, q.q.part, q.q.kctr, z_cur,
          ktqi_moe_ew(&q), ktqi_moe_ew_pitch(&q), ktqi_moe_ew_f32(&q), ktqi_moe_acc_i32(&q),
          ktqi_moe_ovf(&q), ktqi_moe_M_tok(&q), q.one_row_dot2 != 0);
      if (g + 1 < DNG && cb0 + g + 1 < ncb) lds_barrier();
    }
  }
}

template <class R, int NPW, int MATS, int MT, bool DIRECT, bool TOK_X = (MATS == 2), bool RELU2 = false, class CH = R4dUnchained, bool KS = false, int DNG = 1, bool ACC_OUT = false>
__global__ void __launch_bounds__(8 * MATS / NPW * WAVE32)
__attribute__((amdgpu_waves_per_eu((MATS == 2 && MT > 1) ? 4 : (MT == 1 ? 8 : 6), (MATS == 2 && MT > 1) ? 4 : (MT == 1 ? 8 : 6))))
ktqi_moe_gemm_kernel(KtqiMoe q) {
  if constexpr (CH::on) r4d_chain_wait();
  int bx = (int)blockIdx.x;
  int by = (int)blockIdx.y;
  int bz = KS ? (int)blockIdx.z : 0;
#ifdef __HIP_DEVICE_COMPILE__
  if constexpr (KS) {
    asm volatile("" : "+s"(bx), "+s"(by), "+s"(bz));
  } else {
    asm volatile("" : "+s"(bx), "+s"(by));
  }
#endif
  extern __shared__ float lds[];
  ktqi_moe_gemm_body<R, NPW, MATS, MT, DIRECT, TOK_X, RELU2, KS, DNG, ACC_OUT>(q, lds, bx, by, bz);
  if constexpr (CH::on) r4d_chain_done();
}

// epilogue_block's EPIC form for a run of at most two rows (moe_dot_pass, one matrix). epilogue_block spreads a row
// over two lanes of every wave, so at these heights nearly all of its lanes compute nothing; here one wave runs the
// 16-point transforms and then one wave a row does the rest in registers, 4 columns a lane (rotate128's layout), with
// no LDS restage for h_rot. Same sums in the same order: bit-identical. `tr`: the K loop's sums, [8 tiles][TT][16],
// published; the 8 KiB region past them is free. Leaves no barrier behind.
template <int TT, bool RELU2, class G>
static __device__ __forceinline__ void moe_dot_epilogue(const G& p, const Planes& w, int cb, int rc, int nrows, int wave,
                                                        int lane, float* tr) {
  static_assert(TT == 2, "one wave holds the 16-point transforms of 8 tiles x 2 rows");
  constexpr float RS = 0.08838834764831845f;  // 1 / sqrt(128)
  float* const xs = tr + 8 * TT * 16;
  if (wave == 0) {
    const int o = ((lane & 7) * TT + ((lane >> 3) & 1)) * 16 + 8 * (lane >> 4);
    const v4f a = *(const v4f*)(tr + o), b = *(const v4f*)(tr + o + 4);
    float v[8] = {a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
    had16_lane(v, lane >> 4 ? -1.f : 1.f);
    lds_put(xs + o, v);
  }
  lds_barrier();
  if (wave >= nrows) return;
  typedef const __attribute__((address_space(1))) v2u* gv2;
  const int row = rc + wave, n0 = cb * 128 + 4 * lane, t = lane >> 2;
  const bool live = __builtin_amdgcn_readfirstlane(((gi32)ktqi_uniform_ptr(p.sorted))[row]) >= 0;
  const v4h sv = __builtin_bit_cast(v4h, *(gv2)((const unsigned char*)ktqi_uniform_ptr(w.svh) + (size_t)n0 * 2));
  float even[4] = {0.f, 0.f, 0.f, 0.f}, odd[4] = {0.f, 0.f, 0.f, 0.f};   // the signed sums over the even and odd tiles
#pragma unroll
  for (int t2 = 0; t2 < 8; t2++) {
    const float sg = (__builtin_popcount(t & ~1 & t2) & 1) ? -1.f : 1.f;
    const v4f a = *(const v4f*)(xs + (t2 * TT + wave) * 16 + 4 * (lane & 3));
    float* const sum = (t2 & 1) ? odd : even;
#pragma unroll
    for (int e = 0; e < 4; e++) sum[e] = fmaf(sg, a[e], sum[e]);
  }
  float y[4];
#pragma unroll
  for (int e = 0; e < 4; e++) y[e] = (((t & 1) ? even[e] - odd[e] : even[e] + odd[e]) * RS) * (float)sv[e];
  if constexpr (RELU2) {
    v4h hv = {(_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f};
    if (live) {
#pragma unroll
      for (int e = 0; e < 4; e++) hv[e] = relu2_clamped_f16(y[e], p.limit);
    }
    const v2u hu = __builtin_bit_cast(v2u, hv);
    if (p.h_rot) {
      const v2u sr = *(gv2)((const unsigned char*)ktqi_uniform_ptr(w.dn_suh) + (size_t)n0 * 2);
      store_hrot_row(p, w.rows, row, cb, lane, live, live ? rotate128_math(hu, sr, true, lane) : (v2u)(0u));
    } else {
      st_row<kStH>((_Float16*)p.y + (size_t)row * p.y_pitch + n0, hu);
    }
  } else {
    const unsigned live_m = live ? 0xFFFFFFFFu : 0u;
    v2u out;
#pragma unroll
    for (int q = 0; q < 2; q++)
      out[q] = ((unsigned)f32_to_bf16(y[2 * q]) | ((unsigned)f32_to_bf16(y[2 * q + 1]) << 16)) & live_m;
    st_row<kStY>((unsigned short*)p.y + (size_t)row * p.y_pitch + n0, out);
  }
}

// ----------------------------------------------------------------------------- mad byte-sum sudot4 GEMV (dot_run)
template <int N>
struct DotRows { static constexpr int value = N; };

template <class R, int NPW, int MATS, int TT, bool RELU2 = false, bool KS = false, bool FUSE_ROT = false>
static __device__ __forceinline__ void moe_dot_pass(const Ktqr4dGemm& p, const Planes& w, int cb, int rc, int r1,
                                                    uint32_t xr_stride, float* lds, int m, int unit_id = 0,
                                                    int ksn = 1, float* kpart = nullptr, unsigned* kctr = nullptr,
                                                    bool h_a8 = false, int z_slice = -1, uint32_t inv_k = 0u) {
  static_assert(R::CBV == KTQI_DEV_CB_MAD, "dot_run is mad's");
  constexpr int NW = R::NW, PF = MATS == 1 ? KTQI_MOE_DOT_PF : KTQI_MOE_PF;
  static_assert(8 % PF == 0, "the load stages must divide a block's 8 k-steps");
  const int WORDS = R::words(m);
  const int tid = (int)threadIdx.x, lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  const int h = lane >> 4, nl = lane & 15;
  const int nrows = r1 - rc;
  const int width = MATS == 2 ? w.rows / 2 : w.rows;
  if (cb * 128 >= width) {
    if ((!KS || z_slice == 0) && cb * 128 < p.y_cols) {
      const gi32 sorted_d = (gi32)ktqi_uniform_ptr(p.sorted);
      uint16_t* const y16 = (uint16_t*)p.y;
      const int c0 = cb * 128, c1 = min(c0 + 128, p.y_cols);
      for (int r = rc; r < r1; ++r)
        if (sorted_d[r] < 0)
          for (int c = c0 + tid; c < c1; c += (int)blockDim.x) y16[(size_t)r * p.y_pitch + c] = 0;
    }
    return;
  }
  const int ntiles = w.rows / 16, K = w.cols, nkb = K / 128;
  const bool do_ks = KS && !(p.n_class == -2 && nkb < 20);
  int kb0 = 0, kb1 = nkb;
  const int z = do_ks ? z_slice : 0;
  if constexpr (KS) {
    if (!do_ks) {
      if (z_slice != 0) return;
    } else {
      kb0 = nkb * z / ksn;
      kb1 = nkb * (z + 1) / ksn;
    }
  }
  const int nkb_s = kb1 - kb0, kps = nkb_s * 8;
  const int vl = wave * NPW, mat = vl / 8, w_mat = wave & 3;
  const int nt0 = mat * (width / 16) + cb * 8 + vl % 8;

  const size_t RB = (size_t)KTQI_MAD_ROW_BYTES(K);
  const unsigned char* const reg = (const unsigned char*)ktqi_uniform_ptr(p.xr) + (size_t)mat * RB;

  const R plan(lane, m);
  const __amdgpu_buffer_rsrc_t wrs =
      __builtin_amdgcn_make_buffer_rsrc((void*)ktqi_uniform_ptr(w.codes), (short)0, 0x7fffffff, 0x31004000);
  [[maybe_unused]] const __amdgpu_buffer_rsrc_t xrs =
      __builtin_amdgcn_make_buffer_rsrc((void*)ktqi_uniform_ptr(reg), (short)0, 0x7fffffff, 0x31004000);
  const size_t tile0 = (size_t)kb0 * 8 * ntiles + nt0;
  const unsigned bso = (unsigned)(tile0 * WORDS * 4), kbytes = (unsigned)ntiles * WORDS * 4, jbytes = WORDS * 4;
  [[maybe_unused]] const unsigned bwm = 4u * (unsigned)plan.woff[0][0];
  [[maybe_unused]] const unsigned bw0 = 4u * (unsigned)plan.woff[0][1];
  [[maybe_unused]] const unsigned bwp = 4u * (unsigned)plan.woff[1][NW - 1];
  constexpr int kAux = KTQR4D_NT ? 1 : 0;

  auto loadw = [&](int ks, unsigned (&W)[NPW][2][NW]) {
    const unsigned so = bso + (unsigned)ks * kbytes;
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      if constexpr (R::K4) {
        const unsigned m_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwm + j * jbytes, so, kAux);
        const unsigned z_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bw0 + j * jbytes, so, kAux);
        const unsigned q_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwp + j * jbytes, so, kAux);
        W[j][0][0] = m_; W[j][0][1] = z_; W[j][1][0] = z_; W[j][1][1] = q_;
      } else {
#pragma unroll
        for (int r = 0; r < 2; r++)
#pragma unroll
          for (int x = 0; x < NW; x++) {
            if constexpr (R::JOIN) {
              if (r == 0 && x == 1) { W[j][0][1] = 0u; continue; }
            }
            if constexpr (R::JOIN3) {
              if (r == 0 && x == 2) { W[j][0][2] = 0u; continue; }
            }
            W[j][r][x] = __builtin_amdgcn_raw_buffer_load_b32(wrs, 4u * (unsigned)plan.woff[r][x] + j * jbytes, so, kAux);
          }
      }
    }
  };
  unsigned wb[PF][NPW][2][NW];
  if (kps > 0) {
#pragma unroll
    for (int u = 0; u < PF - 1; u++) loadw(u < kps ? u : kps - 1, wb[u]);
  }

  float accf[NPW][TT];
#pragma unroll
  for (int j = 0; j < NPW; j++)
#pragma unroll
    for (int t = 0; t < TT; t++) accf[j][t] = 0.f;

  [[maybe_unused]] const bool compact_h = (MATS == 1 && !RELU2) && h_a8;
  [[maybe_unused]] const size_t meta_off = compact_h ? (size_t)K : (size_t)4 * K;
  [[maybe_unused]] const gf32 sa0 = (gf32)ktqi_uniform_ptr(reg + meta_off);
  [[maybe_unused]] const gi32 bs0 = (gi32)ktqi_uniform_ptr(reg + meta_off + (size_t)4 * nkb);
  [[maybe_unused]] const size_t xsd4 = (size_t)xr_stride / 4;
  const int dst_col = (lane & ~3) | ((lane & 1) << 1) | ((lane >> 1) & 1);
  static_assert(!FUSE_ROT || MATS == 1, "the fused rotation is up's");

  // One staged 128-K block of the run's NR rows against this wave's tiles: `q` the rows' packed activations (`slot`
  // dwords apart), sums into ai. The weight words are PF - 1 k-steps ahead.
  auto dot_block = [&](auto nr, int g, const uint32_t* q, int slot, int (&ai)[NPW][decltype(nr)::value]) {
    constexpr int NR = decltype(nr)::value;
#pragma nounroll
    for (int u0 = 0; u0 < 8; u0 += PF) {
#pragma unroll
      for (int du = 0; du < PF; du++) {
        const int ks_loc = u0 + du, ks = g * 8 + ks_loc;
        loadw(ks + PF - 1 < kps ? ks + PF - 1 : kps - 1, wb[(du + PF - 1) % PF]);
        v4u qa[NR], qb[NR];
#pragma unroll
        for (int t = 0; t < NR; t++) {
          qa[t] = *(const v4u*)(q + t * slot + 16 * ks_loc + 8 * h);
          qb[t] = *(const v4u*)(q + t * slot + 16 * ks_loc + 8 * h + 4);
        }
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          unsigned hh[8];
          plan.madh(wb[du % PF][j], hh);
#pragma unroll
          for (int t = 0; t < NR; t++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
              ai[j][t] = __builtin_amdgcn_sudot4(false, (int)hh[e], true, (int)qa[t][e], ai[j][t], false);
              ai[j][t] = __builtin_amdgcn_sudot4(false, (int)hh[4 + e], true, (int)qb[t][e], ai[j][t], false);
            }
        }
      }
    }
  };

  if constexpr (MATS == 1) {
    // Every activation block of the run is staged before the K loop (16 blocks of 2 rows fit the 8 KiB; past 2048 K, in
    // chunks), so the loop has no barrier and its row count is a constant. A slot: 32 packed dwords, the scale, two sums.
    auto run = [&](auto nr) {
      constexpr int NR = decltype(nr)::value, kSlot = 132, kChunk = 16 / NR, kMine = NR * kChunk / 4;
      static_assert(NR * kChunk * kSlot * 4 <= KTQI_MOE_DOT_LDS, "the staged blocks fit the launch's LDS");
      typedef const __attribute__((address_space(1))) v2u* gv2;
      [[maybe_unused]] int bt[NR], xrow[NR];
      if constexpr (FUSE_ROT) {
        const gi32 sorted_r = (gi32)ktqi_uniform_ptr(p.sorted);
#pragma unroll
        for (int t = 0; t < NR; t++) {
          bt[t] = __builtin_amdgcn_readfirstlane(sorted_r[rc + t]);
          xrow[t] = bt[t] >= 0 ? (int)min(moe_slot_token((uint32_t)bt[t], inv_k), (uint32_t)(p.n_tok - 1)) : 0;
        }
      }
      for (int g_base = 0; g_base < nkb_s; g_base += kChunk) {
        const int g_end = min(g_base + kChunk, nkb_s);
        v4u xv[kMine];
        v2u sv[FUSE_ROT ? kChunk / 4 : 1];
        float xsa[kMine];
        int xbs[kMine];
        // this wave's blocks: every load first, one round trip
#pragma unroll
        for (int i = 0; i < kMine; i++) {
          const int t = i / (kChunk / 4), b = i % (kChunk / 4), g = g_base + b * 4 + w_mat, kg = kb0 + g;
          xv[i] = (v4u)(0u);
          if constexpr (FUSE_ROT) {
            if (t == 0) sv[b] = (v2u)(0u);
            if (g < g_end) {
              if (t == 0) sv[b] = *(gv2)((gu8)(const unsigned char*)ktqi_uniform_ptr(w.suh) + (size_t)(kg * 128 + 4 * lane) * 2);
              if (bt[t] >= 0)
                xv[i].xy = *(gv2)((gu8)ktqi_uniform_ptr(p.x) + ((size_t)xrow[t] * p.x_pitch + kg * 128 + 4 * lane) * 2);
            }
          } else {
            xsa[i] = 0.f;
            xbs[i] = 0;
            if (g < g_end) {
              const unsigned ro = (unsigned)((size_t)(rc + t) * xr_stride);
              if (compact_h) xv[i][0] = __builtin_amdgcn_raw_buffer_load_b32(xrs, ro + (unsigned)(kg * 128 + lane * 4), 0u, 0);
              else xv[i] = __builtin_bit_cast(v4u, __builtin_amdgcn_raw_buffer_load_b128(xrs, ro + (unsigned)(kg * 512 + lane * 16), 0u, 0));
              if (lane == 0) xsa[i] = sa0[(size_t)(rc + t) * xsd4 + kg];
              if (lane < 2) xbs[i] = bs0[(size_t)(rc + t) * xsd4 + 2 * kg + lane];
            }
          }
        }
#pragma unroll
        for (int i = 0; i < kMine; i++) {
          const int t = i / (kChunk / 4), b = i % (kChunk / 4), g = g_base + b * 4 + w_mat;
          if (g >= g_end) continue;
          unsigned q4;
          if constexpr (FUSE_ROT) {
            q4 = 0u;
            xsa[i] = 0.f;
            xbs[i] = 0;
            if (bt[t] >= 0) {
              const v2u v = rotate128_math(xv[i].xy, sv[b], p.x_bf16 == 0, lane);
              const float mx = wave_max(amax4(v));
              q4 = quant4(v, ktqi_a8_inv(mx));
              xsa[i] = ktqi_a8_scale(mx);
              xbs[i] = 126 * ktqi_mad_half_sum_i32(__builtin_amdgcn_sudot4(true, (int)q4, true, 0x01010101, 0, false));
            }
          } else if (compact_h) {
            q4 = xv[i][0];
          } else {   // four replicated bytes a value
            q4 = __builtin_amdgcn_perm(__builtin_amdgcn_perm(xv[i][3], xv[i][2], 0x04040400u),
                                       __builtin_amdgcn_perm(xv[i][1], xv[i][0], 0x04040400u), 0x05040100u);
          }
          uint32_t* const st = (uint32_t*)lds + (size_t)((g - g_base) * NR + t) * kSlot;
          *(v4u*)(st + 4 * dst_col) = (v4u){__builtin_amdgcn_perm(0u, q4, 0u), __builtin_amdgcn_perm(0u, q4, 0x01010101u),
                                           __builtin_amdgcn_perm(0u, q4, 0x02020202u), __builtin_amdgcn_perm(0u, q4, 0x03030303u)};
          if (lane == 0) ((float*)st)[128] = xsa[i];
          if (lane < 2) ((int*)st)[129 + lane] = xbs[i];
        }
        lds_barrier();
        for (int g = g_base; g < g_end; g++) {
          const uint32_t* const q = (const uint32_t*)lds + (size_t)(g - g_base) * NR * kSlot;
          float sa[NR];
          int bs[NR], ai[NPW][NR];
#pragma unroll
          for (int t = 0; t < NR; t++) {
            sa[t] = ((const float*)q)[t * kSlot + 128];
            bs[t] = ((const int*)q)[t * kSlot + 129 + h];
#pragma unroll
            for (int j = 0; j < NPW; j++) ai[j][t] = 0;
          }
          dot_block(nr, g, q, kSlot, ai);
#pragma unroll
          for (int j = 0; j < NPW; j++)
#pragma unroll
            for (int t = 0; t < NR; t++) accf[j][t] = fmaf((float)(ai[j][t] - bs[t]), sa[t], accf[j][t]);
        }
        lds_barrier();
      }
    };
    static_assert(TT == 2, "runs of one or two rows");
    if (__builtin_amdgcn_readfirstlane(nrows) == 1) run(DotRows<1>{});
    else run(DotRows<2>{});
  } else {
    // gate_up: packed 32-dword activation rows + (sa, bs) double-buffered in LDS across 128-K blocks, so block g + 1's
    // global loads hide behind block g's sudot4 steps and each step reads one conflict-free ds_load_b64.
    static_assert(TT <= 4, "the staging assumes <= 1 row per matrix wave");
    constexpr int kDotSlotU32 = 80;
    static_assert(TT * 32 + 3 * TT <= kDotSlotU32, "kDotSlotU32 must fit q_lds + sa_lds + bs_lds");
    const bool active_w = w_mat < nrows;
    const size_t ro_w = active_w ? (size_t)(rc + w_mat) * xsd4 : 0u;
    auto prefetch_act = [&](int kg, v4u& nxv4, float& nsa, int& nbs) {
      if (!active_w) return;
      const unsigned xoff = (unsigned)((size_t)(rc + w_mat) * xr_stride + (size_t)kg * 512u + (size_t)lane * 16u);
      nxv4 = __builtin_bit_cast(v4u, __builtin_amdgcn_raw_buffer_load_b128(xrs, xoff, 0u, 0));
      if (lane == 0) nsa = sa0[ro_w + kg];
      if (lane < 2) nbs = bs0[ro_w + 2 * kg + lane];
    };
    auto commit_act = [&](int st, v4u nxv4, float nsa, int nbs) {
      if (!active_w) return;
      uint32_t* const q_st = (uint32_t*)lds + (size_t)(st * MATS + mat) * kDotSlotU32;
      float* const sa_st = (float*)(q_st + TT * 32);
      int* const bs_st = (int*)(sa_st + TT);
      const unsigned q01 = __builtin_amdgcn_perm(nxv4[1], nxv4[0], 0x04040400u);
      const unsigned q23 = __builtin_amdgcn_perm(nxv4[3], nxv4[2], 0x04040400u);
      q_st[w_mat * 32 + dst_col] = __builtin_amdgcn_perm(q23, q01, 0x05040100u);
      if (lane == 0) sa_st[w_mat] = nsa;
      if (lane < 2) bs_st[2 * w_mat + lane] = nbs;
    };
    if (nkb_s > 0) {
      v4u ixv4 = (v4u)(0u);
      float isa = 0.0f;
      int ibs = 0;
      prefetch_act(kb0, ixv4, isa, ibs);
      commit_act(0, ixv4, isa, ibs);
    }
    lds_barrier();
    for (int g = 0; g < nkb_s; g++) {
      const int cur = g & 1;
      const uint32_t* const q_cur = (const uint32_t*)lds + (size_t)(cur * MATS + mat) * kDotSlotU32;
      const float* const sa_cur = (const float*)(q_cur + TT * 32);
      const int* const bs_cur = (const int*)(sa_cur + TT);
      float sa[TT];
      int bs[TT];
#pragma unroll
      for (int t = 0; t < TT; t++) {
        if (t < nrows) {
          sa[t] = sa_cur[t];
          bs[t] = bs_cur[2 * t + h];
        }
      }
      v4u nxv4 = (v4u)(0u);
      float nsa = 0.0f;
      int nbs = 0;
      if (g + 1 < nkb_s) prefetch_act(kb0 + g + 1, nxv4, nsa, nbs);
      int ai[NPW][TT];
#pragma unroll
      for (int j = 0; j < NPW; j++)
#pragma unroll
        for (int t = 0; t < TT; t++) ai[j][t] = 0;
#pragma nounroll
      for (int u0 = 0; u0 < 8; u0 += PF) {
#pragma unroll
        for (int du = 0; du < PF; du++) {
          const int ks_loc = u0 + du;
          const int ks = g * 8 + ks_loc;
          const int ls = ks + PF - 1 < kps ? ks + PF - 1 : kps - 1;
          loadw(ls, wb[(du + PF - 1) % PF]);
          v2u qp[TT];
#pragma unroll
          for (int t = 0; t < TT; t++) {
            if (t < nrows) qp[t] = *(const v2u*)(q_cur + t * 32 + 4 * ks_loc + 2 * h);
          }
#pragma unroll
          for (int j = 0; j < NPW; j++) {
            unsigned hh[8];
            plan.madh(wb[du % PF][j], hh);
#pragma unroll
            for (int t = 0; t < TT; t++) {
              if (t < nrows) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                  const unsigned sel = (unsigned)e * 0x01010101u;
                  const unsigned xa_e = __builtin_amdgcn_perm(0u, qp[t][0], sel);
                  const unsigned xb_e = __builtin_amdgcn_perm(0u, qp[t][1], sel);
                  ai[j][t] = __builtin_amdgcn_sudot4(false, (int)hh[e], true, (int)xa_e, ai[j][t], false);
                  ai[j][t] = __builtin_amdgcn_sudot4(false, (int)hh[4 + e], true, (int)xb_e, ai[j][t], false);
                }
              }
            }
          }
        }
      }
#pragma unroll
      for (int j = 0; j < NPW; j++)
#pragma unroll
        for (int t = 0; t < TT; t++)
          if (t < nrows) accf[j][t] = fmaf((float)(ai[j][t] - bs[t]), sa[t], accf[j][t]);
      if (g + 1 < nkb_s) {
        commit_act(cur ^ 1, nxv4, nsa, nbs);
        lds_barrier();
      }
    }
    lds_barrier();
  }

  const float step = (float)__builtin_bit_cast(_Float16, (unsigned short)KTQI_I8_STEP);
  float* const tr = lds + wave * (NPW * TT * 16);
  if constexpr (KS) {
    if (do_ks) {
      // Deterministic K-split reduction: each slice writes MATS * TT * 128 floats to kpart; the last
      // arriving workgroup resets kctr[slot], invalidates L0, sums slices 0..ksn-1 in order, and runs epilogue.
      const int ncb = p.y_cols / 128;
      const int slot = unit_id * ncb + cb;
      constexpr size_t kSliceElems = (size_t)MATS * TT * 128;
      float* const kp = (float*)ktqi_uniform_ptr(kpart);
      unsigned* const kc = (unsigned*)ktqi_uniform_ptr(kctr);
      float* const pz = kp + ((size_t)slot * ksn + (size_t)z) * kSliceElems;
#pragma unroll
      for (int j = 0; j < NPW; j++)
#pragma unroll
        for (int t = 0; t < TT; t++)
          if (t < nrows) {
            const float c = (accf[j][t] + x16_f(accf[j][t])) * step;
            if (h == 0) pz[((wave * NPW + j) * TT + t) * 16 + nl] = c;
          }
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
      __syncthreads();
      if (tid == 0)
        ((unsigned*)lds)[0] = __hip_atomic_fetch_add(&kc[slot], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
      __syncthreads();
      const unsigned arrived = (unsigned)__builtin_amdgcn_readfirstlane((int)((unsigned*)lds)[0]);
      __syncthreads();
      if (arrived != (unsigned)ksn - 1u) return;
      if (tid == 0) __hip_atomic_store(&kc[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#pragma unroll
      for (int j = 0; j < NPW; j++)
#pragma unroll
        for (int t = 0; t < TT; t++)
          if (t < nrows && h == 0) {
            float s = 0.0f;
            for (int z2 = 0; z2 < ksn; z2++) {
              const gf32 pzr = (gf32)(kp + ((size_t)slot * ksn + (size_t)z2) * kSliceElems);
              s += pzr[((wave * NPW + j) * TT + t) * 16 + nl];
            }
            tr[(j * TT + t) * 16 + nl] = s;
          }
    } else {
#pragma unroll
      for (int j = 0; j < NPW; j++)
#pragma unroll
        for (int t = 0; t < TT; t++)
          if (t < nrows) {
            const float c = (accf[j][t] + x16_f(accf[j][t])) * step;
            if (h == 0) tr[(j * TT + t) * 16 + nl] = c;
          }
    }
  } else {
#pragma unroll
    for (int j = 0; j < NPW; j++)
#pragma unroll
      for (int t = 0; t < TT; t++)
        if (t < nrows) {
          const float c = (accf[j][t] + x16_f(accf[j][t])) * step;
          if (h == 0) tr[(j * TT + t) * 16 + nl] = c;
        }
  }
  lds_barrier();
  if constexpr (MATS == 1) {
    moe_dot_epilogue<TT, RELU2>(p, w, cb, rc, nrows, wave, lane, lds);
    return;
  }
  v8f acc[NPW];
#pragma unroll
  for (int j = 0; j < NPW; j++)
#pragma unroll
    for (int e = 0; e < 8; e++)
      acc[j][e] = nl < nrows ? tr[(j * TT + (nl < nrows ? nl : 0)) * 16 + 8 * h + e] : 0.f;
  lds_barrier();

  const gi32 sorted = (gi32)ktqi_uniform_ptr(p.sorted);
  const int row = rc + nl;
  const bool in_run = nl < nrows;
  const bool live = in_run && sorted[in_run ? row : rc] >= 0;
  epilogue_block<NPW, MATS, false, false, true, RELU2, false>(p, w, acc, wave, 0, lane, cb, row, in_run, live, lds);
}

// ----------------------------------------------------------------------------- INT8 WMMA tile (moe_i8_pass)
// 128-K activation tile in LDS (s_a[MATS][16*MT][136], s_as[MATS][16*MT]),
// inline register weight decode (plan.decode8 in native k-order, ds_load_2addr_b32 activations), kRbBias / kRbFlush=8 fold,
// KTQI_A8_WS scaling, and shared epilogue_block.
// DBUF (the prefill forms, MT > 1): two such tiles (KTQI_MOE_I8_LDS). Block kb + 1's rows and scales are loaded into
// registers before block kb's decode and WMMAs (their latency runs under them), stored into the other tile after them,
// and one barrier a block separates the stores from the next block's reads: the tile block kb + 1 goes to was last
// read in block kb - 1, which every wave left through the barrier before. Without DBUF (the decode forms, one 16-row
// tile): load, store, barrier, compute, barrier a block. The same bytes reach the same WMMAs either way.
// DBUF also loads the weight's code words two k-steps ahead of their decode across column tiles and blocks (the decode
// forms within a column tile, as before), and both take the epilogue's svh once a unit, under the K loop.
// BUFS (derived from DBUF and MATS):
//   0 (decode, !DBUF): single tile, load-store-barrier-compute-barrier per block.
//   1 (gate_up prefill !SSUH, or MT >= 8 BM=128 down prefill): single-buffered 17.5 KiB LDS tile + VGPR prefetch
//     of block kb+1 across the WMMA loop.
//   2 (down / up prefill at MT <= 4, or gate_up SSUH at MT <= 4): double-buffered 17.5 KiB LDS tiles (fits 3 WGs/CU).
// CBG (1 or 2, down prefill only): when CBG == 2, 8 waves (256 threads) cooperatively load one shared activation
// tile into LDS and compute two consecutive 128-column blocks (cb and cb + 1) in parallel, doubling wave
// occupancy (24 waves/CU = 6 waves/SIMD) and halving activation HBM reads and workgroup dispatches.
// NPW == 1 (BM=128, MT=8): each wave computes one 16-column tile across 8 M-tiles (out[8][1] = 64 VGPRs);
// down/dng run 8 waves (256 threads).
template <class R, int NPW, int MATS, int MT, bool RELU2 = false, bool DBUF = true, bool ACC_OUT = false, int CBG = 1, bool SSUH = false, bool FUSE_ROT = false>
static __device__ __forceinline__ void moe_i8_pass(const Ktqr4dGemm& p, const Planes& w, int cb, int rc, int r1,
                                                   uint32_t xr_stride, float* lds, int m, int moe_mode,
                                                   uint32_t inv_k = 0u, const void* ew = nullptr, int64_t ew_pitch = 0,
                                                   int ew_f32 = 1, int32_t* acc_i32 = nullptr, void* ovf = nullptr,
                                                   int M_tok = 0) {
  static_assert(CBG == 1 || (CBG == 2 && MATS == 1 && MT > 1), "CBG=2 is single-matrix prefill only");
  static_assert(!SSUH || (DBUF && !ACC_OUT && (CBG == 1 || (CBG == 2 && RELU2))), "SSUH is prefill gate_up/up only");
  static_assert(NPW == 1 || NPW == 2, "NPW must be 1 or 2");
  static_assert(NPW == 2 || ((MT == 8 || (MT == 6 && RELU2)) && CBG == 1 && DBUF && MATS == 1 &&
                             ((!RELU2 && !SSUH) || RELU2)),
                "NPW=1 requires CBG=1, DBUF, MATS=1, and either down MT=8 (!RELU2, !SSUH) or up MT=6/8 (RELU2)");
  constexpr int BUFS = !DBUF ? 0 : (((MATS == 2 && !SSUH) || (MT >= 8) || (MT == 6 && CBG == 2)) ? 1 : 2);
  constexpr int NW = R::NW;
  constexpr int RBLK = 16 * MT;
  constexpr int P = 136;   // lds_pitch<128>() = 128 + 8 (bank-conflict-free)
  constexpr int kRbBias = 0x4B400000;
  constexpr float kRbBiasF = 12582912.0f;
  const int WORDS = R::words(m);
  const int tid = (int)threadIdx.x, lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  const int grp = (CBG == 2) ? (wave >> 2) : 0;
  const int w_loc = (CBG == 2) ? (wave & 3) : wave;
  const int cb_my = cb + grp;
  const int h = lane >> 4, nl = lane & 15;
  const int nrows = r1 - rc;
  const int width = MATS == 2 ? w.rows / 2 : w.rows;
  if (cb * 128 >= width) {
    if constexpr (CBG == 1) {
      if (cb * 128 < p.y_cols) {
        const gi32 sorted_d = (gi32)ktqi_uniform_ptr(p.sorted);
        uint16_t* const y16 = (uint16_t*)p.y;
        const int c0 = cb * 128, c1 = min(c0 + 128, p.y_cols);
        for (int r = rc; r < r1; ++r)
          if (sorted_d[r] < 0)
            for (int c = c0 + tid; c < c1; c += (int)blockDim.x) y16[(size_t)r * p.y_pitch + c] = 0;
      }
    }
    return;
  }
  const int ntiles = w.rows / 16, K = w.cols, nkb = K / 128;
  const bool cb_active = (CBG == 1) || (cb_my * 128 < width);
  const int cb_load = cb_active ? cb_my : cb;
  const int vl = w_loc * NPW, mat = vl / 8;
  const int w_mat = (NPW == 1 || CBG == 2 || (SSUH && MATS == 2)) ? wave : (wave & 3);
  const int tid_mat = w_mat * WAVE32 + lane;
  const int nt0 = mat * (width / 16) + cb_load * 8 + vl % 8;

  const size_t RB = (size_t)(moe_mode == KTQI_MOE_MODE_I8 ? KTQI_A8_ROW_BYTES(K) : KTQI_MAD_ROW_BYTES(K));
  const unsigned char* const reg = (const unsigned char*)ktqi_uniform_ptr(p.xr) + (SSUH ? (size_t)0 : (size_t)mat * RB);
  const gf32 sa0 = (gf32)ktqi_uniform_ptr(reg + (size_t)K);
  const size_t xsd4 = (size_t)(SSUH ? RB : (size_t)xr_stride) / 4;

  constexpr int ACT_MATS = SSUH ? 1 : MATS;
  constexpr int BUFB = ACT_MATS * RBLK * (P + 4);   // one tile: [ACT_MATS][RBLK][P] B, then [ACT_MATS][RBLK] f32
  uint8_t* const s_a = (uint8_t*)lds + (SSUH ? (size_t)0 : (size_t)mat * (RBLK * P));
  float* const s_as = (float*)((uint8_t*)lds + (size_t)ACT_MATS * (RBLK * P)) + (SSUH ? (size_t)0 : (size_t)mat * RBLK);

  const R plan(lane, m);
  const __amdgpu_buffer_rsrc_t wrs =
      __builtin_amdgcn_make_buffer_rsrc((void*)ktqi_uniform_ptr(w.codes), (short)0, 0x7fffffff, 0x31004000);
  const unsigned bso = (unsigned)((size_t)nt0 * WORDS * 4), kbytes = (unsigned)ntiles * WORDS * 4, jbytes = WORDS * 4;
  [[maybe_unused]] const unsigned bwm = 4u * (unsigned)plan.woff[0][0];
  [[maybe_unused]] const unsigned bw0 = 4u * (unsigned)plan.woff[0][1];
  [[maybe_unused]] const unsigned bwp = 4u * (unsigned)plan.woff[1][NW - 1];
  // Plain weight loads (no nontemporal hint): with cold weights the int8 tile ran x0.88-0.97 a pass at 64 and 2048 tokens
  // (gate_up + down, Gemma-4-26B-A4B / Qwen3.5 expert shapes, K2-K5) without it, ~1 % slower at 16 tokens of integer K.
  constexpr int kAux = 0;

  auto loadw = [&](int kstep, int j, unsigned (&W)[2][NW]) {
    const unsigned so = bso + (unsigned)kstep * kbytes;
    if constexpr (R::K4) {
      const unsigned m_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwm + j * jbytes, so, kAux);
      const unsigned z_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bw0 + j * jbytes, so, kAux);
      const unsigned q_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwp + j * jbytes, so, kAux);
      W[0][0] = m_; W[0][1] = z_; W[1][0] = z_; W[1][1] = q_;
    } else {
#pragma unroll
      for (int r = 0; r < 2; r++)
#pragma unroll
        for (int x = 0; x < NW; x++) {
          if constexpr (R::JOIN) {
            if (r == 0 && x == 1) { W[0][1] = 0u; continue; }
          }
          if constexpr (R::JOIN3) {
            if (r == 0 && x == 2) { W[0][2] = 0u; continue; }
          }
          W[r][x] = __builtin_amdgcn_raw_buffer_load_b32(wrs, 4u * (unsigned)plan.woff[r][x] + j * jbytes, so, kAux);
        }
    }
  };

  typedef int i2v __attribute__((ext_vector_type(2)));
  typedef int i8v __attribute__((ext_vector_type(8)));

  v8f out[MT][NPW];
  float corr[MT];
#pragma unroll
  for (int t = 0; t < MT; t++) {
    corr[t] = 0.0f;
#pragma unroll
    for (int j = 0; j < NPW; j++) out[t][j] = (v8f)(0.0f);
  }

  // A thread's share of a block's tile: NR rows of 16 bytes (8 threads a row -> 128 B = a 128-K block;
  // 4 waves -> 16 rows, 8 waves -> 32 rows an iteration; the first RBLK threads also take a row's scale).
  constexpr int LOAD_ROWS = (NPW == 1 || CBG == 2 || (SSUH && MATS == 2)) ? 32 : 16;
  constexpr int NR = RBLK / LOAD_ROWS;
  const int sr0 = tid_mat / 8, sc = (tid_mat % 8) * 16;
  const gi32 sorted_a = (gi32)ktqi_uniform_ptr(p.sorted);
  [[maybe_unused]] int sr_tok[NR];
  [[maybe_unused]] int sc_tok = -1;
  if constexpr (SSUH) {
#pragma unroll
    for (int i = 0; i < NR; i++) {
      const int sr = i * LOAD_ROWS + sr0;
      if (sr < nrows) {
        const int bt = sorted_a[rc + sr];
        sr_tok[i] = bt >= 0 ? (int)min(moe_slot_token((uint32_t)bt, inv_k), (uint32_t)(p.n_tok - 1)) : -1;
      } else {
        sr_tok[i] = -1;
      }
    }
    if (tid_mat < RBLK) {
      const int rr = min(tid_mat, nrows - 1);
      const int bt = sorted_a[rc + rr];
      sc_tok = bt >= 0 ? (int)min(moe_slot_token((uint32_t)bt, inv_k), (uint32_t)(p.n_tok - 1)) : -1;
    }
  }
  v4u nv[NR];
  float nas = 0.0f;
  auto a_load = [&](int kb) {
#pragma unroll
    for (int i = 0; i < NR; i++) {
      const int sr = i * LOAD_ROWS + sr0;
      if constexpr (SSUH) {
        if (sr < nrows) {
          const int tk = sr_tok[i];
          nv[i] = tk >= 0
              ? *(const __attribute__((address_space(1))) v4u*)(reg + (size_t)tk * RB + (size_t)kb * 128 + sc)
              : (v4u)(0u);
        }
      } else {
        if (sr < nrows)
          nv[i] = *(const __attribute__((address_space(1))) v4u*)(reg + (size_t)(rc + sr) * xr_stride + (size_t)kb * 128 + sc);
      }
    }
    if (tid_mat < RBLK) {
      if constexpr (SSUH) {
        nas = sc_tok >= 0 ? sa0[(size_t)sc_tok * xsd4 + kb] : 0.0f;
      } else {
        const int rr = min(tid_mat, nrows - 1);
        nas = sa0[(size_t)(rc + rr) * xsd4 + kb];
      }
    }
  };
  // Remap {d0, d1, d2, d3} -> {d0, d2, d1, d3} on store so each WMMA lane reads one conflict-free ds_load_b64.
  auto a_store = [&](int buf) {
#pragma unroll
    for (int i = 0; i < NR; i++) {
      const int sr = i * LOAD_ROWS + sr0;
      if (sr < nrows) {
        const v4u v = nv[i];
        uint8_t* const dst = s_a + (size_t)buf * BUFB + (size_t)sr * P + sc;
        *(v2u*)dst = (v2u){v[0], v[2]};
        *(v2u*)(dst + 8) = (v2u){v[1], v[3]};
      }
    }
    if (tid_mat < RBLK) *(float*)((uint8_t*)(s_as + tid_mat) + (size_t)buf * BUFB) = nas;
  };
  if constexpr (BUFS >= 1) {
    a_load(0);
    a_store(0);
    if (nkb > 1) a_load(1);
    lds_barrier();
  }
  unsigned wb[2][2][NW];   // the codes of the next two k-steps (BUFS >= 1: carried across column tiles and blocks)
  constexpr bool USE_SVH_EARLY = !(SSUH && ((MATS == 2 && MT >= 4) || MT >= 8) && R::NW > 2) &&
                                 !(MT == 6 && NPW == 2 && R::NW > 2);
  if constexpr (BUFS >= 1) {
    loadw(0, 0, wb[0]);
    loadw(1, 0, wb[1]);
  }
  // The epilogue's svh, once a unit and under the K loop (KTQR4D_SVH_EARLY's form) instead of a global round trip
  // behind the reduction barrier of every tile of the unit. Dropped on SSUH NW>2 (K5.375..K7.875) to free 8 VGPRs
  // and keep 6 waves/EU occupancy with 0 spills.
  v8h svp[USE_SVH_EARLY ? epi_opw<NPW, MATS>() : 1][MATS];
  if constexpr (USE_SVH_EARLY) svh_early<NPW, MATS>(w, w_loc, lane, cb_load, svp);
  for (int kb = 0; kb < nkb; kb++) {
    const int buf = (BUFS == 2) ? (kb & 1) : 0;
    if constexpr (BUFS == 0) {
      if constexpr (FUSE_ROT) {
        typedef const __attribute__((address_space(1))) v2u* gv2;
        const gu8 xb_raw = (gu8)ktqi_uniform_ptr(p.x);
        const v2u sv = *(gv2)((gu8)(const unsigned char*)ktqi_uniform_ptr(w.suh) + (size_t)(kb * 128 + 4 * lane) * 2);
        for (int sr = w_mat; sr < RBLK; sr += 4) {
          const int bt = (sr < nrows) ? __builtin_amdgcn_readfirstlane(sorted_a[rc + sr]) : -1;
          if (bt >= 0) {
            const int xrow = (int)min(moe_slot_token((uint32_t)bt, inv_k), (uint32_t)(p.n_tok - 1));
            const v2u xv = *(gv2)(xb_raw + ((size_t)xrow * p.x_pitch + kb * 128 + 4 * lane) * 2);
            const v2u v = rotate128_math(xv, sv, p.x_bf16 == 0, lane);
            const float mx = wave_max(amax4(v));
            const float inv = ktqi_a8_inv(mx), sc = ktqi_a8_scale(mx);
            // Match {d0, d2, d1, d3} layout expected by ds_load_b64 in the WMMA loop.
            const int dst_col = (lane & ~3) | ((lane & 1) << 1) | ((lane >> 1) & 1);
            *(unsigned*)(s_a + (size_t)sr * P + 4 * dst_col) = quant4(v, inv);
            if (lane == 0) s_as[sr] = sc;
          } else {
            const int dst_col = (lane & ~3) | ((lane & 1) << 1) | ((lane >> 1) & 1);
            *(unsigned*)(s_a + (size_t)sr * P + 4 * dst_col) = 0u;
            if (lane == 0) s_as[sr] = 0.0f;
          }
        }
        lds_barrier();
      } else {
        a_load(kb);
        a_store(0);
        lds_barrier();
      }
    }
    const uint8_t* const c_a = s_a + (size_t)buf * BUFB;
    const float* const c_as = (const float*)((const uint8_t*)s_as + (size_t)buf * BUFB);

    constexpr bool T_OUTER = (NPW == 2) && (R::NW <= 2) && (MT <= 4) &&
                             !(MATS == 2 && !SSUH && MT >= 4 && R::FRAC);
    if constexpr (T_OUTER) {
      i2v wf[2][8];
#pragma unroll
      for (int j = 0; j < 2; j++) {
        if constexpr (BUFS == 0) {
          loadw(kb * 8 + 0, j, wb[0]);
          loadw(kb * 8 + 1, j, wb[1]);
        }
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
          unsigned d[2];
          plan.decode8(wb[ks & 1], d);
          if (ks + 2 < 8) {
            loadw(kb * 8 + ks + 2, j, wb[ks & 1]);
          } else if constexpr (BUFS >= 1) {
            const int j2 = (j + 1) % 2, kb2 = kb + (j + 1) / 2;
            if (kb2 < nkb) loadw(kb2 * 8 + ks - 6, j2, wb[ks & 1]);
          }
          wf[j][ks][0] = (int)d[0];
          wf[j][ks][1] = (int)d[1];
        }
      }
#pragma unroll
      for (int t = 0; t < MT; t++) {
        if (t * KTQ_BLOCK < nrows) {
          v8f raw0 = __builtin_bit_cast(v8f, (i8v)(kRbBias));
          v8f raw1 = __builtin_bit_cast(v8f, (i8v)(kRbBias));
#pragma unroll
          for (int ks = 0; ks < 8; ks++) {
            const uint8_t* const ap = c_a + (size_t)(t * 16 + nl) * P + ks * 16 + h * 8;
            const i2v bf = __builtin_bit_cast(i2v, *(const v2u*)ap);
            raw0 = __builtin_bit_cast(v8f, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                                              true, wf[0][ks], true, bf, __builtin_bit_cast(i8v, raw0), false));
            raw1 = __builtin_bit_cast(v8f, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                                              true, wf[1][ks], true, bf, __builtin_bit_cast(i8v, raw1), false));
          }
          const float as = c_as[t * 16 + nl];
          corr[t] += as;
#pragma unroll
          for (int e = 0; e < 8; e++) {
            out[t][0][e] = fmaf(raw0[e], as, out[t][0][e]);
            out[t][1][e] = fmaf(raw1[e], as, out[t][1][e]);
          }
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < NPW; j++) {
        i2v wf[8];
        if constexpr (BUFS == 0) {
          loadw(kb * 8 + 0, j, wb[0]);
          loadw(kb * 8 + 1, j, wb[1]);
        }
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
          unsigned d[2];
          plan.decode8(wb[ks & 1], d);
          if (ks + 2 < 8) {
            loadw(kb * 8 + ks + 2, j, wb[ks & 1]);
          } else if constexpr (BUFS >= 1) {
            const int j2 = (j + 1) % NPW, kb2 = kb + (j + 1) / NPW;
            if (kb2 < nkb) loadw(kb2 * 8 + ks - 6, j2, wb[ks & 1]);
          }
          wf[ks][0] = (int)d[0];
          wf[ks][1] = (int)d[1];
        }
#pragma unroll
        for (int t = 0; t < MT; t++) {
          if (t * KTQ_BLOCK < nrows) {
            v8f raw = __builtin_bit_cast(v8f, (i8v)(kRbBias));
#pragma unroll
            for (int ks = 0; ks < 8; ks++) {
              const uint8_t* const ap = c_a + (size_t)(t * 16 + nl) * P + ks * 16 + h * 8;
              const i2v bf = __builtin_bit_cast(i2v, *(const v2u*)ap);
              raw = __builtin_bit_cast(v8f, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                                                true, wf[ks], true, bf, __builtin_bit_cast(i8v, raw), false));
            }
            const float as = c_as[t * 16 + nl];
            if (j == 0) corr[t] += as;
#pragma unroll
            for (int e = 0; e < 8; e++) out[t][j][e] = fmaf(raw[e], as, out[t][j][e]);
          }
        }
      }
    }
    if ((kb & 7) == 7) {
#pragma unroll
      for (int t = 0; t < MT; t++) {
        if (t * KTQ_BLOCK < nrows) {
#pragma unroll
          for (int j = 0; j < NPW; j++)
#pragma unroll
            for (int e = 0; e < 8; e++) out[t][j][e] = fmaf(-kRbBiasF, corr[t], out[t][j][e]);
          corr[t] = 0.0f;
        }
      }
    }
    if constexpr (BUFS == 2) {
      if (kb + 1 < nkb) {
        a_store(buf ^ 1);
        if (kb + 2 < nkb) a_load(kb + 2);
      }
      lds_barrier();
    } else if constexpr (BUFS == 1) {
      if (kb + 1 < nkb) {
        lds_barrier();
        a_store(0);
        if (kb + 2 < nkb) a_load(kb + 2);
      }
      lds_barrier();
    } else {
      lds_barrier();
    }
  }

  if ((nkb & 7) != 0) {
#pragma unroll
    for (int t = 0; t < MT; t++)
      if (t * KTQ_BLOCK < nrows)
#pragma unroll
        for (int j = 0; j < NPW; j++)
#pragma unroll
          for (int e = 0; e < 8; e++) out[t][j][e] = fmaf(-kRbBiasF, corr[t], out[t][j][e]);
  }

  const float ws = (R::CBV == KTQI_DEV_CB_CUB) ? KTQI_CUB_A8_WS : KTQI_A8_WS;
#pragma unroll
  for (int t = 0; t < MT; t++)
    if (t * KTQ_BLOCK < nrows)
#pragma unroll
      for (int j = 0; j < NPW; j++)
#pragma unroll
        for (int e = 0; e < 8; e++) out[t][j][e] *= ws;

  // Anchor epilogue lane derivations below the K loop so LLVM does not hoist RELU2/h_rot address
  // registers across the K loop and exceed the 240-VGPR budget at 6 waves/EU on fractional T_OUTER.
  int e_lane = lane;
#ifdef __HIP_DEVICE_COMPILE__
  asm("" : "+v"(e_lane));
#endif
  const int e_nl = e_lane & 15;
  const gi32 sorted = (gi32)ktqi_uniform_ptr(p.sorted);
  float* const epi_lds = (CBG == 2) ? (lds + (size_t)grp * 2048) : lds;
  [[maybe_unused]] v2u dn_sr = (v2u)(0u);
  [[maybe_unused]] bool has_dn_sr = false;
  if constexpr (MATS == 2 || RELU2) {
    if (p.h_rot && cb_active) {
      typedef const __attribute__((address_space(1))) v2u* gv2;
      dn_sr = *(gv2)((const unsigned char*)ktqi_uniform_ptr(w.dn_suh) + (size_t)(cb_load * 128 + 4 * e_lane) * 2);
      has_dn_sr = true;
    }
  }
#pragma unroll
  for (int t = 0; t < MT; t++) {
    if (t * KTQ_BLOCK < nrows) {
      const int row = rc + KTQ_BLOCK * t + e_nl;
      const bool in_run = (row < r1) && cb_active;
      const int slot = (row < r1) ? sorted[row] : -1;
      const bool live = in_run && slot >= 0;
      if (t + 1 < MT) {
        epilogue_block<NPW, MATS, USE_SVH_EARLY, false, true, RELU2, true, ACC_OUT>(
            p, w, out[t], w_loc, 0, e_lane, cb_load, row, in_run, live, epi_lds,
            USE_SVH_EARLY ? svp : nullptr, 0,
            ew, ew_pitch, ew_f32, acc_i32, ovf, inv_k, M_tok, slot, has_dn_sr, dn_sr);
      } else {
        epilogue_block<NPW, MATS, USE_SVH_EARLY, false, true, RELU2, false, ACC_OUT>(
            p, w, out[t], w_loc, 0, e_lane, cb_load, row, in_run, live, epi_lds,
            USE_SVH_EARLY ? svp : nullptr, 0,
            ew, ew_pitch, ew_f32, acc_i32, ovf, inv_k, M_tok, slot, has_dn_sr, dn_sr);
      }
    }
  }
}

template <class R, int NPW, int MATS, int TT, bool DIRECT, bool RELU2 = false, bool KS = false>
static __device__ __forceinline__ void ktqi_moe_dot_body(const KtqiMoe& q, float* lds, int bx, int by, int bz) {
  const Ktqr4dGemm& p = q.q.g;
  int u = by;
  int cb0 = bx;
  int z_cur = bz;
  int e = 0, rc = 0, r1 = 0;
  if constexpr (DIRECT) {
    constexpr int NTH = 8 * MATS / NPW * WAVE32;
    bool rk_done = false;
    if constexpr (MATS == 1) {
      if (p.n_class < 0 && p.rk.cb_step > 0) {
        const gi32 u_ptr = (gi32)ktqi_uniform_ptr(q.units);
        const uint32_t n_tiles = (uint32_t)__builtin_amdgcn_readfirstlane(u_ptr[1]);
        const uint32_t ksn_u = KS ? (uint32_t)q.q.ksn : 1u;
        const uint32_t n_total = n_tiles * ksn_u;
        const uint32_t t_raw = (uint32_t)bx;
        if (t_raw >= n_total) return;
        const uint32_t t = KS ? (t_raw / ksn_u) : t_raw;
        z_cur = KS ? (int)(t_raw - t * ksn_u) : 0;
        uint32_t u_cur = 0u;
        if (!ktqi_moe_rk_tile_unpack(q, t, 1u, u_cur, cb0, e, rc, r1)) return;
        u = (int)u_cur;
        rk_done = true;
      }
    }
    if (!rk_done) {
      if (by == 0 && (!KS || bz == 0)) ktqi_moe_zero_unowned<NTH>(p, bx);
      if (ktqi_moe_use_dec_utable(q)) {
        if (!ktqi_moe_read_dec_unit(q.units, (uint32_t)u, e, rc, r1)) return;
      } else {
        if (!ktqi_moe_find_unit<NTH>(p, q.rw, q.max_units, u, lds, e, rc, r1)) return;
      }
    }
  } else {
    const gi32 u_ptr = (gi32)ktqi_uniform_ptr(q.units);
    if (u >= __builtin_amdgcn_readfirstlane(u_ptr[0])) return;
    const gi32 un = u_ptr + KTQI_MOE_UNIT_HEAD + 4 * u;
    e = __builtin_amdgcn_readfirstlane(un[0]);
    rc = __builtin_amdgcn_readfirstlane(un[1]);
    r1 = __builtin_amdgcn_readfirstlane(un[2]);
  }
  const int nrows = r1 - rc;
  if (nrows <= 0 || nrows > TT) return;
  const Planes w = planes_of(p, e);
  moe_dot_pass<R, NPW, MATS, TT, RELU2, KS>(p, w, cb0, rc, r1, q.xr_stride, lds, q.q.m, u, q.q.ksn,
                                            q.q.part, q.q.kctr, q.h_a8 != 0, z_cur);
}

template <class R, int NPW, int MATS, int TT, bool DIRECT, bool RELU2 = false, bool KS = false, class CH = R4dUnchained>
__global__ void __launch_bounds__(8 * MATS / NPW * WAVE32)
__attribute__((amdgpu_waves_per_eu(6, 6)))
ktqi_moe_dot_kernel(KtqiMoe q) {
  if constexpr (CH::on) r4d_chain_wait();
  int bx = (int)blockIdx.x;
  int by = (int)blockIdx.y;
  int bz = KS ? (int)blockIdx.z : 0;
#ifdef __HIP_DEVICE_COMPILE__
  if constexpr (KS) {
    asm volatile("" : "+s"(bx), "+s"(by), "+s"(bz));
  } else {
    asm volatile("" : "+s"(bx), "+s"(by));
  }
#endif
  extern __shared__ float lds[];
  ktqi_moe_dot_body<R, NPW, MATS, TT, DIRECT, RELU2, KS>(q, lds, bx, by, bz);
  if constexpr (CH::on) r4d_chain_done();
}

template <class R, int NPW, int MATS, int MT, bool DIRECT, bool RELU2 = false, int DNG = 1, bool ACC_OUT = false, int CBG = 1, bool SSUH = false>
static __device__ __forceinline__ void ktqi_moe_i8_body(const KtqiMoe& q, float* lds, int bx, int by) {
  if constexpr (!DIRECT && !ACC_OUT && (CBG == 1 || (CBG == 2 && RELU2)) && (MATS == 2 || RELU2)) {
    const bool is_ssuh = ktqi_moe_ssuh_is_shared(q);
    if constexpr (SSUH) {
      if (!is_ssuh) return;
    } else {
      if (is_ssuh) return;
    }
  }
  const Ktqr4dGemm& p = q.q.g;
  const bool can_dot = q.moe_mode == KTQI_MOE_MODE_AUTO || q.moe_mode == KTQI_MOE_MODE_DOT;
  const int ncb = p.y_cols / 128;
  uint32_t u = (uint32_t)by;
  int cb0 = bx * (DNG * CBG);
  int e = 0, rc = 0, r1 = 0;
  bool rk_done = false;
  if constexpr (MATS == 1 && DNG == 1) {
    if (p.n_class < 0 && p.rk.cb_step > 0) {
      const gi32 u_ptr = (gi32)ktqi_uniform_ptr(q.units);
      const uint32_t n_tiles = (uint32_t)__builtin_amdgcn_readfirstlane(u_ptr[1]);
      const uint32_t t = (uint32_t)bx;
      if (t >= n_tiles) return;
      if (!ktqi_moe_rk_tile_unpack(q, t, (uint32_t)CBG, u, cb0, e, rc, r1)) return;
      rk_done = true;
    }
  }
  if (!rk_done) {
    if constexpr (DIRECT) {
      constexpr int NTH = 8 * MATS * CBG / NPW * WAVE32;
      if constexpr (!ACC_OUT) {
        if (!can_dot && by == 0) {
          if constexpr (DNG == 1) {
            ktqi_moe_zero_unowned<NTH>(p, cb0);
          } else {
#pragma unroll
            for (int g = 0; g < DNG; ++g)
              if (cb0 + g < ncb) ktqi_moe_zero_unowned<NTH>(p, cb0 + g);
          }
        }
      }
      if (ktqi_moe_use_dec_utable(q)) {
        if (!ktqi_moe_read_dec_unit(q.units, u, e, rc, r1)) return;
      } else {
        if (!ktqi_moe_find_unit<NTH>(p, q.rw, q.max_units, (int)u, lds, e, rc, r1)) return;
      }
    } else {
      const gi32 u_ptr = (gi32)ktqi_uniform_ptr(q.units);
      if (u >= (uint32_t)__builtin_amdgcn_readfirstlane(u_ptr[0])) return;
      const gi32 un = u_ptr + KTQI_MOE_UNIT_HEAD + 4u * u;
      e = __builtin_amdgcn_readfirstlane(un[0]);
      rc = __builtin_amdgcn_readfirstlane(un[1]);
      r1 = __builtin_amdgcn_readfirstlane(un[2]);
    }
  }
  const int nrows = r1 - rc;
  if (nrows <= 0 || (can_dot && nrows <= KTQI_MOE_DOT_ROWS)) return;
  const Planes w = planes_of(p, e);
  if constexpr (DNG == 1) {
    moe_i8_pass<R, NPW, MATS, MT, RELU2, (MT > 1), ACC_OUT, CBG, SSUH>(
        p, w, cb0, rc, r1, q.xr_stride, lds, q.q.m, q.moe_mode, q.inv_k,
        ktqi_moe_ew(&q), ktqi_moe_ew_pitch(&q), ktqi_moe_ew_f32(&q), ktqi_moe_acc_i32(&q),
        ktqi_moe_ovf(&q), ktqi_moe_M_tok(&q));
  } else {
    for (int g = 0; g < DNG; ++g) {
      if (cb0 + g >= ncb) break;
      moe_i8_pass<R, NPW, MATS, MT, RELU2, (MT > 1), false, 1, false>(
          p, w, cb0 + g, rc, r1, q.xr_stride, lds, q.q.m, q.moe_mode);
      if (g + 1 < DNG && cb0 + g + 1 < ncb) lds_barrier();
    }
  }
}

template <class R, int NPW, int MATS, int MT, bool DIRECT, bool RELU2 = false, class CH = R4dUnchained, int DNG = 1,
          bool ACC_OUT = false, int CBG = 1, bool SSUH = false>
__global__ void __launch_bounds__(8 * MATS * CBG / NPW * WAVE32)
__attribute__((amdgpu_waves_per_eu((MATS == 2 && MT > 1 && !SSUH) ? 4 : 6,
                                   (MATS == 2 && MT > 1 && !SSUH) ? 4 : 6)))
ktqi_moe_i8_kernel(KtqiMoe q) {
  if constexpr (CH::on) r4d_chain_wait();
  int bx = (int)blockIdx.x;
  int by = (int)blockIdx.y;
#ifdef __HIP_DEVICE_COMPILE__
  asm volatile("" : "+s"(bx), "+s"(by));
#endif
  extern __shared__ v4u lds_raw[];
  ktqi_moe_i8_body<R, NPW, MATS, MT, DIRECT, RELU2, DNG, ACC_OUT, CBG, SSUH>(q, (float*)lds_raw, bx, by);
  if constexpr (CH::on) r4d_chain_done();
}

template <class R, int NPW, int MATS, bool RELU2 = false, bool KS = false>
static __device__ __forceinline__ void ktqi_moe_auto_body(const KtqiMoe& q, float* lds, int bx, int by, int bz) {
  const Ktqr4dGemm& p = q.q.g;
  constexpr bool FUSE_UP_ROT = (MATS == 1 && RELU2);
  int u = by;
  int cb0 = bx;
  int z_cur = bz;
  int e = 0, rc = 0, r1 = 0;
  bool rk_done = false;
  if constexpr (MATS == 1) {
    if (p.n_class < 0 && p.rk.cb_step > 0) {
      const gi32 u_ptr = (gi32)ktqi_uniform_ptr(q.units);
      const uint32_t n_tiles = (uint32_t)__builtin_amdgcn_readfirstlane(u_ptr[1]);
      const uint32_t ksn_u = KS ? (uint32_t)q.q.ksn : 1u;
      const uint32_t n_total = n_tiles * ksn_u;
      const uint32_t t_raw = (uint32_t)bx;
      if (t_raw >= n_total) return;
      const uint32_t t = KS ? (t_raw / ksn_u) : t_raw;
      z_cur = KS ? (int)(t_raw - t * ksn_u) : 0;
      uint32_t u_cur = 0u;
      if (!ktqi_moe_rk_tile_unpack(q, t, 1u, u_cur, cb0, e, rc, r1)) return;
      u = (int)u_cur;
      rk_done = true;
    }
  }
  if (!rk_done) {
    constexpr int NTH = 8 * MATS / NPW * WAVE32;
    if (by == 0 && (!KS || bz == 0)) ktqi_moe_zero_unowned<NTH>(p, bx);
    if (ktqi_moe_use_dec_utable(q)) {
      if (!ktqi_moe_read_dec_unit(q.units, (uint32_t)u, e, rc, r1)) return;
    } else {
      if (!ktqi_moe_find_unit<NTH>(p, q.rw, q.max_units, u, lds, e, rc, r1)) return;
    }
  }
  const int nrows = r1 - rc;
  if (nrows <= 0) return;
  const Planes w = planes_of(p, e);
  if (nrows <= KTQI_MOE_DOT_ROWS) {
    moe_dot_pass<R, NPW, MATS, KTQI_MOE_DOT_ROWS, RELU2, KS, FUSE_UP_ROT>(
        p, w, cb0, rc, r1, q.xr_stride, lds, q.q.m, u, q.q.ksn, q.q.part, q.q.kctr, q.h_a8 != 0, z_cur, q.inv_k);
  } else {
    if constexpr (KS) {
      if (z_cur != 0) return;
    }
    moe_i8_pass<R, NPW, MATS, 1, RELU2, false, false, 1, false, FUSE_UP_ROT>(
        p, w, cb0, rc, r1, q.xr_stride, lds, q.q.m, q.moe_mode, q.inv_k);
  }
}

template <class R, int NPW, int MATS, bool RELU2 = false, bool KS = false, class CH = R4dUnchained>
__global__ void __launch_bounds__(8 * MATS / NPW * WAVE32)
__attribute__((amdgpu_waves_per_eu(6, 6)))
ktqi_moe_auto_kernel(KtqiMoe q) {
  if constexpr (CH::on) r4d_chain_wait();
  int bx = (int)blockIdx.x;
  int by = (int)blockIdx.y;
  int bz = (int)blockIdx.z;
#ifdef __HIP_DEVICE_COMPILE__
  asm volatile("" : "+s"(bx), "+s"(by), "+s"(bz));
#endif
  extern __shared__ float lds[];
  ktqi_moe_auto_body<R, NPW, MATS, RELU2, KS>(q, lds, bx, by, bz);
  if constexpr (CH::on) r4d_chain_done();
}

template <class R, class CH>
static const void* moe_dot_fn_ch(bool gate_up, bool up, bool decode, bool ks) {
  constexpr int NPW = KTQI_MOE_NPW, TT = KTQI_MOE_DOT_ROWS;
  if (gate_up) {
    if (!decode) return (const void*)ktqi_moe_dot_kernel<R, NPW, 2, TT, false, false, false, CH>;
    return ks ? (const void*)ktqi_moe_dot_kernel<R, NPW, 2, TT, true, false, true, CH>
              : (const void*)ktqi_moe_dot_kernel<R, NPW, 2, TT, true, false, false, CH>;
  }
  if (up) {
    if (!decode) return (const void*)ktqi_moe_dot_kernel<R, NPW, 1, TT, false, true, false, CH>;
    return ks ? (const void*)ktqi_moe_dot_kernel<R, NPW, 1, TT, true, true, true, CH>
              : (const void*)ktqi_moe_dot_kernel<R, NPW, 1, TT, true, true, false, CH>;
  }
  if (!decode) return (const void*)ktqi_moe_dot_kernel<R, NPW, 1, TT, false, false, false, CH>;
  return ks ? (const void*)ktqi_moe_dot_kernel<R, NPW, 1, TT, true, false, true, CH>
            : (const void*)ktqi_moe_dot_kernel<R, NPW, 1, TT, true, false, false, CH>;
}

template <class R>
static const void* moe_dot_fn(bool gate_up, bool up, bool decode, bool chain, bool ks = false) {
  return chain ? moe_dot_fn_ch<R, r4dchain>(gate_up, up, decode, ks)
               : moe_dot_fn_ch<R, R4dUnchained>(gate_up, up, decode, ks);
}

// wide: the int8 tile alone (KTQI_MOE_MODE_I8, prefill form): ktqi_moe_rw_i8's tiles a unit (ktqi_moe_dev.h)
template <class R, class CH>
static const void* moe_i8_fn_ch(bool gate_up, bool up, bool decode, bool wide = false, int dng = 1) {
  constexpr int NPW = KTQI_MOE_NPW, MT = KTQI_MOE_MT, GU_MT = KTQI_MOE_GU_MT;
  constexpr int WMT = KTQI_MOE_I8_MT, WGU_MT = KTQI_MOE_I8_GU_MT;
  if (wide && !decode) {
    if (gate_up) return (const void*)ktqi_moe_i8_kernel<R, NPW, 2, WGU_MT, false, false, CH>;
    if (up) return (const void*)ktqi_moe_i8_kernel<R, NPW, 1, WMT, false, true, CH>;
    return (const void*)ktqi_moe_i8_kernel<R, NPW, 1, WMT, false, false, CH>;
  }
  if (gate_up) return decode ? (const void*)ktqi_moe_i8_kernel<R, NPW, 2, 1, true, false, CH>
                             : (const void*)ktqi_moe_i8_kernel<R, NPW, 2, GU_MT, false, false, CH>;
  if (up) return decode ? (const void*)ktqi_moe_i8_kernel<R, NPW, 1, 1, true, true, CH>
                        : (const void*)ktqi_moe_i8_kernel<R, NPW, 1, MT, false, true, CH>;
  if (!decode) return (const void*)ktqi_moe_i8_kernel<R, NPW, 1, MT, false, false, CH>;
  if (dng == 4) return (const void*)ktqi_moe_i8_kernel<R, NPW, 1, 1, true, false, CH, 4>;
  if (dng == 2) return (const void*)ktqi_moe_i8_kernel<R, NPW, 1, 1, true, false, CH, 2>;
  return (const void*)ktqi_moe_i8_kernel<R, NPW, 1, 1, true, false, CH, 1>;
}

// BM=128 (NPW=1, MT=8) prefill kernel for down only: unchained only (strictly M > KTQI_MOE_CHAIN_MAX_M).
template <class R>
static const void* moe_i8_bm128_fn() {
  static_assert(KTQI_MOE_I8_BM128_MT == 8, "BM=128 kernels require MT=8");
  return (const void*)ktqi_moe_i8_kernel<R, 1, 1, 8, false, false, R4dUnchained, 1, false, 1, false>;
}

template <class R>
static const void* moe_i8_acc_fn(bool decode, bool wide, bool cbg2 = false, bool bm128 = false) {
  constexpr int NPW = KTQI_MOE_NPW, MT = KTQI_MOE_MT, WMT = KTQI_MOE_I8_MT;
  if (decode) return (const void*)ktqi_moe_i8_kernel<R, NPW, 1, 1, true, false, R4dUnchained, 1, true, 1>;
  if (bm128) return (const void*)ktqi_moe_i8_kernel<R, 1, 1, 8, false, false, R4dUnchained, 1, true, 1, false>;
  if (cbg2) {
    return wide ? (const void*)ktqi_moe_i8_kernel<R, NPW, 1, WMT, false, false, R4dUnchained, 1, true, 2>
                : (const void*)ktqi_moe_i8_kernel<R, NPW, 1, MT, false, false, R4dUnchained, 1, true, 2>;
  }
  return wide ? (const void*)ktqi_moe_i8_kernel<R, NPW, 1, WMT, false, false, R4dUnchained, 1, true, 1>
              : (const void*)ktqi_moe_i8_kernel<R, NPW, 1, MT, false, false, R4dUnchained, 1, true, 1>;
}

template <class R>
static const void* moe_i8_dn_cbg2_fn(bool wide) {
  constexpr int NPW = KTQI_MOE_NPW, MT = KTQI_MOE_MT, WMT = KTQI_MOE_I8_MT;
  return wide ? (const void*)ktqi_moe_i8_kernel<R, NPW, 1, WMT, false, false, R4dUnchained, 1, false, 2>
              : (const void*)ktqi_moe_i8_kernel<R, NPW, 1, MT, false, false, R4dUnchained, 1, false, 2>;
}

template <class R>
static const void* moe_i8_up_cbg2_fn(bool wide) {
  constexpr int NPW = KTQI_MOE_NPW, MT = KTQI_MOE_MT, WMT = KTQI_MOE_I8_MT;
  return wide ? (const void*)ktqi_moe_i8_kernel<R, NPW, 1, WMT, false, true, R4dUnchained, 1, false, 2, false>
              : (const void*)ktqi_moe_i8_kernel<R, NPW, 1, MT, false, true, R4dUnchained, 1, false, 2, false>;
}

template <class R>
static const void* moe_i8_up_ssuh_cbg2_fn(bool wide) {
  constexpr int NPW = KTQI_MOE_NPW, MT = KTQI_MOE_MT, WMT = KTQI_MOE_I8_MT;
  return wide ? (const void*)ktqi_moe_i8_kernel<R, NPW, 1, WMT, false, true, R4dUnchained, 1, false, 2, true>
              : (const void*)ktqi_moe_i8_kernel<R, NPW, 1, MT, false, true, R4dUnchained, 1, false, 2, true>;
}

// CBG=2 NPW=2 MT=6 (rw=96, BUFS=1, 16 KiB LDS -> 3 WGs/CU = 24 waves/CU) prefill kernel for moe_ktq_up.
template <class R>
static const void* moe_i8_up_mt6_cbg2_fn(bool ssuh) {
  static_assert(KTQI_MOE_I8_UP_MT6 == 6, "up MT=6 CBG=2 kernel requires KTQI_MOE_I8_UP_MT6 == 6");
  return ssuh ? (const void*)ktqi_moe_i8_kernel<R, 2, 1, 6, false, true, R4dUnchained, 1, false, 2, true>
              : (const void*)ktqi_moe_i8_kernel<R, 2, 1, 6, false, true, R4dUnchained, 1, false, 2, false>;
}

// NPW=1 prefill kernels for moe_ktq_up: MT=6 (rw=96, BUFS=2, 26.25 KiB LDS) and MT=8 (rw=128, BUFS=1, 17.5 KiB LDS).
template <class R>
static const void* moe_i8_up_npw1_fn(bool bm128, bool ssuh) {
  static_assert(KTQI_MOE_I8_UP_MT6 == 6, "up MT=6 kernel requires KTQI_MOE_I8_UP_MT6 == 6");
  static_assert(KTQI_MOE_I8_BM128_MT == 8, "BM=128 kernels require MT=8");
  if (bm128) {
    return ssuh ? (const void*)ktqi_moe_i8_kernel<R, 1, 1, 8, false, true, R4dUnchained, 1, false, 1, true>
                : (const void*)ktqi_moe_i8_kernel<R, 1, 1, 8, false, true, R4dUnchained, 1, false, 1, false>;
  }
  return ssuh ? (const void*)ktqi_moe_i8_kernel<R, 1, 1, 6, false, true, R4dUnchained, 1, false, 1, true>
              : (const void*)ktqi_moe_i8_kernel<R, 1, 1, 6, false, true, R4dUnchained, 1, false, 1, false>;
}

template <class R, class CH>
static const void* moe_i8_ssuh_fn_ch(bool gate_up, bool wide) {
  constexpr int NPW = KTQI_MOE_NPW, MT = KTQI_MOE_MT, GU_MT = KTQI_MOE_GU_MT;
  constexpr int WMT = KTQI_MOE_I8_MT, WGU_MT = KTQI_MOE_I8_GU_MT;
  if (gate_up)
    return wide ? (const void*)ktqi_moe_i8_kernel<R, NPW, 2, WGU_MT, false, false, CH, 1, false, 1, true>
                : (const void*)ktqi_moe_i8_kernel<R, NPW, 2, GU_MT, false, false, CH, 1, false, 1, true>;
  return wide ? (const void*)ktqi_moe_i8_kernel<R, NPW, 1, WMT, false, true, CH, 1, false, 1, true>
              : (const void*)ktqi_moe_i8_kernel<R, NPW, 1, MT, false, true, CH, 1, false, 1, true>;
}

template <class R>
static const void* moe_i8_ssuh_fn(bool gate_up, bool chain, bool wide) {
  return chain ? moe_i8_ssuh_fn_ch<R, r4dchain>(gate_up, wide)
               : moe_i8_ssuh_fn_ch<R, R4dUnchained>(gate_up, wide);
}

template <class R>
static const void* moe_i8_fn(bool gate_up, bool up, bool decode, bool chain, bool wide = false, int dng = 1) {
  return chain ? moe_i8_fn_ch<R, r4dchain>(gate_up, up, decode, wide, dng)
               : moe_i8_fn_ch<R, R4dUnchained>(gate_up, up, decode, wide, dng);
}

template <class R, class CH>
static const void* moe_auto_fn_ch(bool gate_up, bool up, bool ks) {
  constexpr int NPW = KTQI_MOE_NPW;
  if (gate_up) {
    return ks ? (const void*)ktqi_moe_auto_kernel<R, NPW, 2, false, true, CH>
              : (const void*)ktqi_moe_auto_kernel<R, NPW, 2, false, false, CH>;
  }
  if (up) {
    return ks ? (const void*)ktqi_moe_auto_kernel<R, NPW, 1, true, true, CH>
              : (const void*)ktqi_moe_auto_kernel<R, NPW, 1, true, false, CH>;
  }
  return ks ? (const void*)ktqi_moe_auto_kernel<R, NPW, 1, false, true, CH>
            : (const void*)ktqi_moe_auto_kernel<R, NPW, 1, false, false, CH>;
}

template <class R>
static const void* moe_auto_fn(bool gate_up, bool up, bool chain, bool ks = false) {
  return chain ? moe_auto_fn_ch<R, r4dchain>(gate_up, up, ks)
               : moe_auto_fn_ch<R, R4dUnchained>(gate_up, up, ks);
}

template <class R, class CH>
static const void* moe_fn_ch(bool gate_up, bool up, bool decode, bool ks, int dng = 1) {
  constexpr int NPW = KTQI_MOE_NPW, MT = KTQI_MOE_MT, GU_MT = KTQI_MOE_GU_MT;
  if (gate_up) {
    if (!decode) return (const void*)ktqi_moe_gemm_kernel<R, NPW, 2, GU_MT, false, true, false, CH, false>;
    return ks ? (const void*)ktqi_moe_gemm_kernel<R, NPW, 2, 1, true, true, false, CH, true>
              : (const void*)ktqi_moe_gemm_kernel<R, NPW, 2, 1, true, true, false, CH, false>;
  }
  if (up) {
    if (!decode) return (const void*)ktqi_moe_gemm_kernel<R, NPW, 1, MT, false, true, true, CH, false>;
    return ks ? (const void*)ktqi_moe_gemm_kernel<R, NPW, 1, 1, true, true, true, CH, true>
              : (const void*)ktqi_moe_gemm_kernel<R, NPW, 1, 1, true, true, true, CH, false>;
  }
  if (!decode) return (const void*)ktqi_moe_gemm_kernel<R, NPW, 1, MT, false, false, false, CH, false>;
  if (ks) return (const void*)ktqi_moe_gemm_kernel<R, NPW, 1, 1, true, false, false, CH, true, 1>;
  if (dng == 4) return (const void*)ktqi_moe_gemm_kernel<R, NPW, 1, 1, true, false, false, CH, false, 4>;
  if (dng == 2) return (const void*)ktqi_moe_gemm_kernel<R, NPW, 1, 1, true, false, false, CH, false, 2>;
  return (const void*)ktqi_moe_gemm_kernel<R, NPW, 1, 1, true, false, false, CH, false, 1>;
}

template <class R>
static const void* moe_fn(bool gate_up, bool up, bool decode, bool chain, bool ks = false, int dng = 1) {
  return chain ? moe_fn_ch<R, r4dchain>(gate_up, up, decode, ks, dng)
               : moe_fn_ch<R, R4dUnchained>(gate_up, up, decode, ks, dng);
}

template <class R>
static const void* moe_f16_acc_fn(bool decode) {
  constexpr int NPW = KTQI_MOE_NPW, MT = KTQI_MOE_MT;
  return decode
      ? (const void*)ktqi_moe_gemm_kernel<R, NPW, 1, 1, false, false, false, R4dUnchained, false, 1, true>
      : (const void*)ktqi_moe_gemm_kernel<R, NPW, 1, MT, false, false, false, R4dUnchained, false, 1, true>;
}

// One op at rate policy R:
//   auto: host moe_auto_pick() resolves to f16 (sparse decode / small T) or i8 (dense prefill);
//         direct AUTO launches retain the unified dot_run/auto_kernel path.
//   dot:  dot_run + f16 WMMA.
//   i8:   i8 WMMA.
//   f16:  f16 WMMA (with fused decode rotate128 and optional K-split on gate_up/up).
template <class R>
static int ktqi_moe_launch_t(const KtqiMoe* a, void* stream) {
  const Ktqr4dGemm& g = a->q.g;
  const bool gate_up = a->gate_up != 0, up = a->up != 0, decode = a->rw == 16;
  const bool is_auto = a->moe_mode == KTQI_MOE_MODE_AUTO;
  const bool is_dot = a->moe_mode == KTQI_MOE_MODE_DOT;
  const bool is_i8 = a->moe_mode == KTQI_MOE_MODE_I8;
  const bool can_dot = is_auto || is_dot;
  const bool use_i8 = is_auto || is_i8;
  const int64_t m_est = ((int64_t)g.T + g.top_k - 1) / g.top_k;
  const bool use_chain = a->chain != 0 && m_est <= KTQI_MOE_CHAIN_MAX_M;
  if (gate_up && up) return RAD_E_INVAL;
  if ((gate_up || up) && !a->rot) return RAD_E_INVAL;
  const int mats = gate_up ? 2 : 1;
  const int pre_rw = 16 * (gate_up ? KTQI_MOE_GU_MT : KTQI_MOE_MT);
  bool wide = is_i8 && !decode && a->rw == ktqi_moe_rw_i8(gate_up);   // moe.c: the int8 tile alone, its own tiles a unit
  bool bm128 = is_i8 && !decode && !gate_up && !up && a->rw == ktqi_moe_rw_i8_bm128();
  bool up_mt6 = is_i8 && !decode && up && a->rw == ktqi_moe_rw_i8_up_mt6();
  bool up_bm128 = is_i8 && !decode && up && a->rw == ktqi_moe_rw_i8_bm128();
  if (a->rw != 16 && a->rw != pre_rw && !wide && !bm128 && !up_mt6 && !up_bm128) return RAD_E_INVAL;
  if (use_chain && (bm128 || up_mt6 || up_bm128)) return RAD_E_INVAL;
  if (g.T < 1 || a->max_units < 1 || a->max_units > 65535) return RAD_E_UNSUPPORTED;
  if (g.y_cols % 128 || (!decode && !a->units) || !g.xr) return RAD_E_SHAPE;
  const bool is_rk = g.n_class < 0;
  const int nc = is_rk ? 0 : (g.n_class > 0 && g.n_class <= 4 ? g.n_class : 1);
  int min_cols = 0;
  if (is_rk) {
    if (g.rk.n_chunks < 1 || g.rk.n_chunks > 8 || g.rk.chunk_exp < 1 ||
        g.rk.fixed_dim < 128 || (g.rk.fixed_dim % 128) != 0 ||
        g.rk.max_W < 128 || (g.rk.max_W % 128) != 0)
      return RAD_E_SHAPE;
    min_cols = (g.n_class == -1) ? g.rk.fixed_dim : 128;
  } else {
    min_cols = g.cls[0].cols;
    for (int c = 0; c < nc; ++c) {
      if (g.cls[c].cols < 128 || g.cls[c].cols % 128) return RAD_E_SHAPE;
      if (g.cls[c].cols < min_cols) min_cols = g.cls[c].cols;
    }
  }
  if ((can_dot || use_i8) && a->xr_stride == 0) return RAD_E_SHAPE;
  const int ncb = g.y_cols / 128;
  bool cbg2_ok = is_i8 && !decode && !gate_up && !bm128 && !up_bm128 && !use_chain && (ncb & 1) == 0 && ncb >= 2;
  if (!is_rk) {
    for (int c = 0; cbg2_ok && c < nc; ++c)
      if (g.cls[c].rows != g.y_cols) cbg2_ok = false;
  }
  const bool use_cbg2 = cbg2_ok;
  const bool rk_compact = is_rk && (a->units != nullptr) && (decode || is_i8);
  KtqiMoe q;
  std::memcpy(&q, a, sizeof q);
  if (rk_compact) q.q.g.rk.cb_step = use_cbg2 ? 2 : 1;
  if (is_i8 && !decode && m_est > KTQI_MOE_CHAIN_MAX_M && (gate_up || up) && ktqi_moe_shared_suh(&q)) {
    const void* ssuh_key = is_rk ? g.rk.up_blob[0] : g.cls[0].suh;
    if (ssuh_key) q.ew = (const void*)ktqi_moe_ssuh_slot_for_shared(stream, ssuh_key);
  }
  if (!ktqi_moe_acc_gather(&q)) {
    q.ew_pitch = 0;
    if (!q.ew) q.ew_f32 = 0;
  }
  const int prc = ktqi_moe_units_prep_go_ssuh(&q, stream);
  if (prc != RAD_OK) return prc;
  const int nkb = is_rk ? (((g.n_class == -1) ? g.rk.fixed_dim : g.rk.max_W) / 128) : (min_cols / 128);
  int dng = 1;
  if (!gate_up && !up && decode && !can_dot && !rk_compact && ncb >= 16) {
    const int64_t total_wgs = (int64_t)ncb * q.max_units;
    if (total_wgs >= 1024) dng = 4;
    else if (total_wgs >= 512) dng = 2;
  }
  bool ks = decode && (gate_up || up || dng == 1) && (can_dot || a->moe_mode == KTQI_MOE_MODE_F16) &&
            q.q.ksn > 1 && q.q.ksn <= nkb && q.q.part && (int64_t)ncb * q.max_units <= KTQI_MOE_KCTR_N;
  if (ks && !(q.q.kctr = ktqi_kctr_for_shared(stream, g.y))) ks = false;
  if (!ks) q.q.ksn = 1;
  void* args[] = {&q};
  const hipStream_t st = (hipStream_t)stream;
  const size_t min_down_smem = (!decode && use_i8) ? (size_t)9216 : (size_t)KTQI_MOE_DOT_LDS;
  size_t smem = gate_up ? (size_t)kHrotStage : min_down_smem;
  if (use_i8 && !decode) {   // moe_i8_pass's staged rows and scales (the epilogue reuses the region)
    const size_t need = (up_mt6 && use_cbg2)
        ? (size_t)q.rw * (136u + 4u)  // CBG=2 MT=6 BUFS=1: 13,440 B; epilogue raises smem2 to 16 KiB (3 WGs/CU)
        : KTQI_MOE_I8_LDS(mats, (wide || bm128 || up_mt6 || up_bm128) ? q.rw : pre_rw);
    if (need > smem) smem = need;
  }
  const uint32_t waves = (uint32_t)(8 * mats / KTQI_MOE_NPW);
  const dim3 block(waves * WAVE32);
  auto pad_gy_w = [&](uint32_t per_unit, uint32_t wv) -> uint32_t {
    const uint32_t gy = ktqi_cliff_rows((uint32_t)q.max_units, per_unit, wv);
    return gy <= 65535u ? gy : (uint32_t)q.max_units;
  };
  auto pad_gy = [&](uint32_t per_unit) -> uint32_t { return pad_gy_w(per_unit, waves); };
  const uint32_t gx1 = (uint32_t)ncb;
  const uint32_t gxdn = (uint32_t)((ncb + dng - 1) / dng);
  const uint32_t gzks = ks ? (uint32_t)q.q.ksn : 1u;
  const dim3 grid1(gx1, pad_gy(gx1), 1u);
  const dim3 grid_dn(gxdn, pad_gy(gxdn), 1u);
  const dim3 grid_ks(gx1, pad_gy(gx1 * gzks), gzks);
  const bool chain_unbounded = use_chain && ktqi_chain_unbounded();
  auto chain_fits = [&](const dim3& gr, uint32_t wv, size_t lds_b) -> bool {
    if (!use_chain) return false;
    if (chain_unbounded) return true;
    const uint64_t blks = (uint64_t)gr.x * gr.y * gr.z;
    const uint64_t max_b = lds_b > 32768u ? 64ull : 128ull;
    return blks <= max_b && blks * (uint64_t)wv <= 384ull;
  };
  auto rk_grid = [&](uint64_t max_tiles, uint32_t wv) -> dim3 {
    uint32_t n_wg = (max_tiles > 0ull && max_tiles <= 0x7FFFFFFFull) ? (uint32_t)max_tiles : 1u;
    n_wg = ktqi_cliff_rows(n_wg, 1u, wv);
    return dim3(n_wg, 1u, 1u);
  };
  if (is_auto) {
    if (decode) {
      const dim3 gr_auto = rk_compact ? rk_grid((uint64_t)(uint32_t)q.max_units * gx1 * gzks, waves) : grid_ks;
      const bool ch = chain_fits(gr_auto, waves, smem);
      const void* fn = (g.T <= KTQI_MOE_DOT_ROWS)
          ? moe_dot_fn<R>(gate_up, up, true, ch, ks)
          : moe_auto_fn<R>(gate_up, up, ch, ks);
      if (hipLaunchKernel(fn, gr_auto, block, args, smem, st) != hipSuccess) return RAD_E_DEVICE;
      return RAD_OK;
    }
    const bool ch1 = chain_fits(grid1, waves, smem);
    if (hipLaunchKernel(moe_dot_fn<R>(gate_up, up, false, ch1, false), grid1, block, args, smem, st) != hipSuccess)
      return RAD_E_DEVICE;
    if (g.T > KTQI_MOE_DOT_ROWS) {
      if (hipLaunchKernel(moe_i8_fn<R>(gate_up, up, false, ch1), grid1, block, args, smem, st) != hipSuccess)
        return RAD_E_DEVICE;
    }
    return RAD_OK;
  }
  if (is_i8) {
    const uint32_t bm128_waves = 8u;
    const dim3 bm128_block(bm128_waves * WAVE32);
    const dim3 bm128_grid = rk_compact ? rk_grid((uint64_t)(uint32_t)q.max_units * gx1, bm128_waves)
                                       : dim3(gx1, pad_gy_w(gx1, bm128_waves), 1u);
    const dim3 grid1_i8 = rk_compact ? rk_grid((uint64_t)(uint32_t)q.max_units * gx1, waves) : grid1;
    const int ssuh_verdict = ktqi_moe_ssuh_flag(&q)
        ? ktqi_moe_ssuh_host_verdict_shared(&q, ktqi_moe_ssuh_flag(&q))
        : 1;
    auto launch_ssuh_select = [&](const void* fn_ssuh, const void* fn_plain, const dim3& gr,
                                  const dim3& blk, size_t lds_b) -> int {
      if (ssuh_verdict == 2) {
        return hipLaunchKernel(fn_ssuh, gr, blk, args, lds_b, st) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
      }
      if (ssuh_verdict == 1) {
        return hipLaunchKernel(fn_plain, gr, blk, args, lds_b, st) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
      }
      /* Cold first launch only: dual-launch while units_kernel populates the host-mapped seqlock. */
      if (hipLaunchKernel(fn_ssuh, gr, blk, args, lds_b, st) != hipSuccess) return RAD_E_DEVICE;
      if (hipLaunchKernel(fn_plain, gr, blk, args, lds_b, st) != hipSuccess) return RAD_E_DEVICE;
      return RAD_OK;
    };
    if (ktqi_moe_acc_gather(a)) {
      if (bm128) {
        if (hipLaunchKernel(moe_i8_acc_fn<R>(false, wide, false, true), bm128_grid, bm128_block, args, smem, st) != hipSuccess)
          return RAD_E_DEVICE;
        return RAD_OK;
      }
      if (use_cbg2) {
        const uint32_t gx2 = (uint32_t)(ncb / 2);
        const dim3 grid2 = rk_compact ? rk_grid((uint64_t)(uint32_t)q.max_units * gx2, 8u)
                                      : dim3(gx2, pad_gy_w(gx2, 8u), 1u);
        const size_t smem2 = smem < 16384u ? 16384u : smem;
        if (hipLaunchKernel(moe_i8_acc_fn<R>(false, wide, true), grid2, dim3(8u * WAVE32), args, smem2, st) != hipSuccess)
          return RAD_E_DEVICE;
        return RAD_OK;
      }
      if (hipLaunchKernel(moe_i8_acc_fn<R>(decode, wide, false), grid1_i8, block, args, smem, st) != hipSuccess)
        return RAD_E_DEVICE;
      return RAD_OK;
    }
    if (bm128) {
      if (hipLaunchKernel(moe_i8_bm128_fn<R>(), bm128_grid, bm128_block, args, smem, st) != hipSuccess)
        return RAD_E_DEVICE;
      return RAD_OK;
    }
    if (up_mt6 && use_cbg2) {
      const uint32_t gx2 = (uint32_t)(ncb / 2);
      const dim3 grid2 = rk_compact ? rk_grid((uint64_t)(uint32_t)q.max_units * gx2, 8u)
                                    : dim3(gx2, pad_gy_w(gx2, 8u), 1u);
      const size_t smem2 = smem < 16384u ? 16384u : smem;
      return launch_ssuh_select(moe_i8_up_mt6_cbg2_fn<R>(true),
                                moe_i8_up_mt6_cbg2_fn<R>(false),
                                grid2, dim3(8u * WAVE32), smem2);
    }
    if (up_mt6 || up_bm128) {
      return launch_ssuh_select(moe_i8_up_npw1_fn<R>(up_bm128, true),
                                moe_i8_up_npw1_fn<R>(up_bm128, false),
                                bm128_grid, bm128_block, smem);
    }
    if (use_cbg2) {
      const uint32_t gx2 = (uint32_t)(ncb / 2);
      const dim3 grid2 = rk_compact ? rk_grid((uint64_t)(uint32_t)q.max_units * gx2, 8u)
                                    : dim3(gx2, pad_gy_w(gx2, 8u), 1u);
      const size_t smem2 = smem < 16384u ? 16384u : smem;
      if (up) {
        return launch_ssuh_select(moe_i8_up_ssuh_cbg2_fn<R>(wide),
                                  moe_i8_up_cbg2_fn<R>(wide),
                                  grid2, dim3(8u * WAVE32), smem2);
      }
      if (hipLaunchKernel(moe_i8_dn_cbg2_fn<R>(wide), grid2, dim3(8u * WAVE32), args, smem2, st) != hipSuccess)
        return RAD_E_DEVICE;
      return RAD_OK;
    }
    if (ktqi_moe_ssuh_flag(&q) && !decode && (gate_up || up)) {
      const bool ch1 = chain_fits(grid1_i8, waves, smem);
      return launch_ssuh_select(moe_i8_ssuh_fn<R>(gate_up, ch1, wide),
                                moe_i8_fn<R>(gate_up, up, false, ch1, wide, 1),
                                grid1_i8, block, smem);
    }
    const dim3 gr_i8 = dng > 1 ? grid_dn : grid1_i8;
    const bool ch_i8 = chain_fits(gr_i8, waves, smem);
    if (hipLaunchKernel(moe_i8_fn<R>(gate_up, up, decode, ch_i8, wide, dng), gr_i8, block, args, smem, st) != hipSuccess)
      return RAD_E_DEVICE;
    return RAD_OK;
  }
  if (is_dot) {
    const dim3 gr_dot = rk_compact ? rk_grid((uint64_t)(uint32_t)q.max_units * gx1 * gzks, waves) : grid_ks;
    const bool ch_dot = chain_fits(gr_dot, waves, smem);
    if (hipLaunchKernel(moe_dot_fn<R>(gate_up, up, decode, ch_dot, ks), gr_dot, block, args, smem, st) != hipSuccess)
      return RAD_E_DEVICE;
    if (g.T <= KTQI_MOE_DOT_ROWS) return RAD_OK;
  }
  const bool f16_ks = !can_dot && ks;
  const dim3 gr_f16 = rk_compact
      ? rk_grid((uint64_t)(uint32_t)q.max_units * gx1 * (f16_ks ? gzks : 1u), waves)
      : (f16_ks ? grid_ks : (dng > 1 ? grid_dn : grid1));
  const bool ch_f16 = chain_fits(gr_f16, waves, smem);
  if (hipLaunchKernel(moe_fn<R>(gate_up, up, decode, ch_f16, f16_ks, dng), gr_f16, block, args, smem, st) != hipSuccess)
    return RAD_E_DEVICE;
  return RAD_OK;
}

template <int CB>
static int ktqi_moe_launch_cb_int(const KtqiMoe* a, void* stream) {
  const int m = a->q.m;
  if (m < 16 || m > 128 || m % 16) return RAD_E_DTYPE;
  switch (m / 16) {
    case 1: return ktqi_moe_launch_t<RateInt<1, CB>>(a, stream);
    case 2: return ktqi_moe_launch_t<RateInt<2, CB>>(a, stream);
    case 3: return ktqi_moe_launch_t<RateInt<3, CB>>(a, stream);
    case 4: return ktqi_moe_launch_t<RateInt<4, CB>>(a, stream);
    case 5: return ktqi_moe_launch_t<RateInt<5, CB>>(a, stream);
    case 6: return ktqi_moe_launch_t<RateInt<6, CB>>(a, stream);
    case 7: return ktqi_moe_launch_t<RateInt<7, CB>>(a, stream);
    default: return ktqi_moe_launch_t<RateInt<8, CB>>(a, stream);
  }
}

template <int CB>
static int ktqi_moe_launch_cb_frac(const KtqiMoe* a, void* stream) {
  const int m = a->q.m;
  if (m < 2 || m > 128 || m % 2 || m % 16 == 0) return RAD_E_DTYPE;
  if (m < 16) return ktqi_moe_launch_t<RateFrac<CB, 1>>(a, stream);
  if (m < 64) return ktqi_moe_launch_t<RateFrac<CB, 0, true>>(a, stream);   // K1.125..K3.875: JOIN (3 loads/tile)
  if (m < 86) return ktqi_moe_launch_t<RateFrac<CB, 0, false>>(a, stream);  // K4.125..K5.25: 4 loads/tile
  return ktqi_moe_launch_t<RateFrac<CB, 2, true>>(a, stream);        // K5.375..K7.875: JOIN3 (5 loads/tile)
}

