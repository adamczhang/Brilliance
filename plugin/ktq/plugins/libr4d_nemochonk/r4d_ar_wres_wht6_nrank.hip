// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance libr4d/r4d_ar_oneshot_2rank_wht6.h and libr4d_nemochonk/r4d_ar_wres_wht6.hip, modified for Flash-422B TP4/TP8.
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_ar_wres_wht6_nrank.hip: Row-partitioned 2-shot WHT6 (6-bit Walsh-Hadamard rotated)
 * TP4/TP8 all-reduce + wide-residual write + 1-port / 2-port RMSNorm/FWHT128/i8g, final
 * WideReadout RMSNorm, and latent ar_rmsnorm_had_quant_i8g for NemoChonk Nano (n = 3072,
 * n_lat = 768) and Flash-422B (n = 5632, n_lat = 1536), world_size in {4, 8}, group in {128, 256}.
 *
 * Protocol (row-partitioned, handles arbitrary M and avoids 44 % 8 != 0):
 *   - Chunk M into slices of C rows fitting inside slot_bytes (P1 + P2 separated inside slot).
 *   - Phase 1 (Reduce-Scatter): each rank encodes owner dst's rows into orthonormal WHT64 +
 *     6-bit symbols + BF16 scale (4400 B/row = 6.25 b/e vs 16 b/e BF16 -> -60.9% wire!).
 *   - Barrier 1 (seq = s_seq): system-scope release/acquire.
 *   - Phase 2 (Reduce + Re-quant WHT6 + All-Gather): owner sums all WS WHT64-domain shards in
 *     ascending rank order 0..WS-1 in FP32 (no FMA contraction), re-quantizes directly in the
 *     WHT64 domain (zero extra forward WHT64!), broadcasts the exact same 6-bit packet to all
 *     peers, and immediately overlaps its own rows' inverse WHT64 + wres_write + read/norm/i8g
 *     with the PCIe write drain.
 *   - Barrier 2 (seq = s_seq + 1): system-scope release/acquire.
 *   - Unpack peers' Phase-2 packets -> inverse WHT64 -> rnd_bf16 -> wres_write + read/norm/i8g.
 *   - Every rank decodes the exact same Phase-2 packet -> bit-identical across all WS ranks.
 *   - Streams S non-temporally when M * streams * n * 2 >= 24 MiB (M >= 745 at n=5632, ns=3).
 */

#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "r4d_args.h"
#include "../../common/r4d/r4d_ar_abort.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_q8.h"
#include "r4d_flash_nrank_decl.h"

namespace {

constexpr int      kMaxStreams    = 8;
constexpr int      kMaxPeers      = 7;
constexpr int      kArMaxBlocks   = 64;
constexpr int      kWht6Group     = 64;
constexpr int      kWht6Bits      = 6;
constexpr int      kWht6Epl       = 8;
constexpr int      kWht6Lpg       = 8;                  /* 64 / 8 */
constexpr int      kWht6Gpw       = 4;                  /* 32 * 8 / 64 */
constexpr uint32_t kWht6MaxBlks    = 64u;               /* up to 64 CUs, clamped by co-residency */
constexpr uint32_t kLatWht6MaxBlks = 64u;               /* 64 * 6w = 384 <= stock chain cap */
constexpr int64_t     kNtSBytes      = 24L * 1024L * 1024L;

constexpr int64_t w6n_pair_pay_bytes(int n) { return (int64_t)(n / 256) * 96L * 4L; }
constexpr int64_t w6n_pair_sc_bytes(int n)  { return (int64_t)(n / kWht6Group) * 2L * 2L; }
constexpr int64_t w6n_pair_tot_bytes(int n) { return w6n_pair_pay_bytes(n) + w6n_pair_sc_bytes(n); }
constexpr int      w6n_sub_per_wave(int n) { return (n == 5632) ? 2 : 1; }
constexpr int      w6n_trunk_waves(int n)  { return (n == 5632) ? 11 : (n / 256); }
constexpr uint32_t w6n_trunk_thr(int n)    { return (uint32_t)(w6n_trunk_waves(n) * 32); }

static_assert((w6n_pair_pay_bytes(3072) % 16L) == 0L && (w6n_pair_sc_bytes(3072) % 16L) == 0L,
              "n=3072 WHT6 pair layout must be 16B aligned");
static_assert((w6n_pair_pay_bytes(5632) % 16L) == 0L && (w6n_pair_sc_bytes(5632) % 16L) == 0L,
              "n=5632 WHT6 pair layout must be 16B aligned");
static_assert((w6n_pair_pay_bytes(768) % 16L) == 0L && (w6n_pair_sc_bytes(768) % 16L) == 0L,
              "n_lat=768 WHT6 pair layout must be 16B aligned");
static_assert((w6n_pair_pay_bytes(1536) % 16L) == 0L && (w6n_pair_sc_bytes(1536) % 16L) == 0L,
              "n_lat=1536 WHT6 pair layout must be 16B aligned");

#ifndef RAD_LINK_ENDED
#define RAD_LINK_ENDED 1
#endif

static int64_t w6n_link_gate(const RadArgs* a) {
    long long g = 0;
    return rad_args_geti(a, "link_gate", &g) ? (int64_t)g : 0L;
}

static bool w6n_chain_unbounded() {
    static const bool on = []() {
        const char* e = std::getenv("RADIANCE_CHAIN_UNBOUNDED");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

static uint32_t w6n_max_blocks_cfg(uint32_t dflt) {
    static const uint32_t env_blks = []() -> uint32_t {
        if (const char* e = std::getenv("RADIANCE_NEMO_WHT6_MAX_BLKS")) {
            const int n = std::atoi(e);
            if (n >= 1 && n <= kArMaxBlocks) return (uint32_t)n;
        }
        return 0u;
    }();
    return env_blks ? env_blks : dflt;
}

/* Query exact GPU co-resident block capacity so cooperative w6n_handshake never deadlocks
 * on smaller CU counts or if a specialization exceeds 120 VGPRs/wave on gfx12xx.
 * KTAG gives each kernel specialization its own lock-free per-device cache. */
template <int KTAG, class KernelFn>
static uint32_t w6n_coresident_cap(KernelFn fn, int block_threads) {
    constexpr int kMaxDev = 16;
    static std::atomic<uint32_t> cache[kMaxDev];
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return 32u;
    if (dev >= 0 && dev < kMaxDev) {
        const uint32_t hit = cache[dev].load(std::memory_order_relaxed);
        if (hit > 0u) return hit;
    }
    uint32_t cap = 32u;
    int num_cus = 0;
    hipDeviceProp_t prop{};
    hipFuncAttributes attr{};
    if (hipDeviceGetAttribute(&num_cus, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess &&
        num_cus > 0 &&
        hipGetDeviceProperties(&prop, dev) == hipSuccess &&
        hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(fn)) == hipSuccess) {
        const int waves_blk = (block_threads + 31) / 32;
        if (std::strncmp(prop.gcnArchName, "gfx12", 5) == 0 && attr.numRegs > 0 && waves_blk > 0) {
            const int alloc_vgpr = ((attr.numRegs + 23) / 24) * 24;
            const int w_simd     = std::min(16, 1536 / alloc_vgpr);
            const int w_wgp      = 4 * w_simd;
            const int b_vgpr_wgp = w_wgp / waves_blk;
            const size_t lds_a   = (attr.sharedSizeBytes + 255u) & ~size_t(255u);
            const int b_lds_wgp  = lds_a > 0 ? (int)((2u * 65536u) / lds_a) : 32;
            const int b_wgp      = std::min(b_vgpr_wgp, std::min(b_lds_wgp, 32));
            const int wgps       = std::max(1, num_cus / 2);
            const int tot        = wgps * b_wgp;
            if (tot > 0) cap = (uint32_t)tot;
        } else {
            int occ = 0;
            if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, block_threads, 0) == hipSuccess &&
                occ > 0) {
                cap = (uint32_t)(occ * num_cus);
            }
        }
    } else {
        (void)hipGetLastError();
    }
    if (cap < 1u) cap = 1u;
    if (dev >= 0 && dev < kMaxDev) cache[dev].store(cap, std::memory_order_relaxed);
    return cap;
}

static uint32_t w6n_overlap_blocks() {
    static const uint32_t v = [] {
        const char* e = std::getenv("RADIANCE_NEMO_WHT6_OVERLAP_BLOCKS");
        if (e && *e) {
            const int n = std::atoi(e);
            if (n >= 4 && n <= 16) return (uint32_t)n;
        }
        return 8u; /* 8 blocks (~12.5% CUs at 22w/blk or 6w/blk) leaves 87.5% CUs for overlap */
    }();
    return v;
}

constexpr unsigned long long kW6SpinMax      = 4000000000ULL;
constexpr unsigned long long kW6FlagDeadline = 3000000000ULL;

struct W6PeerTab {
    int4*         scratch[kMaxPeers];
    unsigned int* flags[kMaxPeers];
    int           rank[kMaxPeers];
};

__device__ __forceinline__ uint16_t w6n_rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}
__device__ __forceinline__ float w6n_bf_f32(uint16_t h) {
    return bf16_to_f32(h);
}
__device__ __forceinline__ float w6n_rnd_bf16(float f) {
    return w6n_bf_f32(w6n_rne_bf16(f));
}
__device__ __forceinline__ float w6n_bf16_round_scale(float v) {
    unsigned u = __float_as_uint(v);
    const unsigned lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return __uint_as_float(u & 0xffff0000u);
}
__device__ __forceinline__ float w6n_sigm_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float w6n_coef_f32(const void* p, int is_bf16, int64_t st, int k) {
    return is_bf16 ? w6n_bf_f32(((const uint16_t*)p)[(int64_t)k * st])
                   : ((const float*)p)[(int64_t)k * st];
}
__device__ __forceinline__ r4d_u32x4 w6n_load_u4(const void* p, int nt) {
    if (nt) return __builtin_nontemporal_load(reinterpret_cast<const r4d_u32x4*>(p));
    return *reinterpret_cast<const r4d_u32x4*>(p);
}
__device__ __forceinline__ void w6n_store_u4(void* p, r4d_u32x4 v, int nt) {
    if (nt) __builtin_nontemporal_store(v, reinterpret_cast<r4d_u32x4*>(p));
    else    *reinterpret_cast<r4d_u32x4*>(p) = v;
}
__device__ __forceinline__ void w6n_fold2_bf16_s(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint4 b) {
    a0 = bf16_pack_hi(bf16_hi_rne_nan(bf16w_lo(a0) + bf16w_lo(b.x)),
                      bf16_hi_rne_nan(bf16w_hi(a0) + bf16w_hi(b.x)));
    a1 = bf16_pack_hi(bf16_hi_rne_nan(bf16w_lo(a1) + bf16w_lo(b.y)),
                      bf16_hi_rne_nan(bf16w_hi(a1) + bf16w_hi(b.y)));
    a2 = bf16_pack_hi(bf16_hi_rne_nan(bf16w_lo(a2) + bf16w_lo(b.z)),
                      bf16_hi_rne_nan(bf16w_hi(a2) + bf16w_hi(b.z)));
    a3 = bf16_pack_hi(bf16_hi_rne_nan(bf16w_lo(a3) + bf16w_lo(b.w)),
                      bf16_hi_rne_nan(bf16w_hi(a3) + bf16w_hi(b.w)));
}
__device__ __forceinline__ float w6n_wave_sum_f(float v) {
    v = r4d_dpp_xor_add<0x161>(v);
    v = r4d_dpp_xor_add<0x162>(v);
    v = r4d_dpp_xor_add<0x164>(v);
    v = r4d_dpp_xor_add<0x168>(v);
    v += swap16(v);
    return v;
}
__device__ __forceinline__ bool w6n_spin_late(unsigned long long z, unsigned long long& t0) {
    if ((z & 0xffffull) != 0ull) return false;
    const unsigned long long now = wall_clock64();
    if (t0 == 0ull) { t0 = now; return false; }
    return (now - t0) > kW6FlagDeadline;
}
/* Advances ctrs[b] by n_flags (one sequence id per barrier) and par[b] by 1 (one ping-pong slot
 * per chunk). Matches 1-barrier ops in r4d_ar_wres_nrank.hip so mixed launches never collide. */
__device__ __forceinline__ void w6n_seq_take_n(unsigned int* __restrict__ ctrs, unsigned int nbw,
                                               unsigned int n_flags,
                                               unsigned int& s_seq, unsigned int& s_slot) {
    const unsigned int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
    unsigned int* const par = ctrs + nbw;
    const unsigned int pt = (nt > 32u) ? 32u : 0u;
    if (tid == 0u) s_seq = atomicAdd(&ctrs[b], n_flags) + 1u;
    if (tid == pt) s_slot = (atomicAdd(&par[b], 1u) + 1u) & 1u;
    for (unsigned int j = b + (tid + 1u) * nb; j < nbw; j += nt * nb) atomicAdd(&par[j], 1u);
    lds_barrier();
}
__device__ __forceinline__ void w6n_seq_take2(unsigned int* __restrict__ ctrs, unsigned int nbw,
                                              unsigned int& s_seq, unsigned int& s_slot) {
    w6n_seq_take_n(ctrs, nbw, 2u, s_seq, s_slot);
}
template <int WS>
__device__ __forceinline__ void w6n_link_wake(const W6PeerTab* __restrict__ ptab) {
    if (threadIdx.x != 0u) return;
#pragma unroll 1
    for (int p = 0; p < WS - 1; ++p)
        __hip_atomic_store(&ptab->flags[p][(size_t)WS * (size_t)kArMaxBlocks], blockIdx.x,
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ long long w6n_link_word(const long long* gate, unsigned int tid) {
    return (gate && tid == 0u)
        ? __hip_atomic_load(gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
        : 0LL;
}
__device__ __forceinline__ void w6n_link_landed(long long* gate, long long word,
                                                unsigned int* ctr, unsigned int nb,
                                                unsigned int tid) {
    if (!gate || tid != 0u) return;
    const unsigned int prev = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_RELAXED,
                                                     __HIP_MEMORY_SCOPE_AGENT);
    if (prev + 1u != nb) return;
    __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (word & 1LL)
        __hip_atomic_fetch_add(gate, -1LL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
template <int WS>
__device__ __forceinline__ void w6n_handshake(const W6PeerTab* __restrict__ ptab,
                                              unsigned int* __restrict__ my_flags,
                                              unsigned int b, int rank, unsigned int val) {
#if defined(__GFX12__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
    __threadfence_system();
#endif
    lds_barrier();
    const unsigned int tid = threadIdx.x;
    if (tid == 0u) {
        __hip_atomic_store(&ptab->flags[0][(size_t)b * (size_t)WS + (size_t)rank],
                           val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#pragma unroll
        for (int p = 1; p < WS - 1; ++p) {
            __hip_atomic_store(&ptab->flags[p][(size_t)b * (size_t)WS + (size_t)rank],
                               val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
    if (tid < (unsigned int)(WS - 1)) {
        const unsigned int* const f =
            &my_flags[(size_t)b * (size_t)WS + (size_t)ptab->rank[tid]];
        unsigned long long z = 0ull, t0 = 0ull;
        while (ktq_ar::waiting(__hip_atomic_load(f, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM),
                               val, my_flags + rank)) {
            __builtin_amdgcn_s_sleep(2);
            if (++z > kW6SpinMax || w6n_spin_late(z, t0)) ktq_ar::deadline();
        }
    }
    lds_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}
__device__ __forceinline__ void w6n_row_slice(uint32_t C, int world, int r,
                                              uint32_t& r0, uint32_t& rn) {
    const uint32_t base = C / (uint32_t)world;
    const uint32_t rem  = C - base * (uint32_t)world;
    r0 = (uint32_t)r * base + ((uint32_t)r < rem ? (uint32_t)r : rem);
    rn = base + ((uint32_t)r < rem ? 1u : 0u);
}

/* Scalarized orthonormal 64-wide WHT over 8 lanes x 8 elems/lane (no FMA contraction). */
template <int M>
__device__ __forceinline__ void w6n_xstage_s(
    float& v0, float& v1, float& v2, float& v3,
    float& v4, float& v5, float& v6, float& v7, int lig) {
#pragma clang fp contract(off)
    const unsigned int sm = (lig & M) ? 0x80000000u : 0u;
    v0 = __int_as_float(__float_as_int(v0) ^ sm) + r4d_xor_lane<M>(v0);
    v1 = __int_as_float(__float_as_int(v1) ^ sm) + r4d_xor_lane<M>(v1);
    v2 = __int_as_float(__float_as_int(v2) ^ sm) + r4d_xor_lane<M>(v2);
    v3 = __int_as_float(__float_as_int(v3) ^ sm) + r4d_xor_lane<M>(v3);
    v4 = __int_as_float(__float_as_int(v4) ^ sm) + r4d_xor_lane<M>(v4);
    v5 = __int_as_float(__float_as_int(v5) ^ sm) + r4d_xor_lane<M>(v5);
    v6 = __int_as_float(__float_as_int(v6) ^ sm) + r4d_xor_lane<M>(v6);
    v7 = __int_as_float(__float_as_int(v7) ^ sm) + r4d_xor_lane<M>(v7);
}
__device__ __forceinline__ void w6n_wht64_s(
    float& v0, float& v1, float& v2, float& v3,
    float& v4, float& v5, float& v6, float& v7, int lig) {
#pragma clang fp contract(off)
    float x, y;
    x = v0; y = v1; v0 = x + y; v1 = x - y;
    x = v2; y = v3; v2 = x + y; v3 = x - y;
    x = v4; y = v5; v4 = x + y; v5 = x - y;
    x = v6; y = v7; v6 = x + y; v7 = x - y;
    x = v0; y = v2; v0 = x + y; v2 = x - y;
    x = v1; y = v3; v1 = x + y; v3 = x - y;
    x = v4; y = v6; v4 = x + y; v6 = x - y;
    x = v5; y = v7; v5 = x + y; v7 = x - y;
    x = v0; y = v4; v0 = x + y; v4 = x - y;
    x = v1; y = v5; v1 = x + y; v5 = x - y;
    x = v2; y = v6; v2 = x + y; v6 = x - y;
    x = v3; y = v7; v3 = x + y; v7 = x - y;
    w6n_xstage_s<1>(v0, v1, v2, v3, v4, v5, v6, v7, lig);
    w6n_xstage_s<2>(v0, v1, v2, v3, v4, v5, v6, v7, lig);
    w6n_xstage_s<4>(v0, v1, v2, v3, v4, v5, v6, v7, lig);
    const float nrm = rsqrtf((float)kWht6Group);
    v0 *= nrm; v1 *= nrm; v2 *= nrm; v3 *= nrm;
    v4 *= nrm; v5 *= nrm; v6 *= nrm; v7 *= nrm;
}

template <int TSLOT, int I>
__device__ __forceinline__ void w6n_pack_sym(
    unsigned int sym, uint32_t& a0, uint32_t& a1, uint32_t& a2) {
    constexpr int bit = (TSLOT * kWht6Epl + I) * kWht6Bits;
    constexpr int wi  = bit >> 5;
    constexpr int bo  = bit & 31;
    if constexpr (wi == 0) {
        a0 |= sym << bo;
        if constexpr (bo + kWht6Bits > 32) a1 |= sym >> (32 - bo);
    } else if constexpr (wi == 1) {
        a1 |= sym << bo;
        if constexpr (bo + kWht6Bits > 32) a2 |= sym >> (32 - bo);
    } else {
        a2 |= sym << bo;
    }
}

template <int TSLOT, int I>
__device__ __forceinline__ unsigned int w6n_extract_sym(
    uint32_t pk0, uint32_t pk1, uint32_t pk2) {
    constexpr int bit = (TSLOT * kWht6Epl + I) * kWht6Bits;
    constexpr int wi  = bit >> 5;
    constexpr int bo  = bit & 31;
    unsigned int ps = 0u;
    if constexpr (wi == 0) {
        ps = pk0 >> bo;
        if constexpr (bo + kWht6Bits > 32) ps |= pk1 << (32 - bo);
    } else if constexpr (wi == 1) {
        ps = pk1 >> bo;
        if constexpr (bo + kWht6Bits > 32) ps |= pk2 << (32 - bo);
    } else {
        ps = pk2 >> bo;
    }
    return ps & ((1u << kWht6Bits) - 1u);
}

template <int TSLOT>
__device__ __forceinline__ uint16_t w6n_quant_wht_row_s(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7,
    bool write_sc, int g, int lig, uint16_t* sc_out,
    uint32_t& a0, uint32_t& a1, uint32_t& a2) {
    float a = fmaxf(0.0f, fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                                fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))));
    a = fmaxf(a, r4d_xor_lane<1>(a));
    a = fmaxf(a, r4d_xor_lane<2>(a));
    a = fmaxf(a, r4d_xor_lane<4>(a));
    constexpr int qmin = -(1 << (kWht6Bits - 1));
    constexpr int qmax = (1 << (kWht6Bits - 1)) - 1;
    float sc = (a > 0.0f) ? w6n_bf16_round_scale(a * (1.0f / (float)qmax)) : 1.0f;
    if (!(sc > 0.0f)) sc = 1.0f;
    const uint16_t sc16 = (uint16_t)(__float_as_uint(sc) >> 16);
    if (write_sc && lig == 0) sc_out[g] = sc16;
    const float inv = 1.0f / sc;
    w6n_pack_sym<TSLOT, 0>((unsigned int)(min(max((int)rintf(v0 * inv), qmin), qmax) - qmin), a0, a1, a2);
    w6n_pack_sym<TSLOT, 1>((unsigned int)(min(max((int)rintf(v1 * inv), qmin), qmax) - qmin), a0, a1, a2);
    w6n_pack_sym<TSLOT, 2>((unsigned int)(min(max((int)rintf(v2 * inv), qmin), qmax) - qmin), a0, a1, a2);
    w6n_pack_sym<TSLOT, 3>((unsigned int)(min(max((int)rintf(v3 * inv), qmin), qmax) - qmin), a0, a1, a2);
    w6n_pack_sym<TSLOT, 4>((unsigned int)(min(max((int)rintf(v4 * inv), qmin), qmax) - qmin), a0, a1, a2);
    w6n_pack_sym<TSLOT, 5>((unsigned int)(min(max((int)rintf(v5 * inv), qmin), qmax) - qmin), a0, a1, a2);
    w6n_pack_sym<TSLOT, 6>((unsigned int)(min(max((int)rintf(v6 * inv), qmin), qmax) - qmin), a0, a1, a2);
    w6n_pack_sym<TSLOT, 7>((unsigned int)(min(max((int)rintf(v7 * inv), qmin), qmax) - qmin), a0, a1, a2);
    return sc16;
}

template <int TSLOT>
__device__ __forceinline__ void w6n_quant_pack_bf16_row_s(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    bool live_row, int g, int lig,
    uint16_t* sc_out, uint32_t& a0, uint32_t& a1, uint32_t& a2) {
    float v0 = w6n_bf_f32((uint16_t)w0);
    float v1 = w6n_bf_f32((uint16_t)(w0 >> 16));
    float v2 = w6n_bf_f32((uint16_t)w1);
    float v3 = w6n_bf_f32((uint16_t)(w1 >> 16));
    float v4 = w6n_bf_f32((uint16_t)w2);
    float v5 = w6n_bf_f32((uint16_t)(w2 >> 16));
    float v6 = w6n_bf_f32((uint16_t)w3);
    float v7 = w6n_bf_f32((uint16_t)(w3 >> 16));
    w6n_wht64_s(v0, v1, v2, v3, v4, v5, v6, v7, lig);
    (void)w6n_quant_wht_row_s<TSLOT>(v0, v1, v2, v3, v4, v5, v6, v7,
                                     live_row, g, lig, sc_out, a0, a1, a2);
}

template <int TSLOT>
__device__ __forceinline__ void w6n_unpack_accum_s(
    uint32_t pk0, uint32_t pk1, uint32_t pk2, float psc,
    float& a0, float& a1, float& a2, float& a3,
    float& a4, float& a5, float& a6, float& a7) {
#pragma clang fp contract(off)
    constexpr int qmin = -(1 << (kWht6Bits - 1));
    a0 += (float)((int)w6n_extract_sym<TSLOT, 0>(pk0, pk1, pk2) + qmin) * psc;
    a1 += (float)((int)w6n_extract_sym<TSLOT, 1>(pk0, pk1, pk2) + qmin) * psc;
    a2 += (float)((int)w6n_extract_sym<TSLOT, 2>(pk0, pk1, pk2) + qmin) * psc;
    a3 += (float)((int)w6n_extract_sym<TSLOT, 3>(pk0, pk1, pk2) + qmin) * psc;
    a4 += (float)((int)w6n_extract_sym<TSLOT, 4>(pk0, pk1, pk2) + qmin) * psc;
    a5 += (float)((int)w6n_extract_sym<TSLOT, 5>(pk0, pk1, pk2) + qmin) * psc;
    a6 += (float)((int)w6n_extract_sym<TSLOT, 6>(pk0, pk1, pk2) + qmin) * psc;
    a7 += (float)((int)w6n_extract_sym<TSLOT, 7>(pk0, pk1, pk2) + qmin) * psc;
}

template <int TSLOT>
__device__ __forceinline__ void w6n_unpack_inv_bf16_s(
    uint32_t pk0, uint32_t pk1, uint32_t pk2, float psc, int lig,
    float& v0, float& v1, float& v2, float& v3,
    float& v4, float& v5, float& v6, float& v7) {
#pragma clang fp contract(off)
    constexpr int qmin = -(1 << (kWht6Bits - 1));
    v0 = (float)((int)w6n_extract_sym<TSLOT, 0>(pk0, pk1, pk2) + qmin) * psc;
    v1 = (float)((int)w6n_extract_sym<TSLOT, 1>(pk0, pk1, pk2) + qmin) * psc;
    v2 = (float)((int)w6n_extract_sym<TSLOT, 2>(pk0, pk1, pk2) + qmin) * psc;
    v3 = (float)((int)w6n_extract_sym<TSLOT, 3>(pk0, pk1, pk2) + qmin) * psc;
    v4 = (float)((int)w6n_extract_sym<TSLOT, 4>(pk0, pk1, pk2) + qmin) * psc;
    v5 = (float)((int)w6n_extract_sym<TSLOT, 5>(pk0, pk1, pk2) + qmin) * psc;
    v6 = (float)((int)w6n_extract_sym<TSLOT, 6>(pk0, pk1, pk2) + qmin) * psc;
    v7 = (float)((int)w6n_extract_sym<TSLOT, 7>(pk0, pk1, pk2) + qmin) * psc;
    w6n_wht64_s(v0, v1, v2, v3, v4, v5, v6, v7, lig);
    v0 = w6n_rnd_bf16(v0); v1 = w6n_rnd_bf16(v1);
    v2 = w6n_rnd_bf16(v2); v3 = w6n_rnd_bf16(v3);
    v4 = w6n_rnd_bf16(v4); v5 = w6n_rnd_bf16(v5);
    v6 = w6n_rnd_bf16(v6); v7 = w6n_rnd_bf16(v7);
}

template <int MASK>
__device__ __forceinline__ void w6n_fwht_xstage8(
    float& v0, float& v1, float& v2, float& v3,
    float& v4, float& v5, float& v6, float& v7, int lane) {
    const unsigned int sm = (lane & MASK) ? 0x80000000u : 0u;
    v0 = __int_as_float(__float_as_int(v0) ^ sm) + r4d_xor_lane<MASK>(v0);
    v1 = __int_as_float(__float_as_int(v1) ^ sm) + r4d_xor_lane<MASK>(v1);
    v2 = __int_as_float(__float_as_int(v2) ^ sm) + r4d_xor_lane<MASK>(v2);
    v3 = __int_as_float(__float_as_int(v3) ^ sm) + r4d_xor_lane<MASK>(v3);
    v4 = __int_as_float(__float_as_int(v4) ^ sm) + r4d_xor_lane<MASK>(v4);
    v5 = __int_as_float(__float_as_int(v5) ^ sm) + r4d_xor_lane<MASK>(v5);
    v6 = __int_as_float(__float_as_int(v6) ^ sm) + r4d_xor_lane<MASK>(v6);
    v7 = __int_as_float(__float_as_int(v7) ^ sm) + r4d_xor_lane<MASK>(v7);
}

__device__ __forceinline__ void w6n_fwht128_8_s(
    float& v0, float& v1, float& v2, float& v3,
    float& v4, float& v5, float& v6, float& v7, int lane) {
    float a, b;
    a = v0; b = v1; v0 = a + b; v1 = a - b;
    a = v2; b = v3; v2 = a + b; v3 = a - b;
    a = v4; b = v5; v4 = a + b; v5 = a - b;
    a = v6; b = v7; v6 = a + b; v7 = a - b;
    a = v0; b = v2; v0 = a + b; v2 = a - b;
    a = v1; b = v3; v1 = a + b; v3 = a - b;
    a = v4; b = v6; v4 = a + b; v6 = a - b;
    a = v5; b = v7; v5 = a + b; v7 = a - b;
    a = v0; b = v4; v0 = a + b; v4 = a - b;
    a = v1; b = v5; v1 = a + b; v5 = a - b;
    a = v2; b = v6; v2 = a + b; v6 = a - b;
    a = v3; b = v7; v3 = a + b; v7 = a - b;
    w6n_fwht_xstage8<1>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
    w6n_fwht_xstage8<2>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
    w6n_fwht_xstage8<4>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
    w6n_fwht_xstage8<8>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
}

template <int SUB>
__device__ __forceinline__ void w6n_emit_port_g_s(
    float r0, float r1, float r2, float r3,
    float r4, float r5, float r6, float r7,
    float rs, float4 g0, float4 g1,
    int8_t* __restrict__ q8, float* __restrict__ s8, uint16_t* __restrict__ xo,
    uint32_t row, uint32_t c0, int sub_wave, int lane,
    int64_t q_ld, int64_t sc_ld, int64_t x_ld) {
    const uint16_t ob0 = w6n_rne_bf16((r0 * rs) * g0.x);
    const uint16_t ob1 = w6n_rne_bf16((r1 * rs) * g0.y);
    const uint16_t ob2 = w6n_rne_bf16((r2 * rs) * g0.z);
    const uint16_t ob3 = w6n_rne_bf16((r3 * rs) * g0.w);
    const uint16_t ob4 = w6n_rne_bf16((r4 * rs) * g1.x);
    const uint16_t ob5 = w6n_rne_bf16((r5 * rs) * g1.y);
    const uint16_t ob6 = w6n_rne_bf16((r6 * rs) * g1.z);
    const uint16_t ob7 = w6n_rne_bf16((r7 * rs) * g1.w);
    if (xo) {
        *(uint4*)(xo + (int64_t)row * x_ld + c0) = make_uint4(
            (uint32_t)ob0 | ((uint32_t)ob1 << 16),
            (uint32_t)ob2 | ((uint32_t)ob3 << 16),
            (uint32_t)ob4 | ((uint32_t)ob5 << 16),
            (uint32_t)ob6 | ((uint32_t)ob7 << 16));
    }
    float v0 = w6n_bf_f32(ob0), v1 = w6n_bf_f32(ob1);
    float v2 = w6n_bf_f32(ob2), v3 = w6n_bf_f32(ob3);
    float v4 = w6n_bf_f32(ob4), v5 = w6n_bf_f32(ob5);
    float v6 = w6n_bf_f32(ob6), v7 = w6n_bf_f32(ob7);
    w6n_fwht128_8_s(v0, v1, v2, v3, v4, v5, v6, v7, lane);
    float mx = fmaxf(0.0f, fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                                 fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))));
    mx = (SUB == 2) ? r4d_wave_max(mx) : r4d_xor_max<16>(mx);
    const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
    const float inv = 1.0f / sc;
    if constexpr (SUB == 2) {
        if (lane == 0) s8[(int64_t)row * sc_ld + sub_wave] = sc;
    } else {
        if ((lane & 15) == 0) s8[(int64_t)row * sc_ld + sub_wave * 2 + (lane >> 4)] = sc;
    }
    const uint32_t pk0 = q8_pack4<true>(v0, v1, v2, v3, inv);
    const uint32_t pk1 = q8_pack4<true>(v4, v5, v6, v7, inv);
    *(uint2*)(q8 + (int64_t)row * q_ld + c0) = make_uint2(pk0, pk1);
}

template <int SUB>
__device__ __forceinline__ void w6n_emit_port_g(
    const float (&rd)[8], float rs, float4 g0, float4 g1,
    int8_t* __restrict__ q8, float* __restrict__ s8, uint16_t* __restrict__ xo,
    uint32_t row, uint32_t c0, int sub_wave, int lane,
    int64_t q_ld, int64_t sc_ld, int64_t x_ld) {
    w6n_emit_port_g_s<SUB>(rd[0], rd[1], rd[2], rd[3], rd[4], rd[5], rd[6], rd[7],
                           rs, g0, g1, q8, s8, xo, row, c0, sub_wave, lane, q_ld, sc_ld, x_ld);
}

__device__ __forceinline__ void w6n_add_u2_if_post(
    float (&uv)[8], const uint16_t* u2, uint32_t row, uint32_t c0, int64_t u2_ld, int reduce_u2) {
    if (!u2 || reduce_u2) return;
    const uint4 u2v = *(const uint4*)(u2 + (int64_t)row * u2_ld + c0);
    const uint32_t wb[4] = { u2v.x, u2v.y, u2v.z, u2v.w };
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uv[2 * q]     = w6n_rnd_bf16(uv[2 * q]     + w6n_bf_f32((uint16_t)wb[q]));
        uv[2 * q + 1] = w6n_rnd_bf16(uv[2 * q + 1] + w6n_bf_f32((uint16_t)(wb[q] >> 16)));
    }
}

template <int N_DIM>
__device__ __forceinline__ void w6n_push_shard(
    const uint16_t* u, const uint16_t* u2, int64_t u_ld, int64_t u2_ld, int reduce_u2,
    uint32_t row_base, uint32_t dn, uint32_t rp0, uint32_t rp1,
    int wave, int lane, int lig, int gw,
    uint32_t* dst_pay, uint16_t* dst_sc) {
    constexpr int kGrpRow = N_DIM / kWht6Group;
    constexpr int kSub    = w6n_sub_per_wave(N_DIM);
    constexpr int kSub256 = N_DIM / 256;
    for (uint32_t rp = rp0; rp < rp1; ++rp) {
        const uint32_t lr0 = rp * 2u;
        const uint32_t lr1 = lr0 + 1u;
        const bool has1 = (lr1 < dn);
#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) {
            const int sw = wave * kSub + sub;
            const uint32_t c0 = (uint32_t)sw * 256u + (uint32_t)lane * 8u;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u;

            const uint4 uv0 = *(const uint4*)(u + (int64_t)(row_base + lr0) * u_ld + c0);
            uint32_t u0_0 = uv0.x, u0_1 = uv0.y, u0_2 = uv0.z, u0_3 = uv0.w;
            if (u2 && reduce_u2)
                w6n_fold2_bf16_s(u0_0, u0_1, u0_2, u0_3,
                                 *(const uint4*)(u2 + (int64_t)(row_base + lr0) * u2_ld + c0));
            const int g0 = (int)(lr0 * (uint32_t)kGrpRow + (uint32_t)(sw * kWht6Gpw + gw));
            w6n_quant_pack_bf16_row_s<0>(u0_0, u0_1, u0_2, u0_3, true, g0, lig, dst_sc, a0, a1, a2);

            uint32_t u1_0 = 0u, u1_1 = 0u, u1_2 = 0u, u1_3 = 0u;
            if (has1) {
                const uint4 uv1 = *(const uint4*)(u + (int64_t)(row_base + lr1) * u_ld + c0);
                u1_0 = uv1.x; u1_1 = uv1.y; u1_2 = uv1.z; u1_3 = uv1.w;
                if (u2 && reduce_u2)
                    w6n_fold2_bf16_s(u1_0, u1_1, u1_2, u1_3,
                                     *(const uint4*)(u2 + (int64_t)(row_base + lr1) * u2_ld + c0));
            }
            const int g1 = has1 ? (int)(lr1 * (uint32_t)kGrpRow + (uint32_t)(sw * kWht6Gpw + gw)) : 0;
            w6n_quant_pack_bf16_row_s<1>(u1_0, u1_1, u1_2, u1_3, has1, g1, lig, dst_sc, a0, a1, a2);

            const int64_t pbase = ((int64_t)rp * kSub256 + sw) * 96L + lane;
            dst_pay[pbase + 0L]  = a0;
            dst_pay[pbase + 32L] = a1;
            dst_pay[pbase + 64L] = a2;
        }
    }
}

template <class T>
__device__ __forceinline__ const T* w6n_karg_reload() {
    const auto* p4 = __builtin_amdgcn_kernarg_segment_ptr();
    asm volatile("" : "+s"(p4));
    return (const T*)p4;
}

struct W6NrankKargs {
    const uint16_t* u;
    const uint16_t* u2;
    const void*     wl;
    const void*     rl;
    uint16_t*       S;
    const void*     r1_l;
    const float*    w1_g;
    const void*     r2_l;
    const float*    w2_g;
    int8_t*         q8_1;
    float*          s8_1;
    uint16_t*       x_1;
    int8_t*         q8_2;
    float*          s8_2;
    uint16_t*       x_2;
    const W6PeerTab* ptab;
    char*           my_scratch;
    char*           loc_pack;
    unsigned int*   my_flags;
    unsigned int*   seq_ctrs;
    long long*      link_gate;
    unsigned int*   gate_ctr;
    uint32_t        M;
    int             ns;
    int             use_nt_s;
    uint32_t        max_chunk_rows;
    uint32_t        u_ld, u2_ld, s_ld;
    uint32_t        q1_ld, sc1_ld, x1_ld;
    uint32_t        q2_ld, sc2_ld, x2_ld;
    int             w_bf16, r_bf16, r1_bf16, r2_bf16;
    uint32_t        w_st, r_st, r1_st, r2_st;
    float           mf, eps;
    int             reduce_u2;
    uint32_t        slot_bytes, loc_slot_bytes;
    unsigned int    nbw;
    int             rank;
    uint32_t        pieces;
    uint32_t        _pad;
};
static_assert(sizeof(W6NrankKargs) == 296 && (sizeof(W6NrankKargs) % 8) == 0,
              "W6NrankKargs tail padding must be explicit");
static_assert(sizeof(W6NrankKargs) < 992, "W6NrankKargs exceeds RAD_CHAIN_KARG_OFF");

/* Shared 2-shot WHT6 kernel for 1-port / 2-port read or final readout (READOUT=true),
 * parameterized over N_DIM in {3072, 5632}, WS in {4, 8}, and CH (r4dchain / R4dUnchained).
 * Uses 12 waves (384 threads, kSub=1) for N_DIM=3072 and 11 waves (352 threads, kSub=2) for
 * N_DIM=5632 so 2 blocks/WGP fill all 64 CUs. Supports ring peer order and 2/4-piece pipelining. */
template <int N_DIM, int WS, int PORTS, int SUB, int FIXED_NS, bool READOUT, class CH>
__global__ __launch_bounds__(w6n_trunk_thr(N_DIM)) __attribute__((amdgpu_waves_per_eu(8)))
void ar_nrank_wres_write_read_wht6_kernel(W6NrankKargs a0) {
    static_assert(N_DIM == 3072 || N_DIM == 5632, "N_DIM must be 3072 or 5632");
    constexpr int  kGrpRow  = N_DIM / kWht6Group;
    constexpr int  kSub     = w6n_sub_per_wave(N_DIM);
    constexpr int  kWaves   = w6n_trunk_waves(N_DIM);
    constexpr int  kSub256  = N_DIM / 256;
    constexpr int64_t kPairPay = w6n_pair_pay_bytes(N_DIM);
    constexpr int64_t kPairSc  = w6n_pair_sc_bytes(N_DIM);

    if constexpr (CH::on) r4d_chain_wait();
    w6n_link_wake<WS>(a0.ptab);

    __shared__ unsigned int s_seq, s_slot;
    __shared__ long long    s_gword;
    __shared__ float s_beta[kMaxStreams], s_gamma[kMaxStreams];
    __shared__ float s_f1[kMaxStreams], s_f2[kMaxStreams];
    __shared__ float s_ss1[2][kWaves];
    __shared__ float s_ss2[2][kWaves];

    const uint32_t bk   = blockIdx.x;
    const uint32_t nb   = gridDim.x;
    const uint32_t tid  = threadIdx.x;
    if (tid == 0u) s_gword = w6n_link_word(a0.link_gate, 0u);
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);
    const int      lig  = lane & (kWht6Lpg - 1);
    const int      gw   = lane >> 3;

    if (tid < (uint32_t)a0.ns) {
        s_beta[tid]  = w6n_rnd_bf16(2.0f * w6n_sigm_f32(w6n_coef_f32(a0.wl, a0.w_bf16, (int64_t)a0.w_st, (int)tid)));
        const float fg = a0.mf * w6n_sigm_f32(-w6n_coef_f32(a0.rl, a0.r_bf16, (int64_t)a0.r_st, (int)tid));
        s_gamma[tid] = w6n_rnd_bf16(1.0f - fg);
        s_f1[tid]    = w6n_rnd_bf16(w6n_sigm_f32(w6n_coef_f32(a0.r1_l, a0.r1_bf16, (int64_t)a0.r1_st, (int)tid)));
        if constexpr (!READOUT && PORTS == 2)
            s_f2[tid] = w6n_rnd_bf16(w6n_sigm_f32(w6n_coef_f32(a0.r2_l, a0.r2_bf16, (int64_t)a0.r2_st, (int)tid)));
    }

    uint32_t par = 0u;
    auto process_row = [&](uint32_t row, float (&uv_sub)[kSub][8]) {
        const W6NrankKargs* const kr = w6n_karg_reload<W6NrankKargs>();
        uint16_t* const srow = kr->S + (int64_t)row * (int64_t)kr->s_ld;
        const int use_nt = kr->use_nt_s;

        float rd1[kSub][8];
        float rd2[(!READOUT && PORTS == 2) ? kSub : 1][8];
        float ss1 = 0.0f, ss2 = 0.0f;

#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) {
            const int sw = wave * kSub + sub;
            const uint32_t c0 = (uint32_t)sw * 256u + (uint32_t)lane * 8u;
            w6n_add_u2_if_post(uv_sub[sub], kr->u2, row, c0, (int64_t)kr->u2_ld, kr->reduce_u2);

            float a1[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            float a2[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

            auto step_stream = [&](int s) {
                uint16_t* const sp = srow + (int64_t)s * N_DIM + c0;
                const r4d_u32x4 sw4 = w6n_load_u4(sp, use_nt);
                const float gm = s_gamma[s], bt = s_beta[s], f1 = s_f1[s];
                const float f2 = (!READOUT && PORTS == 2) ? s_f2[s] : 0.0f;
                r4d_u32x4 out;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float k0 = w6n_rnd_bf16(w6n_bf_f32((uint16_t)sw4[q]) * gm);
                    const float k1 = w6n_rnd_bf16(w6n_bf_f32((uint16_t)(sw4[q] >> 16)) * gm);
                    const uint16_t h0 = w6n_rne_bf16(k0 + uv_sub[sub][2 * q] * bt);
                    const uint16_t h1 = w6n_rne_bf16(k1 + uv_sub[sub][2 * q + 1] * bt);
                    out[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                    const float sv0 = w6n_bf_f32(h0), sv1 = w6n_bf_f32(h1);
                    a1[2 * q]     += f1 * sv0;
                    a1[2 * q + 1] += f1 * sv1;
                    if constexpr (!READOUT && PORTS == 2) {
                        a2[2 * q]     += f2 * sv0;
                        a2[2 * q + 1] += f2 * sv1;
                    }
                }
                w6n_store_u4(sp, out, use_nt);
            };

            if constexpr (FIXED_NS > 0) {
#pragma unroll
                for (int s = 0; s < FIXED_NS; ++s) step_stream(s);
            } else {
                for (int s = 0; s < kr->ns; ++s) step_stream(s);
            }

#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v1 = w6n_rnd_bf16(a1[j]);
                rd1[sub][j] = v1;
                ss1 = fmaf(v1, v1, ss1);
                if constexpr (!READOUT && PORTS == 2) {
                    const float v2 = w6n_rnd_bf16(a2[j]);
                    rd2[sub][j] = v2;
                    ss2 = fmaf(v2, v2, ss2);
                }
            }
        }

        ss1 = w6n_wave_sum_f(ss1);
        if constexpr (!READOUT && PORTS == 2) ss2 = w6n_wave_sum_f(ss2);
        if (lane == 0) {
            s_ss1[par][wave] = ss1;
            if constexpr (!READOUT && PORTS == 2) s_ss2[par][wave] = ss2;
        }
        lds_barrier();

        const W6NrankKargs* const ke = w6n_karg_reload<W6NrankKargs>();
        float t1 = 0.0f, t2 = 0.0f;
#pragma unroll
        for (int w = 0; w < kWaves; ++w) {
            t1 += s_ss1[par][w];
            if constexpr (!READOUT && PORTS == 2) t2 += s_ss2[par][w];
        }
        const float rs1 = rsqrtf(t1 * (1.0f / (float)N_DIM) + ke->eps);
        const float rs2 = (!READOUT && PORTS == 2) ? rsqrtf(t2 * (1.0f / (float)N_DIM) + ke->eps) : 0.0f;
#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) {
            const int sw = wave * kSub + sub;
            const uint32_t c0 = (uint32_t)sw * 256u + (uint32_t)lane * 8u;
            const float4 g1_0 = *(const float4*)(ke->w1_g + c0);
            const float4 g1_1 = *(const float4*)(ke->w1_g + c0 + 4u);
            if constexpr (READOUT) {
                const float gw_v[8] = { g1_0.x, g1_0.y, g1_0.z, g1_0.w, g1_1.x, g1_1.y, g1_1.z, g1_1.w };
                uint16_t ob[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) ob[j] = w6n_rne_bf16((rd1[sub][j] * rs1) * gw_v[j]);
                *(uint4*)(ke->x_1 + (int64_t)row * (int64_t)ke->x1_ld + c0) = make_uint4(
                    (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
                    (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
                    (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
                    (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
            } else {
                w6n_emit_port_g<SUB>(rd1[sub], rs1, g1_0, g1_1, ke->q8_1, ke->s8_1, ke->x_1,
                                     row, c0, sw, lane,
                                     (int64_t)ke->q1_ld, (int64_t)ke->sc1_ld, (int64_t)ke->x1_ld);
                if constexpr (PORTS == 2) {
                    const float4 g2_0 = *(const float4*)(ke->w2_g + c0);
                    const float4 g2_1 = *(const float4*)(ke->w2_g + c0 + 4u);
                    w6n_emit_port_g<SUB>(rd2[sub], rs2, g2_0, g2_1, ke->q8_2, ke->s8_2, ke->x_2,
                                         row, c0, sw, lane,
                                         (int64_t)ke->q2_ld, (int64_t)ke->sc2_ld, (int64_t)ke->x2_ld);
                }
            }
        }
        par ^= 1u;
    };

    const uint32_t M_tot = a0.M;
    const uint32_t chunk_step = a0.max_chunk_rows;
    const uint32_t pieces = a0.pieces;
    for (uint32_t c_base = 0u; c_base < M_tot; c_base += chunk_step) {
        const W6NrankKargs* const kp1 = w6n_karg_reload<W6NrankKargs>();
        const uint32_t C       = min(chunk_step, M_tot - c_base);
        const uint32_t max_dn  = (C + (uint32_t)WS - 1u) / (uint32_t)WS;
        const uint32_t s_pairs = (max_dn + 1u) >> 1;
        const int64_t p1_sc_off   = (int64_t)s_pairs * kPairPay;
        const int64_t p2_off      = p1_sc_off + (int64_t)s_pairs * kPairSc;
        const int64_t p2_sc_off   = p2_off + p1_sc_off;

        w6n_seq_take_n(kp1->seq_ctrs, kp1->nbw, pieces + 1u, s_seq, s_slot);
        const unsigned int sq0 = s_seq;
        const size_t slot      = (size_t)s_slot;
        const size_t peer_byte_off = (slot * (size_t)WS + (size_t)kp1->rank) * (size_t)kp1->slot_bytes;
        char* const loc_base       = kp1->loc_pack + slot * (size_t)kp1->loc_slot_bytes;

        uint32_t my_r0 = 0u, my_dn = 0u;
        w6n_row_slice(C, WS, kp1->rank, my_r0, my_dn);
        const uint32_t my_np  = (my_dn + 1u) >> 1;
        const uint32_t my_rp0 = (uint32_t)(((uint64_t)bk * my_np) / nb);
        const uint32_t my_rp1 = (uint32_t)(((uint64_t)(bk + 1u) * my_np) / nb);

        auto piece_slice = [&](uint32_t rp0, uint32_t rp1, uint32_t j,
                               uint32_t& j0, uint32_t& j1) {
            if (pieces <= 1u) { j0 = rp0; j1 = rp1; return; }
            const uint32_t len = rp1 - rp0;
            j0 = rp0 + (uint32_t)(((uint64_t)j * len) / pieces);
            j1 = rp0 + (uint32_t)(((uint64_t)(j + 1u) * len) / pieces);
        };

        /* Phase 1: Reduce-Scatter WHT6-encoded row shards in ring peer order. */
        auto push1 = [&](uint32_t j) {
            const W6NrankKargs* const kp = w6n_karg_reload<W6NrankKargs>();
            uint32_t j0 = 0u, j1 = 0u;
            piece_slice(my_rp0, my_rp1, j, j0, j1);
            if (j0 < j1) {
                w6n_push_shard<N_DIM>(kp->u, kp->u2, (int64_t)kp->u_ld, (int64_t)kp->u2_ld, kp->reduce_u2,
                                      c_base + my_r0, my_dn, j0, j1,
                                      wave, lane, lig, gw,
                                      reinterpret_cast<uint32_t*>(loc_base),
                                      reinterpret_cast<uint16_t*>(loc_base + p1_sc_off));
            }
#pragma unroll 1
            for (int p = 0; p < WS - 1; ++p) {
                const int p_idx = (p + kp->rank) % (WS - 1);
                const int dst_r = kp->ptab->rank[p_idx];
                uint32_t d_r0 = 0u, d_dn = 0u;
                w6n_row_slice(C, WS, dst_r, d_r0, d_dn);
                const uint32_t d_np  = (d_dn + 1u) >> 1;
                const uint32_t d_rp0 = (uint32_t)(((uint64_t)bk * d_np) / nb);
                const uint32_t d_rp1 = (uint32_t)(((uint64_t)(bk + 1u) * d_np) / nb);
                uint32_t dj0 = 0u, dj1 = 0u;
                piece_slice(d_rp0, d_rp1, j, dj0, dj1);
                if (dj0 < dj1) {
                    char* const dst_base = reinterpret_cast<char*>(kp->ptab->scratch[p_idx]) + peer_byte_off;
                    w6n_push_shard<N_DIM>(kp->u, kp->u2, (int64_t)kp->u_ld, (int64_t)kp->u2_ld, kp->reduce_u2,
                                          c_base + d_r0, d_dn, dj0, dj1,
                                          wave, lane, lig, gw,
                                          reinterpret_cast<uint32_t*>(dst_base),
                                          reinterpret_cast<uint16_t*>(dst_base + p1_sc_off));
                }
            }
        };

        /* Phase 2: Sum WS WHT64-domain shards in ascending rank order, re-quant in WHT64 domain,
         * broadcast to all WS-1 peers in ring order, and overlap own rows' wres_write + read. */
        auto reduce2 = [&](uint32_t j) {
            uint32_t j0 = 0u, j1 = 0u;
            piece_slice(my_rp0, my_rp1, j, j0, j1);
            for (uint32_t rp = j0; rp < j1; ++rp) {
                const W6NrankKargs* const kp2 = w6n_karg_reload<W6NrankKargs>();
                const size_t sb2  = (size_t)kp2->slot_bytes;
                const size_t pbo2 = (slot * (size_t)WS + (size_t)kp2->rank) * sb2;
                char* const msb2  = kp2->my_scratch + slot * (size_t)WS * sb2;
                char* const lb2   = kp2->loc_pack   + slot * (size_t)kp2->loc_slot_bytes;

                const uint32_t lr0 = rp * 2u;
                const uint32_t lr1 = lr0 + 1u;
                const bool has1 = (lr1 < my_dn);

                uint32_t p2_0[kSub], p2_1[kSub], p2_2[kSub];
                uint16_t sc16_0[kSub], sc16_1[kSub];
#pragma unroll
                for (int sub = 0; sub < kSub; ++sub) {
                    const int sw = wave * kSub + sub;
                    const int64_t pbase = ((int64_t)rp * kSub256 + sw) * 96L + lane;
                    const int g0 = (int)(lr0 * (uint32_t)kGrpRow + (uint32_t)(sw * kWht6Gpw + gw));
                    const int g1 = has1 ? (int)(lr1 * (uint32_t)kGrpRow + (uint32_t)(sw * kWht6Gpw + gw)) : 0;

                    float a0_0 = 0.f, a0_1 = 0.f, a0_2 = 0.f, a0_3 = 0.f;
                    float a0_4 = 0.f, a0_5 = 0.f, a0_6 = 0.f, a0_7 = 0.f;
                    float a1_0 = 0.f, a1_1 = 0.f, a1_2 = 0.f, a1_3 = 0.f;
                    float a1_4 = 0.f, a1_5 = 0.f, a1_6 = 0.f, a1_7 = 0.f;
#pragma unroll 1
                    for (int r = 0; r < WS; ++r) {
                        const char* const sbase = (r == kp2->rank) ? lb2 : (msb2 + (size_t)r * sb2);
                        const uint32_t* const spay = reinterpret_cast<const uint32_t*>(sbase);
                        const uint16_t* const ssc  = reinterpret_cast<const uint16_t*>(sbase + p1_sc_off);
                        const uint32_t pk0 = spay[pbase + 0L];
                        const uint32_t pk1 = spay[pbase + 32L];
                        const uint32_t pk2 = spay[pbase + 64L];
                        w6n_unpack_accum_s<0>(pk0, pk1, pk2, __uint_as_float((uint32_t)ssc[g0] << 16),
                                              a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7);
                        if (has1) {
                            w6n_unpack_accum_s<1>(pk0, pk1, pk2, __uint_as_float((uint32_t)ssc[g1] << 16),
                                                  a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7);
                        }
                    }

                    p2_0[sub] = 0u; p2_1[sub] = 0u; p2_2[sub] = 0u;
                    sc16_0[sub] = w6n_quant_wht_row_s<0>(
                        a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7,
                        false, g0, lig, nullptr, p2_0[sub], p2_1[sub], p2_2[sub]);
                    sc16_1[sub] = 0u;
                    if (has1) {
                        sc16_1[sub] = w6n_quant_wht_row_s<1>(
                            a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7,
                            false, g1, lig, nullptr, p2_0[sub], p2_1[sub], p2_2[sub]);
                    }
                }

#pragma unroll 1
                for (int p = 0; p < WS - 1; ++p) {
                    const int p_idx = (p + kp2->rank) % (WS - 1);
                    char* const dst_base = reinterpret_cast<char*>(kp2->ptab->scratch[p_idx]) + pbo2;
                    uint32_t* const dpay = reinterpret_cast<uint32_t*>(dst_base + p2_off);
                    uint16_t* const dsc  = reinterpret_cast<uint16_t*>(dst_base + p2_sc_off);
#pragma unroll
                    for (int sub = 0; sub < kSub; ++sub) {
                        const int sw = wave * kSub + sub;
                        const int64_t pbase = ((int64_t)rp * kSub256 + sw) * 96L + lane;
                        const int g0 = (int)(lr0 * (uint32_t)kGrpRow + (uint32_t)(sw * kWht6Gpw + gw));
                        const int g1 = has1 ? (int)(lr1 * (uint32_t)kGrpRow + (uint32_t)(sw * kWht6Gpw + gw)) : 0;
                        dpay[pbase + 0L]  = p2_0[sub];
                        dpay[pbase + 32L] = p2_1[sub];
                        dpay[pbase + 64L] = p2_2[sub];
                        if (lig == 0) {
                            dsc[g0] = sc16_0[sub];
                            if (has1) dsc[g1] = sc16_1[sub];
                        }
                    }
                }

                /* Overlap own rows' inverse WHT64 + wres_write + read with Phase-2 PCIe drain. */
                float u_sub[kSub][8];
#pragma unroll
                for (int sub = 0; sub < kSub; ++sub) {
                    w6n_unpack_inv_bf16_s<0>(
                        p2_0[sub], p2_1[sub], p2_2[sub], __uint_as_float((uint32_t)sc16_0[sub] << 16),
                        lig, u_sub[sub][0], u_sub[sub][1], u_sub[sub][2], u_sub[sub][3],
                        u_sub[sub][4], u_sub[sub][5], u_sub[sub][6], u_sub[sub][7]);
                }
                process_row(c_base + my_r0 + lr0, u_sub);
                if (has1) {
#pragma unroll
                    for (int sub = 0; sub < kSub; ++sub) {
                        w6n_unpack_inv_bf16_s<1>(
                            p2_0[sub], p2_1[sub], p2_2[sub], __uint_as_float((uint32_t)sc16_1[sub] << 16),
                            lig, u_sub[sub][0], u_sub[sub][1], u_sub[sub][2], u_sub[sub][3],
                            u_sub[sub][4], u_sub[sub][5], u_sub[sub][6], u_sub[sub][7]);
                    }
                    process_row(c_base + my_r0 + lr1, u_sub);
                }
            }
        };

        /* Phase 3: Unpack each peer's Phase-2 WHT6 packet and run wres_write + read. */
        auto assemble = [&](uint32_t j) {
#pragma unroll 1
            for (int p = 0; p < WS - 1; ++p) {
                const W6NrankKargs* const kp4 = w6n_karg_reload<W6NrankKargs>();
                const int owner = kp4->ptab->rank[p];
                uint32_t o_r0 = 0u, o_dn = 0u;
                w6n_row_slice(C, WS, owner, o_r0, o_dn);
                const uint32_t o_np  = (o_dn + 1u) >> 1;
                const uint32_t o_rp0 = (uint32_t)(((uint64_t)bk * o_np) / nb);
                const uint32_t o_rp1 = (uint32_t)(((uint64_t)(bk + 1u) * o_np) / nb);
                uint32_t oj0 = 0u, oj1 = 0u;
                piece_slice(o_rp0, o_rp1, j, oj0, oj1);
                const size_t sb4 = (size_t)kp4->slot_bytes;
                const char* const sbase = kp4->my_scratch + (slot * (size_t)WS + (size_t)owner) * sb4;
                const uint32_t* const spay = reinterpret_cast<const uint32_t*>(sbase + p2_off);
                const uint16_t* const ssc  = reinterpret_cast<const uint16_t*>(sbase + p2_sc_off);
                for (uint32_t rp = oj0; rp < oj1; ++rp) {
                    const uint32_t lr0 = rp * 2u;
                    const uint32_t lr1 = lr0 + 1u;
                    const bool has1 = (lr1 < o_dn);
                    uint32_t pk0[kSub], pk1[kSub], pk2[kSub];
                    float u_sub[kSub][8];
#pragma unroll
                    for (int sub = 0; sub < kSub; ++sub) {
                        const int sw = wave * kSub + sub;
                        const int64_t pbase = ((int64_t)rp * kSub256 + sw) * 96L + lane;
                        pk0[sub] = spay[pbase + 0L];
                        pk1[sub] = spay[pbase + 32L];
                        pk2[sub] = spay[pbase + 64L];
                        const int g0 = (int)(lr0 * (uint32_t)kGrpRow + (uint32_t)(sw * kWht6Gpw + gw));
                        w6n_unpack_inv_bf16_s<0>(
                            pk0[sub], pk1[sub], pk2[sub], __uint_as_float((uint32_t)ssc[g0] << 16),
                            lig, u_sub[sub][0], u_sub[sub][1], u_sub[sub][2], u_sub[sub][3],
                            u_sub[sub][4], u_sub[sub][5], u_sub[sub][6], u_sub[sub][7]);
                    }
                    process_row(c_base + o_r0 + lr0, u_sub);
                    if (has1) {
#pragma unroll
                        for (int sub = 0; sub < kSub; ++sub) {
                            const int sw = wave * kSub + sub;
                            const int g1 = (int)(lr1 * (uint32_t)kGrpRow + (uint32_t)(sw * kWht6Gpw + gw));
                            w6n_unpack_inv_bf16_s<1>(
                                pk0[sub], pk1[sub], pk2[sub], __uint_as_float((uint32_t)ssc[g1] << 16),
                                lig, u_sub[sub][0], u_sub[sub][1], u_sub[sub][2], u_sub[sub][3],
                                u_sub[sub][4], u_sub[sub][5], u_sub[sub][6], u_sub[sub][7]);
                        }
                        process_row(c_base + o_r0 + lr1, u_sub);
                    }
                }
            }
        };

        /* Staggered pipeline: piece j+1's Phase 1 overlaps piece j's Phase 2 in one slot. */
        push1(0u);
        w6n_handshake<WS>(kp1->ptab, kp1->my_flags, bk, kp1->rank, sq0);
        for (uint32_t j = 0u; j < pieces; ++j) {
            if (j + 1u < pieces) push1(j + 1u);
            reduce2(j);
            if (j > 0u) assemble(j - 1u);
            const W6NrankKargs* const kph = w6n_karg_reload<W6NrankKargs>();
            w6n_handshake<WS>(kph->ptab, kph->my_flags, bk, kph->rank, sq0 + 1u + j);
        }
        {
            const W6NrankKargs* const kpl = w6n_karg_reload<W6NrankKargs>();
            if (c_base + chunk_step >= M_tot)
                w6n_link_landed(kpl->link_gate, (tid == 0u) ? s_gword : 0LL, kpl->gate_ctr, nb, tid);
        }
        assemble(pieces - 1u);
        if (c_base + chunk_step < M_tot) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

int w6n_coef_ok(const RadTensor* t, int ns, int* is_bf16, int64_t* st) {
    if (!t || !t->data) return RAD_E_INVAL;
    if (t->dtype != RAD_F32 && t->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (r4d_numel(t) < ns) return RAD_E_SHAPE;
    *is_bf16 = (t->dtype == RAD_BF16);
    *st = (t->rank >= 1 && t->stride[t->rank - 1] > 0) ? (int64_t)t->stride[t->rank - 1] : 1L;
    return RAD_OK;
}

int w6n_launch_read_impl(const RadArgs* a, RadStream s, int ports) {
    NemoArNrankWht6Handles h{};
    if (r4d_nemo_ar_nrank_wht6_access(a->instance, &h) != RAD_OK) return R4D_NO(RAD_E_STATE);

    const RadTensor* tu   = r4d_opt(a, 0);
    const RadTensor* tu2  = r4d_opt(a, 1);
    const RadTensor* twl  = r4d_opt(a, 2);
    const RadTensor* trl  = r4d_opt(a, 3);
    const RadTensor* ts   = r4d_opt(a, 4);
    const RadTensor* tr1  = r4d_opt(a, 5);
    const RadTensor* tw1  = r4d_opt(a, 6);
    const RadTensor* tr2  = (ports == 2) ? r4d_opt(a, 7)  : nullptr;
    const RadTensor* tw2  = (ports == 2) ? r4d_opt(a, 8)  : nullptr;
    const RadTensor* tq1  = (ports == 2) ? r4d_opt(a, 9)  : r4d_opt(a, 7);
    const RadTensor* tc1  = (ports == 2) ? r4d_opt(a, 10) : r4d_opt(a, 8);
    const RadTensor* tx1  = (ports == 2) ? r4d_opt(a, 11) : r4d_opt(a, 9);
    const RadTensor* tq2  = (ports == 2) ? r4d_opt(a, 12) : nullptr;
    const RadTensor* tc2  = (ports == 2) ? r4d_opt(a, 13) : nullptr;
    const RadTensor* tx2  = (ports == 2) ? r4d_opt(a, 14) : nullptr;

    if (!tu || !twl || !trl || !ts || !tr1 || !tw1 || !tq1 || !tc1 ||
        !tu->data || !twl->data || !trl->data || !ts->data ||
        !tr1->data || !tw1->data || !tq1->data || !tc1->data)
        return R4D_NO(RAD_E_INVAL);
    if (ports == 2 && (!tr2 || !tw2 || !tq2 || !tc2 ||
                       !tr2->data || !tw2->data || !tq2->data || !tc2->data))
        return R4D_NO(RAD_E_INVAL);
    if (tu->dtype != RAD_BF16 || ts->dtype != RAD_BF16 || tw1->dtype != RAD_F32 ||
        tq1->dtype != RAD_I8 || tc1->dtype != RAD_F32 ||
        (tu2 && tu2->data && tu2->dtype != RAD_BF16) ||
        (tx1 && tx1->data && tx1->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    if (ports == 2 && (tw2->dtype != RAD_F32 || tq2->dtype != RAD_I8 || tc2->dtype != RAD_F32 ||
                       (tx2 && tx2->data && tx2->dtype != RAD_BF16)))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t M_t = (int64_t)tu->shape[0];
    const int64_t M   = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t n   = (int64_t)r4d_geti_or(a, "n", (int64_t)tu->shape[1]);
    const int  ns  = (int)r4d_geti_or(a, "streams", 3);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    const float mf = (float)r4d_getf(a, "max_forget", 0.1);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    const int red_u2 = (int)(r4d_geti_or(a, "reduce_u2", 0) != 0);

    if (M < 1 || M > 65535 || (n != 3072 && n != 5632) || ns < 1 || ns > kMaxStreams ||
        (grp != 128 && grp != 256))
        return R4D_NO(RAD_E_SHAPE);
    const int64_t pair_tot = w6n_pair_tot_bytes((int)n);
    const int64_t max_s_pairs = std::min<int64_t>(h.slot_bytes / (2L * pair_tot),
                                            h.loc_slot_bytes / pair_tot);
    if (max_s_pairs < 1L) return R4D_NO(RAD_E_STATE);
    const uint32_t max_chunk_rows = (uint32_t)(max_s_pairs * 2L * (int64_t)h.world);

    if (tu->rank != 2 || tu->stride[1] != 1 || (int64_t)tu->shape[1] < n ||
        ((uintptr_t)tu->data & 15u) || (tu->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (ts->rank != 2 || ts->stride[1] != 1 || (int64_t)ts->shape[1] < (int64_t)ns * n ||
        ((uintptr_t)ts->data & 15u) || (ts->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (tq1->rank != 2 || tc1->rank != 2 || tq1->stride[1] != 1 || tc1->stride[1] != 1 ||
        (int64_t)tq1->shape[1] < n || (int64_t)tc1->shape[1] < n / grp || r4d_numel(tw1) < n ||
        ((uintptr_t)tw1->data & 15u) || ((uintptr_t)tq1->data & 7u) || (tq1->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (ports == 2 && (tq2->rank != 2 || tc2->rank != 2 || tq2->stride[1] != 1 || tc2->stride[1] != 1 ||
                       (int64_t)tq2->shape[1] < n || (int64_t)tc2->shape[1] < n / grp || r4d_numel(tw2) < n ||
                       ((uintptr_t)tw2->data & 15u) || ((uintptr_t)tq2->data & 7u) || (tq2->stride[0] & 7)))
        return R4D_NO(RAD_E_UNSUPPORTED);

    const uint16_t* u2ptr = (tu2 && tu2->data) ? (const uint16_t*)tu2->data : nullptr;
    int64_t u2_ld = 0;
    if (u2ptr) {
        if (tu2->rank != 2 || tu2->stride[1] != 1 || (int64_t)tu2->shape[1] < n ||
            ((uintptr_t)u2ptr & 15u) || (tu2->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        u2_ld = (int64_t)tu2->stride[0];
    }
    uint16_t* x1ptr = (tx1 && tx1->data) ? (uint16_t*)tx1->data : nullptr;
    int64_t x1_ld = 0;
    if (x1ptr) {
        if (tx1->rank != 2 || tx1->stride[1] != 1 || (int64_t)tx1->shape[1] < n ||
            ((uintptr_t)x1ptr & 15u) || (tx1->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        x1_ld = (int64_t)tx1->stride[0];
    }
    uint16_t* x2ptr = (tx2 && tx2->data) ? (uint16_t*)tx2->data : nullptr;
    int64_t x2_ld = 0;
    if (x2ptr) {
        if (tx2->rank != 2 || tx2->stride[1] != 1 || (int64_t)tx2->shape[1] < n ||
            ((uintptr_t)x2ptr & 15u) || (tx2->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        x2_ld = (int64_t)tx2->stride[0];
    }

    int w_bf16 = 0, r_bf16 = 0, r1_bf16 = 0, r2_bf16 = 0;
    int64_t w_st = 1, r_st = 1, r1_st = 1, r2_st = 1;
    if (w6n_coef_ok(twl, ns, &w_bf16, &w_st) != RAD_OK ||
        w6n_coef_ok(trl, ns, &r_bf16, &r_st) != RAD_OK ||
        w6n_coef_ok(tr1, ns, &r1_bf16, &r1_st) != RAD_OK ||
        (ports == 2 && w6n_coef_ok(tr2, ns, &r2_bf16, &r2_st) != RAD_OK))
        return R4D_NO(RAD_E_SHAPE);

    const int use_nt_s     = ((int64_t)M * (int64_t)ns * n * 2L >= kNtSBytes) ? 1 : 0;
    const int overlap      = (r4d_geti_or(a, "overlap", 0) != 0) ? 1 : 0;
    const uint32_t cap_nbw = (uint32_t)kArMaxBlocks;
    uint32_t max_nb        = std::min<uint32_t>(w6n_max_blocks_cfg(kWht6MaxBlks), (uint32_t)h.max_blocks);
    if (overlap && max_nb > w6n_overlap_blocks()) max_nb = w6n_overlap_blocks();
    const int64_t first_c     = std::min<int64_t>(M, (int64_t)max_chunk_rows);
    const int64_t first_np    = (((first_c + h.world - 1) / h.world) + 1) / 2;
    const uint32_t nblk    = std::min<uint32_t>(max_nb, std::max<uint32_t>(1u, (uint32_t)first_np));
    const uint32_t trunk_waves = (uint32_t)w6n_trunk_waves((int)n);
    const bool ch          = !overlap && (r4d_geti_or(a, "chain", 0) != 0) &&
                             (w6n_chain_unbounded() || (nblk * trunk_waves <= 384u));
    const uint32_t pieces  = (!overlap && M >= 1024) ? ((h.world == 8) ? 4u : 2u) : 1u;
    const hipStream_t st   = (hipStream_t)s;
    const W6PeerTab* const pt = reinterpret_cast<const W6PeerTab*>(h.peer_tab);
    const int64_t gate  = w6n_link_gate(a);
    const int64_t early = h.host ? 0L : gate;
    long long* const lg_ptr    = early ? reinterpret_cast<long long*>(early) : nullptr;
    unsigned int* const gc_ptr = early ? (h.seq_ctrs + 2u * cap_nbw) : nullptr;

    W6NrankKargs ka{};
    std::memset(&ka, 0, sizeof(ka));
    ka.u = (const uint16_t*)tu->data; ka.u2 = u2ptr; ka.wl = twl->data; ka.rl = trl->data;
    ka.S = (uint16_t*)ts->data; ka.r1_l = tr1->data; ka.w1_g = (const float*)tw1->data;
    ka.r2_l = (ports == 2) ? tr2->data : nullptr;
    ka.w2_g = (ports == 2) ? (const float*)tw2->data : nullptr;
    ka.q8_1 = (int8_t*)tq1->data; ka.s8_1 = (float*)tc1->data; ka.x_1 = x1ptr;
    ka.q8_2 = (ports == 2) ? (int8_t*)tq2->data : nullptr;
    ka.s8_2 = (ports == 2) ? (float*)tc2->data : nullptr; ka.x_2 = x2ptr;
    ka.ptab = pt; ka.my_scratch = (char*)h.my_scratch; ka.loc_pack = (char*)h.loc_pack;
    ka.my_flags = h.my_flags; ka.seq_ctrs = h.seq_ctrs;
    ka.link_gate = lg_ptr; ka.gate_ctr = gc_ptr;
    ka.M = (uint32_t)M; ka.ns = ns; ka.use_nt_s = use_nt_s; ka.max_chunk_rows = max_chunk_rows;
    ka.u_ld = (uint32_t)tu->stride[0]; ka.u2_ld = (uint32_t)u2_ld; ka.s_ld = (uint32_t)ts->stride[0];
    ka.q1_ld = (uint32_t)tq1->stride[0]; ka.sc1_ld = (uint32_t)tc1->stride[0]; ka.x1_ld = (uint32_t)x1_ld;
    ka.q2_ld = (ports == 2) ? (uint32_t)tq2->stride[0] : 0u;
    ka.sc2_ld = (ports == 2) ? (uint32_t)tc2->stride[0] : 0u; ka.x2_ld = (uint32_t)x2_ld;
    ka.w_bf16 = w_bf16; ka.r_bf16 = r_bf16; ka.r1_bf16 = r1_bf16; ka.r2_bf16 = r2_bf16;
    ka.w_st = (uint32_t)w_st; ka.r_st = (uint32_t)r_st; ka.r1_st = (uint32_t)r1_st; ka.r2_st = (uint32_t)r2_st;
    ka.mf = mf; ka.eps = eps; ka.reduce_u2 = red_u2;
    ka.slot_bytes = (uint32_t)h.slot_bytes; ka.loc_slot_bytes = (uint32_t)h.loc_slot_bytes;
    ka.nbw = cap_nbw; ka.rank = h.rank; ka.pieces = pieces; ka._pad = 0u;

    int rc = RAD_OK;
#define W6N_EMIT(ND_, WS_, P_, SUB_, FNS_, CH_)                                                  \
    do {                                                                                         \
        constexpr uint32_t kThr_ = w6n_trunk_thr(ND_);                                           \
        constexpr int kTag_ = (((ND_) == 5632) ? 1 : 0) | ((((WS_) == 8) ? 1 : 0) << 1) |        \
                              (((P_) - 1) << 2) | (((SUB_) - 1) << 3) |                          \
                              ((((FNS_) != 0) ? 1 : 0) << 4) | ((CH_::on) ? 32 : 0);             \
        const uint32_t k_nb = std::min<uint32_t>(                                                \
            nblk, w6n_coresident_cap<kTag_>(                                                     \
                      ar_nrank_wres_write_read_wht6_kernel<ND_, WS_, P_, SUB_, FNS_, false, CH_>,\
                      (int)kThr_));                                                              \
        rc = R4D_EMIT(st, (ar_nrank_wres_write_read_wht6_kernel<ND_, WS_, P_, SUB_, FNS_, false, CH_>), \
                      dim3(k_nb), dim3(kThr_), 0, ka);                                           \
    } while (0)
#define W6N_C(ND_, WS_, P_, SUB_, FNS_)                                                          \
    do { if (ch) W6N_EMIT(ND_, WS_, P_, SUB_, FNS_, r4dchain);                                   \
         else    W6N_EMIT(ND_, WS_, P_, SUB_, FNS_, R4dUnchained); } while (0)

#define W6N_DISPATCH(ND_, WS_) do { \
    if (ns == 3) { \
        if (ports == 2) { if (grp == 256) W6N_C(ND_, WS_, 2, 2, 3); else W6N_C(ND_, WS_, 2, 1, 3); } \
        else            { if (grp == 256) W6N_C(ND_, WS_, 1, 2, 3); else W6N_C(ND_, WS_, 1, 1, 3); } \
    } else { \
        if (ports == 2) { if (grp == 256) W6N_C(ND_, WS_, 2, 2, 0); else W6N_C(ND_, WS_, 2, 1, 0); } \
        else            { if (grp == 256) W6N_C(ND_, WS_, 1, 2, 0); else W6N_C(ND_, WS_, 1, 1, 0); } \
    } \
} while (0)

    if (n == 3072) {
        if (h.world == 4) W6N_DISPATCH(3072, 4);
        else              W6N_DISPATCH(3072, 8);
    } else {
        if (h.world == 4) W6N_DISPATCH(5632, 4);
        else              W6N_DISPATCH(5632, 8);
    }
#undef W6N_DISPATCH
#undef W6N_C
#undef W6N_EMIT
    if (rc != RAD_OK) return rc;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

}  /* namespace */

extern "C" int r4d_rad_nemo_ar_nrank_wres_write_read_wht6_i8g(const RadArgs* a, RadStream s) {
    return w6n_launch_read_impl(a, s, 1);
}

extern "C" int r4d_rad_nemo_ar_nrank_wres_write_read2_wht6_i8g(const RadArgs* a, RadStream s) {
    return w6n_launch_read_impl(a, s, 2);
}

extern "C" int r4d_rad_nemo_ar_nrank_wres_write_readout_wht6_rmsnorm(const RadArgs* a, RadStream s) {
    NemoArNrankWht6Handles h{};
    if (r4d_nemo_ar_nrank_wht6_access(a->instance, &h) != RAD_OK) return R4D_NO(RAD_E_STATE);
    if (a->n_t < 8) return R4D_NO(RAD_E_INVAL);

    const RadTensor* tu  = r4d_opt(a, 0);
    const RadTensor* tu2 = r4d_opt(a, 1);
    const RadTensor* twl = r4d_opt(a, 2);
    const RadTensor* trl = r4d_opt(a, 3);
    const RadTensor* ts  = r4d_opt(a, 4);
    const RadTensor* tro = r4d_opt(a, 5);
    const RadTensor* two = r4d_opt(a, 6);
    const RadTensor* ty  = r4d_opt(a, 7);
    if (!tu || !twl || !trl || !ts || !tro || !two || !ty ||
        !tu->data || !twl->data || !trl->data || !ts->data ||
        !tro->data || !two->data || !ty->data)
        return R4D_NO(RAD_E_INVAL);
    if (tu->dtype != RAD_BF16 || ts->dtype != RAD_BF16 || two->dtype != RAD_F32 ||
        ty->dtype != RAD_BF16 || (tu2 && tu2->data && tu2->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t M_t = (int64_t)tu->shape[0];
    const int64_t M   = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t n   = (int64_t)r4d_geti_or(a, "n", (int64_t)tu->shape[1]);
    const int  ns  = (int)r4d_geti_or(a, "streams", 3);
    const float mf = (float)r4d_getf(a, "max_forget", 0.1);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    const int red_u2 = (int)(r4d_geti_or(a, "reduce_u2", 0) != 0);

    if (M < 1 || M > 65535 || (n != 3072 && n != 5632) || ns < 1 || ns > kMaxStreams)
        return R4D_NO(RAD_E_SHAPE);
    const int64_t pair_tot = w6n_pair_tot_bytes((int)n);
    const int64_t max_s_pairs = std::min<int64_t>(h.slot_bytes / (2L * pair_tot),
                                            h.loc_slot_bytes / pair_tot);
    if (max_s_pairs < 1L) return R4D_NO(RAD_E_STATE);
    const uint32_t max_chunk_rows = (uint32_t)(max_s_pairs * 2L * (int64_t)h.world);

    if (tu->rank != 2 || tu->stride[1] != 1 || (int64_t)tu->shape[1] < n ||
        ((uintptr_t)tu->data & 15u) || (tu->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (ts->rank != 2 || ts->stride[1] != 1 || (int64_t)ts->shape[1] < (int64_t)ns * n ||
        ((uintptr_t)ts->data & 15u) || (ts->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (ty->rank != 2 || ty->stride[1] != 1 || (int64_t)ty->shape[0] < M || (int64_t)ty->shape[1] < n ||
        ((uintptr_t)ty->data & 15u) || (ty->stride[0] & 7) ||
        r4d_numel(two) < n || ((uintptr_t)two->data & 15u))
        return R4D_NO(RAD_E_UNSUPPORTED);

    const uint16_t* u2ptr = (tu2 && tu2->data) ? (const uint16_t*)tu2->data : nullptr;
    int64_t u2_ld = 0;
    if (u2ptr) {
        if (tu2->rank != 2 || tu2->stride[1] != 1 || (int64_t)tu2->shape[1] < n ||
            ((uintptr_t)u2ptr & 15u) || (tu2->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        u2_ld = (int64_t)tu2->stride[0];
    }

    int w_bf16 = 0, r_bf16 = 0, ro_bf16 = 0;
    int64_t w_st = 1, r_st = 1, ro_st = 1;
    if (w6n_coef_ok(twl, ns, &w_bf16, &w_st) != RAD_OK ||
        w6n_coef_ok(trl, ns, &r_bf16, &r_st) != RAD_OK ||
        w6n_coef_ok(tro, ns, &ro_bf16, &ro_st) != RAD_OK)
        return R4D_NO(RAD_E_SHAPE);

    const int use_nt_s     = ((int64_t)M * (int64_t)ns * n * 2L >= kNtSBytes) ? 1 : 0;
    const int overlap      = (r4d_geti_or(a, "overlap", 0) != 0) ? 1 : 0;
    const uint32_t cap_nbw = (uint32_t)kArMaxBlocks;
    uint32_t max_nb        = std::min<uint32_t>(w6n_max_blocks_cfg(kWht6MaxBlks), (uint32_t)h.max_blocks);
    if (overlap && max_nb > w6n_overlap_blocks()) max_nb = w6n_overlap_blocks();
    const int64_t first_c     = std::min<int64_t>(M, (int64_t)max_chunk_rows);
    const int64_t first_np    = (((first_c + h.world - 1) / h.world) + 1) / 2;
    const uint32_t nblk    = std::min<uint32_t>(max_nb, std::max<uint32_t>(1u, (uint32_t)first_np));
    const uint32_t trunk_waves = (uint32_t)w6n_trunk_waves((int)n);
    const bool ch          = !overlap && (r4d_geti_or(a, "chain", 0) != 0) &&
                             (w6n_chain_unbounded() || (nblk * trunk_waves <= 384u));
    const uint32_t pieces  = (!overlap && M >= 1024) ? ((h.world == 8) ? 4u : 2u) : 1u;
    const hipStream_t st   = (hipStream_t)s;
    const W6PeerTab* const pt = reinterpret_cast<const W6PeerTab*>(h.peer_tab);
    const int64_t gate  = w6n_link_gate(a);
    const int64_t early = h.host ? 0L : gate;
    long long* const lg_ptr    = early ? reinterpret_cast<long long*>(early) : nullptr;
    unsigned int* const gc_ptr = early ? (h.seq_ctrs + 2u * cap_nbw) : nullptr;

    W6NrankKargs ka{};
    std::memset(&ka, 0, sizeof(ka));
    ka.u = (const uint16_t*)tu->data; ka.u2 = u2ptr; ka.wl = twl->data; ka.rl = trl->data;
    ka.S = (uint16_t*)ts->data; ka.r1_l = tro->data; ka.w1_g = (const float*)two->data;
    ka.x_1 = (uint16_t*)ty->data;
    ka.ptab = pt; ka.my_scratch = (char*)h.my_scratch; ka.loc_pack = (char*)h.loc_pack;
    ka.my_flags = h.my_flags; ka.seq_ctrs = h.seq_ctrs;
    ka.link_gate = lg_ptr; ka.gate_ctr = gc_ptr;
    ka.M = (uint32_t)M; ka.ns = ns; ka.use_nt_s = use_nt_s; ka.max_chunk_rows = max_chunk_rows;
    ka.u_ld = (uint32_t)tu->stride[0]; ka.u2_ld = (uint32_t)u2_ld; ka.s_ld = (uint32_t)ts->stride[0];
    ka.x1_ld = (uint32_t)ty->stride[0];
    ka.w_bf16 = w_bf16; ka.r_bf16 = r_bf16; ka.r1_bf16 = ro_bf16;
    ka.w_st = (uint32_t)w_st; ka.r_st = (uint32_t)r_st; ka.r1_st = (uint32_t)ro_st; ka.r2_st = 1u;
    ka.mf = mf; ka.eps = eps; ka.reduce_u2 = red_u2;
    ka.slot_bytes = (uint32_t)h.slot_bytes; ka.loc_slot_bytes = (uint32_t)h.loc_slot_bytes;
    ka.nbw = cap_nbw; ka.rank = h.rank; ka.pieces = pieces; ka._pad = 0u;

    int rc = RAD_OK;
#define W6N_RO_EMIT(ND_, WS_, FNS_, CH_)                                                         \
    do {                                                                                         \
        constexpr uint32_t kThr_ = w6n_trunk_thr(ND_);                                           \
        constexpr int kTag_ = 64 + ((((ND_) == 5632) ? 1 : 0) | ((((WS_) == 8) ? 1 : 0) << 1) |  \
                                    ((((FNS_) != 0) ? 1 : 0) << 2) | ((CH_::on) ? 8 : 0));       \
        const uint32_t k_nb = std::min<uint32_t>(                                                \
            nblk, w6n_coresident_cap<kTag_>(                                                     \
                      ar_nrank_wres_write_read_wht6_kernel<ND_, WS_, 1, 2, FNS_, true, CH_>,     \
                      (int)kThr_));                                                              \
        rc = R4D_EMIT(st, (ar_nrank_wres_write_read_wht6_kernel<ND_, WS_, 1, 2, FNS_, true, CH_>), \
                      dim3(k_nb), dim3(kThr_), 0, ka);                                           \
    } while (0)
#define W6N_RO_C(ND_, WS_, FNS_)                                                                 \
    do { if (ch) W6N_RO_EMIT(ND_, WS_, FNS_, r4dchain);                                          \
         else    W6N_RO_EMIT(ND_, WS_, FNS_, R4dUnchained); } while (0)

    if (n == 3072) {
        if (h.world == 4) { if (ns == 3) W6N_RO_C(3072, 4, 3); else W6N_RO_C(3072, 4, 0); }
        else              { if (ns == 3) W6N_RO_C(3072, 8, 3); else W6N_RO_C(3072, 8, 0); }
    } else {
        if (h.world == 4) { if (ns == 3) W6N_RO_C(5632, 4, 3); else W6N_RO_C(5632, 4, 0); }
        else              { if (ns == 3) W6N_RO_C(5632, 8, 3); else W6N_RO_C(5632, 8, 0); }
    }
#undef W6N_RO_C
#undef W6N_RO_EMIT
    if (rc != RAD_OK) return rc;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* ======================== TP4/TP8 WHT6 ar_rmsnorm_had_quant_i8g (wire=6, n in {768, 1536}) */

namespace {

template <int N_LAT>
__device__ __forceinline__ void w6n_lat_push_shard(
    const uint16_t* x, int64_t x_ld,
    uint32_t row_base, uint32_t dn, uint32_t rp0, uint32_t rp1,
    int wave, int lane, int lig, int gw, uint32_t c0,
    uint32_t* dst_pay, uint16_t* dst_sc) {
    constexpr int kLatGrpRow = N_LAT / kWht6Group;
    constexpr int kLatWaves  = N_LAT / 256;
    for (uint32_t rp = rp0; rp < rp1; ++rp) {
        const uint32_t lr0 = rp * 2u;
        const uint32_t lr1 = lr0 + 1u;
        const bool has1 = (lr1 < dn);
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u;

        const uint4 uv0 = *(const uint4*)(x + (int64_t)(row_base + lr0) * x_ld + c0);
        const int g0 = (int)(lr0 * (uint32_t)kLatGrpRow + (uint32_t)(wave * kWht6Gpw + gw));
        w6n_quant_pack_bf16_row_s<0>(uv0.x, uv0.y, uv0.z, uv0.w, true, g0, lig, dst_sc, a0, a1, a2);

        uint32_t u1_0 = 0u, u1_1 = 0u, u1_2 = 0u, u1_3 = 0u;
        if (has1) {
            const uint4 uv1 = *(const uint4*)(x + (int64_t)(row_base + lr1) * x_ld + c0);
            u1_0 = uv1.x; u1_1 = uv1.y; u1_2 = uv1.z; u1_3 = uv1.w;
        }
        const int g1 = has1 ? (int)(lr1 * (uint32_t)kLatGrpRow + (uint32_t)(wave * kWht6Gpw + gw)) : 0;
        w6n_quant_pack_bf16_row_s<1>(u1_0, u1_1, u1_2, u1_3, has1, g1, lig, dst_sc, a0, a1, a2);

        const int64_t pbase = ((int64_t)rp * kLatWaves + wave) * 96L + lane;
        dst_pay[pbase + 0L]  = a0;
        dst_pay[pbase + 32L] = a1;
        dst_pay[pbase + 64L] = a2;
    }
}

struct W6LatRmsKargs {
    uint16_t*        x;
    uint16_t*        res;
    const void*      w;
    int8_t*          q8;
    float*           s8;
    uint16_t*        ob;
    const W6PeerTab* ptab;
    char*            my_scratch;
    char*            loc_pack;
    unsigned int*    my_flags;
    unsigned int*    seq_ctrs;
    long long*       link_gate;
    unsigned int*    gate_ctr;
    uint32_t         M;
    uint32_t         max_chunk_rows;
    uint32_t         x_ld, res_ld, q_ld, sc_ld, ob_ld;
    float            eps, wadd;
    uint32_t         slot_bytes, loc_slot_bytes;
    unsigned int     nbw;
    int              rank;
    uint32_t         _pad;
};
static_assert(sizeof(W6LatRmsKargs) == 160 && (sizeof(W6LatRmsKargs) % 8) == 0,
              "W6LatRmsKargs tail padding must be explicit");
static_assert(sizeof(W6LatRmsKargs) < 992, "W6LatRmsKargs exceeds RAD_CHAIN_KARG_OFF");

/* Scalarized row epilogue: write x, optional residual add, RMSNorm, FWHT128, and i8g emit
 * without stack-backed arrays (keeps .private_segment_fixed_size == 0). */
template <int N_LAT, bool WF32, int SUB>
static __device__ __forceinline__ uint32_t w6n_process_lat_row(
    uint32_t row,
    float u0, float u1, float u2, float u3,
    float u4, float u5, float u6, float u7,
    uint32_t tid, int wave, int lane, uint32_t c0,
    float (&s_ss)[2][N_LAT / 256], uint32_t par) {
    constexpr int kLatWaves = N_LAT / 256;
    const W6LatRmsKargs* const kr = w6n_karg_reload<W6LatRmsKargs>();
    *(uint4*)(kr->x + (size_t)row * (size_t)kr->x_ld + c0) = make_uint4(
        (uint32_t)w6n_rne_bf16(u0) | ((uint32_t)w6n_rne_bf16(u1) << 16),
        (uint32_t)w6n_rne_bf16(u2) | ((uint32_t)w6n_rne_bf16(u3) << 16),
        (uint32_t)w6n_rne_bf16(u4) | ((uint32_t)w6n_rne_bf16(u5) << 16),
        (uint32_t)w6n_rne_bf16(u6) | ((uint32_t)w6n_rne_bf16(u7) << 16));

    float r0 = u0, r1 = u1, r2 = u2, r3 = u3;
    float r4 = u4, r5 = u5, r6 = u6, r7 = u7;
    if (kr->res) {
        uint16_t* const rr = kr->res + (size_t)row * (size_t)kr->res_ld + c0;
        const uint4 rv = *(const uint4*)rr;
        const uint16_t h0 = w6n_rne_bf16(w6n_bf_f32((uint16_t)rv.x) + r0);
        const uint16_t h1 = w6n_rne_bf16(w6n_bf_f32((uint16_t)(rv.x >> 16)) + r1);
        const uint16_t h2 = w6n_rne_bf16(w6n_bf_f32((uint16_t)rv.y) + r2);
        const uint16_t h3 = w6n_rne_bf16(w6n_bf_f32((uint16_t)(rv.y >> 16)) + r3);
        const uint16_t h4 = w6n_rne_bf16(w6n_bf_f32((uint16_t)rv.z) + r4);
        const uint16_t h5 = w6n_rne_bf16(w6n_bf_f32((uint16_t)(rv.z >> 16)) + r5);
        const uint16_t h6 = w6n_rne_bf16(w6n_bf_f32((uint16_t)rv.w) + r6);
        const uint16_t h7 = w6n_rne_bf16(w6n_bf_f32((uint16_t)(rv.w >> 16)) + r7);
        *(uint4*)rr = make_uint4(
            (uint32_t)h0 | ((uint32_t)h1 << 16),
            (uint32_t)h2 | ((uint32_t)h3 << 16),
            (uint32_t)h4 | ((uint32_t)h5 << 16),
            (uint32_t)h6 | ((uint32_t)h7 << 16));
        r0 = w6n_bf_f32(h0); r1 = w6n_bf_f32(h1);
        r2 = w6n_bf_f32(h2); r3 = w6n_bf_f32(h3);
        r4 = w6n_bf_f32(h4); r5 = w6n_bf_f32(h5);
        r6 = w6n_bf_f32(h6); r7 = w6n_bf_f32(h7);
    }

    float ss = 0.0f;
    ss = fmaf(r0, r0, ss); ss = fmaf(r1, r1, ss);
    ss = fmaf(r2, r2, ss); ss = fmaf(r3, r3, ss);
    ss = fmaf(r4, r4, ss); ss = fmaf(r5, r5, ss);
    ss = fmaf(r6, r6, ss); ss = fmaf(r7, r7, ss);
    ss = w6n_wave_sum_f(ss);
    if (lane == 0) s_ss[par][wave] = ss;
    lds_barrier();

    const W6LatRmsKargs* const ke = w6n_karg_reload<W6LatRmsKargs>();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < kLatWaves; ++w) tot += s_ss[par][w];
    const float rs = rsqrtf(tot * (1.0f / (float)N_LAT) + ke->eps);

    float4 g0, g1;
    const float wadd = ke->wadd;
    if constexpr (WF32) {
        const float4 w0 = *(const float4*)((const float*)ke->w + c0);
        const float4 w1 = *(const float4*)((const float*)ke->w + c0 + 4u);
        g0 = make_float4(w0.x + wadd, w0.y + wadd, w0.z + wadd, w0.w + wadd);
        g1 = make_float4(w1.x + wadd, w1.y + wadd, w1.z + wadd, w1.w + wadd);
    } else {
        const uint4 gv = *(const uint4*)((const uint16_t*)ke->w + c0);
        g0 = make_float4(w6n_bf_f32((uint16_t)gv.x) + wadd,
                         w6n_bf_f32((uint16_t)(gv.x >> 16)) + wadd,
                         w6n_bf_f32((uint16_t)gv.y) + wadd,
                         w6n_bf_f32((uint16_t)(gv.y >> 16)) + wadd);
        g1 = make_float4(w6n_bf_f32((uint16_t)gv.z) + wadd,
                         w6n_bf_f32((uint16_t)(gv.z >> 16)) + wadd,
                         w6n_bf_f32((uint16_t)gv.w) + wadd,
                         w6n_bf_f32((uint16_t)(gv.w >> 16)) + wadd);
    }
    w6n_emit_port_g_s<SUB>(r0, r1, r2, r3, r4, r5, r6, r7, rs, g0, g1,
                           ke->q8, ke->s8, ke->ob, row, c0, wave, lane,
                           (int64_t)ke->q_ld, (int64_t)ke->sc_ld, (int64_t)ke->ob_ld);
    return par ^ 1u;
}

template <int N_LAT, int WS, bool WF32, int SUB, class CH>
__global__ __launch_bounds__((N_LAT / 256) * 32)
void ar_nrank_rmsnorm_had_quant_wht6_kernel(W6LatRmsKargs a0) {
    static_assert(N_LAT == 768 || N_LAT == 1536, "N_LAT must be 768 or 1536");
    constexpr int  kLatGrpRow  = N_LAT / kWht6Group;
    constexpr int  kLatWaves   = N_LAT / 256;
    constexpr int64_t kLatPairPay = w6n_pair_pay_bytes(N_LAT);
    constexpr int64_t kLatPairSc  = w6n_pair_sc_bytes(N_LAT);

    if constexpr (CH::on) r4d_chain_wait();
    w6n_link_wake<WS>(a0.ptab);

    __shared__ unsigned int s_seq, s_slot;
    __shared__ long long    s_gword;
    __shared__ float        s_ss[2][kLatWaves];

    const uint32_t bk   = blockIdx.x;
    const uint32_t nb   = gridDim.x;
    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);
    const int      lig  = lane & (kWht6Lpg - 1);
    const int      gw   = lane >> 3;
    const uint32_t c0   = tid * 8u;
    if (tid == 0u) s_gword = w6n_link_word(a0.link_gate, 0u);

    uint32_t par = 0u;
    const uint32_t M_tot      = a0.M;
    const uint32_t chunk_step = a0.max_chunk_rows;
    for (uint32_t c_base = 0u; c_base < M_tot; c_base += chunk_step) {
        const W6LatRmsKargs* const kp1 = w6n_karg_reload<W6LatRmsKargs>();
        const uint32_t C       = min(chunk_step, M_tot - c_base);
        const uint32_t max_dn  = (C + (uint32_t)WS - 1u) / (uint32_t)WS;
        const uint32_t s_pairs = (max_dn + 1u) >> 1;
        const int64_t p1_sc_off   = (int64_t)s_pairs * kLatPairPay;
        const int64_t p2_off      = p1_sc_off + (int64_t)s_pairs * kLatPairSc;
        const int64_t p2_sc_off   = p2_off + p1_sc_off;

        w6n_seq_take2(kp1->seq_ctrs, kp1->nbw, s_seq, s_slot);
        const unsigned int sq1     = s_seq;
        const unsigned int sq2     = sq1 + 1u;
        const size_t slot          = (size_t)s_slot;
        const size_t peer_byte_off = (slot * (size_t)WS + (size_t)kp1->rank) * (size_t)kp1->slot_bytes;
        char* const loc_base       = kp1->loc_pack + slot * (size_t)kp1->loc_slot_bytes;

        uint32_t my_r0 = 0u, my_dn = 0u;
        w6n_row_slice(C, WS, kp1->rank, my_r0, my_dn);
        const uint32_t my_np  = (my_dn + 1u) >> 1;
        const uint32_t my_rp0 = (uint32_t)(((uint64_t)bk * my_np) / nb);
        const uint32_t my_rp1 = (uint32_t)(((uint64_t)(bk + 1u) * my_np) / nb);
        if (my_rp0 < my_rp1) {
            w6n_lat_push_shard<N_LAT>(kp1->x, (int64_t)kp1->x_ld,
                                      c_base + my_r0, my_dn, my_rp0, my_rp1,
                                      wave, lane, lig, gw, c0,
                                      reinterpret_cast<uint32_t*>(loc_base),
                                      reinterpret_cast<uint16_t*>(loc_base + p1_sc_off));
        }
#pragma unroll 1
        for (int p = 0; p < WS - 1; ++p) {
            const int p_idx = (p + kp1->rank) % (WS - 1);
            const int dst_r = kp1->ptab->rank[p_idx];
            uint32_t d_r0 = 0u, d_dn = 0u;
            w6n_row_slice(C, WS, dst_r, d_r0, d_dn);
            const uint32_t d_np  = (d_dn + 1u) >> 1;
            const uint32_t d_rp0 = (uint32_t)(((uint64_t)bk * d_np) / nb);
            const uint32_t d_rp1 = (uint32_t)(((uint64_t)(bk + 1u) * d_np) / nb);
            if (d_rp0 < d_rp1) {
                char* const dst_base = reinterpret_cast<char*>(kp1->ptab->scratch[p_idx]) + peer_byte_off;
                w6n_lat_push_shard<N_LAT>(kp1->x, (int64_t)kp1->x_ld,
                                          c_base + d_r0, d_dn, d_rp0, d_rp1,
                                          wave, lane, lig, gw, c0,
                                          reinterpret_cast<uint32_t*>(dst_base),
                                          reinterpret_cast<uint16_t*>(dst_base + p1_sc_off));
            }
        }

        w6n_handshake<WS>(kp1->ptab, kp1->my_flags, bk, kp1->rank, sq1);

        for (uint32_t rp = my_rp0; rp < my_rp1; ++rp) {
            const W6LatRmsKargs* const kp2 = w6n_karg_reload<W6LatRmsKargs>();
            const size_t sb2  = (size_t)kp2->slot_bytes;
            const size_t pbo2 = (slot * (size_t)WS + (size_t)kp2->rank) * sb2;
            char* const msb2  = kp2->my_scratch + slot * (size_t)WS * sb2;
            char* const lb2   = kp2->loc_pack   + slot * (size_t)kp2->loc_slot_bytes;

            const uint32_t lr0 = rp * 2u;
            const uint32_t lr1 = lr0 + 1u;
            const bool has1 = (lr1 < my_dn);
            const int64_t pbase = ((int64_t)rp * kLatWaves + wave) * 96L + lane;
            const int g0 = (int)(lr0 * (uint32_t)kLatGrpRow + (uint32_t)(wave * kWht6Gpw + gw));
            const int g1 = has1 ? (int)(lr1 * (uint32_t)kLatGrpRow + (uint32_t)(wave * kWht6Gpw + gw)) : 0;

            float a0_0 = 0.f, a0_1 = 0.f, a0_2 = 0.f, a0_3 = 0.f;
            float a0_4 = 0.f, a0_5 = 0.f, a0_6 = 0.f, a0_7 = 0.f;
            float a1_0 = 0.f, a1_1 = 0.f, a1_2 = 0.f, a1_3 = 0.f;
            float a1_4 = 0.f, a1_5 = 0.f, a1_6 = 0.f, a1_7 = 0.f;
#pragma unroll 1
            for (int r = 0; r < WS; ++r) {
                const char* const sbase = (r == kp2->rank) ? lb2 : (msb2 + (size_t)r * sb2);
                const uint32_t* const spay = reinterpret_cast<const uint32_t*>(sbase);
                const uint16_t* const ssc  = reinterpret_cast<const uint16_t*>(sbase + p1_sc_off);
                const uint32_t pk0 = spay[pbase + 0L];
                const uint32_t pk1 = spay[pbase + 32L];
                const uint32_t pk2 = spay[pbase + 64L];
                w6n_unpack_accum_s<0>(pk0, pk1, pk2, __uint_as_float((uint32_t)ssc[g0] << 16),
                                      a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7);
                if (has1) {
                    w6n_unpack_accum_s<1>(pk0, pk1, pk2, __uint_as_float((uint32_t)ssc[g1] << 16),
                                          a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7);
                }
            }

            uint32_t p2_0 = 0u, p2_1 = 0u, p2_2 = 0u;
            const uint16_t sc16_0 = w6n_quant_wht_row_s<0>(
                a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7,
                false, g0, lig, nullptr, p2_0, p2_1, p2_2);
            uint16_t sc16_1 = 0u;
            if (has1) {
                sc16_1 = w6n_quant_wht_row_s<1>(
                    a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7,
                    false, g1, lig, nullptr, p2_0, p2_1, p2_2);
            }

#pragma unroll 1
            for (int p = 0; p < WS - 1; ++p) {
                const int p_idx = (p + kp2->rank) % (WS - 1);
                char* const dst_base = reinterpret_cast<char*>(kp2->ptab->scratch[p_idx]) + pbo2;
                uint32_t* const dpay = reinterpret_cast<uint32_t*>(dst_base + p2_off);
                uint16_t* const dsc  = reinterpret_cast<uint16_t*>(dst_base + p2_sc_off);
                dpay[pbase + 0L]  = p2_0;
                dpay[pbase + 32L] = p2_1;
                dpay[pbase + 64L] = p2_2;
                if (lig == 0) {
                    dsc[g0] = sc16_0;
                    if (has1) dsc[g1] = sc16_1;
                }
            }

            float u0, u1, u2, u3, u4, u5, u6, u7;
            w6n_unpack_inv_bf16_s<0>(p2_0, p2_1, p2_2, __uint_as_float((uint32_t)sc16_0 << 16),
                                     lig, u0, u1, u2, u3, u4, u5, u6, u7);
            par = w6n_process_lat_row<N_LAT, WF32, SUB>(c_base + my_r0 + lr0,
                                                        u0, u1, u2, u3, u4, u5, u6, u7,
                                                        tid, wave, lane, c0, s_ss, par);
            if (has1) {
                w6n_unpack_inv_bf16_s<1>(p2_0, p2_1, p2_2, __uint_as_float((uint32_t)sc16_1 << 16),
                                         lig, u0, u1, u2, u3, u4, u5, u6, u7);
                par = w6n_process_lat_row<N_LAT, WF32, SUB>(c_base + my_r0 + lr1,
                                                            u0, u1, u2, u3, u4, u5, u6, u7,
                                                            tid, wave, lane, c0, s_ss, par);
            }
        }

        const W6LatRmsKargs* const kp3 = w6n_karg_reload<W6LatRmsKargs>();
        w6n_handshake<WS>(kp3->ptab, kp3->my_flags, bk, kp3->rank, sq2);
        if (c_base + chunk_step >= M_tot)
            w6n_link_landed(kp3->link_gate, (tid == 0u) ? s_gword : 0LL, kp3->gate_ctr, nb, tid);

#pragma unroll 1
        for (int p = 0; p < WS - 1; ++p) {
            const W6LatRmsKargs* const kp4 = w6n_karg_reload<W6LatRmsKargs>();
            const int owner = kp4->ptab->rank[p];
            uint32_t o_r0 = 0u, o_dn = 0u;
            w6n_row_slice(C, WS, owner, o_r0, o_dn);
            const uint32_t o_np  = (o_dn + 1u) >> 1;
            const uint32_t o_rp0 = (uint32_t)(((uint64_t)bk * o_np) / nb);
            const uint32_t o_rp1 = (uint32_t)(((uint64_t)(bk + 1u) * o_np) / nb);
            const size_t sb4 = (size_t)kp4->slot_bytes;
            const char* const sbase = kp4->my_scratch + (slot * (size_t)WS + (size_t)owner) * sb4;
            const uint32_t* const spay = reinterpret_cast<const uint32_t*>(sbase + p2_off);
            const uint16_t* const ssc  = reinterpret_cast<const uint16_t*>(sbase + p2_sc_off);
            for (uint32_t rp = o_rp0; rp < o_rp1; ++rp) {
                const uint32_t lr0 = rp * 2u;
                const uint32_t lr1 = lr0 + 1u;
                const bool has1 = (lr1 < o_dn);
                const int64_t pbase = ((int64_t)rp * kLatWaves + wave) * 96L + lane;
                const uint32_t pk0 = spay[pbase + 0L];
                const uint32_t pk1 = spay[pbase + 32L];
                const uint32_t pk2 = spay[pbase + 64L];
                const int g0 = (int)(lr0 * (uint32_t)kLatGrpRow + (uint32_t)(wave * kWht6Gpw + gw));
                float u0, u1, u2, u3, u4, u5, u6, u7;
                w6n_unpack_inv_bf16_s<0>(pk0, pk1, pk2, __uint_as_float((uint32_t)ssc[g0] << 16),
                                         lig, u0, u1, u2, u3, u4, u5, u6, u7);
                par = w6n_process_lat_row<N_LAT, WF32, SUB>(c_base + o_r0 + lr0,
                                                            u0, u1, u2, u3, u4, u5, u6, u7,
                                                            tid, wave, lane, c0, s_ss, par);
                if (has1) {
                    const int g1 = (int)(lr1 * (uint32_t)kLatGrpRow + (uint32_t)(wave * kWht6Gpw + gw));
                    w6n_unpack_inv_bf16_s<1>(pk0, pk1, pk2, __uint_as_float((uint32_t)ssc[g1] << 16),
                                             lig, u0, u1, u2, u3, u4, u5, u6, u7);
                    par = w6n_process_lat_row<N_LAT, WF32, SUB>(c_base + o_r0 + lr1,
                                                                u0, u1, u2, u3, u4, u5, u6, u7,
                                                                tid, wave, lane, c0, s_ss, par);
                }
            }
        }
        if (c_base + chunk_step < M_tot) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

}  /* namespace */

extern "C" int r4d_rad_nemo_ar_nrank_rmsnorm_had_quant_wht6_i8g(const RadArgs* a, RadStream s) {
    NemoArNrankWht6Handles h{};
    if (r4d_nemo_ar_nrank_wht6_access(a->instance, &h) != RAD_OK) return R4D_NO(RAD_E_STATE);
    if (h.world != 4 && h.world != 8) return R4D_NO(RAD_E_SHAPE);
    if (!a || a->n_t < 5) return R4D_NO(RAD_E_INVAL);

    const RadTensor* tx  = r4d_opt(a, 0);
    const RadTensor* trs = r4d_opt(a, 1);
    const RadTensor* tw  = r4d_opt(a, 2);
    const RadTensor* tq  = r4d_opt(a, 3);
    const RadTensor* ts8 = r4d_opt(a, 4);
    const RadTensor* tob = (a->n_t > 5) ? r4d_opt(a, 5) : nullptr;
    if (!tx || !tw || !tq || !ts8 || !tx->data || !tw->data || !tq->data || !ts8->data)
        return R4D_NO(RAD_E_INVAL);
    if (tx->dtype != RAD_BF16 || (tw->dtype != RAD_F32 && tw->dtype != RAD_BF16) ||
        tq->dtype != RAD_I8 || ts8->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    uint16_t* res_ptr = (trs && trs->data) ? (uint16_t*)trs->data : nullptr;
    if (res_ptr && trs->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    uint16_t* ob_ptr = (tob && tob->data) ? (uint16_t*)tob->data : nullptr;
    if (ob_ptr && tob->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);

    if (r4d_geti_or(a, "wire", 6) != 6) return R4D_NO(RAD_E_UNSUPPORTED);
    if (r4d_geti_or(a, "world_size", h.world) != h.world) return R4D_NO(RAD_E_SHAPE);
    if (const char* dt = r4d_gets(a, "dtype"))
        if (*dt && std::strcmp(dt, "bf16") != 0) return R4D_NO(RAD_E_DTYPE);

    const int64_t n     = (int64_t)r4d_geti_or(a, "n", (int64_t)tx->shape[1]);
    const int64_t grp   = (int64_t)r4d_geti_or(a, "group", 128);
    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    if ((n != 768 && n != 1536) || (grp != 128 && grp != 256)) return R4D_NO(RAD_E_SHAPE);

    const int64_t lat_pair_tot = w6n_pair_tot_bytes((int)n);
    const int64_t max_s_pairs = std::min<int64_t>(h.slot_bytes / (2L * lat_pair_tot),
                                            h.loc_slot_bytes / lat_pair_tot);
    if (max_s_pairs < 1L) return R4D_NO(RAD_E_STATE);
    const uint32_t max_chunk_rows = (uint32_t)(max_s_pairs * 2L * (int64_t)h.world);

    if (tx->rank != 2 || tq->rank != 2 || ts8->rank != 2 ||
        tx->stride[1] != 1 || tq->stride[1] != 1 || ts8->stride[1] != 1 ||
        (int64_t)tx->shape[1] < n || (int64_t)tq->shape[1] < n || (int64_t)ts8->shape[1] < n / grp ||
        r4d_numel(tw) < n || !r4d_contig(tw))
        return R4D_NO(RAD_E_SHAPE);
    const int64_t M_x = (int64_t)tx->shape[0];
    const int64_t M   = std::min<int64_t>(M_x, (int64_t)r4d_geti_or(a, "M", M_x));
    if (M < 1 || M > 65535 || (int64_t)tq->shape[0] < M || (int64_t)ts8->shape[0] < M)
        return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)tx->data & 15u) || (tx->stride[0] & 7) ||
        ((uintptr_t)tw->data & 15u) || ((uintptr_t)tq->data & 7u) || (tq->stride[0] & 7))
        return R4D_NO(RAD_E_ALIGN);

    uint32_t res_ld = 0u;
    if (res_ptr) {
        if (trs->rank != 2 || trs->stride[1] != 1 || (int64_t)trs->shape[0] < M ||
            (int64_t)trs->shape[1] < n)
            return R4D_NO(RAD_E_SHAPE);
        if (((uintptr_t)res_ptr & 15u) || (trs->stride[0] & 7)) return R4D_NO(RAD_E_ALIGN);
        res_ld = (uint32_t)trs->stride[0];
    }
    uint32_t ob_ld = 0u;
    if (ob_ptr) {
        if (tob->rank != 2 || tob->stride[1] != 1 || (int64_t)tob->shape[0] < M ||
            (int64_t)tob->shape[1] < n)
            return R4D_NO(RAD_E_SHAPE);
        if (((uintptr_t)ob_ptr & 15u) || (tob->stride[0] & 7)) return R4D_NO(RAD_E_ALIGN);
        ob_ld = (uint32_t)tob->stride[0];
    }

    const uint32_t lat_waves = (uint32_t)(n / 256);
    const int overlap      = (r4d_geti_or(a, "overlap", 0) != 0) ? 1 : 0;
    const uint32_t cap_nbw = (uint32_t)kArMaxBlocks;
    uint32_t max_nb        = std::min<uint32_t>(w6n_max_blocks_cfg(kLatWht6MaxBlks), (uint32_t)h.max_blocks);
    if (overlap && max_nb > w6n_overlap_blocks()) max_nb = w6n_overlap_blocks();
    const int64_t first_c     = std::min<int64_t>(M, (int64_t)max_chunk_rows);
    const int64_t first_np    = (((first_c + h.world - 1) / h.world) + 1) / 2;
    const uint32_t nblk    = std::min<uint32_t>(max_nb, std::max<uint32_t>(1u, (uint32_t)first_np));
    const bool ch          = (r4d_geti_or(a, "chain", 0) != 0) &&
                             (w6n_chain_unbounded() || (nblk * lat_waves <= 384u));
    const bool wf32        = (tw->dtype == RAD_F32);
    const hipStream_t st   = (hipStream_t)s;
    const W6PeerTab* const pt = reinterpret_cast<const W6PeerTab*>(h.peer_tab);
    const int64_t gate  = w6n_link_gate(a);
    const int64_t early = h.host ? 0L : gate;
    long long* const lg_ptr    = early ? reinterpret_cast<long long*>(early) : nullptr;
    unsigned int* const gc_ptr = early ? (h.seq_ctrs + 2u * cap_nbw) : nullptr;

    W6LatRmsKargs ka{};
    std::memset(&ka, 0, sizeof(ka));
    ka.x = (uint16_t*)tx->data; ka.res = res_ptr; ka.w = tw->data;
    ka.q8 = (int8_t*)tq->data; ka.s8 = (float*)ts8->data; ka.ob = ob_ptr;
    ka.ptab = pt; ka.my_scratch = (char*)h.my_scratch; ka.loc_pack = (char*)h.loc_pack;
    ka.my_flags = h.my_flags; ka.seq_ctrs = h.seq_ctrs;
    ka.link_gate = lg_ptr; ka.gate_ctr = gc_ptr;
    ka.M = (uint32_t)M; ka.max_chunk_rows = max_chunk_rows;
    ka.x_ld = (uint32_t)tx->stride[0]; ka.res_ld = res_ld;
    ka.q_ld = (uint32_t)tq->stride[0]; ka.sc_ld = (uint32_t)ts8->stride[0]; ka.ob_ld = ob_ld;
    ka.eps = eps; ka.wadd = wadd;
    ka.slot_bytes = (uint32_t)h.slot_bytes; ka.loc_slot_bytes = (uint32_t)h.loc_slot_bytes;
    ka.nbw = cap_nbw; ka.rank = h.rank; ka._pad = 0u;

    int rc = RAD_OK;
#define W6L_EMIT(NL_, WS_, WF_, SUB_, CH_)                                                       \
    do {                                                                                         \
        constexpr uint32_t kThr_ = (uint32_t)((NL_) / 256 * 32);                                 \
        constexpr int kTag_ = 128 + ((((NL_) == 1536) ? 1 : 0) | ((((WS_) == 8) ? 1 : 0) << 1) | \
                                     ((WF_) ? 4 : 0) | (((SUB_) - 1) << 3) |                     \
                                     ((CH_::on) ? 16 : 0));                                      \
        const uint32_t k_nb = std::min<uint32_t>(                                                \
            nblk, w6n_coresident_cap<kTag_>(                                                     \
                      ar_nrank_rmsnorm_had_quant_wht6_kernel<NL_, WS_, WF_, SUB_, CH_>,          \
                      (int)kThr_));                                                              \
        rc = R4D_EMIT(st, (ar_nrank_rmsnorm_had_quant_wht6_kernel<NL_, WS_, WF_, SUB_, CH_>),    \
                      dim3(k_nb), dim3(kThr_), 0, ka);                                           \
    } while (0)
#define W6L_C(NL_, WS_, WF_, SUB_) \
    do { if (ch) W6L_EMIT(NL_, WS_, WF_, SUB_, r4dchain); \
         else    W6L_EMIT(NL_, WS_, WF_, SUB_, R4dUnchained); } while (0)
#define W6L_DISPATCH(NL_, WS_) do { \
    if (wf32) { \
        if (grp == 256) W6L_C(NL_, WS_, true, 2); \
        else            W6L_C(NL_, WS_, true, 1); \
    } else { \
        if (grp == 256) W6L_C(NL_, WS_, false, 2); \
        else            W6L_C(NL_, WS_, false, 1); \
    } \
} while (0)
    if (n == 768) {
        if (h.world == 4) W6L_DISPATCH(768, 4);
        else              W6L_DISPATCH(768, 8);
    } else {
        if (h.world == 4) W6L_DISPATCH(1536, 4);
        else              W6L_DISPATCH(1536, 8);
    }
#undef W6L_DISPATCH
#undef W6L_C
#undef W6L_EMIT
    if (rc != RAD_OK) return rc;
    return early ? RAD_LINK_ENDED : RAD_OK;
}
