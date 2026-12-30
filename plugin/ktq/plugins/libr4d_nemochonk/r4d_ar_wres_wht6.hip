// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance libr4d/r4d_ar_oneshot_2rank_wht6.h (v2.11.0).
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_ar_wres_wht6.hip: Fused 2-rank WHT6 (6-bit Walsh-Hadamard rotated) all-reduce
 * + wide-residual write + 1-port / 2-port RMSNorm/FWHT128/i8g or final WideReadout RMSNorm
 * for NemoChonk prefill (M >= 65, n = 3072, world_size = 2, g in {128, 256}).
 *
 * Wire format (both P2P and pinned host-mailbox twins):
 *   - GROUP = 64, BITS = 6, EPL = 8, LPG = 8 (4 groups/wave32 = 256 elems/wave).
 *   - Each wave32 owns column slice [wave*256, wave*256+256) of a row, matching WHT6
 *     (4 groups x 64), wres_write (16B coalesced S), and FWHT128+i8g (2x128/wave).
 *   - Consecutive row pairs (r0=2*rp, r1=2*rp+1) pack 16 x 6-bit symbols = 96 bits = 3 uint32
 *     words per lane (coalesced 128B transactions per wave, odd tail row padded with zeros).
 *   - Scales store bf16 (peer) and rounded f32 (local loc_pack) in the second half of slot_bytes.
 *   - Uses r4d_ar_word_handshake + checksum + host-mailbox VRAM mirror (r4d_archk_keep/moved).
 *   - Uses nontemporal 16B loads/stores on S when M * streams * n * 2 >= 24 MiB.
 */

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "r4d_ar_seq.h"
#ifndef R4D_ARCHK_U16
#define R4D_ARCHK_U16 0x80000000u
#endif
#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_q8.h"
#include "r4d_plugin.h"

/* Entry scalar D-cache flush for pre-wait link wake and immutable coefficient preload under GFX12
 * kernarg-ring reuse. Splits the entry basic block on an opaque uniform SGPR predicate so LLVM
 * sinks all kernarg s_loads from s[0:1] behind s_dcache_inv + s_wait_kmcnt 0x0 (Rule 1). */
#if !defined(R4D_CHAIN_SURVEY_NO_SCALAR)
#if defined(__GFX12__)
#define W6_CHAIN_PREWAIT_FLUSH()                                               \
    do {                                                                       \
        r4d_chain_flush_scalar();                                              \
        unsigned r4d_z_ = 0u;                                                  \
        asm volatile("" : "+s"(r4d_z_));                                       \
        if (__builtin_expect(r4d_z_ != 0u, 0)) return;                         \
    } while (0)
#else
#define W6_CHAIN_PREWAIT_FLUSH() do { r4d_chain_flush_scalar(); } while (0)
#endif
#else
#define W6_CHAIN_PREWAIT_FLUSH() do {} while (0)
#endif

namespace {

constexpr int      kMaxStreams = 8;
constexpr int      kN          = 3072;
constexpr int      kWht6Group  = 64;
constexpr int      kWht6Bits   = 6;
constexpr int      kWht6Epl    = 8;
constexpr int      kWht6Lpg    = 8;        /* kWht6Group / kWht6Epl */
constexpr int      kWht6Gpw    = 4;        /* 32 * 8 / 64 */
constexpr int      kWht6GrpRow = kN / kWht6Group; /* 48 */
constexpr int      kWht6Waves     = 12;       /* 12 waves x 256 elems = 3072 */
constexpr uint32_t kWht6Thr       = 384;      /* kWht6Waves * 32 */
constexpr int      kLatN          = 768;
constexpr int      kLatWht6GrpRow = kLatN / kWht6Group; /* 12 */
constexpr int      kLatWht6Waves  = 3;        /* 3 waves x 256 elems = 768 */
constexpr uint32_t kLatWht6Thr    = 96;       /* kLatWht6Waves * 32 */
constexpr int64_t     kPairPayBytes     = (int64_t)kWht6Waves * 96L * 4L;    /* 4608 B */
constexpr int64_t     kLatPairPayBytes  = (int64_t)kLatWht6Waves * 96L * 4L; /* 1152 B */
constexpr int64_t     kNtSBytes      = 24L * 1024L * 1024L;

#ifndef RAD_LINK_ENDED
#define RAD_LINK_ENDED 1
#endif

static int64_t w6_link_gate(const RadArgs* a) {
    long long g = 0;
    return rad_args_geti(a, "link_gate", &g) ? (int64_t)g : 0L;
}

constexpr uint32_t kLatWht6MaxBlks     = 64;
/* Workgroups of an all-reduce that runs beside other work (overlap = 1). The env overrides both. */
constexpr uint32_t kWht6OverlapBlks    = 32;
constexpr uint32_t kLatWht6OverlapBlks = 32; /* 3 waves each: at 8 it outlived the shared expert */

uint32_t w6_overlap_blocks(uint32_t dflt) {
    static const uint32_t env = []() -> uint32_t {
        const char* s = std::getenv("RADIANCE_NEMO_WHT6_OVERLAP_BLOCKS");
        if (!s || !*s) return 0u;
        const int64_t x = std::strtol(s, nullptr, 10);
        if (x < 1L) return 1u;
        if (x > 32L) return 32u;
        return (uint32_t)x;
    }();
    return env ? env : dflt;
}

bool w6_chain_unbounded() {
    static const bool on = []() {
        const char* e = std::getenv("RADIANCE_CHAIN_UNBOUNDED");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

inline int64_t w6_align16(int64_t v) { return (v + 15L) & ~15L; }

/* Constant-payload pre-wait link wake: runs behind W6_CHAIN_PREWAIT_FLUSH() before
 * r4d_chain_wait(), avoiding a divergent blockIdx.x PHI across tid == 0. */
__device__ __forceinline__ void w6_link_wake(unsigned int* peer_flags, unsigned int nbw) {
    if (threadIdx.x == 0u)
        __hip_atomic_store(&peer_flags[3u * nbw], 1u, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ long long w6_link_word(const long long* gate, unsigned int tid) {
    return gate && tid == 0u
        ? __hip_atomic_load(gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
        : 0LL;
}

__device__ __forceinline__ void w6_link_landed(long long* gate, long long word,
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

__device__ __forceinline__ uint16_t w6_rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}
__device__ __forceinline__ float w6_bf_f32(uint16_t h) {
    return bf16_to_f32(h);
}
__device__ __forceinline__ float w6_rnd_bf16(float f) {
    return w6_bf_f32(w6_rne_bf16(f));
}
__device__ __forceinline__ float w6_bf16_round_scale(float v) {
    unsigned u = __float_as_uint(v);
    const unsigned lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return __uint_as_float(u & 0xffff0000u);
}
__device__ __forceinline__ float w6_sigm_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float w6_coef_f32(const void* p, int is_bf16, int64_t st, int k) {
    return is_bf16 ? w6_bf_f32(((const uint16_t*)p)[(int64_t)k * st])
                   : ((const float*)p)[(int64_t)k * st];
}
__device__ __forceinline__ r4d_u32x4 w6_load_u4(const void* p, int nt) {
    if (nt) return __builtin_nontemporal_load(reinterpret_cast<const r4d_u32x4*>(p));
    return *reinterpret_cast<const r4d_u32x4*>(p);
}
__device__ __forceinline__ void w6_store_u4(void* p, r4d_u32x4 v, int nt) {
    if (nt) __builtin_nontemporal_store(v, reinterpret_cast<r4d_u32x4*>(p));
    else    *reinterpret_cast<r4d_u32x4*>(p) = v;
}
__device__ __forceinline__ void w6_fold2_bf16_s(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint4 b)
{
    a0 = bf16_pack_hi(bf16_hi_rne_nan(bf16w_lo(a0) + bf16w_lo(b.x)),
                      bf16_hi_rne_nan(bf16w_hi(a0) + bf16w_hi(b.x)));
    a1 = bf16_pack_hi(bf16_hi_rne_nan(bf16w_lo(a1) + bf16w_lo(b.y)),
                      bf16_hi_rne_nan(bf16w_hi(a1) + bf16w_hi(b.y)));
    a2 = bf16_pack_hi(bf16_hi_rne_nan(bf16w_lo(a2) + bf16w_lo(b.z)),
                      bf16_hi_rne_nan(bf16w_hi(a2) + bf16w_hi(b.z)));
    a3 = bf16_pack_hi(bf16_hi_rne_nan(bf16w_lo(a3) + bf16w_lo(b.w)),
                      bf16_hi_rne_nan(bf16w_hi(a3) + bf16w_hi(b.w)));
}
__device__ __forceinline__ float w6_wave_sum_f(float v) {
    v = r4d_dpp_xor_add<0x161>(v);
    v = r4d_dpp_xor_add<0x162>(v);
    v = r4d_dpp_xor_add<0x164>(v);
    v = r4d_dpp_xor_add<0x168>(v);
    v += swap16(v);
    return v;
}

/* Orthonormal 64-wide WHT over 8 lanes x 8 elems/lane. FMA contraction disabled so both ranks
 * remain bit-identical across opposite operand order on the reduce step. */
template <int M>
__device__ __forceinline__ void w6_xstage(float (&v)[kWht6Epl], int lig) {
#pragma clang fp contract(off)
    const unsigned int sm = (lig & M) ? 0x80000000u : 0u;
#pragma unroll
    for (int i = 0; i < kWht6Epl; ++i) {
        const float o = r4d_xor_lane<M>(v[i]);
        v[i] = __int_as_float(__float_as_int(v[i]) ^ sm) + o;
    }
}

__device__ __forceinline__ void w6_wht64(float (&v)[kWht6Epl], int lig) {
#pragma clang fp contract(off)
#pragma unroll
    for (int h = 1; h < kWht6Epl; h <<= 1) {
#pragma unroll
        for (int i = 0; i < kWht6Epl; ++i) {
            if ((i & h) == 0) {
                const float x = v[i], y = v[i ^ h];
                v[i]     = x + y;
                v[i ^ h] = x - y;
            }
        }
    }
    w6_xstage<1>(v, lig);
    w6_xstage<2>(v, lig);
    w6_xstage<4>(v, lig);
    const float nrm = rsqrtf((float)kWht6Group);
#pragma unroll
    for (int i = 0; i < kWht6Epl; ++i) v[i] *= nrm;
}

template <int T_SLOT, int I>
__device__ __forceinline__ void w6_pack_sym(
    unsigned int sym, uint32_t& a0, uint32_t& a1, uint32_t& a2)
{
    constexpr int bit = (T_SLOT * kWht6Epl + I) * kWht6Bits;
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

template <int T_SLOT, int I>
__device__ __forceinline__ unsigned int w6_extract_sym(
    uint32_t w0, uint32_t w1, uint32_t w2)
{
    constexpr int bit = (T_SLOT * kWht6Epl + I) * kWht6Bits;
    constexpr int wi  = bit >> 5;
    constexpr int bo  = bit & 31;
    unsigned int ps = 0u;
    if constexpr (wi == 0) {
        ps = w0 >> bo;
        if constexpr (bo + kWht6Bits > 32) ps |= w1 << (32 - bo);
    } else if constexpr (wi == 1) {
        ps = w1 >> bo;
        if constexpr (bo + kWht6Bits > 32) ps |= w2 << (32 - bo);
    } else {
        ps = w2 >> bo;
    }
    return ps & ((1u << kWht6Bits) - 1u);
}

template <int T_SLOT>
__device__ __forceinline__ void w6_quant_pack_row_s(
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
    bool valid_row, int g, int lig,
    uint16_t* p_sc, float* l_sc,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, unsigned int& hck)
{
    float v[kWht6Epl];
    v[0] = w6_bf_f32((uint16_t)u0);         v[1] = w6_bf_f32((uint16_t)(u0 >> 16));
    v[2] = w6_bf_f32((uint16_t)u1);         v[3] = w6_bf_f32((uint16_t)(u1 >> 16));
    v[4] = w6_bf_f32((uint16_t)u2);         v[5] = w6_bf_f32((uint16_t)(u2 >> 16));
    v[6] = w6_bf_f32((uint16_t)u3);         v[7] = w6_bf_f32((uint16_t)(u3 >> 16));
    w6_wht64(v, lig);
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < kWht6Epl; ++i) a = fmaxf(a, fabsf(v[i]));
    a = fmaxf(a, r4d_xor_lane<1>(a));
    a = fmaxf(a, r4d_xor_lane<2>(a));
    a = fmaxf(a, r4d_xor_lane<4>(a));
    constexpr int qmin = -(1 << (kWht6Bits - 1));   /* -32 */
    constexpr int qmax = (1 << (kWht6Bits - 1)) - 1; /* 31 */
    float sc = (a > 0.0f) ? w6_bf16_round_scale(a * (1.0f / (float)qmax)) : 1.0f;
    if (!(sc > 0.0f)) sc = 1.0f;
    if (lig == 0 && valid_row) {
        const uint16_t sc16 = (uint16_t)(__float_as_uint(sc) >> 16);
        p_sc[g] = sc16;
        l_sc[g] = sc;
        hck += r4d_archk_mix((unsigned int)sc16, R4D_ARCHK_U16 + (unsigned int)g);
    }
    const float inv = 1.0f / sc;
    w6_pack_sym<T_SLOT, 0>((unsigned int)(min(max((int)rintf(v[0] * inv), qmin), qmax) - qmin), a0, a1, a2);
    w6_pack_sym<T_SLOT, 1>((unsigned int)(min(max((int)rintf(v[1] * inv), qmin), qmax) - qmin), a0, a1, a2);
    w6_pack_sym<T_SLOT, 2>((unsigned int)(min(max((int)rintf(v[2] * inv), qmin), qmax) - qmin), a0, a1, a2);
    w6_pack_sym<T_SLOT, 3>((unsigned int)(min(max((int)rintf(v[3] * inv), qmin), qmax) - qmin), a0, a1, a2);
    w6_pack_sym<T_SLOT, 4>((unsigned int)(min(max((int)rintf(v[4] * inv), qmin), qmax) - qmin), a0, a1, a2);
    w6_pack_sym<T_SLOT, 5>((unsigned int)(min(max((int)rintf(v[5] * inv), qmin), qmax) - qmin), a0, a1, a2);
    w6_pack_sym<T_SLOT, 6>((unsigned int)(min(max((int)rintf(v[6] * inv), qmin), qmax) - qmin), a0, a1, a2);
    w6_pack_sym<T_SLOT, 7>((unsigned int)(min(max((int)rintf(v[7] * inv), qmin), qmax) - qmin), a0, a1, a2);
}

/* Exact stock wht6_reduce_chunk rounding: sum pv + lv in f32 (no FMA contraction),
 * apply orthonormal WHT64 in f32, then round once to bf16. */
template <int T_SLOT>
__device__ __forceinline__ void w6_unpack_reduce_exact_s(
    uint32_t p0, uint32_t p1, uint32_t p2,
    uint32_t l0, uint32_t l1, uint32_t l2,
    float psc, float lsc, int lig, float (&v)[kWht6Epl])
{
#pragma clang fp contract(off)
    constexpr int qmin = -(1 << (kWht6Bits - 1));
    v[0] = (float)((int)w6_extract_sym<T_SLOT, 0>(p0, p1, p2) + qmin) * psc
         + (float)((int)w6_extract_sym<T_SLOT, 0>(l0, l1, l2) + qmin) * lsc;
    v[1] = (float)((int)w6_extract_sym<T_SLOT, 1>(p0, p1, p2) + qmin) * psc
         + (float)((int)w6_extract_sym<T_SLOT, 1>(l0, l1, l2) + qmin) * lsc;
    v[2] = (float)((int)w6_extract_sym<T_SLOT, 2>(p0, p1, p2) + qmin) * psc
         + (float)((int)w6_extract_sym<T_SLOT, 2>(l0, l1, l2) + qmin) * lsc;
    v[3] = (float)((int)w6_extract_sym<T_SLOT, 3>(p0, p1, p2) + qmin) * psc
         + (float)((int)w6_extract_sym<T_SLOT, 3>(l0, l1, l2) + qmin) * lsc;
    v[4] = (float)((int)w6_extract_sym<T_SLOT, 4>(p0, p1, p2) + qmin) * psc
         + (float)((int)w6_extract_sym<T_SLOT, 4>(l0, l1, l2) + qmin) * lsc;
    v[5] = (float)((int)w6_extract_sym<T_SLOT, 5>(p0, p1, p2) + qmin) * psc
         + (float)((int)w6_extract_sym<T_SLOT, 5>(l0, l1, l2) + qmin) * lsc;
    v[6] = (float)((int)w6_extract_sym<T_SLOT, 6>(p0, p1, p2) + qmin) * psc
         + (float)((int)w6_extract_sym<T_SLOT, 6>(l0, l1, l2) + qmin) * lsc;
    v[7] = (float)((int)w6_extract_sym<T_SLOT, 7>(p0, p1, p2) + qmin) * psc
         + (float)((int)w6_extract_sym<T_SLOT, 7>(l0, l1, l2) + qmin) * lsc;
    w6_wht64(v, lig);
#pragma unroll
    for (int i = 0; i < kWht6Epl; ++i) v[i] = w6_rnd_bf16(v[i]);
}

/* Exact 128-wide Walsh-Hadamard transform over 16 sub-lanes x 8 consecutive elems/lane. */
__device__ __forceinline__ void w6_fwht128_8(float (&v)[8], int lane) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i]     = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
    r4d_fwht_xstage<8, 1>(v, lane);
    r4d_fwht_xstage<8, 2>(v, lane);
    r4d_fwht_xstage<8, 4>(v, lane);
    r4d_fwht_xstage<8, 8>(v, lane);
}

template <int SUB>
__device__ __forceinline__ void w6_emit_port_g(
    const float (&rd)[8], float rs, float4 g0, float4 g1,
    int8_t* __restrict__ q8, float* __restrict__ s8, uint16_t* __restrict__ xo,
    uint32_t row, uint32_t tid, int wave, int lane,
    int64_t q_ld, int64_t sc_ld, int64_t x_ld)
{
    const uint32_t c0 = tid * 8u;
    const float gw[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
    float v[8];
    uint16_t ob[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint16_t hb = w6_rne_bf16((rd[j] * rs) * gw[j]);
        ob[j] = hb;
        v[j]  = w6_bf_f32(hb);
    }
    if (xo) {
        const uint4 ou = make_uint4(
            (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
            (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
            (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
            (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
        *(uint4*)(xo + (int64_t)row * x_ld + c0) = ou;
    }
    w6_fwht128_8(v, lane);
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(v[j]));
    mx = (SUB == 2) ? r4d_wave_max(mx) : r4d_xor_max<16>(mx);
    const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
    const float inv = 1.0f / sc;
    if constexpr (SUB == 2) {
        if (lane == 0) s8[(int64_t)row * sc_ld + wave] = sc;
    } else {
        if ((lane & 15) == 0) s8[(int64_t)row * sc_ld + wave * 2 + (lane >> 4)] = sc;
    }
    const uint32_t pk0 = q8_pack4<true>(v[0], v[1], v[2], v[3], inv);
    const uint32_t pk1 = q8_pack4<true>(v[4], v[5], v[6], v[7], inv);
    *(uint2*)(q8 + (int64_t)row * q_ld + c0) = make_uint2(pk0, pk1);
}

__device__ __forceinline__ void w6_add_u2_if_post(
    float (&uv)[8], const uint16_t* u2, uint32_t row, uint32_t c0, int64_t u2_ld, int reduce_u2)
{
    if (!u2 || reduce_u2) return;
    const uint4 u2v = *(const uint4*)(u2 + (int64_t)row * u2_ld + c0);
    const uint32_t wb[4] = { u2v.x, u2v.y, u2v.z, u2v.w };
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uv[2 * q]     = w6_rnd_bf16(uv[2 * q]     + w6_bf_f32((uint16_t)wb[q]));
        uv[2 * q + 1] = w6_rnd_bf16(uv[2 * q + 1] + w6_bf_f32((uint16_t)(wb[q] >> 16)));
    }
}

__device__ __forceinline__ void w6_push_pairs(
    const uint16_t* u, const uint16_t* u2, int64_t u2_ld, int reduce_u2,
    uint32_t M, uint32_t rp0, uint32_t rp1, int wave, int lane, int lig, int gw, uint32_t c0,
    uint32_t* p_pay, uint16_t* p_sc, uint32_t* l_pay, float* l_sc, unsigned int& hck)
{
    for (uint32_t rp = rp0; rp < rp1; ++rp) {
        const uint32_t r0 = rp * 2u;
        const uint32_t r1 = r0 + 1u;
        const bool has1 = (r1 < M);
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u;

        const uint4 uv0 = *(const uint4*)(u + (int64_t)r0 * kN + c0);
        uint32_t u0_0 = uv0.x, u0_1 = uv0.y, u0_2 = uv0.z, u0_3 = uv0.w;
        if (u2 && reduce_u2) {
            w6_fold2_bf16_s(u0_0, u0_1, u0_2, u0_3, *(const uint4*)(u2 + (int64_t)r0 * u2_ld + c0));
        }
        const int g0 = (int)(r0 * kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
        w6_quant_pack_row_s<0>(u0_0, u0_1, u0_2, u0_3, true, g0, lig, p_sc, l_sc, a0, a1, a2, hck);

        uint32_t u1_0 = 0u, u1_1 = 0u, u1_2 = 0u, u1_3 = 0u;
        if (has1) {
            const uint4 uv1 = *(const uint4*)(u + (int64_t)r1 * kN + c0);
            u1_0 = uv1.x; u1_1 = uv1.y; u1_2 = uv1.z; u1_3 = uv1.w;
            if (u2 && reduce_u2) {
                w6_fold2_bf16_s(u1_0, u1_1, u1_2, u1_3, *(const uint4*)(u2 + (int64_t)r1 * u2_ld + c0));
            }
        }
        const int g1 = has1 ? (int)(r1 * kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw)) : 0;
        w6_quant_pack_row_s<1>(u1_0, u1_1, u1_2, u1_3, has1, g1, lig, p_sc, l_sc, a0, a1, a2, hck);

        const int64_t pbase = ((int64_t)rp * kWht6Waves + wave) * 96L + lane;
        p_pay[pbase + 0L]  = a0; l_pay[pbase + 0L]  = a0; hck += r4d_archk_mix(a0, (unsigned int)(pbase + 0L));
        p_pay[pbase + 32L] = a1; l_pay[pbase + 32L] = a1; hck += r4d_archk_mix(a1, (unsigned int)(pbase + 32L));
        p_pay[pbase + 64L] = a2; l_pay[pbase + 64L] = a2; hck += r4d_archk_mix(a2, (unsigned int)(pbase + 64L));
    }
}

__device__ __forceinline__ void w6_rehash_pairs(
    uint32_t M, uint32_t rp0, uint32_t rp1, int wave, int lane, int lig, int gw,
    const uint32_t* m_pay, const uint16_t* m_sc, int64_t md, unsigned int& hck)
{
    for (uint32_t rp = rp0; rp < rp1; ++rp) {
        const int64_t pbase = ((int64_t)rp * kWht6Waves + wave) * 96L + lane;
#pragma unroll
        for (int wi = 0; wi < 3; ++wi) {
            const int64_t o = pbase + (int64_t)wi * 32L;
            hck += r4d_archk_mix(r4d_archk_keep(&m_pay[o], md), (unsigned int)o);
        }
        const uint32_t r0 = rp * 2u;
        const uint32_t r1 = r0 + 1u;
        if (lig == 0) {
            const int g0 = (int)(r0 * kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
            hck += r4d_archk_mix((unsigned int)r4d_archk_keep(&m_sc[g0], md),
                                 R4D_ARCHK_U16 + (unsigned int)g0);
            if (r1 < M) {
                const int g1 = (int)(r1 * kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
                hck += r4d_archk_mix((unsigned int)r4d_archk_keep(&m_sc[g1], md),
                                     R4D_ARCHK_U16 + (unsigned int)g1);
            }
        }
    }
}

/* Kernel 1 & 2: Fused 2-rank WHT6 AR + wres_write + 1- or 2-port read/RMSNorm/FWHT128/i8g. */
template <int PORTS, int SUB, int FIXED_NS, class CH>
__global__ __launch_bounds__(kWht6Thr)
void ar_wres_write_read_wht6_i8g_kernel(
    const uint16_t* __restrict__ u,
    const uint16_t* __restrict__ u2,
    const void* __restrict__ wl,
    const void* __restrict__ rl,
    uint16_t* __restrict__ S,
    const void* __restrict__ r1_l, const float* __restrict__ w1_g,
    const void* __restrict__ r2_l, const float* __restrict__ w2_g,
    int8_t* __restrict__ q8_1, float* __restrict__ s8_1, uint16_t* __restrict__ x_1,
    int8_t* __restrict__ q8_2, float* __restrict__ s8_2, uint16_t* __restrict__ x_2,
    uint32_t M, int ns, int use_nt_s,
    int64_t u2_ld, int64_t s_ld,
    int64_t q1_ld, int64_t sc1_ld, int64_t x1_ld,
    int64_t q2_ld, int64_t sc2_ld, int64_t x2_ld,
    int w_bf16, int64_t w_st, int r_bf16, int64_t r_st, float mf,
    int r1_bf16, int64_t r1_st, int r2_bf16, int64_t r2_st, float eps, int reduce_u2,
    char* peer_scratch, const char* my_scratch, char* loc_pack,
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int* seq_ctrs,
    int64_t slot_bytes, int64_t scale_off_bytes, unsigned int nbw, int64_t stage,
    long long* link_gate, unsigned int* gate_ctr)
{
    if constexpr (CH::on) W6_CHAIN_PREWAIT_FLUSH();

    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_beta[kMaxStreams], s_gamma[kMaxStreams];
    __shared__ float s_f1[kMaxStreams], s_f2[kMaxStreams];
    __shared__ float s_ss1[2][kWht6Waves];
    __shared__ float s_ss2[2][kWht6Waves];

    const uint32_t bk   = blockIdx.x;
    const uint32_t nb   = gridDim.x;
    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);
    const int      lig  = lane & (kWht6Lpg - 1);
    const int      gw   = lane >> 3;
    const uint32_t c0   = tid * 8u;

    if (!stage) w6_link_wake(peer_flags, nbw);
    if (tid < (uint32_t)ns) {
        s_beta[tid]  = w6_rnd_bf16(2.0f * w6_sigm_f32(w6_coef_f32(wl, w_bf16, w_st, (int)tid)));
        const float fg = mf * w6_sigm_f32(-w6_coef_f32(rl, r_bf16, r_st, (int)tid));
        s_gamma[tid] = w6_rnd_bf16(1.0f - fg);
        s_f1[tid]    = w6_rnd_bf16(w6_sigm_f32(w6_coef_f32(r1_l, r1_bf16, r1_st, (int)tid)));
        if constexpr (PORTS == 2)
            s_f2[tid] = w6_rnd_bf16(w6_sigm_f32(w6_coef_f32(r2_l, r2_bf16, r2_st, (int)tid)));
    }
    if constexpr (CH::on) r4d_chain_wait();
    const long long gword = w6_link_word(link_gate, tid);

    const float4 g1_0 = *(const float4*)(w1_g + c0);
    const float4 g1_1 = *(const float4*)(w1_g + c0 + 4u);
    float4 g2_0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 g2_1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (PORTS == 2) {
        g2_0 = *(const float4*)(w2_g + c0);
        g2_1 = *(const float4*)(w2_g + c0 + 4u);
    }

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    char*       const pbase = peer_scratch + (size_t)s_slot * (size_t)slot_bytes;
    const char* const mbase = my_scratch   + (size_t)s_slot * (size_t)slot_bytes;
    char*       const lbase = loc_pack     + (size_t)s_slot * (size_t)slot_bytes;
    uint32_t*       const p_pay = reinterpret_cast<uint32_t*>(pbase);
    uint16_t*       const p_sc  = reinterpret_cast<uint16_t*>(pbase + scale_off_bytes);
    const uint32_t*       m_pay = reinterpret_cast<const uint32_t*>(mbase);
    const uint16_t*       m_sc  = reinterpret_cast<const uint16_t*>(mbase + scale_off_bytes);
    uint32_t*       const l_pay = reinterpret_cast<uint32_t*>(lbase);
    float*          const l_sc  = reinterpret_cast<float*>(lbase + scale_off_bytes);
    const int64_t            md    = r4d_archk_md(stage, my_scratch);

    const uint32_t n_pairs = (M + 1u) >> 1;
    const uint32_t rp0 = (uint32_t)(((uint64_t)bk * n_pairs) / nb);
    const uint32_t rp1 = (uint32_t)(((uint64_t)(bk + 1u) * n_pairs) / nb);

    r4d_ar_word_handshake(
        peer_flags, my_flags, nbw, s_slot, bk, sq,
        [&](unsigned int& hh) {
            w6_push_pairs(u, u2, u2_ld, reduce_u2, M, rp0, rp1, wave, lane, lig, gw, c0,
                          p_pay, p_sc, l_pay, l_sc, hh);
        },
        [&](unsigned int& hh) {
            w6_rehash_pairs(M, rp0, rp1, wave, lane, lig, gw, m_pay, m_sc, md, hh);
        });
    w6_link_landed(link_gate, gword, gate_ctr, nb, tid);
    if (md) {
        m_pay = r4d_archk_moved(m_pay, md);
        m_sc  = r4d_archk_moved(m_sc, md);
    }

    auto process_row = [&](uint32_t row, float (&uv)[8], uint32_t par) {
        w6_add_u2_if_post(uv, u2, row, c0, u2_ld, reduce_u2);

        uint16_t* const srow = S + (int64_t)row * s_ld;
        float a1[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        float a2[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

        auto step_stream = [&](int s) {
            uint16_t* const sp = srow + (int64_t)s * kN + c0;
            const r4d_u32x4 sw = w6_load_u4(sp, use_nt_s);
            const float gm = s_gamma[s], bt = s_beta[s];
            const float f1 = s_f1[s];
            const float f2 = (PORTS == 2) ? s_f2[s] : 0.0f;
            r4d_u32x4 out;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float k0 = w6_rnd_bf16(w6_bf_f32((uint16_t)sw[q]) * gm);
                const float k1 = w6_rnd_bf16(w6_bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                const uint16_t h0 = w6_rne_bf16(k0 + uv[2 * q] * bt);
                const uint16_t h1 = w6_rne_bf16(k1 + uv[2 * q + 1] * bt);
                out[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                const float sv0 = w6_bf_f32(h0);
                const float sv1 = w6_bf_f32(h1);
                a1[2 * q]     += f1 * sv0;
                a1[2 * q + 1] += f1 * sv1;
                if constexpr (PORTS == 2) {
                    a2[2 * q]     += f2 * sv0;
                    a2[2 * q + 1] += f2 * sv1;
                }
            }
            w6_store_u4(sp, out, use_nt_s);
        };

        if constexpr (FIXED_NS > 0) {
#pragma unroll
            for (int s = 0; s < FIXED_NS; ++s) step_stream(s);
        } else {
            for (int s = 0; s < ns; ++s) step_stream(s);
        }

        float rd1[8], rd2[8];
        float ss1 = 0.0f, ss2 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v1 = w6_rnd_bf16(a1[j]);
            rd1[j] = v1;
            ss1 = fmaf(v1, v1, ss1);
            if constexpr (PORTS == 2) {
                const float v2 = w6_rnd_bf16(a2[j]);
                rd2[j] = v2;
                ss2 = fmaf(v2, v2, ss2);
            }
        }
        ss1 = w6_wave_sum_f(ss1);
        if constexpr (PORTS == 2) ss2 = w6_wave_sum_f(ss2);
        if (lane == 0) {
            s_ss1[par][wave] = ss1;
            if constexpr (PORTS == 2) s_ss2[par][wave] = ss2;
        }
        lds_barrier();

        float t1 = 0.0f, t2 = 0.0f;
#pragma unroll
        for (int w = 0; w < kWht6Waves; ++w) {
            t1 += s_ss1[par][w];
            if constexpr (PORTS == 2) t2 += s_ss2[par][w];
        }
        const float rs1 = rsqrtf(t1 * (1.0f / (float)kN) + eps);
        w6_emit_port_g<SUB>(rd1, rs1, g1_0, g1_1, q8_1, s8_1, x_1, row, tid, wave, lane,
                            q1_ld, sc1_ld, x1_ld);
        if constexpr (PORTS == 2) {
            const float rs2 = rsqrtf(t2 * (1.0f / (float)kN) + eps);
            w6_emit_port_g<SUB>(rd2, rs2, g2_0, g2_1, q8_2, s8_2, x_2, row, tid, wave, lane,
                                q2_ld, sc2_ld, x2_ld);
        }
    };

    uint32_t par = 0u;
    for (uint32_t rp = rp0; rp < rp1; ++rp) {
        const int64_t pbase_r = ((int64_t)rp * kWht6Waves + wave) * 96L + lane;
        const uint32_t p0 = m_pay[pbase_r + 0L],  l0 = l_pay[pbase_r + 0L];
        const uint32_t p1 = m_pay[pbase_r + 32L], l1 = l_pay[pbase_r + 32L];
        const uint32_t p2 = m_pay[pbase_r + 64L], l2 = l_pay[pbase_r + 64L];
        const uint32_t r0 = rp * 2u;
        {
            const int g0 = (int)(r0 * kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
            float uv0[8];
            w6_unpack_reduce_exact_s<0>(p0, p1, p2, l0, l1, l2,
                                        __uint_as_float((uint32_t)m_sc[g0] << 16), l_sc[g0], lig, uv0);
            process_row(r0, uv0, par);
            par ^= 1u;
        }
        const uint32_t r1 = r0 + 1u;
        if (r1 < M) {
            const int g1 = (int)(r1 * kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
            float uv1[8];
            w6_unpack_reduce_exact_s<1>(p0, p1, p2, l0, l1, l2,
                                        __uint_as_float((uint32_t)m_sc[g1] << 16), l_sc[g1], lig, uv1);
            process_row(r1, uv1, par);
            par ^= 1u;
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* Kernel 3: Fused 2-rank WHT6 AR + wres_write + WideReadout + final RMSNorm (n=3072). */
template <int FIXED_NS, class CH>
__global__ __launch_bounds__(kWht6Thr)
void ar_wres_write_readout_wht6_rmsnorm_kernel(
    const uint16_t* __restrict__ u,
    const uint16_t* __restrict__ u2,
    const void* __restrict__ wl,
    const void* __restrict__ rl,
    uint16_t* __restrict__ S,
    const void* __restrict__ ro_l,
    const float* __restrict__ wo_g,
    uint16_t* __restrict__ y,
    uint32_t M, int ns, int use_nt_s,
    int64_t u2_ld, int64_t s_ld, int64_t y_ld,
    int w_bf16, int64_t w_st, int r_bf16, int64_t r_st, float mf,
    int ro_bf16, int64_t ro_st, float eps, int reduce_u2,
    char* peer_scratch, const char* my_scratch, char* loc_pack,
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int* seq_ctrs,
    int64_t slot_bytes, int64_t scale_off_bytes, unsigned int nbw, int64_t stage,
    long long* link_gate, unsigned int* gate_ctr)
{
    if constexpr (CH::on) W6_CHAIN_PREWAIT_FLUSH();

    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_beta[kMaxStreams], s_gamma[kMaxStreams], s_fo[kMaxStreams];
    __shared__ float s_ss[2][kWht6Waves];

    const uint32_t bk   = blockIdx.x;
    const uint32_t nb   = gridDim.x;
    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);
    const int      lig  = lane & (kWht6Lpg - 1);
    const int      gw   = lane >> 3;
    const uint32_t c0   = tid * 8u;

    if (!stage) w6_link_wake(peer_flags, nbw);
    if (tid < (uint32_t)ns) {
        s_beta[tid]  = w6_rnd_bf16(2.0f * w6_sigm_f32(w6_coef_f32(wl, w_bf16, w_st, (int)tid)));
        const float fg = mf * w6_sigm_f32(-w6_coef_f32(rl, r_bf16, r_st, (int)tid));
        s_gamma[tid] = w6_rnd_bf16(1.0f - fg);
        s_fo[tid]    = w6_rnd_bf16(w6_sigm_f32(w6_coef_f32(ro_l, ro_bf16, ro_st, (int)tid)));
    }
    if constexpr (CH::on) r4d_chain_wait();
    const long long gword = w6_link_word(link_gate, tid);

    const float4 g0 = *(const float4*)(wo_g + c0);
    const float4 g1 = *(const float4*)(wo_g + c0 + 4u);

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    char*       const pbase = peer_scratch + (size_t)s_slot * (size_t)slot_bytes;
    const char* const mbase = my_scratch   + (size_t)s_slot * (size_t)slot_bytes;
    char*       const lbase = loc_pack     + (size_t)s_slot * (size_t)slot_bytes;
    uint32_t*       const p_pay = reinterpret_cast<uint32_t*>(pbase);
    uint16_t*       const p_sc  = reinterpret_cast<uint16_t*>(pbase + scale_off_bytes);
    const uint32_t*       m_pay = reinterpret_cast<const uint32_t*>(mbase);
    const uint16_t*       m_sc  = reinterpret_cast<const uint16_t*>(mbase + scale_off_bytes);
    uint32_t*       const l_pay = reinterpret_cast<uint32_t*>(lbase);
    float*          const l_sc  = reinterpret_cast<float*>(lbase + scale_off_bytes);
    const int64_t            md    = r4d_archk_md(stage, my_scratch);

    const uint32_t n_pairs = (M + 1u) >> 1;
    const uint32_t rp0 = (uint32_t)(((uint64_t)bk * n_pairs) / nb);
    const uint32_t rp1 = (uint32_t)(((uint64_t)(bk + 1u) * n_pairs) / nb);

    r4d_ar_word_handshake(
        peer_flags, my_flags, nbw, s_slot, bk, sq,
        [&](unsigned int& hh) {
            w6_push_pairs(u, u2, u2_ld, reduce_u2, M, rp0, rp1, wave, lane, lig, gw, c0,
                          p_pay, p_sc, l_pay, l_sc, hh);
        },
        [&](unsigned int& hh) {
            w6_rehash_pairs(M, rp0, rp1, wave, lane, lig, gw, m_pay, m_sc, md, hh);
        });
    w6_link_landed(link_gate, gword, gate_ctr, nb, tid);
    if (md) {
        m_pay = r4d_archk_moved(m_pay, md);
        m_sc  = r4d_archk_moved(m_sc, md);
    }

    auto process_row = [&](uint32_t row, float (&uv)[8], uint32_t par) {
        w6_add_u2_if_post(uv, u2, row, c0, u2_ld, reduce_u2);

        uint16_t* const srow = S + (int64_t)row * s_ld;
        float a1[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

        auto step_stream = [&](int s) {
            uint16_t* const sp = srow + (int64_t)s * kN + c0;
            const r4d_u32x4 sw = w6_load_u4(sp, use_nt_s);
            const float gm = s_gamma[s], bt = s_beta[s], fo = s_fo[s];
            r4d_u32x4 out;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float k0 = w6_rnd_bf16(w6_bf_f32((uint16_t)sw[q]) * gm);
                const float k1 = w6_rnd_bf16(w6_bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                const uint16_t h0 = w6_rne_bf16(k0 + uv[2 * q] * bt);
                const uint16_t h1 = w6_rne_bf16(k1 + uv[2 * q + 1] * bt);
                out[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                a1[2 * q]     += fo * w6_bf_f32(h0);
                a1[2 * q + 1] += fo * w6_bf_f32(h1);
            }
            w6_store_u4(sp, out, use_nt_s);
        };

        if constexpr (FIXED_NS > 0) {
#pragma unroll
            for (int s = 0; s < FIXED_NS; ++s) step_stream(s);
        } else {
            for (int s = 0; s < ns; ++s) step_stream(s);
        }

        float rd[8];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = w6_rnd_bf16(a1[j]);
            rd[j] = v;
            ss = fmaf(v, v, ss);
        }
        ss = w6_wave_sum_f(ss);
        if (lane == 0) s_ss[par][wave] = ss;
        lds_barrier();

        float tt = 0.0f;
#pragma unroll
        for (int w = 0; w < kWht6Waves; ++w) tt += s_ss[par][w];
        const float rs = rsqrtf(tt * (1.0f / (float)kN) + eps);
        const float gw_v[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
        uint16_t ob[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) ob[j] = w6_rne_bf16((rd[j] * rs) * gw_v[j]);
        *(uint4*)(y + (int64_t)row * y_ld + c0) = make_uint4(
            (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
            (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
            (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
            (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
    };

    uint32_t par = 0u;
    for (uint32_t rp = rp0; rp < rp1; ++rp) {
        const int64_t pbase_r = ((int64_t)rp * kWht6Waves + wave) * 96L + lane;
        const uint32_t p0 = m_pay[pbase_r + 0L],  l0 = l_pay[pbase_r + 0L];
        const uint32_t p1 = m_pay[pbase_r + 32L], l1 = l_pay[pbase_r + 32L];
        const uint32_t p2 = m_pay[pbase_r + 64L], l2 = l_pay[pbase_r + 64L];
        const uint32_t r0 = rp * 2u;
        {
            const int g0 = (int)(r0 * kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
            float uv0[8];
            w6_unpack_reduce_exact_s<0>(p0, p1, p2, l0, l1, l2,
                                        __uint_as_float((uint32_t)m_sc[g0] << 16), l_sc[g0], lig, uv0);
            process_row(r0, uv0, par);
            par ^= 1u;
        }
        const uint32_t r1 = r0 + 1u;
        if (r1 < M) {
            const int g1 = (int)(r1 * kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
            float uv1[8];
            w6_unpack_reduce_exact_s<1>(p0, p1, p2, l0, l1, l2,
                                        __uint_as_float((uint32_t)m_sc[g1] << 16), l_sc[g1], lig, uv1);
            process_row(r1, uv1, par);
            par ^= 1u;
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* Kernel 4: Fused 2-rank WHT6 AR + optional residual add + RMSNorm + FWHT128 + i8g (n=768). */
__device__ __forceinline__ void w6_lat_push_pairs(
    const uint16_t* x, int64_t x_ld,
    uint32_t M, uint32_t rp0, uint32_t rp1, int wave, int lane, int lig, int gw, uint32_t c0,
    uint32_t* p_pay, uint16_t* p_sc, uint32_t* l_pay, float* l_sc, unsigned int& hck)
{
    for (uint32_t rp = rp0; rp < rp1; ++rp) {
        const uint32_t r0 = rp * 2u;
        const uint32_t r1 = r0 + 1u;
        const bool has1 = (r1 < M);
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u;

        const uint4 uv0 = *(const uint4*)(x + (int64_t)r0 * x_ld + c0);
        const int g0 = (int)(r0 * (uint32_t)kLatWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
        w6_quant_pack_row_s<0>(uv0.x, uv0.y, uv0.z, uv0.w, true, g0, lig, p_sc, l_sc, a0, a1, a2, hck);

        uint32_t u1_0 = 0u, u1_1 = 0u, u1_2 = 0u, u1_3 = 0u;
        if (has1) {
            const uint4 uv1 = *(const uint4*)(x + (int64_t)r1 * x_ld + c0);
            u1_0 = uv1.x; u1_1 = uv1.y; u1_2 = uv1.z; u1_3 = uv1.w;
        }
        const int g1 = has1 ? (int)(r1 * (uint32_t)kLatWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw)) : 0;
        w6_quant_pack_row_s<1>(u1_0, u1_1, u1_2, u1_3, has1, g1, lig, p_sc, l_sc, a0, a1, a2, hck);

        const int64_t pbase = ((int64_t)rp * kLatWht6Waves + wave) * 96L + lane;
        p_pay[pbase + 0L]  = a0; l_pay[pbase + 0L]  = a0; hck += r4d_archk_mix(a0, (unsigned int)(pbase + 0L));
        p_pay[pbase + 32L] = a1; l_pay[pbase + 32L] = a1; hck += r4d_archk_mix(a1, (unsigned int)(pbase + 32L));
        p_pay[pbase + 64L] = a2; l_pay[pbase + 64L] = a2; hck += r4d_archk_mix(a2, (unsigned int)(pbase + 64L));
    }
}

__device__ __forceinline__ void w6_lat_rehash_pairs(
    uint32_t M, uint32_t rp0, uint32_t rp1, int wave, int lane, int lig, int gw,
    const uint32_t* m_pay, const uint16_t* m_sc, int64_t md, unsigned int& hck)
{
    for (uint32_t rp = rp0; rp < rp1; ++rp) {
        const int64_t pbase = ((int64_t)rp * kLatWht6Waves + wave) * 96L + lane;
        hck += r4d_archk_mix(r4d_archk_keep(&m_pay[pbase + 0L], md), (unsigned int)(pbase + 0L));
        hck += r4d_archk_mix(r4d_archk_keep(&m_pay[pbase + 32L], md), (unsigned int)(pbase + 32L));
        hck += r4d_archk_mix(r4d_archk_keep(&m_pay[pbase + 64L], md), (unsigned int)(pbase + 64L));
        const uint32_t r0 = rp * 2u;
        const uint32_t r1 = r0 + 1u;
        if (lig == 0) {
            const int g0 = (int)(r0 * (uint32_t)kLatWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
            hck += r4d_archk_mix((unsigned int)r4d_archk_keep(&m_sc[g0], md),
                                 R4D_ARCHK_U16 + (unsigned int)g0);
            if (r1 < M) {
                const int g1 = (int)(r1 * (uint32_t)kLatWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
                hck += r4d_archk_mix((unsigned int)r4d_archk_keep(&m_sc[g1], md),
                                     R4D_ARCHK_U16 + (unsigned int)g1);
            }
        }
    }
}

template <bool WF32, int SUB, class CH>
__global__ __launch_bounds__(kLatWht6Thr)
void ar_2rank_rmsnorm_had_quant_wht6_kernel(
    uint16_t* __restrict__ x,
    uint16_t* __restrict__ res,
    const void* __restrict__ w,
    int8_t* __restrict__ q8,
    float* __restrict__ s8,
    uint16_t* __restrict__ ob,
    uint32_t M,
    int64_t x_ld, int64_t res_ld, int64_t q_ld, int64_t sc_ld, int64_t ob_ld,
    float eps, float wadd,
    char* peer_scratch, const char* my_scratch, char* loc_pack,
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int* seq_ctrs,
    int64_t slot_bytes, int64_t scale_off_bytes, unsigned int nbw, int64_t stage,
    long long* link_gate, unsigned int* gate_ctr)
{
    if constexpr (CH::on) W6_CHAIN_PREWAIT_FLUSH();
    if (!stage) w6_link_wake(peer_flags, nbw);
    if constexpr (CH::on) r4d_chain_wait();

    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_ss[2][kLatWht6Waves];

    const uint32_t bk   = blockIdx.x;
    const uint32_t nb   = gridDim.x;
    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);
    const int      lig  = lane & (kWht6Lpg - 1);
    const int      gw   = lane >> 3;
    const uint32_t c0   = tid * 8u;
    const long long gword = w6_link_word(link_gate, tid);

    float4 g0, g1;
    if constexpr (WF32) {
        const float4 w0 = *(const float4*)((const float*)w + c0);
        const float4 w1 = *(const float4*)((const float*)w + c0 + 4u);
        g0 = make_float4(w0.x + wadd, w0.y + wadd, w0.z + wadd, w0.w + wadd);
        g1 = make_float4(w1.x + wadd, w1.y + wadd, w1.z + wadd, w1.w + wadd);
    } else {
        const uint4 gv = *(const uint4*)((const uint16_t*)w + c0);
        g0 = make_float4(w6_bf_f32((uint16_t)gv.x) + wadd,
                         w6_bf_f32((uint16_t)(gv.x >> 16)) + wadd,
                         w6_bf_f32((uint16_t)gv.y) + wadd,
                         w6_bf_f32((uint16_t)(gv.y >> 16)) + wadd);
        g1 = make_float4(w6_bf_f32((uint16_t)gv.z) + wadd,
                         w6_bf_f32((uint16_t)(gv.z >> 16)) + wadd,
                         w6_bf_f32((uint16_t)gv.w) + wadd,
                         w6_bf_f32((uint16_t)(gv.w >> 16)) + wadd);
    }

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    char*       const pbase = peer_scratch + (size_t)s_slot * (size_t)slot_bytes;
    const char* const mbase = my_scratch   + (size_t)s_slot * (size_t)slot_bytes;
    char*       const lbase = loc_pack     + (size_t)s_slot * (size_t)slot_bytes;
    uint32_t*       const p_pay = reinterpret_cast<uint32_t*>(pbase);
    uint16_t*       const p_sc  = reinterpret_cast<uint16_t*>(pbase + scale_off_bytes);
    const uint32_t*       m_pay = reinterpret_cast<const uint32_t*>(mbase);
    const uint16_t*       m_sc  = reinterpret_cast<const uint16_t*>(mbase + scale_off_bytes);
    uint32_t*       const l_pay = reinterpret_cast<uint32_t*>(lbase);
    float*          const l_sc  = reinterpret_cast<float*>(lbase + scale_off_bytes);
    const int64_t            md    = r4d_archk_md(stage, my_scratch);

    const uint32_t n_pairs = (M + 1u) >> 1;
    const uint32_t rp0 = (uint32_t)(((uint64_t)bk * n_pairs) / nb);
    const uint32_t rp1 = (uint32_t)(((uint64_t)(bk + 1u) * n_pairs) / nb);

    r4d_ar_word_handshake(
        peer_flags, my_flags, nbw, s_slot, bk, sq,
        [&](unsigned int& hh) {
            w6_lat_push_pairs(x, x_ld, M, rp0, rp1, wave, lane, lig, gw, c0,
                              p_pay, p_sc, l_pay, l_sc, hh);
        },
        [&](unsigned int& hh) {
            w6_lat_rehash_pairs(M, rp0, rp1, wave, lane, lig, gw, m_pay, m_sc, md, hh);
        });
    w6_link_landed(link_gate, gword, gate_ctr, nb, tid);
    if (md) {
        m_pay = r4d_archk_moved(m_pay, md);
        m_sc  = r4d_archk_moved(m_sc, md);
    }

    auto process_lat_row = [&](uint32_t row, float (&uv)[8], uint32_t par) {
        *(uint4*)(x + (int64_t)row * x_ld + c0) = make_uint4(
            (uint32_t)w6_rne_bf16(uv[0]) | ((uint32_t)w6_rne_bf16(uv[1]) << 16),
            (uint32_t)w6_rne_bf16(uv[2]) | ((uint32_t)w6_rne_bf16(uv[3]) << 16),
            (uint32_t)w6_rne_bf16(uv[4]) | ((uint32_t)w6_rne_bf16(uv[5]) << 16),
            (uint32_t)w6_rne_bf16(uv[6]) | ((uint32_t)w6_rne_bf16(uv[7]) << 16));
        if (res) {
            uint16_t* const rr = res + (int64_t)row * res_ld + c0;
            const uint4 rv = *(const uint4*)rr;
            const uint16_t h0 = w6_rne_bf16(w6_bf_f32((uint16_t)rv.x) + uv[0]);
            const uint16_t h1 = w6_rne_bf16(w6_bf_f32((uint16_t)(rv.x >> 16)) + uv[1]);
            const uint16_t h2 = w6_rne_bf16(w6_bf_f32((uint16_t)rv.y) + uv[2]);
            const uint16_t h3 = w6_rne_bf16(w6_bf_f32((uint16_t)(rv.y >> 16)) + uv[3]);
            const uint16_t h4 = w6_rne_bf16(w6_bf_f32((uint16_t)rv.z) + uv[4]);
            const uint16_t h5 = w6_rne_bf16(w6_bf_f32((uint16_t)(rv.z >> 16)) + uv[5]);
            const uint16_t h6 = w6_rne_bf16(w6_bf_f32((uint16_t)rv.w) + uv[6]);
            const uint16_t h7 = w6_rne_bf16(w6_bf_f32((uint16_t)(rv.w >> 16)) + uv[7]);
            *(uint4*)rr = make_uint4(
                (uint32_t)h0 | ((uint32_t)h1 << 16),
                (uint32_t)h2 | ((uint32_t)h3 << 16),
                (uint32_t)h4 | ((uint32_t)h5 << 16),
                (uint32_t)h6 | ((uint32_t)h7 << 16));
            uv[0] = w6_bf_f32(h0); uv[1] = w6_bf_f32(h1);
            uv[2] = w6_bf_f32(h2); uv[3] = w6_bf_f32(h3);
            uv[4] = w6_bf_f32(h4); uv[5] = w6_bf_f32(h5);
            uv[6] = w6_bf_f32(h6); uv[7] = w6_bf_f32(h7);
        }
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) ss = fmaf(uv[j], uv[j], ss);
        ss = w6_wave_sum_f(ss);
        if (lane == 0) s_ss[par][wave] = ss;
        lds_barrier();

        const float tot = s_ss[par][0] + s_ss[par][1] + s_ss[par][2];
        const float rs  = rsqrtf(tot * (1.0f / (float)kLatN) + eps);
        w6_emit_port_g<SUB>(uv, rs, g0, g1, q8, s8, ob, row, tid, wave, lane, q_ld, sc_ld, ob_ld);
    };

    uint32_t par = 0u;
    for (uint32_t rp = rp0; rp < rp1; ++rp) {
        const int64_t pbase_r = ((int64_t)rp * kLatWht6Waves + wave) * 96L + lane;
        const uint32_t p0 = m_pay[pbase_r + 0L],  l0 = l_pay[pbase_r + 0L];
        const uint32_t p1 = m_pay[pbase_r + 32L], l1 = l_pay[pbase_r + 32L];
        const uint32_t p2 = m_pay[pbase_r + 64L], l2 = l_pay[pbase_r + 64L];
        const uint32_t r0 = rp * 2u;
        {
            const int g0 = (int)(r0 * (uint32_t)kLatWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
            float uv0[8];
            w6_unpack_reduce_exact_s<0>(p0, p1, p2, l0, l1, l2,
                                        __uint_as_float((uint32_t)m_sc[g0] << 16), l_sc[g0], lig, uv0);
            process_lat_row(r0, uv0, par);
            par ^= 1u;
        }
        const uint32_t r1 = r0 + 1u;
        if (r1 < M) {
            const int g1 = (int)(r1 * (uint32_t)kLatWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
            float uv1[8];
            w6_unpack_reduce_exact_s<1>(p0, p1, p2, l0, l1, l2,
                                        __uint_as_float((uint32_t)m_sc[g1] << 16), l_sc[g1], lig, uv1);
            process_lat_row(r1, uv1, par);
            par ^= 1u;
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

int w6_coef_ok(const RadTensor* t, int ns, int* is_bf16, int64_t* st) {
    if (!t || !t->data) return RAD_E_INVAL;
    if (t->dtype != RAD_F32 && t->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (r4d_numel(t) < ns) return RAD_E_SHAPE;
    *is_bf16 = (t->dtype == RAD_BF16);
    *st = (t->rank >= 1 && t->stride[t->rank - 1] > 0) ? (int64_t)t->stride[t->rank - 1] : 1L;
    return RAD_OK;
}

int ar_wres_write_read_wht6_impl(const RadArgs* a, RadStream s, int ports) {
    NemoArWht6Handles h{};
    if (r4d_nemo_ar_wht6_access(a->instance, &h) != RAD_OK) return R4D_NO(RAD_E_STATE);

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

    if (M < 1 || M > 65535 || n != kN || ns < 1 || ns > kMaxStreams || (grp != 128 && grp != 256))
        return R4D_NO(RAD_E_SHAPE);
    const int64_t n_pairs = (M + 1L) / 2L;
    const int64_t scale_off = w6_align16(n_pairs * kPairPayBytes);
    if (M * n > h.max_numel || scale_off + M * (int64_t)kWht6GrpRow * 4L > h.slot_bytes)
        return R4D_NO(RAD_E_SHAPE);
    if (tu->rank != 2 || tu->stride[1] != 1 || tu->stride[0] != n || ((uintptr_t)tu->data & 15u))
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
    if (w6_coef_ok(twl, ns, &w_bf16, &w_st) != RAD_OK ||
        w6_coef_ok(trl, ns, &r_bf16, &r_st) != RAD_OK ||
        w6_coef_ok(tr1, ns, &r1_bf16, &r1_st) != RAD_OK ||
        (ports == 2 && w6_coef_ok(tr2, ns, &r2_bf16, &r2_st) != RAD_OK))
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const int overlap = (r4d_geti_or(a, "overlap", 0) != 0) ? 1 : 0;
    const int use_nt_s = ((int64_t)M * (int64_t)ns * (int64_t)kN * 2L >= kNtSBytes) ? 1 : 0;
    const uint32_t cap_nbw = (uint32_t)h.max_blocks;
    uint32_t max_nb = cap_nbw;
    if (overlap) max_nb = std::min(max_nb, w6_overlap_blocks(kWht6OverlapBlks));
    if (ch && !w6_chain_unbounded() && max_nb > 384u / (uint32_t)kWht6Waves)
        max_nb = 384u / (uint32_t)kWht6Waves;
    const uint32_t nblk = (uint32_t)std::min<int64_t>((int64_t)max_nb, n_pairs);
    const hipStream_t st = (hipStream_t)s;
    const int64_t gate  = w6_link_gate(a);
    const int64_t early = h.host ? 0L : gate;
    long long* const lg_ptr    = early ? reinterpret_cast<long long*>(early) : nullptr;
    unsigned int* const gc_ptr = early ? (h.seq_ctrs + 2u * cap_nbw) : nullptr;

#define W6_EMIT(P, SUB, FNS, CH)                                                                   \
    R4D_EMIT(st, (ar_wres_write_read_wht6_i8g_kernel<P, SUB, FNS, CH>),                            \
             dim3(nblk), dim3(kWht6Thr), 0,                                                        \
             (const uint16_t*)tu->data, u2ptr, twl->data, trl->data, (uint16_t*)ts->data,          \
             tr1->data, (const float*)tw1->data,                                                   \
             (ports == 2) ? tr2->data : nullptr,                                                   \
             (ports == 2) ? (const float*)tw2->data : nullptr,                                     \
             (int8_t*)tq1->data, (float*)tc1->data, x1ptr,                                         \
             (ports == 2) ? (int8_t*)tq2->data : nullptr,                                          \
             (ports == 2) ? (float*)tc2->data : nullptr, x2ptr,                                    \
             (uint32_t)M, ns, use_nt_s, u2_ld, (int64_t)ts->stride[0],                                \
             (int64_t)tq1->stride[0], (int64_t)tc1->stride[0], x1_ld,                                    \
             (ports == 2) ? (int64_t)tq2->stride[0] : 0L,                                             \
             (ports == 2) ? (int64_t)tc2->stride[0] : 0L, x2_ld,                                      \
             w_bf16, w_st, r_bf16, r_st, mf, r1_bf16, r1_st, r2_bf16, r2_st, eps, red_u2,          \
             (char*)h.peer_scratch, (const char*)h.my_scratch, (char*)h.loc_pack,                  \
             h.peer_flags, h.my_flags, h.seq_ctrs, h.slot_bytes, scale_off,                        \
             cap_nbw, h.stage, lg_ptr, gc_ptr)

    int rc = RAD_OK;
    if (ns == 3) {
        if (ports == 2) {
            if (grp == 256) rc = ch ? W6_EMIT(2, 2, 3, r4dchain) : W6_EMIT(2, 2, 3, R4dUnchained);
            else            rc = ch ? W6_EMIT(2, 1, 3, r4dchain) : W6_EMIT(2, 1, 3, R4dUnchained);
        } else {
            if (grp == 256) rc = ch ? W6_EMIT(1, 2, 3, r4dchain) : W6_EMIT(1, 2, 3, R4dUnchained);
            else            rc = ch ? W6_EMIT(1, 1, 3, r4dchain) : W6_EMIT(1, 1, 3, R4dUnchained);
        }
    } else if (ports == 2) {
        if (grp == 256) rc = ch ? W6_EMIT(2, 2, 0, r4dchain) : W6_EMIT(2, 2, 0, R4dUnchained);
        else            rc = ch ? W6_EMIT(2, 1, 0, r4dchain) : W6_EMIT(2, 1, 0, R4dUnchained);
    } else {
        if (grp == 256) rc = ch ? W6_EMIT(1, 2, 0, r4dchain) : W6_EMIT(1, 2, 0, R4dUnchained);
        else            rc = ch ? W6_EMIT(1, 1, 0, r4dchain) : W6_EMIT(1, 1, 0, R4dUnchained);
    }
#undef W6_EMIT
    if (rc != RAD_OK) return rc;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

}  /* namespace */

extern "C" int r4d_rad_nemo_ar_wres_write_read_wht6_i8g(const RadArgs* a, RadStream s) {
    return ar_wres_write_read_wht6_impl(a, s, 1);
}

extern "C" int r4d_rad_nemo_ar_wres_write_read2_wht6_i8g(const RadArgs* a, RadStream s) {
    return ar_wres_write_read_wht6_impl(a, s, 2);
}

extern "C" int r4d_rad_nemo_ar_wres_write_readout_wht6_rmsnorm(const RadArgs* a, RadStream s) {
    NemoArWht6Handles h{};
    if (r4d_nemo_ar_wht6_access(a->instance, &h) != RAD_OK) return R4D_NO(RAD_E_STATE);
    if (a->n_t < 8) return R4D_NO(RAD_E_INVAL);

    const RadTensor* tu   = r4d_opt(a, 0);
    const RadTensor* tu2  = r4d_opt(a, 1);
    const RadTensor* twl  = r4d_opt(a, 2);
    const RadTensor* trl  = r4d_opt(a, 3);
    const RadTensor* ts   = r4d_opt(a, 4);
    const RadTensor* tro  = r4d_opt(a, 5);
    const RadTensor* two  = r4d_opt(a, 6);
    const RadTensor* ty   = r4d_opt(a, 7);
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

    if (M < 1 || M > 65535 || n != kN || ns < 1 || ns > kMaxStreams)
        return R4D_NO(RAD_E_SHAPE);
    const int64_t n_pairs = (M + 1L) / 2L;
    const int64_t scale_off = w6_align16(n_pairs * kPairPayBytes);
    if (M * n > h.max_numel || scale_off + M * (int64_t)kWht6GrpRow * 4L > h.slot_bytes)
        return R4D_NO(RAD_E_SHAPE);
    if (tu->rank != 2 || tu->stride[1] != 1 || tu->stride[0] != n || ((uintptr_t)tu->data & 15u))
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
    if (w6_coef_ok(twl, ns, &w_bf16, &w_st) != RAD_OK ||
        w6_coef_ok(trl, ns, &r_bf16, &r_st) != RAD_OK ||
        w6_coef_ok(tro, ns, &ro_bf16, &ro_st) != RAD_OK)
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const int overlap = (r4d_geti_or(a, "overlap", 0) != 0) ? 1 : 0;
    const int use_nt_s = ((int64_t)M * (int64_t)ns * (int64_t)kN * 2L >= kNtSBytes) ? 1 : 0;
    const uint32_t cap_nbw = (uint32_t)h.max_blocks;
    uint32_t max_nb = cap_nbw;
    if (overlap) max_nb = std::min(max_nb, w6_overlap_blocks(kWht6OverlapBlks));
    if (ch && !w6_chain_unbounded() && max_nb > 384u / (uint32_t)kWht6Waves)
        max_nb = 384u / (uint32_t)kWht6Waves;
    const uint32_t nblk = (uint32_t)std::min<int64_t>((int64_t)max_nb, n_pairs);
    const hipStream_t st = (hipStream_t)s;
    const int64_t gate  = w6_link_gate(a);
    const int64_t early = h.host ? 0L : gate;
    long long* const lg_ptr    = early ? reinterpret_cast<long long*>(early) : nullptr;
    unsigned int* const gc_ptr = early ? (h.seq_ctrs + 2u * cap_nbw) : nullptr;

#define W6_RO_EMIT(FNS, CH)                                                                        \
    R4D_EMIT(st, (ar_wres_write_readout_wht6_rmsnorm_kernel<FNS, CH>),                             \
             dim3(nblk), dim3(kWht6Thr), 0,                                                        \
             (const uint16_t*)tu->data, u2ptr, twl->data, trl->data, (uint16_t*)ts->data,          \
             tro->data, (const float*)two->data, (uint16_t*)ty->data,                              \
             (uint32_t)M, ns, use_nt_s, u2_ld, (int64_t)ts->stride[0], (int64_t)ty->stride[0],           \
             w_bf16, w_st, r_bf16, r_st, mf, ro_bf16, ro_st, eps, red_u2,                          \
             (char*)h.peer_scratch, (const char*)h.my_scratch, (char*)h.loc_pack,                  \
             h.peer_flags, h.my_flags, h.seq_ctrs, h.slot_bytes, scale_off,                        \
             cap_nbw, h.stage, lg_ptr, gc_ptr)

    const int rc = (ns == 3)
        ? (ch ? W6_RO_EMIT(3, r4dchain) : W6_RO_EMIT(3, R4dUnchained))
        : (ch ? W6_RO_EMIT(0, r4dchain) : W6_RO_EMIT(0, R4dUnchained));
#undef W6_RO_EMIT
    if (rc != RAD_OK) return rc;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r4d_rad_nemo_ar_rmsnorm_had_quant_wht6_i8g(const RadArgs* a, RadStream s) {
    NemoArWht6Handles h{};
    if (r4d_nemo_ar_wht6_access(a->instance, &h) != RAD_OK) return R4D_NO(RAD_E_STATE);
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
    if (r4d_geti_or(a, "world_size", 2) != 2) return R4D_NO(RAD_E_SHAPE);
    if (const char* dt = r4d_gets(a, "dtype"))
        if (*dt && std::strcmp(dt, "bf16") != 0) return R4D_NO(RAD_E_DTYPE);

    const int64_t n     = (int64_t)r4d_geti_or(a, "n", (int64_t)kLatN);
    const int64_t grp   = (int64_t)r4d_geti_or(a, "group", 128);
    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    if (n != (int64_t)kLatN || (grp != 128 && grp != 256)) return R4D_NO(RAD_E_SHAPE);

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

    int64_t res_ld = 0L;
    if (res_ptr) {
        if (trs->rank != 2 || trs->stride[1] != 1 || (int64_t)trs->shape[0] < M ||
            (int64_t)trs->shape[1] < n)
            return R4D_NO(RAD_E_SHAPE);
        if (((uintptr_t)res_ptr & 15u) || (trs->stride[0] & 7)) return R4D_NO(RAD_E_ALIGN);
        res_ld = (int64_t)trs->stride[0];
    }
    int64_t ob_ld = 0L;
    if (ob_ptr) {
        if (tob->rank != 2 || tob->stride[1] != 1 || (int64_t)tob->shape[0] < M ||
            (int64_t)tob->shape[1] < n)
            return R4D_NO(RAD_E_SHAPE);
        if (((uintptr_t)ob_ptr & 15u) || (tob->stride[0] & 7)) return R4D_NO(RAD_E_ALIGN);
        ob_ld = (int64_t)tob->stride[0];
    }

    const int64_t n_pairs   = (M + 1L) / 2L;
    const int64_t scale_off = w6_align16(n_pairs * kLatPairPayBytes);
    if (M * n > h.max_numel || scale_off + M * (int64_t)kLatWht6GrpRow * 4L > h.slot_bytes)
        return R4D_NO(RAD_E_SHAPE);

    const bool ch          = r4d_geti_or(a, "chain", 0) != 0;
    const int overlap      = (r4d_geti_or(a, "overlap", 0) != 0) ? 1 : 0;
    const uint32_t cap_nbw = (uint32_t)h.max_blocks;
    uint32_t max_nb        = std::min(cap_nbw, kLatWht6MaxBlks);
    if (overlap) max_nb = std::min(max_nb, w6_overlap_blocks(kLatWht6OverlapBlks));
    if (ch && !w6_chain_unbounded() && max_nb > 384u / (uint32_t)kLatWht6Waves)
        max_nb = 384u / (uint32_t)kLatWht6Waves;
    const uint32_t nblk = (uint32_t)std::min<int64_t>((int64_t)max_nb, n_pairs);
    const bool wf32     = (tw->dtype == RAD_F32);
    const hipStream_t st = (hipStream_t)s;
    const int64_t gate  = w6_link_gate(a);
    const int64_t early = h.host ? 0L : gate;
    long long* const lg_ptr    = early ? reinterpret_cast<long long*>(early) : nullptr;
    unsigned int* const gc_ptr = early ? (h.seq_ctrs + 2u * cap_nbw) : nullptr;

    int rc = RAD_OK;
#define W6_LAT_EMIT(WF_, SUB_, CH_) \
    rc = R4D_EMIT(st, (ar_2rank_rmsnorm_had_quant_wht6_kernel<WF_, SUB_, CH_>), \
                  dim3(nblk), dim3(kLatWht6Thr), 0, \
                  (uint16_t*)tx->data, res_ptr, tw->data, \
                  (int8_t*)tq->data, (float*)ts8->data, ob_ptr, \
                  (uint32_t)M, (int64_t)tx->stride[0], res_ld, \
                  (int64_t)tq->stride[0], (int64_t)ts8->stride[0], ob_ld, \
                  eps, wadd, \
                  (char*)h.peer_scratch, (const char*)h.my_scratch, (char*)h.loc_pack, \
                  h.peer_flags, h.my_flags, h.seq_ctrs, h.slot_bytes, scale_off, \
                  cap_nbw, h.stage, lg_ptr, gc_ptr)
#define W6_LAT_C(WF_, SUB_) \
    do { if (ch) W6_LAT_EMIT(WF_, SUB_, r4dchain); \
         else    W6_LAT_EMIT(WF_, SUB_, R4dUnchained); } while (0)
    if (wf32) {
        if (grp == 256) W6_LAT_C(true, 2);
        else            W6_LAT_C(true, 1);
    } else {
        if (grp == 256) W6_LAT_C(false, 2);
        else            W6_LAT_C(false, 1);
    }
#undef W6_LAT_C
#undef W6_LAT_EMIT
    if (rc != RAD_OK) return rc;
    return early ? RAD_LINK_ENDED : RAD_OK;
}
