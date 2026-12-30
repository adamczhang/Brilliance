// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_moe_mxfp4_decode.hip: Chained RDNA 4 persistent direct-dot MXFP4 MoE decode kernels
 * (gfx12xx, M <= 32, a_group = 32, OCP E2M1 weights with E8M0 scales x E4M3 activations).
 *
 *   1. moe_mxfp4_up_relu2_fp8:
 *      Fuses quant_act_fp8(lat.x), MXFP4 up GEMM, and relu2_clamped_quant_fp8 into one persistent
 *      chained launch. Quantizes BF16 lat.x to per-32 UE8M0 E4M3 into LDS once, unpacks E2M1
 *      nibbles to FP16 via v_perm_b32, computes FP32 dots via v_dot2_f32_f16, and fuses clamped
 *      ReLU^2 with per-32 UE8M0 E4M3 output quantization.
 *
 *   2. moe_mxfp4_down_decode:
 *      Computes the MXFP4 down projection at decode/verify heights (M <= 32, T <= 320) in one
 *      persistent chained 256-WG zero-LDS kernel using coalesced 32-lane/column direct dots.
 */

#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

typedef float        mx_v2f   __attribute__((ext_vector_type(2)));
typedef _Float16     mx_v2hf  __attribute__((ext_vector_type(2)));
typedef unsigned int mx_u32x2 __attribute__((ext_vector_type(2)));
typedef unsigned int mx_u32x4 __attribute__((ext_vector_type(4)));
typedef const uint8_t* mx_u8p;

using mx_gu8  = const __attribute__((address_space(1))) uint8_t*;
using mx_gi32 = const __attribute__((address_space(1))) int32_t*;
using mx_gf32 = const __attribute__((address_space(1))) float*;
using mx_gu2  = const __attribute__((address_space(1))) mx_u32x2*;
using mx_gu4  = const __attribute__((address_space(1))) mx_u32x4*;
using mx_gv4  = const __attribute__((address_space(1))) mx_u32x4*;
using mx_gpp  = const __attribute__((address_space(1))) mx_u8p*;
using mx_wu8  = __attribute__((address_space(1))) uint8_t*;
using mx_wu16 = __attribute__((address_space(1))) uint16_t*;
using mx_wf32 = __attribute__((address_space(1))) float*;

constexpr int      kMxMaxM         = 32;
constexpr int      kMxMaxKUp       = 1536; /* up K <= 1536 (Nano latent=768, Flash latent=1536) */
constexpr int      kMxMaxAct       = 512;  /* max unique active experts in [0, 512) (3 KiB LDS) */
constexpr int      kMxMaxSlots     = 1024; /* max M * top_k routed slots (M=32, top_k=22 -> 704) */
constexpr int      kMxPersistent4  = 256;  /* 4 WGs/CU = 16 waves/CU (M <= 16, K <= 768) */
constexpr int      kMxPersistent3  = 192;  /* 3 WGs/CU (M = 5..16, K <= 1024) */
constexpr int      kMxPersistent2  = 128;  /* 2 WGs/CU (M = 17..32, K <= 768, 30 KiB packed E4M3 LDS) */
constexpr int      kMxPersistent1  = 64;   /* 1 WG/CU (M = 17..32, K > 768, LDS-limited) */
constexpr int      kMxPersistentCh = 64;   /* 1 WG/CU = 256 waves <= 384 legacy chain_room (M == 1) */

inline bool mx_chain_unbounded() {
    const char* e = std::getenv("RADIANCE_CHAIN_UNBOUNDED");
    return !(e && e[0] == '0' && !e[1]);
}

inline int mx_env_ch_wgs() {
    const char* e = std::getenv("RADIANCE_NEMO_MX_CH_WGS");
    if (!e || !*e) return 0;
    const int v = std::atoi(e);
    return (v == 64 || v == 96 || v == 256) ? v : 0;
}

inline int mx_pick_wgs(int64_t M, bool ch, int max_wgs) {
    const char* e = std::getenv("RADIANCE_NEMO_MXFP4_WGS");
    const int env_wgs = (e && *e) ? std::atoi(e) : 0;
    if (env_wgs > 0) return std::min(env_wgs, max_wgs);
    if (ch) {
        const int ch_wgs = mx_env_ch_wgs();
        if (ch_wgs > 0) return std::min(ch_wgs, max_wgs);
        if (mx_chain_unbounded()) return max_wgs;
    }
    /* Under the 384-wave chain_room cap, keep M >= 2 at full max_wgs (unchained):
     * silicon A/B showed 96-WG chained throttles M=3..5 by +28..+36% (+22..31 us/layer). */
    if (M == 1) return std::min(kMxPersistentCh, max_wgs);
    return max_wgs;
}

inline bool mx_chain_ok(bool asked, int wgs) {
    if (!asked || wgs <= 0) return false;
    if (mx_chain_unbounded()) return true;
    return (wgs * 4 <= 384);
}

/* Exact IEEE FP16 high-byte LUT for OCP E2M1 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
 * Every E2M1 value has low byte 0x00 in FP16, so 2+4 v_perm_b32 unpack 8 nibbles -> 4 half2s. */
constexpr uint32_t kMxF16Lo        = 0x3E3C3800u;
constexpr uint32_t kMxF16Hi        = 0x46444240u;

struct MxDecMeta {
    int64_t wstep[2], sstep[2];
    int  wrow[2], srow[2];
    int64_t xr, qr, sr;
    int  M, T, N, K, experts, topk;
    float limit, inv_lim;
    int  round_clamp, zero_skip;
};

__device__ __forceinline__ int32_t mx_vload_i32(const int32_t* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ const uint8_t* mx_entry(const void* base, int64_t step, int idx) {
    return step ? (const uint8_t*)base + (int64_t)idx * step : ((mx_gpp)base)[idx];
}

__device__ __forceinline__ uint16_t mx_rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}

__device__ __forceinline__ float mx_rnd_bf16(float f) {
    return bf16_to_f32(mx_rne_bf16(f));
}

__device__ __forceinline__ float mx_e8m0_f32(uint8_t exp) {
    const uint32_t u = (exp == 255u) ? 0x7fc00000u : (exp ? ((uint32_t)exp << 23) : 0x00400000u);
    return __uint_as_float(u);
}

__device__ __forceinline__ float mx_ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    const uint32_t bits = __float_as_uint(raw);
    uint32_t e = (bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0u);
    if (e > 0x7f000000u) e = 0x7f000000u;
    return __uint_as_float(e);
}

__device__ __forceinline__ float mx_fast_tanh_pos(float x) {
    if (x < 0.004f) return x;
#if __has_builtin(__builtin_amdgcn_exp2f) && __has_builtin(__builtin_amdgcn_rcpf)
    const float e = __builtin_amdgcn_exp2f(x * (-2.8853900817779268147f));
    return (1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e);
#else
    return tanhf(x);
#endif
}

__device__ __forceinline__ float mx_relu2c(float v, float limit, float inv_lim, int round_clamp) {
    if (v <= 0.0f) return 0.0f;
    float t = limit * mx_fast_tanh_pos(inv_lim != 0.0f ? (v * inv_lim) : (v / limit));
    if (round_clamp) t = mx_rnd_bf16(t);
    if (!(t >= 0.0f) && !(t != t)) t = 0.0f;
    return t * t;
}

__device__ __forceinline__ float mx_wave_sum_f(float v) {
    v = r4d_dpp_xor_add<0x161>(v);
    v = r4d_dpp_xor_add<0x162>(v);
    v = r4d_dpp_xor_add<0x164>(v);
    v = r4d_dpp_xor_add<0x168>(v);
    v += swap16(v);
    return v;
}

__device__ __forceinline__ float mx_wave_max_f(float v) {
    return r4d_wave_max(v);
}

__device__ __forceinline__ uint8_t mx_code1(float v, float inv) {
    const float c = fminf(fmaxf(v * inv, -448.0f), 448.0f);
    return (uint8_t)(__builtin_amdgcn_cvt_pk_fp8_f32(c, 0.0f, 0, false) & 0xff);
}

__device__ __forceinline__ uint32_t mx_code4(float a, float b, float c, float d, float inv) {
    int pk = __builtin_amdgcn_cvt_pk_fp8_f32(
        fminf(fmaxf(a * inv, -448.0f), 448.0f),
        fminf(fmaxf(b * inv, -448.0f), 448.0f), 0, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(
        fminf(fmaxf(c * inv, -448.0f), 448.0f),
        fminf(fmaxf(d * inv, -448.0f), 448.0f), pk, true);
    return (uint32_t)pk;
}

template <bool HI>
__device__ __forceinline__ uint32_t mx_fp8_pair_h2(uint32_t pk) {
    const mx_v2f fv = __builtin_amdgcn_cvt_pk_f32_fp8((int)pk, HI);
    return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(fv[0], fv[1]));
}

/* Unpack 8 E2M1 nibbles straight into 4 exact FP16 half2 words (zero cvt instructions). */
__device__ __forceinline__ void mx_unpack8_f16(
    uint32_t wv, uint32_t& h01, uint32_t& h23, uint32_t& h45, uint32_t& h67)
{
    const uint32_t ev = wv & 0x0F0F0F0Fu;
    const uint32_t od = (wv >> 4) & 0x0F0F0F0Fu;
    const uint32_t he = __builtin_amdgcn_perm(kMxF16Hi, kMxF16Lo, ev & 0x07070707u)
                      | ((ev & 0x08080808u) << 4);
    const uint32_t ho = __builtin_amdgcn_perm(kMxF16Hi, kMxF16Lo, od & 0x07070707u)
                      | ((od & 0x08080808u) << 4);
    h01 = __builtin_amdgcn_perm(ho, he, 0x040C000Cu);
    h23 = __builtin_amdgcn_perm(ho, he, 0x050C010Cu);
    h45 = __builtin_amdgcn_perm(ho, he, 0x060C020Cu);
    h67 = __builtin_amdgcn_perm(ho, he, 0x070C030Cu);
}

__device__ __forceinline__ float mx_fdot2(uint32_t wh2, uint32_t ah2, float acc) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(mx_v2hf, wh2),
                                  __builtin_bit_cast(mx_v2hf, ah2), acc, false);
}

/* 8-element exact E2M1 x FP16-E4M3 dot into f32 using v_dot2_f32_f16 (4 fdot2 ops). */
__device__ __forceinline__ float mx_dot8_h2(uint32_t wv, uint4 ah, float acc) {
    uint32_t h01, h23, h45, h67;
    mx_unpack8_f16(wv, h01, h23, h45, h67);
    acc = mx_fdot2(h01, ah.x, acc);
    acc = mx_fdot2(h23, ah.y, acc);
    acc = mx_fdot2(h45, ah.z, acc);
    acc = mx_fdot2(h67, ah.w, acc);
    return acc;
}

__device__ __forceinline__ void mx_dot8_h2_2(
    uint32_t wv, uint4 ah0, uint4 ah1, float& acc0, float& acc1)
{
    uint32_t h01, h23, h45, h67;
    mx_unpack8_f16(wv, h01, h23, h45, h67);
    acc0 = mx_fdot2(h01, ah0.x, acc0);
    acc1 = mx_fdot2(h01, ah1.x, acc1);
    acc0 = mx_fdot2(h23, ah0.y, acc0);
    acc1 = mx_fdot2(h23, ah1.y, acc1);
    acc0 = mx_fdot2(h45, ah0.z, acc0);
    acc1 = mx_fdot2(h45, ah1.z, acc1);
    acc0 = mx_fdot2(h67, ah0.w, acc0);
    acc1 = mx_fdot2(h67, ah1.w, acc1);
}

#if defined(__GFX12__) && __has_builtin(__builtin_amdgcn_dot4_f32_fp8_fp8)
#define R4D_MX_USE_DOT4_FP8 1
#else
#define R4D_MX_USE_DOT4_FP8 0
#endif

#if R4D_MX_USE_DOT4_FP8
constexpr float kMxE4M3Scale = 64.0f;

/* Table-free bit-shift unpack of 8 OCP E2M1 nibbles -> 8 OCP E4M3 bytes scaled by 2^-6.
 * Bit-exact on all 16 E2M1 codes (including subnormal +-0.5 -> 0x04/0x84 = +-2^-7). */
__device__ __forceinline__ void mx_unpack8_e4m3_d6(uint32_t wv, uint32_t& lo, uint32_t& hi) {
    const uint32_t be = ((wv << 2) & 0x1C1C1C1Cu) | ((wv << 4) & 0x80808080u);
    const uint32_t bo = ((wv >> 2) & 0x1C1C1C1Cu) | (wv & 0x80808080u);
    lo = __builtin_amdgcn_perm(bo, be, 0x05010400u);
    hi = __builtin_amdgcn_perm(bo, be, 0x07030602u);
}
#else
constexpr float kMxE4M3Scale = 1.0f;
#endif

/* 8-element exact E2M1 x packed-E4M3 dot (v_dot4_f32_fp8_fp8 on GFX12, FP16 fdot2 fallback). */
__device__ __forceinline__ float mx_dot8_e4m3_1(uint32_t wv, uint32_t a0, uint32_t a1, float acc) {
#if R4D_MX_USE_DOT4_FP8
    uint32_t lo, hi;
    mx_unpack8_e4m3_d6(wv, lo, hi);
    acc = __builtin_amdgcn_dot4_f32_fp8_fp8(lo, a0, acc);
    acc = __builtin_amdgcn_dot4_f32_fp8_fp8(hi, a1, acc);
    return acc;
#else
    uint32_t h01, h23, h45, h67;
    mx_unpack8_f16(wv, h01, h23, h45, h67);
    acc = mx_fdot2(h01, mx_fp8_pair_h2<false>(a0), acc);
    acc = mx_fdot2(h23, mx_fp8_pair_h2<true>(a0),  acc);
    acc = mx_fdot2(h45, mx_fp8_pair_h2<false>(a1), acc);
    acc = mx_fdot2(h67, mx_fp8_pair_h2<true>(a1),  acc);
    return acc;
#endif
}

__device__ __forceinline__ void mx_dot8_e4m3_2(
    uint32_t wv, uint32_t a0_0, uint32_t a1_0, uint32_t a0_1, uint32_t a1_1,
    float& acc0, float& acc1)
{
#if R4D_MX_USE_DOT4_FP8
    uint32_t lo, hi;
    mx_unpack8_e4m3_d6(wv, lo, hi);
    acc0 = __builtin_amdgcn_dot4_f32_fp8_fp8(lo, a0_0, acc0);
    acc1 = __builtin_amdgcn_dot4_f32_fp8_fp8(lo, a0_1, acc1);
    acc0 = __builtin_amdgcn_dot4_f32_fp8_fp8(hi, a1_0, acc0);
    acc1 = __builtin_amdgcn_dot4_f32_fp8_fp8(hi, a1_1, acc1);
#else
    uint32_t h01, h23, h45, h67;
    mx_unpack8_f16(wv, h01, h23, h45, h67);
    acc0 = mx_fdot2(h01, mx_fp8_pair_h2<false>(a0_0), acc0);
    acc1 = mx_fdot2(h01, mx_fp8_pair_h2<false>(a0_1), acc1);
    acc0 = mx_fdot2(h23, mx_fp8_pair_h2<true>(a0_0),  acc0);
    acc1 = mx_fdot2(h23, mx_fp8_pair_h2<true>(a0_1),  acc1);
    acc0 = mx_fdot2(h45, mx_fp8_pair_h2<false>(a1_0), acc0);
    acc1 = mx_fdot2(h45, mx_fp8_pair_h2<false>(a1_1), acc1);
    acc0 = mx_fdot2(h67, mx_fp8_pair_h2<true>(a1_0),  acc0);
    acc1 = mx_fdot2(h67, mx_fp8_pair_h2<true>(a1_1),  acc1);
#endif
}

/* Compact active experts [0, experts) where off[e+1] > off[e] into LDS (128 threads). */
__device__ __forceinline__ int mx_compact_experts(
    const int32_t* __restrict__ off, int experts,
    int16_t* s_exp, int16_t* s_r0, int16_t* s_r1, uint32_t* s_wcnt)
{
    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    int n_act = 0;
    for (int e0 = 0; e0 < experts; e0 += 128) {
        const int e = e0 + tid;
        int r0 = 0, r1 = 0;
        bool active = false;
        if (e < experts) {
            r0 = ((mx_gi32)off)[e];
            r1 = ((mx_gi32)off)[e + 1];
            active = (r1 > r0);
        }
        const uint64_t mask = __ballot(active);
        if (lane == 0) s_wcnt[wave] = (uint32_t)__popcll(mask);
        lds_barrier();
        uint32_t woff = 0, wtot = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t c = s_wcnt[w];
            if (w < wave) woff += c;
            wtot += c;
        }
        if (active) {
            const uint64_t below = (1ull << lane) - 1ull;
            const int dst = n_act + (int)woff + (int)__popcll(mask & below);
            if (dst < kMxMaxAct) {
                s_exp[dst] = (int16_t)e;
                s_r0[dst]  = (int16_t)r0;
                s_r1[dst]  = (int16_t)r1;
            }
        }
        n_act += (int)wtot;
        lds_barrier();
    }
    return min(n_act, kMxMaxAct);
}

/* ====================================================== 1. moe_mxfp4_up_relu2_fp8 */

template <int MAXM, int MAXK, bool PACKED_E4M3, bool E8M0_SC>
struct alignas(16) MxUpSmem {
    using MxAsType = typename std::conditional<E8M0_SC, uint8_t, float>::type;
    alignas(16) uint32_t s_ah[MAXM][PACKED_E4M3 ? (MAXK / 4) : (MAXK / 2)];
    float    s_blk[2][2][32];
    uint32_t s_wcnt[4];
    int16_t  s_exp[kMxMaxAct];
    int16_t  s_r0[kMxMaxAct];
    int16_t  s_r1[kMxMaxAct];
    MxAsType s_as[MAXM][MAXK / 32];
};

template <int MAXM, int MAXK, int MIN_WGB, bool PACKED_E4M3, class CH,
          bool E8M0_SC = PACKED_E4M3>
__global__ __launch_bounds__(128, MIN_WGB)
void moe_mxfp4_up_relu2_fp8_kernel(
    const uint16_t* __restrict__ x,
    const void*     __restrict__ w0,
    const void*     __restrict__ s0,
    const int32_t*  __restrict__ sorted,
    const int32_t*  __restrict__ off,
    const void*     __restrict__ w1,
    const void*     __restrict__ s1,
    uint8_t*        __restrict__ q_out,
    float*          __restrict__ s_out,
    MxDecMeta m)
{
    if constexpr (CH::on) r4d_chain_wait();

    /* Dynamic LDS avoids LLVM padding COMPUTE_PGM_RSRC1 reserved VGPRs above 192 on >16 KiB
     * variants while keeping the exact per-WG occupancy layout verified by static_assert. */
    using Smem = MxUpSmem<MAXM, MAXK, PACKED_E4M3, E8M0_SC>;
    static_assert(sizeof(Smem) <= (65536u / (size_t)MIN_WGB),
                  "moe_mxfp4_up_relu2_fp8_kernel LDS exceeds per-WG occupancy budget");
    extern __shared__ __align__(16) unsigned char s_raw[];
    Smem& sm = *reinterpret_cast<Smem*>(s_raw);
    auto& s_ah   = sm.s_ah;
    auto& s_blk  = sm.s_blk;
    auto& s_wcnt = sm.s_wcnt;
    auto& s_exp  = sm.s_exp;
    auto& s_r0   = sm.s_r0;
    auto& s_r1   = sm.s_r1;
    auto& s_as   = sm.s_as;

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n_grp = m.K >> 5; /* K / 32 */

    /* Phase A1: Quantize BF16 x[0..M-1, 0..K-1] to exact per-32 UE8M0 E4M3 and decode once
     * into FP16 half2 in LDS (zero activation conversion in the persistent dot loop). */
    const int total_g  = m.M * n_grp;
    const int g_in_blk = tid >> 3; /* 0..15 */
    const int sub8     = tid & 7;  /* 0..7 */
    for (int gi = g_in_blk; gi < total_g; gi += 16) {
        const int row = gi / n_grp;
        const int g   = gi - row * n_grp;
        const int c0  = g * 32 + sub8 * 4;
        const mx_u32x2 xu = *(mx_gu2)(x + (int64_t)row * m.xr + c0);
        const float v0 = bf16_to_f32((uint16_t)xu[0]);
        const float v1 = bf16_to_f32((uint16_t)(xu[0] >> 16));
        const float v2 = bf16_to_f32((uint16_t)xu[1]);
        const float v3 = bf16_to_f32((uint16_t)(xu[1] >> 16));
        float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        mx = r4d_xor_max<8>(mx);
        const float sc  = (mx > 0.0f) ? mx_ue8m0_ceil(mx * (1.0f / 448.0f)) : 1.0f;
        const float inv = 1.0f / sc;
        if (sub8 == 0) {
            if constexpr (E8M0_SC) s_as[row][g] = (uint8_t)(__float_as_uint(sc) >> 23);
            else                   s_as[row][g] = sc;
        }
        const uint32_t pk = mx_code4(v0, v1, v2, v3, inv);
        if constexpr (PACKED_E4M3) {
            s_ah[row][c0 >> 2] = pk;
        } else {
            *(uint2*)(&s_ah[row][c0 >> 1]) = make_uint2(mx_fp8_pair_h2<false>(pk),
                                                        mx_fp8_pair_h2<true>(pk));
        }
    }

    /* Phase A2: Compact active experts from eoff (also synchronizes s_ah/s_as). */
    const int n_act = mx_compact_experts(off, m.experts, s_exp, s_r0, s_r1, s_wcnt);

    /* Phase B: Persistent loop over (active_expert, 32-col output block), 2 rows/iter max. */
    const int col_local  = tid >> 2; /* 0..31 */
    const int sub4       = tid & 3;  /* 0..3 */
    const int n_cblks    = m.N >> 5; /* N / 32 */
    const int total_jobs = n_act * n_cblks;
    int bsel = 0;

    for (int job = (int)blockIdx.x; job < total_jobs; job += (int)gridDim.x) {
        const int act_i = job / n_cblks;
        const int cblk  = job - act_i * n_cblks;
        const int n0    = cblk * 32;
        const int col   = n0 + col_local;
        const int e     = (int)s_exp[act_i];
        const int r0    = (int)s_r0[act_i];
        const int r1    = (int)s_r1[act_i];
        const int cls   = e & 1;

        const uint8_t* const wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1)
                                   + (int64_t)col * m.wrow[cls];
        const uint8_t* const sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1)
                                   + (int64_t)col * m.srow[cls];

        for (int rs = r0; rs < r1; rs += 2) {
            if (rs + 1 >= r1) {
                const int tok0 = mx_vload_i32(&sorted[rs]) / m.topk;
                float acc0 = 0.0f;
                for (int g = sub4; g < n_grp; g += 4) {
                    const mx_u32x4 w4 = *(mx_gu4)(wbase + g * 16);
                    const float ws = mx_e8m0_f32(((mx_gu8)sbase)[g]);
                    float gs;
                    if constexpr (PACKED_E4M3) {
                        const uint4 a_lo = *(const uint4*)(&s_ah[tok0][g * 8]);
                        const uint4 a_hi = *(const uint4*)(&s_ah[tok0][g * 8 + 4]);
                        gs = mx_dot8_e4m3_1(w4[0], a_lo.x, a_lo.y, 0.0f);
                        gs = mx_dot8_e4m3_1(w4[1], a_lo.z, a_lo.w, gs);
                        gs = mx_dot8_e4m3_1(w4[2], a_hi.x, a_hi.y, gs);
                        gs = mx_dot8_e4m3_1(w4[3], a_hi.z, a_hi.w, gs);
                        gs *= kMxE4M3Scale;
                    } else {
                        const uint4* const ap = (const uint4*)(&s_ah[tok0][g * 16]);
                        gs = mx_dot8_h2(w4[0], ap[0], 0.0f);
                        gs = mx_dot8_h2(w4[1], ap[1], gs);
                        gs = mx_dot8_h2(w4[2], ap[2], gs);
                        gs = mx_dot8_h2(w4[3], ap[3], gs);
                    }
                    float as0;
                    if constexpr (E8M0_SC) as0 = mx_e8m0_f32(s_as[tok0][g]);
                    else                   as0 = s_as[tok0][g];
                    acc0 = fmaf(gs, ws * as0, acc0);
                }
                acc0 = r4d_dpp_xor_add<0x161>(acc0);
                acc0 = r4d_dpp_xor_add<0x162>(acc0);
                if (sub4 == 0) {
                    s_blk[bsel][0][col_local] = mx_rnd_bf16(
                        mx_relu2c(mx_rnd_bf16(acc0), m.limit, m.inv_lim, m.round_clamp));
                }
                lds_barrier();
                if (wave == 0) {
                    const float fv = s_blk[bsel][0][lane];
                    const float mx = mx_wave_max_f(fabsf(fv));
                    const float sc = (mx > 0.0f) ? mx_ue8m0_ceil(mx * (1.0f / 448.0f)) : 1.0f;
                    const float inv = 1.0f / sc;
                    ((mx_wu8)q_out)[(int64_t)rs * m.qr + n0 + lane] = mx_code1(fv, inv);
                    if (lane == 0) ((mx_wf32)s_out)[(int64_t)rs * m.sr + cblk] = sc;
                }
                bsel ^= 1;
            } else {
                const int tok0 = mx_vload_i32(&sorted[rs]) / m.topk;
                const int tok1 = mx_vload_i32(&sorted[rs + 1]) / m.topk;
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int g = sub4; g < n_grp; g += 4) {
                    const mx_u32x4 w4 = *(mx_gu4)(wbase + g * 16);
                    const float ws = mx_e8m0_f32(((mx_gu8)sbase)[g]);
                    float g0 = 0.0f, g1 = 0.0f;
                    if constexpr (PACKED_E4M3) {
                        const uint4 a0_lo = *(const uint4*)(&s_ah[tok0][g * 8]);
                        const uint4 a0_hi = *(const uint4*)(&s_ah[tok0][g * 8 + 4]);
                        const uint4 a1_lo = *(const uint4*)(&s_ah[tok1][g * 8]);
                        const uint4 a1_hi = *(const uint4*)(&s_ah[tok1][g * 8 + 4]);
                        mx_dot8_e4m3_2(w4[0], a0_lo.x, a0_lo.y, a1_lo.x, a1_lo.y, g0, g1);
                        mx_dot8_e4m3_2(w4[1], a0_lo.z, a0_lo.w, a1_lo.z, a1_lo.w, g0, g1);
                        mx_dot8_e4m3_2(w4[2], a0_hi.x, a0_hi.y, a1_hi.x, a1_hi.y, g0, g1);
                        mx_dot8_e4m3_2(w4[3], a0_hi.z, a0_hi.w, a1_hi.z, a1_hi.w, g0, g1);
                        g0 *= kMxE4M3Scale;
                        g1 *= kMxE4M3Scale;
                    } else {
                        const uint4* const ap0 = (const uint4*)(&s_ah[tok0][g * 16]);
                        const uint4* const ap1 = (const uint4*)(&s_ah[tok1][g * 16]);
                        mx_dot8_h2_2(w4[0], ap0[0], ap1[0], g0, g1);
                        mx_dot8_h2_2(w4[1], ap0[1], ap1[1], g0, g1);
                        mx_dot8_h2_2(w4[2], ap0[2], ap1[2], g0, g1);
                        mx_dot8_h2_2(w4[3], ap0[3], ap1[3], g0, g1);
                    }
                    float as0, as1;
                    if constexpr (E8M0_SC) {
                        as0 = mx_e8m0_f32(s_as[tok0][g]);
                        as1 = mx_e8m0_f32(s_as[tok1][g]);
                    } else {
                        as0 = s_as[tok0][g];
                        as1 = s_as[tok1][g];
                    }
                    acc0 = fmaf(g0, ws * as0, acc0);
                    acc1 = fmaf(g1, ws * as1, acc1);
                }
                acc0 = r4d_dpp_xor_add<0x161>(acc0);
                acc0 = r4d_dpp_xor_add<0x162>(acc0);
                acc1 = r4d_dpp_xor_add<0x161>(acc1);
                acc1 = r4d_dpp_xor_add<0x162>(acc1);
                if (sub4 == 0) {
                    s_blk[bsel][0][col_local] = mx_rnd_bf16(
                        mx_relu2c(mx_rnd_bf16(acc0), m.limit, m.inv_lim, m.round_clamp));
                    s_blk[bsel][1][col_local] = mx_rnd_bf16(
                        mx_relu2c(mx_rnd_bf16(acc1), m.limit, m.inv_lim, m.round_clamp));
                }
                lds_barrier();
                if (wave < 2) {
                    const float fv = s_blk[bsel][wave][lane];
                    const float mx = mx_wave_max_f(fabsf(fv));
                    const float sc = (mx > 0.0f) ? mx_ue8m0_ceil(mx * (1.0f / 448.0f)) : 1.0f;
                    const float inv = 1.0f / sc;
                    ((mx_wu8)q_out)[(int64_t)(rs + wave) * m.qr + n0 + lane] = mx_code1(fv, inv);
                    if (lane == 0) ((mx_wf32)s_out)[(int64_t)(rs + wave) * m.sr + cblk] = sc;
                }
                bsel ^= 1;
            }
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* Quantize BF16 x[0..M-1, 0..K-1] once into L2-resident scratch (packed E4M3 u32 + E8M0 u8)
 * so high-M (17..32) persistent up GEMM runs at 4 WGs/CU (3.6 KiB LDS) instead of 1-2 WGs/CU. */
template <class CH>
__global__ __launch_bounds__(128)
void mx_quant_x_fp8_kernel(
    const uint16_t* __restrict__ x,
    uint32_t*       __restrict__ g_ah,
    uint8_t*        __restrict__ g_as,
    int64_t xr, int M, int K)
{
    if constexpr (CH::on) r4d_chain_wait();
    const int n_grp   = K >> 5;
    const int total_g = M * n_grp;
    const int gi      = (int)blockIdx.x * 16 + ((int)threadIdx.x >> 3);
    const int sub8    = (int)threadIdx.x & 7;
    if (gi < total_g) {
        const int row = gi / n_grp;
        const int g   = gi - row * n_grp;
        const int c0  = g * 32 + sub8 * 4;
        const mx_u32x2 xu = *(mx_gu2)(x + (int64_t)row * xr + c0);
        const float v0 = bf16_to_f32((uint16_t)xu[0]);
        const float v1 = bf16_to_f32((uint16_t)(xu[0] >> 16));
        const float v2 = bf16_to_f32((uint16_t)xu[1]);
        const float v3 = bf16_to_f32((uint16_t)(xu[1] >> 16));
        float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        mx = r4d_xor_max<8>(mx);
        const float sc  = (mx > 0.0f) ? mx_ue8m0_ceil(mx * (1.0f / 448.0f)) : 1.0f;
        const float inv = 1.0f / sc;
        if (sub8 == 0) g_as[(size_t)row * n_grp + g] = (uint8_t)(__float_as_uint(sc) >> 23);
        g_ah[(size_t)row * (K >> 2) + (c0 >> 2)] = mx_code4(v0, v1, v2, v3, inv);
    }
    if constexpr (CH::on) r4d_chain_done();
}

/* L2-staged persistent MXFP4 up + clamped ReLU^2 + UE8M0 FP8 (3.6 KiB LDS -> 4 WGs/CU for M=17..32). */
template <class CH>
__global__ __launch_bounds__(128, 4)
void moe_mxfp4_up_relu2_fp8_gmem_kernel(
    const uint32_t* __restrict__ g_ah,
    const uint8_t*  __restrict__ g_as,
    const void*     __restrict__ w0,
    const void*     __restrict__ s0,
    const int32_t*  __restrict__ sorted,
    const int32_t*  __restrict__ off,
    const void*     __restrict__ w1,
    const void*     __restrict__ s1,
    uint8_t*        __restrict__ q_out,
    float*          __restrict__ s_out,
    MxDecMeta m)
{
    if constexpr (CH::on) r4d_chain_wait();

    __shared__ float    s_blk[2][2][32];
    __shared__ uint32_t s_wcnt[4];
    __shared__ int16_t  s_exp[kMxMaxAct];
    __shared__ int16_t  s_r0[kMxMaxAct];
    __shared__ int16_t  s_r1[kMxMaxAct];

    const int tid   = (int)threadIdx.x;
    const int wave  = tid >> 5;
    const int lane  = tid & 31;
    const int n_grp = m.K >> 5;
    const int k_u32 = m.K >> 2;

    const int n_act = mx_compact_experts(off, m.experts, s_exp, s_r0, s_r1, s_wcnt);

    const int col_local  = tid >> 2;
    const int sub4       = tid & 3;
    const int n_cblks    = m.N >> 5;
    const int total_jobs = n_act * n_cblks;
    int bsel = 0;

    for (int job = (int)blockIdx.x; job < total_jobs; job += (int)gridDim.x) {
        const int act_i = job / n_cblks;
        const int cblk  = job - act_i * n_cblks;
        const int n0    = cblk * 32;
        const int col   = n0 + col_local;
        const int e     = (int)s_exp[act_i];
        const int r0    = (int)s_r0[act_i];
        const int r1    = (int)s_r1[act_i];
        const int cls   = e & 1;

        const uint8_t* const wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1)
                                   + (int64_t)col * m.wrow[cls];
        const uint8_t* const sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1)
                                   + (int64_t)col * m.srow[cls];

        for (int rs = r0; rs < r1; rs += 2) {
            if (rs + 1 >= r1) {
                const int tok0 = mx_vload_i32(&sorted[rs]) / m.topk;
                const uint32_t* const ah0 = g_ah + (size_t)tok0 * k_u32;
                const uint8_t*  const as0p = g_as + (size_t)tok0 * n_grp;
                float acc0 = 0.0f;
                for (int g = sub4; g < n_grp; g += 4) {
                    const mx_u32x4 w4 = *(mx_gu4)(wbase + g * 16);
                    const float ws = mx_e8m0_f32(((mx_gu8)sbase)[g]);
                    const uint4 a_lo = *(const uint4*)(ah0 + g * 8);
                    const uint4 a_hi = *(const uint4*)(ah0 + g * 8 + 4);
                    float gs = mx_dot8_e4m3_1(w4[0], a_lo.x, a_lo.y, 0.0f);
                    gs = mx_dot8_e4m3_1(w4[1], a_lo.z, a_lo.w, gs);
                    gs = mx_dot8_e4m3_1(w4[2], a_hi.x, a_hi.y, gs);
                    gs = mx_dot8_e4m3_1(w4[3], a_hi.z, a_hi.w, gs);
                    gs *= kMxE4M3Scale;
                    const float as0 = mx_e8m0_f32(as0p[g]);
                    acc0 = fmaf(gs, ws * as0, acc0);
                }
                acc0 = r4d_dpp_xor_add<0x161>(acc0);
                acc0 = r4d_dpp_xor_add<0x162>(acc0);
                if (sub4 == 0) {
                    s_blk[bsel][0][col_local] = mx_rnd_bf16(
                        mx_relu2c(mx_rnd_bf16(acc0), m.limit, m.inv_lim, m.round_clamp));
                }
                lds_barrier();
                if (wave == 0) {
                    const float fv = s_blk[bsel][0][lane];
                    const float mx = mx_wave_max_f(fabsf(fv));
                    const float sc = (mx > 0.0f) ? mx_ue8m0_ceil(mx * (1.0f / 448.0f)) : 1.0f;
                    const float inv = 1.0f / sc;
                    ((mx_wu8)q_out)[(int64_t)rs * m.qr + n0 + lane] = mx_code1(fv, inv);
                    if (lane == 0) ((mx_wf32)s_out)[(int64_t)rs * m.sr + cblk] = sc;
                }
                bsel ^= 1;
            } else {
                const int tok0 = mx_vload_i32(&sorted[rs]) / m.topk;
                const int tok1 = mx_vload_i32(&sorted[rs + 1]) / m.topk;
                const uint32_t* const ah0 = g_ah + (size_t)tok0 * k_u32;
                const uint32_t* const ah1 = g_ah + (size_t)tok1 * k_u32;
                const uint8_t*  const as0p = g_as + (size_t)tok0 * n_grp;
                const uint8_t*  const as1p = g_as + (size_t)tok1 * n_grp;
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int g = sub4; g < n_grp; g += 4) {
                    const mx_u32x4 w4 = *(mx_gu4)(wbase + g * 16);
                    const float ws = mx_e8m0_f32(((mx_gu8)sbase)[g]);
                    const uint4 a0_lo = *(const uint4*)(ah0 + g * 8);
                    const uint4 a0_hi = *(const uint4*)(ah0 + g * 8 + 4);
                    const uint4 a1_lo = *(const uint4*)(ah1 + g * 8);
                    const uint4 a1_hi = *(const uint4*)(ah1 + g * 8 + 4);
                    float g0 = 0.0f, g1 = 0.0f;
                    mx_dot8_e4m3_2(w4[0], a0_lo.x, a0_lo.y, a1_lo.x, a1_lo.y, g0, g1);
                    mx_dot8_e4m3_2(w4[1], a0_lo.z, a0_lo.w, a1_lo.z, a1_lo.w, g0, g1);
                    mx_dot8_e4m3_2(w4[2], a0_hi.x, a0_hi.y, a1_hi.x, a1_hi.y, g0, g1);
                    mx_dot8_e4m3_2(w4[3], a0_hi.z, a0_hi.w, a1_hi.z, a1_hi.w, g0, g1);
                    g0 *= kMxE4M3Scale;
                    g1 *= kMxE4M3Scale;
                    const float as0 = mx_e8m0_f32(as0p[g]);
                    const float as1 = mx_e8m0_f32(as1p[g]);
                    acc0 = fmaf(g0, ws * as0, acc0);
                    acc1 = fmaf(g1, ws * as1, acc1);
                }
                acc0 = r4d_dpp_xor_add<0x161>(acc0);
                acc0 = r4d_dpp_xor_add<0x162>(acc0);
                acc1 = r4d_dpp_xor_add<0x161>(acc1);
                acc1 = r4d_dpp_xor_add<0x162>(acc1);
                if (sub4 == 0) {
                    s_blk[bsel][0][col_local] = mx_rnd_bf16(
                        mx_relu2c(mx_rnd_bf16(acc0), m.limit, m.inv_lim, m.round_clamp));
                    s_blk[bsel][1][col_local] = mx_rnd_bf16(
                        mx_relu2c(mx_rnd_bf16(acc1), m.limit, m.inv_lim, m.round_clamp));
                }
                lds_barrier();
                if (wave < 2) {
                    const float fv = s_blk[bsel][wave][lane];
                    const float mx = mx_wave_max_f(fabsf(fv));
                    const float sc = (mx > 0.0f) ? mx_ue8m0_ceil(mx * (1.0f / 448.0f)) : 1.0f;
                    const float inv = 1.0f / sc;
                    ((mx_wu8)q_out)[(int64_t)(rs + wave) * m.qr + n0 + lane] = mx_code1(fv, inv);
                    if (lane == 0) ((mx_wf32)s_out)[(int64_t)(rs + wave) * m.sr + cblk] = sc;
                }
                bsel ^= 1;
            }
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

static inline int64_t mx_up_l2_scratch_bytes(int64_t M, int64_t K) {
    if (M <= 16 || K < 768) return 0;
    const int64_t ah_b = (M * K + 255) & ~255LL;
    const int64_t as_b = (M * (K / 32) + 255) & ~255LL;
    return ah_b + as_b;
}

/* ====================================================== 2. moe_mxfp4_down_decode */

template <class CH>
__global__ __launch_bounds__(128) R4D_WAVES(8)
void moe_mxfp4_down_decode_kernel(
    const uint8_t* __restrict__ aq,
    const float*   __restrict__ as,
    const void*    __restrict__ w0,
    const void*    __restrict__ s0,
    const int32_t* __restrict__ sorted,
    const int32_t* __restrict__ off,
    const void*    __restrict__ w1,
    const void*    __restrict__ s1,
    uint16_t*      __restrict__ y,
    MxDecMeta m)
{
    if constexpr (CH::on) r4d_chain_wait();

    __shared__ int16_t  s_exp[kMxMaxAct];
    __shared__ int16_t  s_r0[kMxMaxAct];
    __shared__ int16_t  s_r1[kMxMaxAct];
    __shared__ uint32_t s_wcnt[4];

    const int n_act = mx_compact_experts(off, m.experts, s_exp, s_r0, s_r1, s_wcnt);

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n_grp      = m.K >> 5;
    const int n_cblks    = m.N >> 2; /* 4 cols per job */
    const int total_jobs = n_act * n_cblks;

    for (int job = (int)blockIdx.x; job < total_jobs; job += (int)gridDim.x) {
        const int act_i = job / n_cblks;
        const int cblk  = job - act_i * n_cblks;
        const int col   = cblk * 4 + wave;
        const int e     = (int)s_exp[act_i];
        const int r0    = (int)s_r0[act_i];
        const int r1    = (int)s_r1[act_i];
        const int cls   = e & 1;

        const uint8_t* const wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1)
                                   + (int64_t)col * m.wrow[cls];
        const uint8_t* const sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1)
                                   + (int64_t)col * m.srow[cls];

        for (int rs = r0; rs < r1; rs += 2) {
            if (rs + 1 >= r1) {
                const uint8_t* const arow = aq + (int64_t)rs * m.qr;
                const float*   const srow = as + (int64_t)rs * m.sr;
                float acc0 = 0.0f;
                float sa = 0.0f;
                mx_u32x4 a_lo = { 0u, 0u, 0u, 0u };
                mx_u32x4 a_hi = { 0u, 0u, 0u, 0u };
                if (lane < n_grp) {
                    sa   = ((mx_gf32)srow)[lane];
                    a_lo = *(mx_gv4)(arow + lane * 32);
                    a_hi = *(mx_gv4)(arow + lane * 32 + 16);
                }
                for (int g = lane; g < n_grp; g += 32) {
                    const uint32_t nz = (sa != 0.0f)
                        ? ((a_lo[0] | a_lo[1] | a_lo[2] | a_lo[3] |
                            a_hi[0] | a_hi[1] | a_hi[2] | a_hi[3]) & 0x7F7F7F7Fu)
                        : 0u;
                    const bool active = !m.zero_skip || nz != 0u;
                    mx_u32x4 w4 = { 0u, 0u, 0u, 0u };
                    float ws = 0.0f;
                    if (active) {
                        w4 = *(mx_gu4)(wbase + g * 16);
                        ws = mx_e8m0_f32(((mx_gu8)sbase)[g]);
                    }
                    const int gn = g + 32;
                    float sa_n = 0.0f;
                    mx_u32x4 a_lo_n = { 0u, 0u, 0u, 0u };
                    mx_u32x4 a_hi_n = { 0u, 0u, 0u, 0u };
                    if (gn < n_grp) {
                        sa_n   = ((mx_gf32)srow)[gn];
                        a_lo_n = *(mx_gv4)(arow + gn * 32);
                        a_hi_n = *(mx_gv4)(arow + gn * 32 + 16);
                    }
                    if (active) {
                        float gs = mx_dot8_e4m3_1(w4[0], a_lo[0], a_lo[1], 0.0f);
                        gs = mx_dot8_e4m3_1(w4[1], a_lo[2], a_lo[3], gs);
                        gs = mx_dot8_e4m3_1(w4[2], a_hi[0], a_hi[1], gs);
                        gs = mx_dot8_e4m3_1(w4[3], a_hi[2], a_hi[3], gs);
                        acc0 = fmaf(gs * kMxE4M3Scale, ws * sa, acc0);
                    }
                    sa = sa_n; a_lo = a_lo_n; a_hi = a_hi_n;
                }
                acc0 = mx_wave_sum_f(acc0);
                if (lane == 0) ((mx_wu16)y)[(int64_t)rs * m.xr + col] = mx_rne_bf16(acc0);
            } else {
                const uint8_t* const arow0 = aq + (int64_t)rs * m.qr;
                const uint8_t* const arow1 = aq + (int64_t)(rs + 1) * m.qr;
                const float*   const srow0 = as + (int64_t)rs * m.sr;
                const float*   const srow1 = as + (int64_t)(rs + 1) * m.sr;
                float acc0 = 0.0f, acc1 = 0.0f;
                float sa0 = 0.0f, sa1 = 0.0f;
                mx_u32x4 a0_lo = { 0u, 0u, 0u, 0u }, a0_hi = { 0u, 0u, 0u, 0u };
                mx_u32x4 a1_lo = { 0u, 0u, 0u, 0u }, a1_hi = { 0u, 0u, 0u, 0u };
                if (lane < n_grp) {
                    sa0   = ((mx_gf32)srow0)[lane];
                    sa1   = ((mx_gf32)srow1)[lane];
                    a0_lo = *(mx_gv4)(arow0 + lane * 32);
                    a0_hi = *(mx_gv4)(arow0 + lane * 32 + 16);
                    a1_lo = *(mx_gv4)(arow1 + lane * 32);
                    a1_hi = *(mx_gv4)(arow1 + lane * 32 + 16);
                }
                for (int g = lane; g < n_grp; g += 32) {
                    const uint32_t nz0 = (sa0 != 0.0f)
                        ? ((a0_lo[0] | a0_lo[1] | a0_lo[2] | a0_lo[3] |
                            a0_hi[0] | a0_hi[1] | a0_hi[2] | a0_hi[3]) & 0x7F7F7F7Fu)
                        : 0u;
                    const uint32_t nz1 = (sa1 != 0.0f)
                        ? ((a1_lo[0] | a1_lo[1] | a1_lo[2] | a1_lo[3] |
                            a1_hi[0] | a1_hi[1] | a1_hi[2] | a1_hi[3]) & 0x7F7F7F7Fu)
                        : 0u;
                    const bool active = !m.zero_skip || (nz0 | nz1) != 0u;
                    mx_u32x4 w4 = { 0u, 0u, 0u, 0u };
                    float ws = 0.0f;
                    if (active) {
                        w4 = *(mx_gu4)(wbase + g * 16);
                        ws = mx_e8m0_f32(((mx_gu8)sbase)[g]);
                    }
                    const int gn = g + 32;
                    float sa0_n = 0.0f, sa1_n = 0.0f;
                    mx_u32x4 a0_lo_n = { 0u, 0u, 0u, 0u }, a0_hi_n = { 0u, 0u, 0u, 0u };
                    mx_u32x4 a1_lo_n = { 0u, 0u, 0u, 0u }, a1_hi_n = { 0u, 0u, 0u, 0u };
                    if (gn < n_grp) {
                        sa0_n   = ((mx_gf32)srow0)[gn];
                        sa1_n   = ((mx_gf32)srow1)[gn];
                        a0_lo_n = *(mx_gv4)(arow0 + gn * 32);
                        a0_hi_n = *(mx_gv4)(arow0 + gn * 32 + 16);
                        a1_lo_n = *(mx_gv4)(arow1 + gn * 32);
                        a1_hi_n = *(mx_gv4)(arow1 + gn * 32 + 16);
                    }
                    if (active) {
                        float g0 = 0.0f, g1 = 0.0f;
                        mx_dot8_e4m3_2(w4[0], a0_lo[0], a0_lo[1], a1_lo[0], a1_lo[1], g0, g1);
                        mx_dot8_e4m3_2(w4[1], a0_lo[2], a0_lo[3], a1_lo[2], a1_lo[3], g0, g1);
                        mx_dot8_e4m3_2(w4[2], a0_hi[0], a0_hi[1], a1_hi[0], a1_hi[1], g0, g1);
                        mx_dot8_e4m3_2(w4[3], a0_hi[2], a0_hi[3], a1_hi[2], a1_hi[3], g0, g1);
                        if (!m.zero_skip || nz0) acc0 = fmaf(g0 * kMxE4M3Scale, ws * sa0, acc0);
                        if (!m.zero_skip || nz1) acc1 = fmaf(g1 * kMxE4M3Scale, ws * sa1, acc1);
                    }
                    sa0 = sa0_n; a0_lo = a0_lo_n; a0_hi = a0_hi_n;
                    sa1 = sa1_n; a1_lo = a1_lo_n; a1_hi = a1_hi_n;
                }
                acc0 = mx_wave_sum_f(acc0);
                acc1 = mx_wave_sum_f(acc1);
                if (lane == 0) {
                    ((mx_wu16)y)[(int64_t)rs * m.xr + col]       = mx_rne_bf16(acc0);
                    ((mx_wu16)y)[(int64_t)(rs + 1) * m.xr + col] = mx_rne_bf16(acc1);
                }
            }
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

template <int GPL, bool PACKED>
struct MxStreamAct { mx_u32x4 q[GPL * 2]; float s[GPL]; };
template <int GPL>
struct MxStreamAct<GPL, false> { uint32_t h[GPL * 16]; float s[GPL]; };

/* The down projection where a wave covers up to 1024 * GPL of K (GPL groups of 32 a lane),
 * for the short expert runs of decode and verify steps. GPL=1 covers K=1024 (Nano TP4),
 * GPL=2 covers K=2048 (Nano TP2) and partial K=1792 (Flash-422B WS4, PARTIAL=true guards
 * group g >= 1 with lane + 32 * g < n_grp), and GPL=4 covers K=4096 (Nano TP1) using packed
 * 32-bit E4M3 activations (v_dot4_f32_fp8_fp8 on GFX12) to stay scratch-free in registers.
 *
 * At these heights the launch is bound by how many weight bytes are in flight, not by arithmetic.
 * So the weights never wait for the activations (moe_mxfp4_down_decode_kernel holds them back to
 * skip groups whose activations are all zero; on this model such groups never fill a 64-byte
 * line, and the skip saved no traffic), each wave walks a contiguous run of columns, holds the
 * run's one or two activation rows in registers and keeps the next two columns in flight. The two
 * column buffers alternate by name: copying a buffer would wait for its load.
 * Sums run in moe_mxfp4_down_decode_kernel's order, so the output is bit-identical to it. */
template <int GPL, bool PARTIAL, class CH>
__global__ __launch_bounds__(128) R4D_WAVES(8)
void moe_mxfp4_down_stream_kernel(
    const uint8_t* __restrict__ aq,
    const float*   __restrict__ as,
    const void*    __restrict__ w0,
    const void*    __restrict__ s0,
    const int32_t* __restrict__ sorted,
    const int32_t* __restrict__ off,
    const void*    __restrict__ w1,
    const void*    __restrict__ s1,
    uint16_t*      __restrict__ y,
    MxDecMeta m)
{
    if constexpr (CH::on) r4d_chain_wait();
    (void)sorted;

    __shared__ int16_t  s_exp[kMxMaxAct];
    __shared__ int16_t  s_r0[kMxMaxAct];
    __shared__ int16_t  s_r1[kMxMaxAct];
    __shared__ uint32_t s_wcnt[4];

    const int n_act = __builtin_amdgcn_readfirstlane(
        mx_compact_experts(off, m.experts, s_exp, s_r0, s_r1, s_wcnt));

    const int tid   = (int)threadIdx.x;
    const int lane  = tid & 31;
    const int n_grp = m.K >> 5;
    const int wave  = __builtin_amdgcn_readfirstlane((int)blockIdx.x * 4 + (tid >> 5));
    const int waves = (int)gridDim.x * 4;
    const int total = n_act * m.N; /* columns over every active expert */
    const int c_end = (int)(((int64_t)total * (wave + 1)) / waves);

    constexpr bool kPackedAct = (R4D_MX_USE_DOT4_FP8 != 0) || (GPL >= 4);
    struct Col { mx_u32x4 w[GPL]; uint32_t e[GPL]; };

    for (int c = (int)(((int64_t)total * wave) / waves); c < c_end;) {
        const int act_i = c / m.N;
        const int col0  = c - act_i * m.N;
        const int e     = __builtin_amdgcn_readfirstlane((int)s_exp[act_i]);
        const int r0    = __builtin_amdgcn_readfirstlane((int)s_r0[act_i]);
        const int r1    = __builtin_amdgcn_readfirstlane((int)s_r1[act_i]);
        const int cols  = min(m.N - col0, c_end - c);
        const int cls   = e & 1;
        c += cols;
        const uint8_t* const wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1)
                                   + (int64_t)col0 * m.wrow[cls] + lane * 16;
        const uint8_t* const sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1)
                                   + (int64_t)col0 * m.srow[cls] + lane;

        auto fetch = [&](Col& b, int i) {
            i = min(i, cols - 1); /* past the end: a cached re-read, no branch around the loads */
#pragma unroll
            for (int g = 0; g < GPL; ++g) {
                if (!PARTIAL || (lane + g * 32) < n_grp) {
                    b.w[g] = *(mx_gu4)(wbase + (int64_t)i * m.wrow[cls] + g * 512);
                    b.e[g] = ((mx_gu8)sbase)[(int64_t)i * m.srow[cls] + g * 32];
                } else {
                    b.w[g] = mx_u32x4{ 0u, 0u, 0u, 0u };
                    b.e[g] = 0u;
                }
            }
        };

        for (int rs = r0; rs < r1; rs += 2) {
            const bool two = rs + 1 < r1;
            Col b0, b1;
            fetch(b0, 0);
            fetch(b1, 1);
            MxStreamAct<GPL, kPackedAct> a[2];
            if constexpr (kPackedAct) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const uint8_t* const ar = aq + (int64_t)(rs + (two ? r : 0)) * m.qr + lane * 32;
                    const float*   const sr = as + (int64_t)(rs + (two ? r : 0)) * m.sr + lane;
#pragma unroll
                    for (int g = 0; g < GPL; ++g) {
                        if (!PARTIAL || (lane + g * 32) < n_grp) {
                            a[r].q[2 * g]     = *(mx_gv4)(ar + g * 1024);
                            a[r].q[2 * g + 1] = *(mx_gv4)(ar + g * 1024 + 16);
                            a[r].s[g]         = ((mx_gf32)sr)[g * 32];
                        } else {
                            a[r].q[2 * g]     = mx_u32x4{ 0u, 0u, 0u, 0u };
                            a[r].q[2 * g + 1] = mx_u32x4{ 0u, 0u, 0u, 0u };
                            a[r].s[g]         = 0.0f;
                        }
                    }
                }
            } else {
                mx_u32x4 raw[2][GPL * 2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const uint8_t* const ar = aq + (int64_t)(rs + (two ? r : 0)) * m.qr + lane * 32;
                    const float*   const sr = as + (int64_t)(rs + (two ? r : 0)) * m.sr + lane;
#pragma unroll
                    for (int g = 0; g < GPL; ++g) {
                        if (!PARTIAL || (lane + g * 32) < n_grp) {
                            raw[r][2 * g]     = *(mx_gv4)(ar + g * 1024);
                            raw[r][2 * g + 1] = *(mx_gv4)(ar + g * 1024 + 16);
                            a[r].s[g]         = ((mx_gf32)sr)[g * 32];
                        } else {
                            raw[r][2 * g]     = mx_u32x4{ 0u, 0u, 0u, 0u };
                            raw[r][2 * g + 1] = mx_u32x4{ 0u, 0u, 0u, 0u };
                            a[r].s[g]         = 0.0f;
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
#pragma unroll
                    for (int i = 0; i < GPL * 8; ++i) {
                        const uint32_t v = raw[r][i >> 2][i & 3];
                        a[r].h[2 * i]     = mx_fp8_pair_h2<false>(v);
                        a[r].h[2 * i + 1] = mx_fp8_pair_h2<true>(v);
                    }
                }
            }
            auto column = [&](const Col& b, int i) {
                float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
                for (int g = 0; g < GPL; ++g) {
                    if (!PARTIAL || (lane + g * 32) < n_grp) {
                        const float ws = mx_e8m0_f32((uint8_t)b.e[g]);
                        float g0 = 0.0f, g1 = 0.0f;
                        if constexpr (kPackedAct) {
                            const mx_u32x4 a0_lo = a[0].q[2 * g];
                            const mx_u32x4 a0_hi = a[0].q[2 * g + 1];
                            const mx_u32x4 a1_lo = a[1].q[2 * g];
                            const mx_u32x4 a1_hi = a[1].q[2 * g + 1];
                            mx_dot8_e4m3_2(b.w[g][0], a0_lo[0], a0_lo[1], a1_lo[0], a1_lo[1], g0, g1);
                            mx_dot8_e4m3_2(b.w[g][1], a0_lo[2], a0_lo[3], a1_lo[2], a1_lo[3], g0, g1);
                            mx_dot8_e4m3_2(b.w[g][2], a0_hi[0], a0_hi[1], a1_hi[0], a1_hi[1], g0, g1);
                            mx_dot8_e4m3_2(b.w[g][3], a0_hi[2], a0_hi[3], a1_hi[2], a1_hi[3], g0, g1);
                            acc0 = fmaf(g0 * kMxE4M3Scale, ws * a[0].s[g], acc0);
                            acc1 = fmaf(g1 * kMxE4M3Scale, ws * a[1].s[g], acc1);
                        } else {
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                uint32_t h[4];
                                mx_unpack8_f16(b.w[g][q], h[0], h[1], h[2], h[3]);
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    g0 = mx_fdot2(h[j], a[0].h[g * 16 + q * 4 + j], g0);
                                    g1 = mx_fdot2(h[j], a[1].h[g * 16 + q * 4 + j], g1);
                                }
                            }
                            acc0 = fmaf(g0, ws * a[0].s[g], acc0);
                            acc1 = fmaf(g1, ws * a[1].s[g], acc1);
                        }
                    }
                }
                acc0 = mx_wave_sum_f(acc0);
                acc1 = mx_wave_sum_f(acc1);
                if (lane == 0) {
                    ((mx_wu16)y)[(int64_t)rs * m.xr + col0 + i] = mx_rne_bf16(acc0);
                    if (two) ((mx_wu16)y)[(int64_t)(rs + 1) * m.xr + col0 + i] = mx_rne_bf16(acc1);
                }
            };
            for (int i = 0; i < cols; i += 2) {
                column(b0, i);
                fetch(b0, i + 2);
                if (i + 1 < cols) {
                    column(b1, i + 1);
                    fetch(b1, i + 3);
                }
            }
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

int parse_mx_table(const RadTensor* t, uint32_t dt_a, uint32_t dt_b, int bits,
                   int64_t experts, int64_t n, int64_t k, int64_t* step, int* row) {
    if (!t || !t->data || t->rank != 3 || (t->dtype != dt_a && t->dtype != dt_b) ||
        t->shape[0] < experts || t->shape[1] != n || t->shape[2] != k ||
        t->stride[2] != 1 || t->stride[1] < k || (t->stride[1] * bits) % 8 ||
        (t->stride[1] * bits) / 8 > INT_MAX)
        return RAD_E_SHAPE;
    if (t->stride[0] && (t->stride[0] < n * t->stride[1] || (t->stride[0] * bits) % 8))
        return RAD_E_STRIDE;
    *step = (int64_t)t->stride[0] * bits / 8;
    *row  = (int)((int64_t)t->stride[1] * bits / 8);
    return RAD_OK;
}

}  /* namespace */

extern "C" int64_t r4d_scratch_nemo_moe_mxfp4_up_relu2_fp8(const RadArgs* a) {
    if (!a || !a->p) return 0;
    const int64_t M = rad_param_getdim(a->p, a->n_p, "M", kMxMaxM);
    const int64_t K = rad_param_geti(a->p, a->n_p, "K", 0);
    if (M < 1 || K < 128) return 0;
    return mx_up_l2_scratch_bytes(M > kMxMaxM ? kMxMaxM : M, K);
}

extern "C" int r4d_rad_nemo_moe_mxfp4_up_relu2_fp8(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 9) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tx   = r4d_opt(a, 0);
    const RadTensor* w[2] = { r4d_opt(a, 1), r4d_opt(a, 5) };
    const RadTensor* sc[2]= { r4d_opt(a, 2), r4d_opt(a, 6) };
    const RadTensor* tsor = r4d_opt(a, 3);
    const RadTensor* toff = r4d_opt(a, 4);
    const RadTensor* tq   = r4d_opt(a, 7);
    const RadTensor* ts   = r4d_opt(a, 8);
    if (!tx || !tsor || !toff || !tq || !ts ||
        !tx->data || !tsor->data || !toff->data || !tq->data || !ts->data)
        return R4D_NO(RAD_E_INVAL);
    if (tx->dtype != RAD_BF16 || tsor->dtype != RAD_I32 || toff->dtype != RAD_I32 ||
        tq->dtype != RAD_F8E4M3 || ts->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);

    const int64_t N  = (int64_t)r4d_geti_or(a, "N", 0);
    const int64_t K  = (int64_t)r4d_geti_or(a, "K", 0);
    const int64_t ne = (int64_t)r4d_geti_or(a, "n_expert", 0);
    const int64_t tk = (int64_t)r4d_geti_or(a, "top_k", 0);
    const float limit = (float)r4d_getf(a, "limit", 16.0);
    const int round_c = (int)r4d_geti_or(a, "round", 1);
    if (N < 32 || (N % 32) != 0 || K < 128 || K > kMxMaxKUp || (K % 128) != 0 ||
        ne < 2 || ne > 512 || tk < 1 || tk > 32 || !(limit > 0.0f))
        return R4D_NO(RAD_E_SHAPE);

    if (tx->rank != 2 || tx->stride[1] != 1 || (int64_t)tx->shape[1] < K ||
        ((uintptr_t)tx->data & 7u) || (tx->stride[0] & 3))
        return R4D_NO(RAD_E_SHAPE);
    const int64_t M_x = (int64_t)tx->shape[0];
    const int64_t M   = std::min<int64_t>(M_x, (int64_t)r4d_geti_or(a, "M", M_x));
    const int64_t T   = M * tk;
    if (M < 1 || M > kMxMaxM || T > kMxMaxSlots) return R4D_NO(RAD_E_SHAPE);
    if (tsor->rank != 1 || tsor->stride[0] != 1 || (int64_t)tsor->shape[0] < T ||
        toff->rank != 1 || toff->stride[0] != 1 || (int64_t)toff->shape[0] < ne + 1)
        return R4D_NO(RAD_E_SHAPE);
    if (tq->rank != 2 || tq->stride[1] != 1 || (int64_t)tq->shape[0] < T || (int64_t)tq->shape[1] < N ||
        ts->rank != 2 || ts->stride[1] != 1 || (int64_t)ts->shape[0] < T || (int64_t)ts->shape[1] < N / 32)
        return R4D_NO(RAD_E_SHAPE);

    MxDecMeta m{};
    for (int q = 0; q < 2; ++q) {
        const int64_t cnt_e = (ne + 1 - q) / 2;
        int rc = parse_mx_table(w[q], RAD_FP4E2M1, RAD_FP4E2M1, 4, cnt_e, N, K,
                                &m.wstep[q], &m.wrow[q]);
        if (rc != RAD_OK) return R4D_NO(rc);
        rc = parse_mx_table(sc[q], RAD_U8, RAD_E8M0, 8, cnt_e, N, K / 32,
                            &m.sstep[q], &m.srow[q]);
        if (rc != RAD_OK) return R4D_NO(rc);
    }
    m.xr      = (int64_t)tx->stride[0];
    m.qr      = (int64_t)tq->stride[0];
    m.sr      = (int64_t)ts->stride[0];
    m.M       = (int)M;
    m.T       = (int)T;
    m.N       = (int)N;
    m.K       = (int)K;
    m.experts = (int)ne;
    m.topk    = (int)tk;
    static const int zskip = [] {
        const char* e = std::getenv("RADIANCE_NEMO_MXFP4_ZSKIP");
        return !(e && e[0] == '0' && !e[1]) ? 1 : 0;
    }();
    m.zero_skip = zskip;
    m.limit   = limit;
    m.inv_lim = (limit == 16.0f || limit == 8.0f || limit == 32.0f || limit == 4.0f)
                    ? (1.0f / limit) : 0.0f;
    m.round_clamp = round_c ? 1 : 0;

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;

    const int64_t l2_need = mx_up_l2_scratch_bytes(M, K);
    if (l2_need > 0 && a->scratch && a->scratch_bytes >= l2_need) {
        const int64_t ah_b = (M * K + 255) & ~255LL;
        uint32_t* const g_ah = static_cast<uint32_t*>(a->scratch);
        uint8_t*  const g_as = reinterpret_cast<uint8_t*>(static_cast<char*>(a->scratch) + ah_b);
        const int q_wgs = (int)(((M * (K >> 5)) + 15) / 16);
        const int g_wgs = mx_pick_wgs(M, ch, kMxPersistent4);
        int qrc = RAD_OK;
        if (mx_chain_ok(ch, q_wgs)) {
            qrc = R4D_EMIT(st, (mx_quant_x_fp8_kernel<r4dchain>),
                           dim3((unsigned)q_wgs), dim3(128), 0,
                           (const uint16_t*)tx->data, g_ah, g_as, m.xr, m.M, m.K);
        } else {
            qrc = R4D_EMIT(st, (mx_quant_x_fp8_kernel<R4dUnchained>),
                           dim3((unsigned)q_wgs), dim3(128), 0,
                           (const uint16_t*)tx->data, g_ah, g_as, m.xr, m.M, m.K);
        }
        if (qrc != RAD_OK) return qrc;
        if (mx_chain_ok(ch, g_wgs)) {
            return R4D_EMIT(st, (moe_mxfp4_up_relu2_fp8_gmem_kernel<r4dchain>),
                            dim3((unsigned)g_wgs), dim3(128), 0,
                            g_ah, g_as, w[0]->data, sc[0]->data,
                            (const int32_t*)tsor->data, (const int32_t*)toff->data,
                            w[1]->data, sc[1]->data, (uint8_t*)tq->data, (float*)ts->data, m);
        }
        return R4D_EMIT(st, (moe_mxfp4_up_relu2_fp8_gmem_kernel<R4dUnchained>),
                        dim3((unsigned)g_wgs), dim3(128), 0,
                        g_ah, g_as, w[0]->data, sc[0]->data,
                        (const int32_t*)tsor->data, (const int32_t*)toff->data,
                        w[1]->data, sc[1]->data, (uint8_t*)tq->data, (float*)ts->data, m);
    }
#define MX_UP_EMIT(MM_, MK_, WGB_, PK_, SC8_, MAXG_)                                               \
    do {                                                                                           \
        const int gw_ = mx_pick_wgs(M, ch, (MAXG_));                                               \
        constexpr uint32_t lds_ = (uint32_t)sizeof(MxUpSmem<MM_, MK_, PK_, SC8_>);                 \
        if (mx_chain_ok(ch, gw_))                                                                  \
            return R4D_EMIT(st, (moe_mxfp4_up_relu2_fp8_kernel<MM_, MK_, WGB_, PK_, r4dchain, SC8_>), \
                            dim3((unsigned)gw_), dim3(128), lds_,                                  \
                            (const uint16_t*)tx->data, w[0]->data, sc[0]->data,                    \
                            (const int32_t*)tsor->data, (const int32_t*)toff->data,                \
                            w[1]->data, sc[1]->data, (uint8_t*)tq->data, (float*)ts->data, m);     \
        return R4D_EMIT(st, (moe_mxfp4_up_relu2_fp8_kernel<MM_, MK_, WGB_, PK_, R4dUnchained, SC8_>), \
                        dim3((unsigned)gw_), dim3(128), lds_,                                      \
                        (const uint16_t*)tx->data, w[0]->data, sc[0]->data,                        \
                        (const int32_t*)tsor->data, (const int32_t*)toff->data,                    \
                        w[1]->data, sc[1]->data, (uint8_t*)tq->data, (float*)ts->data, m);         \
    } while (0)

    if (K <= 768) {
        if (M <= 5)  MX_UP_EMIT(5, 768, 4, false, false, kMxPersistent4);
        /* A byte a scale keeps M <= 8 under 16 KiB, so four workgroups fit a CU. */
        if (M <= 8)  MX_UP_EMIT(8, 768, 4, false, true, kMxPersistent4);
        if (M <= 16) MX_UP_EMIT(16, 768, 2, false, false, kMxPersistent2);
        MX_UP_EMIT(32, 768, 2, true, true, kMxPersistent2);
    }
    if (K <= 1024) {
        if (M <= 4)  MX_UP_EMIT(4, 1024, 4, false, false, kMxPersistent4);
        if (M <= 8)  MX_UP_EMIT(8, 1024, 3, false, false, kMxPersistent3);
        if (M <= 16) MX_UP_EMIT(16, 1024, 3, true, true, kMxPersistent3);
        MX_UP_EMIT(32, 1024, 1, true, true, kMxPersistent1);
    }
    /* Flash-422B (K=1536): unpacked FP16 + E8M0 u8 keeps M<=4 at 16,080 B <= 16 KiB (4 WGs/CU);
     * packed E4M3 + E8M0 u8 keeps M<=8 <= 16 KiB (4 WGs/CU), M<=16 <= 28.3 KiB (2 WGs/CU),
     * and M<=32 <= 53.0 KiB (1 WG/CU). */
    if (M <= 4)  MX_UP_EMIT(4, kMxMaxKUp, 4, false, true, kMxPersistent4);
    if (M <= 8)  MX_UP_EMIT(8, kMxMaxKUp, 4, true, true, kMxPersistent4);
    if (M <= 16) MX_UP_EMIT(16, kMxMaxKUp, 2, true, true, kMxPersistent2);
    MX_UP_EMIT(32, kMxMaxKUp, 1, true, true, kMxPersistent1);
#undef MX_UP_EMIT
}

extern "C" int r4d_rad_nemo_moe_mxfp4_down_decode(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 9) return R4D_NO(RAD_E_INVAL);
    const RadTensor* taq  = r4d_opt(a, 0);
    const RadTensor* tas  = r4d_opt(a, 1);
    const RadTensor* w[2] = { r4d_opt(a, 2), r4d_opt(a, 6) };
    const RadTensor* sc[2]= { r4d_opt(a, 3), r4d_opt(a, 7) };
    const RadTensor* tsor = r4d_opt(a, 4);
    const RadTensor* toff = r4d_opt(a, 5);
    const RadTensor* ty   = r4d_opt(a, 8);
    if (!taq || !tas || !tsor || !toff || !ty ||
        !taq->data || !tas->data || !tsor->data || !toff->data || !ty->data)
        return R4D_NO(RAD_E_INVAL);
    if (taq->dtype != RAD_F8E4M3 || tas->dtype != RAD_F32 ||
        tsor->dtype != RAD_I32 || toff->dtype != RAD_I32 || ty->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);

    const int64_t N  = (int64_t)r4d_geti_or(a, "N", 0);
    const int64_t K  = (int64_t)r4d_geti_or(a, "K", 0);
    const int64_t ne = (int64_t)r4d_geti_or(a, "n_expert", 0);
    const int64_t tk = (int64_t)r4d_geti_or(a, "top_k", 0);
    if (N < 4 || (N % 4) != 0 || K < 128 || (K % 128) != 0 ||
        ne < 2 || ne > 512 || tk < 1 || tk > 32)
        return R4D_NO(RAD_E_SHAPE);

    if (ty->rank != 2 || ty->stride[1] != 1 || (int64_t)ty->shape[1] < N) return R4D_NO(RAD_E_SHAPE);
    const int64_t T_y = (int64_t)ty->shape[0];
    const int64_t M_p = (int64_t)r4d_geti_or(a, "M", T_y / tk);
    const int64_t T   = std::min<int64_t>(T_y, M_p * tk);
    if (T < 1 || T > kMxMaxSlots) return R4D_NO(RAD_E_SHAPE);
    if (taq->rank != 2 || taq->stride[1] != 1 || (int64_t)taq->shape[0] < T || (int64_t)taq->shape[1] < K ||
        ((uintptr_t)taq->data & 15u) || (taq->stride[0] & 15) ||
        tas->rank != 2 || tas->stride[1] != 1 || (int64_t)tas->shape[0] < T || (int64_t)tas->shape[1] < K / 32 ||
        tsor->rank != 1 || tsor->stride[0] != 1 || (int64_t)tsor->shape[0] < T ||
        toff->rank != 1 || toff->stride[0] != 1 || (int64_t)toff->shape[0] < ne + 1)
        return R4D_NO(RAD_E_SHAPE);

    MxDecMeta m{};
    for (int q = 0; q < 2; ++q) {
        const int64_t cnt_e = (ne + 1 - q) / 2;
        int rc = parse_mx_table(w[q], RAD_FP4E2M1, RAD_FP4E2M1, 4, cnt_e, N, K,
                                &m.wstep[q], &m.wrow[q]);
        if (rc != RAD_OK) return R4D_NO(rc);
        rc = parse_mx_table(sc[q], RAD_U8, RAD_E8M0, 8, cnt_e, N, K / 32,
                            &m.sstep[q], &m.srow[q]);
        if (rc != RAD_OK) return R4D_NO(rc);
    }
    m.xr      = (int64_t)ty->stride[0];
    m.qr      = (int64_t)taq->stride[0];
    m.sr      = (int64_t)tas->stride[0];
    m.M       = (int)(T / tk);
    m.T       = (int)T;
    m.N       = (int)N;
    m.K       = (int)K;
    m.experts = (int)ne;
    m.topk    = (int)tk;
    static const int zskip = [] {
        const char* e = std::getenv("RADIANCE_NEMO_MXFP4_ZSKIP");
        return !(e && e[0] == '0' && !e[1]) ? 1 : 0;
    }();
    m.zero_skip = zskip;

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const int gw = mx_pick_wgs(m.M, ch, kMxPersistent4);
    const hipStream_t st = (hipStream_t)s;
#define MX_DN_EMIT(...)                                                                            \
    R4D_EMIT(st, (__VA_ARGS__),                                                                    \
             dim3((unsigned)gw), dim3(128), 0,                                                     \
             (const uint8_t*)taq->data, (const float*)tas->data,                                   \
             w[0]->data, sc[0]->data,                                                              \
             (const int32_t*)tsor->data, (const int32_t*)toff->data,                               \
             w[1]->data, sc[1]->data, (uint16_t*)ty->data, m)
    const bool chained = mx_chain_ok(ch, gw);
    if (K < 1024 && (K % 32) == 0)
        return chained ? MX_DN_EMIT(moe_mxfp4_down_stream_kernel<1, true, r4dchain>)
                       : MX_DN_EMIT(moe_mxfp4_down_stream_kernel<1, true, R4dUnchained>);
    if (K == 1024)
        return chained ? MX_DN_EMIT(moe_mxfp4_down_stream_kernel<1, false, r4dchain>)
                       : MX_DN_EMIT(moe_mxfp4_down_stream_kernel<1, false, R4dUnchained>);
    if (K == 2048)
        return chained ? MX_DN_EMIT(moe_mxfp4_down_stream_kernel<2, false, r4dchain>)
                       : MX_DN_EMIT(moe_mxfp4_down_stream_kernel<2, false, R4dUnchained>);
    if (K > 1024 && K < 2048 && (K % 32) == 0)
        return chained ? MX_DN_EMIT(moe_mxfp4_down_stream_kernel<2, true, r4dchain>)
                       : MX_DN_EMIT(moe_mxfp4_down_stream_kernel<2, true, R4dUnchained>);
    if (K == 4096)
        return chained ? MX_DN_EMIT(moe_mxfp4_down_stream_kernel<4, false, r4dchain>)
                       : MX_DN_EMIT(moe_mxfp4_down_stream_kernel<4, false, R4dUnchained>);
    return chained ? MX_DN_EMIT(moe_mxfp4_down_decode_kernel<r4dchain>)
                   : MX_DN_EMIT(moe_mxfp4_down_decode_kernel<R4dUnchained>);
#undef MX_DN_EMIT
}
