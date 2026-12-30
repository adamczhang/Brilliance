// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_muse_qk_norm_rope_kv.hip -- wave-packed RDNA 4 fused Q/K weightless RMSNorm + NeoX RoPE +
 * paged KV store and per-step RoPE cos/sin table generator for Meta Muse Glimmer 1.0 / 1.5.
 *
 * Exports two chained ops:
 *   1. muse_rope_table: computes [M, 128] f32 ([cos_0..63, sin_0..63] per token row) ONCE per step
 *      (16 blocks x 2 waves at T=16 = 32 waves, eliminating 1,358,976 redundant powf/sincosf calls
 *      across 39 sliding layers).
 *   2. muse_qk_norm_rope_kv: 1 workgroup per token row (8 waves = 256 threads, 1 wave per 128-dim
 *      head). Each lane owns 4 dims: (2*l, 2*l+1, 64+2*l, 64+2*l+1), yielding coalesced 128-byte
 *      cache-line loads/stores, zero LDS and zero barriers for RMSNorm, NeoX RoPE (when cos_sin is
 *      supplied), and bf16/i8/f8e4m3 KV store.
 *      At T=16: 16 blocks / 128 waves (down from 544 blocks / 2,176 waves), keeping the launch
 *      inside R4D_CHAIN_TINY=16 (fast s_sleep(1) polling) and v2.13.0 chain_room().
 */
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "rad_yarn.h"
#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "r4d_muse_qk_norm_rope_kv.hip requires wave32 (RDNA 4 / gfx12)"
#endif

namespace {

constexpr uint32_t kHeadDim   = 128u;
constexpr uint32_t kHalfDim   = kHeadDim / 2u;   /* 64 */
constexpr uint32_t kPackThr   = 256u;
constexpr uint32_t kPackWaves = kPackThr / 32u;  /* 8 waves per token row */
constexpr uint32_t kTabThr    = 64u;             /* 2 waves per token row for muse_rope_table */
constexpr uint32_t kTabWaves  = kTabThr / 32u;

enum {
    KV_BF16 = 1,
    KV_I8   = 2,
    KV_FP8  = 3,
};

/* Software f32 -> E4M3-fn matching stock libgeneric gen_f32_to_e4m3 bit-for-bit. */
__device__ __forceinline__ uint32_t muse_f32_to_e4m3(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    const uint32_t s = (u >> 24) & 0x80u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return s | 0x7fu;
    if (a >= 0x43e00000u) return s | 0x7eu;
    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -10) return s;
    if (e < -6) {
        const int sh = -6 - e + 20;
        m |= 0x800000u;
        const uint32_t lo = m & ((1u << sh) - 1u);
        uint32_t q = m >> sh;
        const uint32_t half = 1u << (sh - 1);
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return s | q;
    }
    uint32_t q = m >> 20;
    const uint32_t lo = m & 0xfffffu;
    if (lo > 0x80000u || (lo == 0x80000u && (q & 1u))) ++q;
    int ee = e + 7;
    if (q == 0x8u) { q = 0; ++ee; }
    if (ee > 15 || (ee == 15 && q >= 7u)) return s | 0x7eu;
    return s | ((uint32_t)ee << 3) | q;
}

/* ---- muse_rope_table ------------------------------------------------------------------------ */

__device__ __forceinline__ void muse_rope_table_body(
    const int32_t* __restrict__ pos, float* __restrict__ cs_out,
    uint32_t M, uint32_t cs_ld, float theta, float rscale, RadYarn yarn) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t t = threadIdx.x;
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const float p0  = (float)pos[m] / div;
    float inv = 1.0f / powf(theta, (float)(2u * t) / (float)kHeadDim);
    inv = yarn.frequency(inv, (int)t);
    float c = 1.0f, s = 0.0f;
    sincosf(p0 * inv, &s, &c);
    if (yarn.factor != 0.0f) {
        c *= yarn.magnitude;
        s *= yarn.magnitude;
    }
    float* const dst = cs_out + (size_t)m * cs_ld;
    dst[t]            = c;
    dst[kHalfDim + t] = s;
}

template <class CH>
__global__ __launch_bounds__(kTabThr) void muse_rope_table_kernel(
    const int32_t* __restrict__ pos, float* __restrict__ cs_out,
    uint32_t M, uint32_t cs_ld, float theta, float rscale, RadYarn yarn) {
    if constexpr (CH::on) r4d_chain_wait();
    muse_rope_table_body(pos, cs_out, M, cs_ld, theta, rscale, yarn);
    if constexpr (CH::on) r4d_chain_done();
}

/* ---- muse_qk_norm_rope_kv (wave-packed, 1 WG per token row, 1 wave per head) ---------------- */

__device__ __forceinline__ uint16_t pack_i8x2(int q0, int q1) {
    return (uint16_t)((uint8_t)(int8_t)q0) | ((uint16_t)(uint8_t)(int8_t)q1 << 8);
}

__device__ __forceinline__ uint16_t pack_u8x2(uint8_t a, uint8_t b) {
    return (uint16_t)a | ((uint16_t)b << 8);
}

template <int KV>
__device__ __forceinline__ void store_kv_wave(
    void* __restrict__ kvc, size_t r0, uint32_t lane,
    uint32_t k_lo, uint32_t k_hi, uint32_t v_lo, uint32_t v_hi,
    float k_inv, float v_inv) {
    if constexpr (KV == KV_BF16) {
        uint32_t* const dst32 = reinterpret_cast<uint32_t*>(
            reinterpret_cast<uint16_t*>(kvc) + r0);
        dst32[lane]       = k_lo;
        dst32[32u + lane] = k_hi;
        dst32[64u + lane] = v_lo;
        dst32[96u + lane] = v_hi;
    } else if constexpr (KV == KV_I8) {
        const float k0 = bf16w_lo(k_lo), k1 = bf16w_hi(k_lo);
        const float k2 = bf16w_lo(k_hi), k3 = bf16w_hi(k_hi);
        const float v0 = bf16w_lo(v_lo), v1 = bf16w_hi(v_lo);
        const float v2 = bf16w_lo(v_hi), v3 = bf16w_hi(v_hi);

        float km = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
        float vm = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        km = r4d_wave_max(km);
        vm = r4d_wave_max(vm);

        const __fp16 k16 = (__fp16)fminf(km / 127.0f, 515.0f);
        const __fp16 v16 = (__fp16)fminf(vm / 127.0f, 515.0f);
        const float ksc = (float)k16;
        const float vsc = (float)v16;
        const float iks = ksc > 0.0f ? (1.0f / ksc) : 0.0f;
        const float ivs = vsc > 0.0f ? (1.0f / vsc) : 0.0f;

        auto qi8 = [](float val, float inv) -> int {
            return (int)fminf(fmaxf(rintf(val * inv), -127.0f), 127.0f);
        };
        uint8_t* const dst = reinterpret_cast<uint8_t*>(kvc) + r0;
        uint16_t* const d16 = reinterpret_cast<uint16_t*>(dst);
        d16[lane]       = pack_i8x2(qi8(k0, iks), qi8(k1, iks));
        d16[32u + lane] = pack_i8x2(qi8(k2, iks), qi8(k3, iks));
        d16[64u + lane] = pack_i8x2(qi8(v0, ivs), qi8(v1, ivs));
        d16[96u + lane] = pack_i8x2(qi8(v2, ivs), qi8(v3, ivs));
        if (lane == 0u) {
            const uint32_t sc_pair =
                (uint32_t)__builtin_bit_cast(uint16_t, k16) |
                ((uint32_t)__builtin_bit_cast(uint16_t, v16) << 16);
            *reinterpret_cast<uint32_t*>(dst + 2u * kHeadDim) = sc_pair;
        }
    } else if constexpr (KV == KV_FP8) {
        auto qe4 = [](float val, float inv) -> uint8_t {
            return (uint8_t)muse_f32_to_e4m3(fminf(fmaxf(val * inv, -448.0f), 448.0f));
        };
        uint16_t* const d16 = reinterpret_cast<uint16_t*>(
            reinterpret_cast<uint8_t*>(kvc) + r0);
        d16[lane]       = pack_u8x2(qe4(bf16w_lo(k_lo), k_inv), qe4(bf16w_hi(k_lo), k_inv));
        d16[32u + lane] = pack_u8x2(qe4(bf16w_lo(k_hi), k_inv), qe4(bf16w_hi(k_hi), k_inv));
        d16[64u + lane] = pack_u8x2(qe4(bf16w_lo(v_lo), v_inv), qe4(bf16w_hi(v_lo), v_inv));
        d16[96u + lane] = pack_u8x2(qe4(bf16w_lo(v_hi), v_inv), qe4(bf16w_hi(v_hi), v_inv));
    }
}

#define MUSE_QKRK_PARAMS                                                                       \
    uint16_t* __restrict__ q, uint16_t* __restrict__ k, const uint16_t* __restrict__ v,        \
    const int32_t* __restrict__ pos, const int32_t* __restrict__ slot,                         \
    void* __restrict__ kvc, const float* __restrict__ cos_sin,                                 \
    uint32_t M, uint32_t nq, uint32_t nkv,                                                     \
    uint32_t q_ld, uint32_t k_ld, uint32_t v_ld, uint32_t cs_ld,                               \
    float eps, float q_mult, float theta, float rscale, RadYarn yarn,                          \
    uint32_t n_pos, uint32_t block_size, uint32_t n_blocks, float k_inv, float v_inv

#define MUSE_QKRK_ARGS                                                                         \
    q, k, v, pos, slot, kvc, cos_sin, M, nq, nkv, q_ld, k_ld, v_ld, cs_ld,                     \
    eps, q_mult, theta, rscale, yarn, n_pos, block_size, n_blocks, k_inv, v_inv

template <bool ROPE, bool HAS_CS, int KV>
__device__ __forceinline__ void muse_qk_norm_rope_kv_body(MUSE_QKRK_PARAMS) {
    __shared__ float s_cos[(ROPE && !HAS_CS) ? kHalfDim : 1u];
    __shared__ float s_sin[(ROPE && !HAS_CS) ? kHalfDim : 1u];

    const uint32_t m = blockIdx.x;
    if (m >= M) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    float c0 = 1.0f, c1 = 1.0f, s0 = 0.0f, s1 = 0.0f;
    bool apply_rope = false;
    if constexpr (ROPE && HAS_CS) {
        const float* const cs_row = cos_sin + (size_t)m * cs_ld;
        const float2 cc = *reinterpret_cast<const float2*>(cs_row + 2u * lane);
        const float2 ss = *reinterpret_cast<const float2*>(cs_row + kHalfDim + 2u * lane);
        c0 = cc.x; c1 = cc.y;
        s0 = ss.x; s1 = ss.y;
        apply_rope = true;
    } else if constexpr (ROPE && !HAS_CS) {
        if (pos && m < n_pos) {
            if (tid < kHalfDim) {
                const float div = rscale != 0.0f ? rscale : 1.0f;
                const float p0  = (float)pos[m] / div;
                float inv = 1.0f / powf(theta, (float)(2u * tid) / (float)kHeadDim);
                inv = yarn.frequency(inv, (int)tid);
                float c = 1.0f, s = 0.0f;
                sincosf(p0 * inv, &s, &c);
                if (yarn.factor != 0.0f) {
                    c *= yarn.magnitude;
                    s *= yarn.magnitude;
                }
                s_cos[tid] = c;
                s_sin[tid] = s;
            }
            lds_barrier();
            c0 = s_cos[2u * lane];
            c1 = s_cos[2u * lane + 1u];
            s0 = s_sin[2u * lane];
            s1 = s_sin[2u * lane + 1u];
            apply_rope = true;
        }
    }

    const int32_t  sl     = slot[m];
    const bool     sl_ok  = (sl >= 0) && ((uint32_t)sl / block_size < n_blocks);
    const uint32_t sl_blk = sl_ok ? ((uint32_t)sl / block_size) : 0u;
    const uint32_t sl_off = sl_ok ? ((uint32_t)sl % block_size) : 0u;
    const uint32_t heads  = nq + nkv;

    for (uint32_t hh = wave; hh < heads; hh += kPackWaves) {
        const bool     isq = hh < nq;
        const uint32_t h   = isq ? hh : (hh - nq);
        uint32_t* const x32 = reinterpret_cast<uint32_t*>(
            isq ? (q + (size_t)m * q_ld + (size_t)h * kHeadDim)
                : (k + (size_t)m * k_ld + (size_t)h * kHeadDim));

        const uint32_t w_lo = x32[lane];
        const uint32_t w_hi = x32[32u + lane];
        const float f0 = bf16w_lo(w_lo), f1 = bf16w_hi(w_lo);
        const float f2 = bf16w_lo(w_hi), f3 = bf16w_hi(w_hi);

        const float ss = r4d_wave_sum((f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3));
        const float inv_rms = rsqrtf(ss / (float)kHeadDim + eps);
        const float mult    = isq ? q_mult : 1.0f;

        uint32_t out_lo = bf16x2_rne_nan((f0 * inv_rms) * mult, (f1 * inv_rms) * mult);
        uint32_t out_hi = bf16x2_rne_nan((f2 * inv_rms) * mult, (f3 * inv_rms) * mult);

        if constexpr (ROPE) {
            if (apply_rope) {
                const float n0 = bf16w_lo(out_lo), n1 = bf16w_hi(out_lo);
                const float n2 = bf16w_lo(out_hi), n3 = bf16w_hi(out_hi);
                out_lo = bf16x2_rne_nan(n0 * c0 - n2 * s0, n1 * c1 - n3 * s1);
                out_hi = bf16x2_rne_nan(n0 * s0 + n2 * c0, n1 * s1 + n3 * c1);
            }
        }

        x32[lane]       = out_lo;
        x32[32u + lane] = out_hi;

        if (!isq && sl_ok) {
            constexpr size_t kRow = (KV == KV_I8) ? (2u * kHeadDim + 4u) : (2u * kHeadDim);
            const size_t r0 = (((size_t)sl_blk * nkv + h) * block_size + sl_off) * kRow;
            const uint32_t* const v32 = reinterpret_cast<const uint32_t*>(
                v + (size_t)m * v_ld + (size_t)h * kHeadDim);
            store_kv_wave<KV>(kvc, r0, lane, out_lo, out_hi, v32[lane], v32[32u + lane],
                              k_inv, v_inv);
        }
    }
}

template <bool ROPE, bool HAS_CS, int KV, class CH>
__global__ __launch_bounds__(kPackThr) void muse_qk_norm_rope_kv_kernel(MUSE_QKRK_PARAMS) {
    if constexpr (CH::on) r4d_chain_wait();
    muse_qk_norm_rope_kv_body<ROPE, HAS_CS, KV>(MUSE_QKRK_ARGS);
    if constexpr (CH::on) r4d_chain_done();
}

#undef MUSE_QKRK_ARGS
#undef MUSE_QKRK_PARAMS

}  /* namespace */

extern "C" int r4d_rad_muse_rope_table(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tpos = r4d_opt(a, 0);
    const RadTensor* tcs  = r4d_opt(a, 1);
    if (!tpos || !tcs || !tpos->data || !tcs->data) return R4D_NO(RAD_E_INVAL);
    if (tpos->dtype != RAD_I32 || tcs->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(tpos)) return R4D_NO(RAD_E_STRIDE);

    const long long hd = r4d_geti_or(a, "head_dim", 0);
    if (hd != (long long)kHeadDim) return R4D_NO(RAD_E_SHAPE);
    long long Mcs = 0;
    const long long cs_ld = r4d_rows_pitch(tcs, kHeadDim, &Mcs);
    if (cs_ld < 0 || (cs_ld & 1) != 0) return R4D_NO(RAD_E_STRIDE);
    if (Mcs < 1 || r4d_numel(tpos) < Mcs) return R4D_NO(RAD_E_SHAPE);
    if (!rad_ptr_aligned(tcs->data, 8)) return R4D_NO(RAD_E_ALIGN);

    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return R4D_NO(RAD_E_INVAL);

    const float theta  = (float)r4d_getf(a, "theta", 500000.0);
    const float rscale = (float)r4d_getf(a, "scale", 1.0);
    const bool  chain  = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t g_rows = r4d_cliff_rows((uint32_t)Mcs, 1u, kTabWaves);

    if (chain)
        return R4D_EMIT(stream, (muse_rope_table_kernel<r4dchain>), dim3(g_rows), dim3(kTabThr), 0,
                        (const int32_t*)tpos->data, (float*)tcs->data,
                        (uint32_t)Mcs, (uint32_t)cs_ld, theta, rscale, yarn);
    return R4D_EMIT(stream, (muse_rope_table_kernel<R4dUnchained>), dim3(g_rows), dim3(kTabThr), 0,
                    (const int32_t*)tpos->data, (float*)tcs->data,
                    (uint32_t)Mcs, (uint32_t)cs_ld, theta, rscale, yarn);
}

extern "C" int r4d_rad_muse_qk_norm_rope_kv(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 6) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tq   = r4d_opt(a, 0);
    const RadTensor* tk   = r4d_opt(a, 1);
    const RadTensor* tv   = r4d_opt(a, 2);
    const RadTensor* tpos = r4d_opt(a, 3);
    const RadTensor* tsl  = r4d_opt(a, 4);
    const RadTensor* tkv  = r4d_opt(a, 5);
    const RadTensor* tcs  = (a->n_t >= 7) ? r4d_opt(a, 6) : nullptr;
    if (!tq || !tk || !tv || !tsl || !tkv ||
        !tq->data || !tk->data || !tv->data || !tsl->data || !tkv->data)
        return R4D_NO(RAD_E_INVAL);
    if (tq->dtype != RAD_BF16 || tk->dtype != RAD_BF16 || tv->dtype != RAD_BF16 ||
        tsl->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);

    const long long hd  = r4d_geti_or(a, "head_dim", 0);
    const long long nq  = r4d_geti_or(a, "n_head", 0);
    const long long nkv = r4d_geti_or(a, "n_head_kv", 0);
    const long long bs  = r4d_geti_or(a, "block_size", 0);
    const long long rot = r4d_geti_or(a, "rotary_dim", 0);
    if (hd != (long long)kHeadDim || nq < 1 || nkv < 1 || bs < 1 || (rot != 0 && rot != hd))
        return R4D_NO(RAD_E_SHAPE);

    long long Mq = 0, Mk = 0, Mv = 0;
    const long long q_ld = r4d_rows_pitch(tq, nq * hd, &Mq);
    const long long k_ld = r4d_rows_pitch(tk, nkv * hd, &Mk);
    const long long v_ld = r4d_rows_pitch(tv, nkv * hd, &Mv);
    if (q_ld < 0 || k_ld < 0 || v_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (((q_ld | k_ld | v_ld) & 1) != 0) return R4D_NO(RAD_E_ALIGN);
    if (!rad_ptr_aligned(tq->data, 4) || !rad_ptr_aligned(tk->data, 4) ||
        !rad_ptr_aligned(tv->data, 4) || !rad_ptr_aligned(tkv->data, 4))
        return R4D_NO(RAD_E_ALIGN);
    if (Mq < 1 || Mk != Mq || Mv != Mq) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(tsl) || !r4d_contig(tkv) || r4d_numel(tsl) < Mq) return R4D_NO(RAD_E_SHAPE);

    const bool rope = rot == hd;
    uint32_t n_pos = 0;
    const int32_t* pos_p = nullptr;
    const float*   cs_p  = nullptr;
    uint32_t       cs_ld = 0;
    bool           has_cs = false;

    if (rope) {
        if (tcs && tcs->data) {
            if (tcs->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
            long long Mcs = 0;
            const long long ld = r4d_rows_pitch(tcs, kHeadDim, &Mcs);
            if (ld < 0 || (ld & 1) != 0) return R4D_NO(RAD_E_STRIDE);
            if (!rad_ptr_aligned(tcs->data, 8)) return R4D_NO(RAD_E_ALIGN);
            if (Mcs < Mq) return R4D_NO(RAD_E_SHAPE);
            cs_p   = (const float*)tcs->data;
            cs_ld  = (uint32_t)ld;
            has_cs = true;
        } else {
            if (!tpos || !tpos->data) return R4D_NO(RAD_E_INVAL);
            if (tpos->dtype != RAD_I32 || !r4d_contig(tpos)) return R4D_NO(RAD_E_DTYPE);
            const long long np = r4d_numel(tpos);
            if (np < Mq) return R4D_NO(RAD_E_SHAPE);
            n_pos = (uint32_t)np;
            pos_p = (const int32_t*)tpos->data;
        }
    }

    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return R4D_NO(RAD_E_INVAL);

    int kvw = 0;
    long long want_row = 2 * hd;
    float k_inv = 1.0f, v_inv = 1.0f;
    if (tkv->dtype == RAD_BF16) {
        kvw = KV_BF16;
        want_row = 2 * hd;
    } else if (tkv->dtype == RAD_I8) {
        kvw = KV_I8;
        want_row = 2 * hd + 4;
    } else if (tkv->dtype == RAD_F8E4M3) {
        const double ks = r4d_getf(a, "k_scale", 1.0);
        const double vs = r4d_getf(a, "v_scale", 1.0);
        if (!(ks > 0.0) || !(vs > 0.0)) return R4D_NO(RAD_E_INVAL);
        k_inv = 1.0f / (float)ks;
        v_inv = 1.0f / (float)vs;
        kvw = KV_FP8;
        want_row = 2 * hd;
    } else {
        return R4D_NO(RAD_E_DTYPE);
    }
    if (tkv->rank != 4 || tkv->shape[0] < 1 || tkv->shape[1] != nkv ||
        tkv->shape[2] != bs || tkv->shape[3] != want_row)
        return R4D_NO(RAD_E_SHAPE);

    const float eps    = (float)r4d_getf(a, "eps", 1e-5);
    const float q_mult = (float)r4d_getf(a, "q_mult", 3.87);
    const float theta  = (float)r4d_getf(a, "theta", 500000.0);
    const float rscale = (float)r4d_getf(a, "scale", 1.0);
    const bool  chain  = r4d_geti_or(a, "chain", 0) != 0;

    const uint32_t g_rows = r4d_cliff_rows((uint32_t)Mq, 1u, kPackWaves);
    const dim3 grid(g_rows);

#define EMIT_QKRK(R_, CS_, KV_, CH_)                                                           \
    R4D_EMIT(stream, (muse_qk_norm_rope_kv_kernel<R_, CS_, KV_, CH_>), grid, dim3(kPackThr), 0,\
             (uint16_t*)tq->data, (uint16_t*)tk->data, (const uint16_t*)tv->data,              \
             pos_p, (const int32_t*)tsl->data, tkv->data, cs_p,                                \
             (uint32_t)Mq, (uint32_t)nq, (uint32_t)nkv,                                        \
             (uint32_t)q_ld, (uint32_t)k_ld, (uint32_t)v_ld, cs_ld,                            \
             eps, q_mult, theta, rscale, yarn, n_pos,                                          \
             (uint32_t)bs, (uint32_t)tkv->shape[0], k_inv, v_inv)

#define DISPATCH_KV(R_, CS_, CH_)                                                              \
    do {                                                                                       \
        if (kvw == KV_BF16) return EMIT_QKRK(R_, CS_, KV_BF16, CH_);                           \
        if (kvw == KV_I8)   return EMIT_QKRK(R_, CS_, KV_I8,   CH_);                           \
        return EMIT_QKRK(R_, CS_, KV_FP8, CH_);                                                \
    } while (0)

    if (rope) {
        if (has_cs) {
            if (chain) DISPATCH_KV(true, true, r4dchain);
            else       DISPATCH_KV(true, true, R4dUnchained);
        } else {
            if (chain) DISPATCH_KV(true, false, r4dchain);
            else       DISPATCH_KV(true, false, R4dUnchained);
        }
    } else {
        if (chain) DISPATCH_KV(false, false, r4dchain);
        else       DISPATCH_KV(false, false, R4dUnchained);
    }
#undef DISPATCH_KV
#undef EMIT_QKRK
}
