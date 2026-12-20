// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_muse_qk_norm_rope_kv.hip -- fused Muse Glimmer Q/K weightless RMSNorm + optional NeoX RoPE
 * + paged KV cache store (bf16, i8, or f8e4m3) in one chained RDNA 4 launch.
 *
 * Replaces 5 launches on sliding layers (op_qn + op_kn + op_rq + op_rk + op_kv) and 3 launches on
 * full NoPE layers (op_qn + op_kn + op_kv) with 1 chained launch per layer (-182 launches/step on
 * Muse Glimmer 1.5 30B). Arithmetic matches stock rmsnorm + rope + kv_store bit-for-bit:
 *   - Exact 128-lane (= 4 active waves of kR4dSumLanes=256) ascending wave sum of squares
 *   - BF16 round-trip after RMSNorm and before NeoX RoPE
 *   - Exact rope_turn with RadYarn support and accurate sincosf
 *   - Exact kv_store byte layouts for bf16, i8 (f16 per-head scale clamped to 515.0), and f8e4m3
 */
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "rad_yarn.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

constexpr uint32_t kHeadDim = 128u;
constexpr uint32_t kWaves   = kHeadDim / 32u;

enum {
    KV_BF16 = 1,
    KV_I8   = 2,
    KV_FP8  = 3,
};

template <int KV>
__device__ __forceinline__ void store_kv_head(
    void* __restrict__ kvc, size_t r0, uint16_t k_bf16, uint16_t v_bf16,
    float k_inv, float v_inv, float (*s_m)[kWaves]) {
    const uint32_t t = threadIdx.x;
    if constexpr (KV == KV_BF16) {
        uint16_t* const dst = reinterpret_cast<uint16_t*>(kvc) + r0;
        dst[t]            = k_bf16;
        dst[kHeadDim + t] = v_bf16;
    } else if constexpr (KV == KV_I8) {
        const float kf = bf16_to_f32(k_bf16);
        const float vf = bf16_to_f32(v_bf16);
        float km = r4d_wave_max(fabsf(kf));
        float vm = r4d_wave_max(fabsf(vf));
        if ((t & 31u) == 0u) {
            s_m[0][t >> 5] = km;
            s_m[1][t >> 5] = vm;
        }
        lds_barrier();
        km = 0.0f;
        vm = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < kWaves; ++w) {
            km = fmaxf(km, s_m[0][w]);
            vm = fmaxf(vm, s_m[1][w]);
        }
        const __fp16 k16 = (__fp16)fminf(km / 127.0f, 515.0f);
        const __fp16 v16 = (__fp16)fminf(vm / 127.0f, 515.0f);
        const float ksc = (float)k16;
        const float vsc = (float)v16;
        const float kr  = ksc > 0.0f ? rintf(kf / ksc) : 0.0f;
        const float vr  = vsc > 0.0f ? rintf(vf / vsc) : 0.0f;
        uint8_t* const dst = reinterpret_cast<uint8_t*>(kvc) + r0;
        dst[t]            = (uint8_t)(int8_t)(int)fminf(fmaxf(kr, -127.0f), 127.0f);
        dst[kHeadDim + t] = (uint8_t)(int8_t)(int)fminf(fmaxf(vr, -127.0f), 127.0f);
        if (t == 0u) {
            *reinterpret_cast<uint16_t*>(dst + 2u * kHeadDim)      = __builtin_bit_cast(uint16_t, k16);
            *reinterpret_cast<uint16_t*>(dst + 2u * kHeadDim + 2u) = __builtin_bit_cast(uint16_t, v16);
        }
    } else if constexpr (KV == KV_FP8) {
        const float kf = fminf(fmaxf(bf16_to_f32(k_bf16) * k_inv, -448.0f), 448.0f);
        const float vf = fminf(fmaxf(bf16_to_f32(v_bf16) * v_inv, -448.0f), 448.0f);
        uint8_t* const dst = reinterpret_cast<uint8_t*>(kvc) + r0;
        dst[t]            = (uint8_t)muse_f32_to_e4m3(kf);
        dst[kHeadDim + t] = (uint8_t)muse_f32_to_e4m3(vf);
    }
}

#define MUSE_QKRK_PARAMS                                                                       \
    uint16_t* __restrict__ q, uint16_t* __restrict__ k, const uint16_t* __restrict__ v,        \
    const int32_t* __restrict__ pos, const int32_t* __restrict__ slot,                         \
    void* __restrict__ kvc,                                                                    \
    uint32_t M, uint32_t nq, uint32_t nkv, uint32_t q_ld, uint32_t k_ld, uint32_t v_ld,        \
    float eps, float q_mult, float theta, float rscale, RadYarn yarn,                          \
    uint32_t n_pos, uint32_t block_size, uint32_t n_blocks, float k_inv, float v_inv

#define MUSE_QKRK_ARGS                                                                         \
    q, k, v, pos, slot, kvc, M, nq, nkv, q_ld, k_ld, v_ld,                                     \
    eps, q_mult, theta, rscale, yarn, n_pos, block_size, n_blocks, k_inv, v_inv

template <bool ROPE, int KV>
__device__ __forceinline__ void muse_qk_norm_rope_kv_body(MUSE_QKRK_PARAMS) {
    __shared__ float    s_red[2][kWaves];
    __shared__ uint16_t s_nb[kHeadDim];
    __shared__ float    s_cos[ROPE ? (kHeadDim / 2u) : 1u];
    __shared__ float    s_sin[ROPE ? (kHeadDim / 2u) : 1u];

    const uint32_t heads = nq + nkv;
    const uint32_t m     = blockIdx.x / heads;
    const uint32_t hh    = blockIdx.x % heads;
    const uint32_t t     = threadIdx.x;
    if (m >= M) return;

    const bool     isq = hh < nq;
    const uint32_t h   = isq ? hh : (hh - nq);
    uint16_t* const x  = isq ? (q + (size_t)m * q_ld + (size_t)h * kHeadDim)
                             : (k + (size_t)m * k_ld + (size_t)h * kHeadDim);

    /* Compute RoPE angles in parallel with the norm load when sliding RoPE is active. */
    if constexpr (ROPE) {
        if (t < kHeadDim / 2u && pos && m < n_pos) {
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
            s_cos[t] = c;
            s_sin[t] = s;
        }
    }

    const float xv = bf16_to_f32(x[t]);
    const float ss = r4d_wave_sum(xv * xv);
    if ((t & 31u) == 0u) s_red[0][t >> 5] = ss;
    lds_barrier();

    float tot = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kWaves; ++w) tot += s_red[0][w];
    const float inv_rms = rsqrtf(tot / (float)kHeadDim + eps);
    const float mult    = isq ? q_mult : 1.0f;
    const uint16_t nb   = f32_to_bf16((xv * inv_rms) * mult);

    uint16_t out_bf16 = nb;
    if constexpr (ROPE) {
        s_nb[t] = nb;
        lds_barrier();
        if (pos && m < n_pos) {
            constexpr uint32_t kHalf = kHeadDim / 2u;
            const bool first = t < kHalf;
            const uint32_t pair = first ? t : (t - kHalf);
            const float x0 = bf16_to_f32(s_nb[pair]);
            const float x1 = bf16_to_f32(s_nb[pair + kHalf]);
            const float c  = s_cos[pair];
            const float s  = s_sin[pair];
            out_bf16 = f32_to_bf16(first ? (x0 * c - x1 * s) : (x0 * s + x1 * c));
        }
    }

    x[t] = out_bf16;

    if (!isq) {
        const int32_t sl = slot[m];
        if (sl >= 0 && (uint32_t)sl / block_size < n_blocks) {
            const uint32_t blk = (uint32_t)sl / block_size;
            const uint32_t off = (uint32_t)sl % block_size;
            constexpr size_t kRow = (KV == KV_I8) ? (2u * kHeadDim + 4u) : (2u * kHeadDim);
            const size_t r0 = (((size_t)blk * nkv + h) * block_size + off) * kRow;
            const uint16_t v_bf16 = v[(size_t)m * v_ld + (size_t)h * kHeadDim + t];
            store_kv_head<KV>(kvc, r0, out_bf16, v_bf16, k_inv, v_inv, s_red);
        }
    }
}

template <bool ROPE, int KV, class CH>
__global__ __launch_bounds__(kHeadDim) void muse_qk_norm_rope_kv_kernel(MUSE_QKRK_PARAMS) {
    if constexpr (CH::on) r4d_chain_wait();
    muse_qk_norm_rope_kv_body<ROPE, KV>(MUSE_QKRK_ARGS);
    if constexpr (CH::on) r4d_chain_done();
}

#undef MUSE_QKRK_ARGS
#undef MUSE_QKRK_PARAMS

}  /* namespace */

extern "C" int r4d_rad_muse_qk_norm_rope_kv(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 6) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tq   = r4d_opt(a, 0);
    const RadTensor* tk   = r4d_opt(a, 1);
    const RadTensor* tv   = r4d_opt(a, 2);
    const RadTensor* tpos = r4d_opt(a, 3);
    const RadTensor* tsl  = r4d_opt(a, 4);
    const RadTensor* tkv  = r4d_opt(a, 5);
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
    if (Mq < 1 || Mk != Mq || Mv != Mq) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(tsl) || !r4d_contig(tkv) || r4d_numel(tsl) < Mq) return R4D_NO(RAD_E_SHAPE);

    const bool rope = rot == hd;
    uint32_t n_pos = 0;
    const int32_t* pos_p = nullptr;
    if (rope) {
        if (!tpos || !tpos->data) return R4D_NO(RAD_E_INVAL);
        if (tpos->dtype != RAD_I32 || !r4d_contig(tpos)) return R4D_NO(RAD_E_DTYPE);
        const long long np = r4d_numel(tpos);
        if (np < Mq) return R4D_NO(RAD_E_SHAPE);
        n_pos = (uint32_t)np;
        pos_p = (const int32_t*)tpos->data;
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

    const uint32_t heads = (uint32_t)(nq + nkv);
    const uint32_t g_rows = r4d_cliff_rows((uint32_t)Mq, heads, kWaves);
    const dim3 grid(g_rows * heads);

#define EMIT_QKRK(R_, KV_, CH_)                                                                \
    R4D_EMIT(stream, (muse_qk_norm_rope_kv_kernel<R_, KV_, CH_>), grid, dim3(kHeadDim), 0,     \
             (uint16_t*)tq->data, (uint16_t*)tk->data, (const uint16_t*)tv->data,              \
             pos_p, (const int32_t*)tsl->data, tkv->data,                                      \
             (uint32_t)Mq, (uint32_t)nq, (uint32_t)nkv,                                        \
             (uint32_t)q_ld, (uint32_t)k_ld, (uint32_t)v_ld,                                   \
             eps, q_mult, theta, rscale, yarn, n_pos,                                          \
             (uint32_t)bs, (uint32_t)tkv->shape[0], k_inv, v_inv)

#define DISPATCH_KV(R_, CH_)                                                                   \
    do {                                                                                       \
        if (kvw == KV_BF16) return EMIT_QKRK(R_, KV_BF16, CH_);                                \
        if (kvw == KV_I8)   return EMIT_QKRK(R_, KV_I8,   CH_);                                \
        return EMIT_QKRK(R_, KV_FP8, CH_);                                                     \
    } while (0)

    if (rope) {
        if (chain) DISPATCH_KV(true, r4dchain);
        else       DISPATCH_KV(true, R4dUnchained);
    } else {
        if (chain) DISPATCH_KV(false, r4dchain);
        else       DISPATCH_KV(false, R4dUnchained);
    }
#undef DISPATCH_KV
#undef EMIT_QKRK
}
