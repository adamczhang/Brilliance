// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_wres_fused.hip: Fused wide-residual read, RMSNorm, FWHT128, and int8 quantization kernels
 * for NemoChonk (gfx1201, n in {3072, 5632}).
 *   1. wres_read_norm_had_quant_i8g: single-port read, RMSNorm, FWHT128, and int8 quantization.
 *   2. wres_read2_norm_had_quant_i8g: dual-port shortcut-MoE read from streams S in one pass.
 *
 * Uses a 6-wave (192-thread) register-cached kernel for n=3072 and an 11-wave (352-thread)
 * register-cached kernel for n=5632 (group=128 or 256) with level-2 r4dchain support.
 */

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_q8.h"
#include "r4d_plugin.h"

namespace {

constexpr int kMaxStreams = 8;
constexpr int kWresWaves  = 6;    /* 6 waves = 192 threads: 3072 / (6*256) = 2 exact iterations */

__device__ __forceinline__ uint16_t rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}
__device__ __forceinline__ float bf_f32(uint16_t h) {
    return bf16_to_f32(h);
}
__device__ __forceinline__ float rnd_bf16(float f) {
    return bf_f32(rne_bf16(f));
}
__device__ __forceinline__ float sigm_f32(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f) && __has_builtin(__builtin_amdgcn_rcpf)
    return __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-x * 1.4426950408889634074f));
#else
    return 1.0f / (1.0f + expf(-x));
#endif
}
__device__ __forceinline__ float coef_f32(const void* p, int is_bf16, int64_t st, int k) {
    return is_bf16 ? bf_f32(((const uint16_t*)p)[(int64_t)k * st])
                   : ((const float*)p)[(int64_t)k * st];
}
__device__ __forceinline__ float wave_sum_f(float v) {
    v = r4d_dpp_xor_add<0x161>(v);
    v = r4d_dpp_xor_add<0x162>(v);
    v = r4d_dpp_xor_add<0x164>(v);
    v = r4d_dpp_xor_add<0x168>(v);
    v += swap16(v);
    return v;
}
__device__ __forceinline__ float wave_max_f(float v) {
    return r4d_wave_max(v);
}
__device__ __forceinline__ void fwht128_4(float (&v)[4], int lane) {
    r4d_fwht_wave<128>(v, lane);
}

typedef unsigned int r4d_u32x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ r4d_u32x2 wres_load_u2_nt(const void* p, int nt) {
    if (nt) return __builtin_nontemporal_load(reinterpret_cast<const r4d_u32x2*>(p));
    return *reinterpret_cast<const r4d_u32x2*>(p);
}

/* ================================================================== 1. wres_read_norm_had_quant_i8g */
/* Specialized register-cached form: n = 3072 (6 waves) or n = 5632 (11 waves), group = 128|256.
 * Each thread holds 2 groups x 2 sub-blocks x 4 floats = 16 floats in VGPRs -> 1 barrier. */
template <int kN, int kWaves, int SUB, int NT, class CH>
__global__ __launch_bounds__(kWaves * 32)
void wres_read_norm_hq_i8g_reg_kernel(
    const uint16_t* __restrict__ S,
    const void*     __restrict__ r_logit,
    const float*    __restrict__ gain,
    int8_t*         __restrict__ q8,
    float*          __restrict__ s8,
    uint16_t*       __restrict__ x_out,
    int M, int ns, int64_t s_ld, int64_t q_ld, int64_t sc_ld, int64_t x_ld,
    int r_bf16, int64_t r_st, float eps)
{
    if constexpr (CH::on) r4d_chain_wait_vec();

    __shared__ float s_f[kMaxStreams];
    __shared__ float s_ss[kWaves];

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    constexpr int kGroups = kN / (128 * SUB);
    constexpr int kIters  = kGroups / kWaves; /* 2 for SUB=2, 4 for SUB=1 */

    if (tid < ns) s_f[tid] = rnd_bf16(sigm_f32(coef_f32(r_logit, r_bf16, r_st, tid)));
    lds_barrier();
    float f[kMaxStreams];
#pragma unroll
    for (int k = 0; k < kMaxStreams; ++k) f[k] = (k < ns) ? s_f[k] : 0.0f;

    const uint32_t uM = (M > 0) ? (uint32_t)M : 0u;
    for (uint32_t row = blockIdx.x; row < uM; row += gridDim.x) {
        const uint16_t* srow = S + (int64_t)row * s_ld;
        float rd[kIters][SUB][4];
        float ss = 0.0f;

#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int g = wave + it * kWaves;
#pragma unroll
            for (int h = 0; h < SUB; ++h) {
                const int c0 = (g * SUB + h) * 128 + lane * 4;
                float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (int k = 0; k < ns; ++k) {
                    const r4d_u32x2 su = wres_load_u2_nt(srow + (int64_t)k * kN + c0, NT);
                    const float fk = f[k];
                    acc[0] = acc[0] + fk * bf_f32((uint16_t)su[0]);
                    acc[1] = acc[1] + fk * bf_f32((uint16_t)(su[0] >> 16));
                    acc[2] = acc[2] + fk * bf_f32((uint16_t)su[1]);
                    acc[3] = acc[3] + fk * bf_f32((uint16_t)(su[1] >> 16));
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float v = rnd_bf16(acc[j]);
                    rd[it][h][j] = v;
                    ss = fmaf(v, v, ss);
                }
            }
        }

        ss = wave_sum_f(ss);
        if (lane == 0) s_ss[wave] = ss;
        lds_barrier();
        float tot_ss = 0.0f;
#pragma unroll
        for (int w = 0; w < kWaves; ++w) tot_ss += s_ss[w];
        const float rs = rsqrtf(tot_ss * (1.0f / (float)kN) + eps);

#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int g = wave + it * kWaves;
            float v[SUB][4];
            float mx = 0.0f;
#pragma unroll
            for (int h = 0; h < SUB; ++h) {
                const int c0 = (g * SUB + h) * 128 + lane * 4;
                const float4 gw4 = *(const float4*)(gain + c0);
                const float gw[4] = { gw4.x, gw4.y, gw4.z, gw4.w };
                uint16_t ob[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint16_t hb = rne_bf16((rd[it][h][j] * rs) * gw[j]);
                    ob[j]   = hb;
                    v[h][j] = bf_f32(hb);
                }
                if (x_out) {
                    const uint2 ou = make_uint2(
                        (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
                        (uint32_t)ob[2] | ((uint32_t)ob[3] << 16));
                    *(uint2*)(x_out + (int64_t)row * x_ld + c0) = ou;
                }
                fwht128_4(v[h], lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) mx = fmaxf(mx, fabsf(v[h][j]));
            }
            mx = wave_max_f(mx);
            const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
            const float inv = 1.0f / sc;
            if (lane == 0) s8[(int64_t)row * sc_ld + g] = sc;
#pragma unroll
            for (int h = 0; h < SUB; ++h) {
                const int c0 = (g * SUB + h) * 128 + lane * 4;
                *(uint32_t*)(q8 + (int64_t)row * q_ld + c0) =
                    q8_pack4<true>(v[h][0], v[h][1], v[h][2], v[h][3], inv);
            }
        }
        if (gridDim.x < uM - row) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== 2. wres_read2_norm_had_quant_i8g */
/* Dual-read for shortcut-MoE blocks: reads S ONCE and emits BOTH attention and router ports. */
template <int kN, int kWaves, int SUB, int NT, class CH>
__global__ __launch_bounds__(kWaves * 32)
void wres_read2_norm_hq_i8g_reg_kernel(
    const uint16_t* __restrict__ S,
    const void*     __restrict__ r1_logit,
    const float*    __restrict__ w1_gain,
    const void*     __restrict__ r2_logit,
    const float*    __restrict__ w2_gain,
    int8_t*         __restrict__ q8_1,
    float*          __restrict__ s8_1,
    uint16_t*       __restrict__ x_1,
    int8_t*         __restrict__ q8_2,
    float*          __restrict__ s8_2,
    uint16_t*       __restrict__ x_2,
    int M, int ns, int64_t s_ld,
    int64_t q1_ld, int64_t sc1_ld, int64_t x1_ld,
    int64_t q2_ld, int64_t sc2_ld, int64_t x2_ld,
    int r1_bf16, int64_t r1_st, int r2_bf16, int64_t r2_st, float eps)
{
    if constexpr (CH::on) r4d_chain_wait_vec();

    __shared__ float s_f1[kMaxStreams];
    __shared__ float s_f2[kMaxStreams];
    __shared__ float s_ss1[kWaves];
    __shared__ float s_ss2[kWaves];

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    constexpr int kGroups = kN / (128 * SUB);
    constexpr int kIters  = kGroups / kWaves;

    if (tid < ns) {
        s_f1[tid] = rnd_bf16(sigm_f32(coef_f32(r1_logit, r1_bf16, r1_st, tid)));
        s_f2[tid] = rnd_bf16(sigm_f32(coef_f32(r2_logit, r2_bf16, r2_st, tid)));
    }
    lds_barrier();
    float f1[kMaxStreams], f2[kMaxStreams];
#pragma unroll
    for (int k = 0; k < kMaxStreams; ++k) {
        f1[k] = (k < ns) ? s_f1[k] : 0.0f;
        f2[k] = (k < ns) ? s_f2[k] : 0.0f;
    }

    const uint32_t uM = (M > 0) ? (uint32_t)M : 0u;
    for (uint32_t row = blockIdx.x; row < uM; row += gridDim.x) {
        const uint16_t* srow = S + (int64_t)row * s_ld;
        float rd1[kIters][SUB][4], rd2[kIters][SUB][4];
        float ss1 = 0.0f, ss2 = 0.0f;

#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int g = wave + it * kWaves;
#pragma unroll
            for (int h = 0; h < SUB; ++h) {
                const int c0 = (g * SUB + h) * 128 + lane * 4;
                float a1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                float a2[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (int k = 0; k < ns; ++k) {
                    const r4d_u32x2 su = wres_load_u2_nt(srow + (int64_t)k * kN + c0, NT);
                    const float sv0 = bf_f32((uint16_t)su[0]);
                    const float sv1 = bf_f32((uint16_t)(su[0] >> 16));
                    const float sv2 = bf_f32((uint16_t)su[1]);
                    const float sv3 = bf_f32((uint16_t)(su[1] >> 16));
                    const float k1 = f1[k], k2 = f2[k];
                    a1[0] = a1[0] + k1 * sv0; a1[1] = a1[1] + k1 * sv1;
                    a1[2] = a1[2] + k1 * sv2; a1[3] = a1[3] + k1 * sv3;
                    a2[0] = a2[0] + k2 * sv0; a2[1] = a2[1] + k2 * sv1;
                    a2[2] = a2[2] + k2 * sv2; a2[3] = a2[3] + k2 * sv3;
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float v1 = rnd_bf16(a1[j]);
                    const float v2 = rnd_bf16(a2[j]);
                    rd1[it][h][j] = v1; ss1 = fmaf(v1, v1, ss1);
                    rd2[it][h][j] = v2; ss2 = fmaf(v2, v2, ss2);
                }
            }
        }

        ss1 = wave_sum_f(ss1);
        ss2 = wave_sum_f(ss2);
        if (lane == 0) { s_ss1[wave] = ss1; s_ss2[wave] = ss2; }
        lds_barrier();
        float t1 = 0.0f, t2 = 0.0f;
#pragma unroll
        for (int w = 0; w < kWaves; ++w) { t1 += s_ss1[w]; t2 += s_ss2[w]; }
        const float rs1 = rsqrtf(t1 * (1.0f / (float)kN) + eps);
        const float rs2 = rsqrtf(t2 * (1.0f / (float)kN) + eps);

        auto emit_port = [&](const float (&rd)[kIters][SUB][4], float rs,
                             const float* __restrict__ gain,
                             int8_t* __restrict__ q8, float* __restrict__ s8,
                             uint16_t* __restrict__ xo, int64_t q_ld, int64_t sc_ld, int64_t x_ld) {
#pragma unroll
            for (int it = 0; it < kIters; ++it) {
                const int g = wave + it * kWaves;
                float v[SUB][4];
                float mx = 0.0f;
#pragma unroll
                for (int h = 0; h < SUB; ++h) {
                    const int c0 = (g * SUB + h) * 128 + lane * 4;
                    const float4 gw4 = *(const float4*)(gain + c0);
                    const float gw[4] = { gw4.x, gw4.y, gw4.z, gw4.w };
                    uint16_t ob[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint16_t hb = rne_bf16((rd[it][h][j] * rs) * gw[j]);
                        ob[j]   = hb;
                        v[h][j] = bf_f32(hb);
                    }
                    if (xo) {
                        const uint2 ou = make_uint2(
                            (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
                            (uint32_t)ob[2] | ((uint32_t)ob[3] << 16));
                        *(uint2*)(xo + (int64_t)row * x_ld + c0) = ou;
                    }
                    fwht128_4(v[h], lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) mx = fmaxf(mx, fabsf(v[h][j]));
                }
                mx = wave_max_f(mx);
                const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
                const float inv = 1.0f / sc;
                if (lane == 0) s8[(int64_t)row * sc_ld + g] = sc;
#pragma unroll
                for (int h = 0; h < SUB; ++h) {
                    const int c0 = (g * SUB + h) * 128 + lane * 4;
                    *(uint32_t*)(q8 + (int64_t)row * q_ld + c0) =
                        q8_pack4<true>(v[h][0], v[h][1], v[h][2], v[h][3], inv);
                }
            }
        };

        emit_port(rd1, rs1, w1_gain, q8_1, s8_1, x_1, q1_ld, sc1_ld, x1_ld);
        emit_port(rd2, rs2, w2_gain, q8_2, s8_2, x_2, q2_ld, sc2_ld, x2_ld);
        if (gridDim.x < uM - row) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

int coef_ok(const RadTensor* t, int ns, int* is_bf16, int64_t* st) {
    if (!t || !t->data) return RAD_E_INVAL;
    if (t->dtype != RAD_F32 && t->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (r4d_numel(t) < ns) return RAD_E_SHAPE;
    *is_bf16 = (t->dtype == RAD_BF16);
    *st = (t->rank >= 1 && t->stride[t->rank - 1] > 0) ? (int64_t)t->stride[t->rank - 1] : 1L;
    return RAD_OK;
}

bool wres_chain_unbounded() {
    static const bool on = []() {
        const char* e = std::getenv("RADIANCE_CHAIN_UNBOUNDED");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

uint32_t wres_grid(uint32_t M, uint32_t W, bool ch) {
    if (ch && !wres_chain_unbounded()) return std::min<uint32_t>(M, 384u / W);
    return r4d_cliff_rows(M, 1u, W);
}

}  /* namespace */

extern "C" int r4d_rad_nemo_wres_read_norm_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* ts = r4d_opt(a, 0);
    const RadTensor* tr = r4d_opt(a, 1);
    const RadTensor* tw = r4d_opt(a, 2);
    const RadTensor* tq = r4d_opt(a, 3);
    const RadTensor* tc = r4d_opt(a, 4);
    const RadTensor* tx = r4d_opt(a, 5);
    if (!ts || !tr || !tw || !tq || !tc || !ts->data || !tr->data || !tw->data ||
        !tq->data || !tc->data)
        return R4D_NO(RAD_E_INVAL);
    if (ts->dtype != RAD_BF16 || tw->dtype != RAD_F32 || tq->dtype != RAD_I8 ||
        tc->dtype != RAD_F32 || (tx && tx->data && tx->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t M_t = (int64_t)ts->shape[0];
    const int64_t M   = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t n   = (int64_t)r4d_geti_or(a, "n", 0);
    const int  ns  = (int)r4d_geti_or(a, "streams", 3);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);

    if (M < 1 || M > 65535 || (n != 3072 && n != 5632) || ns < 1 || ns > kMaxStreams ||
        (grp != 128 && grp != 256))
        return R4D_NO(RAD_E_SHAPE);
    int r_bf16 = 0; int64_t r_st = 1;
    if (coef_ok(tr, ns, &r_bf16, &r_st) != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    if (ts->rank != 2 || tq->rank != 2 || tc->rank != 2 ||
        ts->stride[1] != 1 || tq->stride[1] != 1 || tc->stride[1] != 1 ||
        (int64_t)ts->shape[1] < (int64_t)ns * n || (int64_t)tq->shape[1] < n ||
        (int64_t)tc->shape[1] < n / grp || r4d_numel(tw) < n)
        return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)ts->data & 7u) || (ts->stride[0] & 3) || ((uintptr_t)tw->data & 15u) ||
        ((uintptr_t)tq->data & 3u) || (tq->stride[0] & 3))
        return R4D_NO(RAD_E_UNSUPPORTED);

    uint16_t* xptr = (tx && tx->data) ? (uint16_t*)tx->data : nullptr;
    int64_t x_ld = 0;
    if (xptr) {
        if (tx->rank != 2 || tx->stride[1] != 1 || (int64_t)tx->shape[1] < n ||
            ((uintptr_t)xptr & 7u) || (tx->stride[0] & 3))
            return R4D_NO(RAD_E_SHAPE);
        x_ld = (int64_t)tx->stride[0];
    }

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const int use_nt_s = ((size_t)M * (size_t)ns * (size_t)n * 2u >= (24u << 20)) ? 1 : 0;
    const hipStream_t st = (hipStream_t)s;

#define WRD_EMIT(N_, W_, SUB_, NT_, CH_) \
    R4D_EMIT(st, (wres_read_norm_hq_i8g_reg_kernel<N_, W_, SUB_, NT_, CH_>), \
             dim3(wres_grid((uint32_t)M, (uint32_t)(W_), ch)), \
             dim3((W_) * 32), 0, \
             (const uint16_t*)ts->data, tr->data, (const float*)tw->data, \
             (int8_t*)tq->data, (float*)tc->data, xptr, \
             (int)M, ns, (int64_t)ts->stride[0], (int64_t)tq->stride[0], \
             (int64_t)tc->stride[0], x_ld, r_bf16, r_st, eps)
    if (n == 5632) {
        if (use_nt_s) {
            if (grp == 256) return ch ? WRD_EMIT(5632, 11, 2, 1, r4dchain) : WRD_EMIT(5632, 11, 2, 1, R4dUnchained);
            return ch ? WRD_EMIT(5632, 11, 1, 1, r4dchain) : WRD_EMIT(5632, 11, 1, 1, R4dUnchained);
        }
        if (grp == 256) return ch ? WRD_EMIT(5632, 11, 2, 0, r4dchain) : WRD_EMIT(5632, 11, 2, 0, R4dUnchained);
        return ch ? WRD_EMIT(5632, 11, 1, 0, r4dchain) : WRD_EMIT(5632, 11, 1, 0, R4dUnchained);
    }
    if (use_nt_s) {
        if (grp == 256) return ch ? WRD_EMIT(3072, kWresWaves, 2, 1, r4dchain) : WRD_EMIT(3072, kWresWaves, 2, 1, R4dUnchained);
        return ch ? WRD_EMIT(3072, kWresWaves, 1, 1, r4dchain) : WRD_EMIT(3072, kWresWaves, 1, 1, R4dUnchained);
    }
    if (grp == 256) return ch ? WRD_EMIT(3072, kWresWaves, 2, 0, r4dchain) : WRD_EMIT(3072, kWresWaves, 2, 0, R4dUnchained);
    return ch ? WRD_EMIT(3072, kWresWaves, 1, 0, r4dchain) : WRD_EMIT(3072, kWresWaves, 1, 0, R4dUnchained);
#undef WRD_EMIT
}

extern "C" int r4d_rad_nemo_wres_read2_norm_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* ts  = r4d_opt(a, 0);
    const RadTensor* tr1 = r4d_opt(a, 1);
    const RadTensor* tw1 = r4d_opt(a, 2);
    const RadTensor* tr2 = r4d_opt(a, 3);
    const RadTensor* tw2 = r4d_opt(a, 4);
    const RadTensor* tq1 = r4d_opt(a, 5);
    const RadTensor* tc1 = r4d_opt(a, 6);
    const RadTensor* tx1 = r4d_opt(a, 7);
    const RadTensor* tq2 = r4d_opt(a, 8);
    const RadTensor* tc2 = r4d_opt(a, 9);
    const RadTensor* tx2 = r4d_opt(a, 10);
    if (!ts || !tr1 || !tw1 || !tr2 || !tw2 || !tq1 || !tc1 || !tq2 || !tc2 ||
        !ts->data || !tr1->data || !tw1->data || !tr2->data || !tw2->data ||
        !tq1->data || !tc1->data || !tq2->data || !tc2->data)
        return R4D_NO(RAD_E_INVAL);
    if (ts->dtype != RAD_BF16 || tw1->dtype != RAD_F32 || tw2->dtype != RAD_F32 ||
        tq1->dtype != RAD_I8 || tc1->dtype != RAD_F32 ||
        tq2->dtype != RAD_I8 || tc2->dtype != RAD_F32 ||
        (tx1 && tx1->data && tx1->dtype != RAD_BF16) ||
        (tx2 && tx2->data && tx2->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t M_t = (int64_t)ts->shape[0];
    const int64_t M   = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t n   = (int64_t)r4d_geti_or(a, "n", 0);
    const int  ns  = (int)r4d_geti_or(a, "streams", 3);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);

    if (M < 1 || M > 65535 || (n != 3072 && n != 5632) || ns < 1 || ns > kMaxStreams ||
        (grp != 128 && grp != 256))
        return R4D_NO(RAD_E_SHAPE);
    int r1_bf16 = 0, r2_bf16 = 0; int64_t r1_st = 1, r2_st = 1;
    if (coef_ok(tr1, ns, &r1_bf16, &r1_st) != RAD_OK ||
        coef_ok(tr2, ns, &r2_bf16, &r2_st) != RAD_OK)
        return R4D_NO(RAD_E_SHAPE);
    if (ts->rank != 2 || tq1->rank != 2 || tc1->rank != 2 || tq2->rank != 2 || tc2->rank != 2 ||
        ts->stride[1] != 1 || tq1->stride[1] != 1 || tc1->stride[1] != 1 ||
        tq2->stride[1] != 1 || tc2->stride[1] != 1 ||
        (int64_t)ts->shape[1] < (int64_t)ns * n || (int64_t)tq1->shape[1] < n || (int64_t)tq2->shape[1] < n ||
        (int64_t)tc1->shape[1] < n / grp || (int64_t)tc2->shape[1] < n / grp ||
        r4d_numel(tw1) < n || r4d_numel(tw2) < n)
        return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)ts->data & 7u) || (ts->stride[0] & 3) ||
        ((uintptr_t)tw1->data & 15u) || ((uintptr_t)tw2->data & 15u) ||
        ((uintptr_t)tq1->data & 3u) || (tq1->stride[0] & 3) ||
        ((uintptr_t)tq2->data & 3u) || (tq2->stride[0] & 3))
        return R4D_NO(RAD_E_UNSUPPORTED);

    uint16_t* x1ptr = (tx1 && tx1->data) ? (uint16_t*)tx1->data : nullptr;
    uint16_t* x2ptr = (tx2 && tx2->data) ? (uint16_t*)tx2->data : nullptr;
    int64_t x1_ld = 0, x2_ld = 0;
    if (x1ptr) {
        if (tx1->rank != 2 || tx1->stride[1] != 1 || (int64_t)tx1->shape[1] < n ||
            ((uintptr_t)x1ptr & 7u) || (tx1->stride[0] & 3))
            return R4D_NO(RAD_E_SHAPE);
        x1_ld = (int64_t)tx1->stride[0];
    }
    if (x2ptr) {
        if (tx2->rank != 2 || tx2->stride[1] != 1 || (int64_t)tx2->shape[1] < n ||
            ((uintptr_t)x2ptr & 7u) || (tx2->stride[0] & 3))
            return R4D_NO(RAD_E_SHAPE);
        x2_ld = (int64_t)tx2->stride[0];
    }

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const int use_nt_s = ((size_t)M * (size_t)ns * (size_t)n * 2u >= (24u << 20)) ? 1 : 0;
    const hipStream_t st = (hipStream_t)s;

#define WRD2_EMIT(N_, W_, SUB_, NT_, CH_) \
    R4D_EMIT(st, (wres_read2_norm_hq_i8g_reg_kernel<N_, W_, SUB_, NT_, CH_>), \
             dim3(wres_grid((uint32_t)M, (uint32_t)(W_), ch)), \
             dim3((W_) * 32), 0, \
             (const uint16_t*)ts->data, tr1->data, (const float*)tw1->data, \
             tr2->data, (const float*)tw2->data, \
             (int8_t*)tq1->data, (float*)tc1->data, x1ptr, \
             (int8_t*)tq2->data, (float*)tc2->data, x2ptr, \
             (int)M, ns, (int64_t)ts->stride[0], \
             (int64_t)tq1->stride[0], (int64_t)tc1->stride[0], x1_ld, \
             (int64_t)tq2->stride[0], (int64_t)tc2->stride[0], x2_ld, \
             r1_bf16, r1_st, r2_bf16, r2_st, eps)
    if (n == 5632) {
        if (use_nt_s) {
            if (grp == 256) return ch ? WRD2_EMIT(5632, 11, 2, 1, r4dchain) : WRD2_EMIT(5632, 11, 2, 1, R4dUnchained);
            return ch ? WRD2_EMIT(5632, 11, 1, 1, r4dchain) : WRD2_EMIT(5632, 11, 1, 1, R4dUnchained);
        }
        if (grp == 256) return ch ? WRD2_EMIT(5632, 11, 2, 0, r4dchain) : WRD2_EMIT(5632, 11, 2, 0, R4dUnchained);
        return ch ? WRD2_EMIT(5632, 11, 1, 0, r4dchain) : WRD2_EMIT(5632, 11, 1, 0, R4dUnchained);
    }
    if (use_nt_s) {
        if (grp == 256) return ch ? WRD2_EMIT(3072, kWresWaves, 2, 1, r4dchain) : WRD2_EMIT(3072, kWresWaves, 2, 1, R4dUnchained);
        return ch ? WRD2_EMIT(3072, kWresWaves, 1, 1, r4dchain) : WRD2_EMIT(3072, kWresWaves, 1, 1, R4dUnchained);
    }
    if (grp == 256) return ch ? WRD2_EMIT(3072, kWresWaves, 2, 0, r4dchain) : WRD2_EMIT(3072, kWresWaves, 2, 0, R4dUnchained);
    return ch ? WRD2_EMIT(3072, kWresWaves, 1, 0, r4dchain) : WRD2_EMIT(3072, kWresWaves, 1, 0, R4dUnchained);
#undef WRD2_EMIT
}

/* ================================================= 3. Local fused wres_write + wres_read(1|2|out)
 * Eliminates the 72 MiB S write->reload MALL thrash on prefill (T > 64 on wht6/TP1/TP4) and
 * streams S non-temporally when M * streams * n * 2 >= 24 MiB so u, q8, and GEMM weights stay L3-hot. */
namespace {

constexpr int      kWresWrWaves   = 12;

__device__ __forceinline__ r4d_u32x4 wres_load_u4(const void* p, int nt) {
    if (nt) return __builtin_nontemporal_load(reinterpret_cast<const r4d_u32x4*>(p));
    return *reinterpret_cast<const r4d_u32x4*>(p);
}

__device__ __forceinline__ void wres_store_u4(void* p, r4d_u32x4 v, int nt) {
    if (nt) __builtin_nontemporal_store(v, reinterpret_cast<r4d_u32x4*>(p));
    else    *reinterpret_cast<r4d_u32x4*>(p) = v;
}

__device__ __forceinline__ void wres_fwht128_8(float (&v)[8], int lane) {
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
__device__ __forceinline__ void wres_emit_port_g(
    const float (&rd)[8], float rs, const float* __restrict__ w_g,
    int8_t* __restrict__ q8, float* __restrict__ s8, uint16_t* __restrict__ xo,
    uint32_t row, uint32_t c0, int sub_wave, int lane,
    int64_t q_ld, int64_t sc_ld, int64_t x_ld)
{
    const float4 g0 = *(const float4*)(w_g + c0);
    const float4 g1 = *(const float4*)(w_g + c0 + 4u);
    const float gw[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };

    float v[8];
    uint16_t ob[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint16_t hb = rne_bf16((rd[j] * rs) * gw[j]);
        ob[j] = hb;
        v[j]  = bf_f32(hb);
    }
    if (xo) {
        const uint4 ou = make_uint4(
            (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
            (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
            (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
            (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
        *(uint4*)(xo + (int64_t)row * x_ld + c0) = ou;
    }

    wres_fwht128_8(v, lane);
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(v[j]));
    if constexpr (SUB == 2) mx = r4d_wave_max(mx);
    else                    mx = r4d_xor_max<16>(mx);
    const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
    const float inv = 1.0f / sc;
    if constexpr (SUB == 2) {
        if (lane == 0) s8[(int64_t)row * sc_ld + sub_wave] = sc;
    } else {
        if ((lane & 15) == 0) s8[(int64_t)row * sc_ld + sub_wave * 2 + (lane >> 4)] = sc;
    }
    const uint32_t pk0 = q8_pack4<true>(v[0], v[1], v[2], v[3], inv);
    const uint32_t pk1 = q8_pack4<true>(v[4], v[5], v[6], v[7], inv);
    *(uint2*)(q8 + (int64_t)row * q_ld + c0) = make_uint2(pk0, pk1);
}

template <uint32_t kN, int kWaves, int PORTS, int SUB, int FIXED_NS, class CH>
__global__ __launch_bounds__(kWaves * 32)
void wres_write_read_i8g_kernel(
    const uint16_t* __restrict__ u,
    const uint16_t* __restrict__ u2,
    const void*     __restrict__ wl,
    const void*     __restrict__ rl,
    uint16_t*       __restrict__ S,
    const void*     __restrict__ r1_l, const float* __restrict__ w1_g,
    const void*     __restrict__ r2_l, const float* __restrict__ w2_g,
    int8_t*         __restrict__ q8_1, float* __restrict__ s8_1, uint16_t* __restrict__ x_1,
    int8_t*         __restrict__ q8_2, float* __restrict__ s8_2, uint16_t* __restrict__ x_2,
    uint32_t M, int ns, int use_nt_s,
    int64_t u_ld, int64_t u2_ld, int64_t s_ld,
    int64_t q1_ld, int64_t sc1_ld, int64_t x1_ld,
    int64_t q2_ld, int64_t sc2_ld, int64_t x2_ld,
    int w_bf16, int64_t w_st, int r_bf16, int64_t r_st, float mf,
    int r1_bf16, int64_t r1_st, int r2_bf16, int64_t r2_st, float eps)
{
    constexpr int kSub = (int)(kN / ((uint32_t)kWaves * 256u));
    static_assert((uint32_t)(kWaves * kSub) * 256u == kN, "kWaves * kSub * 256 must equal kN");
    if constexpr (CH::on) r4d_chain_wait_vec();

    __shared__ float s_beta[kMaxStreams], s_gamma[kMaxStreams];
    __shared__ float s_f1[kMaxStreams], s_f2[kMaxStreams];
    __shared__ float s_ss1[kWaves], s_ss2[kWaves];

    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);

    if (tid < (uint32_t)ns) {
        s_beta[tid]  = rnd_bf16(2.0f * sigm_f32(coef_f32(wl, w_bf16, w_st, (int)tid)));
        const float fg = mf * sigm_f32(-coef_f32(rl, r_bf16, r_st, (int)tid));
        s_gamma[tid] = rnd_bf16(1.0f - fg);
        s_f1[tid]    = rnd_bf16(sigm_f32(coef_f32(r1_l, r1_bf16, r1_st, (int)tid)));
        if constexpr (PORTS == 2)
            s_f2[tid] = rnd_bf16(sigm_f32(coef_f32(r2_l, r2_bf16, r2_st, (int)tid)));
    }
    lds_barrier();

    for (uint32_t row = blockIdx.x; row < M; row += gridDim.x) {
        uint16_t* const srow = S + (int64_t)row * s_ld;
        float a1[kSub][8];
        float a2[PORTS == 2 ? kSub : 1][8];
        float ss1 = 0.0f, ss2 = 0.0f;

#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) {
            const uint32_t c0 = ((uint32_t)(wave * kSub + sub) * 32u + (uint32_t)lane) * 8u;
            const uint4 u_v  = *(const uint4*)(u + (int64_t)row * u_ld + c0);
            const uint4 u2_v = u2 ? *(const uint4*)(u2 + (int64_t)row * u2_ld + c0)
                                  : make_uint4(0u, 0u, 0u, 0u);

            const uint32_t ua[4] = { u_v.x, u_v.y, u_v.z, u_v.w };
            float uv[8];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uv[2 * q]     = bf_f32((uint16_t)ua[q]);
                uv[2 * q + 1] = bf_f32((uint16_t)(ua[q] >> 16));
            }
            if (u2) {
                const uint32_t ub[4] = { u2_v.x, u2_v.y, u2_v.z, u2_v.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uv[2 * q]     = rnd_bf16(uv[2 * q]     + bf_f32((uint16_t)ub[q]));
                    uv[2 * q + 1] = rnd_bf16(uv[2 * q + 1] + bf_f32((uint16_t)(ub[q] >> 16)));
                }
            }

            float acc1[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            float acc2[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

            auto step_stream = [&](int s) {
                uint16_t* const sp = srow + (int64_t)s * kN + c0;
                const r4d_u32x4 sw = wres_load_u4(sp, use_nt_s);
                const float gm = s_gamma[s], bt = s_beta[s];
                const float f1 = s_f1[s];
                const float f2 = (PORTS == 2) ? s_f2[s] : 0.0f;
                r4d_u32x4 out;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float k0 = rnd_bf16(bf_f32((uint16_t)sw[q]) * gm);
                    const float k1 = rnd_bf16(bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                    const uint16_t h0 = rne_bf16(k0 + uv[2 * q] * bt);
                    const uint16_t h1 = rne_bf16(k1 + uv[2 * q + 1] * bt);
                    out[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                    const float sv0 = bf_f32(h0);
                    const float sv1 = bf_f32(h1);
                    acc1[2 * q]     += f1 * sv0;
                    acc1[2 * q + 1] += f1 * sv1;
                    if constexpr (PORTS == 2) {
                        acc2[2 * q]     += f2 * sv0;
                        acc2[2 * q + 1] += f2 * sv1;
                    }
                }
                wres_store_u4(sp, out, use_nt_s);
            };

            if constexpr (FIXED_NS > 0) {
#pragma unroll
                for (int s = 0; s < FIXED_NS; ++s) step_stream(s);
            } else {
                for (int s = 0; s < ns; ++s) step_stream(s);
            }

#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v1 = rnd_bf16(acc1[j]);
                a1[sub][j] = v1;
                ss1 = fmaf(v1, v1, ss1);
                if constexpr (PORTS == 2) {
                    const float v2 = rnd_bf16(acc2[j]);
                    a2[sub][j] = v2;
                    ss2 = fmaf(v2, v2, ss2);
                }
            }
        }

        ss1 = wave_sum_f(ss1);
        if constexpr (PORTS == 2) ss2 = wave_sum_f(ss2);
        if (lane == 0) {
            s_ss1[wave] = ss1;
            if constexpr (PORTS == 2) s_ss2[wave] = ss2;
        }
        lds_barrier();

        float t1 = 0.0f, t2 = 0.0f;
#pragma unroll
        for (int w = 0; w < kWaves; ++w) {
            t1 += s_ss1[w];
            if constexpr (PORTS == 2) t2 += s_ss2[w];
        }
        const float rs1 = rsqrtf(t1 * (1.0f / (float)kN) + eps);
#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) {
            const int sub_wave = wave * kSub + sub;
            const uint32_t c0 = ((uint32_t)sub_wave * 32u + (uint32_t)lane) * 8u;
            wres_emit_port_g<SUB>(a1[sub], rs1, w1_g, q8_1, s8_1, x_1, row, c0, sub_wave, lane,
                                  q1_ld, sc1_ld, x1_ld);
        }
        if constexpr (PORTS == 2) {
            const float rs2 = rsqrtf(t2 * (1.0f / (float)kN) + eps);
#pragma unroll
            for (int sub = 0; sub < kSub; ++sub) {
                const int sub_wave = wave * kSub + sub;
                const uint32_t c0 = ((uint32_t)sub_wave * 32u + (uint32_t)lane) * 8u;
                wres_emit_port_g<SUB>(a2[sub], rs2, w2_g, q8_2, s8_2, x_2, row, c0, sub_wave, lane,
                                      q2_ld, sc2_ld, x2_ld);
            }
        }
        if (row + gridDim.x < M) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

template <uint32_t kN, int kWaves, int FIXED_NS, class CH>
__global__ __launch_bounds__(kWaves * 32)
void wres_write_readout_rmsnorm_kernel(
    const uint16_t* __restrict__ u,
    const uint16_t* __restrict__ u2,
    const void*     __restrict__ wl,
    const void*     __restrict__ rl,
    uint16_t*       __restrict__ S,
    const void*     __restrict__ ro_l,
    const float*    __restrict__ wo_g,
    uint16_t*       __restrict__ y,
    uint32_t M, int ns, int use_nt_s,
    int64_t u_ld, int64_t u2_ld, int64_t s_ld, int64_t y_ld,
    int w_bf16, int64_t w_st, int r_bf16, int64_t r_st, float mf,
    int ro_bf16, int64_t ro_st, float eps)
{
    constexpr int kSub = (int)(kN / ((uint32_t)kWaves * 256u));
    static_assert((uint32_t)(kWaves * kSub) * 256u == kN, "kWaves * kSub * 256 must equal kN");
    if constexpr (CH::on) r4d_chain_wait_vec();

    __shared__ float s_beta[kMaxStreams], s_gamma[kMaxStreams], s_fo[kMaxStreams];
    __shared__ float s_ss[kWaves];

    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);

    if (tid < (uint32_t)ns) {
        s_beta[tid]  = rnd_bf16(2.0f * sigm_f32(coef_f32(wl, w_bf16, w_st, (int)tid)));
        const float fg = mf * sigm_f32(-coef_f32(rl, r_bf16, r_st, (int)tid));
        s_gamma[tid] = rnd_bf16(1.0f - fg);
        s_fo[tid]    = rnd_bf16(sigm_f32(coef_f32(ro_l, ro_bf16, ro_st, (int)tid)));
    }
    lds_barrier();

    for (uint32_t row = blockIdx.x; row < M; row += gridDim.x) {
        uint16_t* const srow = S + (int64_t)row * s_ld;
        float rd[kSub][8];
        float ss = 0.0f;

#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) {
            const uint32_t c0 = ((uint32_t)(wave * kSub + sub) * 32u + (uint32_t)lane) * 8u;
            const uint4 u_v  = *(const uint4*)(u + (int64_t)row * u_ld + c0);
            const uint4 u2_v = u2 ? *(const uint4*)(u2 + (int64_t)row * u2_ld + c0)
                                  : make_uint4(0u, 0u, 0u, 0u);

            const uint32_t ua[4] = { u_v.x, u_v.y, u_v.z, u_v.w };
            float uv[8];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uv[2 * q]     = bf_f32((uint16_t)ua[q]);
                uv[2 * q + 1] = bf_f32((uint16_t)(ua[q] >> 16));
            }
            if (u2) {
                const uint32_t ub[4] = { u2_v.x, u2_v.y, u2_v.z, u2_v.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uv[2 * q]     = rnd_bf16(uv[2 * q]     + bf_f32((uint16_t)ub[q]));
                    uv[2 * q + 1] = rnd_bf16(uv[2 * q + 1] + bf_f32((uint16_t)(ub[q] >> 16)));
                }
            }

            float a1[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

            auto step_stream = [&](int s) {
                uint16_t* const sp = srow + (int64_t)s * kN + c0;
                const r4d_u32x4 sw = wres_load_u4(sp, use_nt_s);
                const float gm = s_gamma[s], bt = s_beta[s], fo = s_fo[s];
                r4d_u32x4 out;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float k0 = rnd_bf16(bf_f32((uint16_t)sw[q]) * gm);
                    const float k1 = rnd_bf16(bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                    const uint16_t h0 = rne_bf16(k0 + uv[2 * q] * bt);
                    const uint16_t h1 = rne_bf16(k1 + uv[2 * q + 1] * bt);
                    out[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                    a1[2 * q]     += fo * bf_f32(h0);
                    a1[2 * q + 1] += fo * bf_f32(h1);
                }
                wres_store_u4(sp, out, use_nt_s);
            };

            if constexpr (FIXED_NS > 0) {
#pragma unroll
                for (int s = 0; s < FIXED_NS; ++s) step_stream(s);
            } else {
                for (int s = 0; s < ns; ++s) step_stream(s);
            }

#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float rv = rnd_bf16(a1[j]);
                rd[sub][j] = rv;
                ss = fmaf(rv, rv, ss);
            }
        }
        ss = wave_sum_f(ss);
        if (lane == 0) s_ss[wave] = ss;
        lds_barrier();

        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < kWaves; ++w) tot += s_ss[w];
        const float rs = rsqrtf(tot * (1.0f / (float)kN) + eps);
#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) {
            const uint32_t c0 = ((uint32_t)(wave * kSub + sub) * 32u + (uint32_t)lane) * 8u;
            const float4 g0 = *(const float4*)(wo_g + c0);
            const float4 g1 = *(const float4*)(wo_g + c0 + 4u);
            const float gw[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
            uint16_t ob[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) ob[j] = rne_bf16((rd[sub][j] * rs) * gw[j]);
            *(uint4*)(y + (int64_t)row * y_ld + c0) = make_uint4(
                (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
                (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
                (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
                (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
        }
        if (row + gridDim.x < M) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

int launch_wres_write_read_common(const RadArgs* a, RadStream s, int ports) {
    if (!a || a->n_t < (ports == 2 ? 14 : 9)) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tu   = r4d_opt(a, 0);
    const RadTensor* tu2  = r4d_opt(a, 1);
    const RadTensor* twl  = r4d_opt(a, 2);
    const RadTensor* trl  = r4d_opt(a, 3);
    const RadTensor* ts   = r4d_opt(a, 4);
    const RadTensor* tr1  = r4d_opt(a, 5);
    const RadTensor* tw1  = r4d_opt(a, 6);
    const RadTensor* tr2  = (ports == 2) ? r4d_opt(a, 7)  : nullptr;
    const RadTensor* tw2  = (ports == 2) ? r4d_opt(a, 8)  : nullptr;
    const RadTensor* tq1  = r4d_opt(a, ports == 2 ? 9  : 7);
    const RadTensor* tsc1 = r4d_opt(a, ports == 2 ? 10 : 8);
    const RadTensor* tx1  = r4d_opt(a, ports == 2 ? 11 : 9);
    const RadTensor* tq2  = (ports == 2) ? r4d_opt(a, 12) : nullptr;
    const RadTensor* tsc2 = (ports == 2) ? r4d_opt(a, 13) : nullptr;
    const RadTensor* tx2  = (ports == 2) ? r4d_opt(a, 14) : nullptr;

    if (!tu || !twl || !trl || !ts || !tr1 || !tw1 || !tq1 || !tsc1 ||
        !tu->data || !twl->data || !trl->data || !ts->data || !tr1->data || !tw1->data ||
        !tq1->data || !tsc1->data)
        return R4D_NO(RAD_E_INVAL);
    if (ports == 2 && (!tr2 || !tw2 || !tq2 || !tsc2 ||
                       !tr2->data || !tw2->data || !tq2->data || !tsc2->data))
        return R4D_NO(RAD_E_INVAL);

    if (tu->dtype != RAD_BF16 || ts->dtype != RAD_BF16 || tw1->dtype != RAD_F32 ||
        tq1->dtype != RAD_I8 || tsc1->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if (tu2 && tu2->data && tu2->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (tx1 && tx1->data && tx1->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (ports == 2) {
        if (tw2->dtype != RAD_F32 || tq2->dtype != RAD_I8 || tsc2->dtype != RAD_F32)
            return R4D_NO(RAD_E_DTYPE);
        if (tx2 && tx2->data && tx2->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    }

    const int64_t M_t = (int64_t)tu->shape[0];
    const int64_t M   = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t n   = (int64_t)r4d_geti_or(a, "n", 3072);
    const int  ns  = (int)r4d_geti_or(a, "streams", 3);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    const float mf  = (float)r4d_getf(a, "max_forget", 0.2);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);

    if (M < 1 || M > 65535 || (n != 3072 && n != 5632) || ns < 1 || ns > kMaxStreams ||
        (grp != 128 && grp != 256) || !std::isfinite(mf) || mf < 0.0f || mf > 1.0f)
        return R4D_NO(RAD_E_SHAPE);

    int w_bf16 = 0, r_bf16 = 0, r1_bf16 = 0, r2_bf16 = 0;
    int64_t w_st = 1, r_st = 1, r1_st = 1, r2_st = 1;
    if (coef_ok(twl, ns, &w_bf16, &w_st) != RAD_OK ||
        coef_ok(trl, ns, &r_bf16, &r_st) != RAD_OK ||
        coef_ok(tr1, ns, &r1_bf16, &r1_st) != RAD_OK)
        return R4D_NO(RAD_E_SHAPE);
    if (ports == 2 && coef_ok(tr2, ns, &r2_bf16, &r2_st) != RAD_OK)
        return R4D_NO(RAD_E_SHAPE);

    if (tu->rank != 2 || ts->rank != 2 || tq1->rank != 2 || tsc1->rank != 2 ||
        tu->stride[1] != 1 || ts->stride[1] != 1 || tq1->stride[1] != 1 || tsc1->stride[1] != 1 ||
        (int64_t)tu->shape[1] < n || (int64_t)ts->shape[0] < M || (int64_t)ts->shape[1] < (int64_t)ns * n ||
        (int64_t)tq1->shape[0] < M || (int64_t)tq1->shape[1] < n ||
        (int64_t)tsc1->shape[0] < M || (int64_t)tsc1->shape[1] < n / grp || r4d_numel(tw1) < n)
        return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)tu->data & 15u) || (tu->stride[0] & 7) ||
        ((uintptr_t)ts->data & 15u) || (ts->stride[0] & 7) ||
        ((uintptr_t)tw1->data & 15u) || ((uintptr_t)tq1->data & 7u) || (tq1->stride[0] & 7))
        return R4D_NO(RAD_E_ALIGN);

    const uint16_t* u2p = (tu2 && tu2->data) ? (const uint16_t*)tu2->data : nullptr;
    int64_t u2_ld = 0;
    if (u2p) {
        if (tu2->rank != 2 || tu2->stride[1] != 1 || (int64_t)tu2->shape[0] < M ||
            (int64_t)tu2->shape[1] < n || ((uintptr_t)u2p & 15u) || (tu2->stride[0] & 7))
            return R4D_NO(RAD_E_ALIGN);
        u2_ld = (int64_t)tu2->stride[0];
    }
    uint16_t* x1p = (tx1 && tx1->data) ? (uint16_t*)tx1->data : nullptr;
    int64_t x1_ld = 0;
    if (x1p) {
        if (tx1->rank != 2 || tx1->stride[1] != 1 || (int64_t)tx1->shape[0] < M ||
            (int64_t)tx1->shape[1] < n || ((uintptr_t)x1p & 15u) || (tx1->stride[0] & 7))
            return R4D_NO(RAD_E_ALIGN);
        x1_ld = (int64_t)tx1->stride[0];
    }

    int8_t* q2p = nullptr; float* sc2p = nullptr; uint16_t* x2p = nullptr;
    int64_t q2_ld = 0, sc2_ld = 0, x2_ld = 0;
    if (ports == 2) {
        if (tq2->rank != 2 || tsc2->rank != 2 || tq2->stride[1] != 1 || tsc2->stride[1] != 1 ||
            (int64_t)tq2->shape[0] < M || (int64_t)tq2->shape[1] < n ||
            (int64_t)tsc2->shape[0] < M || (int64_t)tsc2->shape[1] < n / grp || r4d_numel(tw2) < n)
            return R4D_NO(RAD_E_SHAPE);
        if (((uintptr_t)tw2->data & 15u) || ((uintptr_t)tq2->data & 7u) || (tq2->stride[0] & 7))
            return R4D_NO(RAD_E_ALIGN);
        q2p = (int8_t*)tq2->data; sc2p = (float*)tsc2->data;
        q2_ld = (int64_t)tq2->stride[0]; sc2_ld = (int64_t)tsc2->stride[0];
        if (tx2 && tx2->data) {
            x2p = (uint16_t*)tx2->data;
            if (tx2->rank != 2 || tx2->stride[1] != 1 || (int64_t)tx2->shape[0] < M ||
                (int64_t)tx2->shape[1] < n || ((uintptr_t)x2p & 15u) || (tx2->stride[0] & 7))
                return R4D_NO(RAD_E_ALIGN);
            x2_ld = (int64_t)tx2->stride[0];
        }
    }

    const int use_nt_s = ((size_t)M * (size_t)ns * (size_t)n * 2u >= (24u << 20)) ? 1 : 0;
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;

#define WWR_EMIT(N_, W_, P_, SUB_, FNS_, CH_)                                                    \
    R4D_EMIT(st, (wres_write_read_i8g_kernel<N_, W_, P_, SUB_, FNS_, CH_>),                      \
             dim3(wres_grid((uint32_t)M, (uint32_t)(W_), ch)),                                   \
             dim3((W_) * 32), 0,                                                                 \
             (const uint16_t*)tu->data, u2p, twl->data, trl->data, (uint16_t*)ts->data,          \
             tr1->data, (const float*)tw1->data,                                                 \
             tr2 ? tr2->data : nullptr, tw2 ? (const float*)tw2->data : nullptr,                 \
             (int8_t*)tq1->data, (float*)tsc1->data, x1p, q2p, sc2p, x2p,                        \
             (uint32_t)M, ns, use_nt_s,                                                          \
             (int64_t)tu->stride[0], u2_ld, (int64_t)ts->stride[0],                                    \
             (int64_t)tq1->stride[0], (int64_t)tsc1->stride[0], x1_ld,                                 \
             q2_ld, sc2_ld, x2_ld,                                                               \
             w_bf16, w_st, r_bf16, r_st, mf, r1_bf16, r1_st, r2_bf16, r2_st, eps)
#define WWR_NS(N_, W_, P_, SUB_)                                                                 \
    do {                                                                                         \
        if (ns == 3) return ch ? WWR_EMIT(N_, W_, P_, SUB_, 3, r4dchain) : WWR_EMIT(N_, W_, P_, SUB_, 3, R4dUnchained); \
        return ch ? WWR_EMIT(N_, W_, P_, SUB_, 0, r4dchain) : WWR_EMIT(N_, W_, P_, SUB_, 0, R4dUnchained); \
    } while (0)
#define WWR_DISPATCH(N_, W_) do { \
    if (ports == 2) { \
        if (grp == 256) WWR_NS(N_, W_, 2, 2); \
        WWR_NS(N_, W_, 2, 1); \
    } \
    if (grp == 256) WWR_NS(N_, W_, 1, 2); \
    WWR_NS(N_, W_, 1, 1); \
} while (0)

    if (n == 5632) WWR_DISPATCH(5632u, 11);
    WWR_DISPATCH(3072u, kWresWrWaves);
#undef WWR_DISPATCH
#undef WWR_NS
#undef WWR_EMIT
}

}  /* namespace */

extern "C" int r4d_rad_nemo_wres_write_read_i8g(const RadArgs* a, RadStream s) {
    return launch_wres_write_read_common(a, s, 1);
}

extern "C" int r4d_rad_nemo_wres_write_read2_i8g(const RadArgs* a, RadStream s) {
    return launch_wres_write_read_common(a, s, 2);
}

extern "C" int r4d_rad_nemo_wres_write_readout_rmsnorm(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 8) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tu  = r4d_opt(a, 0);
    const RadTensor* tu2 = r4d_opt(a, 1);
    const RadTensor* twl = r4d_opt(a, 2);
    const RadTensor* trl = r4d_opt(a, 3);
    const RadTensor* ts  = r4d_opt(a, 4);
    const RadTensor* tro = r4d_opt(a, 5);
    const RadTensor* two = r4d_opt(a, 6);
    const RadTensor* ty  = r4d_opt(a, 7);
    if (!tu || !twl || !trl || !ts || !tro || !two || !ty ||
        !tu->data || !twl->data || !trl->data || !ts->data || !tro->data || !two->data || !ty->data)
        return R4D_NO(RAD_E_INVAL);
    if (tu->dtype != RAD_BF16 || ts->dtype != RAD_BF16 || two->dtype != RAD_F32 || ty->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (tu2 && tu2->data && tu2->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);

    const int64_t M_t = (int64_t)tu->shape[0];
    const int64_t M   = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t n   = (int64_t)r4d_geti_or(a, "n", 3072);
    const int  ns  = (int)r4d_geti_or(a, "streams", 3);
    const float mf  = (float)r4d_getf(a, "max_forget", 0.2);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    if (M < 1 || M > 65535 || (n != 3072 && n != 5632) || ns < 1 || ns > kMaxStreams ||
        !std::isfinite(mf) || mf < 0.0f || mf > 1.0f)
        return R4D_NO(RAD_E_SHAPE);

    int w_bf16 = 0, r_bf16 = 0, ro_bf16 = 0;
    int64_t w_st = 1, r_st = 1, ro_st = 1;
    if (coef_ok(twl, ns, &w_bf16, &w_st) != RAD_OK ||
        coef_ok(trl, ns, &r_bf16, &r_st) != RAD_OK ||
        coef_ok(tro, ns, &ro_bf16, &ro_st) != RAD_OK)
        return R4D_NO(RAD_E_SHAPE);

    if (tu->rank != 2 || ts->rank != 2 || ty->rank != 2 ||
        tu->stride[1] != 1 || ts->stride[1] != 1 || ty->stride[1] != 1 ||
        (int64_t)tu->shape[1] < n || (int64_t)ts->shape[0] < M || (int64_t)ts->shape[1] < (int64_t)ns * n ||
        (int64_t)ty->shape[0] < M || (int64_t)ty->shape[1] < n || r4d_numel(two) < n)
        return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)tu->data & 15u) || (tu->stride[0] & 7) ||
        ((uintptr_t)ts->data & 15u) || (ts->stride[0] & 7) ||
        ((uintptr_t)two->data & 15u) || ((uintptr_t)ty->data & 15u) || (ty->stride[0] & 7))
        return R4D_NO(RAD_E_ALIGN);

    const uint16_t* u2p = (tu2 && tu2->data) ? (const uint16_t*)tu2->data : nullptr;
    int64_t u2_ld = 0;
    if (u2p) {
        if (tu2->rank != 2 || tu2->stride[1] != 1 || (int64_t)tu2->shape[0] < M ||
            (int64_t)tu2->shape[1] < n || ((uintptr_t)u2p & 15u) || (tu2->stride[0] & 7))
            return R4D_NO(RAD_E_ALIGN);
        u2_ld = (int64_t)tu2->stride[0];
    }

    const int use_nt_s = ((size_t)M * (size_t)ns * (size_t)n * 2u >= (24u << 20)) ? 1 : 0;
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;

#define WWRO_EMIT(N_, W_, FNS_, CH_)                                                             \
    R4D_EMIT(st, (wres_write_readout_rmsnorm_kernel<N_, W_, FNS_, CH_>),                         \
             dim3(wres_grid((uint32_t)M, (uint32_t)(W_), ch)),                                   \
             dim3((W_) * 32), 0,                                                                 \
             (const uint16_t*)tu->data, u2p, twl->data, trl->data, (uint16_t*)ts->data,          \
             tro->data, (const float*)two->data, (uint16_t*)ty->data,                            \
             (uint32_t)M, ns, use_nt_s,                                                          \
             (int64_t)tu->stride[0], u2_ld, (int64_t)ts->stride[0], (int64_t)ty->stride[0],               \
             w_bf16, w_st, r_bf16, r_st, mf, ro_bf16, ro_st, eps)
    if (n == 5632) {
        if (ns == 3) return ch ? WWRO_EMIT(5632u, 11, 3, r4dchain) : WWRO_EMIT(5632u, 11, 3, R4dUnchained);
        return ch ? WWRO_EMIT(5632u, 11, 0, r4dchain) : WWRO_EMIT(5632u, 11, 0, R4dUnchained);
    }
    if (ns == 3) return ch ? WWRO_EMIT(3072u, kWresWrWaves, 3, r4dchain) : WWRO_EMIT(3072u, kWresWrWaves, 3, R4dUnchained);
    return ch ? WWRO_EMIT(3072u, kWresWrWaves, 0, r4dchain) : WWRO_EMIT(3072u, kWresWrWaves, 0, R4dUnchained);
#undef WWRO_EMIT
}
