// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_gdp_post_i8g.hip: Fused 4-in-1 GDP post-update kernel for NemoChonk (gfx1201).
 *   1. act_mul: silu(z) * core
 *   2. Per-head RMSNorm (head_v = 64, unit weight, eps)
 *   3. mul_weight: per-channel f32 gain
 *   4. 128-wide FWHT and symmetric int8 quantization (group = 128 or 256)
 *
 * Replaces four separate launches with one chained wave32 kernel (8 B LDS for group=256).
 */

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_q8.h"
#include "r4d_plugin.h"

namespace {

__device__ __forceinline__ uint16_t rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}
__device__ __forceinline__ float bf_f32(uint16_t h) {
    return bf16_to_f32(h);
}
__device__ __forceinline__ float silu_f32(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f) && __has_builtin(__builtin_amdgcn_rcpf)
    return x * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-x * 1.4426950408889634074f));
#else
    return x / (1.0f + expf(-x));
#endif
}

template <int GROUP, class CH>
__global__ __launch_bounds__(GROUP == 256 ? 64 : 32)
void gdp_post_had_quant_i8g_kernel(
    const uint16_t* __restrict__ z,
    const uint16_t* __restrict__ core,
    const float*    __restrict__ gain,
    int8_t*         __restrict__ q8,
    float*          __restrict__ s8,
    uint16_t*       __restrict__ x_out,
    int M, int n_groups,
    int64_t z_ld, int64_t c_ld, int64_t q_ld, int64_t s_ld, int64_t x_ld,
    float eps)
{
    if constexpr (CH::on) r4d_chain_wait_vec();

    constexpr int kWaves = (GROUP == 256) ? 2 : 1;
    __shared__ float s_wmax[kWaves];

    const uint32_t lin = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const int row  = (int)(lin / (uint32_t)n_groups);
    const int gidx = (int)(lin - (uint32_t)row * (uint32_t)n_groups);
    if (row < M && gidx < n_groups) {
        const int tid  = (int)threadIdx.x;
        const int wave = tid >> 5;
        const int lane = tid & 31;
        const int col0 = gidx * GROUP + wave * 128 + lane * 4;

        /* 1. act_mul: silu(z) * core, rounded to bf16 as standalone act_mul stores it. */
        const uint2 zu = *(const uint2*)(z    + (int64_t)row * z_ld + col0);
        const uint2 cu = *(const uint2*)(core + (int64_t)row * c_ld + col0);
        const uint16_t zb[4] = { (uint16_t)zu.x, (uint16_t)(zu.x >> 16),
                                 (uint16_t)zu.y, (uint16_t)(zu.y >> 16) };
        const uint16_t cb[4] = { (uint16_t)cu.x, (uint16_t)(cu.x >> 16),
                                 (uint16_t)cu.y, (uint16_t)(cu.y >> 16) };
        float af[4];
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float prod = bf_f32(rne_bf16(silu_f32(bf_f32(zb[k])) * bf_f32(cb[k])));
            af[k] = prod;
            ss = fmaf(prod, prod, ss);
        }

        /* 2. Per-head RMSNorm over head_v = 64 (16 lanes x 4 elems/lane = 1 head). */
        ss = r4d_dpp_xor_add<0x161>(ss);
        ss = r4d_dpp_xor_add<0x162>(ss);
        ss = r4d_dpp_xor_add<0x164>(ss);
        ss = r4d_dpp_xor_add<0x168>(ss);
        const float rs = rsqrtf(ss * (1.0f / 64.0f) + eps);

        /* 3. Per-channel f32 gain, rounded to bf16 as rmsnorm + mul_weight store it. */
        const float4 gw4 = *(const float4*)(gain + col0);
        const float gw[4] = { gw4.x, gw4.y, gw4.z, gw4.w };
        float v[4];
        uint16_t ob[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float normed = bf_f32(rne_bf16(af[k] * rs));
            const uint16_t gb  = rne_bf16(normed * gw[k]);
            ob[k] = gb;
            v[k]  = bf_f32(gb);
        }
        if (x_out) {
            const uint2 ou = make_uint2(
                (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
                (uint32_t)ob[2] | ((uint32_t)ob[3] << 16));
            *(uint2*)(x_out + (int64_t)row * x_ld + col0) = ou;
        }

        /* 4. Unnormalized 128-wide FWHT in registers + symmetric int8 quantization. */
        r4d_fwht_wave<128>(v, lane);

        float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        mx = r4d_wave_max(mx);

        if constexpr (GROUP == 256) {
            if (lane == 0) s_wmax[wave] = mx;
            lds_barrier();
            mx = fmaxf(s_wmax[0], s_wmax[1]);
        }

        const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
        const float inv = 1.0f / sc;
        const uint32_t pk = q8_pack4<true>(v[0], v[1], v[2], v[3], inv);
        *(uint32_t*)(q8 + (int64_t)row * q_ld + col0) = pk;
        if (tid == 0) s8[(int64_t)row * s_ld + gidx] = sc;
    }

    if constexpr (CH::on) r4d_chain_done();
}

}  /* namespace */

extern "C" int r4d_rad_nemo_gdp_post_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* tz = r4d_opt(a, 0);
    const RadTensor* tc = r4d_opt(a, 1);
    const RadTensor* tg = r4d_opt(a, 2);
    const RadTensor* tq = r4d_opt(a, 3);
    const RadTensor* ts = r4d_opt(a, 4);
    const RadTensor* tx = r4d_opt(a, 5);
    if (!tz || !tc || !tg || !tq || !ts || !tz->data || !tc->data || !tg->data ||
        !tq->data || !ts->data)
        return R4D_NO(RAD_E_INVAL);
    if (tz->dtype != RAD_BF16 || tc->dtype != RAD_BF16 || tg->dtype != RAD_F32 ||
        tq->dtype != RAD_I8 || ts->dtype != RAD_F32 || (tx && tx->data && tx->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t M_t = (int64_t)tz->shape[0];
    const int64_t M   = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t n   = (int64_t)r4d_geti_or(a, "n", (int64_t)tz->shape[1]);
    const int64_t hv  = (int64_t)r4d_geti_or(a, "head_v", 64);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    const float eps = (float)r4d_getf(a, "eps", 1e-6);

    if (M < 1 || M > 65535 || hv != 64 || (grp != 128 && grp != 256) || n < grp || (n % grp) != 0)
        return R4D_NO(RAD_E_SHAPE);
    if (tz->rank != 2 || tc->rank != 2 || tq->rank != 2 || ts->rank != 2 ||
        tz->stride[1] != 1 || tc->stride[1] != 1 || tq->stride[1] != 1 || ts->stride[1] != 1)
        return R4D_NO(RAD_E_SHAPE);
    if ((int64_t)tz->shape[1] < n || (int64_t)tc->shape[1] < n || (int64_t)tq->shape[1] < n ||
        (int64_t)ts->shape[1] < n / grp || r4d_numel(tg) < n)
        return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)tz->data & 7u) || (tz->stride[0] & 3) ||
        ((uintptr_t)tc->data & 7u) || (tc->stride[0] & 3) ||
        ((uintptr_t)tg->data & 15u) ||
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

    const int n_groups = (int)(n / grp);
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t w_per_wg = (grp == 256) ? 2u : 1u;
    const uint32_t gx = ch ? (uint32_t)M : r4d_cliff_rows((uint32_t)M, (uint32_t)n_groups, w_per_wg);
    const long long gtot = (long long)gx * (long long)n_groups;
    if (gtot < 1 || gtot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
    const dim3 grid((uint32_t)gtot, 1u, 1u);
    const hipStream_t st = (hipStream_t)s;

    if (grp == 256) {
        if (ch)
            return R4D_EMIT(st, (gdp_post_had_quant_i8g_kernel<256, r4dchain>),
                            grid, dim3(64), 0,
                            (const uint16_t*)tz->data, (const uint16_t*)tc->data,
                            (const float*)tg->data, (int8_t*)tq->data, (float*)ts->data, xptr,
                            (int)M, n_groups, (int64_t)tz->stride[0], (int64_t)tc->stride[0],
                            (int64_t)tq->stride[0], (int64_t)ts->stride[0], x_ld, eps);
        return R4D_EMIT(st, (gdp_post_had_quant_i8g_kernel<256, R4dUnchained>),
                        grid, dim3(64), 0,
                        (const uint16_t*)tz->data, (const uint16_t*)tc->data,
                        (const float*)tg->data, (int8_t*)tq->data, (float*)ts->data, xptr,
                        (int)M, n_groups, (int64_t)tz->stride[0], (int64_t)tc->stride[0],
                        (int64_t)tq->stride[0], (int64_t)ts->stride[0], x_ld, eps);
    }
    if (ch)
        return R4D_EMIT(st, (gdp_post_had_quant_i8g_kernel<128, r4dchain>),
                        grid, dim3(32), 0,
                        (const uint16_t*)tz->data, (const uint16_t*)tc->data,
                        (const float*)tg->data, (int8_t*)tq->data, (float*)ts->data, xptr,
                        (int)M, n_groups, (int64_t)tz->stride[0], (int64_t)tc->stride[0],
                        (int64_t)tq->stride[0], (int64_t)ts->stride[0], x_ld, eps);
    return R4D_EMIT(st, (gdp_post_had_quant_i8g_kernel<128, R4dUnchained>),
                    grid, dim3(32), 0,
                    (const uint16_t*)tz->data, (const uint16_t*)tc->data,
                    (const float*)tg->data, (int8_t*)tq->data, (float*)ts->data, xptr,
                    (int)M, n_groups, (int64_t)tz->stride[0], (int64_t)tc->stride[0],
                    (int64_t)tq->stride[0], (int64_t)ts->stride[0], x_ld, eps);
}
