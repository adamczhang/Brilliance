// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 C_Tamas
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_upstream_tamas.hip: Upstream decode/verify kernel port from StillDeadcode/radiance.
 *   - PR #1455 (C_Tamas): verify_had_rows (wave-local Hadamard-128 INT8 quant, extended to g=256).
 */

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"
#include "r4d_plugin.h"

namespace {

/* Hadamard-128 INT8: one 32-lane wave per independent 128-wide block. Whole groups only.
 * No cross-wave reduction and no changed normalization or integer rounding. */
template <class Chain, int Waves>
__global__ __launch_bounds__(32 * Waves)
void verify_had_rows(const uint16_t* __restrict__ x, uint8_t* __restrict__ q,
                     float* __restrict__ s, uint32_t M, uint32_t nkb, uint32_t x_ld,
                     uint32_t q_ld, uint32_t s_ld) {
    if constexpr (Chain::on) r4d_chain_wait_vec();
    const uint32_t lin = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t by  = lin / M;
    const uint32_t row = lin - by * M;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kb  = by * (uint32_t)Waves + (threadIdx.x >> 5u);
    if (kb < nkb) {
        const uint32_t c0 = kb * 128u + lane * 4u;
        const uint2 p = *(const uint2*)(x + (size_t)row * x_ld + c0);
        float v[4] = { __uint_as_float(p.x << 16), __uint_as_float(p.x & 0xffff0000u),
                       __uint_as_float(p.y << 16), __uint_as_float(p.y & 0xffff0000u) };
        r4d_fwht_wave<128>(v, (int)lane);
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
        m = r4d_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
        if (lane == 0u) s[(size_t)row * s_ld + kb] = sc;
        const float inv = 1.0f / sc;
        uint32_t out = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int code = (int)rintf(fminf(fmaxf(v[j] * inv, -127.0f), 127.0f));
            out |= ((uint32_t)code & 0xffu) << (8 * j);
        }
        *(uint32_t*)(q + (size_t)row * q_ld + c0) = out;
    }
    if constexpr (Chain::on) r4d_chain_done();
}

/* Zero-LDS wave-local Hadamard-128 x2 INT8 for group=256 (two 16-lane sub-waves x 8 elems/lane). */
__device__ __forceinline__ void verify_fwht128_8(float (&v)[8], int lane) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 2] = a0 - b0;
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

template <class Chain, int Waves>
__global__ __launch_bounds__(32 * Waves)
void verify_had_rows_g256(const uint16_t* __restrict__ x, uint8_t* __restrict__ q,
                          float* __restrict__ s, uint32_t M, uint32_t nkb, uint32_t x_ld,
                          uint32_t q_ld, uint32_t s_ld) {
    if constexpr (Chain::on) r4d_chain_wait_vec();
    const uint32_t lin = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t by  = lin / M;
    const uint32_t row = lin - by * M;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kb  = by * (uint32_t)Waves + (threadIdx.x >> 5u);
    if (kb < nkb) {
        const uint32_t c0 = kb * 256u + lane * 8u;
        const uint16_t* const xp = x + (size_t)row * x_ld + c0;
        const uint2 p0 = *(const uint2*)(xp);
        const uint2 p1 = *(const uint2*)(xp + 4u);
        float v[8] = {
            __uint_as_float(p0.x << 16), __uint_as_float(p0.x & 0xffff0000u),
            __uint_as_float(p0.y << 16), __uint_as_float(p0.y & 0xffff0000u),
            __uint_as_float(p1.x << 16), __uint_as_float(p1.x & 0xffff0000u),
            __uint_as_float(p1.y << 16), __uint_as_float(p1.y & 0xffff0000u),
        };
        verify_fwht128_8(v, (int)lane);
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) m = fmaxf(m, fabsf(v[j]));
        m = r4d_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
        if (lane == 0u) s[(size_t)row * s_ld + kb] = sc;
        const float inv = 1.0f / sc;
        uint32_t out0 = 0u, out1 = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c_lo = (int)rintf(fminf(fmaxf(v[j]     * inv, -127.0f), 127.0f));
            const int c_hi = (int)rintf(fminf(fmaxf(v[j + 4] * inv, -127.0f), 127.0f));
            out0 |= ((uint32_t)c_lo & 0xffu) << (8 * j);
            out1 |= ((uint32_t)c_hi & 0xffu) << (8 * j);
        }
        uint8_t* const qp = q + (size_t)row * q_ld + c0;
        *(uint32_t*)(qp)      = out0;
        *(uint32_t*)(qp + 4u) = out1;
    }
    if constexpr (Chain::on) r4d_chain_done();
}

template <int Waves, bool G256>
int verify_had_send(bool ch, const RadTensor* x, const RadTensor* q, const RadTensor* sc,
                    uint32_t M, uint32_t nkb, uint32_t xp, uint32_t qp, uint32_t sp,
                    RadStream stream) {
    const uint32_t gy = (nkb + (uint32_t)Waves - 1u) / (uint32_t)Waves;
    const long long gtot = (long long)M * (long long)gy;
    if (gtot < 1 || gtot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
    const dim3 grid((uint32_t)gtot);
    const dim3 block(32u * (uint32_t)Waves);
    if constexpr (G256) {
        if (ch)
            return R4D_EMIT(stream, (verify_had_rows_g256<r4dchain, Waves>), grid, block, 0,
                            (const uint16_t*)x->data, (uint8_t*)q->data, (float*)sc->data,
                            M, nkb, xp, qp, sp);
        return R4D_EMIT(stream, (verify_had_rows_g256<R4dUnchained, Waves>), grid, block, 0,
                        (const uint16_t*)x->data, (uint8_t*)q->data, (float*)sc->data,
                        M, nkb, xp, qp, sp);
    } else {
        if (ch)
            return R4D_EMIT(stream, (verify_had_rows<r4dchain, Waves>), grid, block, 0,
                            (const uint16_t*)x->data, (uint8_t*)q->data, (float*)sc->data,
                            M, nkb, xp, qp, sp);
        return R4D_EMIT(stream, (verify_had_rows<R4dUnchained, Waves>), grid, block, 0,
                        (const uint16_t*)x->data, (uint8_t*)q->data, (float*)sc->data,
                        M, nkb, xp, qp, sp);
    }
}

}  /* namespace */

extern "C" int r4d_rad_nemo_verify_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return R4D_NO(RAD_E_INVAL);
    const RadTensor* x  = r4d_opt(a, 0);
    const RadTensor* q  = r4d_opt(a, 1);
    const RadTensor* sc = r4d_opt(a, 2);
    if (!x || !q || !sc || !x->data || !q->data || !sc->data) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);

    const long long grp = r4d_geti_or(a, "group", 128);
    if (grp != 128 && grp != 256) return R4D_NO(RAD_E_SHAPE);
    const long long K = r4d_geti_or(a, "n", x->rank >= 1 ? (long long)x->shape[x->rank - 1] : 0);
    if (K < grp || (K % grp) != 0) return R4D_NO(RAD_E_SHAPE);
    const long long nkb = K / grp;

    long long xr = 0, qr = 0, sr = 0;
    const long long xp = r4d_rows_pitch_ge(x, K, &xr);
    const long long qp = r4d_rows_pitch_ge(q, K, &qr);
    const long long sp = r4d_rows_pitch_ge(sc, nkb, &sr);
    if (xp < K || qp < K || sp < nkb || xp > 0xffffffffLL || qp > 0xffffffffLL ||
        sp > 0xffffffffLL || xr < 1 || qr < 1 || sr < 1)
        return R4D_NO(RAD_E_STRIDE);

    const long long M = std::min<long long>(xr, r4d_geti_or(a, "M", xr));
    const long long waves = (M <= 8) ? 1 : 2;
    if (M < 1 || M > 64 || qr < M || sr < M || ((nkb + waves - 1) / waves) > 65535)
        return R4D_NO(RAD_E_SHAPE);
    if ((xp & 3) || (qp & 3) || !r4d_aligned(x->data, 8) || !r4d_aligned(q->data, 4) ||
        !r4d_aligned(sc->data, 4))
        return R4D_NO(RAD_E_ALIGN);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    if (grp == 256) {
        if (M <= 8) return verify_had_send<1, true>(ch, x, q, sc, (uint32_t)M, (uint32_t)nkb,
                                                    (uint32_t)xp, (uint32_t)qp, (uint32_t)sp, stream);
        return verify_had_send<2, true>(ch, x, q, sc, (uint32_t)M, (uint32_t)nkb,
                                        (uint32_t)xp, (uint32_t)qp, (uint32_t)sp, stream);
    }
    if (M <= 8) return verify_had_send<1, false>(ch, x, q, sc, (uint32_t)M, (uint32_t)nkb,
                                                 (uint32_t)xp, (uint32_t)qp, (uint32_t)sp, stream);
    return verify_had_send<2, false>(ch, x, q, sc, (uint32_t)M, (uint32_t)nkb,
                                     (uint32_t)xp, (uint32_t)qp, (uint32_t)sp, stream);
}
