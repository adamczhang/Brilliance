// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_ple_conv_w4_bf16.hip: Chained vectorized RDNA 4 depthwise causal conv1d and SiLU
 * (width=4, dilation=1, BF16) for NemoChonk GDP mixers (64-WG persistent at n = 8448 on 64 CUs).
 * Uses 1 wave32 x 4 contiguous channels/thread (128 channels/WG), uint2 coalesced loads and
 * stores, a 3-tap register shift window, fast exp2f+rcpf SiLU, and fused conv-state write-back.
 */

#include <hip/hip_runtime.h>

#include <cstdint>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

constexpr uint32_t kPcThr = 32;  /* 1 wave32 x 4 channels/thread = 128 ch/WG (66 WGs at n=8448) */
constexpr int32_t  kPcBT  = 32;  /* token tile height (matches hist = 3 < kPcBT write-back invariant) */

__device__ __forceinline__ uint16_t pc_rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}

__device__ __forceinline__ float pc_silu_fast(float z) {
#if __has_builtin(__builtin_amdgcn_exp2f) && __has_builtin(__builtin_amdgcn_rcpf)
    return z * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-z * 1.4426950408889634074f));
#else
    return z / (1.0f + expf(-z));
#endif
}

__device__ __forceinline__ uint2 pc_ld_u2(const uint16_t* p) {
    return *(const uint2*)p;
}

__device__ __forceinline__ void pc_st_u2(uint16_t* p, uint2 v) {
    *(uint2*)p = v;
}

__device__ __forceinline__ void pc_unpack4(uint2 u, float (&f)[4]) {
    f[0] = bf16_to_f32((uint16_t)(u.x & 0xffffu));
    f[1] = bf16_to_f32((uint16_t)(u.x >> 16));
    f[2] = bf16_to_f32((uint16_t)(u.y & 0xffffu));
    f[3] = bf16_to_f32((uint16_t)(u.y >> 16));
}

__device__ __forceinline__ uint2 pc_pack4(const uint16_t (&h)[4]) {
    return make_uint2((uint32_t)h[0] | ((uint32_t)h[1] << 16),
                      (uint32_t)h[2] | ((uint32_t)h[3] << 16));
}

template <bool HAS_RESID, class CH>
__global__ __launch_bounds__(kPcThr, 4)
void nemo_ple_conv_w4_bf16_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t*       __restrict__ cs,
    const int32_t*  __restrict__ cu,
    const uint16_t* __restrict__ resid,
    const int32_t*  __restrict__ sidx,
    const int32_t*  __restrict__ hini,
    const int32_t*  __restrict__ nacc,
    uint16_t*       __restrict__ y,
    uint32_t n, uint32_t xld, uint32_t rld, uint32_t yld, uint32_t wld,
    long long cs_slot, long long cs_ch, long long cs_tok, long long state_len)
{
    if constexpr (CH::on) r4d_chain_wait();

    const uint32_t s = blockIdx.z;
    const uint32_t cb = (n / 4u + kPcThr - 1u) / kPcThr;
    const int32_t bos  = cu[s];
    const int32_t slen = cu[s + 1] - bos;
    const int32_t t0   = (int32_t)(blockIdx.y * (uint32_t)kPcBT);
    const int32_t t1   = (t0 + kPcBT < slen) ? (t0 + kPcBT) : slen;
    const int32_t slot = sidx ? sidx[s] : (int32_t)s;
    const long long off = nacc ? ((long long)nacc[s] - 1LL) : 0LL;
    const bool seq_ok = !(slen <= 0 || t0 >= slen || slot < 0 ||
                          (cs && (off < 0 || off + 3LL > state_len)));

    if (seq_ok) {
        const bool warm = cs && (!hini || hini[s] != 0);
        for (uint32_t cblk = blockIdx.x; cblk < cb; cblk += gridDim.x) {
            const uint32_t c4 = (cblk * kPcThr + threadIdx.x) * 4u;
            if (c4 >= n) continue;

            /* Load 4 channels x 4 taps into registers once. */
            float wt[4][4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint16_t* const wk = w + (size_t)(c4 + (uint32_t)k) * wld;
                if (wld == 4u) {
                    pc_unpack4(pc_ld_u2(wk), wt[k]);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) wt[k][j] = bf16_to_f32(wk[j]);
                }
            }

            const uint16_t* const xc  = x + (size_t)bos * xld + c4;
            const uint16_t* const rc  = HAS_RESID ? (resid + (size_t)bos * rld + c4) : nullptr;
            uint16_t*       const yc  = y + (size_t)bos * yld + c4;
            uint16_t*       const dst = cs ? (cs + (size_t)slot * (size_t)cs_slot + (size_t)c4 * (size_t)cs_ch) : nullptr;
            const uint16_t* const hc  = warm ? (dst + (size_t)off * (size_t)cs_tok) : nullptr;

            auto ld_src = [&](int32_t idx, float (&out)[4]) {
                if (idx >= 0) {
                    pc_unpack4(pc_ld_u2(xc + (size_t)idx * xld), out);
                } else if (hc) {
                    const size_t hpos = (size_t)(idx + 3) * (size_t)cs_tok;
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        out[k] = bf16_to_f32(hc[(size_t)k * (size_t)cs_ch + hpos]);
                } else {
#pragma unroll
                    for (int k = 0; k < 4; ++k) out[k] = 0.0f;
                }
            };

            auto ld_src_bits = [&](int32_t idx, uint16_t (&out)[4]) {
                if (idx >= 0) {
                    const uint2 u = pc_ld_u2(xc + (size_t)idx * xld);
                    out[0] = (uint16_t)(u.x & 0xffffu);
                    out[1] = (uint16_t)(u.x >> 16);
                    out[2] = (uint16_t)(u.y & 0xffffu);
                    out[3] = (uint16_t)(u.y >> 16);
                } else if (hc) {
                    const size_t hpos = (size_t)(idx + 3) * (size_t)cs_tok;
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        out[k] = hc[(size_t)k * (size_t)cs_ch + hpos];
                } else {
#pragma unroll
                    for (int k = 0; k < 4; ++k) out[k] = 0u;
                }
            };

            /* 3-tap register shift window: s0 = x[t-3], s1 = x[t-2], s2 = x[t-1]. */
            float s0[4], s1[4], s2[4];
            ld_src(t0 - 3, s0);
            ld_src(t0 - 2, s1);
            ld_src(t0 - 1, s2);

            for (int32_t t = t0; t < t1; ++t) {
                float s3[4];
                pc_unpack4(pc_ld_u2(xc + (size_t)t * xld), s3);
                float rv[4];
                if constexpr (HAS_RESID) pc_unpack4(pc_ld_u2(rc + (size_t)t * rld), rv);
                uint16_t ob[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float acc = s0[k] * wt[k][0];
                    acc = fmaf(s1[k], wt[k][1], acc);
                    acc = fmaf(s2[k], wt[k][2], acc);
                    acc = fmaf(s3[k], wt[k][3], acc);
                    const float sv = pc_silu_fast(acc);
                    ob[k] = pc_rne_bf16(HAS_RESID ? (rv[k] + sv) : sv);
                    s0[k] = s1[k];
                    s1[k] = s2[k];
                    s2[k] = s3[k];
                }
                pc_st_u2(yc + (size_t)t * yld, pc_pack4(ob));
            }

            if (dst && blockIdx.y == 0u) {
                if (nacc) {
                    uint16_t keep0[4], keep1[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        keep0[k] = hc ? hc[(size_t)k * (size_t)cs_ch + 1u * (size_t)cs_tok] : (uint16_t)0;
                        keep1[k] = hc ? hc[(size_t)k * (size_t)cs_ch + 2u * (size_t)cs_tok] : (uint16_t)0;
                    }
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        dst[(size_t)k * (size_t)cs_ch + 0u]             = keep0[k];
                        dst[(size_t)k * (size_t)cs_ch + (size_t)cs_tok] = keep1[k];
                    }
                    for (int32_t t = 0; t < slen && 2LL + (long long)t < state_len; ++t) {
                        const uint2 u = pc_ld_u2(xc + (size_t)t * xld);
                        const size_t pos = (size_t)(2 + t) * (size_t)cs_tok;
                        dst[0u * (size_t)cs_ch + pos] = (uint16_t)(u.x & 0xffffu);
                        dst[1u * (size_t)cs_ch + pos] = (uint16_t)(u.x >> 16);
                        dst[2u * (size_t)cs_ch + pos] = (uint16_t)(u.y & 0xffffu);
                        dst[3u * (size_t)cs_ch + pos] = (uint16_t)(u.y >> 16);
                    }
                } else {
                    uint16_t k0[4], k1[4], k2[4];
                    ld_src_bits(slen - 3, k0);
                    ld_src_bits(slen - 2, k1);
                    ld_src_bits(slen - 1, k2);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        dst[(size_t)k * (size_t)cs_ch + 0u * (size_t)cs_tok] = k0[k];
                        dst[(size_t)k * (size_t)cs_ch + 1u * (size_t)cs_tok] = k1[k];
                        dst[(size_t)k * (size_t)cs_ch + 2u * (size_t)cs_tok] = k2[k];
                    }
                }
            }
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

long long pc_rows_pitch(const RadTensor* t, long long width, long long* out_rows) {
    if (!t || !t->data || t->rank < 1) return -1;
    if (t->rank == 1) {
        if (t->shape[0] != width || t->stride[0] != 1) return -1;
        *out_rows = 1;
        return width;
    }
    if (t->shape[t->rank - 1] != width || t->stride[t->rank - 1] != 1) return -1;
    long long rows = 1;
    for (uint32_t i = 0; i + 1 < t->rank; ++i) rows *= t->shape[i];
    if (t->rank > 2) {
        long long expect = t->stride[t->rank - 2];
        for (int i = (int)t->rank - 3; i >= 0; --i) {
            expect *= t->shape[i + 1];
            if (t->shape[i] != 1 && t->stride[i] != expect) return -1;
        }
    }
    *out_rows = rows;
    return t->stride[t->rank - 2];
}

enum { PC_X = 0, PC_W, PC_CS, PC_CU, PC_RESID, PC_CIDX, PC_HINIT, PC_NACC, PC_Y };

}  /* namespace */

extern "C" int r4d_rad_nemo_ple_conv_w4_bf16(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 9) return R4D_NO(RAD_E_INVAL);
    const RadTensor* x     = r4d_opt(a, PC_X);
    const RadTensor* w     = r4d_opt(a, PC_W);
    const RadTensor* cs    = r4d_opt(a, PC_CS);
    const RadTensor* cu    = r4d_opt(a, PC_CU);
    const RadTensor* resid = r4d_opt(a, PC_RESID);
    const RadTensor* cidx  = r4d_opt(a, PC_CIDX);
    const RadTensor* hini  = r4d_opt(a, PC_HINIT);
    const RadTensor* nacc  = r4d_opt(a, PC_NACC);
    const RadTensor* y     = r4d_opt(a, PC_Y);
    if (!x || !w || !cu || !y || !x->data || !w->data || !cu->data || !y->data)
        return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || w->dtype != RAD_BF16 || y->dtype != RAD_BF16 ||
        cu->dtype != RAD_I32 ||
        (resid && resid->data && resid->dtype != RAD_BF16) ||
        (cs && cs->data && cs->dtype != RAD_BF16) ||
        (cidx && cidx->data && cidx->dtype != RAD_I32) ||
        (hini && hini->data && hini->dtype != RAD_I32) ||
        (nacc && nacc->data && nacc->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);

    const long long n   = r4d_geti_or(a, "n", 0);
    const long long wid = r4d_geti_or(a, "width", 0);
    const long long dil = r4d_geti_or(a, "dilation", 1);
    if (n <= 0 || (n % 4) != 0 || wid != 4 || dil != 1) return R4D_NO(RAD_E_SHAPE);

    long long T = 0, ty = 0, tr = 0, wrows = 0;
    const long long xld = pc_rows_pitch(x, n, &T);
    const long long yld = pc_rows_pitch(y, n, &ty);
    const long long rld = (resid && resid->data) ? pc_rows_pitch(resid, n, &tr) : 0;
    const long long wld = pc_rows_pitch(w, wid, &wrows);
    if (xld < 0 || yld < 0 || wld < 0 || (resid && resid->data && rld < 0))
        return R4D_NO(RAD_E_STRIDE);
    if (T <= 0 || ty != T || (resid && resid->data && tr != T) || wrows < n)
        return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)x->data & 7u) || (xld & 3) || ((uintptr_t)y->data & 7u) || (yld & 3) ||
        (resid && resid->data && (((uintptr_t)resid->data & 7u) || (rld & 3))) ||
        (wld == 4 && ((uintptr_t)w->data & 7u)))
        return R4D_NO(RAD_E_ALIGN);

    const long long N = r4d_numel(cu) - 1;
    if (N <= 0 || !r4d_contig(cu)) return R4D_NO(RAD_E_SHAPE);

    long long cs_slot = 0, cs_ch = 0, cs_tok = 0, state_len = 0;
    const bool have_cs = cs && cs->data;
    if (have_cs) {
        if (cs->rank != 3 || cs->shape[1] < n || cs->shape[2] < 3) return R4D_NO(RAD_E_SHAPE);
        cs_slot   = cs->stride[0];
        cs_ch     = cs->stride[1];
        cs_tok    = cs->stride[2];
        state_len = cs->shape[2];
    }

    const uint32_t cb = (uint32_t)((n / 4 + kPcThr - 1) / kPcThr);
    const uint32_t tb = (uint32_t)((T + kPcBT - 1) / kPcBT);
    const bool has_res = resid && resid->data;
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;

#define NEMO_PC_EMIT(R_, CH_)                                                                      \
    R4D_EMIT(st, (nemo_ple_conv_w4_bf16_kernel<R_, CH_>),                                          \
             dim3(cb, tb, (uint32_t)N), dim3(kPcThr), 0,                                           \
             (const uint16_t*)x->data, (const uint16_t*)w->data,                                   \
             have_cs ? (uint16_t*)cs->data : nullptr,                                              \
             (const int32_t*)cu->data,                                                             \
             has_res ? (const uint16_t*)resid->data : nullptr,                                     \
             (cidx && cidx->data) ? (const int32_t*)cidx->data : nullptr,                          \
             (hini && hini->data) ? (const int32_t*)hini->data : nullptr,                          \
             (nacc && nacc->data) ? (const int32_t*)nacc->data : nullptr,                          \
             (uint16_t*)y->data,                                                                   \
             (uint32_t)n, (uint32_t)xld, (uint32_t)rld, (uint32_t)yld, (uint32_t)wld,              \
             cs_slot, cs_ch, cs_tok, state_len)

    if (has_res) return ch ? NEMO_PC_EMIT(true, r4dchain)  : NEMO_PC_EMIT(true, R4dUnchained);
    return ch ? NEMO_PC_EMIT(false, r4dchain) : NEMO_PC_EMIT(false, R4dUnchained);
#undef NEMO_PC_EMIT
}
