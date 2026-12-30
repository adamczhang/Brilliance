// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* r4d_ple_conv_w4_bf16.hip: Chained vectorized RDNA 4 depthwise causal conv1d and SiLU
 * (width=4, dilation=1, BF16) for NemoChonk GDP mixers (e.g., 64-WG persistent at n = 8448 on 64 CUs).
 * Uses 1 wave32 x 4 contiguous channels/thread (128 channels/WG), uint2 coalesced loads and
 * stores, a 3-tap register shift window, fast exp2f+rcpf SiLU, and fused conv-state write-back.
 */

#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

constexpr uint32_t kPcThr = 32;  /* 1 wave32 x 4 channels/thread = 128 ch/WG (66 WGs at n=8448) */
constexpr int32_t  kPcBT  = 32;  /* token tile height (matches hist = 3 < kPcBT write-back invariant) */
/* Long prompts are bound by memory. A tile reads the 3 rows in front of it again (its neighbour is far off in time, they have left L2), so tiles are taller there; and a wave asks for
 * kPcAhead rows at once, so a tall tile takes no more trips to memory than a short one that goes row by row. */
constexpr int32_t  kPcBTLong = 128, kPcLongT = 1024, kPcAhead = 4;
typedef unsigned int pc_u32x2 __attribute__((ext_vector_type(2)));      /* uint2 is a class: the host's pass cannot copy one through an address space */
typedef __attribute__((address_space(1))) pc_u32x2* pc_gu2;
/* A row of x is read by its tile alone (its last three also by the next) and is dead behind this launch: the hint "non-temporal" lets its lines leave the caches before those of y, which are half written or read next.
 * Only where x is larger than the last cache holds: a smaller one has just been written by the projections and still lies there, and then the hint costs 3 to 14 % (to 2,048 tokens = 35 MB; from 2,560 = 43 MB on it gains 9 to 21 %). */
constexpr long long kPcOnceBytes = 38ll << 20;
#if defined(__HIP_DEVICE_COMPILE__)
#define PC_LOAD_ONCE(p) __builtin_nontemporal_load(p)
#else
#define PC_LOAD_ONCE(p) (*(p))
#endif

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

template <bool HAS_RESID, class CH, int32_t BT, int32_t AHEAD, bool ONCE>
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
    long long cs_slot, long long cs_ch, long long cs_tok, long long state_len,
    uint32_t tb)
{
    if constexpr (CH::on) r4d_chain_wait();

    const uint32_t cb   = (n / 4u + kPcThr - 1u) / kPcThr;
    const uint32_t lin  = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t cbtb = cb * tb;
    const uint32_t s    = lin / cbtb;
    const uint32_t rem  = lin - s * cbtb;
    const uint32_t by   = rem / cb;
    const uint32_t cblk = rem - by * cb;
    const int32_t bos  = cu[s];
    const int32_t slen = cu[s + 1] - bos;
    const int32_t t0   = (int32_t)(by * (uint32_t)BT);
    const int32_t t1   = (t0 + BT < slen) ? (t0 + BT) : slen;
    const int32_t slot = sidx ? sidx[s] : (int32_t)s;
    const long long off = nacc ? ((long long)nacc[s] - 1LL) : 0LL;
    const bool seq_ok = !(slen <= 0 || t0 >= slen || slot < 0 ||
                          (cs && (off < 0 || off + 3LL > state_len)));

    if (seq_ok && cblk < cb) {
        const bool warm = cs && (!hini || hini[s] != 0);
        {
            const uint32_t c4 = (cblk * kPcThr + threadIdx.x) * 4u;
            if (c4 < n) {

            /* 4 channels x 4 taps into registers once; unpacked below, behind the loads of the rows in front of the tile, so that all leave in one trip to memory. */
            uint2 wq[4];
            if (wld == 4u) {
#pragma unroll
                for (int k = 0; k < 4; ++k) wq[k] = pc_ld_u2(w + (size_t)(c4 + (uint32_t)k) * 4u);
            } else {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint16_t* const wk = w + (size_t)(c4 + (uint32_t)k) * wld;
                    const uint16_t h[4] = { wk[0], wk[1], wk[2], wk[3] };
                    wq[k] = pc_pack4(h);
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
            if (t0 > 0) {
                const uint2 h0 = pc_ld_u2(xc + (size_t)(t0 - 3) * xld), h1 = pc_ld_u2(xc + (size_t)(t0 - 2) * xld), h2 = pc_ld_u2(xc + (size_t)(t0 - 1) * xld);
                pc_unpack4(h0, s0);
                pc_unpack4(h1, s1);
                pc_unpack4(h2, s2);
            } else {
                ld_src(-3, s0);
                ld_src(-2, s1);
                ld_src(-1, s2);
            }
            float wt[4][4];
#pragma unroll
            for (int k = 0; k < 4; ++k) pc_unpack4(wq[k], wt[k]);

            /* one token: its row of x (and of the residual) is in registers already */
            auto row = [&](__attribute__((address_space(1))) uint16_t* yt, uint2 xv, uint2 rb) {
                float s3[4];
                pc_unpack4(xv, s3);
                float rv[4];
                if constexpr (HAS_RESID) pc_unpack4(rb, rv);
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
                const uint2 v = pc_pack4(ob);
                *(pc_gu2)yt = pc_u32x2{ v.x, v.y };
            };
            /* pointers that walk from row to row: offsets by t would take more scalar registers than there are */
            r4d_gu16 xp = (r4d_gu16)(xc + (size_t)t0 * xld), rp = (r4d_gu16)(HAS_RESID ? rc + (size_t)t0 * rld : nullptr);
            __attribute__((address_space(1))) uint16_t* yp = (__attribute__((address_space(1))) uint16_t*)(yc + (size_t)t0 * yld);
            auto rows = [&](auto CNT) {
                constexpr int cnt = decltype(CNT)::value;
                asm("" : "+v"(xp), "+v"(yp));      /* else the compiler goes back to one scalar base a row, and spills them */
                if constexpr (HAS_RESID) asm("" : "+v"(rp));
                uint2 xv[cnt], rb[cnt];
#pragma unroll
                for (int i = 0; i < cnt; ++i) {
                    pc_u32x2 u; if constexpr (ONCE) u = PC_LOAD_ONCE((const __attribute__((address_space(1))) pc_u32x2*)xp); else u = *(const __attribute__((address_space(1))) pc_u32x2*)xp; xv[i] = make_uint2(u[0], u[1]); xp += xld;
                    rb[i] = make_uint2(0u, 0u);
                    if constexpr (HAS_RESID) { const pc_u32x2 r = *(const __attribute__((address_space(1))) pc_u32x2*)rp; rb[i] = make_uint2(r[0], r[1]); rp += rld; }
                }
#pragma unroll
                for (int i = 0; i < cnt; ++i) { row(yp, xv[i], rb[i]); yp += yld; }
            };
            int32_t t = t0;
            if constexpr (AHEAD > 1)
                for (; t + AHEAD <= t1; t += AHEAD) rows(std::integral_constant<int, AHEAD>{});
            for (; t < t1; ++t) rows(std::integral_constant<int, 1>{});

            if (dst && by == 0u) {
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

    const bool tall = T >= kPcLongT, once = tall && T * n * 2 > kPcOnceBytes;
    const long long bt = tall ? kPcBTLong : kPcBT;
    const uint32_t cb = (uint32_t)((n / 4 + kPcThr - 1) / kPcThr);
    const uint32_t tb = (uint32_t)((T + bt - 1) / bt);
    const long long gtot = (long long)cb * (long long)tb * N;
    if (gtot < 1 || gtot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
    const bool has_res = resid && resid->data;
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;

#define NEMO_PC_EMIT_T(R_, CH_, BT_, AH_, ON_)                                                                      \
    R4D_EMIT(st, (nemo_ple_conv_w4_bf16_kernel<R_, CH_, BT_, AH_, ON_>),                                          \
             dim3((uint32_t)gtot), dim3(kPcThr), 0,                                                \
             (const uint16_t*)x->data, (const uint16_t*)w->data,                                   \
             have_cs ? (uint16_t*)cs->data : nullptr,                                              \
             (const int32_t*)cu->data,                                                             \
             has_res ? (const uint16_t*)resid->data : nullptr,                                     \
             (cidx && cidx->data) ? (const int32_t*)cidx->data : nullptr,                          \
             (hini && hini->data) ? (const int32_t*)hini->data : nullptr,                          \
             (nacc && nacc->data) ? (const int32_t*)nacc->data : nullptr,                          \
             (uint16_t*)y->data,                                                                   \
             (uint32_t)n, (uint32_t)xld, (uint32_t)rld, (uint32_t)yld, (uint32_t)wld,              \
             cs_slot, cs_ch, cs_tok, state_len, tb)
#define NEMO_PC_EMIT(R_, CH_) (once ? NEMO_PC_EMIT_T(R_, CH_, kPcBTLong, kPcAhead, true) : tall ? NEMO_PC_EMIT_T(R_, CH_, kPcBTLong, kPcAhead, false) : NEMO_PC_EMIT_T(R_, CH_, kPcBT, 1, false))

    if (has_res) return ch ? NEMO_PC_EMIT(true, r4dchain)  : NEMO_PC_EMIT(true, R4dUnchained);
    return ch ? NEMO_PC_EMIT(false, r4dchain) : NEMO_PC_EMIT(false, R4dUnchained);
#undef NEMO_PC_EMIT
#undef NEMO_PC_EMIT_T
}
