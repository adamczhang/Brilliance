// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_gemm_f32_wmma.hip: RDNA 4 (gfx1201) WMMA BF16/F32 -> F32 gemm_nt_f32 kernel for prefill.
 *
 * Computes Y[M, N] (f32) = A[M, K] (bf16) @ B[N, K]^T (bf16 or f32) for M >= 65 using 64x64
 * double-buffered LDS tiles and 4 waves of v_wmma_f32_16x16x16_bf16_w32_gfx12.
 * For RAD_BF16 weights, accumulates exact BF16 products in IEEE-754 F32 (20 KiB LDS/WG).
 * For RAD_F32 weights, splits each weight into two BF16 terms (w = w_hi + w_lo, 30 KiB LDS/WG).
 */

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>

#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_dt16.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

constexpr int kBM      = 64;
constexpr int kBN      = 64;
constexpr int kBK      = 32;
constexpr int kLdsStr  = 40;     /* 40 bf16 = 80 B: bank-conflict-free for 16B LDS reads/writes */
constexpr int kThreads = 128;    /* 4 waves (2x2 wave grid, each wave computes 32x32 output) */

__device__ __forceinline__ uint4 load_bf16_8(const uint16_t* p, bool aligned8) {
    if (aligned8) return *(const uint4*)p;
    uint16_t tmp[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) tmp[i] = p[i];
    return *(const uint4*)tmp;
}

__device__ __forceinline__ uint16_t f32_rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}

/* Split 8 F32 values (2x float4) into packed high and residual low BF16x8 (uint4 each). */
__device__ __forceinline__ void split_f32x8_to_bf16x2(
    const float* p, bool aligned4, uint4* hi_out, uint4* lo_out)
{
    float v[8];
    if (aligned4) {
        const float4 a = *(const float4*)(p + 0);
        const float4 b = *(const float4*)(p + 4);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = p[i];
    }
    uint32_t hw[4], lw[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float f0 = v[2 * q + 0], f1 = v[2 * q + 1];
        const uint16_t h0 = f32_rne_bf16(f0), h1 = f32_rne_bf16(f1);
        const uint16_t l0 = f32_rne_bf16(f0 - bf16_to_f32(h0));
        const uint16_t l1 = f32_rne_bf16(f1 - bf16_to_f32(h1));
        hw[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
        lw[q] = (uint32_t)l0 | ((uint32_t)l1 << 16);
    }
    *hi_out = make_uint4(hw[0], hw[1], hw[2], hw[3]);
    *lo_out = make_uint4(lw[0], lw[1], lw[2], lw[3]);
}

__global__ __launch_bounds__(kThreads)
void nemo_gemm_nt_f32_wmma_kernel(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    float* __restrict__ Y,
    int M, int N, int K,
    int64_t a_ld, int64_t b_ld, int64_t y_ld,
    bool a_al8, bool b_al8, uint32_t gx)
{
    extern __shared__ __align__(16) uint16_t smem[];
    uint16_t (*const sA)[kBM * kLdsStr] = reinterpret_cast<uint16_t (*)[kBM * kLdsStr]>(smem);
    uint16_t (*const sB)[kBN * kLdsStr] = reinterpret_cast<uint16_t (*)[kBN * kLdsStr]>(
        smem + 2 * kBM * kLdsStr);

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm   = wave >> 1;
    const int wn   = wave & 1;
    const int n_ln = lane & 15;
    const int hh   = lane >> 4;

    const uint32_t lin = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t by  = lin / gx;
    const uint32_t bx  = lin - by * gx;
    const int m0 = (int)by * kBM;
    const int n0 = (int)bx * kBN;
    if (m0 >= M) return;

    v8f acc[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = (v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

    const int r0 = tid >> 2;
    const int r1 = (tid + 128) >> 2;
    const int c8 = (tid & 3) * 8;

    const bool am0 = (m0 + r0) < M;
    const bool am1 = (m0 + r1) < M;
    const bool bn0 = (n0 + r0) < N;
    const bool bn1 = (n0 + r1) < N;

    const uint16_t* aptr0 = A + (int64_t)(am0 ? (m0 + r0) : 0) * a_ld + c8;
    const uint16_t* aptr1 = A + (int64_t)(am1 ? (m0 + r1) : 0) * a_ld + c8;
    const uint16_t* bptr0 = B + (int64_t)(bn0 ? (n0 + r0) : 0) * b_ld + c8;
    const uint16_t* bptr1 = B + (int64_t)(bn1 ? (n0 + r1) : 0) * b_ld + c8;

    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    auto fetch_tile = [&](int k_off, uint4& a0, uint4& a1, uint4& b0, uint4& b1) {
        const bool k_ok = (k_off + c8) < K;
        a0 = (am0 && k_ok) ? load_bf16_8(aptr0 + k_off, a_al8) : z4;
        a1 = (am1 && k_ok) ? load_bf16_8(aptr1 + k_off, a_al8) : z4;
        b0 = (bn0 && k_ok) ? load_bf16_8(bptr0 + k_off, b_al8) : z4;
        b1 = (bn1 && k_ok) ? load_bf16_8(bptr1 + k_off, b_al8) : z4;
    };
    auto store_tile = [&](int buf, const uint4& a0, const uint4& a1,
                          const uint4& b0, const uint4& b1) {
        *(uint4*)(&sA[buf][r0 * kLdsStr + c8]) = a0;
        *(uint4*)(&sA[buf][r1 * kLdsStr + c8]) = a1;
        *(uint4*)(&sB[buf][r0 * kLdsStr + c8]) = b0;
        *(uint4*)(&sB[buf][r1 * kLdsStr + c8]) = b1;
    };

    const int nkt = (K + kBK - 1) / kBK;
    uint4 a0, a1, b0, b1;
    if (nkt > 0) {
        fetch_tile(0, a0, a1, b0, b1);
        store_tile(0, a0, a1, b0, b1);
        lds_barrier();
    }

    for (int kt = 0; kt < nkt; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        uint4 na0, na1, nb0, nb1;
        if (kt + 1 < nkt) fetch_tile((kt + 1) * kBK, na0, na1, nb0, nb1);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = ks * 16 + hh * 8;
            v8bf af[2], bf[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint4 u = *(const uint4*)(&sA[cur][(wm * 32 + mi * 16 + n_ln) * kLdsStr + ko]);
                af[mi] = DT16<0>::mk(make_uint2(u.x, u.y), make_uint2(u.z, u.w));
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const uint4 u = *(const uint4*)(&sB[cur][(wn * 32 + ni * 16 + n_ln) * kLdsStr + ko]);
                bf[ni] = DT16<0>::mk(make_uint2(u.x, u.y), make_uint2(u.z, u.w));
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    acc[mi][ni] = DT16<0>::wmma(af[mi], bf[ni], acc[mi][ni]);
        }

        if (kt + 1 < nkt) {
            store_tile(nxt, na0, na1, nb0, nb1);
            lds_barrier();
        }
    }

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int col = n0 + wn * 32 + ni * 16 + n_ln;
        if (col < N) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int row_base = m0 + wm * 32 + mi * 16 + 8 * hh;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = row_base + e;
                    if (row < M) Y[(int64_t)row * y_ld + col] = acc[mi][ni][e];
                }
            }
        }
    }
}

/* 64x64 double-buffered 2-term Ozaki BF16 WMMA kernel for RAD_F32 weights (30 KiB LDS/WG). */
__global__ __launch_bounds__(kThreads)
void nemo_gemm_nt_f32_w32_wmma_kernel(
    const uint16_t* __restrict__ A,
    const float*    __restrict__ B,
    float*          __restrict__ Y,
    int M, int N, int K,
    int64_t a_ld, int64_t b_ld, int64_t y_ld,
    bool a_al8, bool b_al4, uint32_t gx)
{
    extern __shared__ __align__(16) uint16_t smem[];
    uint16_t (*const sA)[kBM * kLdsStr]  = reinterpret_cast<uint16_t (*)[kBM * kLdsStr]>(smem);
    uint16_t (*const sBh)[kBN * kLdsStr] = reinterpret_cast<uint16_t (*)[kBN * kLdsStr]>(
        smem + 2 * kBM * kLdsStr);
    uint16_t (*const sBl)[kBN * kLdsStr] = reinterpret_cast<uint16_t (*)[kBN * kLdsStr]>(
        smem + 2 * kBM * kLdsStr + 2 * kBN * kLdsStr);

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm   = wave >> 1;
    const int wn   = wave & 1;
    const int n_ln = lane & 15;
    const int hh   = lane >> 4;

    const uint32_t lin = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t by  = lin / gx;
    const uint32_t bx  = lin - by * gx;
    const int m0 = (int)by * kBM;
    const int n0 = (int)bx * kBN;
    if (m0 >= M) return;

    v8f acc[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = (v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

    const int r0 = tid >> 2;
    const int r1 = (tid + 128) >> 2;
    const int c8 = (tid & 3) * 8;

    const bool am0 = (m0 + r0) < M;
    const bool am1 = (m0 + r1) < M;
    const bool bn0 = (n0 + r0) < N;
    const bool bn1 = (n0 + r1) < N;

    const uint16_t* aptr0 = A + (int64_t)(am0 ? (m0 + r0) : 0) * a_ld + c8;
    const uint16_t* aptr1 = A + (int64_t)(am1 ? (m0 + r1) : 0) * a_ld + c8;
    const float*    bptr0 = B + (int64_t)(bn0 ? (n0 + r0) : 0) * b_ld + c8;
    const float*    bptr1 = B + (int64_t)(bn1 ? (n0 + r1) : 0) * b_ld + c8;

    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    auto fetch_tile = [&](int k_off, uint4& a0, uint4& a1,
                          uint4& bh0, uint4& bl0, uint4& bh1, uint4& bl1) {
        const bool k_ok = (k_off + c8) < K;
        a0 = (am0 && k_ok) ? load_bf16_8(aptr0 + k_off, a_al8) : z4;
        a1 = (am1 && k_ok) ? load_bf16_8(aptr1 + k_off, a_al8) : z4;
        if (bn0 && k_ok) split_f32x8_to_bf16x2(bptr0 + k_off, b_al4, &bh0, &bl0);
        else { bh0 = z4; bl0 = z4; }
        if (bn1 && k_ok) split_f32x8_to_bf16x2(bptr1 + k_off, b_al4, &bh1, &bl1);
        else { bh1 = z4; bl1 = z4; }
    };
    auto store_tile = [&](int buf, const uint4& a0, const uint4& a1,
                          const uint4& bh0, const uint4& bl0,
                          const uint4& bh1, const uint4& bl1) {
        *(uint4*)(&sA[buf][r0 * kLdsStr + c8])  = a0;
        *(uint4*)(&sA[buf][r1 * kLdsStr + c8])  = a1;
        *(uint4*)(&sBh[buf][r0 * kLdsStr + c8]) = bh0;
        *(uint4*)(&sBl[buf][r0 * kLdsStr + c8]) = bl0;
        *(uint4*)(&sBh[buf][r1 * kLdsStr + c8]) = bh1;
        *(uint4*)(&sBl[buf][r1 * kLdsStr + c8]) = bl1;
    };

    const int nkt = (K + kBK - 1) / kBK;
    uint4 a0, a1, bh0, bl0, bh1, bl1;
    if (nkt > 0) {
        fetch_tile(0, a0, a1, bh0, bl0, bh1, bl1);
        store_tile(0, a0, a1, bh0, bl0, bh1, bl1);
        lds_barrier();
    }

    for (int kt = 0; kt < nkt; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        uint4 na0, na1, nbh0, nbl0, nbh1, nbl1;
        if (kt + 1 < nkt) fetch_tile((kt + 1) * kBK, na0, na1, nbh0, nbl0, nbh1, nbl1);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = ks * 16 + hh * 8;
            v8bf af[2], bfh[2], bfl[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint4 u = *(const uint4*)(&sA[cur][(wm * 32 + mi * 16 + n_ln) * kLdsStr + ko]);
                af[mi] = DT16<0>::mk(make_uint2(u.x, u.y), make_uint2(u.z, u.w));
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const uint4 uh = *(const uint4*)(&sBh[cur][(wn * 32 + ni * 16 + n_ln) * kLdsStr + ko]);
                const uint4 ul = *(const uint4*)(&sBl[cur][(wn * 32 + ni * 16 + n_ln) * kLdsStr + ko]);
                bfh[ni] = DT16<0>::mk(make_uint2(uh.x, uh.y), make_uint2(uh.z, uh.w));
                bfl[ni] = DT16<0>::mk(make_uint2(ul.x, ul.y), make_uint2(ul.z, ul.w));
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    acc[mi][ni] = DT16<0>::wmma(af[mi], bfh[ni], acc[mi][ni]);
                    acc[mi][ni] = DT16<0>::wmma(af[mi], bfl[ni], acc[mi][ni]);
                }
        }

        if (kt + 1 < nkt) {
            store_tile(nxt, na0, na1, nbh0, nbl0, nbh1, nbl1);
            lds_barrier();
        }
    }

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int col = n0 + wn * 32 + ni * 16 + n_ln;
        if (col < N) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int row_base = m0 + wm * 32 + mi * 16 + 8 * hh;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = row_base + e;
                    if (row < M) Y[(int64_t)row * y_ld + col] = acc[mi][ni][e];
                }
            }
        }
    }
}

}  /* namespace */

extern "C" int r4d_rad_nemo_gemm_nt_f32_wmma(const RadArgs* a, RadStream s) {
    const RadTensor* ta = r4d_opt(a, 0);
    const RadTensor* tb = r4d_opt(a, 1);
    const RadTensor* ty = r4d_opt(a, 2);
    if (!ta || !tb || !ty || !ta->data || !tb->data || !ty->data) return R4D_NO(RAD_E_INVAL);
    if (ta->dtype != RAD_BF16 || ty->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);

    const int64_t N = (int64_t)r4d_geti_or(a, "N", tb->rank >= 1 ? (int64_t)tb->shape[0] : 0);
    const int64_t K = (int64_t)r4d_geti_or(a, "K", tb->rank >= 1 ? (int64_t)tb->shape[tb->rank - 1] : 0);
    if (N < 1 || K < 1 || (N & 15) != 0 || (K & 15) != 0) return R4D_NO(RAD_E_SHAPE);

    long long ar = 0, br = 0, yr = 0;
    const long long a_ld = r4d_rows_pitch_ge(ta, K, &ar);
    const long long b_ld = r4d_rows_pitch_ge(tb, K, &br);
    const long long y_ld = r4d_rows_pitch_ge(ty, N, &yr);
    if (a_ld < K || b_ld < K || y_ld < N || ar < 1 || br < N || yr < 1)
        return R4D_NO(RAD_E_SHAPE);
    const int64_t M = std::min<int64_t>((int64_t)ar, (int64_t)r4d_geti_or(a, "M", ar));
    if (M < 1 || yr < M) return R4D_NO(RAD_E_SHAPE);

    const bool a_al8 = (((uintptr_t)ta->data & 15u) == 0u) && ((a_ld & 7) == 0);
    const uint32_t gx = (uint32_t)((N + kBN - 1) / kBN);
    const uint32_t gy = r4d_cliff_rows((uint32_t)((M + kBM - 1) / kBM), gx, (uint32_t)(kThreads / 32));
    const long long gtot = (long long)gx * (long long)gy;
    if (gtot < 1 || gtot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
    const dim3 grid((uint32_t)gtot, 1u, 1u);

    if (tb->dtype == RAD_F32) {
        const bool b_al4 = (((uintptr_t)tb->data & 15u) == 0u) && ((b_ld & 3) == 0);
        constexpr uint32_t kW32Lds = (uint32_t)(sizeof(uint16_t) * (2 * kBM * kLdsStr + 4 * kBN * kLdsStr));
        return R4D_EMIT((hipStream_t)s, nemo_gemm_nt_f32_w32_wmma_kernel, grid, dim3(kThreads), kW32Lds,
                        (const uint16_t*)ta->data, (const float*)tb->data, (float*)ty->data,
                        (int)M, (int)N, (int)K,
                        (int64_t)a_ld, (int64_t)b_ld, (int64_t)y_ld,
                        a_al8, b_al4, gx);
    }
    if (tb->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);

    const bool b_al8 = (((uintptr_t)tb->data & 15u) == 0u) && ((b_ld & 7) == 0);
    constexpr uint32_t kBf16Lds = (uint32_t)(sizeof(uint16_t) * (2 * kBM * kLdsStr + 2 * kBN * kLdsStr));
    return R4D_EMIT((hipStream_t)s, nemo_gemm_nt_f32_wmma_kernel, grid, dim3(kThreads), kBf16Lds,
                    (const uint16_t*)ta->data, (const uint16_t*)tb->data, (float*)ty->data,
                    (int)M, (int)N, (int)K,
                    (int64_t)a_ld, (int64_t)b_ld, (int64_t)y_ld,
                    a_al8, b_al8, gx);
}
