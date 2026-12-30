// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_muse_tail.hip -- chained RDNA 4 (gfx1201) output tail kernels for Meta Muse Glimmer 1.0 / 1.5:
 *   1. muse_logit_softcap_f32 (stock op `logit_softcap`, dtype=f32):
 *      128-bit float4 vectorized y = cap * tanh(x / cap) with branchless fast tanh (<= 2e-6 rel
 *      error across [-inf, +inf]), chain_room()-compliant grid (<= 64 blocks / 256 waves when
 *      chained, covering all 64 CUs with 128-wave chaining headroom), and r4d_chain_wait_vec().
 *   2. muse_logits_gemm_softcap_bf16 (op `muse_logits_gemm_softcap`, M <= 64, K % 16 == 0):
 *      Single-pass chained WMMA BF16 lm_head (v_wmma_f32_16x16x16_bf16_w32_gfx12) with fused
 *      in-register logit softcapping (cap > 0) or raw f32 logits (cap == 0). Reads the BF16
 *      lm_head ONCE for all M <= 64 rows (2x less HBM traffic at M=16, 3x less at M=17 tree
 *      verify vs stock 8-row logits_gemm_bf16) and eliminates the [M, n_vocab] f32 softcap
 *      round-trip completely.
 *   3. muse_logit_rerank_bf16 (stock op `logit_rerank`, plain BF16 head, R <= 32):
 *      Chained vectorized BF16 dot + exact 64-bit bitonic re-sort (ties to lower global id),
 *      closing the unchained libgeneric logit_rerank_bf16 drain on BF16-head DFlash-2 steps.
 */
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "r4d_muse_tail.hip requires wave32 (RDNA 4 / gfx12)"
#endif

namespace muse_tail {

/* Keep kTailThr=128 (4 waves/WG): 64 blocks * 4 waves = 256 waves stays below the 384-wave
 * v2.13.0 chain_room() cap with 128-wave headroom. Stock v2.13.0 libgeneric logit_softcap_f32
 * launches 256-thread blocks (up to 512 waves on vec4 and more on scalar), exceeding 384 waves. */
constexpr uint32_t kTailThr        = 128u;  /* 4 waves/WG: 64 blocks = 256 waves across all 64 CUs */
constexpr uint32_t kTailWaves      = kTailThr / 32u;
constexpr uint32_t kSoftcapChainBl = 64u;   /* 256 waves <= 384 chain_room (128-wave headroom) */
constexpr uint32_t kSoftcapPlainBl = 256u;  /* 1024 waves for unchained HBM saturation */
constexpr uint32_t kLogitsChainBl  = 64u;   /* 256 waves: chains unbarred behind 128w final_norm */

typedef short tail_v8s __attribute__((ext_vector_type(8)));
typedef float tail_v8f __attribute__((ext_vector_type(8)));
typedef unsigned int tail_u32x4 __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) const tail_u32x4* tail_gu4;

__device__ __forceinline__ tail_v8f wmma_bf16(tail_v8s a, tail_v8s b, tail_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

/* Fast branchless tanh(z): <= 2e-6 rel error across all finite floats, exact +-1 at +-inf,
 * NaN preserved. Uses 3-FMA Taylor near zero and exp2f(-2*log2(e)*|z|) elsewhere (never overflows). */
__device__ __forceinline__ float muse_fast_tanh(float z) {
    if (z != z) return z;
    const float az = fabsf(z);
    float t;
    if (az < 0.0625f) {
        const float z2 = z * z;
        t = az * __builtin_fmaf(z2, __builtin_fmaf(z2, 0.13333334f, -0.33333334f), 1.0f);
    } else {
#if __has_builtin(__builtin_amdgcn_exp2f)
        const float e = __builtin_amdgcn_exp2f(-2.8853900817779268f * az);
#else
        const float e = exp2f(-2.8853900817779268f * az);
#endif
        t = (1.0f - e) / (1.0f + e);
    }
    return copysignf(t, z);
}

/* ========================================================================= muse_logit_softcap */

enum SoftcapMode { kScContigVec4 = 0, kScPitchVec4 = 1, kScScalar = 2 };

template <int MODE>
__device__ __forceinline__ void logit_softcap_body(
    const float* x, float* y,
    uint32_t M, uint32_t n, uint32_t x_ld, uint32_t y_ld, float cap, float inv_cap) {
    const size_t tid0   = (size_t)blockIdx.x * kTailThr + (size_t)threadIdx.x;
    const size_t stride = (size_t)gridDim.x * kTailThr;

    if constexpr (MODE == kScContigVec4) {
        const size_t total_v4 = ((size_t)M * (size_t)n) >> 2;
        const float4* const x4 = reinterpret_cast<const float4*>(x);
        float4* const y4       = reinterpret_cast<float4*>(y);
        for (size_t idx = tid0; idx < total_v4; idx += stride) {
            const float4 v = x4[idx];
            y4[idx] = make_float4(cap * muse_fast_tanh(v.x * inv_cap),
                                  cap * muse_fast_tanh(v.y * inv_cap),
                                  cap * muse_fast_tanh(v.z * inv_cap),
                                  cap * muse_fast_tanh(v.w * inv_cap));
        }
    } else if constexpr (MODE == kScPitchVec4) {
        const uint32_t n4      = n >> 2;
        const uint32_t x_ld4   = x_ld >> 2;
        const uint32_t y_ld4   = y_ld >> 2;
        const size_t total_v4  = (size_t)M * (size_t)n4;
        const float4* const x4 = reinterpret_cast<const float4*>(x);
        float4* const y4       = reinterpret_cast<float4*>(y);
        for (size_t idx = tid0; idx < total_v4; idx += stride) {
            const size_t r = idx / n4;
            const size_t c = idx - r * n4;
            const float4 v = x4[r * x_ld4 + c];
            y4[r * y_ld4 + c] = make_float4(cap * muse_fast_tanh(v.x * inv_cap),
                                            cap * muse_fast_tanh(v.y * inv_cap),
                                            cap * muse_fast_tanh(v.z * inv_cap),
                                            cap * muse_fast_tanh(v.w * inv_cap));
        }
    } else {
        const size_t total = (size_t)M * (size_t)n;
        for (size_t idx = tid0; idx < total; idx += stride) {
            const size_t r = idx / n;
            const size_t c = idx - r * n;
            y[r * y_ld + c] = cap * muse_fast_tanh(x[r * x_ld + c] * inv_cap);
        }
    }
}

template <int MODE, class CH>
__global__ __launch_bounds__(kTailThr) void muse_logit_softcap_kernel(
    const float* x, float* y,
    uint32_t M, uint32_t n, uint32_t x_ld, uint32_t y_ld, float cap, float inv_cap) {
    if constexpr (CH::on) r4d_chain_wait_vec();
    logit_softcap_body<MODE>(x, y, M, n, x_ld, y_ld, cap, inv_cap);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================ muse_logits_gemm_softcap */

/* Single-pass WMMA BF16 logits GEMM + fused in-register softcap (M = 1..64, K % 16 == 0).
 * Both A and W load 8 contiguous BF16 elements (k = 8*h + 0..7) per lane into v_wmma_f32_16x16x16.
 * Because k -> 8*h + e is an identical bijection across both A and W within each 16-K step, the
 * inner product is exact with zero lane-shuffle overhead and zero LDS/barriers (SK = 1). */
template <int MT, bool FAST16>
__device__ __forceinline__ void logits_gemm_softcap_body(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W, float* __restrict__ C,
    int M, int K, int N, int lda, int ldc, float cap, float inv_cap) {
    const int tid    = (int)threadIdx.x;
    const int lane   = tid & 31;
    const int wave   = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int r      = lane & 15;
    const int h      = lane >> 4;
    const int ksteps = K >> 4;
    const int ntiles = (N + 15) >> 4;
    const int t0     = (int)blockIdx.x * (int)kTailWaves + wave;
    const int tstep  = (int)gridDim.x * (int)kTailWaves;

    for (int nt = t0; nt < ntiles; nt += tstep) {
        const int n0   = nt * 16;
        const int wrow = (n0 + r < N) ? (n0 + r) : (N - 1);

        tail_v8f acc[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][e] = 0.0f;
        }

        if constexpr (FAST16) {
            constexpr int KB = (MT <= 2) ? 2 : 1;
            tail_gu4 pw = (tail_gu4)(const void*)(W + (size_t)wrow * (size_t)K + (size_t)(8 * h));
            tail_gu4 pa[MT];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                int ar = i * 16 + r;
                if (ar >= M) ar = M - 1;
                pa[i] = (tail_gu4)(const void*)(A + (size_t)ar * (size_t)lda + (size_t)(8 * h));
            }

            auto load_blk = [&](int step_off, tail_u32x4 (&wb)[KB], tail_u32x4 (&ab)[MT][KB])
                __attribute__((always_inline)) {
#pragma unroll
                for (int u = 0; u < KB; ++u) {
                    wb[u] = pw[2 * (step_off + u)];
#pragma unroll
                    for (int i = 0; i < MT; ++i) ab[i][u] = pa[i][2 * (step_off + u)];
                }
            };
            auto mma_blk = [&](const tail_u32x4 (&wb)[KB], const tail_u32x4 (&ab)[MT][KB])
                __attribute__((always_inline)) {
#pragma unroll
                for (int u = 0; u < KB; ++u) {
                    const tail_v8s bf = __builtin_bit_cast(tail_v8s, wb[u]);
#pragma unroll
                    for (int i = 0; i < MT; ++i)
                        acc[i] = wmma_bf16(__builtin_bit_cast(tail_v8s, ab[i][u]), bf, acc[i]);
                }
            };

            int s = 0;
            if (ksteps >= KB) {
                tail_u32x4 cw[KB], nw[KB], ca[MT][KB], na[MT][KB];
                load_blk(0, cw, ca);
                pw += KB * 2;
#pragma unroll
                for (int i = 0; i < MT; ++i) pa[i] += KB * 2;
                s = KB;
                for (; s + 2 * KB <= ksteps; s += 2 * KB) {
                    load_blk(0, nw, na);
                    mma_blk(cw, ca);
                    __builtin_amdgcn_sched_group_barrier(0x020, (1 + MT) * KB, 0);
                    __builtin_amdgcn_sched_group_barrier(0x008, MT * KB, 0);
                    load_blk(KB, cw, ca);
                    mma_blk(nw, na);
                    __builtin_amdgcn_sched_group_barrier(0x020, (1 + MT) * KB, 0);
                    __builtin_amdgcn_sched_group_barrier(0x008, MT * KB, 0);
                    pw += 4 * KB;
#pragma unroll
                    for (int i = 0; i < MT; ++i) pa[i] += 4 * KB;
                }
                if (s + KB <= ksteps) {
                    load_blk(0, nw, na);
                    mma_blk(cw, ca);
#pragma unroll
                    for (int u = 0; u < KB; ++u) {
                        cw[u] = nw[u];
#pragma unroll
                        for (int i = 0; i < MT; ++i) ca[i][u] = na[i][u];
                    }
                    pw += 2 * KB;
#pragma unroll
                    for (int i = 0; i < MT; ++i) pa[i] += 2 * KB;
                    s += KB;
                }
                mma_blk(cw, ca);
            }
            for (; s < ksteps; ++s) {
                const tail_v8s bf = __builtin_bit_cast(tail_v8s, pw[0]);
                pw += 2;
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    acc[i] = wmma_bf16(__builtin_bit_cast(tail_v8s, pa[i][0]), bf, acc[i]);
                    pa[i] += 2;
                }
            }
        } else {
            const uint16_t* wp = W + (size_t)wrow * (size_t)K + (size_t)(8 * h);
            const uint16_t* ap[MT];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                int ar = i * 16 + r;
                if (ar >= M) ar = M - 1;
                ap[i] = A + (size_t)ar * (size_t)lda + (size_t)(8 * h);
            }
            auto load8 = [](const uint16_t* p) __attribute__((always_inline)) -> tail_v8s {
                tail_v8s v;
#pragma unroll
                for (int e = 0; e < 8; ++e) v[e] = (short)p[e];
                return v;
            };
            for (int s = 0; s < ksteps; ++s) {
                const tail_v8s bf = load8(wp);
                wp += 16;
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    acc[i] = wmma_bf16(load8(ap[i]), bf, acc[i]);
                    ap[i] += 16;
                }
            }
        }

        const int n = n0 + r;
        if (n < N) {
            const int mb0 = 8 * h;
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int mb = mb0 + i * 16;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int m = mb + e;
                    if (m < M) {
                        float v = acc[i][e];
                        if (cap > 0.0f) v = cap * muse_fast_tanh(v * inv_cap);
                        C[(size_t)m * (size_t)ldc + (size_t)n] = v;
                    }
                }
            }
        }
    }
}

template <int MT, bool FAST16, class CH>
__global__ __launch_bounds__(kTailThr) void muse_logits_gemm_softcap_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W, float* __restrict__ C,
    int M, int K, int N, int lda, int ldc, float cap, float inv_cap) {
    if constexpr (CH::on) r4d_chain_wait_vec();
    logits_gemm_softcap_body<MT, FAST16>(A, W, C, M, K, N, lda, ldc, cap, inv_cap);
    if constexpr (CH::on) r4d_chain_done();
}

/* ====================================================================== muse_logit_rerank_bf16 */

constexpr int      kRerankMaxR      = 32;
constexpr uint32_t kRerankMaxWpb    = 16u;
constexpr uint32_t kRerankChainMaxB = 48u;  /* 48 * 8 = 384 waves <= chain_room() */

__device__ __forceinline__ unsigned long long rr_key_f32(float v, unsigned idx) {
    unsigned u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)u << 32) | (unsigned)(0xFFFFFFFFu - idx);
}

__device__ __forceinline__ float rr_val_f32(unsigned long long k) {
    unsigned u = (unsigned)(k >> 32);
    u = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
    return __uint_as_float(u);
}

__device__ __forceinline__ int rr_idx(unsigned long long k) {
    return (int)(0xFFFFFFFFu - (unsigned)(k & 0xFFFFFFFFull));
}

template <int D>
__device__ __forceinline__ unsigned long long rr_xor_u64(unsigned long long v) {
    const uint32_t lo = r4d_xor_lane_u32<D>((uint32_t)v);
    const uint32_t hi = r4d_xor_lane_u32<D>((uint32_t)(v >> 32));
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
}

template <int D>
__device__ __forceinline__ unsigned long long rr_bitonic_step(unsigned long long v, bool asc,
                                                              int lane) {
    const unsigned long long p = rr_xor_u64<D>(v);
    const bool keep_hi = ((lane & D) != 0) == asc;
    return ((p > v) == keep_hi) ? p : v;
}

__device__ __forceinline__ unsigned long long rr_bitonic_sort16(unsigned long long v, bool asc,
                                                                int lane) {
    v = rr_bitonic_step<1>(v, (lane & 2) != 0, lane);
    const bool d4 = (lane & 4) != 0;
    v = rr_bitonic_step<2>(v, d4, lane);
    v = rr_bitonic_step<1>(v, d4, lane);
    const bool d8 = (lane & 8) != 0;
    v = rr_bitonic_step<4>(v, d8, lane);
    v = rr_bitonic_step<2>(v, d8, lane);
    v = rr_bitonic_step<1>(v, d8, lane);
    v = rr_bitonic_step<8>(v, asc, lane);
    v = rr_bitonic_step<4>(v, asc, lane);
    v = rr_bitonic_step<2>(v, asc, lane);
    v = rr_bitonic_step<1>(v, asc, lane);
    return v;
}

__device__ __forceinline__ unsigned long long rr_bitonic_sort32(unsigned long long v, bool asc,
                                                                int lane) {
    v = rr_bitonic_sort16(v, (lane & 16) != 0, lane);
    v = rr_bitonic_step<16>(v, asc, lane);
    v = rr_bitonic_step<8>(v, asc, lane);
    v = rr_bitonic_step<4>(v, asc, lane);
    v = rr_bitonic_step<2>(v, asc, lane);
    v = rr_bitonic_step<1>(v, asc, lane);
    return v;
}

template <bool VEC8>
__device__ __forceinline__ void logit_rerank_bf16_body(
    const uint16_t* __restrict__ X, const int* __restrict__ IN, const uint16_t* __restrict__ W,
    int* __restrict__ OI, float* __restrict__ OV, float* __restrict__ OP,
    int M, int R, int64_t K, int64_t voff, int64_t nv) {
    __shared__ float s_sc[kRerankMaxR];
    __shared__ int   s_id[kRerankMaxR];
    __shared__ int   s_in[kRerankMaxR];

    const int lane = (int)(threadIdx.x & 31u);
    const int wv   = (int)(threadIdx.x >> 5);
    const int wpb  = (int)(blockDim.x >> 5);

    for (int m = (int)blockIdx.x; m < M; m += (int)gridDim.x) {
        const uint16_t* const xr = X + (size_t)m * (size_t)K;

        /* Stage IN into LDS via lane-indexed vector load so IN and OI may safely alias. */
        if (wv == 0 && lane < R) s_in[lane] = IN[(size_t)m * (size_t)R + (size_t)lane];
        lds_barrier();

        for (int r = wv; r < R; r += wpb) {
            const int  gid = s_in[r];
            const int64_t loc = (int64_t)gid - voff;
            const bool own = gid >= 0 && loc >= 0 && loc < nv;
            float acc = 0.0f;
            if (own) {
                const uint16_t* const wr = W + (size_t)loc * (size_t)K;
                if constexpr (VEC8) {
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    for (int64_t k = 8L * lane; k < K; k += 256L) {
                        const uint4 wv4 = *reinterpret_cast<const uint4*>(wr + k);
                        const uint4 xv4 = *reinterpret_cast<const uint4*>(xr + k);
                        p0 = fmaf(bf16w_lo(wv4.x), bf16w_lo(xv4.x), p0);
                        p1 = fmaf(bf16w_hi(wv4.x), bf16w_hi(xv4.x), p1);
                        p2 = fmaf(bf16w_lo(wv4.y), bf16w_lo(xv4.y), p2);
                        p3 = fmaf(bf16w_hi(wv4.y), bf16w_hi(xv4.y), p3);
                        p0 = fmaf(bf16w_lo(wv4.z), bf16w_lo(xv4.z), p0);
                        p1 = fmaf(bf16w_hi(wv4.z), bf16w_hi(xv4.z), p1);
                        p2 = fmaf(bf16w_lo(wv4.w), bf16w_lo(xv4.w), p2);
                        p3 = fmaf(bf16w_hi(wv4.w), bf16w_hi(xv4.w), p3);
                    }
                    acc = r4d_wave_sum((p0 + p1) + (p2 + p3));
                } else {
                    for (int64_t k = lane; k < K; k += 32L)
                        acc = fmaf(bf16_to_f32(wr[k]), bf16_to_f32(xr[k]), acc);
                    acc = r4d_wave_sum(acc);
                }
            }
            if (lane == 0) {
                s_sc[r] = own ? acc : -__builtin_inff();
                s_id[r] = own ? gid : -1;
            }
        }
        lds_barrier();

        if (wv == 0) {
            unsigned long long key = (lane < R && s_id[lane] >= 0)
                ? rr_key_f32(s_sc[lane], (unsigned)s_id[lane]) : 0ull;
            key = (R <= 16) ? rr_bitonic_sort16(key, false, lane)
                            : rr_bitonic_sort32(key, false, lane);
            if (lane < R) {
                const float v = key ? rr_val_f32(key) : -__builtin_inff();
                const int   i = key ? rr_idx(key) : -1;
                OV[(size_t)m * (size_t)R + (size_t)lane] = v;
                OI[(size_t)m * (size_t)R + (size_t)lane] = i;
                if (OP) {
                    float* const p = OP + ((size_t)m * (size_t)R + (size_t)lane) * 2u;
                    __builtin_memcpy(p, &i, sizeof i);
                    p[1] = v;
                }
            }
        }
        if (m + (int)gridDim.x < M) lds_barrier();
    }
}

template <bool VEC8, class CH>
__global__ __launch_bounds__(32 * kRerankMaxWpb) void muse_logit_rerank_bf16_kernel(
    const uint16_t* __restrict__ X, const int* __restrict__ IN, const uint16_t* __restrict__ W,
    int* __restrict__ OI, float* __restrict__ OV, float* __restrict__ OP,
    int M, int R, int64_t K, int64_t voff, int64_t nv) {
    if constexpr (CH::on) r4d_chain_wait_vec();
    logit_rerank_bf16_body<VEC8>(X, IN, W, OI, OV, OP, M, R, K, voff, nv);
    if constexpr (CH::on) r4d_chain_done();
}

}  /* namespace muse_tail */

extern "C" int r4d_rad_muse_logit_softcap(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tx = r4d_opt(a, 0);
    const RadTensor* ty = r4d_opt(a, 1);
    if (!tx || !ty || !tx->data || !ty->data) return R4D_NO(RAD_E_INVAL);
    if (tx->dtype != RAD_F32 || ty->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);

    const long long n = r4d_geti_or(a, "n", 0);
    if (n < 1) return R4D_NO(RAD_E_SHAPE);
    long long Mx = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(tx, n, &Mx);
    const long long y_ld = r4d_rows_pitch(ty, n, &My);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (Mx < 1 || My != Mx) return R4D_NO(RAD_E_SHAPE);

    const float cap = (float)r4d_getf(a, "cap", 0.0);
    if (!(cap > 0.0f) || !std::isfinite(cap)) return R4D_NO(RAD_E_INVAL);
    const float inv_cap = 1.0f / cap;
    const bool     chain   = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t max_blk = (chain && !r4d_chain_unbounded())
        ? muse_tail::kSoftcapChainBl : muse_tail::kSoftcapPlainBl;

    const bool ptr16 = rad_ptr_aligned(tx->data, 16) && rad_ptr_aligned(ty->data, 16);
    const bool contig = (x_ld == n) && (y_ld == n);
    const bool contig_v4 = ptr16 && contig && (((Mx * n) & 3LL) == 0LL);
    const bool pitch_v4  = ptr16 && ((n & 3LL) == 0LL) && ((x_ld & 3LL) == 0LL) &&
                           ((y_ld & 3LL) == 0LL);

    auto grid_for = [&](uint64_t work_items) -> uint32_t {
        uint64_t b = (work_items + muse_tail::kTailThr - 1ull) / muse_tail::kTailThr;
        if (b < 1ull) b = 1ull;
        if (b > max_blk) b = max_blk;
        return (uint32_t)b;
    };

#define EMIT_SC(MODE_, CH_, BLKS_)                                                             \
    R4D_EMIT(stream, (muse_tail::muse_logit_softcap_kernel<MODE_, CH_>), dim3(BLKS_),          \
             dim3(muse_tail::kTailThr), 0, (const float*)tx->data, (float*)ty->data,           \
             (uint32_t)Mx, (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld, cap, inv_cap)

    if (contig_v4) {
        const uint32_t blks = grid_for(((uint64_t)Mx * (uint64_t)n) >> 2);
        return chain ? EMIT_SC(muse_tail::kScContigVec4, r4dchain, blks)
                     : EMIT_SC(muse_tail::kScContigVec4, R4dUnchained, blks);
    }
    if (pitch_v4) {
        const uint32_t blks = grid_for((uint64_t)Mx * ((uint64_t)n >> 2));
        return chain ? EMIT_SC(muse_tail::kScPitchVec4, r4dchain, blks)
                     : EMIT_SC(muse_tail::kScPitchVec4, R4dUnchained, blks);
    }
    const uint32_t blks = grid_for((uint64_t)Mx * (uint64_t)n);
    return chain ? EMIT_SC(muse_tail::kScScalar, r4dchain, blks)
                 : EMIT_SC(muse_tail::kScScalar, R4dUnchained, blks);
#undef EMIT_SC
}

extern "C" int r4d_rad_muse_logits_gemm_softcap(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tx = r4d_opt(a, 0);
    const RadTensor* tw = r4d_opt(a, 1);
    const RadTensor* ty = r4d_opt(a, 2);
    if (!tx || !tw || !ty || !tx->data || !tw->data || !ty->data) return R4D_NO(RAD_E_INVAL);
    if (tx->dtype != RAD_BF16 || tw->dtype != RAD_BF16 || ty->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(tw) || tw->rank != 2) return R4D_NO(RAD_E_STRIDE);

    const long long n_vocab = r4d_geti_or(a, "n_vocab", tw->shape[0]);
    const long long n_embd  = r4d_geti_or(a, "n_embd", tw->shape[1]);
    if (n_vocab < 1 || n_embd < 16 || (n_embd & 15LL) != 0LL) return R4D_NO(RAD_E_SHAPE);
    if (tw->shape[0] != n_vocab || tw->shape[1] != n_embd) return R4D_NO(RAD_E_SHAPE);

    long long M = 0, My = 0;
    const long long lda = r4d_rows_pitch(tx, n_embd, &M);
    const long long ldc = r4d_rows_pitch(ty, n_vocab, &My);
    if (lda < 0 || ldc < 0) return R4D_NO(RAD_E_STRIDE);
    if (M < 1 || M > 64 || My < M) return R4D_NO(RAD_E_SHAPE);
    if (lda > 0x7fffffffLL || ldc > 0x7fffffffLL || n_vocab > 0x7fffffffLL || n_embd > 0x7fffffffLL)
        return R4D_NO(RAD_E_SHAPE);

    const float cap = (float)r4d_getf(a, "cap", 0.0);
    if (!(cap >= 0.0f) || !std::isfinite(cap)) return R4D_NO(RAD_E_INVAL);
    const float inv_cap = cap > 0.0f ? (1.0f / cap) : 0.0f;

    const bool fast16 = rad_ptr_aligned(tx->data, 16) && rad_ptr_aligned(tw->data, 16) &&
                        (M == 1 || (lda & 7LL) == 0LL);
    const bool chain  = r4d_geti_or(a, "chain", 0) != 0;

    const uint32_t ntiles = (uint32_t)((n_vocab + 15LL) / 16LL);
    const uint32_t nblk0  = (ntiles + muse_tail::kTailWaves - 1u) / muse_tail::kTailWaves;
    const uint32_t nblk   = (chain && !r4d_chain_unbounded())
        ? (nblk0 < muse_tail::kLogitsChainBl ? nblk0 : muse_tail::kLogitsChainBl)
        : r4d_cliff_rows(nblk0, 1u, muse_tail::kTailWaves);
    const int      mt     = (int)((M + 15LL) / 16LL);

#define EMIT_LG(MT_, F16_, CH_)                                                                \
    R4D_EMIT(stream, (muse_tail::muse_logits_gemm_softcap_kernel<MT_, F16_, CH_>),             \
             dim3(nblk), dim3(muse_tail::kTailThr), 0,                                         \
             (const uint16_t*)tx->data, (const uint16_t*)tw->data, (float*)ty->data,           \
             (int)M, (int)n_embd, (int)n_vocab, (int)lda, (int)ldc, cap, inv_cap)

#define DISPATCH_LG(MT_)                                                                       \
    if (fast16) return chain ? EMIT_LG(MT_, true, r4dchain)  : EMIT_LG(MT_, true, R4dUnchained); \
    return             chain ? EMIT_LG(MT_, false, r4dchain) : EMIT_LG(MT_, false, R4dUnchained);

    switch (mt) {
        case 1: DISPATCH_LG(1);
        case 2: DISPATCH_LG(2);
        case 3: DISPATCH_LG(3);
        default: DISPATCH_LG(4);
    }
#undef DISPATCH_LG
#undef EMIT_LG
}

extern "C" int r4d_rad_muse_logit_rerank_bf16(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tx  = r4d_opt(a, 0);
    const RadTensor* tw  = r4d_opt(a, 1);
    const RadTensor* tin = r4d_opt(a, 2);
    const RadTensor* toi = r4d_opt(a, 3);
    const RadTensor* tov = r4d_opt(a, 4);
    const RadTensor* top = (a->n_t > 5) ? r4d_opt(a, 5) : nullptr;
    if (!tx || !tw || !tin || !toi || !tov ||
        !tx->data || !tw->data || !tin->data || !toi->data || !tov->data)
        return R4D_NO(RAD_E_INVAL);
    if (tx->dtype != RAD_BF16 || tw->dtype != RAD_BF16 ||
        tin->dtype != RAD_I32 || toi->dtype != RAD_I32 || tov->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if (top && top->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(tx) || !r4d_contig(tw) || !r4d_contig(tin) ||
        !r4d_contig(toi) || !r4d_contig(tov) || (top && !r4d_contig(top)))
        return R4D_NO(RAD_E_STRIDE);

    const long long K    = r4d_geti_or(a, "n_embd", 0);
    const long long NV   = r4d_geti_or(a, "n_vocab", 0);
    const long long R    = r4d_geti_or(a, "R", 0);
    const long long voff = r4d_geti_or(a, "vocab_off", 0);
    if (K < 1 || NV < 1 || R < 1 || R > muse_tail::kRerankMaxR) return R4D_NO(RAD_E_SHAPE);
    const long long M = (tx->rank >= 1) ? tx->shape[0] : r4d_geti_or(a, "M", 0);
    if (M < 1 || M > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(tx) < M * K || r4d_numel(tw) < NV * K ||
        r4d_numel(tin) < M * R || r4d_numel(toi) < M * R || r4d_numel(tov) < M * R)
        return R4D_NO(RAD_E_SHAPE);
    if (top && r4d_numel(top) < M * R * 2LL) return R4D_NO(RAD_E_SHAPE);

    const bool chain     = r4d_geti_or(a, "chain", 0) != 0;
    const bool unbounded = r4d_chain_unbounded();
    const bool vec8      = ((K & 7LL) == 0LL) &&
                           rad_ptr_aligned(tx->data, 16) && rad_ptr_aligned(tw->data, 16);
    const uint32_t wpb  = (R <= 8 || (chain && !unbounded && M > 20)) ? 8u : muse_tail::kRerankMaxWpb;
    uint32_t       nblk = (uint32_t)M;
    if (chain && !unbounded && nblk > muse_tail::kRerankChainMaxB)
        nblk = muse_tail::kRerankChainMaxB;
    else
        nblk = r4d_cliff_rows(nblk, 1u, wpb);

#define EMIT_RR(V8_, CH_)                                                                      \
    R4D_EMIT(stream, (muse_tail::muse_logit_rerank_bf16_kernel<V8_, CH_>),                     \
             dim3(nblk), dim3(32u * wpb), 0,                                                   \
             (const uint16_t*)tx->data, (const int*)tin->data, (const uint16_t*)tw->data,      \
             (int*)toi->data, (float*)tov->data, top ? (float*)top->data : nullptr,            \
             (int)M, (int)R, (int64_t)K, (int64_t)voff, (int64_t)NV)

    if (vec8) return chain ? EMIT_RR(true, r4dchain)  : EMIT_RR(true, R4dUnchained);
    return           chain ? EMIT_RR(false, r4dchain) : EMIT_RR(false, R4dUnchained);
#undef EMIT_RR
}
