// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance libr4d/r4d_ernie_dsa.hip (v2.11.0).
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_dsa_score_prefill.hip: Wide 8-wave RDNA 4 FP8 WMMA dsa_token_score override for
 * NemoChonk prefill (heads in {4, 8}, n = 128, M >= 65).
 *
 * Design:
 *   - 256 threads (8 wave32s) arranged as 4 row-waves x 2 key-waves covering 64 query rows (h=4)
 *     or 32 query rows (h=8), i.e. 16 WMMA tiles x 64 keys (4 pages of 16 tokens) per iteration.
 *   - Each wave holds only 4 query tiles (af[4][8] = 64 VGPRs) and 4 accumulators (32 VGPRs)
 *     in registers, cutting VGPR pressure vs 8-tile kernels while giving 4x K-tile reuse across
 *     row-waves inside the workgroup (~10 KiB LDS total).
 *   - 16-byte uint4 global_load_b128 prefetch of the next 64-key tile overlaps WMMA compute.
 *   - Uses lds_barrier() everywhere and 64-bit byte offsets throughout for 1M-context safety.
 *   - Toggleable via RADIANCE_NEMO_DSA_SCORE_FAST=0 (in r4d_rows.cpp) to fall back to stock.
 */

#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_flash_compute_decl.h"
#include "r4d_plugin.h"

namespace {

typedef int   dsa_i2v __attribute__((ext_vector_type(2)));
typedef float dsa_f8v __attribute__((ext_vector_type(8)));
typedef int   dsa_i4  __attribute__((ext_vector_type(4)));
typedef float dsa_f4  __attribute__((ext_vector_type(4)));

constexpr int kFThreads = 256;
constexpr int kFWaves   = 8;
constexpr int kFKeys    = 64;   /* 4 pages x 16 tokens */
constexpr int kFRgW     = 4;    /* WMMA tiles per wave (16 (row, head) slots/tile) */
constexpr int kFRowW    = 4;    /* row-waves */
constexpr int kFKeyW    = 2;    /* key-waves */
constexpr int kFSlots   = kFRowW * kFRgW * 16;    /* 256 (row, head) slots (1 KiB coeffs) */
constexpr int kFIter    = 32;   /* max 64-key tiles per block (2048 keys/block) */

struct DsaScoreFastArgs {
    const uint8_t* q;
    const float*   qs;
    const float*   gate;
    const uint8_t* cache;
    const int32_t* bt;
    const int32_t* pos;
    const int32_t* cu;
    float*         out;
    int64_t qr, qh, qsr, qsc, gr, gc, kp, kt, btr, btc, cur, pos_s, op;
    int     rows, cols, seqs, pages, bs, window, row0, kiter;
    float   norm;
    uint32_t gx;
};
static_assert(sizeof(DsaScoreFastArgs) == 208 && (sizeof(DsaScoreFastArgs) % 8) == 0,
              "DsaScoreFastArgs tail padding must be explicit");

__device__ __forceinline__ dsa_f8v dsa_fp8_mma(dsa_i2v a, dsa_i2v b, dsa_f8v c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

/* Prevent ROCm 7.2+ LLVM from sinking WMMA instructions into divergent EXEC masks. */
__device__ __forceinline__ dsa_f8v dsa_wmma_exec_guard(dsa_f8v v) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(v));
#endif
    return v;
}

__device__ __forceinline__ dsa_f8v dsa_acc_zero() {
    dsa_f8v z;
#pragma unroll
    for (int j = 0; j < 8; ++j) z[j] = 0.0f;
    return z;
}

struct __attribute__((packed, aligned(4))) DsaU128A4 {
    r4d_u32x4 v;
};
static_assert(sizeof(DsaU128A4) == 16 && alignof(DsaU128A4) == 4, "DsaU128A4 must be 16B align 4");

/* gfx1201 global_load_b128 requires only 4-byte alignment (kIdxBytes = 132 has 132 % 4 == 0). */
__device__ __forceinline__ r4d_u32x4 dsa_ldg16(const uint8_t* p) {
    return ((const __attribute__((address_space(1))) DsaU128A4*)p)->v;
}

__device__ __forceinline__ float dsa_ldg_f32(const void* p) {
    return *(const __attribute__((address_space(1))) float*)p;
}

__device__ __forceinline__ int32_t dsa_ldg_i32(const void* p) {
    return *(const __attribute__((address_space(1))) int32_t*)p;
}

__device__ __forceinline__ uint32_t dsa_bytes4(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__device__ __forceinline__ void dsa_stg_f4(void* p, dsa_f4 v) {
    *(__attribute__((address_space(1))) dsa_f4*)p = v;
}

__device__ __forceinline__ void dsa_stg_f32(void* p, float v) {
    *(__attribute__((address_space(1))) float*)p = v;
}

__device__ __forceinline__ int dsa_kb_swiz(int r) {
    return ((r & 1) << 2) | ((r >> 1) & 3);
}

__device__ __forceinline__ float dsa_relu(float x) {
#if defined(__GFX12__)
    float r;
    asm("v_max_num_f32 %0, 0, %1" : "=v"(r) : "v"(x));
    return r;
#else
    return fmaxf(x, 0.0f);
#endif
}

__global__ __launch_bounds__(64)
void dsa_fast_rebase_cu_kernel(const int32_t* __restrict__ cu, int32_t* __restrict__ out,
                               int64_t cs, int64_t os, int n, int row0) {
    for (int i = (int)threadIdx.x; i < n; i += 64)
        out[(int64_t)i * os] = cu[(int64_t)i * cs] - row0;
}

template <int HEADS, bool BS16_FAST>
__global__ __launch_bounds__(kFThreads) __attribute__((amdgpu_waves_per_eu(8)))
void dsa_token_score_fast_kernel(DsaScoreFastArgs a) {
    static_assert(HEADS == 4 || HEADS == 8, "HEADS must be 4 or 8");
    constexpr int kHShift = (HEADS == 8) ? 3 : 2;
    constexpr int kHMask  = HEADS - 1;
    constexpr int kFRpt   = 16 / HEADS;                 /* 4 (h=4) or 2 (h=8) query rows/tile */
    constexpr int kFNr    = kFRowW * kFRgW * kFRpt;     /* 64 (h=4) or 32 (h=8) query rows/WG */

    __shared__ __align__(16) uint8_t kb[kFKeys * 128];
    __shared__ int   sh_seq[kFNr], sh_rem[kFNr];
    __shared__ int   sh_seq_min, sh_seq_max, rem_k;
    __shared__ float scales[kFKeys];
    __shared__ __align__(16) float coeffs[kFSlots];

    const int tid   = (int)threadIdx.x;
    const int lane  = tid & 31;
    const int wave  = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int row_w = wave >> 1;  /* 0..3 */
    const int key_w = wave & 1;   /* 0..1 */
    const uint32_t lin = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t by  = lin / a.gx;
    const uint32_t bx  = lin - by * a.gx;
    const int lr0   = (int)by * kFNr;
    const int tb    = (int)bx * a.kiter * kFKeys;
    if (lr0 >= a.rows || tb >= a.cols) return;
    const int tend = min(a.cols, tb + a.kiter * kFKeys);

    if (tid < kFNr) {
        const int lr = lr0 + tid;
        const int sr = a.row0 + lr;
        int s = -1;
        if (lr < a.rows) {
            if (a.seqs == 1) {
                const int c0 = dsa_ldg_i32(a.cu);
                const int c1 = dsa_ldg_i32(a.cu + a.cur);
                if (sr >= c0 && sr < c1) s = 0;
            } else {
                for (int i = 0; i < a.seqs; ++i) {
                    if (sr >= dsa_ldg_i32(a.cu + (int64_t)i * a.cur) &&
                        sr < dsa_ldg_i32(a.cu + (int64_t)(i + 1) * a.cur)) {
                        s = i;
                        break;
                    }
                }
            }
        }
        const int p = (s >= 0) ? dsa_ldg_i32(a.pos + (int64_t)sr * a.pos_s) : -1;
        sh_seq[tid] = (s >= 0 && p >= 0) ? s : -1;
        sh_rem[tid] = (s >= 0 && p >= 0) ? max(0, p - a.window + 1) : 0;
    }
    lds_barrier();

    if (tid == 0) {
        int smin = INT_MAX, smax = -1, rm = 0;
        for (int k = 0; k < kFNr; ++k) {
            const int s = sh_seq[k];
            if (s >= 0) {
                smin = min(smin, s);
                smax = max(smax, s);
                rm   = max(rm, sh_rem[k]);
            }
        }
        sh_seq_min = (smax >= 0) ? smin : -1;
        sh_seq_max = smax;
        rem_k      = rm;
    }
    lds_barrier();

    auto fill_neginf_row = [&](int r_row, int i0, int i1) __attribute__((always_inline)) {
        float* dst = a.out + (int64_t)r_row * a.op;
        if (((uintptr_t)(dst + i0) & 15u) == 0u) {
            const int n4 = (i1 - i0) >> 2;
            dsa_f4* dst4 = reinterpret_cast<dsa_f4*>(dst + i0);
            const dsa_f4 neg = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
            for (int i = tid; i < n4; i += kFThreads) dsa_stg_f4(dst4 + i, neg);
            const int tail = i0 + (n4 << 2) + tid;
            if (tail < i1) dsa_stg_f32(dst + tail, -INFINITY);
        } else {
            for (int i = i0 + tid; i < i1; i += kFThreads) dsa_stg_f32(dst + i, -INFINITY);
        }
    };

    const int seq_min = __builtin_amdgcn_readfirstlane(sh_seq_min);
    const int seq_max = __builtin_amdgcn_readfirstlane(sh_seq_max);
    const int rem     = __builtin_amdgcn_readfirstlane(rem_k);
    if (seq_max < 0 || rem <= 0 || tb >= rem) {
        for (int k = 0; k < kFNr; ++k)
            if (lr0 + k < a.rows) fill_neginf_row(lr0 + k, tb, tend);
        return;
    }

    /* Populate per-(row, head) coefficients and register-resident Q fragments (4 tiles/wave). */
    {
        const int s = tid;
        const int gtile = s >> 4;
        const int rr    = (s & 15) >> kHShift;
        const int h     = s & kHMask;
        const int k     = gtile * kFRpt + rr;
        const bool ok   = (lr0 + k < a.rows) && (sh_seq[k] >= 0);
        coeffs[s] = ok ? dsa_ldg_f32(a.qs + (int64_t)(lr0 + k) * a.qsr + (int64_t)h * a.qsc) *
                             dsa_ldg_f32(a.gate + (int64_t)(lr0 + k) * a.gr + (int64_t)h * a.gc)
                       : 0.0f;
    }
    dsa_i2v af[kFRgW][8];
    const bool q_al8 = ((((uintptr_t)a.q | (uintptr_t)a.qr | (uintptr_t)a.qh) & 7u) == 0u);
    if (q_al8) {
#pragma unroll
        for (int tile = 0; tile < kFRgW; ++tile) {
            const int gtile = row_w * kFRgW + tile;
            const int arow  = gtile * 16 + (lane & 15);
            const int k     = arow >> kHShift;
            const int h     = arow & kHMask;
            const bool ok   = (lr0 + k < a.rows) && (sh_seq[k] >= 0);
            const uint8_t* src = a.q + (int64_t)(lr0 + k) * a.qr + (int64_t)h * a.qh + (lane >> 4) * 8;
            if (ok) {
#pragma unroll
                for (int ks = 0; ks < 8; ++ks)
                    af[tile][ks] = *(const __attribute__((address_space(1))) dsa_i2v*)(src + ks * 16);
            } else {
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) { af[tile][ks][0] = 0; af[tile][ks][1] = 0; }
            }
        }
    } else {
#pragma unroll
        for (int tile = 0; tile < kFRgW; ++tile) {
            const int gtile = row_w * kFRgW + tile;
            const int arow  = gtile * 16 + (lane & 15);
            const int k     = arow >> kHShift;
            const int h     = arow & kHMask;
            const bool ok   = (lr0 + k < a.rows) && (sh_seq[k] >= 0);
            const uint8_t* src = a.q + (int64_t)(lr0 + k) * a.qr + (int64_t)h * a.qh + (lane >> 4) * 8;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                af[tile][ks][0] = ok ? (int)dsa_bytes4(src + ks * 16) : 0;
                af[tile][ks][1] = ok ? (int)dsa_bytes4(src + ks * 16 + 4) : 0;
            }
        }
    }
    lds_barrier();

    const bool single_seq = (seq_min == seq_max);
    if (!single_seq) {
        for (int k = 0; k < kFNr; ++k)
            if (lr0 + k < a.rows && sh_seq[k] < 0) fill_neginf_row(lr0 + k, tb, tend);
    }

    const int  g       = lane >> 4;
    const int  col     = lane & 15;
    const int  sw_c    = dsa_kb_swiz(col & 7);
    const int  key_b   = tid >> 3;        /* 0..31 */
    const int  d_idx   = tid & 7;         /* 0..7 */
    const int  d_16    = d_idx * 16;
    const bool load_sc = (d_idx == 7);
    const int  sw_r0   = dsa_kb_swiz(key_b & 7);
    const uint32_t kb_we0 = (uint32_t)(key_b * 128 + (((d_idx >> 1) ^ sw_r0) * 16) + (d_idx & 1) * 8);
    const uint32_t kb_wo0 = (uint32_t)(key_b * 128 + (((4 + (d_idx >> 1)) ^ sw_r0) * 16) + (d_idx & 1) * 8);
    const uint32_t kb_we1 = kb_we0 + 32u * 128u;
    const uint32_t kb_wo1 = kb_wo0 + 32u * 128u;

    const bool bs16_vec16 = BS16_FAST && (((uintptr_t)a.cache & 3u) == 0u) &&
                            ((a.kp & 3) == 0) && ((a.kt & 3) == 0);
    const int64_t k_off_row = (int64_t)(key_b & 15) * a.kt + (int64_t)d_16;
    const int pg_i0 = key_b >> 4;       /* 0 or 1 */
    const int pg_i1 = pg_i0 + 2;        /* 2 or 3 */

    auto store_wave_subtile = [&](int t0, int key_tile, int seq, const dsa_f8v (&acc)[kFRgW],
                                  float sc, int p_ok) __attribute__((always_inline)) {
        const int tok = t0 + key_tile * 16 + col;
#pragma unroll
        for (int tile = 0; tile < kFRgW; ++tile) {
            const int gtile = row_w * kFRgW + tile;
            if constexpr (HEADS == 4) {
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int rr = 2 * g + s;
                    const int k  = gtile * kFRpt + rr;
                    const bool row_ok = (lr0 + k < a.rows) && (tok < a.cols) &&
                                        (single_seq || sh_seq[k] == seq);
                    const float4 c4 = *(const float4*)(coeffs + gtile * 16 + g * 8 + s * 4);
                    float val = dsa_relu(acc[tile][s * 4 + 0]) * c4.x;
                    val += dsa_relu(acc[tile][s * 4 + 1]) * c4.y;
                    val += dsa_relu(acc[tile][s * 4 + 2]) * c4.z;
                    val += dsa_relu(acc[tile][s * 4 + 3]) * c4.w;
                    if (row_ok) {
                        dsa_stg_f32(a.out + (int64_t)(lr0 + k) * a.op + (int64_t)tok,
                                    (p_ok >= 0 && tok < sh_rem[k]) ? (val * sc) * a.norm : -INFINITY);
                    }
                }
            } else {
                const int k = gtile * kFRpt + g;
                const bool row_ok = (lr0 + k < a.rows) && (tok < a.cols) &&
                                    (single_seq || sh_seq[k] == seq);
                const float4 c4_0 = *(const float4*)(coeffs + gtile * 16 + g * 8 + 0);
                const float4 c4_1 = *(const float4*)(coeffs + gtile * 16 + g * 8 + 4);
                float val = dsa_relu(acc[tile][0]) * c4_0.x;
                val += dsa_relu(acc[tile][1]) * c4_0.y;
                val += dsa_relu(acc[tile][2]) * c4_0.z;
                val += dsa_relu(acc[tile][3]) * c4_0.w;
                val += dsa_relu(acc[tile][4]) * c4_1.x;
                val += dsa_relu(acc[tile][5]) * c4_1.y;
                val += dsa_relu(acc[tile][6]) * c4_1.z;
                val += dsa_relu(acc[tile][7]) * c4_1.w;
                if (row_ok) {
                    dsa_stg_f32(a.out + (int64_t)(lr0 + k) * a.op + (int64_t)tok,
                                (p_ok >= 0 && tok < sh_rem[k]) ? (val * sc) * a.norm : -INFINITY);
                }
            }
        }
    };

    bool need_barrier = false;
    const int n_seq_iters = single_seq ? 1 : kFNr;
    for (int k0 = 0; k0 < n_seq_iters; ++k0) {
        const int seq = single_seq ? seq_min : __builtin_amdgcn_readfirstlane(sh_seq[k0]);
        if (seq < 0) continue;
        int s_rem = rem;
        if (!single_seq) {
            bool seen = false;
            for (int j = 0; j < k0; ++j)
                if (__builtin_amdgcn_readfirstlane(sh_seq[j]) == seq) { seen = true; break; }
            if (seen) continue;
            s_rem = 0;
            for (int j = k0; j < kFNr; ++j)
                if (__builtin_amdgcn_readfirstlane(sh_seq[j]) == seq)
                    s_rem = max(s_rem, __builtin_amdgcn_readfirstlane(sh_rem[j]));
        }
        if (tb >= tend) continue;
        if (tb >= s_rem) {
            for (int k = 0; k < kFNr; ++k)
                if (lr0 + k < a.rows && (single_seq || sh_seq[k] == seq))
                    fill_neginf_row(lr0 + k, tb, tend);
            continue;
        }

        const int32_t* const bt_row = a.bt + (int64_t)seq * a.btr;
        if constexpr (BS16_FAST) {
            const bool bt_vec4 = (a.btc == 1 && (((uintptr_t)bt_row & 15u) == 0u));

            auto load_tile_regs = [&](int t_tile, int (&pg_out)[4], r4d_u32x4 (&v_out)[2],
                                      float (&sc_out)[2]) __attribute__((always_inline)) {
                const int  base_blk  = t_tile >> 4;
                const bool full_tile = (t_tile + kFKeys <= s_rem) && (t_tile + kFKeys <= a.cols);
                if (full_tile && bt_vec4) {
                    const dsa_i4 pv = *(const dsa_i4*)(bt_row + base_blk);
                    pg_out[0] = pv[0]; pg_out[1] = pv[1]; pg_out[2] = pv[2]; pg_out[3] = pv[3];
                } else {
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int tok_q = t_tile + u * 16;
                        pg_out[u] = (tok_q < s_rem && tok_q < a.cols)
                                        ? dsa_ldg_i32(bt_row + (int64_t)(base_blk + u) * a.btc)
                                        : -1;
                    }
                }
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    if (pg_out[u] < 0 || pg_out[u] >= a.pages) pg_out[u] = -1;

                const int p0 = pg_out[pg_i0];
                const int p1 = pg_out[pg_i1];
                const int tok0 = t_tile + key_b;
                const int tok1 = t_tile + key_b + 32;
                auto load_k16 = [&](const uint8_t* pb) __attribute__((always_inline)) -> r4d_u32x4 {
                    if (bs16_vec16) return dsa_ldg16(pb);
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(pb);
                    return r4d_u32x4{
                        *(const __attribute__((address_space(1))) uint32_t*)(p32 + 0),
                        *(const __attribute__((address_space(1))) uint32_t*)(p32 + 1),
                        *(const __attribute__((address_space(1))) uint32_t*)(p32 + 2),
                        *(const __attribute__((address_space(1))) uint32_t*)(p32 + 3),
                    };
                };
                if (p0 >= 0 && (full_tile || (tok0 < s_rem && tok0 < a.cols))) {
                    const uint8_t* pb0 = a.cache + (size_t)p0 * (size_t)a.kp + (size_t)k_off_row;
                    v_out[0] = load_k16(pb0);
                    if (load_sc) sc_out[0] = dsa_ldg_f32(pb0 + 16);
                } else {
                    v_out[0] = r4d_u32x4{ 0u, 0u, 0u, 0u };
                    if (load_sc) sc_out[0] = 0.0f;
                }
                if (p1 >= 0 && (full_tile || (tok1 < s_rem && tok1 < a.cols))) {
                    const uint8_t* pb1 = a.cache + (size_t)p1 * (size_t)a.kp + (size_t)k_off_row;
                    v_out[1] = load_k16(pb1);
                    if (load_sc) sc_out[1] = dsa_ldg_f32(pb1 + 16);
                } else {
                    v_out[1] = r4d_u32x4{ 0u, 0u, 0u, 0u };
                    if (load_sc) sc_out[1] = 0.0f;
                }
            };

            auto store_tile_lds = [&](const r4d_u32x4 (&v_in)[2],
                                      const float (&sc_in)[2]) __attribute__((always_inline)) {
                *(uint2*)(kb + kb_we0) = make_uint2(v_in[0][0], v_in[0][1]);
                *(uint2*)(kb + kb_wo0) = make_uint2(v_in[0][2], v_in[0][3]);
                *(uint2*)(kb + kb_we1) = make_uint2(v_in[1][0], v_in[1][1]);
                *(uint2*)(kb + kb_wo1) = make_uint2(v_in[1][2], v_in[1][3]);
                if (load_sc) {
                    scales[key_b]      = sc_in[0];
                    scales[key_b + 32] = sc_in[1];
                }
            };

            if (need_barrier) lds_barrier();
            need_barrier = true;
            int pg_cur[4];
            r4d_u32x4 v_init[2];
            float sc_init[2];
            load_tile_regs(tb, pg_cur, v_init, sc_init);
            store_tile_lds(v_init, sc_init);
            lds_barrier();

            for (int t0 = tb; t0 < tend; t0 += kFKeys) {
                const int  t_nxt   = t0 + kFKeys;
                const bool has_nxt = (t_nxt < tend) && (t_nxt < s_rem);
                int pg_nxt[4];
                r4d_u32x4 v_nxt[2];
                float sc_nxt[2];
                if (has_nxt) load_tile_regs(t_nxt, pg_nxt, v_nxt, sc_nxt);
                sched_barrier();

#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int key_tile = key_w * 2 + sub;
                    dsa_f8v acc[kFRgW];
#pragma unroll
                    for (int tile = 0; tile < kFRgW; ++tile) acc[tile] = dsa_acc_zero();
                    const uint8_t* const kb_w = kb + (key_tile * 16 + col) * 128;
#pragma unroll
                    for (int k2 = 0; k2 < 4; ++k2) {
                        const r4d_u32x4 b128 = *(const r4d_u32x4*)(kb_w + (((g * 4 + k2) ^ sw_c) * 16));
                        const dsa_i2v b_lo{ (int)b128[0], (int)b128[1] };
                        const dsa_i2v b_hi{ (int)b128[2], (int)b128[3] };
#pragma unroll
                        for (int tile = 0; tile < kFRgW; ++tile)
                            acc[tile] = dsa_fp8_mma(af[tile][2 * k2 + 0], b_lo, acc[tile]);
#pragma unroll
                        for (int tile = 0; tile < kFRgW; ++tile)
                            acc[tile] = dsa_fp8_mma(af[tile][2 * k2 + 1], b_hi, acc[tile]);
                    }
#pragma unroll
                    for (int tile = 0; tile < kFRgW; ++tile) acc[tile] = dsa_wmma_exec_guard(acc[tile]);
                    const float sc = scales[key_tile * 16 + col];
                    store_wave_subtile(t0, key_tile, seq, acc, sc, pg_cur[key_tile]);
                }

                lds_barrier();
                if (has_nxt) {
                    store_tile_lds(v_nxt, sc_nxt);
#pragma unroll
                    for (int u = 0; u < 4; ++u) pg_cur[u] = pg_nxt[u];
                    lds_barrier();
                } else {
                    if (t_nxt < tend) {
                        for (int k = 0; k < kFNr; ++k)
                            if (lr0 + k < a.rows && (single_seq || sh_seq[k] == seq))
                                fill_neginf_row(lr0 + k, t_nxt, tend);
                    }
                    break;
                }
            }
        } else {
        /* General arbitrary block_size / unaligned cache path (64-bit offsets). */
        for (int t0 = tb; t0 < tend; t0 += kFKeys) {
            if (t0 >= s_rem) {
                for (int k = 0; k < kFNr; ++k)
                    if (lr0 + k < a.rows && (single_seq || sh_seq[k] == seq))
                        fill_neginf_row(lr0 + k, t0, tend);
                break;
            }
            if (need_barrier) lds_barrier();
            need_barrier = true;

            for (int u = 0; u < 2; ++u) {
                const int kk  = key_b + u * 32;
                const int tok = t0 + kk;
                int pg = -1;
                if (tok < s_rem && tok < a.cols) {
                    pg = dsa_ldg_i32(bt_row + (int64_t)(tok / a.bs) * a.btc);
                    if (pg < 0 || pg >= a.pages) pg = -1;
                }
                const uint32_t we = (u == 0) ? kb_we0 : kb_we1;
                const uint32_t wo = (u == 0) ? kb_wo0 : kb_wo1;
                if (pg >= 0) {
                    const uint8_t* kp_tok = a.cache + (size_t)pg * (size_t)a.kp +
                                            (size_t)(tok % a.bs) * (size_t)a.kt;
                    const uint32_t w0 = dsa_bytes4(kp_tok + d_16 + 0);
                    const uint32_t w1 = dsa_bytes4(kp_tok + d_16 + 4);
                    const uint32_t w2 = dsa_bytes4(kp_tok + d_16 + 8);
                    const uint32_t w3 = dsa_bytes4(kp_tok + d_16 + 12);
                    *(uint2*)(kb + we) = make_uint2(w0, w1);
                    *(uint2*)(kb + wo) = make_uint2(w2, w3);
                    if (load_sc) scales[kk] = dsa_ldg_f32(kp_tok + 128);
                } else {
                    *(uint2*)(kb + we) = make_uint2(0u, 0u);
                    *(uint2*)(kb + wo) = make_uint2(0u, 0u);
                    if (load_sc) scales[kk] = -1.0e38f;
                }
            }
            lds_barrier();

#pragma nounroll
            for (int sub = 0; sub < 2; ++sub) {
                const int key_tile = key_w * 2 + sub;
                const int tok = t0 + key_tile * 16 + col;
                int pg_ok = -1;
                if (tok < s_rem && tok < a.cols) {
                    pg_ok = dsa_ldg_i32(bt_row + (int64_t)(tok / a.bs) * a.btc);
                    if (pg_ok < 0 || pg_ok >= a.pages) pg_ok = -1;
                }
                dsa_f8v acc[kFRgW];
#pragma unroll
                for (int tile = 0; tile < kFRgW; ++tile) acc[tile] = dsa_acc_zero();
                const uint8_t* const kb_w = kb + (key_tile * 16 + col) * 128;
#pragma unroll
                for (int k2 = 0; k2 < 4; ++k2) {
                    const r4d_u32x4 b128 = *(const r4d_u32x4*)(kb_w + (((g * 4 + k2) ^ sw_c) * 16));
                    const dsa_i2v b_lo{ (int)b128[0], (int)b128[1] };
                    const dsa_i2v b_hi{ (int)b128[2], (int)b128[3] };
#pragma unroll
                    for (int tile = 0; tile < kFRgW; ++tile)
                        acc[tile] = dsa_fp8_mma(af[tile][2 * k2 + 0], b_lo, acc[tile]);
#pragma unroll
                    for (int tile = 0; tile < kFRgW; ++tile)
                        acc[tile] = dsa_fp8_mma(af[tile][2 * k2 + 1], b_hi, acc[tile]);
                }
#pragma unroll
                for (int tile = 0; tile < kFRgW; ++tile) acc[tile] = dsa_wmma_exec_guard(acc[tile]);
                const float sc = scales[key_tile * 16 + col];
                store_wave_subtile(t0, key_tile, seq, acc, sc, pg_ok);
            }
        }
        }
    }
}

bool dsa_is_dt(const RadTensor* t, uint32_t dt) { return t && t->dtype == dt; }

int dsa_token_score_launch(const RadArgs* a, RadStream s, int64_t want_h) {
    if (!a || !a->t || a->n_t < 8) return R4D_NO(RAD_E_INVAL);
    RadTensor q = a->t[0], qs = a->t[1], gate = a->t[2];
    const RadTensor &cache = a->t[3], &bt = a->t[4], &pos = a->t[5],
                    &cu = a->t[6], &out = a->t[7];
    const RadTensor* cu_part = (a->n_t > 8) ? r4d_opt(a, 8) : nullptr;
    for (int i = 0; i < 8; ++i)
        if (!a->t[i].data) return R4D_NO(RAD_E_INVAL);

    const int64_t n      = (int64_t)r4d_geti_or(a, "n", 0);
    const int64_t h      = (int64_t)r4d_geti_or(a, "heads", 0);
    const int64_t win    = (int64_t)r4d_geti_or(a, "window", -1);
    const int64_t bs     = (int64_t)r4d_geti_or(a, "block_size", 0);
    const int64_t seqs_p = (int64_t)r4d_geti_or(a, "seqs", 0);
    const int64_t part   = (int64_t)r4d_geti_or(a, "row_part", -1);
    const int64_t M_t    = out.rank == 2 ? (int64_t)out.shape[0]
                                      : (out.rank == 1 && gate.rank >= 1 ? (int64_t)gate.shape[0] : 0);
    const int64_t M_b    = (int64_t)r4d_geti_or(a, "M", M_t);
    const int64_t M_p    = std::min(M_t, M_b);

    const bool h_ok = want_h ? (h == want_h) : (h == 4 || h == 8);
    if (h_ok && q.rank == 2 && qs.rank == 2 && qs.shape[1] == 1 && gate.rank == 2 &&
        q.shape[0] == gate.shape[0] * h && qs.shape[0] == q.shape[0]) {
        q.rank = 3;
        q.shape[0] = gate.shape[0];
        q.shape[2] = q.shape[1];
        q.shape[1] = h;
        q.stride[2] = q.stride[1];
        q.stride[1] = q.stride[0];
        q.stride[0] *= h;
        qs.shape[0] = gate.shape[0];
        qs.shape[1] = h;
        qs.stride[1] = qs.stride[0];
        qs.stride[0] *= h;
    }

    if (M_t < 1 || M_b < 1 || M_p < 1 || M_p > 65535 || n != 128 || !h_ok || win < 0 ||
        bs < 1 || seqs_p < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (!dsa_is_dt(&q, RAD_F8E4M3) || !dsa_is_dt(&qs, RAD_F32) || !dsa_is_dt(&gate, RAD_F32) ||
        !dsa_is_dt(&cache, RAD_U8) || !dsa_is_dt(&bt, RAD_I32) || !dsa_is_dt(&pos, RAD_I32) ||
        !dsa_is_dt(&cu, RAD_I32) || !dsa_is_dt(&out, RAD_F32))
        return R4D_NO(RAD_E_DTYPE);
    if (cu_part && part < 0) return R4D_NO(RAD_E_INVAL);
    if (cu_part && !dsa_is_dt(cu_part, RAD_I32)) return R4D_NO(RAD_E_DTYPE);

    const int64_t rows = M_p;
    if (part > 0 && part > INT_MAX / rows) return R4D_NO(RAD_E_SHAPE);
    const int64_t row0 = (part > 0) ? (part * rows) : 0;

    if (bt.rank != 2 || bt.shape[0] < 1 || bt.shape[0] > INT_MAX || bt.shape[1] < 1 ||
        bt.stride[1] < 1 || bt.stride[0] < bt.shape[1] * bt.stride[1])
        return R4D_NO(RAD_E_SHAPE);
    int64_t out_cols = 0, out_stride = 0;
    if (out.rank == 2) {
        if (out.shape[0] < rows || out.shape[1] < 1 || out.shape[1] > INT_MAX - 31 ||
            out.stride[1] != 1 || out.stride[0] < out.shape[1] ||
            out.shape[1] > bt.shape[1] * bs)
            return R4D_NO(RAD_E_SHAPE);
        out_cols   = (int64_t)out.shape[1];
        out_stride = (int64_t)out.stride[0];
    } else if (out.rank == 1) {
        if (bt.shape[1] > (INT_MAX - 31) / bs) return R4D_NO(RAD_E_SHAPE);
        const int64_t live_cols = (int64_t)bt.shape[1] * bs;
        if (live_cols < 1 || out.stride[0] != 1 || (int64_t)out.shape[0] < (int64_t)rows * live_cols)
            return R4D_NO(RAD_E_SHAPE);
        out_cols   = live_cols;
        out_stride = live_cols;
    } else {
        return R4D_NO(RAD_E_SHAPE);
    }
    if (q.rank != 3 || q.shape[0] < row0 + rows || q.shape[1] != h || q.shape[2] != n ||
        q.stride[2] != 1 || q.stride[1] < n || q.stride[0] < h * q.stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (qs.rank != 2 || qs.shape[0] < row0 + rows || qs.shape[1] != h || qs.stride[1] < 1 ||
        qs.stride[0] < h * qs.stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (gate.rank != 2 || gate.shape[0] < row0 + rows || gate.shape[1] != h ||
        gate.stride[1] < 1 || gate.stride[0] < h * gate.stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (pos.rank != 1 || pos.shape[0] < row0 + rows || pos.stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (cache.rank != 4 || cache.shape[0] < 1 || cache.shape[0] > INT_MAX ||
        cache.shape[1] != 1 || cache.shape[2] != bs || cache.shape[3] < 132 ||
        (cache.shape[3] % 4) != 0 || cache.stride[3] != 1 || cache.stride[2] < cache.shape[3] ||
        (cache.stride[2] % 4) != 0 || cache.stride[0] < bs * cache.stride[2] ||
        (cache.stride[0] % 4) != 0 || ((uintptr_t)cache.data & 3u) != 0u)
        return R4D_NO(RAD_E_SHAPE);
    if (cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || cu.stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (cu_part && (cu_part->rank != 1 || cu_part->shape[0] != cu.shape[0] || cu_part->stride[0] < 1))
        return R4D_NO(RAD_E_SHAPE);

    if (part > 0) {
        q.data    = (uint8_t*)q.data + (int64_t)row0 * q.stride[0];
        qs.data   = (float*)qs.data + (int64_t)row0 * qs.stride[0];
        gate.data = (float*)gate.data + (int64_t)row0 * gate.stride[0];
    }

    const hipStream_t st = (hipStream_t)s;
    if (cu_part) {
        const int rc = R4D_EMIT(st, dsa_fast_rebase_cu_kernel, dim3(1), dim3(64), 0,
                                (const int32_t*)cu.data, (int32_t*)cu_part->data,
                                (int64_t)cu.stride[0], (int64_t)cu_part->stride[0],
                                (int)cu.shape[0], (int)row0);
        if (rc != RAD_OK) return rc;
    }

    const int64_t nr   = (h == 8) ? 32 : 64;
    const int64_t nt   = (out_cols + kFKeys - 1) / kFKeys;
    const int64_t gy   = (rows + nr - 1) / nr;
    const int64_t want = std::max<int64_t>(1, 512 / std::max<int64_t>(1, gy));
    const int kiter = (int)std::min<int64_t>(kFIter, std::max<int64_t>(1, (nt + want - 1) / want));
    const unsigned gx = (unsigned)((nt + kiter - 1) / kiter);
    const unsigned gy_launch = r4d_cliff_rows((uint32_t)gy, gx, (uint32_t)kFWaves);

    DsaScoreFastArgs args{};
    std::memset(&args, 0, sizeof(args));
    args.q      = (const uint8_t*)q.data;
    args.qs     = (const float*)qs.data;
    args.gate   = (const float*)gate.data;
    args.cache  = (const uint8_t*)cache.data;
    args.bt     = (const int32_t*)bt.data;
    args.pos    = (const int32_t*)pos.data;
    args.cu     = (const int32_t*)cu.data;
    args.out    = (float*)out.data;
    args.qr     = (int64_t)q.stride[0];
    args.qh     = (int64_t)q.stride[1];
    args.qsr    = (int64_t)qs.stride[0];
    args.qsc    = (int64_t)qs.stride[1];
    args.gr     = (int64_t)gate.stride[0];
    args.gc     = (int64_t)gate.stride[1];
    args.kp     = (int64_t)cache.stride[0];
    args.kt     = (int64_t)cache.stride[2];
    args.btr    = (int64_t)bt.stride[0];
    args.btc    = (int64_t)bt.stride[1];
    args.cur    = (int64_t)cu.stride[0];
    args.pos_s  = (int64_t)pos.stride[0];
    args.op     = (int64_t)out_stride;
    args.rows   = (int)rows;
    args.cols   = (int)out_cols;
    args.seqs   = (int)bt.shape[0];
    args.pages  = (int)cache.shape[0];
    args.bs     = (int)bs;
    args.window = (int)win;
    args.row0   = (int)row0;
    args.kiter  = kiter;
    args.norm   = 1.0f / std::sqrt((float)(h * n));
    args.gx     = gx;
    const long long gtot = (long long)gx * (long long)gy_launch;
    if (gtot < 1 || gtot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
    const dim3 grid((uint32_t)gtot);
    const bool bs16_fast = (bs == 16) && (((uintptr_t)cache.data & 3u) == 0u) &&
                           ((cache.stride[0] & 3) == 0) && ((cache.stride[2] & 3) == 0);
    if (h == 8) {
        if (bs16_fast)
            return R4D_EMIT(st, (dsa_token_score_fast_kernel<8, true>), grid,
                            dim3(kFThreads), 0, args);
        return R4D_EMIT(st, (dsa_token_score_fast_kernel<8, false>), grid,
                        dim3(kFThreads), 0, args);
    }
    if (bs16_fast)
        return R4D_EMIT(st, (dsa_token_score_fast_kernel<4, true>), grid,
                        dim3(kFThreads), 0, args);
    return R4D_EMIT(st, (dsa_token_score_fast_kernel<4, false>), grid,
                    dim3(kFThreads), 0, args);
}

}  /* namespace */

extern "C" int r4d_rad_nemo_dsa_token_score_h4(const RadArgs* a, RadStream s) {
    return dsa_token_score_launch(a, s, 4);
}

extern "C" int r4d_rad_nemo_dsa_token_score_h8(const RadArgs* a, RadStream s) {
    return dsa_token_score_launch(a, s, 8);
}
