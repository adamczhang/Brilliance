// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Pearcenator and the RadianceTP4-Lab contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash, StillDeadcode/radiance (v2.13.0),
// and Pearcenator/RadianceTP4-Lab, modified for KTQ.
#include <hip/hip_runtime.h>
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"
#include "r4d_q8.h"
#include "r4d_fp8_wmma.h"
#include <climits>
#include <cmath>

namespace {
/* INT8 index query quantization: Hadamard in f32, symmetric int8 codes at f32 scale amax / 127
 * (matches libref ref_dsa_query_i8). Factored into a __device__ helper so early returns never
 * skip r4d_chain_done() on the chained form. */
__device__ __forceinline__ void dsa_query_i8_work(const uint16_t* x, uint8_t* q, float* scale,
                                                  int64_t xp, int64_t qp, int64_t sp, int rows) {
    uint32_t bx = blockIdx.x;
    asm volatile("" : "+s"(bx));
    const int lane = threadIdx.x & 31, r = (int)bx * 4 + (threadIdx.x >> 5);
    if (r >= rows) return;
    float v[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) v[d] = bf16_to_f32(x[(int64_t)r * xp + lane * 4 + d]);
    r4d_fwht_wave<128>(v, lane);
    float am = 1e-4f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        v[d] = v[d] * 0.08838834764831845f;
        am = fmaxf(am, fabsf(v[d]));
    }
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) am = fmaxf(am, __shfl_xor(am, mask, 32));
    const float sc = am * (1.0f / 127.0f);
    if (!lane) scale[(int64_t)r * sp] = sc;
    const uint32_t packed = q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / sc);
    uint8_t* dst = q + (int64_t)r * qp + lane * 4;
    if (((uintptr_t)dst & 3) == 0)
        *(uint32_t*)dst = packed;
    else {
#pragma unroll
        for (int d = 0; d < 4; ++d) dst[d] = (uint8_t)(packed >> (8 * d));
    }
}

template <class C>
__global__ __launch_bounds__(128) void dsa_query_i8_kernel(const uint16_t* x, uint8_t* q,
                                                           float* scale, int64_t xp, int64_t qp,
                                                           int64_t sp, int rows) {
    if constexpr (C::on) r4d_chain_wait();
    dsa_query_i8_work(x, q, scale, xp, qp, sp, rows);
    if constexpr (C::on) r4d_chain_done();
}

int query_i8_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    RadTensor x = a->t[0];
    const auto &q = a->t[1], &s = a->t[2];
    if (x.dtype != RAD_BF16 || q.dtype != RAD_I8 || s.dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (!x.data || !q.data || !s.data) return RAD_E_INVAL;
    if (r4d_geti_or(a, "n", 0) != 128) return RAD_E_SHAPE;
    if (x.rank == 2 && x.shape[1] > 128 && x.shape[1] % 128 == 0 && x.stride[1] == 1 &&
        x.stride[0] == x.shape[1]) {
        x.shape[0] *= x.shape[1] / 128;
        x.shape[1] = 128;
        x.stride[0] = 128;
    }
    if (x.rank != 2 || q.rank != 2 || s.rank != 2 ||
        x.shape[0] < 1 || x.shape[0] > INT_MAX - 3 || x.shape[1] != 128 ||
        q.shape[0] != x.shape[0] || q.shape[1] != 128 || s.shape[0] != x.shape[0] ||
        s.shape[1] != 1 || x.stride[1] != 1 || q.stride[1] != 1 || s.stride[1] != 1 ||
        x.stride[0] < 128 || q.stride[0] < 128 || s.stride[0] < 1)
        return RAD_E_SHAPE;
    const uint32_t nblk = (uint32_t)((x.shape[0] + 3) / 4);
    const bool ch = r4d_chain_ok(a, (long long)nblk, 96);
    if (ch) {
        return R4D_EMIT(stream, (dsa_query_i8_kernel<r4dchain>), dim3(nblk), dim3(128), 0,
                        (const uint16_t*)x.data, (uint8_t*)q.data, (float*)s.data, x.stride[0],
                        q.stride[0], s.stride[0], (int)x.shape[0]);
    }
    return R4D_EMIT(stream, (dsa_query_i8_kernel<R4dUnchained>), dim3(nblk), dim3(128), 0,
                    (const uint16_t*)x.data, (uint8_t*)q.data, (float*)s.data, x.stride[0],
                    q.stride[0], s.stride[0], (int)x.shape[0]);
}

struct ScoreMeta {
    int64_t qr, qh, qsr, qsc, gr, gc, kr, ksr, btr, btc, cur, ncr, op;
    int rows, blocks, btiles, seqs, pages, row0;
    float norm;
};

__device__ __forceinline__ uint32_t bytes4(const uint8_t* p) {
    if (!((uintptr_t)p & 3)) return *(const uint32_t*)p;
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__device__ __forceinline__ int dsa_seq_of(const int* cu, int64_t cur, int nseq, int row) {
    int lo = 0, hi = nseq;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (cu[(int64_t)mid * cur] <= row) lo = mid;
        else hi = mid;
    }
    return (row >= cu[(int64_t)lo * cur] && row < cu[(int64_t)(lo + 1) * cur]) ? lo : -1;
}

template <int kScoreTiles, int kWaves>
struct ScoreLds {
    static constexpr int kScoreKeys = 16 * kScoreTiles, kHeads = 16 * kWaves;
    __align__(16) uint8_t qa[kHeads * 136];
    __align__(16) uint8_t kb[kScoreKeys * 136];
    int seq;
    int pages[kScoreKeys];
    float scales[kScoreKeys];
    float coefficients[kHeads];
    float partial[kWaves][kScoreKeys];
};

/* 1D flattened grid decode/short-prefill scorer avoiding gfx12 TTMP7 blockIdx.y hazard. */
template <int kScoreTiles, int kWaves, bool I8>
__device__ __forceinline__ void dsa_score_work(const uint8_t* q, const float* qs, const float* gate,
                                               const uint8_t* k, const float* ks, const int* bt,
                                               const int* cu, const int* nc, float* out,
                                               const ScoreMeta& m,
                                               ScoreLds<kScoreTiles, kWaves>& L) {
    constexpr int kScoreKeys = 16 * kScoreTiles, kHeads = 16 * kWaves, kThreads = 32 * kWaves;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    uint32_t bx = blockIdx.x;
    asm volatile("" : "+s"(bx));
    const uint32_t ubt = (uint32_t)m.btiles;
    const int r = (int)(bx / ubt);
    const int b0 = (int)(bx - (uint32_t)r * ubt) * kScoreKeys;
    if (!tid) L.seq = dsa_seq_of(cu, m.cur, m.seqs, m.row0 + r);
    lds_barrier();
    const int live = L.seq >= 0 ? min(nc[(int64_t)L.seq * m.ncr], m.blocks) : 0;
    if (b0 >= live) {
        for (int i = tid; i < kScoreKeys; i += kThreads)
            if (b0 + i < m.blocks) out[(int64_t)r * m.op + b0 + i] = -INFINITY;
        return;
    }
    for (int i = tid; i < kScoreKeys; i += kThreads) {
        const int b = b0 + i;
        int p = L.seq >= 0 && b < m.blocks && b < nc[(int64_t)L.seq * m.ncr]
                    ? bt[(int64_t)L.seq * m.btr + b * m.btc]
                    : -1;
        if (p >= m.pages) p = -1;
        L.pages[i] = p;
        L.scales[i] = p >= 0 ? ks[(int64_t)p * m.ksr] : 0;
    }
    if (tid < kHeads)
        L.coefficients[tid] = qs[(int64_t)r * m.qsr + tid * m.qsc] * gate[(int64_t)r * m.gr + tid * m.gc];
    for (int j = tid; j < kHeads * 32; j += kThreads) {
        const int h = j / 32, d = (j % 32) * 4;
        *(uint32_t*)(L.qa + h * 136 + d) = bytes4(q + (int64_t)r * m.qr + (int64_t)h * m.qh + d);
    }
    lds_barrier();
    for (int j = tid; j < kScoreKeys * 32; j += kThreads) {
        const int b = j / 32, d = (j % 32) * 4, p = L.pages[b];
        *(uint32_t*)(L.kb + b * 136 + d) = p >= 0 ? bytes4(k + (int64_t)p * m.kr + d) : 0;
    }
    lds_barrier();
    r4d_fp8::f8v acc[kScoreTiles];
#pragma unroll
    for (int tile = 0; tile < kScoreTiles; ++tile) acc[tile] = r4d_fp8::acc_zero();
#pragma unroll
    for (int d = 0; d < 128; d += 16) {
        const auto a = r4d_fp8::frag<128>(L.qa, wave * 16, d, lane);
#pragma unroll
        for (int tile = 0; tile < kScoreTiles; ++tile)
            acc[tile] = r4d_fp8::mma8<I8>(a, r4d_fp8::frag<128>(L.kb, tile * 16, d, lane), acc[tile]);
    }
#pragma unroll
    for (int tile = 0; tile < kScoreTiles; ++tile) {
        float value = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            value += fmaxf(r4d_fp8::acc_val<I8>(acc[tile][j]), 0.0f) *
                     L.coefficients[wave * 16 + (lane >> 4) * 8 + j];
        value += r4d_xor_lane<16>(value);
        if (lane < 16) L.partial[wave][tile * 16 + lane] = value;
    }
    lds_barrier();
    for (int i = tid; i < kScoreKeys; i += kThreads)
        if (b0 + i < m.blocks) {
            const float sum = kWaves == 2 ? L.partial[0][i] + L.partial[kWaves - 1][i] : L.partial[0][i];
            out[(int64_t)r * m.op + b0 + i] = L.pages[i] >= 0 ? sum * L.scales[i] * m.norm : -INFINITY;
        }
}

template <int kScoreTiles, int kWaves, bool I8, class C>
__global__ __launch_bounds__(32 * kWaves) void dsa_score_kernel(
    const uint8_t* q, const float* qs, const float* gate, const uint8_t* k, const float* ks,
    const int* bt, const int* cu, const int* nc, float* out, ScoreMeta m) {
    if constexpr (C::on) r4d_chain_wait();
    __shared__ ScoreLds<kScoreTiles, kWaves> L;
    dsa_score_work<kScoreTiles, kWaves, I8>(q, qs, gate, k, ks, bt, cu, nc, out, m, L);
    if constexpr (C::on) r4d_chain_done();
}

constexpr int kDsaTRows    = 16;
constexpr int kDsaTWaves   = 8;
constexpr int kDsaTThreads = kDsaTWaves * 32;
constexpr int kDsaTKeys    = kDsaTWaves * 16;
constexpr int kDsaTileRows = 256;

/* 16-row x 128-key tiled FP8 / INT8 WMMA scorer for prefill (m.rows >= 256).
 * Each wave owns 16 keys, holds their fragment registers across the 16 query rows, and reloads
 * them only when the row's sequence changes (~17.6 KiB LDS -> 2 WG/CU on RDNA 4). */
template <int kHeads, bool I8, class C>
__global__ __launch_bounds__(kDsaTThreads) void dsa_score_tile_kernel(
    const uint8_t* q, const float* qs, const float* gate, const uint8_t* k, const float* ks,
    const int* bt, const int* cu, const int* nc, float* out, ScoreMeta m) {
    static_assert(kHeads == 16 || kHeads == 32, "dsa_score_tile_kernel supports 16 or 32 heads");
    if constexpr (C::on) r4d_chain_wait();
    constexpr int kStage = 128 / kHeads;
    constexpr int kQRows = kStage * kHeads;
    constexpr int kKS    = 8;
    __shared__ __align__(16) uint8_t qa[kQRows * 136];
    __shared__ float sh_coeff[kQRows];
    __shared__ int sh_seq[kDsaTRows];

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int half = lane >> 4, col = lane & 15;
    uint32_t bx = blockIdx.x;
    asm volatile("" : "+s"(bx));
    const uint32_t ubt = (uint32_t)m.btiles;
    const int rt = (int)(bx / ubt);
    const int btile = (int)(bx - (uint32_t)rt * ubt);
    const int m0 = rt * kDsaTRows;
    const int b0 = btile * kDsaTKeys + wave * 16;
    const int b = b0 + col;

    if (tid < kDsaTRows) {
        const int r = m0 + tid;
        sh_seq[tid] = r < m.rows ? dsa_seq_of(cu, m.cur, m.seqs, m.row0 + r) : -1;
    }

    const bool q_aligned16 = !(((uintptr_t)q | (uintptr_t)m.qr | (uintptr_t)m.qh) & 15ul);
    const bool k_aligned8  = !(((uintptr_t)k | (uintptr_t)m.kr) & 7ul);

    int kseq = INT_MIN, live = 0;
    bool page_ok = false;
    float scale = 0.0f;
    r4d_fp8::i2v kf[kKS];

    for (int r0 = 0; r0 < kDsaTRows && m0 + r0 < m.rows; r0 += kStage) {
        lds_barrier();
        if (q_aligned16) {
            for (int j = tid; j < kQRows * 8; j += kDsaTThreads) {
                const int h_all = j >> 3, d = (j & 7) * 16;
                const int rr = h_all / kHeads, h = h_all % kHeads;
                const int r = m0 + r0 + rr;
                if (r < m.rows) {
                    const uint4 v = *(const uint4*)(q + (int64_t)r * m.qr + (int64_t)h * m.qh + d);
                    *(uint2*)(qa + h_all * 136 + d) = make_uint2(v.x, v.y);
                    *(uint2*)(qa + h_all * 136 + d + 8) = make_uint2(v.z, v.w);
                }
            }
        } else {
            for (int j = tid; j < kQRows * 32; j += kDsaTThreads) {
                const int h_all = j >> 5, d = (j & 31) * 4;
                const int rr = h_all / kHeads, h = h_all % kHeads;
                const int r = m0 + r0 + rr;
                if (r < m.rows)
                    *(uint32_t*)(qa + h_all * 136 + d) =
                        bytes4(q + (int64_t)r * m.qr + (int64_t)h * m.qh + d);
            }
        }
        if (tid < kQRows) {
            const int rr = tid / kHeads, h = tid % kHeads;
            const int r = m0 + r0 + rr;
            if (r < m.rows)
                sh_coeff[tid] = qs[(int64_t)r * m.qsr + (int64_t)h * m.qsc] *
                                gate[(int64_t)r * m.gr + (int64_t)h * m.gc];
        }
        lds_barrier();
        if (b0 >= m.blocks) continue;

        for (int rr = 0; rr < kStage && m0 + r0 + rr < m.rows; ++rr) {
            const int r = m0 + r0 + rr;
            const int seq = sh_seq[r0 + rr];
            if (seq != kseq) {
                kseq = seq;
                live = seq >= 0 ? min(nc[(int64_t)seq * m.ncr], m.blocks) : 0;
                if (b0 < live) {
                    int p = b < live ? bt[(int64_t)seq * m.btr + (int64_t)b * m.btc] : -1;
                    if (p >= m.pages) p = -1;
                    page_ok = p >= 0;
                    scale = page_ok ? ks[(int64_t)p * m.ksr] : 0.0f;
                    if (page_ok) {
                        const uint8_t* kp = k + (int64_t)p * m.kr + half * 8;
                        if (k_aligned8) {
#pragma unroll
                            for (int ks_i = 0; ks_i < kKS; ++ks_i) {
                                const uint2 v = *(const uint2*)(kp + ks_i * 16);
                                kf[ks_i][0] = (int)v.x;
                                kf[ks_i][1] = (int)v.y;
                            }
                        } else {
#pragma unroll
                            for (int ks_i = 0; ks_i < kKS; ++ks_i) {
                                kf[ks_i][0] = (int)bytes4(kp + ks_i * 16);
                                kf[ks_i][1] = (int)bytes4(kp + ks_i * 16 + 4);
                            }
                        }
                    } else {
#pragma unroll
                        for (int ks_i = 0; ks_i < kKS; ++ks_i) {
                            kf[ks_i][0] = 0;
                            kf[ks_i][1] = 0;
                        }
                    }
                }
            }
            if (b0 >= live) {
                if (half == 0 && b < m.blocks) out[(int64_t)r * m.op + b] = -INFINITY;
                continue;
            }
            const uint8_t* qa_row = qa + (size_t)(rr * kHeads) * 136u;
            const float* coeff_row = sh_coeff + rr * kHeads;
            float sum = 0.0f;
#pragma unroll
            for (int hh = 0; hh < kHeads / 16; ++hh) {
                r4d_fp8::f8v acc = r4d_fp8::acc_zero();
#pragma unroll
                for (int ks_i = 0; ks_i < kKS; ++ks_i)
                    acc = r4d_fp8::mma8<I8>(r4d_fp8::frag<128>(qa_row, hh * 16, ks_i * 16, lane),
                                            kf[ks_i], acc);
                float value = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    value += fmaxf(r4d_fp8::acc_val<I8>(acc[j]), 0.0f) *
                             coeff_row[hh * 16 + half * 8 + j];
                value += r4d_xor_lane<16>(value);
                sum = hh == 0 ? value : sum + value;
            }
            if (half == 0 && b < m.blocks)
                out[(int64_t)r * m.op + b] = page_ok ? sum * scale * m.norm : -INFINITY;
        }
    }
    if constexpr (C::on) r4d_chain_done();
}

__global__ void dsa_rebase_kernel(const int* cu, int* out, int64_t cs, int64_t os, int n, int row0) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[(int64_t)i * os] = cu[(int64_t)i * cs] - row0;
}

int score_body(const RadArgs* a, RadStream stream) {
    const char* dts = r4d_gets(a, "dtype");
    const bool i8 = dts && !std::strcmp(dts, "int8");
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    RadTensor q = a->t[0], qs = a->t[1], g = a->t[2];
    RadTensor k = a->t[3], ks = a->t[4];
    const bool packed = k.dtype == RAD_U8;
    if (packed) {
        if (ks.data || k.rank != 4 || k.shape[1] != 1 || k.shape[2] != 4 || k.shape[3] != 34 ||
            k.stride[3] != 1 || k.stride[2] != 34 || k.stride[0] < 136 || k.stride[0] % 4 ||
            ((uintptr_t)k.data & 3))
            return RAD_E_SHAPE;
        ks = {};
        ks.data = k.data ? (uint8_t*)k.data + 128 : nullptr;
        ks.dtype = RAD_F32;
        ks.rank = 1;
        ks.shape[0] = k.shape[0];
        ks.stride[0] = k.stride[0] / 4;
        k.dtype = i8 ? RAD_I8 : RAD_F8E4M3;
        k.rank = 2;
        k.shape[1] = 128;
        k.stride[1] = 1;
    }
    const auto &bt = a->t[5], &cu = a->t[6], &nc = a->t[7], &o = a->t[8];
    const RadTensor* cu_part = rad_arg_in(a, 9);
    const long long part = r4d_geti_or(a, "row_part", -1);
    const long long H = r4d_geti_or(a, "heads", 0);
    if (H != 16 && H != 32) return RAD_E_SHAPE;
    if (!i8 && H != 16) return RAD_E_UNSUPPORTED;
    if (q.rank == 2 && qs.rank == 2 && qs.shape[1] == 1 && g.rank == 2 &&
        q.shape[0] == g.shape[0] * H && qs.shape[0] == q.shape[0]) {
        q.rank = 3;
        q.shape[0] = g.shape[0];
        q.shape[2] = q.shape[1];
        q.shape[1] = H;
        q.stride[2] = q.stride[1];
        q.stride[1] = q.stride[0];
        q.stride[0] *= H;
        qs.shape[0] = g.shape[0];
        qs.shape[1] = H;
        qs.stride[1] = qs.stride[0];
        qs.stride[0] *= H;
    }
    const long long rows = o.rank == 2 ? o.shape[0] : 0, row0 = part > 0 ? part * rows : 0;
    if (part >= 0) {
        if (q.rank != 3 || qs.rank != 2 || g.rank != 2 || rows < 1 || part > INT_MAX / rows ||
            q.shape[0] < row0 + rows || qs.shape[0] != q.shape[0] || g.shape[0] != q.shape[0])
            return RAD_E_SHAPE;
        if (q.data && qs.data && g.data) {
            q.data = (uint8_t*)q.data + row0 * q.stride[0];
            qs.data = (float*)qs.data + row0 * qs.stride[0];
            g.data = (float*)g.data + row0 * g.stride[0];
        }
        q.shape[0] = qs.shape[0] = g.shape[0] = rows;
    }
    if (cu_part) {
        if (part < 0) return RAD_E_INVAL;
        if (cu_part->dtype != RAD_I32) return RAD_E_DTYPE;
        if (cu_part->rank != 1 || cu_part->shape[0] != cu.shape[0] || cu_part->stride[0] < 1)
            return RAD_E_SHAPE;
    }
    const auto qk = i8 ? RAD_I8 : RAD_F8E4M3;
    if (q.dtype != qk || k.dtype != qk || qs.dtype != RAD_F32 ||
        g.dtype != RAD_F32 || ks.dtype != RAD_F32 || o.dtype != RAD_F32 || bt.dtype != RAD_I32 ||
        cu.dtype != RAD_I32 || nc.dtype != RAD_I32)
        return RAD_E_DTYPE;
    for (int i = 0; i < 9; ++i)
        if (!(packed && i == 4) && !a->t[i].data) return RAD_E_INVAL;
    if (r4d_geti_or(a, "n", 0) != 128 || q.rank != 3 ||
        q.shape[0] < 1 || q.shape[0] > 65535 || q.shape[1] != H || q.shape[2] != 128 ||
        q.stride[2] != 1 || q.stride[1] < 128 || q.stride[0] < H * q.stride[1] || qs.rank != 2 ||
        g.rank != 2 || qs.shape[0] != q.shape[0] || g.shape[0] != q.shape[0] || qs.shape[1] != H ||
        g.shape[1] != H || qs.stride[1] < 1 || g.stride[1] < 1 ||
        qs.stride[0] < H * qs.stride[1] || g.stride[0] < H * g.stride[1] || k.rank != 2 ||
        k.shape[0] < 1 || k.shape[0] > INT_MAX || k.shape[1] != 128 || k.stride[1] != 1 ||
        k.stride[0] < 128 || ks.rank != 1 || ks.shape[0] != k.shape[0] || ks.stride[0] < 1 ||
        bt.rank != 2 || bt.shape[0] < 1 || bt.shape[0] > INT_MAX || bt.stride[1] < 1 ||
        cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || nc.rank != 1 ||
        nc.shape[0] != bt.shape[0] || cu.stride[0] < 1 || nc.stride[0] < 1 || o.rank != 2 ||
        o.shape[0] != q.shape[0] || o.shape[1] < 1 || o.shape[1] > INT_MAX - 15 ||
        o.shape[1] > bt.shape[1] || o.stride[1] != 1 || o.stride[0] < o.shape[1] ||
        bt.stride[0] < bt.shape[1] * bt.stride[1])
        return RAD_E_SHAPE;

    const bool tiled = q.shape[0] >= kDsaTileRows;
    const int nt = o.shape[1] <= 32 ? 1 : 2;
    const long long rtiles = tiled ? (q.shape[0] + kDsaTRows - 1) / kDsaTRows : q.shape[0];
    const long long btiles = tiled ? (o.shape[1] + kDsaTKeys - 1) / kDsaTKeys
                                   : (o.shape[1] + 16 * nt - 1) / (16 * nt);
    if (rtiles * btiles > 0x7fffffffll) return RAD_E_SHAPE;
    ScoreMeta m{ q.stride[0],      q.stride[1],     qs.stride[0],    qs.stride[1],    g.stride[0],
                 g.stride[1],      k.stride[0],     ks.stride[0],    bt.stride[0],    bt.stride[1],
                 cu.stride[0],     nc.stride[0],    o.stride[0],     (int)q.shape[0], (int)o.shape[1],
                 (int)btiles,      (int)bt.shape[0], (int)k.shape[0], (int)row0,
                 1.0f / std::sqrt((float)(H * 128)) };
    if (cu_part) {
        const int rc = R4D_EMIT(stream, dsa_rebase_kernel, dim3(1), dim3(64), 0,
                                (const int*)cu.data, (int*)cu_part->data, cu.stride[0],
                                cu_part->stride[0], (int)cu.shape[0], (int)row0);
        if (rc != RAD_OK) return rc;
    }
    const uint32_t total_blk = (uint32_t)(rtiles * btiles);
    if (tiled) {
        const bool ch_tile = !cu_part && r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_unbounded();
#define SCORE_TILE_EMIT(H_, I8_, CH_)                                                              \
    R4D_EMIT(stream, (dsa_score_tile_kernel<H_, I8_, CH_>), dim3(total_blk), dim3(kDsaTThreads),   \
             0, (const uint8_t*)q.data, (const float*)qs.data, (const float*)g.data,               \
             (const uint8_t*)k.data, (const float*)ks.data, (const int*)bt.data,                   \
             (const int*)cu.data, (const int*)nc.data, (float*)o.data, m)
#define SCORE_TILE(H_, I8_)                                                                        \
    (ch_tile ? SCORE_TILE_EMIT(H_, I8_, r4dchain) : SCORE_TILE_EMIT(H_, I8_, R4dUnchained))
        if (i8) return H == 16 ? SCORE_TILE(16, true) : SCORE_TILE(32, true);
        return SCORE_TILE(16, false);
#undef SCORE_TILE
#undef SCORE_TILE_EMIT
    }

#define SCORE(NT) (i8 ? (H == 16 ? SCORE1(NT, 1, true) : SCORE1(NT, 2, true))                      \
                      : SCORE1(NT, 1, false))
#define SCORE_EMIT(NT, NW, I8_, CH_)                                                               \
    R4D_EMIT(stream, (dsa_score_kernel<NT, NW, I8_, CH_>), dim3(total_blk), dim3(32 * NW), 0,      \
             (const uint8_t*)q.data, (const float*)qs.data, (const float*)g.data,                  \
             (const uint8_t*)k.data, (const float*)ks.data, (const int*)bt.data,                   \
             (const int*)cu.data, (const int*)nc.data, (float*)o.data, m)
#define SCORE1(NT, NW, I8_)                                                                        \
    ((!cu_part && r4d_geti_or(a, "chain", 0) != 0 &&                                               \
      (r4d_chain_unbounded() ||                                                                    \
       ((uint64_t)total_blk <= 128ull && (uint64_t)total_blk * (uint64_t)NW <= 384ull)))           \
         ? SCORE_EMIT(NT, NW, I8_, r4dchain)                                                       \
         : SCORE_EMIT(NT, NW, I8_, R4dUnchained))
    if (m.blocks <= 32) return SCORE(1);
    return SCORE(2);
#undef SCORE1
#undef SCORE_EMIT
#undef SCORE
}
}  // namespace

extern "C" int r4d_rad_dsa_query_i8(const RadArgs* a, RadStream stream) {
    return query_i8_body(a, stream);
}
extern "C" int r4d_rad_dsa_score(const RadArgs* a, RadStream stream) {
    return score_body(a, stream);
}
