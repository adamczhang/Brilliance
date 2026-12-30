// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Pearcenator and the RadianceTP4-Lab contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash, StillDeadcode/radiance (v2.13.0),
// and Pearcenator/RadianceTP4-Lab, modified for KTQ.
/* r4d_model_bf16.hip -- Hy4-flash / Hy4.1-flash OOT KV, MLA row, and DFly2.1 fusion kernels:
 *   - mla_row_norm_rope_store_bf16 (mla_row_front_kernel)
 *   - hy4_kv_store_i8 ([r4dchain_]kv_store_i8_row)
 *   - hy4_kv_store_streamed_i8 ([r4dchain_]kv_store_streamed_i8_row)
 *   - silu_mul_split_bf16 (silu_mul_split_vec_kernel / silu_mul_split_kernel)
 *   - logits_gemm_k128_scale_add_topk_bf16 (logits_gemm_k128_scale_add_topk_s1/s2_kernel)
 */

#include "r4d_args.h"
#include "r4d_emit.h"
#include "r4d_common.h"
#include "r4d_rope.h"
#include "r4d_row_i8.h"
#include "rad_yarn.h"
#include "r4d_chain.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {

constexpr uint32_t kWave    = 32;
constexpr uint32_t kThreads = 256;

template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

__device__ __forceinline__ float act_f32(uint16_t v) { return bf16_to_f32(v); }

static inline int dt_bf16(const RadTensor* t) {
    return (t && t->dtype == RAD_BF16) ? RAD_OK : RAD_E_DTYPE;
}
static inline int dt_i32(const RadTensor* t) {
    return (t && (t->dtype == RAD_I32 || t->dtype == RAD_U32)) ? RAD_OK : RAD_E_DTYPE;
}

#define R4D_NEED(x) do { const int _s = (x); if (_s != RAD_OK) return R4D_NO(_s); } while (0)

/* ============================================================ mla_row_norm_rope_store */

struct MlaRowFront {
    uint16_t* row;            /* [M][pitch], L + R columns used */
    const void* gain;         /* L, f32 or bf16 (WF32) */
    const int32_t* pos;
    const int32_t* slot;
    uint16_t* kv;
    uint32_t L, R, pitch, block_size, n_blocks, plane;
    float eps, theta, rscale;
    int mode, gptj, s0, s1, s2, n_sec;
    int i8;
};
static_assert(sizeof(MlaRowFront) == 104, "MlaRowFront has padding");

template <bool WF32, class CH>
__global__ __launch_bounds__(kThreads) void mla_row_front_kernel(MlaRowFront p) {
    if constexpr (CH::on) r4d_chain_flush_scalar();
    uint32_t m = blockIdx.x;
    asm volatile("" : "+s"(m));
    if (CH::on) r4d_chain_wait();
    const RopePos rp = rope_pos(p.pos, m, p.plane, p.rscale, p.n_sec);
    const int32_t sl = p.slot[m];
    __shared__ float lds[kThreads / kWave];
    const uint32_t half = (p.L + p.R) / 2;
    const int sec[3] = { p.s0, p.s1, p.s2 };
    uint16_t* __restrict__ yr = p.row + (size_t)m * p.pitch;
    uint16_t* __restrict__ c = nullptr;
    uint8_t* __restrict__ c8 = nullptr;
    if (sl >= 0 && (uint32_t)sl / p.block_size < p.n_blocks) {
        const uint32_t blk = (uint32_t)sl / p.block_size, off = (uint32_t)sl % p.block_size;
        const size_t base = (size_t)blk * p.block_size + (size_t)off;
        if (p.i8)
            c8 = (uint8_t*)p.kv + base * (size_t)r4d_row_i8::row_bytes((int)p.L, (int)p.R);
        else c = p.kv + base * 2 * half;
    }
    const bool row_pk = ((uintptr_t)yr & 3u) == 0;
    const bool kv_pk = c != nullptr && ((uintptr_t)c & 3u) == 0;

    float ss = r4d_lanes_sumsq(yr, p.L, [](uint16_t h) { return act_f32(h); });
    ss = block_sum<kThreads / kWave>(ss, lds);
    const float ns = rsqrtf(ss / (float)p.L + p.eps);
    const float wadd = 0.0f, mult = 1.0f;
    auto gv = [&](uint32_t i) {
        return !p.gain ? 1.0f
                       : WF32 ? ((const float*)p.gain)[i]
                              : bf16_to_f32(((const uint16_t*)p.gain)[i]);
    };
    for (uint32_t i = 2 * threadIdx.x; i < p.L; i += 2 * kThreads) {
        const bool pair = i + 1 < p.L;
        const uint16_t y0 = f32_to_bf16(act_f32(yr[i]) * ns * (gv(i) + wadd) * mult);
        uint16_t y1 = y0;
        if (pair) y1 = f32_to_bf16(act_f32(yr[i + 1]) * ns * (gv(i + 1) + wadd) * mult);
        const uint32_t w = (uint32_t)y0 | ((uint32_t)y1 << 16);
        if (pair && row_pk) *(uint32_t*)(yr + i) = w;
        else {
            yr[i] = y0;
            if (pair) yr[i + 1] = y1;
        }
        if (c) {
            if (pair && kv_pk) *(uint32_t*)(c + i) = w;
            else {
                c[i] = y0;
                if (pair) c[i + 1] = y1;
            }
        }
    }
    if (c8) {
        __syncthreads();
        r4d_row_i8::quant_row<kThreads>(yr, c8 + r4d_row_i8::codes_offset(),
                                        (float*)(c8 + r4d_row_i8::scales_offset((int)p.L)),
                                        p.L);
    }
    const uint32_t rhalf = p.R / 2;
    for (uint32_t i = threadIdx.x; i < rhalf; i += kThreads) {
        uint16_t* __restrict__ hd = yr + p.L;
        float cc, sn;
        rope_turn_at(rp, i, (int)p.R, rhalf, p.theta, p.mode, sec, p.n_sec, p.plane, RadYarn{},
                     RadLlama3{}, &cc, &sn);
        const uint32_t i0 = p.gptj ? 2 * i : i;
        const uint32_t i1 = p.gptj ? 2 * i + 1 : i + rhalf;
        const float x0 = bf16_to_f32(hd[i0]), x1 = bf16_to_f32(hd[i1]);
        const uint16_t y0 = f32_to_bf16(x0 * cc - x1 * sn);
        const uint16_t y1 = f32_to_bf16(x0 * sn + x1 * cc);
        hd[i0] = y0;
        hd[i1] = y1;
        if (c) {
            uint16_t* __restrict__ d = c + p.L + i0;
            const uint32_t w = (uint32_t)y0 | ((uint32_t)y1 << 16);
            if (p.gptj && kv_pk && (p.L & 1u) == 0) *(uint32_t*)d = w;
            else {
                d[0] = y0;
                d[i1 - i0] = y1;
            }
        }
        if (c8) {
            uint8_t* __restrict__ d = c8 + r4d_row_i8::rope_offset((int)p.L);
            *(uint16_t*)(d + 2u * i0) = y0;
            *(uint16_t*)(d + 2u * i1) = y1;
        }
    }
    if (CH::on) r4d_chain_done();
}

/* =================================================== rotated int8 latent row (rope_dim > 0) */

struct KvRowI8 {
    uint32_t L, R;
    uint32_t half;
    uint32_t row_bytes;
    uint32_t k_ld, v_ld;
};
constexpr uint32_t kv_row_i8_threads() { return 128u; }

__device__ __forceinline__ uint16_t kv_row_i8_col(const uint16_t* __restrict__ k,
                                                  const uint16_t* __restrict__ v, size_t t,
                                                  const KvRowI8& g, uint32_t c) {
    return c < g.half ? k[t * g.k_ld + c] : v[t * g.v_ld + c - g.half];
}

__device__ __forceinline__ void kv_row_i8_store(const uint16_t* __restrict__ k,
                                                const uint16_t* __restrict__ v, size_t t,
                                                const KvRowI8& g, uint8_t* __restrict__ d) {
    constexpr uint32_t THR = kv_row_i8_threads();
    const uint32_t lane = threadIdx.x & 31u;
    uint8_t* __restrict__ codes  = d + r4d_row_i8::codes_offset();
    float* __restrict__ scales   = (float*)(d + r4d_row_i8::scales_offset((int)g.L));
    uint8_t* __restrict__ rope   = d + r4d_row_i8::rope_offset((int)g.L);
    for (uint32_t b = threadIdx.x >> 5; b < g.L / r4d_row_i8::kBlock; b += THR / 32u) {
        const uint32_t c0 = b * r4d_row_i8::kBlock + lane * 4u;
        float x[4] = {bf16_to_f32(kv_row_i8_col(k, v, t, g, c0)),
                      bf16_to_f32(kv_row_i8_col(k, v, t, g, c0 + 1u)),
                      bf16_to_f32(kv_row_i8_col(k, v, t, g, c0 + 2u)),
                      bf16_to_f32(kv_row_i8_col(k, v, t, g, c0 + 3u))};
        r4d_row_i8::quant_block<THR>(x, codes, scales, lane, b);
    }
    for (uint32_t i = threadIdx.x; i < g.R; i += THR)
        *(uint16_t*)(rope + 2u * i) = kv_row_i8_col(k, v, t, g, g.L + i);
}

__device__ __forceinline__ void kv_store_i8_row_body(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv, uint32_t block_size,
    uint32_t n_blocks, KvRowI8 g) {
    uint32_t t = blockIdx.x;
    asm volatile("" : "+s"(t));
    const int32_t s = slot[t];
    if (s < 0 || (uint32_t)s / block_size >= n_blocks) return;
    const size_t row = ((size_t)((uint32_t)s / block_size) * block_size +
                        (uint32_t)s % block_size) * g.row_bytes;
    kv_row_i8_store(k, v, t, g, kv + row);
}
__global__ __launch_bounds__(kv_row_i8_threads()) void kv_store_i8_row_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv, uint32_t block_size,
    uint32_t n_blocks, KvRowI8 g) {
    kv_store_i8_row_body(k, v, slot, kv, block_size, n_blocks, g);
}
__global__ __launch_bounds__(kv_row_i8_threads()) void r4dchain_kv_store_i8_row(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv, uint32_t block_size,
    uint32_t n_blocks, KvRowI8 g) {
    r4d_chain_flush_scalar();
    r4d_chain_wait();
    kv_store_i8_row_body(k, v, slot, kv, block_size, n_blocks, g);
    r4d_chain_done();
}

__device__ __forceinline__ void kv_store_streamed_i8_row_body(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    int32_t* __restrict__ res, uint8_t* __restrict__ host, int32_t* __restrict__ slot_block,
    uint32_t block_size, uint32_t blocks, uint32_t slots, KvRowI8 g) {
    uint32_t t = blockIdx.x;
    asm volatile("" : "+s"(t));
    const int32_t s = slot[t];
    if (s < 0) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    if (blk >= blocks) return;
    const size_t brow = (size_t)block_size * g.row_bytes;
    const size_t o = (size_t)off * g.row_bytes;
    kv_row_i8_store(k, v, t, g, host + (size_t)blk * brow + o);
    __shared__ int32_t s_sl;
    if (threadIdx.x == 0)
        s_sl = r4d_kv_stream_claim(res, slot_block, blk, slots, res[blk],
                                   r4d_kv_stream_first(slot, t, s, off));
    __syncthreads();
    const int32_t sl = s_sl;
    if (sl >= 0 && (uint32_t)sl < slots)
        kv_row_i8_store(k, v, t, g, kv + (size_t)sl * brow + o);
}
__global__ __launch_bounds__(kv_row_i8_threads()) void kv_store_streamed_i8_row_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    int32_t* __restrict__ res, uint8_t* __restrict__ host, int32_t* __restrict__ slot_block,
    uint32_t block_size, uint32_t blocks, uint32_t slots, KvRowI8 g) {
    kv_store_streamed_i8_row_body(k, v, slot, kv, res, host, slot_block, block_size, blocks, slots, g);
}
__global__ __launch_bounds__(kv_row_i8_threads()) void r4dchain_kv_store_streamed_i8_row(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    int32_t* __restrict__ res, uint8_t* __restrict__ host, int32_t* __restrict__ slot_block,
    uint32_t block_size, uint32_t blocks, uint32_t slots, KvRowI8 g) {
    r4d_chain_flush_scalar();
    r4d_chain_wait();
    kv_store_streamed_i8_row_body(k, v, slot, kv, res, host, slot_block, block_size, blocks, slots, g);
    r4d_chain_done();
}

enum { KS_K = 0, KS_V, KS_SLOT, KS_CACHE };

struct KvStoreGeom {
    const RadTensor *k, *v, *sm, *kv;
    long long head_dim, block_size, kv_heads, n_blocks, k_ld, v_ld, T;
};

int kv_store_geom(const RadArgs* a, KvStoreGeom* g) {
    g->k  = r4d_opt(a, KS_K);
    g->v  = r4d_opt(a, KS_V);
    g->sm = r4d_opt(a, KS_SLOT);
    g->kv = r4d_opt(a, KS_CACHE);
    if (!g->k || !g->v || !g->sm || !g->kv) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_bf16(g->k));
    R4D_NEED(dt_bf16(g->v));
    R4D_NEED(dt_i32(g->sm));
    if (!r4d_contig(g->sm) || !r4d_contig(g->kv)) return R4D_NO(RAD_E_STRIDE);

    g->head_dim   = r4d_geti_or(a, "head_dim", r4d_dim(g->k, (int)g->k->rank - 1));
    g->block_size = r4d_geti_or(a, "block_size", 0);
    g->kv_heads   = r4d_geti_or(a, "n_head_kv", g->kv->rank == 4 ? g->kv->shape[1] : 0);
    if (g->head_dim <= 0 || g->block_size <= 0 || g->kv_heads <= 0) return R4D_NO(RAD_E_SHAPE);
    if (g->kv->rank != 4) return R4D_NO(RAD_E_SHAPE);
    if (g->kv->shape[1] != g->kv_heads || g->kv->shape[2] != g->block_size) return R4D_NO(RAD_E_SHAPE);
    g->n_blocks = g->kv->shape[0];

    const long long lane = g->kv_heads * g->head_dim;
    long long M = 0, Mv = 0;
    g->k_ld = r4d_rows_pitch(g->k, lane, &M);
    g->v_ld = r4d_rows_pitch(g->v, lane, &Mv);
    if (g->k_ld < 0 || g->v_ld < 0) return R4D_NO(RAD_E_STRIDE);
    g->T = r4d_numel(g->sm);
    if (g->T <= 0 || M < g->T || Mv < g->T) return R4D_NO(RAD_E_SHAPE);
    return RAD_OK;
}

int kv_row_i8_geom(const RadArgs* a, const KvStoreGeom& g, KvRowI8* o) {
    const long long R = r4d_geti_or(a, "rope_dim", 0), L = 2 * g.head_dim - R;
    if (R <= 0 || (R & 1) || L <= 0 || L % (long long)r4d_row_i8::kBlock)
        return R4D_NO(RAD_E_SHAPE);
    if (g.kv_heads != 1) return R4D_NO(RAD_E_UNSUPPORTED);
    o->L = (uint32_t)L; o->R = (uint32_t)R; o->half = (uint32_t)g.head_dim;
    o->row_bytes = (uint32_t)r4d_row_i8::row_bytes((int)L, (int)R);
    if (g.kv->shape[3] != o->row_bytes) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(g.kv->data, 16)) return R4D_NO(RAD_E_ALIGN);
    o->k_ld = (uint32_t)(g.k_ld ? g.k_ld : g.head_dim);
    o->v_ld = (uint32_t)(g.v_ld ? g.v_ld : g.head_dim);
    return RAD_OK;
}

/* ============================================================================ silu_mul_split
 * y[i] = silu(gate[i]) * up[i] over separate [M, n] bf16 planes, bit-identical to silu_mul.
 * Vectorized 16-byte (8 bf16/lane = 2048 elements/WG) fast path when aligned, scalar fallback.
 */
constexpr uint32_t kSiluPer = 4u;

__device__ __forceinline__ uint16_t silu_mul_one(uint16_t gv, uint16_t uv) {
    const float g = bf16_to_f32(gv);
    return f32_to_bf16((g / (1.0f + expf(-g))) * bf16_to_f32(uv));
}

template <class CH>
__global__ __launch_bounds__(kThreads) void silu_mul_split_vec_kernel(
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up,
    uint16_t* __restrict__ y, uint32_t n8, uint32_t g_ld8, uint32_t u_ld8, uint32_t y_ld8,
    uint32_t chunks) {
    if constexpr (CH::on) r4d_chain_wait_vec();
    uint32_t bid = blockIdx.x;
    asm volatile("" : "+s"(bid));
    const uint32_t m = bid / chunks;
    const uint32_t ch = bid - m * chunks;
    const uint32_t v = ch * kThreads + threadIdx.x;
    if (v < n8) {
        const uint4 gw = *((const uint4*)gate + (size_t)m * g_ld8 + v);
        const uint4 uw = *((const uint4*)up + (size_t)m * u_ld8 + v);
        const uint32_t ga[4] = { gw.x, gw.y, gw.z, gw.w };
        const uint32_t ua[4] = { uw.x, uw.y, uw.z, uw.w };
        uint32_t oa[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint16_t lo = silu_mul_one((uint16_t)(ga[k] & 0xFFFFu), (uint16_t)(ua[k] & 0xFFFFu));
            const uint16_t hi = silu_mul_one((uint16_t)(ga[k] >> 16), (uint16_t)(ua[k] >> 16));
            oa[k] = (uint32_t)lo | ((uint32_t)hi << 16);
        }
        *((uint4*)y + (size_t)m * y_ld8 + v) = make_uint4(oa[0], oa[1], oa[2], oa[3]);
    }
    if constexpr (CH::on) r4d_chain_done();
}

template <class CH>
__global__ __launch_bounds__(kThreads) void silu_mul_split_kernel(
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up,
    uint16_t* __restrict__ y, uint32_t n, uint32_t g_ld, uint32_t u_ld, uint32_t y_ld,
    uint32_t chunks) {
    if constexpr (CH::on) r4d_chain_wait_vec();
    uint32_t bid = blockIdx.x;
    asm volatile("" : "+s"(bid));
    const uint32_t m = bid / chunks;
    const uint32_t ch = bid - m * chunks;
    const uint16_t* __restrict__ gr = gate + (size_t)m * g_ld;
    const uint16_t* __restrict__ ur = up + (size_t)m * u_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    const uint32_t i0 = ch * (kSiluPer * kThreads) + threadIdx.x;
    uint16_t gv[kSiluPer], uv[kSiluPer];
#pragma unroll
    for (uint32_t u = 0; u < kSiluPer; ++u) {
        const uint32_t i = i0 + u * kThreads, ic = i < n ? i : n - 1u;
        gv[u] = gr[ic];
        uv[u] = ur[ic];
    }
#pragma unroll
    for (uint32_t u = 0; u < kSiluPer; ++u) {
        const uint32_t i = i0 + u * kThreads;
        if (i < n) yr[i] = silu_mul_one(gv[u], uv[u]);
    }
    if constexpr (CH::on) r4d_chain_done();
}

/* =================================================== logits_gemm_k128_scale_add_topk
 * Fused DFly2.1 logit correction head: mul_weight(lc_low, scale[0]) -> bf16 -> K=128 lc_out GEMM
 * -> base_logits add (f32) -> canonical bf16 round -> exact per-row top-R (1 <= R <= 8).
 */
constexpr uint32_t kLgVec       = 8u;
constexpr int      kLgSatMaxR   = 8;
constexpr uint32_t kLgSatChMax  = 65408u;
constexpr uint32_t kLgSatWave   = 32u;
constexpr uint32_t kLgSatUnroll = 4u;

__device__ __forceinline__ void lg_widen8(const uint4 v, float* f) {
    f[0] = __builtin_bit_cast(float, v.x << 16); f[1] = __builtin_bit_cast(float, v.x & 0xffff0000u);
    f[2] = __builtin_bit_cast(float, v.y << 16); f[3] = __builtin_bit_cast(float, v.y & 0xffff0000u);
    f[4] = __builtin_bit_cast(float, v.z << 16); f[5] = __builtin_bit_cast(float, v.z & 0xffff0000u);
    f[6] = __builtin_bit_cast(float, v.w << 16); f[7] = __builtin_bit_cast(float, v.w & 0xffff0000u);
}

__device__ __forceinline__ uint16_t lg_f32_to_bf16_nan(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ uint32_t lg_tk_max_u32(uint32_t a, uint32_t b) { return a > b ? a : b; }
__device__ __forceinline__ uint32_t lg_tk_min_u32(uint32_t a, uint32_t b) { return a < b ? a : b; }

__device__ __forceinline__ uint32_t lg_tk_ord16(uint16_t bf) {
    if ((bf & 0x7FFFu) > 0x7F80u) bf = 0xFF80u;
    return (bf & 0x8000u) ? ((uint32_t)bf ^ 0xFFFFu) : ((uint32_t)bf | 0x8000u);
}

__device__ __forceinline__ float lg_tk_val(unsigned long long k) {
    unsigned u = (unsigned)(k >> 32);
    u = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
    return __uint_as_float(u);
}

__device__ __forceinline__ int lg_tk_idx(unsigned long long k) {
    return (int)(0xFFFFFFFFu - (unsigned)(k & 0xFFFFFFFFull));
}

__device__ __forceinline__ unsigned long long lg_tk_expand_u32(uint32_t w32, unsigned c0) {
    if (!w32) return 0ull;
    const uint32_t o16 = w32 >> 16;
    const uint32_t u = (o16 & 0x8000u) ? (o16 << 16) : ((o16 << 16) | 0xFFFFu);
    const unsigned idx = c0 + (0xFFFFu - (w32 & 0xFFFFu));
    return ((unsigned long long)u << 32) | (unsigned)(0xFFFFFFFFu - idx);
}

template <int PT>
__device__ __forceinline__ void lg_tk_insert32(uint32_t* t, uint32_t k) {
    if (k > t[PT - 1]) {
        uint32_t c = k;
#pragma unroll
        for (int q = 0; q < PT; ++q) {
            const uint32_t hi = lg_tk_max_u32(t[q], c);
            c = lg_tk_min_u32(t[q], c);
            t[q] = hi;
        }
    }
}

template <int N>
__device__ __forceinline__ uint32_t lg_tk_xor_max32(uint32_t m) {
    const uint32_t p = (uint32_t)__shfl_xor((int)m, N, 32);
    return lg_tk_max_u32(p, m);
}

template <int PT>
__device__ __forceinline__ uint32_t lg_tk_round32(uint32_t* t) {
    uint32_t m = t[0];
    m = lg_tk_xor_max32<16>(m);
    m = lg_tk_xor_max32<8>(m);
    m = lg_tk_xor_max32<4>(m);
    m = lg_tk_xor_max32<2>(m);
    m = lg_tk_xor_max32<1>(m);
    if (m && t[0] == m) {
#pragma unroll
        for (int q = 0; q < PT - 1; ++q) t[q] = t[q + 1];
        t[PT - 1] = 0u;
    }
    return m;
}

__device__ __forceinline__ uint32_t lg_tk_ballot32(bool cond) {
    const unsigned long long m = __ballot(cond);
    if (warpSize == 64) return (uint32_t)(m >> (threadIdx.x & 32));
    return (uint32_t)m;
}

template <int N>
__device__ __forceinline__ unsigned long long lg_tk_xor_lane_u64(unsigned long long v) {
    const uint32_t lo = (uint32_t)__shfl_xor((int)(uint32_t)v, N, 32);
    const uint32_t hi = (uint32_t)__shfl_xor((int)(uint32_t)(v >> 32), N, 32);
    return ((unsigned long long)hi << 32) | lo;
}

__device__ __forceinline__ unsigned long long lg_tk_shfl_u64(unsigned long long v, int src) {
    const uint32_t lo = (uint32_t)__shfl((int)(uint32_t)v, src, 32);
    const uint32_t hi = (uint32_t)__shfl((int)(uint32_t)(v >> 32), src, 32);
    return ((unsigned long long)hi << 32) | lo;
}

__device__ __forceinline__ unsigned long long lg_tk_shfl_up_u64(unsigned long long v, unsigned d) {
    const uint32_t lo = (uint32_t)__shfl_up((int)(uint32_t)v, d, 32);
    const uint32_t hi = (uint32_t)__shfl_up((int)(uint32_t)(v >> 32), d, 32);
    return ((unsigned long long)hi << 32) | lo;
}

template <int D>
__device__ __forceinline__ unsigned long long lg_tk_bitonic_step(
    unsigned long long v, bool asc, int lane) {
    const unsigned long long p = lg_tk_xor_lane_u64<D>(v);
    const bool keep_hi = ((lane & D) != 0) == asc;
    return ((p > v) == keep_hi) ? p : v;
}

__device__ __forceinline__ unsigned long long lg_tk_bitonic_merge32(
    unsigned long long v, bool asc, int lane) {
    v = lg_tk_bitonic_step<16>(v, asc, lane);
    v = lg_tk_bitonic_step<8>(v, asc, lane);
    v = lg_tk_bitonic_step<4>(v, asc, lane);
    v = lg_tk_bitonic_step<2>(v, asc, lane);
    v = lg_tk_bitonic_step<1>(v, asc, lane);
    return v;
}

__device__ __forceinline__ unsigned long long lg_tk_bitonic_sort16(
    unsigned long long v, bool asc, int lane) {
    v = lg_tk_bitonic_step<1>(v, (lane & 2) != 0, lane);
    const bool d4 = (lane & 4) != 0;
    v = lg_tk_bitonic_step<2>(v, d4, lane);
    v = lg_tk_bitonic_step<1>(v, d4, lane);
    const bool d8 = (lane & 8) != 0;
    v = lg_tk_bitonic_step<4>(v, d8, lane);
    v = lg_tk_bitonic_step<2>(v, d8, lane);
    v = lg_tk_bitonic_step<1>(v, d8, lane);
    v = lg_tk_bitonic_step<8>(v, asc, lane);
    v = lg_tk_bitonic_step<4>(v, asc, lane);
    v = lg_tk_bitonic_step<2>(v, asc, lane);
    v = lg_tk_bitonic_step<1>(v, asc, lane);
    return v;
}

__device__ __forceinline__ unsigned long long lg_tk_bitonic_sort32(
    unsigned long long v, bool asc, int lane) {
    v = lg_tk_bitonic_sort16(v, (lane & 16) != 0, lane);
    return lg_tk_bitonic_merge32(v, asc, lane);
}

__device__ __forceinline__ void lg_tk_wave_insert_one(
    unsigned long long& a, unsigned long long k1, int lane) {
    const unsigned long long prev = lg_tk_shfl_up_u64(a, 1u);
    const bool gt = (k1 > a);
    const bool prev_gt = (lane > 0) && (k1 > prev);
    a = gt ? (prev_gt ? prev : k1) : a;
}

__device__ __forceinline__ void lg_tk_wave_merge32(
    unsigned long long& a, unsigned long long& thresh, unsigned long long k, int R, int lane) {
    const bool hit = (k > thresh);
    const uint32_t mask = lg_tk_ballot32(hit);
    if (!mask) return;
    const uint32_t m1 = mask & (mask - 1u);
    if (m1 == 0u) {
        lg_tk_wave_insert_one(a, lg_tk_shfl_u64(k, __builtin_ctz(mask)), lane);
    } else if ((m1 & (m1 - 1u)) == 0u) {
        const unsigned long long k0 = lg_tk_shfl_u64(k, __builtin_ctz(mask));
        const unsigned long long k1 = lg_tk_shfl_u64(k, __builtin_ctz(m1));
        lg_tk_wave_insert_one(a, k0, lane);
        lg_tk_wave_insert_one(a, k1, lane);
    } else {
        unsigned long long b = hit ? k : 0ull;
        b = lg_tk_bitonic_sort32(b, true, lane);
        a = (a > b) ? a : b;
        a = lg_tk_bitonic_merge32(a, false, lane);
    }
    thresh = lg_tk_shfl_u64(a, R - 1);
}

template <bool SCALE_F32, class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads) void logits_gemm_k128_scale_add_topk_s1_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w,
    const void* __restrict__ scale, const float* __restrict__ base_logits,
    unsigned long long* __restrict__ P, uint32_t M, uint32_t N, uint32_t a_ld, uint32_t b_ld,
    int R, uint32_t nch, uint32_t ch_w) {
    if constexpr (CH::on) r4d_chain_wait();
    __shared__ uint32_t s_cand[16 * kLgSatMaxR];
    uint32_t bid = blockIdx.x;
    asm volatile("" : "+s"(bid));
    const uint32_t c = bid / M;
    const uint32_t m = bid - c * M;
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t wave = threadIdx.x / kWave;
    const uint32_t hw = lane >> 4;
    const uint32_t l = lane & 15u;
    const uint32_t hw_id = wave * 2u + hw;
    const uint32_t k0 = l * kLgVec;
    const uint32_t c0 = c * ch_w;
    const uint32_t c1 = (c0 + ch_w) < N ? (c0 + ch_w) : N;

    const float sc = SCALE_F32 ? ((const float*)scale)[0]
                               : bf16_to_f32(((const uint16_t*)scale)[0]);
    const uint4 av = *(const uint4*)(a + (size_t)m * a_ld + k0);
    float af[kLgVec];
    lg_widen8(av, af);
#pragma unroll
    for (uint32_t p = 0; p < kLgVec; ++p)
        af[p] = bf16_to_f32(lg_f32_to_bf16_nan(af[p] * sc));

    const float* __restrict__ base_row = base_logits + (size_t)m * b_ld;
    uint32_t t[kLgSatMaxR];
#pragma unroll
    for (int q = 0; q < kLgSatMaxR; ++q) t[q] = 0u;

    constexpr uint32_t C = 8u;
    for (uint32_t col_base = c0; col_base < c1; col_base += 16u * C) {
        const uint32_t j0 = col_base + hw_id * C;
        uint4 wv[C];
#pragma unroll
        for (uint32_t x = 0; x < C; ++x) {
            const uint32_t col = (j0 + x) < N ? (j0 + x) : (N - 1u);
            wv[x] = *(const uint4*)(w + (size_t)col * 128u + k0);
        }
#pragma unroll
        for (uint32_t x = 0; x < C; ++x) {
            float wf[kLgVec];
            lg_widen8(wv[x], wf);
            float s = 0.0f;
#pragma unroll
            for (uint32_t p = 0; p < kLgVec; ++p) s += af[p] * wf[p];
            float v = (0.0f + s) + 0.0f;
            v = r4d_dpp_xor_add<0x168>(v);
            v = r4d_dpp_xor_add<0x164>(v);
            v = r4d_dpp_xor_add<0x162>(v);
            v = r4d_dpp_xor_add<0x161>(v);
            const uint32_t col = j0 + x;
            if (l == 0 && col < c1) {
                const uint16_t bf = lg_f32_to_bf16_nan(base_row[col] + v);
                const uint32_t o = lg_tk_ord16(bf);
                lg_tk_insert32<kLgSatMaxR>(t, (o << 16) | (0xFFFFu - (col - c0)));
            }
        }
    }

    if (l == 0) {
        for (uint32_t r = 0; r < (uint32_t)R; ++r)
            s_cand[hw_id * (uint32_t)R + r] = t[r];
    }
    __syncthreads();
    if (wave == 0) {
        uint32_t wt[kLgSatMaxR];
#pragma unroll
        for (int q = 0; q < kLgSatMaxR; ++q) wt[q] = 0u;
        const uint32_t total = 16u * (uint32_t)R;
        for (uint32_t idx = lane; idx < total; idx += kLgSatWave) {
            const uint32_t kv = s_cand[idx];
            if (kv) lg_tk_insert32<kLgSatMaxR>(wt, kv);
        }
        unsigned long long* const out = P + ((size_t)m * nch + c) * (uint32_t)R;
        uint32_t win = 0u;
        for (int r = 0; r < R; ++r) {
            const uint32_t w32 = lg_tk_round32<kLgSatMaxR>(wt);
            if ((int)lane == r) win = w32;
        }
        if ((int)lane < R) out[lane] = lg_tk_expand_u32(win, c0);
    }
    if constexpr (CH::on) r4d_chain_done();
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kLgSatWave) void logits_gemm_k128_scale_add_topk_s2_kernel(
    const unsigned long long* __restrict__ P, float* __restrict__ OV, int* __restrict__ OI,
    float* __restrict__ OP, int off, int R, int n) {
    if constexpr (CH::on) r4d_chain_wait();
    uint32_t um = blockIdx.x;
    asm volatile("" : "+s"(um));
    const int m = (int)um;
    const int lane = (int)threadIdx.x;

    unsigned long long a = 0ull;
    unsigned long long thresh = 0ull;
    const unsigned long long* const p = P + (size_t)m * n;

    int base = 0;
    constexpr int STEP = (int)(kLgSatWave * kLgSatUnroll);
    for (; base + STEP <= n; base += STEP) {
        unsigned long long kv[kLgSatUnroll];
#pragma unroll
        for (uint32_t u = 0; u < kLgSatUnroll; ++u)
            kv[u] = p[base + (int)(u * kLgSatWave) + lane];
#pragma unroll
        for (uint32_t u = 0; u < kLgSatUnroll; ++u)
            lg_tk_wave_merge32(a, thresh, kv[u], R, lane);
    }
    for (; base < n; base += (int)kLgSatWave) {
        const unsigned long long k = (base + lane < n) ? p[base + lane] : 0ull;
        lg_tk_wave_merge32(a, thresh, k, R, lane);
    }

    if (lane < R) {
        const float v = a ? lg_tk_val(a) : -INFINITY;
        OV[(size_t)m * R + lane] = v;
        OI[(size_t)m * R + lane] = a ? lg_tk_idx(a) + off : 0;
        if (OP) {
            float* const q = OP + ((size_t)m * R + lane) * 2;
            const int id = a ? lg_tk_idx(a) + off : -1;
            __builtin_memcpy(q, &id, sizeof(int));
            q[1] = v;
        }
    }
    if constexpr (CH::on) r4d_chain_done();
}

static int lg_k128_sat_chunk(long long N) {
    int ch = N <= 16384 ? 256 : (N <= 65536 ? 512 : 1024);
    while ((N + ch - 1) / ch > 65535) {
        ch += 128;
        if (ch > (int)kLgSatChMax) return 0;
    }
    return ch;
}

}  /* namespace */

/* ================================================================================ entry points */

extern "C" int r4d_rad_mla_row_norm_rope_store(const RadArgs* a, RadStream s) {
    const RadTensor* row = r4d_opt(a, 0);
    const RadTensor* w   = r4d_opt(a, 1);
    const RadTensor* pos = r4d_opt(a, 2);
    const RadTensor* sm  = r4d_opt(a, 3);
    const RadTensor* kv  = r4d_opt(a, 4);
    if (!row || !w || !pos || !sm || !kv) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_bf16(row));
    R4D_NEED(dt_i32(pos));
    R4D_NEED(dt_i32(sm));
    if (kv->dtype != RAD_BF16 && kv->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    const bool kvi8 = kv->dtype == RAD_I8;
    if (const char* kvd = r4d_gets(a, "kv_dtype")) {
        if (*kvd) {
            if (kvi8 && std::strcmp(kvd, "i8") != 0) return R4D_NO(RAD_E_DTYPE);
            if (!kvi8 && std::strcmp(kvd, "bf16") != 0) return R4D_NO(RAD_E_DTYPE);
        }
    }
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(w) || !r4d_contig(sm) || !r4d_contig(kv)) return R4D_NO(RAD_E_STRIDE);
    if (pos->rank == 2 ? pos->stride[1] != 1 : pos->stride[0] != 1) return R4D_NO(RAD_E_STRIDE);

    const long long L = r4d_geti_or(a, "latent", 0), R = r4d_geti_or(a, "rope_dim", 0),
                    bs = r4d_geti_or(a, "block_size", 0);
    if (L < 8 || R < 2 || (R & 1) || ((L + R) & 1) || bs < 1 || r4d_numel(w) < L)
        return R4D_NO(RAD_E_SHAPE);
    const char* mode = r4d_gets(a, "mode");
    int gptj = 1, mc = 0;
    if (!mode) return R4D_NO(RAD_E_SCHEMA);
    if (!std::strcmp(mode, "gptj")) mc = 0;
    else if (!std::strcmp(mode, "imrope_gptj")) mc = 3;
    else return R4D_NO(RAD_E_UNSUPPORTED);
    int sec[3] = { 0, 0, 0 }, n_sec = 0;
    for (const char* v = r4d_gets(a, "sections"); v && *v;) {
        char* e = nullptr;
        const int64_t x = std::strtol(v, &e, 10);
        if (e == v) break;
        if (x <= 0 || n_sec >= 3) return R4D_NO(RAD_E_SHAPE);
        sec[n_sec++] = (int)x;
        v = e;
    }
    long long M = 0;
    const long long pitch = r4d_rows_pitch(row, L + R, &M);
    if (pitch < 0) return R4D_NO(RAD_E_STRIDE);
    const long long T = r4d_numel(sm);
    if (T < 1 || M < T || T > 65535) return R4D_NO(RAD_E_SHAPE);
    const bool multi = pos->rank >= 2;
    const long long Mp = multi ? pos->shape[1] : r4d_numel(pos);
    if (Mp < T) return R4D_NO(RAD_E_SHAPE);
    int plane = 0;
    if (multi) {
        if (mc != 3 || n_sec != 3 || pos->shape[0] < 3) return R4D_NO(RAD_E_SHAPE);
        plane = (int)(pos->stride[0] >= pos->shape[1] ? pos->stride[0] : pos->shape[1]);
    }
    if (kv->rank != 4 || kv->shape[1] != 1 || kv->shape[2] != bs) return R4D_NO(RAD_E_SHAPE);
    if (kvi8) {
        if (L % (long long)r4d_row_i8::kBlock ||
            kv->shape[3] != r4d_row_i8::row_bytes((int)L, (int)R))
            return R4D_NO(RAD_E_SHAPE);
        if (!r4d_aligned(kv->data, 16)) return R4D_NO(RAD_E_ALIGN);
    } else if (kv->shape[3] != L + R) return R4D_NO(RAD_E_SHAPE);
    const double theta = r4d_getf(a, "theta", 10000.0), eps = r4d_getf(a, "eps", 1e-6),
                 scale = r4d_getf(a, "scale", 1.0);
    if (!(theta > 0.0) || !(eps >= 0.0) || !(scale > 0.0)) return R4D_NO(RAD_E_INVAL);
    if (!r4d_aligned(row->data, 2)) return R4D_NO(RAD_E_ALIGN);

    MlaRowFront p{};
    p.row = (uint16_t*)row->data; p.gain = w->data; p.pos = (const int32_t*)pos->data;
    p.slot = (const int32_t*)sm->data; p.kv = (uint16_t*)kv->data;
    p.L = (uint32_t)L; p.R = (uint32_t)R; p.pitch = (uint32_t)pitch;
    p.block_size = (uint32_t)bs; p.n_blocks = (uint32_t)kv->shape[0]; p.plane = (uint32_t)plane;
    p.eps = (float)eps; p.theta = (float)theta; p.rscale = (float)scale;
    p.mode = mc; p.gptj = gptj; p.s0 = sec[0]; p.s1 = sec[1]; p.s2 = sec[2]; p.n_sec = n_sec;
    p.i8 = kvi8 ? 1 : 0;
    const bool ch = r4d_chain_ok(a, T, 64);
#define R4D_MRF(WF_, CH_)                                                                          \
    R4D_EMIT(s, (mla_row_front_kernel<WF_, CH_>), dim3((uint32_t)T), dim3(kThreads), 0, p)
    const bool wf = w->dtype == RAD_F32;
    return (wf ? (ch ? R4D_MRF(true, r4dchain) : R4D_MRF(true, R4dUnchained))
               : (ch ? R4D_MRF(false, r4dchain) : R4D_MRF(false, R4dUnchained)))
                   == RAD_OK ? RAD_OK : RAD_E_DEVICE;
#undef R4D_MRF
}

extern "C" int r4d_rad_kv_store_i8(const RadArgs* a, RadStream stream) {
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    KvRowI8 o{};
    const int grc = kv_row_i8_geom(a, g, &o);
    if (grc != RAD_OK) return grc;
    const bool chain = r4d_chain_ok(a, g.T, 64);
    return R4D_EMIT(stream, (chain ? r4dchain_kv_store_i8_row : kv_store_i8_row_kernel),
                    dim3((uint32_t)g.T), dim3(kv_row_i8_threads()), 0,
                    (const uint16_t*)r4d_addr(g.k), (const uint16_t*)r4d_addr(g.v),
                    (const int32_t*)r4d_addr(g.sm), (uint8_t*)r4d_addr(g.kv),
                    (uint32_t)g.block_size, (uint32_t)g.n_blocks, o) == RAD_OK
               ? RAD_OK
               : RAD_E_DEVICE;
}

extern "C" int r4d_rad_kv_store_streamed(const RadArgs* a, RadStream stream) {
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    KvRowI8 o{};
    const int grc = kv_row_i8_geom(a, g, &o);
    if (grc != RAD_OK) return grc;
    const RadTensor* res  = r4d_opt(a, 4);
    const RadTensor* host = r4d_opt(a, 5);
    const RadTensor* sb   = r4d_opt(a, 6);
    if (!res || !host) return R4D_NO(RAD_E_INVAL);
    if (res->dtype != RAD_I32 || !r4d_contig(res)) return R4D_NO(RAD_E_STRIDE);
    if (host->dtype != RAD_U8 || !r4d_contig(host) || host->rank != 2)
        return R4D_NO(RAD_E_STRIDE);
    if (sb && (sb->dtype != RAD_I32 || !r4d_contig(sb))) return R4D_NO(RAD_E_STRIDE);
    const long long row    = g.block_size * o.row_bytes;
    const long long blocks = host->shape[0], slots = g.kv->shape[0];
    if (blocks <= 0 || slots <= 0 || row <= 0) return R4D_NO(RAD_E_SHAPE);
    if (host->shape[1] != row || host->stride[0] != row) return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(res) < blocks) return R4D_NO(RAD_E_SHAPE);
    if (sb && r4d_numel(sb) < slots) return R4D_NO(RAD_E_SHAPE);
    const bool chain = r4d_chain_ok(a, g.T, 64);
    return R4D_EMIT(stream,
                    (chain ? r4dchain_kv_store_streamed_i8_row : kv_store_streamed_i8_row_kernel),
                    dim3((uint32_t)g.T), dim3(kv_row_i8_threads()), 0,
                    (const uint16_t*)r4d_addr(g.k), (const uint16_t*)r4d_addr(g.v),
                    (const int32_t*)r4d_addr(g.sm), (uint8_t*)r4d_addr(g.kv),
                    (int32_t*)r4d_addr(res), (uint8_t*)r4d_addr(host),
                    (int32_t*)(sb ? r4d_addr(sb) : 0),
                    (uint32_t)g.block_size, (uint32_t)blocks, (uint32_t)slots, o) == RAD_OK
               ? RAD_OK
               : RAD_E_DEVICE;
}

extern "C" int r4d_rad_silu_mul_split(const RadArgs* a, RadStream s) {
    const RadTensor *gate = r4d_opt(a, 0), *up = r4d_opt(a, 1), *y = r4d_opt(a, 2);
    if (!gate || !up || !y || !gate->data || !up->data || !y->data) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_bf16(gate));
    R4D_NEED(dt_bf16(up));
    R4D_NEED(dt_bf16(y));
    const long long n = r4d_geti_or(a, "n", r4d_dim(y, (int)y->rank - 1));
    if (n <= 0 || n > INT_MAX) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, Mg = 0, Mu = 0;
    const long long y_ld = r4d_rows_pitch(y, n, &M);
    const long long g_ld = r4d_rows_pitch(gate, n, &Mg);
    const long long u_ld = r4d_rows_pitch(up, n, &Mu);
    if (y_ld < 0 || g_ld < 0 || u_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || Mg < M || Mu < M) return R4D_NO(RAD_E_SHAPE);
    const bool chain = r4d_chain_ok(a, M, 1024);
    const bool vec = (n % 8 == 0) && (g_ld % 8 == 0) && (u_ld % 8 == 0) && (y_ld % 8 == 0) &&
                     r4d_aligned(gate->data, 16) && r4d_aligned(up->data, 16) &&
                     r4d_aligned(y->data, 16);
    if (vec) {
        const uint32_t n8 = (uint32_t)(n / 8);
        const uint32_t chunks = (n8 + kThreads - 1u) / kThreads;
        if ((long long)M * chunks > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
        return R4D_EMIT(s, (chain ? silu_mul_split_vec_kernel<r4dchain>
                                  : silu_mul_split_vec_kernel<R4dUnchained>),
                        dim3((uint32_t)M * chunks), dim3(kThreads), 0,
                        (const uint16_t*)gate->data, (const uint16_t*)up->data,
                        (uint16_t*)y->data, n8, (uint32_t)(g_ld / 8),
                        (uint32_t)(u_ld / 8), (uint32_t)(y_ld / 8), chunks);
    }
    const uint32_t chunks = ((uint32_t)n + kSiluPer * kThreads - 1u) / (kSiluPer * kThreads);
    if ((long long)M * chunks > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    return R4D_EMIT(s, (chain ? silu_mul_split_kernel<r4dchain>
                              : silu_mul_split_kernel<R4dUnchained>),
                    dim3((uint32_t)M * chunks), dim3(kThreads), 0,
                    (const uint16_t*)gate->data, (const uint16_t*)up->data,
                    (uint16_t*)y->data, (uint32_t)n, (uint32_t)g_ld,
                    (uint32_t)u_ld, (uint32_t)y_ld, chunks);
}

extern "C" int64_t r4d_rad_logits_gemm_k128_scale_add_topk_scratch(const RadArgs* a) {
    const RadTensor* x = r4d_opt(a, 0);
    const long long n_embd = r4d_geti_or(a, "n_embd", 0);
    const long long n_vocab = r4d_geti_or(a, "n_vocab", 0);
    const long long R = r4d_geti_or(a, "R", 0);
    if (n_embd != 128 || n_vocab <= 0 || R < 1 || R > kLgSatMaxR) return R4D_NO(RAD_E_SHAPE);
    long long M = 0;
    if (x) {
        if (r4d_rows_pitch(x, n_embd, &M) < 0) return R4D_NO(RAD_E_STRIDE);
    } else {
        M = r4d_geti_or(a, "M", 0);
    }
    if (M < 1 || M > 65535) return R4D_NO(RAD_E_SHAPE);
    const int ch = lg_k128_sat_chunk(n_vocab);
    if (!ch) return R4D_NO(RAD_E_SHAPE);
    const int64_t nch = (n_vocab + ch - 1) / ch;
    return M * nch * R * (int64_t)sizeof(unsigned long long);
}

extern "C" int r4d_rad_logits_gemm_k128_scale_add_topk(const RadArgs* a, RadStream s) {
    const RadTensor* x     = r4d_opt(a, 0);
    const RadTensor* w     = r4d_opt(a, 1);
    const RadTensor* sc    = r4d_opt(a, 2);
    const RadTensor* base  = r4d_opt(a, 3);
    const RadTensor* idx   = r4d_opt(a, 4);
    const RadTensor* val   = r4d_opt(a, 5);
    const RadTensor* pairs = r4d_opt(a, 6);
    if (!x || !w || !sc || !base || !idx || !val) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_bf16(x));
    R4D_NEED(dt_bf16(w));
    if (sc->dtype != RAD_F32 && sc->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (base->dtype != RAD_F32 || idx->dtype != RAD_I32 || val->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(w) || !r4d_contig(idx) || !r4d_contig(val)) return R4D_NO(RAD_E_STRIDE);

    const long long n_vocab = r4d_geti_or(a, "n_vocab", r4d_dim(w, 0));
    const long long n_embd  = r4d_geti_or(a, "n_embd", r4d_dim(w, 1));
    const long long R       = r4d_geti_or(a, "R", 0);
    const long long off     = r4d_geti_or(a, "vocab_off", 0);
    if (n_embd != 128 || n_vocab <= 0 || R < 1 || R > kLgSatMaxR || off < 0)
        return R4D_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != n_vocab || w->shape[1] != n_embd)
        return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(sc) < 1) return R4D_NO(RAD_E_SHAPE);

    long long M = 0, Mb = 0;
    const long long x_ld = r4d_rows_pitch(x, n_embd, &M);
    const long long b_ld = r4d_rows_pitch(base, n_vocab, &Mb);
    if (x_ld < 0 || b_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M < 1 || M > 65535 || Mb < M) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(idx) < M * R || r4d_numel(val) < M * R) return R4D_NO(RAD_E_SHAPE);
    if (pairs) {
        if (pairs->dtype != RAD_F32 || !r4d_contig(pairs)) return R4D_NO(RAD_E_STRIDE);
        if (r4d_numel(pairs) < M * R * 2) return R4D_NO(RAD_E_SHAPE);
    }
    if (!r4d_aligned(x->data, 16) || !r4d_aligned(w->data, 16) || (x_ld & 7))
        return R4D_NO(RAD_E_ALIGN);
    if (n_vocab < 1 || n_vocab > INT_MAX || off < 0 || off > INT_MAX - n_vocab)
        return R4D_NO(RAD_E_SHAPE);
    const int ch_w = lg_k128_sat_chunk(n_vocab);
    if (!ch_w) return R4D_NO(RAD_E_SHAPE);
    const uint32_t nch = (uint32_t)((n_vocab + ch_w - 1) / ch_w);
    if ((long long)nch * R > INT_MAX || (long long)M * nch > 0x7fffffffLL)
        return R4D_NO(RAD_E_SHAPE);
    const int64_t need = M * (int64_t)nch * R * (int64_t)sizeof(unsigned long long);
    if (!a->scratch || a->scratch_bytes < need) return R4D_NO(RAD_E_SCRATCH);

    const bool chain = r4d_chain_ok(a, M, 64);
    const bool sc_f32 = sc->dtype == RAD_F32;
    const dim3 g1((unsigned)((long long)M * nch));
    const int rc1 = sc_f32
        ? (chain ? R4D_EMIT(s, (logits_gemm_k128_scale_add_topk_s1_kernel<true, r4dchain>),
                            g1, dim3(kThreads), 0,
                            (const uint16_t*)x->data, (const uint16_t*)w->data, sc->data,
                            (const float*)base->data, (unsigned long long*)a->scratch,
                            (uint32_t)M, (uint32_t)n_vocab, (uint32_t)x_ld, (uint32_t)b_ld,
                            (int)R, nch, (uint32_t)ch_w)
                 : R4D_EMIT(s, (logits_gemm_k128_scale_add_topk_s1_kernel<true, R4dUnchained>),
                            g1, dim3(kThreads), 0,
                            (const uint16_t*)x->data, (const uint16_t*)w->data, sc->data,
                            (const float*)base->data, (unsigned long long*)a->scratch,
                            (uint32_t)M, (uint32_t)n_vocab, (uint32_t)x_ld, (uint32_t)b_ld,
                            (int)R, nch, (uint32_t)ch_w))
        : (chain ? R4D_EMIT(s, (logits_gemm_k128_scale_add_topk_s1_kernel<false, r4dchain>),
                            g1, dim3(kThreads), 0,
                            (const uint16_t*)x->data, (const uint16_t*)w->data, sc->data,
                            (const float*)base->data, (unsigned long long*)a->scratch,
                            (uint32_t)M, (uint32_t)n_vocab, (uint32_t)x_ld, (uint32_t)b_ld,
                            (int)R, nch, (uint32_t)ch_w)
                 : R4D_EMIT(s, (logits_gemm_k128_scale_add_topk_s1_kernel<false, R4dUnchained>),
                            g1, dim3(kThreads), 0,
                            (const uint16_t*)x->data, (const uint16_t*)w->data, sc->data,
                            (const float*)base->data, (unsigned long long*)a->scratch,
                            (uint32_t)M, (uint32_t)n_vocab, (uint32_t)x_ld, (uint32_t)b_ld,
                            (int)R, nch, (uint32_t)ch_w));
    if (rc1 != RAD_OK) return rc1;
    return R4D_EMIT(s, (chain ? logits_gemm_k128_scale_add_topk_s2_kernel<r4dchain>
                              : logits_gemm_k128_scale_add_topk_s2_kernel<R4dUnchained>),
                    dim3((uint32_t)M), dim3(kLgSatWave), 0,
                    (const unsigned long long*)a->scratch,
                    (float*)val->data, (int*)idx->data,
                    (float*)(pairs ? pairs->data : nullptr),
                    (int)off, (int)R, (int)(nch * (uint32_t)R));
}
