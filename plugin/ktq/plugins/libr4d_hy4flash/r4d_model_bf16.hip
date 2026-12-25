// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
/* r4d_model_bf16.hip -- Hy4-flash OOT delta KV/MLA row kernels:
 *   - mla_row_norm_rope_store_bf16 (mla_row_front_kernel)
 *   - hy4_kv_store_i8 ([r4dchain_]kv_store_i8_row)
 *   - hy4_kv_store_streamed_i8 ([r4dchain_]kv_store_streamed_i8_row)
 */

#include "r4d_args.h"
#include "r4d_emit.h"
#include "r4d_common.h"
#include "r4d_rope.h"
#include "r4d_row_i8.h"
#include "rad_yarn.h"
#include "r4d_chain.h"

#include <algorithm>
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
#if defined(__GFX12__) && !defined(R4D_CHAIN_SURVEY_NO_SCALAR)
    if constexpr (CH::on) asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
#endif
    const RopePos rp = rope_pos(p.pos, blockIdx.x, p.plane, p.rscale, p.n_sec);
    const int32_t sl = p.slot[blockIdx.x];
    if (CH::on) r4d_chain_wait();
    __shared__ float lds[kThreads / kWave];
    const uint32_t m = blockIdx.x;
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
    const uint32_t t = blockIdx.x;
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
    r4d_chain_wait();
    kv_store_i8_row_body(k, v, slot, kv, block_size, n_blocks, g);
    r4d_chain_done();
}

__device__ __forceinline__ void kv_store_streamed_i8_row_body(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    const int32_t* __restrict__ res, uint8_t* __restrict__ host, uint32_t block_size,
    uint32_t blocks, uint32_t slots, KvRowI8 g) {
    const uint32_t t = blockIdx.x;
    const int32_t s = slot[t];
    if (s < 0) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    if (blk >= blocks) return;
    const size_t brow = (size_t)block_size * g.row_bytes;
    const size_t o = (size_t)off * g.row_bytes;
    kv_row_i8_store(k, v, t, g, host + (size_t)blk * brow + o);
    const int32_t sl = res[blk];
    if (sl >= 0 && (uint32_t)sl < slots)
        kv_row_i8_store(k, v, t, g, kv + (size_t)sl * brow + o);
}
__global__ __launch_bounds__(kv_row_i8_threads()) void kv_store_streamed_i8_row_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    const int32_t* __restrict__ res, uint8_t* __restrict__ host, uint32_t block_size,
    uint32_t blocks, uint32_t slots, KvRowI8 g) {
    kv_store_streamed_i8_row_body(k, v, slot, kv, res, host, block_size, blocks, slots, g);
}
__global__ __launch_bounds__(kv_row_i8_threads()) void r4dchain_kv_store_streamed_i8_row(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    const int32_t* __restrict__ res, uint8_t* __restrict__ host, uint32_t block_size,
    uint32_t blocks, uint32_t slots, KvRowI8 g) {
    r4d_chain_wait();
    kv_store_streamed_i8_row_body(k, v, slot, kv, res, host, block_size, blocks, slots, g);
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
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && T <= 64;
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
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && g.T <= 64;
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
    if (!res || !host) return R4D_NO(RAD_E_INVAL);
    if (res->dtype != RAD_I32 || !r4d_contig(res)) return R4D_NO(RAD_E_STRIDE);
    if (host->dtype != RAD_U8 || !r4d_contig(host) || host->rank != 2)
        return R4D_NO(RAD_E_STRIDE);
    const long long row    = g.block_size * o.row_bytes;
    const long long blocks = host->shape[0], slots = g.kv->shape[0];
    if (blocks <= 0 || slots <= 0 || row <= 0) return R4D_NO(RAD_E_SHAPE);
    if (host->shape[1] != row || host->stride[0] != row) return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(res) < blocks) return R4D_NO(RAD_E_SHAPE);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && g.T <= 64;
    return R4D_EMIT(stream,
                    (chain ? r4dchain_kv_store_streamed_i8_row : kv_store_streamed_i8_row_kernel),
                    dim3((uint32_t)g.T), dim3(kv_row_i8_threads()), 0,
                    (const uint16_t*)r4d_addr(g.k), (const uint16_t*)r4d_addr(g.v),
                    (const int32_t*)r4d_addr(g.sm), (uint8_t*)r4d_addr(g.kv),
                    (const int32_t*)r4d_addr(res), (uint8_t*)r4d_addr(host),
                    (uint32_t)g.block_size, (uint32_t)blocks, (uint32_t)slots, o) == RAD_OK
               ? RAD_OK
               : RAD_E_DEVICE;
}
