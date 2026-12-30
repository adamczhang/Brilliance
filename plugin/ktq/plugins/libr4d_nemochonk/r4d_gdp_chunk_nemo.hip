// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Derived from StillDeadcode/radiance kernels/libr4d/r4d_gdp.hip (v2.11.0), modified for KTQ.
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_gdp_chunk_nemo.hip: OOT prefill GDP chunk kernel with native decay_lower_bound and GVS=16/8.
 *
 * Splits the chunked WY recurrence into:
 *   1. nemo_gdp_prep_kernel<HN>: parallel across all (block, head) pairs, applies F32
 *      decay_lower_bound clamp directly in-kernel (exact parity with nemo_gdp_update_rsplit,
 *      eliminating separate nemo_gdp_clamp_a launches).
 *   2. nemo_gdp_scan_v16_kernel<HN> (GVS=16, HN in {2,3,4}, V in {32,64,96,128}) and
 *      nemo_gdp_scan_v8_kernel<3> (GVS=8, HN=3, V=64) selected per launch via
 *      RADIANCE_NEMO_GDP_CHUNK_GVS ("8" / "16" / "auto"; default GVS=16, which wins 1.26x..1.59x
 *      over GVS=8 on gfx1201 at H=10 M=2K..8K; "auto" picks GVS=8 for H <= 12, N == 1, V == 64).
 */

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

constexpr int kGkd    = 128;
constexpr int kGvs16  = 16;
constexpr int kGvs8   = 8;
constexpr int kGcl    = 64;
constexpr int kGqr    = 32;
constexpr int kGkp16  = 132;
constexpr int kGwtp16 = 68;
constexpr int kGmaxN  = 4;
constexpr int kGlt    = 2560;

enum {
    CP_Q = 0, CP_K = 1, CP_V = 2, CP_A = 3, CP_B = 4,
    CP_ALOG = 5, CP_DTB = 6, CP_STATE = 7, CP_IDX = 8, CP_CU = 9,
    CP_INIT = 10, CP_O = 11,
};

typedef __bf16 v8bf __attribute__((ext_vector_type(8)));

#define LDSOPAQUE(x) asm("" : "+v"(x))

__device__ __forceinline__ v8bf fragO(const char* sb, unsigned off) {
    const uint2* pw = (const uint2*)(sb + off);
    union { uint2 w[2]; v8bf f; } u;
    u.w[0] = pw[0];
    u.w[1] = pw[2];
    return u.f;
}

__device__ __forceinline__ v8f mma(v8bf a, v8bf b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ float softplus20(float x) {
    if (x > 20.0f) return x;
    return x > 0.0f ? x + log1pf(expf(-x)) : log1pf(expf(x));
}

__device__ __forceinline__ float gdp_sigmoidf(float x) {
    const float e = ex2(-x * 1.4426950408889634074f);
    const float d = 1.0f + e;
    const float r = __builtin_amdgcn_rcpf(d);
    return r == 0.0f ? 0.0f : r * __builtin_fmaf(-d, r, 2.0f);
}

template <int HN>
__device__ __forceinline__ int divn_c(int x) {
    if constexpr (HN == 3) return (int)(__umulhi((unsigned)x, 0xAAAAAAABu) >> 1);
    else if constexpr (HN == 2) return x >> 1;
    else return x >> 2;
}

/* log(1 + exp(x)) in some 20 instructions without a branch: log(1 + e) = 2 atanh(e / (2 + e)) for e = exp(-|x|) <= 1, as good for the smallest e as for 1. The library's log1pf takes 160, one after the other, twice for
 * either sign. */
__device__ __forceinline__ float gdp_prep_softplus(float x) {
    const float e = ex2(fabsf(x) * -1.4426950408889634074f), t = e * __builtin_amdgcn_rcpf(2.0f + e), z = t * t;
    float p = __builtin_fmaf(z, 0x1.3b13b2p-4f, 0x1.745d18p-4f);      /* 1/13, 1/11 .. 1/3: the next term is below 2^-26 of the sum */
    p = __builtin_fmaf(z, p, 0x1.c71c72p-4f);
    p = __builtin_fmaf(z, p, 0x1.24924ap-3f);
    p = __builtin_fmaf(z, p, 0x1.99999ap-3f);
    p = __builtin_fmaf(z, p, 0x1.555556p-2f);
    return fmaxf(x, 0.0f) + 2.0f * __builtin_fmaf(t * z, p, t);
}
/* The decay prefix of a block, exactly, as integers: a token's g in units of 2^-40 of a power of two, so that a sum is an add with carry and needs neither f64 (a slow pipe) nor a sum of two floats with its corrections.
 * The first wave did this alone while seven waited. g is at most 0; below -2^17 every power it goes into is 0 already, and 22 tokens stay within the 64 bits. */
__device__ __forceinline__ long long gdp_prep_fix(float g) {
    const float x = fmaxf(g, -90000.0f), p = x * 1.4426950408889634074f;
    const float e = __builtin_fmaf(x, 1.925963033500011e-08f, __builtin_fmaf(x, 1.4426950408889634074f, -p));
    const float q = p * 256.0f, f = __builtin_floorf(q);
    const float r = fminf(((q - f) + e * 256.0f) * 4294967296.0f, 4294967040.0f);      /* q - f is exact */
    return (long long)((unsigned long long)(unsigned)(int)f << 32 | (unsigned)r);
}
template <int CTRL>
__device__ __forceinline__ long long gdp_prep_shr_add(long long x) {
    const unsigned lo = (unsigned)__builtin_amdgcn_update_dpp(0, (int)(unsigned)x, CTRL, 0xF, 0xF, true), hi = (unsigned)__builtin_amdgcn_update_dpp(0, (int)(x >> 32), CTRL, 0xF, 0xF, true);
    return x + (long long)((unsigned long long)hi << 32 | lo);
}
__device__ __forceinline__ long long gdp_prep_prefix(long long x, int lane) {
    x = gdp_prep_shr_add<0x111>(x);
    x = gdp_prep_shr_add<0x112>(x);
    x = gdp_prep_shr_add<0x114>(x);
    x = gdp_prep_shr_add<0x118>(x);
    const unsigned lo = (unsigned)__builtin_amdgcn_readlane((int)(unsigned)x, 15), hi = (unsigned)__builtin_amdgcn_readlane((int)(x >> 32), 15);
    return lane >= 16 ? x + (long long)((unsigned long long)hi << 32 | lo) : x;
}
/* back to a power of two as h + l */
__device__ __forceinline__ void gdp_prep_float(long long v, float& h, float& l) {
    const int a = (int)(v >> 32);
    const float f = (float)a;
    h = f * 0.00390625f;
    l = ((float)(a - (int)f) + (float)(unsigned)v * 2.3283064365386963e-10f) * 0.00390625f;
}

struct NemoGdpChunkArgs {
    const uint16_t *q, *k, *v, *a, *b;
    const float *alog, *dtb;
    float* state;
    const int* sidx;
    const int *cu, *init;
    uint16_t* o;
    int qp, kp, vp, ap, bp, op;
    int ss0, ss1, slots;
    int is0, is1, iw;
    int H, V, n, N;
    float scale, eps;
    int o_aligned;
    float decay_lb;
    int has_decay_lb;
    int _pad;
};
static_assert((sizeof(NemoGdpChunkArgs) % 8u) == 0u,
              "NemoGdpChunkArgs must have zero tail padding for replay memcmp");

struct GdpScr {
    uint16_t* tw;
    uint16_t* pt;
    float2* fac;
    float* eq;
    int S, T;
};
static_assert((sizeof(GdpScr) % 8u) == 0u,
              "GdpScr must have zero tail padding for replay memcmp");

struct GdpScrLayout {
    long long tw, pt, fac, eq, total;
};

GdpScrLayout gdp_scr_layout(long long H, long long T, long long n) {
    auto al = [](long long b) { return (b + 255LL) & ~255LL; };
    const long long S = T * n;
    GdpScrLayout L{};
    L.tw    = 0;
    L.pt    = L.tw + al(H * S * kGcl * 4LL);
    L.fac   = L.pt + al(H * T * kGcl * 4LL);
    L.eq    = L.fac + al(H * S * 8LL);
    L.total = L.eq + al(H * T * 4LL);
    return L;
}

/* Packed Tw block offsets in LDS (8-byte aligned pitches 20/36/52/68 shorts). */
enum {
    kTwB0  = 0,
    kTwB1  = 320,
    kTwB2  = 896,
    kTwB3  = 1728,
    kTwTot = 2816,
};

__device__ __forceinline__ void split2_u32(float a, float b, uint32_t& ph, uint32_t& pl) {
    const uint32_t ha = bf16_hi_rne(a), hb = bf16_hi_rne(b);
    const uint32_t la = bf16_hi_rne(a - bf16w_hi(ha)), lb = bf16_hi_rne(b - bf16w_hi(hb));
    ph = bf16_pack_hi(ha, hb);
    pl = bf16_pack_hi(la, lb);
}

__device__ __forceinline__ void split8(const float* v, uint16_t* h, uint16_t* l) {
    uint32_t h0, h1, h2, h3, l0, l1, l2, l3;
    split2_u32(v[0], v[1], h0, l0);
    split2_u32(v[2], v[3], h1, l1);
    split2_u32(v[4], v[5], h2, l2);
    split2_u32(v[6], v[7], h3, l3);
    *(r4d_u32x4*)h = r4d_u32x4{ h0, h1, h2, h3 };
    *(r4d_u32x4*)l = r4d_u32x4{ l0, l1, l2, l3 };
}

__device__ __forceinline__ void split8_v8f(v8f v, uint16_t* h, uint16_t* l) {
    uint32_t h0, h1, h2, h3, l0, l1, l2, l3;
    split2_u32(v[0], v[1], h0, l0);
    split2_u32(v[2], v[3], h1, l1);
    split2_u32(v[4], v[5], h2, l2);
    split2_u32(v[6], v[7], h3, l3);
    *(r4d_u32x4*)h = r4d_u32x4{ h0, h1, h2, h3 };
    *(r4d_u32x4*)l = r4d_u32x4{ l0, l1, l2, l3 };
}

__device__ __forceinline__ void st_u4_u2(uint16_t* dst, r4d_u32x4 v) {
    *(uint2*)dst       = make_uint2(v[0], v[1]);
    *(uint2*)(dst + 4) = make_uint2(v[2], v[3]);
}

__device__ __forceinline__ void split8_v8f_u2(v8f v, uint16_t* h, uint16_t* l) {
    uint32_t h0, h1, h2, h3, l0, l1, l2, l3;
    split2_u32(v[0], v[1], h0, l0);
    split2_u32(v[2], v[3], h1, l1);
    split2_u32(v[4], v[5], h2, l2);
    split2_u32(v[6], v[7], h3, l3);
    *(uint2*)h       = make_uint2(h0, h1);
    *(uint2*)(h + 4) = make_uint2(h2, h3);
    *(uint2*)l       = make_uint2(l0, l1);
    *(uint2*)(l + 4) = make_uint2(l2, l3);
}

__device__ __forceinline__ unsigned lds_row_off(const char* sbase, const uint16_t* buf,
                                                int pitch, int row0, int lane) {
    return (unsigned)((const char*)buf - sbase) +
           (unsigned)(((row0 + (lane & 15)) * pitch + 4 * (lane >> 4)) * 2);
}

__device__ __forceinline__ v8bf fragTO_b32(const char* sb, unsigned off, unsigned pitch_b,
                                           bool odd) {
    const uint32_t d0 = *(const uint32_t*)(sb + off + 0u * pitch_b);
    const uint32_t d1 = *(const uint32_t*)(sb + off + 1u * pitch_b);
    const uint32_t d2 = *(const uint32_t*)(sb + off + 2u * pitch_b);
    const uint32_t d3 = *(const uint32_t*)(sb + off + 3u * pitch_b);
    const uint32_t a0 = __builtin_amdgcn_perm(d1, d0, 0x05040100u);
    const uint32_t b0 = __builtin_amdgcn_perm(d1, d0, 0x07060302u);
    const uint32_t a1 = __builtin_amdgcn_perm(d3, d2, 0x05040100u);
    const uint32_t b1 = __builtin_amdgcn_perm(d3, d2, 0x07060302u);
    const uint32_t s0 = odd ? a0 : b0;
    const uint32_t s1 = odd ? a1 : b1;
    const uint32_t r0 = r4d_xor_lane_u32<1>(s0);
    const uint32_t r1 = r4d_xor_lane_u32<1>(s1);
    const r4d_u32x4 w = {
        odd ? r0 : a0,
        odd ? r1 : a1,
        odd ? b0 : r0,
        odd ? b1 : r1,
    };
    return __builtin_bit_cast(v8bf, w);
}

template <int KSTEPS>
__device__ __forceinline__ void gdp_mma_pair_k(
    const char* sbase, unsigned oAh, unsigned oAl, unsigned oBh, unsigned oBl,
    v8f& a0, v8f& a1, v8f& a2) {
    LDSOPAQUE(oAh); LDSOPAQUE(oAl); LDSOPAQUE(oBh); LDSOPAQUE(oBl);
    sched_barrier();
#pragma unroll
    for (int ks = 0; ks < KSTEPS; ++ks) {
        const unsigned ko = (unsigned)(ks * 32);
        const v8bf ah = fragO(sbase, oAh + ko);
        const v8bf al = fragO(sbase, oAl + ko);
        const v8bf bh = fragO(sbase, oBh + ko);
        const v8bf bl = fragO(sbase, oBl + ko);
        a0 = mma(ah, bh, a0);
        a1 = mma(ah, bl, a1);
        a2 = mma(al, bh, a2);
    }
    if constexpr (KSTEPS == 4) {
        __builtin_amdgcn_sched_group_barrier(0x100, 8, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 6, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 8, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 6, 0);
    } else if constexpr (KSTEPS == 3) {
        __builtin_amdgcn_sched_group_barrier(0x100, 8, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 6, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 3, 0);
    } else if constexpr (KSTEPS == 2) {
        __builtin_amdgcn_sched_group_barrier(0x100, 8, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 6, 0);
    } else {
        __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 3, 0);
    }
    sched_barrier();
}

template <int HN>
__device__ __forceinline__ void gdp_fetch_tw_pt(
    const uint16_t* twb, const uint16_t* ptb,
    int Lc, int nq, int tid, int pm1_row,
    r4d_u32x4& pm0, r4d_u32x4& pm1, r4d_u32x4& pm2, r4d_u32x4& pm3) {
    const r4d_u32x4 z4 = { 0u, 0u, 0u, 0u };
    pm0 = (48 + (tid >> 4)) < Lc ? *(const r4d_u32x4*)(twb + 3072 + tid * 8) : z4;
    pm1 = pm1_row < Lc ? *(const r4d_u32x4*)(twb + tid * 8) : z4;
    pm2 = z4;
    pm3 = z4;
    if (tid < 128) {
        pm2 = (32 + (tid >> 3)) < Lc ? *(const r4d_u32x4*)(twb + 2048 + tid * 8) : z4;
    } else if constexpr (HN == 2) {
        const int u = tid - 128, rq = u >> 3;
        pm2 = rq < nq ? *(const r4d_u32x4*)(ptb + u * 8) : z4;
    } else if constexpr (HN == 3) {
        const int u = tid - 128;
        if (u < 64) {
            const int rq = u >> 2, pq = u & 3;
            pm2 = rq < nq ? *(const r4d_u32x4*)(ptb + rq * 96 + pq * 8) : z4;
        } else {
            const int rq = (u - 64) >> 2, pq = u & 3;
            pm2 = rq < nq ? *(const r4d_u32x4*)(ptb + rq * 96 + 48 + pq * 8) : z4;
        }
    }
    if constexpr (HN == 2) {
        const int rq = tid >> 4;
        pm3 = (16 + rq) < nq ? *(const r4d_u32x4*)(ptb + 1024 + tid * 8) : z4;
    } else if constexpr (HN == 3) {
        if (tid < 64) {
            const int rq = tid >> 2, pq = tid & 3;
            const int off = pq < 2 ? 32 + pq * 8 : 80 + (pq - 2) * 8;
            pm3 = rq < nq ? *(const r4d_u32x4*)(ptb + rq * 96 + off) : z4;
        } else if (tid < 160) {
            const int v = tid - 64, rq = v >> 4;
            pm3 = (16 + rq) < nq ? *(const r4d_u32x4*)(ptb + 1536 + v * 8) : z4;
        }
    } else {
        const int rq = tid >> 4;
        pm3 = rq < nq ? *(const r4d_u32x4*)(ptb + tid * 8) : z4;
    }
}

template <int HN, int KPT0P>
__device__ __forceinline__ void gdp_stage_tw_pt(
    uint16_t* twh, uint16_t* twl,
    uint16_t (*pt0h)[KPT0P], uint16_t (*pt0l)[KPT0P],
    uint16_t (*pt1h)[kGwtp16], uint16_t (*pt1l)[kGwtp16],
    int tid, r4d_u32x4 pm0, r4d_u32x4 pm1, r4d_u32x4 pm2, r4d_u32x4 pm3) {
    {
        const int r3 = tid >> 4, p3 = tid & 15;
        uint16_t* d0 = p3 < 8 ? &twh[kTwB3 + r3 * 68 + p3 * 8]
                              : &twl[kTwB3 + r3 * 68 + (p3 - 8) * 8];
        st_u4_u2(d0, pm0);
    }
    if (tid < 64) {
        const int r0 = tid >> 2, p0 = tid & 3;
        uint16_t* d1 = p0 < 2 ? &twh[kTwB0 + r0 * 20 + p0 * 8]
                              : &twl[kTwB0 + r0 * 20 + (p0 - 2) * 8];
        st_u4_u2(d1, pm1);
    } else if (tid < 192) {
        const int u = tid - 64, r1 = u >> 3, p1 = u & 7;
        uint16_t* d1 = p1 < 4 ? &twh[kTwB1 + r1 * 36 + p1 * 8]
                              : &twl[kTwB1 + r1 * 36 + (p1 - 4) * 8];
        st_u4_u2(d1, pm1);
    } else {
        const int u = tid - 192, r2 = u >> 2, p2 = u & 3;
        st_u4_u2(&twh[kTwB2 + r2 * 52 + p2 * 8], pm1);
    }
    if (tid < 128) {
        const int r2 = tid >> 3, p2 = tid & 7;
        uint16_t* d2 = p2 < 2 ? &twh[kTwB2 + r2 * 52 + 32 + p2 * 8]
                              : &twl[kTwB2 + r2 * 52 + (p2 - 2) * 8];
        st_u4_u2(d2, pm2);
    } else if constexpr (HN == 2) {
        const int u = tid - 128, rq = u >> 3, pq = u & 7;
        uint16_t* d2 = pq < 4 ? &pt0h[rq][pq * 8] : &pt0l[rq][(pq - 4) * 8];
        st_u4_u2(d2, pm2);
    } else if constexpr (HN == 3) {
        const int u = tid - 128;
        if (u < 64) st_u4_u2(&pt0h[u >> 2][(u & 3) * 8], pm2);
        else        st_u4_u2(&pt0l[(u - 64) >> 2][(u & 3) * 8], pm2);
    }
    if constexpr (HN == 2) {
        const int rq = tid >> 4, pq = tid & 15;
        uint16_t* d3 = pq < 8 ? &pt1h[rq][pq * 8] : &pt1l[rq][(pq - 8) * 8];
        st_u4_u2(d3, pm3);
    } else if constexpr (HN == 3) {
        if (tid < 64) {
            const int rq = tid >> 2, pq = tid & 3;
            uint16_t* d3 = pq < 2 ? &pt0h[rq][32 + pq * 8]
                                  : &pt0l[rq][32 + (pq - 2) * 8];
            st_u4_u2(d3, pm3);
        } else if (tid < 160) {
            const int v = tid - 64, rq = v >> 4, pq = v & 15;
            uint16_t* d3 = pq < 8 ? &pt1h[rq][pq * 8] : &pt1l[rq][(pq - 8) * 8];
            st_u4_u2(d3, pm3);
        }
    } else {
        const int rq = tid >> 4, pq = tid & 15;
        uint16_t* d3 = pq < 8 ? &pt0h[rq][pq * 8] : &pt0l[rq][(pq - 8) * 8];
        st_u4_u2(d3, pm3);
    }
}

__device__ __forceinline__ int lt_idx(int i, int j) {
    const int b = i >> 4;
    return 16 * (b + 1) * (8 * b + (i & 15)) + j;
}

/* eight floats of LDS in two loads */
struct GdpPrep8 { float v[8]; };
__device__ __forceinline__ GdpPrep8 gdp_prep_ld8(const float* p) {
    const float4 a = *(const float4*)p, b = *(const float4*)(p + 4);
    return { { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w } };
}

struct alignas(16) PrepSmem {
    union {
        struct {
            uint16_t kr[kGcl][kGkp16];
            uint16_t qr[kGqr][kGkp16];
        } in;
        struct {
            float t[kGlt];
            float a[kGlt];
            float y[32][40];
        } out;
        struct {
            uint16_t th[kGcl][kGwtp16], tl[kGcl][kGwtp16];
            uint16_t ph[kGqr][kGwtp16], pl[kGqr][kGwtp16];
        } pr;
    } u;
    float gh[kGcl], gl[kGcl], eg[kGcl], wsc[kGcl], r[kGcl], beta[kGcl];
    float rq[kGqr];
    int qstep[kGqr], qtok[kGqr];
};

template <int HN>
__device__ __forceinline__ void nemo_gdp_prep_body(PrepSmem& sm, const int xb, const int h, const int tid, const NemoGdpChunkArgs& g, const GdpScr& sc) {
    constexpr int kPt0K    = (HN == 2) ? 2 : (HN == 3) ? 3 : 4;
    constexpr int kMaxPmTi = (HN == 4) ? 14 : 18;
    constexpr double kLog2E = 1.442695040888963407359924681001892137;
    const char* const sbase = (const char*)&sm;
    const int w = tid >> 5, lane = tid & 31, lo = lane & 15, hi = lane >> 4;

    int s = -1, kb = 0;
    if (g.N == 1) {
        const int len = g.cu[1] - g.cu[0];
        const int nb  = len > 0 ? (len * HN + kGcl - 1) / kGcl : 0;
        if (xb < nb) { s = 0; kb = xb; }
    } else {
        int base = 0;
        for (int s0 = 0; s0 < g.N; s0 += 32) {
            const int si = s0 + lane;
            int nb = 0;
            if (si < g.N) {
                const int len = g.cu[si + 1] - g.cu[si];
                nb = len > 0 ? (len * HN + kGcl - 1) / kGcl : 0;
            }
            int inc = nb;
#pragma unroll
            for (int m = 1; m < 32; m <<= 1) {
                const int y = __shfl_up(inc, m, 32);
                if (lane >= m) inc += y;
            }
            const int tot = __shfl(inc, 31, 32);
            if (xb < base + tot) {
                const unsigned long long bal = __ballot(base + inc > xb);
                const int l  = __ffsll((long long)bal) - 1;
                const int il = __shfl(inc, l, 32), nl = __shfl(nb, l, 32);
                s  = s0 + l;
                kb = xb - (base + il - nl);
                break;
            }
            base += tot;
        }
    }
    if (s < 0) return;

    const int b0 = g.cu[s], e0 = g.cu[s + 1];
    const int steps = (e0 - b0) * HN, c0 = kb * kGcl;
    const int Lc = steps - c0 < kGcl ? steps - c0 : kGcl;
    const int64_t srow = (int64_t)h * sc.S + (int64_t)b0 * HN + c0;
    const float neg_ea = -expf(g.alog[h]), dtb = g.dtb[h];

    const int krow0 = tid >> 3, kpart = tid & 7, qrow = tid >> 3, qpart = tid & 7;
    const int c0_div = divn_c<HN>(c0);
    const int qbase  = HN - 1 - (c0 - c0_div * HN);
    const int qi_    = qbase + qrow * HN;
    const r4d_u32x4 zero = { 0u, 0u, 0u, 0u };
    r4d_u32x4 pk[4], pq[2] = { zero, zero };
    unsigned pl0 = 0u, pl1 = 0u;
#pragma unroll
    for (int c = 0; c < 4; ++c) pk[c] = zero;
    if constexpr (HN == 2) {
        const int64_t kp = g.kp;
        const uint16_t* kb_p =
            g.k + (int64_t)(b0 + (c0 >> 1) + (krow0 >> 1)) * kp + (int64_t)(h * 2 + (krow0 & 1)) * kGkd + kpart * 8;
        if (krow0 < Lc) {
            pk[0] = *(const r4d_u32x4*)kb_p;
            pk[1] = *(const r4d_u32x4*)(kb_p + 64);
        }
        if (krow0 + 32 < Lc) {
            const uint16_t* kb1 = kb_p + 16 * kp;
            pk[2] = *(const r4d_u32x4*)kb1;
            pk[3] = *(const r4d_u32x4*)(kb1 + 64);
        }
    } else if constexpr (HN == 4) {
        const int64_t kp = g.kp;
        const uint16_t* kb_p =
            g.k + (int64_t)(b0 + (c0 >> 2) + (krow0 >> 2)) * kp + (int64_t)(h * 4 + (krow0 & 3)) * kGkd + kpart * 8;
        if (krow0 < Lc) {
            pk[0] = *(const r4d_u32x4*)kb_p;
            pk[1] = *(const r4d_u32x4*)(kb_p + 64);
        }
        if (krow0 + 32 < Lc) {
            const uint16_t* kb1 = kb_p + 8 * kp;
            pk[2] = *(const r4d_u32x4*)kb1;
            pk[3] = *(const r4d_u32x4*)(kb1 + 64);
        }
    } else {
        const int st0 = c0 + krow0, tq0 = divn_c<3>(st0), j0 = st0 - tq0 * 3;
        if (krow0 < Lc) {
            const uint16_t* kp0 =
                g.k + (int64_t)(b0 + tq0) * g.kp + (int64_t)(h * 3 + j0) * kGkd + kpart * 8;
            pk[0] = *(const r4d_u32x4*)kp0;
            pk[1] = *(const r4d_u32x4*)(kp0 + 64);
        }
        if (krow0 + 32 < Lc) {
            const int tq1 = tq0 + 10 + (j0 >= 1), j1 = (j0 == 0) ? 2 : (j0 - 1);
            const uint16_t* kp1 =
                g.k + (int64_t)(b0 + tq1) * g.kp + (int64_t)(h * 3 + j1) * kGkd + kpart * 8;
            pk[2] = *(const r4d_u32x4*)kp1;
            pk[3] = *(const r4d_u32x4*)(kp1 + 64);
        }
    }
    if ((HN < 4 || qrow < 16) && qi_ < Lc) {
        const uint16_t* qp = g.q + (int64_t)(b0 + c0_div + qrow) * g.qp + (int64_t)h * kGkd + qpart * 8;
        pq[0] = *(const r4d_u32x4*)qp;
        pq[1] = *(const r4d_u32x4*)(qp + 64);
    }
    if (w < 2) {
        const int i0 = 2 * lane;
        if constexpr (HN == 2) {
            const int tok = b0 + c0_div + lane;
            if (w == 0) {
                if (i0 < Lc) pl0 = ldg_u16(g.a + (int64_t)tok * g.ap + h);
            } else {
                if (i0 < Lc)     pl0 = ldg_u16(g.b + (int64_t)tok * g.bp + h * 2);
                if (i0 + 1 < Lc) pl1 = ldg_u16(g.b + (int64_t)tok * g.bp + h * 2 + 1);
            }
        } else if constexpr (HN == 4) {
            const int tok = b0 + c0_div + (lane >> 1);
            if (w == 0) {
                if (i0 < Lc && (lane & 1) == 0) pl0 = ldg_u16(g.a + (int64_t)tok * g.ap + h);
            } else {
                const int j0 = (lane & 1) * 2;
                if (i0 < Lc)     pl0 = ldg_u16(g.b + (int64_t)tok * g.bp + h * 4 + j0);
                if (i0 + 1 < Lc) pl1 = ldg_u16(g.b + (int64_t)tok * g.bp + h * 4 + j0 + 1);
            }
        } else {
            if (i0 < Lc) {
                const int st = c0 + i0, tq = divn_c<3>(st), j = st - tq * 3;
                if (w == 1)      pl0 = ldg_u16(g.b + (int64_t)(b0 + tq) * g.bp + h * 3 + j);
                else if (j == 0) pl0 = ldg_u16(g.a + (int64_t)(b0 + tq) * g.ap + h);
            }
            if (i0 + 1 < Lc) {
                const int st = c0 + i0 + 1, tq = divn_c<3>(st), j = st - tq * 3;
                if (w == 1)      pl1 = ldg_u16(g.b + (int64_t)(b0 + tq) * g.bp + h * 3 + j);
                else if (j == 0) pl1 = ldg_u16(g.a + (int64_t)(b0 + tq) * g.ap + h);
            }
        }
    }

    {
        auto norm_store_k = [&](int row, r4d_u32x4 v0, r4d_u32x4 v1) __attribute__((always_inline)) {
            float ss = 0.f;
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const uint32_t w0 = v0[z], w1 = v1[z];
                const float a0 = bf16w_lo(w0), a1 = bf16w_hi(w0);
                const float b0_ = bf16w_lo(w1), b1 = bf16w_hi(w1);
                ss += (a0 * a0 + a1 * a1) + (b0_ * b0_ + b1 * b1);
            }
            st_u4_u2(&sm.u.in.kr[row][kpart * 8], v0);
            st_u4_u2(&sm.u.in.kr[row][64 + kpart * 8], v1);
            ss = r4d_xor_sum<8>(ss);
            if (kpart == 0) sm.r[row] = row < Lc ? rsqrtf(ss + g.eps) : 0.f;
        };
        norm_store_k(krow0, pk[0], pk[1]);
        norm_store_k(krow0 + 32, pk[2], pk[3]);
    }
    {
        const int i = qi_;
        const bool ok = (HN < 4 || qrow < 16) && i < Lc;
        float ss = 0.f;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const uint32_t wv = pq[c][z];
                const float x0 = bf16w_lo(wv), x1 = bf16w_hi(wv);
                ss += x0 * x0 + x1 * x1;
            }
            if (HN < 4 || qrow < 16) st_u4_u2(&sm.u.in.qr[qrow][64 * c + qpart * 8], pq[c]);
        }
        ss = r4d_xor_sum<8>(ss);
        if (qpart == 0) {
            sm.rq[qrow]    = ok ? g.scale * rsqrtf(ss + g.eps) : 0.f;
            sm.qstep[qrow] = ok ? i : -1;
            sm.qtok[qrow]  = ok ? b0 + c0_div + qrow : 0;
        }
    }

    if (w == 0) {
        const int i0 = 2 * lane, i1 = i0 + 1;
        if constexpr (HN == 2 || HN == 4) {
            const bool has_g0 = (HN == 2) ? (i0 < Lc) : (i0 < Lc && (lane & 1) == 0);
            float g0 = has_g0 ? neg_ea * softplus20(bf16w_lo(pl0) + dtb) : 0.f;
            if (has_g0 && g.has_decay_lb && g0 < g.decay_lb) g0 = g.decay_lb;
            double inc = (double)g0;
#pragma unroll
            for (int m = 1; m < 32; m <<= 1) {
                const double y = __shfl_up(inc, m, 32);
                if (lane >= m) inc += y;
            }
            const double G0 = inc * kLog2E;
            const float h0f = (float)G0, l0f = (float)(G0 - (double)h0f), e0f = ex2(h0f);
            sm.gh[i0] = h0f; sm.gh[i1] = h0f;
            sm.gl[i0] = l0f; sm.gl[i1] = l0f;
            sm.eg[i0] = e0f; sm.eg[i1] = e0f;
        } else {
            const int st0 = c0 + i0, st1 = c0 + i1;
            const bool has_g0 = (i0 < Lc && st0 - divn_c<3>(st0) * 3 == 0);
            const bool has_g1 = (i1 < Lc && st1 - divn_c<3>(st1) * 3 == 0);
            float g0 = has_g0 ? neg_ea * gdp_prep_softplus(bf16w_lo(pl0) + dtb) : 0.f;
            float g1 = has_g1 ? neg_ea * gdp_prep_softplus(bf16w_lo(pl1) + dtb) : 0.f;
            if (has_g0 && g.has_decay_lb && g0 < g.decay_lb) g0 = g.decay_lb;
            if (has_g1 && g.has_decay_lb && g1 < g.decay_lb) g1 = g.decay_lb;
            const long long v0 = gdp_prep_fix(g0), pair = v0 + gdp_prep_fix(g1), inc = gdp_prep_prefix(pair, lane);
            float h0f, h1f, l0f, l1f;
            gdp_prep_float(inc - pair + v0, h0f, l0f);
            gdp_prep_float(inc, h1f, l1f);
            sm.gh[i0] = h0f;
            sm.gh[i1] = h1f;
            sm.gl[i0] = l0f;
            sm.gl[i1] = l1f;
            sm.eg[i0] = ex2(h0f + l0f);
            sm.eg[i1] = ex2(h1f + l1f);
        }
    } else if (w == 1) {
        const int i0 = 2 * lane, i1 = i0 + 1;
        sm.beta[i0] = i0 < Lc ? gdp_sigmoidf(bf16w_lo(pl0)) : 0.f;
        sm.beta[i1] = i1 < Lc ? gdp_sigmoidf(bf16w_lo(pl1)) : 0.f;
    }
    lds_barrier();

    if (w == 7) {
        const float lh = sm.gh[kGcl - 1], ll = sm.gl[kGcl - 1];
#pragma unroll
        for (int z = 0; z < 2; ++z) {
            const int i = 2 * lane + z;
            sm.wsc[i] = ex2((lh - sm.gh[i]) + (ll - sm.gl[i])) * sm.r[i];
        }
    }
    v8f gt0 = {}, gt1 = {}, gt2 = {};      /* three names, no array: that became one tuple of 32 registers, of which 8 never held a value */
    auto gram = [&](int ti, v8f& gt) __attribute__((always_inline)) {
        if (ti >= kMaxPmTi) return;
        unsigned oA, oB;
        if (ti < 10) {
            const int amt = ti < 1 ? 0 : ti < 3 ? 1 : ti < 6 ? 2 : 3;
            const int ant = ti - (amt * (amt + 1)) / 2;
            oA = lds_row_off(sbase, &sm.u.in.kr[0][0], kGkp16, amt * 16, lane);
            oB = lds_row_off(sbase, &sm.u.in.kr[0][0], kGkp16, ant * 16, lane);
        } else {
            const int mq = (ti - 10) >> 2, ant = (ti - 10) & 3;
            oA = lds_row_off(sbase, &sm.u.in.kr[0][0], kGkp16, ant * 16, lane);
            oB = lds_row_off(sbase, &sm.u.in.qr[0][0], kGkp16, mq * 16, lane);
        }
        LDSOPAQUE(oA); LDSOPAQUE(oB);
        sched_barrier();
#pragma unroll
        for (int ks = 0; ks < kGkd / 16; ++ks) {
            const unsigned ko = (unsigned)(ks * 32);
            gt = mma(fragO(sbase, oA + ko), fragO(sbase, oB + ko), gt);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);
            __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);
        }
        sched_barrier();
    };
    gram(w, gt0);
    gram(w + 8, gt1);
    gram((w == 2 || w == 3) ? (14 + w) : 99, gt2);
    lds_barrier();

    auto weigh = [&](int ti, const v8f& gt) __attribute__((always_inline)) {
        if (ti >= 10) return;
        const int amt = ti < 1 ? 0 : ti < 3 ? 1 : ti < 6 ? 2 : 3;
        const int ant = ti - (amt * (amt + 1)) / 2;
        const int j = ant * 16 + lo;
        const float ghj = sm.gh[j], glj = sm.gl[j], rj = sm.r[j];
        const int i0 = amt * 16 + 8 * hi;
        const GdpPrep8 bi = gdp_prep_ld8(&sm.beta[i0]), ri = gdp_prep_ld8(&sm.r[i0]), ghi = gdp_prep_ld8(&sm.gh[i0]), gli = gdp_prep_ld8(&sm.gl[i0]);
#pragma unroll
        for (int r = 0; r < 8; ++r)      /* without a branch: a place on or above the diagonal is written too, and never read */
            sm.u.out.a[lt_idx(i0 + r, j)] = bi.v[r] * (ri.v[r] * rj * gt[r]) * ex2((ghi.v[r] - ghj) + (gli.v[r] - glj));
    };
    weigh(w, gt0);
    weigh(w + 8, gt1);
    lds_barrier();

    if (tid < kGcl) {
        const int bb = tid >> 4, cl = tid & 15;
        float Rb[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) Rb[r] = r == cl ? 1.f : 0.f;
#pragma unroll
        for (int rr = 1; rr < 16; ++rr) {
            float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
            for (int q4 = 0; q4 * 4 < rr; ++q4) {
                const float4 a = *(const float4*)&sm.u.out.a[lt_idx(16 * bb + rr, 16 * bb + 4 * q4)];
                if (4 * q4 + 0 < rr) p0 = __builtin_fmaf(a.x, Rb[4 * q4 + 0], p0);
                if (4 * q4 + 1 < rr) p1 = __builtin_fmaf(a.y, Rb[4 * q4 + 1], p1);
                if (4 * q4 + 2 < rr) p2 = __builtin_fmaf(a.z, Rb[4 * q4 + 2], p2);
                if (4 * q4 + 3 < rr) p3 = __builtin_fmaf(a.w, Rb[4 * q4 + 3], p3);
            }
            Rb[rr] = Rb[rr] - ((p0 + p1) + (p2 + p3));
        }
#pragma unroll
        for (int r = 0; r < 16; ++r) sm.u.out.t[lt_idx(16 * bb + r, 16 * bb + cl)] = Rb[r];
    } else {
        auto scale_pm = [&](int ti, v8f& gv) __attribute__((always_inline)) {
            const int mq = (ti - 10) >> 2, ant = (ti - 10) & 3;
            const int qi = mq * 16 + lo;
            const int sq = sm.qstep[qi];
            const float rqi = sm.rq[qi];
            const float ghq = sq >= 0 ? sm.gh[sq] : 0.f;
            const float glq = sq >= 0 ? sm.gl[sq] : 0.f;
            const int k0 = ant * 16 + 8 * hi;
            const GdpPrep8 rk = gdp_prep_ld8(&sm.r[k0]), ghk = gdp_prep_ld8(&sm.gh[k0]), glk = gdp_prep_ld8(&sm.gl[k0]);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float pv2 = rqi * rk.v[r] * gv[r] * ex2((ghq - ghk.v[r]) + (glq - glk.v[r]));
                gv[r] = k0 + r <= sq ? pv2 : 0.f;      /* sq = -1: no such query */
            }
        };
        const int ti1 = w + 8;
        if (ti1 < kMaxPmTi) scale_pm(ti1, gt1);
        if constexpr (HN < 4) {
            if (w == 2 || w == 3) scale_pm(14 + w, gt2);
        }
        if (tid >= 128 && tid < 128 + kGcl) {
            const int fi = tid - 128;
            if (fi < Lc) sc.fac[srow + fi] = make_float2(sm.eg[fi] * sm.r[fi], sm.eg[kGcl - 1]);
        } else if (tid >= 192 && tid < 192 + kGqr) {
            const int qi = tid - 192, sq = sm.qstep[qi];
            if (sq >= 0) sc.eq[(int64_t)h * sc.T + sm.qtok[qi]] = ex2(sm.gh[sq] + sm.gl[sq]) * sm.rq[qi];
        }
    }
    lds_barrier();

    /* 32-merge. */
    {
        const int blk = w >> 2, bj = 2 * blk, bi = bj + 1, c = lo;
        const int r0 = ((w & 3) << 2) | (hi << 1);
        float y[2] = { 0.f, 0.f };
#pragma unroll
        for (int k = 0; k < 16; k += 4) {
            const int kk = 16 * bj + k;
            const float t0 = sm.u.out.t[lt_idx(kk, 16 * bj + c)],     t1 = sm.u.out.t[lt_idx(kk + 1, 16 * bj + c)];
            const float t2 = sm.u.out.t[lt_idx(kk + 2, 16 * bj + c)], t3 = sm.u.out.t[lt_idx(kk + 3, 16 * bj + c)];
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const float4 av = *(const float4*)&sm.u.out.a[lt_idx(16 * bi + r0 + rr, kk)];
                y[rr] = __builtin_fmaf(av.x, t0, y[rr]);
                y[rr] = __builtin_fmaf(av.y, t1, y[rr]);
                y[rr] = __builtin_fmaf(av.z, t2, y[rr]);
                y[rr] = __builtin_fmaf(av.w, t3, y[rr]);
            }
        }
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) sm.u.out.y[blk * 16 + r0 + rr][c] = y[rr];
        lds_barrier();
        float o[2] = { 0.f, 0.f };
#pragma unroll
        for (int m = 0; m < 16; m += 4) {
            const float y0 = sm.u.out.y[blk * 16 + m][c],     y1 = sm.u.out.y[blk * 16 + m + 1][c];
            const float y2 = sm.u.out.y[blk * 16 + m + 2][c], y3 = sm.u.out.y[blk * 16 + m + 3][c];
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const float4 dv = *(const float4*)&sm.u.out.t[lt_idx(16 * bi + r0 + rr, 16 * bi + m)];
                o[rr] = __builtin_fmaf(dv.x, y0, o[rr]);
                o[rr] = __builtin_fmaf(dv.y, y1, o[rr]);
                o[rr] = __builtin_fmaf(dv.z, y2, o[rr]);
                o[rr] = __builtin_fmaf(dv.w, y3, o[rr]);
            }
        }
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) sm.u.out.t[lt_idx(16 * bi + r0 + rr, 16 * bj + c)] = -o[rr];
        lds_barrier();
    }

    /* 64-merge. */
    {
        const int c = lo, r0 = (w << 2) | (hi << 1);
        float y0[2] = { 0.f, 0.f }, y1[2] = { 0.f, 0.f };
#pragma unroll
        for (int k = 0; k < 16; k += 4) {
            const float t0 = sm.u.out.t[lt_idx(k, c)],     t1 = sm.u.out.t[lt_idx(k + 1, c)];
            const float t2 = sm.u.out.t[lt_idx(k + 2, c)], t3 = sm.u.out.t[lt_idx(k + 3, c)];
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const float4 av = *(const float4*)&sm.u.out.a[lt_idx(32 + r0 + rr, k)];
                y0[rr] = __builtin_fmaf(av.x, t0, y0[rr]);
                y0[rr] = __builtin_fmaf(av.y, t1, y0[rr]);
                y0[rr] = __builtin_fmaf(av.z, t2, y0[rr]);
                y0[rr] = __builtin_fmaf(av.w, t3, y0[rr]);
            }
        }
#pragma unroll
        for (int k = 16; k < 32; k += 4) {
            const float t00 = sm.u.out.t[lt_idx(k, c)],      t01 = sm.u.out.t[lt_idx(k + 1, c)];
            const float t02 = sm.u.out.t[lt_idx(k + 2, c)],  t03 = sm.u.out.t[lt_idx(k + 3, c)];
            const float t10 = sm.u.out.t[lt_idx(k, 16 + c)], t11 = sm.u.out.t[lt_idx(k + 1, 16 + c)];
            const float t12 = sm.u.out.t[lt_idx(k + 2, 16 + c)], t13 = sm.u.out.t[lt_idx(k + 3, 16 + c)];
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const float4 av = *(const float4*)&sm.u.out.a[lt_idx(32 + r0 + rr, k)];
                y0[rr] = __builtin_fmaf(av.x, t00, y0[rr]);
                y0[rr] = __builtin_fmaf(av.y, t01, y0[rr]);
                y0[rr] = __builtin_fmaf(av.z, t02, y0[rr]);
                y0[rr] = __builtin_fmaf(av.w, t03, y0[rr]);
                y1[rr] = __builtin_fmaf(av.x, t10, y1[rr]);
                y1[rr] = __builtin_fmaf(av.y, t11, y1[rr]);
                y1[rr] = __builtin_fmaf(av.z, t12, y1[rr]);
                y1[rr] = __builtin_fmaf(av.w, t13, y1[rr]);
            }
        }
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            sm.u.out.y[r0 + rr][c]      = y0[rr];
            sm.u.out.y[r0 + rr][16 + c] = y1[rr];
        }
        lds_barrier();
        const int r2 = (w << 1) | hi, r3 = 16 + r2;
        float o20 = 0.f, o21 = 0.f, o30 = 0.f, o31 = 0.f;
#pragma unroll
        for (int m = 0; m < 16; m += 4) {
            const float y00 = sm.u.out.y[m][c],      y01 = sm.u.out.y[m + 1][c];
            const float y02 = sm.u.out.y[m + 2][c],  y03 = sm.u.out.y[m + 3][c];
            const float y10 = sm.u.out.y[m][16 + c], y11 = sm.u.out.y[m + 1][16 + c];
            const float y12 = sm.u.out.y[m + 2][16 + c], y13 = sm.u.out.y[m + 3][16 + c];
            const float4 d2 = *(const float4*)&sm.u.out.t[lt_idx(32 + r2, 32 + m)];
            o20 = __builtin_fmaf(d2.x, y00, o20); o20 = __builtin_fmaf(d2.y, y01, o20);
            o20 = __builtin_fmaf(d2.z, y02, o20); o20 = __builtin_fmaf(d2.w, y03, o20);
            o21 = __builtin_fmaf(d2.x, y10, o21); o21 = __builtin_fmaf(d2.y, y11, o21);
            o21 = __builtin_fmaf(d2.z, y12, o21); o21 = __builtin_fmaf(d2.w, y13, o21);
            const float4 d3 = *(const float4*)&sm.u.out.t[lt_idx(32 + r3, 32 + m)];
            o30 = __builtin_fmaf(d3.x, y00, o30); o30 = __builtin_fmaf(d3.y, y01, o30);
            o30 = __builtin_fmaf(d3.z, y02, o30); o30 = __builtin_fmaf(d3.w, y03, o30);
            o31 = __builtin_fmaf(d3.x, y10, o31); o31 = __builtin_fmaf(d3.y, y11, o31);
            o31 = __builtin_fmaf(d3.z, y12, o31); o31 = __builtin_fmaf(d3.w, y13, o31);
        }
#pragma unroll
        for (int m = 16; m < 32; m += 4) {
            const float y00 = sm.u.out.y[m][c],      y01 = sm.u.out.y[m + 1][c];
            const float y02 = sm.u.out.y[m + 2][c],  y03 = sm.u.out.y[m + 3][c];
            const float y10 = sm.u.out.y[m][16 + c], y11 = sm.u.out.y[m + 1][16 + c];
            const float y12 = sm.u.out.y[m + 2][16 + c], y13 = sm.u.out.y[m + 3][16 + c];
            const float4 d3 = *(const float4*)&sm.u.out.t[lt_idx(32 + r3, 32 + m)];
            o30 = __builtin_fmaf(d3.x, y00, o30); o30 = __builtin_fmaf(d3.y, y01, o30);
            o30 = __builtin_fmaf(d3.z, y02, o30); o30 = __builtin_fmaf(d3.w, y03, o30);
            o31 = __builtin_fmaf(d3.x, y10, o31); o31 = __builtin_fmaf(d3.y, y11, o31);
            o31 = __builtin_fmaf(d3.z, y12, o31); o31 = __builtin_fmaf(d3.w, y13, o31);
        }
        sm.u.out.t[lt_idx(32 + r2, c)]      = -o20;
        sm.u.out.t[lt_idx(32 + r2, 16 + c)] = -o21;
        sm.u.out.t[lt_idx(32 + r3, c)]      = -o30;
        sm.u.out.t[lt_idx(32 + r3, 16 + c)] = -o31;
        lds_barrier();
    }

    /* Pack Tw lower triangle to scratch and stage T^T + Pm for Pt = Pm T. */
    {
        uint16_t* twb = sc.tw + srow * 128;
        const int i = tid >> 2, j0 = (tid & 3) * 16;
        const int blk = i >> 4, r = i & 15;
        const int nw = 16 * (blk + 1);
        const bool inl = j0 < nw;
        float tv[16];
        if (inl) {
#pragma unroll
            for (int c = 0; c < 16; c += 4) {
                const float4 x = *(const float4*)&sm.u.out.t[lt_idx(i, j0 + c)];
                tv[c] = x.x; tv[c + 1] = x.y; tv[c + 2] = x.z; tv[c + 3] = x.w;
            }
            if (i < Lc) {
                const float ws = sm.wsc[i];
                uint16_t *dh, *dl;
                if (blk == 0) {
                    dh = twb + r * 32;
                    dl = dh + 16;
                } else if (blk == 1) {
                    dh = twb + 512 + r * 64 + j0;
                    dl = dh + 32;
                } else if (blk == 2) {
                    dh = j0 < 32 ? (twb + 1536 + r * 32 + j0) : (twb + 2048 + r * 64);
                    dl = twb + 2048 + r * 64 + 16 + j0;
                } else {
                    dh = twb + 3072 + r * 128 + j0;
                    dl = dh + 64;
                }
                float v0[8];
#pragma unroll
                for (int c = 0; c < 8; ++c) v0[c] = ws * tv[c] * sm.beta[j0 + c];
                split8(v0, dh, dl);
#pragma unroll
                for (int c = 0; c < 8; ++c) v0[c] = ws * tv[8 + c] * sm.beta[j0 + 8 + c];
                split8(v0, dh + 8, dl + 8);
            }
        }
        lds_barrier();
        if (inl) {
            uint32_t hp[16], lp[16];
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const uint32_t hv = bf16_hi_rne(tv[c]), lv = bf16_hi_rne(tv[c] - bf16w_hi(hv));
                hp[c] = bf16_pack_hi(hv, r4d_xor_lane_u32<4>(hv));
                lp[c] = bf16_pack_hi(lv, r4d_xor_lane_u32<4>(lv));
            }
            if ((i & 1) == 0)
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    *(uint32_t*)&sm.u.pr.th[j0 + c][i] = hp[c];
                    *(uint32_t*)&sm.u.pr.tl[j0 + c][i] = lp[c];
                }
        }
    }
    if (w >= 2) {
        auto stage_pm = [&](int ti, v8f gv) __attribute__((always_inline)) {
            const int mq = (ti - 10) >> 2, ant = (ti - 10) & 3;
            const int qi = mq * 16 + lo, k0 = ant * 16 + 8 * hi;
            split8_v8f_u2(gv, &sm.u.pr.ph[qi][k0], &sm.u.pr.pl[qi][k0]);
        };
        const int ti1 = w + 8;
        if (ti1 < kMaxPmTi) stage_pm(ti1, gt1);
        if constexpr (HN < 4) {
            if (w == 2 || w == 3) stage_pm(14 + w, gt2);
        }
    }
    lds_barrier();

    {
        const int mq = w >> 2;
        const int nt = mq == 0 ? (3 - (w & 3)) : (w & 3);
        const bool active_tile = (mq == 0) ? (nt < kPt0K) : (HN < 4);
        if (active_tile) {
            const int nq = Lc > qbase ? divn_c<HN>(Lc - 1 - qbase) + 1 : 0;      /* tokens that end in the block; the last one of this tile's 16 */
            const int max_qs = nq > 16 * mq ? qbase + (min(nq, 16 * mq + 16) - 1) * HN : -1;
            if (max_qs >= 0) {
                const int max_ks = max_qs >> 4;
                v8f a0 = {}, a1 = {}, a2 = {};
                if (nt <= max_ks) {
                    unsigned oAh = lds_row_off(sbase, &sm.u.pr.th[0][0], kGwtp16, nt * 16, lane);
                    unsigned oAl = lds_row_off(sbase, &sm.u.pr.tl[0][0], kGwtp16, nt * 16, lane);
                    unsigned oBh = lds_row_off(sbase, &sm.u.pr.ph[0][0], kGwtp16, mq * 16, lane);
                    unsigned oBl = lds_row_off(sbase, &sm.u.pr.pl[0][0], kGwtp16, mq * 16, lane);
                    const unsigned k0b = (unsigned)(nt * 32);
                    const int nks = max_ks - nt + 1;
                    if (nks == 4)
                        gdp_mma_pair_k<4>(sbase, oAh + k0b, oAl + k0b, oBh + k0b, oBl + k0b, a0, a1, a2);
                    else if (nks == 3)
                        gdp_mma_pair_k<3>(sbase, oAh + k0b, oAl + k0b, oBh + k0b, oBl + k0b, a0, a1, a2);
                    else if (nks == 2)
                        gdp_mma_pair_k<2>(sbase, oAh + k0b, oAl + k0b, oBh + k0b, oBl + k0b, a0, a1, a2);
                    else
                        gdp_mma_pair_k<1>(sbase, oAh + k0b, oAl + k0b, oBh + k0b, oBl + k0b, a0, a1, a2);
                }
                const v8f acc = a0 + (a1 + a2);
                const int qi = mq * 16 + lo;
                if (sm.qstep[qi] >= 0) {
                    const int j0 = nt * 16 + 8 * hi;
                    const float4 bt0 = *(const float4*)&sm.beta[j0];
                    const float4 bt1 = *(const float4*)&sm.beta[j0 + 4];
                    v8f v;
                    v[0] = acc[0] * bt0.x; v[1] = acc[1] * bt0.y; v[2] = acc[2] * bt0.z; v[3] = acc[3] * bt0.w;
                    v[4] = acc[4] * bt1.x; v[5] = acc[5] * bt1.y; v[6] = acc[6] * bt1.z; v[7] = acc[7] * bt1.w;
                    uint16_t* ptb = sc.pt + ((int64_t)h * sc.T + b0 + c0_div) * 128;
                    uint16_t *dh, *dl;
                    if (mq == 0) {
                        if constexpr (HN == 2) {
                            dh = ptb + lo * 64 + j0;
                            dl = dh + 32;
                        } else if constexpr (HN == 3) {
                            dh = ptb + lo * 96 + j0;
                            dl = dh + 48;
                        } else {
                            dh = ptb + lo * 128 + j0;
                            dl = dh + 64;
                        }
                    } else {
                        if constexpr (HN == 2) {
                            dh = ptb + 1024 + lo * 128 + j0;
                        } else {
                            dh = ptb + 1536 + lo * 128 + j0;
                        }
                        dl = dh + 64;
                    }
                    split8_v8f(v, dh, dl);
                }
            }
        }
    }
}

template <int HN>
__global__ __launch_bounds__(256)
void nemo_gdp_prep_kernel(NemoGdpChunkArgs g, GdpScr sc) {
    __shared__ PrepSmem sm;
    const int lin = (int)__builtin_amdgcn_readfirstlane(blockIdx.x);
    const int by  = lin % g.H;
    const int bx  = lin / g.H;
    nemo_gdp_prep_body<HN>(sm, bx, by, (int)threadIdx.x, g, sc);
}

template <int HN>
struct alignas(16) ScanSmem16;

template <>
struct alignas(16) ScanSmem16<2> {
    static constexpr bool kFourBar = true;
    static constexpr int  kPt0K    = 2;
    static constexpr int  kPt0P    = 36;
    static constexpr int  kPt1R    = 16;
    static constexpr int  kQhRows  = 32;
    using Pt0Row = uint16_t[kPt0P];
    using WtRow  = uint16_t[kGwtp16];
    uint16_t kr[kGcl][kGkp16];
    union {
        struct {
            uint16_t hi[kGvs16][kGkp16], lo[kGvs16][kGkp16], qr[kGqr][kGkp16];
            float egr[kGcl], egq[kGqr], egl, pad_;
        } p1;
        struct {
            uint16_t uhi[kGvs16][kGwtp16], ulo[kGvs16][kGwtp16];
        } u;
    } y;
    struct {
        uint16_t twh[kTwTot], twl[kTwTot];
        uint16_t pt0h[16][kPt0P], pt0l[16][kPt0P];
        uint16_t pt1h[kPt1R][kGwtp16], pt1l[kPt1R][kGwtp16];
    } tw;
    uint16_t xh[kGvs16][kGwtp16], xl[kGvs16][kGwtp16];
    float qh_tmp[kQhRows][18];
    __device__ __forceinline__ uint16_t* twh() { return tw.twh; }
    __device__ __forceinline__ uint16_t* twl() { return tw.twl; }
    __device__ __forceinline__ Pt0Row*   pt0h() { return tw.pt0h; }
    __device__ __forceinline__ Pt0Row*   pt0l() { return tw.pt0l; }
    __device__ __forceinline__ WtRow*    pt1h() { return tw.pt1h; }
    __device__ __forceinline__ WtRow*    pt1l() { return tw.pt1l; }
    __device__ __forceinline__ WtRow*    uhi()  { return y.u.uhi; }
    __device__ __forceinline__ WtRow*    ulo()  { return y.u.ulo; }
};

template <int HN>
struct alignas(16) ScanSmem16 {
    static constexpr bool kFourBar = false;
    static constexpr int  kPt0K    = (HN == 3) ? 3 : 4;
    static constexpr int  kPt0P    = kPt0K * 16 + 4;
    static constexpr int  kPt1R    = (HN == 3) ? 6 : 1;
    static constexpr int  kQhRows  = (HN == 3) ? 22 : 16;
    using Pt0Row = uint16_t[kPt0P];
    using WtRow  = uint16_t[kGwtp16];
    uint16_t kr[kGcl][kGkp16];
    union {
        struct {
            uint16_t hi[kGvs16][kGkp16], lo[kGvs16][kGkp16], qr[kGqr][kGkp16];
            float egr[kGcl], egq[kGqr], egl, pad_;
        } p1;
        struct {
            uint16_t twh[kTwTot], twl[kTwTot];
            uint16_t pt0h[16][kPt0P], pt0l[16][kPt0P];
            uint16_t pt1h[kPt1R][kGwtp16], pt1l[kPt1R][kGwtp16];
            uint16_t uhi[kGvs16][kGwtp16], ulo[kGvs16][kGwtp16];
        } p2;
    } y;
    uint16_t xh[kGvs16][kGwtp16], xl[kGvs16][kGwtp16];
    float qh_tmp[kQhRows][18];
    __device__ __forceinline__ uint16_t* twh() { return y.p2.twh; }
    __device__ __forceinline__ uint16_t* twl() { return y.p2.twl; }
    __device__ __forceinline__ Pt0Row*   pt0h() { return y.p2.pt0h; }
    __device__ __forceinline__ Pt0Row*   pt0l() { return y.p2.pt0l; }
    __device__ __forceinline__ WtRow*    pt1h() { return y.p2.pt1h; }
    __device__ __forceinline__ WtRow*    pt1l() { return y.p2.pt1l; }
    __device__ __forceinline__ WtRow*    uhi()  { return y.p2.uhi; }
    __device__ __forceinline__ WtRow*    ulo()  { return y.p2.ulo; }
};
static_assert(sizeof(ScanSmem16<2>) <= 65536, "ScanSmem16<2> must fit two WGs per 128 KB WGP");
static_assert(sizeof(ScanSmem16<3>) <= 43520, "ScanSmem16<3> must fit three WGs per 128 KB WGP");
static_assert(sizeof(ScanSmem16<4>) <= 43520, "ScanSmem16<4> must fit three WGs per 128 KB WGP");

template <int HN>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
void nemo_gdp_scan_v16_kernel(NemoGdpChunkArgs g, GdpScr sc) {
    extern __shared__ __align__(16) unsigned char sm_raw[];
    auto& sm = *reinterpret_cast<ScanSmem16<HN>*>(sm_raw);
    constexpr bool kFourBar = ScanSmem16<HN>::kFourBar;
    constexpr int  kPt0K    = ScanSmem16<HN>::kPt0K;
    constexpr int  kPt0P    = ScanSmem16<HN>::kPt0P;
    constexpr int  kQhRows  = ScanSmem16<HN>::kQhRows;
    constexpr int  kMaxQ    = (kGcl + HN - 1) / HN;
    const char* const sbase = (const char*)&sm;
    const int lin = (int)__builtin_amdgcn_readfirstlane(blockIdx.x);
    const int nsl = g.V / kGvs16;
    const int h   = lin % g.H;
    const int rem = lin / g.H;
    const int sl  = rem % nsl;
    const int s   = rem / nsl;
    const int tid = (int)threadIdx.x, w = tid >> 5, lane = tid & 31, lo = lane & 15, hi = lane >> 4;
    const int b0 = g.cu[s], e0 = g.cu[s + 1];
    if (e0 <= b0 || g.iw < 1) return;
    const int slot = g.sidx[(int64_t)s * g.is0];
    if (slot < 0) {
        for (int idx = tid; idx < (e0 - b0) * kGvs16; idx += 256)
            g.o[(int64_t)(b0 + idx / kGvs16) * g.op + (int64_t)h * g.V + sl * kGvs16 + idx % kGvs16] = 0;
        return;
    }
    if (slot >= g.slots) return;
    const bool warm = !g.init || g.init[s] != 0;
    const int64_t sbase_st = (int64_t)slot * g.ss0 + (int64_t)h * g.ss1;

    v8f St;
    {
        const int e = sl * kGvs16 + lo, d0 = w * 16 + 8 * hi;
        if (warm) {
            const float* sp = g.state + sbase_st + (int64_t)e * kGkd + d0;
            const float4 a = *(const float4*)sp, b = *(const float4*)(sp + 4);
            St[0] = a.x; St[1] = a.y; St[2] = a.z; St[3] = a.w;
            St[4] = b.x; St[5] = b.y; St[6] = b.z; St[7] = b.w;
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) St[r] = 0.f;
        }
    }

    const int steps = (e0 - b0) * HN;
    const int64_t srow0 = (int64_t)h * sc.S + (int64_t)b0 * HN;
    const r4d_u32x4 z4 = { 0u, 0u, 0u, 0u };
    r4d_u32x4 pk0 = z4, pk1 = z4, pk2 = z4, pk3 = z4;
    r4d_u32x4 pq0 = z4, pq1 = z4;
    r4d_u32x4 pm0 = z4, pm1 = z4, pm2 = z4, pm3 = z4;
    r4d_u32x4 pv0 = z4, pv1 = z4;
    float pe = 0.f;
    const int kr0 = tid >> 4, kpart = tid & 15, qrow = tid >> 3, qpart = tid & 7;
    const int pm1_row = tid < 64 ? (tid >> 2)
                                 : tid < 192 ? (16 + ((tid - 64) >> 3)) : (32 + ((tid - 192) >> 2));
    auto fetch = [&](int c0) __attribute__((always_inline)) {
        const int Lc     = steps - c0 < kGcl ? steps - c0 : kGcl;
        const int c0_div = divn_c<HN>(c0);
        const int qbase  = HN - 1 - (c0 - c0_div * HN);
        const int qtok0  = b0 + c0_div;
        const int nq     = divn_c<HN>(Lc - 1 - qbase) + 1;
        if constexpr (HN == 2) {
            const int64_t kp = g.kp;
            const uint16_t* kb =
                g.k + (int64_t)(b0 + (c0 >> 1) + (kr0 >> 1)) * kp + (int64_t)(h * 2 + (kr0 & 1)) * kGkd + kpart * 8;
            pk0 = (kr0 + 0  < Lc) ? *(const r4d_u32x4*)(kb)           : z4;
            pk1 = (kr0 + 16 < Lc) ? *(const r4d_u32x4*)(kb +  8 * kp) : z4;
            pk2 = (kr0 + 32 < Lc) ? *(const r4d_u32x4*)(kb + 16 * kp) : z4;
            pk3 = (kr0 + 48 < Lc) ? *(const r4d_u32x4*)(kb + 24 * kp) : z4;
        } else if constexpr (HN == 4) {
            const int64_t kp = g.kp;
            const uint16_t* kb =
                g.k + (int64_t)(b0 + (c0 >> 2) + (kr0 >> 2)) * kp + (int64_t)(h * 4 + (kr0 & 3)) * kGkd + kpart * 8;
            pk0 = (kr0 + 0  < Lc) ? *(const r4d_u32x4*)(kb)           : z4;
            pk1 = (kr0 + 16 < Lc) ? *(const r4d_u32x4*)(kb +  4 * kp) : z4;
            pk2 = (kr0 + 32 < Lc) ? *(const r4d_u32x4*)(kb +  8 * kp) : z4;
            pk3 = (kr0 + 48 < Lc) ? *(const r4d_u32x4*)(kb + 12 * kp) : z4;
        } else {
            auto load_k = [&](int row) __attribute__((always_inline)) -> r4d_u32x4 {
                if (row >= Lc) return z4;
                const int st = c0 + row, tq = divn_c<3>(st);
                const uint16_t* kp =
                    g.k + (int64_t)(b0 + tq) * g.kp + (int64_t)(h * 3 + (st - tq * 3)) * kGkd + kpart * 8;
                return *(const r4d_u32x4*)kp;
            };
            pk0 = load_k(kr0 + 0);
            pk1 = load_k(kr0 + 16);
            pk2 = load_k(kr0 + 32);
            pk3 = load_k(kr0 + 48);
        }
        pq0 = pq1 = z4;
        if (qrow < kMaxQ && qrow < nq) {
            const uint16_t* qp = g.q + (int64_t)(qtok0 + qrow) * g.qp + (int64_t)h * kGkd + qpart * 8;
            pq0 = *(const r4d_u32x4*)qp;
            pq1 = *(const r4d_u32x4*)(qp + 64);
        }
        if (w < 4) {
            const int i0 = w * 16 + 8 * hi, st0 = c0 + i0;
            const int64_t vp = g.vp;
            if constexpr (HN == 2) {
                const uint16_t* vb =
                    g.v + (int64_t)(b0 + (st0 >> 1)) * vp + (int64_t)h * 2 * g.V + sl * kGvs16 + lo;
                pv0[0] = (i0 + 0 < Lc) ? ldg_u16(vb) : 0u;
                pv0[1] = (i0 + 1 < Lc) ? ldg_u16(vb + g.V) : 0u;
                pv0[2] = (i0 + 2 < Lc) ? ldg_u16(vb + vp) : 0u;
                pv0[3] = (i0 + 3 < Lc) ? ldg_u16(vb + vp + g.V) : 0u;
                const uint16_t* vb2 = vb + 2 * vp;
                pv1[0] = (i0 + 4 < Lc) ? ldg_u16(vb2) : 0u;
                pv1[1] = (i0 + 5 < Lc) ? ldg_u16(vb2 + g.V) : 0u;
                pv1[2] = (i0 + 6 < Lc) ? ldg_u16(vb2 + vp) : 0u;
                pv1[3] = (i0 + 7 < Lc) ? ldg_u16(vb2 + vp + g.V) : 0u;
            } else if constexpr (HN == 4) {
                const uint16_t* vb =
                    g.v + (int64_t)(b0 + (st0 >> 2)) * vp + (int64_t)h * 4 * g.V + sl * kGvs16 + lo;
                pv0[0] = (i0 + 0 < Lc) ? ldg_u16(vb + 0 * g.V) : 0u;
                pv0[1] = (i0 + 1 < Lc) ? ldg_u16(vb + 1 * g.V) : 0u;
                pv0[2] = (i0 + 2 < Lc) ? ldg_u16(vb + 2 * g.V) : 0u;
                pv0[3] = (i0 + 3 < Lc) ? ldg_u16(vb + 3 * g.V) : 0u;
                const uint16_t* vb1 = vb + vp;
                pv1[0] = (i0 + 4 < Lc) ? ldg_u16(vb1 + 0 * g.V) : 0u;
                pv1[1] = (i0 + 5 < Lc) ? ldg_u16(vb1 + 1 * g.V) : 0u;
                pv1[2] = (i0 + 6 < Lc) ? ldg_u16(vb1 + 2 * g.V) : 0u;
                pv1[3] = (i0 + 7 < Lc) ? ldg_u16(vb1 + 3 * g.V) : 0u;
            } else {
                const int tq0 = divn_c<3>(st0);
                int j = st0 - tq0 * 3;
                const uint16_t* vb =
                    g.v + (int64_t)(b0 + tq0) * vp + (int64_t)h * 3 * g.V + sl * kGvs16 + lo;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    pv0[r] = i0 + r < Lc ? ldg_u16(vb + j * g.V) : 0u;
                    if (++j == 3) { j = 0; vb += vp; }
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    pv1[r] = i0 + 4 + r < Lc ? ldg_u16(vb + j * g.V) : 0u;
                    if (++j == 3) { j = 0; vb += vp; }
                }
            }
        }
        pe = 0.f;
        if (tid < kGcl) {
            if (tid < Lc) pe = sc.fac[srow0 + c0 + tid].x;
        } else if (tid < kGcl + kMaxQ) {
            const int qi = tid - kGcl;
            if (qi < nq) pe = sc.eq[(int64_t)h * sc.T + qtok0 + qi];
        } else if (tid == kGcl + kGqr) {
            pe = sc.fac[srow0 + c0].y;
        }
    };
    auto fetch_tw_pt = [&](int c0) __attribute__((always_inline)) {
        const int Lc     = steps - c0 < kGcl ? steps - c0 : kGcl;
        const int c0_div = divn_c<HN>(c0);
        const int qbase  = HN - 1 - (c0 - c0_div * HN);
        const int qtok0  = b0 + c0_div;
        const int nq     = divn_c<HN>(Lc - 1 - qbase) + 1;
        const uint16_t* twb = sc.tw + (srow0 + c0) * 128;
        const uint16_t* ptb = sc.pt + ((int64_t)h * sc.T + qtok0) * 128;
        gdp_fetch_tw_pt<HN>(twb, ptb, Lc, nq, tid, pm1_row, pm0, pm1, pm2, pm3);
    };
    fetch(0);
    fetch_tw_pt(0);

    for (int c0 = 0; c0 < steps; c0 += kGcl) {
        {
            const int d0 = w * 16 + 8 * hi;
            split8_v8f_u2(St, &sm.y.p1.hi[lo][d0], &sm.y.p1.lo[lo][d0]);
        }
        st_u4_u2(&sm.kr[kr0 + 0 ][kpart * 8], pk0);
        st_u4_u2(&sm.kr[kr0 + 16][kpart * 8], pk1);
        st_u4_u2(&sm.kr[kr0 + 32][kpart * 8], pk2);
        st_u4_u2(&sm.kr[kr0 + 48][kpart * 8], pk3);
        if (HN < 4 || qrow < 16) {
            st_u4_u2(&sm.y.p1.qr[qrow][0 + qpart * 8], pq0);
            st_u4_u2(&sm.y.p1.qr[qrow][64 + qpart * 8], pq1);
        }
        if (tid < kGcl)            sm.y.p1.egr[tid]        = pe;
        else if (tid < kGcl + kGqr) sm.y.p1.egq[tid - kGcl] = pe;
        else if (tid == kGcl + kGqr) sm.y.p1.egl             = pe;
        if constexpr (kFourBar) {
            gdp_stage_tw_pt<HN, kPt0P>(sm.twh(), sm.twl(), sm.pt0h(), sm.pt0l(),
                                       sm.pt1h(), sm.pt1l(), tid, pm0, pm1, pm2, pm3);
        }
        const r4d_u32x4 vc0 = pv0, vc1 = pv1;
        lds_barrier();
        if (c0 + kGcl < steps) fetch(c0 + kGcl);
        const float el = __builtin_bit_cast(
            float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, sm.y.p1.egl)));

        /* Phase 1: R -> x^T (w 0-3) || split-K q.H0 (w 4-7). */
        v8f qh = {};
        if (w < 4) {
            unsigned oA  = lds_row_off(sbase, &sm.kr[0][0], kGkp16, w * 16, lane);
            unsigned oBh = lds_row_off(sbase, &sm.y.p1.hi[0][0], kGkp16, 0, lane);
            unsigned oBl = lds_row_off(sbase, &sm.y.p1.lo[0][0], kGkp16, 0, lane);
            LDSOPAQUE(oA); LDSOPAQUE(oBh); LDSOPAQUE(oBl);
            v8f acc = {}, acl = {};
            sched_barrier();
#pragma unroll
            for (int ks = 0; ks < kGkd / 16; ++ks) {
                const unsigned ko = (unsigned)(ks * 32);
                const v8bf a = fragO(sbase, oA + ko);
                acc = mma(a, fragO(sbase, oBh + ko), acc);
                acl = mma(a, fragO(sbase, oBl + ko), acl);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                __builtin_amdgcn_sched_group_barrier(0x100, 6, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
            }
            sched_barrier();
            acc += acl;
            const int i0 = w * 16 + 8 * hi;
            v8f xv;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                xv[r]     = bf16w_lo(vc0[r]) - sm.y.p1.egr[i0 + r] * acc[r];
                xv[4 + r] = bf16w_lo(vc1[r]) - sm.y.p1.egr[i0 + 4 + r] * acc[4 + r];
            }
            split8_v8f_u2(xv, &sm.xh[lo][i0], &sm.xl[lo][i0]);
        } else if (HN < 4 || (w == 4 || w == 6)) {
            const int qt = w & 1;
            const int khalf = (w >= 6) ? 1 : 0;
            const unsigned kbase_b = (unsigned)(khalf * 4 * 32);
            unsigned oAh = lds_row_off(sbase, &sm.y.p1.hi[0][0], kGkp16, 0, lane) + kbase_b;
            unsigned oAl = lds_row_off(sbase, &sm.y.p1.lo[0][0], kGkp16, 0, lane) + kbase_b;
            unsigned oB  = lds_row_off(sbase, &sm.y.p1.qr[0][0], kGkp16, qt * 16, lane) + kbase_b;
            LDSOPAQUE(oAh); LDSOPAQUE(oAl); LDSOPAQUE(oB);
            v8f acc = {}, acl = {};
            sched_barrier();
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const unsigned ko = (unsigned)(ks * 32);
                const v8bf b = fragO(sbase, oB + ko);
                acc = mma(fragO(sbase, oAh + ko), b, acc);
                acl = mma(fragO(sbase, oAl + ko), b, acl);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                __builtin_amdgcn_sched_group_barrier(0x100, 6, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
            }
            sched_barrier();
            acc += acl;
            const int qi = qt * 16 + lo;
            const float eq = sm.y.p1.egq[qi];
#pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] *= eq;
            if (khalf == 0) {
                qh = acc;
            } else if (qi < kQhRows) {
                float* dst = &sm.qh_tmp[qi][8 * hi];
                *(float2*)(dst + 0) = make_float2(acc[0], acc[1]);
                *(float2*)(dst + 2) = make_float2(acc[2], acc[3]);
                *(float2*)(dst + 4) = make_float2(acc[4], acc[5]);
                *(float2*)(dst + 6) = make_float2(acc[6], acc[7]);
            }
        }
        lds_barrier();
        if constexpr (!kFourBar) {
            gdp_stage_tw_pt<HN, kPt0P>(sm.twh(), sm.twl(), sm.pt0h(), sm.pt0l(),
                                       sm.pt1h(), sm.pt1l(), tid, pm0, pm1, pm2, pm3);
            lds_barrier();
        }
        if (c0 + kGcl < steps) fetch_tw_pt(c0 + kGcl);

        /* Phase 2: Tw x -> U'^T || Pt x -> o. */
        const int tw_mi =
            (HN == 2) ? (w == 6 ? 0 : w == 0 ? 1 : w == 2 ? 2 : w == 3 ? 3 : -1)
          : (HN == 3) ? (w == 0 ? 0 : w == 6 ? 1 : w == 2 ? 2 : w == 3 ? 3 : -1)
                      : (w == 5 ? 0 : w == 1 ? 1 : w == 2 ? 2 : w == 3 ? 3 : -1);
        if (tw_mi >= 0) {
            const int tw_off   = tw_mi == 0 ? kTwB0 : tw_mi == 1 ? kTwB1 : tw_mi == 2 ? kTwB2 : kTwB3;
            const int tw_pitch = tw_mi == 0 ? 20 : tw_mi == 1 ? 36 : tw_mi == 2 ? 52 : 68;
            unsigned oAh = (unsigned)((const char*)sm.twh() - sbase) +
                           (unsigned)((tw_off + lo * tw_pitch + 4 * hi) * 2);
            unsigned oAl = oAh + (unsigned)((const char*)sm.twl() - (const char*)sm.twh());
            unsigned oBh = lds_row_off(sbase, &sm.xh[0][0], kGwtp16, 0, lane);
            unsigned oBl = lds_row_off(sbase, &sm.xl[0][0], kGwtp16, 0, lane);
            v8f a0 = {}, a1 = {}, a2 = {};
            if (tw_mi == 3)      gdp_mma_pair_k<4>(sbase, oAh, oAl, oBh, oBl, a0, a1, a2);
            else if (tw_mi == 2) gdp_mma_pair_k<3>(sbase, oAh, oAl, oBh, oBl, a0, a1, a2);
            else if (tw_mi == 1) gdp_mma_pair_k<2>(sbase, oAh, oAl, oBh, oBl, a0, a1, a2);
            else                 gdp_mma_pair_k<1>(sbase, oAh, oAl, oBh, oBl, a0, a1, a2);
            split8_v8f_u2(a0 + (a1 + a2), &sm.uhi()[lo][tw_mi * 16 + 8 * hi],
                          &sm.ulo()[lo][tw_mi * 16 + 8 * hi]);
        } else if (w == 4 || (HN < 4 && w == 5)) {
            const int Lc     = steps - c0 < kGcl ? steps - c0 : kGcl;
            const int c0_div = divn_c<HN>(c0);
            const int qbase  = HN - 1 - (c0 - c0_div * HN);
            const int qtok0  = b0 + c0_div;
            const int nq     = divn_c<HN>(Lc - 1 - qbase) + 1;
            const int q_off  = (HN < 4 && w == 5) ? 16 : 0;
            if (q_off < nq) {
                const int qi = q_off + lo;
                v8f oa = {}, o1 = {}, o2 = {};
                if (qi < nq) {
                    const float* src = &sm.qh_tmp[qi][8 * hi];
                    const float2 t0 = *(const float2*)(src + 0);
                    const float2 t1 = *(const float2*)(src + 2);
                    const float2 t2 = *(const float2*)(src + 4);
                    const float2 t3 = *(const float2*)(src + 6);
                    oa[0] = qh[0] + t0.x; oa[1] = qh[1] + t0.y;
                    oa[2] = qh[2] + t1.x; oa[3] = qh[3] + t1.y;
                    oa[4] = qh[4] + t2.x; oa[5] = qh[5] + t2.y;
                    oa[6] = qh[6] + t3.x; oa[7] = qh[7] + t3.y;
                }
                unsigned oAh = lds_row_off(sbase, &sm.xh[0][0], kGwtp16, 0, lane);
                unsigned oAl = lds_row_off(sbase, &sm.xl[0][0], kGwtp16, 0, lane);
                if (w == 4) {
                    unsigned oBh = lds_row_off(sbase, &sm.pt0h()[0][0], kPt0P, 0, lane);
                    unsigned oBl = lds_row_off(sbase, &sm.pt0l()[0][0], kPt0P, 0, lane);
                    gdp_mma_pair_k<kPt0K>(sbase, oAh, oAl, oBh, oBl, oa, o1, o2);
                } else {
                    if constexpr (HN < 4) {
                        const int lo_c = (HN == 3 && lo >= 6) ? 5 : lo;
                        unsigned oBh = (unsigned)((const char*)&sm.pt1h()[0][0] - sbase) +
                                       (unsigned)((lo_c * kGwtp16 + 4 * hi) * 2);
                        unsigned oBl = (unsigned)((const char*)&sm.pt1l()[0][0] - sbase) +
                                       (unsigned)((lo_c * kGwtp16 + 4 * hi) * 2);
                        gdp_mma_pair_k<4>(sbase, oAh, oAl, oBh, oBl, oa, o1, o2);
                    }
                }
                oa += o1 + o2;
                if (qi < nq) {
                    uint16_t* dst =
                        g.o + (int64_t)(qtok0 + qi) * g.op + (int64_t)h * g.V + sl * kGvs16 + 8 * hi;
                    if (g.o_aligned) {
                        *(r4d_u32x4*)dst = r4d_u32x4{
                            bf16x2_rne_nan(oa[0], oa[1]), bf16x2_rne_nan(oa[2], oa[3]),
                            bf16x2_rne_nan(oa[4], oa[5]), bf16x2_rne_nan(oa[6], oa[7]),
                        };
                    } else {
#pragma unroll
                        for (int r = 0; r < 8; ++r) dst[r] = (uint16_t)(bf16_hi_rne_nan(oa[r]) >> 16);
                    }
                }
            }
        }
        lds_barrier();

        /* Phase 3: state update. */
        {
#pragma unroll
            for (int r = 0; r < 8; ++r) St[r] *= el;
            const bool odd = (lo & 1) != 0;
            const int kr_row0 = 4 * hi + (odd ? 8 : 0);
            unsigned oKr = (unsigned)((const char*)&sm.kr[0][0] - sbase) +
                           (unsigned)((kr_row0 * kGkp16 + w * 16 + (lo & ~1)) * 2);
            unsigned oUh = lds_row_off(sbase, &sm.uhi()[0][0], kGwtp16, 0, lane);
            unsigned oUl = lds_row_off(sbase, &sm.ulo()[0][0], kGwtp16, 0, lane);
            LDSOPAQUE(oKr); LDSOPAQUE(oUh); LDSOPAQUE(oUl);
            v8f Sl = {};
            sched_barrier();
#pragma unroll
            for (int ks = 0; ks < kGcl / 16; ++ks) {
                const unsigned ko = (unsigned)(ks * 32);
                const v8bf a =
                    fragTO_b32(sbase, oKr + (unsigned)(ks * 16 * kGkp16 * 2), (unsigned)(kGkp16 * 2), odd);
                St = mma(a, fragO(sbase, oUh + ko), St);
                Sl = mma(a, fragO(sbase, oUl + ko), Sl);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                __builtin_amdgcn_sched_group_barrier(0x100, 6, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);
            }
            sched_barrier();
            St += Sl;
        }
        if (c0 + kGcl < steps) lds_barrier();
    }

    {
        const int e = sl * kGvs16 + lo, d0 = w * 16 + 8 * hi;
        float* sp = g.state + sbase_st + (int64_t)e * kGkd + d0;
        *(float4*)sp       = make_float4(St[0], St[1], St[2], St[3]);
        *(float4*)(sp + 4) = make_float4(St[4], St[5], St[6], St[7]);
    }
}

/* GVS=8 scan specialization for HN=3, V=64 (grid (H, V/8, N) = 80 WGs at TP4 H=10, 40 WGs at TP8
 * H=5). Masks lo < 8 on state/v loads and stores, zero-initializes lo >= 8 in St, and masks hi == 0
 * on output stores (where M=8*hi+r carries the 8 active value rows of the slice). */
template <int HN>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
void nemo_gdp_scan_v8_kernel(NemoGdpChunkArgs g, GdpScr sc) {
    static_assert(HN == 3, "nemo_gdp_scan_v8_kernel specializes HN == 3");
    extern __shared__ __align__(16) unsigned char sm_raw[];
    auto& sm = *reinterpret_cast<ScanSmem16<3>*>(sm_raw);
    constexpr int kPt0K   = ScanSmem16<3>::kPt0K;
    constexpr int kPt0P   = ScanSmem16<3>::kPt0P;
    constexpr int kQhRows = ScanSmem16<3>::kQhRows;
    constexpr int kMaxQ   = (kGcl + 3 - 1) / 3;
    const char* const sbase = (const char*)&sm;
    const int lin = (int)__builtin_amdgcn_readfirstlane(blockIdx.x);
    const int nsl = g.V / kGvs8;
    const int h   = lin % g.H;
    const int rem = lin / g.H;
    const int sl  = rem % nsl;
    const int s   = rem / nsl;
    const int tid = (int)threadIdx.x, w = tid >> 5, lane = tid & 31, lo = lane & 15, hi = lane >> 4;
    const int b0 = g.cu[s], e0 = g.cu[s + 1];
    if (e0 <= b0 || g.iw < 1) return;
    const int slot = g.sidx[(int64_t)s * g.is0];
    if (slot < 0) {
        for (int idx = tid; idx < (e0 - b0) * kGvs8; idx += 256)
            g.o[(int64_t)(b0 + (idx >> 3)) * g.op + (int64_t)h * g.V + sl * kGvs8 + (idx & 7)] = 0;
        return;
    }
    if (slot >= g.slots) return;
    const bool warm = !g.init || g.init[s] != 0;
    const int64_t sbase_st = (int64_t)slot * g.ss0 + (int64_t)h * g.ss1;

    v8f St;
    {
        const int e = sl * kGvs8 + lo, d0 = w * 16 + 8 * hi;
        if (warm && lo < kGvs8) {
            const float* sp = g.state + sbase_st + (int64_t)e * kGkd + d0;
            const float4 a = *(const float4*)sp, b = *(const float4*)(sp + 4);
            St[0] = a.x; St[1] = a.y; St[2] = a.z; St[3] = a.w;
            St[4] = b.x; St[5] = b.y; St[6] = b.z; St[7] = b.w;
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) St[r] = 0.f;
        }
    }

    const int steps = (e0 - b0) * 3;
    const int64_t srow0 = (int64_t)h * sc.S + (int64_t)b0 * 3;
    const r4d_u32x4 z4 = { 0u, 0u, 0u, 0u };
    r4d_u32x4 pk0 = z4, pk1 = z4, pk2 = z4, pk3 = z4;
    r4d_u32x4 pq0 = z4, pq1 = z4;
    r4d_u32x4 pm0 = z4, pm1 = z4, pm2 = z4, pm3 = z4;
    r4d_u32x4 pv0 = z4, pv1 = z4;
    float pe = 0.f;
    const int kr0 = tid >> 4, kpart = tid & 15, qrow = tid >> 3, qpart = tid & 7;
    const int pm1_row = tid < 64 ? (tid >> 2)
                                 : tid < 192 ? (16 + ((tid - 64) >> 3)) : (32 + ((tid - 192) >> 2));
    auto fetch = [&](int c0) __attribute__((always_inline)) {
        const int Lc     = steps - c0 < kGcl ? steps - c0 : kGcl;
        const int c0_div = divn_c<3>(c0);
        const int qbase  = 2 - (c0 - c0_div * 3);
        const int qtok0  = b0 + c0_div;
        const int nq     = divn_c<3>(Lc - 1 - qbase) + 1;
        auto load_k = [&](int row) __attribute__((always_inline)) -> r4d_u32x4 {
            if (row >= Lc) return z4;
            const int st = c0 + row, tq = divn_c<3>(st);
            const uint16_t* kp =
                g.k + (int64_t)(b0 + tq) * g.kp + (int64_t)(h * 3 + (st - tq * 3)) * kGkd + kpart * 8;
            return *(const r4d_u32x4*)kp;
        };
        pk0 = load_k(kr0 + 0);
        pk1 = load_k(kr0 + 16);
        pk2 = load_k(kr0 + 32);
        pk3 = load_k(kr0 + 48);
        pq0 = pq1 = z4;
        if (qrow < kMaxQ && qrow < nq) {
            const uint16_t* qp = g.q + (int64_t)(qtok0 + qrow) * g.qp + (int64_t)h * kGkd + qpart * 8;
            pq0 = *(const r4d_u32x4*)qp;
            pq1 = *(const r4d_u32x4*)(qp + 64);
        }
        if (w < 4) {
            if (lo < kGvs8) {
                const int i0 = w * 16 + 8 * hi, st0 = c0 + i0;
                const int64_t vp = g.vp;
                const int tq0 = divn_c<3>(st0);
                int j = st0 - tq0 * 3;
                const uint16_t* vb =
                    g.v + (int64_t)(b0 + tq0) * vp + (int64_t)h * 3 * g.V + sl * kGvs8 + lo;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    pv0[r] = i0 + r < Lc ? ldg_u16(vb + j * g.V) : 0u;
                    if (++j == 3) { j = 0; vb += vp; }
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    pv1[r] = i0 + 4 + r < Lc ? ldg_u16(vb + j * g.V) : 0u;
                    if (++j == 3) { j = 0; vb += vp; }
                }
            } else {
                pv0 = z4;
                pv1 = z4;
            }
        }
        pe = 0.f;
        if (tid < kGcl) {
            if (tid < Lc) pe = sc.fac[srow0 + c0 + tid].x;
        } else if (tid < kGcl + kMaxQ) {
            const int qi = tid - kGcl;
            if (qi < nq) pe = sc.eq[(int64_t)h * sc.T + qtok0 + qi];
        } else if (tid == kGcl + kGqr) {
            pe = sc.fac[srow0 + c0].y;
        }
    };
    auto fetch_tw_pt = [&](int c0) __attribute__((always_inline)) {
        const int Lc     = steps - c0 < kGcl ? steps - c0 : kGcl;
        const int c0_div = divn_c<3>(c0);
        const int qbase  = 2 - (c0 - c0_div * 3);
        const int qtok0  = b0 + c0_div;
        const int nq     = divn_c<3>(Lc - 1 - qbase) + 1;
        const uint16_t* twb = sc.tw + (srow0 + c0) * 128;
        const uint16_t* ptb = sc.pt + ((int64_t)h * sc.T + qtok0) * 128;
        gdp_fetch_tw_pt<3>(twb, ptb, Lc, nq, tid, pm1_row, pm0, pm1, pm2, pm3);
    };
    fetch(0);
    fetch_tw_pt(0);

    for (int c0 = 0; c0 < steps; c0 += kGcl) {
        {
            const int d0 = w * 16 + 8 * hi;
            split8_v8f_u2(St, &sm.y.p1.hi[lo][d0], &sm.y.p1.lo[lo][d0]);
        }
        st_u4_u2(&sm.kr[kr0 + 0 ][kpart * 8], pk0);
        st_u4_u2(&sm.kr[kr0 + 16][kpart * 8], pk1);
        st_u4_u2(&sm.kr[kr0 + 32][kpart * 8], pk2);
        st_u4_u2(&sm.kr[kr0 + 48][kpart * 8], pk3);
        st_u4_u2(&sm.y.p1.qr[qrow][0 + qpart * 8], pq0);
        st_u4_u2(&sm.y.p1.qr[qrow][64 + qpart * 8], pq1);
        if (tid < kGcl)              sm.y.p1.egr[tid]        = pe;
        else if (tid < kGcl + kGqr)  sm.y.p1.egq[tid - kGcl] = pe;
        else if (tid == kGcl + kGqr) sm.y.p1.egl             = pe;
        const r4d_u32x4 vc0 = pv0, vc1 = pv1;
        lds_barrier();
        if (c0 + kGcl < steps) fetch(c0 + kGcl);
        const float el = __builtin_bit_cast(
            float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, sm.y.p1.egl)));

        /* Phase 1: R -> x^T (w 0-3) || split-K q.H0 (w 4-7). */
        v8f qh = {};
        if (w < 4) {
            unsigned oA  = lds_row_off(sbase, &sm.kr[0][0], kGkp16, w * 16, lane);
            unsigned oBh = lds_row_off(sbase, &sm.y.p1.hi[0][0], kGkp16, 0, lane);
            unsigned oBl = lds_row_off(sbase, &sm.y.p1.lo[0][0], kGkp16, 0, lane);
            LDSOPAQUE(oA); LDSOPAQUE(oBh); LDSOPAQUE(oBl);
            v8f acc = {}, acl = {};
            sched_barrier();
#pragma unroll
            for (int ks = 0; ks < kGkd / 16; ++ks) {
                const unsigned ko = (unsigned)(ks * 32);
                const v8bf a = fragO(sbase, oA + ko);
                acc = mma(a, fragO(sbase, oBh + ko), acc);
                acl = mma(a, fragO(sbase, oBl + ko), acl);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                __builtin_amdgcn_sched_group_barrier(0x100, 6, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
            }
            sched_barrier();
            acc += acl;
            const int i0 = w * 16 + 8 * hi;
            v8f xv;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                xv[r]     = bf16w_lo(vc0[r]) - sm.y.p1.egr[i0 + r] * acc[r];
                xv[4 + r] = bf16w_lo(vc1[r]) - sm.y.p1.egr[i0 + 4 + r] * acc[4 + r];
            }
            split8_v8f_u2(xv, &sm.xh[lo][i0], &sm.xl[lo][i0]);
        } else {
            const int qt = w & 1;
            const int khalf = (w >= 6) ? 1 : 0;
            const unsigned kbase_b = (unsigned)(khalf * 4 * 32);
            unsigned oAh = lds_row_off(sbase, &sm.y.p1.hi[0][0], kGkp16, 0, lane) + kbase_b;
            unsigned oAl = lds_row_off(sbase, &sm.y.p1.lo[0][0], kGkp16, 0, lane) + kbase_b;
            unsigned oB  = lds_row_off(sbase, &sm.y.p1.qr[0][0], kGkp16, qt * 16, lane) + kbase_b;
            LDSOPAQUE(oAh); LDSOPAQUE(oAl); LDSOPAQUE(oB);
            v8f acc = {}, acl = {};
            sched_barrier();
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const unsigned ko = (unsigned)(ks * 32);
                const v8bf b = fragO(sbase, oB + ko);
                acc = mma(fragO(sbase, oAh + ko), b, acc);
                acl = mma(fragO(sbase, oAl + ko), b, acl);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                __builtin_amdgcn_sched_group_barrier(0x100, 6, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
            }
            sched_barrier();
            acc += acl;
            const int qi = qt * 16 + lo;
            const float eq = sm.y.p1.egq[qi];
#pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] *= eq;
            if (khalf == 0) {
                qh = acc;
            } else if (qi < kQhRows && hi == 0) {
                float* dst = &sm.qh_tmp[qi][0];
                *(float2*)(dst + 0) = make_float2(acc[0], acc[1]);
                *(float2*)(dst + 2) = make_float2(acc[2], acc[3]);
                *(float2*)(dst + 4) = make_float2(acc[4], acc[5]);
                *(float2*)(dst + 6) = make_float2(acc[6], acc[7]);
            }
        }
        lds_barrier();
        gdp_stage_tw_pt<3, kPt0P>(sm.twh(), sm.twl(), sm.pt0h(), sm.pt0l(),
                                  sm.pt1h(), sm.pt1l(), tid, pm0, pm1, pm2, pm3);
        lds_barrier();
        if (c0 + kGcl < steps) fetch_tw_pt(c0 + kGcl);

        /* Phase 2: Tw x -> U'^T || Pt x -> o (only hi == 0 writes the 8 active slice rows). */
        const int tw_mi = (w == 0 ? 0 : w == 6 ? 1 : w == 2 ? 2 : w == 3 ? 3 : -1);
        if (tw_mi >= 0) {
            const int tw_off   = tw_mi == 0 ? kTwB0 : tw_mi == 1 ? kTwB1 : tw_mi == 2 ? kTwB2 : kTwB3;
            const int tw_pitch = tw_mi == 0 ? 20 : tw_mi == 1 ? 36 : tw_mi == 2 ? 52 : 68;
            unsigned oAh = (unsigned)((const char*)sm.twh() - sbase) +
                           (unsigned)((tw_off + lo * tw_pitch + 4 * hi) * 2);
            unsigned oAl = oAh + (unsigned)((const char*)sm.twl() - (const char*)sm.twh());
            unsigned oBh = lds_row_off(sbase, &sm.xh[0][0], kGwtp16, 0, lane);
            unsigned oBl = lds_row_off(sbase, &sm.xl[0][0], kGwtp16, 0, lane);
            v8f a0 = {}, a1 = {}, a2 = {};
            if (tw_mi == 3)      gdp_mma_pair_k<4>(sbase, oAh, oAl, oBh, oBl, a0, a1, a2);
            else if (tw_mi == 2) gdp_mma_pair_k<3>(sbase, oAh, oAl, oBh, oBl, a0, a1, a2);
            else if (tw_mi == 1) gdp_mma_pair_k<2>(sbase, oAh, oAl, oBh, oBl, a0, a1, a2);
            else                 gdp_mma_pair_k<1>(sbase, oAh, oAl, oBh, oBl, a0, a1, a2);
            split8_v8f_u2(a0 + (a1 + a2), &sm.uhi()[lo][tw_mi * 16 + 8 * hi],
                          &sm.ulo()[lo][tw_mi * 16 + 8 * hi]);
        } else if (w == 4 || w == 5) {
            const int Lc     = steps - c0 < kGcl ? steps - c0 : kGcl;
            const int c0_div = divn_c<3>(c0);
            const int qbase  = 2 - (c0 - c0_div * 3);
            const int qtok0  = b0 + c0_div;
            const int nq     = divn_c<3>(Lc - 1 - qbase) + 1;
            const int q_off  = (w == 5) ? 16 : 0;
            if (q_off < nq) {
                const int qi = q_off + lo;
                v8f oa = {}, o1 = {}, o2 = {};
                if (qi < nq && hi == 0) {
                    const float* src = &sm.qh_tmp[qi][0];
                    const float2 t0 = *(const float2*)(src + 0);
                    const float2 t1 = *(const float2*)(src + 2);
                    const float2 t2 = *(const float2*)(src + 4);
                    const float2 t3 = *(const float2*)(src + 6);
                    oa[0] = qh[0] + t0.x; oa[1] = qh[1] + t0.y;
                    oa[2] = qh[2] + t1.x; oa[3] = qh[3] + t1.y;
                    oa[4] = qh[4] + t2.x; oa[5] = qh[5] + t2.y;
                    oa[6] = qh[6] + t3.x; oa[7] = qh[7] + t3.y;
                }
                unsigned oAh = lds_row_off(sbase, &sm.xh[0][0], kGwtp16, 0, lane);
                unsigned oAl = lds_row_off(sbase, &sm.xl[0][0], kGwtp16, 0, lane);
                if (w == 4) {
                    unsigned oBh = lds_row_off(sbase, &sm.pt0h()[0][0], kPt0P, 0, lane);
                    unsigned oBl = lds_row_off(sbase, &sm.pt0l()[0][0], kPt0P, 0, lane);
                    gdp_mma_pair_k<kPt0K>(sbase, oAh, oAl, oBh, oBl, oa, o1, o2);
                } else {
                    const int lo_c = (lo >= 6) ? 5 : lo;
                    unsigned oBh = (unsigned)((const char*)&sm.pt1h()[0][0] - sbase) +
                                   (unsigned)((lo_c * kGwtp16 + 4 * hi) * 2);
                    unsigned oBl = (unsigned)((const char*)&sm.pt1l()[0][0] - sbase) +
                                   (unsigned)((lo_c * kGwtp16 + 4 * hi) * 2);
                    gdp_mma_pair_k<4>(sbase, oAh, oAl, oBh, oBl, oa, o1, o2);
                }
                oa += o1 + o2;
                if (qi < nq && hi == 0) {
                    uint16_t* dst =
                        g.o + (int64_t)(qtok0 + qi) * g.op + (int64_t)h * g.V + sl * kGvs8;
                    if (g.o_aligned) {
                        *(r4d_u32x4*)dst = r4d_u32x4{
                            bf16x2_rne_nan(oa[0], oa[1]), bf16x2_rne_nan(oa[2], oa[3]),
                            bf16x2_rne_nan(oa[4], oa[5]), bf16x2_rne_nan(oa[6], oa[7]),
                        };
                    } else {
#pragma unroll
                        for (int r = 0; r < 8; ++r) dst[r] = (uint16_t)(bf16_hi_rne_nan(oa[r]) >> 16);
                    }
                }
            }
        }
        lds_barrier();

        /* Phase 3: state update. */
        {
#pragma unroll
            for (int r = 0; r < 8; ++r) St[r] *= el;
            const bool odd = (lo & 1) != 0;
            const int kr_row0 = 4 * hi + (odd ? 8 : 0);
            unsigned oKr = (unsigned)((const char*)&sm.kr[0][0] - sbase) +
                           (unsigned)((kr_row0 * kGkp16 + w * 16 + (lo & ~1)) * 2);
            unsigned oUh = lds_row_off(sbase, &sm.uhi()[0][0], kGwtp16, 0, lane);
            unsigned oUl = lds_row_off(sbase, &sm.ulo()[0][0], kGwtp16, 0, lane);
            LDSOPAQUE(oKr); LDSOPAQUE(oUh); LDSOPAQUE(oUl);
            v8f Sl = {};
            sched_barrier();
#pragma unroll
            for (int ks = 0; ks < kGcl / 16; ++ks) {
                const unsigned ko = (unsigned)(ks * 32);
                const v8bf a =
                    fragTO_b32(sbase, oKr + (unsigned)(ks * 16 * kGkp16 * 2), (unsigned)(kGkp16 * 2), odd);
                St = mma(a, fragO(sbase, oUh + ko), St);
                Sl = mma(a, fragO(sbase, oUl + ko), Sl);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                __builtin_amdgcn_sched_group_barrier(0x100, 6, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);
            }
            sched_barrier();
            St += Sl;
        }
        if (c0 + kGcl < steps) lds_barrier();
    }

    if (lo < kGvs8) {
        const int e = sl * kGvs8 + lo, d0 = w * 16 + 8 * hi;
        float* sp = g.state + sbase_st + (int64_t)e * kGkd + d0;
        *(float4*)sp       = make_float4(St[0], St[1], St[2], St[3]);
        *(float4*)(sp + 4) = make_float4(St[4], St[5], St[6], St[7]);
    }
}

#include "r4d_gdp_scan3.h"

long long chunk_rows(const RadTensor* t, long long T, long long width) {
    if (!t || !t->data || t->rank < 1 || t->shape[0] != T) return -1;
    long long inner = 1;
    for (uint32_t i = 1; i < t->rank; ++i) inner *= t->shape[i];
    if (t->rank == 1) inner = 1;
    if (inner != width) return -1;
    long long span = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != span) return -1;
        span *= t->shape[i];
    }
    return t->rank >= 2 ? t->stride[0] : width;
}

bool chunk_al(const void* p, unsigned bytes) {
    return (((uintptr_t)p) & (bytes - 1u)) == 0u;
}

bool chunk_fits_i32(long long x) {
    return x >= 0 && x <= 0x7fffffffLL;
}

int chunk_seqs_of(const RadTensor* cu, int* out_n) {
    if (!cu || !cu->data || cu->dtype != RAD_I32 || cu->rank != 1 || cu->shape[0] < 2 ||
        cu->stride[0] != 1)
        return R4D_NO(RAD_E_SHAPE);
    const long long n = cu->shape[0] - 1;
    if (n < 1 || n > 65535) return R4D_NO(RAD_E_SHAPE);
    *out_n = (int)n;
    return RAD_OK;
}

}  /* namespace */

extern "C" int64_t r4d_rad_nemo_gdp_chunk_scratch(const RadArgs* a) {
    const long long M = r4d_geti_or(a, "M", 0);
    const long long H = r4d_geti_or(a, "heads", 0);
    const long long n = r4d_geti_or(a, "householder", 0);
    if (M < 1 || H < 1 || n < 2 || n > kGmaxN) return 0;
    return (int64_t)gdp_scr_layout(H, M, n).total;
}

extern "C" int r4d_rad_nemo_gdp_chunk(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 12) return R4D_NO(RAD_E_INVAL);
    for (int i = 0; i < 10; ++i)
        if (!r4d_opt(a, i)) return R4D_NO(RAD_E_INVAL);
    const RadTensor* o    = r4d_opt(a, CP_O);
    const RadTensor* init = r4d_opt(a, CP_INIT);
    if (!o) return R4D_NO(RAD_E_INVAL);

    const char* dtype = r4d_gets(a, "dtype");
    if (dtype && std::strcmp(dtype, "bf16") != 0) return R4D_NO(RAD_E_DTYPE);

    const long long H     = r4d_geti_or(a, "heads", 0);
    const long long K     = r4d_geti_or(a, "head_k", 0);
    const long long V     = r4d_geti_or(a, "head_v", 0);
    const long long n     = r4d_geti_or(a, "householder", 0);
    const long long chunk = r4d_geti_or(a, "chunk", kGcl);
    if (K != kGkd || (V != 32 && V != 64 && V != 96 && V != 128) ||
        n < 2 || n > kGmaxN || H < 1 || H > 65535 || chunk != kGcl)
        return R4D_NO(RAD_E_SHAPE);

    NemoGdpChunkArgs g;
    std::memset(&g, 0, sizeof(g));
    g.scale = (float)r4d_getf(a, "scale", 1.0);
    g.eps   = (float)r4d_getf(a, "l2_eps", 1e-6);
    if (!std::isfinite(g.scale) || !std::isfinite(g.eps) || g.eps <= 0.0f)
        return R4D_NO(RAD_E_SHAPE);

    const double dlb = r4d_getf(a, "decay_lower_bound", 1.0);
    if (std::isfinite(dlb) && dlb < 0.0) {
        g.decay_lb     = (float)dlb;
        g.has_decay_lb = 1;
    } else if (dlb == 1.0 || (!std::isfinite(dlb) && dlb < 0.0)) {
        g.decay_lb     = 0.0f;
        g.has_decay_lb = 0;
    } else {
        return R4D_NO(RAD_E_SHAPE);
    }

    const RadTensor *q   = r4d_opt(a, CP_Q),    *k  = r4d_opt(a, CP_K),
                    *v   = r4d_opt(a, CP_V),    *ga = r4d_opt(a, CP_A),
                    *gb  = r4d_opt(a, CP_B),    *al = r4d_opt(a, CP_ALOG),
                    *dt  = r4d_opt(a, CP_DTB),  *st = r4d_opt(a, CP_STATE),
                    *idx = r4d_opt(a, CP_IDX),  *cu = r4d_opt(a, CP_CU);
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16 ||
        ga->dtype != RAD_BF16 || gb->dtype != RAD_BF16 || o->dtype != RAD_BF16 ||
        al->dtype != RAD_F32 || dt->dtype != RAD_F32 || st->dtype != RAD_F32 ||
        idx->dtype != RAD_I32 || (init && init->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);

    int N = 0;
    if (const int rc = chunk_seqs_of(cu, &N); rc != RAD_OK) return rc;
    const long long T = q->rank >= 1 ? q->shape[0] : 0;
    if (T < 1 || T * n >= (1LL << 31)) return R4D_NO(RAD_E_SHAPE);

    const long long qp = chunk_rows(q, T, H * K);
    const long long kp = chunk_rows(k, T, H * n * K);
    const long long vp = chunk_rows(v, T, H * n * V);
    const long long ap = chunk_rows(ga, T, H);
    const long long bp = chunk_rows(gb, T, H * n);
    const long long op = chunk_rows(o, T, H * V);
    if (!chunk_fits_i32(qp) || !chunk_fits_i32(kp) || !chunk_fits_i32(vp) ||
        !chunk_fits_i32(ap) || !chunk_fits_i32(bp) || !chunk_fits_i32(op))
        return R4D_NO(RAD_E_STRIDE);
    if (!chunk_al(q->data, 16u) || !chunk_al(k->data, 16u) || (qp & 7) || (kp & 7))
        return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(al) != H || r4d_numel(dt) != H || !r4d_contig(al) || !r4d_contig(dt))
        return R4D_NO(RAD_E_SHAPE);
    if (st->rank != 4 || st->shape[1] != H || st->shape[2] != V || st->shape[3] != K ||
        !chunk_fits_i32(st->shape[0]))
        return R4D_NO(RAD_E_SHAPE);
    if (st->stride[3] != 1 || st->stride[2] != K || (st->stride[0] & 3) || (st->stride[1] & 3) ||
        !chunk_fits_i32(st->stride[0]) || !chunk_fits_i32(st->stride[1]) || !chunk_al(st->data, 16u))
        return R4D_NO(RAD_E_STRIDE);
    if (idx->rank != 2 || idx->shape[0] < N || idx->shape[1] < 1 || !chunk_fits_i32(idx->shape[1]))
        return R4D_NO(RAD_E_SHAPE);
    if (!chunk_fits_i32(idx->stride[0]) || !chunk_fits_i32(idx->stride[1]))
        return R4D_NO(RAD_E_STRIDE);
    if (init && (r4d_numel(init) < N || !r4d_contig(init)))
        return R4D_NO(RAD_E_SHAPE);

    const GdpScrLayout L = gdp_scr_layout(H, T, n);
    if (!a->scratch || a->scratch_bytes < L.total || !chunk_al(a->scratch, 256u))
        return R4D_NO(RAD_E_SCRATCH);

    g.q = (const uint16_t*)q->data;
    g.k = (const uint16_t*)k->data;
    g.v = (const uint16_t*)v->data;
    g.a = (const uint16_t*)ga->data;
    g.b = (const uint16_t*)gb->data;
    g.alog = (const float*)al->data;
    g.dtb  = (const float*)dt->data;
    g.state = (float*)st->data;
    g.sidx = (const int*)idx->data;
    g.cu   = (const int*)cu->data;
    g.init = init ? (const int*)init->data : nullptr;
    g.o    = (uint16_t*)o->data;
    g.qp = (int)qp; g.kp = (int)kp; g.vp = (int)vp; g.ap = (int)ap; g.bp = (int)bp; g.op = (int)op;
    g.ss0 = (int)st->stride[0]; g.ss1 = (int)st->stride[1]; g.slots = (int)st->shape[0];
    g.is0 = (int)idx->stride[0]; g.is1 = (int)idx->stride[1]; g.iw = (int)idx->shape[1];
    g.H = (int)H; g.V = (int)V; g.n = (int)n; g.N = N;
    g.o_aligned = (chunk_al(o->data, 16u) && (op % 8) == 0) ? 1 : 0;

    char* base = (char*)a->scratch;
    GdpScr sc;
    std::memset(&sc, 0, sizeof(sc));
    sc.tw  = (uint16_t*)(base + L.tw);
    sc.pt  = (uint16_t*)(base + L.pt);
    sc.fac = (float2*)(base + L.fac);
    sc.eq  = (float*)(base + L.eq);
    sc.S   = (int)(T * n);
    sc.T   = (int)T;

    const long long nblk = T * n / kGcl + N;
    if (nblk >= (1LL << 31)) return R4D_NO(RAD_E_SHAPE);
    const unsigned nblk_launch = r4d_cliff_rows((unsigned)nblk, (unsigned)H, 8u);
    const hipStream_t stream = (hipStream_t)s;

    /* Default stays GVS=16 because gfx1201 silicon A/B proved GVS=16 beats GVS=8 by 1.53x..1.59x
     * on Flash TP4 H=10 (693.6 us vs 1102.9 us at M=4096) and 1.26x on TP8 H=5. Support explicit
     * "8", "16", and "auto" (GVS=8 for H <= 12, N == 1, V == 64, n == 3) for A/B benching. */
    bool use_gvs8 = false;
    if (const char* env_gvs = std::getenv("RADIANCE_NEMO_GDP_CHUNK_GVS")) {
        if (!std::strcmp(env_gvs, "8") && V == 64 && n == 3) {
            use_gvs8 = true;
        } else if (!std::strcmp(env_gvs, "auto") && H <= 12 && N == 1 && V == 64 && n == 3) {
            use_gvs8 = true;
        } else if (!std::strcmp(env_gvs, "16")) {
            use_gvs8 = false;
        }
    }

    int rc = RAD_OK;
    const long long pairs = H * (V / (2 * kGvs16));      /* workgroups of nemo_gdp_scan3_kernel<.., 2> */
    if (n == 3 && N == 1 && H % 2 == 0 && 2 * pairs > 32 && 2 * pairs <= 64 && !use_gvs8) {
        /* A long prompt in parts of about kGpart blocks: beside the scan of one part, in the same launch, the next part is prepared. */
        const int nb = (int)((T * 3 + kGcl - 1) / kGcl), part = nb <= kGpartsShort ? kGpartShort : kGpart, parts = (nb + part / 2) / part;
        auto at = [&](int i) { return (int)((long long)nb * min(i, parts) / parts); };
        if (parts > 1) {
            const long long prep1 = (long long)r4d_cliff_rows((unsigned)at(1), (unsigned)H, 8u) * H;
            if (prep1 < 1 || prep1 > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
            rc = R4D_EMIT(stream, (nemo_gdp_prep_kernel<3>), dim3((uint32_t)prep1), dim3(256), 0, g, sc);
            for (int i = 0; i + 1 < parts && rc == RAD_OK; ++i)
                rc = R4D_EMIT(stream, nemo_gdp_scan3_prep_kernel, dim3(r4d_cliff_rows((unsigned)(pairs + (at(i + 2) - at(i + 1)) * (H / 2)), 1u, 16u)), dim3(512), 0, g, sc, at(i), at(i + 1), at(i + 2));
            return rc != RAD_OK ? rc : R4D_EMIT(stream, (nemo_gdp_scan3_kernel<1, 2>), dim3((uint32_t)pairs), dim3(512), (uint32_t)sizeof(ScanSmem3<2>), g, sc, at(parts - 1), nb);
        }
    }
    const long long prep_tot = (long long)nblk_launch * H;
    if (prep_tot < 1 || prep_tot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
    if (n == 3)
        rc = R4D_EMIT(stream, (nemo_gdp_prep_kernel<3>), dim3((uint32_t)prep_tot), dim3(256), 0, g, sc);
    else if (n == 2)
        rc = R4D_EMIT(stream, (nemo_gdp_prep_kernel<2>), dim3((uint32_t)prep_tot), dim3(256), 0, g, sc);
    else
        rc = R4D_EMIT(stream, (nemo_gdp_prep_kernel<4>), dim3((uint32_t)prep_tot), dim3(256), 0, g, sc);
    if (rc != RAD_OK) return rc;

    if (use_gvs8) {
        const long long g8tot = H * (V / kGvs8) * N;
        if (g8tot < 1 || g8tot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
        return R4D_EMIT(stream, (nemo_gdp_scan_v8_kernel<3>), dim3((uint32_t)g8tot), dim3(256), (uint32_t)sizeof(ScanSmem16<3>), g, sc);
    }

    const long long slices = H * (V / kGvs16) * N;
    if (slices < 1 || slices > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
    const dim3 grid16((uint32_t)slices);
    if (n == 3) {
        /* More slices of 16 rows than the card has WGPs, but not two for each: some WGPs hold two, some one, and the prompt waits for the full ones. Then pairs of slices
         * as one workgroup, which loads and stages what both need once. Fewer slices have a WGP each anyway; more fill the card as they are. */
        if (slices > 32 && slices <= 64) {
            const long long g2tot = H * (V / (2 * kGvs16)) * N;
            return R4D_EMIT(stream, (nemo_gdp_scan3_kernel<1, 2>), dim3((uint32_t)g2tot), dim3(512), (uint32_t)sizeof(ScanSmem3<2>), g, sc, 0, 1 << 20);
        }
        return R4D_EMIT(stream, (nemo_gdp_scan3_kernel<1, 1>), grid16, dim3(256), (uint32_t)sizeof(ScanSmem3<1>), g, sc, 0, 1 << 20);
    }
    if (n == 2)
        return R4D_EMIT(stream, (nemo_gdp_scan_v16_kernel<2>), grid16, dim3(256), (uint32_t)sizeof(ScanSmem16<2>), g, sc);
    return R4D_EMIT(stream, (nemo_gdp_scan_v16_kernel<4>), grid16, dim3(256), (uint32_t)sizeof(ScanSmem16<4>), g, sc);
}
