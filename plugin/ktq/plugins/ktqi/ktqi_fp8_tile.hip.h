/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42 */
// ktqi_fp8_tile.hip.h -- RDNA 4 (gfx1201) native FP8 (E4M3) 16x16x16 WMMA prefill tile for KTQ.
// Shares the 128x128 8-wave (4x2) / 64x128 4-wave (4x1) block geometry, double-buffered LDS activation
// staging, raster grouping, and 128-point output Hadamard epilogue of ktqi_8a8.hip.h, using
// v_wmma_f32_16x16x16_fp8_fp8 and folding per-(token, 128-K) activation scale * per-(row, 128-K) weight
// scale once per 128-K block.
#pragma once
#include <cmath>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace ktqi_fp8_tile {

typedef int   i2v __attribute__((ext_vector_type(2)));
typedef float f8v __attribute__((ext_vector_type(8)));
typedef int   i8v __attribute__((ext_vector_type(8)));
typedef float f4v __attribute__((ext_vector_type(4)));

constexpr uint32_t kWave = 32, kBlock = 128, kK = 16;
enum { kSuperK = 64, kTileBytes = 1024, kLaneBytes = 32 };

__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ f8v mma_fp8(i2v a, i2v b, f8v c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

__device__ __forceinline__ f8v mma_i8(i2v a, i2v b, f8v c) {
    return __builtin_bit_cast(f8v, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                                       true, a, true, b, __builtin_bit_cast(i8v, c), false));
}

__device__ __forceinline__ uint32_t frag_c(uint32_t lane) { return lane & 15u; }
__device__ __forceinline__ uint32_t frag_k0(uint32_t lane) { return (lane >> 4) * 8u; }
__device__ __forceinline__ uint32_t acc_row(uint32_t lane, uint32_t j) { return (lane >> 4) * 8u + j; }

__device__ __forceinline__ f8v acc_zero() {
    f8v z;
#pragma unroll
    for (int j = 0; j < 8; ++j) z[j] = 0.0f;
    return z;
}

constexpr float kI8BiasF = 12582912.0f; /* 1.5 * 2^23 (0x4B400000): exact int32 -> f32 bias for |sum| < 2^22 */
__device__ __forceinline__ f8v acc_i8_bias() {
    f8v z;
#pragma unroll
    for (int j = 0; j < 8; ++j) z[j] = kI8BiasF;
    return z;
}

template <uint32_t FK>
__device__ __forceinline__ constexpr uint32_t lds_pitch() { return FK + 8u; }

template <uint32_t FK>
__device__ __forceinline__ i2v frag(const uint8_t* __restrict__ lds, uint32_t row0, uint32_t k0, uint32_t lane) {
    const uint32_t row = row0 + frag_c(lane);
    const uint32_t k = k0 + frag_k0(lane);
    const uint2 v = *(const uint2*)(lds + (size_t)row * lds_pitch<FK>() + k);
    i2v f;
    f[0] = (int)v.x;
    f[1] = (int)v.y;
    return f;
}

struct Stage8 { uint4 v, w; };

__device__ __forceinline__ i2v frag_of(const Stage8& s, uint32_t t) {
    const uint2 g[4] = { make_uint2(s.v.x, s.v.y), make_uint2(s.v.z, s.v.w),
                         make_uint2(s.w.x, s.w.y), make_uint2(s.w.z, s.w.w) };
    i2v f;
    f[0] = (int)g[t].x;
    f[1] = (int)g[t].y;
    return f;
}

typedef uint32_t u4v __attribute__((ext_vector_type(4)));
typedef const __attribute__((address_space(1))) u4v* gu4v;

__device__ __forceinline__ Stage8 stage8_load(const uint8_t* __restrict__ src, bool live) {
    Stage8 r;
    r.v = make_uint4(0, 0, 0, 0);
    r.w = make_uint4(0, 0, 0, 0);
#ifdef __HIP_DEVICE_COMPILE__
    if (live) {
        const gu4v p = (gu4v)src;
        const u4v a = p[0];
        const u4v b = p[1];
        r.v = make_uint4(a[0], a[1], a[2], a[3]);
        r.w = make_uint4(b[0], b[1], b[2], b[3]);
    }
#else
    (void)src;
    (void)live;
#endif
    return r;
}

template <uint32_t FK>
__device__ __forceinline__ void stage8_store(uint8_t* __restrict__ lds, uint32_t row, uint32_t k0, Stage8 r) {
    const uint4 v = r.v, w = r.w;
    const uint2 gr[4] = { make_uint2(v.x, v.y), make_uint2(v.z, v.w), make_uint2(w.x, w.y), make_uint2(w.z, w.w) };
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t k = k0 + i * 8;
        *(uint2*)(lds + (size_t)row * lds_pitch<FK>() + k) = gr[i];
    }
}

__device__ __forceinline__ uint32_t bf16_hi_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return u | 0x00400000u;
    return u + 0x7fffu + ((u >> 16) & 1u);
}
__device__ __forceinline__ uint32_t bf16x2_rne(float lo, float hi) {
    return __builtin_amdgcn_perm(bf16_hi_rne(hi), bf16_hi_rne(lo), 0x07060302u);
}

__device__ __forceinline__ float x16(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v),
                                                                  0x76543210, (int)0xFEDCBA98, false, false));
}

constexpr uint32_t kPTW = 2, kPTA = 4, kPWW = 4, kPWA = 2;
constexpr uint32_t kPBN = kPWW * kPTW * 16, kPBM = kPWA * kPTA * 16;
constexpr uint32_t kPWaves = kPWW * kPWA;
constexpr uint32_t kPFK = 64;
static_assert(kPBN == kBlock, "a block's weight rows are one 128-point output Hadamard block");
constexpr uint32_t kGroupM = 8;

constexpr uint32_t kCliffWaves = 2048u;
constexpr uint32_t kCliffWindow = 32u;
static __host__ __device__ __forceinline__ uint32_t cliff_rows(uint32_t rows, uint32_t per_row, uint32_t waves) {
    if (rows == 0u || (uint64_t)per_row * waves % kCliffWaves == 0u) return rows;
    uint32_t r = rows;
    for (int i = 0; i < 64; ++i, ++r) {
        const uint64_t w = (uint64_t)r * per_row * waves % kCliffWaves;
        if (w != 0u && w <= kCliffWaves - kCliffWindow) return r;
    }
    return rows;
}

struct Tile {
    const uint8_t* A;    // fp8_e4m3 | i8 [mats][M][K] (or producer-packed AQ rows)
    const float* Sa;     // f32 [mats][M][K / 128] (or producer-packed AQ scales)
    const uint8_t* W;    // chunk fp8_e4m3 | i8 plane [nc/16][K/64][1024]
    const float* Ws;     // chunk f32 weight scales [K / 128][nc]
    const uint16_t* svh; // f16 [N]
    void* y;             // [M][y_pitch]
    uint64_t a_ld, a_ms, sa_ld, sa_ms;
    uint32_t M, K, N;
    uint32_t c0, nc;
    uint32_t gm;
    uint32_t gn;
    uint32_t mats;
    uint32_t y_pitch;
    uint32_t y_dt;       // 0 bf16, 1 f32, 2 f16
    uint32_t group_m;    // activation-tile swizzle group height (0 -> kGroupM)
    float C;             // 1 / sqrt(128)
    float softcap;       // > 0: f32 stores write cap * tanh(x / cap) (ktqi_abi.h v11); 0 = none
};

__device__ __forceinline__ void ktq_load_sv(const uint16_t* svh, uint32_t n, float (&sv)[8]) {
    const uint4 s = *(const uint4*)(svh + n);
    const uint32_t w[4] = { s.x, s.y, s.z, s.w };
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        sv[2 * q] = (float)__builtin_bit_cast(_Float16, (uint16_t)(w[q] & 0xFFFFu));
        sv[2 * q + 1] = (float)__builtin_bit_cast(_Float16, (uint16_t)(w[q] >> 16));
    }
}

__device__ __forceinline__ void ktq_store_sv(const Tile& p, uint32_t m, uint32_t n,
                                             const float (&sv)[8], const float (&r)[8]) {
    float o[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) o[t] = (r[t] * p.C) * sv[t];
    if (p.y_dt == 1) {
        if (p.softcap > 0.f) {
#pragma unroll
            for (int t = 0; t < 8; ++t) o[t] = p.softcap * tanhf(o[t] / p.softcap);
        }
        float* const d = (float*)p.y + (size_t)m * p.y_pitch + n;
        *(f4v*)d = (f4v){ o[0], o[1], o[2], o[3] };
        *(f4v*)(d + 4) = (f4v){ o[4], o[5], o[6], o[7] };
    } else if (p.y_dt == 2) {
        uint32_t w[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
            w[q] = (uint32_t)__builtin_bit_cast(uint16_t, (_Float16)o[2 * q]) |
                   (uint32_t)__builtin_bit_cast(uint16_t, (_Float16)o[2 * q + 1]) << 16;
        *(uint4*)((uint16_t*)p.y + (size_t)m * p.y_pitch + n) = make_uint4(w[0], w[1], w[2], w[3]);
    } else {
        *(uint4*)((uint16_t*)p.y + (size_t)m * p.y_pitch + n) =
            make_uint4(bf16x2_rne(o[0], o[1]), bf16x2_rne(o[2], o[3]), bf16x2_rne(o[4], o[5]), bf16x2_rne(o[6], o[7]));
    }
}

// Choose activation-tile swizzle group height so active A rows (<= 28 MiB) plus active decoded
// weight tiles stay inside RDNA 4's 64 MiB Infinity Cache without re-streaming 120+ MiB planes.
static __host__ __device__ __forceinline__ uint32_t fp8_group_m(uint32_t K, uint32_t mats) {
    const uint64_t row_b = (uint64_t)(mats > 0u ? mats : 1u) * (uint64_t)(K > 0u ? K : 1u);
    const uint64_t max_rows = (28ull << 20) / row_b;
    const uint32_t gm = (uint32_t)(max_rows / kPBM);
    return gm < kGroupM ? kGroupM : (gm > 32u ? 32u : gm);
}

// Pure 1D grid (blockIdx.x / ttmp9 only) to match Radiance 2.14.0's gfx12 TTMP7 2D-grid fix.
// Returns false for cliff-padding blocks past gm_total * gn.
__device__ __forceinline__ bool raster1d(uint32_t& bm, uint32_t& bn, uint32_t gm_total,
                                         uint32_t gn, uint32_t group_m = kGroupM) {
    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    if (lin >= gm_total * gn) return false;
    const uint32_t gm_cap = __builtin_amdgcn_readfirstlane(group_m >= 1u ? group_m : kGroupM);
    if (gm_total > gm_cap) {
        const uint32_t per = gm_cap * gn;
        const uint32_t first = (lin / per) * gm_cap, r = lin % per;
        const uint32_t gm = min(gm_total - first, gm_cap);
        bm = first + r % gm;
        bn = r / gm;
    } else {
        bm = lin % gm_total;
        bn = lin / gm_total;
    }
    bm = __builtin_amdgcn_readfirstlane(bm);
    bn = __builtin_amdgcn_readfirstlane(bn);
    return true;
}

template <uint32_t V>
struct PrefillHalf { static constexpr uint32_t value = V; };

template <uint32_t PWA = kPWA, bool I8 = false>
__device__ __forceinline__ void ktq_fp8_body_at(const Tile& p, uint32_t bm, uint32_t bn) {
    constexpr uint32_t kPBM_ = PWA * kPTA * 16u;
    constexpr uint32_t kPWaves_ = kPWW * PWA;
    constexpr uint32_t P = lds_pitch<kPFK>();
    constexpr uint32_t kSaBlk = 32u;
    constexpr uint32_t kEpiJBatch = 2u;
    static_assert(kPBM_ * 2u == kPWaves_ * kWave, "two threads stage an activation row");
    __shared__ union {
        struct {
            __attribute__((aligned(16))) uint8_t s_a[2][kPBM_ * P];
            float s_as[kSaBlk][kPBM_ + 1u];
        } k;
        __attribute__((aligned(16))) float epi[kEpiJBatch][PWA][kPWW][kPTW][2][kWave][4];
    } sh;
    __shared__ __attribute__((aligned(16))) float s_ws[2][kPBN];
    static_assert(sizeof(sh.epi) <= sizeof(sh.k), "2-tile bank-free epilogue fits in K-loop staging LDS");

    const uint32_t M = p.M, K = p.K, nc = p.nc;
    const uint32_t m0 = bm * kPBM_, n0 = bn * kPBN, nabs = p.c0 + n0;
    if (m0 >= M) return;

    const uint32_t tid = threadIdx.x, lane = tid % kWave;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const uint32_t ww = wave % kPWW, wa = wave / kPWW;
    const uint32_t ksuper = K / kSuperK, nkb = K / kBlock;
    const uint32_t mat = (p.mats == 2u && nabs >= p.N / 2u) ? 1u : 0u;
    const uint8_t* const A = p.A + (size_t)mat * p.a_ms;
    const float* const Sa = p.Sa + (size_t)mat * p.sa_ms;
    const size_t a_ld = p.a_ld, sa_ld = p.sa_ld;

    const uint32_t sr = tid / 2u, sc = (tid % 2u) * 32u;
    const uint8_t* const a_blk = A + (size_t)m0 * a_ld;
    const uint32_t a_off = (uint32_t)((min(m0 + sr, M - 1u) - m0) * a_ld) + sc;
    const float* const ws_blk = p.Ws + n0;
    const uint32_t ws_tid = tid % kPBN;
    const uint32_t wt0 = n0 / 16u + ww * kPTW;
    const uint8_t* w_wave[kPTW];
#pragma unroll
    for (uint32_t i = 0; i < kPTW; ++i)
        w_wave[i] = p.W + (size_t)(wt0 + i) * ksuper * kTileBytes;
    const uint32_t w_lane_off = lane * kLaneBytes;
    const uint32_t arow = wa * kPTA * 16u;
    const uint32_t st_off = sr * P + sc;
    const uint32_t b_off = (arow + frag_c(lane)) * P + frag_k0(lane);

    auto st_a = [&](uint8_t* __restrict__ lds, Stage8 r) {
        const uint4 v = r.v, w = r.w;
        uint8_t* const dst = lds + st_off;
        *(uint2*)(dst +  0u) = make_uint2(v.x, v.y);
        *(uint2*)(dst +  8u) = make_uint2(v.z, v.w);
        *(uint2*)(dst + 16u) = make_uint2(w.x, w.y);
        *(uint2*)(dst + 24u) = make_uint2(w.z, w.w);
    };
    auto ld_b = [&](const uint8_t* __restrict__ lds, uint32_t j, uint32_t ks) -> i2v {
        const uint2 v = *(const uint2*)(lds + b_off + j * (16u * P) + ks * kK);
        i2v f;
        f[0] = (int)v.x;
        f[1] = (int)v.y;
        return f;
    };

    f8v raw[kPTW][kPTA], out[kPTW][kPTA];
#pragma unroll
    for (uint32_t i = 0; i < kPTW; ++i)
#pragma unroll
        for (uint32_t j = 0; j < kPTA; ++j) {
            out[i][j] = acc_zero();
            raw[i][j] = acc_zero();
        }

    auto preload_sa = [&](uint32_t kb0) {
        const uint32_t kb_i = kb0 + lane;
        const bool live_k = kb_i < nkb;
#pragma unroll 1
        for (uint32_t r = wave; r < kPBM_; r += kPWaves_) {
            const uint32_t rm = min(m0 + r, M - 1u);
            sh.k.s_as[lane][r] = live_k ? Sa[(size_t)rm * sa_ld + kb_i] : 0.0f;
        }
    };

    Stage8 pa = stage8_load(a_blk + a_off, true);
    Stage8 w0[kPTW], w1[kPTW];
#pragma unroll
    for (uint32_t i = 0; i < kPTW; ++i) w0[i] = stage8_load(w_wave[i] + w_lane_off, true);
    preload_sa(0u);
    s_ws[0][ws_tid] = ws_blk[ws_tid];
    float wsn = ws_blk[(size_t)min(1u, nkb - 1u) * nc + ws_tid];
    st_a(sh.k.s_a[0], pa);
    float asv[kPTA];

    auto tile = [&](uint32_t kb, auto half_c, auto do_pf_c, auto wr_scales_c,
                    Stage8 (&cur)[kPTW], Stage8 (&nxt)[kPTW]) {
        constexpr uint32_t H = decltype(half_c)::value;
        constexpr bool kPf = decltype(do_pf_c)::value;
        constexpr bool kWrScales = decltype(wr_scales_c)::value;
        constexpr bool kStageNext = (H == 0u);
        lds_barrier();
        if constexpr (kPf) {
            const uint32_t c1 = kb * kBlock + (H + 1u) * kPFK;
            pa = stage8_load((a_blk + c1) + a_off, true);
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i)
                nxt[i] = stage8_load((w_wave[i] + (size_t)(c1 / kSuperK) * kTileBytes) + w_lane_off, true);
            if constexpr (H == 1u) {
                const uint32_t kb2 = min(kb + 2u, nkb - 1u);
                wsn = ws_blk[(size_t)kb2 * nc + ws_tid];
            }
        }
#pragma unroll
        for (uint32_t ks = 0; ks < kPFK / kK - 1u; ++ks) {
            i2v bf[kPTA];
#pragma unroll
            for (uint32_t j = 0; j < kPTA; ++j) bf[j] = ld_b(sh.k.s_a[H], j, ks);
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i) {
                const i2v af = frag_of(cur[i], ks);
#pragma unroll
                for (uint32_t j = 0; j < kPTA; ++j) {
                    const f8v acc_in = (H == 0u && ks == 0u) ? (I8 ? acc_i8_bias() : acc_zero()) : raw[i][j];
                    if constexpr (I8) raw[i][j] = mma_i8(af, bf[j], acc_in);
                    else              raw[i][j] = mma_fp8(af, bf[j], acc_in);
                }
            }
        }
        {
            constexpr uint32_t ks = kPFK / kK - 1u;
            i2v bf[kPTA];
#pragma unroll
            for (uint32_t j = 0; j < kPTA; ++j) bf[j] = ld_b(sh.k.s_a[H], j, ks);
            if constexpr (I8) raw[0][0] = mma_i8(frag_of(cur[0], ks), bf[0], raw[0][0]);
            else              raw[0][0] = mma_fp8(frag_of(cur[0], ks), bf[0], raw[0][0]);
            if constexpr (kStageNext) {
                st_a(sh.k.s_a[1], pa);
                if constexpr (kWrScales) {
                    s_ws[(kb + 1u) % 2u][ws_tid] = wsn;
                }
            }
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i) {
                const i2v af = frag_of(cur[i], ks);
#pragma unroll
                for (uint32_t j = 0; j < kPTA; ++j)
                    if (i != 0u || j != 0u) {
                        if constexpr (I8) raw[i][j] = mma_i8(af, bf[j], raw[i][j]);
                        else              raw[i][j] = mma_fp8(af, bf[j], raw[i][j]);
                    }
            }
        }
        if constexpr (H == 1u) {
#pragma unroll
            for (uint32_t j = 0; j < kPTA; ++j)
                asv[j] = sh.k.s_as[kb & (kSaBlk - 1u)][arow + j * 16u + frag_c(lane)];
        }
#ifdef __HIP_DEVICE_COMPILE__
        __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);              /* ks=0 DS */
        if constexpr (kPf)
            __builtin_amdgcn_sched_group_barrier(0x020, 2, 0);          /* pa VMEM */
        __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);              /* ks=1 DS */
        __builtin_amdgcn_sched_group_barrier(0x008, 8, 0);              /* ks=0 WMMA */
        if constexpr (kPf)
            __builtin_amdgcn_sched_group_barrier(0x020, 2, 0);          /* nxt[0] VMEM */
        __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);              /* ks=2 DS */
        __builtin_amdgcn_sched_group_barrier(0x008, 8, 0);              /* ks=1 WMMA */
        if constexpr (kPf) {
            constexpr int kVmemLast = (H == 1u) ? 3 : 2;
            __builtin_amdgcn_sched_group_barrier(0x020, kVmemLast, 0);  /* nxt[1] (+ wsn) VMEM */
        }
        __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);              /* ks=3 DS */
        __builtin_amdgcn_sched_group_barrier(0x008, 8, 0);              /* ks=2 WMMA */
        if constexpr (kStageNext) {
            __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);          /* drain ks=3 DS */
            __builtin_amdgcn_sched_group_barrier(0x200, kWrScales ? 5 : 4, 0); /* s_a (+ s_ws) */
            __builtin_amdgcn_sched_group_barrier(0x008, 7, 0);          /* ks=3 WMMA tail */
        } else {
            __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);          /* asv DS */
            __builtin_amdgcn_sched_group_barrier(0x008, 8, 0);          /* ks=3 WMMA */
        }
        __builtin_amdgcn_sched_barrier(0);
#endif
    };

    auto run_block = [&](uint32_t kb, auto has_next_c) {
        constexpr bool kHasNext = decltype(has_next_c)::value;
        if ((kb & (kSaBlk - 1u)) == 0u && kb > 0u) {
            lds_barrier();
            preload_sa(kb);
        }
        tile(kb, PrefillHalf<0u>{}, std::true_type{}, has_next_c, w0, w1);
        tile(kb, PrefillHalf<1u>{}, has_next_c, std::false_type{}, w1, w0);
        const float* const ws_kb = &s_ws[kb % 2u][ww * kPTW * 16u + (lane >> 4) * 8u];
        f4v ws0_all[kPTW], ws1_all[kPTW];
#pragma unroll
        for (uint32_t i = 0; i < kPTW; ++i) {
            ws0_all[i] = *(const f4v*)(ws_kb + i * 16u);
            ws1_all[i] = *(const f4v*)(ws_kb + i * 16u + 4u);
        }
        float neg_bias = -kI8BiasF;
#ifdef __HIP_DEVICE_COMPILE__
        if constexpr (I8) asm("" : "+s"(neg_bias));
#endif
#pragma unroll
        for (uint32_t i = 0; i < kPTW; ++i) {
            const f4v ws0 = ws0_all[i];
            const f4v ws1 = ws1_all[i];
#pragma unroll
            for (uint32_t j = 0; j < kPTA; ++j) {
                const float as = asv[j];
                const float s0[4] = { as * ws0[0], as * ws0[1], as * ws0[2], as * ws0[3] };
                const float s1[4] = { as * ws1[0], as * ws1[1], as * ws1[2], as * ws1[3] };
                if constexpr (I8) {
#pragma unroll
                    for (uint32_t t = 0; t < 4; ++t) {
                        const float r0 = raw[i][j][t] + neg_bias;
                        const float r1 = raw[i][j][4u + t] + neg_bias;
                        out[i][j][t] = __builtin_fmaf(r0, s0[t], out[i][j][t]);
                        out[i][j][4u + t] = __builtin_fmaf(r1, s1[t], out[i][j][4u + t]);
                    }
                } else {
#pragma unroll
                    for (uint32_t t = 0; t < 4; ++t) {
                        out[i][j][t] = __builtin_fmaf(raw[i][j][t], s0[t], out[i][j][t]);
                        out[i][j][4u + t] = __builtin_fmaf(raw[i][j][4u + t], s1[t], out[i][j][4u + t]);
                    }
                }
            }
            if constexpr (kHasNext) {
                if (i == 0u) st_a(sh.k.s_a[0], pa);
            }
        }
    };

    for (uint32_t kb = 0; kb + 1u < nkb; ++kb) run_block(kb, std::true_type{});
    run_block(nkb - 1u, std::false_type{});

    uint32_t e_lane = lane;
    asm("" : "+v"(e_lane));
    float sv_epi[kPTW][8];
#pragma unroll
    for (uint32_t i = 0; i < kPTW; ++i)
        ktq_load_sv(p.svh, nabs + (ww * kPTW + i) * 16u + acc_row(e_lane, 0), sv_epi[i]);
    const float sgn_h = (e_lane & 16u) ? -1.0f : 1.0f;
    lds_barrier();
#pragma unroll
    for (uint32_t j0 = 0; j0 < kPTA; j0 += kEpiJBatch) {
#pragma unroll
        for (uint32_t jb = 0; jb < kEpiJBatch; ++jb) {
            const uint32_t j = j0 + jb;
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i) {
                f8v& v = out[i][j];
#pragma unroll
                for (uint32_t s = 1; s < 8; s <<= 1)
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t)
                        if (!(t & s)) {
                            const float a = v[t], b = v[t + s];
                            v[t] = a + b;
                            v[t + s] = a - b;
                        }
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) v[t] = __builtin_fmaf(v[t], sgn_h, x16(v[t]));
            }
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t) {
                const float a = out[0][j][t], b = out[1][j][t];
                out[0][j][t] = a + b;
                out[1][j][t] = a - b;
            }
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i) {
                *(f4v*)&sh.epi[jb][wa][ww][i][0][e_lane][0] =
                    (f4v){ out[i][j][0], out[i][j][1], out[i][j][2], out[i][j][3] };
                *(f4v*)&sh.epi[jb][wa][ww][i][1][e_lane][0] =
                    (f4v){ out[i][j][4], out[i][j][5], out[i][j][6], out[i][j][7] };
            }
        }
        lds_barrier();
#pragma unroll
        for (uint32_t jb = 0; jb < kEpiJBatch; ++jb) {
            const uint32_t j = j0 + jb;
            const uint32_t m = m0 + arow + j * 16u + frag_c(e_lane);
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i) {
                float r[8];
                if (ww == 0u) {
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t) r[t] = out[i][j][t];
                } else {
                    const f4v a0 = *(const f4v*)&sh.epi[jb][wa][0u][i][0][e_lane][0];
                    const f4v b0 = *(const f4v*)&sh.epi[jb][wa][0u][i][1][e_lane][0];
                    r[0] = a0[0]; r[1] = a0[1]; r[2] = a0[2]; r[3] = a0[3];
                    r[4] = b0[0]; r[5] = b0[1]; r[6] = b0[2]; r[7] = b0[3];
                }
#pragma unroll
                for (uint32_t w2 = 1; w2 < kPWW; ++w2) {
                    const float sg = (__builtin_popcount(ww & w2) & 1) ? -1.0f : 1.0f;
                    f4v a, b;
                    if (w2 == ww) {
                        a = (f4v){ out[i][j][0], out[i][j][1], out[i][j][2], out[i][j][3] };
                        b = (f4v){ out[i][j][4], out[i][j][5], out[i][j][6], out[i][j][7] };
                    } else {
                        a = *(const f4v*)&sh.epi[jb][wa][w2][i][0][e_lane][0];
                        b = *(const f4v*)&sh.epi[jb][wa][w2][i][1][e_lane][0];
                    }
#pragma unroll
                    for (uint32_t t = 0; t < 4; ++t) {
                        r[t] = __builtin_fmaf(sg, a[t], r[t]);
                        r[4 + t] = __builtin_fmaf(sg, b[t], r[4 + t]);
                    }
                }
                if (m < M) ktq_store_sv(p, m, nabs + (ww * kPTW + i) * 16u + acc_row(e_lane, 0), sv_epi[i], r);
            }
        }
        if (j0 + kEpiJBatch < kPTA) lds_barrier();
    }
}

template <uint32_t PWA = kPWA, bool I8 = false>
__device__ __forceinline__ void ktq_fp8_body(const Tile& p) {
    uint32_t bm, bn;
    if (!raster1d(bm, bn, p.gm, p.gn, p.group_m)) return;
    ktq_fp8_body_at<PWA, I8>(p, bm, bn);
}

}  // namespace ktqi_fp8_tile
