/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ. */
// ktqi_8a8.hip.h -- the i8a8 prefill tile for ktqi's A8 path (ktqi_a8.h): a radiance tile copied here (Apache-2.0,
// the repository's LICENSE), because a plugin links only the ABI headers. The tile's measurements and layout notes are in
// the radiance source and are not repeated. What is the same, line for line: the block (128 weight rows x 128 activation rows, eight waves as 4
// weight x 2 activation, a wave 2 x 4 tiles of 16 x 16), the weight read from the fragment-order plane straight into
// registers, the activation staged through LDS (two threads a row, double-buffered, padded pitch, one barrier a
// staged tile), the raster grouping (kGroupM), the int8 WMMA, and the RB 32 fold (each 128-K block's int32 sums
// start at 0x4B400000 and fold with one FMA a slot, the bias removed every kRbFlush blocks and at the end).
//
// What is KTQ's: (1) the weight has no scale in the K loop (the int8 grid's step KTQI_A8_WS is one constant), so
// the fold's wave-uniform scale is 1 and only the activation's (row, block) scale multiplies; (2) a stacked
// gate_up's blocks read the activation plane of their half (suh or suh.1); (3) the store is KTQ's: the block's 128
// weight rows are one 128-point output Hadamard block, so before the store they are rotated back (bits 0-2 of the
// row in the lane's registers, bit 4 across the wave's two tiles, bit 3 with lane ^ 16, bits 5-6 across the four
// weight waves through the staging LDS, one activation tile at a time), then x WS / sqrt(128) x svh, and stored as
// bf16 / f16 / f32 (one 16- or 32-byte write a lane a tile).
#pragma once
#include <cmath>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace ktqi_8a8 {

// ---- the device helpers the tile uses ---------------------------------------------------------------------------
typedef int   i2v __attribute__((ext_vector_type(2)));
typedef float f8v __attribute__((ext_vector_type(8)));
typedef int   i8v __attribute__((ext_vector_type(8)));
typedef float f4v __attribute__((ext_vector_type(4)));

constexpr uint32_t kWave = 32, kBlock = 128, kK = 16;
enum { kSuperK = 64, kTileBytes = 1024, kLaneBytes = 32 };

__device__ __forceinline__ void lds_barrier() {
    // Wait for LDS stores/loads to complete before the barrier without invalidating the vector cache.
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ f8v mma8(i2v a, i2v b, f8v c) {   // v_wmma_i32_16x16x16_iu8, both signed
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

__device__ __forceinline__ float x16(float v) {   // lane ^ 16 (v_permlanex16_b32, as x16_f in ktqr4d_common.hip.h)
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v),
                                                                  0x76543210, (int)0xFEDCBA98, false, false));
}

// ---- the prefill tile's geometry --------------------------------------------------------
constexpr uint32_t kPTW = 2, kPTA = 4, kPWW = 4, kPWA = 2;
constexpr uint32_t kPBN = kPWW * kPTW * 16, kPBM = kPWA * kPTA * 16;
constexpr uint32_t kPWaves = kPWW * kPWA;
constexpr uint32_t kPFK = 64;
static_assert(kPBN == kBlock, "a block's weight rows are one 128-point output Hadamard block");
constexpr uint32_t kGroupM = 8;
constexpr int kRbBias = 0x4B400000;
constexpr float kRbBiasF = 12582912.0f;
constexpr uint32_t kRbFlush = 8;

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

// What one launch covers: one column chunk of the weight (its int8 plane), every row.
struct Tile {
    const uint8_t* A;    // int8 [mats][M][K]
    const float* Sa;     // f32 [mats][M][K / 128]
    const uint8_t* W;    // the chunk's plane
    const uint16_t* svh; // f16 [N]
    void* y;             // [M][y_pitch]
    uint32_t M, K, N;    // N: the whole weight's (the seam, svh)
    uint32_t c0;         // the chunk's first column
    uint32_t gm;         // live activation tile rows (ceil(M / kPBM))
    uint32_t gn;         // live weight blocks (nc / kPBN); 1D gridDim.x may exceed gm * gn for cliff padding
    uint32_t mats;
    uint32_t y_pitch;    // elements
    uint32_t y_dt;       // 0 bf16, 1 f32, 2 f16
    uint32_t group_m;    // activation-tile swizzle group height (0 -> kGroupM)
    float C;             // WS / sqrt(128)
    float softcap;       // > 0: f32 stores write cap * tanh(x / cap) (ktqi_abi.h v11); 0 = none
    // the activation planes' addressing: row pitches (A in bytes, Sa in floats) and the second plane's offset
    // (ktqi_a8_dev.h a_ld .. sa_ms: the arena's [mats][M][K] or the producer's packed rows)
    uint64_t a_ld, a_ms, sa_ld, sa_ms;
};

template <class TileT>   // Tile (the A8 tile): the store's fields with preloaded svh[8]
__device__ __forceinline__ void ktq_store_sv(const TileT& p, uint32_t m, uint32_t n, const float (&r)[8],
                                             const float (&sv)[8]) {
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

template <class TileT>   // Tile (the A8 tile): the store's fields
__device__ __forceinline__ void ktq_store(const TileT& p, uint32_t m, uint32_t n, const float (&r)[8]) {
    float sv[8];
    const uint4 s = *(const uint4*)(p.svh + n);
    const uint32_t w[4] = { s.x, s.y, s.z, s.w };
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        sv[2 * q] = (float)__builtin_bit_cast(_Float16, (uint16_t)(w[q] & 0xFFFFu));
        sv[2 * q + 1] = (float)__builtin_bit_cast(_Float16, (uint16_t)(w[q] >> 16));
    }
    ktq_store_sv(p, m, n, r, sv);
}

// Choose activation-tile swizzle group height so active A rows (<= 28 MiB) plus active decoded
// weight tiles stay inside RDNA 4's 64 MiB Infinity Cache without re-streaming 110-190 MiB planes.
static __host__ __device__ __forceinline__ uint32_t a8_group_m(uint32_t K, uint32_t mats) {
    const uint64_t row_b = (uint64_t)(mats > 0u ? mats : 1u) * (uint64_t)(K > 0u ? K : 1u);
    const uint64_t max_rows = (28ull << 20) / row_b;
    const uint32_t gm = (uint32_t)(max_rows / kPBM);
    return gm < kGroupM ? kGroupM : (gm > 32u ? 32u : gm);
}

// The block's (activation tile bm, weight tile bn) under the 1D raster grouping (group_m activation tiles a group).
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

// The tile: gemm_8a8_prefill_body<I8 = true, RB = 32> with the weight scale 1 and KTQ's store (above), at the block
// (bm, bn) (ktq_8a8_body: raster's). PWA=2 (default): 128x128 8-wave; PWA=1: 64x128 4-wave for narrow N.
// Uses Radiance 2.13.0 GFX12 software pipelining: uniform SGPR base pointers + 32-bit offsets, half-1 LDS stores
// overlapped under ks=3 WMMAs, half-0 LDS stores overlapped under the fold, activation scales preloaded ahead of the
// fold, and peeled final scale block so the main loop runs unconditional VMEM prefetches with exact wait counts.
template <uint32_t PWA = kPWA>
__device__ __forceinline__ void ktq_8a8_body_at(const Tile& p, uint32_t bm, uint32_t bn) {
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
    static_assert(sizeof(sh.epi) <= sizeof(sh.k), "2-tile bank-free epilogue fits in K-loop staging LDS");

    const uint32_t M = p.M, K = p.K;
    const uint32_t m0 = bm * kPBM_, n0 = bn * kPBN, nabs = p.c0 + n0;
    if (m0 >= M) return;

    const uint32_t tid = threadIdx.x, lane = tid % kWave;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const uint32_t ww = wave % kPWW, wa = wave / kPWW;
    const uint32_t ksuper = K / kSuperK, nkb = K / kBlock;
    // the stacked gate_up's seam: a block's 128 rows lie on one side (N % 256), and read that side's activation
    const uint32_t mat = (p.mats == 2u && nabs >= p.N / 2u) ? 1u : 0u;
    const uint8_t* const A = p.A + (size_t)mat * p.a_ms;
    const float* const Sa = p.Sa + (size_t)mat * p.sa_ms;
    const size_t a_ld = p.a_ld, sa_ld = p.sa_ld;

    const uint32_t sr = tid / 2u, sc = (tid % 2u) * 32u;
    const uint8_t* const a_blk = A + (size_t)m0 * a_ld;
    const uint32_t a_off = (uint32_t)((min(m0 + sr, M - 1u) - m0) * a_ld) + sc;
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
    float corr[kPTA];
#pragma unroll
    for (uint32_t i = 0; i < kPTW; ++i)
#pragma unroll
        for (uint32_t j = 0; j < kPTA; ++j) {
            out[i][j] = acc_zero();
            raw[i][j] = acc_zero();
        }
#pragma unroll
    for (uint32_t j = 0; j < kPTA; ++j) corr[j] = 0.0f;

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
    st_a(sh.k.s_a[0], pa);
    float asv[kPTA];

    auto tile = [&](uint32_t kb, auto half_c, auto do_pf_c,
                    Stage8 (&cur)[kPTW], Stage8 (&nxt)[kPTW]) {
        constexpr uint32_t H = decltype(half_c)::value;
        constexpr bool kPf = decltype(do_pf_c)::value;
        constexpr bool kStageNext = (H == 0u);
        lds_barrier();
        if constexpr (kPf) {
            const uint32_t c1 = kb * kBlock + (H + 1u) * kPFK;
            pa = stage8_load((a_blk + c1) + a_off, true);
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i)
                nxt[i] = stage8_load((w_wave[i] + (size_t)(c1 / kSuperK) * kTileBytes) + w_lane_off, true);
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
                for (uint32_t j = 0; j < kPTA; ++j)
                    raw[i][j] = mma8(af, bf[j], (H == 0u && ks == 0u) ? __builtin_bit_cast(f8v, (i8v)(kRbBias))
                                                                      : raw[i][j]);
            }
        }
        {
            constexpr uint32_t ks = kPFK / kK - 1u;
            i2v bf[kPTA];
#pragma unroll
            for (uint32_t j = 0; j < kPTA; ++j) bf[j] = ld_b(sh.k.s_a[H], j, ks);
            raw[0][0] = mma8(frag_of(cur[0], ks), bf[0], raw[0][0]);
            if constexpr (kStageNext) {
                st_a(sh.k.s_a[1], pa);
            }
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i) {
                const i2v af = frag_of(cur[i], ks);
#pragma unroll
                for (uint32_t j = 0; j < kPTA; ++j)
                    if (i != 0u || j != 0u) raw[i][j] = mma8(af, bf[j], raw[i][j]);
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
        if constexpr (kPf)
            __builtin_amdgcn_sched_group_barrier(0x020, 2, 0);          /* nxt[1] VMEM */
        __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);              /* ks=3 DS */
        __builtin_amdgcn_sched_group_barrier(0x008, 8, 0);              /* ks=2 WMMA */
        if constexpr (kStageNext) {
            __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);          /* drain ks=3 DS */
            __builtin_amdgcn_sched_group_barrier(0x200, 4, 0);          /* s_a */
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
        tile(kb, PrefillHalf<0u>{}, std::true_type{}, w0, w1);
        tile(kb, PrefillHalf<1u>{}, has_next_c, w1, w0);
        if (kb % kRbFlush == 0u && kb) {   // the last kRbFlush blocks' bias, before this fold
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i)
#pragma unroll
                for (uint32_t j = 0; j < kPTA; ++j)
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t) out[i][j][t] = __builtin_fmaf(-kRbBiasF, corr[j], out[i][j][t]);
#pragma unroll
            for (uint32_t j = 0; j < kPTA; ++j) corr[j] = 0.0f;
        }
#pragma unroll
        for (uint32_t j = 0; j < kPTA; ++j) corr[j] += asv[j];
#pragma unroll
        for (uint32_t i = 0; i < kPTW; ++i) {
#pragma unroll
            for (uint32_t j = 0; j < kPTA; ++j) {
                const float as = asv[j];
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) out[i][j][t] = __builtin_fmaf(raw[i][j][t], as, out[i][j][t]);
            }
            if constexpr (kHasNext) {
                if (i == 0u) st_a(sh.k.s_a[0], pa);
            }
        }
    };

    for (uint32_t kb = 0; kb + 1u < nkb; ++kb) run_block(kb, std::true_type{});
    run_block(nkb - 1u, std::false_type{});

    // ---- KTQ's store. Slot t of tile i of this wave is weight row n = n0 + 32 ww + 16 i + 8 h + t (h = lane >> 4)
    // of activation row m = m0 + arow + 16 j + (lane & 15): the bias out, then the natural-order Hadamard over the 7
    // bits of n - n0 (stage on bit s: low + high, low - high), the 4 weight waves' bits through bank-free LDS.
    // Anchor epilogue lane derivations below the K loop so they do not compete with the K loop's 240-VGPR budget.
    uint32_t e_lane = lane;
    asm("" : "+v"(e_lane));
    const float sgn_h = (e_lane & 16u) ? -1.0f : 1.0f;
    float sv_epi[kPTW][8];
#pragma unroll
    for (uint32_t i = 0; i < kPTW; ++i) {
        const uint4 s = *(const uint4*)(p.svh + nabs + (ww * kPTW + i) * 16u + acc_row(e_lane, 0));
        const uint32_t w[4] = { s.x, s.y, s.z, s.w };
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            sv_epi[i][2 * q] = (float)__builtin_bit_cast(_Float16, (uint16_t)(w[q] & 0xFFFFu));
            sv_epi[i][2 * q + 1] = (float)__builtin_bit_cast(_Float16, (uint16_t)(w[q] >> 16));
        }
    }
    lds_barrier();                          // every wave is past its last staged-tile read
#pragma unroll
    for (uint32_t j0 = 0; j0 < kPTA; j0 += kEpiJBatch) {   // two activation tiles per barrier in dead K-loop LDS
#pragma unroll
        for (uint32_t jb = 0; jb < kEpiJBatch; ++jb) {
            const uint32_t j = j0 + jb;
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i) {
                f8v& v = out[i][j];
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) v[t] = __builtin_fmaf(-kRbBiasF, corr[j], v[t]);
#pragma unroll
                for (uint32_t s = 1; s < 8; s <<= 1)   // bits 0-2: the slot
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t)
                        if (!(t & s)) {
                            const float a = v[t], b = v[t + s];
                            v[t] = a + b;
                            v[t + s] = a - b;
                        }
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) v[t] = __builtin_fmaf(v[t], sgn_h, x16(v[t]));   // bit 3: lane ^ 16
            }
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t) {   // bit 4: the wave's two tiles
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
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) r[t] = 0.0f;
#pragma unroll
                for (uint32_t w2 = 0; w2 < kPWW; ++w2) {   // bits 5-6: the four weight waves, summed in wave order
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
                if (m < M) ktq_store_sv(p, m, nabs + (ww * kPTW + i) * 16u + acc_row(e_lane, 0), r, sv_epi[i]);
            }
        }
        if (j0 + kEpiJBatch < kPTA) lds_barrier();   // the exchange is rewritten for the next pair
    }
}

template <uint32_t PWA = kPWA>
__device__ __forceinline__ void ktq_8a8_body(const Tile& p) {
    uint32_t bm, bn;
    if (!raster1d(bm, bn, p.gm, p.gn, p.group_m)) return;
    ktq_8a8_body_at<PWA>(p, bm, bn);
}

}  // namespace ktqi_8a8
