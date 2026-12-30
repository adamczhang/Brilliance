// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance libr4d/r4d_attn_paged_window.hip (v2.11.0), extended for
// Muse Glimmer gated attention, 16-node DFlash-2 tree verification, and TP4 gqa=8.
/* r4d_muse_attn_gate.hip -- chained split-KV paged attention for Meta Muse Glimmer 1.0 / 1.5
 * (head_dim=128, block_size=16, bf16 and i8 KV caches, wave32 / gfx1201):
 *
 *   1. muse_attn_paged_gate          (gqa=16/8; causal=1, window >= 0, q_len <= 64):
 *      Closes all 52 trunk unchained attention drains and eliminates standalone sigmoid_mul.
 *   2. muse_attn_paged_gate_rot      (gqa=16/8; causal=1, window >= 0, q_len <= 64):
 *      Same fused sigmoid output gate plus suh FWHT128 rotation -> aq_f16 for ktqi_dense o_proj.
 *   3. muse_attn_paged_gate_tree     (gqa=16/8; causal=1, window >= 0, q_len <= 64):
 *      Same fused sigmoid output gate over a DFlash-2 tree verify block (spec_parent mask).
 *   4. muse_attn_paged_gate_tree_rot (gqa=16/8; causal=1, window >= 0, q_len <= 64):
 *      Same fused tree verify plus suh FWHT128 rotation -> aq_f16.
 *   5. attn_paged_qrow_tree          (gqa=16/8; causal=1, window >= 0, q_len <= 64):
 *      Stock-schema tree verify attention without output gate.
 *   6. attn_paged                    (gqa=16/8 causal=1, gqa=16/8/4 causal=0; q_len <= 64):
 *      Chained split-KV + WMMA fallback for causal prefill/decode and DFlash-2 bidirectional pass.
 *
 * Split-KV budget stays inside v2.13.0 chain_room() (<= 48 blocks / <= 384 waves; static LDS is
 * ~16.7 KiB on BF16 KV and ~8.7 KiB on i8 KV, fitting 3+ WGs per 64 KiB CU) by default, and lifts
 * to kWPartBudgetUnbound (128 blocks / 1024 waves) when RADIANCE_CHAIN_UNBOUNDED=1.
 */
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "r4d_muse_attn_gate.hip requires wave32 (RDNA 4 / gfx12)"
#endif

namespace muse_attn {

constexpr int kHD          = 128;
constexpr int kR           = 32;   /* scalar query rows per workgroup (kBQ positions x GQA heads) */
constexpr int kBK          = 32;   /* scalar keys per tile (2 paged blocks of 16 tokens) */
constexpr int kThreads     = 256;
constexpr int kWaves       = kThreads / 32;
constexpr int kRW          = kR / kWaves;  /* 4 query rows per wave (scalar path) */
constexpr int kEL          = 4;            /* 128 / 32 = 4 dims per lane */
constexpr int kPartBudget  = 192;
constexpr int kTinfoMax    = 128;
constexpr int kMaxSplit    = 64;

/* WMMA fast-path geometry (GQA in {16, 8}, head_dim=128, block_size=16, NS=1 slice):
 *   - 1 wave owns 16 query rows (= 1 pos x 16 heads at GQA=16, or 2 pos x 8 heads at GQA=8)
 *   - 8 waves (256 threads) own kWR=128 rows (= 8 pos at GQA=16, 16 pos at GQA=8 -> 4x less KV I/O)
 *   - Static LDS = 4352 (s_k) + 6144 (s_vt) + 64 (s_sc) + 296 (meta/tpar) = 10.6 KiB <= 16 KiB
 *   - kWPartBudget = 48 blocks (<= 384 waves, chain_room()-legal) matches kPartBudget * kR rows;
 *     lifts to kWPartBudgetUnbound = 128 blocks (1024 waves) when RADIANCE_CHAIN_UNBOUNDED=1. */
constexpr int kWR                 = 128;
constexpr int kWBK                = 16;           /* 1 paged block of 16 keys per tile */
constexpr int kWKS                = kHD * 2 + 16; /* 272 bytes per key row in s_k (16B aligned) */
constexpr int kWVS                = 48;           /* 48 bytes per dim row in s_vt (16 keys f16 + pad) */
constexpr int kWPartBudget        = kPartBudget / (kWR / kR);  /* 48 blocks */
constexpr int kWPartBudgetUnbound = 128;          /* 128 blocks = 1024 waves on 64-CU gfx1201 */
constexpr int kFlashPrefillNW     = 32;           /* 32 waves (1024 threads = 1 full RDNA 4 WGP) */
constexpr int kFlashPrefillR      = kFlashPrefillNW * 16; /* 512 query rows/WG (4x KV reuse over kWR) */
static_assert(kWPartBudget * kWR == kPartBudget * kR, "WMMA partial budget must fit part_bytes");
static_assert(kWPartBudgetUnbound * kWR >= kPartBudget * kR,
              "Unbounded WMMA partial budget must cover scalar partial budget");
static_assert(kWKS % 16 == 0 && kWVS % 16 == 0, "16-byte aligned LDS rows");

typedef short    muse_v8s __attribute__((ext_vector_type(8)));
typedef float    muse_v8f __attribute__((ext_vector_type(8)));
typedef _Float16 muse_v8h __attribute__((ext_vector_type(8)));
typedef _Float16 muse_v2h __attribute__((ext_vector_type(2)));

__device__ __forceinline__ muse_v8f wmma_bf16(muse_v8s a, muse_v8s b, muse_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ muse_v8f wmma_f16(muse_v8h a, muse_v8h b, muse_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ unsigned f16_bits(float f) {
    if (f == f) f = __builtin_fminf(__builtin_fmaxf(f, -65504.0f), 65504.0f);
    return (unsigned)__builtin_bit_cast(unsigned short, (_Float16)f);
}
__device__ __forceinline__ unsigned f16x2_exact(float a, float b) {
#if defined(__GFX12__)
    return __builtin_bit_cast(unsigned, __builtin_amdgcn_cvt_pkrtz(a, b));
#else
    return f16_bits(a) | (f16_bits(b) << 16);
#endif
}
__device__ __forceinline__ unsigned f16x2_clamped(float a, float b) {
    if (a == a) a = __builtin_fminf(__builtin_fmaxf(a, -65504.0f), 65504.0f);
    if (b == b) b = __builtin_fminf(__builtin_fmaxf(b, -65504.0f), 65504.0f);
    return f16x2_exact(a, b);
}
__device__ __forceinline__ unsigned bf16w_to_f16x2(unsigned w) {
    return f16x2_clamped(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
}
/* Two int8 codes (byte b0 of u_lo, byte b1 of u_hi, both XORed with 0x80808080u) -> packed f16x2 in 3 VALUs. */
__device__ __forceinline__ unsigned i8_pair_to_f16x2(unsigned u_lo, unsigned u_hi, unsigned b0, unsigned b1) {
#if defined(__GFX12__)
    const unsigned sel = b0 | 0x0c00u | ((4u + b1) << 16) | 0x0c000000u;
    const unsigned x   = __builtin_amdgcn_perm(u_hi, u_lo, sel) | 0x64006400u;
    const muse_v2h bi  = { (_Float16)1152.0f, (_Float16)1152.0f };
    return __builtin_bit_cast(unsigned, __builtin_bit_cast(muse_v2h, x) - bi);
#else
    const int c0 = (int)(signed char)(((u_lo ^ 0x80808080u) >> (b0 * 8u)) & 0xffu);
    const int c1 = (int)(signed char)(((u_hi ^ 0x80808080u) >> (b1 * 8u)) & 0xffu);
    return f16x2_exact((float)c0, (float)c1);
#endif
}
__device__ __forceinline__ void bf16x8_f16(uint4 w, unsigned (&h)[8]) {
    const unsigned in[4] = { w.x, w.y, w.z, w.w };
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        h[2 * q]     = f16_bits(bf16w_lo(in[q]));
        h[2 * q + 1] = f16_bits(bf16w_hi(in[q]));
    }
}
__device__ __forceinline__ void i8x16_bf16(uint4 w, unsigned (&h)[16]) {
    const unsigned in[4] = { w.x, w.y, w.z, w.w };
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        float f[4];
        f[0] = (float)(signed char)(in[q] & 0xffu);
        f[1] = (float)(signed char)((in[q] >> 8) & 0xffu);
        f[2] = (float)(signed char)((in[q] >> 16) & 0xffu);
        f[3] = (float)(signed char)(in[q] >> 24);
#pragma unroll
        for (int e = 0; e < 4; ++e) h[q * 4 + e] = __float_as_uint(f[e]) >> 16;
    }
}
__device__ __forceinline__ uint4 wmma_ld_u4(const void* p) {
    const unsigned* u = reinterpret_cast<const unsigned*>(p);
    return make_uint4(u[0], u[1], u[2], u[3]);
}

__device__ __forceinline__ int lane_id() { return (int)(threadIdx.x & 31u); }

__device__ __forceinline__ int shfl_up(int v, int d) {
    const int l = lane_id();
    return __builtin_amdgcn_ds_bpermute((l >= d ? l - d : l) << 2, v);
}

__device__ __forceinline__ float readlane(float v, int l) {
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), l));
}

__device__ __forceinline__ float ex2(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int imax(int a, int b) { return a > b ? a : b; }

template <int I> struct Ic { static constexpr int value = I; };
template <int I, int N> struct StaticFor {
    template <typename F> __device__ __forceinline__ static void run(F& f) {
        if constexpr (I < N) {
            f(Ic<I>{});
            StaticFor<I + 1, N>::run(f);
        }
    }
};

__device__ __forceinline__ void bf16x4(uint2 w, float (&f)[4]) {
    f[0] = bf16w_lo(w.x);
    f[1] = bf16w_hi(w.x);
    f[2] = bf16w_lo(w.y);
    f[3] = bf16w_hi(w.y);
}

__device__ __forceinline__ void i8x4(unsigned w, float (&f)[4]) {
    f[0] = (float)(signed char)(w & 0xffu);
    f[1] = (float)(signed char)((w >> 8) & 0xffu);
    f[2] = (float)(signed char)((w >> 16) & 0xffu);
    f[3] = (float)(signed char)(w >> 24);
}

__device__ __forceinline__ float f16_at(const unsigned char* p) {
    return (float)__builtin_bit_cast(_Float16, *(const unsigned short*)p);
}

template <int KV8>
__device__ __forceinline__ void lds4(const unsigned char* row, int e, float (&f)[4]) {
    if constexpr (KV8) i8x4(*(const unsigned*)(row + e), f);
    else               bf16x4(*(const uint2*)(row + 2 * e), f);
}

__device__ __forceinline__ uint2 pack4(const float (&a)[4]) {
    return make_uint2(bf16x2_rne_nan(a[0], a[1]), bf16x2_rne_nan(a[2], a[3]));
}

/* Fused bf16(bf16(a) * bf16(sigmoid(g))) over 4 lane elements, matching attn_paged + sigmoid + mul. */
__device__ __forceinline__ uint2 gate_pack4(const float (&a)[4], uint2 gw) {
    float g[4];
    bf16x4(gw, g);
    float y[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float ab = bf16_to_f32(f32_to_bf16(a[e]));
        const float sb = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + __expf(-g[e]))));
        y[e] = ab * sb;
    }
    return make_uint2(bf16x2_rne_nan(y[0], y[1]), bf16x2_rne_nan(y[2], y[3]));
}

template <int H, int N>
__device__ __forceinline__ void reduce_scatter(float (&v)[N], int lane) {
    if constexpr (H >= 1) {
        const bool up = (lane & H) != 0;
#pragma unroll
        for (int i = 0; i < H; ++i) {
            const float lo = v[i], hi = v[i + H];
            const float keep = up ? hi : lo;
            const float send = up ? lo : hi;
            v[i] = keep + r4d_xor_lane<H>(send);
        }
        reduce_scatter<H / 2, N>(v, lane);
    }
}

struct MuseAttnArgs {
    const uint16_t*      q;      long long q_rs, q_hs;
    const unsigned char* kv;     long long kv_sb, kv_sh;
    const int*           bt;     long long bt_rs;
    const int*           seqused;
    const int*           cu;
    const float*         kdes;
    const float*         vdes;
    const uint16_t*      gate;   long long g_rs, g_hs;
    const uint16_t*      suh;
    uint16_t*            out;    long long o_rs, o_hs;
    const int*           tpar;
    float*               part;
    int*                 tinfo;
    float qscale;
    int   max_blocks, n_seq, q_len, tps, kv_heads, window, causal, n_split, n_tiles;
};
static_assert(sizeof(MuseAttnArgs) <= RAD_CHAIN_KARG_OFF,
              "MuseAttnArgs must fit before RAD_CHAIN_KARG_OFF");

__device__ __forceinline__ void unpack_grid3(const MuseAttnArgs& A, int& tile, int& kh, int& z) {
    const uint32_t lin  = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const uint32_t nt_u = (uint32_t)A.n_tiles;
    const uint32_t kh_u = (uint32_t)A.kv_heads;
    uint32_t bx_u = lin % nt_u;
    const uint32_t q = lin / nt_u;
    uint32_t by_u = q % kh_u;
    uint32_t bz_u = q / kh_u;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(bx_u), "+s"(by_u), "+s"(bz_u));
#endif
    tile = (int)bx_u;
    kh   = (int)by_u;
    z    = (int)bz_u;
}

__device__ __forceinline__ void unpack_grid2(const MuseAttnArgs& A, int& tile, int& kh) {
    const uint32_t lin  = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const uint32_t nt_u = (uint32_t)A.n_tiles;
    uint32_t bx_u = lin % nt_u;
    uint32_t by_u = lin / nt_u;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(bx_u), "+s"(by_u));
#endif
    tile = (int)bx_u;
    kh   = (int)by_u;
}

template <int BQ, int NW = kWaves>
__device__ void find_tile(const int* cu, int n_seq, int tile, int* s_scan, int* s_res,
                          int& s_out, int& lt_out) {
    constexpr int NTHR = NW * 32;
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    if (tid == 0) { s_res[0] = -1; s_res[1] = 0; }
    lds_barrier();
    int base = 0;
    for (int c0 = 0; c0 < n_seq; c0 += NTHR) {
        const int s = c0 + tid;
        int nt = 0;
        if (s < n_seq) {
            const int ql = cu[s + 1] - cu[s];
            nt = ql > 0 ? (ql + BQ - 1) / BQ : 0;
        }
        int x = nt;
        for (int d = 1; d < 32; d <<= 1) {
            const int y = shfl_up(x, d);
            if (lane >= d) x += y;
        }
        if (lane == 31) s_scan[wave] = x;
        lds_barrier();
        int before = 0, total = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            const int v = s_scan[w];
            before += (w < wave) ? v : 0;
            total += v;
        }
        const int incl = base + before + x;
        if (nt > 0 && tile >= incl - nt && tile < incl) {
            s_res[0] = s;
            s_res[1] = tile - (incl - nt);
        }
        base += total;
        lds_barrier();
        if (s_res[0] >= 0 || base > tile) break;
    }
    s_out = s_res[0];
    lt_out = s_res[1];
}

template <int GQA, int KV8, bool TREE, bool GATED, bool ROT = false>
__device__ __forceinline__ void attn_body(MuseAttnArgs A) {
    constexpr int BQ        = kR / GQA;               /* 2 (gqa16), 4 (gqa8) */
    constexpr int ESZ       = KV8 ? 1 : 2;
    constexpr int TAIL      = KV8 ? 4 : 0;
    constexpr int KEY_BYTES = 2 * kHD * ESZ + TAIL;   /* 512 (bf16) or 260 (i8) */
    constexpr int TILE_U4   = kBK * KEY_BYTES / 16;   /* 1024 (bf16) or 520 (i8) */
    constexpr int NPT       = (TILE_U4 + kThreads - 1) / kThreads;  /* 4 or 3 */
    constexpr int BLK_U4    = 16 * KEY_BYTES / 16;    /* 512 (bf16) or 260 (i8) */
    constexpr int NB        = kBK / 16;               /* 2 paged blocks per tile */

    /* Union disjoint-lifetime find_tile/tree init scratch with s_kv so BF16 KV fits exactly
     * 16,384 B (4 WGs/WGP on RDNA 4, up from 16,680 B = 3 WGs/WGP). */
    union SharedKV {
        uint4 kv[NPT * kThreads];
        struct {
            int scan[kWaves];
            int res[2];
            int tpar[TREE ? 64 : 1];
        } init;
    };
    __shared__ SharedKV s_u;
    uint4* const s_kv   = s_u.kv;
    int*   const s_scan = s_u.init.scan;
    int*   const s_res  = s_u.init.res;
    int*   const s_tpar = s_u.init.tpar;

    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    int tile = 0, kh = 0, z = 0;
    unpack_grid3(A, tile, kh, z);

    int s = -1, lt = 0;
    if (A.cu) {
        find_tile<BQ>(A.cu, A.n_seq, tile, s_scan, s_res, s, lt);
    } else {
        s = tile / A.tps;
        lt = tile - s * A.tps;
        if (s >= A.n_seq) s = -1;
    }
    int qlen = 0, tokb = 0, ctx = 0;
    if (s >= 0) {
        if (A.cu) { tokb = A.cu[s]; qlen = A.cu[s + 1] - tokb; }
        else      { tokb = s * A.q_len; qlen = A.q_len; }
        ctx = A.seqused[s];
    }
    const int pfirst = lt * BQ;
    const int npos   = s >= 0 ? imax(0, imin(BQ, qlen - pfirst)) : 0;
    if (A.n_split > 1 && kh == 0 && z == 0 && tid == 0) {
        A.tinfo[2 * tile]     = tokb + pfirst;
        A.tinfo[2 * tile + 1] = npos;
    }
    if (npos <= 0) return;

    if constexpr (TREE) {
        if (A.tpar) {
            const int nst = imin(qlen, 64);
            for (int r = tid; r < nst; r += kThreads) s_tpar[r] = A.tpar[tokb + r];
            lds_barrier();
        }
    }

    const int tok0        = tokb + pfirst;
    const int qbase       = ctx - qlen + pfirst;
    const int plast       = qbase + npos - 1;
    const int causal      = A.causal;
    const int window      = A.window;
    const int tbase       = ctx - qlen;
    const int window_base = (TREE && A.tpar) ? tbase : qbase;

    int hi = causal ? (plast + 1) : ctx;
    if (!causal && window > 0) hi = imin(hi, plast + window);
    hi = imin(imin(hi, ctx), A.max_blocks * 16);
    const int lo   = window > 0 ? imax(0, window_base - window + 1) : 0;
    const int lo_a = lo & ~(kBK - 1);
    const int nkt  = hi > lo_a ? (hi - lo_a + kBK - 1) / kBK : 0;
    const int per  = (nkt + A.n_split - 1) / A.n_split;
    const int kt_lo = imin(nkt, z * per), kt_hi = imin(nkt, kt_lo + per);

    const float kds = A.kdes ? A.kdes[(long long)s * A.kv_heads + kh] : 1.0f;
    const float vds = A.vdes ? A.vdes[(long long)s * A.kv_heads + kh] : 1.0f;

    float qf[kRW][kEL], o[kRW][kEL], m[kRW], l[kRW];
    int   pos[kRW];
    bool  val[kRW];
    uint64_t tm[kRW];
    int   wq[kRW];
    bool  tr[kRW];
#pragma unroll
    for (int i = 0; i < kRW; ++i) {
        const int r = wave * kRW + i, p = r / GQA, g = r - p * GQA;
        val[i] = p < npos;
        pos[i] = qbase + p;
        m[i]   = -__builtin_inff();
        l[i]   = 0.0f;
        tm[i]  = 0;
        wq[i]  = pos[i];
        tr[i]  = false;
        if constexpr (TREE) {
            const int rel = pfirst + p;
            if (A.tpar && val[i] && rel < 64) {
                int pj = s_tpar[rel];
                if (pj != -2) {
                    uint64_t mk = 1ull << rel;
                    int dep = 0;
                    for (int at = rel; pj >= 0 && pj < at; ) {
                        mk |= 1ull << pj;
                        ++dep;
                        at = pj;
                        pj = s_tpar[pj];
                    }
                    tr[i] = true;
                    tm[i] = mk;
                    wq[i] = tbase + dep;
                }
            }
        }
        const uint16_t* qp = A.q + (long long)(tok0 + (val[i] ? p : 0)) * A.q_rs +
                             (long long)(kh * GQA + g) * A.q_hs;
        const float qs = A.qscale * kds;
        float f[kEL] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (val[i]) bf16x4(*(const uint2*)(qp + lane * 4), f);
#pragma unroll
        for (int e = 0; e < kEL; ++e) { qf[i][e] = f[e] * qs; o[i][e] = 0.0f; }
    }

    uint4 pre[NPT];
    bool  pre_ok[NB];
    auto fetch = [&](int kt) __attribute__((always_inline)) {
        const int k0 = lo_a + kt * kBK;
        const unsigned char* src[NB];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int lb = (k0 >> 4) + b;
            int blk = -1;
            if (lb < A.max_blocks && (lb << 4) < hi) blk = A.bt[(long long)s * A.bt_rs + lb];
            pre_ok[b] = blk >= 0;
            src[b] = A.kv + ((long long)(blk >= 0 ? blk : 0) * A.kv_sb +
                             (long long)kh * A.kv_sh) * ESZ;
        }
#pragma unroll
        for (int i = 0; i < NPT; ++i) {
            if constexpr (TAIL) {
                const int gi  = tid + i * kThreads;
                const int b   = gi >= BLK_U4 ? NB - 1 : 0;
                const int off = gi - b * BLK_U4;
                pre[i] = make_uint4(0u, 0u, 0u, 0u);
                if (gi < TILE_U4 && pre_ok[b]) pre[i] = ((const uint4*)src[b])[off];
            } else {
                const int b   = (i * kThreads) / BLK_U4;
                const int off = tid + i * kThreads - b * BLK_U4;
                pre[i] = pre_ok[b] ? ((const uint4*)src[b])[off] : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    const unsigned char* sb = (const unsigned char*)s_kv;
    if (kt_lo < kt_hi) fetch(kt_lo);
    for (int kt = kt_lo; kt < kt_hi; ++kt) {
        lds_barrier();
#pragma unroll
        for (int i = 0; i < NPT; ++i) s_kv[tid + i * kThreads] = pre[i];
        const bool ok0 = pre_ok[0], ok1 = pre_ok[NB - 1];
        lds_barrier();
        const int k0 = lo_a + kt * kBK;
        if (kt + 1 < kt_hi) fetch(kt + 1);

        const int  jl  = lane;
        const int  kk  = k0 + jl;
        const bool kok = (jl < 16 ? ok0 : ok1) && kk >= lo && kk < hi;

        auto row_step = [&](auto ic) __attribute__((always_inline)) {
            constexpr int i = decltype(ic)::value;
            if (!val[i]) return;
            float sc[kBK];
#pragma unroll
            for (int j = 0; j < kBK; ++j) {
                const unsigned char* row = sb + j * KEY_BYTES;
                float k[kEL];
                lds4<KV8>(row, lane * 4, k);
                float acc = 0.0f;
#pragma unroll
                for (int e = 0; e < kEL; ++e) acc = __builtin_fmaf(qf[i][e], k[e], acc);
                if constexpr (KV8) acc *= f16_at(row + 2 * kHD);
                sc[j] = acc;
            }
            reduce_scatter<16, kBK>(sc, lane);
            const int pq = pos[i];
            bool vis = kok && (causal ? kk <= pq : true);
            if constexpr (TREE)
                if (tr[i] && vis && kk >= tbase) vis = ((tm[i] >> (kk - tbase)) & 1ull) != 0;
            const int wpq = TREE ? wq[i] : pq;
            if (window > 0)
                vis = vis && (wpq - kk < window) && (causal || kk - wpq < window);
            const float sv = vis ? sc[0] : -__builtin_inff();
            const float mn = __builtin_fmaxf(m[i], r4d_wave_max(sv));
            if (mn == -__builtin_inff()) return;
            const float corr = ex2(m[i] - mn);
            const float p    = vis ? ex2(sv - mn) : 0.0f;
            l[i] = l[i] * corr + r4d_wave_sum(p);
#pragma unroll
            for (int e = 0; e < kEL; ++e) o[i][e] *= corr;
#pragma unroll
            for (int j = 0; j < kBK; ++j) {
                const float pj = readlane(p, j);
                if (pj != 0.0f) {
                    const unsigned char* row = sb + j * KEY_BYTES;
                    const float pv = KV8 ? pj * f16_at(row + 2 * kHD + 2) : pj;
                    float v[kEL];
                    lds4<KV8>(row, kHD + lane * 4, v);
#pragma unroll
                    for (int e = 0; e < kEL; ++e) o[i][e] = __builtin_fmaf(pv, v[e], o[i][e]);
                }
            }
            m[i] = mn;
        };
        StaticFor<0, kRW>::run(row_step);
    }

#pragma unroll
    for (int i = 0; i < kRW; ++i) {
        if (!val[i]) continue;
        const int r = wave * kRW + i, p = r / GQA, g = r - p * GQA;
        if (A.n_split == 1) {
            const float inv = l[i] > 0.0f ? vds / l[i] : 0.0f;
            uint16_t* op = A.out + (long long)(tok0 + p) * A.o_rs + (long long)(kh * GQA + g) * A.o_hs;
            float aout[kEL];
#pragma unroll
            for (int e = 0; e < kEL; ++e) aout[e] = o[i][e] * inv;
            if constexpr (GATED) {
                const uint16_t* gp = A.gate + (long long)(tok0 + p) * A.g_rs +
                                     (long long)(kh * GQA + g) * A.g_hs;
                const uint2 gw = *(const uint2*)(gp + lane * 4);
                const uint2 gh = gate_pack4(aout, gw);
                if constexpr (ROT) {
                    const uint2 sr = *(const uint2*)(A.suh + (long long)(kh * GQA + g) * kHD + lane * 4);
                    *(uint2*)(op + lane * 4) = r4d_rotate128_bf16_x4(gh, sr, lane);
                } else {
                    *(uint2*)(op + lane * 4) = gh;
                }
            } else {
                *(uint2*)(op + lane * 4) = pack4(aout);
            }
        } else {
            const long long slot = (((long long)tile * A.kv_heads + kh) * A.n_split + z) * kR + r;
            float* pp = A.part + slot * (kHD + 4);
            if (lane == 0) { pp[kHD] = m[i]; pp[kHD + 1] = l[i]; }
            if (m[i] == -__builtin_inff()) continue;
            *(float4*)(pp + lane * 4) = make_float4(o[i][0] * vds, o[i][1] * vds,
                                                    o[i][2] * vds, o[i][3] * vds);
        }
    }
}

/* ---- Chained split-KV WMMA fast path (GQA in {16, 8, 4}, head_dim=128, block_size=16, NS=1) ---- */
template <int GQA, int KV8, bool TREE, bool GATED, bool ROT = false>
__device__ __forceinline__ void attn_wmma_body(MuseAttnArgs A) {
    static_assert(GQA == 16 || GQA == 8 || GQA == 4, "WMMA path supports GQA 16, 8, and 4");
    constexpr int kWBQ = kWR / GQA;                     /* 8 (GQA=16), 16 (GQA=8), or 32 (GQA=4) positions/WG */
    constexpr int ESZ  = KV8 ? 1 : 2;
    constexpr int SLOT = 2 * kHD * ESZ + (KV8 ? 4 : 0); /* 512 (bf16) or 260 (i8) */
    constexpr int CW   = 16 / ESZ;                      /* 8 (bf16) or 16 (i8) elems per 16B load */
    constexpr int NCH  = kHD / CW;                      /* 16 (bf16) or 8 (i8) chunks per head */
    constexpr int NKI  = kWBK * NCH;                    /* 256 (bf16) or 128 (i8) K items */
    constexpr int NVI  = (kWBK / 2) * NCH;              /* 128 (bf16) or 64 (i8) V key-pair items */
    static_assert(NKI <= kThreads && NVI <= kThreads, "KPT=1 and VPT=1 for 256 threads");

    __shared__ uint4    s_k[kWBK * kWKS / 16];
    __shared__ uint4    s_vt[kHD * kWVS / 16];
    __shared__ unsigned s_sc[KV8 ? kWBK : 1];
    __shared__ int      s_scan[kWaves];
    __shared__ int      s_res[2];
    __shared__ int      s_tpar[TREE ? 64 : 1];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    int tile = 0, kh = 0, z = 0;
    unpack_grid3(A, tile, kh, z);

    int s = -1, lt = 0;
    if (A.cu) {
        find_tile<kWBQ>(A.cu, A.n_seq, tile, s_scan, s_res, s, lt);
        s  = __builtin_amdgcn_readfirstlane(s);
        lt = __builtin_amdgcn_readfirstlane(lt);
    } else {
        s = tile / A.tps;
        lt = tile - s * A.tps;
        if (s >= A.n_seq) s = -1;
    }
    int qlen = 0, tokb = 0, ctx = 0;
    if (s >= 0) {
        if (A.cu) { tokb = A.cu[s]; qlen = A.cu[s + 1] - tokb; }
        else      { tokb = s * A.q_len; qlen = A.q_len; }
        ctx = A.seqused[s];
    }
    tokb = __builtin_amdgcn_readfirstlane(tokb);
    qlen = __builtin_amdgcn_readfirstlane(qlen);
    ctx  = __builtin_amdgcn_readfirstlane(ctx);
    const int pfirst = lt * kWBQ;
    const int npos   = s >= 0 ? imax(0, imin(kWBQ, qlen - pfirst)) : 0;
    if (A.n_split > 1 && kh == 0 && z == 0 && tid == 0) {
        A.tinfo[2 * tile]     = tokb + pfirst;
        A.tinfo[2 * tile + 1] = npos;
    }
    if (npos <= 0) return;

    if constexpr (TREE) {
        if (A.tpar) {
            const int nst = imin(qlen, 64);
            for (int r = tid; r < nst; r += kThreads) s_tpar[r] = A.tpar[tokb + r];
            lds_barrier();
        }
    }

    const int tok0        = tokb + pfirst;
    const int qbase       = ctx - qlen + pfirst;
    const int plast       = qbase + npos - 1;
    const int causal      = A.causal;
    const int window      = A.window;
    const int tbase       = ctx - qlen;
    const int window_base = (TREE && A.tpar) ? tbase : qbase;

    int hi = causal ? (plast + 1) : ctx;
    if (!causal && window > 0) hi = imin(hi, plast + window);
    hi = imin(imin(hi, ctx), A.max_blocks * 16);
    const int lo   = window > 0 ? imax(0, window_base - window + 1) : 0;
    const int lo_a = lo & ~(kWBK - 1);
    const int nkt  = hi > lo_a ? (hi - lo_a + kWBK - 1) / kWBK : 0;
    const int per  = (nkt + A.n_split - 1) / A.n_split;
    const int kt_lo = imin(nkt, z * per), kt_hi = imin(nkt, kt_lo + per);

    const float kds    = A.kdes ? A.kdes[(long long)s * A.kv_heads + kh] : 1.0f;
    const float vds    = A.vdes ? A.vdes[(long long)s * A.kv_heads + kh] : 1.0f;
    const float sscale = A.qscale * kds;

    /* Wave owns 16 query rows: 1 position x 16 heads (GQA=16) or 2 positions x 8 heads (GQA=8).
     * Lane n (0..15) and lane n+16 share identical (r, p, g), so r4d_xor_lane<16> stays exact. */
    const int  n    = lane & 15;
    const int  h    = lane >> 4;
    const int  r    = wave * 16 + n;
    const int  p    = r / GQA;
    const int  g    = r - p * GQA;
    const bool rval = p < npos;
    const int  pos  = qbase + p;

    bool     tr = false;
    uint64_t tm = 0;
    int      wq = pos;
    if constexpr (TREE) {
        const int rel = pfirst + p;
        if (A.tpar && rval && rel < 64) {
            int pj = s_tpar[rel];
            if (pj != -2) {
                uint64_t mk = 1ull << rel;
                int dep = 0;
                for (int at = rel; pj >= 0 && pj < at; ) {
                    mk |= 1ull << pj;
                    ++dep;
                    at = pj;
                    pj = s_tpar[pj];
                }
                tr = true;
                tm = mk;
                wq = tbase + dep;
            }
        }
    }

    /* Wave-uniform bounds across all query positions owned by this wave. */
    constexpr int kPosPerWave = 16 / GQA;
    const int  p_wave_lo = kPosPerWave * wave;
    const int  p_wave_hi = imin(npos - 1, kPosPerWave * (wave + 1) - 1);
    const bool wave_any  = p_wave_lo < npos;
    int        wq_min    = qbase + p_wave_lo;
    if constexpr (TREE) {
        if constexpr (GQA == 16) {
            wq_min = wq;
        } else {
            int wq_lane = rval ? wq : 0x7fffffff;
            wq_lane = imin(wq_lane, (int)r4d_xor_lane_u32<8>((uint32_t)wq_lane));
            if constexpr (GQA == 4)
                wq_lane = imin(wq_lane, (int)r4d_xor_lane_u32<4>((uint32_t)wq_lane));
            wq_min = wq_lane;
        }
    }

    muse_v8s qf[kHD / 16];
    {
        const uint16_t* qp = A.q + (long long)(tok0 + (rval ? p : 0)) * A.q_rs +
                             (long long)(kh * GQA + g) * A.q_hs + 8 * h;
#pragma unroll
        for (int kc = 0; kc < kHD / 16; ++kc) {
            const uint4 w = rval ? *(const uint4*)(qp + kc * 16) : make_uint4(0u, 0u, 0u, 0u);
            qf[kc] = __builtin_bit_cast(muse_v8s, w);
        }
    }
    muse_v8f oacc[kHD / 16];
#pragma unroll
    for (int mc = 0; mc < kHD / 16; ++mc)
#pragma unroll
        for (int e = 0; e < 8; ++e) oacc[mc][e] = 0.0f;
    float m = -__builtin_inff(), l = 0.0f;

    uint4    pk = make_uint4(0u, 0u, 0u, 0u);
    uint4    pv0 = make_uint4(0u, 0u, 0u, 0u), pv1 = make_uint4(0u, 0u, 0u, 0u);
    unsigned psc = 0u;
    bool     pre_ok = false;

    auto fetch = [&](int kt) __attribute__((always_inline)) {
        const int k0 = lo_a + kt * kWBK;
        const int lb = k0 >> 4;
        int blk = -1;
        if (lb < A.max_blocks && k0 < hi) blk = A.bt[(long long)s * A.bt_rs + lb];
        pre_ok = blk >= 0;
        const unsigned char* base =
            A.kv + ((long long)(pre_ok ? blk : 0) * A.kv_sb + (long long)kh * A.kv_sh) * ESZ;
        pk = make_uint4(0u, 0u, 0u, 0u);
        if (pre_ok && tid < NKI) {
            const int key = tid / NCH, ch = tid - key * NCH;
            pk = wmma_ld_u4(base + key * SLOT + ch * 16);
        }
        if constexpr (KV8) {
            psc = 0u;
            if (pre_ok && tid < kWBK) psc = *(const unsigned*)(base + tid * SLOT + 2 * kHD);
        }
        pv0 = pv1 = make_uint4(0u, 0u, 0u, 0u);
        if (pre_ok && tid < NVI) {
            const int kp = tid & 7, ch = tid >> 3;
            const unsigned char* v0 = base + (2 * kp) * SLOT + kHD * ESZ + ch * 16;
            pv0 = wmma_ld_u4(v0);
            pv1 = wmma_ld_u4(v0 + SLOT);
        }
    };

    unsigned char* kb = reinterpret_cast<unsigned char*>(s_k);
    unsigned char* vb = reinterpret_cast<unsigned char*>(s_vt);
    if (kt_lo < kt_hi) fetch(kt_lo);
    for (int kt = kt_lo; kt < kt_hi; ++kt) {
        const int  k0  = lo_a + kt * kWBK;
        const bool tok = pre_ok;
        lds_barrier();

        /* Store K tile [key][dim] as bf16 (16B padded rows -> 0 LDS bank conflicts). */
        if (tid < NKI) {
            const int  key  = tid / NCH, ch = tid - key * NCH;
            const int  kk   = k0 + key;
            const bool keep = tok && kk >= lo && kk < hi;
            const uint4 w   = keep ? pk : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (KV8) {
                unsigned hb[16];
                i8x16_bf16(w, hb);
                uint4* dst = reinterpret_cast<uint4*>(kb + key * kWKS + ch * 32);
                dst[0] = make_uint4(hb[0] | (hb[1] << 16), hb[2] | (hb[3] << 16),
                                    hb[4] | (hb[5] << 16), hb[6] | (hb[7] << 16));
                dst[1] = make_uint4(hb[8] | (hb[9] << 16), hb[10] | (hb[11] << 16),
                                    hb[12] | (hb[13] << 16), hb[14] | (hb[15] << 16));
            } else {
                *reinterpret_cast<uint4*>(kb + key * kWKS + ch * 16) = w;
            }
        }
        if constexpr (KV8) {
            if (tid < kWBK) {
                const int kk = k0 + tid;
                s_sc[tid] = (tok && kk >= lo && kk < hi) ? psc : 0u;
            }
        }

        /* Store V^T tile [dim][key] as f16 pairs with lane-group rotation (32 banks, 0 conflicts). */
        if (tid < NVI) {
            const int kp = tid & 7, ch = tid >> 3;
            const int ka = k0 + 2 * kp, kb1 = ka + 1;
            const uint4 wa = (tok && ka >= lo && ka < hi) ? pv0 : make_uint4(0u, 0u, 0u, 0u);
            const uint4 wb = (tok && kb1 >= lo && kb1 < hi) ? pv1 : make_uint4(0u, 0u, 0u, 0u);
            unsigned d[CW];
            if constexpr (KV8) {
                const unsigned ia[4] = { wa.x, wa.y, wa.z, wa.w };
                const unsigned ib[4] = { wb.x, wb.y, wb.z, wb.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float fa[4], fb[4];
                    i8x4(ia[q], fa);
                    i8x4(ib[q], fb);
#pragma unroll
                    for (int e = 0; e < 4; ++e) d[q * 4 + e] = f16x2_exact(fa[e], fb[e]);
                }
            } else {
                unsigned ha[8], hb2[8];
                bf16x8_f16(wa, ha);
                bf16x8_f16(wb, hb2);
#pragma unroll
                for (int e = 0; e < CW; ++e) d[e] = ha[e] | (hb2[e] << 16);
            }
            const int rot = 2 * ((lane >> 3) & 3);
            unsigned* col = reinterpret_cast<unsigned*>(vb + (ch * CW) * kWVS) + kp;
#pragma unroll
            for (int t = 0; t < CW; ++t) {
                const unsigned v0 = d[t], v2 = d[(t + 2) % CW],
                               v4 = d[(t + 4) % CW], v6 = d[(t + 6) % CW];
                const unsigned v = rot == 0 ? v0 : rot == 2 ? v2 : rot == 4 ? v4 : v6;
                const int e = (t + rot) % CW;
                col[e * (kWVS / 4)] = v;
            }
        }
        lds_barrier();
        if (kt + 1 < kt_hi) fetch(kt + 1);

        /* Wave-uniform empty/masked tile skip (all 32 lanes take the same branch). */
        if (!wave_any || !tok) continue;
        if (causal && k0 > qbase + p_wave_hi) continue;
        if (window > 0 && wq_min - (k0 + kWBK - 1) >= window) continue;

        /* S^T = K * Q^T via v_wmma_f32_16x16x16_bf16 (NS=1: complete 128-dim dot in 8 WMMAs). */
        muse_v8f sacc;
#pragma unroll
        for (int e = 0; e < 8; ++e) sacc[e] = 0.0f;
        {
            const unsigned char* ka = kb + n * kWKS + 8 * h * 2;
#pragma unroll
            for (int kc = 0; kc < kHD / 16; ++kc) {
                const uint4 kw = *reinterpret_cast<const uint4*>(ka + kc * 32);
                sacc = wmma_bf16(__builtin_bit_cast(muse_v8s, kw), qf[kc], sacc);
            }
        }

        float tot[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) tot[e] = sacc[e];
        if constexpr (KV8) {
#pragma unroll
            for (int e = 0; e < 8; ++e)
                tot[e] *= (float)__builtin_bit_cast(_Float16, (unsigned short)(s_sc[8 * h + e] & 0xffffu));
        }

        /* Online log2 softmax across 16 keys (8 here, 8 in lane ^ 16). */
        float sv[8], mx = -__builtin_inff();
        const bool win_ok   = (window <= 0) ||
                              ((wq - k0 < window) && (causal || (k0 + kWBK - 1) - wq < window));
        const bool tree_ok  = !TREE || !tr || (k0 + kWBK - 1 < tbase);
        const bool interior = rval && win_ok && tree_ok && k0 >= lo && k0 + kWBK <= hi &&
                              (!causal || k0 + kWBK - 1 <= pos);
        if (interior) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                sv[e] = tot[e] * sscale;
                mx = __builtin_fmaxf(mx, sv[e]);
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int kk = k0 + 8 * h + e;
                bool vis = rval && kk >= lo && kk < hi;
                if (causal) vis = vis && kk <= pos;
                if constexpr (TREE)
                    if (tr && vis && kk >= tbase) vis = ((tm >> (kk - tbase)) & 1ull) != 0;
                if (window > 0)
                    vis = vis && (wq - kk < window) && (causal || kk - wq < window);
                sv[e] = vis ? tot[e] * sscale : -__builtin_inff();
                mx = __builtin_fmaxf(mx, sv[e]);
            }
        }
        mx = __builtin_fmaxf(mx, r4d_xor_lane<16>(mx));
        const float mn = __builtin_fmaxf(m, mx);
        if (__builtin_amdgcn_ballot_w32(rval && mn != -__builtin_inff()) == 0) continue;
        const bool  live = rval && (mn != -__builtin_inff());
        const float corr = (live && m != -__builtin_inff()) ? ex2(m - mn) : 1.0f;
        float ps = 0.0f;
        muse_v8h pf;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float pe = (!live || sv[e] == -__builtin_inff()) ? 0.0f : ex2(sv[e] - mn);
            pf[e] = (_Float16)pe;
            ps += (float)pf[e];
        }
        l = l * corr + ps;
        m = mn;
        if constexpr (KV8) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float pe = (float)pf[e];
                const float vs = (float)__builtin_bit_cast(_Float16, (unsigned short)(s_sc[8 * h + e] >> 16));
                pf[e] = pe != 0.0f ? (_Float16)(pe * vs) : (_Float16)0.0f;
            }
        }

        /* O^T += V^T * P^T via v_wmma_f32_16x16x16_f16 (8 WMMAs cover all 128 output dims). */
        const unsigned char* va = vb + n * kWVS + h * 16;
        if constexpr (KV8) {
            if (__builtin_amdgcn_ballot_w32(corr != 1.0f) != 0) {
#pragma unroll
                for (int mc = 0; mc < kHD / 16; ++mc) oacc[mc] *= corr;
            }
#pragma unroll
            for (int mc = 0; mc < kHD / 16; ++mc) {
                const uint4 vw = *reinterpret_cast<const uint4*>(va + mc * 16 * kWVS);
                oacc[mc] = wmma_f16(__builtin_bit_cast(muse_v8h, vw), pf, oacc[mc]);
            }
        } else {
#pragma unroll
            for (int mc = 0; mc < kHD / 16; ++mc) {
                oacc[mc] *= corr;
                const uint4 vw = *reinterpret_cast<const uint4*>(va + mc * 16 * kWVS);
                oacc[mc] = wmma_f16(__builtin_bit_cast(muse_v8h, vw), pf, oacc[mc]);
            }
        }
    }

    const float lt2 = l + r4d_xor_lane<16>(l);
    if (A.n_split == 1) {
        const float inv = (rval && lt2 > 0.0f) ? vds / lt2 : 0.0f;
        uint16_t* op = A.out + (long long)(tok0 + (rval ? p : 0)) * A.o_rs +
                       (long long)(kh * GQA + g) * A.o_hs + 8 * h;
        const uint16_t* gp = GATED
            ? (A.gate + (long long)(tok0 + (rval ? p : 0)) * A.g_rs +
               (long long)(kh * GQA + g) * A.g_hs + 8 * h)
            : nullptr;
        if constexpr (ROT) {
            static_assert(GATED, "ROT requires GATED");
            const uint16_t* sp = A.suh + (long long)(kh * GQA + g) * kHD + 8 * h;
#pragma unroll
            for (int mc = 0; mc < kHD / 16; ++mc) {
                if (rval) {
                    float a0[4] = { oacc[mc][0] * inv, oacc[mc][1] * inv,
                                    oacc[mc][2] * inv, oacc[mc][3] * inv };
                    float a1[4] = { oacc[mc][4] * inv, oacc[mc][5] * inv,
                                    oacc[mc][6] * inv, oacc[mc][7] * inv };
                    const uint4 gw = *reinterpret_cast<const uint4*>(gp + mc * 16);
                    const uint4 sw = *reinterpret_cast<const uint4*>(sp + mc * 16);
                    const uint2 lo2 = gate_pack4(a0, make_uint2(gw.x, gw.y));
                    const uint2 hi2 = gate_pack4(a1, make_uint2(gw.z, gw.w));
                    const uint32_t gx[4] = { lo2.x, lo2.y, hi2.x, hi2.y };
                    const uint32_t sx[4] = { sw.x, sw.y, sw.z, sw.w };
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const uint16_t xb = (uint16_t)(gx[e >> 1] >> (16 * (e & 1)));
                        const uint16_t sb = (uint16_t)(sx[e >> 1] >> (16 * (e & 1)));
                        oacc[mc][e] = (float)(_Float16)(bf16_to_f32(xb) *
                                                        (float)__builtin_bit_cast(_Float16, sb));
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) oacc[mc][e] = 0.0f;
                }
                /* In-register FWHT stages 0..2 (strides 1, 2, 4 across e = 0..7). */
                {
                    const float t0 = oacc[mc][0] + oacc[mc][1], t1 = oacc[mc][0] - oacc[mc][1];
                    const float t2 = oacc[mc][2] + oacc[mc][3], t3 = oacc[mc][2] - oacc[mc][3];
                    const float t4 = oacc[mc][4] + oacc[mc][5], t5 = oacc[mc][4] - oacc[mc][5];
                    const float t6 = oacc[mc][6] + oacc[mc][7], t7 = oacc[mc][6] - oacc[mc][7];
                    const float u0 = t0 + t2, u1 = t1 + t3, u2 = t0 - t2, u3 = t1 - t3;
                    const float u4 = t4 + t6, u5 = t5 + t7, u6 = t4 - t6, u7 = t5 - t7;
                    oacc[mc][0] = u0 + u4; oacc[mc][1] = u1 + u5;
                    oacc[mc][2] = u2 + u6; oacc[mc][3] = u3 + u7;
                    oacc[mc][4] = u0 - u4; oacc[mc][5] = u1 - u5;
                    oacc[mc][6] = u2 - u6; oacc[mc][7] = u3 - u7;
                }
            }
            /* Cross-lane FWHT stage 3 (stride 8 across h = lane >> 4 via v_permlanex16). */
            const float hsgn = h ? -1.0f : 1.0f;
#pragma unroll
            for (int mc = 0; mc < kHD / 16; ++mc) {
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    oacc[mc][e] = fmaf(oacc[mc][e], hsgn, r4d_xor_lane<16>(oacc[mc][e]));
            }
            /* In-register FWHT stages 4..6 (strides 16, 32, 64 across mc = 0..7). */
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float t0 = oacc[0][e] + oacc[1][e], t1 = oacc[0][e] - oacc[1][e];
                const float t2 = oacc[2][e] + oacc[3][e], t3 = oacc[2][e] - oacc[3][e];
                const float t4 = oacc[4][e] + oacc[5][e], t5 = oacc[4][e] - oacc[5][e];
                const float t6 = oacc[6][e] + oacc[7][e], t7 = oacc[6][e] - oacc[7][e];
                const float u0 = t0 + t2, u1 = t1 + t3, u2 = t0 - t2, u3 = t1 - t3;
                const float u4 = t4 + t6, u5 = t5 + t7, u6 = t4 - t6, u7 = t5 - t7;
                oacc[0][e] = u0 + u4; oacc[1][e] = u1 + u5;
                oacc[2][e] = u2 + u6; oacc[3][e] = u3 + u7;
                oacc[4][e] = u0 - u4; oacc[5][e] = u1 - u5;
                oacc[6][e] = u2 - u6; oacc[7][e] = u3 - u7;
            }
            if (rval) {
                constexpr float kInvSqrt128 = 0.08838834764831845f;
#pragma unroll
                for (int mc = 0; mc < kHD / 16; ++mc) {
                    _Float16 oh[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) oh[e] = (_Float16)(oacc[mc][e] * kInvSqrt128);
                    uint4 out4;
                    static_assert(sizeof(oh) == sizeof(out4), "8x fp16 == uint4");
                    __builtin_memcpy(&out4, oh, sizeof(out4));
                    *reinterpret_cast<uint4*>(op + mc * 16) = out4;
                }
            }
        } else {
            if (!rval) return;
#pragma unroll
            for (int mc = 0; mc < kHD / 16; ++mc) {
                float a0[4] = { oacc[mc][0] * inv, oacc[mc][1] * inv,
                                oacc[mc][2] * inv, oacc[mc][3] * inv };
                float a1[4] = { oacc[mc][4] * inv, oacc[mc][5] * inv,
                                oacc[mc][6] * inv, oacc[mc][7] * inv };
                if constexpr (GATED) {
                    const uint4 gw = *reinterpret_cast<const uint4*>(gp + mc * 16);
                    const uint2 lo2 = gate_pack4(a0, make_uint2(gw.x, gw.y));
                    const uint2 hi2 = gate_pack4(a1, make_uint2(gw.z, gw.w));
                    *reinterpret_cast<uint4*>(op + mc * 16) = make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
                } else {
                    const uint2 lo2 = pack4(a0);
                    const uint2 hi2 = pack4(a1);
                    *reinterpret_cast<uint4*>(op + mc * 16) = make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
                }
            }
        }
    } else {
        if (!rval) return;
        const long long slot = (((long long)tile * A.kv_heads + kh) * A.n_split + z) * kWR + r;
        float* pp = A.part + slot * (kHD + 4);
        if (h == 0) { pp[kHD] = m; pp[kHD + 1] = lt2; }
        if (m == -__builtin_inff()) return;
#pragma unroll
        for (int mc = 0; mc < kHD / 16; ++mc) {
            float* dst = pp + mc * 16 + 8 * h;
            *reinterpret_cast<float4*>(dst + 0) = make_float4(oacc[mc][0] * vds, oacc[mc][1] * vds,
                                                              oacc[mc][2] * vds, oacc[mc][3] * vds);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(oacc[mc][4] * vds, oacc[mc][5] * vds,
                                                              oacc[mc][6] * vds, oacc[mc][7] * vds);
        }
    }
}

template <int GQA, bool GATED, int R_TILE = kR, bool ROT = false>
__device__ __forceinline__ void merge_body(MuseAttnArgs A) {
    int tile = 0, kh = 0;
    unpack_grid2(A, tile, kh);
    const int lane = lane_id(), wave = (int)(threadIdx.x >> 5);
    const int tok0 = A.tinfo[2 * tile], npos = A.tinfo[2 * tile + 1];
    const int ns   = A.n_split;
    const float ninf = -__builtin_inff();

    for (int r = wave; r < npos * GQA; r += kWaves) {
        const int p = r / GQA, g = r - p * GQA;
        const long long base = ((long long)tile * A.kv_heads + kh) * ns * R_TILE + r;
        uint16_t* op = A.out + (long long)(tok0 + p) * A.o_rs + (long long)(kh * GQA + g) * A.o_hs;

        float m0 = ninf, m1 = ninf, l0 = 0.0f, l1 = 0.0f;
        if (lane < ns) {
            const float* pp = A.part + (base + (long long)lane * R_TILE) * (kHD + 4);
            m0 = pp[kHD]; l0 = pp[kHD + 1];
        }
        if (lane + 32 < ns) {
            const float* pp = A.part + (base + (long long)(lane + 32) * R_TILE) * (kHD + 4);
            m1 = pp[kHD]; l1 = pp[kHD + 1];
        }
        const float mt = r4d_wave_max(__builtin_fmaxf(m0, m1));
        if (mt == ninf) {
            *(uint2*)(op + lane * 4) = make_uint2(0u, 0u);
            continue;
        }
        const float w0  = ex2(m0 - mt), w1 = ex2(m1 - mt);
        const float lt  = r4d_wave_sum(__builtin_fmaf(l0, w0, l1 * w1));
        const float inv = lt > 0.0f ? 1.0f / lt : 0.0f;

        float acc[kEL] = { 0.0f, 0.0f, 0.0f, 0.0f };
        uint64_t live = (uint64_t)__builtin_amdgcn_ballot_w32(w0 != 0.0f) |
                        ((uint64_t)__builtin_amdgcn_ballot_w32(w1 != 0.0f) << 32);

        auto take = [&](int (&zi)[4], float (&wj)[4]) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool have = live != 0;
                zi[j] = have ? __builtin_ctzll(live) : zi[0];
                live &= have ? live - 1 : live;
                wj[j] = readlane(zi[j] < 32 ? w0 : w1, zi[j] & 31);
                if (!have) wj[j] = 0.0f;
            }
        };
        auto load = [&](const int (&zi)[4], float4 (&v)[4]) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float* pp = A.part + (base + (long long)zi[j] * R_TILE) * (kHD + 4);
                v[j] = *(const float4*)(pp + lane * 4);
            }
        };
        auto fold = [&](const float (&wj)[4], const float4 (&v)[4]) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[0] = __builtin_fmaf(wj[j], v[j].x, acc[0]);
                acc[1] = __builtin_fmaf(wj[j], v[j].y, acc[1]);
                acc[2] = __builtin_fmaf(wj[j], v[j].z, acc[2]);
                acc[3] = __builtin_fmaf(wj[j], v[j].w, acc[3]);
            }
        };

        if (live) {
            int za[4], zb[4];
            float wa[4], wb[4];
            float4 va[4], vb[4];
            take(za, wa);
            load(za, va);
            while (true) {
                const bool more_b = live != 0;
                if (more_b) { take(zb, wb); load(zb, vb); }
                fold(wa, va);
                if (!more_b) break;
                const bool more_a = live != 0;
                if (more_a) { take(za, wa); load(za, va); }
                fold(wb, vb);
                if (!more_a) break;
            }
        }
        float aout[kEL];
#pragma unroll
        for (int e = 0; e < kEL; ++e) aout[e] = acc[e] * inv;
        if constexpr (GATED) {
            const uint16_t* gp = A.gate + (long long)(tok0 + p) * A.g_rs +
                                 (long long)(kh * GQA + g) * A.g_hs;
            const uint2 gw = *(const uint2*)(gp + lane * 4);
            const uint2 gh = gate_pack4(aout, gw);
            if constexpr (ROT) {
                const uint2 sr = *(const uint2*)(A.suh + (long long)(kh * GQA + g) * kHD + lane * 4);
                *(uint2*)(op + lane * 4) = r4d_rotate128_bf16_x4(gh, sr, lane);
            } else {
                *(uint2*)(op + lane * 4) = gh;
            }
        } else {
            *(uint2*)(op + lane * 4) = pack4(aout);
        }
    }
}

template <int GQA, int KV8, bool TREE, bool GATED, bool ROT = false>
__global__ __launch_bounds__(kThreads) void muse_attn_kernel(MuseAttnArgs A) {
    attn_body<GQA, KV8, TREE, GATED, ROT>(A);
}
template <int GQA, int KV8, bool TREE, bool GATED, bool ROT = false>
__global__ __launch_bounds__(kThreads) void r4dchain_muse_attn(MuseAttnArgs A) {
    r4d_chain_wait();
    attn_body<GQA, KV8, TREE, GATED, ROT>(A);
    r4d_chain_done();
}

template <int GQA, int KV8, bool TREE, bool GATED, bool ROT = false>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8))) void muse_attn_wmma_kernel(MuseAttnArgs A) {
    attn_wmma_body<GQA, KV8, TREE, GATED, ROT>(A);
}
template <int GQA, int KV8, bool TREE, bool GATED, bool ROT = false>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8))) void r4dchain_muse_attn_wmma(MuseAttnArgs A) {
    r4d_chain_wait();
    attn_wmma_body<GQA, KV8, TREE, GATED, ROT>(A);
    r4d_chain_done();
}

template <int GQA, bool GATED, int R_TILE = kR, bool ROT = false>
__global__ __launch_bounds__(kThreads) void muse_merge_kernel(MuseAttnArgs A) {
    merge_body<GQA, GATED, R_TILE, ROT>(A);
}
template <int GQA, bool GATED, int R_TILE = kR, bool ROT = false>
__global__ __launch_bounds__(kThreads) void r4dchain_muse_merge(MuseAttnArgs A) {
    r4d_chain_wait();
    merge_body<GQA, GATED, R_TILE, ROT>(A);
    r4d_chain_done();
}

/* ================================================================== 32-wave (1024-thread) RDNA 4 FlashAttention prefill
 *
 * Designed for Muse Glimmer 1.0 / 1.5 head_dim=128 causal prefill (gqa=16 TP1/TP2, gqa=8 TP4):
 *   - 32 waves (1024 threads = 8 waves/SIMD, 1 full WGP) with NS=1 (complete 128-dim dot per wave,
 *     zero cross-wave QK^T LDS exchange, only 2 LDS barriers per 16-key block, 10.4 KiB static LDS)
 *   - R = 512 query rows per workgroup (32 pos x gqa=16 or 64 pos x gqa=8 -> 4.0x KV reuse over kWR=128)
 *   - Disjoint-wave single-pass K/V/scale global register prefetch overlapped behind 16 WMMAs
 *   - 3-VALU v_perm_b32 + v_pk_add_f16 int8->f16x2 unpacking on i8 KV caches
 *   - Reference-max LAZY online softmax + v_dot2_f32_f16 + LPT reverse causal tile scheduling
 *   - Optional fused BF16 sigmoid output gate (GATED=true), eliminating standalone muse_sigmoid_mul
 */
template <int GQA, int KV8, bool GATED>
__device__ __forceinline__ void muse_attn_flash_prefill_body(MuseAttnArgs A) {
    constexpr int NW     = kFlashPrefillNW;
    constexpr int NTHR   = NW * 32;
    constexpr int R      = kFlashPrefillR;
    constexpr int BQ     = R / GQA;
    constexpr int ESZ    = KV8 ? 1 : 2;
    constexpr int SLOT   = 2 * kHD * ESZ + (KV8 ? 4 : 0);
    constexpr int CW     = 16 / ESZ;
    constexpr int NCH    = kHD / CW;
    constexpr int NKI    = 16 * NCH;
    constexpr int NVI    = 8 * NCH;
    constexpr float PSHIFT = KV8 ? -6.0f : 0.0f;
    constexpr float PGROW  = KV8 ?  6.0f : 14.0f;
    static_assert((GQA == 16 || GQA == 8) && (R % GQA) == 0, "FlashAttention GQA geometry");
    static_assert(256 + NVI + 16 <= NTHR && NKI <= 256, "disjoint-wave single-pass prefetch geometry");

    __shared__ uint4    s_k[16 * kWKS / 16];
    __shared__ uint4    s_vt[kHD * kWVS / 16];
    __shared__ unsigned s_sc[KV8 ? 16 : 1];
    __shared__ int      s_scan[NW];
    __shared__ int      s_res[2];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    int raw_tile = 0, kh = 0, z = 0;
    unpack_grid3(A, raw_tile, kh, z);
    const int tile = (A.n_split == 1 && A.causal != 0) ? (A.n_tiles - 1 - raw_tile) : raw_tile;

    int s = -1, lt = 0;
    if (A.cu) {
        find_tile<BQ, NW>(A.cu, A.n_seq, tile, s_scan, s_res, s, lt);
    } else {
        s  = tile / A.tps;
        lt = tile - s * A.tps;
        if (s >= A.n_seq) s = -1;
    }
    int qlen = 0, tokb = 0, ctx = 0;
    if (s >= 0) {
        if (A.cu) { tokb = A.cu[s]; qlen = A.cu[s + 1] - tokb; }
        else      { tokb = s * A.q_len; qlen = A.q_len; }
        ctx = A.seqused[s];
    }
    const int pfirst = lt * BQ;
    const int npos   = s >= 0 ? imax(0, imin(BQ, qlen - pfirst)) : 0;
    if (A.n_split > 1 && kh == 0 && z == 0 && tid == 0) {
        A.tinfo[2 * tile]     = tokb + pfirst;
        A.tinfo[2 * tile + 1] = npos;
    }
    if (npos <= 0) return;

    const int tok0  = tokb + pfirst;
    const int qbase = ctx - qlen + pfirst;
    const int plast = qbase + npos - 1;
    int hi = A.causal ? (plast + 1) : ctx;
    hi = imin(imin(hi, ctx), A.max_blocks * 16);
    const int lo   = A.window > 0 ? imax(0, qbase - A.window + 1) : 0;
    const int lo_a = lo & ~15;
    const int nkt  = hi > lo_a ? (hi - lo_a + 15) / 16 : 0;
    int kt_lo = 0, kt_hi = nkt;
    if (A.n_split > 1) {
        const int per = (nkt + A.n_split - 1) / A.n_split;
        kt_lo = imin(nkt, z * per);
        kt_hi = imin(nkt, kt_lo + per);
    }

    const float kds    = A.kdes ? A.kdes[(long long)s * A.kv_heads + kh] : 1.0f;
    const float vds    = A.vdes ? A.vdes[(long long)s * A.kv_heads + kh] : 1.0f;
    const float sscale = A.qscale * kds;

    const int  n      = lane & 15;
    const int  h      = lane >> 4;
    const int  rq     = wave * 16 + n;
    const int  pq     = rq / GQA;
    const int  gq     = rq - pq * GQA;
    const bool rval   = pq < npos;
    const int  posq   = qbase + pq;
    const int  prg_lo = (wave * 16) / GQA;
    const int  prg_hi = imin(npos - 1, (wave * 16 + 15) / GQA);
    const bool rg_ok  = prg_lo < npos;

    using QFrag = typename std::conditional<KV8 != 0, muse_v8h, muse_v8s>::type;
    QFrag qf[kHD / 16];
    {
        const uint16_t* qp = A.q + (long long)(tok0 + (rval ? pq : 0)) * A.q_rs +
                             (long long)(kh * GQA + gq) * A.q_hs + 8 * h;
#pragma unroll
        for (int kc = 0; kc < kHD / 16; ++kc) {
            const uint4 qw = rval ? *(const uint4*)(qp + kc * 16) : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (KV8 != 0) {
                const uint4 qh = make_uint4(bf16w_to_f16x2(qw.x), bf16w_to_f16x2(qw.y),
                                            bf16w_to_f16x2(qw.z), bf16w_to_f16x2(qw.w));
                qf[kc] = __builtin_bit_cast(muse_v8h, qh);
            } else {
                qf[kc] = __builtin_bit_cast(muse_v8s, qw);
            }
        }
    }

    muse_v8f oacc[kHD / 16];
#pragma unroll
    for (int mc = 0; mc < kHD / 16; ++mc)
#pragma unroll
        for (int e = 0; e < 8; ++e) oacc[mc][e] = 0.0f;
    float m_ref = -__builtin_inff();
    float l     = 0.0f;

    uint4    pk     = make_uint4(0u, 0u, 0u, 0u);
    uint4    pv0    = make_uint4(0u, 0u, 0u, 0u);
    uint4    pv1    = make_uint4(0u, 0u, 0u, 0u);
    unsigned psc    = 0u;
    bool     pre_ok = false;
    const int vtid  = tid - 256;
    const int stid  = tid - 384;

    auto fetch_kv = [&](int kt) __attribute__((always_inline)) {
        const int k0 = lo_a + kt * 16;
        const int lb = k0 >> 4;
        int blk = -1;
        if (lb < A.max_blocks && k0 < hi) blk = A.bt[(long long)s * A.bt_rs + lb];
        pre_ok = blk >= 0;
        const unsigned char* base =
            A.kv + ((long long)(pre_ok ? blk : 0) * A.kv_sb + (long long)kh * A.kv_sh) * ESZ;
        pk = make_uint4(0u, 0u, 0u, 0u);
        if (pre_ok && tid < NKI) {
            const int key = tid / NCH;
            const int ch  = tid - key * NCH;
            pk = wmma_ld_u4(base + key * SLOT + ch * 16);
        }
        pv0 = pv1 = make_uint4(0u, 0u, 0u, 0u);
        if (pre_ok && vtid >= 0 && vtid < NVI) {
            const int kp = vtid & 7;
            const int ch = vtid >> 3;
            const unsigned char* v0 = base + (2 * kp) * SLOT + kHD * ESZ + ch * 16;
            pv0 = wmma_ld_u4(v0);
            pv1 = wmma_ld_u4(v0 + SLOT);
        }
        if constexpr (KV8 != 0) {
            psc = 0u;
            if (pre_ok && stid >= 0 && stid < 16)
                psc = *(const unsigned*)(base + stid * SLOT + 2 * kHD);
        }
    };

    unsigned char* kb = reinterpret_cast<unsigned char*>(s_k);
    unsigned char* vb = reinterpret_cast<unsigned char*>(s_vt);
    if (kt_lo < kt_hi) fetch_kv(kt_lo);

    for (int kt = kt_lo; kt < kt_hi; ++kt) {
        const int  k0  = lo_a + kt * 16;
        const bool tok = pre_ok;
        lds_barrier();

        if (tid < NKI) {
            const int   key  = tid / NCH;
            const int   ch   = tid - key * NCH;
            const int   kk   = k0 + key;
            const bool  keep = tok && kk >= lo && kk < hi;
            const uint4 w    = keep ? pk : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (KV8 != 0) {
                const unsigned u0 = w.x ^ 0x80808080u, u1 = w.y ^ 0x80808080u;
                const unsigned u2 = w.z ^ 0x80808080u, u3 = w.w ^ 0x80808080u;
                uint4* dst = reinterpret_cast<uint4*>(kb + key * kWKS + ch * 32);
                dst[0] = make_uint4(i8_pair_to_f16x2(u0, u0, 0u, 1u), i8_pair_to_f16x2(u0, u0, 2u, 3u),
                                    i8_pair_to_f16x2(u1, u1, 0u, 1u), i8_pair_to_f16x2(u1, u1, 2u, 3u));
                dst[1] = make_uint4(i8_pair_to_f16x2(u2, u2, 0u, 1u), i8_pair_to_f16x2(u2, u2, 2u, 3u),
                                    i8_pair_to_f16x2(u3, u3, 0u, 1u), i8_pair_to_f16x2(u3, u3, 2u, 3u));
            } else {
                *reinterpret_cast<uint4*>(kb + key * kWKS + ch * 16) = w;
            }
        }
        if (vtid >= 0 && vtid < NVI) {
            const int   kp  = vtid & 7;
            const int   ch  = vtid >> 3;
            const int   ka2 = k0 + 2 * kp;
            const int   kb1 = ka2 + 1;
            const uint4 wa  = (tok && ka2 >= lo && ka2 < hi) ? pv0 : make_uint4(0u, 0u, 0u, 0u);
            const uint4 wb  = (tok && kb1 >= lo && kb1 < hi) ? pv1 : make_uint4(0u, 0u, 0u, 0u);
            unsigned d[CW];
            if constexpr (KV8 != 0) {
                const unsigned ia[4] = { wa.x, wa.y, wa.z, wa.w };
                const unsigned ib[4] = { wb.x, wb.y, wb.z, wb.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const unsigned ua = ia[q] ^ 0x80808080u;
                    const unsigned ub = ib[q] ^ 0x80808080u;
                    d[q * 4 + 0] = i8_pair_to_f16x2(ua, ub, 0u, 0u);
                    d[q * 4 + 1] = i8_pair_to_f16x2(ua, ub, 1u, 1u);
                    d[q * 4 + 2] = i8_pair_to_f16x2(ua, ub, 2u, 2u);
                    d[q * 4 + 3] = i8_pair_to_f16x2(ua, ub, 3u, 3u);
                }
            } else {
                const unsigned ia[4] = { wa.x, wa.y, wa.z, wa.w };
                const unsigned ib[4] = { wb.x, wb.y, wb.z, wb.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    d[2 * q + 0] = f16x2_clamped(__uint_as_float(ia[q] << 16),
                                                 __uint_as_float(ib[q] << 16));
                    d[2 * q + 1] = f16x2_clamped(__uint_as_float(ia[q] & 0xffff0000u),
                                                 __uint_as_float(ib[q] & 0xffff0000u));
                }
            }
            const int rot = 2 * ((lane >> 3) & 3);
            unsigned* col = reinterpret_cast<unsigned*>(vb + (ch * CW) * kWVS) + kp;
#pragma unroll
            for (int t = 0; t < CW; ++t) {
                const unsigned v0 = d[t];
                const unsigned v2 = d[(t + 2) % CW];
                const unsigned v4 = d[(t + 4) % CW];
                const unsigned v6 = d[(t + 6) % CW];
                const unsigned v  = rot == 0 ? v0 : rot == 2 ? v2 : rot == 4 ? v4 : v6;
                const int e = (t + rot) % CW;
                col[e * (kWVS / 4)] = v;
            }
        }
        if constexpr (KV8 != 0) {
            if (stid >= 0 && stid < 16) {
                const int kk = k0 + stid;
                s_sc[stid] = (tok && kk >= lo && kk < hi) ? psc : 0u;
            }
        }
        lds_barrier();
        if (kt + 1 < kt_hi) fetch_kv(kt + 1);

        if (!rg_ok || !tok) continue;
        if (A.causal && k0 > qbase + prg_hi) continue;
        if (A.window > 0 && (qbase + prg_lo) - (k0 + 15) >= A.window) continue;

        muse_v8f sacc;
#pragma unroll
        for (int e = 0; e < 8; ++e) sacc[e] = 0.0f;
        {
            const unsigned char* ka = kb + n * kWKS + 8 * h * 2;
#pragma unroll
            for (int kc = 0; kc < kHD / 16; ++kc) {
                const uint4 kw = *reinterpret_cast<const uint4*>(ka + kc * 32);
                if constexpr (KV8 != 0)
                    sacc = wmma_f16(__builtin_bit_cast(muse_v8h, kw), qf[kc], sacc);
                else
                    sacc = wmma_bf16(__builtin_bit_cast(muse_v8s, kw), qf[kc], sacc);
            }
        }

        if constexpr (KV8 != 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e)
                sacc[e] *= (float)__builtin_bit_cast(_Float16, (unsigned short)(s_sc[8 * h + e] & 0xffffu));
        }

        float mx = -__builtin_inff();
        const bool interior = rval && k0 >= lo && (k0 + 16) <= hi &&
                              (!A.causal || (k0 + 15) <= posq) &&
                              (A.window <= 0 || (posq - k0) < A.window);
        if (interior) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                sacc[e] *= sscale;
                mx = __builtin_fmaxf(mx, sacc[e]);
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int kk = k0 + 8 * h + e;
                bool vis = rval && kk >= lo && kk < hi;
                if (A.causal) vis = vis && (kk <= posq);
                if (A.window > 0) vis = vis && (posq - kk < A.window);
                sacc[e] = vis ? sacc[e] * sscale : -__builtin_inff();
                mx = __builtin_fmaxf(mx, sacc[e]);
            }
        }
        mx = __builtin_fmaxf(mx, r4d_xor_lane<16>(mx));

        if (__builtin_amdgcn_ballot_w32(rval && mx != -__builtin_inff()) != 0) {
            const bool grow = rval && (mx != -__builtin_inff()) &&
                              (m_ref == -__builtin_inff() || mx > m_ref + PGROW);
            if (__builtin_amdgcn_ballot_w32(grow) != 0) {
                const float corr = !grow ? 1.0f : (m_ref == -__builtin_inff() ? 0.0f : ex2(m_ref - mx));
                if (grow) m_ref = mx;
                l *= corr;
#pragma unroll
                for (int mc = 0; mc < kHD / 16; ++mc) oacc[mc] *= corr;
            }

            const float off = (m_ref == -__builtin_inff()) ? 0.0f : (PSHIFT - m_ref);
            float pe[8];
#pragma unroll
            for (int e = 0; e < 8; ++e)
                pe[e] = (sacc[e] == -__builtin_inff()) ? 0.0f : ex2(sacc[e] + off);

            unsigned pw[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) pw[q] = f16x2_exact(pe[2 * q], pe[2 * q + 1]);

#if defined(__GFX12__)
            const muse_v2h one = { (_Float16)1.0f, (_Float16)1.0f };
#pragma unroll
            for (int q = 0; q < 4; ++q)
                l = __builtin_amdgcn_fdot2(__builtin_bit_cast(muse_v2h, pw[q]), one, l, false);
#else
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const muse_v2h ph = __builtin_bit_cast(muse_v2h, pw[q]);
                l += (float)ph[0] + (float)ph[1];
            }
#endif

            muse_v8h pf = __builtin_bit_cast(muse_v8h, make_uint4(pw[0], pw[1], pw[2], pw[3]));
            if constexpr (KV8 != 0) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float p0 = (float)pf[e];
                    const float vs = (float)__builtin_bit_cast(_Float16, (unsigned short)(s_sc[8 * h + e] >> 16));
                    pf[e] = p0 != 0.0f ? (_Float16)(p0 * vs) : (_Float16)0.0f;
                }
            }

            const unsigned char* va = vb + n * kWVS + h * 16;
#pragma unroll
            for (int mc = 0; mc < kHD / 16; ++mc) {
                const uint4 vw = *reinterpret_cast<const uint4*>(va + mc * 16 * kWVS);
                oacc[mc] = wmma_f16(__builtin_bit_cast(muse_v8h, vw), pf, oacc[mc]);
            }
        }
    }

    const float lt2 = l + r4d_xor_lane<16>(l);
    if (!rval) return;
    if (A.n_split == 1) {
        const float inv = lt2 > 0.0f ? vds / lt2 : 0.0f;
        uint16_t* op = A.out + (long long)(tok0 + pq) * A.o_rs +
                       (long long)(kh * GQA + gq) * A.o_hs + 8 * h;
        const uint16_t* gp = GATED
            ? (A.gate + (long long)(tok0 + pq) * A.g_rs +
               (long long)(kh * GQA + gq) * A.g_hs + 8 * h)
            : nullptr;
#pragma unroll
        for (int mc = 0; mc < kHD / 16; ++mc) {
            float a0[4] = { oacc[mc][0] * inv, oacc[mc][1] * inv,
                            oacc[mc][2] * inv, oacc[mc][3] * inv };
            float a1[4] = { oacc[mc][4] * inv, oacc[mc][5] * inv,
                            oacc[mc][6] * inv, oacc[mc][7] * inv };
            if constexpr (GATED) {
                const uint4 gw = *reinterpret_cast<const uint4*>(gp + mc * 16);
                const uint2 lo2 = gate_pack4(a0, make_uint2(gw.x, gw.y));
                const uint2 hi2 = gate_pack4(a1, make_uint2(gw.z, gw.w));
                *reinterpret_cast<uint4*>(op + mc * 16) = make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
            } else {
                const uint2 lo2 = pack4(a0);
                const uint2 hi2 = pack4(a1);
                *reinterpret_cast<uint4*>(op + mc * 16) = make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
            }
        }
    } else {
        const long long slot = (((long long)tile * A.kv_heads + kh) * A.n_split + z) * R + rq;
        float* pp = A.part + slot * (kHD + 4);
        const float m_eff = (m_ref == -__builtin_inff()) ? -__builtin_inff() : (m_ref - PSHIFT);
        if (h == 0) {
            pp[kHD]     = m_eff;
            pp[kHD + 1] = lt2;
        }
        if (m_ref == -__builtin_inff()) return;
#pragma unroll
        for (int mc = 0; mc < kHD / 16; ++mc) {
            float* dst = pp + mc * 16 + 8 * h;
            *reinterpret_cast<float4*>(dst + 0) = make_float4(oacc[mc][0] * vds, oacc[mc][1] * vds,
                                                              oacc[mc][2] * vds, oacc[mc][3] * vds);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(oacc[mc][4] * vds, oacc[mc][5] * vds,
                                                              oacc[mc][6] * vds, oacc[mc][7] * vds);
        }
    }
}

template <int GQA, int KV8, bool GATED, class CH>
__global__ __launch_bounds__(kFlashPrefillNW * 32) void muse_attn_flash_prefill_kernel(MuseAttnArgs A) {
    if constexpr (CH::on) r4d_chain_wait();
    muse_attn_flash_prefill_body<GQA, KV8, GATED>(A);
    if constexpr (CH::on) r4d_chain_done();
}

static bool head_view(const RadTensor* t, int64_t heads, int64_t hd,
                      int64_t* rows, int64_t* rs, int64_t* hs) {
    if (!t || !t->data) return false;
    if (t->rank >= 3) {
        const uint32_t k = t->rank;
        if (t->shape[k - 1] != hd || t->shape[k - 2] != heads || t->stride[k - 1] != 1)
            return false;
        int64_t n = 1;
        for (uint32_t i = 0; i + 2 < k; ++i) n *= t->shape[i];
        for (uint32_t i = 0; i + 3 < k; ++i)
            if (t->shape[i] > 1 && t->stride[i] != t->stride[i + 1] * t->shape[i + 1])
                return false;
        *rows = n; *rs = t->stride[k - 3]; *hs = t->stride[k - 2];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] != heads * hd || t->stride[1] != 1) return false;
        *rows = t->shape[0]; *rs = t->stride[0]; *hs = hd;
        return true;
    }
    if (t->rank == 1) {
        if (t->shape[0] % (heads * hd)) return false;
        *rows = t->shape[0] / (heads * hd); *rs = heads * hd; *hs = hd;
        return true;
    }
    return false;
}

static inline int active_wpart_budget() {
    return r4d_chain_unbounded() ? kWPartBudgetUnbound : kWPartBudget;
}
static inline int64_t part_bytes() {
    return (int64_t)active_wpart_budget() * kWR * (kHD + 4) * (int64_t)sizeof(float);
}
static inline int64_t scratch_need() {
    return part_bytes() + (int64_t)kTinfoMax * 2 * (int64_t)sizeof(int);
}

static int env_attn_budget() {
    static const int v = [] {
        const char* s = std::getenv("R4D_MUSE_ATTN_BUDGET");
        if (!s || !*s) return 0;
        const int n = std::atoi(s);
        return n > 0 ? (n > kPartBudget ? kPartBudget : n) : 0;
    }();
    return v;
}

/* R4D_MUSE_ATTN_WMMA toggle (read per launch for clean live A/B and unit testing):
 *   0 / off / false : force scalar split-KV path
 *   2 / force       : force WMMA path whenever GQA in {16, 8} and 16B aligned
 *   1 / on / unset  : auto (default ON for GQA in {16, 8} when q_len >= 5 or full-layer ctx >= 2048) */
static int env_attn_wmma() {
    const char* s = std::getenv("R4D_MUSE_ATTN_WMMA");
    if (!s || !*s) return 1;
    if (std::strcmp(s, "0") == 0 || std::strcmp(s, "off") == 0 || std::strcmp(s, "false") == 0)
        return 0;
    if (std::strcmp(s, "3") == 0 || std::strcmp(s, "wmma8") == 0)
        return 3;
    if (std::strcmp(s, "2") == 0 || std::strcmp(s, "force") == 0 || std::strcmp(s, "always") == 0)
        return 2;
    return 1;
}

template <int GQA, int KV8, bool TREE, bool GATED, bool ROT = false>
static int launch_muse_attn(const RadArgs* a, RadStream stream) {
    static_assert(!ROT || GATED, "ROT requires GATED");
    constexpr int BQ     = kR / GQA;
    constexpr int ESZ    = KV8 ? 1 : 2;
    constexpr int SLOT_E = 2 * kHD + (KV8 ? 4 : 0);
    constexpr int kMinOpds = 8 + (GATED ? 1 : 0) + (TREE ? 1 : 0) + (ROT ? 1 : 0);
    if (!a || a->n_t < kMinOpds) return R4D_NO(RAD_E_INVAL);

    const RadTensor* q   = r4d_opt(a, 0);
    const RadTensor* kv  = r4d_opt(a, 1);
    const RadTensor* bt  = r4d_opt(a, 2);
    const RadTensor* su  = r4d_opt(a, 3);
    const RadTensor* kd  = r4d_opt(a, 4);
    const RadTensor* vd  = r4d_opt(a, 5);
    const RadTensor* cu  = r4d_opt(a, 6);
    const RadTensor* gt  = GATED ? r4d_opt(a, 7) : nullptr;
    const RadTensor* o   = r4d_opt(a, GATED ? 8 : 7);
    const RadTensor* tp  = TREE ? r4d_opt(a, GATED ? 9 : 8) : nullptr;
    const RadTensor* suh = ROT ? r4d_opt(a, TREE ? 10 : 9) : nullptr;
    if (!q || !kv || !bt || !su || !o) return R4D_NO(RAD_E_INVAL);
    if (GATED && (!gt || !gt->data)) return R4D_NO(RAD_E_INVAL);
    if (TREE && (!tp || !tp->data)) return R4D_NO(RAD_E_INVAL);
    if (ROT && (!suh || !suh->data)) return R4D_NO(RAD_E_INVAL);

    const long long causal = r4d_geti_or(a, "causal", 1);
    if (r4d_geti_or(a, "head_dim", kHD) != kHD || r4d_geti_or(a, "gqa", GQA) != GQA ||
        r4d_geti_or(a, "block_size", 16) != 16)
        return R4D_NO(RAD_E_SHAPE);
    if ((GATED || TREE) ? (causal != 1) : (causal != 0 && causal != 1))
        return R4D_NO(RAD_E_SHAPE);
    const long long window = r4d_geti_or(a, "window", 0);
    if (window < 0 || window > (1ll << 30)) return R4D_NO(RAD_E_SHAPE);

    if (q->dtype != RAD_BF16 || o->dtype != (uint32_t)(ROT ? RAD_F16 : RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    if (GATED && gt->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (ROT && (suh->dtype != RAD_F16 || !r4d_contig(suh))) return R4D_NO(RAD_E_DTYPE);
    if (kv->dtype != (uint32_t)(KV8 ? RAD_I8 : RAD_BF16)) return R4D_NO(RAD_E_DTYPE);
    if (bt->dtype != RAD_I32 || su->dtype != RAD_I32 || (cu && cu->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);
    if (TREE && (tp->dtype != RAD_I32 || !r4d_contig(tp))) return R4D_NO(RAD_E_DTYPE);
    if ((kd && kd->dtype != RAD_F32) || (vd && vd->dtype != RAD_F32))
        return R4D_NO(RAD_E_DTYPE);

    if (kv->rank != 4 || kv->shape[2] != 16 || kv->shape[3] != SLOT_E) return R4D_NO(RAD_E_SHAPE);
    if (kv->stride[3] != 1 || kv->stride[2] != SLOT_E) return R4D_NO(RAD_E_STRIDE);
    const int64_t kvh = kv->shape[1];
    if (kvh <= 0 || kvh > 65535) return R4D_NO(RAD_E_SHAPE);
    const int64_t qh = kvh * GQA;

    int64_t rows = 0, q_rs = 0, q_hs = 0;
    int64_t grows = 0, g_rs = 0, g_hs = 0;
    int64_t orows = 0, o_rs = 0, o_hs = 0;
    if (!head_view(q, qh, kHD, &rows, &q_rs, &q_hs))
        return R4D_NO(RAD_E_SHAPE);
    if constexpr (ROT) {
        /* aq_f16 may have row stride wider than q_dim (shared multi-plane buffer). */
        if (o->rank == 2 && o->stride[1] == 1 && o->shape[1] >= qh * kHD && o->stride[0] >= qh * kHD) {
            orows = o->shape[0];
            o_rs  = o->stride[0];
            o_hs  = kHD;
        } else if (!head_view(o, qh, kHD, &orows, &o_rs, &o_hs)) {
            return R4D_NO(RAD_E_SHAPE);
        }
        if (r4d_numel(suh) != qh * kHD) return R4D_NO(RAD_E_SHAPE);
    } else {
        if (!head_view(o, qh, kHD, &orows, &o_rs, &o_hs))
            return R4D_NO(RAD_E_SHAPE);
    }
    if (GATED && !head_view(gt, qh, kHD, &grows, &g_rs, &g_hs))
        return R4D_NO(RAD_E_SHAPE);
    if ((GATED && grows < rows) || orows < rows) return R4D_NO(RAD_E_SHAPE);
    if (TREE && r4d_numel(tp) < rows) return R4D_NO(RAD_E_SHAPE);
    const int64_t n_seq = r4d_numel(su);
    if (rows == 0) return RAD_OK;
    if (n_seq <= 0 || n_seq > (1 << 24)) return R4D_NO(RAD_E_SHAPE);

    int64_t max_blocks = 0, bt_rs = 0;
    if (bt->rank >= 2) {
        if (bt->stride[bt->rank - 1] != 1) return R4D_NO(RAD_E_STRIDE);
        max_blocks = bt->shape[bt->rank - 1];
        bt_rs = bt->stride[bt->rank - 2];
        if (max_blocks <= 0 || max_blocks > (1 << 26)) return R4D_NO(RAD_E_SHAPE);
        if (r4d_numel(bt) / max_blocks < n_seq) return R4D_NO(RAD_E_SHAPE);
    } else {
        max_blocks = r4d_numel(bt) / n_seq;
        bt_rs = max_blocks;
        if (max_blocks <= 0 || max_blocks > (1 << 26)) return R4D_NO(RAD_E_SHAPE);
    }
    if ((kd && r4d_numel(kd) < n_seq * kvh) || (vd && r4d_numel(vd) < n_seq * kvh))
        return R4D_NO(RAD_E_SHAPE);

    if (!rad_ptr_aligned(q->data, 8) || !rad_ptr_aligned(o->data, 8) ||
        ((q_rs | q_hs | o_rs | o_hs) & 3) != 0)
        return R4D_NO(RAD_E_ALIGN);
    if (GATED && (!rad_ptr_aligned(gt->data, 8) || ((g_rs | g_hs) & 3) != 0))
        return R4D_NO(RAD_E_ALIGN);
    if (ROT && (!rad_ptr_aligned(suh->data, 8) || !rad_ptr_aligned(o->data, 16) || (o_rs & 7) != 0))
        return R4D_NO(RAD_E_ALIGN);
    if (!rad_ptr_aligned(kv->data, 16) ||
        ((kv->stride[0] * ESZ) & 15) != 0 || ((kv->stride[1] * ESZ) & 15) != 0)
        return R4D_NO(RAD_E_ALIGN);

    int64_t qmax_est = 0;
    if (!cu) {
        if (rows % n_seq) return R4D_NO(RAD_E_SHAPE);
        qmax_est = rows / n_seq;
    } else {
        if (r4d_numel(cu) != n_seq + 1) return R4D_NO(RAD_E_SHAPE);
        qmax_est = r4d_geti_or(a, "q_len", rows);
        if (qmax_est <= 0 || qmax_est > rows) qmax_est = rows;
    }

    constexpr bool kWmmaCapable = (GQA == 16 || GQA == 8 || GQA == 4);
    constexpr int  kWBQ_G       = kWmmaCapable ? (kWR / GQA) : 1;
    const int wmma_mode = kWmmaCapable ? env_attn_wmma() : 0;
    const bool wmma_aligned =
        rad_ptr_aligned(q->data, 16) && rad_ptr_aligned(o->data, 16) &&
        ((q_rs | q_hs | o_rs | o_hs) & 7) == 0 &&
        (!GATED || (rad_ptr_aligned(gt->data, 16) && ((g_rs | g_hs) & 7) == 0)) &&
        (!ROT || rad_ptr_aligned(suh->data, 16));
    const int64_t span_est = window > 0 ? window + kWBQ_G
                                        : r4d_geti_or(a, "max_ctx", max_blocks * 16);
    /* Auto (mode 1) also takes sliding-window GQA=8/16/4 decode at q=1..4: attn_wmma_body masks
     * padded positions with rval (Q load, FWHT epilogue, split-K partials all guarded), so a
     * partial 16-position tile is exact; KV reuse is 4x the scalar BQ=4 tile there. */
    const bool use_wmma =
        kWmmaCapable && wmma_aligned &&
        ((wmma_mode == 2 || wmma_mode == 3) ||
         (wmma_mode == 1 && (qmax_est >= 5 || (window == 0 && span_est >= 2048) ||
                             (window > 0 && qmax_est <= 4))));
    const bool use_flash_pf =
        !TREE && !ROT && (GQA == 16 || GQA == 8) && (causal == 1) &&
        use_wmma && (wmma_mode != 3) &&
        (qmax_est >= 64) && (rows >= n_seq * 32);

    const bool unbounded = r4d_chain_unbounded();
    constexpr int kFlashBQ_G = (GQA == 16 || GQA == 8) ? (kFlashPrefillR / GQA) : 1;
    const int bq_use = use_flash_pf ? kFlashBQ_G : (use_wmma ? kWBQ_G : BQ);
    const int bk_use = use_wmma ? kWBK : kBK;
    const int flash_part_cap = active_wpart_budget() / (kFlashPrefillR / kWR);
    const int part_cap = use_flash_pf ? flash_part_cap : (use_wmma ? active_wpart_budget() : kPartBudget);

    int64_t nt = 0, tps = 0, qlen_u = 0;
    if (!cu) {
        qlen_u = rows / n_seq;
        tps = (qlen_u + bq_use - 1) / bq_use;
        nt = n_seq * tps;
    } else {
        const int64_t b1 = (rows + n_seq * (bq_use - 1)) / bq_use;
        const int64_t b2 = n_seq * ((qmax_est + bq_use - 1) / bq_use);
        nt = b1 < b2 ? b1 : b2;
    }
    if (nt <= 0) return RAD_OK;
    if (nt > 0x7fffffff) return R4D_NO(RAD_E_SHAPE);

    /* Keep chained split-KV launches inside v2.13.0 chain_room() (<= 384 waves / <= 128 blocks
     * on 64-CU gfx1201) by default: 32 blocks (256 waves) for sliding window chains directly
     * behind 16-block muse_qk_norm_rope_kv (128 + 256 = 384 waves); 48 blocks (384 waves) for
     * full attention. When RADIANCE_CHAIN_UNBOUNDED=1, lift the cap to part_cap (128 WMMA blocks /
     * 192 scalar blocks), bounded by scratch_need() and kMaxSplit. */
    const bool chain = (r4d_geti_or(a, "chain", 0) != 0) &&
                       (!use_flash_pf || (nt * kvh <= (unbounded ? 32 : 12)));
    int budget = env_attn_budget();
    if (budget <= 0) {
        if (use_flash_pf)        budget = chain && !unbounded ? 12 : part_cap;
        else if (chain && !unbounded) budget = (window > 0) ? 32 : 48;
        else                     budget = part_cap;
    }
    if (budget > part_cap) budget = part_cap;

    int64_t ns = 1;
    const int64_t pairs = nt * kvh;
    if (nt <= kTinfoMax && pairs < budget) {
        ns = budget / pairs;
        if (ns > kMaxSplit) ns = kMaxSplit;
        const int64_t span = window > 0 ? window + bq_use
                                        : r4d_geti_or(a, "max_ctx", max_blocks * 16);
        const int64_t nkt = (span + bk_use - 1) / bk_use + 1;
        if (ns > nkt / 2) ns = nkt / 2;
        if (ns < 1) ns = 1;
        /* Small-q decode: 48 tiny splits + merge costs more than the KV reuse saves (q<=2 -> 8
         * splits, q<=16 -> 16); the nkt/2 cap above already bounds long windows. */
        if (ns > 8 && qmax_est <= 2) ns = 8;
        if (ns > 16 && qmax_est <= 16) ns = 16;
        if (ns > 1 && (!a->scratch || a->scratch_bytes < scratch_need() ||
                       !rad_ptr_aligned(a->scratch, 16)))
            ns = 1;
    }

    MuseAttnArgs A{};
    A.q       = (const uint16_t*)q->data;        A.q_rs  = q_rs;  A.q_hs  = q_hs;
    A.kv      = (const unsigned char*)kv->data;  A.kv_sb = kv->stride[0]; A.kv_sh = kv->stride[1];
    A.bt      = (const int*)bt->data;            A.bt_rs = bt_rs;
    A.seqused = (const int*)su->data;
    A.cu      = cu ? (const int*)cu->data : nullptr;
    A.kdes    = kd ? (const float*)kd->data : nullptr;
    A.vdes    = vd ? (const float*)vd->data : nullptr;
    A.gate    = GATED ? (const uint16_t*)gt->data : nullptr;
    A.g_rs    = GATED ? g_rs : 0;
    A.g_hs    = GATED ? g_hs : 0;
    A.suh     = ROT ? (const uint16_t*)suh->data : nullptr;
    A.out     = (uint16_t*)o->data;              A.o_rs  = o_rs;  A.o_hs  = o_hs;
    A.tpar    = TREE ? (const int*)tp->data : nullptr;
    A.part    = ns > 1 ? (float*)a->scratch : nullptr;
    A.tinfo   = ns > 1 ? (int*)((char*)a->scratch + part_bytes()) : nullptr;
    const double scale = r4d_getf(a, "scale", 1.0 / std::sqrt((double)kHD));
    A.qscale     = (float)(scale * 1.4426950408889634);
    A.max_blocks = (int)max_blocks;
    A.n_seq      = (int)n_seq;
    A.q_len      = (int)qlen_u;
    A.tps        = (int)tps;
    A.kv_heads   = (int)kvh;
    A.window     = (int)window;
    A.causal     = (int)causal;
    A.n_split    = (int)ns;
    A.n_tiles    = (int)nt;

    const int64_t total_blocks = pairs * ns;
    if (pairs > 0x7fffffff || total_blocks > 0x7fffffff) return R4D_NO(RAD_E_SHAPE);
    const dim3 grid((uint32_t)total_blocks);
    const dim3 mgrid((uint32_t)pairs);
    if constexpr ((GQA == 16 || GQA == 8) && !TREE && !ROT) {
        if (use_flash_pf) {
            int rc = chain
                ? R4D_EMIT(stream, (muse_attn_flash_prefill_kernel<GQA, KV8, GATED, r4dchain>),
                           grid, dim3(kFlashPrefillNW * 32), 0, A)
                : R4D_EMIT(stream, (muse_attn_flash_prefill_kernel<GQA, KV8, GATED, R4dUnchained>),
                           grid, dim3(kFlashPrefillNW * 32), 0, A);
            if (rc != RAD_OK) return rc;
            if (ns > 1) {
                rc = chain
                    ? R4D_EMIT(stream, (r4dchain_muse_merge<GQA, GATED, kFlashPrefillR, false>),
                               mgrid, dim3(kThreads), 0, A)
                    : R4D_EMIT(stream, (muse_merge_kernel<GQA, GATED, kFlashPrefillR, false>),
                               mgrid, dim3(kThreads), 0, A);
            }
            return rc;
        }
    }
    if constexpr (GQA == 16 || GQA == 8 || GQA == 4) {
        if (use_wmma) {
            int rc = chain
                ? R4D_EMIT(stream, (r4dchain_muse_attn_wmma<GQA, KV8, TREE, GATED, ROT>), grid, dim3(kThreads), 0, A)
                : R4D_EMIT(stream, (muse_attn_wmma_kernel<GQA, KV8, TREE, GATED, ROT>),   grid, dim3(kThreads), 0, A);
            if (rc != RAD_OK) return rc;
            if (ns > 1) {
                rc = chain
                    ? R4D_EMIT(stream, (r4dchain_muse_merge<GQA, GATED, kWR, ROT>), mgrid, dim3(kThreads), 0, A)
                    : R4D_EMIT(stream, (muse_merge_kernel<GQA, GATED, kWR, ROT>),   mgrid, dim3(kThreads), 0, A);
            }
            return rc;
        }
    }

    int rc = chain
        ? R4D_EMIT(stream, (r4dchain_muse_attn<GQA, KV8, TREE, GATED, ROT>), grid, dim3(kThreads), 0, A)
        : R4D_EMIT(stream, (muse_attn_kernel<GQA, KV8, TREE, GATED, ROT>),   grid, dim3(kThreads), 0, A);
    if (rc != RAD_OK) return rc;
    if (ns > 1) {
        rc = chain
            ? R4D_EMIT(stream, (r4dchain_muse_merge<GQA, GATED, kR, ROT>), mgrid, dim3(kThreads), 0, A)
            : R4D_EMIT(stream, (muse_merge_kernel<GQA, GATED, kR, ROT>),   mgrid, dim3(kThreads), 0, A);
    }
    return rc;
}

}  /* namespace muse_attn */

extern "C" int64_t r4d_rad_muse_attn_paged_gate_scratch(const RadArgs*) {
    return muse_attn::scratch_need();
}

/* Trunk fused sigmoid-gate attention (gqa=16 TP1/TP2, gqa=8 TP4). */
extern "C" int r4d_rad_muse_attn_paged_gate_gqa16_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<16, 0, false, true>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gate_gqa16_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<16, 1, false, true>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gate_gqa8_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<8, 0, false, true>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gate_gqa8_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<8, 1, false, true>(a, s);
}

/* Trunk fused sigmoid-gate + suh + FWHT128 -> aq_f16 attention (gqa=16 TP1/TP2, gqa=8 TP4). */
extern "C" int r4d_rad_muse_attn_paged_gate_rot_gqa16_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<16, 0, false, true, true>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gate_rot_gqa16_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<16, 1, false, true, true>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gate_rot_gqa8_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<8, 0, false, true, true>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gate_rot_gqa8_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<8, 1, false, true, true>(a, s);
}

/* Trunk fused sigmoid-gate DFlash-2 tree verify attention (gqa=16 TP1/TP2, gqa=8 TP4). */
extern "C" int r4d_rad_muse_attn_paged_gate_tree_gqa16_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<16, 0, true, true>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gate_tree_gqa16_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<16, 1, true, true>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gate_tree_gqa8_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<8, 0, true, true>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gate_tree_gqa8_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<8, 1, true, true>(a, s);
}

/* Trunk fused sigmoid-gate + suh + FWHT128 -> aq_f16 tree verify attention (gqa=16/8). */
extern "C" int r4d_rad_muse_attn_paged_gate_tree_rot_gqa16_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<16, 0, true, true, true>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gate_tree_rot_gqa16_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<16, 1, true, true, true>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gate_tree_rot_gqa8_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<8, 0, true, true, true>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gate_tree_rot_gqa8_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<8, 1, true, true, true>(a, s);
}

/* Stock-schema attn_paged_qrow_tree (non-gated fallback for --draft-tree, gqa=16 and gqa=8). */
extern "C" int r4d_rad_muse_attn_qrow_tree_gqa16_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<16, 0, true, false>(a, s);
}
extern "C" int r4d_rad_muse_attn_qrow_tree_gqa16_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<16, 1, true, false>(a, s);
}
extern "C" int r4d_rad_muse_attn_qrow_tree_gqa8_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<8, 0, true, false>(a, s);
}
extern "C" int r4d_rad_muse_attn_qrow_tree_gqa8_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<8, 1, true, false>(a, s);
}

/* Stock-schema attn_paged (chained split-KV + WMMA decode/verify for gqa=16/8 under a8g128 aq_o). */
extern "C" int r4d_rad_muse_attn_paged_gqa16_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<16, 0, false, false>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gqa16_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<16, 1, false, false>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gqa8_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<8, 0, false, false>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gqa8_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<8, 1, false, false>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gqa4_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<4, 0, false, false>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gqa4_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<4, 1, false, false>(a, s);
}
