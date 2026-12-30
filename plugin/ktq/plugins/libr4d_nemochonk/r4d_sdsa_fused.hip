// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_sdsa_fused.hip: Chained RDNA 4 SDSA Lightning Indexer accelerators (gfx12xx).
 *
 *   1. sdsa_dense_slots:
 *      Generates dense causal slot lists matching dsa_token_select (window=0) when all live
 *      causal keys fit inside topk (context <= 2048).
 *
 *   2. sdsa_idx_k_store_gate:
 *      Fuses k_norm (LayerNorm n=128), exact ceil_pow2 E4M3 quantization, paged U8 KV store,
 *      and optional BF16-to-F32 head-weight cast into one wave32 per row (zero LDS).
 *
 *   3. layernorm_had_quant_i8g:
 *      Runs single-pass register-cached LayerNorm(n=3072), FWHT128, and symmetric int8
 *      quantization (group = 128 or 256) for long-context SDSA q_input_norm.
 *
 *   4. sdsa_dense_prep:
 *      Fuses kv_store_fp8ds, idx_wkw[0..127] GEMM, k_norm/store, and sdsa_dense_slots into one
 *      chained launch for M <= 64 short-context steps.
 *
 *   5. sdsa_sparse_prep:
 *      Fuses kv_store_fp8ds, idx_wkw[0..128+heads-1] GEMM, k_norm/store, and optional BF16-to-F32
 *      head-weight gate cast into one chained launch for M <= 64 long-context (ctx > 2048) steps.
 */

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_q8.h"
#include "r4d_plugin.h"

namespace {

constexpr float kE4m3Max = 448.0f;

bool sdsa_chain_unbounded() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_CHAIN_UNBOUNDED");
        return !(e && e[0] == '0' && !e[1]);
    }();
    return on;
}

typedef __bf16 sdsa_v2bf __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float s_bfdot2(uint32_t a, uint32_t b, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(sdsa_v2bf, a),
                                           __builtin_bit_cast(sdsa_v2bf, b), acc, false);
}

__device__ __forceinline__ float s_wave_sum_f(float v) {
    v = r4d_dpp_xor_add<0x161>(v);
    v = r4d_dpp_xor_add<0x162>(v);
    v = r4d_dpp_xor_add<0x164>(v);
    v = r4d_dpp_xor_add<0x168>(v);
    v += swap16(v);
    return v;
}

__device__ __forceinline__ float s_halfwave_max_f(float v) {
    return r4d_xor_max<16>(v);
}

__device__ __forceinline__ float s_wave_max_f(float v) {
    return r4d_wave_max(v);
}

__device__ __forceinline__ uint16_t s_rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}

__device__ __forceinline__ float s_ceil_pow2_bits(float x) {
    const uint32_t u = (__builtin_bit_cast(uint32_t, x) + 0x7FFFFFu) & 0x7F800000u;
    return __builtin_bit_cast(float, u);
}

__device__ __forceinline__ float s_clamp448(float x) {
    return fminf(fmaxf(x, -kE4m3Max), kE4m3Max);
}

__device__ __forceinline__ uint32_t s_e4m3_pack4(float a, float b, float c, float d, float inv) {
    int pk = __builtin_amdgcn_cvt_pk_fp8_f32(s_clamp448(a * inv), s_clamp448(b * inv), 0, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(s_clamp448(c * inv), s_clamp448(d * inv), pk, true);
    return (uint32_t)pk;
}

template <bool WF32>
__device__ __forceinline__ float s_ldw(const void* p, uint32_t i) {
    if constexpr (WF32) return ((const float*)p)[i];
    return bf16_to_f32(((const uint16_t*)p)[i]);
}

/* Exact 128-wide FWHT over 16 sub-lanes x 8 elements/lane (bit 0 -> 6 order). */
__device__ __forceinline__ void s_fwht128_8(float (&v)[8], int lane) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i]     = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
    r4d_fwht_xstage<8, 1>(v, lane);
    r4d_fwht_xstage<8, 2>(v, lane);
    r4d_fwht_xstage<8, 4>(v, lane);
    r4d_fwht_xstage<8, 8>(v, lane);
}

/* ===================================================================== 1. sdsa_dense_slots */

constexpr int kDenseThr   = 256;
constexpr int kDenseWaves = kDenseThr / 32;
constexpr int kMaxDensePg = 256; /* supports topk up to 4096 at block_size=16 */

template <class CH>
__global__ __launch_bounds__(kDenseThr)
void sdsa_dense_slots_kernel(
    const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu,
    int32_t*       __restrict__ slots,
    int32_t*       __restrict__ length,
    int M, int nb, int bs, int topk, int nseq,
    int64_t bt_rs, int64_t bt_cs, int64_t pos_s, int64_t cu_s, int64_t o_ld, int64_t len_s)
{
    if constexpr (CH::on) r4d_chain_wait();

    __shared__ int      sh_seq;
    __shared__ int      sh_any_neg;
    __shared__ int32_t  sh_pg[kMaxDensePg];
    __shared__ uint32_t sh_wcnt[kDenseWaves];

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int wave = t >> 5;
    const int lane = t & 31;

    if (m < M) {
        if (t == 0) { sh_seq = -1; sh_any_neg = 0; }
        lds_barrier();
        for (int i = t; i < nseq; i += kDenseThr) {
            if (m >= cu[(int64_t)i * cu_s] && m < cu[(int64_t)(i + 1) * cu_s]) sh_seq = i;
        }
        lds_barrier();

        const int seq = sh_seq;
        const int p   = (seq >= 0) ? pos[(int64_t)m * pos_s] : -1;
        int32_t* const ou = slots + (size_t)m * o_ld;

        if (seq < 0 || p < 0) {
            for (int i = t; i < topk; i += kDenseThr) ou[i] = -1;
            if (t == 0) length[(int64_t)m * len_s] = 0;
        } else {
            const int max_tok = nb * bs;
            const int rem_end = min(min(p + 1, max_tok), topk);
            const int need_pg = (rem_end + bs - 1) / bs;
            const int32_t* const tb = bt + (size_t)seq * bt_rs;

            if (need_pg <= kMaxDensePg) {
                for (int pg_i = t; pg_i < need_pg; pg_i += kDenseThr) {
                    const int32_t pg = tb[(int64_t)pg_i * bt_cs];
                    sh_pg[pg_i] = pg;
                    if (pg < 0) sh_any_neg = 1;
                }
            } else {
                if (t == 0) sh_any_neg = 1;
            }
            lds_barrier();

            if (!sh_any_neg) {
                for (int i = t; i < topk; i += kDenseThr) {
                    if (i < rem_end) {
                        const int pg_i = i / bs;
                        ou[i] = sh_pg[pg_i] * bs + (i - pg_i * bs);
                    } else {
                        ou[i] = -1;
                    }
                }
                if (t == 0) length[(int64_t)m * len_s] = rem_end;
            } else {
                /* Rare fallback: compact out any invalid (-1) pages in ascending token order. */
                uint32_t out_n = 0;
                for (int b0 = 0; b0 < rem_end; b0 += kDenseThr) {
                    const int b = b0 + t;
                    int32_t sl = -1;
                    if (b < rem_end) {
                        const int32_t pg = tb[(int64_t)(b / bs) * bt_cs];
                        if (pg >= 0) sl = pg * bs + (b % bs);
                    }
                    const uint64_t mask = __ballot(sl >= 0);
                    if (lane == 0) sh_wcnt[wave] = (uint32_t)__popcll(mask);
                    lds_barrier();
                    uint32_t off = 0, tot = 0;
#pragma unroll
                    for (int w = 0; w < kDenseWaves; ++w) {
                        const uint32_t c = sh_wcnt[w];
                        if (w < wave) off += c;
                        tot += c;
                    }
                    const uint64_t below = (1ull << lane) - 1ull;
                    if (sl >= 0) {
                        const uint32_t dst = out_n + off + (uint32_t)__popcll(mask & below);
                        if (dst < (uint32_t)topk) ou[dst] = sl;
                    }
                    out_n += tot;
                    lds_barrier();
                }
                for (int i = (int)out_n + t; i < topk; i += kDenseThr) ou[i] = -1;
                if (t == 0) length[(int64_t)m * len_s] = (int32_t)min((int)out_n, topk);
            }
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================= 2. sdsa_idx_k_store_gate */

/* 4 rows per 128-thread block (1 wave32 per row, 4 elems/lane = 128 key dims, zero LDS). */
template <bool WF32, class CH>
__global__ __launch_bounds__(128)
void sdsa_idx_k_store_gate_kernel(
    const uint16_t* __restrict__ kw,
    const void*     __restrict__ w,
    const void*     __restrict__ b,
    const int32_t*  __restrict__ sm,
    uint8_t*        __restrict__ cache,
    float*          __restrict__ gate,
    int M, int heads, int bs, int64_t pages, float eps,
    int64_t kw_ld, int64_t smp, int64_t cp, int64_t ct, int64_t gate_ld)
{
    if constexpr (CH::on) r4d_chain_wait();

    const int lane = (int)threadIdx.x & 31;
    const int m    = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (m < M) {
        const uint16_t* const row = kw + (int64_t)m * kw_ld;
        const uint32_t c0 = (uint32_t)(lane * 4);
        float v[4];
        if ((((uintptr_t)row) & 7u) == 0u) {
            const uint2 u = *(const uint2*)(row + c0);
            v[0] = bf16_to_f32((uint16_t)(u.x & 0xffffu));
            v[1] = bf16_to_f32((uint16_t)(u.x >> 16));
            v[2] = bf16_to_f32((uint16_t)(u.y & 0xffffu));
            v[3] = bf16_to_f32((uint16_t)(u.y >> 16));
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) v[k] = bf16_to_f32(row[c0 + (uint32_t)k]);
        }

        const float mean = s_wave_sum_f(v[0] + v[1] + v[2] + v[3]) * (1.0f / 128.0f);
        float d[4];
        float vv = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            d[k] = v[k] - mean;
            vv = fmaf(d[k], d[k], vv);
        }
        const float inv_std = rsqrtf(s_wave_sum_f(vv) * (1.0f / 128.0f) + eps);

        /* Exact bit-parity with layernorm(-> bf16) followed by dsa_quant(bf16 -> e4m3). */
        float qv[4];
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t c = c0 + (uint32_t)k;
            float y = d[k] * inv_std * s_ldw<WF32>(w, c);
            if (b) y += s_ldw<WF32>(b, c);
            const float qb = bf16_to_f32(s_rne_bf16(y));
            qv[k] = qb;
            amax = fmaxf(amax, fabsf(qb));
        }

        amax = s_wave_max_f(amax);
        const float sc   = s_ceil_pow2_bits(__fdiv_rn(amax, kE4m3Max));
        const float qinv = (sc == 0.0f) ? 0.0f : __fdiv_rn(1.0f, sc);
        const uint32_t pk = s_e4m3_pack4(qv[0], qv[1], qv[2], qv[3], qinv);

        const int32_t slot = sm[(int64_t)m * smp];
        if (slot >= 0 && (int64_t)slot < pages * bs) {
            const int64_t page = (int64_t)(slot / bs);
            const int64_t off  = (int64_t)(slot % bs);
            uint8_t* const dst = cache + page * cp + off * ct;
            *(uint32_t*)(dst + lane * 4) = pk;
            if (lane == 0) *(float*)(dst + 128) = sc;
        }

        if (gate && lane < heads) {
            gate[(int64_t)m * gate_ld + lane] = bf16_to_f32(row[128 + lane]);
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* =============================================================== 3. layernorm_had_quant_i8g */

template <int DIM, bool WF32, int SUB, class CH>
__global__ __launch_bounds__((DIM / (256 * (DIM == 5632 ? 2 : 1))) * 32)
void layernorm_had_quant_i8g_kernel(
    const uint16_t* __restrict__ x,
    const void*     __restrict__ w,
    const void*     __restrict__ b,
    int8_t*         __restrict__ q8,
    float*          __restrict__ s8,
    uint16_t*       __restrict__ xo,
    uint32_t M, float eps, int64_t x_ld, int64_t q_ld, int64_t sc_ld, int64_t xo_ld)
{
    static_assert(DIM == 3072 || DIM == 5632, "DIM must be 3072 or 5632");
    constexpr int kSub   = (DIM == 5632) ? 2 : 1;
    constexpr int kWaves = DIM / (256 * kSub);  /* 12 (n=3072) or 11 (n=5632, 2 sub-chunks/wave) */
    constexpr float kInvDim = 1.0f / (float)DIM;
    if constexpr (CH::on) r4d_chain_wait_vec();

    __shared__ float s_sum[kWaves];
    __shared__ float s_var[kWaves];

    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);

    for (uint32_t row = blockIdx.x; row < M; row += gridDim.x) {
        float v[kSub][8];
        float s = 0.0f;
#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) {
            const uint32_t c0 = ((uint32_t)(wave * kSub + sub) * 32u + (uint32_t)lane) * 8u;
            const uint4 xv = *(const uint4*)(x + (int64_t)row * x_ld + c0);
            const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float f0 = bf16_to_f32((uint16_t)xw[j]);
                const float f1 = bf16_to_f32((uint16_t)(xw[j] >> 16));
                v[sub][2 * j]     = f0;
                v[sub][2 * j + 1] = f1;
                s += f0 + f1;
            }
        }
        s = s_wave_sum_f(s);
        if (lane == 0) s_sum[wave] = s;
        lds_barrier();
        float tot = 0.0f;
#pragma unroll
        for (int q = 0; q < kWaves; ++q) tot += s_sum[q];
        const float mean = tot * kInvDim;

        float vv = 0.0f;
#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[sub][j] -= mean;
                vv = fmaf(v[sub][j], v[sub][j], vv);
            }
        }
        vv = s_wave_sum_f(vv);
        if (lane == 0) s_var[wave] = vv;
        lds_barrier();
        float vtot = 0.0f;
#pragma unroll
        for (int q = 0; q < kWaves; ++q) vtot += s_var[q];
        const float inv = rsqrtf(vtot * kInvDim + eps);

#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) {
            const int sub_wave = wave * kSub + sub;
            const uint32_t c0 = ((uint32_t)sub_wave * 32u + (uint32_t)lane) * 8u;
            uint16_t ob[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t c = c0 + (uint32_t)j;
                float y = v[sub][j] * inv * s_ldw<WF32>(w, c);
                if (b) y += s_ldw<WF32>(b, c);
                const uint16_t hb = s_rne_bf16(y);
                ob[j]     = hb;
                v[sub][j] = bf16_to_f32(hb);
            }
            if (xo) {
                const uint4 ou = make_uint4(
                    (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
                    (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
                    (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
                    (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
                *(uint4*)(xo + (int64_t)row * xo_ld + c0) = ou;
            }

            s_fwht128_8(v[sub], lane);
            float mx = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(v[sub][j]));
            if constexpr (SUB == 2) mx = s_wave_max_f(mx);
            else                    mx = s_halfwave_max_f(mx);
            const float sc   = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
            const float qinv = __fdiv_rn(1.0f, sc);
            if constexpr (SUB == 2) {
                if (lane == 0) s8[(int64_t)row * sc_ld + sub_wave] = sc;
            } else {
                if ((lane & 15) == 0) s8[(int64_t)row * sc_ld + sub_wave * 2 + (lane >> 4)] = sc;
            }
            const uint32_t pk0 = q8_pack4<true>(v[sub][0], v[sub][1], v[sub][2], v[sub][3], qinv);
            const uint32_t pk1 = q8_pack4<true>(v[sub][4], v[sub][5], v[sub][6], v[sub][7], qinv);
            *(uint2*)(q8 + (int64_t)row * q_ld + c0) = make_uint2(pk0, pk1);
        }
        if (row + gridDim.x < M) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================= 4. sdsa_dense_prep */

/* Fuses all 4 SDSA dense-bypass prep launches into ONE chained 128-thread/WG launch for M <= 64:
 *   WGs [0..63]:          idx_wkw[0..127, 0..idx_k-1] BF16 dot2 GEMM (2 cols/WG, 2-way split-K)
 *                         + last-arriving WG immediately runs LayerNorm(n=128) + ceil_pow2 E4M3
 *                         + kv_sdsa_index store for all M rows.
 *   WGs [64..64+M-1]:     exact kv_store_fp8ds (4 waves/row = K0, K1, V0, V1 -> 528B core row).
 *   WGs [64+M..64+2*M-1]: exact sdsa_dense_slots (128 threads/row -> slots[m], length[m]).
 * Eliminates 33 launches/step across 8 trunk + 3 MTP SDSA layers. */
constexpr uint32_t kPrepWkwWgs = 64u;
constexpr int      kPrepThr    = 128;
constexpr int      kPrepWaves  = 4;

struct SdsaPrepArgs {
    const uint16_t* kv_in;
    const int32_t*  core_sm;
    uint8_t*        core_kv;
    const uint16_t* x;
    const uint16_t* wkw;
    const void*     kn_w;
    const void*     kn_b;
    const int32_t*  idx_sm;
    uint8_t*        idx_kv;
    uint16_t*       kw_tmp;
    const int32_t*  bt;
    const int32_t*  pos;
    const int32_t*  cu;
    int32_t*        slots;
    int32_t*        length;
    unsigned int*   ctr;
    int   M, idx_k, bs, topk, nseq, nb;
    float eps;
    int   _pad;
    int64_t  kvin_ld, csm_s, ckv_p, ckv_t, ckv_slots;
    int64_t  x_ld, wkw_ld, kw_ld, ism_s, ikv_p, ikv_t, ikv_pages;
    int64_t  bt_rs, bt_cs, pos_s, cu_s, o_ld, len_s;
};
static_assert((sizeof(SdsaPrepArgs) % 8u) == 0u && sizeof(SdsaPrepArgs) < RAD_CHAIN_KARG_OFF,
              "SdsaPrepArgs must be 8-byte aligned without padding holes and below chain offset");

template <bool WRITE_GATE>
__device__ __forceinline__ void sdsa_prep_wkw_2col(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ wkw,
    uint16_t*       __restrict__ kw_tmp,
    float*          __restrict__ gate,
    int M, int idx_k, int64_t x_ld, int64_t wkw_ld, int64_t kw_ld, int64_t gate_ld,
    uint32_t col, uint32_t gcol, bool live_c,
    uint32_t cl, uint32_t kh, int lane, float (&sh_kred)[2][4])
{
    const uint32_t half_k = (uint32_t)(idx_k >> 1);
    const uint32_t k_beg  = kh * half_k + (uint32_t)lane * 8u;
    const uint32_t k_end  = (kh + 1u) * half_k;
    const uint16_t* const wrow = wkw + (size_t)col * (size_t)wkw_ld;

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int nt = (M - m0 < 4) ? (M - m0) : 4;
        float acc0[4] = { 0.f, 0.f, 0.f, 0.f };
        float acc1[4] = { 0.f, 0.f, 0.f, 0.f };
        if (nt == 4) {
            const uint16_t* const x0 = x + (size_t)(m0 + 0) * (size_t)x_ld;
            const uint16_t* const x1 = x + (size_t)(m0 + 1) * (size_t)x_ld;
            const uint16_t* const x2 = x + (size_t)(m0 + 2) * (size_t)x_ld;
            const uint16_t* const x3 = x + (size_t)(m0 + 3) * (size_t)x_ld;
            for (uint32_t k = k_beg; k < k_end; k += 256u) {
                const uint4 wv = *(const uint4*)(wrow + k);
                const uint4 a0 = *(const uint4*)(x0 + k);
                const uint4 a1 = *(const uint4*)(x1 + k);
                const uint4 a2 = *(const uint4*)(x2 + k);
                const uint4 a3 = *(const uint4*)(x3 + k);
                acc0[0] = s_bfdot2(a0.x, wv.x, acc0[0]);
                acc1[0] = s_bfdot2(a0.y, wv.y, acc1[0]);
                acc0[0] = s_bfdot2(a0.z, wv.z, acc0[0]);
                acc1[0] = s_bfdot2(a0.w, wv.w, acc1[0]);
                acc0[1] = s_bfdot2(a1.x, wv.x, acc0[1]);
                acc1[1] = s_bfdot2(a1.y, wv.y, acc1[1]);
                acc0[1] = s_bfdot2(a1.z, wv.z, acc0[1]);
                acc1[1] = s_bfdot2(a1.w, wv.w, acc1[1]);
                acc0[2] = s_bfdot2(a2.x, wv.x, acc0[2]);
                acc1[2] = s_bfdot2(a2.y, wv.y, acc1[2]);
                acc0[2] = s_bfdot2(a2.z, wv.z, acc0[2]);
                acc1[2] = s_bfdot2(a2.w, wv.w, acc1[2]);
                acc0[3] = s_bfdot2(a3.x, wv.x, acc0[3]);
                acc1[3] = s_bfdot2(a3.y, wv.y, acc1[3]);
                acc0[3] = s_bfdot2(a3.z, wv.z, acc0[3]);
                acc1[3] = s_bfdot2(a3.w, wv.w, acc1[3]);
            }
        } else {
            for (uint32_t k = k_beg; k < k_end; k += 256u) {
                const uint4 wv = *(const uint4*)(wrow + k);
                for (int ti = 0; ti < nt; ++ti) {
                    const uint4 av = *(const uint4*)(x + (size_t)(m0 + ti) * (size_t)x_ld + k);
                    acc0[ti] = s_bfdot2(av.x, wv.x, acc0[ti]);
                    acc1[ti] = s_bfdot2(av.y, wv.y, acc1[ti]);
                    acc0[ti] = s_bfdot2(av.z, wv.z, acc0[ti]);
                    acc1[ti] = s_bfdot2(av.w, wv.w, acc1[ti]);
                }
            }
        }
        float sums[4];
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            sums[ti] = (ti < nt) ? s_wave_sum_f(acc0[ti] + acc1[ti]) : 0.f;
            if (ti < nt && kh == 1u && lane == 0) sh_kred[cl][ti] = sums[ti];
        }
        lds_barrier();
        if ((!WRITE_GATE || live_c) && kh == 0u && lane == 0) {
            for (int ti = 0; ti < nt; ++ti) {
                const uint16_t bv = s_rne_bf16(sums[ti] + sh_kred[cl][ti]);
                kw_tmp[(size_t)(m0 + ti) * (size_t)kw_ld + col] = bv;
                if constexpr (WRITE_GATE) {
                    if (gate) gate[(size_t)(m0 + ti) * (size_t)gate_ld + gcol] = bf16_to_f32(bv);
                }
            }
        }
        if (m0 + 4 < M) lds_barrier();
    }
}

template <bool WF32>
__device__ __forceinline__ void sdsa_prep_idx_k_store(
    const uint16_t* __restrict__ kw_tmp,
    const void*     __restrict__ kn_w,
    const void*     __restrict__ kn_b,
    const int32_t*  __restrict__ idx_sm,
    uint8_t*        __restrict__ idx_kv,
    int M, int bs, float eps,
    int64_t kw_ld, int64_t ism_s, int64_t ikv_p, int64_t ikv_t, int64_t ikv_pages,
    int wave, int lane)
{
    const uint32_t c0 = (uint32_t)(lane * 4);
    for (int m = wave; m < M; m += kPrepWaves) {
        const uint16_t* const row = kw_tmp + (size_t)m * (size_t)kw_ld;
        float v[4];
        if ((((uintptr_t)row) & 7u) == 0u) {
            const uint2 u = *(const uint2*)(row + c0);
            v[0] = bf16_to_f32((uint16_t)(u.x & 0xffffu));
            v[1] = bf16_to_f32((uint16_t)(u.x >> 16));
            v[2] = bf16_to_f32((uint16_t)(u.y & 0xffffu));
            v[3] = bf16_to_f32((uint16_t)(u.y >> 16));
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) v[k] = bf16_to_f32(row[c0 + (uint32_t)k]);
        }

        const float mean = s_wave_sum_f(v[0] + v[1] + v[2] + v[3]) * (1.0f / 128.0f);
        float d[4];
        float vv = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            d[k] = v[k] - mean;
            vv = fmaf(d[k], d[k], vv);
        }
        const float inv_std = rsqrtf(s_wave_sum_f(vv) * (1.0f / 128.0f) + eps);

        float qv[4];
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t c = c0 + (uint32_t)k;
            float y = d[k] * inv_std * s_ldw<WF32>(kn_w, c);
            if (kn_b) y += s_ldw<WF32>(kn_b, c);
            const float qb = bf16_to_f32(s_rne_bf16(y));
            qv[k] = qb;
            amax = fmaxf(amax, fabsf(qb));
        }

        amax = s_wave_max_f(amax);
        const float sc   = s_ceil_pow2_bits(__fdiv_rn(amax, kE4m3Max));
        const float qinv = (sc == 0.0f) ? 0.0f : __fdiv_rn(1.0f, sc);
        const uint32_t pk = s_e4m3_pack4(qv[0], qv[1], qv[2], qv[3], qinv);

        const int32_t slot = idx_sm[(int64_t)m * ism_s];
        if (slot >= 0 && (int64_t)slot < ikv_pages * bs) {
            const int64_t page = (int64_t)(slot / bs);
            const int64_t off  = (int64_t)(slot % bs);
            uint8_t* const dst = idx_kv + page * ikv_p + off * ikv_t;
            *(uint32_t*)(dst + lane * 4) = pk;
            if (lane == 0) *(float*)(dst + 128) = sc;
        }
    }
}

__device__ __forceinline__ void sdsa_prep_kv_store_row(
    const uint16_t* __restrict__ kv_in,
    const int32_t*  __restrict__ core_sm,
    uint8_t*        __restrict__ core_kv,
    int64_t m, int bs, int64_t kvin_ld, int64_t csm_s, int64_t ckv_p, int64_t ckv_t, int64_t ckv_slots,
    int wave, int lane)
{
    const int64_t sl = (int64_t)core_sm[m * csm_s];
    if (sl >= 0 && sl < ckv_slots) {
        uint8_t* const dst = core_kv + (sl / bs) * ckv_p + (sl % bs) * ckv_t;
        const uint16_t* const src = kv_in + m * kvin_ld + (int64_t)wave * 128L + (int64_t)lane * 4L;
        const uint2 u = *(const uint2*)src;
        const float a = bf16_to_f32((uint16_t)(u.x & 0xffffu));
        const float b = bf16_to_f32((uint16_t)(u.x >> 16));
        const float c = bf16_to_f32((uint16_t)(u.y & 0xffffu));
        const float d = bf16_to_f32((uint16_t)(u.y >> 16));
        const float amax = r4d_wave_max(fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d))));
        const float sc   = s_ceil_pow2_bits(__fdiv_rn(amax, kE4m3Max));
        const float inv  = (sc == 0.0f) ? 0.0f : __fdiv_rn(1.0f, sc);
        const uint32_t w = s_e4m3_pack4(a, b, c, d, inv);
        *(uint32_t*)(dst + wave * 128 + lane * 4) = w;
        if (lane == 0) *(float*)(dst + 512 + 4 * wave) = sc;
    }
}

template <bool WF32, class CH>
__global__ __launch_bounds__(kPrepThr, 4)
void sdsa_dense_prep_kernel(SdsaPrepArgs p) {
    if constexpr (CH::on) r4d_chain_wait();

    const uint32_t bx   = blockIdx.x;
    const int      t    = (int)threadIdx.x;
    const int      wave = t >> 5;
    const int      lane = t & 31;

    if (bx < kPrepWkwWgs) {
        __shared__ float        sh_kred[2][4];
        __shared__ unsigned int sh_arr;

        const uint32_t cl  = (uint32_t)(wave >> 1);
        const uint32_t kh  = (uint32_t)(wave & 1);
        const uint32_t col = bx * 2u + cl;
        sdsa_prep_wkw_2col<false>(p.x, p.wkw, p.kw_tmp, nullptr, p.M, p.idx_k,
                                  p.x_ld, p.wkw_ld, p.kw_ld, 0L, col, 0u, true,
                                  cl, kh, lane, sh_kred);

        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        lds_barrier();
        if (t == 0) {
            sh_arr = __hip_atomic_fetch_add(p.ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        lds_barrier();

        if (sh_arr + 1u == kPrepWkwWgs) {
            if (t == 0) __hip_atomic_store(p.ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            sdsa_prep_idx_k_store<WF32>(p.kw_tmp, p.kn_w, p.kn_b, p.idx_sm, p.idx_kv,
                                        p.M, p.bs, p.eps, p.kw_ld, p.ism_s,
                                        p.ikv_p, p.ikv_t, p.ikv_pages, wave, lane);
        }
    } else if (bx < kPrepWkwWgs + (uint32_t)p.M) {
        /* Exact kv_store_fp8ds for row m (4 waves = 4 groups of 128 across [K(256) | V(256)]). */
        sdsa_prep_kv_store_row(p.kv_in, p.core_sm, p.core_kv, (int64_t)(bx - kPrepWkwWgs), p.bs,
                               p.kvin_ld, p.csm_s, p.ckv_p, p.ckv_t, p.ckv_slots, wave, lane);
    } else {
        /* Exact sdsa_dense_slots for row m (128 threads = 4 waves). */
        __shared__ int      sh_seq;
        __shared__ int      sh_any_neg;
        __shared__ int32_t  sh_pg[kMaxDensePg];
        __shared__ uint32_t sh_wcnt[kPrepWaves];

        const int m = (int)(bx - kPrepWkwWgs - (uint32_t)p.M);
        if (m < p.M) {
            if (t == 0) { sh_seq = -1; sh_any_neg = 0; }
            lds_barrier();
            for (int i = t; i < p.nseq; i += kPrepThr) {
                if (m >= p.cu[(int64_t)i * p.cu_s] && m < p.cu[(int64_t)(i + 1) * p.cu_s]) sh_seq = i;
            }
            lds_barrier();

            const int seq = sh_seq;
            const int pv  = (seq >= 0) ? p.pos[(int64_t)m * p.pos_s] : -1;
            int32_t* const ou = p.slots + (size_t)m * p.o_ld;

            if (seq < 0 || pv < 0) {
                for (int i = t; i < p.topk; i += kPrepThr) ou[i] = -1;
                if (t == 0) p.length[(int64_t)m * p.len_s] = 0;
            } else {
                const int max_tok = p.nb * p.bs;
                const int rem_end = min(min(pv + 1, max_tok), p.topk);
                const int need_pg = (rem_end + p.bs - 1) / p.bs;
                const int32_t* const tb = p.bt + (size_t)seq * p.bt_rs;

                if (need_pg <= kMaxDensePg) {
                    for (int pg_i = t; pg_i < need_pg; pg_i += kPrepThr) {
                        const int32_t pg = tb[(int64_t)pg_i * p.bt_cs];
                        sh_pg[pg_i] = pg;
                        if (pg < 0) sh_any_neg = 1;
                    }
                } else {
                    if (t == 0) sh_any_neg = 1;
                }
                lds_barrier();

                if (!sh_any_neg) {
                    for (int i = t; i < p.topk; i += kPrepThr) {
                        if (i < rem_end) {
                            const int pg_i = i / p.bs;
                            ou[i] = sh_pg[pg_i] * p.bs + (i - pg_i * p.bs);
                        } else {
                            ou[i] = -1;
                        }
                    }
                    if (t == 0) p.length[(int64_t)m * p.len_s] = rem_end;
                } else {
                    uint32_t out_n = 0;
                    for (int b0 = 0; b0 < rem_end; b0 += kPrepThr) {
                        const int b = b0 + t;
                        int32_t sl = -1;
                        if (b < rem_end) {
                            const int32_t pg = tb[(int64_t)(b / p.bs) * p.bt_cs];
                            if (pg >= 0) sl = pg * p.bs + (b % p.bs);
                        }
                        const uint64_t mask = __ballot(sl >= 0);
                        if (lane == 0) sh_wcnt[wave] = (uint32_t)__popcll(mask);
                        lds_barrier();
                        uint32_t off = 0, tot = 0;
#pragma unroll
                        for (int w = 0; w < kPrepWaves; ++w) {
                            const uint32_t c = sh_wcnt[w];
                            if (w < wave) off += c;
                            tot += c;
                        }
                        const uint64_t below = (1ull << lane) - 1ull;
                        if (sl >= 0) {
                            const uint32_t dst = out_n + off + (uint32_t)__popcll(mask & below);
                            if (dst < (uint32_t)p.topk) ou[dst] = sl;
                        }
                        out_n += tot;
                        lds_barrier();
                    }
                    for (int i = (int)out_n + t; i < p.topk; i += kPrepThr) ou[i] = -1;
                    if (t == 0) p.length[(int64_t)m * p.len_s] = (int32_t)min((int)out_n, p.topk);
                }
            }
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================ 5. sdsa_sparse_prep */

/* Fuses kv_store_fp8ds + idx_wkw[0..128+heads-1] + sdsa_idx_k_store_gate into ONE chained
 * 128-thread/WG launch for ctx > 2048 decode/verify steps (M <= 64):
 *   WGs [0..63]:                 idx_wkw[0..127] BF16 dot2 GEMM + last-WG k_norm/store to idx_kv.
 *   WGs [64..64+M-1]:            exact kv_store_fp8ds into core_kv.
 *   WGs [64+M..64+M+gate_wgs-1]: idx_wkw[128..128+heads-1] -> kw_tmp + optional F32 gate cast. */
struct SdsaSparsePrepArgs {
    const uint16_t* kv_in;
    const int32_t*  core_sm;
    uint8_t*        core_kv;
    const uint16_t* x;
    const uint16_t* wkw;
    const void*     kn_w;
    const void*     kn_b;
    const int32_t*  idx_sm;
    uint8_t*        idx_kv;
    uint16_t*       kw_tmp;
    float*          gate;
    unsigned int*   ctr;
    int   M, idx_k, heads, bs;
    float eps;
    int   _pad;
    int64_t  kvin_ld, csm_s, ckv_p, ckv_t, ckv_slots;
    int64_t  x_ld, wkw_ld, kw_ld, ism_s, ikv_p, ikv_t, ikv_pages, gate_ld;
};
static_assert(sizeof(SdsaSparsePrepArgs) == 224u && (sizeof(SdsaSparsePrepArgs) % 8u) == 0u &&
              sizeof(SdsaSparsePrepArgs) < RAD_CHAIN_KARG_OFF,
              "SdsaSparsePrepArgs must be 8-byte aligned without padding holes and below chain offset");

template <bool WF32, class CH>
__global__ __launch_bounds__(kPrepThr, 4)
void sdsa_sparse_prep_kernel(SdsaSparsePrepArgs p) {
    if constexpr (CH::on) r4d_chain_wait();

    __shared__ float        sh_kred[2][4];
    __shared__ unsigned int sh_arr;

    const uint32_t bx   = blockIdx.x;
    const int      t    = (int)threadIdx.x;
    const int      wave = t >> 5;
    const int      lane = t & 31;

    if (bx < kPrepWkwWgs) {
        const uint32_t cl  = (uint32_t)(wave >> 1);
        const uint32_t kh  = (uint32_t)(wave & 1);
        const uint32_t col = bx * 2u + cl;
        sdsa_prep_wkw_2col<false>(p.x, p.wkw, p.kw_tmp, nullptr, p.M, p.idx_k,
                                  p.x_ld, p.wkw_ld, p.kw_ld, 0L, col, 0u, true,
                                  cl, kh, lane, sh_kred);

        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        lds_barrier();
        if (t == 0) {
            sh_arr = __hip_atomic_fetch_add(p.ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        lds_barrier();

        if (sh_arr + 1u == kPrepWkwWgs) {
            if (t == 0) __hip_atomic_store(p.ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            sdsa_prep_idx_k_store<WF32>(p.kw_tmp, p.kn_w, p.kn_b, p.idx_sm, p.idx_kv,
                                        p.M, p.bs, p.eps, p.kw_ld, p.ism_s,
                                        p.ikv_p, p.ikv_t, p.ikv_pages, wave, lane);
        }
    } else if (bx < kPrepWkwWgs + (uint32_t)p.M) {
        sdsa_prep_kv_store_row(p.kv_in, p.core_sm, p.core_kv, (int64_t)(bx - kPrepWkwWgs), p.bs,
                               p.kvin_ld, p.csm_s, p.ckv_p, p.ckv_t, p.ckv_slots, wave, lane);
    } else {
        const uint32_t gbx    = bx - kPrepWkwWgs - (uint32_t)p.M;
        const uint32_t cl     = (uint32_t)(wave >> 1);
        const uint32_t kh     = (uint32_t)(wave & 1);
        const uint32_t gcol   = gbx * 2u + cl;
        const bool     live_c = (gcol < (uint32_t)p.heads);
        const uint32_t col    = 128u + (live_c ? gcol : 0u);
        sdsa_prep_wkw_2col<true>(p.x, p.wkw, p.kw_tmp, p.gate, p.M, p.idx_k,
                                 p.x_ld, p.wkw_ld, p.kw_ld, p.gate_ld, col, gcol, live_c,
                                 cl, kh, lane, sh_kred);
    }

    if constexpr (CH::on) r4d_chain_done();
}

constexpr uint32_t kSdpCtrStride = 16;
constexpr uint32_t kSdpCtrSlots  = 4096;

struct SdpCtrBlock {
    unsigned int* base = nullptr;
    uint32_t next = 0;
    uint32_t live = 0;
};
struct SdpInst {
    int dev = 0;
    unsigned int* ctr = nullptr;
};
std::mutex g_sdp_mu;
std::map<int, SdpCtrBlock> g_sdp_blocks;

}  /* namespace */

/* ===================================================================== C entry points */

extern "C" int r4d_rad_nemo_sdsa_dense_slots(const RadArgs* a, RadStream s) {
    const RadTensor* tbt  = r4d_opt(a, 0);
    const RadTensor* tpos = r4d_opt(a, 1);
    const RadTensor* tcu  = r4d_opt(a, 2);
    const RadTensor* tsl  = r4d_opt(a, 3);
    const RadTensor* tlen = r4d_opt(a, 4);
    if (!tbt || !tpos || !tcu || !tsl || !tlen ||
        !tbt->data || !tpos->data || !tcu->data || !tsl->data || !tlen->data)
        return R4D_NO(RAD_E_INVAL);
    if (tbt->dtype != RAD_I32 || tpos->dtype != RAD_I32 || tcu->dtype != RAD_I32 ||
        tsl->dtype != RAD_I32 || tlen->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);

    const int64_t topk = (int64_t)r4d_geti_or(a, "topk", 2048);
    const int64_t bs   = (int64_t)r4d_geti_or(a, "block_size", 16);
    if (topk < 1 || bs < 1) return R4D_NO(RAD_E_SHAPE);
    if (tbt->rank != 2 || tsl->rank != 2 || tsl->stride[1] != 1 || (int64_t)tsl->shape[1] < topk)
        return R4D_NO(RAD_E_SHAPE);
    if (tpos->rank < 1 || tcu->rank < 1 || tlen->rank < 1) return R4D_NO(RAD_E_SHAPE);

    const int64_t M_sl = (int64_t)tsl->shape[0];
    const int64_t M    = std::min<int64_t>(M_sl, (int64_t)r4d_geti_or(a, "M", M_sl));
    const int64_t nseq = (int64_t)tbt->shape[0];
    const int64_t nb   = (int64_t)tbt->shape[1];
    if (M < 1 || nseq < 1 || nb < 1 || (int64_t)tpos->shape[0] < M || (int64_t)tlen->shape[0] < M ||
        (int64_t)tcu->shape[0] < nseq + 1)
        return R4D_NO(RAD_E_SHAPE);

    const int64_t pos_s = (tpos->rank >= 1 && tpos->stride[0] > 0) ? (int64_t)tpos->stride[0] : 1L;
    const int64_t cu_s  = (tcu->rank  >= 1 && tcu->stride[0]  > 0) ? (int64_t)tcu->stride[0]  : 1L;
    const int64_t len_s = (tlen->rank >= 1 && tlen->stride[0] > 0) ? (int64_t)tlen->stride[0] : 1L;
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const dim3 grid(ch ? (uint32_t)M : r4d_cliff_rows((uint32_t)M, 1u, (uint32_t)kDenseWaves));
    const hipStream_t st = (hipStream_t)s;

    if (ch)
        return R4D_EMIT(st, (sdsa_dense_slots_kernel<r4dchain>), grid, dim3(kDenseThr), 0,
                        (const int32_t*)tbt->data, (const int32_t*)tpos->data,
                        (const int32_t*)tcu->data, (int32_t*)tsl->data, (int32_t*)tlen->data,
                        (int)M, (int)nb, (int)bs, (int)topk, (int)nseq,
                        (int64_t)tbt->stride[0], (int64_t)tbt->stride[1], pos_s, cu_s,
                        (int64_t)tsl->stride[0], len_s);
    return R4D_EMIT(st, (sdsa_dense_slots_kernel<R4dUnchained>), grid, dim3(kDenseThr), 0,
                    (const int32_t*)tbt->data, (const int32_t*)tpos->data,
                    (const int32_t*)tcu->data, (int32_t*)tsl->data, (int32_t*)tlen->data,
                    (int)M, (int)nb, (int)bs, (int)topk, (int)nseq,
                    (int64_t)tbt->stride[0], (int64_t)tbt->stride[1], pos_s, cu_s,
                    (int64_t)tsl->stride[0], len_s);
}

extern "C" int r4d_rad_nemo_sdsa_idx_k_store_gate(const RadArgs* a, RadStream s) {
    const RadTensor* tkw  = r4d_opt(a, 0);
    const RadTensor* tw   = r4d_opt(a, 1);
    const RadTensor* tb   = r4d_opt(a, 2);
    const RadTensor* tsm  = r4d_opt(a, 3);
    const RadTensor* tkv  = r4d_opt(a, 4);
    const RadTensor* tgat = r4d_opt(a, 5);
    if (!tkw || !tw || !tsm || !tkv || !tkw->data || !tw->data || !tsm->data || !tkv->data)
        return R4D_NO(RAD_E_INVAL);
    if (tkw->dtype != RAD_BF16 || (tw->dtype != RAD_F32 && tw->dtype != RAD_BF16) ||
        tsm->dtype != RAD_I32 || tkv->dtype != RAD_U8)
        return R4D_NO(RAD_E_DTYPE);
    const void* bptr = (tb && tb->data) ? tb->data : nullptr;
    if (bptr && tb->dtype != tw->dtype) return R4D_NO(RAD_E_DTYPE);
    float* gptr = (tgat && tgat->data) ? (float*)tgat->data : nullptr;
    if (gptr && tgat->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);

    const int64_t n     = (int64_t)r4d_geti_or(a, "n", 128);
    const int64_t heads = (int64_t)r4d_geti_or(a, "heads", 4);
    const int64_t bs    = (int64_t)r4d_geti_or(a, "block_size", 16);
    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    if (n != 128 || heads < 1 || heads > 32 || bs < 1 || !(eps > 0.0f))
        return R4D_NO(RAD_E_SHAPE);
    if (tkw->rank != 2 || tkw->stride[1] != 1 || (int64_t)tkw->shape[1] < n + (gptr ? heads : 0))
        return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(tw) < n || (bptr && r4d_numel(tb) < n)) return R4D_NO(RAD_E_SHAPE);

    const int64_t M_kw = (int64_t)tkw->shape[0];
    const int64_t M    = std::min<int64_t>(M_kw, (int64_t)r4d_geti_or(a, "M", M_kw));
    if (M < 1 || tsm->rank < 1 || (int64_t)tsm->shape[0] < M) return R4D_NO(RAD_E_SHAPE);
    const int64_t smp = (tsm->stride[0] > 0) ? (int64_t)tsm->stride[0] : 1L;

    int64_t g_ld = heads;
    if (gptr) {
        if (tgat->rank != 2 || tgat->stride[1] != 1 || (int64_t)tgat->shape[0] < M ||
            (int64_t)tgat->shape[1] < heads)
            return R4D_NO(RAD_E_SHAPE);
        g_ld = (int64_t)tgat->stride[0];
    }

    /* Index KV cache layout matches stock dsa_index_store: [pages, 1, bs, 132] or [pages, bs, 132]. */
    int64_t pages = 0, cp = 0, ct = 0;
    if (tkv->rank == 4) {
        if (tkv->shape[1] != 1 || (int64_t)tkv->shape[2] != bs || (int64_t)tkv->shape[3] < 132 ||
            tkv->stride[3] != 1)
            return R4D_NO(RAD_E_SHAPE);
        pages = (int64_t)tkv->shape[0];
        cp    = (int64_t)tkv->stride[0];
        ct    = (int64_t)tkv->stride[2];
    } else if (tkv->rank == 3) {
        if ((int64_t)tkv->shape[1] != bs || (int64_t)tkv->shape[2] < 132 || tkv->stride[2] != 1)
            return R4D_NO(RAD_E_SHAPE);
        pages = (int64_t)tkv->shape[0];
        cp    = (int64_t)tkv->stride[0];
        ct    = (int64_t)tkv->stride[1];
    } else {
        return R4D_NO(RAD_E_SHAPE);
    }
    if (pages < 1 || ((uintptr_t)tkv->data & 3u) || (cp & 3L) || (ct & 3L))
        return R4D_NO(RAD_E_ALIGN);

    const bool wf32 = (tw->dtype == RAD_F32);
    const bool ch   = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t b4 = (uint32_t)((M + 3) / 4);
    const dim3 grid(ch ? b4 : r4d_cliff_rows(b4, 1u, 4u));
    const hipStream_t st = (hipStream_t)s;

#define SDSA_K_EMIT(WF, CH_)                                                                     \
    R4D_EMIT(st, (sdsa_idx_k_store_gate_kernel<WF, CH_>), grid, dim3(128), 0,                    \
             (const uint16_t*)tkw->data, tw->data, bptr, (const int32_t*)tsm->data,              \
             (uint8_t*)tkv->data, gptr, (int)M, (int)heads, (int)bs, pages, eps,                 \
             (int64_t)tkw->stride[0], smp, cp, ct, g_ld)

    if (wf32) return ch ? SDSA_K_EMIT(true,  r4dchain) : SDSA_K_EMIT(true,  R4dUnchained);
    return ch ? SDSA_K_EMIT(false, r4dchain) : SDSA_K_EMIT(false, R4dUnchained);
#undef SDSA_K_EMIT
}

extern "C" int r4d_rad_nemo_layernorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* tx  = r4d_opt(a, 0);
    const RadTensor* tw  = r4d_opt(a, 1);
    const RadTensor* tb  = r4d_opt(a, 2);
    const RadTensor* tq  = r4d_opt(a, 3);
    const RadTensor* ts8 = r4d_opt(a, 4);
    const RadTensor* txo = r4d_opt(a, 5);
    if (!tx || !tw || !tq || !ts8 || !tx->data || !tw->data || !tq->data || !ts8->data)
        return R4D_NO(RAD_E_INVAL);
    if (tx->dtype != RAD_BF16 || (tw->dtype != RAD_F32 && tw->dtype != RAD_BF16) ||
        tq->dtype != RAD_I8 || ts8->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    const void* bptr = (tb && tb->data) ? tb->data : nullptr;
    if (bptr && tb->dtype != tw->dtype) return R4D_NO(RAD_E_DTYPE);
    uint16_t* xoptr = (txo && txo->data) ? (uint16_t*)txo->data : nullptr;
    if (xoptr && txo->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);

    const int64_t n   = (int64_t)r4d_geti_or(a, "n", 3072);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    const float eps = (float)r4d_getf(a, "eps", 1e-6);
    if ((n != 3072 && n != 5632) || (grp != 128 && grp != 256)) return R4D_NO(RAD_E_SHAPE);
    long long xr = 0, qr = 0, sr = 0;
    const long long x_ld = r4d_rows_pitch_ge(tx, n, &xr);
    const long long q_ld = r4d_rows_pitch_ge(tq, n, &qr);
    const long long s_ld = r4d_rows_pitch_ge(ts8, n / grp, &sr);
    if (x_ld < n || q_ld < n || s_ld < n / grp || xr < 1 || qr < 1 || sr < 1 ||
        r4d_numel(tw) < n || (bptr && r4d_numel(tb) < n))
        return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)tx->data & 15u) || (x_ld & 7) ||
        ((uintptr_t)tq->data & 7u)  || (q_ld & 7))
        return R4D_NO(RAD_E_ALIGN);

    const int64_t M = std::min<int64_t>((int64_t)xr, (int64_t)r4d_geti_or(a, "M", xr));
    if (M < 1 || M > 65535 || qr < M || sr < M)
        return R4D_NO(RAD_E_SHAPE);

    int64_t xo_ld = 0;
    if (xoptr) {
        long long xor_ = 0;
        const long long xop = r4d_rows_pitch_ge(txo, n, &xor_);
        if (xop < n || xor_ < M || ((uintptr_t)xoptr & 15u) || (xop & 7))
            return R4D_NO(RAD_E_ALIGN);
        xo_ld = (int64_t)xop;
    }

    const bool wf32 = (tw->dtype == RAD_F32);
    const bool ch   = r4d_geti_or(a, "chain", 0) != 0;
    const bool ch_cap = ch && !sdsa_chain_unbounded();
    const uint32_t waves = (n == 5632) ? 11u : (uint32_t)(n / 256);
    const dim3 grid(ch_cap ? std::min<uint32_t>((uint32_t)M, 384u / waves)
                           : (ch ? (uint32_t)M : r4d_cliff_rows((uint32_t)M, 1u, waves)));
    const dim3 blk(waves * 32u);
    const hipStream_t st = (hipStream_t)s;

#define LNHQ_EMIT(DIM_, WF, SUB, CH_)                                                            \
    R4D_EMIT(st, (layernorm_had_quant_i8g_kernel<DIM_, WF, SUB, CH_>),                           \
             grid, blk, 0,                                                                       \
             (const uint16_t*)tx->data, tw->data, bptr,                                          \
             (int8_t*)tq->data, (float*)ts8->data, xoptr,                                        \
             (uint32_t)M, eps, (int64_t)x_ld, (int64_t)q_ld, (int64_t)s_ld, xo_ld)
#define LNHQ_DISPATCH(DIM_)                                                                      \
    do {                                                                                         \
        if (wf32) {                                                                              \
            if (grp == 256) return ch ? LNHQ_EMIT(DIM_, true,  2, r4dchain)                      \
                                      : LNHQ_EMIT(DIM_, true,  2, R4dUnchained);                 \
            return ch ? LNHQ_EMIT(DIM_, true,  1, r4dchain)                                      \
                      : LNHQ_EMIT(DIM_, true,  1, R4dUnchained);                                 \
        }                                                                                        \
        if (grp == 256) return ch ? LNHQ_EMIT(DIM_, false, 2, r4dchain)                          \
                                  : LNHQ_EMIT(DIM_, false, 2, R4dUnchained);                     \
        return ch ? LNHQ_EMIT(DIM_, false, 1, r4dchain)                                          \
                  : LNHQ_EMIT(DIM_, false, 1, R4dUnchained);                                     \
    } while (0)

    if (n == 5632) LNHQ_DISPATCH(5632);
    LNHQ_DISPATCH(3072);
#undef LNHQ_DISPATCH
#undef LNHQ_EMIT
}

extern "C" int r4d_rad_nemo_sdsa_dense_prep_init(const RadParam*, int, int, int, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
    std::lock_guard<std::mutex> lk(g_sdp_mu);
    SdpCtrBlock& blk = g_sdp_blocks[dev];
    if (!blk.base) {
        const size_t bytes = (size_t)kSdpCtrSlots * kSdpCtrStride * sizeof(unsigned int);
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) return RAD_E_NOMEM;
        if (hipMemset(p, 0, bytes) != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
            (void)hipFree(p);
            return RAD_E_DEVICE;
        }
        blk.base = (unsigned int*)p;
        blk.next = 0;
    }
    if (blk.next >= kSdpCtrSlots) return RAD_E_FULL;
    SdpInst* in = new SdpInst;
    in->dev = dev;
    in->ctr = blk.base + (size_t)blk.next * kSdpCtrStride;
    ++blk.next;
    ++blk.live;
    *out = in;
    return RAD_OK;
}

extern "C" void r4d_rad_nemo_sdsa_dense_prep_fini(void* inst) {
    SdpInst* in = (SdpInst*)inst;
    if (!in) return;
    std::lock_guard<std::mutex> lk(g_sdp_mu);
    auto it = g_sdp_blocks.find(in->dev);
    if (it != g_sdp_blocks.end() && it->second.live > 0 && --it->second.live == 0) {
        int prev = 0;
        const bool moved = hipGetDevice(&prev) == hipSuccess && prev != in->dev &&
                           hipSetDevice(in->dev) == hipSuccess;
        (void)hipFree(it->second.base);
        if (moved) (void)hipSetDevice(prev);
        g_sdp_blocks.erase(it);
    }
    delete in;
}

extern "C" int r4d_rad_nemo_sdsa_dense_prep(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 15) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tkvin  = r4d_opt(a, 0);
    const RadTensor* tcsm   = r4d_opt(a, 1);
    const RadTensor* tckv   = r4d_opt(a, 2);
    const RadTensor* tx     = r4d_opt(a, 3);
    const RadTensor* twkw   = r4d_opt(a, 4);
    const RadTensor* tknw   = r4d_opt(a, 5);
    const RadTensor* tknb   = r4d_opt(a, 6);
    const RadTensor* tism   = r4d_opt(a, 7);
    const RadTensor* tikv   = r4d_opt(a, 8);
    const RadTensor* tkwt   = r4d_opt(a, 9);
    const RadTensor* tbt    = r4d_opt(a, 10);
    const RadTensor* tpos   = r4d_opt(a, 11);
    const RadTensor* tcu    = r4d_opt(a, 12);
    const RadTensor* tsl    = r4d_opt(a, 13);
    const RadTensor* tlen   = r4d_opt(a, 14);
    if (!tkvin || !tcsm || !tckv || !tx || !twkw || !tknw || !tism || !tikv || !tkwt ||
        !tbt || !tpos || !tcu || !tsl || !tlen ||
        !tkvin->data || !tcsm->data || !tckv->data || !tx->data || !twkw->data || !tknw->data ||
        !tism->data || !tikv->data || !tkwt->data || !tbt->data || !tpos->data || !tcu->data ||
        !tsl->data || !tlen->data)
        return R4D_NO(RAD_E_INVAL);

    const SdpInst* const inst = (const SdpInst*)a->instance;
    if (!inst || !inst->ctr) return R4D_NO(RAD_E_STATE);

    if (tkvin->dtype != RAD_BF16 || tcsm->dtype != RAD_I32 || tckv->dtype != RAD_U8 ||
        tx->dtype != RAD_BF16 || twkw->dtype != RAD_BF16 ||
        (tknw->dtype != RAD_F32 && tknw->dtype != RAD_BF16) ||
        tism->dtype != RAD_I32 || tikv->dtype != RAD_U8 || tkwt->dtype != RAD_BF16 ||
        tbt->dtype != RAD_I32 || tpos->dtype != RAD_I32 || tcu->dtype != RAD_I32 ||
        tsl->dtype != RAD_I32 || tlen->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);
    const void* bptr = (tknb && tknb->data) ? tknb->data : nullptr;
    if (bptr && tknb->dtype != tknw->dtype) return R4D_NO(RAD_E_DTYPE);

    const int64_t hd    = (int64_t)r4d_geti_or(a, "head_dim", 256);
    const int64_t idx_n = (int64_t)r4d_geti_or(a, "idx_n", 128);
    const int64_t idx_k = (int64_t)r4d_geti_or(a, "idx_k", 3072);
    const int64_t topk  = (int64_t)r4d_geti_or(a, "topk", 2048);
    const int64_t bs    = (int64_t)r4d_geti_or(a, "block_size", 16);
    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    if (hd != 256 || idx_n != 128 || idx_k < 512 || (idx_k % 512) != 0 ||
        topk < 1 || bs < 1 || !(eps > 0.0f))
        return R4D_NO(RAD_E_SHAPE);

    if (tkvin->rank != 2 || tkvin->stride[1] != 1 || (int64_t)tkvin->shape[1] < 512 ||
        tx->rank != 2 || tx->stride[1] != 1 || (int64_t)tx->shape[1] < idx_k ||
        twkw->rank != 2 || twkw->stride[1] != 1 || (int64_t)twkw->shape[0] < 128 ||
        (int64_t)twkw->shape[1] < idx_k ||
        tkwt->rank != 2 || tkwt->stride[1] != 1 || (int64_t)tkwt->shape[1] < 128 ||
        tbt->rank != 2 || tsl->rank != 2 || tsl->stride[1] != 1 || (int64_t)tsl->shape[1] < topk ||
        tpos->rank < 1 || tcu->rank < 1 || tlen->rank < 1 ||
        tcsm->rank < 1 || tism->rank < 1 ||
        r4d_numel(tknw) < 128 || (bptr && r4d_numel(tknb) < 128))
        return R4D_NO(RAD_E_SHAPE);

    const int64_t M_x = (int64_t)tx->shape[0];
    const int64_t M   = std::min<int64_t>(M_x, (int64_t)r4d_geti_or(a, "M", M_x));
    const int64_t nseq = (int64_t)tbt->shape[0];
    const int64_t nb   = (int64_t)tbt->shape[1];
    if (M < 1 || M > 64 || nseq < 1 || nb < 1 ||
        (int64_t)tkvin->shape[0] < M || (int64_t)tcsm->shape[0] < M || (int64_t)tism->shape[0] < M ||
        (int64_t)tkwt->shape[0] < M || (int64_t)tpos->shape[0] < M || (int64_t)tsl->shape[0] < M ||
        (int64_t)tlen->shape[0] < M || (int64_t)tcu->shape[0] < nseq + 1)
        return R4D_NO(RAD_E_SHAPE);

    if (tckv->rank != 4 || tckv->shape[0] < 1 || tckv->shape[1] != 1 || (int64_t)tckv->shape[2] != bs ||
        (int64_t)tckv->shape[3] < 528 || tckv->stride[3] != 1)
        return R4D_NO(RAD_E_SHAPE);
    int64_t ikv_pages = 0, ikv_p = 0, ikv_t = 0;
    if (tikv->rank == 4) {
        if (tikv->shape[1] != 1 || (int64_t)tikv->shape[2] != bs || (int64_t)tikv->shape[3] < 132 ||
            tikv->stride[3] != 1)
            return R4D_NO(RAD_E_SHAPE);
        ikv_pages = (int64_t)tikv->shape[0];
        ikv_p     = (int64_t)tikv->stride[0];
        ikv_t     = (int64_t)tikv->stride[2];
    } else if (tikv->rank == 3) {
        if ((int64_t)tikv->shape[1] != bs || (int64_t)tikv->shape[2] < 132 || tikv->stride[2] != 1)
            return R4D_NO(RAD_E_SHAPE);
        ikv_pages = (int64_t)tikv->shape[0];
        ikv_p     = (int64_t)tikv->stride[0];
        ikv_t     = (int64_t)tikv->stride[1];
    } else {
        return R4D_NO(RAD_E_SHAPE);
    }
    if (ikv_pages < 1) return R4D_NO(RAD_E_SHAPE);

    if (((uintptr_t)tkvin->data & 7u) || (tkvin->stride[0] & 3) ||
        ((uintptr_t)tx->data & 15u)   || (tx->stride[0] & 7) ||
        ((uintptr_t)twkw->data & 15u) || (twkw->stride[0] & 7) ||
        ((uintptr_t)tckv->data & 3u)  || (tckv->stride[0] & 3) || (tckv->stride[2] & 3) ||
        ((uintptr_t)tikv->data & 3u)  || (ikv_p & 3L) || (ikv_t & 3L))
        return R4D_NO(RAD_E_ALIGN);

    SdsaPrepArgs p;
    std::memset(&p, 0, sizeof(p));
    p.kv_in     = (const uint16_t*)tkvin->data;
    p.core_sm   = (const int32_t*)tcsm->data;
    p.core_kv   = (uint8_t*)tckv->data;
    p.x         = (const uint16_t*)tx->data;
    p.wkw       = (const uint16_t*)twkw->data;
    p.kn_w      = tknw->data;
    p.kn_b      = bptr;
    p.idx_sm    = (const int32_t*)tism->data;
    p.idx_kv    = (uint8_t*)tikv->data;
    p.kw_tmp    = (uint16_t*)tkwt->data;
    p.bt        = (const int32_t*)tbt->data;
    p.pos       = (const int32_t*)tpos->data;
    p.cu        = (const int32_t*)tcu->data;
    p.slots     = (int32_t*)tsl->data;
    p.length    = (int32_t*)tlen->data;
    p.ctr       = inst->ctr;
    p.M         = (int)M;
    p.idx_k     = (int)idx_k;
    p.bs        = (int)bs;
    p.topk      = (int)topk;
    p.nseq      = (int)nseq;
    p.nb        = (int)nb;
    p.eps       = eps;
    p.kvin_ld   = (int64_t)tkvin->stride[0];
    p.csm_s     = (tcsm->stride[0] > 0) ? (int64_t)tcsm->stride[0] : 1L;
    p.ckv_p     = (int64_t)tckv->stride[0];
    p.ckv_t     = (int64_t)tckv->stride[2];
    p.ckv_slots = (int64_t)tckv->shape[0] * bs;
    p.x_ld      = (int64_t)tx->stride[0];
    p.wkw_ld    = (int64_t)twkw->stride[0];
    p.kw_ld     = (int64_t)tkwt->stride[0];
    p.ism_s     = (tism->stride[0] > 0) ? (int64_t)tism->stride[0] : 1L;
    p.ikv_p     = ikv_p;
    p.ikv_t     = ikv_t;
    p.ikv_pages = ikv_pages;
    p.bt_rs     = (int64_t)tbt->stride[0];
    p.bt_cs     = (int64_t)tbt->stride[1];
    p.pos_s     = (tpos->stride[0] > 0) ? (int64_t)tpos->stride[0] : 1L;
    p.cu_s      = (tcu->stride[0]  > 0) ? (int64_t)tcu->stride[0]  : 1L;
    p.o_ld      = (int64_t)tsl->stride[0];
    p.len_s     = (tlen->stride[0] > 0) ? (int64_t)tlen->stride[0] : 1L;

    const bool wf32 = (tknw->dtype == RAD_F32);
    const dim3 grid(kPrepWkwWgs + 2u * (uint32_t)M);
    const bool ch   = (r4d_geti_or(a, "chain", 0) != 0) &&
                      (sdsa_chain_unbounded() || (long long)grid.x * kPrepWaves <= 384);
    const hipStream_t st = (hipStream_t)s;

    if (wf32) {
        if (ch) return R4D_EMIT(st, (sdsa_dense_prep_kernel<true, r4dchain>), grid, dim3(kPrepThr), 0, p);
        return R4D_EMIT(st, (sdsa_dense_prep_kernel<true, R4dUnchained>), grid, dim3(kPrepThr), 0, p);
    }
    if (ch) return R4D_EMIT(st, (sdsa_dense_prep_kernel<false, r4dchain>), grid, dim3(kPrepThr), 0, p);
    return R4D_EMIT(st, (sdsa_dense_prep_kernel<false, R4dUnchained>), grid, dim3(kPrepThr), 0, p);
}

extern "C" int r4d_rad_nemo_sdsa_sparse_prep(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 10) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tkvin = r4d_opt(a, 0);
    const RadTensor* tcsm  = r4d_opt(a, 1);
    const RadTensor* tckv  = r4d_opt(a, 2);
    const RadTensor* tx    = r4d_opt(a, 3);
    const RadTensor* twkw  = r4d_opt(a, 4);
    const RadTensor* tknw  = r4d_opt(a, 5);
    const RadTensor* tknb  = r4d_opt(a, 6);
    const RadTensor* tism  = r4d_opt(a, 7);
    const RadTensor* tikv  = r4d_opt(a, 8);
    const RadTensor* tkwt  = r4d_opt(a, 9);
    const RadTensor* tgat  = (a->n_t > 10) ? r4d_opt(a, 10) : nullptr;
    if (!tkvin || !tcsm || !tckv || !tx || !twkw || !tknw || !tism || !tikv || !tkwt ||
        !tkvin->data || !tcsm->data || !tckv->data || !tx->data || !twkw->data || !tknw->data ||
        !tism->data || !tikv->data || !tkwt->data)
        return R4D_NO(RAD_E_INVAL);

    const SdpInst* const inst = (const SdpInst*)a->instance;
    if (!inst || !inst->ctr) return R4D_NO(RAD_E_STATE);

    if (tkvin->dtype != RAD_BF16 || tcsm->dtype != RAD_I32 || tckv->dtype != RAD_U8 ||
        tx->dtype != RAD_BF16 || twkw->dtype != RAD_BF16 ||
        (tknw->dtype != RAD_F32 && tknw->dtype != RAD_BF16) ||
        tism->dtype != RAD_I32 || tikv->dtype != RAD_U8 || tkwt->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    const void* bptr = (tknb && tknb->data) ? tknb->data : nullptr;
    if (bptr && tknb->dtype != tknw->dtype) return R4D_NO(RAD_E_DTYPE);
    float* gptr = (tgat && tgat->data) ? (float*)tgat->data : nullptr;
    if (gptr && tgat->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);

    const int64_t hd    = (int64_t)r4d_geti_or(a, "head_dim", 256);
    const int64_t idx_n = (int64_t)r4d_geti_or(a, "idx_n", 128);
    const int64_t idx_k = (int64_t)r4d_geti_or(a, "idx_k", 3072);
    const int64_t heads = (int64_t)r4d_geti_or(a, "heads", 4);
    const int64_t bs    = (int64_t)r4d_geti_or(a, "block_size", 16);
    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    if (hd != 256 || idx_n != 128 || idx_k < 512 || (idx_k % 512) != 0 ||
        heads < 1 || heads > 32 || bs < 1 || !(eps > 0.0f))
        return R4D_NO(RAD_E_SHAPE);

    if (tkvin->rank != 2 || tkvin->stride[1] != 1 || (int64_t)tkvin->shape[1] < 512 ||
        tx->rank != 2 || tx->stride[1] != 1 || (int64_t)tx->shape[1] < idx_k ||
        twkw->rank != 2 || twkw->stride[1] != 1 || (int64_t)twkw->shape[0] < idx_n + heads ||
        (int64_t)twkw->shape[1] < idx_k ||
        tkwt->rank != 2 || tkwt->stride[1] != 1 || (int64_t)tkwt->shape[1] < idx_n + heads ||
        tcsm->rank < 1 || tism->rank < 1 ||
        r4d_numel(tknw) < 128 || (bptr && r4d_numel(tknb) < 128))
        return R4D_NO(RAD_E_SHAPE);

    const int64_t M_x = (int64_t)tx->shape[0];
    const int64_t M   = std::min<int64_t>(M_x, (int64_t)r4d_geti_or(a, "M", M_x));
    if (M < 1 || M > 64 || (int64_t)tkvin->shape[0] < M || (int64_t)tcsm->shape[0] < M ||
        (int64_t)tism->shape[0] < M || (int64_t)tkwt->shape[0] < M)
        return R4D_NO(RAD_E_SHAPE);

    int64_t gate_ld = heads;
    if (gptr) {
        if (tgat->rank != 2 || tgat->stride[1] != 1 || (int64_t)tgat->shape[0] < M ||
            (int64_t)tgat->shape[1] < heads)
            return R4D_NO(RAD_E_SHAPE);
        gate_ld = (int64_t)tgat->stride[0];
    }

    if (tckv->rank != 4 || tckv->shape[0] < 1 || tckv->shape[1] != 1 || (int64_t)tckv->shape[2] != bs ||
        (int64_t)tckv->shape[3] < 528 || tckv->stride[3] != 1)
        return R4D_NO(RAD_E_SHAPE);
    int64_t ikv_pages = 0, ikv_p = 0, ikv_t = 0;
    if (tikv->rank == 4) {
        if (tikv->shape[1] != 1 || (int64_t)tikv->shape[2] != bs || (int64_t)tikv->shape[3] < 132 ||
            tikv->stride[3] != 1)
            return R4D_NO(RAD_E_SHAPE);
        ikv_pages = (int64_t)tikv->shape[0];
        ikv_p     = (int64_t)tikv->stride[0];
        ikv_t     = (int64_t)tikv->stride[2];
    } else if (tikv->rank == 3) {
        if ((int64_t)tikv->shape[1] != bs || (int64_t)tikv->shape[2] < 132 || tikv->stride[2] != 1)
            return R4D_NO(RAD_E_SHAPE);
        ikv_pages = (int64_t)tikv->shape[0];
        ikv_p     = (int64_t)tikv->stride[0];
        ikv_t     = (int64_t)tikv->stride[1];
    } else {
        return R4D_NO(RAD_E_SHAPE);
    }
    if (ikv_pages < 1) return R4D_NO(RAD_E_SHAPE);

    if (((uintptr_t)tkvin->data & 7u) || (tkvin->stride[0] & 3) ||
        ((uintptr_t)tx->data & 15u)   || (tx->stride[0] & 7) ||
        ((uintptr_t)twkw->data & 15u) || (twkw->stride[0] & 7) ||
        ((uintptr_t)tckv->data & 3u)  || (tckv->stride[0] & 3) || (tckv->stride[2] & 3) ||
        ((uintptr_t)tikv->data & 3u)  || (ikv_p & 3L) || (ikv_t & 3L))
        return R4D_NO(RAD_E_ALIGN);

    SdsaSparsePrepArgs p;
    std::memset(&p, 0, sizeof(p));
    p.kv_in     = (const uint16_t*)tkvin->data;
    p.core_sm   = (const int32_t*)tcsm->data;
    p.core_kv   = (uint8_t*)tckv->data;
    p.x         = (const uint16_t*)tx->data;
    p.wkw       = (const uint16_t*)twkw->data;
    p.kn_w      = tknw->data;
    p.kn_b      = bptr;
    p.idx_sm    = (const int32_t*)tism->data;
    p.idx_kv    = (uint8_t*)tikv->data;
    p.kw_tmp    = (uint16_t*)tkwt->data;
    p.gate      = gptr;
    p.ctr       = inst->ctr;
    p.M         = (int)M;
    p.idx_k     = (int)idx_k;
    p.heads     = (int)heads;
    p.bs        = (int)bs;
    p.eps       = eps;
    p.kvin_ld   = (int64_t)tkvin->stride[0];
    p.csm_s     = (tcsm->stride[0] > 0) ? (int64_t)tcsm->stride[0] : 1L;
    p.ckv_p     = (int64_t)tckv->stride[0];
    p.ckv_t     = (int64_t)tckv->stride[2];
    p.ckv_slots = (int64_t)tckv->shape[0] * bs;
    p.x_ld      = (int64_t)tx->stride[0];
    p.wkw_ld    = (int64_t)twkw->stride[0];
    p.kw_ld     = (int64_t)tkwt->stride[0];
    p.ism_s     = (tism->stride[0] > 0) ? (int64_t)tism->stride[0] : 1L;
    p.ikv_p     = ikv_p;
    p.ikv_t     = ikv_t;
    p.ikv_pages = ikv_pages;
    p.gate_ld   = gate_ld;

    const bool wf32 = (tknw->dtype == RAD_F32);
    const uint32_t gate_wgs = (uint32_t)((heads + 1) / 2);
    const dim3 grid(kPrepWkwWgs + (uint32_t)M + gate_wgs);
    const bool ch   = (r4d_geti_or(a, "chain", 0) != 0) &&
                      (sdsa_chain_unbounded() || (long long)grid.x * kPrepWaves <= 384);
    const hipStream_t st = (hipStream_t)s;

    if (wf32) {
        if (ch) return R4D_EMIT(st, (sdsa_sparse_prep_kernel<true, r4dchain>), grid, dim3(kPrepThr), 0, p);
        return R4D_EMIT(st, (sdsa_sparse_prep_kernel<true, R4dUnchained>), grid, dim3(kPrepThr), 0, p);
    }
    if (ch) return R4D_EMIT(st, (sdsa_sparse_prep_kernel<false, r4dchain>), grid, dim3(kPrepThr), 0, p);
    return R4D_EMIT(st, (sdsa_sparse_prep_kernel<false, R4dUnchained>), grid, dim3(kPrepThr), 0, p);
}
