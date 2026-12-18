/* Padded head counts only. Extracted from r4d_ernie_dsa.hip at 6c2cd2ca3.
 * Shared libr4d retains the aligned scorer, index store, selection and MLA. */
#include "nano_r4d.h"
#include "r4d_common.h"
#include "r4d_args.h"
#include "r4d_emit.h"
#include "r4d_fp8_wmma.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>

namespace {

static inline bool is_f32(const RadTensor* t)    { return t && t->dtype == (uint32_t)RAD_F32; }
static inline bool is_i32(const RadTensor* t)    { return t && t->dtype == (uint32_t)RAD_I32; }
static inline bool is_u8(const RadTensor* t)     { return t && t->dtype == (uint32_t)RAD_U8; }
static inline bool is_f8e4m3(const RadTensor* t) { return t && t->dtype == (uint32_t)RAD_F8E4M3; }

__device__ __forceinline__ uint32_t bytes4(const uint8_t* p) {
    if (!((uintptr_t)p & 3u)) return *(const uint32_t*)p;
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

/* ====================================================================== dsa_token_score */

struct TokenScoreMeta {
    int64_t qr, qh, qsr, qsc, gr, gc, kp, kt, btr, btc, cur, pos_s, op;
    int  rows, cols, seqs, pages, bs, window, row0;
    float norm;
    int  h;       /* live heads; HEADS - h padding heads score zero */
    int  kiter;   /* key tiles a block */
};

__global__ __launch_bounds__(64) void nano_dsa_rebase_cu_kernel(const int32_t* __restrict__ cu,
                                                            int32_t* __restrict__ out,
                                                            int64_t cs, int64_t os, int n, int row0) {
    for (int i = (int)threadIdx.x; i < n; i += (int)blockDim.x)
        out[(int64_t)i * os] = cu[(int64_t)i * cs] - row0;
}

/* A block takes `kiter` consecutive tiles of 16 * TILES keys of one row (1 at decode, so a short
 * row still spreads over the device); the row's queries are staged once. Each key's score is
 * computed exactly as with one tile a block. */
template <int HEADS, int TILES>
__global__ __launch_bounds__(HEADS * 2) void nano_dsa_token_score_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, TokenScoreMeta m) {
    constexpr int kWaves     = HEADS / 16;
    constexpr int kThreads   = kWaves * 32;
    constexpr int kScoreKeys = 16 * TILES;

    __shared__ __align__(16) uint8_t qa[HEADS * 136];
    __shared__ __align__(16) uint8_t kb[kScoreKeys * 136];
    __shared__ int   sh_seq, sh_rem, pages[kScoreKeys];
    __shared__ float scales[kScoreKeys], coeffs[HEADS], partial[kWaves][kScoreKeys];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int r    = (int)blockIdx.y;
    const int tb   = (int)blockIdx.x * m.kiter * kScoreKeys;

    if (tid == 0) {
        int s = -1;
        const int sr = m.row0 + r;
        for (int i = 0; i < m.seqs; ++i) {
            if (sr >= cu[(int64_t)i * m.cur] && sr < cu[(int64_t)(i + 1) * m.cur]) {
                s = i;
                break;
            }
        }
        sh_seq = s;
        const int p = (s >= 0) ? pos[(int64_t)sr * m.pos_s] : -1;
        sh_rem = (s >= 0 && p >= 0) ? max(0, p - m.window + 1) : 0;
    }
    __syncthreads();

    const int seq = sh_seq;
    const int rem = sh_rem;
    const int tend = min(m.cols, tb + m.kiter * kScoreKeys);
    if (tb >= rem) {
        for (int i = tb + tid; i < tend; i += kThreads) out[(int64_t)r * m.op + i] = -INFINITY;
        return;
    }

    /* A padding head (h >= m.h) has a zero query and a zero coefficient: relu(0) * 0 adds an
     * exact zero to every key's sum. */
    if (tid < HEADS)
        coeffs[tid] = tid < m.h ? qs[(int64_t)r * m.qsr + (int64_t)tid * m.qsc] *
                                      gate[(int64_t)r * m.gr + (int64_t)tid * m.gc]
                                : 0.0f;

    for (int j = tid; j < HEADS * 32; j += kThreads) {
        const int h = j >> 5;
        const int d = (j & 31) * 4;
        *(uint32_t*)(qa + h * 136 + d) =
            h < m.h ? bytes4(q + (int64_t)r * m.qr + (int64_t)h * m.qh + d) : 0u;
    }

    for (int t0 = tb; t0 < tend; t0 += kScoreKeys) {
        if (t0 >= rem) {
            for (int i = t0 + tid; i < tend; i += kThreads) out[(int64_t)r * m.op + i] = -INFINITY;
            break;
        }
        if (t0 != tb) __syncthreads();               /* the previous tile is consumed */
        for (int i = tid; i < kScoreKeys; i += kThreads) {
            const int tok = t0 + i;
            int p = (seq >= 0 && tok < rem && tok < m.cols)
                ? bt[(int64_t)seq * m.btr + (int64_t)(tok / m.bs) * m.btc]
                : -1;
            if (p < 0 || p >= m.pages) p = -1;
            pages[i]  = p;
            scales[i] = (p >= 0)
                ? *(const float*)(cache + (int64_t)p * m.kp + (int64_t)(tok % m.bs) * m.kt + 128)
                : 0.0f;
        }
        __syncthreads();

        for (int j = tid; j < kScoreKeys * 32; j += kThreads) {
            const int b = j >> 5;
            const int d = (j & 31) * 4;
            const int p = pages[b];
            const int tok = t0 + b;
            *(uint32_t*)(kb + b * 136 + d) = (p >= 0)
                ? bytes4(cache + (int64_t)p * m.kp + (int64_t)(tok % m.bs) * m.kt + d)
                : 0u;
        }
        __syncthreads();

        r4d_fp8::f8v acc[TILES];
#pragma unroll
        for (int tile = 0; tile < TILES; ++tile) acc[tile] = r4d_fp8::acc_zero();

#pragma unroll
        for (int d = 0; d < 128; d += 16) {
            const auto a = r4d_fp8::frag<128>(qa, wave * 16, d, lane);
#pragma unroll
            for (int tile = 0; tile < TILES; ++tile)
                acc[tile] = r4d_fp8::mma(a, r4d_fp8::frag<128>(kb, tile * 16, d, lane), acc[tile]);
        }

#pragma unroll
        for (int tile = 0; tile < TILES; ++tile) {
            float val = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                val += fmaxf(acc[tile][j], 0.0f) * coeffs[wave * 16 + (lane >> 4) * 8 + j];
            val += __shfl_xor(val, 16, 32);
            if (lane < 16) partial[wave][tile * 16 + lane] = val;
        }
        __syncthreads();

        for (int i = tid; i < kScoreKeys; i += kThreads) {
            if (t0 + i < m.cols) {
                float total = 0.0f;
#pragma unroll
                for (int w = 0; w < kWaves; ++w) total += partial[w][i];
                out[(int64_t)r * m.op + t0 + i] =
                    (pages[i] >= 0) ? total * scales[i] * m.norm : -INFINITY;
            }
        }
    }
}

} /* namespace */

extern "C" int nano_r4d_dsa_token_score(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 8) return R4D_NO(RAD_E_INVAL);
    RadTensor q = a->t[0], qs = a->t[1], gate = a->t[2];
    const RadTensor &cache = a->t[3], &bt = a->t[4], &pos = a->t[5],
                    &cu = a->t[6], &out = a->t[7];
    const RadTensor* cu_part = r4d_opt(a, 8);
    for (int i = 0; i < 8; ++i)
        if (!a->t[i].data) return R4D_NO(RAD_E_INVAL);

    const int64_t n      = (int64_t)r4d_geti_or(a, "n", 0);
    const int64_t h      = (int64_t)r4d_geti_or(a, "heads", 0);
    const int64_t win    = (int64_t)r4d_geti_or(a, "window", -1);
    const int64_t bs     = (int64_t)r4d_geti_or(a, "block_size", 0);
    const int64_t seqs_p = (int64_t)r4d_geti_or(a, "seqs", 0);
    const int64_t part   = (int64_t)r4d_geti_or(a, "row_part", -1);
    const int64_t M_t    = out.rank >= 2 ? (int64_t)out.shape[0] : 0;
    const int64_t M_b    = (int64_t)r4d_geti_or(a, "M", M_t);
    const int64_t M_p    = std::min(M_t, M_b);

    if (h > 0 && q.rank == 2 && qs.rank == 2 && qs.shape[1] == 1 && gate.rank == 2 &&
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

    if (M_t < 1 || M_b < 1 || M_p < 1 || M_p > 65535 || n != 128 || h < 1 || h > 64 ||
        h % 16 == 0 || win < 0 || bs < 1 || seqs_p < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (!is_f8e4m3(&q) || !is_f32(&qs) || !is_f32(&gate) || !is_u8(&cache) ||
        !is_i32(&bt) || !is_i32(&pos) || !is_i32(&cu) || !is_f32(&out))
        return R4D_NO(RAD_E_DTYPE);
    if (cu_part && part < 0) return R4D_NO(RAD_E_INVAL);
    if (cu_part && !is_i32(cu_part)) return R4D_NO(RAD_E_DTYPE);

    const int64_t rows = M_p;
    if (part > 0 && part > INT_MAX / rows) return R4D_NO(RAD_E_SHAPE);
    const int64_t row0 = part > 0 ? part * rows : 0;

    if (out.rank != 2 || out.shape[0] < rows || out.shape[1] < 1 ||
        out.shape[1] > INT_MAX - 31 || out.stride[1] != 1 || out.stride[0] < out.shape[1])
        return R4D_NO(RAD_E_SHAPE);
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
        (cache.stride[0] % 4) != 0 || ((uintptr_t)cache.data & 3) != 0)
        return R4D_NO(RAD_E_SHAPE);
    if (bt.rank != 2 || bt.shape[0] < 1 || bt.shape[0] > INT_MAX || bt.shape[1] < 1 ||
        bt.stride[1] < 1 || bt.stride[0] < bt.shape[1] * bt.stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || cu.stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (out.shape[1] > bt.shape[1] * bs) return R4D_NO(RAD_E_SHAPE);
    if (cu_part && (cu_part->rank != 1 || cu_part->shape[0] != cu.shape[0] || cu_part->stride[0] < 1))
        return R4D_NO(RAD_E_SHAPE);

    if (part > 0) {
        q.data    = (uint8_t*)q.data + row0 * q.stride[0];
        qs.data   = (float*)qs.data + row0 * qs.stride[0];
        gate.data = (float*)gate.data + row0 * gate.stride[0];
    }

    const float norm = 1.0f / std::sqrt((float)(h * n));
    TokenScoreMeta m{
        (int64_t)q.stride[0], (int64_t)q.stride[1], (int64_t)qs.stride[0], (int64_t)qs.stride[1],
        (int64_t)gate.stride[0], (int64_t)gate.stride[1], (int64_t)cache.stride[0], (int64_t)cache.stride[2],
        (int64_t)bt.stride[0], (int64_t)bt.stride[1], (int64_t)cu.stride[0], (int64_t)pos.stride[0],
        (int64_t)out.stride[0], (int)rows, (int)out.shape[1], (int)bt.shape[0], (int)cache.shape[0],
        (int)bs, (int)win, (int)row0, norm, (int)h, 1
    };
    /* A prefill chunk: 16 tiles a block, so the row's queries are staged once a 512 keys. */
    if (rows >= 64) m.kiter = 16;

    if (cu_part) {
        const int rc = R4D_EMIT(s, nano_dsa_rebase_cu_kernel, dim3(1), dim3(64), 0,
                                (const int32_t*)cu.data, (int32_t*)cu_part->data,
                                (int64_t)cu.stride[0], (int64_t)cu_part->stride[0],
                                (int)cu.shape[0], (int)row0);
        if (rc != RAD_OK) return rc;
    }

#define TOKEN_SCORE_LAUNCH(HH, TT)                                                               \
    R4D_EMIT(s, (nano_dsa_token_score_kernel<HH, TT>),                                                \
             dim3((unsigned)((m.cols + 16 * TT * m.kiter - 1) / (16 * TT * m.kiter)),             \
                  (unsigned)m.rows),                                                             \
             dim3((unsigned)(HH * 2)), 0, (const uint8_t*)q.data, (const float*)qs.data,         \
             (const float*)gate.data, (const uint8_t*)cache.data, (const int32_t*)bt.data,       \
             (const int32_t*)pos.data, (const int32_t*)cu.data, (float*)out.data, m)
#define TOKEN_SCORE_TILES(HH)                                                                    \
    do {                                                                                         \
        if (m.cols <= 32) return TOKEN_SCORE_LAUNCH(HH, 1);                                      \
        return TOKEN_SCORE_LAUNCH(HH, 2);                                                        \
    } while (0)

    if (h <= 16) TOKEN_SCORE_TILES(16);
    if (h <= 32) TOKEN_SCORE_TILES(32);
    if (h <= 48) TOKEN_SCORE_TILES(48);
    TOKEN_SCORE_TILES(64);
#undef TOKEN_SCORE_TILES
#undef TOKEN_SCORE_LAUNCH
}
