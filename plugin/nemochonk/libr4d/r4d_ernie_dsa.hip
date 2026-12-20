/* NemoChonk indexer. Shared libr4d retains aligned scoring, index store, generic selection
 * and MLA. Keep all strides and workspace offsets 64-bit on Windows. */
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
        sh_rem = (s >= 0 && p >= 0) ? max(0, min(p - m.window, m.cols - 1) + 1) : 0;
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

/* ====================================================================== dsa_token_score, 4 heads */

/* NemoChonk's indexer has 4 heads, so a 16-row WMMA tile holds 4 query rows x 4 heads (tile row
 * 4r + h). The padded kernel above spends 12 of 16 rows on zero queries. Here a block takes RG
 * tiles and stages each 64-key tile once for all of them, so the key bytes read per scored
 * (row, key) fall by the tile count. Each lane sums its four heads in the padded kernel's order
 * (h = 0..3, then the zero pads), so the scores are that kernel's bit for bit. Rows share a key
 * tile only in a one-sequence batch (m.seqs == 1); otherwise a block is one row. */
constexpr int kP4Threads = 128;  /* four waves; a wave scores 16 of a tile's 64 keys */
constexpr int kP4Keys    = 64;
constexpr int kP4Iter    = 16;   /* most key tiles a block walks, so its queries are staged once */

template <int RG>
__global__ __launch_bounds__(kP4Threads) void dsa_token_score4_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, TokenScoreMeta m, int rpt,
    int kiter) {
    constexpr int kSlots = RG * 16;  /* WMMA rows of the block: tile * 16 + 4 * row + head */

    __shared__ __align__(16) uint8_t qa[kSlots * 136];
    __shared__ __align__(16) uint8_t kb[kP4Keys * 136];
    __shared__ int   sh_seq[RG * 4], sh_rem[RG * 4];
    __shared__ int   seq_k, rem_k;
    __shared__ int   pages[kP4Keys];
    __shared__ float scales[kP4Keys], coeffs[kSlots];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int nr   = RG * rpt;                              /* rows of the block */
    const int lr0  = (int)blockIdx.y * nr;                  /* its first row, local */
    const int tb   = (int)blockIdx.x * kiter * kP4Keys;
    const int tend = min(m.cols, tb + kiter * kP4Keys);

    if (tid < nr) {
        const int lr = lr0 + tid;
        const int64_t sr = (int64_t)m.row0 + lr;
        int s = -1;
        if (lr < m.rows)
            for (int i = 0; i < m.seqs; ++i)
                if (sr >= cu[(int64_t)i * m.cur] && sr < cu[(int64_t)(i + 1) * m.cur]) {
                    s = i;
                    break;
                }
        const int p = (s >= 0) ? pos[(int64_t)sr * m.pos_s] : -1;
        sh_seq[tid] = (s >= 0 && p >= 0) ? s : -1;
        sh_rem[tid] = (s >= 0 && p >= 0) ? max(0, min(p - m.window, m.cols - 1) + 1) : 0;
    }
    __syncthreads();
    if (tid == 0) {
        int sq = -1, rm = 0;
        for (int k = 0; k < nr; ++k) {
            sq = max(sq, sh_seq[k]);
            rm = max(rm, sh_rem[k]);
        }
        seq_k = sq;
        rem_k = rm;
    }
    __syncthreads();

    const int seq = seq_k, rem = rem_k;
    if (seq < 0 || rem <= 0 || tb >= rem) {
        for (int i = tb + tid; i < tend; i += kP4Threads)
            for (int k = 0; k < nr; ++k)
                if (lr0 + k < m.rows) out[(int64_t)(lr0 + k) * m.op + i] = -INFINITY;
        return;
    }

    /* A slot is live when its row is in the block, the row is causal here, and it is a head. */
    for (int s = tid; s < kSlots; s += kP4Threads) {
        const int tile = s >> 4, rr = (s & 15) >> 2, h = s & 3;
        const int k    = tile * rpt + rr;
        const bool ok = rr < rpt && k < nr && lr0 + k < m.rows && sh_seq[k] >= 0;
        coeffs[s] = ok ? qs[(int64_t)(lr0 + k) * m.qsr + (int64_t)h * m.qsc] *
                             gate[(int64_t)(lr0 + k) * m.gr + (int64_t)h * m.gc]
                       : 0.0f;
    }
    for (int j = tid; j < kSlots * 32; j += kP4Threads) {
        const int s = j >> 5, d = (j & 31) * 4;
        const int tile = s >> 4, rr = (s & 15) >> 2, h = s & 3;
        const int k    = tile * rpt + rr;
        const bool ok = rr < rpt && k < nr && lr0 + k < m.rows && sh_seq[k] >= 0;
        *(uint32_t*)(qa + s * 136 + d) =
            ok ? bytes4(q + (int64_t)(lr0 + k) * m.qr + (int64_t)h * m.qh + d) : 0u;
    }

    for (int t0 = tb; t0 < tend; t0 += kP4Keys) {
        if (t0 >= rem) {
            for (int i = t0 + tid; i < tend; i += kP4Threads)
                for (int k = 0; k < nr; ++k)
                    if (lr0 + k < m.rows) out[(int64_t)(lr0 + k) * m.op + i] = -INFINITY;
            break;
        }
        if (t0 != tb) __syncthreads();   /* the previous tile is consumed */
        for (int i = tid; i < kP4Keys; i += kP4Threads) {
            const int tok = t0 + i;
            int p = (tok < rem && tok < m.cols)
                ? bt[(int64_t)seq * m.btr + (int64_t)(tok / m.bs) * m.btc]
                : -1;
            if (p < 0 || p >= m.pages) p = -1;
            pages[i]  = p;
            scales[i] = (p >= 0)
                ? *(const float*)(cache + (int64_t)p * m.kp + (int64_t)(tok % m.bs) * m.kt + 128)
                : 0.0f;
        }
        __syncthreads();
        for (int j = tid; j < kP4Keys * 32; j += kP4Threads) {
            const int b = j >> 5, d = (j & 31) * 4;
            const int p = pages[b];
            const int tok = t0 + b;
            *(uint32_t*)(kb + b * 136 + d) = (p >= 0)
                ? bytes4(cache + (int64_t)p * m.kp + (int64_t)(tok % m.bs) * m.kt + d)
                : 0u;
        }
        __syncthreads();

        r4d_fp8::f8v acc[RG];
#pragma unroll
        for (int tile = 0; tile < RG; ++tile) acc[tile] = r4d_fp8::acc_zero();
#pragma unroll
        for (int d = 0; d < 128; d += 16) {
            const auto b = r4d_fp8::frag<128>(kb, wave * 16, d, lane);
#pragma unroll
            for (int tile = 0; tile < RG; ++tile)
                acc[tile] = r4d_fp8::mma(r4d_fp8::frag<128>(qa, tile * 16, d, lane), b, acc[tile]);
        }

        /* Lane (g, col) holds rows 8g..8g+7 of each tile, i.e. query rows 2g and 2g+1, for key
         * wave * 16 + col. Each query row sums its four heads in order, as the padded kernel does. */
        const int g = lane >> 4, col = lane & 15;
        const int i = wave * 16 + col, tok = t0 + i;
        const int p = pages[i];
        const float sc = scales[i];
#pragma unroll
        for (int tile = 0; tile < RG; ++tile)
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int rr = 2 * g + s, k = tile * rpt + rr;
                if (rr >= rpt || k >= nr || lr0 + k >= m.rows || tok >= m.cols) continue;
                float val = 0.0f;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const int j = s * 4 + h;
                    val += fmaxf(acc[tile][j], 0.0f) * coeffs[tile * 16 + g * 8 + j];
                }
                out[(int64_t)(lr0 + k) * m.op + tok] =
                    (p >= 0 && tok < sh_rem[k]) ? val * sc * m.norm : -INFINITY;
            }
    }
}

} /* namespace */

static int token_score_impl(const RadArgs* a, RadStream s, bool packed) {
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

    if (h > 0 && h <= 64 && q.rank == 2 && qs.rank == 2 && qs.shape[1] == 1 && gate.rank == 2 &&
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
        h % 16 == 0 || (packed && h != 4) || win < 0 || win > INT_MAX ||
        bs < 1 || bs > INT_MAX || seqs_p < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (!is_f8e4m3(&q) || !is_f32(&qs) || !is_f32(&gate) || !is_u8(&cache) ||
        !is_i32(&bt) || !is_i32(&pos) || !is_i32(&cu) || !is_f32(&out))
        return R4D_NO(RAD_E_DTYPE);
    if (cu_part && part < 0) return R4D_NO(RAD_E_INVAL);
    if (cu_part && !is_i32(cu_part)) return R4D_NO(RAD_E_DTYPE);

    const int64_t rows = M_p;
    if (part > 0 && part > (INT_MAX - rows) / rows) return R4D_NO(RAD_E_SHAPE);
    const int64_t row0 = part > 0 ? part * rows : 0;

    if (out.rank != 2 || out.shape[0] < rows || out.shape[1] < 1 ||
        out.shape[1] > INT_MAX - 1024 || out.stride[1] != 1 || out.stride[0] < out.shape[1])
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
    if (bt.rank != 2 || bt.shape[0] < 1 || bt.shape[0] >= INT_MAX || bt.shape[1] < 1 ||
        bt.shape[1] > INT_MAX ||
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

#define DSA_SCORE4_LAUNCH(RR)                                                                    \
    R4D_EMIT(s, (dsa_token_score4_kernel<RR>), dim3(gx, gy_u), dim3(kP4Threads), 0,               \
             (const uint8_t*)q.data, (const float*)qs.data, (const float*)gate.data,             \
             (const uint8_t*)cache.data, (const int32_t*)bt.data, (const int32_t*)pos.data,      \
             (const int32_t*)cu.data, (float*)out.data, m, rpt, kiter)
    if (packed) {
        /* One sequence: a block's rows share a key tile, four rows a query tile. Several
         * sequences: one row a block, its tile holding that row alone. */
        const int rpt   = m.seqs == 1 ? 4 : 1;
        const int64_t tiles = (rows + rpt - 1) / rpt;
        const int rg    = rpt == 1 ? 1 : tiles >= 8 ? 8 : tiles >= 4 ? 4 : tiles >= 2 ? 2 : 1;
        /* Few rows (decode) at a short context: walk fewer key tiles a block, so the grid still
         * fills the device (about 512 blocks) instead of one long block per row. */
        const int64_t nt    = (m.cols + kP4Keys - 1) / kP4Keys;
        const int64_t gy    = (rows + rg * rpt - 1) / (rg * rpt);
        const int64_t want  = std::max(int64_t{1}, 512 / gy);
        const int kiter  = (int)std::min<int64_t>(kP4Iter, std::max(int64_t{1}, (nt + want - 1) / want));
        const unsigned gx = (unsigned)((nt + kiter - 1) / kiter);
        const unsigned gy_u = (unsigned)gy;
        if (rg == 8) return DSA_SCORE4_LAUNCH(8);
        if (rg == 4) return DSA_SCORE4_LAUNCH(4);
        if (rg == 2) return DSA_SCORE4_LAUNCH(2);
        return DSA_SCORE4_LAUNCH(1);
    }
#undef DSA_SCORE4_LAUNCH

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

extern "C" int nano_r4d_dsa_token_score(const RadArgs* a, RadStream s) {
    return token_score_impl(a, s, false);
}

extern "C" int nano_r4d_dsa_token_score_h4(const RadArgs* a, RadStream s) {
    return token_score_impl(a, s, true);
}

namespace {

constexpr int kSelThreads = 256;
constexpr int kSelWave    = 32;
constexpr int kSelWaves   = kSelThreads / kSelWave;
constexpr int kSelBins    = 256;
constexpr int kSelLdsCap  = 8192;
constexpr int kSelMaxM    = 64;  /* LDS caching limit for the batched fallback */

static inline int select_lds_cap() {
    static const int cap = [] {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return 0;
        hipDeviceProp_t pr{};
        if (hipGetDeviceProperties(&pr, dev) != hipSuccess) return 0;
        const size_t stat = 4096;
        if (pr.sharedMemPerBlock <= stat) return 0;
        const size_t room = (pr.sharedMemPerBlock - stat) / sizeof(uint32_t);
        return (int)(room < (size_t)kSelLdsCap ? room : (size_t)kSelLdsCap);
    }();
    return cap;
}

__device__ __forceinline__ uint32_t dsa_keyof(float v, int32_t slot) {
    if (slot < 0 || !__builtin_isfinite(v)) return 0u;
    const uint32_t bits = (v == 0.0f) ? 0u : __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ void sel_bin_suffix(const uint32_t* hist, uint32_t* suf, uint32_t* wt) {
    const int t = (int)threadIdx.x, lane = t & 31, wave = t >> 5;
    uint32_t x = 0;
    if (t < kSelBins) {
        x = r4d_wave_suffix_u32(hist[t], lane);
        if (lane == 0) wt[wave] = x;
    }
    __syncthreads();
    if (t < kSelBins) {
        uint32_t above = 0;
        for (int w = wave + 1; w < kSelBins / kSelWave; ++w) above += wt[w];
        suf[t] = x + above;
    }
    __syncthreads();
}

/* ====================================================================== dsa_token_select, batched */

/* The selection of dsa_token_select_kernel, slot for slot: the same keys, the same four radix
 * passes, a tie at the threshold keeps the lower token, and the slots are the hi tokens ascending,
 * then the tie tokens ascending (zero window). The difference is in the walks over the keys: a
 * thread takes kSel2U keys per step with all their loads in flight, and the compaction scans a
 * batch of kSel2U * 256 keys with two barriers instead of about five per 256. */
constexpr int kSel2U = 16;

__global__ __launch_bounds__(kSelThreads) void dsa_token_select_batched_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int nb, int bs, int topk, int nseq, int s_cols,
    int64_t s_ld, int64_t bt_rs, int64_t bt_cs, int64_t o_ld,
    int64_t pos_s, int64_t cu_s, int64_t len_s, int cap) {
    __shared__ uint32_t hist[kSelBins];
    __shared__ uint32_t suf[kSelBins];
    __shared__ uint32_t wsum[kSelWaves];
    __shared__ uint32_t cnt_h[kSel2U * kSelWaves], cnt_e[kSel2U * kSelWaves];
    __shared__ uint32_t sh_T, sh_need;
    __shared__ int      sh_seq;
    extern __shared__ uint32_t sh_key[];

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;

    if (t == 0) sh_seq = -1;
    __syncthreads();
    for (int i = t; i < nseq; i += kSelThreads)
        if (m >= cu[(int64_t)i * cu_s] && m < cu[(int64_t)(i + 1) * cu_s]) sh_seq = i;
    __syncthreads();

    const int seq = sh_seq;
    const int p   = (seq >= 0) ? pos[(int64_t)m * pos_s] : -1;
    int32_t* ou   = slots + (size_t)m * o_ld;

    if (seq < 0 || p < 0) {
        for (int i = t; i < topk; i += kSelThreads) ou[i] = -1;
        if (t == 0) length[(int64_t)m * len_s] = 0;
        return;
    }

    const int max_tok = nb * bs;
    const int sc_lim  = scores ? min(s_cols, max_tok) : max_tok;
    const int rem_end = min(p, sc_lim - 1) + 1;

    const float*   sc = scores ? (scores + (size_t)m * s_ld) : nullptr;
    const int32_t* tb = bt + (size_t)seq * bt_rs;

    auto slot_at = [&](int tok) -> int32_t {
        const int32_t pg = tb[(int64_t)(tok / bs) * bt_cs];
        return (pg >= 0) ? (int32_t)((int64_t)pg * bs + (tok % bs)) : -1;
    };
    auto key_at = [&](int tok) -> uint32_t {
        return dsa_keyof(sc ? sc[tok] : 0.0f, slot_at(tok));
    };

    const bool cached = (cap > 0 && rem_end <= cap);
    if (cached) {
        for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
            const int b = b0 + t;
            if (b < rem_end) sh_key[b] = key_at(b);
        }
        __syncthreads();
    }

    uint32_t T = 0, need = 0;
    if (rem_end > topk) {
        uint32_t fixed = 0, want = (uint32_t)topk;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0;
            __syncthreads();
            const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (int b0 = t; b0 < rem_end; b0 += kSelThreads * kSel2U) {
                uint32_t kk[kSel2U];
#pragma unroll
                for (int u = 0; u < kSel2U; ++u) {
                    const int b = b0 + u * kSelThreads;
                    kk[u] = (b < rem_end) ? (cached ? sh_key[b] : key_at(b)) : 0u;
                }
#pragma unroll
                for (int u = 0; u < kSel2U; ++u)
                    if (kk[u] != 0u && (kk[u] & mask) == (fixed & mask))
                        atomicAdd(&hist[(kk[u] >> shift) & 255u], 1u);
            }
            __syncthreads();
            sel_bin_suffix(hist, suf, wsum);
            if (t == 0) { sh_T = fixed; sh_need = want - suf[0]; }
            __syncthreads();
            {
                const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
                if (suf[t] >= want && after < want) {
                    sh_T    = fixed | ((uint32_t)t << shift);
                    sh_need = want - after;
                }
            }
            __syncthreads();
            const bool every = (shift == 24) && (suf[0] <= want);
            fixed = every ? 0u : sh_T;
            want  = sh_need;
            if (every) break;
        }
        T    = fixed;
        need = want;
    }

    /* Batches of kSel2U * 256 keys in token order. Within a batch the position of an item is the
     * count before its (step, wave) pair plus its lanes below, so the order stays token order. */
    uint32_t n_h = 0, n_e = 0;
    for (int b0 = 0; b0 < rem_end; b0 += kSelThreads * kSel2U) {
        uint32_t kk[kSel2U];
#pragma unroll
        for (int u = 0; u < kSel2U; ++u) {
            const int b = b0 + u * kSelThreads + t;
            kk[u] = (b < rem_end) ? (cached ? sh_key[b] : key_at(b)) : 0u;
        }
        uint64_t mh[kSel2U], me[kSel2U];
#pragma unroll
        for (int u = 0; u < kSel2U; ++u) {
            const bool hi = (kk[u] != 0u) && (rem_end <= topk || kk[u] > T);
            const bool eq = (kk[u] != 0u) && (rem_end > topk) && (kk[u] == T);
            mh[u] = __ballot(hi);
            me[u] = __ballot(eq);
            if (lane == 0) {
                cnt_h[u * kSelWaves + wave] = (uint32_t)__popcll(mh[u]);
                cnt_e[u * kSelWaves + wave] = (uint32_t)__popcll(me[u]);
            }
        }
        __syncthreads();
        uint32_t run_h = n_h, run_e = n_e;
#pragma unroll
        for (int u = 0; u < kSel2U; ++u) {
            uint32_t off_h = 0, off_e = 0, tot_h = 0, tot_e = 0;
            for (int w = 0; w < kSelWaves; ++w) {
                const uint32_t ch = cnt_h[u * kSelWaves + w], ce = cnt_e[u * kSelWaves + w];
                if (w < wave) { off_h += ch; off_e += ce; }
                tot_h += ch;
                tot_e += ce;
            }
            const uint64_t below = (1ull << lane) - 1ull;
            const uint32_t rh = off_h + (uint32_t)__popcll(mh[u] & below);
            const uint32_t re = off_e + (uint32_t)__popcll(me[u] & below);
            const int b = b0 + u * kSelThreads + t;
            const bool hi = (kk[u] != 0u) && (rem_end <= topk || kk[u] > T);
            const bool eq = (kk[u] != 0u) && (rem_end > topk) && (kk[u] == T);
            if (hi && run_h + rh < (uint32_t)topk) ou[run_h + rh] = slot_at(b);
            if (eq && run_e + re < need)
                ou[(uint32_t)topk - need + run_e + re] = slot_at(b);
            run_h += tot_h;
            run_e += tot_e;
        }
        n_h = run_h;
        n_e = run_e;
        __syncthreads();
    }

    const uint32_t total_out = (rem_end > topk && T != 0u) ? (uint32_t)topk : n_h;
    for (int i = t + (int)total_out; i < topk; i += kSelThreads) ou[i] = -1;
    if (t == 0) length[(int64_t)m * len_s] = (int32_t)total_out;
}

/* ====================================================================== dsa_token_select, split */

/* The selection of dsa_token_select_batched_kernel with one row over many blocks. A row's keys
 * are cut into chunks of kSpChunk; a block owns one chunk, so a 1M-key row fills the device. The
 * threshold comes from four 8-bit radix passes: each pass writes one histogram per chunk, one
 * block picks the bin that holds the topk-th key, and the next pass narrows to it. Then one pass
 * counts the hi and tie keys per chunk, a scan gives each chunk its offsets, and one pass writes
 * the slots. Same tie rule and slot order as the single-block kernel; everything is in order of
 * token, so the result is deterministic. Scratch per row: the state, the chunk histograms, and
 * the chunk counts. */
constexpr int kSpThreads = 256;
constexpr int kSpChunk   = 4096;
constexpr int kSpItems   = kSpChunk / kSpThreads;   /* keys a thread takes in a chunk */
constexpr int kSpState   = 8;                       /* seq, rem_end, fixed, want, -, -, done, n_hi */

static inline int64_t sp_stride(int64_t cmax) { return kSpState + 256 * cmax + 2 * cmax; }
static inline int64_t sp_cmax(int64_t nb, int64_t bs) { return (nb * bs + kSpChunk - 1) / kSpChunk; }
constexpr int64_t kSpMaxRows = 64;
constexpr int64_t kSpMaxChunks = (1 << 20) / kSpChunk;
static inline int64_t sp_bytes(int64_t rows, int64_t chunks) {
    return rows * sp_stride(chunks) * (int64_t)sizeof(uint32_t);
}

__device__ __forceinline__ uint32_t sp_key(const float* sc, const int32_t* tb, int bs, int64_t bt_cs,
                                           int tok) {
    const int32_t pg = tb[(int64_t)(tok / bs) * bt_cs];
    const int32_t slot = (pg >= 0) ? (int32_t)((int64_t)pg * bs + (tok % bs)) : -1;
    return dsa_keyof(sc ? sc[tok] : 0.0f, slot);
}

__global__ __launch_bounds__(kSpThreads) void dsa_sel_init_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, uint32_t* __restrict__ ws, int64_t stride,
    int nb, int bs, int topk, int nseq, int s_cols, int64_t pos_s, int64_t cu_s) {
    const int m = (int)blockIdx.x;
    if (threadIdx.x != 0) return;
    uint32_t* st = ws + (int64_t)m * stride;
    int seq = -1;
    for (int i = 0; i < nseq; ++i)
        if (m >= cu[(int64_t)i * cu_s] && m < cu[(int64_t)(i + 1) * cu_s]) seq = i;
    const int p = (seq >= 0) ? pos[(int64_t)m * pos_s] : -1;
    int rem = 0;
    if (seq >= 0 && p >= 0) {
        const int max_tok = nb * bs;
        const int sc_lim  = scores ? min(s_cols, max_tok) : max_tok;
        rem = min(p, sc_lim - 1) + 1;
    }
    st[0] = (uint32_t)seq;
    st[1] = (uint32_t)rem;
    st[2] = 0u;
    st[3] = (uint32_t)topk;
    st[6] = (rem <= topk) ? 1u : 0u;   /* no threshold needed: every nonzero key is hi */
    st[7] = 0u;
}

/* Pass `sh` of the radix: this chunk's histogram of the digit, over the keys that match the
 * threshold prefix found so far. */
__global__ __launch_bounds__(kSpThreads) void dsa_sel_hist_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt, uint32_t* __restrict__ ws,
    int64_t stride, int bs, int64_t bt_rs, int64_t bt_cs, int64_t s_ld, int sh) {
    __shared__ uint32_t h[256];
    const int c = (int)blockIdx.x, m = (int)blockIdx.y, t = (int)threadIdx.x;
    uint32_t* st = ws + (int64_t)m * stride;
    const int rem = (int)st[1];
    if (st[6] || c * kSpChunk >= rem) return;
    const int seq = (int)st[0];
    const uint32_t fixed = st[2];
    const uint32_t mask  = (sh == 24) ? 0u : (0xFFFFFFFFu << (sh + 8));
    const float* sc = scores ? scores + (int64_t)m * s_ld : nullptr;
    const int32_t* tb = bt + (int64_t)seq * bt_rs;
    const int b_lo = c * kSpChunk, b_hi = min(rem, b_lo + kSpChunk);

    h[t] = 0u;
    __syncthreads();
#pragma unroll
    for (int u = 0; u < kSpItems; ++u) {
        const int b = b_lo + u * kSpThreads + t;
        if (b < b_hi) {
            const uint32_t k = sp_key(sc, tb, bs, bt_cs, b);
            if (k != 0u && (k & mask) == (fixed & mask)) atomicAdd(&h[(k >> sh) & 255u], 1u);
        }
    }
    __syncthreads();
    ws[(int64_t)m * stride + kSpState + (int64_t)c * 256 + t] = h[t];
}

/* The bin of pass `sh` that holds the topk-th key, from the chunk histograms. */
__global__ __launch_bounds__(kSpThreads) void dsa_sel_choose_kernel(
    uint32_t* __restrict__ ws, int64_t stride, int sh) {
    __shared__ uint32_t tot[256], suf[256], wsum[kSelWaves];
    const int m = (int)blockIdx.x, t = (int)threadIdx.x;
    uint32_t* st = ws + (int64_t)m * stride;
    const bool done = st[6] != 0u;   /* uniform across the block */
    if (done) return;
    const int nch = ((int)st[1] + kSpChunk - 1) / kSpChunk;
    uint32_t s = 0;
    for (int c = 0; c < nch; ++c) s += ws[(int64_t)m * stride + kSpState + (int64_t)c * 256 + t];
    tot[t] = s;
    __syncthreads();
    sel_bin_suffix(tot, suf, wsum);
    const uint32_t want = st[3], fixed = st[2];
    __syncthreads();   /* All waves read the old prefix before the winning lane updates it. */
    if (sh == 24 && suf[0] <= want) {   /* every nonzero key is taken */
        if (t == 0) { st[2] = 0u; st[6] = 1u; }
        return;
    }
    const uint32_t after = (t + 1 < 256) ? suf[t + 1] : 0u;
    if (suf[t] >= want && after < want) {
        st[2] = fixed | ((uint32_t)t << sh);
        st[3] = want - after;
    }
}

/* Hi and tie counts per chunk. */
__global__ __launch_bounds__(kSpThreads) void dsa_sel_cnt_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt, uint32_t* __restrict__ ws,
    int64_t stride, int64_t cmax, int topk, int bs, int64_t bt_rs, int64_t bt_cs, int64_t s_ld) {
    __shared__ uint32_t ch_h, ch_e;
    const int c = (int)blockIdx.x, m = (int)blockIdx.y, t = (int)threadIdx.x;
    uint32_t* st = ws + (int64_t)m * stride;
    uint32_t* cnt_h = st + kSpState + 256 * cmax;
    uint32_t* cnt_e = cnt_h + cmax;
    const int rem = (int)st[1];
    if (c * kSpChunk >= rem) {
        if (t == 0) { cnt_h[c] = 0u; cnt_e[c] = 0u; }
        return;
    }
    const int seq = (int)st[0];
    const uint32_t T = st[2];
    const float* sc = scores ? scores + (int64_t)m * s_ld : nullptr;
    const int32_t* tb = bt + (int64_t)seq * bt_rs;
    const int b_lo = c * kSpChunk, b_hi = min(rem, b_lo + kSpChunk);
    const bool all = rem <= topk;
    if (t == 0) { ch_h = 0u; ch_e = 0u; }
    __syncthreads();
    uint32_t lh = 0, le = 0;
#pragma unroll
    for (int u = 0; u < kSpItems; ++u) {
        const int b = b_lo + u * kSpThreads + t;
        if (b < b_hi) {
            const uint32_t k = sp_key(sc, tb, bs, bt_cs, b);
            lh += (k != 0u && (all || k > T)) ? 1u : 0u;
            le += (k != 0u && !all && k == T) ? 1u : 0u;
        }
    }
    atomicAdd(&ch_h, lh);
    atomicAdd(&ch_e, le);
    __syncthreads();
    if (t == 0) { cnt_h[c] = ch_h; cnt_e[c] = ch_e; }
}

/* Exclusive scan of the chunk counts (one thread, cmax entries); n_hi is the row's hi total. */
__global__ __launch_bounds__(kSpThreads) void dsa_sel_scan_kernel(
    uint32_t* __restrict__ ws, int64_t stride, int64_t cmax) {
    const int m = (int)blockIdx.x;
    if (threadIdx.x != 0) return;
    uint32_t* st = ws + (int64_t)m * stride;
    uint32_t* cnt_h = st + kSpState + 256 * cmax;
    uint32_t* cnt_e = cnt_h + cmax;
    uint32_t ah = 0, ae = 0;
    for (int64_t c = 0; c < cmax; ++c) {
        const uint32_t h = cnt_h[c], e = cnt_e[c];
        cnt_h[c] = ah;
        cnt_e[c] = ae;
        ah += h;
        ae += e;
    }
    st[7] = ah;
}

/* Slots: the chunk's hi keys at its offset, its tie keys at the offset within the tie group. */
__global__ __launch_bounds__(kSpThreads) void dsa_sel_write_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt, uint32_t* __restrict__ ws,
    int64_t stride, int64_t cmax, int topk, int bs, int64_t bt_rs, int64_t bt_cs, int64_t s_ld,
    int32_t* __restrict__ slots, int64_t o_ld) {
    __shared__ uint32_t wh[kSpItems * kSelWaves], we[kSpItems * kSelWaves];
    const int c = (int)blockIdx.x, m = (int)blockIdx.y, t = (int)threadIdx.x;
    const int lane = t & 31, wave = t >> 5;
    uint32_t* st = ws + (int64_t)m * stride;
    const int rem = (int)st[1];
    if (c * kSpChunk >= rem) return;
    uint32_t* cnt_h = st + kSpState + 256 * cmax;
    uint32_t* cnt_e = cnt_h + cmax;
    const int seq = (int)st[0];
    const uint32_t T = st[2], need = st[3];
    const bool all = rem <= topk;
    const float* sc = scores ? scores + (int64_t)m * s_ld : nullptr;
    const int32_t* tb = bt + (int64_t)seq * bt_rs;
    int32_t* ou = slots + (int64_t)m * o_ld;
    const int b_lo = c * kSpChunk, b_hi = min(rem, b_lo + kSpChunk);

    uint64_t mh[kSpItems], me[kSpItems];
#pragma unroll
    for (int u = 0; u < kSpItems; ++u) {
        const int b = b_lo + u * kSpThreads + t;
        uint32_t k = 0u;
        if (b < b_hi) k = sp_key(sc, tb, bs, bt_cs, b);
        const bool hi = (k != 0u) && (all || k > T);
        const bool eq = (k != 0u) && !all && (k == T);
        mh[u] = __ballot(hi);
        me[u] = __ballot(eq);
        if (lane == 0) {
            wh[u * kSelWaves + wave] = (uint32_t)__popcll(mh[u]);
            we[u * kSelWaves + wave] = (uint32_t)__popcll(me[u]);
        }
    }
    __syncthreads();
    uint32_t run_h = cnt_h[c], run_e = cnt_e[c];
    const uint64_t below = (1ull << lane) - 1ull;
#pragma unroll
    for (int u = 0; u < kSpItems; ++u) {
        uint32_t off_h = 0, off_e = 0, tot_h = 0, tot_e = 0;
        for (int w = 0; w < kSelWaves; ++w) {
            const uint32_t ch = wh[u * kSelWaves + w], ce = we[u * kSelWaves + w];
            if (w < wave) { off_h += ch; off_e += ce; }
            tot_h += ch;
            tot_e += ce;
        }
        const int b = b_lo + u * kSpThreads + t;
        if (b < b_hi) {
            const bool hi = (mh[u] >> lane) & 1ull;
            const bool eq = (me[u] >> lane) & 1ull;
            const uint32_t rh = run_h + off_h + (uint32_t)__popcll(mh[u] & below);
            const uint32_t re = run_e + off_e + (uint32_t)__popcll(me[u] & below);
            if (hi && rh < (uint32_t)topk) {
                const int32_t pg = tb[(int64_t)(b / bs) * bt_cs];
                ou[rh] = (pg >= 0) ? (int32_t)((int64_t)pg * bs + (b % bs)) : -1;
            }
            if (eq && re < need) {
                const int32_t pg = tb[(int64_t)(b / bs) * bt_cs];
                ou[(uint32_t)topk - need + re] = (pg >= 0) ? (int32_t)((int64_t)pg * bs + (b % bs)) : -1;
            }
        }
        run_h += tot_h;
        run_e += tot_e;
    }
}

/* The output tail: the slots beyond the selected count are -1, and the length is written. */
__global__ __launch_bounds__(kSpThreads) void dsa_sel_fin_kernel(
    uint32_t* __restrict__ ws, int64_t stride, int topk, int32_t* __restrict__ slots,
    int32_t* __restrict__ length, int64_t o_ld, int64_t len_s) {
    const int m = (int)blockIdx.x, t = (int)threadIdx.x;
    uint32_t* st = ws + (int64_t)m * stride;
    const int rem = (int)st[1];
    const uint32_t T = st[2];
    const uint32_t total = (rem > topk && T != 0u) ? (uint32_t)topk : st[7];
    int32_t* ou = slots + (int64_t)m * o_ld;
    for (int i = (int)total + t; i < topk; i += kSpThreads) ou[i] = -1;
    if (t == 0) length[(int64_t)m * len_s] = (int32_t)total;
}

/* The split pipeline (dsa_sel_*_kernel) for one batch of rows; see the kernels above. */
static int select_split_launch(const RadArgs* a, RadStream s, const float* scores,
                               const int32_t* bt, const int32_t* pos, const int32_t* cu,
                               int32_t* slots, int32_t* length, int nb, int bs, int topk,
                               int nseq, int s_cols, int64_t s_ld, int64_t bt_rs, int64_t bt_cs, int64_t o_ld,
                               int64_t pos_s, int64_t cu_s, int64_t len_s, int64_t M) {
    const int64_t cmax   = sp_cmax(nb, bs);
    const int64_t stride = sp_stride(cmax);
    uint32_t* ws         = (uint32_t*)a->scratch;
    int rc = R4D_EMIT(s, dsa_sel_init_kernel, dim3((unsigned)M), dim3(kSpThreads), 0, scores,
                      pos, cu, ws, stride, nb, bs, topk, nseq, s_cols, pos_s, cu_s);
    if (rc != RAD_OK) return rc;
    for (int sh = 24; sh >= 0; sh -= 8) {
        rc = R4D_EMIT(s, dsa_sel_hist_kernel, dim3((unsigned)cmax, (unsigned)M), dim3(kSpThreads),
                      0, scores, bt, ws, stride, bs, bt_rs, bt_cs, s_ld, sh);
        if (rc != RAD_OK) return rc;
        rc = R4D_EMIT(s, dsa_sel_choose_kernel, dim3((unsigned)M), dim3(kSpThreads), 0, ws, stride,
                      sh);
        if (rc != RAD_OK) return rc;
    }
    rc = R4D_EMIT(s, dsa_sel_cnt_kernel, dim3((unsigned)cmax, (unsigned)M), dim3(kSpThreads), 0,
                  scores, bt, ws, stride, cmax, topk, bs, bt_rs, bt_cs, s_ld);
    if (rc != RAD_OK) return rc;
    rc = R4D_EMIT(s, dsa_sel_scan_kernel, dim3((unsigned)M), dim3(kSpThreads), 0, ws, stride, cmax);
    if (rc != RAD_OK) return rc;
    rc = R4D_EMIT(s, dsa_sel_write_kernel, dim3((unsigned)cmax, (unsigned)M), dim3(kSpThreads), 0,
                  scores, bt, ws, stride, cmax, topk, bs, bt_rs, bt_cs, s_ld, slots, o_ld);
    if (rc != RAD_OK) return rc;
    return R4D_EMIT(s, dsa_sel_fin_kernel, dim3((unsigned)M), dim3(kSpThreads), 0, ws, stride,
                    topk, slots, length, o_ld, len_s);
}

} /* namespace */

/* The planner supplies params alone at the top of the M band. Even a prefill band can
 * serve decode. Reserve at most 64 rows for a 1M-token block table, then check the live
 * table and available bytes at launch. */
extern "C" int64_t nano_r4d_dsa_token_select_nemo_scratch(const RadArgs* a) {
    const int64_t M = r4d_geti_or(a, "M", 0);
    return M > 0 ? sp_bytes(std::min(M, kSpMaxRows), kSpMaxChunks) : 0;
}

extern "C" int nano_r4d_dsa_token_select_nemo(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 6) return R4D_NO(RAD_E_INVAL);
    const RadTensor* scores = r4d_opt(a, 0);
    const RadTensor* bt     = r4d_opt(a, 1);
    const RadTensor* pos    = r4d_opt(a, 2);
    const RadTensor* cu     = r4d_opt(a, 3);
    const RadTensor* slots  = r4d_opt(a, 4);
    const RadTensor* length = r4d_opt(a, 5);
    if (!bt || !pos || !cu || !slots || !length) return R4D_NO(RAD_E_INVAL);

    if ((scores && !is_f32(scores)) || !is_i32(bt) || !is_i32(pos) || !is_i32(cu) ||
        !is_i32(slots) || !is_i32(length))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t M_t    = pos->rank >= 1 ? (int64_t)pos->shape[0] : 0;
    const int64_t M_p    = (int64_t)r4d_geti_or(a, "M", M_t);
    const int64_t M      = std::min(M_t, M_p);
    const int64_t topk   = (int64_t)r4d_geti_or(a, "topk", 0);
    const int64_t win    = (int64_t)r4d_geti_or(a, "window", -1);
    const int64_t bs     = (int64_t)r4d_geti_or(a, "block_size", 0);
    const int64_t seqs_p = (int64_t)r4d_geti_or(a, "seqs", 0);
    if (M_t < 1 || M_p < 1 || M < 1 || M > 65535 || topk != 2048 || win != 0 || bs < 1 || seqs_p < 1)
        return R4D_NO(RAD_E_SHAPE);

    if (bt->rank != 2 || bt->shape[0] < 1 || bt->shape[0] > INT_MAX - kSelThreads || bt->shape[1] < 1 ||
        bt->shape[1] > (INT_MAX - 2 * kSpChunk) / bs ||
        bt->stride[1] < 1 || bt->stride[0] < bt->shape[1] * bt->stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (cu->rank != 1 || cu->shape[0] != bt->shape[0] + 1 || cu->stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (pos->rank != 1 || pos->shape[0] < M || pos->stride[0] < 1) return R4D_NO(RAD_E_SHAPE);
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < topk ||
        slots->stride[1] != 1 || slots->stride[0] < topk)
        return R4D_NO(RAD_E_SHAPE);
    if (length->rank != 1 || length->shape[0] < M || length->stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (scores && (scores->rank != 2 || scores->shape[0] < M || scores->shape[1] < 1 ||
                   scores->shape[1] > INT_MAX ||
                   scores->stride[1] != 1 || scores->stride[0] < scores->shape[1]))
        return R4D_NO(RAD_E_SHAPE);

    const int64_t max_tok = bt->shape[1] * bs;
    const int64_t sc_lim  = scores ? std::min<int64_t>(scores->shape[1], max_tok) : max_tok;
    /* A single group covers the entire decode batch. Tall prefills and tables outside
     * the split band use the batched kernel even if a larger shared arena is available. */
    const int64_t chunks = sp_cmax(bt->shape[1], bs);
    if (M <= kSpMaxRows && chunks >= 4 && chunks <= kSpMaxChunks && a->scratch &&
        ((uintptr_t)a->scratch % alignof(uint32_t)) == 0 && a->scratch_bytes >= sp_bytes(M, chunks)) {
        return select_split_launch(
            a, s, scores ? (const float*)scores->data : nullptr, (const int32_t*)bt->data,
            (const int32_t*)pos->data, (const int32_t*)cu->data, (int32_t*)slots->data,
            (int32_t*)length->data, (int)bt->shape[1], (int)bs, (int)topk, (int)bt->shape[0],
            scores ? (int)scores->shape[1] : 0, scores ? scores->stride[0] : 0,
            bt->stride[0], bt->stride[1], slots->stride[0], pos->stride[0], cu->stride[0],
            length->stride[0], M);
    }

    int cap = (M <= kSelMaxM) ? select_lds_cap() : 0;
    if ((int64_t)cap > sc_lim) cap = (int)sc_lim;

    return R4D_EMIT(s, dsa_token_select_batched_kernel, dim3((unsigned)M), dim3(kSelThreads),
                    (size_t)cap * sizeof(uint32_t),
                    scores ? (const float*)scores->data : nullptr,
                    (const int32_t*)bt->data, (const int32_t*)pos->data,
                    (const int32_t*)cu->data, (int32_t*)slots->data, (int32_t*)length->data,
                    (int)bt->shape[1], (int)bs, (int)topk, (int)bt->shape[0],
                    scores ? (int)scores->shape[1] : 0,
                    scores ? (int64_t)scores->stride[0] : 0LL,
                    (int64_t)bt->stride[0], (int64_t)bt->stride[1], (int64_t)slots->stride[0],
                    (int64_t)pos->stride[0], (int64_t)cu->stride[0], (int64_t)length->stride[0], cap);
}
