/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42 */
/* ktqi_fp8.h -- ktqi's RDNA 4 native FP8 (E4M3) two-pass prefill: what its host side, its device side,
 * and its tests share. Plain C; index maps and quantiser helpers are KTQI_FP8_HD.
 *
 * THE PATH. A weight in codebook mad whose activation mode (op parameter act, include/ktq_act.h) is fp8t or
 * fp8g<G> runs exact 16-bit FP16 ktqi_gemm_nt below KTQI_FP8_MIN_ROWS real rows, and at M >= KTQI_FP8_MIN_ROWS
 * runs the two-pass FP8 prefill:
 *   1. actq (ktqi_fp8_prep.hip): each row's x scaled by suh (suh.1 for stacked gate_up) and rotated
 *      (rotate128_math), then quantised to fp8_e4m3 with one f32 scale per (row, G inputs):
 *      aq [mats][M][K] u8, sa [mats][M][K / 128] f32;
 *   2. per column chunk of the weight:
 *      wdec (ktqi_fp8_prep.hip): trellis decoded via codebook-generic plan.decode(wd) into fp8_e4m3
 *      fragment plane wq [nc / 16][K / 64][1024] u8 and per-output-row-per-128-K scales ws [K / 128][nc] f32;
 *   3. gemm (ktqi_fp8_gemm.hip or fused ktqi_fp8_gemmd): 16x16x16 FP8 WMMA over aq and wq, folding
 *      as * ws once per 128-K block, followed by the 128-point output Hadamard epilogue * (1 / sqrt(128)) * svh. */
#ifndef KTQI_FP8_H
#define KTQI_FP8_H

#include <stdint.h>

#ifdef __HIPCC__
#define KTQI_FP8_HD __host__ __device__ __forceinline__
#else
#define KTQI_FP8_HD static inline
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define KTQI_FP8_MIN_ROWS 129
#define KTQI_FP8_CHUNK_BYTES (208LL << 20)
#define KTQI_FP8_MAX 448.0f
#define KTQI_FP8_ALIGN 256
/* Maximum inv = 127 / amax for the packed FP16 weight-quantization fast path in wdec_fp8_block<R, true>.
 * Below 32768 (amax >= 0.003875), inv_h = fp16(127 / amax) is normal, raw * inv_h is exact in f32
 * (11 + 11 = 22 <= 24 mantissa bits), and sc = (1 / float(inv_h)) * step is unbiased to f32 precision. */
#define KTQI_I8W_FP16_MAX_INV 32768.0f

typedef struct KtqiFp8Plan {
    int64_t M, N, K;
    int32_t mats;      /* activation planes: 2 for stacked gate_up (suh, suh.1), else 1 */
    int32_t group;     /* inputs an activation scale: 128 .. K, dividing K */
    int64_t nkb;       /* K / 128 */
    int64_t chunk;     /* weight columns a chunk: a multiple of 128 */
    int64_t aq_off, aq_bytes;   /* fp8_e4m3 [mats][M][K] */
    int64_t sa_off, sa_bytes;   /* f32 [mats][M][nkb] */
    int64_t w_off, w_bytes;     /* fp8_e4m3 plane of one chunk: [chunk / 16][K / 64][1024] */
    int64_t ws_off, ws_bytes;   /* f32 weight scales of one chunk: [nkb][chunk] */
    int64_t fp8_bytes;          /* the FP8 pieces' end (0 below the FP8 threshold) */
    int64_t f16_bytes;          /* the f16 path's region at min(M, threshold - 1) rows: [rows][2K] f16 */
    int64_t total;              /* max of the two, what the scratch hook answers */
} KtqiFp8Plan;

static inline int64_t ktqi_fp8_align(int64_t b) { return (b + KTQI_FP8_ALIGN - 1) / KTQI_FP8_ALIGN * KTQI_FP8_ALIGN; }

/* The inputs per scale of a two-pass FP8/INT8 activation mode (ktq_act.h kinds: 3 fp8t, 4 fp8g, 5 i8t, 6 i8g):
 * fp8t/i8t K, fp8g/i8g its group. 0 for other modes or a group that does not divide K. */
static inline int64_t ktqi_fp8_group(int kind, int group, int64_t K) {
    if ((kind == 3 || kind == 5) && K >= 128 && K % 128 == 0) return K;
    if ((kind == 4 || kind == 6) && group >= 128 && group % 128 == 0 && K % group == 0) return group;
    return 0;
}

static inline int ktqi_fp8_plan(int64_t M, int64_t N, int64_t K, int stacked, int64_t group, int64_t chunk_bytes,
                                int64_t min_rows, KtqiFp8Plan* p) {
    int64_t f16_rows, ch, col_bytes;
    if (!p || M < 1 || K < 128 || K % 128 || N < 128 || N % 128 || (stacked && N % 256) || min_rows < 1) return -1;
    if (group < 128 || group % 128 || K % group) return -1;
    col_bytes = K + 4 * (K / 128);
    if (chunk_bytes < 128 * col_bytes) return -1;
    p->M = M; p->N = N; p->K = K;
    p->mats = stacked ? 2 : 1;
    p->group = (int32_t)group;
    p->nkb = K / 128;
    ch = chunk_bytes / col_bytes / 128 * 128;
    p->chunk = ch < N ? ch : N;
    f16_rows = M < min_rows ? M : min_rows - 1;
    p->f16_bytes = ktqi_fp8_align(f16_rows * 2 * K * 2);
    p->aq_off = p->sa_off = p->w_off = p->ws_off = 0;
    p->aq_bytes = p->sa_bytes = p->w_bytes = p->ws_bytes = p->fp8_bytes = 0;
    if (M >= min_rows) {
        p->aq_off = 0;
        p->aq_bytes = ktqi_fp8_align(p->mats * M * K);
        p->sa_off = p->aq_off + p->aq_bytes;
        p->sa_bytes = ktqi_fp8_align(p->mats * M * p->nkb * 4);
        p->w_off = p->sa_off + p->sa_bytes;
        p->w_bytes = ktqi_fp8_align(p->chunk * K);
        p->ws_off = p->w_off + p->w_bytes;
        p->ws_bytes = ktqi_fp8_align(p->nkb * p->chunk * 4);
        p->fp8_bytes = p->ws_off + p->ws_bytes;
    }
    p->total = p->fp8_bytes > p->f16_bytes ? p->fp8_bytes : p->f16_bytes;
    return 0;
}

/* Fragment order for [N/16 row tiles][K/64 supertiles][32 lanes][32 bytes] (n chunk-local). */
KTQI_FP8_HD int64_t ktqi_fp8plane_off(int64_t n, int64_t k, int64_t K) {
    const int64_t rt = n >> 4, ks = k >> 6;
    const int kk = (int)(k & 63), t = kk >> 4, hh = (kk >> 3) & 1, j = kk & 7, lane = (int)(n & 15) + 16 * hh;
    return (rt * (K >> 6) + ks) * 1024 + lane * 32 + 8 * t + j;
}

KTQI_FP8_HD int64_t ktqi_fp8_ws_off(int64_t n, int64_t kb, int64_t nc) {
    return kb * nc + n;
}

KTQI_FP8_HD uint32_t ktqi_fp8_wdec_send(int lane, uint32_t d0, uint32_t d1) { return (lane & 16) ? d0 : d1; }
KTQI_FP8_HD void ktqi_fp8_wdec_frag(int lane, uint32_t d0, uint32_t d1, uint32_t recv, uint32_t* lo, uint32_t* hi) {
    *lo = (lane & 16) ? recv : d0;
    *hi = (lane & 16) ? d1 : recv;
}

KTQI_FP8_HD float ktqi_fp8_scale(float amax) { return amax / KTQI_FP8_MAX; }
KTQI_FP8_HD float ktqi_fp8_inv(float amax) { return amax > 0.0f ? KTQI_FP8_MAX / amax : 0.0f; }

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* KTQI_FP8_H */
