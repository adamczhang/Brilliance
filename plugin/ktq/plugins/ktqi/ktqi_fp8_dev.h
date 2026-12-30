/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42 */
/* ktqi_fp8_dev.h -- host-to-device interface for ktqi's RDNA 4 FP8 two-pass prefill path. */
#ifndef KTQI_FP8_DEV_H
#define KTQI_FP8_DEV_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KtqiFp8Args {
    const void*  x;         /* a [M][x_pitch] f16 | bf16 */
    const void*  codes;     /* the record in tile order (k-major, nt.c's relayout) */
    const void*  suh;       /* f16 [K] */
    const void*  suh1;      /* f16 [K], the up half's (stacked gate_up), or null */
    const void*  svh;       /* f16 [N] */
    void*        y;         /* [M][y_pitch] of y_dt */
    uint8_t*     aq;        /* fp8_e4m3 [mats][M][K] */
    float*       sa;        /* f32 [mats][M][K / 128] */
    uint8_t*     wq;        /* chunk fp8_e4m3 plane [nc / 16][K / 64][1024] */
    float*       ws;        /* chunk f32 weight scales [K / 128][nc] */
    int64_t      x_pitch, y_pitch;   /* elements */
    int32_t      M, N, K;
    int32_t      m;         /* rate m / 16 */
    int32_t      group;     /* inputs an activation scale (128 .. K, dividing K) */
    int32_t      mats;      /* 2 with suh1, else 1 */
    int32_t      x_bf16;    /* a is bf16 (else f16) */
    int32_t      y_dt;      /* 0 bf16, 1 f32, 2 f16 */
    int32_t      c0, nc;    /* current column chunk [c0, c0 + nc), multiples of 128 */
    int32_t      cb;        /* KTQI_CB_* */
    int32_t      i8;        /* 0: fp8_e4m3 (fp8_fp8 WMMA), 1: signed int8 [-127..127] (iu8 WMMA) */
    int64_t      a_ld, a_ms, sa_ld, sa_ms; /* optional producer-packed AQ strides (0: contiguous [mats][M][K]) */
    int32_t      chain;     /* 1: emit r4dchain forms at M <= KTQI_CHAIN_MAX_M */
    float        softcap;   /* > 0: f32 stores write cap * tanh(x / cap) (ktqi_abi.h v11); 0 = none */
} KtqiFp8Args;

int ktqi_fp8_actq(const KtqiFp8Args* a, void* stream);
int ktqi_fp8_wdec(const KtqiFp8Args* a, void* stream);
int ktqi_fp8_gemm(const KtqiFp8Args* a, void* stream);
int ktqi_fp8_gemmd(const KtqiFp8Args* a, void* stream);
void ktqi_fp8_freed(const void* base, int64_t bytes);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* KTQI_FP8_DEV_H */
