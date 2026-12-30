/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ. */
/* ktqi_rerank_dev.h -- what ktqi_rerank's host side (rerank.c) hands its device side (ktqi_rerank.hip), and the host
 * reference (rerank_ref.c) the tests hold the device row to. The op: include/ktqi_rerank.h. */
#ifndef KTQI_RERANK_DEV_H
#define KTQI_RERANK_DEV_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* One launch; passed by value (zeroed first: a recorded launch replays its argument bytes). */
typedef struct KtqiRerankCall {
    const void*     x;         /* bf16 | f16 [M][x_pitch] */
    const uint32_t* tiles;     /* the record in ktqi_dense's stored form: tile (tk, tn) at (tk N/16 + tn) m/2 words */
    const uint16_t* suh;       /* f16 [K] */
    const uint16_t* svh;       /* f16 [N] */
    const int32_t*  idx_in;    /* [M][in_pitch] */
    int32_t*        idx;       /* [M][idx_pitch] */
    float*          val;       /* [M][val_pitch] */
    float*          pairs;     /* [M][R][2] or null */
    uint16_t*       xr;        /* optional [M][K] f16 scratch for single-pass pre-rotation */
    void*           cone_work; /* optional cone-grouping scratch past xr (0 disables cone grouping) */
    int64_t         x_pitch, in_pitch, idx_pitch, val_pitch;
    int64_t         M, R, N, K, voff, own_off, own_n;
    int32_t         m, cb, r16, x_f16, chain;
} KtqiRerankCall;

#define KTQI_RR_CONE_Q     8
#define KTQI_RR_MAX_CONES  4096
#define KTQI_RR_MAX_ITEMS  16384

/* Extra 256-B aligned scratch bytes past xr needed for cone-grouped scoring (0 when out of range). */
static inline int64_t ktqi_rerank_cone_bytes(int64_t M, int64_t R, int64_t N) {
    if (M <= 0 || R <= 0 || N <= 0 || (N / 128) > KTQI_RR_MAX_CONES) return 0;
    if (M > KTQI_RR_MAX_ITEMS / R) return 0;
    const int64_t mr = M * R;
    /* 32-B header + mr * (4B item_cone + 4B item_ord + 4B item_s + 72B KtqiConeTask + 128B sp_part) = 32 + 212 * mr */
    return ((32 + 212 * mr) + 255) / 256 * 256;
}

/* Launches optional pre-rotation, scoring (cone-grouped or 1-WG-per-pair fallback), and per-row sort. Returns RAD_OK or a negative RAD_E_*. */
int ktqi_launch_rerank(const KtqiRerankCall* c, void* stream);
/* The device row's first stage alone (tests): the M rows' rotated activations, f16 bits [M][K], into out (device). */
int ktqi_rerank_rotate_rows(const KtqiRerankCall* c, uint16_t* out, void* stream);

/* The host reference: the same values bit for bit, from the container's record (row-major: table row t = weight rows
 * [16 t, 16 t + 16), its tiles in k order). x is bf16 / f16 bits; idx may alias idx_in. 0, or -1 (bad arguments). */
int ktqi_rerank_ref(const uint16_t* x, int64_t x_pitch, int x_f16, const uint32_t* record, const uint16_t* suh,
                     const uint16_t* svh, const int32_t* idx_in, int32_t* idx, float* val, float* pairs, int64_t M,
                     int64_t R, int64_t N, int64_t K, int64_t voff, int m, int cb, int r16);
/* Same host reference with explicit owned global vocabulary bounds [own_off, own_off + own_n) subset of [voff, voff + N). */
int ktqi_rerank_ref_own(const uint16_t* x, int64_t x_pitch, int x_f16, const uint32_t* record, const uint16_t* suh,
                        const uint16_t* svh, const int32_t* idx_in, int32_t* idx, float* val, float* pairs, int64_t M,
                        int64_t R, int64_t N, int64_t K, int64_t voff, int64_t own_off, int64_t own_n,
                        int m, int cb, int r16);
/* The ref's first stage alone: row x's rotated f16 activation, xr[K] (fp16 bits). */
void ktqi_rerank_ref_rotate(const uint16_t* x, int x_f16, const uint16_t* suh, int64_t K, uint16_t* xr);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* KTQI_RERANK_DEV_H */
