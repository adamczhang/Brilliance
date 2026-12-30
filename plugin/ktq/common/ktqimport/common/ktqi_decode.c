/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * Derived from turboderp/exllamav3 specification (MIT, clean-room C99 transcription), modified for KTQ. */
/* ktqi_decode.c -- the "ktqi" oracle (ktqi_decode.h). Plain C99; build with -ffp-contract=off. */
#include "ktqi_decode.h"
#include "ktq_decode.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#endif

int ktqi_mask(int n) {
    int m = 0, i;
    for (i = 0; i < 16; ++i) if (((i + 1) * n) / 16 - (i * n) / 16) m |= 1 << i;
    return m;
}

static uint16_t salt16(int i) { return (uint16_t)((0x9E37u * (uint32_t)((i & 15) + 1)) & 0xFFFFu); }

uint32_t ktqi_mad_sum(uint32_t state) {
    const uint32_t h = ((state & 0xFFFFFFu) * KTQI_MAD_A + KTQI_MAD_B) & 0x3F3F3F3Fu;
    return (h & 255u) + (h >> 8 & 255u) + (h >> 16 & 255u) + (h >> 24);
}

int ktqi_codebook_q(uint32_t state, int cb) {
    if (cb == KTQI_CB_MAD) return (int)ktqi_mad_sum(state) - 126;
    return 0;
}

uint16_t ktqi_cub_w(uint32_t state) {
    const uint32_t h = (state & 0xFFFFu) * KTQI_CUB_A;
    int q = -KTQI_CUB_OFF, i;
    for (i = 0; i < 4; ++i) q += (int)((h >> (8 * i) & 255u) * (KTQI_CUB_DOT >> (8 * i) & 255u));
    {   /* every product and the fma are exact in double: one rounding an op */
        const double v = ktq_half_to_float(ktq_half_from_double((double)q));
        const double a = ktq_half_to_float(ktq_half_from_double(v * (double)ktq_half_to_float(KTQI_CUB_S1)));
        const double a2 = ktq_half_to_float(ktq_half_from_double(a * a));
        return ktq_half_from_double(a2 * a + a);
    }
}

static uint16_t g_mad_lut[65536];
static float g_mad_lut_f32[65536];
static uint16_t g_cub_lut[65536];
static int g_pos_tr[256];
static int g_pos_tc[256];

static void ktqi_build_luts(void) {
    const float s4 = 4.0f * ktq_half_to_float(0x1EEE);
    uint32_t s;
    int p;
    for (s = 0; s < 65536u; ++s) {
        const int q = (int)ktqi_mad_sum(s) - 126;
        g_mad_lut[s] = ktq_half_from_double((double)((float)q * s4));
        g_mad_lut_f32[s] = ktq_half_to_float(g_mad_lut[s]);
        g_cub_lut[s] = ktq_half_from_double((double)ktq_half_to_float(ktqi_cub_w(s)) * (double)ktq_half_to_float(KTQI_CUB_S));
    }
    for (p = 0; p < 256; ++p) ktq_pos_to_tile(p, &g_pos_tr[p], &g_pos_tc[p]);
}

#if defined(__unix__) || defined(__APPLE__)
static pthread_once_t g_lut_once = PTHREAD_ONCE_INIT;
static void ktqi_init_luts(void) { (void)pthread_once(&g_lut_once, ktqi_build_luts); }
#else
static volatile int g_lut_ready = 0;
static volatile unsigned char g_lut_lock = 0;
static void ktqi_init_luts(void) {
    if (__atomic_load_n(&g_lut_ready, __ATOMIC_ACQUIRE)) return;
    while (__atomic_test_and_set(&g_lut_lock, __ATOMIC_ACQUIRE)) {}
    if (!__atomic_load_n(&g_lut_ready, __ATOMIC_RELAXED)) {
        ktqi_build_luts();
        __atomic_store_n(&g_lut_ready, 1, __ATOMIC_RELEASE);
    }
    __atomic_clear(&g_lut_lock, __ATOMIC_RELEASE);
}
#endif

uint16_t ktqi_codebook_value(uint32_t state, int cb) {
    /* mad: fp16(q 4 K_INV): q 4 K_INV is exact in f32, one rounding.
     * cub: 16-bit FP16 lookup table.
     * 16-bit states use the bit-exact uint16_t[65536] LUT; wider states fall back to the formula. */
    if (cb == KTQI_CB_CUB) {
        ktqi_init_luts();
        return g_cub_lut[state & 0xFFFFu];
    }
    if (cb != KTQI_CB_MAD) return 0;
    if (state < 65536u) {
        ktqi_init_luts();
        return g_mad_lut[state];
    }
    {
        const float s4 = 4.0f * ktq_half_to_float(0x1EEE);
        return ktq_half_from_double((double)((float)ktqi_codebook_q(state, cb) * s4));
    }
}

int ktqi_decode_tile(const uint32_t* words, int m, int cb, uint16_t values[256], uint16_t* states) {
    const int ka = m / 16, mask = ktqi_mask(m % 16), nw = m / 2, R = 32 * nw;
    int i, start = R - 16;
    if (!words || !values || !ktqi_cb_rate_ok(cb, m) || !ktqi_codebook_name(cb)) return -1;
    if (cb == KTQI_CB_MAD || cb == KTQI_CB_CUB) ktqi_init_luts();
    for (i = 0; i < 256; ++i) {
        const int d = ka + ((mask >> (i & 15)) & 1);
        int wi, wi1, o;
        uint64_t w2;
        uint32_t st;
        start += d;
        if (start >= R) start -= R;
        wi = start >> 5;
        wi1 = wi + 1;
        if (wi1 == nw) wi1 = 0;
        o = start & 31;
        w2 = ((uint64_t)words[wi] << 32) | (uint64_t)words[wi1];
        st = (uint32_t)((w2 >> (48 - o)) & 0xFFFFu);
        if (states) states[i] = (uint16_t)st;
        {
            const uint32_t idx = d ? st : (st ^ salt16(i));
            values[i] = cb == KTQI_CB_MAD ? g_mad_lut[idx]
                      : cb == KTQI_CB_CUB ? g_cub_lut[idx]
                                          : ktqi_codebook_value(idx, cb);
        }
    }
    return 0;
}

int ktqi_decode_what_rows(const KtqiView* v, int64_t row0, int64_t n, float* out) {
    uint16_t val[256];
    int p;
    int64_t tn, tk, rw;
    if (!v || !v->record || !out || !ktqi_cb_rate_ok(v->cb, v->m) || !ktqi_codebook_name(v->cb)) return -1;
    if (v->rows <= 0 || v->cols <= 0 || v->rows % 16 || v->cols % 16 || row0 < 0 || n < 0 ||
        n > v->rows || row0 > v->rows - n)
        return -2;
    ktqi_init_luts();
    rw = (v->cols / 16) * (v->m / 2);
    for (tn = row0 / 16; tn * 16 < row0 + n; ++tn)
        for (tk = 0; tk < v->cols / 16; ++tk) {
            ktqi_decode_tile(v->record + tn * rw + tk * (v->m / 2), v->m, v->cb, val, 0);
            for (p = 0; p < 256; ++p) {   /* position p decodes W_hat[k = 16 tk + r][n = 16 tn + c] */
                const int64_t i = tn * 16 + g_pos_tc[p];
                if (i < row0 || i >= row0 + n) continue;
                out[(i - row0) * v->cols + tk * 16 + g_pos_tr[p]] = ktq_half_to_float(val[p]);
            }
        }
    return 0;
}

/* One 128-row block [b0, b0 + 128) of W into blk, f32 [128][cols]: W_hat, had over k (each
 * row), * suh, had over n (each column), * svh. */
static int decode_block(const KtqiView* v, int64_t b0, float* blk, float* col) {
    const int64_t K = v->cols;
    int64_t r, k;
    const int rc = ktqi_decode_what_rows(v, b0, 128, blk);
    if (rc) return rc;
    for (r = 0; r < 128; ++r) {
        float* row = blk + r * K;
        const uint16_t* su = (v->suh1 && b0 + r >= v->rows / 2) ? v->suh1 : v->suh;
        ktq_had128(row, K);
        for (k = 0; k < K; ++k) row[k] *= ktq_half_to_float(su[k]);
    }
    for (k = 0; k < K; ++k) {
        for (r = 0; r < 128; ++r) col[r] = blk[r * K + k];
        ktq_had128(col, 128);
        for (r = 0; r < 128; ++r) blk[r * K + k] = col[r];
    }
    for (r = 0; r < 128; ++r) {
        const float s = ktq_half_to_float(v->svh[b0 + r]);
        for (k = 0; k < K; ++k) blk[r * K + k] *= s;
    }
    return 0;
}

/* Exact single-row decode for MAD: processes 128-column groups in a stack-resident 128x128 tile
 * buffer and reduces only row j along the column Hadamard tree (bit-for-bit identical to decode_block
 * without allocating a 128-row matrix or running full column transforms on unused rows). */
static int decode_one_row_mad(const KtqiView* v, int64_t row0, float* out) {
    const float inv_s128 = 0.08838834764831844055f;
    const int64_t K = v->cols, b0 = (row0 / 128) * 128;
    const int j = (int)(row0 - b0);
    const int m = v->m, ka = m / 16, mask = ktqi_mask(m % 16), nw = m / 2, R = 32 * nw;
    const int64_t rw = (K / 16) * nw;
    uint8_t wi_tbl[256], wi1_tbl[256], sh_tbl[256], z_tbl[256];
    float blk[128][128];
    float su_f[128];
    const uint16_t* su;
    float sv;
    int i, start = R - 16;
    int64_t g;
    if (!ktqi_rate_ok(m)) return -1;
    ktqi_init_luts();
    for (i = 0; i < 256; ++i) {
        const int d = ka + ((mask >> (i & 15)) & 1);
        int wi, wi1;
        z_tbl[i] = (uint8_t)(d == 0);
        start += d;
        if (start >= R) start -= R;
        wi = start >> 5;
        wi1 = wi + 1;
        if (wi1 == nw) wi1 = 0;
        wi_tbl[i] = (uint8_t)wi;
        wi1_tbl[i] = (uint8_t)wi1;
        sh_tbl[i] = (uint8_t)(48 - (start & 31));
    }
    su = (v->suh1 && row0 >= v->rows / 2) ? v->suh1 : v->suh;
    sv = ktq_half_to_float(v->svh[row0]);
    for (g = 0; g < K; g += 128) {
        int st, t, r, k, s, cnt;
        for (k = 0; k < 128; ++k) su_f[k] = ktq_half_to_float(su[g + k]);
        for (st = 0; st < 8; ++st) {
            const uint32_t* row_rec = v->record + (b0 / 16 + st) * rw;
            for (t = 0; t < 8; ++t) {
                const uint32_t* words = row_rec + (g / 16 + t) * nw;
                if (ka >= 1) {
                    for (i = 0; i < 256; ++i) {
                        const uint64_t w2 = ((uint64_t)words[wi_tbl[i]] << 32) | (uint64_t)words[wi1_tbl[i]];
                        const uint32_t idx = (uint32_t)((w2 >> sh_tbl[i]) & 0xFFFFu);
                        blk[st * 16 + g_pos_tc[i]][t * 16 + g_pos_tr[i]] = g_mad_lut_f32[idx];
                    }
                } else {
                    for (i = 0; i < 256; ++i) {
                        const uint64_t w2 = ((uint64_t)words[wi_tbl[i]] << 32) | (uint64_t)words[wi1_tbl[i]];
                        uint32_t idx = (uint32_t)((w2 >> sh_tbl[i]) & 0xFFFFu);
                        if (z_tbl[i]) idx ^= salt16(i);
                        blk[st * 16 + g_pos_tc[i]][t * 16 + g_pos_tr[i]] = g_mad_lut_f32[idx];
                    }
                }
            }
        }
        for (r = 0; r < 128; ++r) {
            ktq_had128(blk[r], 128);
            for (k = 0; k < 128; ++k) blk[r][k] *= su_f[k];
        }
        cnt = 128;
        for (s = 0; s < 7; ++s) {
            const int half = cnt >> 1;
            if (!((j >> s) & 1)) {
                for (r = 0; r < half; ++r)
                    for (k = 0; k < 128; ++k)
                        blk[r][k] = blk[2 * r][k] + blk[2 * r + 1][k];
            } else {
                for (r = 0; r < half; ++r)
                    for (k = 0; k < 128; ++k)
                        blk[r][k] = blk[2 * r][k] - blk[2 * r + 1][k];
            }
            cnt = half;
        }
        for (k = 0; k < 128; ++k) out[g + k] = (blk[0][k] * inv_s128) * sv;
    }
    return 0;
}

int ktqi_decode_rows(const KtqiView* v, int64_t row0, int64_t n, float* out) {
    float col[128];
    float* blk;
    int64_t b0;
    int rc = 0;
    if (!v || !v->record || !v->suh || !v->svh || !out) return -1;
    if (v->rows <= 0 || v->cols <= 0 || v->rows % 128 || v->cols % 128 || (v->suh1 && v->rows % 256) || row0 < 0 ||
        n < 0 || n > v->rows || row0 > v->rows - n)
        return -2;
    if (n == 0) return 0;
    if (n == 1 && v->cb == KTQI_CB_MAD) return decode_one_row_mad(v, row0, out);
    if ((uint64_t)v->cols > (uint64_t)SIZE_MAX / ((size_t)128 * sizeof *blk)) return -3;
    blk = (float*)malloc((size_t)128 * (size_t)v->cols * sizeof *blk);
    if (!blk) return -3;
    for (b0 = row0 / 128 * 128; b0 < row0 + n && !rc; b0 += 128) {
        const int64_t lo = b0 > row0 ? b0 : row0, hi = b0 + 128 < row0 + n ? b0 + 128 : row0 + n;
        rc = decode_block(v, b0, blk, col);
        if (!rc) memcpy(out + (lo - row0) * v->cols, blk + (lo - b0) * v->cols, (size_t)((hi - lo) * v->cols) * sizeof *out);
    }
    free(blk);
    return rc;
}
