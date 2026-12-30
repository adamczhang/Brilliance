/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * Derived from turboderp/exllamav3 specification (MIT, clean-room C99 transcription), modified for KTQ. */
/* ktqi_decode.h -- THE ORACLE for "ktqi" weights (include/ktqi_encoding.h): plain C99, slow and readable on purpose.
 * Every ktqi decoder (the quantiser's decode hook, the device rows' tests) is checked against this file.
 *
 * A 256-weight tile at rate K = m / 16 (m even, 2..128; KA = m / 16, MASK = ktqi_mask(m % 16)) is m / 2 u32 words
 * (exllamav3's 16 K int16, read as little-endian u32), one MSB-first bit ring of R = 16 m bits (word w holds ring
 * bits [32 w, 32 w + 32), bit 31 first). Ring position i (0..255) takes D(i) = KA + bit (i mod 16) of MASK new bits;
 * S(i) = D(0) + ... + D(i) is where its 16-bit window ends, its STATE ring bits [S(i) - 16, S(i)), circular. Its
 * VALUE is codebook(state ^ salt(i)) when D(i) = 0 (a sub-1 rate's 0-bit step keeps the state and reads a position-
 * salted index, salt(i) = 0x9E37 (i mod 16 + 1) mod 2^16), codebook(state) otherwise. Ring position i sits at tile row
 * r (k axis) and column c (n axis) of ktq_pos_to_tile(i) -- exllamav3's tensor_core_perm. Integer K (m % 16 = 0) is
 * exllamav3's own trellis exactly.
 *
 * Codebooks:
 *   mad: q = bytesum(((state * MAD_A + MAD_B) mod 2^32) & 0x3F3F3F3F) - 126 in [-126, 126],
 *        value fp16(q 4 K_INV) with K_INV = fp16 0x1EEE (the int8 grid, step 4 K_INV; A 0xD0474B, B 0x2545F491).
 *   cub: 16-bit FP16 values, no int8 grid, act f16 only, rates K4.5 .. K8 (m 72..128 even):
 *        h = state * CUB_A mod 2^32, v = fp16(dot4_u8(h, CUB_DOT) - CUB_OFF), a = fp16(v CUB_S1),
 *        a2 = fp16(a a), w = fp16(fma(a2, a, a)), value fp16(w CUB_S).
 * A transform that names any other codebook or out-of-range rate is refused at load (ktqi_encoding_read).
 *
 * The weight is W = diag(svh) . Hb . W_hat . Hb . diag(suh) (ktq_decode.h), in radiance's [rows = n,
 * cols = k] view. Build with -ffp-contract=off. Reentrant. */
#ifndef KTQI_DECODE_H
#define KTQI_DECODE_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __cplusplus
extern "C" {
#endif

#define KTQI_DECODE_API_VERSION 4   /* 4: the codebook enum is mad alone */

enum { KTQI_CB_MAD = 0, KTQI_CB_CUB = 1 };
/* mad's constants: the hash's multiplier (< 2^24) and addend */
#define KTQI_MAD_A 0xD0474Bu
#define KTQI_MAD_B 0x2545F491u
/* cub (fp16 values, no int8 grid; act f16 only; rates K4.5 .. K8): h = state * CUB_A mod 2^32, v = fp16(dot4_u8(h,
 * CUB_DOT) - CUB_OFF), a = fp16(v CUB_S1), a2 = fp16(a a), w = fp16(fma(a2, a, a)); value fp16(w CUB_S). S1 and S are
 * fp16. A kernel may multiply w and scale its sums by CUB_S once (as mad's q and step). */
#define KTQI_CUB_A 0x8CE21Du
#define KTQI_CUB_DOT 0x0F101010u
#define KTQI_CUB_OFF 8031
#define KTQI_CUB_S1 0x06E5u   /* 1.0520e-4 */
#define KTQI_CUB_S 0x42FCu    /* 3.4922 */
#define KTQI_CUB_M_MIN 72
enum { KTQI_M_MIN = 2, KTQI_M_MAX = 128 };   /* rates 1/8 .. 8 */

static inline const char* ktqi_codebook_name(int cb) {
    return cb == KTQI_CB_MAD ? "mad" : cb == KTQI_CB_CUB ? "cub" : 0;
}
static inline int ktqi_codebook_from_name(const char* s) {
    return !s ? -1 : !strcmp(s, "mad") ? KTQI_CB_MAD : !strcmp(s, "cub") ? KTQI_CB_CUB : -1;
}
/* A rate this format has: m even, 2 <= m <= 128 (at m = 128 no extra bits, K8). */
static inline int ktqi_rate_ok(int m) { return m >= KTQI_M_MIN && m <= KTQI_M_MAX && m % 2 == 0; }
/* ... and codebook cb has it (cub: K4.5 up). */
static inline int ktqi_cb_rate_ok(int cb, int m) { return ktqi_rate_ok(m) && (cb != KTQI_CB_CUB || m >= KTQI_CUB_M_MIN); }

/* The canonical text of rate m / 16 ("%g": 0.125, 2.25, 4) into buf (>= 16 bytes); the parse of one, -1 unless it
 * is exactly a canonical spelling of a rate that exists. Inline: include/ktqi_encoding.h is header-only. */
static inline const char* ktqi_rate_str(int m, char* buf) {
    snprintf(buf, 16, "%g", m / 16.0);
    return buf;
}
static inline int ktqi_rate_parse(const char* s) {
    char want[16];
    char* end = 0;
    double x;
    int m;
    if (!s || !*s) return -1;
    x = strtod(s, &end);
    if (*end || !(x > 0) || x > 8) return -1;
    m = (int)(x * 16.0 + 0.5);
    if (!ktqi_rate_ok(m) || strcmp(ktqi_rate_str(m, want), s) != 0) return -1;   /* one spelling a rate */
    return m;
}

/* The even step pattern with n extra bits a 16 positions (exllamav3's frac_mask): bit i set iff
 * floor((i + 1) n / 16) - floor(i n / 16) = 1. n = 0: integer K. */
int ktqi_mask(int n);

/* A 16-bit state's value in codebook cb, as fp16 bits (0 for an unknown cb). ktqi_cub_w: cub's unscaled w. */
uint16_t ktqi_cub_w(uint32_t state);
uint16_t ktqi_codebook_value(uint32_t state, int cb);
/* mad: S, the byte sum of a state's masked hash (q = S - 126); the int8 grid index q of a state's value (mad: value
 * fp16(q 4 K_INV)), what the integer kernels multiply; 0 for any other cb. */
uint32_t ktqi_mad_sum(uint32_t state);
int ktqi_codebook_q(uint32_t state, int cb);

/* One tile (m / 2 u32 words) -> its 256 values (fp16 bits) in RING order (ktq_pos_to_tile places them); the states
 * too when `states` is not null. -1 for a bad rate or codebook. */
int ktqi_decode_tile(const uint32_t* words, int m, int cb, uint16_t values[256], uint16_t* states);

/* One weight, or a 16-row-aligned row slice of one, as the planes hold it. */
typedef struct KtqiView {
    int64_t         rows, cols;   /* n, k */
    int             m, cb;        /* rate m / 16, KTQI_CB_* */
    const uint32_t* record;       /* table rows rows / 16, each ktqi_row_words(cols, m) words: tiles in k order */
    const uint16_t* suh;          /* f16 [cols] */
    const uint16_t* suh1;         /* f16 [cols], the up half of a stacked weight, or null */
    const uint16_t* svh;          /* f16 [rows] */
} KtqiView;

/* W_hat (the values a kernel multiplies) of rows [row0, row0 + n) as f32 [n][cols]; rows, cols multiples of 16.
 * 0, or -1 (bad arguments) / -2 (shape) / -3 (no memory). */
int ktqi_decode_what_rows(const KtqiView* v, int64_t row0, int64_t n, float* out);

/* The weight, rows [row0, row0 + n) as f32 [n][cols] (ktqi_decode_rows' arithmetic and order). rows, cols multiples
 * of 128 (of 256 rows with suh1). */
int ktqi_decode_rows(const KtqiView* v, int64_t row0, int64_t n, float* out);

#ifdef __cplusplus
}  /* extern "C" */
#endif
#endif  /* KTQI_DECODE_H */
