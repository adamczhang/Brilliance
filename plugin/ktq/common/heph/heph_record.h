/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Hero422 */
/* heph_record.h -- the HEPH weight record (heph.d1, a fixed format: released files use it, so nothing here changes; a better record gets a new name): MXFP4 weights (E2M1 codes under one E8M0 scale a 32 columns)
 * stored as trellis labels at K 2 to 3.75 bits a weight in quarter steps, or as they are at K 4. Decoding gives exact MXFP4. Header-only C. Codes: heph_code.h.
 *
 *   scheme     "heph.d1/mxfp4/e2s2048"      the record's number and the exponent form are part of the name: a build that does not know it refuses the file by name
 *   transform  "tcq.<tag>/r<ring>/k<rate>"  "tcq.cc5f/r4/k3.25", or "raw.0000/r1/k4". tag: checksum of the code's line; the file's metadata carries the line itself as
 *                                           "heph.code.<tag>". ring: rows a ring, 1, 2 or 4
 *   plane 0    codes   u1  TILED [1 x cols]  zero: the core wants a "codes" plane first
 *   plane 1    labels  u32 TABLE [rows x cols / 128 * r4]     r4 = 4 K
 *   plane 2    exps    u8  TABLE [rows x exponent bytes a row]
 *
 * labels. A row is cut in blocks of 64 columns. Inside a block the trellis runs over positions p = 0 .. 63, which alternate between the block's two scale groups:
 * position p is column 32 (p & 1) + 8 ((p >> 1) % 4) + (p >> 1) / 4. The same block of `ring` neighbouring rows (rows ring g .. ring g + ring - 1) is one closed ring: the state runs
 * on from a row's block into the next row's, and from the last row's into the first's. So a ring is 64 to 256 weights and any one block decodes from itself and
 * the block before it on the ring.
 *   A block is r4 / 2 words. Word (role, h) holds one label bit of the 32 positions p = 2 i + h in its bits i. Roles: coded bit 0, coded bit 1, free bit 0, free bit 1.
 * Order: the coded words by role, then h; then the free words by label bit, then h (heph_layout). Where only every second position of a word has the bit (K 2.25,
 * 2.75, 3.25, 3.75), the word is a half word, E, and comes last: its odd bits count. Blocks 2 j and 2 j + 1 then share one word and take r4 words together:
 *   block 2 j:      w0 w1 .. w(n-1) S           n = (r4 - 1) / 2, S's odd bits = its E
 *   block 2 j + 1:                  S  w1 .. w(n-1) w0      S's even bits = its E >> 1
 * so both are read as n + 1 words in a run, at words 0 and n of the pair; the second one's end words change places.
 *   Raw (K 4): MXFP4's own nibbles, columns in order, low nibble first.
 *
 * exps. A row is cut in segments of 2048 columns (the last may be shorter). A segment is 1 byte B, the largest E8M0 byte in it, then 2 bits a group of 32 columns, low
 * bits first: the group's byte is B - field. Groups more than 3 below B can't be stored: raise them (heph_exps_fit) before the weights are encoded.
 *   B = 255 (NaN) makes every output of the row NaN, as in MXFP4, since the group that holds it does.
 *
 * Tensor parallelism. Every plane cuts by rows at multiples of the ring, without repacking, and by columns at any multiple of 128 without loss: the labels as they lie, the exponents as they lie at
 * multiples of 2048 and else with a small repack (heph_exps_slice: the segment's byte, then the piece's own fields). Whole experts a rank need nothing.
 *
 * Bytes: K / 8 a weight for the labels; exps 7 bytes a 768-column row, 17 a 2048-column one: 0.073 and 0.066 bits a weight. */
#ifndef HEPH_RECORD_H
#define HEPH_RECORD_H

#include "heph_code.h"
#include <stddef.h>
#ifdef __BMI2__
#include <immintrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define HEPH_SCHEME "heph.d"
#define HEPH_SCHEME_FULL "heph.d1/mxfp4/e2s2048"
#define HEPH_CODE_KEY "heph.code."
enum { HEPH_SEG = 2048, HEPH_SEG_MIN = 128, HEPH_RATE_STR = 16 };

HEPH_CX int     heph_rate_ok(int r4) { return r4 >= 8 && r4 <= HEPH_RAW; }
HEPH_CX int     heph_ring_ok(int r4, int ring) { return r4 == HEPH_RAW ? ring == 1 : ring == 1 || ring == 2 || ring == 4; }
HEPH_CX int     heph_seg_ok(int64_t seg) { return seg >= HEPH_SEG_MIN && seg <= HEPH_SEG && (seg & (seg - 1)) == 0; }
/* Largest segment (128..2048, power of two) that divides cols exactly, so a width shard
 * needs no tail segment: 1792 -> 256 (7 segments), 3584 -> 512, 7168 -> 1024, 768 -> 256.
 * 0 when cols is not a multiple of 128. This is the TP4 geometry: 7168/4 = 1792 is not a
 * multiple of 2048 (or of 512/1024), but is 7 * 256, so e2s256 shards cleanly. */
HEPH_CX int64_t heph_best_seg(int64_t cols) {
    int64_t seg = HEPH_SEG;
    if (cols <= 0 || cols % 128) return 0;
    while (seg > HEPH_SEG_MIN && cols % seg) seg >>= 1;
    return seg;
}
/* Segment for a `tp`-way column shard of `full` columns (full/tp), 0 if not shardable. */
HEPH_CX int64_t heph_shard_seg(int64_t full, int64_t tp) {
    if (tp <= 0 || full % tp) return 0;
    return heph_best_seg(full / tp);
}
/* "heph.d1/mxfp4/e2s<N>" for a segment size, or NULL when seg is not a legal segment. */
HEPH_CX const char* heph_scheme_for_seg(int64_t seg, char* buf, size_t n) {
    if (!heph_seg_ok(seg) || !buf || n < 24) return NULL;
    snprintf(buf, n, "heph.d1/mxfp4/e2s%lld", (long long)seg);
    return buf;
}
/* Segment named by a scheme string, or 0 when it is not a heph.d1/mxfp4/e2s<N> scheme. */
HEPH_CX int64_t heph_seg_of_scheme(const char* scheme) {
    const char* p = scheme ? scheme + 17 : scheme;
    int64_t seg = 0;
    if (!scheme || strncmp(scheme, "heph.d1/mxfp4/e2s", 17)) return 0;
    for (; *p; ++p) {
        if (*p < '0' || *p > '9') return 0;
        seg = seg * 10 + (*p - '0');
        if (seg > HEPH_SEG) return 0;
    }
    return heph_seg_ok(seg) ? seg : 0;
}
HEPH_CX int64_t heph_row_words(int64_t cols, int r4) { return cols / 128 * r4; }
/* Exponent bytes a row for segment size `seg`: one byte a segment (the last may be short)
 * plus 2 bits a group of 32 columns, i.e. ceil(cols/seg) + cols/128. e2s2048 is the default:
 * 1792 columns cost 15 bytes at 2048, 18 at 512, 21 at 256; 7168 costs 60 at 2048, 63 at 1024. */
HEPH_CX int64_t heph_exp_bytes_seg(int64_t cols, int64_t seg) {
    return !heph_seg_ok(seg) || cols < 0 ? 0 : (cols + seg - 1) / seg + cols / 128;
}
HEPH_CX int64_t heph_exp_bytes(int64_t cols) { return heph_exp_bytes_seg(cols, HEPH_SEG); }
HEPH_CX int64_t heph_best_exp_bytes(int64_t cols) {
    const int64_t seg = heph_best_seg(cols);
    return seg ? heph_exp_bytes_seg(cols, seg) : 0;
}
/* first word of block b in a row, and its words */
HEPH_CX int64_t heph_block_at(int64_t b, int r4) { return (b >> 1) * r4 + (b & 1) * (r4 / 2); }
HEPH_CX int     heph_block_words(int r4) { return (r4 + 1) / 2; }
HEPH_CX int     heph_col(int p) { return 32 * (p & 1) + 8 * ((p >> 1) % 4) + (p >> 1) / 4; }

/* The label bit that holds a role in phase h, -1 if the phase has none. */
HEPH_CX int heph_role_bit(const HephCode* c, int h, int role) {
    const HephPhase* p = c->ph + h % c->phases;
    return role < 2 ? (role < p->coded ? role : -1) : (role - 2 < p->free ? p->coded + role - 2 : -1);
}
/* lay[i] = role * 2 + h of a block's word i; *tail = the coded words (all the ring's next block needs, with the half word if any), *half = 1 if the last word is a half word. Returns the words. */
HEPH_CX int heph_layout(const HephCode* c, uint8_t lay[8], int* tail, int* half) {
    int n = 0, role = 0, h = 0, b = 0, e = -1;
    for (role = 0; role < 2; ++role)
        for (h = 0; h < 2; ++h) {
            const int both = (heph_role_bit(c, h, role) >= 0) + (heph_role_bit(c, h + 2, role) >= 0);
            if (both == 2) lay[n++] = (uint8_t)(role * 2 + h);
            else if (both == 1) e = role * 2 + h;
        }
    *tail = n + (e >= 0);
    for (b = 0; b < 4; ++b)
        for (h = 0; h < 2; ++h)
            for (role = 2; role < 4; ++role)
                if (heph_role_bit(c, h, role) == b) lay[n++] = (uint8_t)(role * 2 + h);
    if (e >= 0) lay[n++] = (uint8_t)e;
    *half = e >= 0;
    return n;
}

/* One block's words, canonical order, from / to where it lies in the row. */
static inline void heph_block_get(const uint32_t* row, int64_t b, int r4, uint32_t* w) {
    const uint32_t* p = row + heph_block_at(b, r4);
    const int n = heph_block_words(r4) - 1;
    memcpy(w, p, sizeof *w * (n + 1));
    if (r4 % 2 == 0) return;
    if (b & 1) { const uint32_t a = w[0]; w[0] = w[n]; w[n] = a << 1; }
    w[n] &= 0xAAAAAAAAu;
}
static inline void heph_block_put(uint32_t* row, int64_t b, int r4, const uint32_t* w) {
    uint32_t* p = row + heph_block_at(b, r4);
    const int n = heph_block_words(r4) - 1;
    if (r4 % 2 == 0) { memcpy(p, w, sizeof *w * (n + 1)); return; }
    if (b & 1) { memcpy(p + 1, w + 1, sizeof *w * (n - 1)); p[n] = w[0]; p[0] = (p[0] & 0xAAAAAAAAu) | w[n] >> 1; }
    else { memcpy(p, w, sizeof *w * n); p[n] = (p[n] & 0x55555555u) | w[n]; }
}

/* Labels -> the labels plane. lab: a byte a weight, [rows][cols], coded bits | free bits << coded, in trellis order: byte 64 b + p of a row is position p of block b. out: rows * heph_row_words. */
static inline int heph_pack_labels(const HephCode* c, int64_t rows, int64_t cols, const uint8_t* lab, uint32_t* out) {
    uint8_t lay[8];
    int tail, half, i, q;
    const int nw = heph_layout(c, lay, &tail, &half);
    int64_t r, b;
    if (cols % 128 || nw != heph_block_words(c->r4)) return -1;
    memset(out, 0, (size_t)(rows * heph_row_words(cols, c->r4)) * 4);
    for (r = 0; r < rows; ++r)
        for (b = 0; b < cols / 64; ++b) {
            const uint8_t* l = lab + r * cols + b * 64;
            uint32_t w[8];
            for (i = 0; i < nw; ++i)
                for (w[i] = 0, q = 0; q < 32; ++q) { const int p = 2 * q + (lay[i] & 1), t = heph_role_bit(c, p & 3, lay[i] >> 1); if (t >= 0) w[i] |= (uint32_t)(l[p] >> t & 1) << q; }
            heph_block_put(out + r * heph_row_words(cols, c->r4), b, c->r4, w);
        }
    return 0;
}

/* E8M0 bytes a row plus 2 bits can hold: groups more than 3 below their segment's largest are raised, in place. Returns how many; those groups' weights must then be coded at the new scale. */
static inline int64_t heph_exps_fit_seg(int64_t rows, int64_t cols, int64_t seg, uint8_t* e) {
    const int64_t g = cols / 32;
    int64_t r, s, i, moved = 0;
    if (!heph_seg_ok(seg) || cols % 128) return -1;
    for (r = 0; r < rows; ++r)
        for (s = 0; s < g; s += seg / 32) {
            const int64_t end = s + seg / 32 < g ? s + seg / 32 : g;
            int B = 0;
            for (i = s; i < end; ++i) if (e[r * g + i] > B) B = e[r * g + i];
            for (i = s; i < end; ++i) if (e[r * g + i] + 3 < B) { e[r * g + i] = (uint8_t)(B - 3); ++moved; }
        }
    return moved;
}
static inline int64_t heph_exps_fit(int64_t rows, int64_t cols, uint8_t* e) { return heph_exps_fit_seg(rows, cols, HEPH_SEG, e); }
/* E8M0 bytes [rows][cols / 32] -> the exps plane, rows * heph_exp_bytes_seg(cols, seg). -1 when a group does not fit. */
static inline int heph_pack_exps_seg(int64_t rows, int64_t cols, int64_t seg, const uint8_t* e, uint8_t* out) {
    const int64_t g = cols / 32;
    int64_t r, s, i;
    if (!heph_seg_ok(seg) || cols % 128) return -1;
    for (r = 0; r < rows; ++r)
        for (s = 0; s < g; s += seg / 32) {
            const int64_t end = s + seg / 32 < g ? s + seg / 32 : g;
            int B = 0;
            for (i = s; i < end; ++i) if (e[r * g + i] > B) B = e[r * g + i];
            *out++ = (uint8_t)B;
            for (i = s; i < end; i += 4) {
                int j, v = 0;
                for (j = 0; j < 4; ++j) { const int d = B - e[r * g + i + j]; if (d > 3) return -1; v |= d << 2 * j; }
                *out++ = (uint8_t)v;
            }
        }
    return 0;
}
static inline int heph_pack_exps(int64_t rows, int64_t cols, const uint8_t* e, uint8_t* out) { return heph_pack_exps_seg(rows, cols, HEPH_SEG, e, out); }

/* The exps plane of columns [c0, c0 + n) out of a weight's; the labels of the same piece are words [c0 / 128 * r4, (c0 + n) / 128 * r4) of each row, as they lie. c0 and n: multiples of 128. out: rows *
 * heph_exp_bytes(n). A piece keeps its segment's byte, which may then be larger than all of its own. -1 for a piece one of whose segments would lie across two of the weight's. */
/* Output segments align to the piece (offsets 0, seg, ...), not to the source weight's, so a
 * straddling piece is rebased per output segment through absolute E8M0 values: every group
 * decodes identically, and B' == 255 iff some group in the output segment itself is 255. */
static inline int heph_exps_slice_seg(int64_t rows, int64_t cols, int64_t seg, int64_t c0, int64_t n, const uint8_t* exps, uint8_t* out) {
    const int64_t eb = heph_exp_bytes_seg(cols, seg);
    int64_t r, s, k;
    if (!heph_seg_ok(seg) || cols % 128 || c0 % 128 || n % 128 || c0 < 0 || n <= 0 || c0 + n > cols) return -1;
    for (r = 0; r < rows; ++r)
        for (s = 0; s < n; s += seg) {
            const int64_t f = (n - s < seg ? n - s : seg) / 128;   /* field bytes in this output segment */
            int max_abs = -1;
            for (k = 0; k < f; ++k) {
                const int64_t col = c0 + s + k * 128;
                const uint8_t* src = exps + r * eb + col / seg * (1 + seg / 128);
                const int fb = src[1 + col % seg / 128];
                int j;
                for (j = 0; j < 4; ++j) { const int a = src[0] - (fb >> 2 * j & 3); if (a > max_abs) max_abs = a; }
            }
            *out++ = (uint8_t)max_abs;
            for (k = 0; k < f; ++k) {
                const int64_t col = c0 + s + k * 128;
                const uint8_t* src = exps + r * eb + col / seg * (1 + seg / 128);
                const int fb = src[1 + col % seg / 128];
                int j;
                int v = 0;
                for (j = 0; j < 4; ++j) {
                    const int d = max_abs - (src[0] - (fb >> 2 * j & 3));
                    if (d < 0 || d > 3) return -1;
                    v |= d << 2 * j;
                }
                *out++ = (uint8_t)v;
            }
        }
    return 0;
}
static inline int heph_exps_slice(int64_t rows, int64_t cols, int64_t c0, int64_t n, const uint8_t* exps, uint8_t* out) {
    return heph_exps_slice_seg(rows, cols, HEPH_SEG, c0, n, exps, out);
}

/* Device sub-segment width for non-2048-aligned width slices (e.g. Flash-422B 7168 sliced to 3584, 1792, or 896):
 * gcd(n, HEPH_SEG) >= subseg so every sub-segment lies inside one on-disk 2048-column segment without loss. */
HEPH_CX int64_t heph_dev_seg(int64_t cols) {
    return cols % 1024 == 0 ? HEPH_SEG : (cols % 256 == 0 ? 256 : 128);
}
HEPH_CX int64_t heph_dev_exp_bytes(int64_t cols) {
    const int64_t seg = heph_dev_seg(cols);
    return seg == HEPH_SEG ? heph_exp_bytes(cols) : (cols / seg) * (1 + seg / 128);
}
/* Inverse of heph_exp_bytes_seg(cols, seg) for cols % 128 == 0; returns 0 when eb is not a valid row byte count. */
HEPH_CX int64_t heph_exp_src_cols_seg(int64_t eb, int64_t seg) {
    const int64_t stride = 1 + seg / 128, q = eb / stride, rem = eb % stride;
    return !heph_seg_ok(seg) || eb <= 0 || rem == 1 ? 0 : q * seg + (rem ? (rem - 1) * 128 : 0);
}
HEPH_CX int64_t heph_exp_src_cols(int64_t eb) { return heph_exp_src_cols_seg(eb, HEPH_SEG); }
/* Lossless device-side exps slice for non-1024-multiple pieces (896, 1792, 3584 out of 7168) across 2048 boundaries.
 * Rebases each sub-segment to its own maximum group E8M0 byte (src[0] - min_d) so every group's byte is unchanged and
 * B_sub == 255 holds iff at least one group inside the sub-segment itself has E8M0 == 255 (NaN). */
/* Device sub-segment slice from a source record of segment `src_seg` (HEPH_SEG for e2s2048):
 * repacks [c0, c0+n) into dev sub-segments of heph_dev_seg(n), rebasing each through absolute
 * E8M0 values so source-segment boundaries (any seg) never lose precision. */
static inline int heph_exps_subseg_slice_seg(int64_t rows, int64_t cols, int64_t src_seg, int64_t c0, int64_t n, const uint8_t* exps, uint8_t* out) {
    const int64_t eb = heph_exp_bytes_seg(cols, src_seg), seg = heph_dev_seg(n), f = seg / 128;
    int64_t r, s, k;
    if (!heph_seg_ok(src_seg) || cols % 128 || c0 % seg || n % seg || c0 < 0 || n <= 0 || c0 + n > cols) return -1;
    for (r = 0; r < rows; ++r)
        for (s = 0; s < n; s += seg) {
            int max_abs = -1;
            for (k = 0; k < f; ++k) {
                const int64_t col = c0 + s + k * 128;
                const uint8_t* src = exps + r * eb + col / src_seg * (1 + src_seg / 128);
                const int fb = src[1 + col % src_seg / 128];
                for (int jj = 0; jj < 4; ++jj) { const int a = src[0] - (fb >> 2 * jj & 3); if (a > max_abs) max_abs = a; }
            }
            *out++ = (uint8_t)max_abs;
            for (k = 0; k < f; ++k) {
                const int64_t col = c0 + s + k * 128;
                const uint8_t* src = exps + r * eb + col / src_seg * (1 + src_seg / 128);
                const int fb = src[1 + col % src_seg / 128];
                int v = 0;
                for (int jj = 0; jj < 4; ++jj) {
                    const int d = max_abs - (src[0] - (fb >> 2 * jj & 3));
                    if (d < 0 || d > 3) return -1;
                    v |= d << 2 * jj;
                }
                *out++ = (uint8_t)v;
            }
        }
    return 0;
}
static inline int heph_exps_subseg_slice(int64_t rows, int64_t cols, int64_t c0, int64_t n, const uint8_t* exps, uint8_t* out) {
    return heph_exps_subseg_slice_seg(rows, cols, HEPH_SEG, c0, n, exps, out);
}

/* The reference decoder. MXFP4 as a container holds it: codes [rows][cols / 2] (low nibble first), scales [rows][cols / 32] E8M0 bytes. c: null for raw. */
static inline int heph_decode_seg(const HephCode* c, int ring, int64_t rows, int64_t cols, int64_t seg, const uint32_t* labels, const uint8_t* exps, uint8_t* codes, uint8_t* scales) {
    const int r4 = c ? c->r4 : HEPH_RAW;
    const int64_t rw = heph_row_words(cols, r4), g = cols / 32, eb = heph_exp_bytes_seg(cols, seg);
    int64_t r, b, i;
    if (!heph_seg_ok(seg) || cols % 128 || !heph_ring_ok(r4, ring) || rows % ring) return -1;
    if (scales) for (r = 0; r < rows; ++r)
        for (i = 0; i < g; ++i) {
            const uint8_t* s = exps + r * eb + i / (seg / 32) * (1 + seg / 128);
            const int64_t j = i % (seg / 32);
            scales[r * g + i] = (uint8_t)(s[0] - (s[1 + j / 4] >> 2 * (j % 4) & 3));
        }
    if (!codes) return 0;
    if (!c) { memcpy(codes, labels, (size_t)(rows * cols / 2)); return 0; }
    {
        uint8_t lay[8];
        int tail, half;
        const int nw = heph_layout(c, lay, &tail, &half);
        memset(codes, 0, (size_t)(rows * cols / 2));
        for (r = 0; r < rows; ++r)
            for (b = 0; b < cols / 64; ++b) {
                const int64_t before = r % ring ? r - 1 : r + ring - 1;
                uint32_t w[2][8], s = 0;
                int p;
                heph_block_get(labels + before * rw, b, r4, w[0]);
                heph_block_get(labels + r * rw, b, r4, w[1]);
                for (p = 64 - HEPH_STATE_BITS; p < 128; ++p) {   /* 12 steps back: at least 12 coded bits */
                    const HephPhase* h = &c->ph[(p & 3) % c->phases];
                    uint32_t l = 0;
                    int k, v;
                    for (k = 0; k < nw; ++k) { const int t = (lay[k] & 1) == (p & 1) ? heph_role_bit(c, p & 3, lay[k] >> 1) : -1; if (t >= 0) l |= (w[p >> 6][k] >> ((p & 63) >> 1) & 1) << t; }
                    s = (s << h->coded | (l & ((1u << h->coded) - 1))) & ((1u << HEPH_STATE_BITS) - 1);
                    if (p < 64) continue;
                    v = heph_code_value(h, s, l >> h->coded);
                    codes[r * (cols / 2) + b * 32 + heph_col(p - 64) / 2] |= (uint8_t)(v << 4 * (heph_col(p - 64) & 1));
                }
            }
    }
    return 0;
}
static inline int heph_decode(const HephCode* c, int ring, int64_t rows, int64_t cols, const uint32_t* labels, const uint8_t* exps, uint8_t* codes, uint8_t* scales) {
    return heph_decode_seg(c, ring, rows, cols, HEPH_SEG, labels, exps, codes, scales);
}

/* The writer's way in from an encode kept as MXFP4 only: labels of a weight whose rings lie on the code's trellis. codes: [rows][cols / 2]; -0 and 0 count as equal. lab as heph_pack_labels reads it.
 * Sets of states are 4,096-bit masks: from any state 64 positions before the ring's end only a few end states are left at every rate; one lap from each with short lists.
 * Returns the rings with no closed path (0 = all found); any path found decodes to the same values. work: heph_find_work() bytes, one a thread; a call builds its tables first (~2 ms). */
typedef struct HephFind {
    uint64_t in[4][16][1 << (HEPH_STATE_BITS - 6)];   /* phase, nibble: the states that spell it */
    uint8_t  fr[4][16][1 << HEPH_STATE_BITS];         /* 1 + the free bits that do, 0 = none */
    uint32_t seen[1 << HEPH_STATE_BITS], epoch;
    int      off[260];
    uint16_t st[1 << 13], from[1 << 13];              /* one lap's states, all positions behind each other, and where each came from: mostly a few a position */
    uint64_t lap[257][1 << (HEPH_STATE_BITS - 6)];    /* the same as masks, for a block that keeps many states (zeros keep them all) */
} HephFind;
static inline size_t heph_find_work(void) { return sizeof(HephFind); }
/* bit i -> bits 2 i, 2 i + 1 (32 -> 64) and 4 i .. 4 i + 3 (16 -> 64) */
static inline uint64_t heph_twice(uint64_t x) {
#ifdef __BMI2__
    return _pdep_u64(x, 0x5555555555555555u) * 3;
#else
    x &= 0xffffffffu;
    x = (x | x << 16) & 0x0000ffff0000ffffu; x = (x | x << 8) & 0x00ff00ff00ff00ffu; x = (x | x << 4) & 0x0f0f0f0f0f0f0f0fu;
    x = (x | x << 2) & 0x3333333333333333u; x = (x | x << 1) & 0x5555555555555555u;
    return x | x << 1;
#endif
}
/* the states after a position with k coded bits, out of those before it, that spell its nibble (m) */
static inline void heph_mask_step(const uint64_t* s0, int k, const uint64_t* m, uint64_t* s1) {
    enum { W = 1 << (HEPH_STATE_BITS - 6) };
    uint64_t a[W / 2];
    int i;
    for (i = 0; i < W / 2; ++i) a[i] = s0[i] | s0[i + W / 2];
    if (k == 1) for (i = 0; i < W; ++i) s1[i] = heph_twice(a[i / 2] >> 32 * (i & 1)) & m[i];
    else for (i = 0; i < W; ++i) s1[i] = heph_twice(heph_twice((a[i / 4] | a[i / 4 + W / 4]) >> 16 * (i & 3) & 0xffff)) & m[i];
}
static inline int64_t heph_find_labels(const HephCode* c, int ring, int64_t rows, int64_t cols, const uint8_t* codes, uint8_t* lab, void* work) {
    enum { N = 1 << HEPH_STATE_BITS, W = N / 64 };
    static const uint8_t pos[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 15 };
    HephFind* const w = (HephFind*)work;
    const int T = 64 * ring;
    int col[64], kk[4], h, s, f, p, i;
    int64_t r, b, bad = 0;
    if (!heph_ring_ok(c->r4, ring) || rows % ring || cols % 128) return -1;
    memset(w, 0, offsetof(HephFind, st));
    for (h = 0; h < 4; ++h) {
        const HephPhase* const ph = &c->ph[h % c->phases];
        kk[h] = ph->coded;
        for (s = 0; s < N; ++s) for (f = (1 << ph->free) - 1; f >= 0; --f) {
            const int v = pos[heph_code_value(ph, (unsigned)s, (unsigned)f)];
            w->in[h][v][s >> 6] |= (uint64_t)1 << (s & 63);
            w->fr[h][v][s] = (uint8_t)(f + 1);
        }
    }
    for (p = 0; p < 64; ++p) col[p] = heph_col(p);
    for (r = 0; r < rows; r += ring) for (b = 0; b < cols / 64; ++b) {
        uint8_t v[256];
        uint64_t S[W];
        int found = 0, q, a;
        for (i = 0; i < ring; ++i) {
            const uint8_t* const x = codes + (r + i) * (cols / 2) + b * 32;
            for (p = 0; p < 64; ++p) v[64 * i + p] = pos[x[col[p] / 2] >> 4 * (col[p] & 1) & 15];
        }
        /* the states the ring can end in */
        memcpy(S, w->in[0][v[T - 64]], sizeof S);
        for (p = T - 63; p < T; ++p) heph_mask_step(S, kk[p & 3], w->in[p & 3][v[p]], S);
        for (q = 0; q < N && !found; ++q) {   /* one lap from each */
            int n = 1;
            if (!S[q >> 6]) { q |= 63; continue; }
            if (!(S[q >> 6] >> (q & 63) & 1)) continue;
            w->st[0] = (uint16_t)q; w->off[0] = 0; w->off[1] = 1;
            for (p = 0; p < T; ++p) {
                const uint8_t* const fr = w->fr[p & 3][v[p]];
                const int k = kk[p & 3], n0 = n;
                ++w->epoch;                      /* a call has far fewer than 2^32 steps for rows * cols < 2^32 / laps */
                for (a = w->off[p]; a < w->off[p + 1]; ++a) for (i = 0; i < 1 << k; ++i) {
                    const int t = (w->st[a] << k | i) & (N - 1);
                    if (!fr[t] || w->seen[t] == w->epoch) continue;
                    if (n == 1 << 13) goto wide;
                    w->seen[t] = w->epoch; w->st[n] = (uint16_t)t; w->from[n++] = (uint16_t)a;
                }
                w->off[p + 2] = n;
                if (n == n0) break;
            }
            if (p < T) continue;
            for (a = w->off[T]; a < w->off[T + 1] && w->st[a] != q; ++a) {}
            if (a == w->off[T + 1]) continue;
            for (found = 1, p = T - 1; p >= 0; --p) {
                const int t = w->st[a], k = kk[p & 3];
                lab[(r + (p >> 6)) * cols + b * 64 + (p & 63)] = (uint8_t)((t & ((1 << k) - 1)) | (w->fr[p & 3][v[p]][t] - 1) << k);
                a = w->from[a];
            }
            continue;
        wide:
            memset(w->lap[0], 0, sizeof w->lap[0]);
            w->lap[0][q >> 6] = (uint64_t)1 << (q & 63);
            for (p = 0; p < T; ++p) heph_mask_step(w->lap[p], kk[p & 3], w->in[p & 3][v[p]], w->lap[p + 1]);
            if (!(w->lap[T][q >> 6] >> (q & 63) & 1)) continue;
            for (found = 1, a = q, p = T - 1; p >= 0; --p) {
                const int k = kk[p & 3];
                int before = a >> k;
                lab[(r + (p >> 6)) * cols + b * 64 + (p & 63)] = (uint8_t)((a & ((1 << k) - 1)) | (w->fr[p & 3][v[p]][a] - 1) << k);
                while (!(w->lap[p][before >> 6] >> (before & 63) & 1)) before += N >> k;   /* one of them is in the mask before */
                a = before;
            }
        }
        bad += !found;
    }
    return bad;
}

/* ---- the encoding of a container */
#if defined(RAD_ENCODING_H) || __has_include("rad_encoding.h")
#include "rad_encoding.h"

typedef struct HephWeight { int r4, ring; int64_t rows, cols, seg; const HephCode* code; } HephWeight;   /* code: null for raw; seg: exponent segment (HEPH_SEG for e2s2048) */

static inline int heph_encoding_is(const RadEncoding* e) { return e && !strncmp(e->scheme, HEPH_SCHEME, strlen(HEPH_SCHEME)); }
static inline const char* heph_rate_str(int r4, char* buf) { snprintf(buf, HEPH_RATE_STR, "%g", r4 / 4.0); return buf; }

/* RAD_OK, or RAD_E_INVAL for a rate, ring or shape the record has no spelling for. seg 0 (or any
 * non-positive value) picks heph_best_seg(cols): the largest segment dividing cols exactly, so
 * a TP4 shard of 1792 columns is written e2s256 rather than e2s2048-with-tail. Explicit seg
 * may be a tail (short last segment, as e2s2048 at 768 columns always was); seg <= 0 picks
 * the largest segment dividing cols exactly, so auto mode never writes a tail. */
static inline int heph_encoding_make_seg(int r4, int ring, int64_t rows, int64_t cols, int64_t seg, RadEncoding* out) {
    char t[64], k[HEPH_RATE_STR], scheme[32];
    const HephCode* c = heph_code_of(r4);
    if (!out || !heph_rate_ok(r4) || !heph_ring_ok(r4, ring) || rows <= 0 || cols <= 0 || rows % ring || cols % 128) return RAD_E_INVAL;
    if (seg <= 0) seg = heph_best_seg(cols);
    if (!heph_seg_ok(seg)) return RAD_E_INVAL;
    if (!heph_scheme_for_seg(seg, scheme, sizeof scheme)) return RAD_E_INVAL;
    rad_enc_clear(out);
    rad_enc_copy_str(out->scheme, scheme);
    snprintf(t, sizeof t, "%s.%04x/r%d/k%s", c ? "tcq" : "raw", c ? heph_code_tag(c) : 0, ring, heph_rate_str(r4, k));
    rad_enc_copy_str(out->transform, t);
    rad_enc_add_plane(out, "codes", RAD_U1, 1, cols);
    rad_enc_add_table(out, "labels", RAD_U32, rows, heph_row_words(cols, r4));
    rad_enc_add_table(out, "exps", RAD_U8, rows, heph_exp_bytes_seg(cols, seg));
    return RAD_OK;
}
/* Legacy entry point: always e2s2048, byte-identical to r0.7.10 containers. */
static inline int heph_encoding_make(int r4, int ring, int64_t rows, int64_t cols, RadEncoding* out) {
    return heph_encoding_make_seg(r4, ring, rows, cols, HEPH_SEG, out);
}
/* RAD_E_UNSUPPORTED: not heph. RAD_E_FORMAT, *why set: another record, a code this build does not have, or not exactly what heph_encoding_make writes. */
static inline int heph_encoding_read(const RadEncoding* e, HephWeight* w, const char** why) {
    char kind[8], rate[8];
    unsigned tag = 0;
    double k;
    RadEncoding want;
    const char* dummy;
    if (!why) why = &dummy;
    *why = "not a heph weight";
    if (!heph_encoding_is(e)) return RAD_E_UNSUPPORTED;
    memset(w, 0, sizeof *w);
    w->seg = heph_seg_of_scheme(e->scheme);
    if (!w->seg) { *why = "a HEPH record this build does not know (it reads heph.d1/mxfp4/e2s128..e2s2048)"; return RAD_E_FORMAT; }
    *why = "a heph encoding this build has no spelling for";
    if (sscanf(e->transform, "%7[^.].%x/r%d/k%7s", kind, &tag, &w->ring, rate) != 4 || e->n_planes != 3) return RAD_E_FORMAT;
    k = atof(rate) * 4;
    if (!(k >= 8 && k <= (double)HEPH_RAW)) return RAD_E_FORMAT;
    w->r4 = (int)k;
    w->code = heph_code_of(w->r4);
    w->rows = e->plane[1].extent[0];
    w->cols = e->plane[0].block[1];
    if (heph_encoding_make_seg(w->r4, w->ring, w->rows, w->cols, w->seg, &want) != RAD_OK) return RAD_E_FORMAT;
    if (w->code && heph_code_tag(w->code) != tag) { *why = "a code whose constants this build's kernels do not have (the file's metadata describes it: heph.code.<tag>)"; return RAD_E_FORMAT; }
    if (!rad_enc_equal(e, &want)) return RAD_E_FORMAT;
    *why = 0;
    return RAD_OK;
}
#endif

#ifdef __cplusplus
}
#endif
#endif  /* HEPH_RECORD_H */
