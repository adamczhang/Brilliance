// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Hero422 */
/* heph_code.h -- the codes of the HEPH weight record (heph_record.h). Header-only C; the kernels compile the same table (C++: constexpr).
 *
 * The idea, MXFP4 values picked by a trellis at a few bits a weight on the grid the model was trained on, is from "HEPH: 3-bit grid-aligned trellis quantization
 * of MXFP4 mixture-of-experts" (anonymous OpenReview submission, ICLR 2027). What differs here: the codes (found by our own search, with parallel transitions and
 * no value table: a value is a few XORs and gates of stream bits), rings over neighbouring rows, and the exponent coding. No code or text of the paper is used.
 *
 * A label has `coded` + `free` bits. The coded bits alone move the 12-bit state: s = (s << coded | coded bits) & 4095. The code nibble (MXFP4: magnitude index in
 * bits 0 .. 2, sign in bit 3) of a weight is a circuit of the state and the label's free bits: parities of x[i] over (state | free << 12), then gates over the
 * signals so far (0 .. nx - 1 the parities, then the free bits, then the gates in order), then four signals picked by o. A rate has 1, 2 or 4 phases: trellis position p
 * of a block uses phase p mod phases. */
#ifndef HEPH_CODE_H
#define HEPH_CODE_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { HEPH_AND, HEPH_ANDN, HEPH_OR, HEPH_ORN, HEPH_XOR, HEPH_MUX, HEPH_AO, HEPH_OR3, HEPH_XOR3, HEPH_OPS };   /* a & b, a & ~b, a | b, a | ~b, a ^ b, a ? b : c, (a & b) | c, a | b | c, a ^ b ^ c */
enum { HEPH_STATE_BITS = 12, HEPH_RAW = 16 };

typedef struct HephPhase { uint8_t coded, free, nx, ng; uint16_t x[4]; uint8_t g[6][4], o[4]; } HephPhase;
typedef struct HephCode { int r4, phases; HephPhase ph[4]; } HephCode;   /* r4 = 4 x rate */

#if defined(__cplusplus)
#define HEPH_TABLE static constexpr
#define HEPH_CX static constexpr inline
#else
#define HEPH_TABLE static const
#define HEPH_CX static inline
#endif
HEPH_TABLE HephCode heph_code_table[] = {
    { 8, 1, {   /* K 2 */
        { 1, 1, 4, 4, { 0x024c, 0x1422, 0x1a09, 0x1084 }, { { HEPH_ANDN, 2, 0, 0 }, { HEPH_XOR, 5, 1, 0 }, { HEPH_MUX, 5, 1, 2 }, { HEPH_OR, 4, 5, 0 } }, { 8, 6, 7, 3 } },
    } },
    { 9, 4, {   /* K 2.25 */
        { 1, 1, 4, 4, { 0x1110, 0x1581, 0x0a22, 0x1705 }, { { HEPH_AND, 4, 0, 0 }, { HEPH_AND, 5, 2, 0 }, { HEPH_XOR, 6, 1, 0 }, { HEPH_MUX, 6, 1, 4 } }, { 2, 7, 8, 3 } },
        { 1, 1, 4, 5, { 0x0203, 0x1753, 0x10a8, 0x1625 }, { { HEPH_ANDN, 4, 2, 0 }, { HEPH_XOR, 1, 5, 0 }, { HEPH_AND, 4, 2, 0 }, { HEPH_AO, 1, 4, 7 }, { HEPH_MUX, 5, 4, 0 } }, { 9, 6, 8, 3 } },
        { 1, 1, 4, 4, { 0x1098, 0x1481, 0x0922, 0x1591 }, { { HEPH_AND, 4, 0, 0 }, { HEPH_AND, 5, 2, 0 }, { HEPH_XOR, 6, 1, 0 }, { HEPH_MUX, 6, 1, 4 } }, { 2, 7, 8, 3 } },
        { 2, 1, 4, 5, { 0x0205, 0x1e97, 0x1120, 0x1669 }, { { HEPH_ANDN, 4, 2, 0 }, { HEPH_XOR, 1, 5, 0 }, { HEPH_AND, 4, 2, 0 }, { HEPH_AO, 1, 4, 7 }, { HEPH_MUX, 5, 4, 0 } }, { 9, 6, 8, 3 } },
    } },
    { 10, 2, {   /* K 2.5 */
        { 1, 1, 4, 5, { 0x1234, 0x0cc6, 0x0955, 0x141b }, { { HEPH_MUX, 2, 3, 2 }, { HEPH_ANDN, 5, 4, 0 }, { HEPH_MUX, 6, 1, 3 }, { HEPH_XOR, 4, 5, 0 }, { HEPH_MUX, 7, 0, 0 } }, { 2, 8, 7, 9 } },
        { 2, 1, 4, 4, { 0x1341, 0x0997, 0x0163, 0x1404 }, { { HEPH_AND, 3, 2, 0 }, { HEPH_ANDN, 5, 4, 0 }, { HEPH_MUX, 6, 1, 3 }, { HEPH_XOR3, 5, 4, 1 } }, { 2, 8, 7, 0 } },
    } },
    { 11, 4, {   /* K 2.75 */
        { 1, 1, 4, 4, { 0x1060, 0x0311, 0x0614, 0x1416 }, { { HEPH_AND, 3, 2, 0 }, { HEPH_ANDN, 5, 4, 0 }, { HEPH_MUX, 6, 1, 3 }, { HEPH_XOR3, 4, 6, 1 } }, { 2, 8, 7, 0 } },
        { 1, 2, 3, 4, { 0x148b, 0x0811, 0x1c45 }, { { HEPH_MUX, 4, 1, 0 }, { HEPH_ANDN, 5, 0, 0 }, { HEPH_MUX, 6, 3, 4 }, { HEPH_XOR, 3, 6, 0 } }, { 5, 8, 7, 2 } },
        { 2, 1, 4, 4, { 0x10e0, 0x0a51, 0x061a, 0x141e }, { { HEPH_AND, 3, 2, 0 }, { HEPH_ANDN, 5, 4, 0 }, { HEPH_MUX, 6, 1, 3 }, { HEPH_XOR3, 4, 6, 1 } }, { 2, 8, 7, 0 } },
        { 1, 2, 3, 4, { 0x1513, 0x0801, 0x1c49 }, { { HEPH_MUX, 4, 1, 0 }, { HEPH_ANDN, 5, 0, 0 }, { HEPH_MUX, 6, 3, 4 }, { HEPH_XOR, 3, 6, 0 } }, { 5, 8, 7, 2 } },
    } },
    { 12, 1, {   /* K 3 */
        { 1, 2, 3, 6, { 0x0526, 0x2208, 0x2ce1 }, { { HEPH_OR, 3, 0, 0 }, { HEPH_MUX, 5, 2, 1 }, { HEPH_OR3, 3, 2, 3 }, { HEPH_XOR3, 0, 5, 2 }, { HEPH_XOR, 7, 0, 0 }, { HEPH_MUX, 9, 6, 3 } }, { 9, 8, 10, 4 } },
    } },
    { 13, 4, {   /* K 3.25 */
        { 1, 2, 3, 5, { 0x1454, 0x380e, 0x2545 }, { { HEPH_AND, 2, 1, 0 }, { HEPH_XOR3, 3, 0, 5 }, { HEPH_MUX, 3, 6, 1 }, { HEPH_AND, 7, 0, 0 }, { HEPH_XOR, 2, 8, 0 } }, { 7, 9, 0, 4 } },
        { 1, 2, 3, 5, { 0x3064, 0x2226, 0x2449 }, { { HEPH_ANDN, 2, 1, 0 }, { HEPH_XOR3, 0, 3, 5 }, { HEPH_MUX, 3, 6, 1 }, { HEPH_MUX, 0, 7, 0 }, { HEPH_XOR, 2, 8, 0 } }, { 7, 9, 0, 4 } },
        { 1, 2, 3, 5, { 0x1448, 0x3806, 0x26c1 }, { { HEPH_AND, 2, 1, 0 }, { HEPH_XOR3, 3, 0, 5 }, { HEPH_MUX, 3, 6, 1 }, { HEPH_AND, 7, 0, 0 }, { HEPH_XOR, 2, 8, 0 } }, { 7, 9, 0, 4 } },
        { 2, 2, 3, 5, { 0x38e8, 0x226e, 0x2c81 }, { { HEPH_ANDN, 2, 1, 0 }, { HEPH_XOR3, 0, 3, 5 }, { HEPH_MUX, 3, 6, 1 }, { HEPH_MUX, 0, 7, 0 }, { HEPH_XOR, 2, 8, 0 } }, { 7, 9, 0, 4 } },
    } },
    { 14, 2, {   /* K 3.5 */
        { 1, 2, 3, 5, { 0x3158, 0x2404, 0x2971 }, { { HEPH_ANDN, 2, 1, 0 }, { HEPH_XOR3, 3, 5, 0 }, { HEPH_MUX, 3, 6, 1 }, { HEPH_AND, 7, 5, 0 }, { HEPH_ANDN, 2, 8, 0 } }, { 7, 9, 0, 4 } },
        { 2, 2, 3, 5, { 0x0813, 0x2be1, 0x033a }, { { HEPH_OR3, 1, 1, 3 }, { HEPH_ANDN, 5, 0, 0 }, { HEPH_XOR3, 2, 0, 6 }, { HEPH_MUX, 2, 1, 6 }, { HEPH_XOR, 3, 8, 0 } }, { 7, 8, 9, 4 } },
    } },
    { 15, 4, {   /* K 3.75 */
        { 1, 2, 3, 5, { 0x0a9d, 0x0586, 0x2422 }, { { HEPH_OR, 3, 4, 0 }, { HEPH_ANDN, 5, 1, 0 }, { HEPH_MUX, 0, 4, 6 }, { HEPH_XOR, 7, 3, 0 }, { HEPH_XOR3, 1, 6, 0 } }, { 9, 7, 8, 2 } },
        { 2, 2, 3, 5, { 0x01a3, 0x2412, 0x2117 }, { { HEPH_XOR, 3, 0, 0 }, { HEPH_MUX, 5, 0, 2 }, { HEPH_ANDN, 6, 2, 0 }, { HEPH_MUX, 1, 5, 3 }, { HEPH_ANDN, 1, 7, 0 } }, { 6, 9, 8, 4 } },
        { 2, 2, 3, 5, { 0x0499, 0x0a8e, 0x2826 }, { { HEPH_OR, 3, 4, 0 }, { HEPH_ANDN, 5, 1, 0 }, { HEPH_MUX, 0, 4, 6 }, { HEPH_XOR, 7, 3, 0 }, { HEPH_XOR3, 1, 6, 0 } }, { 9, 7, 8, 2 } },
        { 2, 2, 3, 5, { 0x01cb, 0x2c22, 0x2127 }, { { HEPH_XOR, 3, 0, 0 }, { HEPH_MUX, 5, 0, 2 }, { HEPH_ANDN, 6, 2, 0 }, { HEPH_MUX, 1, 5, 3 }, { HEPH_ANDN, 1, 7, 0 } }, { 6, 9, 8, 4 } },
    } },
};
enum { HEPH_CODES = 8, HEPH_LINE = 512 };

/* The code of rate r4 / 4, or null (r4 = 16 is raw nibbles, no code). */
HEPH_CX const HephCode* heph_code_of(int r4) { return r4 >= 8 && r4 < 8 + HEPH_CODES ? &heph_code_table[r4 - 8] : 0; }

/* The code nibble of label free bits f in state s. */
static inline int heph_code_value(const HephPhase* h, unsigned s, unsigned f) {
    const unsigned u = s | f << HEPH_STATE_BITS;
    int v[16], n = 0, i;
    for (i = 0; i < h->nx; ++i) { unsigned p = u & h->x[i]; p ^= p >> 8; p ^= p >> 4; p ^= p >> 2; p ^= p >> 1; v[n++] = p & 1; }
    for (i = 0; i < h->free; ++i) v[n++] = f >> i & 1;
    for (i = 0; i < h->ng; ++i) {
        const int a = v[h->g[i][1]], b = v[h->g[i][2]], c = v[h->g[i][3]];
        switch (h->g[i][0]) {
        case HEPH_AND:  v[n] = a & b; break;
        case HEPH_ANDN: v[n] = a & !b; break;
        case HEPH_OR:   v[n] = a | b; break;
        case HEPH_ORN:  v[n] = a | !b; break;
        case HEPH_XOR:  v[n] = a ^ b; break;
        case HEPH_MUX:  v[n] = a ? b : c; break;
        case HEPH_AO:   v[n] = (a & b) | c; break;
        case HEPH_OR3:  v[n] = a | b | c; break;
        default:        v[n] = a ^ b ^ c; break;
        }
        ++n;
    }
    return v[h->o[0]] | v[h->o[1]] << 1 | v[h->o[2]] << 2 | v[h->o[3]] << 3;
}

static inline const char* heph_op_name(int op) { static const char* const n[] = { "and", "andn", "or", "orn", "xor", "mux", "ao", "or3", "xor3" }; return op >= 0 && op < HEPH_OPS ? n[op] : 0; }
static inline int heph_op_args(int op) { return op < HEPH_MUX ? 2 : 3; }

/* The code as one line of text, canonical: "tcq L=12 | c=1 f=2 x=0526,2208,2ce1 g=or.3.0,mux.5.2.1 o=9.8.10.4 | ..." with one part a phase. buf >= HEPH_LINE. */
static inline const char* heph_code_text(const HephCode* c, char* buf) {
    int h, i, j, n = snprintf(buf, HEPH_LINE, "tcq L=%d", HEPH_STATE_BITS);
    for (h = 0; h < c->phases; ++h) {
        const HephPhase* p = &c->ph[h];
        n += snprintf(buf + n, HEPH_LINE - n, " | c=%d f=%d x=", p->coded, p->free);
        for (i = 0; i < p->nx; ++i) n += snprintf(buf + n, HEPH_LINE - n, "%s%04x", i ? "," : "", p->x[i]);
        for (i = 0; i < p->ng; ++i) {
            n += snprintf(buf + n, HEPH_LINE - n, "%s%s", i ? "," : " g=", heph_op_name(p->g[i][0]));
            for (j = 0; j < heph_op_args(p->g[i][0]); ++j) n += snprintf(buf + n, HEPH_LINE - n, ".%d", p->g[i][1 + j]);
        }
        n += snprintf(buf + n, HEPH_LINE - n, " o=%d.%d.%d.%d", p->o[0], p->o[1], p->o[2], p->o[3]);
    }
    return buf;
}
/* The line's checksum: FNV-1a folded to 16 bits. */
static inline unsigned heph_line_tag(const char* p) {
    uint32_t h = 2166136261u;
    for (; *p; ++p) h = (h ^ (unsigned char)*p) * 16777619u;
    return (h >> 16 ^ h) & 0xFFFFu;
}
static inline unsigned heph_code_tag(const HephCode* c) { char t[HEPH_LINE]; return heph_line_tag(heph_code_text(c, t)); }

/* Reads a line back; 0, or -1 when it is not exactly what heph_code_text writes for some code. */
static inline int heph_code_parse(const char* s, HephCode* c) {
    char t[HEPH_LINE], want[HEPH_LINE], *part, *save;
    int bits = 0;
    memset(c, 0, sizeof *c);
    if (!s || strlen(s) >= sizeof t) return -1;
    strcpy(t, s);
    part = strstr(t, " | ");
    if (!part) return -1;
    for (*part = 0, part += 3; part; part = save) {
        HephPhase* p;
        char x[64], g[256] = "", *q, *e;
        int cd, fr, o[4], i, ns;
        if ((save = strstr(part, " | ")) != 0) { *save = 0; save += 3; }
        if (c->phases == 4) return -1;
        p = &c->ph[c->phases++];
        if (sscanf(part, "c=%d f=%d x=%63s g=%255s o=%d.%d.%d.%d", &cd, &fr, x, g, &o[0], &o[1], &o[2], &o[3]) != 8 || cd < 1 || cd > 2 || fr < 1 || fr > 2) return -1;
        p->coded = (uint8_t)cd; p->free = (uint8_t)fr; bits += cd + fr;
        for (q = x; ; q = e + 1) { if (p->nx == 4) return -1; p->x[p->nx++] = (uint16_t)strtoul(q, &e, 16); if (*e != ',') break; }
        ns = p->nx + fr;
        for (q = g; q; q = e) {
            int op, n;
            if ((e = strchr(q, ',')) != 0) *e++ = 0;
            if (p->ng == 6) return -1;
            for (op = 0; op < HEPH_OPS; ++op) { n = (int)strlen(heph_op_name(op)); if (!strncmp(q, heph_op_name(op), n) && q[n] == '.') break; }
            if (op == HEPH_OPS) return -1;
            p->g[p->ng][0] = (uint8_t)op;
            for (i = 0, q = strchr(q, '.'); i < heph_op_args(op); ++i) { int64_t v; if (!q) return -1; v = strtol(q + 1, 0, 10); if (v < 0 || v >= ns) return -1; p->g[p->ng][1 + i] = (uint8_t)v; q = strchr(q + 1, '.'); }
            ++p->ng; ++ns;
        }
        for (i = 0; i < 4; ++i) { if (o[i] < 0 || o[i] >= ns) return -1; p->o[i] = (uint8_t)o[i]; }
    }
    if (c->phases == 3 || bits * 4 % c->phases) return -1;
    c->r4 = bits * 4 / c->phases;
    return strcmp(heph_code_text(c, want), s) ? -1 : 0;
}
#endif  /* HEPH_CODE_H */
