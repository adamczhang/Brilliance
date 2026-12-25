/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Dyluhn */
/* ktq_eblock.h -- the `.rad` encoding of a lossless block-packed BF16 host lookup table.
 *
 * The blocks are engram-block-v1 blocks (engram_codec.h, ktq_eblock_codec.h) in a geometry
 * the container can stream: rad-convert writes only TILED planes band by band, and a TILED plane
 * gives every row the same number of bytes. 11 bits a value (132 bytes a row at width 96) hold a
 * row's record (10 bits a value) and its share of the block's directory, digit pool and check word,
 * so plane 0 is an array of whole contiguous blocks and a row lookup is one small read.
 *
 *   codes    TILED u11 [1 x 1]        blocks of KTQ_EBLOCK_ROWS rows: records, directory, pool, and
 *                                     a u32 check of the block in its last four bytes. A partial
 *                                     last block of n rows is a block of geometry n
 *   header   TABLE u8 {1 x 256}       geometry, exponent stage table, row and exception counts, CRC
 *   exc      TABLE u8 {cap x W+4}     exception vectors, each followed by its own u32 check
 *
 * This file is C and header-only so an architecture plugin can declare the planes without the
 * codec; ktq_eblock_codec.h reads and writes them. */
#ifndef KTQ_EBLOCK_H
#define KTQ_EBLOCK_H

#include "rad_encoding.h"
#include "rad_types.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KTQ_EBLOCK_SCHEME       "ktq_eblock"
#define KTQ_EBLOCK_VERSION      1u
#define KTQ_EBLOCK_HEADER_BYTES 256
#define KTQ_EBLOCK_ROWS         16      /* rows a block */
#define KTQ_EBLOCK_MIN_WIDTH    48      /* a one-row block still has pool digits beside its check */
#define KTQ_EBLOCK_MAX_WIDTH    1024

enum {
    KTQ_EBLOCK_PLANE_CODES  = 0,
    KTQ_EBLOCK_PLANE_HEADER = 1,
    KTQ_EBLOCK_PLANE_EXC    = 2,
};

static inline int ktq_eblock_width_ok(int64_t cols) {
    return cols >= KTQ_EBLOCK_MIN_WIDTH && cols <= KTQ_EBLOCK_MAX_WIDTH && cols % 16 == 0;
}

/* Bytes of one row of the codes plane. */
static inline int64_t ktq_eblock_row_bytes(int64_t cols) { return cols / 8 * 11; }

static inline int ktq_eblock_encoding_is(const RadEncoding* enc) {
    return enc != NULL && rad_enc_is(enc, KTQ_EBLOCK_SCHEME);
}

static inline int ktq_eblock_encoding_make(int64_t cols, int64_t exc_cap, RadEncoding* out) {
    if (!out || !ktq_eblock_width_ok(cols) || exc_cap < 1 || exc_cap > (int64_t)UINT32_MAX)
        return RAD_E_SHAPE;
    rad_enc_clear(out);
    rad_enc_copy_str(out->scheme, KTQ_EBLOCK_SCHEME);
    if (rad_enc_add_plane(out, "codes", RAD_U11, 1, 1) < 0) return RAD_E_INVAL;
    if (rad_enc_add_table(out, "header", RAD_U8, 1, KTQ_EBLOCK_HEADER_BYTES) < 0) return RAD_E_INVAL;
    if (rad_enc_add_table(out, "exc", RAD_U8, exc_cap, cols + 4) < 0) return RAD_E_INVAL;
    return rad_enc_valid(out) ? RAD_OK : RAD_E_FORMAT;
}

/* RAD_E_DTYPE for another scheme, RAD_E_FORMAT for a malformed one of ours. */
static inline int ktq_eblock_encoding_read(const RadEncoding* enc, int64_t* cols_out,
                                           int64_t* exc_cap_out) {
    const RadEncPlane *pc, *ph, *pe;
    if (!ktq_eblock_encoding_is(enc)) return RAD_E_DTYPE;
    if (!rad_enc_valid(enc) || enc->n_planes != 3 || enc->transform[0]) return RAD_E_FORMAT;
    pc = &enc->plane[KTQ_EBLOCK_PLANE_CODES];
    ph = &enc->plane[KTQ_EBLOCK_PLANE_HEADER];
    pe = &enc->plane[KTQ_EBLOCK_PLANE_EXC];
    if (rad_enc_find(enc, "header") != KTQ_EBLOCK_PLANE_HEADER ||
        rad_enc_find(enc, "exc") != KTQ_EBLOCK_PLANE_EXC)
        return RAD_E_FORMAT;
    if (pc->kind != RAD_PLANE_TILED || pc->dtype != RAD_U11 || pc->block[0] != 1 ||
        pc->block[1] != 1)
        return RAD_E_FORMAT;
    if (ph->kind != RAD_PLANE_TABLE || ph->dtype != RAD_U8 || ph->extent[0] != 1 ||
        ph->extent[1] != KTQ_EBLOCK_HEADER_BYTES)
        return RAD_E_FORMAT;
    if (pe->kind != RAD_PLANE_TABLE || pe->dtype != RAD_U8 || pe->extent[0] < 1 ||
        pe->extent[0] > (int64_t)UINT32_MAX || !ktq_eblock_width_ok(pe->extent[1] - 4))
        return RAD_E_FORMAT;
    if (cols_out) *cols_out = pe->extent[1] - 4;
    if (exc_cap_out) *exc_cap_out = pe->extent[0];
    return RAD_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* KTQ_EBLOCK_H */
