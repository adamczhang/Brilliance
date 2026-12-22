/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 keptn42 */
/* ktqi_ragged_abi.h -- Binary chunk-blob layout and validation helpers for Ragged-KTQ-v1
 * routed MoE experts (`moe_ktq_up_ragged`, `moe_ktq_down_ragged`). Header-only C99/C++.
 *
 * Layout:
 *   An MoE layer's experts (e.g. 512) are partitioned into disjoint fixed-size chunks
 *   (8 chunks of 64 experts: c = 0..7, experts [c*64, c*64 + 63]). Each projection (up, down)
 *   of chunk c is stored as ONE self-contained contiguous RAD_U8 tensor:
 *     blk.<L>.ffn_up_exps.rk.<c>   : U8 [m_up, max_W_chunk / 128, slice_bytes]
 *     blk.<L>.ffn_down_exps.rk.<c> : U8 [m_dn, max_W_chunk / 128, slice_bytes]
 *
 *   Because the tensor's 3D shape carries (m, max_W_chunk / 128), `declare()` learns the exact
 *   KTQ rate and maximum active expert width for every chunk solely from `rad_weight_encoding()`
 *   with zero extra metadata keys and zero stock `rad-convert` changes.
 *
 *   Inside each U8 chunk blob (all sub-regions and every expert's record start 256-byte aligned):
 *     [0 .. 255]                 KtqiRkHeader (256 bytes)
 *     [meta_off ..)              KtqiRkExp[n_exp] (16 bytes/expert)
 *     [suh_off  ..)              F16 input scales:
 *                                  up   -> [n_exp, fixed_dim]
 *                                  down -> packed [sum_W] (expert e at w_elem_off)
 *     [svh_off  ..)              F16 output scales:
 *                                  up   -> packed [sum_W] (expert e at w_elem_off)
 *                                  down -> [n_exp, fixed_dim]
 *     [rec_off  ..)              Packed k-major ktqi tile records (uint32_t, ktqi.tiles.kmajor):
 *                                  expert e at rec_off + rec_byte_off, size
 *                                  (rows_e / 16) * (cols_e / 16) * (m / 2) * 4 bytes,
 *                                  padded to 256-byte alignment before expert e + 1.
 *     [total_bytes .. pad_end)   Zero padding so total blob size is divisible by
 *                                  m * (max_W_chunk / 128) (at most < 8 KiB per chunk).
 */
#ifndef KTQI_RAGGED_ABI_H
#define KTQI_RAGGED_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KTQI_RK_MAGIC      0x51544B52u /* "RKTQ" little-endian */
#define KTQI_RK_VERSION    1u
#define KTQI_RK_MAX_CHUNKS 8
#define KTQI_RK_ALIGN      256u

typedef struct KtqiRkHeader {
    uint32_t magic;        /* KTQI_RK_MAGIC */
    uint32_t version;      /* KTQI_RK_VERSION */
    uint32_t n_exp;        /* number of experts stored in this chunk (e.g. 64) */
    uint32_t is_up;        /* 1 = up_proj [W_e, fixed_dim], 0 = down_proj [fixed_dim, W_e] */
    uint32_t fixed_dim;    /* fixed dimension (K for up, N for down; multiple of 128) */
    uint32_t max_W;        /* max W_e in this chunk (multiple of 128, >= 128) */
    uint32_t m;            /* KTQ rate m = round(rate * 16), even in 2..128 */
    uint32_t cb;           /* KTQI_CB_* (0 = mad) */
    uint64_t meta_off;     /* byte offset to KtqiRkExp[n_exp], 256B aligned */
    uint64_t suh_off;      /* byte offset to F16 suh array, 256B aligned */
    uint64_t svh_off;      /* byte offset to F16 svh array, 256B aligned */
    uint64_t rec_off;      /* byte offset to k-major U32 records, 256B aligned */
    uint64_t sum_W;        /* sum_{e=0..n_exp-1} W_e */
    uint64_t total_bytes;  /* unpadded payload size in bytes */
    uint32_t reserved[44]; /* zero-filled, pads struct to 256 bytes */
} KtqiRkHeader;

typedef struct KtqiRkExp {
    uint32_t W;            /* compacted expert intermediate width (multiple of 128, >= 128) */
    uint32_t w_elem_off;   /* element offset into packed F16 [sum_W] (svh for up, suh for down) */
    uint64_t rec_byte_off; /* byte offset from rec_off to expert's k-major U32 tiles (256B aligned) */
} KtqiRkExp;

typedef char ktqi_rk_hdr_size_chk[(sizeof(KtqiRkHeader) == 256) ? 1 : -1];
typedef char ktqi_rk_exp_size_chk[(sizeof(KtqiRkExp) == 16) ? 1 : -1];

static inline uint64_t ktqi_rk_align_up(uint64_t v, uint64_t a) {
    return (v + a - 1u) / a * a;
}

static inline uint64_t ktqi_rk_rec_bytes(int64_t rows, int64_t cols, int m) {
    return (uint64_t)(rows / 16) * (uint64_t)(cols / 16) * (uint64_t)(m / 2) * 4u;
}

/* Compute exact padded 3D shape [m, max_W / 128, slice_bytes] for a chunk blob. */
static inline uint64_t ktqi_rk_padded_bytes(uint64_t total_bytes, int m, int max_W, int64_t* out_d2) {
    const uint64_t unit = (uint64_t)m * (uint64_t)(max_W / 128);
    const uint64_t aligned = ktqi_rk_align_up(total_bytes, KTQI_RK_ALIGN);
    const uint64_t padded = ktqi_rk_align_up(aligned, unit);
    if (out_d2) *out_d2 = (int64_t)(padded / unit);
    return padded;
}

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* KTQI_RAGGED_ABI_H */
