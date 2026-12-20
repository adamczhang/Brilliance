/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ. */
/* ktqi.h -- what ktqi's host files share. The ktqi kernel library serves `ktqi_dense` (include/ktqi_abi.h):
 * KTQ's weights at any rate in 1/8 steps, mad, on gfx1201 (the dense GEMM kernel with the decode a rate
 * policy, ktqi_nt.hip.h). Containers of the older `ktq` format have no importer in this tree, so they never reach
 * it. */
#ifndef KTQI_H
#define KTQI_H

#include "ktqi_abi.h"

#if KTQI_IFACE_VERSION != 10
#error "ktqi is written against KTQI_IFACE_VERSION 10 (include/ktqi_abi.h: sandwich norm post/scale, row spans, int8_verify, 129-row AQ threshold, 6-plane ktqi_actq, codebook mad)"
#endif
#if KTQI_DECODE_API_VERSION != 4 || KTQI_ENCODING_VERSION != 4
#error "ktqi is written against KTQI_DECODE_API_VERSION 4 and KTQI_ENCODING_VERSION 4"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* The stored record: tiles k-major (nt.c), [rows/16, row words] as the container's plane. Plugin-private dtypes:
 * KTQI_DT_TILES_R16 the same bytes of a weight whose rows are in R16 order (the encoding's /r16 row order), so the
 * launch writes output s at row ktqi_r16_row(s, N). */
enum { KTQI_DT_TILES = RAD_DT_PLUGIN_BASE + 0, KTQI_DT_TILES_R16 = RAD_DT_PLUGIN_BASE + 1 };

int     ktqi_nt_launch(const RadArgs* a, RadStream s);
int     ktqi_aq_launch(const RadArgs* a, RadStream s);                    /* ktqi_actq (AQ) */
int     ktqi_aq_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     ktqi_aq_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                        const RadTensor* planes, int n_planes, RadLayout* out);
int     ktqi_aq_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                          const RadTensor* planes, int n_planes, void* dst, int64_t dst_bytes);
int     ktqi_aq_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                            const void* src, int64_t src_bytes, const RadTensor* planes, int n_planes);
int64_t ktqi_nt_scratch(const RadArgs* a);
int     ktqi_nt_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                        const RadTensor* planes, int n_planes, RadLayout* out);
int     ktqi_nt_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                          const RadTensor* planes, int n_planes, void* dst, int64_t dst_bytes);
int     ktqi_nt_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                            const void* src, int64_t src_bytes, const RadTensor* planes, int n_planes);
int     ktqi_rerank_launch(const RadArgs* a, RadStream s);                 /* ktqi_rerank (rerank.c) */
int     ktqi_rerank_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
void    ktqi_rows_to_tiles(const uint32_t* rec, int64_t rows, int64_t cols, int m, uint32_t* out);
void    ktqi_tiles_to_rows(const uint32_t* tiles, int64_t rows, int64_t cols, int m, uint32_t* out);
int     ktqi_check_kfd_topology(const char* root);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* KTQI_H */
