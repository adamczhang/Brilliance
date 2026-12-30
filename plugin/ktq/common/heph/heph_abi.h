/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Hero422 */
/* heph_abi.h -- the routed expert ops of kernels/ktqi_heph.so, for the architecture plugins that issue them. The record: heph_record.h.
 *
 * Activations, routing and outputs are the native MXFP4 path's: `sorted` / `offset` as moe_scatter writes them, activations E4M3 under one power-of-two f32 scale a 32 columns, the up op's
 * clamped relu^2 fused, the down op's sums bf16. So an op here takes the place of moe_mxfp4_up_relu2_fp8 / moe_gemm_q_relu2_fp8 and moe_mxfp4_down_decode / moe_gemm_q with nothing else changed.
 *
 * Every row of `q` / `scale` and `y` in [0, M top_k) is written: rows of slots without an expert here (past offset[n_expert], or sorted < 0) are zero (q 0, scale 1, y 0).
 *
 * Experts of one launch sit in HEPH_TABLES tables of one rate each, contiguous in the scatter's order: of n_expert experts table t holds the next n_expert / HEPH_TABLES, one more for
 * t < n_expert % HEPH_TABLES (heph_table_at; it is how the core divides an op's weights over its table operands, all of which count). A table is two weight tables, its experts' `labels`
 * planes and their `exps` planes. Tables may share a rate; a layer of one rate has eight tables of it.
 *
 *   moe_heph_up_relu2_fp8   x, a, a_scale, sorted, offset, labels, exps, labels.1, exps.1, .. labels.7, exps.7 -> q, scale
 *       weights [N, K] (N outputs, K = 768). To HEPH_X_ROWS rows it reads x (bf16 [M, K]) and quantises it itself; above, the pair a (E4M3 [M, K]) + a_scale (f32 [M, K / 32]). The other is RAD_NONE.
 *   moe_heph_down           a, a_scale, sorted, offset, labels, exps, labels.1, .. exps.7 -> y
 *       weights [N, K], K = 1024, 2048 or 4096 (HEPH_DOWN_K); a [M top_k, K] in sorted order
 *       `exps` of K = 1024: a rank's piece of a wider weight may be given as the whole segment of 2048 columns it lies in, heph_exp_bytes(2048) a row, with `col` (0 or 1024) the piece's first column
 *       in that segment. The op's layout hook cuts the piece out as the weight loads (heph_exps_slice; a launch still gets the declared shape), so the kernel reads heph_exp_bytes(1024) a row either way
 *
 * M is the upper bound of the band of rows the core resolved, as for every op; a launch's rows are sorted's length / top_k, and HEPH_X_ROWS above is about those.
 * Parameters of both: M, N, K, n_expert, top_k, ring (rows a ring; raw tables ignore it), r4, r4_1, .. r4_7 (4 x the rate of each table, 16 = raw). Down: col, optional, 0. Up: limit, round as moe_mxfp4_up_relu2_fp8. */
#ifndef HEPH_ABI_H
#define HEPH_ABI_H
#define HEPH_OP_UP "moe_heph_up_relu2_fp8"
#define HEPH_OP_DOWN "moe_heph_down"
enum { HEPH_TABLES = 8, HEPH_X_ROWS = 64 };
enum { HEPH_UP_X, HEPH_UP_A, HEPH_UP_AS, HEPH_UP_SORTED, HEPH_UP_OFFSET, HEPH_UP_W0, HEPH_UP_Q = HEPH_UP_W0 + 2 * HEPH_TABLES, HEPH_UP_S, HEPH_UP_N };
enum { HEPH_DN_A, HEPH_DN_AS, HEPH_DN_SORTED, HEPH_DN_OFFSET, HEPH_DN_W0, HEPH_DN_Y = HEPH_DN_W0 + 2 * HEPH_TABLES, HEPH_DN_N };
/* the widths the up and down ops have kernels for, as a constraint's set and as a test */
#define HEPH_UP_KS "768 1536"
static inline int heph_up_k_ok(long long K) { return K == 768 || K == 1536; }
#define HEPH_DOWN_K "896 1024 1792 2048 3584 4096 7168"
static inline int heph_down_k_ok(long long K) {
    return K == 896 || K == 1024 || K == 1792 || K == 2048 || K == 3584 || K == 4096 || K == 7168;
}
/* the first expert of table t; t = HEPH_TABLES: n_expert */
static inline int heph_table_at(int n_expert, int t) { return t * (n_expert / HEPH_TABLES) + (t < n_expert % HEPH_TABLES ? t : n_expert % HEPH_TABLES); }
#endif
