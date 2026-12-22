// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_flash_compute_decl.h: Declarations and schema contracts for Flash-422B compute kernels
 * added in libr4d_nemochonk (Wave 2 Coder B). Include from r4d_plugin.h / r4d_rows.cpp /
 * r4d_shapes.cpp during integration. */
#ifndef R4D_NEMOCHONK_FLASH_COMPUTE_DECL_H
#define R4D_NEMOCHONK_FLASH_COMPUTE_DECL_H

#include "r4d_args.h"
#include "r4d_plugin.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1. In-place BF16 upper clamp of GDP decay logits `a` for bounded softplus decay.
 * Op schema: "nemo_gdp_clamp_a"
 *   Params:   M (int), heads (int), decay_lower_bound (f64, finite < 0), dtype (str "bf16")
 *   Operands: [0] a (INOUT bf16 [M, heads]), [1] A_log (WEIGHT f32 [heads]),
 *             [2] dt_bias (WEIGHT f32 [heads])
 *   Note:     Also add optional P_F64O("decay_lower_bound") to schema "nemo_gdp_update_rsplit". */
int r4d_rad_nemo_gdp_clamp_a(const RadArgs* a, RadStream s);

/* 2. Standalone chained 1-wave/row sigmoid router top-k (score- or logit-space bias).
 * Op schema: "nemo_router_sigmoid_topk"
 *   Params:   M (int), n_expert (int 1..512), top_k (int 1..32), norm (opt int, def 1),
 *             bias_logit (opt int 0|1, def 0), route_scale (f64), dtype (str "f32")
 *   Operands: [0] logits (IN f32 [M, n_expert]), [1] bias (WEIGHT f32 [n_expert]),
 *             [2] ids (OUT i32 [M, top_k]), [3] ew (OUT f32 [M, top_k]) */
int r4d_rad_nemo_router_sigmoid_topk(const RadArgs* a, RadStream s);

/* 3. Chained fused sigmoid router top-k + stable counting scatter (stock layout + bias_logit).
 * Op schema: "nemo_router_sigmoid_topk_scatter" (or stock name if bias_logit is optional).
 *   Params:   M (int, M*top_k <= 1024), n_expert (int 1..512), n_local (opt int, def n_expert),
 *             top_k (int 1..32), norm (opt int, def 1), route_scale (f64), dtype (str "f32"),
 *             expert_base (opt int, def 0), bias_logit (opt int 0|1, def 0),
 *             protect (opt str; non-empty returns RAD_E_UNSUPPORTED)
 *   Operands: [0] logits (IN f32 [M, n_expert]), [1] bias (WEIGHT f32 [n_expert]),
 *             [2] ids (OUT i32 [M, top_k]), [3] ew (OUT f32 [M, top_k]),
 *             [4] sorted (OUT i32 [M*top_k]), [5] eoff (OUT i32 [n_local+1]),
 *             [6] ecnt (OUT i32 [n_local]), [7] sgate (opt OUT bf16 [M, 1], filled 1.0),
 *             [8] inv (opt OUT i32 [M*top_k])
 *   Note:     Also add optional P_INTO("bias_logit") to "nemo_router_sigmoid_gemm_topk_scatter". */
int r4d_rad_nemo_router_sigmoid_topk_scatter(const RadArgs* a, RadStream s);

/* 4. Wide 8-wave FP8 WMMA prefill dsa_token_score for heads = 8 (Flash-422B, n = 128, M >= 65).
 * Same stock "dsa_token_score" schema as r4d_rad_nemo_dsa_token_score_h4, with C_EQ("heads", 8).
 * Index KV cache row stride remains 132 B (128 E4M3 + 4 f32 scale); idx_kw=136 is w.kw width. */
int r4d_rad_nemo_dsa_token_score_h8(const RadArgs* a, RadStream s);
int r4d_rad_nemo_dsa_token_score_fast(const RadArgs* a, RadStream s);

/* 5. Flash-422B extended kpar2 picker (superset of r4d_nemo_i8_kpar2_pick_ex in r4d_plugin.h).
 * Coordinator integration guide for r4d_plugin.h & r4d_rows.cpp:
 *   - Fold this logic into r4d_nemo_i8_kpar2_pick_ex (keep group==128 N==3072 unchanged).
 *   - Add r4d_rows.cpp rows for:
 *     * group=128, N=5632, K in {384, 640, 896}, M 1..32 (K in {384, 640}) or M 1..8 (K=896)
 *     * group in {128, 256}, N in {896, 1024, 1536, 1792}, K 1024..12288 (% group), M 1..8
 *       (and group=128 K 384..896 % 128 when K/128 >= 3)
 *     * group in {128, 256}, N in [2048..12288] (% 32 for 2048..4064, % 64 for 4096..9216,
 *       % 128 for 9344..12288), K 1024..12288 (% group), M 1..8 (closes [3104..4064] hole and
 *       relaxes p3 from % 96 to % 64 to cover N=6400 and N=7680).
 *     * gemm_nt_q_relu2_had_i8g: add K=5632, N in {896, 1792, 2816, 5632} (g=128 for all 4;
 *       g=256 for {1792, 2816, 5632}; N=5632 g=128 uses 0 B scratch!).
 *     * layernorm_had_quant_i8g: add n=5632 (group in {128, 256}).
 *     * moe_mxfp4_up_relu2_fp8: raise K max constraint from 1024 to 1536 (M 1..32). */
static inline int r4d_nemo_i8_kpar2_pick_flash(long long N, long long K, long long group,
                                               int allow_ext, int allow_iq8r, int blocks_pref,
                                               int* out_np, int* out_kw, int* out_grid) {
    if (r4d_nemo_i8_kpar2_pick_ex(N, K, group, allow_ext, allow_iq8r, blocks_pref,
                                  out_np, out_kw, out_grid))
        return 1;
    if (group != 128 && group != 256) return 0;
    const int pref = (blocks_pref == 64 || blocks_pref == 128)
        ? blocks_pref
        : ((N >= 2048) ? 128 : 64);

    if (group == 128 && N == 5632 && (K == 384 || K == 640 || K == 896)) {
        const long long ngrp = K / 128;
        const int grid = (pref == 64) ? 64 : 128;
        const int kw   = (grid == 64 && (ngrp % 6) == 0) ? 6 : 3;
        if (grid * kw > 384 || ngrp < (long long)kw) return 0;
        if (out_np)   *out_np   = 2;
        if (out_kw)   *out_kw   = kw;
        if (out_grid) *out_grid = grid;
        return 1;
    }

    if (group == 128 && !allow_ext) return 0;
    if (group == 256 && !allow_iq8r) return 0;

    if (N == 896 || N == 1024 || N == 1536 || N == 1792) {
        const long long kmin = (group == 128) ? 384 : 1024;
        if (K < kmin || K > 12288 || (K % group) != 0) return 0;
        const long long ngrp = K / group;
        const int grid = 64;
        const int kw = (ngrp == 22) ? 2 : (((ngrp % 6) == 0) ? 6 : (((ngrp % 4) == 0) ? 4 : 3));
        if (grid * kw > 384 || ngrp < (long long)kw) return 0;
        if (out_np)   *out_np   = 1;
        if (out_kw)   *out_kw   = kw;
        if (out_grid) *out_grid = grid;
        return 1;
    }

    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* R4D_NEMOCHONK_FLASH_COMPUTE_DECL_H */
