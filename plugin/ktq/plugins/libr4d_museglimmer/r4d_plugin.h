// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_plugin.h -- internal host/device entrypoints for libr4d_museglimmer (ABI 52). */
#ifndef R4D_MUSEGLIMMER_PLUGIN_H
#define R4D_MUSEGLIMMER_PLUGIN_H

#include "rad_abi.h"
#include "rad_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Priority above stock libr4d (500) and libgeneric (100) for Muse-specific ops. */
#define R4D_PRIO_MUSEGLIMMER 600
/* Priority just above stock libr4d R4D_PRIO_ATTN_DECODE (70) for chained stock-op overrides. */
#define R4D_PRIO_MUSE_ATTN            75
/* Full-context (window=0) stock attn_paged gqa=16 priority: matches R4D_PRIO_MUSE_ATTN on
 * v2.11.0; lower below stock R4D_PRIO_ATTN_DECODE (70) in one line for bump-time A/B against
 * upstream full-context gqa=16 decode without touching window >= 1 rows. */
#define R4D_PRIO_MUSE_ATTN_GQA16_FULL R4D_PRIO_MUSE_ATTN
/* Below stock R4D_PRIO_ATTN_DECODE (70), above R4D_PRIO_ATTN_PREFILL (60) and WINDOW (50):
 * serves TP4 verify q_len 9..32 without overriding tuned stock gqa=8 q_len <= 8 decode. */
#define R4D_PRIO_MUSE_ATTN_GQA8       65

/* KFD topology check helper (also tested directly by libr4d_museglimmer_claim_test). */
int r4d_museglimmer_check_kfd_topology(const char* root);

/* Device launch entrypoints. */
int r4d_rad_muse_rope_table(const RadArgs* a, RadStream s);
int r4d_rad_muse_qk_norm_rope_kv(const RadArgs* a, RadStream s);
int r4d_rad_muse_sigmoid_mul(const RadArgs* a, RadStream s);
int r4d_rad_muse_post_norm_add(const RadArgs* a, RadStream s);
int r4d_rad_muse_sandwich_norm(const RadArgs* a, RadStream s);

int64_t r4d_rad_muse_attn_paged_gate_scratch(const RadArgs* a);
int r4d_rad_muse_attn_paged_gate_gqa16_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_gqa16_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_gqa8_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_gqa8_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_tree_gqa16_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_tree_gqa16_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_tree_gqa8_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_tree_gqa8_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_qrow_tree_gqa16_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_qrow_tree_gqa16_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_qrow_tree_gqa8_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_qrow_tree_gqa8_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gqa16_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gqa16_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gqa8_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gqa8_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_logit_softcap(const RadArgs* a, RadStream s);
int r4d_rad_muse_logits_gemm_softcap(const RadArgs* a, RadStream s);
int r4d_rad_muse_logit_rerank_bf16(const RadArgs* a, RadStream s);

int  r4d_rad_muse_ar_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
int  r4d_rad_muse_ar_host_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
void r4d_rad_muse_ar_fini(void* inst);
int  r4d_rad_muse_ar_post_norm_add(const RadArgs* a, RadStream s);
int  r4d_rad_muse_ar_sandwich_norm(const RadArgs* a, RadStream s);

/* Shape hooks (pure host). */
int r4d_shape_muse_rope_table(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_qk_norm_rope_kv(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_sigmoid_mul(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_post_norm_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_sandwich_norm(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_attn_paged_gate(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_attn_paged_gate_tree(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_attn_qrow_tree(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_attn_paged(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_ar_post_norm_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_ar_sandwich_norm(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_logit_softcap(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_logits_gemm_softcap(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_logit_rerank_bf16(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_layout_muse_logit_rerank_bf16(const RadParam* p, int n_p, int operand,
                                      const RadEncoding* enc, const int* sel,
                                      const RadTensor* planes, int n_sel, RadLayout* out);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* R4D_MUSEGLIMMER_PLUGIN_H */
