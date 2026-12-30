// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_plugin.h -- internal host/device entrypoints for libr4d_museglimmer (ABI 53). */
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
/* Full-context (window=0, causal=1) stock attn_paged gqa=16/gqa=8 priorities: below stock v2.13.0
 * chained R4D_PRIO_ATTN_DECODE (70). Because Radiance selects the first matching plugin in
 * plugin_order before comparing priority, yielding q_len <= 16 (both gqa=16 and gqa=8) to stock
 * libr4d under RADIANCE_HOME=/oot:/stock auto-load is enforced via explicit C_GE("q_len", 17)
 * constraints in r4d_rows.cpp. Windowed gqa=16/gqa=8 use R4D_PRIO_MUSE_ATTN (75) so gqa=8 avoids
 * stock unchained windowed kernels and gqa=16 upgrades stock scalar (q_len < 64) to WMMA. */
#define R4D_PRIO_MUSE_ATTN_GQA16_FULL 65
#define R4D_PRIO_MUSE_ATTN_GQA8       65

/* KFD topology check helper (also tested directly by libr4d_museglimmer_claim_test). */
int r4d_museglimmer_check_kfd_topology(const char* root);

/* Device launch entrypoints. */
int r4d_rad_muse_rope_table(const RadArgs* a, RadStream s);
int r4d_rad_muse_qk_norm_rope_kv(const RadArgs* a, RadStream s);
int r4d_rad_muse_sigmoid_mul(const RadArgs* a, RadStream s);
int r4d_rad_muse_post_norm_add(const RadArgs* a, RadStream s);
int r4d_rad_muse_sandwich_norm(const RadArgs* a, RadStream s);
int r4d_rad_muse_sandwich_norm_rot(const RadArgs* a, RadStream s);

int64_t r4d_rad_muse_attn_paged_gate_scratch(const RadArgs* a);
int r4d_rad_muse_attn_paged_gate_gqa16_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_gqa16_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_gqa8_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_gqa8_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_rot_gqa16_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_rot_gqa16_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_rot_gqa8_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_rot_gqa8_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_tree_gqa16_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_tree_gqa16_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_tree_gqa8_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_tree_gqa8_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_tree_rot_gqa16_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_tree_rot_gqa16_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_tree_rot_gqa8_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gate_tree_rot_gqa8_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_qrow_tree_gqa16_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_qrow_tree_gqa16_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_qrow_tree_gqa8_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_qrow_tree_gqa8_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gqa16_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gqa16_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gqa8_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gqa8_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gqa4_bf16(const RadArgs* a, RadStream s);
int r4d_rad_muse_attn_paged_gqa4_i8(const RadArgs* a, RadStream s);
int r4d_rad_muse_logit_softcap(const RadArgs* a, RadStream s);
int r4d_rad_muse_logits_gemm_softcap(const RadArgs* a, RadStream s);
int r4d_rad_muse_logit_rerank_bf16(const RadArgs* a, RadStream s);

int  r4d_rad_muse_ar_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
int  r4d_rad_muse_ar_host_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
void r4d_rad_muse_ar_fini(void* inst);
int  r4d_rad_muse_ar_post_norm_add(const RadArgs* a, RadStream s);
int  r4d_rad_muse_ar_sandwich_norm(const RadArgs* a, RadStream s);
int  r4d_rad_muse_ar_sandwich_norm_rot(const RadArgs* a, RadStream s);

/* Shape and layout hooks (pure host). */
int r4d_shape_muse_rope_table(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_qk_norm_rope_kv(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_sigmoid_mul(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_post_norm_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_sandwich_norm(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_sandwich_norm_rot(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_attn_paged_gate(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_attn_paged_gate_rot(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_attn_paged_gate_tree(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_attn_paged_gate_tree_rot(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_attn_qrow_tree(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_attn_paged(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_ar_post_norm_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_ar_sandwich_norm(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_ar_sandwich_norm_rot(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_logit_softcap(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_logits_gemm_softcap(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_logit_rerank_bf16(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_layout_muse_logit_rerank_bf16(const RadParam* p, int n_p, int operand,
                                      const RadEncoding* enc, const int* sel,
                                      const RadTensor* planes, int n_sel, RadLayout* out);
int r4d_layout_muse_attn_gate_rot(const RadParam* p, int n_p, int operand,
                                  const RadEncoding* enc, const int* sel,
                                  const RadTensor* planes, int n_sel, RadLayout* out);
int r4d_relayout_muse_attn_gate_rot(const RadParam* p, int n_p, int operand,
                                    const RadEncoding* enc, const int* sel,
                                    const RadTensor* planes, int n_sel,
                                    void* dst, int64_t dst_bytes);
int r4d_unrelayout_muse_attn_gate_rot(const RadParam* p, int n_p, int operand,
                                      const RadEncoding* enc, const int* sel,
                                      const void* src, int64_t src_bytes,
                                      const RadTensor* planes, int n_sel);
int r4d_layout_muse_attn_gate_tree_rot(const RadParam* p, int n_p, int operand,
                                       const RadEncoding* enc, const int* sel,
                                       const RadTensor* planes, int n_sel, RadLayout* out);
int r4d_relayout_muse_attn_gate_tree_rot(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* planes, int n_sel,
                                         void* dst, int64_t dst_bytes);
int r4d_unrelayout_muse_attn_gate_tree_rot(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const void* src, int64_t src_bytes,
                                           const RadTensor* planes, int n_sel);
int r4d_layout_muse_ar_sandwich_norm(const RadParam* p, int n_p, int operand,
                                     const RadEncoding* enc, const int* sel,
                                     const RadTensor* planes, int n_sel, RadLayout* out);
int r4d_layout_muse_ar_sandwich_norm_rot(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* planes, int n_sel, RadLayout* out);
int r4d_relayout_muse_ar_sandwich_norm_rot(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const RadTensor* planes, int n_sel,
                                           void* dst, int64_t dst_bytes);
int r4d_unrelayout_muse_ar_sandwich_norm_rot(const RadParam* p, int n_p, int operand,
                                             const RadEncoding* enc, const int* sel,
                                             const void* src, int64_t src_bytes,
                                             const RadTensor* planes, int n_sel);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* R4D_MUSEGLIMMER_PLUGIN_H */
