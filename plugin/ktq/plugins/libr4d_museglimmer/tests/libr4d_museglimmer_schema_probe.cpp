// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_museglimmer_schema_probe.cpp -- host launch stubs for rad-schemas CI check (HIP=OFF). */
#include "r4d_args.h"
#include "r4d_plugin.h"

extern "C" {
int r4d_rad_muse_rope_table(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_qk_norm_rope_kv(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_sigmoid_mul(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_post_norm_add(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_sandwich_norm(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_sandwich_norm_rot(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }

int64_t r4d_rad_muse_attn_paged_gate_scratch(const RadArgs*) {
    const int64_t wpart = r4d_chain_unbounded() ? 128 : 48;
    return wpart * 128 * (128 + 4) * (int64_t)sizeof(float) +
           (int64_t)128 * 2 * (int64_t)sizeof(int);
}
int r4d_rad_muse_attn_paged_gate_gqa16_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gate_gqa16_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gate_gqa8_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gate_gqa8_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gate_rot_gqa16_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gate_rot_gqa16_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gate_rot_gqa8_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gate_rot_gqa8_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gate_tree_gqa16_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gate_tree_gqa16_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gate_tree_gqa8_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gate_tree_gqa8_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gate_tree_rot_gqa16_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gate_tree_rot_gqa16_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gate_tree_rot_gqa8_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gate_tree_rot_gqa8_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_qrow_tree_gqa16_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_qrow_tree_gqa16_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_qrow_tree_gqa8_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_qrow_tree_gqa8_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gqa16_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gqa16_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gqa8_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gqa8_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gqa4_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_attn_paged_gqa4_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }

int r4d_rad_muse_logit_softcap(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_logits_gemm_softcap(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_logit_rerank_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }

int r4d_rad_muse_ar_init(const RadParam*, int, int, int, void**) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_ar_host_init(const RadParam*, int, int, int, void**) { return RAD_E_UNSUPPORTED; }
void r4d_rad_muse_ar_fini(void*) {}
int r4d_rad_muse_ar_post_norm_add(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_ar_sandwich_norm(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_muse_ar_sandwich_norm_rot(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
}
