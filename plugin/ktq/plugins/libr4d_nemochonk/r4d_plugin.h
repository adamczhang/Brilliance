// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_plugin.h -- declarations shared between libr4d_nemochonk host and HIP units (ABI 52). */
#ifndef R4D_NEMOCHONK_PLUGIN_H
#define R4D_NEMOCHONK_PLUGIN_H

#include "r4d_args.h"
#include <stddef.h>
#include <stdint.h>

enum {
    /* Outranks stock libr4d R4D_PRIO_ONLY / attention rows cleanly when loaded. */
    R4D_PRIO_NEMOCHONK = 250,
};

#ifdef __cplusplus
extern "C" {
#endif

/* Phase 3A: RDNA 4 prefill accelerators (M >= 65; M <= 64 stays on stock chained libr4d). */
int r4d_rad_nemo_gemm_nt_f32_wmma(const RadArgs* a, RadStream s);
int r4d_shape_nemo_gemm_nt_f32(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int r4d_rad_nemo_mqa_sparse_pair_h256(const RadArgs* a, RadStream s);
int r4d_shape_nemo_mqa_sparse_h256(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Phase 3B: Level-2 chained NemoChonk fused decode/prefill kernels. */
int r4d_rad_nemo_gdp_post_had_quant_i8g(const RadArgs* a, RadStream s);
int r4d_shape_nemo_gdp_post_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int r4d_rad_nemo_relu2_clamped_had_quant_i8g(const RadArgs* a, RadStream s);
int r4d_shape_nemo_relu2_clamped_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int r4d_rad_nemo_relu2_clamped_quant_fp8(const RadArgs* a, RadStream s);
int r4d_shape_nemo_relu2_clamped_quant_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int r4d_rad_nemo_wres_read_norm_had_quant_i8g(const RadArgs* a, RadStream s);
int r4d_shape_nemo_wres_read_norm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int r4d_rad_nemo_wres_read2_norm_had_quant_i8g(const RadArgs* a, RadStream s);
int r4d_shape_nemo_wres_read2_norm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int  r4d_rad_nemo_ar_wres_write_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
int  r4d_rad_nemo_ar_wres_write_host_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
void r4d_rad_nemo_ar_wres_write_fini(void* inst);
int  r4d_rad_nemo_ar_wres_write(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_ar_wres_write(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_ar_wres_write_read_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_ar_wres_write_read_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_ar_wres_write_read2_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_ar_wres_write_read2_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_ar_wres_write_readout_rmsnorm(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_ar_wres_write_readout_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_ar_moe_gather_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_ar_moe_gather_rmsnorm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Phase 4 Wave 1: Chained SDSA Lightning Indexer fusions & exact short-context dense bypass. */
int  r4d_rad_nemo_sdsa_dense_slots(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_sdsa_dense_slots(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_sdsa_idx_k_store_gate(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_sdsa_idx_k_store_gate(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_layernorm_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_layernorm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_sdsa_dense_prep_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
void r4d_rad_nemo_sdsa_dense_prep_fini(void* inst);
int  r4d_rad_nemo_sdsa_dense_prep(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_sdsa_dense_prep(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Phase 4 Wave 2: Persistent chained direct-dot MXFP4 MoE decode kernels. */
int  r4d_rad_nemo_moe_mxfp4_up_relu2_fp8(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_moe_mxfp4_up_relu2_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_moe_mxfp4_down_decode(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_moe_mxfp4_down_decode(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int  r4d_rad_nemo_router_sigmoid_gemm_topk_scatter_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
void r4d_rad_nemo_router_sigmoid_gemm_topk_scatter_fini(void* inst);
int  r4d_rad_nemo_router_sigmoid_gemm_topk_scatter(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_router_sigmoid_gemm_topk_scatter(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int  r4d_rad_nemo_gdp_update_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
void r4d_rad_nemo_gdp_update_fini(void* inst);
int  r4d_rad_nemo_gdp_update_rsplit(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_gdp_update(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Phase 3C: Chained layernorm (SDSA indexer) and MTP shortlist ID remap. */
int  r4d_rad_nemo_layernorm_bf16(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_layernorm_bf16(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int  r4d_rad_nemo_draft_ids_remap(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_draft_ids_remap(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int  r4d_rad_nemo_ple_conv_w4_bf16(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_ple_conv_w4_bf16(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int  r4d_rad_nemo_mtp_enorm_hnorm_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_mtp_enorm_hnorm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int  r4d_rad_nemo_mtp_join_dual_norm_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_mtp_join_dual_norm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_rmsnorm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Phase 4 Wave 4c & Round 5: Chained TP2 collective MTP AR + junction fusions (reuses NemoArInst). */
int  r4d_rad_nemo_mtp_ar_enorm_hnorm_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_rad_nemo_mtp_ar_x0_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_mtp_ar_x0_rmsnorm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_mtp_ar_join_dual_norm_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_rad_nemo_mtp_ar_add2_rmsnorm_quant_i8(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_mtp_ar_add2_rmsnorm_quant_i8(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Upstream StillDeadcode/radiance PR #1455 & #1456 ports (C_Tamas). */
int  r4d_rad_nemo_verify_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_verify_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_dsp8_merge(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_dsp8_merge(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_proposal_wave(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_proposal_wave(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* KFD gfx12 topology gate. */
int r4d_nemochonk_check_kfd_topology(const char* root);

#ifdef __cplusplus
}
#endif

#endif /* R4D_NEMOCHONK_PLUGIN_H */
