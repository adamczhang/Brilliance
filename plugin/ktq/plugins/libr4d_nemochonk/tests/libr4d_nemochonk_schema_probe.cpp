// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_nemochonk_schema_probe.cpp: Host launch stubs for the rad-schemas CI check (HIP=OFF). */
#include "r4d_plugin.h"

extern "C" {
int r4d_rad_nemo_gemm_nt_f32_wmma(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_mqa_sparse_pair_h256(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_gdp_post_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_relu2_clamped_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_relu2_clamped_quant_fp8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_wres_read_norm_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_wres_read2_norm_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_wres_write_read_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_wres_write_read2_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_wres_write_readout_rmsnorm(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_wres_write_init(const RadParam*, int, int, int, void**) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_wres_write_host_init(const RadParam*, int, int, int, void**) { return RAD_E_UNSUPPORTED; }
void r4d_rad_nemo_ar_wres_write_fini(void*) {}
int r4d_rad_nemo_ar_wres_write(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_wres_write_read_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_wres_write_read2_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_wres_write_readout_rmsnorm(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_moe_gather_rmsnorm_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_rmsnorm_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_wres_write_read_moe_gather_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_sdsa_tp2_q_exchange(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_sdsa_tp2_o_exchange_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_sdsa_dense_slots(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_sdsa_idx_k_store_gate(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_layernorm_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_sdsa_dense_prep_init(const RadParam*, int, int, int, void**) { return RAD_E_UNSUPPORTED; }
void r4d_rad_nemo_sdsa_dense_prep_fini(void*) {}
int r4d_rad_nemo_sdsa_dense_prep(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_moe_mxfp4_up_relu2_fp8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_moe_mxfp4_down_decode(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_router_sigmoid_gemm_topk_scatter_init(const RadParam*, int, int, int, void**) { return RAD_E_UNSUPPORTED; }
void r4d_rad_nemo_router_sigmoid_gemm_topk_scatter_fini(void*) {}
int r4d_rad_nemo_router_sigmoid_gemm_topk_scatter(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_gdp_update_init(const RadParam*, int, int, int, void**) { return RAD_E_UNSUPPORTED; }
void r4d_rad_nemo_gdp_update_fini(void*) {}
int r4d_rad_nemo_gdp_update_rsplit(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_gdp_chunk(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int64_t r4d_rad_nemo_gdp_chunk_scratch(const RadArgs*) { return 0; }
int r4d_rad_nemo_layernorm_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_draft_ids_remap(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ple_conv_w4_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_mtp_enorm_hnorm_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_mtp_join_dual_norm_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_rmsnorm_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_mtp_ar_enorm_hnorm_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_mtp_ar_x0_rmsnorm_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_mtp_ar_join_dual_norm_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_mtp_ar_add2_rmsnorm_quant_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_verify_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_dsp8_merge(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_proposal_wave(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_gemm_i8a8_kpar2(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_init(const RadParam*, int, int, int, void**) { return RAD_E_UNSUPPORTED; }
void r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_fini(void*) {}
int64_t r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_scratch(const RadArgs*) { return 0; }
int r4d_rad_nemo_gemm_i8a8_relu2_had_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_nemo_ar_wht6_access(void*, struct NemoArWht6Handles*) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_wres_write_read_wht6_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_wres_write_read2_wht6_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_wres_write_readout_wht6_rmsnorm(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_rmsnorm_had_quant_wht6_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_dsa_token_score_h4(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_dsa_token_score_h8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_dsa_token_score_fast(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_gdp_clamp_a(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_router_sigmoid_topk(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_router_sigmoid_topk_scatter(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_nrank_init(const RadParam*, int, int, int, void**) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_nrank_host_init(const RadParam*, int, int, int, void**) { return RAD_E_UNSUPPORTED; }
void r4d_rad_nemo_ar_nrank_fini(void*) {}
int r4d_nemo_ar_nrank_wht6_access(void*, struct NemoArNrankWht6Handles*) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_nrank_wres_write(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_nrank_wres_write_read_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_nrank_wres_write_read2_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_nrank_wres_write_readout_rmsnorm(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_nrank_moe_gather_rmsnorm_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_nrank_wres_write_read_moe_gather_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_sdsa_tp_q_exchange(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_sdsa_tp_o_exchange_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_mtp_ar_nrank_enorm_hnorm_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_mtp_ar_nrank_join_norm_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_mtp_ar_nrank_join_dual_norm_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_mtp_ar_nrank_add2_rmsnorm_quant_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_nrank_wres_write_read_wht6_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_nrank_wres_write_read2_wht6_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_nrank_wres_write_readout_wht6_rmsnorm(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_mtp_join_norm_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_nrank_rmsnorm_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_nemo_ar_nrank_rmsnorm_had_quant_wht6_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
}
