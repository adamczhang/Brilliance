// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 C_Tamas
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_plugin.h: Shared declarations for libr4d_nemochonk host and HIP units (ABI 53). */
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
#ifndef R4D_NEMOCHONK_PLUGIN_H
#define R4D_NEMOCHONK_PLUGIN_H

#include "r4d_args.h"
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

enum {
    /* Priority outranks stock libr4d R4D_PRIO_ONLY and attention rows when loaded. */
    R4D_PRIO_NEMOCHONK = 250,
};

#ifdef __cplusplus
extern "C" {
#endif

/* Prefill accelerators for M >= 65 (M <= 64 stays on stock chained libr4d). */
int r4d_rad_nemo_gemm_nt_f32_wmma(const RadArgs* a, RadStream s);
int r4d_shape_nemo_gemm_nt_f32(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int r4d_rad_nemo_mqa_sparse_pair_h256(const RadArgs* a, RadStream s);
int r4d_shape_nemo_mqa_sparse_h256(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_nemo_mqa_sparse_stock_h256(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Level-2 chained NemoChonk fused decode and prefill kernels. */
int r4d_rad_nemo_gdp_post_had_quant_i8g(const RadArgs* a, RadStream s);
int r4d_shape_nemo_gdp_post_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int r4d_rad_nemo_relu2_clamped_had_quant_i8g(const RadArgs* a, RadStream s);
int r4d_shape_nemo_relu2_clamped_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int r4d_rad_nemo_wres_read_norm_had_quant_i8g(const RadArgs* a, RadStream s);
int r4d_shape_nemo_wres_read_norm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int r4d_rad_nemo_wres_read2_norm_had_quant_i8g(const RadArgs* a, RadStream s);
int r4d_shape_nemo_wres_read2_norm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int r4d_rad_nemo_wres_write_read_i8g(const RadArgs* a, RadStream s);
int r4d_rad_nemo_wres_write_read2_i8g(const RadArgs* a, RadStream s);
int r4d_rad_nemo_wres_write_readout_rmsnorm(const RadArgs* a, RadStream s);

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
int  r4d_rad_nemo_ar_wres_write_read_moe_gather_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_ar_wres_write_read_moe_gather_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_ar_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s);

/* Shared NemoArInst accessor for WHT6 prefill wide-residual collectives. */
struct NemoArWht6Handles {
    void*         peer_scratch;
    const void*   my_scratch;
    void*         loc_pack;
    unsigned int* peer_flags;
    unsigned int* my_flags;
    unsigned int* seq_ctrs;
    int64_t          stage;
    int64_t          max_numel;
    int64_t          slot_bytes;
    int64_t          scale_off_bytes;
    int           max_blocks;
    int           host;
};
int  r4d_nemo_ar_wht6_access(void* inst, struct NemoArWht6Handles* out);
int  r4d_rad_nemo_ar_wres_write_read_wht6_i8g(const RadArgs* a, RadStream s);
int  r4d_rad_nemo_ar_wres_write_read2_wht6_i8g(const RadArgs* a, RadStream s);
int  r4d_rad_nemo_ar_wres_write_readout_wht6_rmsnorm(const RadArgs* a, RadStream s);
int  r4d_rad_nemo_ar_rmsnorm_had_quant_wht6_i8g(const RadArgs* a, RadStream s);

/* Prefill override for dsa_token_score (h=4, 8-wave). */
int  r4d_rad_nemo_dsa_token_score_h4(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_dsa_token_score(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_sdsa_tp2_q_exchange(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_sdsa_tp2_q_exchange(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_sdsa_tp2_o_exchange_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_sdsa_tp2_o_exchange_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Chained SDSA Lightning Indexer fusions and exact short-context dense bypass. */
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
int  r4d_rad_nemo_sdsa_sparse_prep(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_sdsa_sparse_prep(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Persistent chained direct-dot MXFP4 MoE decode kernels. */
int  r4d_rad_nemo_moe_mxfp4_up_relu2_fp8(const RadArgs* a, RadStream s);
int64_t r4d_scratch_nemo_moe_mxfp4_up_relu2_fp8(const RadArgs* a);
int  r4d_shape_nemo_moe_mxfp4_up_relu2_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_moe_mxfp4_down_decode(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_moe_mxfp4_down_decode(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int  r4d_rad_nemo_router_sigmoid_gemm_topk_scatter_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
void r4d_rad_nemo_router_sigmoid_gemm_topk_scatter_fini(void* inst);
int  r4d_rad_nemo_router_sigmoid_gemm_topk_scatter(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_router_sigmoid_gemm_topk_scatter(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int     r4d_rad_nemo_gdp_update_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
void    r4d_rad_nemo_gdp_update_fini(void* inst);
int     r4d_rad_nemo_gdp_update_rsplit(const RadArgs* a, RadStream s);
int     r4d_shape_nemo_gdp_update(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     r4d_rad_nemo_gdp_chunk(const RadArgs* a, RadStream s);
int64_t r4d_rad_nemo_gdp_chunk_scratch(const RadArgs* a);
int     r4d_shape_nemo_gdp_chunk(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Chained LayerNorm (SDSA indexer) and MTP shortlist ID remap. */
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

/* Chained TP2 collective MTP AR and junction fusions (reuse NemoArInst). */
int  r4d_rad_nemo_mtp_ar_enorm_hnorm_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_rad_nemo_mtp_ar_join_dual_norm_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_rad_nemo_mtp_ar_add2_rmsnorm_quant_i8(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_mtp_ar_add2_rmsnorm_quant_i8(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Upstream StillDeadcode/radiance PR #1455 port (C_Tamas). */
int  r4d_rad_nemo_verify_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_verify_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

static inline int r4d_nemo_i8_chain_unbounded(void) {
    const char* e = getenv("RADIANCE_CHAIN_UNBOUNDED");
    return !(e && e[0] == '0' && !e[1]);
}

/* Chained paired K-parallel i8a8h (g=128) and IQ8R (g=256) decode GEMMs. */
static inline int r4d_nemo_i8_kpar2_pick_ex(long long N, long long K, long long group,
                                            int allow_ext, int allow_iq8r, int blocks_pref,
                                            int* out_np, int* out_kw, int* out_grid) {
    if (group != 128 && group != 256) return 0;
    const int unbounded = r4d_nemo_i8_chain_unbounded();
    const int pref = (blocks_pref == 64 || blocks_pref == 128)
        ? blocks_pref
        : ((N >= 2048) ? 128 : 64);

    if (group == 128 && N == 3072 && (K == 384 || K == 768)) {
        const long long ngrp = K / 128;
        const int grid = (pref == 64) ? 64 : 128;
        const int kw   = (grid == 64 && (ngrp % 6) == 0) ? 6 : 3;
        if (out_np)   *out_np   = 1;
        if (out_kw)   *out_kw   = kw;
        if (out_grid) *out_grid = grid;
        return 1;
    }

    if (group == 128 && !allow_ext) return 0;
    if (group == 256 && !allow_iq8r) return 0;

    /* Clamp grid to N / 16 so narrow shapes (512, 768, 896) launch zero idle blocks. */
    if (N == 512 || N == 768 || N == 896) {
        const long long kmin = (group == 128) ? 384 : 1024;
        if (K < kmin || K > 12288 || (K % group) != 0) return 0;
        const long long ngrp = K / group;
        const int grid = (int)(N / 16);
        const int kw = (ngrp == 22) ? 4 : (((ngrp % 6) == 0) ? 6 : (((ngrp % 4) == 0) ? 4 : 3));
        if ((!unbounded && grid * kw > 384) || ngrp < (long long)kw) return 0;
        if (out_np)   *out_np   = 1;
        if (out_kw)   *out_kw   = kw;
        if (out_grid) *out_grid = grid;
        return 1;
    }

    if (K < 1024 || K > 12288 || (K % group) != 0) return 0;

    int np = 0;
    if (N >= 2048 && N <= 3072 && (N % 32) == 0)        np = 1;
    else if (N >= 3104 && N <= 4064 && (N % 32) == 0)   np = 1;
    else if (N >= 4096 && N <= 6144 && (N % 32) == 0)   np = 2;
    else if (N >= 6176 && N <= 9216 && (N % 32) == 0)   np = 3;
    else if (N >= 9248 && N <= 12288 && (N % 32) == 0)  np = 4;
    else return 0;

    const long long ngrp = K / group;
    /* Use exact paired grid = N / 32 when clean (2048..4096, 64..128 blocks, zero remainder). */
    int grid = (blocks_pref == 0 && N <= 4096 && (N % 32) == 0)
        ? (int)(N / 32)
        : ((pref == 64) ? 64 : 128);
    if (grid > (int)(N / 16)) grid = (int)(N / 16);
    const int kw = (ngrp == 22)
        ? 4
        : ((grid > 64)
               ? (((ngrp % 4) == 0 && (unbounded || grid * 4 <= 384)) ? 4 : 3)
               : (((ngrp % 6) == 0) ? 6 : (((ngrp % 4) == 0) ? 4 : 3)));
    if (!unbounded && grid * kw > 384 && grid > 64 && 64 * kw <= 384) grid = 64;
    if ((!unbounded && grid * kw > 384) || ngrp < (long long)kw) return 0;
    if (out_np)   *out_np   = np;
    if (out_kw)   *out_kw   = kw;
    if (out_grid) *out_grid = grid;
    return 1;
}

static inline int r4d_nemo_i8_kpar2_pick(long long N, long long K, int allow_ext,
                                         int* out_np, int* out_kw, int* out_grid) {
    return r4d_nemo_i8_kpar2_pick_ex(N, K, 128, allow_ext, 0, 0, out_np, out_kw, out_grid);
}
int     r4d_rad_nemo_gemm_i8a8_kpar2(const RadArgs* a, RadStream s);
int     r4d_shape_nemo_gemm_i8a8_kpar2(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     r4d_rad_nemo_gemm_i8a8_prefill(const RadArgs* a, RadStream s);
int     r4d_shape_nemo_gemm_i8a8_prefill(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_init(const RadParam* p, int n_p, int rank,
                                                  int world_size, void** out_inst);
void    r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_fini(void* inst);
int64_t r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_scratch(const RadArgs* a);
int     r4d_rad_nemo_gemm_i8a8_relu2_had_i8g(const RadArgs* a, RadStream s);
int     r4d_shape_nemo_gemm_i8a8_relu2_had_i8g(const RadParam* p, int n_p, int operand,
                                               RadOpdDesc* out);
int  r4d_layout_nemo_i8h_block(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                               const int* sel, const RadTensor* pl, int n, RadLayout* out);
int  r4d_relayout_nemo_i8h_block(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                 const int* sel, const RadTensor* pl, int n, void* dst,
                                 int64_t dst_bytes);
int  r4d_unrelayout_nemo_i8h_block(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                   const int* sel, const void* src, int64_t src_bytes,
                                   const RadTensor* pl, int n);

/* KFD gfx12 topology gate. */
int r4d_nemochonk_check_kfd_topology(const char* root);

/* Flash-422B shape descriptors for new compute, N-rank collective, and sequential MTP ops. */
int r4d_shape_nemo_router_sigmoid_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_nemo_router_sigmoid_topk_scatter(const RadParam* p, int n_p, int operand,
                                               RadOpdDesc* out);
int r4d_shape_nemo_sdsa_tp_q_exchange(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_nemo_sdsa_tp_o_exchange_i8g(const RadParam* p, int n_p, int operand,
                                          RadOpdDesc* out);
int r4d_shape_nemo_mtp_join_norm_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                               RadOpdDesc* out);
int r4d_shape_nemo_ar_rmsnorm_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                            RadOpdDesc* out);

/* TP4/TP8 fused ar_rmsnorm_had_quant_i8g (wire=0 exact / wire=6 WHT6, n in {768, 1536}, overlap=0/1). */
int r4d_rad_nemo_ar_nrank_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s);
int r4d_rad_nemo_ar_nrank_rmsnorm_had_quant_wht6_i8g(const RadArgs* a, RadStream s);

#ifdef __cplusplus
}
#endif

#include "r4d_flash_nrank_decl.h"
#include "r4d_flash_compute_decl.h"

#endif /* R4D_NEMOCHONK_PLUGIN_H */
