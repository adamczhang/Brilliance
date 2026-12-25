// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_hy4flash_schema_probe.cpp -- host launch stubs for rad-schemas CI check (HIP=OFF). */
#include "r4d_plugin.h"

extern "C" {
int     r4d_rad_dsa_score(const RadArgs*, RadStream)                    { return RAD_E_UNSUPPORTED; }
int     r4d_rad_dsa_query_i8(const RadArgs*, RadStream)                 { return RAD_E_UNSUPPORTED; }
int     r4d_rad_kv_store_i8(const RadArgs*, RadStream)                  { return RAD_E_UNSUPPORTED; }
int     r4d_rad_kv_store_streamed(const RadArgs*, RadStream)            { return RAD_E_UNSUPPORTED; }
int     r4d_rad_qsa_select(const RadArgs*, RadStream)                   { return RAD_E_UNSUPPORTED; }
int     r4d_rad_mla_row_norm_rope_store(const RadArgs*, RadStream)      { return RAD_E_UNSUPPORTED; }
int     r4d_rad_moe_gather_inv_i8g(const RadArgs*, RadStream)           { return RAD_E_UNSUPPORTED; }
int     r4d_rad_cast_rowtopk(const RadArgs*, RadStream)                 { return RAD_E_UNSUPPORTED; }
int64_t r4d_rad_rowtopk_scratch(const RadArgs*)                         { return 0; }
int     r4d_rad_dequant_fp8(const RadArgs*, RadStream)                  { return RAD_E_UNSUPPORTED; }
int     r4d_rad_quant_act_fp8_grp(const RadArgs*, RadStream)            { return RAD_E_UNSUPPORTED; }
int     r4d_rad_had_quant_act_fp8(const RadArgs*, RadStream)            { return RAD_E_UNSUPPORTED; }
int     r4d_rad_ar_ln_init(const RadParam*, int, int, int, void**)      { return RAD_E_UNSUPPORTED; }
int     r4d_rad_ar_ln_host_init(const RadParam*, int, int, int, void**) { return RAD_E_UNSUPPORTED; }
void    r4d_rad_ar_fini(void*)                                          {}
int     r4d_rad_ar_rmsnorm_ihc_junction(const RadArgs*, RadStream)      { return RAD_E_UNSUPPORTED; }
}
