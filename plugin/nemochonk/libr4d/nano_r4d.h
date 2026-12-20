/* The launch shims in this DLL. The Windows build exports external symbols. */
#ifndef NANO_R4D_H
#define NANO_R4D_H

#include "rad_abi.h"

extern "C" {
int nano_r4d_gdp_update(const RadArgs*, RadStream);
int64_t nano_r4d_gdp_chunk_scratch(const RadArgs*);
int nano_r4d_gdp_chunk(const RadArgs*, RadStream);
int nano_r4d_relu2_clamped(const RadArgs*, RadStream);
int nano_r4d_wres_read(const RadArgs*, RadStream);
int nano_r4d_wres_write(const RadArgs*, RadStream);
int nano_r4d_dsa_token_score(const RadArgs*, RadStream);
int nano_r4d_dsa_token_score_h4(const RadArgs*, RadStream);
int nano_r4d_dsa_token_select_nemo(const RadArgs*, RadStream);
int64_t nano_r4d_dsa_token_select_nemo_scratch(const RadArgs*);
int nano_r4d_dsa_quant_pow2(const RadArgs*, RadStream);
int nano_r4d_kv_store_fp8ds(const RadArgs*, RadStream);
int nano_r4d_mqa_attn_sparse_h256(const RadArgs*, RadStream);
int64_t nano_r4d_mqa_attn_sparse_h256_scratch(const RadArgs*);
}

#endif
