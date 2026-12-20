// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_plugin.h -- internal host/device entrypoints for libr4d_museglimmer (ABI 51). */
#ifndef R4D_MUSEGLIMMER_PLUGIN_H
#define R4D_MUSEGLIMMER_PLUGIN_H

#include "rad_abi.h"
#include "rad_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Priority above stock libr4d (500) and libgeneric (100). */
#define R4D_PRIO_MUSEGLIMMER 600

/* KFD topology check helper (also tested directly by libr4d_museglimmer_claim_test). */
int r4d_museglimmer_check_kfd_topology(const char* root);

/* Device launch entrypoints. */
int r4d_rad_muse_qk_norm_rope_kv(const RadArgs* a, RadStream s);
int r4d_rad_muse_sigmoid_mul(const RadArgs* a, RadStream s);
int r4d_rad_muse_post_norm_add(const RadArgs* a, RadStream s);
int r4d_rad_muse_sandwich_norm(const RadArgs* a, RadStream s);

int  r4d_rad_muse_ar_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
int  r4d_rad_muse_ar_host_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
void r4d_rad_muse_ar_fini(void* inst);
int  r4d_rad_muse_ar_post_norm_add(const RadArgs* a, RadStream s);
int  r4d_rad_muse_ar_sandwich_norm(const RadArgs* a, RadStream s);

/* Shape hooks (pure host). */
int r4d_shape_muse_qk_norm_rope_kv(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_sigmoid_mul(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_post_norm_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_sandwich_norm(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_ar_post_norm_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_muse_ar_sandwich_norm(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* R4D_MUSEGLIMMER_PLUGIN_H */
