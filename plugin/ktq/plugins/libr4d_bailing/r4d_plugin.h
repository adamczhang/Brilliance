// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_plugin.h -- host declarations shared by libr4d_bailing translation units (ABI 52).
 *
 * r4d_rows.cpp and r4d_shapes.cpp are pure host C++ and include only this header and the
 * Radiance ABI headers (no <hip/hip_runtime.h>), so host unit tests and schema checks compile
 * without ROCm.
 */
#ifndef RAD_R4D_BAILING_PLUGIN_H
#define RAD_R4D_BAILING_PLUGIN_H

#include "r4d_args.h"

enum {
    /* OOT delta row priority for ops absent from stock v2.11.0 libr4d and libgeneric. */
    R4D_PRIO_BAILING_ROUTER = 200,
};

extern "C" {

/* KFD gfx12 topology check (pure host, testable on synthetic topology dirs). */
int r4d_bailing_check_kfd_topology(const char* root);

/* Chained group-limited sigmoid router + scatter kernel (r4d_router_group_scatter.hip). */
int r4d_rad_router_sigmoid_group_topk_scatter(const RadArgs*, RadStream);

/* Chained fused BF16/F32 router GEMM + group-limited sigmoid top-k + scatter
 * (r4d_router_group_gemm_scatter.hip). */
int  r4d_rad_bailing_router_sigmoid_gemm_group_topk_scatter_init(const RadParam*, int, int, int,
                                                                 void**);
void r4d_rad_bailing_router_sigmoid_gemm_group_topk_scatter_fini(void*);
int  r4d_rad_bailing_router_sigmoid_gemm_group_topk_scatter(const RadArgs*, RadStream);

/* Shape hooks (r4d_shapes.cpp). */
int r4d_shape_router_sigmoid_group_topk_scatter(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_bailing_router_sigmoid_gemm_group_topk_scatter(const RadParam*, int, int,
                                                             RadOpdDesc*);

} /* extern "C" */

#endif /* RAD_R4D_BAILING_PLUGIN_H */
