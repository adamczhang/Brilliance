// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_bailing_schema_probe.cpp -- host launch stubs for rad-schemas CI check (HIP=OFF). */
#include "r4d_plugin.h"

extern "C" {
int r4d_rad_router_sigmoid_group_topk_scatter(const RadArgs*, RadStream) {
    return RAD_E_UNSUPPORTED;
}
int r4d_rad_bailing_router_sigmoid_gemm_group_topk_scatter_init(const RadParam*, int, int, int,
                                                                void**) {
    return RAD_E_UNSUPPORTED;
}
void r4d_rad_bailing_router_sigmoid_gemm_group_topk_scatter_fini(void*) {}
int r4d_rad_bailing_router_sigmoid_gemm_group_topk_scatter(const RadArgs*, RadStream) {
    return RAD_E_UNSUPPORTED;
}
}
