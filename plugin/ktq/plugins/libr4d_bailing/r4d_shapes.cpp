// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_shapes.cpp -- operand shape and content descriptions for libr4d_bailing.
 *
 * Pure host C++ (no <hip/hip_runtime.h>), matching stock libr4d/r4d_shapes.cpp.
 */

#include "r4d_plugin.h"

#include <cstdint>

namespace {

RadOpdDesc opd(uint32_t dt, int64_t d0, int64_t d1 = 0, int64_t d2 = 0, int64_t d3 = 0) {
    RadOpdDesc d{};
    d.dtype     = dt;
    d.fill      = RAD_FILL_NORMAL;
    d.idx_const = -1;
    const int64_t e[4] = { d0, d1, d2, d3 };
    for (int i = 0; i < 4 && e[i] != 0; ++i) d.shape[d.rank++] = e[i];
    return d;
}

RadOpdDesc opd_idx(int64_t d0, int64_t d1, int64_t idx_max, int64_t konst = -1,
                   uint32_t flags = 0) {
    RadOpdDesc d = opd((uint32_t)RAD_I32, d0, d1);
    d.fill      = RAD_FILL_INDEX;
    d.idx_max   = idx_max;
    d.idx_const = konst;
    d.flags     = flags;
    return d;
}

int pick(RadOpdDesc* out, int operand, const RadOpdDesc* list, int n) {
    if (!out || !list || n <= 0) return RAD_E_INVAL;
    for (int i = 0; i < n; ++i) {
        if (list[i].flags & RAD_OPD_F_ABSENT) continue;
        if (list[i].rank == 0 || list[i].rank > RAD_MAX_RANK) return RAD_E_UNSUPPORTED;
        for (uint32_t d = 0; d < list[i].rank; ++d) {
            if (list[i].shape[d] <= 0) return RAD_E_UNSUPPORTED;
        }
    }
    if (operand < 0 || operand >= n) return RAD_E_SHAPE;
    *out = list[operand];
    return RAD_OK;
}

#define R4D_PICK(list) return pick(out, operand, (list), (int)(sizeof(list) / sizeof((list)[0])))

int64_t pi(const RadParam* p, int n_p, const char* k, int64_t dflt = 0) {
    return (int64_t)rad_param_getdim(p, n_p, k, (long long)dflt);
}

} /* namespace */

extern "C" int r4d_shape_router_sigmoid_group_topk_scatter(const RadParam* p, int n_p, int operand,
                                                           RadOpdDesc* out) {
    const int64_t M    = pi(p, n_p, "M");
    const int64_t ne   = pi(p, n_p, "n_expert");
    const int64_t nl   = pi(p, n_p, "n_local", ne);
    const int64_t k    = pi(p, n_p, "top_k");
    const int64_t ng   = pi(p, n_p, "n_group");
    const int64_t kg   = pi(p, n_p, "topk_group");
    const int64_t base = pi(p, n_p, "expert_base", 0);
    if (M <= 0 || ne < 2 || ne > 512 || k <= 0 || k > 32 || ng <= 0 || ng > 32 ||
        (ne % ng) != 0 || (ne / ng) < 2 || kg <= 0 || kg > ng || k > kg * (ne / ng) ||
        nl <= 0 || nl > ne || base < 0 || base + nl > ne || M * k > 1024) {
        return RAD_E_UNSUPPORTED;
    }
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_F32, M, ne),
        opd((uint32_t)RAD_F32, ne),
        opd_idx(M, k, ne),
        opd((uint32_t)RAD_F32, M, k),
        opd((uint32_t)RAD_I32, M * k),
        opd((uint32_t)RAD_I32, nl + 1),
        opd((uint32_t)RAD_I32, nl),
        opd((uint32_t)RAD_BF16, M, 1),
        opd((uint32_t)RAD_I32, M * k),
    };
    R4D_PICK(list);
}

extern "C" int r4d_shape_bailing_router_sigmoid_gemm_group_topk_scatter(
    const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M    = pi(p, n_p, "M");
    const int64_t K    = pi(p, n_p, "K");
    const int64_t ne   = pi(p, n_p, "n_expert");
    const int64_t nl   = pi(p, n_p, "n_local", ne);
    const int64_t k    = pi(p, n_p, "top_k");
    const int64_t ng   = pi(p, n_p, "n_group");
    const int64_t kg   = pi(p, n_p, "topk_group");
    const int64_t base = pi(p, n_p, "expert_base", 0);
    if (M <= 0 || M > 64 || K < 16 || (K % 16) != 0 ||
        ne < 2 || ne > 512 || k <= 0 || k > 32 || ng <= 0 || ng > 32 ||
        (ne % ng) != 0 || (ne / ng) < 2 || kg <= 0 || kg > ng || k > kg * (ne / ng) ||
        nl <= 0 || nl > ne || base < 0 || base + nl > ne || M * k > 1024) {
        return RAD_E_UNSUPPORTED;
    }
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_BF16, M, K),
        opd((uint32_t)RAD_BF16, ne, K),
        opd((uint32_t)RAD_F32, ne),
        opd((uint32_t)RAD_F32, M, ne),
        opd_idx(M, k, ne),
        opd((uint32_t)RAD_F32, M, k),
        opd((uint32_t)RAD_I32, M * k),
        opd((uint32_t)RAD_I32, nl + 1),
        opd((uint32_t)RAD_I32, nl),
        opd((uint32_t)RAD_BF16, M, 1),
        opd((uint32_t)RAD_I32, M * k),
    };
    R4D_PICK(list);
}
