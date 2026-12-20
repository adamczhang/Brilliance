// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_shapes.cpp -- pure host operand shape hooks for libr4d_museglimmer (ABI 51). */

#include "r4d_args.h"
#include "r4d_plugin.h"

#include <cstring>

namespace {

int set_2d(RadOpdDesc* out, uint32_t dt, int64_t r, int64_t c) {
    if (!out || r <= 0 || c <= 0) return RAD_E_SHAPE;
    std::memset(out, 0, sizeof *out);
    out->dtype    = dt;
    out->rank     = 2;
    out->shape[0] = r;
    out->shape[1] = c;
    return RAD_OK;
}

int set_1d(RadOpdDesc* out, uint32_t dt, int64_t n) {
    if (!out || n <= 0) return RAD_E_SHAPE;
    std::memset(out, 0, sizeof *out);
    out->dtype    = dt;
    out->rank     = 1;
    out->shape[0] = n;
    return RAD_OK;
}

}  /* namespace */

extern "C" int r4d_shape_muse_qk_norm_rope_kv(const RadParam* p, int n_p,
                                              int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M   = rad_param_getdim(p, n_p, "M", 0);
    const int64_t hd  = rad_param_geti(p, n_p, "head_dim", 0);
    const int64_t nq  = rad_param_geti(p, n_p, "n_head", 0);
    const int64_t nkv = rad_param_geti(p, n_p, "n_head_kv", 0);
    const int64_t bs  = rad_param_geti(p, n_p, "block_size", 0);
    const int64_t rot = rad_param_geti(p, n_p, "rotary_dim", 0);
    const char*   kvd = r4d_pgets(p, n_p, "kv_dtype");
    if (M < 1 || hd != 128 || nq < 1 || nkv < 1 || bs < 1 || !kvd) return RAD_E_SHAPE;
    const uint32_t kvdt = rad_dtype_parse(kvd);
    if (kvdt != RAD_BF16 && kvdt != RAD_I8 && kvdt != RAD_F8E4M3) return RAD_E_DTYPE;

    switch (operand) {
        case 0: return set_2d(out, RAD_BF16, M, nq * hd);
        case 1: return set_2d(out, RAD_BF16, M, nkv * hd);
        case 2: return set_2d(out, RAD_BF16, M, nkv * hd);
        case 3:
            if (rot == 0) return RAD_E_UNSUPPORTED;
            return set_1d(out, RAD_I32, M);
        case 4: return set_1d(out, RAD_I32, M);
        case 5: {
            std::memset(out, 0, sizeof *out);
            out->dtype    = kvdt;
            out->rank     = 4;
            out->shape[0] = (M + bs - 1) / bs;
            out->shape[1] = nkv;
            out->shape[2] = bs;
            out->shape[3] = (kvdt == RAD_I8) ? (2 * hd + 4) : (2 * hd);
            return RAD_OK;
        }
        default: return RAD_E_INVAL;
    }
}

extern "C" int r4d_shape_muse_sigmoid_mul(const RadParam* p, int n_p,
                                          int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    const int64_t n = rad_param_geti(p, n_p, "n", 0);
    if (M < 1 || n < 1) return RAD_E_SHAPE;
    if (operand >= 0 && operand <= 2) return set_2d(out, RAD_BF16, M, n);
    return RAD_E_INVAL;
}

extern "C" int r4d_shape_muse_post_norm_add(const RadParam* p, int n_p,
                                            int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    const int64_t n = rad_param_geti(p, n_p, "n", 0);
    if (M < 1 || n < 1) return RAD_E_SHAPE;
    switch (operand) {
        case 0: return set_2d(out, RAD_BF16, M, n);
        case 1: return set_2d(out, RAD_BF16, M, n);
        case 2: return set_1d(out, RAD_F32, n);
        default: return RAD_E_INVAL;
    }
}

extern "C" int r4d_shape_muse_sandwich_norm(const RadParam* p, int n_p,
                                            int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    const int64_t n = rad_param_geti(p, n_p, "n", 0);
    if (M < 1 || n < 1) return RAD_E_SHAPE;
    switch (operand) {
        case 0: return set_2d(out, RAD_BF16, M, n);
        case 1: return set_2d(out, RAD_BF16, M, n);
        case 2: return set_1d(out, RAD_F32, n);
        case 3: return set_1d(out, RAD_F32, n);
        case 4: return set_2d(out, RAD_BF16, M, n);
        default: return RAD_E_INVAL;
    }
}

extern "C" int r4d_shape_muse_ar_post_norm_add(const RadParam* p, int n_p,
                                               int operand, RadOpdDesc* out) {
    return r4d_shape_muse_post_norm_add(p, n_p, operand, out);
}

extern "C" int r4d_shape_muse_ar_sandwich_norm(const RadParam* p, int n_p,
                                               int operand, RadOpdDesc* out) {
    return r4d_shape_muse_sandwich_norm(p, n_p, operand, out);
}
