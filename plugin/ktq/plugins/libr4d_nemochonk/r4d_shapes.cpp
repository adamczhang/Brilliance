// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_shapes.cpp -- operand shape descriptions for libr4d_nemochonk (pure host C++). */

#include "r4d_plugin.h"

#include <cstring>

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

RadOpdDesc opd_idx(int64_t d0, int64_t d1, int64_t idx_max) {
    RadOpdDesc d = opd((uint32_t)RAD_I32, d0, d1);
    d.fill    = RAD_FILL_INDEX;
    d.idx_max = idx_max;
    return d;
}

int pick(RadOpdDesc* out, int operand, const RadOpdDesc* list, int n) {
    if (!out || !list || n <= 0) return RAD_E_INVAL;
    if (operand < 0 || operand >= n) return RAD_E_SHAPE;
    *out = list[operand];
    return RAD_OK;
}

int64_t pi(const RadParam* p, int n_p, const char* k, int64_t dflt = 0) {
    return (int64_t)rad_param_getdim(p, n_p, k, (long long)dflt);
}

}  /* namespace */

extern "C" int r4d_shape_nemo_gemm_nt_f32(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M", 1);
    const int64_t N = pi(p, n_p, "N", 0);
    const int64_t K = pi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[3] = {
        opd((uint32_t)RAD_BF16, M, K),
        opd((uint32_t)RAD_BF16, N, K),
        opd((uint32_t)RAD_F32,  M, N),
    };
    return pick(out, operand, l, 3);
}

extern "C" int r4d_shape_nemo_mqa_sparse_h256(const RadParam* p, int n_p, int operand,
                                              RadOpdDesc* out) {
    const int64_t M     = pi(p, n_p, "M", 1);
    const int64_t heads = pi(p, n_p, "heads", 8);
    const int64_t hd    = pi(p, n_p, "head_dim", 256);
    const int64_t bs    = pi(p, n_p, "block_size", 16);
    if (M <= 0 || heads <= 0 || hd != 256 || bs != 16) return RAD_E_UNSUPPORTED;
    const int64_t pages = 64;
    const int64_t max_sel = 64;
    const int64_t row_bytes = 2 * hd + 4 * (2 * hd / 128); /* 528 */
    const RadOpdDesc l[5] = {
        opd((uint32_t)RAD_BF16, M, heads, hd),
        opd((uint32_t)RAD_U8, pages, 1, bs, row_bytes),
        opd_idx(M, max_sel, pages * bs),
        opd_idx(M, 0, max_sel + 1),
        opd((uint32_t)RAD_BF16, M, heads, hd),
    };
    return pick(out, operand, l, 5);
}

extern "C" int r4d_shape_nemo_gdp_post_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                     RadOpdDesc* out) {
    const int64_t M   = pi(p, n_p, "M", 1);
    const int64_t n   = pi(p, n_p, "n", 0);
    const int64_t grp = pi(p, n_p, "group", 256);
    if (M <= 0 || n <= 0 || grp <= 0 || (n % grp) != 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[6] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_I8,   M, n),
        opd((uint32_t)RAD_F32,  M, n / grp),
        opd((uint32_t)RAD_BF16, M, n),
    };
    return pick(out, operand, l, 6);
}

extern "C" int r4d_shape_nemo_relu2_clamped_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                          RadOpdDesc* out) {
    const int64_t M   = pi(p, n_p, "M", 1);
    const int64_t n   = pi(p, n_p, "n", 0);
    const int64_t grp = pi(p, n_p, "group", 256);
    if (M <= 0 || n <= 0 || grp <= 0 || (n % grp) != 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[4] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_I8,   M, n),
        opd((uint32_t)RAD_F32,  M, n / grp),
        opd((uint32_t)RAD_BF16, M, n),
    };
    return pick(out, operand, l, 4);
}

extern "C" int r4d_shape_nemo_relu2_clamped_quant_fp8(const RadParam* p, int n_p, int operand,
                                                      RadOpdDesc* out) {
    const int64_t M   = pi(p, n_p, "M", 1);
    const int64_t n   = pi(p, n_p, "n", 0);
    const int64_t grp = pi(p, n_p, "group", 32);
    if (M <= 0 || n <= 0 || grp <= 0 || (n % grp) != 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[5] = {
        opd((uint32_t)RAD_BF16,   M, n),
        opd((uint32_t)RAD_F8E4M3, M, n),
        opd((uint32_t)RAD_F32,    M, n / grp),
        opd((uint32_t)RAD_BF16,   M, n),
        opd_idx(1, 0, M + 1),
    };
    return pick(out, operand, l, 5);
}

extern "C" int r4d_shape_nemo_wres_read_norm_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                           RadOpdDesc* out) {
    const int64_t M   = pi(p, n_p, "M", 1);
    const int64_t n   = pi(p, n_p, "n", 3072);
    const int64_t ns  = pi(p, n_p, "streams", 3);
    const int64_t grp = pi(p, n_p, "group", 256);
    if (M <= 0 || n <= 0 || ns <= 0 || grp <= 0 || (n % grp) != 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[6] = {
        opd((uint32_t)RAD_BF16, M, ns * n),
        opd((uint32_t)RAD_F32,  ns),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_I8,   M, n),
        opd((uint32_t)RAD_F32,  M, n / grp),
        opd((uint32_t)RAD_BF16, M, n),
    };
    return pick(out, operand, l, 6);
}

extern "C" int r4d_shape_nemo_wres_read2_norm_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                            RadOpdDesc* out) {
    const int64_t M   = pi(p, n_p, "M", 1);
    const int64_t n   = pi(p, n_p, "n", 3072);
    const int64_t ns  = pi(p, n_p, "streams", 3);
    const int64_t grp = pi(p, n_p, "group", 256);
    if (M <= 0 || n <= 0 || ns <= 0 || grp <= 0 || (n % grp) != 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[11] = {
        opd((uint32_t)RAD_BF16, M, ns * n),
        opd((uint32_t)RAD_F32,  ns),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_F32,  ns),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_I8,   M, n),
        opd((uint32_t)RAD_F32,  M, n / grp),
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_I8,   M, n),
        opd((uint32_t)RAD_F32,  M, n / grp),
        opd((uint32_t)RAD_BF16, M, n),
    };
    return pick(out, operand, l, 11);
}

extern "C" int r4d_shape_nemo_ar_wres_write(const RadParam* p, int n_p, int operand,
                                            RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M", 1);
    const int64_t n  = pi(p, n_p, "n", 3072);
    const int64_t ns = pi(p, n_p, "streams", 3);
    if (M <= 0 || n <= 0 || ns <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[5] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_F32,  ns),
        opd((uint32_t)RAD_F32,  ns),
        opd((uint32_t)RAD_BF16, M, ns * n),
    };
    return pick(out, operand, l, 5);
}

extern "C" int r4d_shape_nemo_router_sigmoid_gemm_topk_scatter(const RadParam* p, int n_p,
                                                               int operand, RadOpdDesc* out) {
    const int64_t M        = pi(p, n_p, "M", 1);
    const int64_t K        = pi(p, n_p, "K", 3072);
    const int64_t n_expert = pi(p, n_p, "n_expert", 512);
    const int64_t n_local  = pi(p, n_p, "n_local", n_expert);
    const int64_t top_k    = pi(p, n_p, "top_k", 10);
    if (M <= 0 || K <= 0 || n_expert <= 0 || n_local <= 0 || top_k <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[9] = {
        opd((uint32_t)RAD_BF16, M, K),
        opd((uint32_t)RAD_BF16, n_expert, K),
        opd((uint32_t)RAD_F32,  n_expert),
        opd((uint32_t)RAD_F32,  M, n_expert),
        opd((uint32_t)RAD_I32,  M, top_k),
        opd((uint32_t)RAD_F32,  M, top_k),
        opd((uint32_t)RAD_I32,  M * top_k),
        opd((uint32_t)RAD_I32,  n_local + 1),
        opd((uint32_t)RAD_I32,  n_local),
    };
    return pick(out, operand, l, 9);
}

extern "C" int r4d_shape_nemo_gdp_update(const RadParam* p, int n_p, int operand,
                                         RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M", 1);
    const int64_t H = pi(p, n_p, "heads", 12);
    const int64_t K = pi(p, n_p, "head_k", 128);
    const int64_t V = pi(p, n_p, "head_v", 64);
    const int64_t n = pi(p, n_p, "householder", 3);
    if (M <= 0 || H <= 0 || K <= 0 || V <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const int64_t S = 1;
    const RadOpdDesc l[13] = {
        opd((uint32_t)RAD_BF16, M, H, K),
        opd((uint32_t)RAD_BF16, M, H, n, K),
        opd((uint32_t)RAD_BF16, M, H, n, V),
        opd((uint32_t)RAD_BF16, M, H),
        opd((uint32_t)RAD_BF16, M, H, n),
        opd((uint32_t)RAD_F32,  H),
        opd((uint32_t)RAD_F32,  H),
        opd((uint32_t)RAD_F32,  4, H, V, K),
        opd_idx(S, 4, 4),
        opd_idx(S + 1, 0, M + 1),
        opd_idx(S, 0, M + 1),
        opd_idx(S, 0, 2),
        opd((uint32_t)RAD_BF16, M, H, V),
    };
    return pick(out, operand, l, 13);
}

extern "C" int r4d_shape_nemo_layernorm_bf16(const RadParam* p, int n_p, int operand,
                                             RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M", 1);
    const int64_t n = pi(p, n_p, "n", 128);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[4] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_BF16, M, n),
    };
    return pick(out, operand, l, 4);
}

extern "C" int r4d_shape_nemo_draft_ids_remap(const RadParam* p, int n_p, int operand,
                                              RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M", 1);
    const int64_t R = pi(p, n_p, "R", 8);
    const int64_t N = pi(p, n_p, "N", 40960);
    if (M <= 0 || R <= 0 || N <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[4] = {
        opd_idx(N, 0, 262144),
        opd_idx(M, R, N),
        opd((uint32_t)RAD_F32, M, R),
        opd((uint32_t)RAD_F32, M, R, 2),
    };
    return pick(out, operand, l, 4);
}

extern "C" int r4d_shape_nemo_ar_wres_write_read_i8g(const RadParam* p, int n_p, int operand,
                                                     RadOpdDesc* out) {
    const int64_t M   = pi(p, n_p, "M", 1);
    const int64_t n   = pi(p, n_p, "n", 3072);
    const int64_t ns  = pi(p, n_p, "streams", 3);
    const int64_t grp = pi(p, n_p, "group", 256);
    if (M <= 0 || n <= 0 || ns <= 0 || grp <= 0 || (n % grp) != 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[10] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_F32,  ns),
        opd((uint32_t)RAD_F32,  ns),
        opd((uint32_t)RAD_BF16, M, ns * n),
        opd((uint32_t)RAD_F32,  ns),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_I8,   M, n),
        opd((uint32_t)RAD_F32,  M, n / grp),
        opd((uint32_t)RAD_BF16, M, n),
    };
    return pick(out, operand, l, 10);
}

extern "C" int r4d_shape_nemo_ar_wres_write_read2_i8g(const RadParam* p, int n_p, int operand,
                                                      RadOpdDesc* out) {
    const int64_t M   = pi(p, n_p, "M", 1);
    const int64_t n   = pi(p, n_p, "n", 3072);
    const int64_t ns  = pi(p, n_p, "streams", 3);
    const int64_t grp = pi(p, n_p, "group", 256);
    if (M <= 0 || n <= 0 || ns <= 0 || grp <= 0 || (n % grp) != 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[15] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_F32,  ns),
        opd((uint32_t)RAD_F32,  ns),
        opd((uint32_t)RAD_BF16, M, ns * n),
        opd((uint32_t)RAD_F32,  ns),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_F32,  ns),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_I8,   M, n),
        opd((uint32_t)RAD_F32,  M, n / grp),
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_I8,   M, n),
        opd((uint32_t)RAD_F32,  M, n / grp),
        opd((uint32_t)RAD_BF16, M, n),
    };
    return pick(out, operand, l, 15);
}

extern "C" int r4d_shape_nemo_ar_moe_gather_rmsnorm_had_quant_i8g(const RadParam* p, int n_p,
                                                                  int operand, RadOpdDesc* out) {
    const int64_t M     = pi(p, n_p, "M", 1);
    const int64_t n     = pi(p, n_p, "n", 768);
    const int64_t top_k = pi(p, n_p, "top_k", 10);
    const int64_t grp   = pi(p, n_p, "group", 256);
    if (M <= 0 || n <= 0 || top_k <= 0 || grp <= 0 || (n % grp) != 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[7] = {
        opd((uint32_t)RAD_BF16, M * top_k, n),
        opd((uint32_t)RAD_F32,  M, top_k),
        opd_idx(M * top_k, 0, M * top_k),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_I8,   M, n),
        opd((uint32_t)RAD_F32,  M, n / grp),
        opd((uint32_t)RAD_BF16, M, n),
    };
    return pick(out, operand, l, 7);
}

extern "C" int r4d_shape_nemo_sdsa_dense_slots(const RadParam* p, int n_p, int operand,
                                               RadOpdDesc* out) {
    const int64_t M    = pi(p, n_p, "M", 1);
    const int64_t topk = pi(p, n_p, "topk", 2048);
    const int64_t bs   = pi(p, n_p, "block_size", 16);
    const int64_t seqs = pi(p, n_p, "seqs", 1);
    if (M <= 0 || topk <= 0 || bs <= 0 || seqs <= 0) return RAD_E_UNSUPPORTED;
    const int64_t nb = (topk + bs - 1) / bs;
    const RadOpdDesc l[5] = {
        opd_idx(seqs, nb, 1024),
        opd_idx(M, 0, topk),
        opd_idx(seqs + 1, 0, M + 1),
        opd((uint32_t)RAD_I32, M, topk),
        opd((uint32_t)RAD_I32, M),
    };
    return pick(out, operand, l, 5);
}

extern "C" int r4d_shape_nemo_sdsa_idx_k_store_gate(const RadParam* p, int n_p, int operand,
                                                    RadOpdDesc* out) {
    const int64_t M     = pi(p, n_p, "M", 1);
    const int64_t n     = pi(p, n_p, "n", 128);
    const int64_t heads = pi(p, n_p, "heads", 4);
    const int64_t bs    = pi(p, n_p, "block_size", 16);
    if (M <= 0 || n != 128 || heads <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    const int64_t pages = 64;
    const RadOpdDesc l[6] = {
        opd((uint32_t)RAD_BF16, M, n + heads),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_F32,  n),
        opd_idx(M, 0, pages * bs),
        opd((uint32_t)RAD_U8, pages, 1, bs, n + 4),
        opd((uint32_t)RAD_F32, M, heads),
    };
    return pick(out, operand, l, 6);
}

extern "C" int r4d_shape_nemo_layernorm_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                      RadOpdDesc* out) {
    const int64_t M   = pi(p, n_p, "M", 1);
    const int64_t n   = pi(p, n_p, "n", 3072);
    const int64_t grp = pi(p, n_p, "group", 256);
    if (M <= 0 || n <= 0 || grp <= 0 || (n % grp) != 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[6] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_I8,   M, n),
        opd((uint32_t)RAD_F32,  M, n / grp),
        opd((uint32_t)RAD_BF16, M, n),
    };
    return pick(out, operand, l, 6);
}

extern "C" int r4d_shape_nemo_sdsa_dense_prep(const RadParam* p, int n_p, int operand,
                                              RadOpdDesc* out) {
    const int64_t M     = pi(p, n_p, "M", 1);
    const int64_t hd    = pi(p, n_p, "head_dim", 256);
    const int64_t idx_n = pi(p, n_p, "idx_n", 128);
    const int64_t idx_k = pi(p, n_p, "idx_k", 3072);
    const int64_t topk  = pi(p, n_p, "topk", 2048);
    const int64_t bs    = pi(p, n_p, "block_size", 16);
    const int64_t seqs  = pi(p, n_p, "seqs", 1);
    if (M < 1 || M > 64 || hd != 256 || idx_n != 128 || idx_k < 512 || (idx_k % 512) != 0 ||
        topk < 1 || bs < 1 || seqs < 1)
        return RAD_E_UNSUPPORTED;
    const int64_t pages = 64;
    const int64_t nb = (topk + bs - 1) / bs;
    const RadOpdDesc l[15] = {
        opd((uint32_t)RAD_BF16, M, 2 * hd),
        opd_idx(M, 0, pages * bs),
        opd((uint32_t)RAD_U8, pages, 1, bs, 528),
        opd((uint32_t)RAD_BF16, M, idx_k),
        opd((uint32_t)RAD_BF16, idx_n, idx_k),
        opd((uint32_t)RAD_F32,  idx_n),
        opd((uint32_t)RAD_F32,  idx_n),
        opd_idx(M, 0, pages * bs),
        opd((uint32_t)RAD_U8, pages, 1, bs, 132),
        opd((uint32_t)RAD_BF16, M, idx_n),
        opd_idx(seqs, nb, pages),
        opd_idx(M, 0, topk),
        opd_idx(seqs + 1, 0, M + 1),
        opd((uint32_t)RAD_I32, M, topk),
        opd((uint32_t)RAD_I32, M),
    };
    return pick(out, operand, l, 15);
}

extern "C" int r4d_shape_nemo_moe_mxfp4_up_relu2_fp8(const RadParam* p, int n_p, int operand,
                                                     RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M", 1);
    const int64_t N  = pi(p, n_p, "N", 4096);
    const int64_t K  = pi(p, n_p, "K", 768);
    const int64_t ne = pi(p, n_p, "n_expert", 256);
    const int64_t tk = pi(p, n_p, "top_k", 10);
    if (M <= 0 || N <= 0 || K <= 0 || ne < 2 || tk <= 0 || (K % 32) != 0 || (N % 32) != 0)
        return RAD_E_UNSUPPORTED;
    const int64_t n0 = (ne + 1) / 2, n1 = ne / 2, T = M * tk;
    const RadOpdDesc l[9] = {
        opd((uint32_t)RAD_BF16,    M, K),
        opd((uint32_t)RAD_FP4E2M1, n0, N, K),
        opd((uint32_t)RAD_E8M0,    n0, N, K / 32),
        opd_idx(T, 0, T),
        opd_idx(ne + 1, 0, T + 1),
        opd((uint32_t)RAD_FP4E2M1, n1, N, K),
        opd((uint32_t)RAD_E8M0,    n1, N, K / 32),
        opd((uint32_t)RAD_F8E4M3,  T, N),
        opd((uint32_t)RAD_F32,     T, N / 32),
    };
    return pick(out, operand, l, 9);
}

extern "C" int r4d_shape_nemo_moe_mxfp4_down_decode(const RadParam* p, int n_p, int operand,
                                                    RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M", 1);
    const int64_t N  = pi(p, n_p, "N", 768);
    const int64_t K  = pi(p, n_p, "K", 4096);
    const int64_t ne = pi(p, n_p, "n_expert", 256);
    const int64_t tk = pi(p, n_p, "top_k", 10);
    if (M <= 0 || N <= 0 || K <= 0 || ne < 2 || tk <= 0 || (K % 32) != 0)
        return RAD_E_UNSUPPORTED;
    const int64_t n0 = (ne + 1) / 2, n1 = ne / 2, T = M * tk;
    const RadOpdDesc l[9] = {
        opd((uint32_t)RAD_F8E4M3,  T, K),
        opd((uint32_t)RAD_F32,     T, K / 32),
        opd((uint32_t)RAD_FP4E2M1, n0, N, K),
        opd((uint32_t)RAD_E8M0,    n0, N, K / 32),
        opd_idx(T, 0, T),
        opd_idx(ne + 1, 0, T + 1),
        opd((uint32_t)RAD_FP4E2M1, n1, N, K),
        opd((uint32_t)RAD_E8M0,    n1, N, K / 32),
        opd((uint32_t)RAD_BF16,    T, N),
    };
    return pick(out, operand, l, 9);
}

extern "C" int r4d_shape_nemo_ple_conv_w4_bf16(const RadParam* p, int n_p, int operand,
                                               RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M", 1);
    const int64_t n = pi(p, n_p, "n", 8448);
    const int64_t w = pi(p, n_p, "width", 4);
    if (M <= 0 || n <= 0 || w != 4) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[9] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_BF16, n, w),
        opd((uint32_t)RAD_BF16, 1, n, 8),
        opd_idx(2, 0, M + 1),
        opd((uint32_t)RAD_BF16, M, n),
        opd_idx(1, 0, 1),
        opd_idx(1, 0, 2),
        opd_idx(1, 1, 8),
        opd((uint32_t)RAD_BF16, M, n),
    };
    return pick(out, operand, l, 9);
}

extern "C" int r4d_shape_nemo_mtp_enorm_hnorm_had_quant_i8g(const RadParam* p, int n_p,
                                                            int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M", 1);
    const int64_t n = pi(p, n_p, "n", 3072);
    const int64_t g = pi(p, n_p, "group", 256);
    if (M <= 0 || n != 3072 || (g != 128 && g != 256)) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[6] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_I8,   M, 2 * n),
        opd((uint32_t)RAD_F32,  M, (2 * n) / g),
    };
    return pick(out, operand, l, 6);
}

extern "C" int r4d_shape_nemo_mtp_join_dual_norm_had_quant_i8g(const RadParam* p, int n_p,
                                                               int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M", 1);
    const int64_t n = pi(p, n_p, "n", 3072);
    const int64_t g = pi(p, n_p, "group", 256);
    if (M <= 0 || n != 3072 || (g != 128 && g != 256)) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[12] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_BF16, M, n),
        opd_idx(M, 0, M),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_I8,   M, n),
        opd((uint32_t)RAD_F32,  M, n / g),
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_I8,   M, n),
        opd((uint32_t)RAD_F32,  M, n / g),
        opd((uint32_t)RAD_BF16, M, n),
    };
    return pick(out, operand, l, 12);
}

extern "C" int r4d_shape_nemo_mtp_ar_add2_rmsnorm_quant_i8(const RadParam* p, int n_p,
                                                           int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M", 1);
    const int64_t n = pi(p, n_p, "n", 3072);
    const int64_t g = pi(p, n_p, "group", 128);
    if (M <= 0 || n != 3072 || g != 128) return RAD_E_UNSUPPORTED;
    const int64_t spad = ((M + 15) / 16) * 16;
    const RadOpdDesc l[8] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_I8,   M, n),
        opd((uint32_t)RAD_F32,  M, 1),
        opd((uint32_t)RAD_F32,  n / g, spad),
    };
    return pick(out, operand, l, 8);
}

extern "C" int r4d_shape_nemo_ar_wres_write_readout_rmsnorm(const RadParam* p, int n_p,
                                                            int operand, RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M", 1);
    const int64_t n  = pi(p, n_p, "n", 3072);
    const int64_t ns = pi(p, n_p, "streams", 3);
    if (M <= 0 || n != 3072 || ns < 1 || ns > 8) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[8] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_F32,  ns),
        opd((uint32_t)RAD_F32,  ns),
        opd((uint32_t)RAD_BF16, M, ns * n),
        opd((uint32_t)RAD_F32,  ns),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_BF16, M, n),
    };
    return pick(out, operand, l, 8);
}

extern "C" int r4d_shape_nemo_mtp_ar_x0_rmsnorm_had_quant_i8g(const RadParam* p, int n_p,
                                                              int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M", 1);
    const int64_t n = pi(p, n_p, "n", 3072);
    const int64_t g = pi(p, n_p, "group", 256);
    if (M <= 0 || n != 3072 || (g != 128 && g != 256)) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[5] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_I8,   M, n),
        opd((uint32_t)RAD_F32,  M, n / g),
        opd((uint32_t)RAD_BF16, M, n),
    };
    return pick(out, operand, l, 5);
}

extern "C" int r4d_shape_nemo_verify_had_quant_i8g(const RadParam* p, int n_p,
                                                   int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M", 1);
    const int64_t n = pi(p, n_p, "n", 2048);
    const int64_t g = pi(p, n_p, "group", 128);
    if (M < 1 || M > 64 || (g != 128 && g != 256) || n < g || (n % g) != 0)
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[3] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_I8,   M, n),
        opd((uint32_t)RAD_F32,  M, n / g),
    };
    return pick(out, operand, l, 3);
}

extern "C" int r4d_shape_nemo_dsp8_merge(const RadParam* p, int n_p,
                                         int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M", 1);
    const int64_t R = pi(p, n_p, "R", 8);
    const int64_t W = pi(p, n_p, "world_size", 2);
    if (M != 1 || R != 8 || W < 1 || W > 8) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[3] = {
        opd((uint32_t)RAD_F32, M, W * R, 2),
        opd((uint32_t)RAD_I32, M, R),
        opd((uint32_t)RAD_F32, M, R),
    };
    return pick(out, operand, l, 3);
}

extern "C" int r4d_shape_nemo_proposal_wave(const RadParam* p, int n_p,
                                            int operand, RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M", 1);
    const int64_t v  = pi(p, n_p, "n_vocab", 262144);
    const int64_t mr = pi(p, n_p, "max_rounds", 5);
    if (M != 1 || v < 1 || mr < 1 || mr > 15) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[7] = {
        opd_idx(M, 8, v),
        opd((uint32_t)RAD_F32, M, 8),
        opd_idx(M, 0, 8),
        opd((uint32_t)RAD_U32, M, 8),
        opd((uint32_t)RAD_U32, mr, M, 42),
        opd((uint32_t)RAD_I32, M),
        opd((uint32_t)RAD_I32, M),
    };
    return pick(out, operand, l, 7);
}

extern "C" int r4d_shape_nemo_rmsnorm_had_quant_i8g(const RadParam* p, int n_p,
                                                    int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M", 1);
    const int64_t n = pi(p, n_p, "n", 3072);
    const int64_t g = pi(p, n_p, "group", 256);
    if (M < 1 || M > 64 || n != 3072 || (g != 128 && g != 256)) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[6] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_I8,   M, n),
        opd((uint32_t)RAD_F32,  M, n / g),
        opd((uint32_t)RAD_BF16, M, n),
    };
    return pick(out, operand, l, 6);
}
