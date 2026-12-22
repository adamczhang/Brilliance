// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 C_Tamas
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_shapes.cpp: Operand shape descriptions for libr4d_nemochonk (host C++). */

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

RadOpdDesc opd_absent() {
    RadOpdDesc d{};
    d.idx_const = -1;
    d.flags     = RAD_OPD_F_ABSENT;
    return d;
}

bool has_param(const RadParam* p, int n_p, const char* k) {
    for (int i = 0; i < n_p; ++i)
        if (p[i].key && std::strcmp(p[i].key, k) == 0) return true;
    return false;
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

extern "C" int r4d_shape_nemo_mqa_sparse_stock_h256(const RadParam* p, int n_p, int operand,
                                                    RadOpdDesc* out) {
    const int64_t M     = pi(p, n_p, "M", 1);
    const int64_t heads = pi(p, n_p, "heads", 8);
    const int64_t hd    = pi(p, n_p, "head_dim", 256);
    const int64_t bs    = pi(p, n_p, "block_size", 16);
    if (M <= 0 || heads <= 0 || hd != 256 || bs != 16) return RAD_E_UNSUPPORTED;
    const int64_t pages = 64;
    const int64_t max_sel = 64;
    const int64_t row_bytes = 2 * hd + 4 * (2 * hd / 128); /* 528 */
    const RadOpdDesc l[7] = {
        opd((uint32_t)RAD_BF16, M, heads, hd),
        opd((uint32_t)RAD_U8, pages, 1, bs, row_bytes),
        opd_idx(M, max_sel, pages * bs),
        opd_idx(M, 0, max_sel + 1),
        opd((uint32_t)RAD_BF16, M, heads, hd),
        opd((uint32_t)RAD_I8, M, heads * hd),
        opd((uint32_t)RAD_F32, M, heads * (hd / 256)),
    };
    return pick(out, operand, l, 7);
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
    const int64_t hv = H * V;
    const int64_t conv_dim = H * K + H * n * K + H * n * V;
    const bool fused = has_param(p, n_p, "norm_eps");
    const int64_t og = pi(p, n_p, "group", 128);
    if (og != 128 && og != 256) return RAD_E_UNSUPPORTED;
    const bool has_oq = fused && ((hv % og) == 0);
    const RadOpdDesc l[22] = {
        opd((uint32_t)RAD_BF16, M, H, K),
        opd((uint32_t)RAD_BF16, M, H, n, K),
        opd((uint32_t)RAD_BF16, M, H, n, V),
        fused ? opd_absent() : opd((uint32_t)RAD_BF16, M, H),
        fused ? opd_absent() : opd((uint32_t)RAD_BF16, M, H, n),
        opd((uint32_t)RAD_F32,  H),
        opd((uint32_t)RAD_F32,  H),
        opd((uint32_t)RAD_F32,  4, H, V, K),
        opd_idx(S, 4, 4),
        opd_idx(S + 1, 0, M + 1),
        opd_idx(S, 0, M + 1),
        opd_idx(S, 0, 2),
        fused ? opd((uint32_t)RAD_BF16, M, hv) : opd((uint32_t)RAD_BF16, M, H, V),
        fused ? opd((uint32_t)RAD_BF16, conv_dim, 4)    : opd_absent(),
        fused ? opd((uint32_t)RAD_BF16, 4, conv_dim, 8) : opd_absent(),
        fused ? opd_idx(S, 0, 4)                        : opd_absent(),
        fused ? opd((uint32_t)RAD_BF16, M, 256)         : opd_absent(),
        fused ? opd((uint32_t)RAD_BF16, H + H * n, 256) : opd_absent(),
        fused ? opd((uint32_t)RAD_BF16, M, hv)          : opd_absent(),
        fused ? opd((uint32_t)RAD_F32,  hv)             : opd_absent(),
        has_oq ? opd((uint32_t)RAD_I8,  M, hv)          : opd_absent(),
        has_oq ? opd((uint32_t)RAD_F32, M, hv / og)     : opd_absent(),
    };
    return pick(out, operand, l, 22);
}

extern "C" int r4d_shape_nemo_gdp_chunk(const RadParam* p, int n_p, int operand,
                                        RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M", 1);
    const int64_t H = pi(p, n_p, "heads", 10);
    const int64_t K = pi(p, n_p, "head_k", 128);
    const int64_t V = pi(p, n_p, "head_v", 64);
    const int64_t n = pi(p, n_p, "householder", 3);
    if (M <= 0 || H <= 0 || K != 128 || V < 32 || V > 128 || (V % 32) != 0 || n < 2 || n > 4)
        return RAD_E_UNSUPPORTED;
    const int64_t S = 1;
    const RadOpdDesc l[12] = {
        opd((uint32_t)RAD_BF16, M, H, K),
        opd((uint32_t)RAD_BF16, M, H, n, K),
        opd((uint32_t)RAD_BF16, M, H, n, V),
        opd((uint32_t)RAD_BF16, M, H),
        opd((uint32_t)RAD_BF16, M, H, n),
        opd((uint32_t)RAD_F32,  H),
        opd((uint32_t)RAD_F32,  H),
        opd((uint32_t)RAD_F32,  2, H, V, K),
        opd_idx(S, 1, 2),
        opd_idx(S + 1, 0, M + 1),
        opd_idx(S, 0, 2),
        opd((uint32_t)RAD_BF16, M, H * V),
    };
    return pick(out, operand, l, 12);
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
    if (M <= 0 || (n != 3072 && n != 5632) || (g != 128 && g != 256)) return RAD_E_UNSUPPORTED;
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
    if (M <= 0 || (n != 3072 && n != 5632) || (g != 128 && g != 256)) return RAD_E_UNSUPPORTED;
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
    if (M <= 0 || (n != 3072 && n != 5632) || g != 128) return RAD_E_UNSUPPORTED;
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
    if (M <= 0 || (n != 3072 && n != 5632) || ns < 1 || ns > 8) return RAD_E_UNSUPPORTED;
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
    if (M <= 0 || (n != 3072 && n != 5632) || (g != 128 && g != 256)) return RAD_E_UNSUPPORTED;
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
    if (M < 1 || M > 64 || (n != 3072 && n != 5632) || (g != 128 && g != 256)) return RAD_E_UNSUPPORTED;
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

extern "C" int r4d_shape_nemo_ar_wres_write_read_moe_gather_i8g(const RadParam* p, int n_p,
                                                                int operand, RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M", 1);
    const int64_t n  = pi(p, n_p, "n", 3072);
    const int64_t nl = pi(p, n_p, "n_lat", 768);
    const int64_t tk = pi(p, n_p, "top_k", 10);
    const int64_t ns = pi(p, n_p, "streams", 3);
    const int64_t g  = pi(p, n_p, "group", 256);
    const int64_t lg = pi(p, n_p, "lat_group", 256);
    const bool pair_ok = (n == 3072 && nl == 768) || (n == 5632 && nl == 1536);
    if (M < 1 || M > 64 || !pair_ok || tk < 1 || tk > 32 ||
        ns < 1 || ns > 8 || (g != 128 && g != 256) || (lg != 128 && lg != 256))
        return RAD_E_UNSUPPORTED;
    const int64_t T = M * tk;
    const RadOpdDesc l[15] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_F32,  ns),
        opd((uint32_t)RAD_F32,  ns),
        opd((uint32_t)RAD_BF16, M, ns * n),
        opd((uint32_t)RAD_F32,  ns),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_I8,   M, n),
        opd((uint32_t)RAD_F32,  M, n / g),
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_BF16, T, nl),
        opd((uint32_t)RAD_F32,  M, tk),
        opd_idx(T, 0, T),
        opd((uint32_t)RAD_F32,  nl),
        opd((uint32_t)RAD_I8,   M, nl),
        opd((uint32_t)RAD_F32,  M, nl / lg),
    };
    return pick(out, operand, l, 15);
}

extern "C" int r4d_shape_nemo_sdsa_tp2_q_exchange(const RadParam* p, int n_p,
                                                  int operand, RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M", 2);
    const int64_t lq = pi(p, n_p, "local_q", 2048);
    if (M < 2 || lq < 1024 || (lq % 1024) != 0) return RAD_E_UNSUPPORTED;
    const int64_t rn = (M + 1) / 2;
    const RadOpdDesc l[2] = {
        opd((uint32_t)RAD_BF16, M, lq),
        opd((uint32_t)RAD_BF16, rn, 2 * lq),
    };
    return pick(out, operand, l, 2);
}

extern "C" int r4d_shape_nemo_sdsa_tp2_o_exchange_i8g(const RadParam* p, int n_p,
                                                      int operand, RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M", 2);
    const int64_t lq = pi(p, n_p, "local_q", 2048);
    const int64_t g  = pi(p, n_p, "group", 256);
    if (M < 2 || lq < 1024 || (lq % 1024) != 0 || (g != 128 && g != 256))
        return RAD_E_UNSUPPORTED;
    const int64_t rn = (M + 1) / 2;
    const RadOpdDesc l[4] = {
        opd((uint32_t)RAD_I8,  rn, 2 * lq),
        opd((uint32_t)RAD_F32, rn, (2 * lq) / g),
        opd((uint32_t)RAD_I8,  M, lq),
        opd((uint32_t)RAD_F32, M, lq / g),
    };
    return pick(out, operand, l, 4);
}

/* ================================================= i8a8h g=128 fragment layout & shape hooks */
namespace {

RadOpdDesc opd_sigm(uint32_t dt, int64_t d0, int64_t d1) {
    RadOpdDesc d = opd(dt, d0, d1);
    d.fill = RAD_FILL_SIGMOID;
    return d;
}

const char* ps(const RadParam* p, int n_p, const char* k) {
    return rad_param_gets(p, n_p, k, nullptr);
}

template <typename Move>
void nemo_i8_frag_walk(int64_t N, int64_t K, Move move) {
    const int64_t ksuper = K / 64;
    int64_t at = 0;
    for (int64_t rt = 0; rt < N / 16; ++rt) {
        for (int64_t ks = 0; ks < ksuper; ++ks) {
            for (int64_t lane = 0; lane < 32; ++lane) {
                for (int64_t t = 0; t < 4; ++t, at += 8) {
                    const int64_t row = rt * 16 + (lane & 15);
                    const int64_t k   = ks * 64 + t * 16 + (lane >> 4) * 8;
                    move(at, row * K + k);
                }
            }
        }
    }
}

bool nemo_i8h_enc_ok(const RadEncoding* e) {
    if (!e || !rad_enc_is(e, "affine")) return false;
    if (std::strncmp(e->transform, "fwht128", RAD_ENC_STR) != 0) return false;
    if (e->n_planes != 2) return false;
    if (e->plane[0].dtype != RAD_I8 || e->plane[0].block[1] != 1) return false;
    const int s = rad_enc_find(e, "scale");
    return s >= 0 && e->plane[s].dtype == RAD_BF16 && e->plane[s].kind == RAD_PLANE_TILED &&
           e->plane[s].block[0] == 1 && e->plane[s].block[1] == 128;
}

bool nemo_iq8r_enc_ok(const RadEncoding* e) {
    if (!e || !rad_enc_is(e, "affine")) return false;
    if (std::strncmp(e->transform, "fwht128", RAD_ENC_STR) != 0) return false;
    if (e->n_planes != 3) return false;
    if (e->plane[0].dtype != RAD_I8 || e->plane[0].block[1] != 1) return false;
    const int s  = rad_enc_find(e, "scale");
    const int s2 = rad_enc_find(e, "scale.1");
    return s >= 0 && e->plane[s].dtype == RAD_U8 && e->plane[s].kind == RAD_PLANE_TILED &&
           e->plane[s].block[0] == 1 && e->plane[s].block[1] == 256 &&
           s2 >= 0 && e->plane[s2].dtype == RAD_BF16 && e->plane[s2].kind == RAD_PLANE_TILED &&
           e->plane[s2].block[0] == 1 && e->plane[s2].block[1] == 0;
}

bool nemo_enc_selects1(const RadEncoding* e, const int* sel, int n, const char* role) {
    if (!e || !sel || n != 1 || sel[0] < 0 || sel[0] >= e->n_planes) return false;
    return std::strncmp(e->plane[sel[0]].role, role, RAD_ENC_STR) == 0;
}

bool nemo_enc_selects2(const RadEncoding* e, const int* sel, int n,
                       const char* r0, const char* r1) {
    if (!e || !sel || n != 2) return false;
    if (sel[0] < 0 || sel[0] >= e->n_planes || sel[1] < 0 || sel[1] >= e->n_planes) return false;
    return std::strncmp(e->plane[sel[0]].role, r0, RAD_ENC_STR) == 0 &&
           std::strncmp(e->plane[sel[1]].role, r1, RAD_ENC_STR) == 0;
}

}  /* namespace */

extern "C" int r4d_shape_nemo_gemm_i8a8_kpar2(const RadParam* p, int n_p,
                                              int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M", 1);
    const int64_t N = pi(p, n_p, "N", 3072);
    const int64_t K = pi(p, n_p, "K", 384);
    const int64_t g = pi(p, n_p, "group", 128);
    const char* dt  = ps(p, n_p, "dtype");
    if (M < 1 || M > 32 || (g != 128 && g != 256) ||
        !r4d_nemo_i8_kpar2_pick_flash(N, K, g, 1, 1, 0, nullptr, nullptr, nullptr))
        return RAD_E_UNSUPPORTED;
    const bool tall_ok = (g == 128) &&
                         ((N == 3072 && (K == 384 || K == 768)) ||
                          (N == 5632 && (K == 384 || K == 640)));
    if (M > 16 && !tall_ok)
        return RAD_E_UNSUPPORTED;
    if (dt && std::strcmp(dt, "i8a8h") != 0) return RAD_E_UNSUPPORTED;
    const int64_t kb = K / g;
    const RadOpdDesc l[7] = {
        opd((uint32_t)RAD_I8, M, K),
        opd_sigm((uint32_t)RAD_F32, M, kb),
        opd((uint32_t)RAD_I8, N, K),
        opd_sigm((uint32_t)RAD_BF16, N, kb),
        opd((uint32_t)RAD_BF16, M, N),
        opd_absent(),
        opd_absent(),
    };
    return pick(out, operand, l, 7);
}

extern "C" int r4d_shape_nemo_gemm_i8a8_relu2_had_i8g(const RadParam* p, int n_p,
                                                      int operand, RadOpdDesc* out) {
    const int64_t M     = pi(p, n_p, "M", 1);
    const int64_t N     = pi(p, n_p, "N", 2048);
    const int64_t K     = pi(p, n_p, "K", 3072);
    const int64_t g     = pi(p, n_p, "group", 128);
    const int64_t out_g = pi(p, n_p, "out_group", (N % g == 0) ? g : 128);
    const char* dt      = ps(p, n_p, "dtype");
    const bool ok_nano  = (K == 3072 && (N == 1024 || N == 2048 || N == 3072 ||
                                         N == 4096 || N == 6144 || N == 12288));
    const bool ok_flash = (K == 5632 && (N == 896 || N == 1792 || N == 2816 || N == 5632));
    if (M < 1 || M > 16 || (!ok_nano && !ok_flash) ||
        (g != 128 && g != 256) || (K % g) != 0 ||
        (out_g != 128 && out_g != 256) || (N % out_g) != 0)
        return RAD_E_UNSUPPORTED;
    if (dt && std::strcmp(dt, "i8a8h") != 0) return RAD_E_UNSUPPORTED;
    const int64_t kb = K / g;
    const int64_t nb = N / out_g;
    const RadOpdDesc l[7] = {
        opd((uint32_t)RAD_I8, M, K),
        opd_sigm((uint32_t)RAD_F32, M, kb),
        opd((uint32_t)RAD_I8, N, K),
        opd_sigm((uint32_t)RAD_BF16, N, kb),
        opd((uint32_t)RAD_I8, M, N),
        opd_sigm((uint32_t)RAD_F32, M, nb),
        opd((uint32_t)RAD_BF16, M, N),
    };
    return pick(out, operand, l, 7);
}

extern "C" int r4d_shape_nemo_dsa_token_score(const RadParam* p, int n_p, int operand,
                                              RadOpdDesc* out) {
    const int64_t M    = pi(p, n_p, "M", 1);
    const int64_t n    = pi(p, n_p, "n", 128);
    const int64_t h    = pi(p, n_p, "heads", 4);
    const int64_t bs   = pi(p, n_p, "block_size", 16);
    const int64_t seqs = pi(p, n_p, "seqs", 1);
    if (M <= 0 || n != 128 || (h != 4 && h != 8) || bs <= 0 || seqs <= 0)
        return RAD_E_UNSUPPORTED;
    const int64_t pages = 64;
    const int64_t nb = (256 + bs - 1) / bs;
    const int64_t cols = nb * bs;
    const RadOpdDesc l[9] = {
        opd((uint32_t)RAD_F8E4M3, M, h, n),
        opd((uint32_t)RAD_F32,    M, h),
        opd((uint32_t)RAD_F32,    M, h),
        opd((uint32_t)RAD_U8,     pages, 1, bs, 132),
        opd_idx(seqs, nb, pages),
        opd_idx(M, 0, cols),
        opd_idx(seqs + 1, 0, M + 1),
        opd((uint32_t)RAD_F32,    M, cols),
        opd_absent(),
    };
    return pick(out, operand, l, 9);
}

extern "C" int r4d_layout_nemo_i8h_block(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* pl, int n, RadLayout* out) {
    if (!out || !pl) return RAD_E_INVAL;
    if (operand != 2 && operand != 3) return RAD_E_UNSUPPORTED;
    const int64_t N = pi(p, n_p, "N", 0);
    const int64_t K = pi(p, n_p, "K", 0);
    const int64_t g = pi(p, n_p, "group", 128);
    const char* dt  = ps(p, n_p, "dtype");
    if (N <= 0 || K <= 0 || (g != 128 && g != 256) || (N % 16) != 0 || (K % g) != 0)
        return RAD_E_SHAPE;
    const bool wide = (g == 256);
    if (!dt || std::strcmp(dt, "i8a8h") != 0 ||
        !(wide ? nemo_iq8r_enc_ok(enc) : nemo_i8h_enc_ok(enc)))
        return RAD_E_DTYPE;
    const int64_t sk = K / g;
    std::memset(out, 0, sizeof(*out));
    out->rank  = 2;
    out->align = 16;
    if (operand == 3) {
        if (wide) {
            if (!nemo_enc_selects2(enc, sel, n, "scale", "scale.1") ||
                pl[0].rank != 2 || pl[0].shape[0] != N || pl[0].shape[1] != sk ||
                pl[1].rank != 2 || pl[1].shape[0] != N || pl[1].shape[1] != 1)
                return RAD_E_SHAPE;
            out->tag = "r4d.iq8r.s.t16";
        } else {
            if (!nemo_enc_selects1(enc, sel, n, "scale") ||
                pl[0].rank != 2 || pl[0].shape[0] != N || pl[0].shape[1] != sk)
                return RAD_E_SHAPE;
            out->tag = "r4d.i8.s.t16";
        }
        out->dtype    = RAD_BF16;
        out->shape[0] = N;
        out->shape[1] = sk;
        out->bytes    = N * sk * 2;
        return RAD_OK;
    }
    if (!nemo_enc_selects1(enc, sel, n, "codes") ||
        pl[0].rank != 2 || pl[0].shape[0] != N || pl[0].shape[1] != K)
        return RAD_E_SHAPE;
    out->tag      = "r4d.i8h.w.frag64";
    out->dtype    = RAD_I8;
    out->shape[0] = N;
    out->shape[1] = K;
    out->bytes    = N * K;
    return RAD_OK;
}

extern "C" int r4d_relayout_nemo_i8h_block(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const RadTensor* pl, int n, void* dst,
                                           int64_t dst_bytes) {
    RadLayout L;
    const int rc = r4d_layout_nemo_i8h_block(p, n_p, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !pl[0].data || !dst) return RAD_E_SHAPE;
    if (operand == 3) {
        const int64_t N = pl[0].shape[0], nkb = pl[0].shape[1];
        uint16_t* d = (uint16_t*)dst;
        if (n == 2) {
            /* IQ8R: multiply per-(row, 256) u8 scale by per-row bf16 scale.1 into bf16. */
            if (!pl[1].data) return RAD_E_SHAPE;
            const int64_t s1_ld = pl[0].stride[0];
            const int64_t s2_ld = (pl[1].rank >= 2) ? pl[1].stride[0] : 1;
            for (int64_t r = 0; r < N; ++r) {
                const uint8_t* s1 = (const uint8_t*)pl[0].data + (size_t)r * (size_t)s1_ld;
                const float s2 = rad_load_f32(pl[1].data, RAD_BF16, r * s2_ld);
                for (int64_t kb = 0; kb < nkb; ++kb)
                    rad_store_f32(d, RAD_BF16, ((r / 16) * nkb + kb) * 16 + (r % 16),
                                  (float)s1[kb] * s2);
            }
            return RAD_OK;
        }
        const uint16_t* s = (const uint16_t*)pl[0].data;
        for (int64_t r = 0; r < N; ++r)
            for (int64_t kb = 0; kb < nkb; ++kb)
                d[((r / 16) * nkb + kb) * 16 + (r % 16)] = s[r * nkb + kb];
        return RAD_OK;
    }
    const uint8_t* s = (const uint8_t*)pl[0].data;
    uint8_t* d = (uint8_t*)dst;
    nemo_i8_frag_walk(pl[0].shape[0], pl[0].shape[1],
                      [&](int64_t at, int64_t from) { std::memcpy(d + at, s + from, 8); });
    return RAD_OK;
}

extern "C" int r4d_unrelayout_nemo_i8h_block(const RadParam* p, int n_p, int operand,
                                             const RadEncoding* enc, const int* sel,
                                             const void* src, int64_t src_bytes,
                                             const RadTensor* pl, int n) {
    RadLayout L;
    const int rc = r4d_layout_nemo_i8h_block(p, n_p, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !pl[0].data || !src) return RAD_E_SHAPE;
    if (operand == 3) {
        if (n == 2) return RAD_E_UNSUPPORTED;
        const int64_t N = pl[0].shape[0], nkb = pl[0].shape[1];
        const uint16_t* s = (const uint16_t*)src;
        uint16_t* d = (uint16_t*)pl[0].data;
        for (int64_t r = 0; r < N; ++r)
            for (int64_t kb = 0; kb < nkb; ++kb)
                d[r * nkb + kb] = s[((r / 16) * nkb + kb) * 16 + (r % 16)];
        return RAD_OK;
    }
    const uint8_t* s = (const uint8_t*)src;
    uint8_t* d = (uint8_t*)pl[0].data;
    nemo_i8_frag_walk(pl[0].shape[0], pl[0].shape[1],
                      [&](int64_t at, int64_t from) { std::memcpy(d + from, s + at, 8); });
    return RAD_OK;
}

extern "C" int r4d_shape_nemo_gdp_clamp_a(const RadParam* p, int n_p,
                                          int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M", 1);
    const int64_t H = pi(p, n_p, "heads", 10);
    if (M < 1 || H < 1) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[3] = {
        opd((uint32_t)RAD_BF16, M, H),
        opd((uint32_t)RAD_F32,  H),
        opd((uint32_t)RAD_F32,  H),
    };
    return pick(out, operand, l, 3);
}

extern "C" int r4d_shape_nemo_router_sigmoid_topk(const RadParam* p, int n_p,
                                                  int operand, RadOpdDesc* out) {
    const int64_t M        = pi(p, n_p, "M", 1);
    const int64_t n_expert = pi(p, n_p, "n_expert", 512);
    const int64_t top_k    = pi(p, n_p, "top_k", 10);
    if (M < 1 || n_expert < 1 || n_expert > 512 || top_k < 1 || top_k > 32)
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[4] = {
        opd((uint32_t)RAD_F32, M, n_expert),
        opd((uint32_t)RAD_F32, n_expert),
        opd((uint32_t)RAD_I32, M, top_k),
        opd((uint32_t)RAD_F32, M, top_k),
    };
    return pick(out, operand, l, 4);
}

extern "C" int r4d_shape_nemo_router_sigmoid_topk_scatter(const RadParam* p, int n_p,
                                                          int operand, RadOpdDesc* out) {
    const int64_t M        = pi(p, n_p, "M", 1);
    const int64_t n_expert = pi(p, n_p, "n_expert", 512);
    const int64_t n_local  = pi(p, n_p, "n_local", n_expert);
    const int64_t top_k    = pi(p, n_p, "top_k", 10);
    if (M < 1 || n_expert < 1 || n_expert > 512 || n_local < 1 ||
        top_k < 1 || top_k > 32 || M * top_k > 1024)
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[9] = {
        opd((uint32_t)RAD_F32,  M, n_expert),
        opd((uint32_t)RAD_F32,  n_expert),
        opd((uint32_t)RAD_I32,  M, top_k),
        opd((uint32_t)RAD_F32,  M, top_k),
        opd((uint32_t)RAD_I32,  M * top_k),
        opd((uint32_t)RAD_I32,  n_local + 1),
        opd((uint32_t)RAD_I32,  n_local),
        opd((uint32_t)RAD_BF16, M, 1),
        opd((uint32_t)RAD_I32,  M * top_k),
    };
    return pick(out, operand, l, 9);
}

extern "C" int r4d_shape_nemo_sdsa_tp_q_exchange(const RadParam* p, int n_p,
                                                 int operand, RadOpdDesc* out) {
    const int64_t W  = pi(p, n_p, "world_size", 4);
    const int64_t M  = pi(p, n_p, "M", 4);
    const int64_t lq = pi(p, n_p, "local_q", 2048);
    if ((W != 4 && W != 8) || M < 2 || lq < 256 || (lq % 256) != 0)
        return RAD_E_UNSUPPORTED;
    const int64_t rn = (M + W - 1) / W;
    const RadOpdDesc l[2] = {
        opd((uint32_t)RAD_BF16, M, lq),
        opd((uint32_t)RAD_BF16, rn, W * lq),
    };
    return pick(out, operand, l, 2);
}

extern "C" int r4d_shape_nemo_sdsa_tp_o_exchange_i8g(const RadParam* p, int n_p,
                                                     int operand, RadOpdDesc* out) {
    const int64_t W  = pi(p, n_p, "world_size", 4);
    const int64_t M  = pi(p, n_p, "M", 4);
    const int64_t lq = pi(p, n_p, "local_q", 2048);
    const int64_t g  = pi(p, n_p, "group", 256);
    if ((W != 4 && W != 8) || M < 2 || lq < 256 || (lq % 256) != 0 ||
        (g != 128 && g != 256) || ((lq / g) % 4) != 0)
        return RAD_E_UNSUPPORTED;
    const int64_t rn = (M + W - 1) / W;
    const RadOpdDesc l[4] = {
        opd((uint32_t)RAD_I8,  rn, W * lq),
        opd((uint32_t)RAD_F32, rn, (W * lq) / g),
        opd((uint32_t)RAD_I8,  M, lq),
        opd((uint32_t)RAD_F32, M, lq / g),
    };
    return pick(out, operand, l, 4);
}

extern "C" int r4d_shape_nemo_mtp_join_norm_had_quant_i8g(const RadParam* p, int n_p,
                                                          int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M", 1);
    const int64_t n = pi(p, n_p, "n", 5632);
    const int64_t g = pi(p, n_p, "group", 256);
    if (M <= 0 || (n != 3072 && n != 5632) || (g != 128 && g != 256))
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[8] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_BF16, M, n),
        opd_idx(M, 0, M),
        opd((uint32_t)RAD_F32,  n),
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_I8,   M, n),
        opd((uint32_t)RAD_F32,  M, n / g),
        opd((uint32_t)RAD_BF16, M, n),
    };
    return pick(out, operand, l, 8);
}

extern "C" int r4d_shape_nemo_ar_rmsnorm_had_quant_i8g(const RadParam* p, int n_p,
                                                       int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M", 1);
    const int64_t n = pi(p, n_p, "n", 1536);
    const int64_t g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || (g != 128 && g != 256) || (n % g) != 0)
        return RAD_E_UNSUPPORTED;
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
