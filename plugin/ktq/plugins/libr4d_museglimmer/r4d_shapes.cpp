// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_shapes.cpp -- pure host operand shape hooks for libr4d_museglimmer (ABI 52). */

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

int shape_attn_common(const RadParam* p, int n_p, int operand, RadOpdDesc* out,
                      bool gated, bool tree) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t ql  = rad_param_getdim(p, n_p, "q_len", 1);
    const int64_t hd  = rad_param_geti(p, n_p, "head_dim", 0);
    const int64_t gqa = rad_param_geti(p, n_p, "gqa", 0);
    const int64_t bs  = rad_param_geti(p, n_p, "block_size", 16);
    const int64_t nh  = rad_param_geti(p, n_p, "n_head", gqa);
    const int64_t ns  = rad_param_geti(p, n_p, "max_seqs", 1);
    const int64_t ctx = rad_param_geti(p, n_p, "max_ctx", ql > bs ? ql : bs);
    const char*   kvd = r4d_pgets(p, n_p, "kv_dtype");
    if (ql < 1 || hd != 128 || gqa < 1 || bs != 16 || nh < gqa || (nh % gqa) != 0 || ns < 1 ||
        ctx < 1 || !kvd)
        return RAD_E_SHAPE;
    const uint32_t kvdt = rad_dtype_parse(kvd);
    if (kvdt != RAD_BF16 && kvdt != RAD_I8) return RAD_E_DTYPE;

    const int64_t kvh  = nh / gqa;
    const int64_t rows = ns * ql;
    const int64_t nblk = (ctx + bs - 1) / bs;
    const int out_idx  = gated ? 8 : 7;
    const int tpar_idx = gated ? 9 : 8;

    if (operand == 0 || operand == out_idx || (gated && operand == 7))
        return set_2d(out, RAD_BF16, rows, nh * hd);
    if (operand == 1) {
        std::memset(out, 0, sizeof *out);
        out->dtype    = kvdt;
        out->rank     = 4;
        out->shape[0] = ns * nblk;
        out->shape[1] = kvh;
        out->shape[2] = bs;
        out->shape[3] = (kvdt == RAD_I8) ? (2 * hd + 4) : (2 * hd);
        return RAD_OK;
    }
    if (operand == 2) return set_2d(out, RAD_I32, ns, nblk);
    if (operand == 3) return set_1d(out, RAD_I32, ns);
    if (operand == 4 || operand == 5) return RAD_E_UNSUPPORTED;
    if (operand == 6) return set_1d(out, RAD_I32, ns + 1);
    if (tree && operand == tpar_idx) return set_1d(out, RAD_I32, rows);
    return RAD_E_INVAL;
}

}  /* namespace */

extern "C" int r4d_shape_muse_rope_table(const RadParam* p, int n_p,
                                         int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M  = rad_param_getdim(p, n_p, "M", 0);
    const int64_t hd = rad_param_geti(p, n_p, "head_dim", 0);
    if (M < 1 || hd != 128) return RAD_E_SHAPE;
    switch (operand) {
        case 0: return set_1d(out, RAD_I32, M);
        case 1: return set_2d(out, RAD_F32, M, hd);
        default: return RAD_E_INVAL;
    }
}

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
        case 6:
            if (rot == 0) return RAD_E_UNSUPPORTED;
            return set_2d(out, RAD_F32, M, hd);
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

extern "C" int r4d_shape_muse_attn_paged_gate(const RadParam* p, int n_p,
                                              int operand, RadOpdDesc* out) {
    return shape_attn_common(p, n_p, operand, out, true, false);
}

extern "C" int r4d_shape_muse_attn_paged_gate_tree(const RadParam* p, int n_p,
                                                   int operand, RadOpdDesc* out) {
    return shape_attn_common(p, n_p, operand, out, true, true);
}

extern "C" int r4d_shape_muse_attn_qrow_tree(const RadParam* p, int n_p,
                                             int operand, RadOpdDesc* out) {
    return shape_attn_common(p, n_p, operand, out, false, true);
}

extern "C" int r4d_shape_muse_attn_paged(const RadParam* p, int n_p,
                                         int operand, RadOpdDesc* out) {
    return shape_attn_common(p, n_p, operand, out, false, false);
}

extern "C" int r4d_shape_muse_ar_post_norm_add(const RadParam* p, int n_p,
                                               int operand, RadOpdDesc* out) {
    return r4d_shape_muse_post_norm_add(p, n_p, operand, out);
}

extern "C" int r4d_shape_muse_ar_sandwich_norm(const RadParam* p, int n_p,
                                               int operand, RadOpdDesc* out) {
    return r4d_shape_muse_sandwich_norm(p, n_p, operand, out);
}

extern "C" int r4d_shape_muse_logit_softcap(const RadParam* p, int n_p,
                                            int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    const int64_t n = rad_param_geti(p, n_p, "n", 0);
    const char* dts = r4d_pgets(p, n_p, "dtype");
    if (M < 1 || n < 1 || !dts) return RAD_E_SHAPE;
    const uint32_t dt = rad_dtype_parse(dts);
    if (dt != RAD_F32) return RAD_E_DTYPE;
    if (operand == 0 || operand == 1) return set_2d(out, dt, M, n);
    return RAD_E_INVAL;
}

extern "C" int r4d_shape_muse_logits_gemm_softcap(const RadParam* p, int n_p,
                                                  int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M       = rad_param_getdim(p, n_p, "M", 0);
    const int64_t n_vocab = rad_param_geti(p, n_p, "n_vocab", 0);
    const int64_t n_embd  = rad_param_geti(p, n_p, "n_embd", 0);
    const char*   dts     = r4d_pgets(p, n_p, "dtype");
    if (M < 1 || n_vocab < 1 || n_embd < 16 || (n_embd & 15) != 0 || !dts) return RAD_E_SHAPE;
    if (rad_dtype_parse(dts) != RAD_BF16) return RAD_E_DTYPE;
    switch (operand) {
        case 0: return set_2d(out, RAD_BF16, M, n_embd);
        case 1: return set_2d(out, RAD_BF16, n_vocab, n_embd);
        case 2: return set_2d(out, RAD_F32, M, n_vocab);
        default: return RAD_E_INVAL;
    }
}

extern "C" int r4d_shape_muse_logit_rerank_bf16(const RadParam* p, int n_p,
                                                int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M       = rad_param_getdim(p, n_p, "M", 0);
    const int64_t R       = rad_param_geti(p, n_p, "R", 0);
    const int64_t n_vocab = rad_param_geti(p, n_p, "n_vocab", 0);
    const int64_t n_embd  = rad_param_geti(p, n_p, "n_embd", 0);
    const char*   dts     = r4d_pgets(p, n_p, "dtype");
    if (M < 1 || R < 1 || R > 32 || n_vocab < 1 || n_embd < 1 || !dts) return RAD_E_SHAPE;
    if (rad_dtype_parse(dts) != RAD_BF16) return RAD_E_DTYPE;
    switch (operand) {
        case 0: return set_2d(out, RAD_BF16, M, n_embd);
        case 1: return set_2d(out, RAD_BF16, n_vocab, n_embd);
        case 2: return set_2d(out, RAD_I32, M, R);
        case 3: return set_2d(out, RAD_I32, M, R);
        case 4: return set_2d(out, RAD_F32, M, R);
        case 5: {
            std::memset(out, 0, sizeof *out);
            out->dtype    = RAD_F32;
            out->rank     = 3;
            out->shape[0] = M;
            out->shape[1] = R;
            out->shape[2] = 2;
            return RAD_OK;
        }
        default: return RAD_E_INVAL;
    }
}

extern "C" int r4d_layout_muse_logit_rerank_bf16(const RadParam* p, int n_p, int operand,
                                                 const RadEncoding* enc, const int* sel,
                                                 const RadTensor* planes, int n_sel,
                                                 RadLayout* out) {
    (void)p; (void)n_p; (void)sel; (void)planes; (void)out;
    if (operand != 1 || !enc) return RAD_E_UNSUPPORTED;
    /* Accept only plain single-plane BF16 as stored; reject quantized heads (i8, fp8, iqr) so
     * stock libr4d logit_rerank_i8 / logit_rerank / logit_rerank_iqr remain selected for them. */
    if (n_sel == 1 && rad_enc_is(enc, "plain") && enc->n_planes == 1 &&
        enc->plane[0].dtype == RAD_BF16)
        return RAD_E_UNSUPPORTED;
    return RAD_E_DTYPE;
}
