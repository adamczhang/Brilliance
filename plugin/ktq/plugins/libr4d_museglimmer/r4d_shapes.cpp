// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_shapes.cpp -- pure host operand shape hooks for libr4d_museglimmer (ABI 53). */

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
                      bool gated, bool tree, bool rot = false) {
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
    const int suh_idx  = tree ? 10 : 9;

    if (operand == 0 || (gated && operand == 7))
        return set_2d(out, RAD_BF16, rows, nh * hd);
    if (operand == out_idx)
        return set_2d(out, rot ? RAD_F16 : RAD_BF16, rows, nh * hd);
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
    if (rot && operand == suh_idx) return set_2d(out, RAD_F16, 1, nh * hd);
    return RAD_E_INVAL;
}

/* Shared layout check matching ktqi's "ktqi.f16.vec" form for suh / suh.1 planes.
 * Returns RAD_OK with *out_bytes set when the weight is a ktqi suh plane, RAD_E_UNSUPPORTED for
 * plain FP16 weights (read as-is), or an error for mismatched encodings/shapes. */
int muse_suh_check(int64_t expected_k, const RadEncoding* enc, const int* sel,
                   const RadTensor* planes, int n_sel, int64_t* out_bytes) {
    if (!enc || n_sel != 1 || !sel || !planes || sel[0] < 0 || sel[0] >= (int)enc->n_planes)
        return RAD_E_UNSUPPORTED;
    const char* role = enc->plane[sel[0]].role;
    const bool is_suh = (std::strcmp(role, "suh") == 0 || std::strcmp(role, "suh.1") == 0);
    if (!is_suh) {
        if (rad_enc_is(enc, "plain") && planes[0].dtype == RAD_F16) return RAD_E_UNSUPPORTED;
        return RAD_E_DTYPE;
    }
    if (planes[0].dtype != RAD_F16 || planes[0].rank != 2) return RAD_E_DTYPE;
    const int64_t numel = planes[0].shape[0] * planes[0].shape[1];
    if (numel < 128 || (numel & 127) != 0) return RAD_E_SHAPE;
    if (expected_k > 0 && numel != expected_k) return RAD_E_SHAPE;
    if (out_bytes) *out_bytes = numel * 2;
    return RAD_OK;
}

int muse_suh_layout(int64_t expected_k, const RadEncoding* enc, const int* sel,
                    const RadTensor* planes, int n_sel, RadLayout* out) {
    int64_t bytes = 0;
    const int rc = muse_suh_check(expected_k, enc, sel, planes, n_sel, &bytes);
    if (rc != RAD_OK) return rc;
    if (!out) return RAD_E_INVAL;
    std::memset(out, 0, sizeof *out);
    out->rank     = 2;
    out->shape[0] = planes[0].shape[0];
    out->shape[1] = planes[0].shape[1];
    out->align    = 256;
    out->tag      = "ktqi.f16.vec";
    out->dtype    = RAD_F16;
    out->bytes    = bytes;
    return RAD_OK;
}

int muse_suh_relayout(int64_t expected_k, const RadEncoding* enc, const int* sel,
                      const RadTensor* planes, int n_sel, void* dst, int64_t dst_bytes) {
    int64_t bytes = 0;
    const int rc = muse_suh_check(expected_k, enc, sel, planes, n_sel, &bytes);
    if (rc != RAD_OK) return rc;
    if (!dst || !planes[0].data || dst_bytes < bytes) return RAD_E_INVAL;
    std::memcpy(dst, planes[0].data, (size_t)bytes);
    return RAD_OK;
}

int muse_suh_unrelayout(int64_t expected_k, const RadEncoding* enc, const int* sel,
                        const void* src, int64_t src_bytes,
                        const RadTensor* planes, int n_sel) {
    int64_t bytes = 0;
    const int rc = muse_suh_check(expected_k, enc, sel, planes, n_sel, &bytes);
    if (rc != RAD_OK) return rc;
    if (!src || !planes[0].data || src_bytes < bytes) return RAD_E_INVAL;
    std::memcpy(planes[0].data, src, (size_t)bytes);
    return RAD_OK;
}

int64_t attn_rot_expected_k(const RadParam* p, int n_p) {
    const int64_t hd = rad_param_geti(p, n_p, "head_dim", 128);
    const int64_t nh = rad_param_geti(p, n_p, "n_head", 0);
    return (nh > 0 && hd > 0) ? (nh * hd) : 0;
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
        case 5: return RAD_E_UNSUPPORTED;  /* Wave 17 optional pf_w: unconstrained weight */
        default: return RAD_E_INVAL;
    }
}

extern "C" int r4d_shape_muse_attn_paged_gate(const RadParam* p, int n_p,
                                              int operand, RadOpdDesc* out) {
    return shape_attn_common(p, n_p, operand, out, true, false, false);
}

extern "C" int r4d_shape_muse_attn_paged_gate_rot(const RadParam* p, int n_p,
                                                  int operand, RadOpdDesc* out) {
    return shape_attn_common(p, n_p, operand, out, true, false, true);
}

extern "C" int r4d_shape_muse_attn_paged_gate_tree(const RadParam* p, int n_p,
                                                   int operand, RadOpdDesc* out) {
    return shape_attn_common(p, n_p, operand, out, true, true, false);
}

extern "C" int r4d_shape_muse_attn_paged_gate_tree_rot(const RadParam* p, int n_p,
                                                       int operand, RadOpdDesc* out) {
    return shape_attn_common(p, n_p, operand, out, true, true, true);
}

extern "C" int r4d_shape_muse_attn_qrow_tree(const RadParam* p, int n_p,
                                             int operand, RadOpdDesc* out) {
    return shape_attn_common(p, n_p, operand, out, false, true, false);
}

extern "C" int r4d_shape_muse_attn_paged(const RadParam* p, int n_p,
                                         int operand, RadOpdDesc* out) {
    return shape_attn_common(p, n_p, operand, out, false, false, false);
}

extern "C" int r4d_shape_muse_ar_post_norm_add(const RadParam* p, int n_p,
                                               int operand, RadOpdDesc* out) {
    return r4d_shape_muse_post_norm_add(p, n_p, operand, out);
}

extern "C" int r4d_shape_muse_ar_sandwich_norm(const RadParam* p, int n_p,
                                               int operand, RadOpdDesc* out) {
    return r4d_shape_muse_sandwich_norm(p, n_p, operand, out);
}

extern "C" int r4d_shape_muse_ar_sandwich_norm_rot(const RadParam* p, int n_p,
                                                   int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M      = rad_param_getdim(p, n_p, "M", 0);
    const int64_t n      = rad_param_geti(p, n_p, "n", 0);
    const int64_t planes = rad_param_geti(p, n_p, "planes", 1);
    if (M < 1 || n < 128 || (n & 127) != 0 || planes < 1 || planes > 4) return RAD_E_SHAPE;
    switch (operand) {
        case 0: return set_2d(out, RAD_BF16, M, n);
        case 1: return set_2d(out, RAD_BF16, M, n);
        case 2: return set_1d(out, RAD_F32, n);
        case 3: return set_1d(out, RAD_F32, n);
        case 4:
        case 5:
        case 6:
        case 7: return set_2d(out, RAD_F16, 1, n);
        case 8: return set_2d(out, RAD_F16, M, planes * n);
        case 9: return set_2d(out, RAD_BF16, M, n);
        case 10: return RAD_E_UNSUPPORTED;  /* Wave 17 optional pf_w: unconstrained weight */
        default: return RAD_E_INVAL;
    }
}

extern "C" int r4d_shape_muse_sandwich_norm_rot(const RadParam* p, int n_p,
                                                int operand, RadOpdDesc* out) {
    return r4d_shape_muse_ar_sandwich_norm_rot(p, n_p, operand, out);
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

extern "C" int r4d_layout_muse_attn_gate_rot(const RadParam* p, int n_p, int operand,
                                             const RadEncoding* enc, const int* sel,
                                             const RadTensor* planes, int n_sel, RadLayout* out) {
    if (operand != 9) return RAD_E_UNSUPPORTED;
    return muse_suh_layout(attn_rot_expected_k(p, n_p), enc, sel, planes, n_sel, out);
}

extern "C" int r4d_relayout_muse_attn_gate_rot(const RadParam* p, int n_p, int operand,
                                               const RadEncoding* enc, const int* sel,
                                               const RadTensor* planes, int n_sel,
                                               void* dst, int64_t dst_bytes) {
    if (operand != 9) return RAD_E_UNSUPPORTED;
    return muse_suh_relayout(attn_rot_expected_k(p, n_p), enc, sel, planes, n_sel, dst, dst_bytes);
}

extern "C" int r4d_unrelayout_muse_attn_gate_rot(const RadParam* p, int n_p, int operand,
                                                 const RadEncoding* enc, const int* sel,
                                                 const void* src, int64_t src_bytes,
                                                 const RadTensor* planes, int n_sel) {
    if (operand != 9) return RAD_E_UNSUPPORTED;
    return muse_suh_unrelayout(attn_rot_expected_k(p, n_p), enc, sel, src, src_bytes, planes, n_sel);
}

extern "C" int r4d_layout_muse_attn_gate_tree_rot(const RadParam* p, int n_p, int operand,
                                                  const RadEncoding* enc, const int* sel,
                                                  const RadTensor* planes, int n_sel,
                                                  RadLayout* out) {
    if (operand != 10) return RAD_E_UNSUPPORTED;
    return muse_suh_layout(attn_rot_expected_k(p, n_p), enc, sel, planes, n_sel, out);
}

extern "C" int r4d_relayout_muse_attn_gate_tree_rot(const RadParam* p, int n_p, int operand,
                                                    const RadEncoding* enc, const int* sel,
                                                    const RadTensor* planes, int n_sel,
                                                    void* dst, int64_t dst_bytes) {
    if (operand != 10) return RAD_E_UNSUPPORTED;
    return muse_suh_relayout(attn_rot_expected_k(p, n_p), enc, sel, planes, n_sel, dst, dst_bytes);
}

extern "C" int r4d_unrelayout_muse_attn_gate_tree_rot(const RadParam* p, int n_p, int operand,
                                                      const RadEncoding* enc, const int* sel,
                                                      const void* src, int64_t src_bytes,
                                                      const RadTensor* planes, int n_sel) {
    if (operand != 10) return RAD_E_UNSUPPORTED;
    return muse_suh_unrelayout(attn_rot_expected_k(p, n_p), enc, sel, src, src_bytes, planes, n_sel);
}

extern "C" int r4d_layout_muse_ar_sandwich_norm(const RadParam* p, int n_p, int operand,
                                                const RadEncoding* enc, const int* sel,
                                                const RadTensor* planes, int n_sel,
                                                RadLayout* out) {
    (void)p; (void)n_p; (void)enc; (void)sel; (void)planes; (void)n_sel; (void)out;
    /* Operand 5 is optional pf_w (read-only L2 warm, layout-agnostic). */
    return (operand == 5) ? RAD_LAYOUT_ANY : RAD_E_UNSUPPORTED;
}

extern "C" int r4d_layout_muse_ar_sandwich_norm_rot(const RadParam* p, int n_p, int operand,
                                                    const RadEncoding* enc, const int* sel,
                                                    const RadTensor* planes, int n_sel,
                                                    RadLayout* out) {
    /* Operand 10 is optional pf_w (read-only L2 warm, layout-agnostic). */
    if (operand == 10) return RAD_LAYOUT_ANY;
    if (operand < 4 || operand > 7) return RAD_E_UNSUPPORTED;
    return muse_suh_layout(rad_param_geti(p, n_p, "n", 0), enc, sel, planes, n_sel, out);
}

extern "C" int r4d_relayout_muse_ar_sandwich_norm_rot(const RadParam* p, int n_p, int operand,
                                                      const RadEncoding* enc, const int* sel,
                                                      const RadTensor* planes, int n_sel,
                                                      void* dst, int64_t dst_bytes) {
    if (operand < 4 || operand > 7) return RAD_E_UNSUPPORTED;
    return muse_suh_relayout(rad_param_geti(p, n_p, "n", 0), enc, sel, planes, n_sel, dst, dst_bytes);
}

extern "C" int r4d_unrelayout_muse_ar_sandwich_norm_rot(const RadParam* p, int n_p, int operand,
                                                        const RadEncoding* enc, const int* sel,
                                                        const void* src, int64_t src_bytes,
                                                        const RadTensor* planes, int n_sel) {
    if (operand < 4 || operand > 7) return RAD_E_UNSUPPORTED;
    return muse_suh_unrelayout(rad_param_geti(p, n_p, "n", 0), enc, sel, src, src_bytes, planes, n_sel);
}
