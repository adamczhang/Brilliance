#include "solokvk.h"
#include "rad_abi_layout.h"

#include <cmath>

namespace {
constexpr int64_t G = 2, HD = 256, DR = 64, DN = 192, H = 16;
constexpr int64_t INR = G * DR, INN = G * DN, INV = G * HD;
bool mat2(const RadTensor* t, uint32_t dt, int64_t rows, int64_t cols) {
    return t && t->data && t->dtype == dt && t->rank == 2 && t->shape[0] == rows &&
           t->shape[1] == cols && t->stride[0] == cols && t->stride[1] == 1;
}
bool mat2cols(const RadTensor* t, int64_t rows, int64_t cols, int64_t* ld) {
    if (!t || !t->data || t->dtype != RAD_BF16 || t->rank != 2 || t->shape[0] != rows ||
        t->shape[1] != cols || t->stride[1] != 1 || t->stride[0] < cols) return false;
    *ld = t->stride[0];
    return true;
}
}  // namespace

int solokvk_attn_paged_args(const RadArgs* a, SolokvAttnPagedCall* out) {
    if (!a || !out || a->n_t < 11) return RAD_E_INVAL;
    const RadTensor* q = rad_arg_in(a, 0);
    const RadTensor* k = rad_arg_in(a, 1);
    const RadTensor* v = rad_arg_in(a, 2);
    const RadTensor* kv = rad_arg_in(a, 3);
    const RadTensor* bt = rad_arg_in(a, 4);
    const RadTensor* su = rad_arg_in(a, 5);
    const RadTensor* dkr = rad_arg_in(a, 6);
    const RadTensor* dkn = rad_arg_in(a, 7);
    const RadTensor* dv = rad_arg_in(a, 8);
    const RadTensor* far = rad_arg_in(a, 9);
    const RadTensor* o = rad_arg_in(a, 10);
    const RadTensor* sel = rad_arg_in(a, 11);
    const RadTensor* ns = rad_arg_in(a, 12);
    if (!q || !k || !v || !kv || !bt || !su || !dkr || !dkn || !dv || !far || !o)
        return RAD_E_INVAL;
    if (q->rank != 2) return RAD_E_SHAPE;
    const int64_t M = q->shape[0];
    if (M <= 0 || M > 65535) return RAD_E_SHAPE;
    /* tier geometry from the declared params (also what the scratch hook sees) */
    const int64_t r_dim = rad_args_geti_or(a, "r_dim", 0);
    const int64_t d_abs = rad_args_geti_or(a, "d_abs", 0);
    const int qr = (int)rad_args_geti_or(a, "q_rope", 0);
    const int qa = (int)rad_args_geti_or(a, "q_abs", 0);
    if (r_dim <= 0 || d_abs <= 0 || (r_dim % 64) || (d_abs % 64)) return RAD_E_SHAPE;
    if (qr < 0 || qr > 2 || qa < 0 || qa > 2) return RAD_E_SHAPE;
    const int64_t row_bytes = solokvk_row_bytes(r_dim, d_abs, qr, qa);
    int64_t q_ld = 0, k_ld = 0, v_ld = 0;
    if (!mat2cols(q, M, H * HD, &q_ld) || !mat2cols(k, M, G * HD, &k_ld) ||
        !mat2cols(v, M, G * HD, &v_ld) ||
        !mat2(dkr, RAD_BF16, INR, r_dim) || !mat2(dkn, RAD_BF16, INN, d_abs) ||
        !mat2(dv, RAD_BF16, INV, d_abs) || !mat2(o, RAD_BF16, M, H * HD))
        return RAD_E_SHAPE;
    if (!kv->data || kv->dtype != RAD_U8 || kv->rank != 4 || kv->shape[0] < 1 ||
        kv->shape[1] != 1 || kv->shape[2] < 1 || kv->shape[3] != row_bytes ||
        kv->stride[3] != 1 || kv->stride[2] != row_bytes ||
        kv->stride[1] < kv->shape[2] * row_bytes || kv->shape[2] > 0x7fffffff)
        return RAD_E_SHAPE;
    if (!bt || !bt->data || bt->dtype != RAD_I32 || bt->rank != 2 || bt->shape[0] != M ||
        bt->shape[1] < 1 || bt->stride[1] != 1 || bt->stride[0] < bt->shape[1])
        return RAD_E_SHAPE;
    if (!su || !su->data || su->dtype != RAD_I32 || su->rank != 1 || su->shape[0] != M ||
        su->stride[0] != 1)
        return RAD_E_SHAPE;
    if (!far->data || far->dtype != RAD_F32 || far->rank != 1 || far->shape[0] != G ||
        far->stride[0] != 1) return RAD_E_SHAPE;
    /* Optional QSA selection (logical pages, translated by solokv_sel_map): both operands are
     * present or both absent, one row a query. */
    if (sel || ns) {
        if (!sel || !ns) return RAD_E_INVAL;
        if (!sel->data || sel->dtype != RAD_I32 || sel->rank != 2 || sel->shape[0] != M ||
            sel->shape[1] < 1 || sel->stride[1] != 1 || sel->stride[0] < sel->shape[1])
            return RAD_E_SHAPE;
        if (!ns->data || ns->dtype != RAD_I32 || ns->rank != 1 || ns->shape[0] != M ||
            ns->stride[0] != 1) return RAD_E_SHAPE;
    }
    const double scale = rad_args_getf_or(a, "scale", 0.0625);
    if (!std::isfinite(scale) || scale <= 0.0) return RAD_E_INVAL;
    const double theta_v = rad_args_getf_or(a, "theta", 0.0);
    const double rscale_v = rad_args_getf_or(a, "rope_scale", 1.0);
    if (!std::isfinite(theta_v) || theta_v < 0.0 || !std::isfinite(rscale_v))
        return RAD_E_INVAL;
    SolokvAttnPagedCall c{};
    c.q = (const uint16_t*)q->data; c.k = (const uint16_t*)k->data;
    c.v = (const uint16_t*)v->data; c.kv = (const uint8_t*)kv->data;
    c.block_table = (const int32_t*)bt->data; c.seqused = (const int32_t*)su->data;
    c.d_k_rope = (const uint16_t*)dkr->data; c.d_k_nope = (const uint16_t*)dkn->data;
    c.d_v = (const uint16_t*)dv->data; c.far = (const float*)far->data;
    c.out = (uint16_t*)o->data;
    c.sel = sel ? (const int32_t*)sel->data : nullptr;
    c.nsel = ns ? (const int32_t*)ns->data : nullptr;
    c.sel_pitch = sel ? sel->stride[0] : 0;
    c.M = M; c.kv_blocks = kv->shape[0]; c.max_blocks = bt->shape[1];
    c.block_size = kv->shape[2];
    c.kv_block_stride = kv->stride[0]; c.kv_row_stride = kv->stride[2];
    c.q_ld = q_ld; c.k_ld = k_ld; c.v_ld = v_ld;
    c.past = (int)rad_args_geti_or(a, "past", 0);
    if (c.past < 0 || c.past > 1) return RAD_E_SHAPE;
    c.max_ctx = rad_args_geti_or(a, "max_ctx", 0);
    c.max_seqs = rad_args_geti_or(a, "max_seqs", 1);
    if (c.max_ctx <= 0 || c.max_seqs <= 0 || M > c.max_seqs) return RAD_E_SHAPE;
    c.r_dim = r_dim; c.d_abs = d_abs; c.q_rope = qr; c.q_abs = qa;
    c.splits = solokvk_paged_splits(c.max_ctx, c.max_seqs);
    c.scratch = a->scratch;
    c.scratch_bytes = a->scratch_bytes;
    if (!c.scratch ||
        c.scratch_bytes < solokvk_paged_scratch_bytes(M, c.splits, d_abs, r_dim + d_abs))
        return RAD_E_SCRATCH;
    c.scale = (float)scale;
    c.theta = (float)theta_v;
    c.rope_scale = (float)rscale_v;
    *out = c;
    return RAD_OK;
}

int64_t solokvk_attn_paged_scratch(const RadArgs* a) {
    if (!a) return 0;
    int64_t max_seqs = rad_args_geti_or(a, "max_seqs", 1);
    int64_t max_ctx = rad_args_geti_or(a, "max_ctx", 0);
    int64_t r_dim = rad_args_geti_or(a, "r_dim", 0);
    int64_t d_abs = rad_args_geti_or(a, "d_abs", 0);
    if (max_seqs < 1) max_seqs = 1;
    if (max_ctx < 1) max_ctx = 1;
    if (r_dim <= 0 || d_abs <= 0) return 0;
    return solokvk_paged_scratch_bytes(max_seqs, solokvk_paged_splits(max_ctx, max_seqs), d_abs,
                                       r_dim + d_abs);
}
