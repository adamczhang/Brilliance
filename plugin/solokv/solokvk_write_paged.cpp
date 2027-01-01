#include "solokvk.h"
#include "rad_abi_layout.h"

namespace {
inline int64_t align16(int64_t v) { return (v + 15) & ~int64_t(15); }
bool rows_of(const RadTensor* t, int64_t rows, int64_t cols) {
    return t && t->data && t->dtype == RAD_BF16 && t->rank == 2 && t->shape[0] == rows &&
           t->shape[1] == cols && t->stride[0] == cols && t->stride[1] == 1;
}
bool rows_f32(const RadTensor* t, int64_t rows, int64_t cols) {
    return t && t->data && t->dtype == RAD_F32 && t->rank == 2 && t->shape[0] == rows &&
           t->shape[1] == cols && t->stride[0] == cols && t->stride[1] == 1;
}
}  // namespace

int solokvk_write_paged_args(const RadArgs* a, SolokvWritePagedCall* out) {
    if (!a || !out || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor* sr = rad_arg_in(a, 0);
    const RadTensor* sa = rad_arg_in(a, 1);
    const RadTensor* kv = rad_arg_in(a, 2);
    const RadTensor* sl = rad_arg_in(a, 3);
    if (!sr || !sa || !kv || !sl) return RAD_E_INVAL;
    if (sr->rank != 2 || sa->rank != 2) return RAD_E_SHAPE;
    const int64_t M = sr->shape[0];
    const int64_t r_dim = sr->shape[1], d_abs = sa->shape[1];
    if (M <= 0 || M > 65535 || r_dim <= 0 || d_abs <= 0 || (r_dim % 64) || (d_abs % 64))
        return RAD_E_SHAPE;
    if (!rows_f32(sr, M, r_dim) || !rows_f32(sa, M, d_abs)) return RAD_E_SHAPE;
    const int qr = (int)rad_args_geti_or(a, "q_rope", 0);
    const int qa = (int)rad_args_geti_or(a, "q_abs", 0);
    if (qr < 0 || qr > 2 || qa < 0 || qa > 2) return RAD_E_SHAPE;
    const int64_t cr = qr == 0 ? r_dim * 2 : (qr == 1 ? r_dim : r_dim / 2);
    const int64_t ca = qa == 0 ? d_abs * 2 : (qa == 1 ? d_abs : d_abs / 2);
    const int64_t crs = qr == 0 ? 0 : (qr == 1 ? 2 : (r_dim / 64) * 2);
    const int64_t cas = qa == 0 ? 0 : (qa == 1 ? 2 : (d_abs / 64) * 2);
    const int64_t off_cr = 0;
    const int64_t off_ca = align16(cr);
    const int64_t off_crs = align16(off_ca + ca);
    const int64_t off_cas = align16(off_crs + crs);
    const int64_t row_bytes = align16(off_cas + cas);
    if (!kv->data || kv->dtype != RAD_U8 || kv->rank != 4 || kv->shape[0] < 1 ||
        kv->shape[1] != 1 || kv->shape[2] < 1 || kv->shape[3] != row_bytes ||
        kv->stride[3] != 1 || kv->stride[2] != row_bytes ||
        kv->stride[1] < kv->shape[2] * row_bytes || kv->shape[2] > 0x7fffffff)
        return RAD_E_SHAPE;
    if (!sl->data || sl->dtype != RAD_I32 || sl->rank != 1 || sl->shape[0] != M ||
        sl->stride[0] != 1)
        return RAD_E_SHAPE;
    SolokvWritePagedCall c{};
    c.stage_r = (const float*)sr->data;
    c.stage_a = (const float*)sa->data;
    c.kv = (uint8_t*)kv->data;
    c.slot = (const int32_t*)sl->data;
    c.M = M;
    c.kv_blocks = kv->shape[0];
    c.block_size = kv->shape[2];
    c.kv_block_stride = kv->stride[0];
    c.kv_row_stride = kv->stride[2];
    c.r_dim = r_dim;
    c.d_abs = d_abs;
    c.q_rope = qr;
    c.q_abs = qa;
    c.off_cr = (int)off_cr;
    c.off_ca = (int)off_ca;
    c.off_crs = (int)off_crs;
    c.off_cas = (int)off_cas;
    c.row_bytes = (int)row_bytes;
    *out = c;
    return RAD_OK;
}
