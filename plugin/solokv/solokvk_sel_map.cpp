#include "solokvk.h"
#include "rad_abi_layout.h"

namespace {
bool i32_row(const RadTensor* t, int64_t rows) {
    return t && t->data && t->dtype == RAD_I32 && t->rank == 1 && t->shape[0] == rows &&
           t->stride[0] == 1;
}
bool i32_mat(const RadTensor* t, int64_t rows, int64_t* cols, int64_t* ld) {
    if (!t || !t->data || t->dtype != RAD_I32 || t->rank != 2 || t->shape[0] != rows ||
        t->shape[1] < 1 || t->stride[1] != 1 || t->stride[0] < t->shape[1]) return false;
    *cols = t->shape[1];
    *ld = t->stride[0];
    return true;
}
}  // namespace

int solokvk_sel_map_args(const RadArgs* a, SolokvSelMapCall* out) {
    if (!a || !out || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor* sel = rad_arg_in(a, 0);
    const RadTensor* nsel = rad_arg_in(a, 1);
    const RadTensor* bt = rad_arg_in(a, 2);
    const RadTensor* su = rad_arg_in(a, 3);
    const RadTensor* cu = rad_arg_in(a, 4);
    const RadTensor* o = rad_arg_in(a, 5);
    if (!sel || !nsel || !bt || !su || !o) return RAD_E_INVAL;
    if (sel->rank != 2 || !sel->data || sel->dtype != RAD_I32) return RAD_E_SHAPE;
    const int64_t M = sel->shape[0];
    if (M <= 0 || M > 65535) return RAD_E_SHAPE;
    int64_t sel_cols = 0, sel_ld = 0;
    if (!i32_mat(sel, M, &sel_cols, &sel_ld)) return RAD_E_SHAPE;
    if (!i32_row(nsel, M)) return RAD_E_SHAPE;
    if (!su->data || su->dtype != RAD_I32 || su->rank != 1 || su->shape[0] < 1 ||
        su->stride[0] != 1) return RAD_E_SHAPE;
    const int64_t n_seq = su->shape[0];
    int64_t bt_cols = 0, bt_ld = 0;
    if (!i32_mat(bt, n_seq, &bt_cols, &bt_ld)) return RAD_E_SHAPE;
    if (cu && (!i32_row(cu, n_seq + 1))) return RAD_E_SHAPE;
    if (!o->data || o->dtype != RAD_I32 || o->rank != 2 || o->shape[0] != M ||
        o->shape[1] != sel_cols || o->stride[1] != 1 || o->stride[0] < o->shape[1])
        return RAD_E_SHAPE;
    if (!cu && (M % n_seq) != 0) return RAD_E_SHAPE;
    const int64_t uniform_qlen = cu ? 0 : M / n_seq;
    if (!cu && uniform_qlen <= 0) return RAD_E_SHAPE;
    SolokvSelMapCall c{};
    c.sel = (const int32_t*)sel->data;
    c.nsel = (const int32_t*)nsel->data;
    c.block_table = (const int32_t*)bt->data;
    c.seqused = (const int32_t*)su->data;
    c.cu_seqlens = cu ? (const int32_t*)cu->data : nullptr;
    c.out = (int32_t*)o->data;
    c.M = M; c.n_seq = n_seq;
    c.max_blocks = bt_cols;
    c.sel_pitch = sel_ld;
    c.uniform_qlen = uniform_qlen;
    c.block_size = rad_args_geti_or(a, "block_size", 4);
    if (c.block_size < 1) return RAD_E_SHAPE;
    *out = c;
    return RAD_OK;
}
