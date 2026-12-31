#include "solokvk.h"
#include "rad_abi_layout.h"

namespace {
constexpr int64_t RR = 192, DA = 1856, W = RR + DA;
bool rows_of(const RadTensor* t, int64_t rows, int64_t cols, bool rows_eq) {
    return t && t->data && t->dtype == RAD_BF16 && t->rank == 2 &&
           (!rows_eq || t->shape[0] == rows) && t->shape[1] == cols &&
           t->stride[0] == cols && t->stride[1] == 1 && (rows_eq || t->shape[0] >= 0);
}
}

int solokvk_write_args(const RadArgs* a, SolokvWriteCall* out) {
    if (!a || !out || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* sr = rad_arg_in(a, 0);
    const RadTensor* sa = rad_arg_in(a, 1);
    const RadTensor* cache = rad_arg_in(a, 2);
    if (!sr || !sa || !cache) return RAD_E_INVAL;
    /* "M" is the band's upper bound; the row count is stage_r's shape[0]. */
    if (sr->rank != 2 || sa->rank != 2) return RAD_E_SHAPE;
    const int64_t M = sr->shape[0];
    const int64_t r_dim = sr->shape[1], d_abs = sa->shape[1];
    if (r_dim <= 0 || d_abs <= 0) return RAD_E_SHAPE;
    const int64_t W = r_dim + d_abs;
    const int64_t row0 = rad_args_geti_or(a, "row0", 0);
    if (M <= 0 || M > 65535 || row0 < 0 || row0 > 0x7fffffff) return RAD_E_SHAPE;
    if (!rows_of(sr, M, r_dim, true) || !rows_of(sa, M, d_abs, true) ||
        !cache || !cache->data || cache->dtype != RAD_BF16 || cache->rank != 2 ||
        cache->shape[1] != W || cache->stride[0] != W || cache->stride[1] != 1 ||
        cache->shape[0] < row0 + M) return RAD_E_SHAPE;
    SolokvWriteCall c{};
    c.stage_r = (const uint16_t*)sr->data; c.stage_a = (const uint16_t*)sa->data;
    c.cache = (uint16_t*)cache->data; c.M = M; c.row0 = row0; c.r_dim = r_dim; c.d_abs = d_abs;
    *out = c;
    return RAD_OK;
}
