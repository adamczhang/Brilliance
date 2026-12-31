#include "solokvk.h"
#include "rad_abi_layout.h"

#include <cmath>

namespace {
constexpr int64_t G = 2, HD = 256, DR = 64, DN = 192, RR = 192, DA = 1856, H = 16;
constexpr int64_t INR = G * DR, INN = G * DN, INV = G * HD;
bool mat2(const RadTensor* t, uint32_t dt, int64_t rows, int64_t cols) {
    return t && t->data && t->dtype == dt && t->rank == 2 && t->shape[0] == rows &&
           t->shape[1] == cols && t->stride[0] == cols && t->stride[1] == 1;
}
bool mat2ld(const RadTensor* t, int64_t rows, int64_t cols, int64_t* ld) {
    if (!t || !t->data || t->dtype != RAD_BF16 || t->rank != 2 || t->shape[0] != rows ||
        t->shape[1] != cols || t->stride[1] != 1 || t->stride[0] < cols) return false;
    *ld = t->stride[0];
    return true;
}
}  // namespace

int solokvk_attn_args(const RadArgs* a, SolokvAttnCall* out) {
    if (!a || !out || a->n_t < 9) return RAD_E_INVAL;
    const RadTensor* q = rad_arg_in(a, 0);
    const RadTensor* k = rad_arg_in(a, 1);
    const RadTensor* v = rad_arg_in(a, 2);
    const RadTensor* ca = rad_arg_in(a, 3);
    const RadTensor* dkr = rad_arg_in(a, 4);
    const RadTensor* dkn = rad_arg_in(a, 5);
    const RadTensor* dv = rad_arg_in(a, 6);
    const RadTensor* far = rad_arg_in(a, 7);
    const RadTensor* o = rad_arg_in(a, 8);
    if (!q || !k || !v || !ca || !dkr || !dkn || !dv || !far || !o) return RAD_E_INVAL;
    /* "M" is the band's upper bound; the row count is the operands' own shape[0]. */
    if (q->rank != 2) return RAD_E_SHAPE;
    const int64_t M = q->shape[0];
    if (M <= 0 || M > 65535 || ca->rank != 2 || ca->dtype != RAD_BF16 || !ca->data ||
        ca->shape[1] != RR + DA || ca->shape[0] < 0 || ca->stride[0] != RR + DA ||
        ca->stride[1] != 1) return RAD_E_SHAPE;
    int64_t q_ld = 0, k_ld = 0, v_ld = 0;
    if (!mat2ld(q, M, H * HD, &q_ld) || !mat2ld(k, M, G * HD, &k_ld) ||
        !mat2ld(v, M, G * HD, &v_ld) || !mat2(dkr, RAD_BF16, INR, RR) ||
        !mat2(dkn, RAD_BF16, INN, DA) || !mat2(dv, RAD_BF16, INV, DA) ||
        !mat2(o, RAD_BF16, M, H * HD))
        return RAD_E_SHAPE;
    if (!far->data || far->dtype != RAD_F32 || far->rank != 1 || far->shape[0] != G ||
        far->stride[0] != 1) return RAD_E_SHAPE;
    const double scale = rad_args_getf_or(a, "scale", 0.0625);
    if (!std::isfinite(scale) || scale <= 0.0) return RAD_E_INVAL;
    SolokvAttnCall c{};
    c.q = (const uint16_t*)q->data; c.k = (const uint16_t*)k->data;
    c.v = (const uint16_t*)v->data; c.cache = (const uint16_t*)ca->data;
    c.d_k_rope = (const uint16_t*)dkr->data; c.d_k_nope = (const uint16_t*)dkn->data;
    c.d_v = (const uint16_t*)dv->data; c.far = (const float*)far->data;
    c.out = (uint16_t*)o->data;
    c.M = M; c.T = ca->shape[0];
    c.q_ld = q_ld; c.k_ld = k_ld; c.v_ld = v_ld;
    c.scale = (float)scale;
    *out = c;
    return RAD_OK;
}
