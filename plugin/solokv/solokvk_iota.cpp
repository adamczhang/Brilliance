#include "solokvk.h"
#include "rad_abi_layout.h"

int solokvk_iota_args(const RadArgs* a, SolokvIotaCall* out) {
    if (!a || !out || a->n_t < 1) return RAD_E_INVAL;
    const RadTensor* o = rad_arg_in(a, 0);
    if (!o || !o->data || o->dtype != RAD_I32 || o->rank != 2 || o->shape[0] < 1 ||
        o->shape[1] < 1 || o->stride[1] != 1 || o->stride[0] < o->shape[1])
        return RAD_E_SHAPE;
    SolokvIotaCall c{};
    c.out = (int32_t*)o->data;
    c.rows = o->shape[0];
    c.cols = o->shape[1];
    c.stride = o->stride[0];
    *out = c;
    return RAD_OK;
}
