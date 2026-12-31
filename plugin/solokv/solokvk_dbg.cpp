#include "solokvk.h"
#include "rad_abi_layout.h"

int solokvk_dbg_args(const RadArgs* a, SolokvDbgCall* out) {
    if (!a || !out || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* kv = rad_arg_in(a, 0);
    const RadTensor* bt = rad_arg_in(a, 1);
    const RadTensor* o = rad_arg_in(a, 2);
    if (!kv || !bt || !o) return RAD_E_INVAL;
    if (!kv->data || kv->dtype != RAD_U8 || kv->rank != 4 || kv->shape[0] < 1 ||
        kv->shape[1] != 1 || kv->shape[2] < 1 || kv->shape[3] < 1 ||
        kv->stride[3] != 1 || kv->stride[2] != kv->shape[3])
        return RAD_E_SHAPE;
    if (!o->data || o->dtype != RAD_U8 || o->rank != 2 || o->shape[0] < 1 ||
        o->shape[1] != kv->shape[3] || o->stride[1] != 1 || o->stride[0] < o->shape[1])
        return RAD_E_SHAPE;
    if (!bt->data || bt->dtype != RAD_I32) return RAD_E_SHAPE;
    const bool by_slot = bt->rank == 1;
    if (by_slot) {
        if (bt->shape[0] < o->shape[0] || bt->stride[0] != 1) return RAD_E_SHAPE;
    } else if (bt->rank != 2 || bt->shape[0] != 1 || bt->shape[1] < 1 ||
               bt->stride[1] != 1 || bt->stride[0] < bt->shape[1]) {
        return RAD_E_SHAPE;
    }
    SolokvDbgCall c{};
    c.kv = (const uint8_t*)kv->data;
    c.block_table = (const int32_t*)bt->data;
    c.slots = by_slot ? (const int32_t*)bt->data : nullptr;
    c.by_slot = by_slot ? 1 : 0;
    c.out = (uint8_t*)o->data;
    c.M = o->shape[0];
    c.kv_blocks = kv->shape[0];
    c.max_blocks = bt->shape[1];
    c.block_size = kv->shape[2];
    c.kv_block_stride = kv->stride[0];
    c.kv_row_stride = kv->stride[2];
    c.row_bytes = kv->shape[3];
    *out = c;
    return RAD_OK;
}
