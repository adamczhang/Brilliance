/* ktqi_moe.h -- what the routed-expert ops' host files share (moe.c: the device rows' host side; moe_ref.c: the host
 * reference). The ops: include/ktqi_moe_abi.h. */
#ifndef KTQI_MOE_H
#define KTQI_MOE_H

#include "ktqi.h"
#include "ktqi_moe_abi.h"

#if KTQI_MOE_IFACE_VERSION != 6
#error "ktqi's routed-expert rows are written against KTQI_MOE_IFACE_VERSION 6 (include/ktqi_moe_abi.h)"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* the host reference (moe_ref.c): op = KTQI_MOE_GATE_UP / _DOWN / _UP; tables in the container's form */
int ktqi_moe_ref_launch(const RadArgs* a, int op);
int ktqi_moe_ref_gate_up(const RadArgs* a, RadStream s);
int ktqi_moe_ref_down(const RadArgs* a, RadStream s);
int ktqi_moe_ref_up(const RadArgs* a, RadStream s);

/* the device rows (moe.c) */
int     ktqi_moe_gu_launch(const RadArgs* a, RadStream s);
int     ktqi_moe_dn_launch(const RadArgs* a, RadStream s);
int     ktqi_moe_up_launch(const RadArgs* a, RadStream s);
int64_t ktqi_moe_gu_scratch(const RadArgs* a);
int64_t ktqi_moe_dn_scratch(const RadArgs* a);
int64_t ktqi_moe_up_scratch(const RadArgs* a);
int     ktqi_moe_gu_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     ktqi_moe_dn_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     ktqi_moe_up_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
#define KTQI_MOE_HOOKS(tag)                                                                                            \
    int ktqi_moe_##tag##_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,       \
                                 const RadTensor* planes, int n_planes, RadLayout* out);                               \
    int ktqi_moe_##tag##_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,     \
                                   const RadTensor* planes, int n_planes, void* dst, int64_t dst_bytes);               \
    int ktqi_moe_##tag##_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,   \
                                     const void* src, int64_t src_bytes, const RadTensor* planes, int n_planes);
KTQI_MOE_HOOKS(gu)
KTQI_MOE_HOOKS(dn)
KTQI_MOE_HOOKS(up)
#undef KTQI_MOE_HOOKS

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* KTQI_MOE_H */
