/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * SPDX-FileCopyrightText: Copyright 2026 Nunze
 * Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ. */
/* ktqi_moe.h -- shared routed-expert host declarations (moe.c: device rows; moe_ref.c: host reference).
 * Op ABI: common/ktqimport/include/ktqi_moe_abi.h; moe_ktq_down_ragged_gather schema is defined inline here. */
#ifndef KTQI_MOE_H
#define KTQI_MOE_H

#include "ktqi.h"
#include "ktqi_moe_abi.h"

#if KTQI_MOE_IFACE_VERSION != 8
#error "ktqi's routed-expert rows are written against KTQI_MOE_IFACE_VERSION 8 (common/ktqimport/include/ktqi_moe_abi.h)"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Ragged-KTQ-v1 fused down + deterministic int32 fixed-point gather + optional shared/HC write
 * (prefill-only, rad_kernel_chain == 0). */
#define KTQI_OP_MOE_DN_RKG "moe_ktq_down_ragged_gather"
enum { KTQI_MOE_DN_RKG = 9 };
enum {
    KTQI_DNRKG_X      = 0,
    KTQI_DNRKG_SORTED = 1,
    KTQI_DNRKG_OFF    = 2,
    KTQI_DNRKG_EW     = 3,
    KTQI_DNRKG_DN0    = 4,
    KTQI_DNRKG_DN1    = 5,
    KTQI_DNRKG_DN2    = 6,
    KTQI_DNRKG_DN3    = 7,
    KTQI_DNRKG_DN4    = 8,
    KTQI_DNRKG_DN5    = 9,
    KTQI_DNRKG_DN6    = 10,
    KTQI_DNRKG_DN7    = 11,
    KTQI_DNRKG_SOUT   = 12,
    KTQI_DNRKG_SGATE  = 13,
    KTQI_DNRKG_HC_INJ = 14,
    KTQI_DNRKG_Y      = 15,
    KTQI_DNRKG_HC_H   = 16,
    KTQI_DNRKG_N_OPD  = 17
};

static inline const RadOpSchema* ktqi_moe_dnrkg_schema(void) {
    static const RadParamSpec p_dnrkg[] = {
        { "n_expert",  RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "n_chunks",  RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "chunk_exp", RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "top_k",     RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "K",         RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N",         RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "m",         RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "h_rot",     RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "hc_n",      RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "gated",     RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "M",         RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "chain",     RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "codebook",  RAD_P_STR, RAD_OPTIONAL, RAD_PROLE_NONE },
    };
    static const RadOperandSpec dnrkg_opd[KTQI_DNRKG_N_OPD] = {
        { "x",      RAD_OPD_IN,     0 },
        { "sorted", RAD_OPD_IN,     0 },
        { "off",    RAD_OPD_IN,     0 },
        { "ew",     RAD_OPD_IN,     0 },
        { "dn_0",   RAD_OPD_WEIGHT, 0 },
        { "dn_1",   RAD_OPD_WEIGHT, 1 },
        { "dn_2",   RAD_OPD_WEIGHT, 1 },
        { "dn_3",   RAD_OPD_WEIGHT, 1 },
        { "dn_4",   RAD_OPD_WEIGHT, 1 },
        { "dn_5",   RAD_OPD_WEIGHT, 1 },
        { "dn_6",   RAD_OPD_WEIGHT, 1 },
        { "dn_7",   RAD_OPD_WEIGHT, 1 },
        { "sout",   RAD_OPD_IN,     1 },
        { "sgate",  RAD_OPD_IN,     1 },
        { "hc_inj", RAD_OPD_IN,     1 },
        { "y",      RAD_OPD_OUT,    1 },
        { "hc_h",   RAD_OPD_INOUT,  1 },
    };
    static const RadOpSchema s = {
        KTQI_OP_MOE_DN_RKG,
        p_dnrkg, (int)(sizeof p_dnrkg / sizeof p_dnrkg[0]),
        dnrkg_opd, KTQI_DNRKG_N_OPD,
        "Ragged-KTQ-v1 routed experts down + deterministic fixed-point gather + optional shared expert and "
        "HyperConn write over up to 8 self-describing U8/U32 chunk blobs (ktqi_ragged_abi.h). "
        "Eliminates the [T, N] intermediate expert output buffer."
    };
    return &s;
}

/* the host reference (moe_ref.c): op = KTQI_MOE_GATE_UP / _DOWN / _UP; tables in the container's form */
int ktqi_moe_ref_launch(const RadArgs* a, int op);
int ktqi_moe_ref_gate_up(const RadArgs* a, RadStream s);
int ktqi_moe_ref_down(const RadArgs* a, RadStream s);
int ktqi_moe_ref_up(const RadArgs* a, RadStream s);
int ktqi_moe_ref_gate_up4(const RadArgs* a, RadStream s);
int ktqi_moe_ref_down4(const RadArgs* a, RadStream s);
int ktqi_moe_ref_up4(const RadArgs* a, RadStream s);
int ktqi_moe_ref_up_rk(const RadArgs* a, RadStream s);
int ktqi_moe_ref_dn_rk(const RadArgs* a, RadStream s);
int ktqi_moe_ref_dng(const RadArgs* a, RadStream s);
int ktqi_moe_ref_dnrkg(const RadArgs* a, RadStream s);

/* the device rows (moe.c) */
void    ktqi_moe_env_init(void);
void    ktqi_moe_env_reload(void);
void    ktqi_moe_ssuh_freed(const void* base, int64_t bytes);
int     ktqi_moe_init(const RadParam* p, int n_p, int rank, int world_size, void** out);
void    ktqi_moe_fini(void* inst);
int     ktqi_moe_gu_launch(const RadArgs* a, RadStream s);
int     ktqi_moe_dn_launch(const RadArgs* a, RadStream s);
int     ktqi_moe_up_launch(const RadArgs* a, RadStream s);
int     ktqi_moe_gu4_launch(const RadArgs* a, RadStream s);
int     ktqi_moe_dn4_launch(const RadArgs* a, RadStream s);
int     ktqi_moe_up4_launch(const RadArgs* a, RadStream s);
int     ktqi_moe_dng_launch(const RadArgs* a, RadStream s);
int     ktqi_moe_uprk_launch(const RadArgs* a, RadStream s);
int     ktqi_moe_dnrk_launch(const RadArgs* a, RadStream s);
int     ktqi_moe_dnrkg_launch(const RadArgs* a, RadStream s);
int64_t ktqi_moe_gu_scratch(const RadArgs* a);
int64_t ktqi_moe_dn_scratch(const RadArgs* a);
int64_t ktqi_moe_up_scratch(const RadArgs* a);
int64_t ktqi_moe_gu4_scratch(const RadArgs* a);
int64_t ktqi_moe_dn4_scratch(const RadArgs* a);
int64_t ktqi_moe_up4_scratch(const RadArgs* a);
int64_t ktqi_moe_dng_scratch(const RadArgs* a);
int64_t ktqi_moe_uprk_scratch(const RadArgs* a);
int64_t ktqi_moe_dnrk_scratch(const RadArgs* a);
int64_t ktqi_moe_dnrkg_scratch(const RadArgs* a);
int     ktqi_moe_gu_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     ktqi_moe_dn_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     ktqi_moe_up_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     ktqi_moe_gu4_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     ktqi_moe_dn4_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     ktqi_moe_up4_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     ktqi_moe_dng_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     ktqi_moe_uprk_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     ktqi_moe_dnrk_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     ktqi_moe_dnrkg_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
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
KTQI_MOE_HOOKS(gu4)
KTQI_MOE_HOOKS(dn4)
KTQI_MOE_HOOKS(up4)
KTQI_MOE_HOOKS(dng)
#undef KTQI_MOE_HOOKS

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* KTQI_MOE_H */
