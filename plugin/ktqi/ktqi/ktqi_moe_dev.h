/* ktqi_moe_dev.h -- what the routed-expert ops' host side (moe.c) hands their device side (ktqi_moe.hip.h): the GEMM's
 * argument block (ktqi_dev.h: the class records are the expert TABLES here) and the unit table. By value (< 512 B). */
#ifndef KTQI_MOE_DEV_H
#define KTQI_MOE_DEV_H

#include "ktqi_dev.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A UNIT is one workgroup row of the GEMM grid: up to `rw` consecutive sorted rows of one expert's run. The units kernel
 * writes the table from expert_offset at the start of every launch: units[0] the count, unit u at units[4 + 4 u] =
 * { expert, first row, end row, 0 }. */
#define KTQI_MOE_UNIT_HEAD 4
static inline int64_t ktqi_moe_max_units(int64_t T, int64_t n_expert, int64_t rw) {
    const int64_t u = (T + rw - 1) / rw + n_expert;
    return u < T ? u : T;
}
static inline int64_t ktqi_moe_unit_bytes(int64_t T, int64_t n_expert, int64_t rw) {
    return ((KTQI_MOE_UNIT_HEAD + 4 * ktqi_moe_max_units(T, n_expert, rw)) * 4 + 255) / 256 * 256;
}
/* rows a unit: the decode form (one 16-row tile a workgroup, direct LDS run resolution without a units launch) up to
 * KTQI_MOE_DEC_TOK tokens a pass (or KTQI_MOE_DEC_TOK_SPARSE for high-expert-count MoEs with n_expert >=
 * KTQI_MOE_SPARSE_EXPERTS where average rows per expert stays low across verify batches), the prefill form past it.
 * gate_up uses KTQI_MOE_GU_MT = 2 tiles to stay inside the gfx1201 VGPR budget with 0 spills and <= 64 KiB LDS;
 * down keeps KTQI_MOE_MT = 4. */
#define KTQI_MOE_DEC_TOK 16
#define KTQI_MOE_DEC_TOK_SPARSE 64
#define KTQI_MOE_SPARSE_EXPERTS 128
#define KTQI_MOE_MT 4
#define KTQI_MOE_GU_MT 2
#ifndef KTQI_MOE_DOT_ROWS
#define KTQI_MOE_DOT_ROWS 2
#endif
#define KTQI_MOE_KS_MAX_WGS 64
#define KTQI_MOE_KS_PART_BYTES(mats, wgs) \
    ((((int64_t)(wgs) * (int64_t)(mats) * KTQI_MOE_DOT_ROWS * 128 * 4) + 255) / 256 * 256)
static inline int ktqi_moe_rw_for_exp(int64_t T, int64_t top_k, int64_t n_expert, int gate_up) {
    const int64_t rows = (T + top_k - 1) / top_k;
    const int64_t dec_tok = n_expert >= KTQI_MOE_SPARSE_EXPERTS ? KTQI_MOE_DEC_TOK_SPARSE : KTQI_MOE_DEC_TOK;
    if (rows <= dec_tok) return 16;
    return 16 * (gate_up ? KTQI_MOE_GU_MT : KTQI_MOE_MT);
}
static inline int ktqi_moe_rw_for(int64_t T, int64_t top_k, int gate_up) {
    return ktqi_moe_rw_for_exp(T, top_k, 0, gate_up);
}
/* The prefill form on the int8 tile alone (KTQI_MOE_MODE_I8: moe_auto_pick's choice for long passes, no dot_run beside it):
 * more 16-row tiles a unit -- moe_i8_pass decodes a 128-feature block of the expert's weight once a unit and feeds every tile
 * of the unit from it, and a row's sums do not depend on the unit it lands in (the same bits). A 2048-token pass routes
 * ~128 rows to an expert at top_k 8 of 128: at 2 tiles gate_up decoded each expert's weight four times over. moe.c takes
 * them from a pass that routes ktqi_moe_rw_for's rows to an expert on average (shorter runs fill one or two tiles, and the
 * wider kernel ran those 1-2 % slower: R9700, 256 tokens over 128 experts). R9700, gate_up at 2048 tokens: x0.77-0.85 at
 * Gemma-4-26B-A4B's, Hy4-flash's expert-parallel and Ling's shapes, x0.87-0.93 at Qwen3.5-MoE's and the width-sharded ones. */
#ifndef KTQI_MOE_I8_MT
#define KTQI_MOE_I8_MT KTQI_MOE_MT   /* down / up: 8 tiles ran x1.03-1.55 slower (9070 XT, Gemma-4 26B-A4B shapes; 7 spills at 6 waves an EU) */
#endif
#ifndef KTQI_MOE_I8_GU_MT
#define KTQI_MOE_I8_GU_MT 4
#endif
static inline int ktqi_moe_rw_i8(int gate_up) { return 16 * (gate_up ? KTQI_MOE_I8_GU_MT : KTQI_MOE_I8_MT); }
/* LDS bytes of the int8 prefill tile at rw rows a unit: two activation tiles of [mats][rw][136] B + [mats][rw] f32 (double
 * buffered: ktqi_moe.hip.h moe_i8_pass). gate_up at 4 tiles 35.8 KB, down / up 17.9 KB -- R9700: gate_up ran the same
 * from 20 to 49 KB, down the same to 21.5 KB and x1.03-1.06 / x1.19-1.30 slower at 25.6 / 38 KB. */
#define KTQI_MOE_I8_LDS(mats, rw) ((size_t)2 * (size_t)(mats) * (size_t)(rw) * (136 + 4))
static inline int ktqi_moe_rw(int64_t T, int64_t top_k) {
    return ktqi_moe_rw_for_exp(T, top_k, 0, 0);
}

#define KTQI_A8_ROW_BYTES(K) (((int64_t)(K) + 4 * ((int64_t)(K) / 128) + 255) / 256 * 256)

enum {
    KTQI_MOE_MODE_AUTO = 0,
    KTQI_MOE_MODE_F16  = 1,
    KTQI_MOE_MODE_DOT  = 2,
    KTQI_MOE_MODE_I8   = 3
};

typedef struct KtqiMoe {
    KtqiGemm q;         /* g.cls[c]: class c's tables (codes = the records, tiles k-major); g.xr the rotated rows */
    int32_t*  units;     /* the unit table (prefill scratch) */
    int32_t   gate_up;   /* 1 gate_up (two matrices a workgroup, h out), 0 otherwise */
    int32_t   up;        /* 1 moe_ktq_up (one matrix, relu2, f16 h out), 0 otherwise */
    int32_t   rw;        /* rows a unit: 16 (decode form) or 16 KTQI_MOE_MT (prefill form) */
    int32_t   max_units; /* grid.y */
    int32_t   rot;       /* the op rotates its input (0: down with h_rot = 1, xr is h itself) */
    int32_t   chain;     /* ABI 48 kernel chaining (1: emit r4dchain forms at decode/verify heights) */
    uint32_t  inv_k;     /* precomputed reciprocal for slot / top_k via __umulhi (0 when top_k == 1) */
    int32_t   moe_mode;  /* KTQI_MOE_MODE_* (from KTQI_MOE_MODE env var) */
    uint32_t  xr_stride; /* per-row byte stride in p.xr */
    int32_t   h_a8;      /* 1: down reads fused a8g128 (aq + sa) directly from h and skips moe_prep */
} KtqiMoe;

/* The launch (mad, the one codebook; ktqi_moe_mad_*.hip): decode runs prep (when rot != 0 or a8) + GEMM with
 * direct LDS run resolution; prefill runs units + prep + GEMM. RAD_OK or a negative RAD_E_*; never allocates or
 * synchronises. */
int ktqi_launch_moe_mad(const KtqiMoe* a, void* stream);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* KTQI_MOE_DEV_H */
