// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 C_Tamas
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (SDK stock schemas, mtp_couple_propose declared, build target, no KFD sysfs).
/* r4d_rows.cpp: Op schemas, kernel rows, and ABI 52 exports for libr4d_nemochonk.
 *
 * Host C++ only (no HIP runtime header). Declares exact stock ABI 52 schemas for overridden
 * stock ops and adds out-of-tree NemoChonk fused decode and prefill ops.
 */

#include "r4d_plugin.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"

#ifndef _WIN32
#include <dirent.h>
#endif

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#define ROW(a) (a), (int)(sizeof(a) / sizeof((a)[0]))
#define SCHEMA(op, p, o, doc) { (op), ROW(p), ROW(o), (doc) }
#define NOTUNE nullptr, 0, nullptr

#define P_INT(k)   { (k), RAD_P_INT, RAD_REQUIRED, 0 }
#define P_INTO(k)  { (k), RAD_P_INT, RAD_OPTIONAL, 0 }
#define P_F64(k)   { (k), RAD_P_F64, RAD_REQUIRED, 0 }
#define P_F64O(k)  { (k), RAD_P_F64, RAD_OPTIONAL, 0 }
#define P_STR(k)   { (k), RAD_P_STR, RAD_REQUIRED, 0 }
#define P_STRO(k)  { (k), RAD_P_STR, RAD_OPTIONAL, 0 }

#define C_EQ(k, v)   { (k), RAD_C_EQ,  (long long)(v), nullptr }
#define C_GE(k, v)   { (k), RAD_C_GE,  (long long)(v), nullptr }
#define C_LE(k, v)   { (k), RAD_C_LE,  (long long)(v), nullptr }
#define C_DIV(k, v)  { (k), RAD_C_DIV, (long long)(v), nullptr }
#define C_IN(k, s)   { (k), RAD_C_IN,  0, (s) }
#define C_P2P        C_EQ(RAD_FACT_P2P, 1)

static_assert(RAD_ABI_VERSION == 52u, "Requires Radiance ABI 52");
static_assert(sizeof(void*) == 8, "Requires a 64-bit host");

/* ==================================================================================== schemas */

/* Exact stock schemas matching abi/rad_op_schemas.h (gemm_nt_f32 and mqa_attn_sparse). */
static const RadParamSpec pGemmNtF32[] = {
    P_INT("M"),
    P_INT("N"),
    P_INT("K"),
    P_STR("dtype"),
    P_STRO("w_dtype"),
};
static const RadOperandSpec oGemmNtF32[] = {
    { "a", RAD_OPD_IN,     0 },
    { "b", RAD_OPD_WEIGHT, 0 },
    { "y", RAD_OPD_OUT,    0 },
};

static const RadParamSpec pMqaSparse[] = {
    P_INT("M"),
    P_INT("heads"),
    P_INT("head_dim"),
    P_INT("block_size"),
    P_F64("scale"),
    P_STR("dtype"),
    P_STRO("kv_dtype"),
};
static const RadOperandSpec oMqaSparse[] = {
    { "q",      RAD_OPD_IN,  0 },
    { "kv",     RAD_OPD_IN,  0 },
    { "slots",  RAD_OPD_IN,  0 },
    { "length", RAD_OPD_IN,  0 },
    { "out",    RAD_OPD_OUT, 0 },
};

/* Exact stock v2.11.0 mqa_attn_sparse schema (with optional o_q, o_scale). */
static const RadOperandSpec oMqaSparseStock[] = {
    { "q",       RAD_OPD_IN,  0 },
    { "kv",      RAD_OPD_IN,  0 },
    { "slots",   RAD_OPD_IN,  0 },
    { "length",  RAD_OPD_IN,  0 },
    { "out",     RAD_OPD_OUT, 0 },
    { "o_q",     RAD_OPD_OUT, 1 },
    { "o_scale", RAD_OPD_OUT, 1 },
};

/* Exact stock v2.11.0 dsa_token_score schema (kRadSp_56 / kRadSo_60). */
static const RadParamSpec pDsaTokenScore[] = {
    P_INT("M"),
    P_INT("n"),
    P_INT("heads"),
    P_INT("window"),
    P_INT("block_size"),
    P_INT("seqs"),
    P_STR("dtype"),
    P_INTO("row_part"),
};
static const RadOperandSpec oDsaTokenScore[] = {
    { "q",         RAD_OPD_IN,  0 },
    { "q_scale",   RAD_OPD_IN,  0 },
    { "gate",      RAD_OPD_IN,  0 },
    { "cache",     RAD_OPD_IN,  0 },
    { "bt",        RAD_OPD_IN,  0 },
    { "positions", RAD_OPD_IN,  0 },
    { "cu",        RAD_OPD_IN,  0 },
    { "score",     RAD_OPD_OUT, 0 },
    { "cu_part",   RAD_OPD_OUT, 1 },
};

/* Out-of-tree fused NemoChonk op schemas. */
static const RadParamSpec pGdpPostI8g[] = {
    P_INT("M"),
    P_INT("n"),
    P_INT("head_v"),
    P_INT("group"),
    P_F64("eps"),
    P_STR("dtype"),
};
static const RadOperandSpec oGdpPostI8g[] = {
    { "z",    RAD_OPD_IN,     0 },
    { "core", RAD_OPD_IN,     0 },
    { "gain", RAD_OPD_WEIGHT, 0 },
    { "q8",   RAD_OPD_OUT,    0 },
    { "s8",   RAD_OPD_OUT,    0 },
    { "x",    RAD_OPD_OUT,    1 },
};

static const RadParamSpec pRelu2I8g[] = {
    P_INT("M"),
    P_INT("n"),
    P_F64("limit"),
    P_INTO("round"),
    P_INT("group"),
    P_STR("dtype"),
};
static const RadOperandSpec oRelu2I8g[] = {
    { "x",        RAD_OPD_IN,  0 },
    { "q",        RAD_OPD_OUT, 0 },
    { "scale",    RAD_OPD_OUT, 0 },
    { "out_bf16", RAD_OPD_OUT, 1 },
};

static const RadParamSpec pRelu2Fp8[] = {
    P_INT("M"),
    P_INT("n"),
    P_F64("limit"),
    P_INTO("round"),
    P_INT("group"),
    P_INTO("ue8m0"),
    P_STR("dtype"),
};
static const RadOperandSpec oRelu2Fp8[] = {
    { "x",           RAD_OPD_IN,  0 },
    { "q",           RAD_OPD_OUT, 0 },
    { "scale",       RAD_OPD_OUT, 0 },
    { "out_bf16",    RAD_OPD_OUT, 1 },
    { "active_rows", RAD_OPD_IN,  1 },
};

static const RadParamSpec pWresReadI8g[] = {
    P_INT("M"),
    P_INT("n"),
    P_INT("streams"),
    P_INT("group"),
    P_F64("eps"),
    P_STR("dtype"),
};
static const RadOperandSpec oWresReadI8g[] = {
    { "s",       RAD_OPD_IN,     0 },
    { "r_logit", RAD_OPD_WEIGHT, 0 },
    { "gain",    RAD_OPD_WEIGHT, 0 },
    { "q8",      RAD_OPD_OUT,    0 },
    { "s8",      RAD_OPD_OUT,    0 },
    { "x",       RAD_OPD_OUT,    1 },
};

static const RadParamSpec pWresRead2I8g[] = {
    P_INT("M"),
    P_INT("n"),
    P_INT("streams"),
    P_INT("group"),
    P_F64("eps"),
    P_STR("dtype"),
};
static const RadOperandSpec oWresRead2I8g[] = {
    { "s",    RAD_OPD_IN,     0 },
    { "r1",   RAD_OPD_WEIGHT, 0 },
    { "w1",   RAD_OPD_WEIGHT, 0 },
    { "r2",   RAD_OPD_WEIGHT, 0 },
    { "w2",   RAD_OPD_WEIGHT, 0 },
    { "q8_1", RAD_OPD_OUT,    0 },
    { "s8_1", RAD_OPD_OUT,    0 },
    { "x_1",  RAD_OPD_OUT,    1 },
    { "q8_2", RAD_OPD_OUT,    0 },
    { "s8_2", RAD_OPD_OUT,    0 },
    { "x_2",  RAD_OPD_OUT,    1 },
};

static const RadParamSpec pArWresWrite[] = {
    P_INT("M"),
    P_INT("n"),
    P_INT("streams"),
    P_F64("max_forget"),
    P_INT("world_size"),
    P_STR("dtype"),
};
static const RadOperandSpec oArWresWrite[] = {
    { "u",   RAD_OPD_IN,     0 },
    { "u2",  RAD_OPD_IN,     1 },
    { "w",   RAD_OPD_WEIGHT, 0 },
    { "ret", RAD_OPD_WEIGHT, 0 },
    { "s",   RAD_OPD_INOUT,  0 },
};

static const RadParamSpec pRouterSigmFused[] = {
    P_INT("M"),
    P_INT("K"),
    P_INT("n_expert"),
    P_INTO("n_local"),
    P_INT("top_k"),
    P_INTO("norm"),
    P_INTO("expert_base"),
    P_INTO("bias_logit"),
    P_F64("route_scale"),
    P_STR("dtype"),
};
static const RadOperandSpec oRouterSigmFused[] = {
    { "x",      RAD_OPD_IN,     0 },
    { "wr",     RAD_OPD_WEIGHT, 0 },
    { "bias",   RAD_OPD_WEIGHT, 0 },
    { "lg",     RAD_OPD_OUT,    0 },
    { "ids",    RAD_OPD_OUT,    0 },
    { "ew",     RAD_OPD_OUT,    0 },
    { "sorted", RAD_OPD_OUT,    0 },
    { "off",    RAD_OPD_OUT,    0 },
    { "cnt",    RAD_OPD_OUT,    0 },
};

static const RadParamSpec pGdpUpdate[] = {
    P_INT("M"),
    P_INT("heads"),
    P_INT("head_k"),
    P_INT("head_v"),
    P_INT("householder"),
    P_F64("scale"),
    P_F64("l2_eps"),
    P_STR("mode"),
    P_STR("dtype"),
    P_STRO("state_form"),
    P_F64O("decay_lower_bound"),
    P_F64O("norm_eps"),
};
static const RadOperandSpec oGdpUpdate[] = {
    { "q",            RAD_OPD_IN,     0 },
    { "k",            RAD_OPD_IN,     0 },
    { "v",            RAD_OPD_IN,     0 },
    { "a",            RAD_OPD_IN,     1 },
    { "b",            RAD_OPD_IN,     1 },
    { "A_log",        RAD_OPD_WEIGHT, 0 },
    { "dt_bias",      RAD_OPD_WEIGHT, 0 },
    { "state",        RAD_OPD_INOUT,  0 },
    { "state_idx",    RAD_OPD_IN,     0 },
    { "cu",           RAD_OPD_IN,     0 },
    { "num_accepted", RAD_OPD_IN,     1 },
    { "has_init",     RAD_OPD_IN,     1 },
    { "o",            RAD_OPD_OUT,    0 },
    { "conv_w",       RAD_OPD_WEIGHT, 1 },
    { "conv_state",   RAD_OPD_INOUT,  1 },
    { "conv_idx",     RAD_OPD_IN,     1 },
    { "in_x",         RAD_OPD_IN,     1 },
    { "ab_w",         RAD_OPD_WEIGHT, 1 },
    { "z_gate",       RAD_OPD_IN,     1 },
    { "o_norm_w",     RAD_OPD_WEIGHT, 1 },
    { "o_q",          RAD_OPD_OUT,    1 },
    { "o_scale",      RAD_OPD_OUT,    1 },
};

static const RadParamSpec pGdpChunk[] = {
    P_INT("M"),
    P_INT("heads"),
    P_INT("head_k"),
    P_INT("head_v"),
    P_INT("householder"),
    P_INTO("chunk"),
    P_F64("scale"),
    P_F64("l2_eps"),
    P_STR("dtype"),
    P_F64O("decay_lower_bound"),
};
static const RadOperandSpec oGdpChunk[] = {
    { "q",         RAD_OPD_IN,     0 },
    { "k",         RAD_OPD_IN,     0 },
    { "v",         RAD_OPD_IN,     0 },
    { "a",         RAD_OPD_IN,     0 },
    { "b",         RAD_OPD_IN,     0 },
    { "A_log",     RAD_OPD_WEIGHT, 0 },
    { "dt_bias",   RAD_OPD_WEIGHT, 0 },
    { "state",     RAD_OPD_INOUT,  0 },
    { "state_idx", RAD_OPD_IN,     0 },
    { "cu",        RAD_OPD_IN,     0 },
    { "has_init",  RAD_OPD_IN,     1 },
    { "o",         RAD_OPD_OUT,    0 },
};

/* Exact stock ABI 52 layernorm schema (kRadSp_113 / kRadSo_134). */
static const RadParamSpec pLayerNorm[] = {
    P_INT("M"),
    P_INT("n"),
    P_F64("eps"),
    P_STR("dtype"),
};
static const RadOperandSpec oLayerNorm[] = {
    { "x", RAD_OPD_IN,     0 },
    { "w", RAD_OPD_WEIGHT, 0 },
    { "b", RAD_OPD_WEIGHT, 1 },
    { "y", RAD_OPD_OUT,    0 },
};

static const RadParamSpec pDraftIdsRemap[] = {
    P_INT("M"),
    P_INT("R"),
    P_INT("N"),
};
static const RadOperandSpec oDraftIdsRemap[] = {
    { "table", RAD_OPD_WEIGHT, 0 },
    { "idx",   RAD_OPD_INOUT,  0 },
    { "val",   RAD_OPD_IN,     1 },
    { "pairs", RAD_OPD_OUT,    1 },
};

static const RadParamSpec pArWresWriteRead[] = {
    P_INT("world_size"),
    P_INT("M"),
    P_INT("n"),
    P_INT("streams"),
    P_INT("group"),
    P_F64("max_forget"),
    P_F64("eps"),
    P_STR("dtype"),
    P_INTO("reduce_u2"),
    P_INTO("overlap"),
};
static const RadParamSpec pArWresWriteReadout[] = {
    P_INT("world_size"),
    P_INT("M"),
    P_INT("n"),
    P_INT("streams"),
    P_F64("max_forget"),
    P_F64("eps"),
    P_STR("dtype"),
    P_INTO("reduce_u2"),
    P_INTO("overlap"),
};
/* Exact stock ABI 52 ar_rmsnorm_had_quant_i8g schema (kRadSp_7 / kRadSo_10). */
static const RadParamSpec pArRmsNormHadQuantI8g[] = {
    P_INT("M"),
    P_INT("n"),
    P_F64("eps"),
    P_INT("group"),
    P_INT("world_size"),
    P_STR("dtype"),
    P_F64O("wadd"),
    P_INTO("wire"),
    P_INTO("overlap"),
};
static const RadOperandSpec oArRmsNormHadQuantI8g[] = {
    { "x",        RAD_OPD_INOUT,  0 },
    { "residual", RAD_OPD_INOUT,  1 },
    { "w",        RAD_OPD_WEIGHT, 0 },
    { "q",        RAD_OPD_OUT,    0 },
    { "scale",    RAD_OPD_OUT,    0 },
    { "out_bf16", RAD_OPD_OUT,    1 },
};
static const RadParamSpec pWresWriteRead[] = {
    P_INT("M"),
    P_INT("n"),
    P_INT("streams"),
    P_INT("group"),
    P_F64("max_forget"),
    P_F64("eps"),
    P_STR("dtype"),
};
static const RadParamSpec pWresWriteReadout[] = {
    P_INT("M"),
    P_INT("n"),
    P_INT("streams"),
    P_F64("max_forget"),
    P_F64("eps"),
    P_STR("dtype"),
};
static const RadOperandSpec oArWresWriteReadout[] = {
    { "u",     RAD_OPD_IN,     0 },
    { "u2",    RAD_OPD_IN,     1 },
    { "wl",    RAD_OPD_WEIGHT, 0 },
    { "rl",    RAD_OPD_WEIGHT, 0 },
    { "s",     RAD_OPD_INOUT,  0 },
    { "r_out", RAD_OPD_WEIGHT, 0 },
    { "w_out", RAD_OPD_WEIGHT, 0 },
    { "y",     RAD_OPD_OUT,    0 },
};
static const RadOperandSpec oArWresWriteRead1[] = {
    { "u",    RAD_OPD_IN,     0 },
    { "u2",   RAD_OPD_IN,     1 },
    { "wl",   RAD_OPD_WEIGHT, 0 },
    { "rl",   RAD_OPD_WEIGHT, 0 },
    { "s",    RAD_OPD_INOUT,  0 },
    { "r1",   RAD_OPD_WEIGHT, 0 },
    { "w1",   RAD_OPD_WEIGHT, 0 },
    { "q8_1", RAD_OPD_OUT,    0 },
    { "s8_1", RAD_OPD_OUT,    0 },
    { "x_1",  RAD_OPD_OUT,    1 },
};
static const RadOperandSpec oArWresWriteRead2[] = {
    { "u",    RAD_OPD_IN,     0 },
    { "u2",   RAD_OPD_IN,     1 },
    { "wl",   RAD_OPD_WEIGHT, 0 },
    { "rl",   RAD_OPD_WEIGHT, 0 },
    { "s",    RAD_OPD_INOUT,  0 },
    { "r1",   RAD_OPD_WEIGHT, 0 },
    { "w1",   RAD_OPD_WEIGHT, 0 },
    { "r2",   RAD_OPD_WEIGHT, 0 },
    { "w2",   RAD_OPD_WEIGHT, 0 },
    { "q8_1", RAD_OPD_OUT,    0 },
    { "s8_1", RAD_OPD_OUT,    0 },
    { "x_1",  RAD_OPD_OUT,    1 },
    { "q8_2", RAD_OPD_OUT,    0 },
    { "s8_2", RAD_OPD_OUT,    0 },
    { "x_2",  RAD_OPD_OUT,    1 },
};

static const RadParamSpec pArMoeGatherI8g[] = {
    P_INT("world_size"),
    P_INT("M"),
    P_INT("n"),
    P_INT("top_k"),
    P_INT("group"),
    P_F64("eps"),
    P_STR("dtype"),
};
static const RadOperandSpec oArMoeGatherI8g[] = {
    { "edn",    RAD_OPD_IN,     0 },
    { "ew",     RAD_OPD_IN,     0 },
    { "sorted", RAD_OPD_IN,     0 },
    { "gain",   RAD_OPD_WEIGHT, 0 },
    { "q8",     RAD_OPD_OUT,    0 },
    { "s8",     RAD_OPD_OUT,    0 },
    { "x",      RAD_OPD_OUT,    1 },
};

static const RadParamSpec pSdsaDenseSlots[] = {
    P_INT("M"),
    P_INT("topk"),
    P_INT("block_size"),
    P_INT("seqs"),
};
static const RadOperandSpec oSdsaDenseSlots[] = {
    { "bt",     RAD_OPD_IN,  0 },
    { "pos",    RAD_OPD_IN,  0 },
    { "cu",     RAD_OPD_IN,  0 },
    { "slots",  RAD_OPD_OUT, 0 },
    { "length", RAD_OPD_OUT, 0 },
};

static const RadParamSpec pSdsaIdxKStoreGate[] = {
    P_INT("M"),
    P_INT("n"),
    P_INT("heads"),
    P_INT("block_size"),
    P_F64("eps"),
    P_STR("dtype"),
};
static const RadOperandSpec oSdsaIdxKStoreGate[] = {
    { "kw",    RAD_OPD_IN,     0 },
    { "w",     RAD_OPD_WEIGHT, 0 },
    { "b",     RAD_OPD_WEIGHT, 1 },
    { "sm",    RAD_OPD_IN,     0 },
    { "cache", RAD_OPD_INOUT,  0 },
    { "gate",  RAD_OPD_OUT,    1 },
};

static const RadParamSpec pLayerNormHadQuantI8g[] = {
    P_INT("M"),
    P_INT("n"),
    P_INT("group"),
    P_F64("eps"),
    P_STR("dtype"),
};
static const RadOperandSpec oLayerNormHadQuantI8g[] = {
    { "x",     RAD_OPD_IN,     0 },
    { "w",     RAD_OPD_WEIGHT, 0 },
    { "b",     RAD_OPD_WEIGHT, 1 },
    { "q8",    RAD_OPD_OUT,    0 },
    { "s8",    RAD_OPD_OUT,    0 },
    { "x_out", RAD_OPD_OUT,    1 },
};

static const RadParamSpec pMoeMxUpRelu2Fp8[] = {
    P_INT("M"),
    P_INT("N"),
    P_INT("K"),
    P_INT("n_expert"),
    P_INT("top_k"),
    P_F64("limit"),
    P_INTO("round"),
    P_STR("dtype"),
};
static const RadOperandSpec oMoeMxUpRelu2Fp8[] = {
    { "x",           RAD_OPD_IN,   0 },
    { "w",           RAD_OPD_WTAB, 0 },
    { "w_scale",     RAD_OPD_WTAB, 0 },
    { "sorted_tok",  RAD_OPD_IN,   0 },
    { "expert_offset", RAD_OPD_IN, 0 },
    { "w_odd",       RAD_OPD_WTAB, 0 },
    { "w_odd_scale", RAD_OPD_WTAB, 0 },
    { "q",           RAD_OPD_OUT,  0 },
    { "q_scale",     RAD_OPD_OUT,  0 },
};

static const RadParamSpec pMoeMxDownDecode[] = {
    P_INT("M"),
    P_INT("N"),
    P_INT("K"),
    P_INT("n_expert"),
    P_INT("top_k"),
    P_STR("dtype"),
};
static const RadOperandSpec oMoeMxDownDecode[] = {
    { "a",           RAD_OPD_IN,   0 },
    { "a_scale",     RAD_OPD_IN,   0 },
    { "w",           RAD_OPD_WTAB, 0 },
    { "w_scale",     RAD_OPD_WTAB, 0 },
    { "sorted_tok",  RAD_OPD_IN,   0 },
    { "expert_offset", RAD_OPD_IN, 0 },
    { "w_odd",       RAD_OPD_WTAB, 0 },
    { "w_odd_scale", RAD_OPD_WTAB, 0 },
    { "y",           RAD_OPD_OUT,  0 },
};

static const RadParamSpec pMtpNormHq[] = {
    P_INT("M"),
    P_INT("n"),
    P_INT("group"),
    P_F64("eps"),
    P_STR("dtype"),
};
static const RadOperandSpec oMtpEhHq[] = {
    { "emb", RAD_OPD_IN,     0 },
    { "hid", RAD_OPD_IN,     0 },
    { "en",  RAD_OPD_WEIGHT, 0 },
    { "hn",  RAD_OPD_WEIGHT, 0 },
    { "q8",  RAD_OPD_OUT,    0 },
    { "s8",  RAD_OPD_OUT,    0 },
};
static const RadOperandSpec oMtpJoinHq[] = {
    { "x0",   RAD_OPD_IN,     0 },
    { "br",   RAD_OPD_IN,     0 },
    { "ids",  RAD_OPD_IN,     1 },
    { "fn",   RAD_OPD_WEIGHT, 0 },
    { "sn",   RAD_OPD_WEIGHT, 0 },
    { "r1",   RAD_OPD_OUT,    0 },
    { "fq8",  RAD_OPD_OUT,    0 },
    { "fs8",  RAD_OPD_OUT,    0 },
    { "fx",   RAD_OPD_OUT,    1 },
    { "rq8",  RAD_OPD_OUT,    0 },
    { "rs8",  RAD_OPD_OUT,    0 },
    { "rx",   RAD_OPD_OUT,    1 },
};

static const RadParamSpec pMtpArEhHq[] = {
    P_INT("world_size"),
    P_INT("M"),
    P_INT("n"),
    P_INT("group"),
    P_F64("eps"),
    P_STR("dtype"),
    P_INTO("shard_rank"),
};
static const RadParamSpec pMtpArNormHq[] = {
    P_INT("world_size"),
    P_INT("M"),
    P_INT("n"),
    P_INT("group"),
    P_F64("eps"),
    P_STR("dtype"),
};
static const RadOperandSpec oMtpArX0Hq[] = {
    { "x0", RAD_OPD_INOUT,  0 },
    { "an", RAD_OPD_WEIGHT, 0 },
    { "q8", RAD_OPD_OUT,    0 },
    { "s8", RAD_OPD_OUT,    0 },
    { "xo", RAD_OPD_OUT,    1 },
};
static const RadParamSpec pMtpArHeadI8[] = {
    P_INT("world_size"),
    P_INT("M"),
    P_INT("n"),
    P_INT("group"),
    P_F64("eps"),
    P_STR("dtype"),
    P_INTO("reduce_u2"),
};
static const RadOperandSpec oMtpArHeadI8[] = {
    { "sout", RAD_OPD_IN,     0 },
    { "rout", RAD_OPD_IN,     0 },
    { "r1",   RAD_OPD_IN,     0 },
    { "norm", RAD_OPD_WEIGHT, 0 },
    { "hid",  RAD_OPD_OUT,    0 },
    { "dq",   RAD_OPD_OUT,    0 },
    { "ds",   RAD_OPD_OUT,    0 },
    { "dsum", RAD_OPD_OUT,    1 },
};

static const RadParamSpec pSdsaDensePrep[] = {
    P_INT("M"),
    P_INT("head_dim"),
    P_INT("idx_n"),
    P_INT("idx_k"),
    P_INT("topk"),
    P_INT("block_size"),
    P_INT("seqs"),
    P_F64("eps"),
    P_STR("dtype"),
};
static const RadOperandSpec oSdsaDensePrep[] = {
    { "kv_in",   RAD_OPD_IN,     0 },
    { "core_sm", RAD_OPD_IN,     0 },
    { "core_kv", RAD_OPD_INOUT,  0 },
    { "x",       RAD_OPD_IN,     0 },
    { "wkw",     RAD_OPD_WEIGHT, 0 },
    { "kn_w",    RAD_OPD_WEIGHT, 0 },
    { "kn_b",    RAD_OPD_WEIGHT, 1 },
    { "idx_sm",  RAD_OPD_IN,     0 },
    { "idx_kv",  RAD_OPD_INOUT,  0 },
    { "kw_tmp",  RAD_OPD_OUT,    0 },
    { "bt",      RAD_OPD_IN,     0 },
    { "pos",     RAD_OPD_IN,     0 },
    { "cu",      RAD_OPD_IN,     0 },
    { "slots",   RAD_OPD_OUT,    0 },
    { "length",  RAD_OPD_OUT,    0 },
};
/* Brilliance: the stock coupled-MTP proposal schema (abi/rad_op_schemas.h `mtp_couple_propose`). Upstream
 * Radiance's libr4d declares it; on Windows only spechub does, and a NemoChonk profile does not load spechub,
 * so this library declares it itself for its `nemo_mtp_couple_proposal_wave` row (the export below returns
 * the SDK's schema). */
static const RadParamSpec pMtpCouplePropose[] = {
    P_INT("M"),
    P_INT("n_vocab"),
    P_INT("round"),
    P_INT("max_rounds"),
    { "q_temp", RAD_P_F64, RAD_OPTIONAL, 0 },
};
static const RadOperandSpec oMtpCouplePropose[] = {
    { "idx",     RAD_OPD_INOUT, 0 },
    { "val",     RAD_OPD_IN,    0 },
    { "seq_ids", RAD_OPD_IN,    0 },
    { "draw",    RAD_OPD_IN,    0 },
    { "state",   RAD_OPD_INOUT, 0 },
    { "tokens",  RAD_OPD_OUT,   1 },
    { "prev",    RAD_OPD_OUT,   1 },
};

static const RadParamSpec pArWresWriteReadMoeGather[] = {
    P_INT("world_size"),
    P_INT("M"),
    P_INT("n"),
    P_INT("n_lat"),
    P_INT("top_k"),
    P_INT("streams"),
    P_INT("group"),
    P_INT("lat_group"),
    P_F64("max_forget"),
    P_F64("eps"),
    P_F64("lat_eps"),
    P_STR("dtype"),
};
static const RadOperandSpec oArWresWriteReadMoeGather[] = {
    { "u",       RAD_OPD_IN,     0 },
    { "wl",      RAD_OPD_WEIGHT, 0 },
    { "rl",      RAD_OPD_WEIGHT, 0 },
    { "s",       RAD_OPD_INOUT,  0 },
    { "r1",      RAD_OPD_WEIGHT, 0 },
    { "w1",      RAD_OPD_WEIGHT, 0 },
    { "q8_1",    RAD_OPD_OUT,    0 },
    { "s8_1",    RAD_OPD_OUT,    0 },
    { "x_1",     RAD_OPD_OUT,    1 },
    { "edn",     RAD_OPD_IN,     0 },
    { "ew",      RAD_OPD_IN,     0 },
    { "sorted",  RAD_OPD_IN,     0 },
    { "w_lnorm", RAD_OPD_WEIGHT, 0 },
    { "ln_q8",   RAD_OPD_OUT,    0 },
    { "ln_s8",   RAD_OPD_OUT,    0 },
};

static const RadParamSpec pSdsaTp2QExchange[] = {
    P_INT("world_size"),
    P_INT("M"),
    P_INT("local_q"),
    P_STR("dtype"),
};
static const RadOperandSpec oSdsaTp2QExchange[] = {
    { "q_in", RAD_OPD_IN,  0 },
    { "q_sh", RAD_OPD_OUT, 0 },
};

static const RadParamSpec pSdsaTp2OExchangeI8g[] = {
    P_INT("world_size"),
    P_INT("M"),
    P_INT("local_q"),
    P_INT("group"),
};
static const RadOperandSpec oSdsaTp2OExchangeI8g[] = {
    { "o_sh_q8", RAD_OPD_IN,  0 },
    { "o_sh_s8", RAD_OPD_IN,  0 },
    { "attn_q8", RAD_OPD_OUT, 0 },
    { "attn_s8", RAD_OPD_OUT, 0 },
};
static const RadParamSpec pGemmNtQRelu2HadI8g[] = {
    P_INT("M"),
    P_INT("N"),
    P_INT("K"),
    P_INT("group"),
    P_F64("limit"),
    P_INTO("round"),
    P_STR("dtype"),
};
static const RadOperandSpec oGemmNtQRelu2HadI8g[] = {
    { "a",        RAD_OPD_IN,     0 },
    { "a_scale",  RAD_OPD_IN,     0 },
    { "b",        RAD_OPD_WEIGHT, 0 },
    { "b_scale",  RAD_OPD_WEIGHT, 0 },
    { "q",        RAD_OPD_OUT,    0 },
    { "scale",    RAD_OPD_OUT,    0 },
    { "out_bf16", RAD_OPD_OUT,    1 },
};
static const RadParamSpec pGdpClampA[] = {
    P_INT("M"),
    P_INT("heads"),
    P_F64("decay_lower_bound"),
    P_STR("dtype"),
};
static const RadOperandSpec oGdpClampA[] = {
    { "a",       RAD_OPD_INOUT,  0 },
    { "A_log",   RAD_OPD_WEIGHT, 0 },
    { "dt_bias", RAD_OPD_WEIGHT, 0 },
};
static const RadParamSpec pRouterSigmTopk[] = {
    P_INT("M"),
    P_INT("n_expert"),
    P_INT("top_k"),
    P_INTO("norm"),
    P_INTO("bias_logit"),
    P_F64("route_scale"),
    P_STR("dtype"),
};
static const RadOperandSpec oRouterSigmTopk[] = {
    { "logits", RAD_OPD_IN,     0 },
    { "bias",   RAD_OPD_WEIGHT, 0 },
    { "ids",    RAD_OPD_OUT,    0 },
    { "ew",     RAD_OPD_OUT,    0 },
};
static const RadParamSpec pRouterSigmTopkScatter[] = {
    P_INT("M"),
    P_INT("n_expert"),
    P_INTO("n_local"),
    P_INT("top_k"),
    P_INTO("norm"),
    P_F64("route_scale"),
    P_STR("dtype"),
    P_INTO("expert_base"),
    P_INTO("bias_logit"),
    P_STRO("protect"),
};
static const RadOperandSpec oRouterSigmTopkScatter[] = {
    { "logits", RAD_OPD_IN,     0 },
    { "bias",   RAD_OPD_WEIGHT, 0 },
    { "ids",    RAD_OPD_OUT,    0 },
    { "ew",     RAD_OPD_OUT,    0 },
    { "sorted", RAD_OPD_OUT,    0 },
    { "eoff",   RAD_OPD_OUT,    0 },
    { "ecnt",   RAD_OPD_OUT,    0 },
    { "sgate",  RAD_OPD_OUT,    1 },
    { "inv",    RAD_OPD_OUT,    1 },
};
static const RadOperandSpec oMtpJoinSingleHq[] = {
    { "x0",   RAD_OPD_IN,     0 },
    { "br",   RAD_OPD_IN,     0 },
    { "ids",  RAD_OPD_IN,     1 },
    { "fn",   RAD_OPD_WEIGHT, 0 },
    { "r1",   RAD_OPD_OUT,    0 },
    { "fq8",  RAD_OPD_OUT,    0 },
    { "fs8",  RAD_OPD_OUT,    0 },
    { "fx",   RAD_OPD_OUT,    1 },
};
static const RadOpSchema kSchemas[] = {
    SCHEMA("gemm_nt_f32", pGemmNtF32, oGemmNtF32,
           "y = a @ b^T in f32 output over bf16 inputs"),
    SCHEMA("nemo_mqa_attn_sparse", pMqaSparse, oMqaSparse,
           "OOT paired-row sparse MQA prefill over selected physical cache slots"),
    SCHEMA("gdp_post_had_quant_i8g", pGdpPostI8g, oGdpPostI8g,
           "Fused silu(z)*core + per-head RMSNorm(head_v=64) + gain + FWHT128 + int8 quant"),
    SCHEMA("relu2_clamped_had_quant_i8g", pRelu2I8g, oRelu2I8g,
           "Fused tanh-clamped ReLU^2 + FWHT128 + symmetric int8 quant"),
    SCHEMA("relu2_clamped_quant_fp8", pRelu2Fp8, oRelu2Fp8,
           "Fused tanh-clamped ReLU^2 + per-32 UE8M0 E4M3 FP8 quant with optional active_rows cap"),
    SCHEMA("wres_read_norm_had_quant_i8g", pWresReadI8g, oWresReadI8g,
           "Fused wide-residual read + RMSNorm + FWHT128 + symmetric int8 quant"),
    SCHEMA("wres_read2_norm_had_quant_i8g", pWresRead2I8g, oWresRead2I8g,
           "Dual fused wide-residual read + RMSNorm + FWHT128 + int8 quant for shortcut MoE"),
    SCHEMA("ar_wres_write", pArWresWrite, oArWresWrite,
           "TP2 exact-wire P2P all-reduce of u (after optional local bf16 add u2) + wide-residual write"),
    SCHEMA("nemo_router_sigmoid_gemm_topk_scatter", pRouterSigmFused, oRouterSigmFused,
           "OOT fused BF16/F32 router GEMM + sigmoid bias top-k + stable counting scatter"),
    SCHEMA("nemo_gdp_update_rsplit", pGdpUpdate, oGdpUpdate,
           "OOT row-split chained gated DeltaProduct recurrent decode/verify update"),
    SCHEMA("layernorm", pLayerNorm, oLayerNorm,
           "y = (x - mean) * rsqrt(var + eps) * w + b, biased variance. `b` is optional."),
    SCHEMA("draft_ids_remap", pDraftIdsRemap, oDraftIdsRemap,
           "Remap [M, R] local MTP shortlist indices through per-rank global ID table"),
    SCHEMA("ar_wres_write_read_norm_had_quant_i8g", pArWresWriteRead, oArWresWriteRead1,
           "TP2 P2P all-reduce + wide-residual write + 1-port read/RMSNorm/FWHT128/i8g"),
    SCHEMA("ar_wres_write_read2_norm_had_quant_i8g", pArWresWriteRead, oArWresWriteRead2,
           "TP2 P2P all-reduce + wide-residual write + 2-port read/RMSNorm/FWHT128/i8g"),
    SCHEMA("wres_write_read_norm_had_quant_i8g", pWresWriteRead, oArWresWriteRead1,
           "Local wide-residual write + 1-port read/RMSNorm/FWHT128/i8g with nontemporal S"),
    SCHEMA("wres_write_read2_norm_had_quant_i8g", pWresWriteRead, oArWresWriteRead2,
           "Local wide-residual write + 2-port read/RMSNorm/FWHT128/i8g with nontemporal S"),
    SCHEMA("wres_write_readout_rmsnorm", pWresWriteReadout, oArWresWriteReadout,
           "Local wide-residual write + WideReadout + final RMSNorm (n=3072) with nontemporal S"),
    SCHEMA("ar_moe_gather_rmsnorm_had_quant_i8g", pArMoeGatherI8g, oArMoeGatherI8g,
           "Fused MoE gather + TP2 exact-wire P2P AR + RMSNorm(n=768) + FWHT128 + i8g"),
    SCHEMA("sdsa_dense_slots", pSdsaDenseSlots, oSdsaDenseSlots,
           "Exact dense causal slot list for SDSA when live_cols <= topk"),
    SCHEMA("sdsa_idx_k_store_gate", pSdsaIdxKStoreGate, oSdsaIdxKStoreGate,
           "Fused SDSA indexer k_norm + ceil_pow2 E4M3 quant + KV store + optional gate cast"),
    SCHEMA("layernorm_had_quant_i8g", pLayerNormHadQuantI8g, oLayerNormHadQuantI8g,
           "Single-pass register-cached LayerNorm(n=3072) + FWHT128 + symmetric int8 quant"),
    SCHEMA("moe_mxfp4_up_relu2_fp8", pMoeMxUpRelu2Fp8, oMoeMxUpRelu2Fp8,
           "Persistent chained BF16->MXFP8->MXFP4 up + clamped ReLU^2 + UE8M0 FP8 quant"),
    SCHEMA("moe_mxfp4_down_decode", pMoeMxDownDecode, oMoeMxDownDecode,
           "Persistent chained direct-dot MXFP4 down projection for decode/verify (M <= 8)"),
    SCHEMA("mtp_enorm_hnorm_had_quant_i8g", pMtpNormHq, oMtpEhHq,
           "Fused MTP RMSNorm(emb) + RMSNorm(hid) + concat + FWHT128 + symmetric int8 quant"),
    SCHEMA("mtp_join_dual_norm_had_quant_i8g", pMtpNormHq, oMtpJoinHq,
           "Fused MTP optional gather + r1=x0+br + dual RMSNorm/FWHT128/i8g (ffn + route)"),
    SCHEMA("mtp_ar_enorm_hnorm_had_quant_i8g", pMtpArEhHq, oMtpEhHq,
           "TP2 P2P AR(emb)+RMSNorm(en) || RMSNorm(hid; hn) + concat + FWHT128 + i8g"),
    SCHEMA("mtp_ar_x0_rmsnorm_had_quant_i8g", pMtpArNormHq, oMtpArX0Hq,
           "TP2 P2P AR(x0) in-place + RMSNorm(an) + FWHT128 + symmetric int8 quant"),
    SCHEMA("mtp_ar_join_dual_norm_had_quant_i8g", pMtpArNormHq, oMtpJoinHq,
           "TP2 P2P AR(br[src]) + optional gather + r1=x0+br + dual RMSNorm/FWHT128/i8g"),
    SCHEMA("mtp_ar_add2_rmsnorm_quant_i8", pMtpArHeadI8, oMtpArHeadI8,
           "TP2 P2P AR(sout) + rout + r1 + RMSNorm -> hidden + step-order quant_act_i8"),
    SCHEMA("ar_wres_write_readout_rmsnorm", pArWresWriteReadout, oArWresWriteReadout,
           "TP2 P2P all-reduce + wide-residual write + WideReadout + final RMSNorm"),
    SCHEMA("sdsa_dense_prep", pSdsaDensePrep, oSdsaDensePrep,
           "Fused SDSA dense-bypass kv_store_fp8ds + idx_wkw[0..127] + k_norm/store + dense_slots"),
    SCHEMA("mtp_couple_propose", pMtpCouplePropose, oMtpCouplePropose,
           "Linear MTP round: x~Q over the final top8 (stock schema; Brilliance declares it here)"),
    SCHEMA("ar_wres_write_read_moe_gather_norm_had_quant_i8g",
           pArWresWriteReadMoeGather, oArWresWriteReadMoeGather,
           "Packed 3840-elem TP2 AR(u[3072] + MoE gather[768]) + wres_write + 1-port read/i8g + latent RMSNorm/i8g"),
    SCHEMA("sdsa_tp2_q_exchange", pSdsaTp2QExchange, oSdsaTp2QExchange,
           "TP2 SDSA query-row transpose exchange [M, local_q] -> [rn, 2*local_q]"),
    SCHEMA("sdsa_tp2_o_exchange_i8g", pSdsaTp2OExchangeI8g, oSdsaTp2OExchangeI8g,
           "TP2 SDSA attention output (q8, s8) transpose exchange [rn, 2*local_q] -> [M, local_q]"),
    SCHEMA("gemm_nt_q_relu2_had_i8g", pGemmNtQRelu2HadI8g, oGemmNtQRelu2HadI8g,
           "gemm_nt_q over an [N, K] quantised weight with relu2_clamped_had_quant_i8g in the epilogue: the product is rounded to bf16, passed through max(limit * tanh(x / limit), 0)^2 rounded to bf16 (written to optional out_bf16 when bound), rotated by a width-128 Walsh-Hadamard transform, and quantised to per-group symmetric int8 codes and f32 scales."),
    SCHEMA("ar_wres_write_read_wht6_had_quant_i8g", pArWresWriteRead, oArWresWriteRead1,
           "TP2 WHT6 coded P2P AR + wide-residual write + 1-port read/RMSNorm/FWHT128/i8g (M >= 65)"),
    SCHEMA("ar_wres_write_read2_wht6_had_quant_i8g", pArWresWriteRead, oArWresWriteRead2,
           "TP2 WHT6 coded P2P AR + wide-residual write + 2-port read/RMSNorm/FWHT128/i8g (M >= 65)"),
    SCHEMA("ar_wres_write_readout_wht6_rmsnorm", pArWresWriteReadout, oArWresWriteReadout,
           "TP2 WHT6 coded P2P AR + wide-residual write + WideReadout + final RMSNorm (M >= 65)"),
    SCHEMA("mqa_attn_sparse", pMqaSparse, oMqaSparseStock,
           "Sparse MQA over per-row token slots with optional fused Hadamard-128 int8 output"),
    SCHEMA("dsa_token_score", pDsaTokenScore, oDsaTokenScore,
           "Score causal remote indexer tokens via multi-head FP8 WMMA with ReLU and per-head gates."),
    SCHEMA("nemo_gdp_clamp_a", pGdpClampA, oGdpClampA,
           "In-place upper clamp of GDP decay logits a so log_decay >= decay_lower_bound in gdp_chunk"),
    SCHEMA("nemo_router_sigmoid_topk", pRouterSigmTopk, oRouterSigmTopk,
           "OOT sigmoid router top-k supporting score-space (bias_logit=0) and logit-space (bias_logit=1)"),
    SCHEMA("nemo_router_sigmoid_topk_scatter", pRouterSigmTopkScatter, oRouterSigmTopkScatter,
           "OOT chained sigmoid router top-k + stable counting scatter supporting bias_logit=0|1"),
    SCHEMA("sdsa_tp_q_exchange", pSdsaTp2QExchange, oSdsaTp2QExchange,
           "TP4/TP8 SDSA query-row transpose exchange [M, local_q] -> [ceil(M/W), W*local_q]"),
    SCHEMA("sdsa_tp_o_exchange_i8g", pSdsaTp2OExchangeI8g, oSdsaTp2OExchangeI8g,
           "TP4/TP8 SDSA attention output (q8, s8) transpose exchange [ceil(M/W), W*local_q] -> [M, local_q]"),
    SCHEMA("mtp_join_norm_had_quant_i8g", pMtpNormHq, oMtpJoinSingleHq,
           "Fused sequential MTP optional gather + r1=x0+br + single-port RMSNorm/FWHT128/i8g"),
    SCHEMA("mtp_ar_join_norm_had_quant_i8g", pMtpArNormHq, oMtpJoinSingleHq,
           "TP4/TP8 AR(br[src]) + optional gather + r1=x0+br + single-port RMSNorm/FWHT128/i8g"),
    SCHEMA("ar_rmsnorm_had_quant_i8g", pArRmsNormHadQuantI8g, oArRmsNormHadQuantI8g,
           "the two-rank all-reduce of x and rmsnorm_had_quant_i8g after it, in one kernel; either wire, as ar_rmsnorm_quant_fp8."),
    SCHEMA("nemo_gdp_chunk", pGdpChunk, oGdpChunk,
           "OOT chunked WY gated DeltaProduct prefill with optional inline decay_lower_bound clamp"),
};

/* ==================================================================================== kernels */

static const RadConstraint cGemmNtF32Wmma[] = {
    C_GE("M", 65),
    C_LE("M", 65535),
    C_GE("N", 16),
    C_DIV("N", 16),
    C_GE("K", 16),
    C_DIV("K", 16),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cMqaSparsePairH256_8[] = {
    C_GE("M", 65),
    C_LE("M", 65535),
    C_EQ("heads", 8),
    C_EQ("head_dim", 256),
    C_EQ("block_size", 16),
    C_IN("dtype", "bf16"),
    C_IN("kv_dtype", "fp8_ds"),
};

static const RadConstraint cMqaSparsePairH256_4[] = {
    C_GE("M", 65),
    C_LE("M", 65535),
    C_EQ("heads", 4),
    C_EQ("head_dim", 256),
    C_EQ("block_size", 16),
    C_IN("dtype", "bf16"),
    C_IN("kv_dtype", "fp8_ds"),
};

static const RadConstraint cMqaSparsePairH256_16[] = {
    C_GE("M", 65),
    C_LE("M", 65535),
    C_EQ("heads", 16),
    C_EQ("head_dim", 256),
    C_EQ("block_size", 16),
    C_IN("dtype", "bf16"),
    C_IN("kv_dtype", "fp8_ds"),
};

static const RadConstraint cMqaSparsePairH256_32[] = {
    C_GE("M", 33),
    C_LE("M", 65535),
    C_EQ("heads", 32),
    C_EQ("head_dim", 256),
    C_EQ("block_size", 16),
    C_IN("dtype", "bf16"),
    C_IN("kv_dtype", "fp8_ds"),
};

static const RadConstraint cGdpPost256[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("head_v", 64), C_EQ("group", 256), C_GE("n", 256), C_DIV("n", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cGdpPost128[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("head_v", 64), C_EQ("group", 128), C_GE("n", 128), C_DIV("n", 128),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cRelu2I8g256[] = {
    C_GE("M", 1),
    C_EQ("group", 256), C_GE("n", 256), C_DIV("n", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cRelu2I8g128[] = {
    C_GE("M", 1),
    C_EQ("group", 128), C_GE("n", 128), C_DIV("n", 128),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cRelu2Fp8[] = {
    C_GE("M", 1),
    C_EQ("group", 32), C_GE("n", 128), C_DIV("n", 128),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cWresRead256[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 3072), C_GE("streams", 1), C_LE("streams", 8), C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cWresRead128[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 3072), C_GE("streams", 1), C_LE("streams", 8), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cArWresWrite[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 1), C_LE("M", 128),
    C_GE("n", 8), C_DIV("n", 8),
    C_GE("streams", 1), C_LE("streams", 8),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cRouterSigmFused[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_GE("K", 16), C_DIV("K", 16),
    C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cGdpUpdateRsplit[] = {
    C_GE("M", 1),
    C_EQ("head_k", 128),
    C_GE("head_v", 8), C_LE("head_v", 128), C_DIV("head_v", 8),
    C_GE("householder", 1), C_LE("householder", 4),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cGdpChunk[] = {
    C_GE("M", 1),
    C_EQ("head_k", 128),
    C_GE("head_v", 32), C_LE("head_v", 128), C_DIV("head_v", 32),
    C_GE("householder", 2), C_LE("householder", 4),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cLayerNormBf16[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_GE("n", 1),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cDraftIdsRemap[] = {
    C_GE("M", 1),
    C_GE("R", 1), C_LE("R", 32),
    C_GE("N", 1),
};

static const RadConstraint cArWresWriteRead256[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 3072),
    C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteRead128[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 3072),
    C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cArMoeGather256[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 768),
    C_GE("top_k", 1), C_LE("top_k", 32),
    C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArMoeGather128[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 768),
    C_GE("top_k", 1), C_LE("top_k", 32),
    C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cSdsaDenseSlots[] = {
    C_GE("M", 1),
    C_GE("topk", 1),
    C_GE("block_size", 1),
    C_GE("seqs", 1),
};

static const RadConstraint cSdsaIdxKStoreGate[] = {
    C_GE("M", 1),
    C_EQ("n", 128),
    C_GE("heads", 1), C_LE("heads", 32),
    C_GE("block_size", 1),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cLayerNormHq256[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 3072),
    C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cLayerNormHq128[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 3072),
    C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cMoeMxUpRelu2Fp8[] = {
    C_GE("M", 1), C_LE("M", 32),
    C_GE("N", 32), C_DIV("N", 32),
    C_GE("K", 128), C_LE("K", 1536), C_DIV("K", 128),
    C_GE("n_expert", 2), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32),
    C_IN("dtype", "mxfp4a8"),
};
static const RadConstraint cMoeMxDownDecode[] = {
    C_GE("M", 1), C_LE("M", 32),
    C_GE("N", 4), C_DIV("N", 4),
    C_GE("K", 128), C_DIV("K", 128),
    C_GE("n_expert", 2), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32),
    C_IN("dtype", "mxfp4a8"),
};
static const RadConstraint cPleConvW4Bf16[] = {
    C_GE("n", 4), C_DIV("n", 4),
    C_EQ("width", 4),
    C_EQ("dilation", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMtpNormHq256[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 3072), C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMtpNormHq128[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 3072), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMtpArNormHq256[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 3072), C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMtpArNormHq128[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 3072), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMtpArHeadI8[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 3072), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadout[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 3072),
    C_GE("streams", 1), C_LE("streams", 8),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cWresWriteRead256[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 3072),
    C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cWresWriteRead128[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 3072),
    C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cWresWriteReadout[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 3072),
    C_GE("streams", 1), C_LE("streams", 8),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cVerifyHadI8g128[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("group", 128), C_GE("n", 128), C_DIV("n", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cVerifyHadI8g256[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("group", 256), C_GE("n", 256), C_DIV("n", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cDsp8Merge[] = {
    C_EQ("M", 1),
    C_EQ("R", 8),
    C_GE("world_size", 1), C_LE("world_size", 8),
    C_IN("dtype", "f32"),
};
static const RadConstraint cProposalWave[] = {
    C_EQ("M", 1),
    C_GE("round", 1), C_LE("round", 15),
    C_GE("max_rounds", 1), C_LE("max_rounds", 15),
};
static const RadConstraint cSdsaDensePrep[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("head_dim", 256),
    C_EQ("idx_n", 128),
    C_GE("idx_k", 512), C_DIV("idx_k", 512),
    C_GE("topk", 1),
    C_GE("block_size", 1),
    C_GE("seqs", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cRmsNormHq128[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 3072), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cRmsNormHq256[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 3072), C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cGemmNtI8A8NemoKpar2[] = {
    C_GE("M", 1), C_LE("M", 32),
    C_EQ("N", 3072),
    C_GE("K", 384), C_LE("K", 768), C_DIV("K", 384),
    C_EQ("group", 128),
    C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmNtI8A8NemoKpar2ExtP1[] = {
    C_GE("M", 1), C_LE("M", 16),
    C_GE("N", 2048), C_LE("N", 4064), C_DIV("N", 32),
    C_GE("K", 1024), C_LE("K", 12288), C_DIV("K", 128),
    C_EQ("group", 128),
    C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmNtI8A8NemoKpar2ExtP2[] = {
    C_GE("M", 1), C_LE("M", 16),
    C_GE("N", 4096), C_LE("N", 6144), C_DIV("N", 64),
    C_GE("K", 1024), C_LE("K", 12288), C_DIV("K", 128),
    C_EQ("group", 128),
    C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmNtI8A8NemoKpar2ExtP3[] = {
    C_GE("M", 1), C_LE("M", 16),
    C_GE("N", 6208), C_LE("N", 9216), C_DIV("N", 64),
    C_GE("K", 1024), C_LE("K", 12288), C_DIV("K", 128),
    C_EQ("group", 128),
    C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmNtI8A8NemoKpar2ExtP4[] = {
    C_GE("M", 1), C_LE("M", 16),
    C_GE("N", 9344), C_LE("N", 12288), C_DIV("N", 128),
    C_GE("K", 1024), C_LE("K", 12288), C_DIV("K", 128),
    C_EQ("group", 128),
    C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmNtQRelu2HadI8gN1024[] = {
    C_GE("M", 1), C_LE("M", 16),
    C_EQ("N", 1024),
    C_EQ("K", 3072),
    C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmNtQRelu2HadI8gN2048[] = {
    C_GE("M", 1), C_LE("M", 16),
    C_EQ("N", 2048),
    C_EQ("K", 3072),
    C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmNtQRelu2HadI8gN3072[] = {
    C_GE("M", 1), C_LE("M", 16),
    C_EQ("N", 3072),
    C_EQ("K", 3072),
    C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmNtQRelu2HadI8gN4096[] = {
    C_GE("M", 1), C_LE("M", 16),
    C_EQ("N", 4096),
    C_EQ("K", 3072),
    C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmNtQRelu2HadI8gN6144[] = {
    C_GE("M", 1), C_LE("M", 16),
    C_EQ("N", 6144),
    C_EQ("K", 3072),
    C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmNtQRelu2HadI8gN12288[] = {
    C_GE("M", 1), C_LE("M", 16),
    C_EQ("N", 12288),
    C_EQ("K", 3072),
    C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_IN("dtype", "i8a8h"),
};
static const RadConstraint cArWresWriteReadMoeGather[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 3072),
    C_EQ("n_lat", 768),
    C_GE("top_k", 1), C_LE("top_k", 32),
    C_GE("streams", 1), C_LE("streams", 8),
    C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_GE("lat_group", 128), C_LE("lat_group", 256), C_DIV("lat_group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cSdsaTp2QExchange[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 2), C_LE("M", 65535),
    C_GE("local_q", 1024), C_DIV("local_q", 1024),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cSdsaTp2OExchangeI8g[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 2), C_LE("M", 65535),
    C_GE("local_q", 1024), C_DIV("local_q", 1024),
    C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
};
static const RadConstraint cArWresWriteReadWht6_256[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 65), C_LE("M", 65535),
    C_EQ("n", 3072),
    C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadWht6_128[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 65), C_LE("M", 65535),
    C_EQ("n", 3072),
    C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadoutWht6[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 65), C_LE("M", 65535),
    C_EQ("n", 3072),
    C_GE("streams", 1), C_LE("streams", 8),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadWht6_256Ov[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 3072),
    C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("group", 256),
    C_EQ("overlap", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadWht6_128Ov[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 3072),
    C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("group", 128),
    C_EQ("overlap", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadoutWht6Ov[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 3072),
    C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("overlap", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArRmsNormHadQuant2N768W0[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 768), C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_EQ("world_size", 2), C_EQ("wire", 0),
    C_IN("dtype", "bf16"), C_P2P,
};
static const RadConstraint cArRmsNormHadQuant2N768W0Ov[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 768), C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_EQ("world_size", 2), C_EQ("wire", 0), C_EQ("overlap", 1),
    C_IN("dtype", "bf16"), C_P2P,
};
static const RadConstraint cArRmsNormHadQuant2N768W6[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 768), C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_EQ("world_size", 2), C_EQ("wire", 6),
    C_IN("dtype", "bf16"), C_P2P,
};
static const RadConstraint cArRmsNormHadQuant2N768W6Ov[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 768), C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_EQ("world_size", 2), C_EQ("wire", 6), C_EQ("overlap", 1),
    C_IN("dtype", "bf16"), C_P2P,
};
static const RadConstraint cDsaTokenScoreH4Fast[] = {
    C_GE("M", 65), C_LE("M", 65535),
    C_EQ("n", 128),
    C_EQ("heads", 4),
    C_GE("window", 0),
    C_GE("block_size", 1),
    C_GE("seqs", 1),
    C_IN("dtype", "fp8_e4m3"),
};
static const RadConstraint cDsaTokenScoreH8Fast[] = {
    C_GE("M", 65), C_LE("M", 65535),
    C_EQ("n", 128),
    C_EQ("heads", 8),
    C_GE("window", 0),
    C_GE("block_size", 1),
    C_GE("seqs", 1),
    C_IN("dtype", "fp8_e4m3"),
};
static const RadConstraint cGdpClampA[] = {
    C_GE("M", 1),
    C_GE("heads", 1), C_LE("heads", 65535),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cRouterSigmTopk[] = {
    C_GE("M", 1),
    C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32),
    C_IN("dtype", "f32"),
};
static const RadConstraint cRouterSigmTopkScatter[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32),
    C_IN("dtype", "f32"),
};
/* Flash-422B local n=5632 constraints. */
static const RadConstraint cWresRead256_5632[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 5632), C_GE("streams", 1), C_LE("streams", 8), C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cWresRead128_5632[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 5632), C_GE("streams", 1), C_LE("streams", 8), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cWresWriteRead256_5632[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 5632), C_GE("streams", 1), C_LE("streams", 8), C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cWresWriteRead128_5632[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 5632), C_GE("streams", 1), C_LE("streams", 8), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cWresWriteReadout_5632[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 5632), C_GE("streams", 1), C_LE("streams", 8),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cLayerNormHq256_5632[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 5632), C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cLayerNormHq128_5632[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 5632), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cRmsNormHq128_5632[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 5632), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cRmsNormHq256_5632[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 5632), C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMtpNormHq256_5632[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 5632), C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMtpNormHq128_5632[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 5632), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
/* Flash-422B kpar2 & relu2_had_i8g constraints. */
static const RadConstraint cGemmKpar2N5632K384[] = {
    C_GE("M", 1), C_LE("M", 32), C_EQ("N", 5632), C_EQ("K", 384), C_EQ("group", 128), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmKpar2N5632K640[] = {
    C_GE("M", 1), C_LE("M", 32), C_EQ("N", 5632), C_EQ("K", 640), C_EQ("group", 128), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmKpar2N5632K896[] = {
    C_GE("M", 1), C_LE("M", 16), C_EQ("N", 5632), C_EQ("K", 896), C_EQ("group", 128), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmKpar2ExtN512[] = {
    C_GE("M", 1), C_LE("M", 16), C_EQ("N", 512), C_GE("K", 384), C_LE("K", 12288), C_DIV("K", 128),
    C_EQ("group", 128), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmKpar2ExtN768[] = {
    C_GE("M", 1), C_LE("M", 16), C_EQ("N", 768), C_GE("K", 384), C_LE("K", 12288), C_DIV("K", 128),
    C_EQ("group", 128), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmKpar2ExtN896[] = {
    C_GE("M", 1), C_LE("M", 16), C_EQ("N", 896), C_GE("K", 384), C_LE("K", 12288), C_DIV("K", 128),
    C_EQ("group", 128), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmKpar2ExtN1024[] = {
    C_GE("M", 1), C_LE("M", 16), C_EQ("N", 1024), C_GE("K", 384), C_LE("K", 12288), C_DIV("K", 128),
    C_EQ("group", 128), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmKpar2ExtN1536[] = {
    C_GE("M", 1), C_LE("M", 16), C_EQ("N", 1536), C_GE("K", 384), C_LE("K", 12288), C_DIV("K", 128),
    C_EQ("group", 128), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmKpar2ExtN1792[] = {
    C_GE("M", 1), C_LE("M", 16), C_EQ("N", 1792), C_GE("K", 384), C_LE("K", 12288), C_DIV("K", 128),
    C_EQ("group", 128), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmKpar2Iq8rN512[] = {
    C_GE("M", 1), C_LE("M", 16), C_EQ("N", 512), C_GE("K", 1024), C_LE("K", 12288), C_DIV("K", 256),
    C_EQ("group", 256), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmKpar2Iq8rN768[] = {
    C_GE("M", 1), C_LE("M", 16), C_EQ("N", 768), C_GE("K", 1024), C_LE("K", 12288), C_DIV("K", 256),
    C_EQ("group", 256), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmKpar2Iq8rN1024[] = {
    C_GE("M", 1), C_LE("M", 16), C_EQ("N", 1024), C_GE("K", 1024), C_LE("K", 12288), C_DIV("K", 256),
    C_EQ("group", 256), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmKpar2Iq8rN1536[] = {
    C_GE("M", 1), C_LE("M", 16), C_EQ("N", 1536), C_GE("K", 1024), C_LE("K", 12288), C_DIV("K", 256),
    C_EQ("group", 256), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmKpar2Iq8rN1792[] = {
    C_GE("M", 1), C_LE("M", 16), C_EQ("N", 1792), C_GE("K", 1024), C_LE("K", 12288), C_DIV("K", 256),
    C_EQ("group", 256), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmKpar2Iq8rP1[] = {
    C_GE("M", 1), C_LE("M", 16), C_GE("N", 2048), C_LE("N", 4064), C_DIV("N", 32),
    C_GE("K", 1024), C_LE("K", 12288), C_DIV("K", 256), C_EQ("group", 256), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmKpar2Iq8rP2[] = {
    C_GE("M", 1), C_LE("M", 16), C_GE("N", 4096), C_LE("N", 6144), C_DIV("N", 64),
    C_GE("K", 1024), C_LE("K", 12288), C_DIV("K", 256), C_EQ("group", 256), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmKpar2Iq8rP3[] = {
    C_GE("M", 1), C_LE("M", 16), C_GE("N", 6208), C_LE("N", 9216), C_DIV("N", 64),
    C_GE("K", 1024), C_LE("K", 12288), C_DIV("K", 256), C_EQ("group", 256), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmKpar2Iq8rP4[] = {
    C_GE("M", 1), C_LE("M", 16), C_GE("N", 9344), C_LE("N", 12288), C_DIV("N", 128),
    C_GE("K", 1024), C_LE("K", 12288), C_DIV("K", 256), C_EQ("group", 256), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmRelu2K5632N896[] = {
    C_GE("M", 1), C_LE("M", 16), C_EQ("N", 896), C_EQ("K", 5632),
    C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmRelu2K5632N1792[] = {
    C_GE("M", 1), C_LE("M", 16), C_EQ("N", 1792), C_EQ("K", 5632),
    C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmRelu2K5632N2816[] = {
    C_GE("M", 1), C_LE("M", 16), C_EQ("N", 2816), C_EQ("K", 5632),
    C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmRelu2K5632N5632[] = {
    C_GE("M", 1), C_LE("M", 16), C_EQ("N", 5632), C_EQ("K", 5632),
    C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128), C_IN("dtype", "i8a8h"),
};
/* Flash-422B N-rank (world_size in {4, 8}) collective constraints (host twins auto-generated). */
static const RadConstraint cArWresWriteNrank[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 128),
    C_GE("n", 8), C_DIV("n", 8),
    C_GE("streams", 1), C_LE("streams", 8),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadNrank256[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 5632), C_GE("streams", 1), C_LE("streams", 8), C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadNrank128[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 5632), C_GE("streams", 1), C_LE("streams", 8), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadoutNrank[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 5632), C_GE("streams", 1), C_LE("streams", 8),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArMoeGatherNrank256[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 1536), C_GE("top_k", 1), C_LE("top_k", 32), C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArMoeGatherNrank128[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 1536), C_GE("top_k", 1), C_LE("top_k", 32), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadMoeGatherNrank[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 5632), C_EQ("n_lat", 1536),
    C_GE("top_k", 1), C_LE("top_k", 32), C_GE("streams", 1), C_LE("streams", 8),
    C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_GE("lat_group", 128), C_LE("lat_group", 256), C_DIV("lat_group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cSdsaTpQExchangeNrank[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 2), C_LE("M", 65535),
    C_GE("local_q", 256), C_DIV("local_q", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cSdsaTpOExchangeNrank[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 2), C_LE("M", 65535),
    C_GE("local_q", 1024), C_DIV("local_q", 1024),
    C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
};
static const RadConstraint cMtpArNormHqNrank256[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 5632), C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMtpArNormHqNrank128[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 5632), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMtpArHeadI8Nrank[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 5632), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadWht6Nrank256[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 65), C_LE("M", 65535),
    C_EQ("n", 5632), C_GE("streams", 1), C_LE("streams", 8), C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadWht6Nrank128[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 65), C_LE("M", 65535),
    C_EQ("n", 5632), C_GE("streams", 1), C_LE("streams", 8), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadoutWht6Nrank[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 65), C_LE("M", 65535),
    C_EQ("n", 5632), C_GE("streams", 1), C_LE("streams", 8),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadWht6Nrank256Ov[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 65), C_LE("M", 65535),
    C_EQ("n", 5632), C_GE("streams", 1), C_LE("streams", 8), C_EQ("group", 256),
    C_EQ("overlap", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadWht6Nrank128Ov[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 65), C_LE("M", 65535),
    C_EQ("n", 5632), C_GE("streams", 1), C_LE("streams", 8), C_EQ("group", 128),
    C_EQ("overlap", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadoutWht6NrankOv[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 65), C_LE("M", 65535),
    C_EQ("n", 5632), C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("overlap", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArRmsNormHadQuant4N1536W0[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 1536), C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4), C_EQ("wire", 0),
    C_IN("dtype", "bf16"), C_P2P,
};
static const RadConstraint cArRmsNormHadQuant4N1536W0Ov[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 1536), C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4), C_EQ("wire", 0), C_EQ("overlap", 1),
    C_IN("dtype", "bf16"), C_P2P,
};
static const RadConstraint cArRmsNormHadQuant4N1536W6[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 1536), C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4), C_EQ("wire", 6),
    C_IN("dtype", "bf16"), C_P2P,
};
static const RadConstraint cArRmsNormHadQuant4N1536W6Ov[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 1536), C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4), C_EQ("wire", 6), C_EQ("overlap", 1),
    C_IN("dtype", "bf16"), C_P2P,
};
/* Nano-95B N-rank (world_size in {4, 8}, n=3072, n_lat=768) collective constraints. */
static const RadConstraint cArWresWriteReadNrankN3072_256[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 3072), C_GE("streams", 1), C_LE("streams", 8), C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadNrankN3072_128[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 3072), C_GE("streams", 1), C_LE("streams", 8), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadoutNrankN3072[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 3072), C_GE("streams", 1), C_LE("streams", 8),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArMoeGatherNrankN768_256[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 768), C_GE("top_k", 1), C_LE("top_k", 32), C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArMoeGatherNrankN768_128[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 768), C_GE("top_k", 1), C_LE("top_k", 32), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadMoeGatherNrankN3072[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 3072), C_EQ("n_lat", 768),
    C_GE("top_k", 1), C_LE("top_k", 32), C_GE("streams", 1), C_LE("streams", 8),
    C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_GE("lat_group", 128), C_LE("lat_group", 256), C_DIV("lat_group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMtpArNormHqNrankN3072_256[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 3072), C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMtpArNormHqNrankN3072_128[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 3072), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMtpArHeadI8NrankN3072[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 64),
    C_EQ("n", 3072), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadWht6NrankN3072_256[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 3072), C_GE("streams", 1), C_LE("streams", 8), C_EQ("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadWht6NrankN3072_128[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 3072), C_GE("streams", 1), C_LE("streams", 8), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadoutWht6NrankN3072[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 3072), C_GE("streams", 1), C_LE("streams", 8),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadWht6NrankN3072_256Ov[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 3072), C_GE("streams", 1), C_LE("streams", 8), C_EQ("group", 256),
    C_EQ("overlap", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadWht6NrankN3072_128Ov[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 3072), C_GE("streams", 1), C_LE("streams", 8), C_EQ("group", 128),
    C_EQ("overlap", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArWresWriteReadoutWht6NrankN3072Ov[] = {
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4),
    C_P2P,
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 3072), C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("overlap", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cArRmsNormHadQuantNrankN768W0[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 768), C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4), C_EQ("wire", 0),
    C_IN("dtype", "bf16"), C_P2P,
};
static const RadConstraint cArRmsNormHadQuantNrankN768W0Ov[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 768), C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4), C_EQ("wire", 0), C_EQ("overlap", 1),
    C_IN("dtype", "bf16"), C_P2P,
};
static const RadConstraint cArRmsNormHadQuantNrankN768W6[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 768), C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4), C_EQ("wire", 6),
    C_IN("dtype", "bf16"), C_P2P,
};
static const RadConstraint cArRmsNormHadQuantNrankN768W6Ov[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_EQ("n", 768), C_GE("group", 128), C_LE("group", 256), C_DIV("group", 128),
    C_GE("world_size", 4), C_LE("world_size", 8), C_DIV("world_size", 4), C_EQ("wire", 6), C_EQ("overlap", 1),
    C_IN("dtype", "bf16"), C_P2P,
};

/* Prefill-only kernels report chain=0 via is_unchained_prefill(); all others report chain=2. */

static const RadKernelInfo kKernels[] = {
    /* 0 */
    { "nemo_gemm_nt_f32_bf16_wmma", "gemm_nt_f32", "gemm",
      "RDNA4 WMMA 64x64 double-buffered BF16->F32 gemm_nt_f32 for prefill (M >= 65)",
      "M >= 65, N % 16 == 0, K % 16 == 0, bf16 inputs/weights, f32 output",
      "Exact BF16 product accumulation in F32 via v_wmma_f32_16x16x16_bf16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmNtF32Wmma), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_nt_f32_wmma, nullptr,
      nullptr, nullptr, r4d_shape_nemo_gemm_nt_f32, nullptr, nullptr, 0 },
    /* 1 */
    { "nemo_mqa_attn_sparse_bq2_h256_fp8ds", "nemo_mqa_attn_sparse", "attn",
      "Per-wave LDS BQ=2 paired-row lockstep-merge sparse MQA prefill with load_tr_b128 FP8 V (M >= 65, heads=8)",
      "M >= 65, heads=8, head_dim=256, block_size=16, bf16 Q/out, fp8_ds KV",
      "Exact FP8 E4M3->BF16 QK and PV via v_wmma_f32_16x16x16_bf16 with online log2 softmax",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMqaSparsePairH256_8), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_mqa_sparse_pair_h256, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mqa_sparse_h256, nullptr, nullptr, 0 },
    /* 2 */
    { "nemo_mqa_attn_sparse_bq4_h256_fp8ds", "nemo_mqa_attn_sparse", "attn",
      "Per-wave LDS BQ=4 quad-row lockstep-merge sparse MQA prefill with load_tr_b128 FP8 V (M >= 65, heads=4)",
      "M >= 65, heads=4, head_dim=256, block_size=16, bf16 Q/out, fp8_ds KV",
      "Exact FP8 E4M3->BF16 QK and PV via v_wmma_f32_16x16x16_bf16 with online log2 softmax",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMqaSparsePairH256_4), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_mqa_sparse_pair_h256, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mqa_sparse_h256, nullptr, nullptr, 0 },
    /* 3 */
    { "nemo_mqa_attn_sparse_bq1_h256_fp8ds", "nemo_mqa_attn_sparse", "attn",
      "Per-wave LDS BQ=1 single-row sparse MQA prefill with load_tr_b128 FP8 V (M >= 65, heads=16)",
      "M >= 65, heads=16, head_dim=256, block_size=16, bf16 Q/out, fp8_ds KV",
      "Exact FP8 E4M3->BF16 QK and PV via v_wmma_f32_16x16x16_bf16 with online log2 softmax",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMqaSparsePairH256_16), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_mqa_sparse_pair_h256, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mqa_sparse_h256, nullptr, nullptr, 0 },
    /* 3b */
    { "nemo_mqa_attn_sparse_h32_bq2_h256_fp8ds", "nemo_mqa_attn_sparse", "attn",
      "Per-wave LDS BQ=1 (16 KiB, 0 barriers, BQ=2 fallback) sparse MQA prefill (M >= 33, heads=32)",
      "M >= 33, heads=32, head_dim=256, block_size=16, bf16 Q/out, fp8_ds KV",
      "Exact FP8->BF16 WMMA attention (BQ=1 default via RADIANCE_NEMO_MQA_H32_BQ1, BQ=2 fallback)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMqaSparsePairH256_32), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_mqa_sparse_pair_h256, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mqa_sparse_h256, nullptr, nullptr, 0 },
    /* 4 */
    { "nemo_gdp_post_had_quant_i8g256", "gdp_post_had_quant_i8g", "norm",
      "Fused 4-in-1 GDP silu*core + head_v=64 RMSNorm + gain + FWHT128 + int8 g=256",
      "head_v=64, group=256, n % 256 == 0, bf16 inputs, i8/f32 outputs",
      "Bit-exact to act_mul + rmsnorm + mul_weight + had_quant_act_i8g",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGdpPost256), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gdp_post_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_gdp_post_had_quant_i8g, nullptr, nullptr, 0 },
    /* 5 */
    { "nemo_gdp_post_had_quant_i8g128", "gdp_post_had_quant_i8g", "norm",
      "Fused 4-in-1 GDP silu*core + head_v=64 RMSNorm + gain + FWHT128 + int8 g=128",
      "head_v=64, group=128, n % 128 == 0, bf16 inputs, i8/f32 outputs",
      "Bit-exact to act_mul + rmsnorm + mul_weight + had_quant_act_i8g",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGdpPost128), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gdp_post_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_gdp_post_had_quant_i8g, nullptr, nullptr, 0 },
    /* 6 */
    { "nemo_relu2_clamped_had_quant_i8g256", "relu2_clamped_had_quant_i8g", "act",
      "Fused clamped ReLU^2 + FWHT128 + symmetric int8 quant (group=256)",
      "group=256, n % 256 == 0, bf16 input, i8/f32 outputs",
      "Zero-LDS zero-barrier bit-exact fusion of relu2_clamped + had_quant_act_i8g",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cRelu2I8g256), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_relu2_clamped_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_relu2_clamped_had_quant_i8g, nullptr, nullptr, 0 },
    /* 7 */
    { "nemo_relu2_clamped_had_quant_i8g128", "relu2_clamped_had_quant_i8g", "act",
      "Fused clamped ReLU^2 + FWHT128 + symmetric int8 quant (group=128)",
      "group=128, n % 128 == 0, bf16 input, i8/f32 outputs",
      "Zero-LDS zero-barrier bit-exact fusion of relu2_clamped + had_quant_act_i8g",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cRelu2I8g128), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_relu2_clamped_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_relu2_clamped_had_quant_i8g, nullptr, nullptr, 0 },
    /* 8 */
    { "nemo_relu2_clamped_quant_fp8_g32", "relu2_clamped_quant_fp8", "act",
      "Fused clamped ReLU^2 + per-32 UE8M0 E4M3 FP8 quant",
      "group=32, n % 128 == 0, bf16 input, f8e4m3/f32 outputs",
      "Zero-LDS zero-barrier 4x8-lane sub-group fusion for MXFP4 routed experts",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cRelu2Fp8), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_relu2_clamped_quant_fp8, nullptr,
      nullptr, nullptr, r4d_shape_nemo_relu2_clamped_quant_fp8, nullptr, nullptr, 0 },
    /* 9 */
    { "nemo_wres_read_norm_had_quant_i8g256", "wres_read_norm_had_quant_i8g", "norm",
      "Register-cached fused wide-residual read + RMSNorm + FWHT128 + int8 g=256 (n=3072)",
      "n=3072, streams 1..8, group=256, bf16 streams, i8/f32 outputs",
      "Bit-exact to wres_read + rmsnorm_had_quant_i8g",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cWresRead256), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_wres_read_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_wres_read_norm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 10 */
    { "nemo_wres_read_norm_had_quant_i8g128", "wres_read_norm_had_quant_i8g", "norm",
      "Register-cached fused wide-residual read + RMSNorm + FWHT128 + int8 g=128 (n=3072)",
      "n=3072, streams 1..8, group=128, bf16 streams, i8/f32 outputs",
      "Bit-exact to wres_read + rmsnorm_had_quant_i8g",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cWresRead128), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_wres_read_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_wres_read_norm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 11 */
    { "nemo_wres_read2_norm_had_quant_i8g256", "wres_read2_norm_had_quant_i8g", "norm",
      "Dual-port register-cached fused wide-residual read + RMSNorm + FWHT128 + int8 g=256 (n=3072)",
      "n=3072, streams 1..8, group=256, bf16 streams, two i8/f32 output pairs",
      "Single HBM pass over wide residual S for shortcut-MoE blocks (4 ops -> 1)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cWresRead256), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_wres_read2_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_wres_read2_norm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 12 */
    { "nemo_wres_read2_norm_had_quant_i8g128", "wres_read2_norm_had_quant_i8g", "norm",
      "Dual-port register-cached fused wide-residual read + RMSNorm + FWHT128 + int8 g=128 (n=3072)",
      "n=3072, streams 1..8, group=128, bf16 streams, two i8/f32 output pairs",
      "Single HBM pass over wide residual S for shortcut-MoE blocks (4 ops -> 1)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cWresRead128), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_wres_read2_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_wres_read2_norm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 13 */
    { "nemo_ar_wres_write_2rank_bf16", "ar_wres_write", "ar",
      "TP2 exact-wire P2P all-reduce of u (after optional local bf16 add u2) + wide-residual write",
      "world_size=2, M <= 128, n % 8 == 0, streams 1..8, bf16",
      "Preloads S and u2 into registers before P2P handshake to hide HBM latency",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWrite), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_wres_write, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write, nullptr, nullptr, 0 },
    /* 14 */
    { "nemo_router_sigmoid_gemm_topk_scatter_f32", "nemo_router_sigmoid_gemm_topk_scatter", "moe",
      "Fused BF16->F32 router GEMM + sigmoid bias top-k + stable counting scatter (M <= 64)",
      "M <= 64, K % 16 == 0, n_expert <= 512, top_k <= 32, M*top_k <= 1024",
      "Exact split-K WMMA BF16->F32 GEMM + atomic arrival counter + sigmoid top-k + sort",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cRouterSigmFused), NOTUNE,
      r4d_rad_nemo_router_sigmoid_gemm_topk_scatter_init,
      r4d_rad_nemo_router_sigmoid_gemm_topk_scatter_fini,
      r4d_rad_nemo_router_sigmoid_gemm_topk_scatter, nullptr,
      nullptr, nullptr, r4d_shape_nemo_router_sigmoid_gemm_topk_scatter, nullptr, nullptr, 0 },
    /* 15 */
    { "nemo_gdp_update_rsplit_k128", "nemo_gdp_update_rsplit", "attn",
      "Row-split chained GDP decode/verify (fused single-launch anchor replay+update for <=256 WGs)",
      "head_k == 128, head_v % 8 == 0, householder 1..4, bf16",
      "Exact F32 recurrence with 4x CU utilization, 16 state floats/lane, zero anchor state reload",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGdpUpdateRsplit), NOTUNE,
      r4d_rad_nemo_gdp_update_init, r4d_rad_nemo_gdp_update_fini,
      r4d_rad_nemo_gdp_update_rsplit, nullptr,
      nullptr, nullptr, r4d_shape_nemo_gdp_update, nullptr, nullptr, 0 },
    /* 16 */
    { "nemo_layernorm_bf16", "layernorm", "norm",
      "Chained RDNA4 LayerNorm (1-wave zero-LDS n=128 fast path + general fallback, M <= 64)",
      "M 1..64, n >= 1, bf16/f32 x, bf16 y, f32/bf16 gain and optional bias",
      "Biased variance in f32, r4dchain enabled to eliminate SDSA indexer chain breaks",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cLayerNormBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_layernorm_bf16, nullptr,
      nullptr, nullptr, r4d_shape_nemo_layernorm_bf16, nullptr, nullptr, 0 },
    /* 17 */
    { "nemo_draft_ids_remap_i32", "draft_ids_remap", "select",
      "Chained 1-wave remap of local MTP shortlist indices to global Tekken token IDs",
      "M >= 1, R 1..32, N >= 1, i32 table and indices",
      "Maps local shortlist argmax/top-R indices to global vocab IDs for stock logit_rerank_i8",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cDraftIdsRemap), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_draft_ids_remap, nullptr,
      nullptr, nullptr, r4d_shape_nemo_draft_ids_remap, nullptr, nullptr, 0 },
    /* 18 */
    { "nemo_ar_wres_write_read_i8g256", "ar_wres_write_read_norm_had_quant_i8g", "ar",
      "TP2 P2P all-reduce + wide-residual write + 1-port read/RMSNorm/FWHT128/i8 g=256",
      "world_size=2, M 1..64, n=3072, streams 1..8, group=256, bf16",
      "Updates S and emits next-block i8 activations from registers without re-reading S",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteRead256), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_wres_write_read_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    /* 19 */
    { "nemo_ar_wres_write_read_i8g128", "ar_wres_write_read_norm_had_quant_i8g", "ar",
      "TP2 P2P all-reduce + wide-residual write + 1-port read/RMSNorm/FWHT128/i8 g=128",
      "world_size=2, M 1..64, n=3072, streams 1..8, group=128, bf16",
      "Updates S and emits next-block i8 activations from registers without re-reading S",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteRead128), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_wres_write_read_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    /* 20 */
    { "nemo_ar_wres_write_read2_i8g256", "ar_wres_write_read2_norm_had_quant_i8g", "ar",
      "TP2 P2P all-reduce + wide-residual write + 2-port read/RMSNorm/FWHT128/i8 g=256",
      "world_size=2, M 1..64, n=3072, streams 1..8, group=256, bf16",
      "Updates S and emits both attention and shortcut-MoE i8 ports from registers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteRead256), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_wres_write_read2_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    /* 21 */
    { "nemo_ar_wres_write_read2_i8g128", "ar_wres_write_read2_norm_had_quant_i8g", "ar",
      "TP2 P2P all-reduce + wide-residual write + 2-port read/RMSNorm/FWHT128/i8 g=128",
      "world_size=2, M 1..64, n=3072, streams 1..8, group=128, bf16",
      "Updates S and emits both attention and shortcut-MoE i8 ports from registers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteRead128), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_wres_write_read2_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    /* 22 */
    { "nemo_ar_moe_gather_rmsnorm_i8g256", "ar_moe_gather_rmsnorm_had_quant_i8g", "ar",
      "Fused MoE gather + TP2 exact-wire P2P AR + RMSNorm(n=768) + FWHT128 + i8 g=256",
      "world_size=2, M 1..64, n=768, top_k 1..32, group=256, bf16",
      "1 block and 1 PCIe handshake for M=1..8; eliminates moe_gather and unchained AR break",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArMoeGather256), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_moe_gather_rmsnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_moe_gather_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 23 */
    { "nemo_ar_moe_gather_rmsnorm_i8g128", "ar_moe_gather_rmsnorm_had_quant_i8g", "ar",
      "Fused MoE gather + TP2 exact-wire P2P AR + RMSNorm(n=768) + FWHT128 + i8 g=128",
      "world_size=2, M 1..64, n=768, top_k 1..32, group=128, bf16",
      "1 block and 1 PCIe handshake for M=1..8; eliminates moe_gather and unchained AR break",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArMoeGather128), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_moe_gather_rmsnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_moe_gather_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 24 */
    { "nemo_sdsa_dense_slots", "sdsa_dense_slots", "attn",
      "Chained exact dense causal slot generator for SDSA (live_cols <= topk)",
      "M >= 1, topk >= 1, block_size >= 1, seqs >= 1, i32",
      "Bit-exact match to dsa_token_select when all causal keys fit inside topk",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cSdsaDenseSlots), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_sdsa_dense_slots, nullptr,
      nullptr, nullptr, r4d_shape_nemo_sdsa_dense_slots, nullptr, nullptr, 0 },
    /* 25 */
    { "nemo_sdsa_idx_k_store_gate", "sdsa_idx_k_store_gate", "attn",
      "Chained 1-wave fused SDSA k_norm + ceil_pow2 E4M3 quant + KV store + optional gate cast",
      "M >= 1, n=128, heads 1..32, block_size >= 1, bf16",
      "Replaces layernorm + dsa_quant + dsa_index_store + cast with 1 zero-LDS wave/row launch",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cSdsaIdxKStoreGate), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_sdsa_idx_k_store_gate, nullptr,
      nullptr, nullptr, r4d_shape_nemo_sdsa_idx_k_store_gate, nullptr, nullptr, 0 },
    /* 26 */
    { "nemo_layernorm_had_quant_i8g256", "layernorm_had_quant_i8g", "norm",
      "Chained single-pass register-cached LayerNorm(n=3072) + FWHT128 + int8 g=256",
      "M 1..65535, n=3072, group=256, bf16",
      "Replaces 3-pass layernorm + had_quant_act_i8g for SDSA q_input_norm at long context",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cLayerNormHq256), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_layernorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_layernorm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 27 */
    { "nemo_layernorm_had_quant_i8g128", "layernorm_had_quant_i8g", "norm",
      "Chained single-pass register-cached LayerNorm(n=3072) + FWHT128 + int8 g=128",
      "M 1..65535, n=3072, group=128, bf16",
      "Replaces 3-pass layernorm + had_quant_act_i8g for SDSA q_input_norm at long context",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cLayerNormHq128), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_layernorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_layernorm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 28 */
    { "nemo_moe_mxfp4_up_relu2_fp8", "moe_mxfp4_up_relu2_fp8", "moe",
      "Chained persistent direct-dot BF16->MXFP8->MXFP4 up + clamped ReLU^2 + UE8M0 FP8 (M <= 32)",
      "M 1..32, N % 32 == 0, K 128..1024 (% 128), n_expert 2..512, top_k 1..32, mxfp4a8",
      "Replaces quant_act_fp8 + unchained 16K-WG up + relu2_clamped_quant_fp8 with 1 chained op",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMoeMxUpRelu2Fp8), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_moe_mxfp4_up_relu2_fp8, nullptr,
      nullptr, nullptr, r4d_shape_nemo_moe_mxfp4_up_relu2_fp8, nullptr, nullptr, 0 },
    /* 29 */
    { "nemo_moe_mxfp4_down_decode", "moe_mxfp4_down_decode", "moe",
      "Chained persistent direct-dot MXFP4 down projection for decode/verify (M <= 32)",
      "M 1..32, N % 4 == 0, K % 128 == 0, n_expert 2..512, top_k 1..32, mxfp4a8",
      "Zero-LDS 512B coalesced wave-per-col direct E2M1xE4M3 dot saturating HBM bandwidth",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMoeMxDownDecode), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_moe_mxfp4_down_decode, nullptr,
      nullptr, nullptr, r4d_shape_nemo_moe_mxfp4_down_decode, nullptr, nullptr, 0 },
    /* 30 */
    { "nemo_ple_conv_w4_bf16", "ple_conv", "norm",
      "Chained vectorized RDNA4 depthwise causal conv1d + SiLU (width=4, dilation=1, 4 ch/lane)",
      "n % 4 == 0, width=4, dilation=1, bf16",
      "1-wave/128-ch (64-WG persistent at n=8448), uint2 coalesced x/y/w, 3-tap shift regs, fast exp2f+rcpf",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cPleConvW4Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_ple_conv_w4_bf16, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ple_conv_w4_bf16, nullptr, nullptr, 0 },
    /* 31 */
    { "nemo_mtp_enorm_hnorm_i8g256", "mtp_enorm_hnorm_had_quant_i8g", "norm",
      "Chained MTP fused RMSNorm(emb)+RMSNorm(hid)+concat+FWHT128+i8 g=256 (n=3072)",
      "M 1..65535, n=3072, group=256, bf16",
      "Replaces op_en + op_hn + op_eh_q (3 launches -> 1, zero concat HBM traffic)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpNormHq256), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_mtp_enorm_hnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_enorm_hnorm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 32 */
    { "nemo_mtp_enorm_hnorm_i8g128", "mtp_enorm_hnorm_had_quant_i8g", "norm",
      "Chained MTP fused RMSNorm(emb)+RMSNorm(hid)+concat+FWHT128+i8 g=128 (n=3072)",
      "M 1..65535, n=3072, group=128, bf16",
      "Replaces op_en + op_hn + op_eh_q (3 launches -> 1, zero concat HBM traffic)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpNormHq128), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_mtp_enorm_hnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_enorm_hnorm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 33 */
    { "nemo_mtp_join_dual_norm_i8g256", "mtp_join_dual_norm_had_quant_i8g", "norm",
      "Chained MTP fused gather+add+dual RMSNorm/FWHT128/i8 g=256 (n=3072)",
      "M 1..65535, n=3072, group=256, bf16",
      "Replaces 3-7 MTP join launches (add/gather/copy/ffn_nq/route_nq) with 1 op",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpNormHq256), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_mtp_join_dual_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_join_dual_norm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 34 */
    { "nemo_mtp_join_dual_norm_i8g128", "mtp_join_dual_norm_had_quant_i8g", "norm",
      "Chained MTP fused gather+add+dual RMSNorm/FWHT128/i8 g=128 (n=3072)",
      "M 1..65535, n=3072, group=128, bf16",
      "Replaces 3-7 MTP join launches (add/gather/copy/ffn_nq/route_nq) with 1 op",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpNormHq128), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_mtp_join_dual_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_join_dual_norm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 35 */
    { "nemo_mtp_ar_enorm_hnorm_i8g256", "mtp_ar_enorm_hnorm_had_quant_i8g", "comm",
      "Chained TP2 P2P AR(emb)+RMSNorm(en) || RMSNorm(hid) + FWHT128/i8 g=256",
      "world_size=2, M 1..64, n=3072, group=256, bf16",
      "Eliminates MTP embed all_reduce chain break and concat round-trip",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArNormHq256), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_mtp_ar_enorm_hnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_enorm_hnorm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 36 */
    { "nemo_mtp_ar_enorm_hnorm_i8g128", "mtp_ar_enorm_hnorm_had_quant_i8g", "comm",
      "Chained TP2 P2P AR(emb)+RMSNorm(en) || RMSNorm(hid) + FWHT128/i8 g=128",
      "world_size=2, M 1..64, n=3072, group=128, bf16",
      "Eliminates MTP embed all_reduce chain break and concat round-trip",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArNormHq128), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_mtp_ar_enorm_hnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_enorm_hnorm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 37 */
    { "nemo_mtp_ar_join_dual_norm_i8g256", "mtp_ar_join_dual_norm_had_quant_i8g", "comm",
      "Chained TP2 P2P AR(br[src])+gather+add+dual RMSNorm/FWHT128/i8 g=256",
      "world_size=2, M 1..64, n=3072, group=256, bf16",
      "Eliminates MTP SDSA all_reduce chain break and 3-7 join launches",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArNormHq256), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_mtp_ar_join_dual_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_join_dual_norm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 38 */
    { "nemo_mtp_ar_join_dual_norm_i8g128", "mtp_ar_join_dual_norm_had_quant_i8g", "comm",
      "Chained TP2 P2P AR(br[src])+gather+add+dual RMSNorm/FWHT128/i8 g=128",
      "world_size=2, M 1..64, n=3072, group=128, bf16",
      "Eliminates MTP SDSA all_reduce chain break and 3-7 join launches",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArNormHq128), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_mtp_ar_join_dual_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_join_dual_norm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 39 */
    { "nemo_mtp_ar_add2_rmsnorm_quant_i8", "mtp_ar_add2_rmsnorm_quant_i8", "comm",
      "Chained TP2 P2P AR(sout)+rout+r1+RMSNorm -> hidden + step-order quant_act_i8",
      "world_size=2, M 1..64, n=3072, group=128, bf16",
      "Replaces MTP MoE shared all_reduce + add + add_rmsnorm + quant_act_i8 with 1 op",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArHeadI8), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_mtp_ar_add2_rmsnorm_quant_i8, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_ar_add2_rmsnorm_quant_i8, nullptr, nullptr, 0 },
    /* 40 */
    { "nemo_ar_wres_write_readout_rmsnorm", "ar_wres_write_readout_rmsnorm", "ar",
      "Chained TP2 P2P AR + wide-residual write + WideReadout + final RMSNorm (n=3072)",
      "world_size=2, M 1..64, n=3072, streams 1..8, bf16",
      "Eliminates block-39 wres_read + rmsnorm launches and 3-stream S round-trip",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadout), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_wres_write_readout_rmsnorm, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_readout_rmsnorm, nullptr, nullptr, 0 },
    /* 41 */
    { "nemo_mtp_ar_x0_rmsnorm_i8g256", "mtp_ar_x0_rmsnorm_had_quant_i8g", "comm",
      "Chained TP2 P2P AR(x0) in-place + RMSNorm(an) + FWHT128/i8 g=256",
      "world_size=2, M 1..64, n=3072, group=256, bf16",
      "Fuses col-sharded mtp.eh_proj all_reduce into MTP attention norm+quant",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArNormHq256), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_mtp_ar_x0_rmsnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_ar_x0_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 42 */
    { "nemo_mtp_ar_x0_rmsnorm_i8g128", "mtp_ar_x0_rmsnorm_had_quant_i8g", "comm",
      "Chained TP2 P2P AR(x0) in-place + RMSNorm(an) + FWHT128/i8 g=128",
      "world_size=2, M 1..64, n=3072, group=128, bf16",
      "Fuses col-sharded mtp.eh_proj all_reduce into MTP attention norm+quant",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArNormHq128), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_mtp_ar_x0_rmsnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_ar_x0_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 43 */
    { "nemo_verify_had_quant_i8g128", "had_quant_act_i8g", "quant",
      "Wave-local zero-LDS Hadamard-128 INT8 quant for verify/decode (PR #1455)",
      "M 1..64, n % 128 == 0, group=128, bf16 -> i8/f32",
      "One wave32 per 128-wide block with DPP FWHT128 and r4d_chain_wait_vec",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cVerifyHadI8g128), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_verify_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_verify_had_quant_i8g, nullptr, nullptr, 0 },
    /* 44 */
    { "nemo_verify_had_quant_i8g256", "had_quant_act_i8g", "quant",
      "Wave-local zero-LDS Hadamard-128 x2 INT8 quant for verify/decode (PR #1455)",
      "M 1..64, n % 256 == 0, group=256, bf16 -> i8/f32",
      "One wave32 per 256-wide group with DPP FWHT128 and r4d_chain_wait_vec",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cVerifyHadI8g256), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_verify_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_verify_had_quant_i8g, nullptr, nullptr, 0 },
    /* 45 */
    { "nemo_dsp8_rowtopk_merge", "row_topk_merge", "select",
      "1-wave M=1 R=8 register top-k merge for TP shortlist gather (PR #1456)",
      "M=1, R=8, world_size 1..8, f32 pairs -> i32/f32",
      "Exact 2-slot/lane wave butterfly merge with r4d_chain_wait_vec",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cDsp8Merge), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_dsp8_merge, nullptr,
      nullptr, nullptr, r4d_shape_nemo_dsp8_merge, nullptr, nullptr, 0 },
    /* 46 */
    { "nemo_mtp_couple_proposal_wave", "mtp_couple_propose", "draft",
      "Parallelized M=1 coupled MTP proposal wave (PR #1456)",
      "M=1, round 1..15, max_rounds 1..15",
      "Parallelizes 8 FP64 exp/div ops while keeping fixed-order sums and exact state",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cProposalWave), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_proposal_wave, nullptr,
      nullptr, nullptr, r4d_shape_nemo_proposal_wave, nullptr, nullptr, 0 },
    /* 47 */
    { "nemo_sdsa_dense_prep", "sdsa_dense_prep", "attn",
      "Chained 4-in-1 SDSA dense-bypass prep (kv_store_fp8ds + idx_wkw + k_store + slots)",
      "M 1..64, head_dim=256, idx_n=128, idx_k % 512 == 0, bf16",
      "Replaces 4 SDSA dense-bypass launches with 1 chained launch (-33 launches/step)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cSdsaDensePrep), NOTUNE,
      r4d_rad_nemo_sdsa_dense_prep_init, r4d_rad_nemo_sdsa_dense_prep_fini,
      r4d_rad_nemo_sdsa_dense_prep, nullptr,
      nullptr, nullptr, r4d_shape_nemo_sdsa_dense_prep, nullptr, nullptr, 0 },
    /* 48 */
    { "nemo_rmsnorm_had_quant_i8g128_n3072", "rmsnorm_had_quant_i8g", "norm",
      "Chained single-pass 12-wave RMSNorm(n=3072) + FWHT128 + int8 g=128 (M <= 64)",
      "M 1..64, n=3072, group=128, bf16",
      "Register-cached single-pass RMSNorm + DPP FWHT128 for MTP attn_norm",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cRmsNormHq128), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_rmsnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 49 */
    { "nemo_rmsnorm_had_quant_i8g256_n3072", "rmsnorm_had_quant_i8g", "norm",
      "Chained single-pass 12-wave RMSNorm(n=3072) + FWHT128 + int8 g=256 (M <= 64)",
      "M 1..64, n=3072, group=256, bf16",
      "Register-cached single-pass RMSNorm + DPP FWHT128 for MTP attn_norm",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cRmsNormHq256), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_rmsnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 50 */
    { "nemo_wres_write_read_i8g256", "wres_write_read_norm_had_quant_i8g", "norm",
      "Local fused wide-residual write + 1-port read/RMSNorm/FWHT128/i8 g=256",
      "M 1..65535, n=3072, streams 1..8, group=256, bf16",
      "Eliminates S reload from GDDR6 and streams S non-temporally above 24 MiB",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cWresWriteRead256), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_wres_write_read_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    /* 51 */
    { "nemo_wres_write_read_i8g128", "wres_write_read_norm_had_quant_i8g", "norm",
      "Local fused wide-residual write + 1-port read/RMSNorm/FWHT128/i8 g=128",
      "M 1..65535, n=3072, streams 1..8, group=128, bf16",
      "Eliminates S reload from GDDR6 and streams S non-temporally above 24 MiB",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cWresWriteRead128), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_wres_write_read_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    /* 52 */
    { "nemo_wres_write_read2_i8g256", "wres_write_read2_norm_had_quant_i8g", "norm",
      "Local fused wide-residual write + 2-port read/RMSNorm/FWHT128/i8 g=256",
      "M 1..65535, n=3072, streams 1..8, group=256, bf16",
      "Eliminates dual-port S reload from GDDR6 and streams S non-temporally above 24 MiB",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cWresWriteRead256), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_wres_write_read2_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    /* 53 */
    { "nemo_wres_write_read2_i8g128", "wres_write_read2_norm_had_quant_i8g", "norm",
      "Local fused wide-residual write + 2-port read/RMSNorm/FWHT128/i8 g=128",
      "M 1..65535, n=3072, streams 1..8, group=128, bf16",
      "Eliminates dual-port S reload from GDDR6 and streams S non-temporally above 24 MiB",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cWresWriteRead128), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_wres_write_read2_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    /* 54 */
    { "nemo_wres_write_readout_rmsnorm", "wres_write_readout_rmsnorm", "norm",
      "Local fused wide-residual write + WideReadout + final RMSNorm (n=3072)",
      "M 1..65535, n=3072, streams 1..8, bf16",
      "Eliminates final block-39 S reload and streams S non-temporally above 24 MiB",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cWresWriteReadout), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_wres_write_readout_rmsnorm, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_readout_rmsnorm, nullptr, nullptr, 0 },
    /* 55 */
    { "nemo_ar_wres_write_read_moe_gather_i8g",
      "ar_wres_write_read_moe_gather_norm_had_quant_i8g", "ar",
      "Packed 3840-elem TP2 P2P AR(u[3072] + MoE gather[768]) + wres_write + read/i8g + latent RMSNorm/i8g",
      "world_size=2, M 1..64, n=3072, n_lat=768, top_k 1..32, streams 1..8, group/lat_group in {128,256}",
      "Single 15-wave P2P handshake per row eliminating 28 launches and 28 P2P barriers per step",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadMoeGather), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_wres_write_read_moe_gather_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_moe_gather_i8g, nullptr, nullptr, 0 },
    /* 56 */
    { "nemo_sdsa_tp2_q_exchange_bf16", "sdsa_tp2_q_exchange", "ar",
      "TP2 P2P query-row transpose exchange [M, local_q] -> [rn, 2*local_q] for SDSA prefill",
      "world_size=2, M >= 2, local_q % 1024 == 0, bf16 (pitched q_in allowed)",
      "Halves sparse paged KV HBM reads across TP2 ranks during long-context prefill",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cSdsaTp2QExchange), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_sdsa_tp2_q_exchange, nullptr,
      nullptr, nullptr, r4d_shape_nemo_sdsa_tp2_q_exchange, nullptr, nullptr, 0 },
    /* 57 */
    { "nemo_sdsa_tp2_o_exchange_i8g", "sdsa_tp2_o_exchange_i8g", "ar",
      "TP2 P2P rotated int8 + f32 scale attention output transpose exchange [rn, 2*local_q] -> [M, local_q]",
      "world_size=2, M >= 2, local_q % 1024 == 0, group in {128, 256}",
      "Moves 4.2 MiB rotated int8 codes + scales over P2P instead of 8 MiB bf16 with zero requant launch",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cSdsaTp2OExchangeI8g), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_sdsa_tp2_o_exchange_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_sdsa_tp2_o_exchange_i8g, nullptr, nullptr, 0 },
    /* 58..65 (toggleable entries for I8KPAR2 / I8KPAR2_EXT / I8KPAR2_IQ8R / RELU2_I8G) */
    { "nemo_gemm_i8a8_kpar2_n3072", "gemm_nt_q", "gemm",
      "Chained CU-multiple paired K-parallel int8 WMMA decode GEMM for fc2 and gdp_out",
      "M 1..32, N=3072, K in {384, 768}, group=128, dtype=i8a8h",
      "Exact int32 WMMA per 128-K group folded in f32 over stock r4d.i8h.w.frag64 + r4d.i8.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmNtI8A8NemoKpar2), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    /* 59 */
    { "nemo_gemm_i8a8_kpar2_ext_p1", "gemm_nt_q", "gemm",
      "Chained CU-multiple paired K-parallel int8 WMMA decode GEMM (grid 64|128, waves <= 384)",
      "M 1..16, N 2048..4064 (% 32), K 1024..12288 (% 128), group=128, dtype=i8a8h",
      "Keeps N 2048..4064 decode GEMMs on exact 64/128-WG grids over stock r4d.i8h.w.frag64 + r4d.i8.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmNtI8A8NemoKpar2ExtP1), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    /* 60 */
    { "nemo_gemm_i8a8_kpar2_ext_p2", "gemm_nt_q", "gemm",
      "Chained CU-multiple paired K-parallel int8 WMMA decode GEMM (grid 64|128, waves <= 384)",
      "M 1..16, N 4096..6144 (% 64), K 1024..12288 (% 128), group=128, dtype=i8a8h",
      "Keeps N 4096..6144 decode GEMMs on exact 64/128-WG grids over stock r4d.i8h.w.frag64 + r4d.i8.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmNtI8A8NemoKpar2ExtP2), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    /* 61 */
    { "nemo_gemm_i8a8_kpar2_ext_p3", "gemm_nt_q", "gemm",
      "Chained CU-multiple paired K-parallel int8 WMMA decode GEMM (grid 64|128, waves <= 384)",
      "M 1..16, N 6208..9216 (% 64), K 1024..12288 (% 128), group=128, dtype=i8a8h",
      "Keeps N 6208..9216 decode GEMMs (incl. TP2 gdp_in 9216) on exact 64/128-WG grids",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmNtI8A8NemoKpar2ExtP3), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    /* 62 */
    { "nemo_gemm_i8a8_kpar2_ext_p4", "gemm_nt_q", "gemm",
      "Chained CU-multiple paired K-parallel int8 WMMA decode GEMM (grid 64|128, waves <= 384)",
      "M 1..16, N 9344..12288 (% 128), K 1024..12288 (% 128), group=128, dtype=i8a8h",
      "Keeps N 9344..12288 decode GEMMs (incl. TP1 dense.up 12288) on exact 64/128-WG grids",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmNtI8A8NemoKpar2ExtP4), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    /* 63 */
    { "nemo_gemm_i8a8_relu2_had_i8g_n1024", "gemm_nt_q_relu2_had_i8g", "gemm",
      "Chained 32x4 K-parallel int8 WMMA GEMM + clamped relu^2 + FWHT128 + i8 quant (N=1024, K=3072)",
      "M 1..16, N=1024, K=3072, group in {128,256}, dtype=i8a8h",
      "Replaces unchained stock gemm_nt_q_relu2_had_i8g on TP4 shared.up with pre-wait weight preload",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmNtQRelu2HadI8gN1024), NOTUNE,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_init, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_fini,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_scratch,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_relu2_had_i8g, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_relu2_had_i8g_n2048", "gemm_nt_q_relu2_had_i8g", "gemm",
      "Chained 64x4 K-parallel int8 WMMA GEMM + clamped relu^2 + FWHT128 + i8 quant (N=2048, K=3072)",
      "M 1..16, N=2048, K=3072, group in {128,256}, dtype=i8a8h",
      "Replaces unchained stock gemm_nt_q_relu2_had_i8g on TP2 shared.up with r4d_chain_wait_vec",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmNtQRelu2HadI8gN2048), NOTUNE,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_init, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_fini,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_scratch,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_relu2_had_i8g, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_relu2_had_i8g_n3072", "gemm_nt_q_relu2_had_i8g", "gemm",
      "Chained 48x6 K-parallel int8 WMMA GEMM + clamped relu^2 + FWHT128 + i8 quant (N=3072, K=3072)",
      "M 1..16, N=3072, K=3072, group in {128,256}, dtype=i8a8h",
      "Replaces unchained stock gemm_nt_q_relu2_had_i8g on TP4 dense.up with pre-wait weight preload",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmNtQRelu2HadI8gN3072), NOTUNE,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_init, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_fini,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_scratch,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_relu2_had_i8g, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_relu2_had_i8g_n4096", "gemm_nt_q_relu2_had_i8g", "gemm",
      "Chained 64x6 K-parallel int8 WMMA GEMM + clamped relu^2 + FWHT128 + i8 quant (N=4096, K=3072)",
      "M 1..16, N=4096, K=3072, group in {128,256}, dtype=i8a8h",
      "Replaces unchained stock gemm_nt_q_relu2_had_i8g on TP1 shared.up with pre-wait weight preload",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmNtQRelu2HadI8gN4096), NOTUNE,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_init, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_fini,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_scratch,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_relu2_had_i8g, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    /* 64 */
    { "nemo_gemm_i8a8_relu2_had_i8g_n6144", "gemm_nt_q_relu2_had_i8g", "gemm",
      "Chained 48x6 K-parallel int8 WMMA GEMM + clamped relu^2 + FWHT128 + i8 quant (N=6144, K=3072)",
      "M 1..16, N=6144, K=3072, group in {128,256}, dtype=i8a8h",
      "Zero-atomic zero-scratch LDS FWHT for g=128 (48 blocks) and 2-block/group for g=256 on dense.up",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmNtQRelu2HadI8gN6144), NOTUNE,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_init, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_fini,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_scratch,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_relu2_had_i8g, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_relu2_had_i8g_n12288", "gemm_nt_q_relu2_had_i8g", "gemm",
      "Chained 48x6 K-parallel int8 WMMA GEMM + clamped relu^2 + FWHT128 + i8 quant (N=12288, K=3072)",
      "M 1..16, N=12288, K=3072, group in {128,256}, dtype=i8a8h",
      "Zero-scratch LDS FWHT for g=128 and 2-block/group for g=256 on TP1 dense.up",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmNtQRelu2HadI8gN12288), NOTUNE,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_init, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_fini,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_scratch,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_relu2_had_i8g, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    /* 65..69: WHT6 coded TP2 P2P prefill wide-residual collectives (unchained, auto-twinned) */
    { "nemo_ar_wres_write_read_wht6_i8g256", "ar_wres_write_read_wht6_had_quant_i8g", "ar",
      "TP2 WHT6 coded P2P AR + wide-residual write + 1-port read/RMSNorm/FWHT128/i8 g=256 (M >= 65)",
      "world_size=2, M >= 65, n=3072, streams 1..8, group=256, bf16",
      "6-bit WHT6 coded exchange + optional u2 add + double-buffered norm and quant",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadWht6_256), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_wres_write_read_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    /* 67 */
    { "nemo_ar_wres_write_read_wht6_i8g128", "ar_wres_write_read_wht6_had_quant_i8g", "ar",
      "TP2 WHT6 coded P2P AR + wide-residual write + 1-port read/RMSNorm/FWHT128/i8 g=128 (M >= 65)",
      "world_size=2, M >= 65, n=3072, streams 1..8, group=128, bf16",
      "6-bit WHT6 coded exchange + optional u2 add + double-buffered norm and quant",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadWht6_128), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_wres_write_read_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    /* 68 */
    { "nemo_ar_wres_write_read2_wht6_i8g256", "ar_wres_write_read2_wht6_had_quant_i8g", "ar",
      "TP2 WHT6 coded P2P AR + wide-residual write + 2-port read/RMSNorm/FWHT128/i8 g=256 (M >= 65)",
      "world_size=2, M >= 65, n=3072, streams 1..8, group=256, bf16",
      "6-bit WHT6 coded exchange + optional u2 add + dual-port norm and quant",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadWht6_256), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_wres_write_read2_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    /* 69 */
    { "nemo_ar_wres_write_read2_wht6_i8g128", "ar_wres_write_read2_wht6_had_quant_i8g", "ar",
      "TP2 WHT6 coded P2P AR + wide-residual write + 2-port read/RMSNorm/FWHT128/i8 g=128 (M >= 65)",
      "world_size=2, M >= 65, n=3072, streams 1..8, group=128, bf16",
      "6-bit WHT6 coded exchange + optional u2 add + dual-port norm and quant",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadWht6_128), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_wres_write_read2_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    /* 70 */
    { "nemo_ar_wres_write_readout_wht6_rmsnorm", "ar_wres_write_readout_wht6_rmsnorm", "ar",
      "TP2 WHT6 coded P2P AR + wide-residual write + WideReadout + final RMSNorm (M >= 65)",
      "world_size=2, M >= 65, n=3072, streams 1..8, bf16",
      "6-bit WHT6 coded exchange + optional u2 add + final RMSNorm",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadoutWht6), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_wres_write_readout_wht6_rmsnorm, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_readout_rmsnorm, nullptr, nullptr, 0 },
    /* Nano TP2 WHT6 overlap=1 prefill wide-residual collectives (unchained, concurrent=1). */
    { "nemo_ar_wres_write_read_wht6_i8g256_ov", "ar_wres_write_read_wht6_had_quant_i8g", "ar",
      "CU-capped overlap=1 TP2 WHT6 coded P2P AR + wres_write + 1-port read/i8 g=256 (n=3072)",
      "world_size=2, M >= 1, n=3072, streams 1..8, group=256, overlap=1, bf16",
      "8-block CU-capped 6-bit WHT6 exchange safe for concurrent lane-0 MoE/GEMM overlap",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArWresWriteReadWht6_256Ov), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_wres_write_read_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read_wht6_i8g128_ov", "ar_wres_write_read_wht6_had_quant_i8g", "ar",
      "CU-capped overlap=1 TP2 WHT6 coded P2P AR + wres_write + 1-port read/i8 g=128 (n=3072)",
      "world_size=2, M >= 1, n=3072, streams 1..8, group=128, overlap=1, bf16",
      "8-block CU-capped 6-bit WHT6 exchange safe for concurrent lane-0 MoE/GEMM overlap",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArWresWriteReadWht6_128Ov), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_wres_write_read_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read2_wht6_i8g256_ov", "ar_wres_write_read2_wht6_had_quant_i8g", "ar",
      "CU-capped overlap=1 TP2 WHT6 coded P2P AR + wres_write + 2-port read/i8 g=256 (n=3072)",
      "world_size=2, M >= 1, n=3072, streams 1..8, group=256, overlap=1, bf16",
      "8-block CU-capped 6-bit WHT6 exchange + dual-port norm and quant",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArWresWriteReadWht6_256Ov), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_wres_write_read2_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read2_wht6_i8g128_ov", "ar_wres_write_read2_wht6_had_quant_i8g", "ar",
      "CU-capped overlap=1 TP2 WHT6 coded P2P AR + wres_write + 2-port read/i8 g=128 (n=3072)",
      "world_size=2, M >= 1, n=3072, streams 1..8, group=128, overlap=1, bf16",
      "8-block CU-capped 6-bit WHT6 exchange + dual-port norm and quant",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArWresWriteReadWht6_128Ov), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_wres_write_read2_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_readout_wht6_rmsnorm_ov", "ar_wres_write_readout_wht6_rmsnorm", "ar",
      "CU-capped overlap=1 TP2 WHT6 coded P2P AR + wres_write + WideReadout RMSNorm (n=3072)",
      "world_size=2, M >= 1, n=3072, streams 1..8, overlap=1, bf16",
      "8-block CU-capped 6-bit WHT6 exchange + final RMSNorm",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArWresWriteReadoutWht6Ov), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_wres_write_readout_wht6_rmsnorm, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_readout_rmsnorm, nullptr, nullptr, 0 },
    /* Nano TP2 fused ar_rmsnorm_had_quant_i8g (n=768, wire=0/6, overlap=0/1, chained). */
    { "nemo_ar_rmsnorm_had_quant_i8g_2rank_n768", "ar_rmsnorm_had_quant_i8g", "ar",
      "TP2 exact-wire P2P AR + RMSNorm(n=768) + FWHT128 + per-128/256 int8 quant",
      "world_size=2, M 1..65535, n=768, group in {128,256}, wire=0, bf16",
      "Chained 3-wave/block TP2 exact AR + norm + FWHT128 + i8g with early link release",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArRmsNormHadQuant2N768W0), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_rmsnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_rmsnorm_had_quant_i8g_2rank_n768_ov", "ar_rmsnorm_had_quant_i8g", "ar",
      "CU-capped overlap=1 TP2 exact-wire P2P AR + RMSNorm(n=768) + FWHT128 + i8g",
      "world_size=2, M 1..65535, n=768, group in {128,256}, wire=0, overlap=1, bf16",
      "8-block CU-capped TP2 exact AR + norm + FWHT128 + i8g safe for prefill overlap",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArRmsNormHadQuant2N768W0Ov), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_rmsnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_rmsnorm_had_quant_i8g_wht6_2rank_n768", "ar_rmsnorm_had_quant_i8g", "ar",
      "TP2 WHT6 coded P2P AR + RMSNorm(n=768) + FWHT128 + per-128/256 int8 quant",
      "world_size=2, M 1..65535, n=768, group in {128,256}, wire=6, bf16",
      "Chained 3-wave/block WHT6 coded TP2 AR + norm + FWHT128 + i8g with early link release",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArRmsNormHadQuant2N768W6), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_rmsnorm_had_quant_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_rmsnorm_had_quant_i8g_wht6_2rank_n768_ov", "ar_rmsnorm_had_quant_i8g", "ar",
      "CU-capped overlap=1 TP2 WHT6 coded P2P AR + RMSNorm(n=768) + FWHT128 + i8g",
      "world_size=2, M 1..65535, n=768, group in {128,256}, wire=6, overlap=1, bf16",
      "8-block CU-capped WHT6 coded TP2 AR + norm + FWHT128 + i8g safe for prefill overlap",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArRmsNormHadQuant2N768W6Ov), NOTUNE,
      r4d_rad_nemo_ar_wres_write_init, r4d_rad_nemo_ar_wres_write_fini,
      r4d_rad_nemo_ar_rmsnorm_had_quant_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    /* 70..73: Unchained prefill stock-op overrides (toggleable via RADIANCE_NEMO_* env vars) */
    { "nemo_mqa_attn_sparse_stock_bq2_h256_fp8ds", "mqa_attn_sparse", "attn",
      "Per-wave LDS BQ=2 sparse MQA prefill with optional fused Hadamard-128 o_q/o_scale (heads=8)",
      "M >= 65, heads=8, head_dim=256, block_size=16, bf16 Q/out, fp8_ds KV",
      "Exact FP8->BF16 WMMA attention + optional bit-exact had_quant_act_i8g epilogue",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMqaSparsePairH256_8), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_mqa_sparse_pair_h256, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mqa_sparse_stock_h256, nullptr, nullptr, 0 },
    /* 73 */
    { "nemo_mqa_attn_sparse_stock_bq4_h256_fp8ds", "mqa_attn_sparse", "attn",
      "Per-wave LDS BQ=4 sparse MQA prefill with optional fused Hadamard-128 o_q/o_scale (heads=4)",
      "M >= 65, heads=4, head_dim=256, block_size=16, bf16 Q/out, fp8_ds KV",
      "Exact FP8->BF16 WMMA attention + optional bit-exact had_quant_act_i8g epilogue",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMqaSparsePairH256_4), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_mqa_sparse_pair_h256, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mqa_sparse_stock_h256, nullptr, nullptr, 0 },
    /* 74 */
    { "nemo_mqa_attn_sparse_stock_bq1_h256_fp8ds", "mqa_attn_sparse", "attn",
      "Per-wave LDS BQ=1 sparse MQA prefill with optional fused Hadamard-128 o_q/o_scale (heads=16)",
      "M >= 65, heads=16, head_dim=256, block_size=16, bf16 Q/out, fp8_ds KV",
      "Exact FP8->BF16 WMMA attention + optional bit-exact had_quant_act_i8g epilogue",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMqaSparsePairH256_16), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_mqa_sparse_pair_h256, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mqa_sparse_stock_h256, nullptr, nullptr, 0 },
    /* 74b */
    { "nemo_mqa_attn_sparse_stock_h32_bq2_h256_fp8ds", "mqa_attn_sparse", "attn",
      "Per-wave LDS BQ=1 (16 KiB, 0 barriers, BQ=2 fallback) sparse MQA + fused o_q (heads=32)",
      "M >= 33, heads=32, head_dim=256, block_size=16, bf16 Q/out, fp8_ds KV",
      "Exact FP8->BF16 WMMA attention + optional bit-exact had_quant_act_i8g epilogue",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMqaSparsePairH256_32), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_mqa_sparse_pair_h256, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mqa_sparse_stock_h256, nullptr, nullptr, 0 },
    /* 75 */
    { "nemo_dsa_token_score_fp8_h4_fast", "dsa_token_score", "attn",
      "Wide 256-thr 8-wave FP8 WMMA dsa_token_score (h=4, n=128, 16B loads, 64-bit offsets)",
      "M >= 65, n=128, heads=4, window >= 0, block_size >= 1, seqs >= 1, fp8_e4m3",
      "Exact FP8 WMMA ReLU gated scoring over paged causal remote indexer cache",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cDsaTokenScoreH4Fast), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_dsa_token_score_h4, nullptr,
      nullptr, nullptr, r4d_shape_nemo_dsa_token_score, nullptr, nullptr, 0 },
    /* Flash-422B compute, local n=5632, and TP4/TP8 collective rows. */
    { "nemo_gdp_clamp_a_bf16", "nemo_gdp_clamp_a", "attn",
      "Chained in-place GDP decay logit upper clamp for bounded softplus decay in gdp_chunk",
      "M >= 1, heads 1..65535, bf16 a, f32 A_log/dt_bias, decay_lower_bound < 0",
      "Exact inverse softplus clamp rounded toward -inf in BF16; leaves unclamped tokens untouched",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGdpClampA), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gdp_clamp_a, nullptr,
      nullptr, nullptr, r4d_shape_nemo_gdp_clamp_a, nullptr, nullptr, 0 },
    { "nemo_gdp_chunk_k128_c64_bf16", "nemo_gdp_chunk", "attn",
      "OOT chunk-64 WY gated DeltaProduct prefill with inline decay_lower_bound clamp",
      "M >= 1, head_k == 128, head_v in {32,64,96,128}, householder 2..4, bf16",
      "Chunked WY prefill with GVS=16/8 split-state scan and exact inline decay lower bound",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGdpChunk), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gdp_chunk, r4d_rad_nemo_gdp_chunk_scratch,
      nullptr, nullptr, r4d_shape_nemo_gdp_chunk, nullptr, nullptr, 0 },
    { "nemo_router_sigmoid_topk_f32", "nemo_router_sigmoid_topk", "moe",
      "Chained 1-wave/row sigmoid router top-k supporting score-space and logit-space bias",
      "M >= 1, n_expert 1..512, top_k 1..32, f32 logits/bias/ew, i32 ids",
      "Ranks by (bias_logit ? logit : sigmoid(logit)) + bias; outputs unbiased renormalised sigmoid weights",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cRouterSigmTopk), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_router_sigmoid_topk, nullptr,
      nullptr, nullptr, r4d_shape_nemo_router_sigmoid_topk, nullptr, nullptr, 0 },
    { "nemo_router_sigmoid_topk_scatter_f32", "nemo_router_sigmoid_topk_scatter", "moe",
      "Chained single-WG sigmoid router top-k + stable counting scatter (bias_logit=0|1)",
      "M 1..64, n_expert 1..512, top_k 1..32, M*top_k <= 1024, f32 logits/bias",
      "Fuses logit-space top-k and counting scatter into 1 chained launch for all Flash-422B MoE layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cRouterSigmTopkScatter), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_router_sigmoid_topk_scatter, nullptr,
      nullptr, nullptr, r4d_shape_nemo_router_sigmoid_topk_scatter, nullptr, nullptr, 0 },
    { "nemo_dsa_token_score_fp8_h8_fast", "dsa_token_score", "attn",
      "Wide 256-thr 8-wave FP8 WMMA dsa_token_score (h=8, n=128, 16B loads, 64-bit offsets)",
      "M >= 65, n=128, heads=8, window >= 0, block_size >= 1, seqs >= 1, fp8_e4m3",
      "Exact 8-head FP8 WMMA ReLU gated scoring over paged causal remote indexer cache",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cDsaTokenScoreH8Fast), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_dsa_token_score_h8, nullptr,
      nullptr, nullptr, r4d_shape_nemo_dsa_token_score, nullptr, nullptr, 0 },
    { "nemo_wres_read_norm_had_quant_i8g256_n5632", "wres_read_norm_had_quant_i8g", "norm",
      "Register-cached fused wide-residual read + RMSNorm + FWHT128 + int8 g=256 (n=5632)",
      "n=5632, streams 1..8, group=256, bf16 streams, i8/f32 outputs",
      "11-wave register fusion with non-temporal S streaming above 24 MiB",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cWresRead256_5632), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_wres_read_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_wres_read_norm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_wres_read_norm_had_quant_i8g128_n5632", "wres_read_norm_had_quant_i8g", "norm",
      "Register-cached fused wide-residual read + RMSNorm + FWHT128 + int8 g=128 (n=5632)",
      "n=5632, streams 1..8, group=128, bf16 streams, i8/f32 outputs",
      "11-wave register fusion with non-temporal S streaming above 24 MiB",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cWresRead128_5632), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_wres_read_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_wres_read_norm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_wres_read2_norm_had_quant_i8g256_n5632", "wres_read2_norm_had_quant_i8g", "norm",
      "Dual-port register-cached fused wide-residual read + RMSNorm + FWHT128 + int8 g=256 (n=5632)",
      "n=5632, streams 1..8, group=256, bf16 streams, two i8/f32 output pairs",
      "Single HBM pass over wide residual S for Flash-422B shortcut-MoE blocks",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cWresRead256_5632), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_wres_read2_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_wres_read2_norm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_wres_read2_norm_had_quant_i8g128_n5632", "wres_read2_norm_had_quant_i8g", "norm",
      "Dual-port register-cached fused wide-residual read + RMSNorm + FWHT128 + int8 g=128 (n=5632)",
      "n=5632, streams 1..8, group=128, bf16 streams, two i8/f32 output pairs",
      "Single HBM pass over wide residual S for Flash-422B shortcut-MoE blocks",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cWresRead128_5632), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_wres_read2_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_wres_read2_norm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_wres_write_read_i8g256_n5632", "wres_write_read_norm_had_quant_i8g", "norm",
      "Local fused wide-residual write + 1-port read/RMSNorm/FWHT128/i8 g=256 (n=5632)",
      "M 1..65535, n=5632, streams 1..8, group=256, bf16",
      "Eliminates S reload from GDDR6 and streams S non-temporally above 24 MiB",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cWresWriteRead256_5632), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_wres_write_read_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    { "nemo_wres_write_read_i8g128_n5632", "wres_write_read_norm_had_quant_i8g", "norm",
      "Local fused wide-residual write + 1-port read/RMSNorm/FWHT128/i8 g=128 (n=5632)",
      "M 1..65535, n=5632, streams 1..8, group=128, bf16",
      "Eliminates S reload from GDDR6 and streams S non-temporally above 24 MiB",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cWresWriteRead128_5632), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_wres_write_read_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    { "nemo_wres_write_read2_i8g256_n5632", "wres_write_read2_norm_had_quant_i8g", "norm",
      "Local fused wide-residual write + 2-port read/RMSNorm/FWHT128/i8 g=256 (n=5632)",
      "M 1..65535, n=5632, streams 1..8, group=256, bf16",
      "Eliminates dual-port S reload from GDDR6 and streams S non-temporally above 24 MiB",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cWresWriteRead256_5632), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_wres_write_read2_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    { "nemo_wres_write_read2_i8g128_n5632", "wres_write_read2_norm_had_quant_i8g", "norm",
      "Local fused wide-residual write + 2-port read/RMSNorm/FWHT128/i8 g=128 (n=5632)",
      "M 1..65535, n=5632, streams 1..8, group=128, bf16",
      "Eliminates dual-port S reload from GDDR6 and streams S non-temporally above 24 MiB",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cWresWriteRead128_5632), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_wres_write_read2_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    { "nemo_wres_write_readout_rmsnorm_n5632", "wres_write_readout_rmsnorm", "norm",
      "Local fused wide-residual write + WideReadout + final RMSNorm (n=5632)",
      "M 1..65535, n=5632, streams 1..8, bf16",
      "Eliminates final-block S reload and streams S non-temporally above 24 MiB",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cWresWriteReadout_5632), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_wres_write_readout_rmsnorm, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_readout_rmsnorm, nullptr, nullptr, 0 },
    { "nemo_layernorm_had_quant_i8g256_n5632", "layernorm_had_quant_i8g", "norm",
      "Chained single-pass register-cached LayerNorm(n=5632) + FWHT128 + int8 g=256",
      "M 1..65535, n=5632, group=256, bf16",
      "22-wave single-pass LayerNorm + FWHT128 for Flash-422B SDSA q_input_norm",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cLayerNormHq256_5632), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_layernorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_layernorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_layernorm_had_quant_i8g128_n5632", "layernorm_had_quant_i8g", "norm",
      "Chained single-pass register-cached LayerNorm(n=5632) + FWHT128 + int8 g=128",
      "M 1..65535, n=5632, group=128, bf16",
      "22-wave single-pass LayerNorm + FWHT128 for Flash-422B SDSA q_input_norm",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cLayerNormHq128_5632), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_layernorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_layernorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_rmsnorm_had_quant_i8g128_n5632", "rmsnorm_had_quant_i8g", "norm",
      "Chained single-pass 22-wave RMSNorm(n=5632) + FWHT128 + int8 g=128 (M <= 64)",
      "M 1..64, n=5632, group=128, bf16",
      "Register-cached single-pass RMSNorm + DPP FWHT128 for Flash-422B MTP attn_norm",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cRmsNormHq128_5632), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_rmsnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_rmsnorm_had_quant_i8g256_n5632", "rmsnorm_had_quant_i8g", "norm",
      "Chained single-pass 22-wave RMSNorm(n=5632) + FWHT128 + int8 g=256 (M <= 64)",
      "M 1..64, n=5632, group=256, bf16",
      "Register-cached single-pass RMSNorm + DPP FWHT128 for Flash-422B MTP attn_norm",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cRmsNormHq256_5632), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_rmsnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_enorm_hnorm_i8g256_n5632", "mtp_enorm_hnorm_had_quant_i8g", "norm",
      "Chained MTP fused RMSNorm(emb)+RMSNorm(hid)+concat+FWHT128+i8 g=256 (n=5632)",
      "M 1..65535, n=5632, group=256, bf16",
      "Replaces op_en + op_hn + op_eh_q (3 launches -> 1, zero concat HBM traffic)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpNormHq256_5632), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_mtp_enorm_hnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_enorm_hnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_enorm_hnorm_i8g128_n5632", "mtp_enorm_hnorm_had_quant_i8g", "norm",
      "Chained MTP fused RMSNorm(emb)+RMSNorm(hid)+concat+FWHT128+i8 g=128 (n=5632)",
      "M 1..65535, n=5632, group=128, bf16",
      "Replaces op_en + op_hn + op_eh_q (3 launches -> 1, zero concat HBM traffic)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpNormHq128_5632), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_mtp_enorm_hnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_enorm_hnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_join_norm_i8g256_n3072", "mtp_join_norm_had_quant_i8g", "norm",
      "Chained sequential MTP fused gather+add+single-port RMSNorm/FWHT128/i8 g=256 (n=3072)",
      "M 1..65535, n=3072, group=256, bf16",
      "Replaces sequential MTP join add/gather/copy/ffn_nq launches with 1 chained op",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpNormHq256), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_mtp_join_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_join_norm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_join_norm_i8g128_n3072", "mtp_join_norm_had_quant_i8g", "norm",
      "Chained sequential MTP fused gather+add+single-port RMSNorm/FWHT128/i8 g=128 (n=3072)",
      "M 1..65535, n=3072, group=128, bf16",
      "Replaces sequential MTP join add/gather/copy/ffn_nq launches with 1 chained op",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpNormHq128), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_mtp_join_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_join_norm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_join_norm_i8g256_n5632", "mtp_join_norm_had_quant_i8g", "norm",
      "Chained sequential MTP fused gather+add+single-port RMSNorm/FWHT128/i8 g=256 (n=5632)",
      "M 1..65535, n=5632, group=256, bf16",
      "Replaces Flash-422B sequential MTP join add/gather/copy/ffn_nq launches with 1 chained op",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpNormHq256_5632), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_mtp_join_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_join_norm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_join_norm_i8g128_n5632", "mtp_join_norm_had_quant_i8g", "norm",
      "Chained sequential MTP fused gather+add+single-port RMSNorm/FWHT128/i8 g=128 (n=5632)",
      "M 1..65535, n=5632, group=128, bf16",
      "Replaces Flash-422B sequential MTP join add/gather/copy/ffn_nq launches with 1 chained op",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpNormHq128_5632), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_mtp_join_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_join_norm_had_quant_i8g, nullptr, nullptr, 0 },
    /* Flash-422B kpar2 & relu2_had_i8g rows (toggleable). */
    { "nemo_gemm_i8a8_kpar2_n5632_k384", "gemm_nt_q", "gemm",
      "Chained CU-multiple paired K-parallel int8 WMMA decode GEMM (Flash TP4 fc2 N=5632 K=384)",
      "M 1..32, N=5632, K=384, group=128, dtype=i8a8h",
      "Exact int32 WMMA per 128-K group folded in f32 over stock r4d.i8h.w.frag64 + r4d.i8.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmKpar2N5632K384), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_kpar2_n5632_k640", "gemm_nt_q", "gemm",
      "Chained CU-multiple paired K-parallel int8 WMMA decode GEMM (Flash TP4 gdp_out N=5632 K=640)",
      "M 1..32, N=5632, K=640, group=128, dtype=i8a8h",
      "Exact int32 WMMA per 128-K group folded in f32 over stock r4d.i8h.w.frag64 + r4d.i8.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmKpar2N5632K640), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_kpar2_n5632_k896", "gemm_nt_q", "gemm",
      "Chained CU-multiple paired K-parallel int8 WMMA decode GEMM (Flash TP8 sh_down N=5632 K=896)",
      "M 1..16, N=5632, K=896, group=128, dtype=i8a8h",
      "Exact int32 WMMA per 128-K group folded in f32 over stock r4d.i8h.w.frag64 + r4d.i8.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmKpar2N5632K896), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_kpar2_ext_n512", "gemm_nt_q", "gemm",
      "Chained 32-WG paired K-parallel int8 WMMA decode GEMM (Nano idx_wq_b N=512)",
      "M 1..16, N=512, K 384..12288 (% 128), group=128, dtype=i8a8h",
      "Zero-idle 32-WG grid over stock r4d.i8h.w.frag64 + r4d.i8.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmKpar2ExtN512), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_kpar2_ext_n768", "gemm_nt_q", "gemm",
      "Chained 48-WG paired K-parallel int8 WMMA decode GEMM (Nano fc1 N=768)",
      "M 1..16, N=768, K 384..12288 (% 128), group=128, dtype=i8a8h",
      "Zero-idle 48-WG grid over stock r4d.i8h.w.frag64 + r4d.i8.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmKpar2ExtN768), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_kpar2_ext_n896", "gemm_nt_q", "gemm",
      "Chained 56-WG paired K-parallel int8 WMMA decode GEMM (Flash TP8 shared.up N=896)",
      "M 1..16, N=896, K 384..12288 (% 128), group=128, dtype=i8a8h",
      "Zero-idle 56-WG grid over stock r4d.i8h.w.frag64 + r4d.i8.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmKpar2ExtN896), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_kpar2_ext_n1024", "gemm_nt_q", "gemm",
      "Chained 64-WG paired K-parallel int8 WMMA decode GEMM (Flash idx_wq_b N=1024)",
      "M 1..16, N=1024, K 384..12288 (% 128), group=128, dtype=i8a8h",
      "64-WG grid over stock r4d.i8h.w.frag64 + r4d.i8.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmKpar2ExtN1024), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_kpar2_ext_n1536", "gemm_nt_q", "gemm",
      "Chained 64-WG paired K-parallel int8 WMMA decode GEMM (Flash fc1/qkv_tp8 N=1536)",
      "M 1..16, N=1536, K 384..12288 (% 128), group=128, dtype=i8a8h",
      "64-WG grid over stock r4d.i8h.w.frag64 + r4d.i8.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmKpar2ExtN1536), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_kpar2_ext_n1792", "gemm_nt_q", "gemm",
      "Chained 64-WG paired K-parallel int8 WMMA decode GEMM (Flash TP4 shared.up N=1792)",
      "M 1..16, N=1792, K 384..12288 (% 128), group=128, dtype=i8a8h",
      "64-WG grid over stock r4d.i8h.w.frag64 + r4d.i8.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmKpar2ExtN1792), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    /* Opt-in IQ8R (group=256) kpar2 rows (RADIANCE_NEMO_I8KPAR2_IQ8R=1). */
    { "nemo_gemm_i8a8_kpar2_iq8r_n512", "gemm_nt_q", "gemm",
      "Opt-in chained 32-WG K-parallel IQ8R (g=256) WMMA decode GEMM (N=512)",
      "M 1..16, N=512, K 1024..12288 (% 256), group=256, dtype=i8a8h",
      "Opt-in via RADIANCE_NEMO_I8KPAR2_IQ8R=1 over r4d.i8h.w.frag64 + r4d.iq8r.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmKpar2Iq8rN512), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_kpar2_iq8r_n768", "gemm_nt_q", "gemm",
      "Opt-in chained 48-WG K-parallel IQ8R (g=256) WMMA decode GEMM (N=768)",
      "M 1..16, N=768, K 1024..12288 (% 256), group=256, dtype=i8a8h",
      "Opt-in via RADIANCE_NEMO_I8KPAR2_IQ8R=1 over r4d.i8h.w.frag64 + r4d.iq8r.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmKpar2Iq8rN768), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_kpar2_iq8r_n1024", "gemm_nt_q", "gemm",
      "Opt-in chained 64-WG K-parallel IQ8R (g=256) WMMA decode GEMM (N=1024)",
      "M 1..16, N=1024, K 1024..12288 (% 256), group=256, dtype=i8a8h",
      "Opt-in via RADIANCE_NEMO_I8KPAR2_IQ8R=1 over r4d.i8h.w.frag64 + r4d.iq8r.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmKpar2Iq8rN1024), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_kpar2_iq8r_n1536", "gemm_nt_q", "gemm",
      "Opt-in chained 64-WG K-parallel IQ8R (g=256) WMMA decode GEMM (N=1536)",
      "M 1..16, N=1536, K 1024..12288 (% 256), group=256, dtype=i8a8h",
      "Opt-in via RADIANCE_NEMO_I8KPAR2_IQ8R=1 over r4d.i8h.w.frag64 + r4d.iq8r.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmKpar2Iq8rN1536), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_kpar2_iq8r_n1792", "gemm_nt_q", "gemm",
      "Opt-in chained 64-WG K-parallel IQ8R (g=256) WMMA decode GEMM (N=1792)",
      "M 1..16, N=1792, K 1024..12288 (% 256), group=256, dtype=i8a8h",
      "Opt-in via RADIANCE_NEMO_I8KPAR2_IQ8R=1 over r4d.i8h.w.frag64 + r4d.iq8r.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmKpar2Iq8rN1792), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_kpar2_iq8r_p1", "gemm_nt_q", "gemm",
      "Opt-in chained K-parallel IQ8R (g=256) WMMA decode GEMM (N 2048..4064)",
      "M 1..16, N 2048..4064 (% 32), K 1024..12288 (% 256), group=256, dtype=i8a8h",
      "Opt-in via RADIANCE_NEMO_I8KPAR2_IQ8R=1 over r4d.i8h.w.frag64 + r4d.iq8r.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmKpar2Iq8rP1), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_kpar2_iq8r_p2", "gemm_nt_q", "gemm",
      "Opt-in chained K-parallel IQ8R (g=256) WMMA decode GEMM (N 4096..6144)",
      "M 1..16, N 4096..6144 (% 64), K 1024..12288 (% 256), group=256, dtype=i8a8h",
      "Opt-in via RADIANCE_NEMO_I8KPAR2_IQ8R=1 over r4d.i8h.w.frag64 + r4d.iq8r.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmKpar2Iq8rP2), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_kpar2_iq8r_p3", "gemm_nt_q", "gemm",
      "Opt-in chained K-parallel IQ8R (g=256) WMMA decode GEMM (N 6208..9216)",
      "M 1..16, N 6208..9216 (% 64), K 1024..12288 (% 256), group=256, dtype=i8a8h",
      "Opt-in via RADIANCE_NEMO_I8KPAR2_IQ8R=1 over r4d.i8h.w.frag64 + r4d.iq8r.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmKpar2Iq8rP3), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_kpar2_iq8r_p4", "gemm_nt_q", "gemm",
      "Opt-in chained K-parallel IQ8R (g=256) WMMA decode GEMM (N 9344..12288)",
      "M 1..16, N 9344..12288 (% 128), K 1024..12288 (% 256), group=256, dtype=i8a8h",
      "Opt-in via RADIANCE_NEMO_I8KPAR2_IQ8R=1 over r4d.i8h.w.frag64 + r4d.iq8r.s.t16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmKpar2Iq8rP4), NOTUNE,
      nullptr, nullptr, r4d_rad_nemo_gemm_i8a8_kpar2, nullptr,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_kpar2, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_relu2_had_i8g_n896_k5632", "gemm_nt_q_relu2_had_i8g", "gemm",
      "Chained 28x4 K-parallel int8 WMMA GEMM + clamped relu^2 + FWHT128 + i8 quant (N=896, K=5632)",
      "M 1..16, N=896, K=5632, group in {128,256}, out_group=128, dtype=i8a8h",
      "Flash-422B TP8 shared.up fused GEMM + ReLU^2 + FWHT128 + i8 quant",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmRelu2K5632N896), NOTUNE,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_init, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_fini,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_scratch,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_relu2_had_i8g, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_relu2_had_i8g_n1792_k5632", "gemm_nt_q_relu2_had_i8g", "gemm",
      "Chained 56x4 K-parallel int8 WMMA GEMM + clamped relu^2 + FWHT128 + i8 quant (N=1792, K=5632)",
      "M 1..16, N=1792, K=5632, group in {128,256}, dtype=i8a8h",
      "Flash-422B TP4 shared.up fused GEMM + ReLU^2 + FWHT128 + i8 quant",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmRelu2K5632N1792), NOTUNE,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_init, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_fini,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_scratch,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_relu2_had_i8g, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_relu2_had_i8g_n2816_k5632", "gemm_nt_q_relu2_had_i8g", "gemm",
      "Chained 44x6 K-parallel int8 WMMA GEMM + clamped relu^2 + FWHT128 + i8 quant (N=2816, K=5632)",
      "M 1..16, N=2816, K=5632, group in {128,256}, dtype=i8a8h",
      "Flash-422B TP8 dense.up fused GEMM + ReLU^2 + FWHT128 + i8 quant",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmRelu2K5632N2816), NOTUNE,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_init, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_fini,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_scratch,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_relu2_had_i8g, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    { "nemo_gemm_i8a8_relu2_had_i8g_n5632_k5632", "gemm_nt_q_relu2_had_i8g", "gemm",
      "Chained 44x6 K-parallel int8 WMMA GEMM + clamped relu^2 + FWHT128 + i8 quant (N=5632, K=5632)",
      "M 1..16, N=5632, K=5632, group in {128,256}, dtype=i8a8h",
      "Flash-422B TP4 dense.up zero-scratch (g=128) and 2-block/group (g=256) fused GEMM+ReLU^2",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cGemmRelu2K5632N5632), NOTUNE,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_init, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_fini,
      r4d_rad_nemo_gemm_i8a8_relu2_had_i8g, r4d_rad_nemo_gemm_i8a8_relu2_had_i8g_scratch,
      r4d_layout_nemo_i8h_block, r4d_relayout_nemo_i8h_block,
      r4d_shape_nemo_gemm_i8a8_relu2_had_i8g, r4d_unrelayout_nemo_i8h_block, nullptr, 0 },
    /* Flash-422B N-rank (world_size in {4, 8}) P2P collectives (auto-twinned for non-P2P). */
    { "nemo_ar_wres_write_nrank_bf16", "ar_wres_write", "ar",
      "TP4/TP8 exact-wire P2P all-reduce of u (+ opt u2) + wide-residual write",
      "world_size in {4,8}, M <= 128, n % 8 == 0, streams 1..8, bf16",
      "Chained N-rank oneshot P2P all-reduce fused with wide-residual write",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteNrank), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read_nrank_i8g256", "ar_wres_write_read_norm_had_quant_i8g", "ar",
      "TP4/TP8 P2P AR + wide-residual write + 1-port read/RMSNorm/FWHT128/i8 g=256 (n=5632)",
      "world_size in {4,8}, M 1..64, n=5632, streams 1..8, group=256, bf16",
      "11-wave chained N-rank AR updating S and emitting next-block i8 activations from registers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadNrank256), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read_nrank_i8g128", "ar_wres_write_read_norm_had_quant_i8g", "ar",
      "TP4/TP8 P2P AR + wide-residual write + 1-port read/RMSNorm/FWHT128/i8 g=128 (n=5632)",
      "world_size in {4,8}, M 1..64, n=5632, streams 1..8, group=128, bf16",
      "11-wave chained N-rank AR updating S and emitting next-block i8 activations from registers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadNrank128), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read2_nrank_i8g256", "ar_wres_write_read2_norm_had_quant_i8g", "ar",
      "TP4/TP8 P2P AR + wide-residual write + 2-port read/RMSNorm/FWHT128/i8 g=256 (n=5632)",
      "world_size in {4,8}, M 1..64, n=5632, streams 1..8, group=256, bf16",
      "11-wave chained N-rank AR emitting both attention and shortcut-MoE i8 ports from registers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadNrank256), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read2_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read2_nrank_i8g128", "ar_wres_write_read2_norm_had_quant_i8g", "ar",
      "TP4/TP8 P2P AR + wide-residual write + 2-port read/RMSNorm/FWHT128/i8 g=128 (n=5632)",
      "world_size in {4,8}, M 1..64, n=5632, streams 1..8, group=128, bf16",
      "11-wave chained N-rank AR emitting both attention and shortcut-MoE i8 ports from registers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadNrank128), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read2_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_readout_nrank_rmsnorm", "ar_wres_write_readout_rmsnorm", "ar",
      "TP4/TP8 P2P AR + wide-residual write + WideReadout + final RMSNorm (n=5632)",
      "world_size in {4,8}, M 1..64, n=5632, streams 1..8, bf16",
      "11-wave chained N-rank AR eliminating final-block S round-trip and extra launches",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadoutNrank), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_readout_rmsnorm, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_readout_rmsnorm, nullptr, nullptr, 0 },
    { "nemo_ar_moe_gather_rmsnorm_nrank_i8g256", "ar_moe_gather_rmsnorm_had_quant_i8g", "ar",
      "Fused MoE gather + TP4/TP8 P2P AR + RMSNorm(n=1536) + FWHT128 + i8 g=256",
      "world_size in {4,8}, M 1..64, n=1536, top_k 1..32, group=256, bf16",
      "Chained N-rank latent gather + AR + RMSNorm + FWHT128 + i8 quant in 1 launch",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArMoeGatherNrank256), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_moe_gather_rmsnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_moe_gather_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_moe_gather_rmsnorm_nrank_i8g128", "ar_moe_gather_rmsnorm_had_quant_i8g", "ar",
      "Fused MoE gather + TP4/TP8 P2P AR + RMSNorm(n=1536) + FWHT128 + i8 g=128",
      "world_size in {4,8}, M 1..64, n=1536, top_k 1..32, group=128, bf16",
      "Chained N-rank latent gather + AR + RMSNorm + FWHT128 + i8 quant in 1 launch",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArMoeGatherNrank128), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_moe_gather_rmsnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_moe_gather_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read_moe_gather_nrank_i8g",
      "ar_wres_write_read_moe_gather_norm_had_quant_i8g", "ar",
      "Packed 7168-elem TP4/TP8 P2P AR(u[5632] + MoE gather[1536]) + wres_write + read/i8g + latent RMSNorm/i8g",
      "world_size in {4,8}, M 1..64, n=5632, n_lat=1536, top_k 1..32, streams 1..8, group/lat_group in {128,256}",
      "Single 14-wave N-rank P2P barrier per row eliminating 36 P2P barriers/step on Flash-422B",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadMoeGatherNrank), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read_moe_gather_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_moe_gather_i8g, nullptr, nullptr, 0 },
    { "nemo_sdsa_tp_q_exchange_nrank_bf16", "sdsa_tp_q_exchange", "ar",
      "TP4/TP8 P2P query-row transpose exchange [M, local_q] -> [ceil(M/W), W*local_q] for SDSA prefill",
      "world_size in {4,8}, M >= 2, local_q >= 256 (% 256), bf16",
      "Cuts replicated sparse paged KV HBM reads by 4x (TP4) / 8x (TP8) during long-context prefill",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cSdsaTpQExchangeNrank), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_sdsa_tp_q_exchange, nullptr,
      nullptr, nullptr, r4d_shape_nemo_sdsa_tp_q_exchange, nullptr, nullptr, 0 },
    { "nemo_sdsa_tp_o_exchange_nrank_i8g", "sdsa_tp_o_exchange_i8g", "ar",
      "TP4/TP8 P2P rotated int8 + f32 scale attention output transpose exchange [ceil(M/W), W*local_q] -> [M, local_q]",
      "world_size in {4,8}, M >= 2, local_q >= 1024 (% 1024), group in {128, 256}",
      "Moves quantized attention outputs over P2P with zero requantization launch",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cSdsaTpOExchangeNrank), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_sdsa_tp_o_exchange_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_sdsa_tp_o_exchange_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_ar_enorm_hnorm_nrank_i8g256", "mtp_ar_enorm_hnorm_had_quant_i8g", "comm",
      "Chained TP4/TP8 P2P AR(emb)+RMSNorm(en) || RMSNorm(hid) + FWHT128/i8 g=256 (n=5632)",
      "world_size in {4,8}, M 1..64, n=5632, group=256, bf16",
      "Eliminates Flash-422B MTP embed AR chain break and concat round-trip",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArNormHqNrank256), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_mtp_ar_nrank_enorm_hnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_enorm_hnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_ar_enorm_hnorm_nrank_i8g128", "mtp_ar_enorm_hnorm_had_quant_i8g", "comm",
      "Chained TP4/TP8 P2P AR(emb)+RMSNorm(en) || RMSNorm(hid) + FWHT128/i8 g=128 (n=5632)",
      "world_size in {4,8}, M 1..64, n=5632, group=128, bf16",
      "Eliminates Flash-422B MTP embed AR chain break and concat round-trip",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArNormHqNrank128), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_mtp_ar_nrank_enorm_hnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_enorm_hnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_ar_join_norm_nrank_i8g256", "mtp_ar_join_norm_had_quant_i8g", "comm",
      "Chained TP4/TP8 P2P AR(br[src])+gather+add+single-port RMSNorm/FWHT128/i8 g=256 (n=5632)",
      "world_size in {4,8}, M 1..64, n=5632, group=256, bf16",
      "Single-port sequential MTP AR+join for Flash-422B (shortcut_moe=0)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArNormHqNrank256), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_mtp_ar_nrank_join_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_join_norm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_ar_join_norm_nrank_i8g128", "mtp_ar_join_norm_had_quant_i8g", "comm",
      "Chained TP4/TP8 P2P AR(br[src])+gather+add+single-port RMSNorm/FWHT128/i8 g=128 (n=5632)",
      "world_size in {4,8}, M 1..64, n=5632, group=128, bf16",
      "Single-port sequential MTP AR+join for Flash-422B (shortcut_moe=0)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArNormHqNrank128), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_mtp_ar_nrank_join_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_join_norm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_ar_add2_rmsnorm_nrank_quant_i8", "mtp_ar_add2_rmsnorm_quant_i8", "comm",
      "Chained TP4/TP8 P2P AR(sout)+rout+r1+RMSNorm -> hidden + step-order quant_act_i8 (n=5632)",
      "world_size in {4,8}, M 1..64, n=5632, group=128, bf16",
      "Replaces Flash-422B MTP MoE AR + add + add_rmsnorm + quant_act_i8 with 1 chained op",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArHeadI8Nrank), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_mtp_ar_nrank_add2_rmsnorm_quant_i8, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_ar_add2_rmsnorm_quant_i8, nullptr, nullptr, 0 },
    /* Flash-422B N-rank WHT6 coded prefill wide-residual collectives (unchained, auto-twinned). */
    { "nemo_ar_wres_write_read_wht6_nrank_i8g256", "ar_wres_write_read_wht6_had_quant_i8g", "ar",
      "TP4/TP8 WHT6 coded P2P AR + wide-residual write + 1-port read/RMSNorm/FWHT128/i8 g=256 (M >= 65)",
      "world_size in {4,8}, M >= 65, n=5632, streams 1..8, group=256, bf16",
      "Row-partitioned 2-shot WHT64 6-bit coded exchange (-60.9% wire vs BF16) + NT S streaming",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadWht6Nrank256), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read_wht6_nrank_i8g128", "ar_wres_write_read_wht6_had_quant_i8g", "ar",
      "TP4/TP8 WHT6 coded P2P AR + wide-residual write + 1-port read/RMSNorm/FWHT128/i8 g=128 (M >= 65)",
      "world_size in {4,8}, M >= 65, n=5632, streams 1..8, group=128, bf16",
      "Row-partitioned 2-shot WHT64 6-bit coded exchange (-60.9% wire vs BF16) + NT S streaming",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadWht6Nrank128), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read2_wht6_nrank_i8g256", "ar_wres_write_read2_wht6_had_quant_i8g", "ar",
      "TP4/TP8 WHT6 coded P2P AR + wide-residual write + 2-port read/RMSNorm/FWHT128/i8 g=256 (M >= 65)",
      "world_size in {4,8}, M >= 65, n=5632, streams 1..8, group=256, bf16",
      "Row-partitioned 2-shot WHT64 6-bit coded exchange + dual-port norm and quant",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadWht6Nrank256), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read2_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read2_wht6_nrank_i8g128", "ar_wres_write_read2_wht6_had_quant_i8g", "ar",
      "TP4/TP8 WHT6 coded P2P AR + wide-residual write + 2-port read/RMSNorm/FWHT128/i8 g=128 (M >= 65)",
      "world_size in {4,8}, M >= 65, n=5632, streams 1..8, group=128, bf16",
      "Row-partitioned 2-shot WHT64 6-bit coded exchange + dual-port norm and quant",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadWht6Nrank128), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read2_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_readout_wht6_nrank_rmsnorm", "ar_wres_write_readout_wht6_rmsnorm", "ar",
      "TP4/TP8 WHT6 coded P2P AR + wide-residual write + WideReadout + final RMSNorm (M >= 65)",
      "world_size in {4,8}, M >= 65, n=5632, streams 1..8, bf16",
      "Row-partitioned 2-shot WHT64 6-bit coded exchange + final RMSNorm",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadoutWht6Nrank), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_readout_wht6_rmsnorm, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_readout_rmsnorm, nullptr, nullptr, 0 },
    /* Flash-422B N-rank WHT6 overlap=1 CU-capped prefill collectives (concurrent=1, auto-twinned). */
    { "nemo_ar_wres_write_read_wht6_nrank_i8g256_ov", "ar_wres_write_read_wht6_had_quant_i8g", "ar",
      "CU-capped overlap=1 TP4/TP8 WHT6 P2P AR + wres_write + 1-port read/i8 g=256 (M >= 65)",
      "world_size in {4,8}, M >= 65, n=5632, streams 1..8, group=256, overlap=1, bf16",
      "8-block CU-capped 2-shot WHT64 coded exchange safe for concurrent lane-0 MoE/GEMM overlap",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArWresWriteReadWht6Nrank256Ov), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read_wht6_nrank_i8g128_ov", "ar_wres_write_read_wht6_had_quant_i8g", "ar",
      "CU-capped overlap=1 TP4/TP8 WHT6 P2P AR + wres_write + 1-port read/i8 g=128 (M >= 65)",
      "world_size in {4,8}, M >= 65, n=5632, streams 1..8, group=128, overlap=1, bf16",
      "8-block CU-capped 2-shot WHT64 coded exchange safe for concurrent lane-0 MoE/GEMM overlap",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArWresWriteReadWht6Nrank128Ov), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read2_wht6_nrank_i8g256_ov", "ar_wres_write_read2_wht6_had_quant_i8g", "ar",
      "CU-capped overlap=1 TP4/TP8 WHT6 P2P AR + wres_write + 2-port read/i8 g=256 (M >= 65)",
      "world_size in {4,8}, M >= 65, n=5632, streams 1..8, group=256, overlap=1, bf16",
      "8-block CU-capped 2-shot WHT64 coded exchange + dual-port norm and quant",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArWresWriteReadWht6Nrank256Ov), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read2_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read2_wht6_nrank_i8g128_ov", "ar_wres_write_read2_wht6_had_quant_i8g", "ar",
      "CU-capped overlap=1 TP4/TP8 WHT6 P2P AR + wres_write + 2-port read/i8 g=128 (M >= 65)",
      "world_size in {4,8}, M >= 65, n=5632, streams 1..8, group=128, overlap=1, bf16",
      "8-block CU-capped 2-shot WHT64 coded exchange + dual-port norm and quant",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArWresWriteReadWht6Nrank128Ov), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read2_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_readout_wht6_nrank_rmsnorm_ov", "ar_wres_write_readout_wht6_rmsnorm", "ar",
      "CU-capped overlap=1 TP4/TP8 WHT6 P2P AR + wres_write + WideReadout RMSNorm (M >= 65)",
      "world_size in {4,8}, M >= 65, n=5632, streams 1..8, overlap=1, bf16",
      "8-block CU-capped 2-shot WHT64 coded exchange + final RMSNorm",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArWresWriteReadoutWht6NrankOv), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_readout_wht6_rmsnorm, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_readout_rmsnorm, nullptr, nullptr, 0 },
    /* Flash-422B TP4 fused ar_rmsnorm_had_quant_i8g (n=1536, wire=0/6, overlap=0/1, chained). */
    { "nemo_ar_rmsnorm_had_quant_i8g128_4rank_n1536", "ar_rmsnorm_had_quant_i8g", "ar",
      "TP4 exact-wire P2P AR + RMSNorm(n=1536) + FWHT128 + per-128/256 int8 quant",
      "world_size=4, M 1..65535, n=1536, group in {128,256}, wire=0, bf16",
      "Chained 6-wave/block (<=192 waves) TP4 exact AR + norm + FWHT128 + i8g with early link release",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArRmsNormHadQuant4N1536W0), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_rmsnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_rmsnorm_had_quant_i8g128_4rank_n1536_ov", "ar_rmsnorm_had_quant_i8g", "ar",
      "CU-capped overlap=1 TP4 exact-wire P2P AR + RMSNorm(n=1536) + FWHT128 + i8g",
      "world_size=4, M 1..65535, n=1536, group in {128,256}, wire=0, overlap=1, bf16",
      "8-block CU-capped TP4 exact AR + norm + FWHT128 + i8g safe for prefill overlap",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArRmsNormHadQuant4N1536W0Ov), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_rmsnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_rmsnorm_had_quant_i8g_wht6_4rank_n1536", "ar_rmsnorm_had_quant_i8g", "ar",
      "TP4 WHT6 coded P2P AR + RMSNorm(n=1536) + FWHT128 + per-128/256 int8 quant",
      "world_size=4, M 1..65535, n=1536, group in {128,256}, wire=6, bf16",
      "Chained 6-wave/block (<=192 waves) 2-shot WHT64 coded TP4 AR + norm + FWHT128 + i8g",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArRmsNormHadQuant4N1536W6), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_rmsnorm_had_quant_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_rmsnorm_had_quant_i8g_wht6_4rank_n1536_ov", "ar_rmsnorm_had_quant_i8g", "ar",
      "CU-capped overlap=1 TP4/TP8 WHT6 coded P2P AR + RMSNorm(n=1536) + FWHT128 + i8g",
      "world_size in {4,8}, M 1..65535, n=1536, group in {128,256}, wire=6, overlap=1, bf16",
      "8-block CU-capped 2-shot WHT64 coded TP4/TP8 AR + norm + FWHT128 + i8g safe for prefill overlap",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArRmsNormHadQuant4N1536W6Ov), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_rmsnorm_had_quant_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    /* Nano-95B N-rank (world_size in {4, 8}, n=3072, n_lat=768) P2P collectives (auto-twinned). */
    { "nemo_ar_wres_write_read_nrank_n3072_i8g256", "ar_wres_write_read_norm_had_quant_i8g", "ar",
      "TP4/TP8 P2P AR + wide-residual write + 1-port read/RMSNorm/FWHT128/i8 g=256 (n=3072)",
      "world_size in {4,8}, M 1..64, n=3072, streams 1..8, group=256, bf16",
      "12-wave chained N-rank AR updating S and emitting next-block i8 activations from registers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadNrankN3072_256), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read_nrank_n3072_i8g128", "ar_wres_write_read_norm_had_quant_i8g", "ar",
      "TP4/TP8 P2P AR + wide-residual write + 1-port read/RMSNorm/FWHT128/i8 g=128 (n=3072)",
      "world_size in {4,8}, M 1..64, n=3072, streams 1..8, group=128, bf16",
      "12-wave chained N-rank AR updating S and emitting next-block i8 activations from registers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadNrankN3072_128), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read2_nrank_n3072_i8g256", "ar_wres_write_read2_norm_had_quant_i8g", "ar",
      "TP4/TP8 P2P AR + wide-residual write + 2-port read/RMSNorm/FWHT128/i8 g=256 (n=3072)",
      "world_size in {4,8}, M 1..64, n=3072, streams 1..8, group=256, bf16",
      "12-wave chained N-rank AR emitting both attention and shortcut-MoE i8 ports from registers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadNrankN3072_256), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read2_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read2_nrank_n3072_i8g128", "ar_wres_write_read2_norm_had_quant_i8g", "ar",
      "TP4/TP8 P2P AR + wide-residual write + 2-port read/RMSNorm/FWHT128/i8 g=128 (n=3072)",
      "world_size in {4,8}, M 1..64, n=3072, streams 1..8, group=128, bf16",
      "12-wave chained N-rank AR emitting both attention and shortcut-MoE i8 ports from registers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadNrankN3072_128), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read2_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_readout_nrank_n3072_rmsnorm", "ar_wres_write_readout_rmsnorm", "ar",
      "TP4/TP8 P2P AR + wide-residual write + WideReadout + final RMSNorm (n=3072)",
      "world_size in {4,8}, M 1..64, n=3072, streams 1..8, bf16",
      "12-wave chained N-rank AR eliminating final-block S round-trip and extra launches",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadoutNrankN3072), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_readout_rmsnorm, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_readout_rmsnorm, nullptr, nullptr, 0 },
    { "nemo_ar_moe_gather_rmsnorm_nrank_n768_i8g256", "ar_moe_gather_rmsnorm_had_quant_i8g", "ar",
      "Fused MoE gather + TP4/TP8 P2P AR + RMSNorm(n=768) + FWHT128 + i8 g=256",
      "world_size in {4,8}, M 1..64, n=768, top_k 1..32, group=256, bf16",
      "Chained N-rank latent gather + AR + RMSNorm + FWHT128 + i8 quant in 1 launch",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArMoeGatherNrankN768_256), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_moe_gather_rmsnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_moe_gather_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_moe_gather_rmsnorm_nrank_n768_i8g128", "ar_moe_gather_rmsnorm_had_quant_i8g", "ar",
      "Fused MoE gather + TP4/TP8 P2P AR + RMSNorm(n=768) + FWHT128 + i8 g=128",
      "world_size in {4,8}, M 1..64, n=768, top_k 1..32, group=128, bf16",
      "Chained N-rank latent gather + AR + RMSNorm + FWHT128 + i8 quant in 1 launch",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArMoeGatherNrankN768_128), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_moe_gather_rmsnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_moe_gather_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read_moe_gather_nrank_n3072_i8g",
      "ar_wres_write_read_moe_gather_norm_had_quant_i8g", "ar",
      "Packed 3840-elem TP4/TP8 P2P AR(u[3072] + MoE gather[768]) + wres_write + read/i8g + latent RMSNorm/i8g",
      "world_size in {4,8}, M 1..64, n=3072, n_lat=768, top_k 1..32, streams 1..8, group/lat_group in {128,256}",
      "Single 15-wave N-rank P2P barrier per row eliminating 28 P2P barriers/step on Nano-95B TP4",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadMoeGatherNrankN3072), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read_moe_gather_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_moe_gather_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_ar_enorm_hnorm_nrank_n3072_i8g256", "mtp_ar_enorm_hnorm_had_quant_i8g", "comm",
      "Chained TP4/TP8 P2P AR(emb)+RMSNorm(en) || RMSNorm(hid) + FWHT128/i8 g=256 (n=3072)",
      "world_size in {4,8}, M 1..64, n=3072, group=256, bf16",
      "Eliminates Nano-95B TP4 MTP embed AR chain break and concat round-trip",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArNormHqNrankN3072_256), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_mtp_ar_nrank_enorm_hnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_enorm_hnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_ar_enorm_hnorm_nrank_n3072_i8g128", "mtp_ar_enorm_hnorm_had_quant_i8g", "comm",
      "Chained TP4/TP8 P2P AR(emb)+RMSNorm(en) || RMSNorm(hid) + FWHT128/i8 g=128 (n=3072)",
      "world_size in {4,8}, M 1..64, n=3072, group=128, bf16",
      "Eliminates Nano-95B TP4 MTP embed AR chain break and concat round-trip",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArNormHqNrankN3072_128), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_mtp_ar_nrank_enorm_hnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_enorm_hnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_ar_join_norm_nrank_n3072_i8g256", "mtp_ar_join_norm_had_quant_i8g", "comm",
      "Chained TP4/TP8 P2P AR(br[src])+gather+add+single-port RMSNorm/FWHT128/i8 g=256 (n=3072)",
      "world_size in {4,8}, M 1..64, n=3072, group=256, bf16",
      "Single-port sequential MTP AR+join for Nano-95B TP4",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArNormHqNrankN3072_256), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_mtp_ar_nrank_join_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_join_norm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_ar_join_norm_nrank_n3072_i8g128", "mtp_ar_join_norm_had_quant_i8g", "comm",
      "Chained TP4/TP8 P2P AR(br[src])+gather+add+single-port RMSNorm/FWHT128/i8 g=128 (n=3072)",
      "world_size in {4,8}, M 1..64, n=3072, group=128, bf16",
      "Single-port sequential MTP AR+join for Nano-95B TP4",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArNormHqNrankN3072_128), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_mtp_ar_nrank_join_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_join_norm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_ar_join_dual_norm_nrank_n3072_i8g256", "mtp_ar_join_dual_norm_had_quant_i8g", "comm",
      "Chained TP4/TP8 P2P AR(br[src])+gather+add+dual RMSNorm/FWHT128/i8 g=256 (n=3072)",
      "world_size in {4,8}, M 1..64, n=3072, group=256, bf16",
      "Dual-port shortcut MTP AR+join for Nano-95B TP4/TP8",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArNormHqNrankN3072_256), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_mtp_ar_nrank_join_dual_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_join_dual_norm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_ar_join_dual_norm_nrank_n3072_i8g128", "mtp_ar_join_dual_norm_had_quant_i8g", "comm",
      "Chained TP4/TP8 P2P AR(br[src])+gather+add+dual RMSNorm/FWHT128/i8 g=128 (n=3072)",
      "world_size in {4,8}, M 1..64, n=3072, group=128, bf16",
      "Dual-port shortcut MTP AR+join for Nano-95B TP4/TP8",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArNormHqNrankN3072_128), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_mtp_ar_nrank_join_dual_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_join_dual_norm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_ar_join_dual_norm_nrank_n5632_i8g256", "mtp_ar_join_dual_norm_had_quant_i8g", "comm",
      "Chained TP4/TP8 P2P AR(br[src])+gather+add+dual RMSNorm/FWHT128/i8 g=256 (n=5632)",
      "world_size in {4,8}, M 1..64, n=5632, group=256, bf16",
      "Dual-port shortcut MTP AR+join for Flash-422B TP4/TP8",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArNormHqNrank256), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_mtp_ar_nrank_join_dual_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_join_dual_norm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_ar_join_dual_norm_nrank_n5632_i8g128", "mtp_ar_join_dual_norm_had_quant_i8g", "comm",
      "Chained TP4/TP8 P2P AR(br[src])+gather+add+dual RMSNorm/FWHT128/i8 g=128 (n=5632)",
      "world_size in {4,8}, M 1..64, n=5632, group=128, bf16",
      "Dual-port shortcut MTP AR+join for Flash-422B TP4/TP8",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArNormHqNrank128), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_mtp_ar_nrank_join_dual_norm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_join_dual_norm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_mtp_ar_add2_rmsnorm_nrank_n3072_quant_i8", "mtp_ar_add2_rmsnorm_quant_i8", "comm",
      "Chained TP4/TP8 P2P AR(sout)+rout+r1+RMSNorm -> hidden + step-order quant_act_i8 (n=3072)",
      "world_size in {4,8}, M 1..64, n=3072, group=128, bf16",
      "Replaces Nano-95B TP4 MTP MoE AR + add + add_rmsnorm + quant_act_i8 with 1 chained op",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cMtpArHeadI8NrankN3072), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_mtp_ar_nrank_add2_rmsnorm_quant_i8, nullptr,
      nullptr, nullptr, r4d_shape_nemo_mtp_ar_add2_rmsnorm_quant_i8, nullptr, nullptr, 0 },
    /* Nano-95B N-rank WHT6 coded prefill wide-residual collectives (unchained, overlap=0/1). */
    { "nemo_ar_wres_write_read_wht6_nrank_n3072_i8g256", "ar_wres_write_read_wht6_had_quant_i8g", "ar",
      "TP4/TP8 WHT6 coded P2P AR + wide-residual write + 1-port read/RMSNorm/FWHT128/i8 g=256 (n=3072)",
      "world_size in {4,8}, M >= 1, n=3072, streams 1..8, group=256, bf16",
      "Row-partitioned 2-shot WHT64 6-bit coded exchange + NT S streaming",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadWht6NrankN3072_256), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read_wht6_nrank_n3072_i8g128", "ar_wres_write_read_wht6_had_quant_i8g", "ar",
      "TP4/TP8 WHT6 coded P2P AR + wide-residual write + 1-port read/RMSNorm/FWHT128/i8 g=128 (n=3072)",
      "world_size in {4,8}, M >= 1, n=3072, streams 1..8, group=128, bf16",
      "Row-partitioned 2-shot WHT64 6-bit coded exchange + NT S streaming",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadWht6NrankN3072_128), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read2_wht6_nrank_n3072_i8g256", "ar_wres_write_read2_wht6_had_quant_i8g", "ar",
      "TP4/TP8 WHT6 coded P2P AR + wide-residual write + 2-port read/RMSNorm/FWHT128/i8 g=256 (n=3072)",
      "world_size in {4,8}, M >= 1, n=3072, streams 1..8, group=256, bf16",
      "Row-partitioned 2-shot WHT64 6-bit coded exchange + dual-port norm and quant",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadWht6NrankN3072_256), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read2_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read2_wht6_nrank_n3072_i8g128", "ar_wres_write_read2_wht6_had_quant_i8g", "ar",
      "TP4/TP8 WHT6 coded P2P AR + wide-residual write + 2-port read/RMSNorm/FWHT128/i8 g=128 (n=3072)",
      "world_size in {4,8}, M >= 1, n=3072, streams 1..8, group=128, bf16",
      "Row-partitioned 2-shot WHT64 6-bit coded exchange + dual-port norm and quant",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadWht6NrankN3072_128), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read2_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_readout_wht6_nrank_n3072_rmsnorm", "ar_wres_write_readout_wht6_rmsnorm", "ar",
      "TP4/TP8 WHT6 coded P2P AR + wide-residual write + WideReadout + final RMSNorm (n=3072)",
      "world_size in {4,8}, M >= 1, n=3072, streams 1..8, bf16",
      "Row-partitioned 2-shot WHT64 6-bit coded exchange + final RMSNorm",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArWresWriteReadoutWht6NrankN3072), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_readout_wht6_rmsnorm, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_readout_rmsnorm, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read_wht6_nrank_n3072_i8g256_ov", "ar_wres_write_read_wht6_had_quant_i8g", "ar",
      "CU-capped overlap=1 TP4/TP8 WHT6 P2P AR + wres_write + 1-port read/i8 g=256 (n=3072)",
      "world_size in {4,8}, M >= 1, n=3072, streams 1..8, group=256, overlap=1, bf16",
      "8-block CU-capped 2-shot WHT64 coded exchange safe for concurrent lane-0 MoE/GEMM overlap",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArWresWriteReadWht6NrankN3072_256Ov), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read_wht6_nrank_n3072_i8g128_ov", "ar_wres_write_read_wht6_had_quant_i8g", "ar",
      "CU-capped overlap=1 TP4/TP8 WHT6 P2P AR + wres_write + 1-port read/i8 g=128 (n=3072)",
      "world_size in {4,8}, M >= 1, n=3072, streams 1..8, group=128, overlap=1, bf16",
      "8-block CU-capped 2-shot WHT64 coded exchange safe for concurrent lane-0 MoE/GEMM overlap",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArWresWriteReadWht6NrankN3072_128Ov), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read2_wht6_nrank_n3072_i8g256_ov", "ar_wres_write_read2_wht6_had_quant_i8g", "ar",
      "CU-capped overlap=1 TP4/TP8 WHT6 P2P AR + wres_write + 2-port read/i8 g=256 (n=3072)",
      "world_size in {4,8}, M >= 1, n=3072, streams 1..8, group=256, overlap=1, bf16",
      "8-block CU-capped 2-shot WHT64 coded exchange + dual-port norm and quant",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArWresWriteReadWht6NrankN3072_256Ov), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read2_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_read2_wht6_nrank_n3072_i8g128_ov", "ar_wres_write_read2_wht6_had_quant_i8g", "ar",
      "CU-capped overlap=1 TP4/TP8 WHT6 P2P AR + wres_write + 2-port read/i8 g=128 (n=3072)",
      "world_size in {4,8}, M >= 1, n=3072, streams 1..8, group=128, overlap=1, bf16",
      "8-block CU-capped 2-shot WHT64 coded exchange + dual-port norm and quant",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArWresWriteReadWht6NrankN3072_128Ov), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_read2_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_read2_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_wres_write_readout_wht6_nrank_n3072_rmsnorm_ov", "ar_wres_write_readout_wht6_rmsnorm", "ar",
      "CU-capped overlap=1 TP4/TP8 WHT6 P2P AR + wres_write + WideReadout RMSNorm (n=3072)",
      "world_size in {4,8}, M >= 1, n=3072, streams 1..8, overlap=1, bf16",
      "8-block CU-capped 2-shot WHT64 coded exchange + final RMSNorm",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArWresWriteReadoutWht6NrankN3072Ov), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_wres_write_readout_wht6_rmsnorm, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_wres_write_readout_rmsnorm, nullptr, nullptr, 0 },
    /* Nano-95B TP4/TP8 fused ar_rmsnorm_had_quant_i8g (n=768, wire=0/6, overlap=0/1, chained). */
    { "nemo_ar_rmsnorm_had_quant_i8g_nrank_n768", "ar_rmsnorm_had_quant_i8g", "ar",
      "TP4/TP8 exact-wire P2P AR + RMSNorm(n=768) + FWHT128 + per-128/256 int8 quant",
      "world_size in {4,8}, M 1..65535, n=768, group in {128,256}, wire=0, bf16",
      "Chained 3-wave/block TP4/TP8 exact AR + norm + FWHT128 + i8g with early link release",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArRmsNormHadQuantNrankN768W0), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_rmsnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_rmsnorm_had_quant_i8g_nrank_n768_ov", "ar_rmsnorm_had_quant_i8g", "ar",
      "CU-capped overlap=1 TP4/TP8 exact-wire P2P AR + RMSNorm(n=768) + FWHT128 + i8g",
      "world_size in {4,8}, M 1..65535, n=768, group in {128,256}, wire=0, overlap=1, bf16",
      "8-block CU-capped TP4/TP8 exact AR + norm + FWHT128 + i8g safe for prefill overlap",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArRmsNormHadQuantNrankN768W0Ov), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_rmsnorm_had_quant_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_rmsnorm_had_quant_i8g_wht6_nrank_n768", "ar_rmsnorm_had_quant_i8g", "ar",
      "TP4/TP8 WHT6 coded P2P AR + RMSNorm(n=768) + FWHT128 + per-128/256 int8 quant",
      "world_size in {4,8}, M 1..65535, n=768, group in {128,256}, wire=6, bf16",
      "Chained 3-wave/block 2-shot WHT64 coded TP4/TP8 AR + norm + FWHT128 + i8g",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK,
      ROW(cArRmsNormHadQuantNrankN768W6), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_rmsnorm_had_quant_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
    { "nemo_ar_rmsnorm_had_quant_i8g_wht6_nrank_n768_ov", "ar_rmsnorm_had_quant_i8g", "ar",
      "CU-capped overlap=1 TP4/TP8 WHT6 coded P2P AR + RMSNorm(n=768) + FWHT128 + i8g",
      "world_size in {4,8}, M 1..65535, n=768, group in {128,256}, wire=6, overlap=1, bf16",
      "8-block CU-capped 2-shot WHT64 coded TP4/TP8 AR + norm + FWHT128 + i8g safe for prefill overlap",
      RAD_DOMAIN_DEVICE, R4D_PRIO_NEMOCHONK + 1,
      ROW(cArRmsNormHadQuantNrankN768W6Ov), NOTUNE,
      r4d_rad_nemo_ar_nrank_init, r4d_rad_nemo_ar_nrank_fini,
      r4d_rad_nemo_ar_nrank_rmsnorm_had_quant_wht6_i8g, nullptr,
      nullptr, nullptr, r4d_shape_nemo_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, 0 },
};

/* Dispatch log globals referenced by r4d_emit.h. */
const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_cap = 0;
int          r4d_dispatch_n   = 0;

/* ==================================================================================== exports */

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr4d_nemochonk",
    "0.1.0",
    "RDNA4 NemoChonk prefill and fused decode kernel library",
    KTQ_NEMO_BUILD_TARGET,
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }

extern "C" int r4d_nemochonk_check_kfd_topology(const char* root) {
#ifdef _WIN32
    /* Brilliance: Windows has no KFD sysfs topology; the loader's gfx12 target check stands. */
    (void)root;
    return RAD_OK;
#else
    if (!root || !*root) return RAD_OK;
    DIR* d = opendir(root);
    if (!d) return RAD_OK;
    int card = 0, gfx12 = 0;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        char path[512];
        const int n = std::snprintf(path, sizeof path, "%s/%s/properties", root, e->d_name);
        if (n <= 0 || (size_t)n >= sizeof path) continue;
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        char line[512];
        while (std::fgets(line, sizeof line, f) != nullptr) {
            char key[64];
            unsigned long long v = 0;
            if (std::sscanf(line, "%63s %llu", key, &v) != 2) continue;
            if (std::strcmp(key, "gfx_target_version") != 0 || v == 0) continue;
            card = 1;
            if (v >= 120000ull && v < 130000ull) gfx12 = 1;
        }
        std::fclose(f);
    }
    closedir(d);
    if (card && !gfx12) {
        std::fprintf(stderr,
                     "libr4d_nemochonk: requires AMD RDNA4 (gfx12xx); refusing to load\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
#endif
}

extern "C" int rad_plugin_open(void) {
    return r4d_nemochonk_check_kfd_topology("/sys/class/kfd/kfd/topology/nodes");
}

extern "C" int rad_kernel_schema_count(void) {
    return (int)(sizeof(kSchemas) / sizeof(kSchemas[0]));
}

extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    if (i < 0 || i >= rad_kernel_schema_count()) return nullptr;
    /* Brilliance: an op the installed SDK defines (gemm_nt_f32, layernorm, ar_wres_write and the
     * two relu2 ops) takes the SDK's schema, Brilliance's extensions included, so the loader's
     * positional comparison with stock never refuses this library. */
    if (const RadOpSchema* stock = rad_op_schema_find(kSchemas[i].op)) return stock;
    return &kSchemas[i];
}

/* ================================================================================= host twins */

namespace {

struct HostTwin {
    RadKernelInfo              info;
    std::string                name, computes, shape;
    std::vector<RadConstraint> c;
};

RadInitFn host_init_for(RadInitFn f) {
    if (f == r4d_rad_nemo_ar_wres_write_init) return r4d_rad_nemo_ar_wres_write_host_init;
    if (f == r4d_rad_nemo_ar_nrank_init) return r4d_rad_nemo_ar_nrank_host_init;
    return nullptr;
}

std::string replaced(std::string s, const char* from, const char* to) {
    const size_t at = s.find(from);
    if (at != std::string::npos) s.replace(at, std::strlen(from), to);
    return s;
}

const std::vector<HostTwin>& host_twins() {
    static const std::vector<HostTwin> v = [] {
        std::vector<HostTwin> t;
        for (const RadKernelInfo& k : kKernels) {
            const RadInitFn init = host_init_for(k.init);
            if (!init) continue;
            HostTwin h;
            h.c.assign(k.constraints, k.constraints + k.n_constraints);
            int p2p = 0;
            for (RadConstraint& c : h.c) {
                if (!std::strcmp(c.key, RAD_FACT_P2P) && c.op == RAD_C_EQ && c.ival == 1) {
                    c.ival = 0;
                    ++p2p;
                }
            }
            if (p2p != 1) continue;
            h.info = k;
            h.info.init = init;
            h.name = std::string(k.name) + "_host";
            h.computes = k.computes;
            if (h.computes.find("P2P") != std::string::npos)
                h.computes = replaced(h.computes, "P2P", "host-mailbox");
            else
                h.computes += ", exchanged through a pinned host-memory mailbox";
            h.shape = std::string(k.shape) + ", no peer access needed";
            t.push_back(std::move(h));
        }
        for (HostTwin& h : t) {
            h.info.name          = h.name.c_str();
            h.info.computes      = h.computes.c_str();
            h.info.shape         = h.shape.c_str();
            h.info.constraints   = h.c.data();
            h.info.n_constraints = (int)h.c.size();
        }
        return t;
    }();
    return v;
}

}  /* namespace */

static bool env_on(const char* name) {
    const char* e = std::getenv(name);
    return !(e && e[0] == '0' && !e[1]);
}

static bool env_opt_in(const char* name) {
    const char* e = std::getenv(name);
    return e && e[0] == '1' && !e[1];
}

static bool is_unchained_prefill(const RadKernelInfo* k) {
    if (!k) return false;
    return k->launch == r4d_rad_nemo_gemm_nt_f32_wmma ||
           k->launch == r4d_rad_nemo_mqa_sparse_pair_h256 ||
           k->launch == r4d_rad_nemo_gdp_chunk ||
           k->launch == r4d_rad_nemo_dsa_token_score_h4 ||
           k->launch == r4d_rad_nemo_dsa_token_score_h8 ||
           k->launch == r4d_rad_nemo_ar_wres_write_read_wht6_i8g ||
           k->launch == r4d_rad_nemo_ar_wres_write_read2_wht6_i8g ||
           k->launch == r4d_rad_nemo_ar_wres_write_readout_wht6_rmsnorm ||
           k->launch == r4d_rad_nemo_ar_nrank_wres_write_read_wht6_i8g ||
           k->launch == r4d_rad_nemo_ar_nrank_wres_write_read2_wht6_i8g ||
           k->launch == r4d_rad_nemo_ar_nrank_wres_write_readout_wht6_rmsnorm;
}

static const std::vector<const RadKernelInfo*>& active_kernels() {
    static const std::vector<const RadKernelInfo*> v = [] {
        const bool en_kpar2    = env_on("RADIANCE_NEMO_I8KPAR2");
        const bool en_ext      = env_on("RADIANCE_NEMO_I8KPAR2_EXT");
        const bool en_iq8r     = env_opt_in("RADIANCE_NEMO_I8KPAR2_IQ8R");
        const bool en_relu2    = env_on("RADIANCE_NEMO_RELU2_I8G");
        const bool en_mqa_oq   = env_on("RADIANCE_NEMO_MQA_PAIR_OQ");
        const bool en_dsa_fast = env_on("RADIANCE_NEMO_DSA_SCORE_FAST");
        std::vector<const RadKernelInfo*> out;
        out.reserve((sizeof(kKernels) / sizeof(kKernels[0])) + host_twins().size());
        for (const RadKernelInfo& k : kKernels) {
            if (k.launch == r4d_rad_nemo_gemm_i8a8_kpar2) {
                if (!en_kpar2) continue;
                if (!en_ext && std::strncmp(k.name, "nemo_gemm_i8a8_kpar2_ext_", 25) == 0) continue;
                if (!en_iq8r && std::strncmp(k.name, "nemo_gemm_i8a8_kpar2_iq8r_", 26) == 0) continue;
            }
            if (!en_relu2 && k.launch == r4d_rad_nemo_gemm_i8a8_relu2_had_i8g) continue;
            if (!en_mqa_oq && std::strcmp(k.op, "mqa_attn_sparse") == 0) continue;
            if (!en_dsa_fast &&
                (k.launch == r4d_rad_nemo_dsa_token_score_h4 ||
                 k.launch == r4d_rad_nemo_dsa_token_score_h8))
                continue;
            out.push_back(&k);
        }
        for (const HostTwin& h : host_twins()) out.push_back(&h.info);
        return out;
    }();
    return v;
}

extern "C" int rad_kernel_count(void) {
    return (int)active_kernels().size();
}

extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    const auto& v = active_kernels();
    if (i < 0 || (size_t)i >= v.size()) return nullptr;
    return v[(size_t)i];
}

static bool is_overlap_collective(const RadKernelInfo* k) {
    if (!k || !k->constraints) return false;
    for (int j = 0; j < k->n_constraints; ++j) {
        if (k->constraints[j].key &&
            std::strcmp(k->constraints[j].key, "overlap") == 0 &&
            k->constraints[j].op == RAD_C_EQ &&
            k->constraints[j].ival == 1)
            return true;
    }
    return false;
}

extern "C" int rad_kernel_collective(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    if (k->init != r4d_rad_nemo_ar_wres_write_init &&
        k->init != r4d_rad_nemo_ar_wres_write_host_init &&
        k->init != r4d_rad_nemo_ar_nrank_init &&
        k->init != r4d_rad_nemo_ar_nrank_host_init)
        return 0;
    /* Return 2 only for launches whose device kernel calls link_landed on every P2P path
     * after its final handshake and returns RAD_LINK_ENDED when early != 0 (ABI 52). */
    static const RadLaunchFn kReleasing[] = {
        r4d_rad_nemo_ar_wres_write_read_i8g,
        r4d_rad_nemo_ar_wres_write_read2_i8g,
        r4d_rad_nemo_ar_wres_write_readout_rmsnorm,
        r4d_rad_nemo_ar_moe_gather_rmsnorm_had_quant_i8g,
        r4d_rad_nemo_ar_wres_write_read_moe_gather_i8g,
        r4d_rad_nemo_ar_rmsnorm_had_quant_i8g,
        r4d_rad_nemo_ar_wres_write_read_wht6_i8g,
        r4d_rad_nemo_ar_wres_write_read2_wht6_i8g,
        r4d_rad_nemo_ar_wres_write_readout_wht6_rmsnorm,
        r4d_rad_nemo_ar_rmsnorm_had_quant_wht6_i8g,
        r4d_rad_nemo_ar_nrank_wres_write_read_i8g,
        r4d_rad_nemo_ar_nrank_wres_write_read2_i8g,
        r4d_rad_nemo_ar_nrank_wres_write_readout_rmsnorm,
        r4d_rad_nemo_ar_nrank_moe_gather_rmsnorm_had_quant_i8g,
        r4d_rad_nemo_ar_nrank_wres_write_read_moe_gather_i8g,
        r4d_rad_nemo_ar_nrank_wres_write_read_wht6_i8g,
        r4d_rad_nemo_ar_nrank_wres_write_read2_wht6_i8g,
        r4d_rad_nemo_ar_nrank_wres_write_readout_wht6_rmsnorm,
        r4d_rad_nemo_ar_nrank_rmsnorm_had_quant_i8g,
        r4d_rad_nemo_ar_nrank_rmsnorm_had_quant_wht6_i8g,
    };
    for (RadLaunchFn f : kReleasing)
        if (k->launch == f) return 2;
    return 1;
}

extern "C" int rad_kernel_concurrent(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    /* Upstream: a collective is concurrent only in its lane-1 prefill-overlap form (overlap=1),
     * which owns its own mailbox instance. */
    if (rad_kernel_collective(i)) return is_overlap_collective(k) ? 1 : 0;
    /* Brilliance: any other row with an init owns per-instance state (the router's persistent
     * arrival counter, GDP and dense-prep scratch), so it is serialized. */
    return k->init ? 0 : 1;
}

extern "C" int rad_kernel_chain(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    return is_unchained_prefill(k) ? 0 : 2;
}
