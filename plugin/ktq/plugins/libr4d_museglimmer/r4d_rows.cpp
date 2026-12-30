// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_rows.cpp -- op schemas, kernel rows, and ABI 53 exports for libr4d_museglimmer.
 *
 * Pure host C++ (no <hip/hip_runtime.h>), so host claim tests and schema checks build without ROCm.
 * Exports 18 schemas (55 chained kernels: 49 base + 6 _host) on RDNA 4 (gfx1201):
 *   - muse_rope_table:             per-step [M, 128] f32 RoPE cos/sin table (1 launch/step)
 *   - muse_qk_norm_rope_kv:        wave-packed weightless Q/K RMSNorm + NeoX RoPE + KV store
 *   - muse_sigmoid_mul:            vectorized sigmoid(gate) * attn_out (BF16)
 *   - muse_post_norm_add:          register-staged vectorized post-norm(1e-8) + residual add
 *   - muse_sandwich_norm:          register-staged vectorized post-norm + add + next pre-norm
 *   - muse_sandwich_norm_rot:      sandwich norm + multi-plane suh FWHT128 rotation -> aq_f16
 *   - muse_attn_paged_gate:        chained split-KV attention + fused sigmoid gate (gqa=16/8)
 *   - muse_attn_paged_gate_rot:    attn_paged_gate + suh FWHT128 rotation -> aq_f16
 *   - muse_attn_paged_gate_tree:   chained split-KV tree verify attention + fused sigmoid gate
 *   - muse_attn_paged_gate_tree_rot: tree verify + fused sigmoid gate + suh FWHT128 -> aq_f16
 *   - attn_paged_qrow_tree:        chained split-KV tree verify attention (stock ABI 53 schema)
 *   - attn_paged:                  chained split-KV + WMMA causal (gqa=16/8) and bidir (gqa=16/8/4)
 *   - muse_ar_post_norm_add:       TP2/TP4 collective AR + post-norm + residual add (P2P + _host)
 *   - muse_ar_sandwich_norm:       TP2/TP4 collective AR + post-norm + add + pre-norm (P2P + _host)
 *   - muse_ar_sandwich_norm_rot:   TP2/TP4 collective AR + sandwich norm + suh FWHT128 (P2P + _host)
 *   - logit_softcap:               chained float4 vectorized final-logit softcap (stock ABI 53)
 *   - muse_logits_gemm_softcap:    single-pass WMMA BF16 lm_head + in-register f32 softcap
 *   - logit_rerank:                chained BF16 DFlash-2 candidate rescoring (stock ABI 53)
 */

#include "r4d_plugin.h"
#include "rad_abi_layout.h"

#ifndef _WIN32
#include <dirent.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define ROW(a) (a), (int)(sizeof(a) / sizeof((a)[0]))
#define SCHEMA(op, p, o, doc) { (op), ROW(p), ROW(o), (doc) }
#define NOTUNE nullptr, 0, nullptr

#define P_INT(k)  { (k), RAD_P_INT, RAD_REQUIRED, 0 }
#define P_INTO(k) { (k), RAD_P_INT, RAD_OPTIONAL, 0 }
#define P_INTD(k) { (k), RAD_P_INT, RAD_DERIVED,  0 }
#define P_F64(k)  { (k), RAD_P_F64, RAD_REQUIRED, 0 }
#define P_F64O(k) { (k), RAD_P_F64, RAD_OPTIONAL, 0 }
#define P_STR(k)  { (k), RAD_P_STR, RAD_REQUIRED, 0 }

#define C_GE(k, v)  { (k), RAD_C_GE,  (long long)(v), nullptr }
#define C_LE(k, v)  { (k), RAD_C_LE,  (long long)(v), nullptr }
#define C_EQ(k, v)  { (k), RAD_C_EQ,  (long long)(v), nullptr }
#define C_DIV(k, v) { (k), RAD_C_DIV, (long long)(v), nullptr }
#define C_IN(k, s)  { (k), RAD_C_IN,  0, (s) }
#define C_P2P       C_EQ(RAD_FACT_P2P, 1)

/* ==================================================================================== schemas */

static const RadParamSpec pMuseRopeTable[] = {
    P_INT("M"),
    P_INT("head_dim"),
    P_F64O("theta"),
    P_F64O("scale"),
    P_F64O("yarn_factor"),
    P_F64O("yarn_low"),
    P_F64O("yarn_high"),
    P_F64O("yarn_magnitude"),
};
static const RadOperandSpec oMuseRopeTable[] = {
    { "positions", RAD_OPD_IN,  0 },
    { "cos_sin",   RAD_OPD_OUT, 0 },
};

static const RadParamSpec pMuseQkNormRopeKv[] = {
    P_INT("M"),
    P_INT("head_dim"),
    P_INT("n_head"),
    P_INT("n_head_kv"),
    P_INT("block_size"),
    P_F64("eps"),
    P_F64("q_mult"),
    P_INT("rotary_dim"),
    P_STR("kv_dtype"),
    P_F64O("theta"),
    P_F64O("scale"),
    P_F64O("yarn_factor"),
    P_F64O("yarn_low"),
    P_F64O("yarn_high"),
    P_F64O("yarn_magnitude"),
    P_F64O("k_scale"),
    P_F64O("v_scale"),
};
static const RadOperandSpec oMuseQkNormRopeKv[] = {
    { "q",            RAD_OPD_INOUT, 0 },
    { "k",            RAD_OPD_INOUT, 0 },
    { "v",            RAD_OPD_IN,    0 },
    { "positions",    RAD_OPD_IN,    1 },
    { "slot_mapping", RAD_OPD_IN,    0 },
    { "kv_cache",     RAD_OPD_INOUT, 0 },
    { "cos_sin",      RAD_OPD_IN,    1 },
};

static const RadParamSpec pMuseSigmoidMul[] = {
    P_INT("M"),
    P_INT("n"),
    P_STR("dtype"),
};
static const RadOperandSpec oMuseSigmoidMul[] = {
    { "a", RAD_OPD_IN,  0 },
    { "g", RAD_OPD_IN,  0 },
    { "y", RAD_OPD_OUT, 0 },
};

static const RadParamSpec pMusePostNormAdd[] = {
    P_INT("M"),
    P_INT("n"),
    P_F64("eps"),
    P_F64("wadd"),
    P_STR("dtype"),
};
static const RadOperandSpec oMusePostNormAdd[] = {
    { "x",      RAD_OPD_INOUT,  0 },
    { "branch", RAD_OPD_IN,     0 },
    { "w_post", RAD_OPD_WEIGHT, 0 },
};

static const RadParamSpec pMuseSandwichNorm[] = {
    P_INT("M"),
    P_INT("n"),
    P_F64("post_eps"),
    P_F64("pre_eps"),
    P_F64("wadd"),
    P_STR("dtype"),
};
static const RadOperandSpec oMuseSandwichNorm[] = {
    { "x",      RAD_OPD_INOUT,  0 },
    { "branch", RAD_OPD_IN,     0 },
    { "w_post", RAD_OPD_WEIGHT, 0 },
    { "w_pre",  RAD_OPD_WEIGHT, 0 },
    { "h_out",  RAD_OPD_OUT,    0 },
};

/* Matches stock ABI 53 abi/rad_op_schemas.h attn_paged params verbatim (zero schema disagreements). */
static const RadParamSpec pAttnPaged[] = {
    P_INT("q_len"),
    P_INT("head_dim"),
    P_INT("gqa"),
    P_INTD("block_size"),
    P_INT("causal"),
    P_INT("window"),
    P_STR("q_dtype"),
    P_STR("kv_dtype"),
    P_F64O("scale"),
    P_INTO("max_ctx"),
    P_INTO("n_head"),
    P_INTO("max_seqs"),
    P_INTO("prefill_fp8"),
};
static const RadOperandSpec oMuseAttnGate[] = {
    { "q",           RAD_OPD_IN,  0 },
    { "kv_cache",    RAD_OPD_IN,  0 },
    { "block_table", RAD_OPD_IN,  0 },
    { "seqused",     RAD_OPD_IN,  0 },
    { "k_descale",   RAD_OPD_IN,  1 },
    { "v_descale",   RAD_OPD_IN,  1 },
    { "cu_seqlens",  RAD_OPD_IN,  1 },
    { "gate",        RAD_OPD_IN,  0 },
    { "out",         RAD_OPD_OUT, 0 },
};
static const RadOperandSpec oMuseAttnGateRot[] = {
    { "q",           RAD_OPD_IN,     0 },
    { "kv_cache",    RAD_OPD_IN,     0 },
    { "block_table", RAD_OPD_IN,     0 },
    { "seqused",     RAD_OPD_IN,     0 },
    { "k_descale",   RAD_OPD_IN,     1 },
    { "v_descale",   RAD_OPD_IN,     1 },
    { "cu_seqlens",  RAD_OPD_IN,     1 },
    { "gate",        RAD_OPD_IN,     0 },
    { "out",         RAD_OPD_OUT,    0 },
    { "suh",         RAD_OPD_WEIGHT, 0 },
};
static const RadOperandSpec oMuseAttnGateTree[] = {
    { "q",           RAD_OPD_IN,  0 },
    { "kv_cache",    RAD_OPD_IN,  0 },
    { "block_table", RAD_OPD_IN,  0 },
    { "seqused",     RAD_OPD_IN,  0 },
    { "k_descale",   RAD_OPD_IN,  1 },
    { "v_descale",   RAD_OPD_IN,  1 },
    { "cu_seqlens",  RAD_OPD_IN,  1 },
    { "gate",        RAD_OPD_IN,  0 },
    { "out",         RAD_OPD_OUT, 0 },
    { "spec_parent", RAD_OPD_IN,  0 },
};
static const RadOperandSpec oMuseAttnGateTreeRot[] = {
    { "q",           RAD_OPD_IN,     0 },
    { "kv_cache",    RAD_OPD_IN,     0 },
    { "block_table", RAD_OPD_IN,     0 },
    { "seqused",     RAD_OPD_IN,     0 },
    { "k_descale",   RAD_OPD_IN,     1 },
    { "v_descale",   RAD_OPD_IN,     1 },
    { "cu_seqlens",  RAD_OPD_IN,     1 },
    { "gate",        RAD_OPD_IN,     0 },
    { "out",         RAD_OPD_OUT,    0 },
    { "spec_parent", RAD_OPD_IN,     0 },
    { "suh",         RAD_OPD_WEIGHT, 0 },
};
/* Matches stock ABI 53 abi/rad_op_schemas.h attn_paged_qrow_tree operands verbatim. */
static const RadOperandSpec oAttnQrowTree[] = {
    { "q",           RAD_OPD_IN,  0 },
    { "kv_cache",    RAD_OPD_IN,  0 },
    { "block_table", RAD_OPD_IN,  0 },
    { "seqused",     RAD_OPD_IN,  0 },
    { "k_descale",   RAD_OPD_IN,  1 },
    { "v_descale",   RAD_OPD_IN,  1 },
    { "cu_seqlens",  RAD_OPD_IN,  1 },
    { "out",         RAD_OPD_OUT, 0 },
    { "spec_parent", RAD_OPD_IN,  0 },
};
/* Matches stock ABI 53 abi/rad_op_schemas.h attn_paged operands verbatim. */
static const RadOperandSpec oAttnPaged[] = {
    { "q",           RAD_OPD_IN,  0 },
    { "kv_cache",    RAD_OPD_IN,  0 },
    { "block_table", RAD_OPD_IN,  0 },
    { "seqused",     RAD_OPD_IN,  0 },
    { "k_descale",   RAD_OPD_IN,  1 },
    { "v_descale",   RAD_OPD_IN,  1 },
    { "cu_seqlens",  RAD_OPD_IN,  1 },
    { "out",         RAD_OPD_OUT, 0 },
};

static const RadParamSpec pMuseArPostNormAdd[] = {
    P_INT("world_size"),
    P_INT("M"),
    P_INT("n"),
    P_F64("post_eps"),
    P_F64("wadd"),
    P_STR("dtype"),
    P_INTO("exact"),
    P_INTO("min_bytes"),
};
static const RadOperandSpec oMuseArPostNormAdd[] = {
    { "x",      RAD_OPD_INOUT,  0 },
    { "branch", RAD_OPD_IN,     0 },
    { "w_post", RAD_OPD_WEIGHT, 0 },
};

static const RadParamSpec pMuseArSandwichNorm[] = {
    P_INT("world_size"),
    P_INT("M"),
    P_INT("n"),
    P_F64("post_eps"),
    P_F64("pre_eps"),
    P_F64("wadd"),
    P_STR("dtype"),
    P_INTO("exact"),
    P_INTO("min_bytes"),
};
static const RadOperandSpec oMuseArSandwichNorm[] = {
    { "x",      RAD_OPD_INOUT,  0 },
    { "branch", RAD_OPD_IN,     0 },
    { "w_post", RAD_OPD_WEIGHT, 0 },
    { "w_pre",  RAD_OPD_WEIGHT, 0 },
    { "h_out",  RAD_OPD_OUT,    0 },
    { "pf_w",   RAD_OPD_WEIGHT, 1 },  /* Wave 17: optional next-GEMM weight, hop-1 warm */
};

static const RadParamSpec pMuseSandwichNormRot[] = {
    P_INT("M"),
    P_INT("n"),
    P_INT("planes"),
    P_F64("post_eps"),
    P_F64("pre_eps"),
    P_F64("wadd"),
    P_STR("dtype"),
};

static const RadParamSpec pMuseArSandwichNormRot[] = {
    P_INT("world_size"),
    P_INT("M"),
    P_INT("n"),
    P_INT("planes"),
    P_F64("post_eps"),
    P_F64("pre_eps"),
    P_F64("wadd"),
    P_STR("dtype"),
    P_INTO("exact"),
    P_INTO("min_bytes"),
};
static const RadOperandSpec oMuseArSandwichNormRot[] = {
    { "x",      RAD_OPD_INOUT,  0 },
    { "branch", RAD_OPD_IN,     0 },
    { "w_post", RAD_OPD_WEIGHT, 0 },
    { "w_pre",  RAD_OPD_WEIGHT, 0 },
    { "s0",     RAD_OPD_WEIGHT, 0 },
    { "s1",     RAD_OPD_WEIGHT, 0 },
    { "s2",     RAD_OPD_WEIGHT, 0 },
    { "s3",     RAD_OPD_WEIGHT, 0 },
    { "aq_out", RAD_OPD_OUT,    0 },
    { "h_out",  RAD_OPD_OUT,    1 },
    { "pf_w",   RAD_OPD_WEIGHT, 1 },  /* Wave 17: optional next-GEMM weight, hop-1 warm */
};

/* Matches stock ABI 53 abi/rad_op_schemas.h logit_softcap schema verbatim. */
static const RadParamSpec pLogitSoftcap[] = {
    P_INT("M"),
    P_INT("n"),
    P_F64("cap"),
    P_STR("dtype"),
};
static const RadOperandSpec oLogitSoftcap[] = {
    { "x", RAD_OPD_IN,  0 },
    { "y", RAD_OPD_OUT, 0 },
};

static const RadParamSpec pMuseLogitsGemmSoftcap[] = {
    P_INT("M"),
    P_INT("n_vocab"),
    P_INT("n_embd"),
    P_F64("cap"),
    P_STR("dtype"),
};
static const RadOperandSpec oMuseLogitsGemmSoftcap[] = {
    { "x", RAD_OPD_IN,     0 },
    { "w", RAD_OPD_WEIGHT, 0 },
    { "y", RAD_OPD_OUT,    0 },
};

/* Matches stock ABI 53 abi/rad_op_schemas.h logit_rerank schema verbatim. */
static const RadParamSpec pLogitRerank[] = {
    P_INT("M"),
    P_INT("R"),
    P_INT("n_vocab"),
    P_INT("n_embd"),
    P_INTO("vocab_off"),
    P_STR("dtype"),
};
static const RadOperandSpec oLogitRerank[] = {
    { "x",      RAD_OPD_IN,     0 },
    { "head",   RAD_OPD_WEIGHT, 0 },
    { "idx_in", RAD_OPD_IN,     0 },
    { "idx",    RAD_OPD_OUT,    0 },
    { "val",    RAD_OPD_OUT,    0 },
    { "pairs",  RAD_OPD_OUT,    1 },
};

static const RadOpSchema kSchemas[] = {
    SCHEMA("muse_rope_table", pMuseRopeTable, oMuseRopeTable,
           "Precomputes [M, 128] f32 NeoX RoPE [cos_0..63, sin_0..63] per token row once per step "
           "(with optional YaRN) for sharing across all Muse Glimmer sliding layers."),
    SCHEMA("muse_qk_norm_rope_kv", pMuseQkNormRopeKv, oMuseQkNormRopeKv,
           "Wave-packed weightless Q/K RMSNorm (q_mult=3.87) + optional NeoX RoPE (using optional "
           "precomputed cos_sin table or positions) + paged KV cache store (bf16, i8, or f8e4m3)."),
    SCHEMA("muse_sigmoid_mul", pMuseSigmoidMul, oMuseSigmoidMul,
           "Chained vectorized y = bf16(a * bf16(sigmoid(g))) for Muse Glimmer gated attention."),
    SCHEMA("muse_post_norm_add", pMusePostNormAdd, oMusePostNormAdd,
           "Chained vectorized post-RMSNorm + residual add x = bf16(x + bf16(rmsnorm(branch)))."),
    SCHEMA("muse_sandwich_norm", pMuseSandwichNorm, oMuseSandwichNorm,
           "Chained vectorized Gemma-2 sandwich junction: post-RMSNorm(post_eps) + residual add + "
           "next pre-RMSNorm(pre_eps) in one launch (h_out may alias branch)."),
    SCHEMA("muse_sandwich_norm_rot", pMuseSandwichNormRot, oMuseArSandwichNormRot,
           "Chained vectorized Gemma-2 sandwich junction fused with multi-plane suh FWHT128 "
           "rotation -> aq_f16 (and optional BF16 h_out) for local TP1 and prefill junctions."),
    SCHEMA("muse_attn_paged_gate", pAttnPaged, oMuseAttnGate,
           "Chained split-KV paged causal attention (head_dim=128, gqa=16/8, bf16/i8 KV) fused "
           "with bf16(attn_out * bf16(sigmoid(gate))) output epilogue."),
    SCHEMA("muse_attn_paged_gate_rot", pAttnPaged, oMuseAttnGateRot,
           "Chained split-KV paged causal attention fused with sigmoid gate + suh + FWHT128 "
           "rotation writing aq_f16 directly for ktqi_dense o_proj."),
    SCHEMA("muse_attn_paged_gate_tree", pAttnPaged, oMuseAttnGateTree,
           "Chained split-KV paged tree-verify attention (spec_parent ancestor mask) fused with "
           "bf16(attn_out * bf16(sigmoid(gate))) output epilogue."),
    SCHEMA("muse_attn_paged_gate_tree_rot", pAttnPaged, oMuseAttnGateTreeRot,
           "Chained split-KV paged tree-verify attention fused with sigmoid gate + suh + FWHT128 "
           "rotation writing aq_f16 directly for ktqi_dense o_proj."),
    SCHEMA("attn_paged_qrow_tree", pAttnPaged, oAttnQrowTree,
           "attn_paged_qrow over a tree verify (rad_drafter_tree): spec_parent is -2 for an "
           "ordinary causal row, else the row's parent index within its sequence's rows."),
    SCHEMA("attn_paged", pAttnPaged, oAttnPaged,
           "Paged attention over kv_cache[num_blocks, kv_heads, block_size, 2*head_dim] with "
           "f32 online softmax, causal and sliding-window masking."),
    SCHEMA("muse_ar_post_norm_add", pMuseArPostNormAdd, oMuseArPostNormAdd,
           "Chained TP2/TP4 collective all-reduce fused with centered post-RMSNorm(post_eps) + "
           "residual add into x."),
    SCHEMA("muse_ar_sandwich_norm", pMuseArSandwichNorm, oMuseArSandwichNorm,
           "Chained TP2/TP4 collective all-reduce fused with centered post-RMSNorm(post_eps) + "
           "residual add + next pre-RMSNorm(pre_eps) in one launch."),
    SCHEMA("muse_ar_sandwich_norm_rot", pMuseArSandwichNormRot, oMuseArSandwichNormRot,
           "Chained TP2/TP4 collective all-reduce fused with post-RMSNorm + residual add + "
           "next pre-RMSNorm + multi-plane suh FWHT128 rotation -> aq_f16 (and optional h_out)."),
    SCHEMA("logit_rerank", pLogitRerank, oLogitRerank,
           "Rescore R candidate ids per row against the full-precision head and re-sort on those "
           "values, breaking ties on the lower global id."),
    SCHEMA("logit_softcap", pLogitSoftcap, oLogitSoftcap,
           "y = cap * tanh(x / cap); the final-logit softcap."),
    SCHEMA("muse_logits_gemm_softcap", pMuseLogitsGemmSoftcap, oMuseLogitsGemmSoftcap,
           "Chained single-pass WMMA BF16 logits GEMM fused with in-register final-logit "
           "softcapping (y = cap * tanh((x @ w^T) / cap), or raw f32 logits when cap == 0)."),
};

/* ==================================================================================== kernels */

static const RadConstraint cMuseRopeTable[] = {
    C_GE("M", 1),
    C_EQ("head_dim", 128),
};

static const RadConstraint cMuseQkNormRopeKv[] = {
    C_GE("M", 1),
    C_EQ("head_dim", 128),
    C_GE("n_head", 1),
    C_GE("n_head_kv", 1),
    C_GE("block_size", 1),
    C_IN("kv_dtype", "bf16,i8,f8e4m3"),
};

static const RadConstraint cMuseSigmoidMul[] = {
    C_GE("M", 1),
    C_GE("n", 1),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cMusePostNormAdd[] = {
    C_GE("M", 1),
    C_GE("n", 1),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cMuseSandwichNorm[] = {
    C_GE("M", 1),
    C_GE("n", 1),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cMuseSandwichNormRot[] = {
    C_GE("M", 1),
    C_GE("n", 128),
    C_DIV("n", 128),
    C_GE("planes", 1),
    C_LE("planes", 4),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cMuseAttnGateGqa16Bf16[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 128), C_EQ("gqa", 16),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cMuseAttnGateGqa16I8[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 128), C_EQ("gqa", 16),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cMuseAttnGateGqa8Bf16[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 128), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cMuseAttnGateGqa8I8[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 128), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};

static const RadConstraint cMuseAttnGateRotGqa16Bf16[] = {
    C_GE("q_len", 1), C_LE("q_len", 128), C_EQ("head_dim", 128), C_EQ("gqa", 16),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cMuseAttnGateRotGqa16I8[] = {
    C_GE("q_len", 1), C_LE("q_len", 128), C_EQ("head_dim", 128), C_EQ("gqa", 16),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cMuseAttnGateRotGqa8Bf16[] = {
    C_GE("q_len", 1), C_LE("q_len", 128), C_EQ("head_dim", 128), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cMuseAttnGateRotGqa8I8[] = {
    C_GE("q_len", 1), C_LE("q_len", 128), C_EQ("head_dim", 128), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};

static const RadConstraint cMuseAttnTreeGqa16Bf16[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 128), C_EQ("gqa", 16),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cMuseAttnTreeGqa16I8[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 128), C_EQ("gqa", 16),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cMuseAttnTreeGqa8Bf16[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 128), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cMuseAttnTreeGqa8I8[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 128), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};

static const RadConstraint cMuseAttnPagedGqa16FullBf16[] = {
    C_GE("q_len", 17), C_LE("q_len", 32), C_EQ("head_dim", 128), C_EQ("gqa", 16),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_EQ("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cMuseAttnPagedGqa16FullI8[] = {
    C_GE("q_len", 17), C_LE("q_len", 32), C_EQ("head_dim", 128), C_EQ("gqa", 16),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_EQ("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cMuseAttnPagedGqa16WinBf16[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 128), C_EQ("gqa", 16),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cMuseAttnPagedGqa16WinI8[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 128), C_EQ("gqa", 16),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cMuseAttnPagedGqa8FullBf16[] = {
    C_GE("q_len", 17), C_LE("q_len", 32), C_EQ("head_dim", 128), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_EQ("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cMuseAttnPagedGqa8FullI8[] = {
    C_GE("q_len", 17), C_LE("q_len", 32), C_EQ("head_dim", 128), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_EQ("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cMuseAttnPagedGqa8WinBf16[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 128), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cMuseAttnPagedGqa8WinI8[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 128), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
/* DFlash-2 bidirectional (causal=0) block-diffusion drafter attention (gqa=16 TP1/TP2, gqa=8 TP4):
 * upgrades stock scalar attn_window_h128_gqa16 (and unchained M>64 c=5..8 launches) to chained
 * Split-KV + WMMA kWR=128 (4x less KV cache HBM bandwidth). */
static const RadConstraint cMuseAttnPagedGqa16BidirBf16[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 128), C_EQ("gqa", 16),
    C_EQ("block_size", 16), C_EQ("causal", 0), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cMuseAttnPagedGqa16BidirI8[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 128), C_EQ("gqa", 16),
    C_EQ("block_size", 16), C_EQ("causal", 0), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cMuseAttnPagedGqa8BidirBf16[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 128), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 0), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cMuseAttnPagedGqa8BidirI8[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 128), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 0), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cMuseAttnPagedGqa4BidirBf16[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 128), C_EQ("gqa", 4),
    C_EQ("block_size", 16), C_EQ("causal", 0), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cMuseAttnPagedGqa4BidirI8[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 128), C_EQ("gqa", 4),
    C_EQ("block_size", 16), C_EQ("causal", 0), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};

static const RadConstraint cMuseLogitSoftcapF32[] = {
    C_GE("M", 1),
    C_GE("n", 1),
    C_IN("dtype", "f32"),
};

static const RadConstraint cMuseLogitsGemmSoftcapBf16[] = {
    C_GE("M", 1),
    C_LE("M", 64),
    C_GE("n_vocab", 1),
    C_GE("n_embd", 16),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cMuseLogitRerankBf16[] = {
    C_GE("M", 1),
    C_GE("R", 1),
    C_LE("R", 32),
    C_GE("n_vocab", 1),
    C_GE("n_embd", 1),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cMuseArPostNormAdd[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 1),
    C_LE("M", 128),
    C_GE("n", 64),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cMuseArSandwichNorm[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 1),
    C_LE("M", 128),
    C_GE("n", 64),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cMuseArPostNormAdd4[] = {
    C_EQ("world_size", 4),
    C_P2P,
    C_GE("M", 1),
    C_LE("M", 128),
    C_GE("n", 64),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cMuseArSandwichNorm4[] = {
    C_EQ("world_size", 4),
    C_P2P,
    C_GE("M", 1),
    C_LE("M", 128),
    C_GE("n", 64),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cMuseArSandwichNormRot[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 1),
    C_LE("M", 128),
    C_GE("n", 128),
    C_DIV("n", 128),
    C_GE("planes", 1),
    C_LE("planes", 4),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cMuseArSandwichNormRot4[] = {
    C_EQ("world_size", 4),
    C_P2P,
    C_GE("M", 1),
    C_LE("M", 128),
    C_GE("n", 128),
    C_DIV("n", 128),
    C_GE("planes", 1),
    C_LE("planes", 4),
    C_IN("dtype", "bf16"),
};

static const RadKernelInfo kKernels[] = {
    /* 0 */
    { "muse_rope_table_h128", "muse_rope_table", "rope",
      "Chained per-step NeoX RoPE cos/sin table generator (head_dim=128)",
      "M >= 1, head_dim=128, i32 positions -> f32 [M, 128] cos/sin table",
      "Computes cos/sin once per step for all sliding layers (supports YaRN)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseRopeTable), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_rope_table, nullptr, nullptr, nullptr,
      r4d_shape_muse_rope_table, nullptr, nullptr, 0 },
    /* 1 */
    { "muse_qk_norm_rope_kv_h128", "muse_qk_norm_rope_kv", "attn",
      "Wave-packed chained weightless Q/K RMSNorm + NeoX RoPE + paged KV store (head_dim=128)",
      "head_dim=128, bf16 Q/K/V, bf16/i8/f8e4m3 KV cache, rotary_dim 0 or 128, optional cos_sin",
      "1 WG/row (8 waves, 1 wave/head), zero LDS/barriers on cos_sin or NoPE paths",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseQkNormRopeKv), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_qk_norm_rope_kv, nullptr, nullptr, nullptr,
      r4d_shape_muse_qk_norm_rope_kv, nullptr, nullptr, 0 },
    /* 2 */
    { "muse_sigmoid_mul_bf16", "muse_sigmoid_mul", "elem",
      "Chained vectorized sigmoid(gate) * attn_out (BF16)",
      "M >= 1, n >= 1, bf16",
      "Fast __expf vectorized fallback when fused attention gate is inactive",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseSigmoidMul), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_sigmoid_mul, nullptr, nullptr, nullptr,
      r4d_shape_muse_sigmoid_mul, nullptr, nullptr, 0 },
    /* 3 */
    { "muse_post_norm_add_bf16", "muse_post_norm_add", "norm",
      "Chained vectorized centered post-RMSNorm + residual add (BF16)",
      "M >= 1, n >= 1, bf16 x/branch, f32/bf16 gain",
      "Register-staged 128-bit single-read path for n <= 8192",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMusePostNormAdd), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_post_norm_add, nullptr, nullptr, nullptr,
      r4d_shape_muse_post_norm_add, nullptr, nullptr, 0 },
    /* 4 */
    { "muse_sandwich_norm_bf16", "muse_sandwich_norm", "norm",
      "Chained vectorized Gemma-2 sandwich norm: post-norm + add + next pre-norm (BF16)",
      "M >= 1, n >= 1, bf16 x/branch/h_out, f32/bf16 gains",
      "Register-staged 128-bit single-read path (zero dynamic LDS, h_out may alias branch)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseSandwichNorm), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_sandwich_norm, nullptr, nullptr, nullptr,
      r4d_shape_muse_sandwich_norm, nullptr, nullptr, 0 },
    /* 5: Sandwich norm + suh FWHT128 -> aq_f16 */
    { "muse_sandwich_norm_rot_bf16", "muse_sandwich_norm_rot", "norm",
      "Chained vectorized Gemma-2 sandwich norm + multi-plane suh FWHT128 -> aq_f16",
      "M >= 1, n >= 128 (n % 128 == 0), planes 1..4, bf16 -> f16 (optional bf16 h_out)",
      "Register-staged 128-bit single-read sandwich + LDS s_xn + SSUH-deduped FWHT128",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseSandwichNormRot), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_sandwich_norm_rot, nullptr,
      r4d_layout_muse_ar_sandwich_norm_rot, r4d_relayout_muse_ar_sandwich_norm_rot,
      r4d_shape_muse_sandwich_norm_rot, r4d_unrelayout_muse_ar_sandwich_norm_rot, nullptr, 0 },
    /* 6..9: Trunk chained split-KV attention + fused sigmoid gate (gqa=16 TP1/TP2, gqa=8 TP4) */
    { "muse_attn_paged_gate_h128_gqa16_bf16", "muse_attn_paged_gate", "attn",
      "Chained split-KV paged causal attention + fused sigmoid output gate (gqa=16, bf16 KV)",
      "head_dim=128, gqa=16, block_size=16, causal=1, window >= 0, q_len 1..64, bf16 KV",
      "Closes all 52 trunk chaining drains and eliminates standalone sigmoid_mul at decode/verify",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseAttnGateGqa16Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gate_gqa16_bf16,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged_gate, nullptr, nullptr, 0 },
    { "muse_attn_paged_gate_h128_gqa16_i8", "muse_attn_paged_gate", "attn",
      "Chained split-KV paged causal attention + fused sigmoid output gate (gqa=16, i8 KV)",
      "head_dim=128, gqa=16, block_size=16, causal=1, window >= 0, q_len 1..64, i8 KV",
      "Closes all 52 trunk chaining drains and eliminates standalone sigmoid_mul at decode/verify",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseAttnGateGqa16I8), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gate_gqa16_i8,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged_gate, nullptr, nullptr, 0 },
    { "muse_attn_paged_gate_h128_gqa8_bf16", "muse_attn_paged_gate", "attn",
      "Chained split-KV paged causal attention + fused sigmoid output gate (gqa=8 TP4, bf16 KV)",
      "head_dim=128, gqa=8, block_size=16, causal=1, window >= 0, q_len 1..64, bf16 KV",
      "Chained split-KV + fused sigmoid gate for TP4 decode/verify up to q_len=64",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseAttnGateGqa8Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gate_gqa8_bf16,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged_gate, nullptr, nullptr, 0 },
    { "muse_attn_paged_gate_h128_gqa8_i8", "muse_attn_paged_gate", "attn",
      "Chained split-KV paged causal attention + fused sigmoid output gate (gqa=8 TP4, i8 KV)",
      "head_dim=128, gqa=8, block_size=16, causal=1, window >= 0, q_len 1..64, i8 KV",
      "Chained split-KV + fused sigmoid gate for TP4 decode/verify up to q_len=64",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseAttnGateGqa8I8), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gate_gqa8_i8,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged_gate, nullptr, nullptr, 0 },
    /* 10..13: Trunk chained split-KV attention + fused sigmoid gate + suh + FWHT128 -> aq_f16 */
    { "muse_attn_paged_gate_rot_h128_gqa16_bf16", "muse_attn_paged_gate_rot", "attn",
      "Chained split-KV attention + sigmoid gate + suh FWHT128 -> aq_f16 (gqa=16, bf16 KV)",
      "head_dim=128, gqa=16, block_size=16, causal=1, window >= 0, q_len 1..128, bf16 KV -> f16",
      "Eliminates b_attn HBM traffic and o_proj ktqi_nt_prep on decode/verify",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseAttnGateRotGqa16Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gate_rot_gqa16_bf16,
      r4d_rad_muse_attn_paged_gate_scratch,
      r4d_layout_muse_attn_gate_rot, r4d_relayout_muse_attn_gate_rot,
      r4d_shape_muse_attn_paged_gate_rot, r4d_unrelayout_muse_attn_gate_rot, nullptr, 0 },
    { "muse_attn_paged_gate_rot_h128_gqa16_i8", "muse_attn_paged_gate_rot", "attn",
      "Chained split-KV attention + sigmoid gate + suh FWHT128 -> aq_f16 (gqa=16, i8 KV)",
      "head_dim=128, gqa=16, block_size=16, causal=1, window >= 0, q_len 1..128, i8 KV -> f16",
      "Eliminates b_attn HBM traffic and o_proj ktqi_nt_prep on decode/verify",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseAttnGateRotGqa16I8), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gate_rot_gqa16_i8,
      r4d_rad_muse_attn_paged_gate_scratch,
      r4d_layout_muse_attn_gate_rot, r4d_relayout_muse_attn_gate_rot,
      r4d_shape_muse_attn_paged_gate_rot, r4d_unrelayout_muse_attn_gate_rot, nullptr, 0 },
    { "muse_attn_paged_gate_rot_h128_gqa8_bf16", "muse_attn_paged_gate_rot", "attn",
      "Chained split-KV attention + sigmoid gate + suh FWHT128 -> aq_f16 (gqa=8 TP4, bf16 KV)",
      "head_dim=128, gqa=8, block_size=16, causal=1, window >= 0, q_len 1..128, bf16 KV -> f16",
      "Eliminates b_attn HBM traffic and o_proj ktqi_nt_prep on TP4 decode/verify",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseAttnGateRotGqa8Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gate_rot_gqa8_bf16,
      r4d_rad_muse_attn_paged_gate_scratch,
      r4d_layout_muse_attn_gate_rot, r4d_relayout_muse_attn_gate_rot,
      r4d_shape_muse_attn_paged_gate_rot, r4d_unrelayout_muse_attn_gate_rot, nullptr, 0 },
    { "muse_attn_paged_gate_rot_h128_gqa8_i8", "muse_attn_paged_gate_rot", "attn",
      "Chained split-KV attention + sigmoid gate + suh FWHT128 -> aq_f16 (gqa=8 TP4, i8 KV)",
      "head_dim=128, gqa=8, block_size=16, causal=1, window >= 0, q_len 1..128, i8 KV -> f16",
      "Eliminates b_attn HBM traffic and o_proj ktqi_nt_prep on TP4 decode/verify",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseAttnGateRotGqa8I8), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gate_rot_gqa8_i8,
      r4d_rad_muse_attn_paged_gate_scratch,
      r4d_layout_muse_attn_gate_rot, r4d_relayout_muse_attn_gate_rot,
      r4d_shape_muse_attn_paged_gate_rot, r4d_unrelayout_muse_attn_gate_rot, nullptr, 0 },
    /* 14..17: Trunk chained split-KV DFlash-2 tree verify + fused sigmoid gate */
    { "muse_attn_paged_gate_tree_h128_gqa16_bf16", "muse_attn_paged_gate_tree", "attn",
      "Chained split-KV tree verify attention + fused sigmoid output gate (gqa=16, bf16 KV)",
      "head_dim=128, gqa=16, block_size=16, causal=1, window >= 0, q_len 1..64, bf16 KV",
      "Enables lossless --draft-tree DFlash-2 verification with fused sigmoid gate",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseAttnTreeGqa16Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gate_tree_gqa16_bf16,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged_gate_tree, nullptr, nullptr, 0 },
    { "muse_attn_paged_gate_tree_h128_gqa16_i8", "muse_attn_paged_gate_tree", "attn",
      "Chained split-KV tree verify attention + fused sigmoid output gate (gqa=16, i8 KV)",
      "head_dim=128, gqa=16, block_size=16, causal=1, window >= 0, q_len 1..64, i8 KV",
      "Enables lossless --draft-tree DFlash-2 verification with fused sigmoid gate",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseAttnTreeGqa16I8), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gate_tree_gqa16_i8,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged_gate_tree, nullptr, nullptr, 0 },
    { "muse_attn_paged_gate_tree_h128_gqa8_bf16", "muse_attn_paged_gate_tree", "attn",
      "Chained split-KV tree verify attention + fused sigmoid output gate (gqa=8 TP4, bf16 KV)",
      "head_dim=128, gqa=8, block_size=16, causal=1, window >= 0, q_len 1..64, bf16 KV",
      "Enables lossless --draft-tree DFlash-2 verification on TP4 with fused sigmoid gate",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseAttnTreeGqa8Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gate_tree_gqa8_bf16,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged_gate_tree, nullptr, nullptr, 0 },
    { "muse_attn_paged_gate_tree_h128_gqa8_i8", "muse_attn_paged_gate_tree", "attn",
      "Chained split-KV tree verify attention + fused sigmoid output gate (gqa=8 TP4, i8 KV)",
      "head_dim=128, gqa=8, block_size=16, causal=1, window >= 0, q_len 1..64, i8 KV",
      "Enables lossless --draft-tree DFlash-2 verification on TP4 with fused sigmoid gate",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseAttnTreeGqa8I8), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gate_tree_gqa8_i8,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged_gate_tree, nullptr, nullptr, 0 },
    /* 18..21: Trunk chained split-KV DFlash-2 tree verify + sigmoid gate + suh FWHT128 -> aq_f16 */
    { "muse_attn_paged_gate_tree_rot_h128_gqa16_bf16", "muse_attn_paged_gate_tree_rot", "attn",
      "Chained split-KV tree verify + sigmoid gate + suh FWHT128 -> aq_f16 (gqa=16, bf16 KV)",
      "head_dim=128, gqa=16, block_size=16, causal=1, window >= 0, q_len 1..64, bf16 KV -> f16",
      "Eliminates b_attn traffic and o_proj prep on --draft-tree DFlash-2 verify",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseAttnTreeGqa16Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gate_tree_rot_gqa16_bf16,
      r4d_rad_muse_attn_paged_gate_scratch,
      r4d_layout_muse_attn_gate_tree_rot, r4d_relayout_muse_attn_gate_tree_rot,
      r4d_shape_muse_attn_paged_gate_tree_rot, r4d_unrelayout_muse_attn_gate_tree_rot, nullptr, 0 },
    { "muse_attn_paged_gate_tree_rot_h128_gqa16_i8", "muse_attn_paged_gate_tree_rot", "attn",
      "Chained split-KV tree verify + sigmoid gate + suh FWHT128 -> aq_f16 (gqa=16, i8 KV)",
      "head_dim=128, gqa=16, block_size=16, causal=1, window >= 0, q_len 1..64, i8 KV -> f16",
      "Eliminates b_attn traffic and o_proj prep on --draft-tree DFlash-2 verify",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseAttnTreeGqa16I8), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gate_tree_rot_gqa16_i8,
      r4d_rad_muse_attn_paged_gate_scratch,
      r4d_layout_muse_attn_gate_tree_rot, r4d_relayout_muse_attn_gate_tree_rot,
      r4d_shape_muse_attn_paged_gate_tree_rot, r4d_unrelayout_muse_attn_gate_tree_rot, nullptr, 0 },
    { "muse_attn_paged_gate_tree_rot_h128_gqa8_bf16", "muse_attn_paged_gate_tree_rot", "attn",
      "Chained split-KV tree verify + sigmoid gate + suh FWHT128 -> aq_f16 (gqa=8 TP4, bf16 KV)",
      "head_dim=128, gqa=8, block_size=16, causal=1, window >= 0, q_len 1..64, bf16 KV -> f16",
      "Eliminates b_attn traffic and o_proj prep on TP4 --draft-tree verify",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseAttnTreeGqa8Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gate_tree_rot_gqa8_bf16,
      r4d_rad_muse_attn_paged_gate_scratch,
      r4d_layout_muse_attn_gate_tree_rot, r4d_relayout_muse_attn_gate_tree_rot,
      r4d_shape_muse_attn_paged_gate_tree_rot, r4d_unrelayout_muse_attn_gate_tree_rot, nullptr, 0 },
    { "muse_attn_paged_gate_tree_rot_h128_gqa8_i8", "muse_attn_paged_gate_tree_rot", "attn",
      "Chained split-KV tree verify + sigmoid gate + suh FWHT128 -> aq_f16 (gqa=8 TP4, i8 KV)",
      "head_dim=128, gqa=8, block_size=16, causal=1, window >= 0, q_len 1..64, i8 KV -> f16",
      "Eliminates b_attn traffic and o_proj prep on TP4 --draft-tree verify",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseAttnTreeGqa8I8), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gate_tree_rot_gqa8_i8,
      r4d_rad_muse_attn_paged_gate_scratch,
      r4d_layout_muse_attn_gate_tree_rot, r4d_relayout_muse_attn_gate_tree_rot,
      r4d_shape_muse_attn_paged_gate_tree_rot, r4d_unrelayout_muse_attn_gate_tree_rot, nullptr, 0 },
    /* 22..25: Stock-schema attn_paged_qrow_tree (non-gated fallback for --draft-tree) */
    { "muse_attn_qrow_tree_h128_gqa16_bf16", "attn_paged_qrow_tree", "attn",
      "Chained split-KV tree verify attention (head_dim=128, gqa=16, bf16 KV)",
      "head_dim=128, gqa=16, block_size=16, causal=1, window >= 0, q_len 1..64, bf16 KV",
      "Stock attn_paged_qrow_tree implementation for h128/gqa16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSE_ATTN,
      ROW(cMuseAttnTreeGqa16Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_qrow_tree_gqa16_bf16,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_qrow_tree, nullptr, nullptr, 0 },
    { "muse_attn_qrow_tree_h128_gqa16_i8", "attn_paged_qrow_tree", "attn",
      "Chained split-KV tree verify attention (head_dim=128, gqa=16, i8 KV)",
      "head_dim=128, gqa=16, block_size=16, causal=1, window >= 0, q_len 1..64, i8 KV",
      "Stock attn_paged_qrow_tree implementation for h128/gqa16 i8 KV",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSE_ATTN,
      ROW(cMuseAttnTreeGqa16I8), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_qrow_tree_gqa16_i8,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_qrow_tree, nullptr, nullptr, 0 },
    { "muse_attn_qrow_tree_h128_gqa8_bf16", "attn_paged_qrow_tree", "attn",
      "Chained split-KV tree verify attention (head_dim=128, gqa=8, bf16 KV)",
      "head_dim=128, gqa=8, block_size=16, causal=1, window >= 0, q_len 1..64, bf16 KV",
      "Stock attn_paged_qrow_tree implementation for h128/gqa8",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSE_ATTN,
      ROW(cMuseAttnTreeGqa8Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_qrow_tree_gqa8_bf16,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_qrow_tree, nullptr, nullptr, 0 },
    { "muse_attn_qrow_tree_h128_gqa8_i8", "attn_paged_qrow_tree", "attn",
      "Chained split-KV tree verify attention (head_dim=128, gqa=8, i8 KV)",
      "head_dim=128, gqa=8, block_size=16, causal=1, window >= 0, q_len 1..64, i8 KV",
      "Stock attn_paged_qrow_tree implementation for h128/gqa8 i8 KV",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSE_ATTN,
      ROW(cMuseAttnTreeGqa8I8), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_qrow_tree_gqa8_i8,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_qrow_tree, nullptr, nullptr, 0 },
    /* 26..33: Stock-schema attn_paged causal split-KV + WMMA overrides (gqa=16 split by
     * window=0 vs window>=1; gqa=8 TP4 verify below prio 70). */
    { "muse_attn_paged_h128_gqa16_bf16", "attn_paged", "attn",
      "Chained split-KV + WMMA full-context causal attention (head_dim=128, gqa=16, bf16 KV)",
      "head_dim=128, gqa=16, block_size=16, causal=1, window=0, q_len 17..32, bf16 KV",
      "Covers verify q_len 17..32 without shadowing stock libr4d chained gqa=16 decode (q_len <= 16)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSE_ATTN_GQA16_FULL,
      ROW(cMuseAttnPagedGqa16FullBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gqa16_bf16,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged, nullptr, nullptr, 0 },
    { "muse_attn_paged_h128_gqa16_i8", "attn_paged", "attn",
      "Chained split-KV + WMMA full-context causal attention (head_dim=128, gqa=16, i8 KV)",
      "head_dim=128, gqa=16, block_size=16, causal=1, window=0, q_len 17..32, i8 KV",
      "Covers verify q_len 17..32 without shadowing stock libr4d chained gqa=16 decode (q_len <= 16)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSE_ATTN_GQA16_FULL,
      ROW(cMuseAttnPagedGqa16FullI8), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gqa16_i8,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged, nullptr, nullptr, 0 },
    { "muse_attn_paged_h128_gqa16w_bf16", "attn_paged", "attn",
      "Chained split-KV + WMMA windowed causal attention (head_dim=128, gqa=16, bf16 KV)",
      "head_dim=128, gqa=16, block_size=16, causal=1, window >= 1, q_len 1..32, bf16 KV",
      "Upgrades stock scalar (q_len < 64) windowed gqa=16 to WMMA (q_len >= 5) with 32-block chain budget when aq_o disables fused attention gate",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSE_ATTN,
      ROW(cMuseAttnPagedGqa16WinBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gqa16_bf16,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged, nullptr, nullptr, 0 },
    { "muse_attn_paged_h128_gqa16w_i8", "attn_paged", "attn",
      "Chained split-KV + WMMA windowed causal attention (head_dim=128, gqa=16, i8 KV)",
      "head_dim=128, gqa=16, block_size=16, causal=1, window >= 1, q_len 1..32, i8 KV",
      "Upgrades stock scalar (q_len < 64) windowed gqa=16 to WMMA (q_len >= 5) with 32-block chain budget when aq_o disables fused attention gate",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSE_ATTN,
      ROW(cMuseAttnPagedGqa16WinI8), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gqa16_i8,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged, nullptr, nullptr, 0 },
    { "muse_attn_paged_h128_gqa8_bf16", "attn_paged", "attn",
      "Chained split-KV full-context causal attention (head_dim=128, gqa=8 TP4, bf16 KV)",
      "head_dim=128, gqa=8, block_size=16, causal=1, window=0, q_len 17..32, bf16 KV",
      "Covers TP4 full-context verify q_len 17..32 without shadowing stock libr4d chained gqa=8 decode (q_len <= 16)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSE_ATTN_GQA8,
      ROW(cMuseAttnPagedGqa8FullBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gqa8_bf16,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged, nullptr, nullptr, 0 },
    { "muse_attn_paged_h128_gqa8_i8", "attn_paged", "attn",
      "Chained split-KV full-context causal attention (head_dim=128, gqa=8 TP4, i8 KV)",
      "head_dim=128, gqa=8, block_size=16, causal=1, window=0, q_len 17..32, i8 KV",
      "Covers TP4 full-context verify q_len 17..32 without shadowing stock libr4d chained gqa=8 decode (q_len <= 16)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSE_ATTN_GQA8,
      ROW(cMuseAttnPagedGqa8FullI8), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gqa8_i8,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged, nullptr, nullptr, 0 },
    { "muse_attn_paged_h128_gqa8w_bf16", "attn_paged", "attn",
      "Chained split-KV windowed causal attention (head_dim=128, gqa=8 TP4, bf16 KV)",
      "head_dim=128, gqa=8, block_size=16, causal=1, window >= 1, q_len 1..32, bf16 KV",
      "Prevents stock unchained attn_decode_h128_gqa8w (prio 70) from breaking TP4 chain",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSE_ATTN,
      ROW(cMuseAttnPagedGqa8WinBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gqa8_bf16,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged, nullptr, nullptr, 0 },
    { "muse_attn_paged_h128_gqa8w_i8", "attn_paged", "attn",
      "Chained split-KV windowed causal attention (head_dim=128, gqa=8 TP4, i8 KV)",
      "head_dim=128, gqa=8, block_size=16, causal=1, window >= 1, q_len 1..32, i8 KV",
      "Prevents stock unchained attn_decode_h128_gqa8w (prio 70) from breaking TP4 chain",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSE_ATTN,
      ROW(cMuseAttnPagedGqa8WinI8), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gqa8_i8,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged, nullptr, nullptr, 0 },
    /* 34..39: DFlash-2 bidirectional (causal=0) drafter attention (gqa=16, gqa=8, gqa=4) */
    { "muse_attn_paged_h128_gqa16_bidir_bf16", "attn_paged", "attn",
      "Chained split-KV + WMMA bidirectional drafter attention (head_dim=128, gqa=16, bf16 KV)",
      "head_dim=128, gqa=16, block_size=16, causal=0, window >= 0, q_len 1..64, bf16 KV",
      "Accelerates DFlash-2 query pass with WMMA 4x KV reuse and full c=1..8 chaining",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSE_ATTN,
      ROW(cMuseAttnPagedGqa16BidirBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gqa16_bf16,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged, nullptr, nullptr, 0 },
    { "muse_attn_paged_h128_gqa16_bidir_i8", "attn_paged", "attn",
      "Chained split-KV + WMMA bidirectional drafter attention (head_dim=128, gqa=16, i8 KV)",
      "head_dim=128, gqa=16, block_size=16, causal=0, window >= 0, q_len 1..64, i8 KV",
      "Accelerates DFlash-2 query pass with WMMA 4x KV reuse and full c=1..8 chaining",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSE_ATTN,
      ROW(cMuseAttnPagedGqa16BidirI8), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gqa16_i8,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged, nullptr, nullptr, 0 },
    { "muse_attn_paged_h128_gqa8_bidir_bf16", "attn_paged", "attn",
      "Chained split-KV + WMMA bidirectional drafter attention (head_dim=128, gqa=8 TP4, bf16 KV)",
      "head_dim=128, gqa=8, block_size=16, causal=0, window >= 0, q_len 1..64, bf16 KV",
      "Accelerates TP4 DFlash-2 query pass with WMMA 2x KV reuse and full c=1..8 chaining",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSE_ATTN_GQA8,
      ROW(cMuseAttnPagedGqa8BidirBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gqa8_bf16,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged, nullptr, nullptr, 0 },
    { "muse_attn_paged_h128_gqa8_bidir_i8", "attn_paged", "attn",
      "Chained split-KV + WMMA bidirectional drafter attention (head_dim=128, gqa=8 TP4, i8 KV)",
      "head_dim=128, gqa=8, block_size=16, causal=0, window >= 0, q_len 1..64, i8 KV",
      "Accelerates TP4 DFlash-2 query pass with WMMA 2x KV reuse and full c=1..8 chaining",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSE_ATTN_GQA8,
      ROW(cMuseAttnPagedGqa8BidirI8), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gqa8_i8,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged, nullptr, nullptr, 0 },
    { "muse_attn_paged_h128_gqa4_bidir_bf16", "attn_paged", "attn",
      "Chained split-KV + WMMA bidirectional drafter attention (head_dim=128, gqa=4, bf16 KV)",
      "head_dim=128, gqa=4, block_size=16, causal=0, window >= 0, q_len 1..64, bf16 KV",
      "Accelerates Glimmer 1.5 30B DFlash-2 (gqa=4 TP1/TP2/TP4) with WMMA 16x KV reuse and c=1..8 chaining",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSE_ATTN,
      ROW(cMuseAttnPagedGqa4BidirBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gqa4_bf16,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged, nullptr, nullptr, 0 },
    { "muse_attn_paged_h128_gqa4_bidir_i8", "attn_paged", "attn",
      "Chained split-KV + WMMA bidirectional drafter attention (head_dim=128, gqa=4, i8 KV)",
      "head_dim=128, gqa=4, block_size=16, causal=0, window >= 0, q_len 1..64, i8 KV",
      "Accelerates Glimmer 1.5 30B DFlash-2 (gqa=4 TP1/TP2/TP4) with WMMA 16x KV reuse and c=1..8 chaining",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSE_ATTN,
      ROW(cMuseAttnPagedGqa4BidirI8), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_attn_paged_gqa4_i8,
      r4d_rad_muse_attn_paged_gate_scratch, nullptr, nullptr,
      r4d_shape_muse_attn_paged, nullptr, nullptr, 0 },
    /* 40..41: Output tail (chained float4 logit_softcap + fused WMMA BF16 lm_head + softcap).
     * Keep muse_logit_softcap_f32: kTailThr=128 (64 blocks * 4 = 256 waves <= 384 chain_room)
     * stays legal under bounded chaining, whereas stock v2.13.0 libgeneric logit_softcap_f32
     * uses 256 threads (512+ waves) and exceeds 384 waves for M >= 2. */
    { "muse_logit_softcap_f32", "logit_softcap", "elem",
      "Chained float4 vectorized final-logit softcap y = cap * tanh(x / cap) (f32)",
      "M >= 1, n >= 1, f32, cap > 0",
      "128-bit coalesced I/O, fast tanh, chain_room()-compliant <=64-block / 256-wave grid",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseLogitSoftcapF32), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_logit_softcap, nullptr, nullptr, nullptr,
      r4d_shape_muse_logit_softcap, nullptr, nullptr, 0 },
    { "muse_logits_gemm_softcap_bf16", "muse_logits_gemm_softcap", "vocab",
      "Chained single-pass WMMA BF16 lm_head fused with in-register f32 logit softcap",
      "M 1..64, n_vocab >= 1, n_embd >= 16 (multiple of 16), bf16 x/w -> f32 logits, cap >= 0",
      "Reads BF16 lm_head once for all M <= 64 rows and eliminates [M, V] f32 softcap round-trip",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseLogitsGemmSoftcapBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_logits_gemm_softcap, nullptr, nullptr, nullptr,
      r4d_shape_muse_logits_gemm_softcap, nullptr, nullptr, 0 },
    /* 42: Chained BF16 DFlash-2 candidate rescoring (strict plain-BF16 layout hook) */
    { "muse_logit_rerank_bf16", "logit_rerank", "vocab",
      "Chained vectorized BF16 logit_rerank (rescore top-R candidates against plain BF16 head)",
      "M >= 1, R 1..32, n_vocab >= 1, n_embd >= 1, plain BF16 head",
      "Closes the unchained libgeneric logit_rerank_bf16 drain on BF16-head DFlash-2 steps",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseLogitRerankBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_logit_rerank_bf16, nullptr,
      r4d_layout_muse_logit_rerank_bf16, nullptr,
      r4d_shape_muse_logit_rerank_bf16, nullptr, nullptr, 0 },
    /* 43..48: TP2 and TP4 collective AR + sandwich norms (auto-paired with _host twins below) */
    { "muse_ar_post_norm_add_2rank_bf16", "muse_ar_post_norm_add", "ar",
      "Chained TP2 collective AR (exact/wht6) + centered post-RMSNorm + residual add",
      "world_size=2, M 1..128, n >= 64 (n % 64 == 0), bf16",
      "Register-staged single-read peer AR + RTT x-prefetch + vectorized post-norm",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseArPostNormAdd), NOTUNE,
      r4d_rad_muse_ar_init, r4d_rad_muse_ar_fini,
      r4d_rad_muse_ar_post_norm_add, nullptr, nullptr, nullptr,
      r4d_shape_muse_ar_post_norm_add, nullptr, nullptr, 0 },
    { "muse_ar_sandwich_norm_2rank_bf16", "muse_ar_sandwich_norm", "ar",
      "Chained TP2 collective AR (exact/wht6) + post-RMSNorm + add + next pre-RMSNorm",
      "world_size=2, M 1..128, n >= 64 (n % 64 == 0), bf16",
      "Register-staged single-read peer AR + RTT x-prefetch + vectorized sandwich norm",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseArSandwichNorm), NOTUNE,
      r4d_rad_muse_ar_init, r4d_rad_muse_ar_fini,
      r4d_rad_muse_ar_sandwich_norm, nullptr,
      r4d_layout_muse_ar_sandwich_norm, nullptr,
      r4d_shape_muse_ar_sandwich_norm, nullptr, nullptr, 0 },
    { "muse_ar_post_norm_add_4rank_bf16", "muse_ar_post_norm_add", "ar",
      "Chained TP4 collective AR (exact one-shot / two-shot) + post-RMSNorm + residual add",
      "world_size=4, M 1..128, n >= 64 (n % 64 == 0), bf16",
      "One-shot (M <= 4) / per-row two-shot 1.5x wire (M >= 5) + vectorized post-norm",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseArPostNormAdd4), NOTUNE,
      r4d_rad_muse_ar_init, r4d_rad_muse_ar_fini,
      r4d_rad_muse_ar_post_norm_add, nullptr, nullptr, nullptr,
      r4d_shape_muse_ar_post_norm_add, nullptr, nullptr, 0 },
    { "muse_ar_sandwich_norm_4rank_bf16", "muse_ar_sandwich_norm", "ar",
      "Chained TP4 collective AR (exact one-shot / two-shot) + post-RMSNorm + add + pre-RMSNorm",
      "world_size=4, M 1..128, n >= 64 (n % 64 == 0), bf16",
      "One-shot (M <= 4) / per-row two-shot 1.5x wire (M >= 5) + vectorized sandwich norm",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseArSandwichNorm4), NOTUNE,
      r4d_rad_muse_ar_init, r4d_rad_muse_ar_fini,
      r4d_rad_muse_ar_sandwich_norm, nullptr,
      r4d_layout_muse_ar_sandwich_norm, nullptr,
      r4d_shape_muse_ar_sandwich_norm, nullptr, nullptr, 0 },
    { "muse_ar_sandwich_norm_rot_2rank_bf16", "muse_ar_sandwich_norm_rot", "ar",
      "Chained TP2 collective AR (exact/wht6) + sandwich norm + multi-plane suh FWHT128 -> aq_f16",
      "world_size=2, M 1..128, n >= 128 (n % 128 == 0), planes 1..4, bf16 -> f16",
      "Fuses AR + post/pre-RMSNorm + SSUH-deduped FWHT128 into one launch (optional h_out)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseArSandwichNormRot), NOTUNE,
      r4d_rad_muse_ar_init, r4d_rad_muse_ar_fini,
      r4d_rad_muse_ar_sandwich_norm_rot, nullptr,
      r4d_layout_muse_ar_sandwich_norm_rot, r4d_relayout_muse_ar_sandwich_norm_rot,
      r4d_shape_muse_ar_sandwich_norm_rot, r4d_unrelayout_muse_ar_sandwich_norm_rot, nullptr, 0 },
    { "muse_ar_sandwich_norm_rot_4rank_bf16", "muse_ar_sandwich_norm_rot", "ar",
      "Chained TP4 collective AR (one-shot/two-shot) + sandwich norm + suh FWHT128 -> aq_f16",
      "world_size=4, M 1..128, n >= 128 (n % 128 == 0), planes 1..4, bf16 -> f16",
      "Fuses TP4 AR + post/pre-RMSNorm + SSUH-deduped FWHT128 into one launch (optional h_out)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseArSandwichNormRot4), NOTUNE,
      r4d_rad_muse_ar_init, r4d_rad_muse_ar_fini,
      r4d_rad_muse_ar_sandwich_norm_rot, nullptr,
      r4d_layout_muse_ar_sandwich_norm_rot, r4d_relayout_muse_ar_sandwich_norm_rot,
      r4d_shape_muse_ar_sandwich_norm_rot, r4d_unrelayout_muse_ar_sandwich_norm_rot, nullptr, 0 },
};

/* ==================================================================================== exports */

#ifndef KTQ_BUILD_TARGET
#define KTQ_BUILD_TARGET "host"  // schema probe
#endif
static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr4d_museglimmer",
    "0.2.0",
    "RDNA4 OOT delta kernel library for Meta Muse Glimmer 1.0 / 1.5",
    KTQ_BUILD_TARGET,
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }

extern "C" int r4d_museglimmer_check_kfd_topology(const char* root) {
    if (!root || !*root) return RAD_OK;
#ifdef _WIN32
    /* Brilliance: Windows has no KFD sysfs topology; the loader's gfx12 target check stands. */
    return RAD_OK;
#else
    DIR* d = opendir(root);
    if (!d) return RAD_OK;
    int card = 0;
    int gfx12 = 0;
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
                     "libr4d_museglimmer: requires AMD RDNA4 (gfx12xx); refusing to load\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
#endif
}

extern "C" int rad_plugin_open(void) {
    return r4d_museglimmer_check_kfd_topology("/sys/class/kfd/kfd/topology/nodes");
}

extern "C" int rad_kernel_schema_count(void) {
    return (int)(sizeof(kSchemas) / sizeof(kSchemas[0]));
}

extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    if (i < 0 || i >= rad_kernel_schema_count()) return nullptr;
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
    if (f == r4d_rad_muse_ar_init) return r4d_rad_muse_ar_host_init;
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
            if (h.computes.find("TP2 collective AR") != std::string::npos)
                h.computes = replaced(h.computes, "TP2 collective AR", "TP2 host-mailbox AR");
            else if (h.computes.find("TP4 collective AR") != std::string::npos)
                h.computes = replaced(h.computes, "TP4 collective AR", "TP4 host-mailbox AR");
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

bool is_collective_kernel(const RadKernelInfo* k) {
    return k && (k->init == r4d_rad_muse_ar_init || k->init == r4d_rad_muse_ar_host_init);
}

}  /* namespace */

/* Dispatch log globals referenced by common/r4d/r4d_emit.h. */
const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_cap = 0;
int          r4d_dispatch_n   = 0;

extern "C" int rad_kernel_count(void) {
    return (int)(sizeof(kKernels) / sizeof(kKernels[0])) + (int)host_twins().size();
}

extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    if (i < 0 || i >= rad_kernel_count()) return nullptr;
    const int n = (int)(sizeof(kKernels) / sizeof(kKernels[0]));
    if (i < n) return &kKernels[(size_t)i];
    return &host_twins()[(size_t)(i - n)].info;
}

extern "C" int rad_kernel_concurrent(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    return is_collective_kernel(k) ? 0 : 1;
}

extern "C" int rad_kernel_chain(int i) {
    return (i >= 0 && i < rad_kernel_count()) ? 2 : 0;
}

extern "C" int rad_kernel_collective(int i) {
    /* Return 2: every P2P launch releases the engine's DMA link gate early via r4d_ar_link_landed
     * right after peer arrival (before Pass 1/2/3 sandwich norms) and returns RAD_LINK_ENDED;
     * _host twins leave the gate untouched and return RAD_OK (ABI 53 rad_abi.h). */
    return is_collective_kernel(rad_kernel_at(i)) ? 2 : 0;
}
