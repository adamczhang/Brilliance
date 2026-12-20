/* NemoChonk's device rows from 6c2cd2ca3. Shape helpers use kernelcommon's
 * builder-only mode, so this DLL never instantiates the full libr4d catalogue. */
#include "nano_r4d.h"
#include "rad_abi_layout.h"
#include "rad_gpu_shapes.h"
#include "rad_op_schemas.h"
#include "rad_row_macros.h"

#include <algorithm>

/* Shared r4d_emit.h expects a recorder even when recording is disabled. */
const void** nano_r4d_dispatch_log = nullptr;
int          nano_r4d_dispatch_cap = 0;
int          nano_r4d_dispatch_n = 0;

/* A standalone source parse may lack the target's CMake definitions. */
#ifndef NANO_R4D_BUILD_TARGET
#define NANO_R4D_BUILD_TARGET "gfx1201"
#endif

namespace {
const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL, "nano_r4d", "0.1.0",
    "NemoChonk RDNA4 gated DeltaProduct, sparse MQA, FP8 indexer and wide residual",
    NANO_R4D_BUILD_TARGET,
};

using rad_gpu_shapes::opd;
using rad_gpu_shapes::opd_idx;
using rad_gpu_shapes::opd_none;

int64_t pi(const RadParam* p, int n_p, const char* key, int64_t fallback = 0) {
    return rad_param_getdim(p, n_p, key, fallback);
}

int shape_unary(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    const RadOpdDesc l[] = { opd(RAD_BF16, M, n), opd(RAD_BF16, M, n) };
    RAD_SHAPE_PICK(l);
}

int shape_wres_read(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams", 3);
    if (M <= 0 || n <= 0 || s <= 0 || s > 8 || n > INT64_MAX / s) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = { opd(RAD_BF16, M, s * n), opd(RAD_F32, s), opd(RAD_BF16, M, n) };
    RAD_SHAPE_PICK(l);
}

int shape_wres_write(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams", 3);
    if (M <= 0 || n <= 0 || s <= 0 || s > 8 || n > INT64_MAX / s) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = { opd(RAD_BF16, M, n), opd(RAD_BF16, M, n), opd(RAD_F32, s),
                             opd(RAD_F32, s), opd(RAD_BF16, M, s * n) };
    RAD_SHAPE_PICK(l);
}

/* Same nine operands as kernelcommon's shape_dsa_token_score. In the builder-only
 * interface opd_idx takes its second dimension last. */
int shape_dsa_token_score(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), H = pi(p, n_p, "heads");
    const int64_t win = pi(p, n_p, "window"), bs = pi(p, n_p, "block_size"), S = pi(p, n_p, "seqs");
    if (M < 1 || M > 65535 || n != 128 || H < 1 || H > 64 || H % 16 == 0 ||
        win < 0 || win > INT32_MAX || bs < 1 || bs > INT32_MAX || S < 1 || S >= INT32_MAX)
        return RAD_E_UNSUPPORTED;
    const int64_t ctx = std::max(M, win + bs + 16);
    const int64_t blocks = (ctx + bs - 1) / bs, cols = blocks * bs, pages = S * blocks;
    if (cols > INT32_MAX - 1024 || pages > INT32_MAX) return RAD_E_UNSUPPORTED;
    RadOpdDesc scales = opd(RAD_F32, M, H);
    scales.fill = RAD_FILL_SIGMOID;
    const RadOpdDesc l[] = {
        opd(RAD_F8E4M3, M, H, n), scales, opd(RAD_F32, M, H), opd(RAD_U8, pages, 1, bs, n + 4),
        opd_idx(S, pages, -1, 0, blocks), opd_idx(M, cols), opd_idx(S + 1, M, -1, RAD_OPD_F_IDX_CU),
        opd(RAD_F32, M, cols), opd_none(),
    };
    RAD_SHAPE_PICK(l);
}

int shape_dsa_token_select(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), topk = pi(p, n_p, "topk");
    const int64_t bs = pi(p, n_p, "block_size"), S = pi(p, n_p, "seqs");
    if (M < 1 || M > 65535 || topk != 2048 || pi(p, n_p, "window", -1) != 0 ||
        bs < 1 || bs > INT32_MAX || S < 1 || S >= INT32_MAX)
        return RAD_E_UNSUPPORTED;
    const int64_t ctx = std::max(M, topk + bs);
    const int64_t blocks = (ctx + bs - 1) / bs, cols = blocks * bs, pages = S * blocks;
    if (cols > INT32_MAX - 8192 || pages > INT32_MAX) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd(RAD_F32, M, cols), opd_idx(S, pages, -1, 0, blocks), opd_idx(M, cols),
        opd_idx(S + 1, M, -1, RAD_OPD_F_IDX_CU), opd(RAD_I32, M, topk), opd(RAD_I32, M),
    };
    RAD_SHAPE_PICK(l);
}

/* Priority only breaks ties inside this DLL. Windows presets put nano_r4d first. */
constexpr int kPriority = 50;

static const RadConstraint cGdpUpdate[] = {
    C_EQ("head_k", 128), C_GE("head_v", 32), C_LE("head_v", 128), C_DIV("head_v", 32),
    C_GE("householder", 1), C_LE("householder", 4), C_GE("heads", 1), C_LE("heads", 65535),
    C_IN("mode", "prefill verify"), C_IN("dtype", "bf16"),
};
static const RadConstraint cGdpChunk[] = {
    C_EQ("head_k", 128), C_GE("head_v", 32), C_LE("head_v", 128), C_DIV("head_v", 32),
    C_GE("householder", 2), C_LE("householder", 4), C_GE("heads", 1), C_LE("heads", 65535),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cRelu2Clamped[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cWres[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("streams", 1), C_LE("streams", 8), C_IN("dtype", "bf16"),
};
/* The original scorer owns 16, 32, 48 and 64 heads. C_IN represents the
 * remaining counts except the dedicated four-head row. */
static const RadConstraint cDsaTokenScore[] = {
    C_GE("M", 1), C_LE("M", 65535), C_EQ("n", 128),
    C_IN("heads", "1 2 3 5 6 7 8 9 10 11 12 13 14 15 "
                  "17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 "
                  "33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 "
                  "49 50 51 52 53 54 55 56 57 58 59 60 61 62 63"),
    C_GE("window", 0), C_GE("block_size", 1), C_GE("seqs", 1), C_IN("dtype", "fp8_e4m3"),
};
/* Nano packs four heads. Nano and Flash share the zero-window selector. */
static const RadConstraint cDsaTokenScoreH4[] = { C_GE("M", 1), C_LE("M", 65535), C_EQ("n", 128),
                                                  C_EQ("heads", 4), C_GE("window", 0),
                                                  C_GE("block_size", 1), C_GE("seqs", 1),
                                                  C_IN("dtype", "fp8_e4m3") };
static const RadConstraint cDsaTokenSelectNemo[] = { C_GE("M", 1), C_LE("M", 65535),
                                                     C_EQ("topk", 2048), C_EQ("window", 0),
                                                     C_GE("block_size", 1), C_GE("seqs", 1) };
static const RadConstraint cMqaSparseBf16[] = { C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1),
                                                C_LE("heads", 64), C_EQ("head_dim", 256),
                                                C_GE("block_size", 1), C_IN("dtype", "bf16"),
                                                C_IN("kv_dtype", "bf16") };
static const RadConstraint cMqaSparseFp8ds[] = { C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1),
                                                 C_LE("heads", 64), C_EQ("head_dim", 256),
                                                 C_GE("block_size", 1), C_IN("dtype", "bf16"),
                                                 C_IN("kv_dtype", "fp8_ds") };
static const RadConstraint cDsaQuantPow2[] = { C_GE("M", 1), C_GE("n", 1), C_LE("n", 4096),
                                               C_IN("dtype", "bf16") };
static const RadConstraint cKvStoreFp8ds[] = { C_GE("M", 1), C_GE("head_dim", 128),
                                               C_LE("head_dim", 4096), C_DIV("head_dim", 128),
                                               C_GE("block_size", 1) };

const RadKernelInfo kKernels[] = {
ROW_DEV_NOTUNE("gdp_update_k128_bf16", "gdp_update", "gdn",
    "gated DeltaProduct a token at a time: decay once, householder delta steps, one read; one wave a 32-row state slice in registers",
    "head_k 128, head_v a multiple of 32 up to 128, householder 1..4, prefill and verify (anchor replay or one state per candidate)",
    "bf16 q/k/v/a/b and out, f32 A_log/dt_bias, f32 state, f32 arithmetic",
    kPriority, cGdpUpdate, nano_r4d_gdp_update),
ROW_DEV_NOTUNE("gdp_chunk_k128_c64_bf16", "gdp_chunk", "gdn",
    "gated DeltaProduct prefill in the chunked WY form: Gram and state products on WMMA, forward substitution and output sums in f32",
    "head_k 128, head_v a multiple of 32 up to 128, householder 2..4, blocks of 64 steps (any `chunk` is served), varlen",
    "bf16 q/k/v/a/b and out, f32 A_log/dt_bias, f32 state; the state's WMMA products as bf16 hi + lo pairs",
    kPriority, cGdpChunk, nano_r4d_gdp_chunk, nano_r4d_gdp_chunk_scratch),
ROW_DEV_NOTUNE("relu2_clamped_bf16", "relu2_clamped", "elem",
    "Mistral's clamped_relu2: max(limit tanh(x / limit), 0)^2, with `round` the clamp rounded to bf16 before the square (NemoChonk's routed experts), else one rounding (its shared expert and dense FFN)",
    "any M and n, each operand at its own row pitch; eight columns a thread at 16-byte pitches and bases, else one; a flat grid-stride launch, so a routed step's 10 x tokens rows need no second form",
    "bf16 in and out, f32 arithmetic (device tanhf: within one bf16 ulp of libref's)",
    kPriority, cRelu2Clamped, nano_r4d_relu2_clamped, nullptr, nullptr, nullptr, shape_unary),
ROW_DEV_NOTUNE("wres_read_bf16", "wres_read", "norm",
    "NemoChonk's wide-residual read port: y = sum_k round(sigmoid(r_k)) s_k over the packed streams, f32 sum in stream order, one rounding",
    "any M and n, streams 1..8; the logits f32 or bf16, read by every thread; eight columns a thread at 16-byte pitches",
    "bf16 streams and output, f32 or bf16 logits, f32 arithmetic",
    kPriority, cWres, nano_r4d_wres_read, nullptr, nullptr, nullptr, shape_wres_read),
ROW_DEV_NOTUNE("wres_write_bf16", "wres_write", "norm",
    "NemoChonk's wide-residual write port, in place: s_k = round(round(s_k gamma_k) + U beta_k), U = u or round(u + u2), the coefficients from the write and retention logits rounded to bf16",
    "any M and n, streams 1..8, optional u2; eight columns a thread at 16-byte pitches",
    "bf16 branch outputs and streams, f32 or bf16 logits, f32 arithmetic",
    kPriority, cWres, nano_r4d_wres_write, nullptr, nullptr, nullptr, shape_wres_write),
ROW_DEV_NOTUNE("dsa_token_score_fp8_padded", "dsa_token_score", "attn",
    "weighted FP8 token indexer scoring",
    "heads 1..63 excluding 4 and multiples of 16 (padded with zero gates), n=128; causal remote range before window",
    "fp8_e4m3 q & paged u8 cache, f32 scales & gates, f32 score",
    kPriority, cDsaTokenScore, nano_r4d_dsa_token_score, nullptr, nullptr, nullptr, shape_dsa_token_score),
ROW_DEV_NOTUNE("dsa_token_score_fp8_h4", "dsa_token_score", "attn",
    "weighted FP8 token indexer scoring at 4 heads: four query rows x four heads per WMMA tile, key tiles shared by the tiles of a block",
    "heads 4, n=128; causal remote range before window",
    "fp8_e4m3 q & paged u8 cache, f32 scales & gates, f32 score",
    kPriority + 1, cDsaTokenScoreH4, nano_r4d_dsa_token_score_h4, nullptr, nullptr, nullptr, shape_dsa_token_score),
ROW_DEV_NOTUNE("dsa_token_select_nemo_i32", "dsa_token_select", "attn",
    "deterministic top-2048 token selection, split radix or batched compaction (window 0)",
    "topk 2048, window 0, block_size>=1; causal remote range",
    "f32 scores, i32 tables & positions, i32 slots & length",
    kPriority + 1, cDsaTokenSelectNemo, nano_r4d_dsa_token_select_nemo, nano_r4d_dsa_token_select_nemo_scratch, nullptr, nullptr, shape_dsa_token_select),
ROW_DEV_NOTUNE("mqa_attn_sparse_h256_bf16", "mqa_attn_sparse", "attn",
    "sparse MQA over per-row token slots, distinct K and V, no positions: 16 heads a workgroup on WMMA over 16-key LDS tiles; slot lists can split through 64 rows, with finer splits through 16",
    "head_dim=256, one K/V head [K | V] (kv_store at n_head_kv 1), heads 1..64, block_size>=1",
    "bf16 q, cache & out, i32 slots & length; f32 online softmax, p rounded to bf16 before PV",
    kPriority, cMqaSparseBf16, nano_r4d_mqa_attn_sparse_h256, nano_r4d_mqa_attn_sparse_h256_scratch, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("mqa_attn_sparse_h256_fp8ds", "mqa_attn_sparse", "attn",
    "the same over kv_store_fp8ds's 528-byte rows, dequantised exactly into the bf16 tile as staged",
    "head_dim=256, kv_dtype=fp8_ds [K e4m3 | V e4m3 | 4 f32 scales], heads 1..64, block_size>=1",
    "bf16 q & out, u8 cache, i32 slots & length; f32 online softmax, p rounded to bf16 before PV",
    kPriority, cMqaSparseFp8ds, nano_r4d_mqa_attn_sparse_h256, nano_r4d_mqa_attn_sparse_h256_scratch, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("dsa_quant_pow2_e4m3", "dsa_quant", "attn",
    "rows to E4M3 at one power-of-two f32 scale a row, no transform: a wave a row",
    "n 1..4096; x [R, n] or [rows, k n] read as k rows",
    "bf16 x, fp8_e4m3 codes, f32 scale; libref's bytes",
    kPriority, cDsaQuantPow2, nano_r4d_dsa_quant_pow2, nullptr, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("kv_store_fp8ds", "kv_store_fp8ds", "attn",
    "one K/V head into the FP8 row at a power-of-two scale per 128-wide group: a workgroup a token, a wave a group",
    "head_dim a multiple of 128 up to 4096; cache [pages, 1, block_size, >= 2 head_dim + 8 head_dim / 128]; a negative or out-of-range slot stores nothing",
    "bf16/f16/f32 k & v, i32/i64 slot mapping, u8 cache; libref's bytes",
    kPriority, cKvStoreFp8ds, nano_r4d_kv_store_fp8ds, nullptr, nullptr, nullptr, nullptr),
};

const RadKernelSchemaSubset& schemas() {
    static const auto subset = rad_build_kernel_schema_subset(kKernels, NELEM(kKernels));
    return subset;
}
}  // namespace

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_reference(void) { return 0; }
extern "C" int rad_kernel_schema_count(void) { return schemas().count; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    return i >= 0 && i < schemas().count ? schemas().items[i] : nullptr;
}
extern "C" int rad_kernel_count(void) { return NELEM(kKernels); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return i >= 0 && i < NELEM(kKernels) ? &kKernels[i] : nullptr;
}
/* All state and scratch belong to the call, as in the original libr4d rows. */
extern "C" int rad_kernel_concurrent(int i) { return i >= 0 && i < NELEM(kKernels); }
