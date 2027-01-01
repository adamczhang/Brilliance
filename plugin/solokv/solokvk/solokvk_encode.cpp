// Host schema / row table for the SoloKV encode op. Device launch: solokvk_encode.hip.
#include "solokvk.h"
#include "rad_abi_layout.h"

#include <cstring>

namespace {
constexpr int64_t L = 10, G = 2, HD = 256, DR = 64, DN = 192, RR = 192, DA = 1856;
constexpr int64_t INR = G * DR, INN = G * DN, INV = G * HD;

const RadParamSpec kEncodeParams[] = {
    { "M", RAD_P_INT, RAD_REQUIRED, 0 },
    { "reset", RAD_P_INT, RAD_OPTIONAL, 0 },
};
const RadOperandSpec kEncodeOps[] = {
    { "k", RAD_OPD_IN, 0 }, { "v", RAD_OPD_IN, 0 },
    { "e_k_rope", RAD_OPD_IN, 0 }, { "e_k_nope", RAD_OPD_IN, 0 }, { "e_v", RAD_OPD_IN, 0 },
    { "stage_r", RAD_OPD_INOUT, 0 }, { "stage_a", RAD_OPD_INOUT, 0 },
};
const RadOpSchema kEncodeSchema = {
    "solokv_encode", kEncodeParams, 2, kEncodeOps, 7,
    "SoloKV F32 encode for one Qwen4 full-attention layer: stage_r += k_rope @ E_k_rope^T, "
    "stage_a += [k_nope, v] @ E_kv_abs^T into F32 accumulators (reset=1 starts at this layer's "
    "contribution); the tier quantisation happens only in the final writer.",
};
const RadParamSpec kAttnParams[] = {
    { "M", RAD_P_INT, RAD_REQUIRED, 0 },
    { "scale", RAD_P_F64, RAD_OPTIONAL, 0 },
};
const RadOperandSpec kAttnOps[] = {
    { "q", RAD_OPD_IN, 0 }, { "k", RAD_OPD_IN, 0 }, { "v", RAD_OPD_IN, 0 },
    { "cache", RAD_OPD_IN, 0 }, { "d_k_rope", RAD_OPD_IN, 0 },
    { "d_k_nope", RAD_OPD_IN, 0 }, { "d_v", RAD_OPD_IN, 0 },
    { "far", RAD_OPD_IN, 0 }, { "out", RAD_OPD_OUT, 0 },
};
const RadOpSchema kAttnSchema = {
    "solokv_attn_dense", kAttnParams, 2, kAttnOps, 9,
    "SoloKV BF16 decode attention over a dense shared cache [T, 192+1856] (C_rope | C_abs): "
    "q, k, v are the arch's attention buffers (per head: rope 64 then nope 192; row stride q_ld/k_ld/v_ld). "
    "q_tilde = q_nope @ (D_k_nope * exp(clamp(far))*scale), scores = q_rot @ (D_k_rope * exp(clamp(far))*scale) "
    "· C_rope + q_tilde · C_abs, plus exact self q_rot·k_rot*scale with k's first 64 dims; online softmax, "
    "output = (sum p C_abs) @ D_v^T + p_self v. M rows share the same cache length T. "
    "Prototype: dense cache, not yet paged; QSA sparse selection and prefill-continuation are later.",
};
const RadParamSpec kWriteParams[] = {
    { "M", RAD_P_INT, RAD_REQUIRED, 0 },
    { "row0", RAD_P_INT, RAD_OPTIONAL, 0 },
};
const RadOperandSpec kWriteOps[] = {
    { "stage_r", RAD_OPD_IN, 0 }, { "stage_a", RAD_OPD_IN, 0 }, { "cache", RAD_OPD_INOUT, 0 },
};
const RadOpSchema kWriteSchema = {
    "solokv_write", kWriteParams, 2, kWriteOps, 3,
    "Copy M encoded F32 stage rows (stage_r[RR] | stage_a[DA], rounded to BF16) into the dense "
    "shared cache at [row0, row0+M).",
};
const RadParamSpec kWritePagedParams[] = {
    { "M", RAD_P_INT, RAD_REQUIRED, 0 },
    { "q_rope", RAD_P_INT, RAD_OPTIONAL, 0 },
    { "q_abs", RAD_P_INT, RAD_OPTIONAL, 0 },
};
const RadOperandSpec kWritePagedOps[] = {
    { "stage_r", RAD_OPD_IN, 0 }, { "stage_a", RAD_OPD_IN, 0 },
    { "kv", RAD_OPD_INOUT, 0 }, { "slot", RAD_OPD_IN, 0 },
};
const RadOpSchema kWritePagedSchema = {
    "solokv_write_paged", kWritePagedParams, 3, kWritePagedOps, 4,
    "Pack M encoded F32 stage rows (stage_r[M,r_dim] | stage_a[M,d_abs], quantised only here) "
    "into the tier's aligned uint8 shared slot row (official SoloKVPagedLayout; q_rope/q_abs: "
    "0 bf16, 1 fp8_e4m3, 2 int4_g64) of "
    "the paged KV group [blocks,1,block_size,row_bytes] at slot[M] (I32; negative skips).",
};
const RadParamSpec kAttnPagedParams[] = {
    { "M", RAD_P_INT, RAD_REQUIRED, 0 },
    { "block_size", RAD_P_INT, RAD_OPTIONAL, 0 },
    { "past", RAD_P_INT, RAD_OPTIONAL, 0 },
    { "max_seqs", RAD_P_INT, RAD_OPTIONAL, 0 },
    { "max_ctx", RAD_P_INT, RAD_OPTIONAL, 0 },
    { "r_dim", RAD_P_INT, RAD_OPTIONAL, 0 },
    { "d_abs", RAD_P_INT, RAD_OPTIONAL, 0 },
    { "q_rope", RAD_P_INT, RAD_OPTIONAL, 0 },
    { "q_abs", RAD_P_INT, RAD_OPTIONAL, 0 },
    { "scale", RAD_P_F64, RAD_OPTIONAL, 0 },
    { "theta", RAD_P_F64, RAD_OPTIONAL, 0 },
    { "rope_scale", RAD_P_F64, RAD_OPTIONAL, 0 },
};
const RadOperandSpec kAttnPagedOps[] = {
    { "q", RAD_OPD_IN, 0 }, { "k", RAD_OPD_IN, 0 }, { "v", RAD_OPD_IN, 0 },
    { "kv", RAD_OPD_IN, 0 }, { "block_table", RAD_OPD_IN, 0 }, { "seqused", RAD_OPD_IN, 0 },
    { "d_k_rope", RAD_OPD_IN, 0 }, { "d_k_nope", RAD_OPD_IN, 0 }, { "d_v", RAD_OPD_IN, 0 },
    { "far", RAD_OPD_IN, 0 }, { "out", RAD_OPD_OUT, 0 },
    { "sel", RAD_OPD_IN, 0 }, { "nsel", RAD_OPD_IN, 0 },
};
const RadOpSchema kAttnPagedSchema = {
    "solokv_attn_paged", kAttnPagedParams, 12, kAttnPagedOps, 13,
    "SoloKV decode attention over a shared paged KV group of uint8 tier rows (bf16, fp8_e4m3, or "
    "int4_g64 slices per q_rope/q_abs, official SoloKVPagedLayout; r_dim/d_abs from the tier). "
    "q/k/v are the arch's attention buffers (per head: rope 64 then nope 192). M query rows, one "
    "row per sequence (q_len=1), each reading its own block_table row, scanning seqused - past "
    "cache rows (past=1 when the current token is the self term). Split-KV decode like libr3d's "
    "split decode rows: scratch = qfull [M,16,r_dim+d_abs] f32 plus partials "
    "[M,16,splits,d_abs+2] f32, sized by the row's scratch hook from max_seqs/max_ctx and the "
    "tier dims; the kernel divides the device-side seqused range itself. Exact self score, BF16 out.",
};
const RadParamSpec kAttnMultiParams[] = {
    { "M", RAD_P_INT, RAD_REQUIRED, 0 },
    { "max_rows", RAD_P_INT, RAD_OPTIONAL, 0 },
    { "max_ctx", RAD_P_INT, RAD_OPTIONAL, 0 },
    { "r_dim", RAD_P_INT, RAD_OPTIONAL, 0 },
    { "d_abs", RAD_P_INT, RAD_OPTIONAL, 0 },
    { "q_rope", RAD_P_INT, RAD_OPTIONAL, 0 },
    { "q_abs", RAD_P_INT, RAD_OPTIONAL, 0 },
    { "qfull_rows", RAD_P_INT, RAD_OPTIONAL, 0 },
    { "split_cap", RAD_P_INT, RAD_OPTIONAL, 0 },
    { "scale", RAD_P_F64, RAD_OPTIONAL, 0 },
    { "theta", RAD_P_F64, RAD_OPTIONAL, 0 },
    { "rope_scale", RAD_P_F64, RAD_OPTIONAL, 0 },
};
const RadOperandSpec kAttnMultiOps[] = {
    { "q", RAD_OPD_IN, 0 }, { "k", RAD_OPD_IN, 0 }, { "v", RAD_OPD_IN, 0 },
    { "kv", RAD_OPD_IN, 0 }, { "block_table", RAD_OPD_IN, 0 }, { "seqused", RAD_OPD_IN, 0 },
    { "cu_seqlens", RAD_OPD_IN, 0 }, { "spec_parent", RAD_OPD_IN, 0 },
    { "d_k_rope", RAD_OPD_IN, 0 }, { "d_k_nope", RAD_OPD_IN, 0 }, { "d_v", RAD_OPD_IN, 0 },
    { "far", RAD_OPD_IN, 0 }, { "out", RAD_OPD_OUT, 0 },
    { "sel", RAD_OPD_IN, 0 }, { "nsel", RAD_OPD_IN, 0 },
};
const RadOpSchema kAttnMultiSchema = {
    "solokv_attn_multi", kAttnMultiParams, 12, kAttnMultiOps, 15,
    "SoloKV multi-row verify/MTP attention over the shared paged solo-kv slot plus the current "
    "step's own layer K/V rows: past = seqused[seq] - q_len(seq) shared rows (split-KV absorbed "
    "scores and partials, as the decode op), current rows attend causally (or by the tree's "
    "spec_parent ancestry) using q.k over the full head_dim and v as native values. cu_seqlens "
    "and spec_parent are optional (absent = uniform q_len = M/n_seq, linear chain). out is the "
    "native head_dim attention row, BF16.",
};
const RadOpSchema kAttnPrefillSchema = {
    "solokv_attn_prefill", kAttnMultiParams, 12, kAttnMultiOps, 15,
    "Native-space SoloKV prefill (official dual-path prefill half): reconstructs the shared "
    "slot's past rows to native K/V in the model's HD=256 space with the per-layer folded "
    "matrices and runs flash attention over them plus the current chunk's own K/V rows. Same "
    "operands and parameters as solokv_attn_multi; out is the native head_dim attention row.",
};
const RadParamSpec kSelMapParams[] = {
    { "M", RAD_P_INT, RAD_REQUIRED, 0 },
    { "block_size", RAD_P_INT, RAD_OPTIONAL, 0 },
};
const RadOperandSpec kSelMapOps[] = {
    { "sel", RAD_OPD_IN, 0 }, { "nsel", RAD_OPD_IN, 0 }, { "block_table", RAD_OPD_IN, 0 },
    { "seqused", RAD_OPD_IN, 0 }, { "cu_seqlens", RAD_OPD_IN, 0 }, { "out", RAD_OPD_OUT, 0 },
};
const RadOpSchema kSelMapSchema = {
    "solokv_sel_map", kSelMapParams, 2, kSelMapOps, 6,
    "Translate a QSA selection for SoloKV: the sel rows name physical pages of the attention "
    "group (kv_attn) in logical block order; out rows carry the logical block ids, matched "
    "against the attention group's block table (sel_pitch wide, -1 when unmatched). cu_seqlens "
    "is optional (absent: uniform q_len = M/n_seq); seqused bounds the block-table scan.",
};
const RadParamSpec kDbgParams[] = {
    { "M", RAD_P_INT, RAD_REQUIRED, 0 },
};
const RadOperandSpec kDbgOps[] = {
    { "kv", RAD_OPD_IN, 0 }, { "block_table", RAD_OPD_IN, 0 }, { "out", RAD_OPD_OUT, 0 },
};
const RadOpSchema kDbgSchema = {
    "solokv_dbg_rows", kDbgParams, 1, kDbgOps, 3,
    "Debug readback: copy positions [0, M) of sequence 0's shared slot rows into out [M,row_bytes].",
};
const RadParamSpec kIotaParams[] = {
    { "M", RAD_P_INT, RAD_OPTIONAL, 0 },
};
const RadOperandSpec kIotaOps[] = {
    { "out", RAD_OPD_OUT, 0 },
};
const RadOpSchema kIotaSchema = {
    "solokv_iota", kIotaParams, 1, kIotaOps, 1,
    "Fill an I32 [rows, cols] plane with the column index (identity block table for QSA selection).",
};
bool rows_of(const RadTensor* t, int64_t cols, int64_t* rows, int64_t* ld) {
    if (!t || !t->data || t->dtype != RAD_BF16 || t->rank != 2 || t->shape[0] <= 0 ||
        t->shape[1] != cols || t->stride[1] != 1 || t->stride[0] < cols) return false;
    *rows = t->shape[0];
    *ld = t->stride[0];
    return true;
}
bool rows_f32(const RadTensor* t, int64_t cols, int64_t* rows, int64_t* ld) {
    if (!t || !t->data || t->dtype != RAD_F32 || t->rank != 2 || t->shape[0] <= 0 ||
        t->shape[1] != cols || t->stride[1] != 1 || t->stride[0] < cols) return false;
    *rows = t->shape[0];
    *ld = t->stride[0];
    return true;
}
}  // namespace

int solokvk_encode_args(const RadArgs* a, SolokvEncodeCall* out) {
    if (!a || !out || a->n_t < 7) return RAD_E_INVAL;
    const RadTensor* k = rad_arg_in(a, 0);
    const RadTensor* v = rad_arg_in(a, 1);
    const RadTensor* ekr = rad_arg_in(a, 2);
    const RadTensor* ekn = rad_arg_in(a, 3);
    const RadTensor* ev = rad_arg_in(a, 4);
    const RadTensor* sr = rad_arg_in(a, 5);
    const RadTensor* sa = rad_arg_in(a, 6);
    if (!k || !v || !ekr || !ekn || !ev || !sr || !sa) return RAD_E_INVAL;
    /* The op's "M" parameter is the resolution band's bound, not the issued row count: the rows
     * come from the operands themselves (k's shape[0]), as in every other Radiance kernel. */
    if (k->rank != 2 || sr->rank != 2 || sa->rank != 2) return RAD_E_SHAPE;
    const int64_t M = k->shape[0];
    if (M <= 0 || M > 65535) return RAD_E_SHAPE;
    /* The tier geometry comes from the stage buffers: stage_r [M, r_dim], stage_a [M, d_abs]. */
    const int64_t r_dim = sr->shape[1], d_abs = sa->shape[1];
    if (r_dim <= 0 || d_abs <= 0) return RAD_E_SHAPE;
    int64_t rk = 0, rv = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, ld = 0;
    if (!rows_of(k, G * HD, &rk, &ld) || !rows_of(v, G * HD, &rv, &ld) ||
        !rows_of(ekr, INR, &r1, &ld) || r1 != r_dim || !rows_of(ekn, INN, &r2, &ld) || r2 != d_abs ||
        !rows_of(ev, INV, &r3, &ld) || r3 != d_abs || !rows_f32(sr, r_dim, &r4, &ld) ||
        !rows_f32(sa, d_abs, &r5, &ld)) return RAD_E_SHAPE;
    if (rk != M || rv != M || r4 != M || r5 != M)
        return RAD_E_SHAPE;
    if (k->stride[0] != G * HD || v->stride[0] != G * HD ||
        ekr->stride[0] != INR || ekn->stride[0] != INN || ev->stride[0] != INV ||
        sr->stride[0] != r_dim || sa->stride[0] != d_abs)
        return RAD_E_UNSUPPORTED;
    SolokvEncodeCall c{};
    c.k = (const uint16_t*)k->data; c.v = (const uint16_t*)v->data;
    c.ek_rope = (const uint16_t*)ekr->data; c.ek_nope = (const uint16_t*)ekn->data;
    c.ev = (const uint16_t*)ev->data;
    c.stage_r = (float*)sr->data; c.stage_a = (float*)sa->data;
    c.M = M; c.r_dim = r_dim; c.d_abs = d_abs;
    c.reset = rad_args_geti_or(a, "reset", 0) != 0 ? 1 : 0;
    *out = c;
    return RAD_OK;
}

#ifdef SOLOKVK_WITH_DEVICE
namespace {
RadKernelInfo row(const char* name, const char* op, const char* doc, RadLaunchFn launch,
                  RadScratchFn scratch = nullptr) {
    RadKernelInfo r{};
    r.name = name; r.op = op; r.family = "attn";
    r.computes = doc;
    r.shape = "Qwen4-35B-A3B: G=2, hd=256, d_rot=64, d_nope=192, r=192, d_abs=1856";
    r.dtypes = "bf16 projection inputs, f32 accumulation (F32 stage buffers), tier quantisation at the final write";
    r.domain = RAD_DOMAIN_DEVICE;
    r.priority = 100;
    r.launch = launch;
    r.scratch = scratch;
    return r;
}
}
#endif

namespace {
const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL, "solokvk", "0.1.0",
    "SoloKV (DELOS) Qwen4-35B-A3B ops: BF16 shared-KV encode, dense/paged decode attention, write.",
    SOLOKVK_BUILD_TARGET,
};
}
extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_reference(void) { return 0; }
extern "C" int rad_kernel_reference(int) { return 0; }
extern "C" int rad_kernel_schema_count(void) { return 10; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    if (i == 0) return &kEncodeSchema;
    if (i == 1) return &kAttnSchema;
    if (i == 2) return &kWriteSchema;
    if (i == 3) return &kAttnPagedSchema;
    if (i == 4) return &kWritePagedSchema;
    if (i == 5) return &kAttnMultiSchema;
    if (i == 6) return &kSelMapSchema;
    if (i == 7) return &kDbgSchema;
    if (i == 8) return &kIotaSchema;
    return i == 9 ? &kAttnPrefillSchema : nullptr;
}
#ifdef SOLOKVK_WITH_DEVICE
extern "C" int rad_kernel_count(void) { return 10; }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    static const RadKernelInfo rows[10] = {
        row("solokv_encode", "solokv_encode", kEncodeSchema.doc, solokvk_dev_encode),
        row("solokv_attn_dense", "solokv_attn_dense", kAttnSchema.doc, solokvk_dev_attn),
        row("solokv_write", "solokv_write", kWriteSchema.doc, solokvk_dev_write),
        row("solokv_attn_paged", "solokv_attn_paged", kAttnPagedSchema.doc,
            solokvk_dev_attn_paged, solokvk_attn_paged_scratch),
        row("solokv_write_paged", "solokv_write_paged", kWritePagedSchema.doc,
            solokvk_dev_write_paged),
        row("solokv_attn_multi", "solokv_attn_multi", kAttnMultiSchema.doc,
            solokvk_dev_attn_multi, solokvk_attn_multi_scratch),
        row("solokv_sel_map", "solokv_sel_map", kSelMapSchema.doc, solokvk_dev_sel_map),
        row("solokv_dbg_rows", "solokv_dbg_rows", kDbgSchema.doc, solokvk_dev_dbg_rows),
        row("solokv_iota", "solokv_iota", kIotaSchema.doc, solokvk_dev_iota),
        row("solokv_attn_prefill", "solokv_attn_prefill", kAttnPrefillSchema.doc,
            solokvk_dev_attn_prefill, solokvk_attn_multi_scratch),
    };
    return i >= 0 && i < 10 ? &rows[i] : nullptr;
}
extern "C" int rad_kernel_concurrent(int i) { return i >= 0 && i < 10 ? 1 : 0; }
#else
extern "C" int rad_kernel_count(void) { return 0; }
extern "C" const RadKernelInfo* rad_kernel_at(int) { return nullptr; }
extern "C" int rad_kernel_concurrent(int) { return 0; }
#endif
extern "C" int rad_kernel_chain(int) { return 0; }
