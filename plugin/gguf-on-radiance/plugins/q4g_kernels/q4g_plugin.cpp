// MODIFIED for Brilliance: SDK 2, RDNA4 target metadata, exact rows and plain launches only.
/* q4g_kernels -- the device rows: GEMMs and the embedding gather over q4_K, iq4_xs, iq2_s, iq3_s
 * and Q2_0 blocks, logit_rerank over a q6_K / q8_0 head, and q4g_ssm_regroup. gfx1201 and gfx1200. */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"

#include "q4g_schema.h"
#include "q4g_shapes.h"
#include "q4g_rows.h"

extern "C" {
int q4g_gemm_nt_ggml(const RadArgs*, RadStream);
int q4g_moe_gemm_ggml(const RadArgs*, RadStream);
int q4g_embed_lookup_ggml(const RadArgs*, RadStream);
int q4g_ssm_regroup(const RadArgs*, RadStream);
int q4g_gemm_nt_ggml_regroup(const RadArgs*, RadStream);
int q4g_gemm_nt_ggml_act(const RadArgs*, RadStream);
int q4g_moe_gemm_ggml_silu(const RadArgs*, RadStream);
int q4g_gemm_nt_ggml_pair(const RadArgs*, RadStream);
int q4g_logit_rerank_ggml(const RadArgs*, RadStream);
int q4g_ggml_layout(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int,
                    RadLayout*);
int q4g_ggml_relayout(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*,
                      int, void*, int64_t);
int q4g_ggml_unrelayout(const RadParam*, int, int, const RadEncoding*, const int*, const void*,
                        int64_t, const RadTensor*, int);
int q4g_logits_gemm_ggml(const RadArgs*, RadStream);
int q4g_hc_read(const RadArgs*, RadStream);
int q4g_hc_write_read(const RadArgs*, RadStream);
int64_t q4g_hc_read_scratch(const RadArgs*);
int q4g_hc_level(void);
}

namespace {

#define T256 "q4_K iq4_xs iq2_s iq3_s"
#define T64  "q2_0"
/* The plain rows' 256-value types: the folded forms (G3, off by default) stay with T256's four. */
#define T256P T256 " iq2_xs iq1_m q3_K"
#define T32  "q4_0 q5_0"
#define GEMM_C(types, blk, ...)                                                            \
    { RAD_CGE("M", 1), __VA_ARGS__ RAD_CGE("N", 1), RAD_CGE("K", blk), RAD_CDIV("K", blk), \
      RAD_CIN("type", types), RAD_CIN("dtype", "bf16") }
#define MOE_C(types, blk, ...)                                                             \
    { RAD_CGE("M", 1), __VA_ARGS__ RAD_CGE("N", 1), RAD_CGE("K", blk), RAD_CDIV("K", blk), \
      RAD_CGE("n_expert", 1), RAD_CLE("n_expert", 1024), RAD_CGE("top_k", 1),              \
      RAD_CIN("a_order", "token sorted"), RAD_CIN("type", types), RAD_CIN("dtype", "bf16") }
#define BAND RAD_CLE("M", 16),

const RadConstraint cGemv256[] = GEMM_C(T256P, 256, BAND);
const RadConstraint cGemv64[] = GEMM_C(T64, 64, BAND);
const RadConstraint cTiled256[] = GEMM_C(T256P, 256, );
const RadConstraint cGemv32[] = GEMM_C(T32, 32, BAND);
const RadConstraint cTiled32[] = GEMM_C(T32, 32, );
const RadConstraint cTiled64[] = GEMM_C(T64, 64, );
const RadConstraint cMoeGemv256[] = MOE_C(T256P, 256, BAND);
const RadConstraint cMoeGemv64[] = MOE_C(T64, 64, BAND);
const RadConstraint cMoeTiled256[] = MOE_C(T256P, 256, );
const RadConstraint cMoeTiled64[] = MOE_C(T64, 64, );
/* iq4_nl is a stock type: these rows take only its prompt side (matrix cores), above stock's tiled
 * rows (30) and below its decode rows (58). Same stored blocks and layout tag as stock. */
const RadConstraint cTiledNl[] = GEMM_C("iq4_nl", 32, );
const RadConstraint cMoeTiledNl[] = MOE_C("iq4_nl", 32, );
const RadConstraint cEmbed[] = { RAD_CGE("M", 1), RAD_CGE("n_embd", 256), RAD_CDIV("n_embd", 256),
                                 RAD_CIN("type", T256P), RAD_CIN("dtype", "bf16") };
/* The output layer over the plugin's types (the IQ2_XS build's head is iq4_xs; q5_K, q6_K and q8_0 heads are stock's). */
#define LOGITS_C(band)                                                                              \
    { RAD_CGE("M", 1), band RAD_CGE("n_vocab", 1), RAD_CGE("n_embd", 256), RAD_CDIV("n_embd", 256), \
      RAD_CIN("type", T256P), RAD_CIN("dtype", "bf16") }
const RadConstraint cLogitsGemv[] = LOGITS_C(BAND);
const RadConstraint cLogitsTiled[] = LOGITS_C();
const RadConstraint cRegroup[] = { RAD_CGE("M", 1), RAD_CIN("dtype", "bf16") };
/* G3's folded forms (q4g_schema.h): the decode band only, so a prompt keeps the unfolded chain. */
#define RG_C(types, blk)                                                                                   \
    { RAD_CGE("M", 1), RAD_CLE("M", 16), RAD_CGE("N", 1), RAD_CGE("K", blk), RAD_CDIV("K", blk),          \
      RAD_CIN("type", types), RAD_CIN("dtype", "bf16"), RAD_CGE("head_v", 8), RAD_CDIV("head_v", 8),     \
      RAD_CGE("n_head_v", 1), RAD_CGE("n_group", 1) }
const RadConstraint cGemvRg256[] = RG_C(T256, 256);
const RadConstraint cGemvRg64[] = RG_C(T64, 64);
const RadConstraint cGemvRgNl[] = RG_C("iq4_nl", 32);
#define ACT_C(types, blk)                                                                          \
    { RAD_CGE("M", 1), RAD_CLE("M", 16), RAD_CGE("N", 1), RAD_CGE("K", blk), RAD_CDIV("K", blk),  \
      RAD_CIN("type", types), RAD_CIN("dtype", "bf16"), RAD_CIN("act", "silu") }
const RadConstraint cGemvAct256[] = ACT_C(T256, 256);
const RadConstraint cGemvAct64[] = ACT_C(T64, 64);
const RadConstraint cGemvActNl[] = ACT_C("iq4_nl", 32);
#define SILU_C(types, blk)                                                                         \
    { RAD_CGE("M", 1), RAD_CLE("M", 16), RAD_CGE("N", 1), RAD_CGE("K", blk), RAD_CDIV("K", blk),  \
      RAD_CGE("n_expert", 1), RAD_CLE("n_expert", 1024), RAD_CGE("top_k", 1),                      \
      RAD_CIN("a_order", "sorted"), RAD_CIN("type", types), RAD_CIN("dtype", "bf16") }
const RadConstraint cMoeSilu256[] = SILU_C(T256, 256);
const RadConstraint cMoeSilu64[] = SILU_C(T64, 64);
const RadConstraint cMoeSiluNl[] = SILU_C("iq4_nl", 32);
#define PAIR_C(types, blk)                                                                         \
    { RAD_CGE("M", 1), RAD_CLE("M", 16), RAD_CGE("N", 1), RAD_CGE("K", blk), RAD_CDIV("K", blk),  \
      RAD_CIN("type", types), RAD_CIN("dtype", "bf16") }
const RadConstraint cGemvPair256[] = PAIR_C(T256, 256);
const RadConstraint cGemvPair64[] = PAIR_C(T64, 64);
const RadConstraint cGemvPairNl[] = PAIR_C("iq4_nl", 32);

/* B13's two weights (operands 1 and 2) take the layout hook as gemm_nt_ggml's weight (operand 1) does. */
int pair_opd(int op) { return op == 2 ? 1 : op; }
int pair_layout(const RadParam* p, int n, int op, const RadEncoding* e, const int* sel, const RadTensor* pl, int np,
                RadLayout* out) {
    return q4g_ggml_layout(p, n, pair_opd(op), e, sel, pl, np, out);
}
int pair_relayout(const RadParam* p, int n, int op, const RadEncoding* e, const int* sel, const RadTensor* pl, int np,
                  void* dst, int64_t nb) {
    return q4g_ggml_relayout(p, n, pair_opd(op), e, sel, pl, np, dst, nb);
}
int pair_unrelayout(const RadParam* p, int n, int op, const RadEncoding* e, const int* sel, const void* src, int64_t nb,
                    const RadTensor* pl, int np) {
    return q4g_ggml_unrelayout(p, n, pair_opd(op), e, sel, src, nb, pl, np);
}
#define N_OF(a) (int)(sizeof(a) / sizeof((a)[0]))
#define ROW(nm, opname, fam, prio, c, fn, shp)                                                  \
    { .name = nm, .op = opname, .family = fam, .computes = "libr4d's kernel over new blocks",   \
      .shape = "see constraints", .dtypes = "bf16", .domain = RAD_DOMAIN_DEVICE,                \
      .priority = prio, .constraints = c, .n_constraints = N_OF(c), .launch = fn,               \
      .layout = q4g_ggml_layout, .relayout = q4g_ggml_relayout, .opd_shape = shp,               \
      .unrelayout = q4g_ggml_unrelayout }


/* The plain `embed_lookup` op (a DFlash2 drafter reads the target's embedding table with it, rad_block_dflash_common.h) names no
 * block type. The weight's encoding does: one row per type, whose hooks add `type` to the params and call the typed ones, so the
 * layout hook declines every other encoding and the weight is joined to blocks exactly as embed_lookup_ggml's is. */
struct PlainP {
    std::vector<RadParam> v;
    PlainP(const RadParam* p, int n, const char* ty) : v(p, p + n) { v.push_back(RadParam{"type", RAD_P_STR, 0, 0, ty, 0.0}); }
    const RadParam* data() const { return v.data(); }
    int size() const { return (int)v.size(); }
};
#define PLAIN_EMBED(ID, TY)                                                                                              \
    int plain_layout_##ID(const RadParam* p, int n, int op, const RadEncoding* e, const int* sel, const RadTensor* pl,  \
                          int np, RadLayout* out) {                                                                      \
        PlainP q(p, n, TY); return q4g_ggml_layout(q.data(), q.size(), op, e, sel, pl, np, out); }                       \
    int plain_relayout_##ID(const RadParam* p, int n, int op, const RadEncoding* e, const int* sel, const RadTensor* pl, \
                            int np, void* dst, int64_t nb) {                                                             \
        PlainP q(p, n, TY); return q4g_ggml_relayout(q.data(), q.size(), op, e, sel, pl, np, dst, nb); }                 \
    int plain_unrelayout_##ID(const RadParam* p, int n, int op, const RadEncoding* e, const int* sel, const void* src,   \
                              int64_t nb, const RadTensor* pl, int np) {                                                 \
        PlainP q(p, n, TY); return q4g_ggml_unrelayout(q.data(), q.size(), op, e, sel, src, nb, pl, np); }               \
    int plain_shape_##ID(const RadParam* p, int n, int op, RadOpdDesc* out) {                                            \
        PlainP q(p, n, TY); return q4g::shape_embed(q.data(), q.size(), op, out); }                                      \
    int plain_launch_##ID(const RadArgs* a, RadStream s) {                                                               \
        PlainP q(a->p, a->n_p, TY); RadArgs b = *a; b.p = q.data(); b.n_p = q.size();                                    \
        return q4g_embed_lookup_ggml(&b, s); }
PLAIN_EMBED(q4k, "q4_K")
PLAIN_EMBED(iq4xs, "iq4_xs")
PLAIN_EMBED(iq2s, "iq2_s")
PLAIN_EMBED(iq3s, "iq3_s")
PLAIN_EMBED(q3k, "q3_K")
const RadConstraint cEmbedPlain[] = { RAD_CGE("M", 1), RAD_CGE("n_embd", 256), RAD_CDIV("n_embd", 256), RAD_CIN("dtype", "bf16") };
#define PLAIN_ROW(ID, NAME)                                                                                              \
    { .name = NAME, .op = "embed_lookup", .family = "vocab", .computes = "the embedding gather over llama.cpp blocks",   \
      .shape = "see constraints", .dtypes = "bf16", .domain = RAD_DOMAIN_DEVICE, .priority = 30,                         \
      .constraints = cEmbedPlain, .n_constraints = N_OF(cEmbedPlain), .launch = plain_launch_##ID,                      \
      .layout = plain_layout_##ID, .relayout = plain_relayout_##ID, .opd_shape = plain_shape_##ID,                       \
      .unrelayout = plain_unrelayout_##ID }

/* The stock `logit_rerank` op (rad_op_schemas.h) over a GGUF head: the MTP block's 2-bit draft head
 * proposes kDraftTopR candidates and this rescores them against the trunk's own q6_K, q8_0, q5_K or iq4_xs head
 * (q4g_rerank.h). Like the plain embed rows, the op names no block type and the weight's encoding
 * does: one row per type, whose hooks add `type`, so the layout is the one logits_gemm_ggml reads
 * (tag ggml_<type>) and the head is stored once. */
#define RERANK_HOOKS(ID, TY)                                                                                             \
    int rr_layout_##ID(const RadParam* p, int n, int op, const RadEncoding* e, const int* sel, const RadTensor* pl,     \
                       int np, RadLayout* out) {                                                                         \
        PlainP q(p, n, TY); return q4g_ggml_layout(q.data(), q.size(), op, e, sel, pl, np, out); }                       \
    int rr_relayout_##ID(const RadParam* p, int n, int op, const RadEncoding* e, const int* sel, const RadTensor* pl,    \
                         int np, void* dst, int64_t nb) {                                                                \
        PlainP q(p, n, TY); return q4g_ggml_relayout(q.data(), q.size(), op, e, sel, pl, np, dst, nb); }                 \
    int rr_unrelayout_##ID(const RadParam* p, int n, int op, const RadEncoding* e, const int* sel, const void* src,      \
                           int64_t nb, const RadTensor* pl, int np) {                                                    \
        PlainP q(p, n, TY); return q4g_ggml_unrelayout(q.data(), q.size(), op, e, sel, src, nb, pl, np); }               \
    int rr_shape_##ID(const RadParam* p, int n, int op, RadOpdDesc* out) {                                               \
        PlainP q(p, n, TY); return q4g::shape_rerank(q.data(), q.size(), op, out); }                                     \
    int rr_launch_##ID(const RadArgs* a, RadStream s) {                                                                  \
        PlainP q(a->p, a->n_p, TY); RadArgs b = *a; b.p = q.data(); b.n_p = q.size();                                    \
        return q4g_logit_rerank_ggml(&b, s); }
RERANK_HOOKS(q6k, "q6_K")
RERANK_HOOKS(q80, "q8_0")
RERANK_HOOKS(q5k, "q5_K")
RERANK_HOOKS(iq4xs, "iq4_xs")
const RadConstraint cRerank256[] = { RAD_CGE("M", 1), RAD_CGE("R", 1), RAD_CLE("R", 32), RAD_CGE("n_embd", 256),
                                     RAD_CDIV("n_embd", 256), RAD_CIN("dtype", "bf16") };
const RadConstraint cRerank32[] = { RAD_CGE("M", 1), RAD_CGE("R", 1), RAD_CLE("R", 32), RAD_CGE("n_embd", 32),
                                    RAD_CDIV("n_embd", 32), RAD_CIN("dtype", "bf16") };
#define RERANK_ROW(ID, NAME, C)                                                                                          \
    { .name = NAME, .op = "logit_rerank", .family = "vocab",                                                             \
      .computes = "rescores a draft head's candidates against a GGUF head", .shape = "see constraints",                 \
      .dtypes = "bf16", .domain = RAD_DOMAIN_DEVICE, .priority = 30, .constraints = C, .n_constraints = N_OF(C),        \
      .launch = rr_launch_##ID, .layout = rr_layout_##ID, .relayout = rr_relayout_##ID, .opd_shape = rr_shape_##ID,     \
      .unrelayout = rr_unrelayout_##ID }

const RadKernelInfo kStandard[] = {
    ROW("q4g_gemm_gemv", "gemm_nt_ggml", "gemm", 58, cGemv256, q4g_gemm_nt_ggml, q4g::shape_gemm),
    ROW("q4g_gemm64_gemv", "gemm_nt_ggml", "gemm", 58, cGemv64, q4g_gemm_nt_ggml, q4g::shape_gemm),
    ROW("q4g_gemm_tiled", "gemm_nt_ggml", "gemm", 30, cTiled256, q4g_gemm_nt_ggml, q4g::shape_gemm),
    ROW("q4g_gemm64_tiled", "gemm_nt_ggml", "gemm", 30, cTiled64, q4g_gemm_nt_ggml, q4g::shape_gemm),
    ROW("q4g_gemm32_gemv", "gemm_nt_ggml", "gemm", 58, cGemv32, q4g_gemm_nt_ggml, q4g::shape_gemm),
    ROW("q4g_gemm32_tiled", "gemm_nt_ggml", "gemm", 30, cTiled32, q4g_gemm_nt_ggml, q4g::shape_gemm),
    ROW("q4g_logits_gemv", "logits_gemm_ggml", "vocab", 58, cLogitsGemv, q4g_logits_gemm_ggml, q4g::shape_logits),
    ROW("q4g_logits_tiled", "logits_gemm_ggml", "vocab", 30, cLogitsTiled, q4g_logits_gemm_ggml, q4g::shape_logits),
    ROW("q4g_moe_gemv", "moe_gemm_ggml", "moe", 58, cMoeGemv256, q4g_moe_gemm_ggml, q4g::shape_moe),
    ROW("q4g_moe64_gemv", "moe_gemm_ggml", "moe", 58, cMoeGemv64, q4g_moe_gemm_ggml, q4g::shape_moe),
    ROW("q4g_moe_tiled", "moe_gemm_ggml", "moe", 30, cMoeTiled256, q4g_moe_gemm_ggml, q4g::shape_moe),
    ROW("q4g_moe64_tiled", "moe_gemm_ggml", "moe", 30, cMoeTiled64, q4g_moe_gemm_ggml, q4g::shape_moe),
    ROW("q4g_gemm_nl_tiled", "gemm_nt_ggml", "gemm", 31, cTiledNl, q4g_gemm_nt_ggml, q4g::shape_gemm),
    ROW("q4g_moe_nl_tiled", "moe_gemm_ggml", "moe", 31, cMoeTiledNl, q4g_moe_gemm_ggml, q4g::shape_moe),
    ROW("q4g_embed", "embed_lookup_ggml", "vocab", 30, cEmbed, q4g_embed_lookup_ggml, q4g::shape_embed),
    PLAIN_ROW(q4k, "q4g_embed_plain_q4_K"), PLAIN_ROW(iq4xs, "q4g_embed_plain_iq4_xs"),
    PLAIN_ROW(iq2s, "q4g_embed_plain_iq2_s"), PLAIN_ROW(iq3s, "q4g_embed_plain_iq3_s"),
    PLAIN_ROW(q3k, "q4g_embed_plain_q3_K"),
    RERANK_ROW(q6k, "q4g_logit_rerank_q6_K", cRerank256), RERANK_ROW(q80, "q4g_logit_rerank_q8_0", cRerank32),
    RERANK_ROW(q5k, "q4g_logit_rerank_q5_K", cRerank256), RERANK_ROW(iq4xs, "q4g_logit_rerank_iq4_xs", cRerank256),
};
constexpr int kN = N_OF(kStandard);
const RadKernelInfo kRegroup = {
    .name = "q4g_ssm_regroup", .op = "q4g_ssm_regroup", .family = "gdn",
    .computes = "regroups the delta net's output heads", .shape = "any", .dtypes = "bf16",
    .domain = RAD_DOMAIN_DEVICE, .priority = 30, .constraints = cRegroup, .n_constraints = 2,
    .launch = q4g_ssm_regroup, .opd_shape = q4g::shape_regroup,
};
#define FOLD_ROW(nm, opname, fam, c, fn, shp) ROW(nm, opname, fam, 58, c, fn, shp)
#define PAIR_ROW(nm, c)                                                                             \
    { .name = nm, .op = "q4g_gemm_nt_ggml_pair", .family = "gemm", .computes = "libr4d's kernel over new blocks", \
      .shape = "see constraints", .dtypes = "bf16", .domain = RAD_DOMAIN_DEVICE, .priority = 58,        \
      .constraints = c, .n_constraints = N_OF(c), .launch = q4g_gemm_nt_ggml_pair, .layout = pair_layout, \
      .relayout = pair_relayout, .opd_shape = q4g::shape_gemm_pair, .unrelayout = pair_unrelayout }
const RadKernelInfo kFold[] = {
    FOLD_ROW("q4g_gemm_regroup_gemv", "q4g_gemm_nt_ggml_regroup", "gemm", cGemvRg256, q4g_gemm_nt_ggml_regroup,
             q4g::shape_gemm_regroup),
    FOLD_ROW("q4g_gemm64_regroup_gemv", "q4g_gemm_nt_ggml_regroup", "gemm", cGemvRg64, q4g_gemm_nt_ggml_regroup,
             q4g::shape_gemm_regroup),
    FOLD_ROW("q4g_gemm_nl_regroup_gemv", "q4g_gemm_nt_ggml_regroup", "gemm", cGemvRgNl, q4g_gemm_nt_ggml_regroup,
             q4g::shape_gemm_regroup),
    FOLD_ROW("q4g_gemm_act_gemv", "q4g_gemm_nt_ggml_act", "gemm", cGemvAct256, q4g_gemm_nt_ggml_act,
             q4g::shape_gemm_act),
    FOLD_ROW("q4g_gemm64_act_gemv", "q4g_gemm_nt_ggml_act", "gemm", cGemvAct64, q4g_gemm_nt_ggml_act,
             q4g::shape_gemm_act),
    FOLD_ROW("q4g_gemm_nl_act_gemv", "q4g_gemm_nt_ggml_act", "gemm", cGemvActNl, q4g_gemm_nt_ggml_act,
             q4g::shape_gemm_act),
    FOLD_ROW("q4g_moe_silu_gemv", "q4g_moe_gemm_ggml_silu", "moe", cMoeSilu256, q4g_moe_gemm_ggml_silu,
             q4g::shape_moe_silu),
    FOLD_ROW("q4g_moe64_silu_gemv", "q4g_moe_gemm_ggml_silu", "moe", cMoeSilu64, q4g_moe_gemm_ggml_silu,
             q4g::shape_moe_silu),
    FOLD_ROW("q4g_moe_nl_silu_gemv", "q4g_moe_gemm_ggml_silu", "moe", cMoeSiluNl, q4g_moe_gemm_ggml_silu,
             q4g::shape_moe_silu),
    PAIR_ROW("q4g_gemm_pair_gemv", cGemvPair256),
    PAIR_ROW("q4g_gemm64_pair_gemv", cGemvPair64),
    PAIR_ROW("q4g_gemm_nl_pair_gemv", cGemvPairNl),
};
constexpr int kNF = N_OF(kFold);
const RadOpSchema* const kFoldSchemas[] = { &kQ4gGemmRegroupSchema, &kQ4gGemmActSchema, &kQ4gMoeSiluSchema, &kQ4gGemmPairSchema };
constexpr int kNFS = N_OF(kFoldSchemas);
/* hc_read / hc_write_read at decode (Q4G_HC=1..3, q4g_hc.hip): stock's bf16 constraints, the
 * decode band only (M <= Q4G_HC_ROWS, default 8, read at load; stock's rows serve the rest, and switch to their
 * tiled forms at 9). Off (no rows) unless Q4G_HC is set. */
const RadConstraint cHcRead[] = { RAD_CGE("M", 1), RAD_CLE("M", q4g_hc_rows_cap()), RAD_CDIV("n", 128), RAD_CLE("n", 7552),
                                  RAD_CGE("hc", 2), RAD_CLE("hc", 4), RAD_CGE("lowrank", 1),
                                  RAD_CLE("group", 128), RAD_CLE("inject", 1), RAD_CIN("dtype", "bf16"),
                                  RAD_CIN("mix", "bf16") };
#define HC_ROW(nm, opname, fn)                                                                        \
    { .name = nm, .op = opname, .family = "norm", .computes = "libr4d's hc kernels, decode forms",      \
      .shape = "M 1..Q4G_HC_ROWS, hc 2..4", .dtypes = "bf16", .domain = RAD_DOMAIN_DEVICE, .priority = 50,       \
      .constraints = cHcRead, .n_constraints = N_OF(cHcRead), .launch = fn,                           \
      .scratch = q4g_hc_read_scratch }
const RadKernelInfo kHc[] = {
    HC_ROW("q4g_hc_read", "hc_read", q4g_hc_read),
    HC_ROW("q4g_hc_write_read", "hc_write_read", q4g_hc_write_read),
};
constexpr int kNH = N_OF(kHc);
/* Override with the space-separated HIP targets when building a subset. */
#ifndef Q4G_BUILD_TARGET
#define Q4G_BUILD_TARGET "gfx1201 gfx1200"
#endif
const RadPluginInfo kInfo = { RAD_PLUGIN_KERNEL, "q4g_kernels", "0.1.1",
                              "GGUF q4_K, iq4_xs, iq2_s, iq3_s, iq2_xs, iq1_m, q3_K, q4_0, q5_0 and Q2_0 blocks", Q4G_BUILD_TARGET };
}  // namespace

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
#ifdef _WIN32
static_assert(BRL_PLUGIN_ABI_VERSION == 2u, "q4g requires Brilliance plugin SDK 2");
#endif
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
/* No rad_kernel_chain export. All launches use normal HIP stream ordering. */
/* The hc rows are there only when Q4G_HC asks for them, so with it unset the plugin's tables are
 * exactly what they were. Read once. */
static int nh() {
    static const int v = q4g_hc_level() >= 1 ? kNH : 0;
    return v;
}
/* K56 (Q4G_GV_K56=1, docs/attempts 18 Dec; off by default, read once at load): stock's q5_K and q6_K dense decode
 * (gemm_nt_ggml_qk256_gemv, priority 58) taken here at the same band, M 1..16, one above it, so the plugin's launch
 * rules (Q4G_GV_RPW) apply to them. Same blocks and layout tag (ggml_q5_K, ggml_q6_K) as stock, and
 * the same per-row arithmetic (Gg<GG_Q5_K>, Gg<GG_Q6_K> in q4g_kernels.hip). The lm_head (logits_gemm_ggml) and the
 * prompt rows stay stock's. With it unset the plugin's tables are exactly what they were. */
const RadConstraint cGemvK56[] = GEMM_C("q5_K q6_K", 256, BAND);
const RadKernelInfo kK56[] = {
    ROW("q4g_gemm_k56_gemv", "gemm_nt_ggml", "gemm", 59, cGemvK56, q4g_gemm_nt_ggml, q4g::shape_gemm),
};
constexpr int kNK = N_OF(kK56);
static int nk() {
    static const int v = [] {
        const char* e = std::getenv("Q4G_GV_K56");
        const bool on = e && std::atoi(e) == 1;
        if (on) std::fprintf(stderr, "q4g_kernels: Q4G_GV_K56=1: q5_K and q6_K dense decode rows served by the plugin\n");
        return on ? kNK : 0;
    }();
    return v;
}
extern "C" int rad_kernel_count(void) { return kN + 1 + kNF + nh() + nk(); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    if (i < 0 || i >= kN + 1 + kNF + nh() + nk()) return nullptr;
    if (i >= kN + 1 + kNF + nh()) return &kK56[i - kN - 1 - kNF - nh()];
    return i < kN ? &kStandard[i] : i == kN ? &kRegroup : i <= kN + kNF ? &kFold[i - kN - 1] : &kHc[i - kN - 1 - kNF];
}
static const RadKernelSchemaSubset& subset() {
    static const RadKernelSchemaSubset s = rad_build_kernel_schema_subset(kStandard, kN);
    return s;
}
static const RadKernelSchemaSubset& hc_subset() {
    static const RadKernelSchemaSubset s = rad_build_kernel_schema_subset(kHc, kNH);
    return s;
}
static int nhs() { return nh() ? hc_subset().count : 0; }
extern "C" int rad_kernel_schema_count(void) { return subset().count + 1 + kNFS + nhs(); }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const int n = subset().count;
    if (i < 0 || i >= n + 1 + kNFS + nhs()) return nullptr;
    return i < n ? subset().items[i] : i == n ? &kQ4gRegroupSchema : i <= n + kNFS ? kFoldSchemas[i - n - 1]
                                                                                 : hc_subset().items[i - n - 1 - kNFS];
}
