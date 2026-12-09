// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Deadcode and the radiance contributors; KTQ/OOT adaptations Copyright 2026 keptn42
/* qwen4_ktq.cpp -- Qwen4-Exp / Qwen4-MoE / Qwen4 dense KTQ architecture plugin (ABI 48).
 *
 * One source builds three architecture plugins (mirroring plugins/qwen35_ktq/):
 *   - qwen4exp_ktq.so  ("qwen4exp", "ktq")  model_type: "qwen4_exp"
 *                       (Qwen3.8-Flash-Next, Qwen4-35B-A3B-1118 from sgl-amd-mono#227)
 *   - qwen4moe_ktq.so  ("qwen4moe", "ktq")  model_type: "qwen4_moe"
 *                       (Qwen/Qwen4 MoE from huggingface/transformers#51678)
 *   - qwen4_ktq.so     ("qwen4",    "ktq")  model_type: "qwen4" (QWEN4_KTQ_DENSE=1)
 *                       (Qwen/Qwen4 dense from huggingface/transformers#51678, e.g. Qwen4-27B)
 *
 * Architecture summary:
 * - Hybrid decoder: Gated DeltaNet (`linear_attention`, configurable `output_gate_type` in
 *   {"sigmoid", "silu"}) interleaved with gated GQA + optional QSA sparse block indexer
 *   (`full_attention` / `qwen_sparse_attention` / `indexed_attention`).
 * - Wide GatedResidual (HyperConn): `hc_count` parallel residual streams (`hc_count * hidden`),
 *   low-rank data-dependent read mixer (`hc_lowrank`), per-stream inject write (`block_inject`),
 *   and final `hyper_connection_mixer` before `lm_head`. HyperConn emits BF16 directly
 *   (`quant = 0`) for KTQ projections and fuses TP all-reduce into `hc_write`.
 * - Per-Layer Embedding (PLE): optional n-gram hash table + dilated depthwise conv on one or
 *   more 1-indexed `ple_layer_ids` (must sit on `linear_attention` layers).
 * - Routed MoE (`MoeQKTQ`, `expert_ktqi` format 15): width-sharded TP when
 *   `moe_intermediate_size % (128 * world) == 0` (e.g. 512 on TP1/TP2/TP4 for Qwen4-MoE /
 *   Qwen4-35B-A3B), or whole-expert EP when `num_experts % world == 0` (e.g. 640 on TP2/TP4 for
 *   Qwen3.8-Flash-Next). Dense trunk projections, shared expert, and lm_head accept KTQ
 *   (`ktqi`) or BF16 transparently.
 * - Multimodal completeness: preserves the BF16 vision/video tower (`Vit`) when media is enabled
 *   and supports the 1-layer QSA MTP draft head (`MtpHcKTQ`) when `mtp_num_hidden_layers > 0`.
 */

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <arch/rad_arch.h>
#include <rad_prefill_split.h>
#include "rad_block_dflash2_ktq.h"
#include <arch/rad_block_hc.h>
#include <arch/rad_block_ple.h>
#include <arch/rad_block_vit.h>
#include "rad_qsa_ktq.h"

#include "ktq_dense_op.h"
#include "ktq_fuse.h"
#include "ktqi_rerank.h"
#include "rad_block_attn_qsa_ktq.h"
#include "rad_block_gdn_hc_ktq.h"
#include "rad_block_mlp_hc_ktq.h"
#include "rad_block_moe_q_ktq.h"
#include "rad_block_mtp_hc_ktq.h"

#ifndef QWEN4_KTQ_DENSE
#define QWEN4_KTQ_DENSE 0
#endif
#ifndef QWEN4_KTQ_NS
#define QWEN4_KTQ_NS qwen4exp_ktq
#endif
#ifndef QWEN4_KTQ_PLUGIN_NAME
#define QWEN4_KTQ_PLUGIN_NAME "qwen4exp_ktq"
#endif
#ifndef QWEN4_KTQ_ARCH_ID
#define QWEN4_KTQ_ARCH_ID "qwen4exp"
#endif
#ifndef QWEN4_KTQ_META_PREFIX
#define QWEN4_KTQ_META_PREFIX "qwen4exp"
#endif
#ifndef QWEN4_KTQ_DESC
#define QWEN4_KTQ_DESC \
    "Qwen4-Exp (qwen4exp) KTQ architecture plugin: hybrid Gated DeltaNet / QSA, HyperConn, PLE, and KTQ MoE"
#endif

namespace QWEN4_KTQ_NS {

using namespace rad::arch;
using namespace rad::ktq;
using qwen4exp_ktq::AttnQsaKTQ;
using qwen4exp_ktq::GdnHcKTQ;
using qwen4exp_ktq::MlpHcKTQ;
using qwen4exp_ktq::MtpHcDenseKTQ;
using qwen4exp_ktq::MtpHcKTQ;
using qwen4exp_ktq::QsaIndexerKTQ;

constexpr int64_t kPrefetchRows        = 16;
constexpr int64_t kVerifyRows          = 2;
constexpr int64_t kPrefetchBlocksVerify = 32;
constexpr int64_t kGdnOutPrefetchBytes = (int64_t)8 << 20;
constexpr int64_t kGdnOutPrefetchSeqs  = 4;
constexpr int64_t kAttnOutPrefetchBytes = (int64_t)8 << 20;
constexpr int64_t kRouterPrefetchBytes = (int64_t)4 << 20;
constexpr int64_t kMlpPrefetchBytes    = (int64_t)12 << 20;

/* Look up integer metadata across arch prefix, qwen4exp fallback, text_config.*, and bare key. */
static int64_t meta_int_q4(const RadModelMeta* meta, const char* bare, int64_t def) {
    char k1[160], k2[160], k3[160];
    std::snprintf(k1, sizeof k1, "%s.%s", QWEN4_KTQ_META_PREFIX, bare);
    if (rad_meta_gets(meta, k1, nullptr)) return rad_meta_geti(meta, k1, def);
    std::snprintf(k2, sizeof k2, "qwen4exp.%s", bare);
    if (rad_meta_gets(meta, k2, nullptr)) return rad_meta_geti(meta, k2, def);
    std::snprintf(k3, sizeof k3, "text_config.%s", bare);
    if (rad_meta_gets(meta, k3, nullptr)) return rad_meta_geti(meta, k3, def);
    return rad_meta_geti(meta, bare, def);
}

static bool meta_has_q4(const RadModelMeta* meta, const char* bare) {
    char k1[160], k2[160], k3[160];
    std::snprintf(k1, sizeof k1, "%s.%s", QWEN4_KTQ_META_PREFIX, bare);
    if (rad_meta_gets(meta, k1, nullptr)) return true;
    std::snprintf(k2, sizeof k2, "qwen4exp.%s", bare);
    if (rad_meta_gets(meta, k2, nullptr)) return true;
    std::snprintf(k3, sizeof k3, "text_config.%s", bare);
    if (rad_meta_gets(meta, k3, nullptr)) return true;
    return rad_meta_gets(meta, bare, nullptr) != nullptr;
}

static const char* meta_str_q4(const RadModelMeta* meta, const char* bare, const char* def) {
    char k1[160], k2[160], k3[160];
    std::snprintf(k1, sizeof k1, "%s.%s", QWEN4_KTQ_META_PREFIX, bare);
    if (const char* v = rad_meta_gets(meta, k1, nullptr)) return v;
    std::snprintf(k2, sizeof k2, "qwen4exp.%s", bare);
    if (const char* v = rad_meta_gets(meta, k2, nullptr)) return v;
    std::snprintf(k3, sizeof k3, "text_config.%s", bare);
    if (const char* v = rad_meta_gets(meta, k3, nullptr)) return v;
    return rad_meta_gets(meta, bare, def);
}

/* Parse a list of 1-indexed integers from metadata ("2", "[2]", "[2, 10]", "2,10").
 * Returns 0-indexed layer indices sorted and deduplicated. Returns RAD_E_INVAL on malformed text
 * or out-of-range ids. */
static int parse_ple_layer_ids(const char* raw, int64_t n_layer, std::vector<int64_t>* out) {
    out->clear();
    if (!raw || !*raw) return RAD_OK;
    const char* p = raw;
    while (*p) {
        while (*p && (*p == ' ' || *p == '\t' || *p == '[' || *p == ']' || *p == ',')) ++p;
        if (!*p) break;
        char* end = nullptr;
        const long long v = std::strtoll(p, &end, 10);
        if (end == p) {
            std::fprintf(stderr, "radiance: %s: ple_layer_ids '%s' is not an integer list\n",
                         QWEN4_KTQ_ARCH_ID, raw);
            return RAD_E_INVAL;
        }
        if (v < 1 || v > n_layer) {
            std::fprintf(stderr,
                         "radiance: %s: ple_layer_ids contains %lld, outside [1, %lld]\n",
                         QWEN4_KTQ_ARCH_ID, v, (long long)n_layer);
            return RAD_E_INVAL;
        }
        out->push_back((int64_t)(v - 1));
        p = end;
    }
    std::sort(out->begin(), out->end());
    out->erase(std::unique(out->begin(), out->end()), out->end());
    return RAD_OK;
}

/* Parse explicit layer_types schedule ("linear_attention" vs full/QSA/indexed attention).
 * Accepts JSON array or comma-separated tokens. When layer_types is absent, falls back to
 * full_attention_interval (default 4, matching Qwen4MoeTextConfig.__post_init__). */
static int build_layer_schedule(const RadModelMeta* meta, int64_t n_layer,
                                std::vector<int>* is_full_out) {
    is_full_out->assign((size_t)n_layer, 0);
    const char* lt = meta_text_gets(meta, "layer_types", nullptr);
    if (lt && *lt) {
        std::vector<std::string> toks;
        const char* p = lt;
        while (*p) {
            while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' ||
                          *p == '[' || *p == ']' || *p == ',' || *p == '"' || *p == '\''))
                ++p;
            if (!*p) break;
            const char* start = p;
            while (*p && *p != ',' && *p != ']' && *p != '"' && *p != '\'' &&
                   *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r')
                ++p;
            toks.emplace_back(start, (size_t)(p - start));
        }
        if ((int64_t)toks.size() != n_layer) {
            std::fprintf(stderr,
                         "radiance: %s: layer_types has %zu entries, expected %lld layers\n",
                         QWEN4_KTQ_ARCH_ID, toks.size(), (long long)n_layer);
            return RAD_E_INVAL;
        }
        for (int64_t l = 0; l < n_layer; ++l) {
            const std::string& t = toks[(size_t)l];
            if (t == "linear_attention") {
                (*is_full_out)[(size_t)l] = 0;
            } else if (t == "full_attention" || t == "qwen_sparse_attention" ||
                       t == "indexed_attention") {
                (*is_full_out)[(size_t)l] = 1;
            } else {
                std::fprintf(stderr,
                             "radiance: %s: unsupported layer_types[%lld] '%s' (expected "
                             "linear_attention, full_attention, qwen_sparse_attention, or "
                             "indexed_attention)\n",
                             QWEN4_KTQ_ARCH_ID, (long long)l, t.c_str());
                return RAD_E_INVAL;
            }
        }
        return RAD_OK;
    }

    const int64_t interval = meta_int_q4(meta, "full_attention_interval", 4);
    if (interval <= 1) {
        std::fprintf(stderr,
                     "radiance: %s: full_attention_interval is %lld; hybrid Qwen4 requires >= 2\n",
                     QWEN4_KTQ_ARCH_ID, (long long)interval);
        return RAD_E_INVAL;
    }
    for (int64_t l = 0; l < n_layer; ++l) {
        (*is_full_out)[(size_t)l] = (((l + 1) % interval) == 0) ? 1 : 0;
    }
    return RAD_OK;
}

struct Layer {
    int         full = 0;
    HyperConn   hc_mix;
    HyperConn   hc_ffn;
    AttnQsaKTQ    attn;
    QsaIndexerKTQ qsa;
    GdnHcKTQ   gdn;
#if QWEN4_KTQ_DENSE
    MlpHcKTQ   mlp;
    rad_op      op_pf_gu = 0, op_pf_gu_v = 0;
#else
    MoeQKTQ    mlp;
    rad_op      op_pf_router = 0, op_pf_router_v = 0;
#endif
    HcProject   proj;
    /* Optional 100% lossless BF16 fused HyperConn junctions (M <= kHcJunctionMaxRows):
     *   op_mix_to_ffn:   hc_mix.write -> hc_ffn.read (TP1 hc_write_read, TP2 ar_hc_write_read)
     *   op_ffn_to_next:  hc_ffn.write -> next hc_mix / output_hc read (gather-fused for MoE)
     *   op_gather_write: TP1 gather_hc_write when next boundary cannot fuse (PLE / cvec / ckpt) */
    rad_op      op_mix_to_ffn   = 0;
    rad_op      op_ffn_to_next  = 0;
    rad_op      op_gather_write = 0;
    int64_t     mix_ffn_rows      = 0;
    int64_t     ffn_next_rows     = 0;
    int64_t     gather_write_rows = 0;
    bool        mix_ffn_ar      = false;
    bool        ffn_next_gather = false;
    bool        ffn_next_ar     = false;
};

#if !QWEN4_KTQ_DENSE
struct PleEntry {
    int64_t  layer = -1;
    PleLayer ple;
};
#endif

struct Model {
    Geom              g{};
    HyperConn::Config hccfg{};
    GdnHcKTQ::Config gcfg{};
#if !QWEN4_KTQ_DENSE
    MoeQKTQ::Config  moecfg{};
#endif
    QsaIndexer::Config qsacfg{};
    int64_t           n_rot = 0;
    bool              has_qsa = false;
    bool              qsa_defer = false;
    bool              trunk_i8 = false;
    bool              trunk_rot = false;
    bool              media = false;
    bool              have_mtp = false;
    bool              have_df = false;

    rad_kvgroup kv_full     = 0;
    rad_kvgroup kv_state    = 0;
    rad_kvgroup kv_conv     = 0;
    rad_kvgroup kv_qsa_bkey = 0;
    rad_kvgroup kv_qsa_tail = 0;
    rad_kvgroup kv_draft    = 0;

    rad_weight      w_tok = 0;
    KtqDenseWeight  wt_lm_head{};
    uint32_t        lm_head_dtype = RAD_BF16;

    /* Working buffers. */
    rad_buf          b_h = 0;         /* [T, hc * n_embd] wide residual stream */
    ActQ             a_x{};           /* [T, n_embd] narrow block input / output (+ i8a8h codes) */
    rad_buf          b_inj = 0;       /* [T, hc] HyperConn write gains (attn/GDN) */
    rad_buf          b_inj2 = 0;      /* [T, hc] HyperConn write gains (FFN, disjoint for aw fusion) */
    rad_buf          b_qg = 0, b_k = 0, b_v = 0, b_q = 0, b_gate = 0;
    ActQ             a_attn{};
    rad_buf          b_rope_cs = 0;
    QsaIndexer::Wire qsaw{};
    rad_buf          b_gin = 0, b_ga = 0, b_gb = 0, b_gab = 0, b_gz = 0;
    rad_buf          b_gq = 0, b_gk = 0, b_gv = 0, b_gdec = 0, b_gbeta = 0, b_gkkt = 0;
    ActQ             a_go{};
    KtqAqBuf         aq{};
#if QWEN4_KTQ_DENSE
    rad_buf          b_ffn_gu = 0, b_ffn = 0;
#else
    rad_buf          b_rlogits = 0, b_eids = 0, b_ew = 0, b_eoff = 0, b_ecnt = 0, b_sorted = 0;
    rad_buf          b_egu = 0, b_edn = 0, b_emoe = 0;
    ActQ             a_eff{}, a_sff{};
    rad_buf          b_sgate = 0, b_sgu = 0, b_sout = 0;
#endif
    rad_buf          b_h_out = 0, b_hout = 0, b_logits = 0;
    rad_buf          b_mtp_hin = 0, b_mtp_hw = 0, b_mtp_e = 0, b_mtp_hout = 0;

    /* DFlash2 block-diffusion drafter state and trunk stream taps. */
    Dflash2          df{};
    Dflash2::Wire    dfw{};
    enum { MAX_TAPS = 8 };
    int              n_taps = 0;
    int              tap_layer[MAX_TAPS] = {};
    bool             has_tail_tap = false;
    rad_buf          b_dfsrc = 0;          /* [T, n_taps * n_embd] */
    rad_op           op_tap = 0;           /* cast copy into column slice of b_dfsrc */

    HcEnter               enter{};
    HyperConn             mixer{};
    MediaRows             mrows{};
    VisionTower           vit{};
#if QWEN4_KTQ_DENSE
    MtpHcDenseKTQ        mtp{};
#else
    MtpHcKTQ             mtp{};
    std::vector<PleEntry> ples;
#endif
    std::vector<Layer>    layers;

    rad_op op_embed = 0, op_embed_ar = 0, op_rope_cs = 0;
    rad_op op_gather_h = 0, op_gather = 0, op_logits = 0;
};

static Model g_model[MAX_SLOTS];

static const char* meta_val(const RadModelMeta* m, const char* key) {
    if (!m || !key || !m->kv_key || !m->kv_val) return nullptr;
    for (int i = 0; i < m->n_kv; ++i)
        if (m->kv_key[i] && !std::strcmp(m->kv_key[i], key)) return m->kv_val[i];
    return nullptr;
}

static int dflash_kind(const RadModelMeta* meta) {
    const char* da = rad_meta_gets(meta, "draft.architectures", "");
    if (!da || !std::strstr(da, "DFlash")) return 0;
    return std::strstr(da, "DFlash2") ? 2 : 1;
}

static long long dflash_block(const RadModelMeta* meta) {
    long long bs = rad_meta_geti(meta, "draft.block_size", 0);
    if (bs <= 0) bs = rad_meta_geti(meta, "draft.dflash_config.block_size", 0);
    return bs > 0 ? bs : 0;
}

/* Declare stock DFlash2 block-diffusion drafter over HyperConn mixed-input taps.
 * Rescores top-32 draft candidates directly against the trunk's KTQ output.weight via
 * ktqi_rerank (zero extra VRAM) at TP1/TP2/TP4, or an optional dflash.rerank_head.weight copy. */
static int declare_dflash2(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx,
                           Model& m, int base_layer, const char* lm_src) {
    Names nm;
    Dflash2::Config dc{};
    {
        const char* re = std::getenv("RADIANCE_DF2_REPL");
        const bool repl_ok = !(re && re[0] == '0' && !re[1]);
        dc.repl_layers = repl_ok && m.g.world > 1 && m.g.n_embd <= 2048;
    }

    Geom dg{};
    if (dc.repl_layers) {
        /* Replicated drafter layers keep full unsharded heads and FFN even when world does not
         * divide draft head or FFN counts; preserve world/rank/vocab split for sharded embed
         * and draft_head. */
        Geom repl_target = m.g;
        repl_target.world = 1;
        repl_target.rank  = 0;
        RAD_ARCH_TRY(drafter_geom(dg, repl_target, meta, "DFlash2", /*kv_repl_ok=*/true));
        dg.world = m.g.world;
        dg.rank  = m.g.rank;
    } else {
        RAD_ARCH_TRY(drafter_geom(dg, m.g, meta, "DFlash2", /*kv_repl_ok=*/true));
    }
    dc.short_block = 1;
    dc.fuse_norm_q = ktq_fuse_on(KTQ_FUSE_ADDNORM);
    dc.prefetch    = (m.g.world > 1 && !ctx->weight_prefetch_off) ? kMlpPrefetchBytes : 0;
    dc.n_taps      = m.n_taps;
    dc.block       = ctx->max_spec + 1;
    dc.taps        = rad_meta_geti(meta, "draft.dflash_config.conv_kernel_size", 2);
    dc.group       = rad_meta_geti(meta, "draft.dflash_config.conv_group_size", 16);
    dc.sel_rank    = rad_meta_geti(meta, "draft.dflash_config.selector_rank", 0);
    dc.sel_topk    = rad_meta_geti(meta, "draft.dflash_config.selector_top_k", 0);
    dc.causal      = rad_meta_geti(meta, "draft.is_causal", 0) ? 1 : 0;
    if (rad_meta_geti(meta, "draft.use_sliding_window", 0))
        dc.window = rad_meta_geti(meta, "draft.dflash_config.swa_window_size",
                                  rad_meta_geti(meta, "draft.sliding_window", 0));
    if (dc.sel_rank <= 0 || dc.sel_topk <= 0) {
        std::fprintf(stderr,
                     "radiance: %s: DFlash2 drafter states no selector geometry "
                     "(rank %lld, top_k %lld)\n",
                     QWEN4_KTQ_ARCH_ID, (long long)dc.sel_rank, (long long)dc.sel_topk);
        return RAD_E_INVAL;
    }
    if (dc.sel_topk > Dflash2::kRerankR) {
        std::fprintf(stderr,
                     "radiance: %s: DFlash2 selector_top_k %lld exceeds ceiling %lld\n",
                     QWEN4_KTQ_ARCH_ID, (long long)dc.sel_topk, (long long)Dflash2::kRerankR);
        return RAD_E_UNSUPPORTED;
    }
    const long long trained = dflash_block(meta);
    if (dc.block < 2 || (dc.block & (dc.block - 1))) {
        std::fprintf(stderr,
                     "radiance: %s: DFlash2 query block %lld must be a power of two "
                     "(max_spec=%d; trained block_size=%lld)\n",
                     QWEN4_KTQ_ARCH_ID, (long long)dc.block, ctx->max_spec, trained);
        return RAD_E_UNSUPPORTED;
    }
    if (dg.max_tok < dc.block) {
        std::fprintf(stderr,
                     "radiance: %s: DFlash2 max_tok %lld is smaller than block_size %lld\n",
                     QWEN4_KTQ_ARCH_ID, (long long)dg.max_tok, (long long)dc.block);
        return RAD_E_INVAL;
    }
    if (trained > 0 && trained != dc.block)
        rad_note(b, "%s: DFlash2 trained at block_size %lld (%lld drafts), running at %lld",
                 QWEN4_KTQ_ARCH_ID, trained, trained - 1, (long long)dc.block);

    const double escale = rad_meta_getf(meta, "draft.dflash_config.input_embedding_scale", 1.0);
    const double omul   = rad_meta_getf(meta, "draft.dflash_config.output_multiplier", 1.0);
    const double scap   = rad_meta_getf(meta, "draft.dflash_config.final_logit_softcapping", 0.0);
    if (escale != 1.0 || omul != 1.0 || scap != 0.0) {
        std::fprintf(stderr,
                     "radiance: %s: DFlash2 scaling/softcap (escale=%g, omul=%g, scap=%g) "
                     "is not supported\n",
                     QWEN4_KTQ_ARCH_ID, escale, omul, scap);
        return RAD_E_UNSUPPORTED;
    }

    RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, dg, dc.window, base_layer, &m.kv_draft));
    if (dc.repl_layers) RAD_ARCH_TRY(rad_kv_group_replicated(b, m.kv_draft));

    const int64_t qd  = dg.n_head * dg.head_dim;
    const int64_t kvd = dg.n_head_kv * dg.head_dim;
    int64_t qr = dg.max_seqs * dc.block;
    if (qr > dg.max_tok) qr = dg.max_tok;
    const int64_t sr   = dg.max_seqs * dc.steps();
    const int64_t spad = ((sr + 15) / 16) * 16;

    Dflash2::Wire& dw = m.dfw;
    dw.src     = m.b_dfsrc;
    dw.c       = decl_b(b, nm.f("df_c"),       dg.act_dtype, {dg.max_tok, dg.n_embd});
    dw.ck      = decl_b(b, nm.f("df_ck"),      dg.act_dtype, {dg.max_tok, kvd});
    dw.cv      = decl_b(b, nm.f("df_cv"),      dg.act_dtype, {dg.max_tok, kvd});
    dw.x       = decl_b(b, nm.f("df_x"),       dg.act_dtype, {qr, dg.n_embd});
    dw.h       = decl_b(b, nm.f("df_h"),       dg.act_dtype, {qr, dg.n_embd});
    dw.h2      = decl_b(b, nm.f("df_h2"),      dg.act_dtype, {qr, dg.n_embd});
    dw.coef    = decl_b(b, nm.f("df_coef"),    dg.act_dtype, {qr, dc.coef_dim(dg.n_embd)});
    dw.q       = decl_b(b, nm.f("df_q"),       dg.act_dtype, {qr, qd});
    dw.k       = decl_b(b, nm.f("df_k"),       dg.act_dtype, {qr, kvd});
    dw.v       = decl_b(b, nm.f("df_v"),       dg.act_dtype, {qr, kvd});
    dw.attn    = decl_b(b, nm.f("df_attn"),    dg.act_dtype, {qr, qd});
    dw.gate_up = decl_b(b, nm.f("df_gate_up"), dg.act_dtype, {qr, 2 * dg.n_ff});
    dw.ffn     = decl_b(b, nm.f("df_ffn"),     dg.act_dtype, {qr, dg.n_ff});

    RAD_ARCH_TRY(Dflash2::probe_i8(b, nm, "draft", &dc.act_i8, &dc.act_g8));
    dc.fc_mapped = true;
    const uint32_t dqt = dc.act_i8 ? RAD_I8 : RAD_F8E4M3;
    const int64_t  dqg = dc.act_i8 ? dc.act_g8 : (int64_t)RAD_SCALE_GROUP;
    if (dc.act_i8 && ((dc.n_taps * dg.n_embd) % dqg || dg.n_embd % dqg || qd % dqg ||
                      dg.n_ff % dqg)) {
        std::fprintf(stderr,
                     "radiance: %s: rotated int8 DFlash2 requires widths divisible by %lld\n",
                     QWEN4_KTQ_ARCH_ID, (long long)dqg);
        return RAD_E_INVAL;
    }
    auto dqs = [&](int64_t n) { return (n + dqg - 1) / dqg; };
    dw.srcq  = decl_b(b, nm.f("df_srcq"), dqt,     {dg.max_tok, dc.n_taps * dg.n_embd});
    dw.srcs  = decl_b(b, nm.f("df_srcs"), RAD_F32, {dg.max_tok, dqs(dc.n_taps * dg.n_embd)});
    dw.cq    = decl_b(b, nm.f("df_cq"),   dqt,     {dg.max_tok, dg.n_embd});
    dw.cs    = decl_b(b, nm.f("df_cs"),   RAD_F32, {dg.max_tok, dqs(dg.n_embd)});
    dw.h2q   = decl_b(b, nm.f("df_h2q"),  dqt,     {qr, dg.n_embd});
    dw.h2s   = decl_b(b, nm.f("df_h2s"),  RAD_F32, {qr, dqs(dg.n_embd)});
    dw.atq   = decl_b(b, nm.f("df_atq"),  dqt,     {qr, qd});
    dw.ats   = decl_b(b, nm.f("df_ats"),  RAD_F32, {qr, dqs(qd)});
    dw.ffq   = decl_b(b, nm.f("df_ffq"),  dqt,     {qr, dg.n_ff});
    dw.ffs   = decl_b(b, nm.f("df_ffs"),  RAD_F32, {qr, dqs(dg.n_ff)});
    dw.sel_h = decl_b(b, nm.f("df_selh"), dg.act_dtype, {sr, dg.n_embd});
    dw.hp    = decl_b(b, nm.f("df_hp"),   dg.act_dtype, {sr, dc.sel_rank});
    dw.dq    = decl_b(b, nm.f("df_dq"),   RAD_I8,  {sr, dg.n_embd});
    dw.ds    = decl_b(b, nm.f("df_ds"),   RAD_F32, {sr, 1});
    dw.dsum  = decl_b(b, nm.f("df_dsum"), RAD_F32, {dg.n_embd / 128, spad});
    dw.dlog  = decl_b(b, nm.f("df_dlog"), dg.act_dtype, {sr, Dflash2::head_rows(dg)});

    const bool dh_shard = Dflash2::head_sharded(dg);
    if (!m.wt_lm_head.is_ktq && m.wt_lm_head.w_bf16 &&
        (m.lm_head_dtype == RAD_I8 || m.lm_head_dtype == RAD_F8E4M3) &&
        (dh_shard || dg.world <= 1)) {
        /* Hybrid unrotated i8 (or FP8) output.weight: share directly with stock logit_rerank. */
        m.df.w_lm  = m.wt_lm_head.w_bf16;
        m.df.top_w = Dflash2::kRerankR;
    } else {
        const char* rn = nm.f("dflash.rerank_head.weight");
        RAD_ARCH_TRY(map_copy(b, rn, lm_src));
        const uint32_t hd = weight_codes_dtype(b, rn, RAD_BF16);
        if ((hd == RAD_F8E4M3 || hd == RAD_I8) && (dh_shard || dg.world <= 1)) {
            m.df.w_lm = decl_w(b, rn, hd, {dg.n_vocab, dg.n_embd},
                               RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
            if (!m.df.w_lm) return RAD_E_INVAL;
            m.df.top_w = Dflash2::kRerankR;
        }
    }
    if (!m.df.w_lm) {
        const rad_op o = decl_ktqi_rerank(b, m.wt_lm_head, m.g, sr, Dflash2::kRerankR,
                                          dh_shard, m.df.rr_w);
        if (o) {
            m.df.op_rr_ext = o;
            m.df.top_w = Dflash2::kRerankR;
        }
    }

    if ((m.df.w_lm || m.df.op_rr_ext) && m.df.top_w < dc.sel_topk) return RAD_E_INVAL;
    const int64_t tw = (m.df.w_lm || m.df.op_rr_ext) ? m.df.top_w : dc.sel_topk;
    dw.cand   = decl_b(b, nm.f("df_cand"),  RAD_I32, {sr, tw});
    dw.unary  = decl_b(b, nm.f("df_unary"), RAD_F32, {sr, tw});
    if (dh_shard) {
        dw.dpair = decl_b(b, nm.f("df_dpair"), RAD_F32, {sr, tw, 2});
        dw.dgath = decl_b(b, nm.f("df_dgath"), RAD_F32, {sr, (int64_t)dg.world * tw, 2});
    }
    if (m.df.op_rr_ext) {
        const rad_buf rd[2] = { dw.sel_h, dw.cand };
        const rad_buf wr[3] = { dw.cand, dw.unary, dw.dpair };
        rad_op_reads (b, m.df.op_rr_ext, rd, 2);
        rad_op_writes(b, m.df.op_rr_ext, wr, dh_shard ? 3 : 2);
    }
    const int64_t nodes = dc.steps();
    dw.tokens = decl_b(b, nm.f("dflash_tokens"), RAD_I32, {dg.max_seqs, nodes});

    if (!dw.c || !dw.ck || !dw.cv || !dw.x || !dw.h || !dw.h2 || !dw.coef || !dw.q || !dw.k ||
        !dw.v || !dw.attn || !dw.gate_up || !dw.ffn || !dw.srcq || !dw.srcs || !dw.cq || !dw.cs ||
        !dw.h2q || !dw.h2s || !dw.atq || !dw.ats || !dw.ffq || !dw.ffs || !dw.sel_h || !dw.hp ||
        !dw.dq || !dw.ds || !dw.dsum || !dw.dlog || !dw.cand || !dw.unary || !dw.tokens ||
        (dh_shard && (!dw.dpair || !dw.dgath)))
        return RAD_E_INVAL;

    if (ctx->draft_coupling) {
        if (!rad_op_declared(b, "dflash_couple_propose")) {
            std::fprintf(stderr,
                         "radiance: %s: --draft-coupling on with DFlash2 requires "
                         "dflash_couple_propose\n", QWEN4_KTQ_ARCH_ID);
            return RAD_E_UNSUPPORTED;
        }
        if (dc.steps() > RAD_MTP_COUPLE_MAX_ROUNDS || dc.sel_topk > RAD_DFLASH_COUPLE_MAX_K ||
            dc.sel_rank % RAD_DFLASH_EDGE_PARTS || dc.sel_rank > RAD_DFLASH_COUPLE_MAX_R) {
            rad_note(b, "%s: --draft-coupling on: DFlash2 coupled walk takes at most %d drafts, "
                        "%d candidates, and selector rank multiple of %d up to %d",
                     QWEN4_KTQ_ARCH_ID, RAD_MTP_COUPLE_MAX_ROUNDS, RAD_DFLASH_COUPLE_MAX_K,
                     RAD_DFLASH_EDGE_PARTS, RAD_DFLASH_COUPLE_MAX_R);
            return RAD_E_UNSUPPORTED;
        }
        dc.q_temp = 0.6;
        dw.couple_draws = decl_b(b, nm.f("mtp_couple_draws"), RAD_U32,
                                 {dg.max_seqs, RAD_MTP_COUPLE_DRAW_WORDS}, RAD_BUF_PERSIST);
        dw.couple_state = decl_b(b, nm.f("mtp_couple_state"), RAD_U32,
                                 {dc.steps(), dg.max_seqs, RAD_MTP_COUPLE_STATE_WORDS},
                                 RAD_BUF_PERSIST);
        if (!dw.couple_draws || !dw.couple_state) return RAD_E_INVAL;
        rad_note(b, "%s: DFlash2 coupled walk enabled (q_temp=%g, steps=%lld)",
                 QWEN4_KTQ_ARCH_ID, dc.q_temp, (long long)dc.steps());
    }

    RAD_ARCH_TRY(m.df.declare(b, nm, dg, dc, base_layer, m.kv_draft, m.w_tok, "draft",
                              lm_src, dw));
    m.have_df = true;

    RadDrafterDecl drf{};
    drf.name           = "dflash2";
    drf.kind           = RAD_DRAFT_BLOCK;
    drf.depth          = ctx->max_spec;
    drf.block          = dc.block;
    drf.proposal       = dw.tokens;
    drf.proposal_pitch = nodes;
    drf.window         = dc.window;
    drf.mask_token     = (int32_t)rad_meta_geti(meta, "draft.dflash_config.mask_token_id",
                                                rad_meta_geti(meta, "draft.mask_token_id", -1));
    if (drf.mask_token < 0) {
        std::fprintf(stderr,
                     "radiance: %s: DFlash2 checkpoint declares no mask_token_id\n",
                     QWEN4_KTQ_ARCH_ID);
        return RAD_E_FORMAT;
    }
    RAD_ARCH_TRY(rad_declare_drafter(b, &drf));
    if (m.df.block_lo > 0) RAD_ARCH_TRY(rad_drafter_short_block(b, m.df.block_lo));

    rad_note(b, "%s: DFlash2 drafter: %lld layers at %d..%d%s, %lldQ/%lldKV x %lld, ffn %lld, "
                "%s window %lld, %d HyperConn stream-mean tap(s); block %lld (%lld drafts); "
                "%s head, %s",
             QWEN4_KTQ_ARCH_ID, (long long)dg.n_layer, base_layer,
             base_layer + (int)dg.n_layer - 1, dc.repl_layers ? " (replicated)" : "",
             (long long)dg.n_head, (long long)dg.n_head_kv,
             (long long)dg.head_dim, (long long)dg.n_ff, dc.causal ? "causal" : "non-causal",
             (long long)dc.window, m.n_taps, (long long)dc.block, (long long)dc.steps(),
             m.df.head_i8 ? "int8" : "2-bit",
             (m.df.w_lm && m.df.w_lm == m.wt_lm_head.w_bf16)
                 ? "rerank via logit_rerank on output.weight"
             : m.df.w_lm      ? "rerank via dflash.rerank_head"
             : m.df.op_rr_ext ? "rerank via ktqi_rerank on output.weight"
                              : "coarse draft-head scores");
    return RAD_OK;
}

#if !QWEN4_KTQ_DENSE
static bool ngram_is_prime(int64_t v) {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    for (int64_t d = 3; d * d <= v; d += 2)
        if (v % d == 0) return false;
    return true;
}

static int64_t ngram_table_rows(int64_t base, int64_t heads, int64_t divisor) {
    if (base <= 1 || heads <= 0) return 0;
    int64_t total = 0, p = base - 1;
    for (int64_t i = 0; i < heads; ++i) {
        do { ++p; } while (!ngram_is_prime(p));
        total += p;
    }
    return divisor > 1 ? ((total + divisor - 1) / divisor) * divisor : total;
}
#endif

constexpr int64_t kHcJunctionMaxRows = 64;

static bool qwen4_fuse_hc_junction_on() {
    const char* v = std::getenv("KTQ_FUSE_HC_JUNCTION");
    return !(v && v[0] == '0' && v[1] == '\0');
}

static void hc_read_tail_writes(const HyperConn& next, rad_buf* wr, int* n_wr) {
    auto add_wr = [&](rad_buf buf) {
        if (!buf) return;
        for (int i = 0; i < *n_wr; ++i)
            if (wr[i] == buf) return;
        wr[(*n_wr)++] = buf;
    };
    add_wr(next.w.x.x);
    if (next.c.inject) add_wr(next.w.inj);
    if (next.xrot) {
        add_wr(next.pq);
        add_wr(next.ps);
        add_wr(next.w.x.q8);
        add_wr(next.w.x.s8);
    } else {
        if (next.c.quant) {
            add_wr(next.c.codes_i8 ? next.w.x.q8 : next.w.x.q);
            add_wr(next.c.codes_i8 ? next.w.x.s8 : next.w.x.s);
        }
        if (next.c.rotate) {
            add_wr(next.w.rq);
            add_wr(next.w.rs);
        }
    }
}

static rad_op decl_hc_write_read(RadBuilder* b, const Geom& g, const HyperConn& prev,
                                 const HyperConn& next, int64_t rows, bool use_ar) {
    if (!qwen4_fuse_hc_junction_on() || rows < 1) return 0;
    if (g.act_dtype != RAD_BF16 || next.mix_e4m3 || !prev.op_write) return 0;
    if (use_ar) {
        if (g.world != 2 || !prev.op_ar_write) return 0;
    } else {
        /* Stock v2.6.0 hc_write_read (kRadSo_295) shares x INOUT and h INOUT across prev/next. */
        if (g.world != 1 || prev.w.x.x != next.w.x.x || prev.w.h != next.w.h) return 0;
    }
    const char* op_name = use_ar ? "ar_hc_write_read" : "hc_write_read";
    if (!rad_op_declared(b, op_name)) return 0;

    const rad_weight wts[4] = { next.w_norm, next.w_down, next.w_up, next.w_inj };
    const int n_wts = next.c.inject ? 4 : 3;

    rad_op op = 0;
    if (use_ar) {
        op = RAD_OP(b, op_name,
                    RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                               RAD_INT("hc", next.c.hc), RAD_INT("lowrank", next.c.lowrank),
                               RAD_INT("world_size", g.world), RAD_F64("eps", g.eps),
                               RAD_STR("dtype", g.dtype), RAD_INT("wire", 0),
                               RAD_F64("wadd", g.wadd), RAD_INT("inject", next.c.inject ? 1 : 0),
                               RAD_INT("group", next.c.quant ? RAD_SCALE_GROUP : 0),
                               RAD_INT("rotate", (next.c.rotate || next.xrot) ? 1 : 0),
                               RAD_STR("mix", "bf16")),
                    wts, n_wts);
    } else {
        op = RAD_OP(b, op_name,
                    RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                               RAD_INT("hc", next.c.hc), RAD_INT("lowrank", next.c.lowrank),
                               RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype),
                               RAD_F64("wadd", g.wadd), RAD_INT("inject", next.c.inject ? 1 : 0),
                               RAD_INT("group", next.c.quant ? RAD_SCALE_GROUP : 0),
                               RAD_INT("rotate", (next.c.rotate || next.xrot) ? 1 : 0),
                               RAD_STR("mix", "bf16")),
                    wts, n_wts);
    }
    if (!op || !rad_op_resolved(b, op)) return 0;
    const rad_buf rd[3] = { prev.w.x.x, prev.w.inj, prev.w.h };
    rad_buf wr[8] = {};
    int n_wr = 0;
    wr[n_wr++] = prev.w.h;
    if (use_ar) wr[n_wr++] = prev.w.x.x;
    hc_read_tail_writes(next, wr, &n_wr);
    rad_op_reads(b, op, rd, 3);
    rad_op_writes(b, op, wr, n_wr);
    return op;
}

#if !QWEN4_KTQ_DENSE
static rad_op decl_gather_hc_write(RadBuilder* b, const Geom& g, const HyperConn& prev,
                                   const HyperConn::GatherSrc& gs, int64_t rows) {
    if (!qwen4_fuse_hc_junction_on() || g.world != 1 || rows < 1) return 0;
    if (g.act_dtype != RAD_BF16 || !prev.op_write || gs.top_k <= 0 ||
        !gs.ye || !gs.ew || !gs.sorted)
        return 0;
    if (!rad_op_declared(b, "gather_hc_write")) return 0;
    const bool shared = gs.sh && gs.sg;
    const rad_op op = RAD_OP(b, "gather_hc_write",
                             RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                        RAD_INT("hc", prev.c.hc), RAD_INT("top_k", gs.top_k),
                                        RAD_STR("dtype", g.dtype),
                                        RAD_STR("act", shared ? "sigmoid" : "none")),
                             RAD_NOWEIGHTS);
    if (!op || !rad_op_resolved(b, op)) return 0;
    const rad_buf rd[7] = { gs.ye, gs.ew, gs.sorted, prev.w.inj, prev.w.h, gs.sh, gs.sg };
    const rad_buf wr[2] = { prev.w.x.x, prev.w.h };
    rad_op_reads(b, op, rd, shared ? 7 : 5);
    rad_op_writes(b, op, wr, 2);
    return op;
}

static rad_op decl_gather_hc_write_read(RadBuilder* b, const Geom& g, const HyperConn& prev,
                                        const HyperConn::GatherSrc& gs, const HyperConn& next,
                                        int64_t rows, bool use_ar) {
    if (!qwen4_fuse_hc_junction_on() || rows < 1) return 0;
    if (g.act_dtype != RAD_BF16 || next.mix_e4m3 || !prev.op_write || gs.top_k <= 0 ||
        !gs.ye || !gs.ew || !gs.sorted)
        return 0;
    if (use_ar) {
        if (g.world != 2 || !prev.op_ar_gather_write) return 0;
    } else {
        if (g.world != 1) return 0;
    }
    const char* op_name = use_ar ? "ar_gather_hc_write_read" : "gather_hc_write_read";
    if (!rad_op_declared(b, op_name)) return 0;

    const bool shared = gs.sh && gs.sg;
    const rad_weight wts[4] = { next.w_norm, next.w_down, next.w_up, next.w_inj };
    const int n_wts = next.c.inject ? 4 : 3;

    rad_op op = 0;
    if (use_ar) {
        op = RAD_OP(b, op_name,
                    RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                               RAD_INT("hc", next.c.hc), RAD_INT("top_k", gs.top_k),
                               RAD_INT("lowrank", next.c.lowrank), RAD_INT("world_size", g.world),
                               RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype),
                               RAD_STR("act", shared ? "sigmoid" : "none"), RAD_INT("wire", 0),
                               RAD_F64("wadd", g.wadd), RAD_INT("inject", next.c.inject ? 1 : 0),
                               RAD_INT("group", next.c.quant ? RAD_SCALE_GROUP : 0),
                               RAD_INT("rotate", (next.c.rotate || next.xrot) ? 1 : 0),
                               RAD_STR("mix", "bf16")),
                    wts, n_wts);
    } else {
        op = RAD_OP(b, op_name,
                    RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                               RAD_INT("hc", next.c.hc), RAD_INT("top_k", gs.top_k),
                               RAD_INT("lowrank", next.c.lowrank), RAD_F64("eps", g.eps),
                               RAD_STR("dtype", g.dtype),
                               RAD_STR("act", shared ? "sigmoid" : "none"),
                               RAD_F64("wadd", g.wadd), RAD_INT("inject", next.c.inject ? 1 : 0),
                               RAD_INT("group", next.c.quant ? RAD_SCALE_GROUP : 0),
                               RAD_INT("rotate", (next.c.rotate || next.xrot) ? 1 : 0),
                               RAD_STR("mix", "bf16")),
                    wts, n_wts);
    }
    if (!op || !rad_op_resolved(b, op)) return 0;
    rad_buf rd[8] = { gs.ye, gs.ew, gs.sorted, prev.w.inj, prev.w.h, 0, 0, 0 };
    int n_rd = 5;
    if (use_ar) rd[n_rd++] = prev.w.x.x;
    if (shared) { rd[n_rd++] = gs.sh; rd[n_rd++] = gs.sg; }
    rad_buf wr[8] = {};
    int n_wr = 0;
    wr[n_wr++] = prev.w.h;
    wr[n_wr++] = prev.w.x.x;
    hc_read_tail_writes(next, wr, &n_wr);
    rad_op_reads(b, op, rd, n_rd);
    rad_op_writes(b, op, wr, n_wr);
    return op;
}
#endif

static void issue_hc_write_read(RadCtx* c_, rad_op op, int64_t rows, bool use_ar,
                                const HyperConn& prev, const HyperConn& next) {
    const int64_t n = prev.g.n_embd;
    if (use_ar) {
        RAD_ISSUE_N(c_, op, rows,
                    brow_slice(prev.w.x.x, 0, rows, n),
                    brow_slice(prev.w.inj, 0, rows, prev.c.hc),
                    brow_slice(prev.w.h,   0, rows, prev.hn()),
                    RAD_W(next.w_norm), RAD_W(next.w_down), RAD_W(next.w_up),
                    next.c.inject ? RAD_W(next.w_inj) : RAD_NONE,
                    brow_slice(next.w.x.x, 0, rows, n),
                    next.c.inject ? brow_slice(next.w.inj, 0, rows, next.c.hc) : RAD_NONE,
                    next.c.quant  ? brow_slice(next.xrot ? next.pq
                                               : next.c.codes_i8 ? next.w.x.q8 : next.w.x.q,
                                               0, rows, n) : RAD_NONE,
                    next.c.quant  ? brow_slice(next.xrot ? next.ps
                                               : next.c.codes_i8 ? next.w.x.s8 : next.w.x.s,
                                               0, rows, scale_groups(n)) : RAD_NONE,
                    (next.c.rotate || next.xrot)
                        ? brow_slice(next.xrot ? next.w.x.q8 : next.w.rq, 0, rows, n) : RAD_NONE,
                    (next.c.rotate || next.xrot)
                        ? brow_slice(next.xrot ? next.w.x.s8 : next.w.rs, 0, rows, scale_groups(n))
                        : RAD_NONE);
        return;
    }
    /* Stock v2.6.0 hc_write_read (kRadSo_295, 12 operands):
     * h, w, mix_down, mix_up, inject_w?, x (INOUT), inj?, q?, scale?, rq?, rscale?, inj_prev. */
    RAD_ISSUE_N(c_, op, rows,
                brow_slice(prev.w.h,   0, rows, prev.hn()),
                RAD_W(next.w_norm), RAD_W(next.w_down), RAD_W(next.w_up),
                next.c.inject ? RAD_W(next.w_inj) : RAD_NONE,
                brow_slice(next.w.x.x, 0, rows, n),
                next.c.inject ? brow_slice(next.w.inj, 0, rows, next.c.hc) : RAD_NONE,
                next.c.quant  ? brow_slice(next.xrot ? next.pq
                                           : next.c.codes_i8 ? next.w.x.q8 : next.w.x.q,
                                           0, rows, n) : RAD_NONE,
                next.c.quant  ? brow_slice(next.xrot ? next.ps
                                           : next.c.codes_i8 ? next.w.x.s8 : next.w.x.s,
                                           0, rows, scale_groups(n)) : RAD_NONE,
                (next.c.rotate || next.xrot)
                    ? brow_slice(next.xrot ? next.w.x.q8 : next.w.rq, 0, rows, n) : RAD_NONE,
                (next.c.rotate || next.xrot)
                    ? brow_slice(next.xrot ? next.w.x.s8 : next.w.rs, 0, rows, scale_groups(n))
                    : RAD_NONE,
                brow_slice(prev.w.inj, 0, rows, prev.c.hc));
}

#if !QWEN4_KTQ_DENSE
static void issue_gather_hc_write(RadCtx* c_, rad_op op, int64_t rows,
                                  const HyperConn& prev) {
    const HyperConn::GatherSrc& gs = prev.gsrc;
    const int64_t k = gs.top_k;
    const int64_t n = prev.g.n_embd;
    const bool shared = gs.sh && gs.sg;
    RAD_ISSUE_N(c_, op, rows,
                brows(gs.ye, rows * k), brow_slice(gs.ew, 0, rows, k),
                brows(gs.sorted, rows * k),
                shared ? brow_slice(gs.sh, 0, rows, n) : RAD_NONE,
                shared ? brow_slice(gs.sg, 0, rows, 1) : RAD_NONE,
                brow_slice(prev.w.x.x, 0, rows, n),
                brow_slice(prev.w.inj, 0, rows, prev.c.hc),
                brow_slice(prev.w.h,   0, rows, prev.hn()));
}

static void issue_gather_hc_write_read(RadCtx* c_, rad_op op, int64_t rows,
                                       const HyperConn& prev, const HyperConn& next) {
    const HyperConn::GatherSrc& gs = prev.gsrc;
    const int64_t k = gs.top_k;
    const int64_t n = prev.g.n_embd;
    const bool shared = gs.sh && gs.sg;
    RAD_ISSUE_N(c_, op, rows,
                brows(gs.ye, rows * k), brow_slice(gs.ew, 0, rows, k),
                brows(gs.sorted, rows * k),
                shared ? brow_slice(gs.sh, 0, rows, n) : RAD_NONE,
                shared ? brow_slice(gs.sg, 0, rows, 1) : RAD_NONE,
                brow_slice(prev.w.x.x, 0, rows, n),
                brow_slice(prev.w.inj, 0, rows, prev.c.hc),
                brow_slice(prev.w.h,   0, rows, prev.hn()),
                RAD_W(next.w_norm), RAD_W(next.w_down), RAD_W(next.w_up),
                next.c.inject ? RAD_W(next.w_inj) : RAD_NONE,
                brow_slice(next.w.x.x, 0, rows, n),
                next.c.inject ? brow_slice(next.w.inj, 0, rows, next.c.hc) : RAD_NONE,
                next.c.quant  ? brow_slice(next.xrot ? next.pq
                                           : next.c.codes_i8 ? next.w.x.q8 : next.w.x.q,
                                           0, rows, n) : RAD_NONE,
                next.c.quant  ? brow_slice(next.xrot ? next.ps
                                           : next.c.codes_i8 ? next.w.x.s8 : next.w.x.s,
                                           0, rows, scale_groups(n)) : RAD_NONE,
                (next.c.rotate || next.xrot)
                    ? brow_slice(next.xrot ? next.w.x.q8 : next.w.rq, 0, rows, n) : RAD_NONE,
                (next.c.rotate || next.xrot)
                    ? brow_slice(next.xrot ? next.w.x.s8 : next.w.rs, 0, rows, scale_groups(n))
                    : RAD_NONE);
}
#endif

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    KtqActScope act_scope(meta, QWEN4_KTQ_ARCH_ID);
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    /* the model's kernel options (ktq_kernel_opts.h): qwen4_ktq's row for every build of this source (int8_verify on),
     * read by the shared helpers below */
    const KtqKernelOpts kopts = ktq_kernel_opts_build(b, "qwen4_ktq", !ctx->shape_probe && ctx->rank == 0);
    KtqKernelOptsScope kopts_scope(&kopts);
    static thread_local Model probe_model;
    Model& m = ctx->shape_probe ? probe_model : g_model[rad_build_slot(ctx)];
    m = Model{};
    struct ProbeReset {
        Model* pm;
        ~ProbeReset() { if (pm) *pm = Model{}; }
    } probe_reset{ ctx->shape_probe ? &probe_model : nullptr };
    Names nm;

    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16,
                           /*arch_splits_ff=*/!QWEN4_KTQ_DENSE,
                           /*attn_world_ok=*/true));
    Geom& g = m.g;

    /* Qwen4-Exp / Qwen4-MoE RMSNorm uses (1 + weight); GDN output norm uses plain weight. */
    g.wadd    = 1.0f;
    g.wadd_qk = 1.0f;

    /* ---- GatedResidual (HyperConn) geometry. */
    m.hccfg.hc      = meta_int_q4(meta, "hc_count", 0);
    m.hccfg.lowrank = meta_int_q4(meta, "hc_lowrank", 0);
    if (m.hccfg.hc <= 1 || m.hccfg.lowrank <= 0) {
        std::fprintf(stderr,
                     "radiance: %s: gated residual requires hc_count > 1 and hc_lowrank > 0 "
                     "(got hc_count=%lld, hc_lowrank=%lld)\n",
                     QWEN4_KTQ_ARCH_ID, (long long)m.hccfg.hc, (long long)m.hccfg.lowrank);
        return RAD_E_INVAL;
    }
    /* KTQ projections and routed experts read BF16 directly: no FP8/I8 codes from hc_read. */
    m.hccfg.quant  = 0;
    m.hccfg.reduce = 1;
    const int64_t HN = m.hccfg.hc * g.n_embd;

    /* ---- Partial rotary width (default 0.25 -> 64 of 256). */
    {
        const double pr = rad_meta_getf(meta, "text_config.rope_parameters.partial_rotary_factor",
                          rad_meta_getf(meta, "rope_parameters.partial_rotary_factor",
                          rad_meta_getf(meta, "partial_rotary_factor", 1.0)));
        m.n_rot = (int64_t)((double)g.head_dim * pr);
        if (m.n_rot <= 0 || m.n_rot > g.head_dim || (m.n_rot % 2)) {
            std::fprintf(stderr,
                         "radiance: %s: partial_rotary_factor %.6g of head_dim %lld gives %lld "
                         "rotary dims (must be even in (0, head_dim])\n",
                         QWEN4_KTQ_ARCH_ID, pr, (long long)g.head_dim, (long long)m.n_rot);
            return RAD_E_INVAL;
        }
    }
    RAD_ARCH_TRY(yarn_from(g, meta, "", m.n_rot));

    /* ---- Hybrid layer schedule (linear_attention vs full/QSA/indexed attention). */
    std::vector<int> is_full;
    RAD_ARCH_TRY(build_layer_schedule(meta, g.n_layer, &is_full));
    int64_t n_full = 0, n_linear = 0;
    for (int f : is_full) {
        if (f) ++n_full;
        else   ++n_linear;
    }

    /* ---- Gated DeltaNet geometry. */
    {
        GdnHcKTQ::Config& gc = m.gcfg;
        const int64_t nk = meta_int_q4(meta, "ssm.key_head_count",
                           meta_int_q4(meta, "linear_num_key_heads", 0));
        const int64_t nv = meta_int_q4(meta, "ssm.value_head_count",
                           meta_int_q4(meta, "linear_num_value_heads", 0));
        gc.head_k     = meta_int_q4(meta, "ssm.key_head_dim",
                        meta_int_q4(meta, "linear_key_head_dim", 0));
        gc.head_v     = meta_int_q4(meta, "ssm.value_head_dim",
                        meta_int_q4(meta, "linear_value_head_dim", 0));
        gc.conv_width = meta_int_q4(meta, "ssm.conv_kernel",
                        meta_int_q4(meta, "linear_conv_kernel_dim", 4));
        gc.chunk      = 64;

        const char* ogt = meta_str_q4(meta, "output_gate_type", nullptr);
        if (!ogt || !*ogt) ogt = meta_str_q4(meta, "hidden_act", "silu");
        if (!std::strcmp(ogt, "sigmoid")) gc.act = "sigmoid";
        else if (!std::strcmp(ogt, "silu")) gc.act = "silu";
        else {
            std::fprintf(stderr,
                         "radiance: %s: output_gate_type '%s' is unsupported (expected sigmoid "
                         "or silu)\n", QWEN4_KTQ_ARCH_ID, ogt);
            return RAD_E_INVAL;
        }

        if (n_linear > 0) {
            if (nk <= 0 || nv <= 0 || gc.head_k <= 0 || gc.head_v <= 0 || gc.conv_width <= 0) {
                std::fprintf(stderr, "radiance: %s: missing linear_attention dimensions\n",
                             QWEN4_KTQ_ARCH_ID);
                return RAD_E_INVAL;
            }
            if ((nk % g.world) != 0 || (nv % g.world) != 0) {
                std::fprintf(stderr,
                             "radiance: %s: linear heads (k=%lld, v=%lld) must divide evenly "
                             "across world=%d\n",
                             QWEN4_KTQ_ARCH_ID, (long long)nk, (long long)nv, g.world);
                return RAD_E_INVAL;
            }
            gc.n_head_k     = nk / g.world;
            gc.n_head_v     = nv / g.world;
            gc.n_head_v_all = nv;
            gc.a_rows       = gc.n_head_v;
            gc.b_rows       = gc.n_head_v;
        }
    }

    /* ---- PLE layer ids (1-indexed; must sit on linear_attention layers; absent in dense Qwen4). */
    std::vector<int64_t> ple_layers;
    RAD_ARCH_TRY(parse_ple_layer_ids(meta_str_q4(meta, "ple_layer_ids", nullptr),
                                     g.n_layer, &ple_layers));
#if QWEN4_KTQ_DENSE
    if (!ple_layers.empty()) {
        std::fprintf(stderr,
                     "radiance: %s: dense Qwen4 does not support PLE / n-gram tables "
                     "(ple_layer_ids has %zu entries)\n",
                     QWEN4_KTQ_ARCH_ID, ple_layers.size());
        return RAD_E_INVAL;
    }
#else
    for (int64_t pl : ple_layers) {
        if (is_full[(size_t)pl]) {
            std::fprintf(stderr,
                         "radiance: %s: PLE layer %lld (1-indexed %lld) is not a linear_attention "
                         "layer\n", QWEN4_KTQ_ARCH_ID, (long long)pl, (long long)(pl + 1));
            return RAD_E_INVAL;
        }
    }
#endif

    /* ---- QSA indexer geometry (optional; validated strictly when any field is present). */
    {
        const bool any_qsa =
            meta_has_q4(meta, "indexer_n_heads") || meta_has_q4(meta, "indexer_kv_heads") ||
            meta_has_q4(meta, "indexer_head_dim") || meta_has_q4(meta, "indexer_budget") ||
            meta_has_q4(meta, "indexer_compress_ratio");
        if (any_qsa) {
            const int64_t heads  = meta_int_q4(meta, "indexer_n_heads", 0);
            const int64_t kv_h   = meta_int_q4(meta, "indexer_kv_heads", 1);
            const int64_t hd     = meta_int_q4(meta, "indexer_head_dim", 0);
            const int64_t budget = meta_int_q4(meta, "indexer_budget", 0);
            const int64_t ratio  = meta_int_q4(meta, "indexer_compress_ratio", 0);
            if (heads <= 0 || hd <= 0 || budget <= 0 || ratio <= 0) {
                std::fprintf(stderr,
                             "radiance: %s: QSA config fields must all be positive "
                             "(heads=%lld, head_dim=%lld, budget=%lld, ratio=%lld)\n",
                             QWEN4_KTQ_ARCH_ID, (long long)heads, (long long)hd,
                             (long long)budget, (long long)ratio);
                return RAD_E_INVAL;
            }
            if (kv_h != 1) {
                std::fprintf(stderr,
                             "radiance: %s: QSA requires indexer_kv_heads=1 (got %lld)\n",
                             QWEN4_KTQ_ARCH_ID, (long long)kv_h);
                return RAD_E_INVAL;
            }
            if ((budget % ratio) != 0) {
                std::fprintf(stderr,
                             "radiance: %s: indexer_budget (%lld) must divide by "
                             "indexer_compress_ratio (%lld)\n",
                             QWEN4_KTQ_ARCH_ID, (long long)budget, (long long)ratio);
                return RAD_E_INVAL;
            }
            if (m.n_rot > hd) {
                std::fprintf(stderr,
                             "radiance: %s: rotary_dim (%lld) exceeds indexer_head_dim (%lld)\n",
                             QWEN4_KTQ_ARCH_ID, (long long)m.n_rot, (long long)hd);
                return RAD_E_INVAL;
            }
            m.has_qsa          = true;
            m.qsacfg.heads     = heads;
            m.qsacfg.head_dim  = hd;
            m.qsacfg.budget    = budget;
            m.qsacfg.ratio     = ratio;
            m.qsacfg.rot       = m.n_rot;
            m.qsacfg.topk      = budget / ratio;
            m.qsacfg.max_blocks = (g.max_ctx + ratio - 1) / ratio;
            m.qsacfg.max_work  = (g.max_tok + ratio - 1) / ratio + g.max_seqs;
            m.qsacfg.ring      = ratio + g.max_spec;
        }
    }

#if QWEN4_KTQ_DENSE
    /* ---- Dense SwiGLU MLP geometry check. */
    {
        const int64_t ne = meta_int_q4(meta, "expert_count", meta_int_q4(meta, "num_experts", 0));
        if (ne > 0) {
            std::fprintf(stderr,
                         "radiance: %s: checkpoint has %lld routed experts; use qwen4moe or "
                         "qwen4exp for MoE models\n",
                         QWEN4_KTQ_ARCH_ID, (long long)ne);
            return RAD_E_INVAL;
        }
        if (g.n_ff <= 0) {
            std::fprintf(stderr, "radiance: %s: invalid dense intermediate_size %lld\n",
                         QWEN4_KTQ_ARCH_ID, (long long)g.n_ff_all);
            return RAD_E_INVAL;
        }
        /* Keep g.w_bf16 = true for stock helpers (QsaIndexer, HyperConn): KTQ projections
         * read BF16 activations directly without FP8/I8 activation quantization. */
        g.w_bf16 = true;
    }

    rad_note(b, "%s: dense gated residual %lld x %lld (%lld wide), lowrank %lld; %lld linear + "
                "%lld full layers; intermediate %lld (rank %lld); QSA %s",
             QWEN4_KTQ_ARCH_ID, (long long)m.hccfg.hc, (long long)g.n_embd, (long long)HN,
             (long long)m.hccfg.lowrank, (long long)n_linear, (long long)n_full,
             (long long)g.n_ff_all, (long long)g.n_ff, m.has_qsa ? "on" : "off");
#else
    /* ---- Routed MoE geometry and KTQ expert probe. */
    {
        MoeQKTQ::Config& mc = m.moecfg;
        mc.n_expert     = meta_int_q4(meta, "expert_count", meta_int_q4(meta, "num_experts", 0));
        mc.top_k        = meta_int_q4(meta, "expert_used_count",
                          meta_int_q4(meta, "num_experts_per_tok", 0));
        mc.n_ff_shared  = meta_int_q4(meta, "shared_expert_intermediate_size", 0);
        mc.norm_topk    = meta_int_q4(meta, "norm_topk_prob", 1) ? 1 : 0;
        mc.rows         = g.max_tok < 2048 ? g.max_tok : 2048;
        mc.n_expert_all = mc.n_expert;

        if (mc.n_expert <= 0 || mc.top_k <= 0 || mc.top_k > mc.n_expert) {
            std::fprintf(stderr,
                         "radiance: %s: invalid MoE counts (num_experts=%lld, top_k=%lld)\n",
                         QWEN4_KTQ_ARCH_ID, (long long)mc.n_expert, (long long)mc.top_k);
            return RAD_E_INVAL;
        }
        if (g.n_ff_all <= 0 || (g.n_ff_all % 128) != 0) {
            std::fprintf(stderr,
                         "radiance: %s: moe_intermediate_size %lld must be a positive multiple "
                         "of 128 for KTQ experts\n",
                         QWEN4_KTQ_ARCH_ID, (long long)g.n_ff_all);
            return RAD_E_INVAL;
        }
        if (mc.n_ff_shared < 0) {
            std::fprintf(stderr,
                         "radiance: %s: shared_expert_intermediate_size %lld is invalid\n",
                         QWEN4_KTQ_ARCH_ID, (long long)mc.n_ff_shared);
            return RAD_E_INVAL;
        }

        /* Probe layer 0 expert 0 to verify KTQ (format 15) records. */
        mc.probed_expert = 0;
        {
            MoeQKTQ::Src ps{};
            RAD_ARCH_TRY(moe_qktq_expert_sources(b, nm, "format",
                                                  "model.language_model.layers.0.mlp.experts",
                                                  &ps));
            RAD_ARCH_TRY(MoeQKTQ::probe(b, nm, 0, ps, &mc));
        }
        if (!mc.expert_ktqi) {
            std::fprintf(stderr,
                         "radiance: %s: layer 0 routed experts are not ktqi records (format 15); "
                         "convert routed experts with a KTQ mad recipe\n",
                         QWEN4_KTQ_ARCH_ID);
            return RAD_E_DTYPE;
        }
        /* Keep g.w_bf16 = true for stock helpers (QsaIndexer, PleLayer, MoeQKTQ bf16 shared arm):
         * KTQ blocks read BF16 activations directly without FP8/I8 quantization. */
        g.w_bf16 = true;

        /* TP split for KTQ routed experts:
         * 1. TP1: whole experts at full width.
         * 2. Width-sharded TP when F_all divides evenly by 128 * world (512 on TP2/TP4 -> 256/128):
         *    zero routing load imbalance across ranks.
         * 3. Whole-expert EP fallback when F_all does not divide by 128 * world (640 on TP2/TP4)
         *    and E divides evenly by world. */
        const bool whole_env = experts_whole_env();
        if (g.world == 1) {
            mc.n_ff_exp    = g.n_ff_all;
            mc.expert_base = 0;
        } else if ((g.n_ff_all % (128 * g.world)) == 0 && !whole_env) {
            mc.n_ff_exp    = g.n_ff_all / g.world;
            mc.expert_base = 0;
            mc.n_expert    = mc.n_expert_all;
            rad_note(b, "%s: TP%d width-sharded KTQ experts: %lld experts x %lld per rank "
                        "(full %lld)",
                     QWEN4_KTQ_ARCH_ID, g.world, (long long)mc.n_expert,
                     (long long)mc.n_ff_exp, (long long)g.n_ff_all);
        } else if ((mc.n_expert_all % g.world) == 0 && ((mc.n_expert_all / g.world) % 2) == 0) {
            const int64_t per = mc.n_expert_all / g.world;
            mc.n_ff_exp    = g.n_ff_all;
            mc.n_expert    = per;
            mc.expert_base = (int64_t)g.rank * per;
            rad_note(b, "%s: TP%d expert-parallel KTQ experts: rank %d owns [%lld, %lld) "
                        "of %lld whole (width %lld)",
                     QWEN4_KTQ_ARCH_ID, g.world, g.rank, (long long)mc.expert_base,
                     (long long)(mc.expert_base + mc.n_expert), (long long)mc.n_expert_all,
                     (long long)mc.n_ff_exp);
        } else {
            std::fprintf(stderr,
                         "radiance: %s: TP%d cannot split %lld experts of width %lld evenly "
                         "(EP requires an even expert count per rank)\n",
                         QWEN4_KTQ_ARCH_ID, g.world, (long long)mc.n_expert_all,
                         (long long)g.n_ff_all);
            return RAD_E_INVAL;
        }

        if (mc.n_ff_shared > 0 && g.world > 1) {
            if ((mc.n_ff_shared % g.world) == 0) {
                mc.n_ff_shared /= g.world;
            } else {
                std::fprintf(stderr,
                             "radiance: %s: shared_expert_intermediate_size %lld does not divide "
                             "by world=%d\n",
                             QWEN4_KTQ_ARCH_ID, (long long)mc.n_ff_shared, g.world);
                return RAD_E_INVAL;
            }
        }
    }

    rad_note(b, "%s: gated residual %lld x %lld (%lld wide), lowrank %lld; %lld linear + %lld "
                "full layers; QSA %s; PLE layers %zu",
             QWEN4_KTQ_ARCH_ID, (long long)m.hccfg.hc, (long long)g.n_embd, (long long)HN,
             (long long)m.hccfg.lowrank, (long long)n_linear, (long long)n_full,
             m.has_qsa ? "on" : "off", ple_layers.size());
#endif

    /* ---- KV cache groups. */
    bool rotated_kv = false;
    if (n_full > 0) {
        RadKVGroupDecl fd{};
        fd.kind      = RAD_KV_FULL;
        fd.dtype     = rad_kv_cache_dtype_i4r(ctx, RAD_BF16);
        if (fd.dtype == RAD_DT_INVALID) return RAD_E_UNSUPPORTED;
        rotated_kv   = (fd.dtype == RAD_I4R || fd.dtype == RAD_I6R);
        if (rotated_kv) {
            const int64_t gqa = g.gqa();
            const bool gqa_ok = (gqa == 4 || gqa == 6 || gqa == 8 || gqa == 12);
            if (g.head_dim != 256 || !gqa_ok) {
                std::fprintf(stderr,
                             "radiance: %s: --kv-cache-dtype %s requires head_dim=256 and "
                             "gqa in {4, 6, 8, 12} (got head_dim=%lld, gqa=%lld)\n",
                             QWEN4_KTQ_ARCH_ID, rad_dtype_name(fd.dtype),
                             (long long)g.head_dim, (long long)gqa);
                return RAD_E_UNSUPPORTED;
            }
            if (m.has_qsa && m.qsacfg.ratio != 4) {
                std::fprintf(stderr,
                             "radiance: %s: --kv-cache-dtype %s requires block_size=4 "
                             "(got indexer_compress_ratio=%lld)\n",
                             QWEN4_KTQ_ARCH_ID, rad_dtype_name(fd.dtype),
                             (long long)m.qsacfg.ratio);
                return RAD_E_UNSUPPORTED;
            }
        }
        fd.n_head_kv = g.n_head_kv;
        fd.head_dim  = g.head_dim;
        m.kv_full = rad_decl_kv_group(b, nm.f("kv_attn"), &fd);
        g.kv_dtype = rad_dtype_name(fd.dtype);
        if (!m.kv_full) return RAD_E_INVAL;

        if (m.has_qsa) {
            RadKVGroupDecl td{};
            td.kind         = RAD_KV_LINEAR;
            td.dtype        = g.act_dtype;
            td.n_head_kv    = 1;
            td.state_dim[0] = m.qsacfg.ring;
            td.state_dim[1] = m.qsacfg.head_dim;
            m.kv_qsa_tail = rad_decl_kv_group(b, nm.f("kv_qsa_tail"), &td);
            if (!m.kv_qsa_tail) return RAD_E_INVAL;
            m.qsacfg.kv_tail = m.kv_qsa_tail;
        }
    }
    if (n_linear > 0) {
        RadKVGroupDecl sd{};
        sd.kind         = RAD_KV_LINEAR;
        sd.dtype        = ctx->state_dtype == RAD_F16 ? RAD_F16 : RAD_F32;
        if (sd.dtype == RAD_F16)
            rad_note(b, "%s: GDN state cache f16 (--state-cache-dtype f16)", QWEN4_KTQ_ARCH_ID);
        sd.n_head_kv    = m.gcfg.n_head_v;
        sd.state_dim[0] = m.gcfg.head_v;
        sd.state_dim[1] = m.gcfg.head_k;
        m.kv_state = rad_decl_kv_group(b, nm.f("kv_gdn_state"), &sd);

        RadKVGroupDecl cd{};
        cd.kind       = RAD_KV_CONV;
        cd.dtype      = RAD_BF16;
        cd.n_head_kv  = 2 * m.gcfg.n_head_k + m.gcfg.n_head_v;
        cd.head_dim   = m.gcfg.head_k;
        cd.conv_width = m.gcfg.conv_width;
        m.kv_conv = rad_decl_kv_group(b, nm.f("kv_gdn_conv"), &cd);
        if (!m.kv_state || !m.kv_conv) return RAD_E_INVAL;
    }

    const char* pre = "model.language_model.layers";
    m.layers.resize((size_t)g.n_layer);

#if !QWEN4_KTQ_DENSE
    /* Probe dense trunk format (hybrid i8a8h vs pure-KTQ / BF16) before declaring buffers
     * and HyperConn reads. Pure-KTQ containers leave trunk_i8=false and g.w_bf16=true. */
    {
        for (int64_t l = 0; l < g.n_layer; ++l) {
            if (!is_full[(size_t)l]) continue;
            const char* qg_wn  = nm.f("blk.%lld.attn_qg.weight", (long long)l);
            const char* qg_src = nm.ckpt("%s.%lld.self_attn.q_proj.weight", pre, (long long)l);
            RAD_ARCH_TRY(map_copy(b, qg_wn, qg_src));
            m.layers[(size_t)l].attn.qg_lin.mapped = true;
            RadEncoding enc{};
            if (weight_enc(b, qg_wn, &enc) && !ktqi_encoding_is(&enc) &&
                (linear_is_w8h(enc) || linear_is_wnh(enc))) {
                if (linear_w8h_group(enc) != RAD_SCALE_GROUP) {
                    std::fprintf(stderr,
                                 "radiance: %s: rotated int8 trunk requires scale group %d "
                                 "(got %lld)\n",
                                 QWEN4_KTQ_ARCH_ID, RAD_SCALE_GROUP,
                                 (long long)linear_w8h_group(enc));
                    return RAD_E_UNSUPPORTED;
                }
                m.trunk_i8      = true;
                m.trunk_rot     = true;
                m.gcfg.trunk_i8 = true;
                g.w_bf16        = false;
                m.hccfg.quant   = 1;
                m.hccfg.codes_i8 = 1;
            }
            break;
        }
        if (m.trunk_i8 && n_linear > 0) {
            for (int64_t l = 0; l < g.n_layer; ++l) {
                if (is_full[(size_t)l]) continue;
                const char* inz_wn = nm.f("blk.%lld.ssm_inz.weight", (long long)l);
                const char* qkv_wn = nm.f("blk.%lld.ssm_qkv.weight", (long long)l);
                RadEncoding enc{};
                if (weight_enc(b, inz_wn, &enc)) {
                    m.gcfg.fused_inz = true;
                } else if (weight_enc(b, qkv_wn, &enc)) {
                    m.gcfg.fused_inz = false;
                } else {
                    /* Neither name is present in a pre-built container (e.g. rad-convert):
                     * default hybrid i8a8h trunks to stock fused ssm_inz + ssm_ab. */
                    m.gcfg.fused_inz = true;
                }
                break;
            }
        }
        if (m.trunk_i8) {
            rad_note(b, "%s: hybrid rotated int8 trunk (i8a8h, %s GDN input)",
                     QWEN4_KTQ_ARCH_ID,
                     m.gcfg.fused_inz ? "fused ssm_inz + ssm_ab" : "split ssm_qkv/z");
        }
    }
#endif
    /* Pure-KTQ GDN BF16 ssm_ab concat probe:
     * - Existing container with blk.<l>.ssm_ab.weight (plain BF16): use fused BF16 ssm_ab.
     * - Existing container with blk.<l>.ssm_a.weight (split): stay split for backward compat.
     * - New conversion (rad-convert, neither present): default to fused BF16 ssm_ab. */
    if (!m.trunk_i8 && n_linear > 0) {
        for (int64_t l = 0; l < g.n_layer; ++l) {
            if (is_full[(size_t)l]) continue;
            const char* ab_wn = nm.f("blk.%lld.ssm_ab.weight", (long long)l);
            const char* a_wn  = nm.f("blk.%lld.ssm_a.weight",  (long long)l);
            RadEncoding enc{};
            if (weight_enc(b, ab_wn, &enc)) {
                m.gcfg.fused_ab_bf16 = !ktqi_encoding_is(&enc);
            } else if (weight_enc(b, a_wn, &enc)) {
                m.gcfg.fused_ab_bf16 = false;
            } else {
                m.gcfg.fused_ab_bf16 = true;
            }
            break;
        }
    }

    /* ---- Embeddings and LM head. */
    const bool tied = meta_int_q4(meta, "tie_word_embeddings", 0) != 0;
    RAD_ARCH_TRY(map_copy(b, "token_embd.weight", "model.language_model.embed_tokens.weight"));
    m.w_tok = decl_w(b, "token_embd.weight", RAD_BF16, {g.n_vocab, g.n_embd},
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    if (!m.w_tok) return RAD_E_INVAL;

    const char* lm_src = tied ? "model.language_model.embed_tokens.weight" : "lm_head.weight";
    RAD_ARCH_TRY(map_copy(b, "output.weight", lm_src));
    {
        RadEncoding lm_enc{};
        const bool lm_ktq = weight_enc(b, "output.weight", &lm_enc) && ktqi_encoding_is(&lm_enc);
        if (lm_ktq) {
            RAD_ARCH_TRY(decl_ktq_weight(b, "output.weight", g.n_vocab, g.n_embd,
                                         RAD_SHARD_ROW, grp_model(), 0, nullptr, &m.wt_lm_head,
                                         g.world));
            m.lm_head_dtype = RAD_BF16;
        } else {
            m.lm_head_dtype = weight_codes_dtype(b, "output.weight", RAD_BF16);
            m.wt_lm_head = KtqDenseWeight{};
            m.wt_lm_head.w_bf16 = decl_w(b, "output.weight", m.lm_head_dtype,
                                         {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB,
                                         RAD_SHARD_ROW, grp_model());
            if (!m.wt_lm_head.w_bf16) return RAD_E_INVAL;
        }
    }
    if (g.world > 1) {
        RAD_ARCH_TRY(rad_weight_shard_span(b, m.w_tok, g.vocab_off, g.vocab_off + g.n_vocab));
        if (!m.wt_lm_head.is_ktq && m.wt_lm_head.w_bf16) {
            RAD_ARCH_TRY(rad_weight_shard_span(b, m.wt_lm_head.w_bf16,
                                               g.vocab_off, g.vocab_off + g.n_vocab));
        }
    }

    /* ---- Media vision tower check (BF16). */
    m.media = VisionTower::present(meta) && ctx->max_enc_patches > 0;

    /* ---- Working buffers. */
    const int64_t T  = g.max_tok;
#if !QWEN4_KTQ_DENSE
    const int64_t ER = m.moecfg.rows * m.moecfg.top_k;
#endif
    const int64_t q_dim    = g.q_dim();
    const int64_t kv_dim   = g.kv_dim();
    const int64_t conv_dim = m.gcfg.conv_dim();
    const int64_t v_dim    = m.gcfg.v_dim();

    m.b_h      = decl_b(b, nm.f("hc_stream"), g.act_dtype, {T, HN});
    m.a_x.x    = decl_b(b, nm.f("block_x"),   g.act_dtype, {T, g.n_embd});
    if (m.trunk_i8) {
        RAD_ARCH_TRY(m.a_x.declare_qs(b, nm, g, "block_x", g.n_embd, 0, true, false));
        m.a_x.q8_fed = true;
        m.a_x.q8_rot = m.trunk_rot;
    }
    m.b_inj    = decl_b(b, nm.f("hc_inj"),    g.act_dtype, {T, m.hccfg.hc});
    m.b_inj2   = decl_b(b, nm.f("hc_inj2"),   g.act_dtype, {T, m.hccfg.hc});
    m.b_hout   = decl_b(b, nm.f("hout"),      g.act_dtype, {g.max_logit_rows, g.n_embd});
    const int64_t lcols = (m.wt_lm_head.is_ktq && m.wt_lm_head.replicated)
                              ? g.n_vocab_all : g.n_vocab;
    m.b_logits = decl_b(b, nm.f("logits"), RAD_F32, {g.max_logit_rows, lcols});
    if (!m.b_h || !m.a_x.x || !m.b_inj || !m.b_inj2 || !m.b_hout || !m.b_logits) return RAD_E_INVAL;
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    /* ---- DFlash2 trunk taps (declared before layers so dflash_src stays live across taps). */
    if (ctx->max_spec > 0 && dflash_kind(meta) == 2) {
        const char* aux = rad_meta_gets(meta, "draft.aux_hidden_state_layer_ids", nullptr);
        if (aux) {
            int raw[Model::MAX_TAPS];
            const int m_aux = parse_layer_ids(aux, g.n_layer + 1, raw, Model::MAX_TAPS);
            m.n_taps = 0;
            for (int i = 0; i < m_aux; ++i) {
                if (raw[i] < 1) {
                    std::fprintf(stderr,
                                 "radiance: %s: DFlash2 drafter taps aux hidden state 0 "
                                 "before layer 0\n", QWEN4_KTQ_ARCH_ID);
                    return RAD_E_UNSUPPORTED;
                }
                m.tap_layer[m.n_taps++] = raw[i] - 1;
            }
        } else {
            const char* ids = rad_meta_gets(meta, "draft.dflash_config.target_layer_ids", nullptr);
            if (!ids) ids = rad_meta_gets(meta, "draft.target_layer_ids", nullptr);
            m.n_taps = parse_layer_ids(ids, g.n_layer, m.tap_layer, Model::MAX_TAPS);
        }
        if (m.n_taps > 0) {
            for (int t = 0; t < m.n_taps; ++t)
                if (m.tap_layer[t] + 1 == (int)g.n_layer) m.has_tail_tap = true;
            m.b_dfsrc = decl_b(b, nm.f("dflash_src"), g.act_dtype,
                               {T, (int64_t)m.n_taps * g.n_embd});
            m.op_tap = rw(b, RAD_OP(b, "cast",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                         RAD_STR("from", g.dtype), RAD_STR("to", g.dtype)),
                              RAD_NOWEIGHTS),
                          {m.a_x.x}, {m.b_dfsrc});
            if (!m.b_dfsrc || !m.op_tap) return RAD_E_INVAL;
        }
    }

    if (n_full > 0) {
        m.b_qg     = decl_b(b, nm.f("attn_qg"),   g.act_dtype, {T, g.n_head, 2 * g.head_dim});
        m.b_k      = decl_b(b, nm.f("attn_k"),    g.act_dtype, {T, kv_dim});
        m.b_v      = decl_b(b, nm.f("attn_v"),    g.act_dtype, {T, kv_dim});
        m.b_q      = decl_b(b, nm.f("attn_q"),    g.act_dtype, {T, q_dim});
        m.b_gate   = decl_b(b, nm.f("attn_gate"), g.act_dtype, {T, q_dim});
        m.a_attn.x = decl_b(b, nm.f("attn_out"),  g.act_dtype, {T, q_dim});
        if (m.trunk_i8) {
            RAD_ARCH_TRY(m.a_attn.declare_qs(b, nm, g, "attn_out", q_dim, 0, true, false));
            m.a_attn.q8_fed = true;
            m.a_attn.q8_rot = m.trunk_rot;
        }
        if (!m.b_qg || !m.b_k || !m.b_v || !m.b_q || !m.b_gate || !m.a_attn.x) return RAD_E_INVAL;

        if (ktq_fuse_on(KTQ_FUSE_QK) && rad_op_declared(b, "rope_table")) {
            m.b_rope_cs = decl_b(b, nm.f("rope_cs"), RAD_F32, {rope_table_rows(g), m.n_rot});
            if (!m.b_rope_cs) return RAD_E_INVAL;
            m.op_rope_cs = rw(b, decl_rotary(b, g, "rope_table",
                                 RAD_PARAMS(RAD_RANGE("M", 1, qk_fuse_rows(g)),
                                            RAD_INT("rot", m.n_rot), RAD_F64("theta", g.theta),
                                            RAD_F64("scale", g.rope_scale), RAD_STR("dtype", "f32")),
                                 RAD_NOWEIGHTS),
                              {}, {m.b_rope_cs});
        }

        if (m.has_qsa) {
            const int64_t qk_w = (m.qsacfg.heads + 1) * m.qsacfg.head_dim;
            m.qsaw.qk    = decl_b(b, nm.f("qsa_qk"),    g.act_dtype, {T, qk_w});
            m.qsaw.q     = decl_b(b, nm.f("qsa_q"),     g.act_dtype,
                                  {T, m.qsacfg.heads * m.qsacfg.head_dim});
            m.qsaw.stage = decl_b(b, nm.f("qsa_stage"), g.act_dtype,
                                  {m.qsacfg.max_work * m.qsacfg.ratio, m.qsacfg.head_dim});
            m.qsaw.page  = decl_b(b, nm.f("qsa_page"),  RAD_I32, {m.qsacfg.max_work});
            /* Three position components per block under M-RoPE (arch/common/rad_qsa.h). */
            m.qsaw.bpos  = g.rope_mc
                ? decl_b(b, nm.f("qsa_bpos"), RAD_I32, {m.qsacfg.max_work, 3})
                : decl_b(b, nm.f("qsa_bpos"), RAD_I32, {m.qsacfg.max_work});
            m.qsaw.nc    = decl_b(b, nm.f("qsa_nc"),    RAD_I32, {g.max_seqs});
            m.qsaw.score = decl_b(b, nm.f("qsa_score"), RAD_F32, {T, m.qsacfg.max_blocks});
            m.qsaw.sel   = decl_b(b, nm.f("qsa_sel"),   RAD_I32, {T, m.qsacfg.topk + 1});
            m.qsaw.nsel  = decl_b(b, nm.f("qsa_nsel"),  RAD_I32, {T});
            m.qsaw.sequ  = decl_b(b, nm.f("qsa_sequ"),  RAD_I32, {T});
            m.qsaw.cos_sin = m.op_rope_cs ? m.b_rope_cs : 0;
            if (!m.qsaw.qk || !m.qsaw.q || !m.qsaw.stage || !m.qsaw.page || !m.qsaw.bpos ||
                !m.qsaw.nc || !m.qsaw.score || !m.qsaw.sel || !m.qsaw.nsel || !m.qsaw.sequ)
                return RAD_E_INVAL;
            /* Exclude QSA store_keys scratch buffers from arena sharing so deferred SideOps
             * stages can run behind attention launches safely. */
            RAD_ARCH_TRY(rad_buf_concurrent(b, m.qsaw.qk));
            RAD_ARCH_TRY(rad_buf_concurrent(b, m.qsaw.stage));
            RAD_ARCH_TRY(rad_buf_concurrent(b, m.qsaw.page));
            RAD_ARCH_TRY(rad_buf_concurrent(b, m.qsaw.bpos));
            RAD_ARCH_TRY(rad_buf_concurrent(b, m.qsaw.nc));
            m.qsa_defer = true;
        }
    }

    if (n_linear > 0) {
        const int64_t in_cols = m.gcfg.fused_inz ? (conv_dim + v_dim) : conv_dim;
        const bool fused_ab   = m.gcfg.fused_inz || m.gcfg.fused_ab_bf16;
        m.b_gin   = decl_b(b, nm.f("gdn_in"),   g.act_dtype, {T, in_cols});
        if (fused_ab) {
            m.b_gab = decl_b(b, nm.f("gdn_ab"), g.act_dtype, {T, m.gcfg.ab_dim()});
        } else {
            m.b_ga = decl_b(b, nm.f("gdn_a"), g.act_dtype, {T, m.gcfg.a_rows});
            m.b_gb = decl_b(b, nm.f("gdn_b"), g.act_dtype, {T, m.gcfg.b_rows});
        }
        if (!m.gcfg.fused_inz)
            m.b_gz = decl_b(b, nm.f("gdn_z"), g.act_dtype, {T, v_dim});
        m.b_gq    = decl_b(b, nm.f("gdn_q"),    g.act_dtype, {T, m.gcfg.n_head_k, m.gcfg.head_k});
        m.b_gk    = decl_b(b, nm.f("gdn_k"),    g.act_dtype, {T, m.gcfg.n_head_k, m.gcfg.head_k});
        m.b_gv    = decl_b(b, nm.f("gdn_v"),    g.act_dtype, {T, m.gcfg.n_head_v, m.gcfg.head_v});
        m.b_gdec  = decl_b(b, nm.f("gdn_gdec"), RAD_F32,     {T, m.gcfg.n_head_v});
        m.b_gbeta = decl_b(b, nm.f("gdn_beta"), RAD_F32,     {T, m.gcfg.n_head_v});
        m.b_gkkt  = decl_b(b, nm.f("gdn_kkt"),  RAD_BF16,    {T, m.gcfg.n_head_v, m.gcfg.chunk});
        m.a_go.x  = decl_b(b, nm.f("gdn_o"),    g.act_dtype, {T, m.gcfg.n_head_v, m.gcfg.head_v});
        if (m.trunk_i8) {
            RAD_ARCH_TRY(m.a_go.declare_qs(b, nm, g, "gdn_o", v_dim, 0, true, false));
            m.a_go.q8_fed = true;
            m.a_go.q8_rot = m.trunk_rot;
        }
        if (!m.b_gin || (!m.gcfg.fused_inz && !m.b_gz) ||
            (fused_ab ? !m.b_gab : (!m.b_ga || !m.b_gb)) ||
            !m.b_gq || !m.b_gk || !m.b_gv || !m.b_gdec || !m.b_gbeta || !m.b_gkkt || !m.a_go.x)
            return RAD_E_INVAL;
    }

#if QWEN4_KTQ_DENSE
    m.b_ffn_gu = decl_b(b, nm.f("ffn_gate_up"), g.act_dtype, {T, 2 * g.n_ff});
    m.b_ffn    = decl_b(b, nm.f("ffn_act"),     g.act_dtype, {T, g.n_ff});
    if (!m.b_ffn_gu || !m.b_ffn) return RAD_E_INVAL;
    m.aq.name     = nm.f("aq");
    m.aq.rows     = T;
    m.aq.width    = ktq_aq_row_width({ { g.n_embd, 3 }, { q_dim, 1 }, { g.n_ff, 1 } });
    m.aq.name_xb  = nm.f("aq_xb");
    m.aq.rows_xb  = std::min<int64_t>(T, KTQI_AQ_XB_ISSUE_ROWS);
    m.aq.width_xb = ktq_aq_xb_row_width({ { g.n_embd, 3 }, { q_dim, 1 }, { g.n_ff, 1 } });
#else
    m.b_rlogits = decl_b(b, nm.f("moe_logits"), g.act_dtype, {T, m.moecfg.n_expert_all});
    m.b_eids    = decl_b(b, nm.f("moe_ids"),    RAD_I32,     {T, m.moecfg.top_k});
    m.b_ew      = decl_b(b, nm.f("moe_ew"),     g.act_dtype, {T, m.moecfg.top_k});
    m.b_eoff    = decl_b(b, nm.f("moe_eoff"),   RAD_I32,     {m.moecfg.n_expert + 1});
    m.b_ecnt    = decl_b(b, nm.f("moe_ecnt"),   RAD_I32,
                         {g.n_layer + 1, m.moecfg.n_expert_all}, RAD_BUF_PERSIST);
    RAD_ARCH_TRY(rad_route_table(b, m.b_ecnt));
    m.b_sorted  = decl_b(b, nm.f("moe_sorted"), RAD_I32,     {ER});
    m.b_egu     = decl_b(b, nm.f("moe_egu"),    g.act_dtype, {ER, 2 * m.moecfg.n_ff_exp});
    m.a_eff.x   = decl_b(b, nm.f("moe_eff"),    g.act_dtype, {ER, m.moecfg.n_ff_exp});
    m.b_edn     = decl_b(b, nm.f("moe_edn"),    g.act_dtype, {ER, g.n_embd});
    m.b_emoe    = decl_b(b, nm.f("moe_out"),    g.act_dtype, {T, g.n_embd});
    if (!m.b_rlogits || !m.b_eids || !m.b_ew || !m.b_eoff || !m.b_ecnt || !m.b_sorted ||
        !m.b_egu || !m.a_eff.x || !m.b_edn || !m.b_emoe)
        return RAD_E_INVAL;

    if (m.moecfg.n_ff_shared > 0) {
        m.b_sgate = decl_b(b, nm.f("moe_sgate"), g.act_dtype, {T, 1});
        m.b_sgu   = decl_b(b, nm.f("moe_sgu"),   g.act_dtype, {T, 2 * m.moecfg.n_ff_shared});
        m.a_sff.x = decl_b(b, nm.f("moe_sff"),   g.act_dtype, {T, m.moecfg.n_ff_shared});
        if (m.trunk_i8) {
            RAD_ARCH_TRY(m.a_sff.declare_qs(b, nm, g, "moe_sff", m.moecfg.n_ff_shared, 0, true,
                                            false));
            m.a_sff.q8_fed = true;
            m.a_sff.q8_rot = m.trunk_rot;
        }
        m.b_sout  = decl_b(b, nm.f("moe_sout"),  g.act_dtype, {T, g.n_embd});
        if (!m.b_sgate || !m.b_sgu || !m.a_sff.x || !m.b_sout) return RAD_E_INVAL;
    }
    if (!m.trunk_i8) {
        const int64_t sh_w = m.moecfg.n_ff_shared > 0 ? m.moecfg.n_ff_shared : 128;
        m.aq.name     = nm.f("aq");
        m.aq.rows     = T;
        m.aq.width    = ktq_aq_row_width({ { g.n_embd, 3 }, { q_dim, 1 }, { sh_w, 1 } });
        m.aq.name_xb  = nm.f("aq_xb");
        m.aq.rows_xb  = std::min<int64_t>(T, KTQI_AQ_XB_ISSUE_ROWS);
        m.aq.width_xb = ktq_aq_xb_row_width({ { g.n_embd, 3 }, { q_dim, 1 }, { sh_w, 1 } });
    }
#endif

    /* ---- Embed + HyperConn stream entry. */
    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", g.n_embd),
                                  RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                  RAD_INT("vocab_offset", g.vocab_off)),
                       RAD_WEIGHTS(m.w_tok)),
                    {}, {m.a_x.x});
    if (m.media) RAD_ARCH_TRY(m.mrows.declare(b, T, g.n_embd, m.a_x.x));
    if (g.world > 1)
        m.op_embed_ar = decl_all_reduce_exact(b, g, m.a_x.x, g.n_embd, T, g.dtype);
    RAD_ARCH_TRY(m.enter.declare(b, g, m.hccfg.hc, m.a_x.x, m.b_h));

    /* ---- Control vector switch buffer (shared across layers). */
    const rad_buf proj_on = HcProject::declare_mask(b, nm.f("projection_on"), g, ctx->cvec);

    /* ---- Decoder layers. */
    HyperConn::Wire hw{};
    hw.h   = m.b_h;
    hw.x   = m.a_x;
    hw.inj = m.b_inj;

    AttnQsaKTQ::Wire aw{};
    aw.h       = m.a_x;
    aw.qg      = m.b_qg;
    aw.k       = m.b_k;
    aw.v       = m.b_v;
    aw.q       = m.b_q;
    aw.gate    = m.b_gate;
    aw.attn    = m.a_attn;
    aw.cos_sin = m.b_rope_cs;
    aw.aq      = m.trunk_i8 ? nullptr : &m.aq;

    GdnHcKTQ::Wire gw{};
    gw.h    = m.a_x;
    gw.in   = m.b_gin;
    gw.a    = m.b_ga;
    gw.b    = m.b_gb;
    gw.ab   = m.b_gab;
    gw.z    = m.b_gz;
    gw.q    = m.b_gq;
    gw.k    = m.b_gk;
    gw.v    = m.b_gv;
    gw.gdec = m.b_gdec;
    gw.beta = m.b_gbeta;
    gw.kkt  = m.b_gkkt;
    gw.o    = m.a_go;
    gw.aq   = m.trunk_i8 ? nullptr : &m.aq;

#if QWEN4_KTQ_DENSE
    MlpHcKTQ::Wire mw{};
    mw.h       = m.a_x.x;
    mw.gate_up = m.b_ffn_gu;
    mw.ffn     = m.b_ffn;
    mw.aq      = &m.aq;
#else
    MoeQKTQ::Wire mw{};
    mw.h          = m.a_x;
    mw.logits     = m.b_rlogits;
    mw.ids        = m.b_eids;
    mw.ew         = m.b_ew;
    mw.eoff       = m.b_eoff;
    mw.ecnt       = m.b_ecnt;
    mw.ecnt_pitch = m.moecfg.n_expert_all;
    mw.sorted     = m.b_sorted;
    mw.egu        = m.b_egu;
    mw.eff        = m.a_eff;
    mw.edn        = m.b_edn;
    mw.moe        = m.b_emoe;
    mw.sgate      = m.b_sgate;
    mw.sgu        = m.b_sgu;
    mw.sff        = m.a_sff;
    mw.sout       = m.b_sout;
    mw.aq         = m.trunk_i8 ? nullptr : &m.aq;
#endif

    for (int64_t l = 0; l < g.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        lay.full = is_full[(size_t)l];

#if !QWEN4_KTQ_DENSE
        /* PLE runs before attn_hyper_connection reads the wide stream. */
        if (std::binary_search(ple_layers.begin(), ple_layers.end(), l)) {
            PleLayer::Config pc{};
            pc.hc         = m.hccfg.hc;
            pc.embed_dim  = meta_int_q4(meta, "ple_embed_dim", g.n_embd);
            pc.ngram      = meta_int_q4(meta, "ngram_size", 3);
            const int64_t per_ngram = meta_int_q4(meta, "heads_per_ngram", 8);
            pc.heads      = (pc.ngram - 1) * per_ngram;
            pc.eos        = meta_int_q4(meta, "eos_token_id", -1);
            pc.shards     = meta_int_q4(meta, "split_ngram_parts", 512);
            pc.conv_width = meta_int_q4(meta, "ple_conv_kernel_size", 4);
            pc.dilation   = pc.ngram;
            pc.rows       = ngram_table_rows(
                meta_int_q4(meta, "ngram_vocab_size_base", 20000000),
                pc.heads,
                meta_int_q4(meta, "make_ngram_vocab_size_divisible_by", 128));

            PleLayer::Wire pw{};
            pw.h = m.b_h;
            PleLayer::Src ps{};
            ps.shard_prefix = nm.ckpt("%s.%lld.ple.ple_embedding.ngram_embedding.shard_",
                                      pre, (long long)l);
            ps.shard_suffix = ".weight";
            ps.mult         = nm.ckpt("%s.%lld.ple.ple_embedding.layer_multipliers",
                                      pre, (long long)l);
            ps.vocab_sizes  = nm.ckpt("%s.%lld.ple.ple_embedding.ngram_heads_vocab_sizes",
                                      pre, (long long)l);
            ps.offsets      = nm.ckpt("%s.%lld.ple.ple_embedding.ngram_heads_offsets",
                                      pre, (long long)l);
            ps.key_proj     = nm.ckpt("%s.%lld.ple.key_proj.weight",   pre, (long long)l);
            ps.value_proj   = nm.ckpt("%s.%lld.ple.value_proj.weight", pre, (long long)l);
            ps.norm_key     = nm.ckpt("%s.%lld.ple.norm_key.weight",   pre, (long long)l);
            ps.norm_query   = nm.ckpt("%s.%lld.ple.norm_query.weight", pre, (long long)l);
            ps.norm_conv    = nm.ckpt("%s.%lld.ple.norm_conv.weight",  pre, (long long)l);
            ps.conv1d       = nm.ckpt("%s.%lld.ple.conv1d.weight",     pre, (long long)l);

            m.ples.push_back(PleEntry{l, PleLayer{}});
            RAD_ARCH_TRY(m.ples.back().ple.declare(b, nm, g, pc, (int)l, pw, ps));
        }
#endif

        HyperConn::Src mixs{};
        mixs.norm     = nm.ckpt("%s.%lld.attn_hyper_connection.hc_norm.weight", pre, (long long)l);
        mixs.mix_down = nm.ckpt("%s.%lld.attn_hyper_connection.input_mix_weight_down.weight",
                                pre, (long long)l);
        mixs.mix_up   = nm.ckpt("%s.%lld.attn_hyper_connection.input_mix_weight_up.weight",
                                pre, (long long)l);
        mixs.inject_w = nm.ckpt("%s.%lld.attn_hyper_connection.block_inject_weight.weight",
                                pre, (long long)l);
        RAD_ARCH_TRY(lay.hc_mix.declare(b, nm, g, nm.f("blk.%lld.attn_hc", (long long)l),
                                        m.hccfg, hw, mixs));

        /* Fused BF16 HyperConn junction from previous layer's FFN into this layer's attn/GDN
         * (skipped when a PLE sits on this layer between prev hc_ffn.write and this hc_mix.read). */
        if (l > 0 && !std::binary_search(ple_layers.begin(), ple_layers.end(), l)) {
            Layer& prev = m.layers[(size_t)(l - 1)];
            const int64_t jrows = std::min<int64_t>(g.max_tok, kHcJunctionMaxRows);
#if QWEN4_KTQ_DENSE
            if (g.world == 1 || g.world == 2) {
                const bool use_ar = (g.world == 2);
                prev.op_ffn_to_next = decl_hc_write_read(b, g, prev.hc_ffn, lay.hc_mix,
                                                         jrows, use_ar);
                if (prev.op_ffn_to_next) {
                    prev.ffn_next_rows = jrows;
                    prev.ffn_next_ar   = use_ar;
                }
            }
#else
            const bool can_gather = !prev.mlp.op_combine && !prev.mlp.gather_q8 &&
                                    !prev.mlp.gather_inv;
            if (g.world == 1 && can_gather && prev.op_gather_write != 0) {
                const int64_t grows = std::min<int64_t>(jrows, prev.gather_write_rows);
                prev.op_ffn_to_next = decl_gather_hc_write_read(
                    b, g, prev.hc_ffn, prev.hc_ffn.gsrc, lay.hc_mix, grows, false);
                if (prev.op_ffn_to_next) {
                    prev.ffn_next_rows   = grows;
                    prev.ffn_next_gather = true;
                    prev.ffn_next_ar     = false;
                }
            } else if (g.world == 2 && can_gather && prev.hc_ffn.gather_rows > 0) {
                const int64_t grows = std::min<int64_t>(jrows, prev.hc_ffn.gather_rows);
                prev.op_ffn_to_next = decl_gather_hc_write_read(
                    b, g, prev.hc_ffn, prev.hc_ffn.gsrc, lay.hc_mix, grows, true);
                if (prev.op_ffn_to_next) {
                    prev.ffn_next_rows   = grows;
                    prev.ffn_next_gather = true;
                    prev.ffn_next_ar     = true;
                }
            } else if (g.world == 1 || g.world == 2) {
                const bool use_ar = (g.world == 2);
                prev.op_ffn_to_next = decl_hc_write_read(b, g, prev.hc_ffn, lay.hc_mix,
                                                         jrows, use_ar);
                if (prev.op_ffn_to_next) {
                    prev.ffn_next_rows   = jrows;
                    prev.ffn_next_gather = false;
                    prev.ffn_next_ar     = use_ar;
                }
            }
#endif
        }

        if (lay.full) {
            AttnQsaKTQ::Src as{};
            as.qg     = nm.ckpt("%s.%lld.self_attn.q_proj.weight", pre, (long long)l);
            as.k      = nm.ckpt("%s.%lld.self_attn.k_proj.weight", pre, (long long)l);
            as.v      = nm.ckpt("%s.%lld.self_attn.v_proj.weight", pre, (long long)l);
            as.q_norm = nm.ckpt("%s.%lld.self_attn.q_norm.weight", pre, (long long)l);
            as.k_norm = nm.ckpt("%s.%lld.self_attn.k_norm.weight", pre, (long long)l);
            as.o      = nm.ckpt("%s.%lld.self_attn.o_proj.weight", pre, (long long)l);

            lay.attn.kv_block = m.has_qsa ? m.qsacfg.ratio : (rotated_kv ? 4 : RAD_KV_BLOCK);
            lay.attn.kv_first_rows = kPrefetchRows;
            if (m.has_qsa) {
                lay.attn.qsa_sel        = m.qsaw.sel;
                lay.attn.qsa_nsel       = m.qsaw.nsel;
                lay.attn.qsa_sequ       = m.qsaw.sequ;
                lay.attn.qsa_topk       = m.qsacfg.topk;
                lay.attn.qsa_exact_to   = m.qsacfg.budget + m.qsacfg.ratio - 1;
                lay.attn.qsa_table_rows = true;
                lay.attn.qsa_exact_host = true;
            }
            lay.attn.trunk_i8 = m.trunk_i8;
            RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv_full));
            RAD_ARCH_TRY(lay.attn.declare(b, nm, g, (int)l, m.kv_full, m.n_rot, aw, as));

            if (m.has_qsa) {
                QsaIndexer::Config qc = m.qsacfg;
                qc.mode     = lay.attn.mode;
                qc.qk_proj  = nm.ckpt("%s.%lld.self_attn.indexer.index_qk_proj.weight",
                                      pre, (long long)l);
                qc.q_norm   = nm.ckpt("%s.%lld.self_attn.indexer.q_layernorm.weight",
                                      pre, (long long)l);
                qc.k_norm   = nm.ckpt("%s.%lld.self_attn.indexer.k_layernorm.weight",
                                      pre, (long long)l);
                qc.kv_attn  = m.kv_full;
                qc.emit_sel = true;
                RAD_ARCH_TRY(lay.qsa.declare(b, nm, g, (int)l, qc, m.qsaw, m.a_x, &m.kv_qsa_bkey));
            }
        } else {
            GdnHcKTQ::Src gs{};
            gs.in_qkv   = nm.ckpt("%s.%lld.linear_attn.in_proj_qkv.weight", pre, (long long)l);
            gs.in_z     = nm.ckpt("%s.%lld.linear_attn.in_proj_z.weight",   pre, (long long)l);
            gs.in_a     = nm.ckpt("%s.%lld.linear_attn.in_proj_a.weight",   pre, (long long)l);
            gs.in_b     = nm.ckpt("%s.%lld.linear_attn.in_proj_b.weight",   pre, (long long)l);
            gs.conv1d   = nm.ckpt("%s.%lld.linear_attn.conv1d.weight",      pre, (long long)l);
            gs.a_log    = nm.ckpt("%s.%lld.linear_attn.A_log",              pre, (long long)l);
            gs.dt_bias  = nm.ckpt("%s.%lld.linear_attn.dt_bias",            pre, (long long)l);
            gs.out_norm = nm.ckpt("%s.%lld.linear_attn.norm.weight",        pre, (long long)l);
            gs.out      = nm.ckpt("%s.%lld.linear_attn.out_proj.weight",    pre, (long long)l);
            RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv_state));
            RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv_conv));
            RAD_ARCH_TRY(lay.gdn.declare(b, nm, g, m.gcfg, (int)l, m.kv_state, m.kv_conv, gw, gs));
        }

        HyperConn::Src ffns{};
        ffns.norm     = nm.ckpt("%s.%lld.mlp_hyper_connection.hc_norm.weight", pre, (long long)l);
        ffns.mix_down = nm.ckpt("%s.%lld.mlp_hyper_connection.input_mix_weight_down.weight",
                                pre, (long long)l);
        ffns.mix_up   = nm.ckpt("%s.%lld.mlp_hyper_connection.input_mix_weight_up.weight",
                                pre, (long long)l);
        ffns.inject_w = nm.ckpt("%s.%lld.mlp_hyper_connection.block_inject_weight.weight",
                                pre, (long long)l);
        HyperConn::Wire fw = hw;
        fw.inj = m.b_inj2;
        RAD_ARCH_TRY(lay.hc_ffn.declare(b, nm, g, nm.f("blk.%lld.ffn_hc", (long long)l),
                                        m.hccfg, fw, ffns));

        /* Fused BF16 HyperConn junction from this layer's attn/GDN into this layer's FFN. */
        if (g.world == 1 || g.world == 2) {
            const int64_t jrows = std::min<int64_t>(g.max_tok, kHcJunctionMaxRows);
            const bool use_ar   = (g.world == 2);
            lay.op_mix_to_ffn   = decl_hc_write_read(b, g, lay.hc_mix, lay.hc_ffn, jrows, use_ar);
            if (lay.op_mix_to_ffn) {
                lay.mix_ffn_rows = jrows;
                lay.mix_ffn_ar   = use_ar;
            }
        }

#if QWEN4_KTQ_DENSE
        MlpHcKTQ::Src ms{};
        ms.gate = nm.ckpt("%s.%lld.mlp.gate_proj.weight", pre, (long long)l);
        ms.up   = nm.ckpt("%s.%lld.mlp.up_proj.weight",   pre, (long long)l);
        ms.down = nm.ckpt("%s.%lld.mlp.down_proj.weight", pre, (long long)l);
        RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, (int)l, mw, ms));
#else
        MoeQKTQ::Src ms{};
        ms.cfg    = m.moecfg;
        ms.router = nm.ckpt("%s.%lld.mlp.gate.weight", pre, (long long)l);
        RAD_ARCH_TRY(moe_qktq_expert_sources(b, nm, "layer",
                                              nm.ckpt("%s.%lld.mlp.experts", pre, (long long)l),
                                              &ms));
        if (m.moecfg.n_ff_shared > 0) {
            ms.shared      = nm.ckpt("%s.%lld.mlp.shared_expert", pre, (long long)l);
            ms.shared_gate = nm.ckpt("%s.%lld.mlp.shared_expert_gate.weight", pre, (long long)l);
        }
        lay.mlp.ar_out_take = lay.hc_ffn.ar_take();
        lay.mlp.sh_down_first_lo = kVerifyRows;
        lay.mlp.sh_down_first_hi = kPrefetchRows;
        RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, (int)l, mw, ms, false, false, kArNone,
                                     lay.hc_ffn.op_ar_write != 0));
        {
            HyperConn::GatherSrc gs{};
            gs.ye     = lay.mlp.w.edn;
            gs.ew     = lay.mlp.w.ew;
            gs.sorted = lay.mlp.w.sorted;
            if (lay.mlp.gfold) {
                gs.sh = lay.mlp.w.sout;
                gs.sg = lay.mlp.w.sgate;
            }
            gs.top_k = lay.mlp.c.top_k;
            gs.rows  = lay.mlp.c.rows;
            RAD_ARCH_TRY(lay.hc_ffn.declare_gather(b, gs));
            lay.mlp.gather_out_rows  = lay.hc_ffn.gather_rows;
            lay.mlp.gather_out_rows6 = lay.hc_ffn.gather_rows6;
            if (g.world == 1 && !lay.mlp.op_combine && !lay.mlp.gather_q8 &&
                !lay.mlp.gather_inv) {
                const int64_t grows = std::min<int64_t>(std::min<int64_t>(g.max_tok, gs.rows),
                                                        kHcJunctionMaxRows);
                lay.op_gather_write = decl_gather_hc_write(b, g, lay.hc_ffn, gs, grows);
                if (lay.op_gather_write) {
                    lay.hc_ffn.gsrc          = gs;
                    lay.gather_write_rows    = grows;
                    lay.mlp.gather_out_rows  = grows;
                    lay.mlp.gather_out_rows6 = grows;
                }
            }
        }
#endif

        RAD_ARCH_TRY(lay.proj.declare(b, nm.f("blk.%lld.proj", (long long)l), g, (int)l,
                                      ctx->cvec, proj_on, m.b_h, m.hccfg.hc));
    }

#if !QWEN4_KTQ_DENSE
    for (size_t l = 0; l + 1 < m.layers.size(); ++l)
        m.layers[l].mlp.xp_next = &m.layers[l + 1].mlp;
#endif

    /* ---- Weight prefetch when supported (GDN out_proj on TP1+ during recurrent update, plus
     * TP > 1 beside-AR prefetches with verify-band workgroup counts). */
    if (!ctx->weight_prefetch_off && rad_op_declared(b, "prefetch")) {
        for (Layer& lay : m.layers) {
            if (!lay.full) {
                lay.gdn.op_pf_out     = decl_prefetch(b, lay.gdn.pf_out_weight(),
                                                      kGdnOutPrefetchBytes);
                lay.gdn.op_pf_out_v   = decl_prefetch(b, lay.gdn.pf_out_weight(),
                                                      kGdnOutPrefetchBytes,
                                                      kPrefetchBlocksVerify);
                lay.gdn.pf_out_rows   = kPrefetchRows;
                lay.gdn.pf_out_seqs   = kGdnOutPrefetchSeqs;
                lay.gdn.pf_out_v_rows = kVerifyRows;
            }
            if (g.world > 1) {
                if (lay.full) {
                    lay.attn.op_pf_o     = decl_prefetch(b, lay.attn.pf_o_weight(),
                                                         kAttnOutPrefetchBytes);
                    lay.attn.op_pf_o_v   = decl_prefetch(b, lay.attn.pf_o_weight(),
                                                         kAttnOutPrefetchBytes,
                                                         kPrefetchBlocksVerify);
                    lay.attn.pf_o_v_rows = kVerifyRows;
                }
#if QWEN4_KTQ_DENSE
                lay.op_pf_gu   = decl_prefetch(b, lay.mlp.wt_gate_up.pf_weight(),
                                               kMlpPrefetchBytes);
                lay.op_pf_gu_v = decl_prefetch(b, lay.mlp.wt_gate_up.pf_weight(),
                                               kMlpPrefetchBytes, kPrefetchBlocksVerify);
#else
                if (lay.mlp.w_router) {
                    lay.op_pf_router   = decl_prefetch(b, lay.mlp.w_router, kRouterPrefetchBytes);
                    lay.op_pf_router_v = decl_prefetch(b, lay.mlp.w_router, kRouterPrefetchBytes,
                                                       kPrefetchBlocksVerify);
                }
#endif
            }
        }
    }

    /* ---- Sparse prefill gather of wide stream before output_hc (when no tail tap). */
    if (!m.has_tail_tap) {
        m.b_h_out = decl_b(b, nm.f("hc_out_gather"), g.act_dtype, {g.max_logit_rows, HN});
        if (!m.b_h_out) return RAD_E_INVAL;
        m.op_gather_h = rw(b, RAD_OP(b, "gather_rows",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                         RAD_INT("n", HN), RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                           {m.b_h}, {m.b_h_out});
        if (!m.op_gather_h) return RAD_E_INVAL;
    }

    /* ---- Final hyper_connection_mixer (collapses wide stream into [T, n_embd]). */
    {
        HyperConn::Config mc = m.hccfg;
        mc.inject   = 0;
        mc.quant    = 0;
        mc.codes_i8 = 0;
        mc.reduce   = 0;
        HyperConn::Wire mixw{};
        mixw.h   = m.b_h;
        mixw.x.x = m.a_x.x;
        HyperConn::Src mixs{};
        mixs.norm     = nm.ckpt("model.language_model.hyper_connection_mixer.hc_norm.weight");
        mixs.mix_down = nm.ckpt("model.language_model.hyper_connection_mixer."
                                "input_mix_weight_down.weight");
        mixs.mix_up   = nm.ckpt("model.language_model.hyper_connection_mixer."
                                "input_mix_weight_up.weight");
        RAD_ARCH_TRY(m.mixer.declare(b, nm, g, nm.f("output_hc"), mc, mixw, mixs));
        if (!m.layers.empty()) {
            Layer& last = m.layers.back();
            const int64_t jrows = std::min<int64_t>(g.max_tok, kHcJunctionMaxRows);
#if QWEN4_KTQ_DENSE
            if (g.world == 1 || g.world == 2) {
                const bool use_ar = (g.world == 2);
                last.op_ffn_to_next = decl_hc_write_read(b, g, last.hc_ffn, m.mixer,
                                                         jrows, use_ar);
                if (last.op_ffn_to_next) {
                    last.ffn_next_rows = jrows;
                    last.ffn_next_ar   = use_ar;
                }
            }
#else
            const bool can_gather = !last.mlp.op_combine && !last.mlp.gather_q8 &&
                                    !last.mlp.gather_inv;
            if (g.world == 1 && can_gather && last.op_gather_write != 0) {
                const int64_t grows = std::min<int64_t>(jrows, last.gather_write_rows);
                last.op_ffn_to_next = decl_gather_hc_write_read(
                    b, g, last.hc_ffn, last.hc_ffn.gsrc, m.mixer, grows, false);
                if (last.op_ffn_to_next) {
                    last.ffn_next_rows   = grows;
                    last.ffn_next_gather = true;
                    last.ffn_next_ar     = false;
                }
            } else if (g.world == 2 && can_gather && last.hc_ffn.gather_rows > 0) {
                const int64_t grows = std::min<int64_t>(jrows, last.hc_ffn.gather_rows);
                last.op_ffn_to_next = decl_gather_hc_write_read(
                    b, g, last.hc_ffn, last.hc_ffn.gsrc, m.mixer, grows, true);
                if (last.op_ffn_to_next) {
                    last.ffn_next_rows   = grows;
                    last.ffn_next_gather = true;
                    last.ffn_next_ar     = true;
                }
            } else if (g.world == 1 || g.world == 2) {
                const bool use_ar = (g.world == 2);
                last.op_ffn_to_next = decl_hc_write_read(b, g, last.hc_ffn, m.mixer,
                                                         jrows, use_ar);
                if (last.op_ffn_to_next) {
                    last.ffn_next_rows   = jrows;
                    last.ffn_next_gather = false;
                    last.ffn_next_ar     = use_ar;
                }
            }
#endif
        }
    }
    if (m.op_gather_h) {
        RAD_ARCH_TRY(rad_op_reads (b, m.mixer.op_read, &m.b_h_out, 1));
        RAD_ARCH_TRY(rad_op_writes(b, m.mixer.op_read, &m.b_hout, 1));
    }

    m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                   RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {m.a_x.x}, {m.b_hout});
    if (m.wt_lm_head.is_ktq) {
        m.op_logits = decl_ktq_proj(b, g.max_logit_rows, lcols, g.n_embd, g.dtype,
                                     m.wt_lm_head, m.b_hout, m.b_logits);
    } else {
        m.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                       RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", g.n_embd),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_WEIGHTS(m.wt_lm_head.w_bf16)),
                        {m.b_hout}, {m.b_logits});
    }
    if (!m.op_embed || !m.op_gather || !m.op_logits) return RAD_E_INVAL;
    /* op_logits reads m.a_x.x directly when op_gather is bypassed on identity decode steps. */
    RAD_ARCH_TRY(rad_op_reads(b, m.op_logits, &m.a_x.x, 1));

    /* ---- Optional DFlash2 block-diffusion drafter (replaces native MTP when packed). */
    if (m.n_taps > 0) {
        RAD_ARCH_TRY(declare_dflash2(b, meta, ctx, m, (int)g.n_layer, lm_src));
    }

    /* ---- Optional 1-layer QSA MTP draft head (declared after trunk tail ops for liveness). */
    const int64_t nextn = meta_int_q4(meta, "mtp_num_hidden_layers", 0);
    if (nextn > 0 && rad_ctx_draft_head(ctx) && m.kv_full && m.n_taps == 0) {
        const char* mpre = "mtp";
        m.b_mtp_hin  = decl_b(b, nm.f("mtp_hin"),  g.act_dtype, {T, HN});
        m.b_mtp_hw   = decl_b(b, nm.f("mtp_hw"),   g.act_dtype, {T, HN});
        m.b_mtp_e    = decl_b(b, nm.f("mtp_e"),    g.act_dtype, {T, g.n_embd});
        m.b_mtp_hout = decl_b(b, nm.f("mtp_hout"), g.act_dtype, {g.max_logit_rows, g.n_embd});
        if (!m.b_mtp_hin || !m.b_mtp_hw || !m.b_mtp_e || !m.b_mtp_hout) return RAD_E_INVAL;

#if QWEN4_KTQ_DENSE
        MtpHcDenseKTQ::Wire tw{};
        tw.src    = m.b_h;
        tw.hin    = m.b_mtp_hin;
        tw.hw     = m.b_mtp_hw;
        tw.e      = m.b_mtp_e;
        tw.inj    = m.b_inj;
        tw.hout   = m.b_mtp_hout;
        tw.logits = m.b_logits;
        tw.x      = m.a_x.x;
        tw.attn   = aw;
        tw.attn.h = ActQ{}; tw.attn.h.x = m.a_x.x;
        tw.attn.attn = ActQ{}; tw.attn.attn.x = m.a_attn.x;
        tw.mlp    = mw;
        tw.qsa    = m.qsaw;

        MtpHcDenseKTQ::Src ts{};
#else
        MtpHcKTQ::Wire tw{};
        tw.src    = m.b_h;
        tw.hin    = m.b_mtp_hin;
        tw.hw     = m.b_mtp_hw;
        tw.e      = m.b_mtp_e;
        tw.inj    = m.b_inj;
        tw.hout   = m.b_mtp_hout;
        tw.logits = m.b_logits;
        tw.x      = m.a_x.x;
        tw.attn   = aw;
        tw.attn.h = ActQ{}; tw.attn.h.x = m.a_x.x;
        tw.attn.attn = ActQ{}; tw.attn.attn.x = m.a_attn.x;
        tw.mlp    = mw;
        tw.mlp.h  = ActQ{}; tw.mlp.h.x = m.a_x.x;
        tw.mlp.sff = ActQ{}; tw.mlp.sff.x = m.a_sff.x;
        tw.qsa    = m.qsaw;

        MtpHcKTQ::Src ts{};
#endif
        ts.fc_hidden          = nm.ckpt("%s.fc_hidden.weight", mpre);
        ts.fc_embedding       = nm.ckpt("%s.fc_embedding.weight", mpre);
        ts.pre_norm_hidden    = nm.ckpt("%s.pre_fc_norm_hidden.weight", mpre);
        ts.pre_norm_embedding = nm.ckpt("%s.pre_fc_norm_embedding.weight", mpre);

        ts.hc_attn.norm     = nm.ckpt("%s.layers.0.attn_hyper_connection.hc_norm.weight", mpre);
        ts.hc_attn.mix_down = nm.ckpt("%s.layers.0.attn_hyper_connection.input_mix_weight_down.weight", mpre);
        ts.hc_attn.mix_up   = nm.ckpt("%s.layers.0.attn_hyper_connection.input_mix_weight_up.weight", mpre);
        ts.hc_attn.inject_w = nm.ckpt("%s.layers.0.attn_hyper_connection.block_inject_weight.weight", mpre);

        ts.hc_mlp.norm      = nm.ckpt("%s.layers.0.mlp_hyper_connection.hc_norm.weight", mpre);
        ts.hc_mlp.mix_down  = nm.ckpt("%s.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", mpre);
        ts.hc_mlp.mix_up    = nm.ckpt("%s.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", mpre);
        ts.hc_mlp.inject_w  = nm.ckpt("%s.layers.0.mlp_hyper_connection.block_inject_weight.weight", mpre);

        ts.hc_mix.norm      = nm.ckpt("%s.hyper_connection_mixer.hc_norm.weight", mpre);
        ts.hc_mix.mix_down  = nm.ckpt("%s.hyper_connection_mixer.input_mix_weight_down.weight", mpre);
        ts.hc_mix.mix_up    = nm.ckpt("%s.hyper_connection_mixer.input_mix_weight_up.weight", mpre);

        ts.attn.qg     = nm.ckpt("%s.layers.0.self_attn.q_proj.weight", mpre);
        ts.attn.k      = nm.ckpt("%s.layers.0.self_attn.k_proj.weight", mpre);
        ts.attn.v      = nm.ckpt("%s.layers.0.self_attn.v_proj.weight", mpre);
        ts.attn.q_norm = nm.ckpt("%s.layers.0.self_attn.q_norm.weight", mpre);
        ts.attn.k_norm = nm.ckpt("%s.layers.0.self_attn.k_norm.weight", mpre);
        ts.attn.o      = nm.ckpt("%s.layers.0.self_attn.o_proj.weight", mpre);

#if QWEN4_KTQ_DENSE
        ts.mlp.gate = nm.ckpt("%s.layers.0.mlp.gate_proj.weight", mpre);
        ts.mlp.up   = nm.ckpt("%s.layers.0.mlp.up_proj.weight", mpre);
        ts.mlp.down = nm.ckpt("%s.layers.0.mlp.down_proj.weight", mpre);
#else
        ts.mlp.router  = nm.ckpt("%s.layers.0.mlp.gate.weight", mpre);
        RAD_ARCH_TRY(moe_qktq_expert_sources(b, nm, "mtp",
                                              nm.ckpt("%s.layers.0.mlp.experts", mpre), &ts.mlp));
        if (m.moecfg.n_ff_shared > 0) {
            ts.mlp.shared      = nm.ckpt("%s.layers.0.mlp.shared_expert", mpre);
            ts.mlp.shared_gate = nm.ckpt("%s.layers.0.mlp.shared_expert_gate.weight", mpre);
        }
#endif

        m.mtp.attn.kv_block      = m.has_qsa ? m.qsacfg.ratio : (rotated_kv ? 4 : RAD_KV_BLOCK);
        m.mtp.attn.kv_first_rows = kPrefetchRows;
        if (m.has_qsa) {
            m.mtp.attn.qsa_sel        = m.qsaw.sel;
            m.mtp.attn.qsa_nsel       = m.qsaw.nsel;
            m.mtp.attn.qsa_sequ       = m.qsaw.sequ;
            m.mtp.attn.qsa_topk       = m.qsacfg.topk;
            m.mtp.attn.qsa_exact_to   = m.qsacfg.budget + m.qsacfg.ratio - 1;
            m.mtp.attn.qsa_table_rows = true;
            m.mtp.attn.qsa_exact_host = true;
            ts.qsa         = m.qsacfg;
            ts.qsa.mode    = m.mtp.attn.mode;
            ts.qsa.qk_proj = nm.ckpt("%s.layers.0.self_attn.indexer.index_qk_proj.weight", mpre);
            ts.qsa.q_norm  = nm.ckpt("%s.layers.0.self_attn.indexer.q_layernorm.weight", mpre);
            ts.qsa.k_norm  = nm.ckpt("%s.layers.0.self_attn.indexer.k_layernorm.weight", mpre);
            ts.qsa.kv_attn  = m.kv_full;
            ts.qsa.emit_sel = true;
        }

        RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)g.n_layer, m.kv_full));
        m.mtp.media = m.media;
#if QWEN4_KTQ_DENSE
        RAD_ARCH_TRY(m.mtp.declare(b, nm, g, (int)g.n_layer, m.kv_full, &m.kv_qsa_bkey, m.n_rot,
                                   m.w_tok, &m.wt_lm_head, m.hccfg, g.max_spec, tw, ts));
#else
        RAD_ARCH_TRY(m.mtp.declare(b, nm, g, (int)g.n_layer, m.kv_full, &m.kv_qsa_bkey, m.n_rot,
                                   m.w_tok, &m.wt_lm_head, m.hccfg, m.moecfg, g.max_spec, tw, ts));
#endif
        if (m.op_rope_cs && rad_op_writes(b, m.mtp.op_gather, &m.b_rope_cs, 1) < 0)
            return RAD_E_INVAL;
        m.have_mtp = true;

        RadDrafterDecl dd{};
        dd.name       = "mtp";
        dd.kind       = RAD_DRAFT_SERIAL;
        dd.depth      = g.max_spec;
        dd.mask_token = -1;
        if (rad_declare_drafter(b, &dd) < 0) return RAD_E_INVAL;
    }

    /* ---- Multimodal BF16 vision tower (last so its activations share the arena cleanly). */
    if (m.media) RAD_ARCH_TRY(m.vit.declare(b, meta, ctx, nm, g.n_embd, (int)g.n_layer + 64));

    return RAD_OK;
}

struct QsaSide {
    RadCtx*              c = nullptr;
    const QsaIndexerKTQ* q = nullptr;
    const RadBatch*   batch = nullptr;
    int               next = 1;
    void one() { if (next <= 3) q->step_part(c, batch, next++); }
    void flush() { while (next <= 3) one(); }
    static void at(void* u, int) { static_cast<QsaSide*>(u)->one(); }
};

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];
    const Geom& g = m.g;
    const int64_t T = batch->n_tok;

    if (batch->enc) {
        m.vit.step(c, batch);
        return;
    }

    if (batch->draft_pass != 0) {
        if (m.have_df) {
            if (batch->draft_pass > 0) m.df.step(c, batch);
            else                       m.df.context(c, batch);
            return;
        }
        if (!m.have_mtp) {
            rad_step_fail(c, "drafter pass requested but no drafter is declared");
            return;
        }
        if (m.op_rope_cs && T <= ktq_qk_rows(g) && !rope_mixed(batch))
            RAD_ISSUE_N(c, m.op_rope_cs, T, rope_pos1(batch, T), RAD_B(m.b_rope_cs));
#if !QWEN4_KTQ_DENSE
        for (const PleEntry& pe : m.ples) pe.ple.hint_ids(c, batch);
#endif
        m.mtp.step(c, batch);
#if !QWEN4_KTQ_DENSE
        for (const PleEntry& pe : m.ples) pe.ple.hint_fetch(c, batch);
#endif
        return;
    }

    RAD_ISSUE_N(c, m.op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok),
                brows(m.a_x.x, T));
    if (m.media) m.mrows.step(c, batch, m.a_x.x, T);
    if (m.op_embed_ar) RAD_ISSUE_N(c, m.op_embed_ar, T * g.n_embd, brows(m.a_x.x, T), RAD_NONE);
    m.enter.step(c, T);

#if !QWEN4_KTQ_DENSE
    for (const PleEntry& pe : m.ples) pe.ple.ids(c, batch);
#endif
    if (m.op_rope_cs && T <= ktq_qk_rows(g) && !rope_mixed(batch))
        RAD_ISSUE_N(c, m.op_rope_cs, T, rope_pos1(batch, T), RAD_B(m.b_rope_cs));

    bool qsa_first = true;
    bool mix_read_done = false;
    const bool no_ckpt_cut = (batch->ckpt_cut <= 0 || batch->ckpt_cut >= T);
    const bool sparse_tail =
        !m.has_tail_tap && m.op_gather_h && batch->n_out > 0 && batch->n_out < T;
    const bool skip_mixer = !m.has_tail_tap && batch->n_out <= 0;
#if !QWEN4_KTQ_DENSE
    size_t ple_idx = 0;
#endif
    for (size_t li = 0; li < m.layers.size(); ++li) {
        const Layer& l = m.layers[li];
#if !QWEN4_KTQ_DENSE
        while (ple_idx < m.ples.size() && m.ples[ple_idx].layer == (int64_t)li) {
            m.ples[ple_idx].ple.step(c, batch);
            ++ple_idx;
        }
#endif

        if (!mix_read_done) l.hc_mix.read_pieces(c, T, batch->ckpt_cut);
        mix_read_done = false;
        /* DFlash2 captures the contracted HyperConn attention input of layer (target_id + 1),
         * matching SGLang's layer[target_id + 1].attn_boundary.prepare capture site. */
        for (int t = 0; t < m.n_taps; ++t) {
            if (m.tap_layer[t] + 1 != (int)li) continue;
            RAD_ISSUE(c, m.op_tap, brows(m.a_x.x, T),
                      bcol(m.b_dfsrc, (int64_t)t * g.n_embd, g.n_embd, T));
        }
        if (l.full) {
            if (l.qsa.on()) {
                const int use = l.attn.qsa_use(batch);
                if (m.qsa_defer && T <= kPrefetchRows && batch->phase == RAD_PHASE_DECODE &&
                    l.qsa.deferrable(batch, use, qsa_first)) {
                    QsaSide sd{c, &l.qsa, batch};
                    const SideOps so{QsaSide::at, &sd};
                    l.qsa.step_proj(c, m.a_x, batch);
                    l.attn.step(c, batch, !l.hc_mix.takes_ar(T), &so);
                    sd.flush();
                } else {
                    l.qsa.step(c, m.a_x, batch, nullptr, use, qsa_first);
                    l.attn.step(c, batch, !l.hc_mix.takes_ar(T));
                }
                qsa_first = false;
            } else {
                l.attn.step(c, batch, !l.hc_mix.takes_ar(T));
            }
        } else {
            l.gdn.step(c, batch, !l.hc_mix.takes_ar(T));
        }
#if QWEN4_KTQ_DENSE
        if (batch->phase == RAD_PHASE_DECODE && l.op_pf_gu)
            prefetch_beside(c, l.op_pf_gu_v && T >= kVerifyRows ? l.op_pf_gu_v : l.op_pf_gu,
                            l.mlp.wt_gate_up.pf_weight(), T);
#else
        if (batch->phase == RAD_PHASE_DECODE && l.op_pf_router && l.mlp.w_router)
            prefetch_beside(c,
                            l.op_pf_router_v && T >= kVerifyRows ? l.op_pf_router_v
                                                                 : l.op_pf_router,
                            l.mlp.w_router, T);
#endif
        const bool fuse_mix_ffn =
            l.op_mix_to_ffn != 0 && no_ckpt_cut && T >= 1 && T <= l.mix_ffn_rows &&
            (!l.mix_ffn_ar || ar_exact_write_takes(g, T));
        if (fuse_mix_ffn) {
            issue_hc_write_read(c, l.op_mix_to_ffn, T, l.mix_ffn_ar, l.hc_mix, l.hc_ffn);
        } else {
            l.hc_mix.write(c, T, 0, T);
            l.hc_ffn.read_pieces(c, T, batch->ckpt_cut);
        }
#if QWEN4_KTQ_DENSE
        l.mlp.step(c, batch, !l.hc_ffn.takes_ar(T));
#else
        l.mlp.step(c, batch);
#endif
        const bool last_layer = (li + 1 == m.layers.size());
        const HyperConn& next_hc = last_layer ? m.mixer : m.layers[li + 1].hc_mix;
        const bool cvec_active = (batch->control_vector != 0);
        const bool fuse_ffn_next =
            l.op_ffn_to_next != 0 && no_ckpt_cut && !cvec_active &&
            !(last_layer && (sparse_tail || skip_mixer)) &&
            T >= 1 && T <= l.ffn_next_rows &&
            (!l.ffn_next_ar || ar_exact_write_takes(g, T));
        if (fuse_ffn_next) {
#if !QWEN4_KTQ_DENSE
            if (l.ffn_next_gather)
                issue_gather_hc_write_read(c, l.op_ffn_to_next, T, l.hc_ffn, next_hc);
            else
#endif
                issue_hc_write_read(c, l.op_ffn_to_next, T, l.ffn_next_ar, l.hc_ffn, next_hc);
            mix_read_done = true;
        } else {
#if !QWEN4_KTQ_DENSE
            if (l.op_gather_write != 0 && T >= 1 && T <= l.gather_write_rows)
                issue_gather_hc_write(c, l.op_gather_write, T, l.hc_ffn);
            else
#endif
                l.hc_ffn.write(c, T, 0, T);
            l.proj.step(c, batch, 0, T);
        }
    }

    if (sparse_tail) {
        const int64_t HN = m.hccfg.hc * g.n_embd;
        RAD_ISSUE_N(c, m.op_gather_h, batch->n_out,
                    brows(m.b_h, T), praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.b_h_out, batch->n_out));
        const int64_t piece  = m.mixer.c.read_rows;
        const int64_t step_n = (piece > 0 && batch->n_out > piece) ? piece : batch->n_out;
        for (int64_t r0 = 0; r0 < batch->n_out; r0 += step_n) {
            const int64_t rn = (batch->n_out - r0) < step_n ? (batch->n_out - r0) : step_n;
            RAD_ISSUE_N(c, m.mixer.op_read, rn,
                        brow_slice(m.b_h_out, r0, rn, HN),
                        RAD_W(m.mixer.w_norm), RAD_W(m.mixer.w_down), RAD_W(m.mixer.w_up),
                        RAD_NONE,
                        brow_slice(m.b_hout, r0, rn, g.n_embd),
                        RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE);
        }
    } else if (!skip_mixer) {
        if (!mix_read_done) m.mixer.read_pieces(c, T);
        for (int t = 0; t < m.n_taps; ++t) {
            if (m.tap_layer[t] + 1 != (int)m.layers.size()) continue;
            RAD_ISSUE(c, m.op_tap, brows(m.a_x.x, T),
                      bcol(m.b_dfsrc, (int64_t)t * g.n_embd, g.n_embd, T));
        }
        if (batch->n_out > 0) {
            /* Always gather into the declared logits input buffer m.b_hout so core consumers
             * reading prog_.logits_hidden_buf always observe live decode and verify rows. */
            RAD_ISSUE_N(c, m.op_gather, batch->n_out,
                        brows(m.a_x.x, T), praw(batch->out_ids, RAD_I32, batch->n_out),
                        brows(m.b_hout, batch->n_out));
        }
    }

    if (batch->n_out > 0) {
        if (m.wt_lm_head.is_ktq) {
            issue_ktq_proj(c, m.op_logits, batch->n_out, m.wt_lm_head, m.b_hout, m.b_logits);
        } else {
            RAD_ISSUE_N(c, m.op_logits, batch->n_out,
                        brows(m.b_hout, batch->n_out), RAD_W(m.wt_lm_head.w_bf16),
                        brows(m.b_logits, batch->n_out));
        }
    }
}

/* Generalized pass_key supporting both Qwen3.8-Flash-Next (gqa 12 / 6) and Qwen4-MoE /
 * Qwen4-35B-A3B (gqa 8 / 4) at head_dim 256, kv_block 4. */
static uint64_t pass_key(RadCtx* c, const RadBatch* batch, const int32_t* used_max_h) {
    if (!c || !batch) return 0;
    if (batch->enc) return 1;
    Model& m = g_model[rad_slot(c)];

    uint64_t sel = 0;
    if (used_max_h && batch->kv && m.kv_full && m.has_qsa) {
        for (int i = 0; i < batch->n_kv_groups; ++i) {
            if (batch->kv[i].group == m.kv_full) {
                if (used_max_h[i] > 0 &&
                    used_max_h[i] <= m.qsacfg.budget + m.qsacfg.ratio - 1)
                    sel = 2;
                break;
            }
        }
    }

    if (batch->phase == RAD_PHASE_DECODE) return 1 | sel;
    if (batch->phase == RAD_PHASE_MIXED || batch->draft_pass != 0 || batch->n_spec > 0) return 0;

    bool has_full_attention = false;
    for (const Layer& layer : m.layers) {
        if (!layer.full) continue;
        if (layer.attn.kv_block != 4) return 0;
        has_full_attention = true;
    }
    if (!has_full_attention) return 1 | sel;

    const int64_t gqa = m.g.gqa();
    const bool gqa_ok = (gqa == 4 || gqa == 6 || gqa == 8 || gqa == 12);
    if (m.g.head_dim != 256 || !gqa_ok || !m.kv_full ||
        !used_max_h || !batch->kv || batch->n_kv_groups <= 0)
        return 0;

    int group = -1;
    for (int i = 0; i < batch->n_kv_groups; ++i)
        if (batch->kv[i].group == m.kv_full) { group = i; break; }
    if (group < 0) return 0;

    if (batch->n_seq != 1 || batch->n_tok <= 0 || m.g.max_ctx <= 0) return 0;
    const int q_len    = (int)batch->n_tok;
    const int total_q  = (int)batch->n_tok;
    const int num_seqs = 1;
    const int kv_heads = (int)m.g.n_head_kv;
    const int used     = used_max_h[group];
    if (used <= 0) return 0;
    const int wgps = rad_ctx_wgp_count(c);
    if (wgps <= 0) return 0;
    constexpr int tile = 48, nwarps = 24;
    const int bq     = nwarps * 16 / (int)gqa;
    const int splits = rad_prefill_splits_for_live(bq, tile, q_len, total_q, num_seqs,
                                                   kv_heads, m.g.max_ctx, used, wgps);
    const uint64_t grid = rad_prefill_grid_key(q_len, bq, splits, kv_heads, num_seqs, nwarps * 32);
    return grid ? ((grid << 2) | 1 | sel) : 0;
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    *out = RadArchProbe{};
    out->kv_stream_ok      = 1;
    out->draft_depth       = 0;
    out->shape_probe_ok    = 1;
    out->control_vector_ok = 1;
    out->state_f16_ok      = 1;
    out->chain_pays        = RAD_CHAIN_ALWAYS;
    out->ckpt_snap_ok      = 1;
    if (VisionTower::present(meta)) {
        const int64_t k = rad_meta_geti(meta, "vision_config.spatial_merge_size", 0);
        if (k > 0) out->enc_merge = k * k;
    }
    if (dflash_kind(meta) == 2) {
        const char* bs_val = meta_val(meta, "draft.dflash_config.block_size");
        if (!bs_val) bs_val = meta_val(meta, "draft.block_size");
        const long long bs = dflash_block(meta);
        if (bs_val && *bs_val && bs < 2) {
            std::fprintf(stderr,
                         "radiance: %s: DFlash2 block_size is %s (must be >= 2)\n",
                         QWEN4_KTQ_ARCH_ID, bs_val);
            return RAD_E_FORMAT;
        }
        out->draft_depth       = bs > 1 ? (int)(bs - 1) : 7;
        out->draft_depth_fixed = 1;
    } else if (meta_int_q4(meta, "mtp_num_hidden_layers", 0) > 0) {
        out->draft_depth   = 3;
    }
    return RAD_OK;
}

}  /* namespace QWEN4_KTQ_NS */
