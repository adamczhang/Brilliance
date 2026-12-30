// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
//
// nemotron35_embed_ktq.cpp -- Nemotron-3.5-Embed / Nemotron-3.5-Rerank (mistral3) KTQ plugin.
//
// Derived from StillDeadcode/radiance (arch/nemotron35_embed/nemotron35_embed.cpp):
//   - Serves both Nemotron-3.5-Embed (Mistral3Model, /v1/embeddings) and Nemotron-3.5-Rerank
//     (Mistral3ForSequenceClassification, /v1/rerank) at 1B and 8B scale (TP1, no KV cache).
//   - Shares the 34-layer Ministral-3 bidirectional KTQ backbone (rad_block_ministral3_ktq.h)
//     with nemotron35_decision_ktq.
//   - Keeps token_embd (supports embedding-placement: ram), layer norms, score head, and the
//     full 24-layer Pixtral vision tower (pixtral.h) in BF16.
#include "rad_block_ministral3_ktq.h"
#include "pixtral.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace nemotron35_embed_ktq {

using namespace rad::arch;
using namespace rad::ktq;

struct Model : Ministral3TrunkKTQ {
    bool rerank = false;
    rad_buf mean = 0, pooled = 0;
    rad_weight score = 0;
    rad_op inject = 0, pool = 0, cast = 0, head = 0;
    Pixtral vision;
};

/* One per engine instance in the process, by slot (rad_builder.h, rad_build_slot). */
static Model g_model[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    const int bslot = ctx ? rad_build_slot(ctx) : -1;
    if (!b || !meta || !ctx || ctx->max_seqs <= 0 || ctx->rank < 0 ||
        (!ctx->shape_probe && (bslot < 0 || bslot >= RAD_MAX_SLOTS)))
        return RAD_E_INVAL;
    if (ctx->rank != 0 || ctx->world_size > 1 || ctx->is_draft || ctx->max_spec > 0) {
        std::fprintf(stderr,
                     "radiance: nemotron35_embed_ktq serves TP1 retrieval without drafting\n");
        return RAD_E_UNSUPPORTED;
    }
    if (ctx->max_audio_frames > 0) {
        std::fprintf(stderr, "radiance: nemotron35_embed_ktq does not serve audio\n");
        return RAD_E_UNSUPPORTED;
    }
    if (ctx->max_ctx <= 0 || ctx->max_ctx > 32768) {
        std::fprintf(stderr,
                     "radiance: nemotron35_embed_ktq: max context is 32768 tokens; set "
                     "--max-model-len 32768 or lower\n");
        return RAD_E_INVAL;
    }
    const char* mq = meta->quant ? meta->quant : "";
    if (std::strcmp(rad_meta_gets(meta, "model_type", ""), "mistral3") ||
        std::strcmp(rad_meta_gets(meta, "text_config.model_type", ""), "ministral3") ||
        !ministral3_false_value(rad_meta_gets(meta, "is_causal", nullptr)) ||
        !ministral3_false_value(rad_meta_gets(meta, "text_config.is_causal", nullptr)) ||
        std::strcmp(rad_meta_gets(meta, "text_config.hidden_act", ""), "silu") ||
        (mq[0] != '\0' && std::strcmp(mq, "ktq") != 0 && std::strcmp(mq, "exl3") != 0))
        return RAD_E_UNSUPPORTED;
    const char* window = rad_meta_gets(meta, "text_config.sliding_window", nullptr);
    if (window && std::strcmp(window, "null") && std::strcmp(window, "0")) return RAD_E_UNSUPPORTED;
    const double beta =
        rad_meta_getf(meta, "text_config.rope_parameters.llama_4_scaling_beta", NAN);
    const int64_t original =
        rad_meta_geti(meta, "text_config.rope_parameters.original_max_position_embeddings", 0);
    if (!std::isfinite(beta) || beta < 0 || original <= 0) return RAD_E_INVAL;

    static thread_local Model probe_model;
    Model& m = ctx->shape_probe ? probe_model : g_model[bslot];
    m = Model{};
    struct ProbeReset {
        Model* pm;
        ~ProbeReset() { if (pm) *pm = Model{}; }
    } probe_reset{ ctx->shape_probe ? &probe_model : nullptr };
    const char* architecture = rad_meta_gets(meta, "architectures", "");
    m.rerank = !std::strcmp(architecture, "Mistral3ForSequenceClassification");
    if (*architecture && !m.rerank && std::strcmp(architecture, "Mistral3Model"))
        return RAD_E_UNSUPPORTED;
    if (m.rerank && (std::strcmp(rad_meta_gets(meta, "pooling", ""), "avg") ||
                     std::strcmp(rad_meta_gets(meta, "text_config.pooling", ""), "avg")))
        return RAD_E_UNSUPPORTED;

    KtqActScope act_scope(meta, "nemotron35_embed_ktq");
    Ministral3TrunkKTQ::Config tcfg{};
    tcfg.plugin_name = "nemotron35_embed_ktq";
    tcfg.source_scope = m.rerank ? "model" : "";
    tcfg.ckpt_prefix = "language_model.";
    tcfg.rope_prefix = "text_config.rope_parameters.";
    tcfg.beta = beta;
    tcfg.original = original;

    int64_t n_ktq = 0, n_aq_sites = 0;
    RAD_ARCH_TRY(m.declare_trunk(b, meta, ctx, tcfg, &n_ktq, &n_aq_sites));

    const Geom& g = m.g;
    Names& nm = m.nm;
    const int64_t T = g.max_tok, E = g.n_embd;

    m.mean = decl_b(b, nm.f("mean"), RAD_BF16, {g.max_seqs, E});
    m.pooled = decl_b(b, nm.f("pooled"), RAD_F32, {g.max_seqs, m.rerank ? 1 : E}, RAD_BUF_PERSIST);
    if (!m.mean || !m.pooled) return RAD_E_INVAL;
    RAD_ARCH_TRY(rad_declare_pooled(b, m.pooled));

    m.pool = rw(b,
                RAD_OP(b, m.rerank ? "seg_mean_bf16_sum" : "seg_mean",
                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_STR("dtype", "bf16")),
                       RAD_NOWEIGHTS),
                {m.h}, {m.mean});
    if (!m.pool) return RAD_E_INVAL;
    if (m.rerank) {
        RAD_ARCH_TRY(map_copy(b, nm.f("score.weight"), nm.ckpt("language_model.score.weight")));
        m.score = decl_w(b, nm.f("score.weight"), RAD_BF16, {1, E}, RAD_ACCESS_PER_TOKEN,
                         RAD_SHARD_NONE, grp_model());
        if (!m.score) return RAD_E_INVAL;
        m.head = rw(b,
                    RAD_OP(b, "logits_gemm",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs), RAD_INT("n_vocab", 1),
                                      RAD_INT("n_embd", E), RAD_STR("dtype", "bf16")),
                           RAD_WEIGHTS(m.score)),
                    {m.mean}, {m.pooled});
        if (!m.head) return RAD_E_INVAL;
        RAD_ARCH_TRY(Ministral3TrunkKTQ::bf16_only(b, "nemotron35_embed_ktq", nm.f("score.weight")));
    } else {
        m.cast = cast_op(b, g.max_seqs, E, "bf16", "f32", m.mean, m.pooled);
        if (!m.cast) return RAD_E_INVAL;
    }

    RAD_ARCH_TRY(m.vision.declare(b, meta, ctx, nm, m.source, E, (int)g.n_layer));
    if (m.vision.on) {
        m.inject =
            rw(b,
               RAD_OP(b, "scatter_rows",
                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_STR("dtype", "bf16")),
                      RAD_NOWEIGHTS),
               {m.x}, {m.x});
        if (!m.inject) return RAD_E_INVAL;
    }

    if (m.rerank) {
        rad_note(b,
                 "Nemotron-3.5-Rerank (nemotron35_embed_ktq): TP1, %lld layers, %lld KTQ linears, "
                 "%lld AQ sites, Pixtral encoder %s",
                 (long long)g.n_layer, (long long)n_ktq, (long long)n_aq_sites,
                 m.vision.on ? "on" : "off");
    } else {
        rad_note(b,
                 "Nemotron-3.5-Embed (nemotron35_embed_ktq): TP1, %lld layers, mean-pooled to "
                 "%lld, %lld KTQ linears, %lld AQ sites, Pixtral encoder %s",
                 (long long)g.n_layer, (long long)E, (long long)n_ktq, (long long)n_aq_sites,
                 m.vision.on ? "on" : "off");
    }
    return RAD_OK;
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    /* Whole-sequence bidirectional retrieval has no decode arena lending (matches upstream
     * nemotron35_embed.cpp; KtqAq also changes op count at tiny sizing-probe max_tok). */
    out->shape_probe_ok = 0;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    if (!std::strcmp(rad_meta_gets(meta, "vision_config.model_type", ""), "pixtral")) {
        if (rad_meta_geti(meta, "spatial_merge_size", 0) != 2) return RAD_E_UNSUPPORTED;
        out->enc_merge = 4;
    }
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    const Geom& g = m.g;
    if (batch->enc) {
        m.vision.step(c, batch);
        return;
    }
    const int64_t T = batch->n_tok, S = batch->n_seq;
    if (batch->phase != RAD_PHASE_PREFILL || T <= 0 || T > g.max_tok || S <= 0 || S > g.max_seqs ||
        batch->max_q_len > g.max_ctx || !batch->token_ids || !batch->positions ||
        !batch->cu_seqlens) {
        rad_step_fail(c,
                      "nemotron35_embed_ktq: expected whole text inputs within declared bounds");
        return;
    }
    if (batch->n_mm_rows < 0 || batch->n_mm_rows > T ||
        (batch->n_mm_rows && (!m.inject || !batch->mm_rows || !batch->mm_embd))) {
        rad_step_fail(
            c, "nemotron35_embed_ktq: image rows require a declared Pixtral encoder and row data");
        return;
    }
    const auto pos = praw(batch->positions, RAD_I32, T),
               cu = praw(batch->cu_seqlens, RAD_I32, S + 1);
    RAD_ISSUE_N(c, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.tok), brows(m.x, T));
    if (batch->n_mm_rows) {
        RAD_ISSUE_N(c, m.inject, batch->n_mm_rows,
                    praw2(batch->mm_embd, RAD_BF16, batch->n_mm_rows, g.n_embd),
                    praw(batch->mm_rows, RAD_I32, batch->n_mm_rows), brows(m.x, T));
    }
    m.step_layers(c, T, pos, cu);
    RAD_ISSUE_N(c, m.pool, T, brows(m.h, T), cu, brows(m.mean, S));
    if (m.rerank)
        RAD_ISSUE_N(c, m.head, S, brows(m.mean, S), RAD_W(m.score), brows(m.pooled, S));
    else
        RAD_ISSUE_N(c, m.cast, S, brows(m.mean, S), brows(m.pooled, S));
}

inline int option_count() { return ministral3_option_count(); }
inline const RadOptionSpec* option_at(int i) { return ministral3_option_at(i); }

}  // namespace nemotron35_embed_ktq

#ifndef RAD_ARCH_NO_EXPORTS
extern "C" int rad_plugin_option_count(void) { return nemotron35_embed_ktq::option_count(); }
extern "C" const RadOptionSpec* rad_plugin_option_at(int i) {
    return nemotron35_embed_ktq::option_at(i);
}
RAD_ARCH_PLUGIN_CLAIMS_NAMED(
    nemotron35_embed_ktq,
    "nemotron35_embed_ktq",
    "0.1.0",
    "Nemotron-3.5-Embed/Rerank (mistral3): bidirectional KTQ text/image retrieval, TP1",
    {"mistral3", "ktq",  RAD_ARCH_CLAIM_NO_IMPORTS, 0},
    {"mistral3", "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0})
RAD_ARCH_PROBE(nemotron35_embed_ktq)
RAD_ARCH_MULTI_INSTANCE()
#endif
