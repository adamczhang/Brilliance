// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
//
// rad_block_ministral3_ktq.h -- Shared bidirectional Ministral-3 KTQ backbone.
//
// Derived from StillDeadcode/radiance (arch/nemotron35_embed/nemotron35_embed.cpp) and shared by:
//   - plugins/nemotron35_embed_ktq    (mistral3: Nemotron-3.5-Embed / Nemotron-3.5-Rerank)
//   - plugins/nemotron35_decision_ktq (ministral3: Nemotron-3.5-Decision-8B)
//
// Implements the 34-layer bidirectional Ministral-3 trunk:
//   - Exact Ministral-3 BF16 RMSNorm rounding (weightless rmsnorm_p followed by mul_weight)
//   - YaRN rotary (ministral_rope) + Llama-4 position scaling (position_scale, beta)
//   - Bidirectional whole-segment attention (attn_dense, causal=0, max_ctx <= 32768)
//   - Chunked FFN execution (ffn-chunk, default 8192) to bound gate_up/ff activation VRAM
//   - KTQ (ktqi, mad/cub) + rotated INT8 (i8a8h) + KtqAq (f16/fp8g128/i8g128) and KtqNtPrep
#ifndef RAD_BLOCK_MINISTRAL3_KTQ_H
#define RAD_BLOCK_MINISTRAL3_KTQ_H

#include <arch/rad_arch.h>
#include "ktq_dense_op.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace rad::ktq {

using namespace rad::arch;

/* Default FFN chunk size (matches upstream arch/nemotron35_embed). */
constexpr int64_t kMinistral3FfnChunk = 8192;

inline const RadOptionSpec* ministral3_option_table() {
    static const RadOptionSpec kOptions[] = {
        { "ffn-chunk", RAD_OPT_INT, "8192", nullptr, 0,
          "tokens the FFN runs at a time within a step; its buffers are sized by it, 0 = the whole step" },
    };
    return kOptions;
}
inline int ministral3_option_count() { return 1; }
inline const RadOptionSpec* ministral3_option_at(int i) {
    return i == 0 ? &ministral3_option_table()[0] : nullptr;
}

/* JSON booleans reach plugins as 0/1, while out-of-tree callers may use their JSON spelling. */
inline bool ministral3_false_value(const char* s) {
    return s && (!std::strcmp(s, "0") || !std::strcmp(s, "false"));
}

/* Parse Ministral-3 YaRN parameters under `rope_prefix` (for example
 * "text_config.rope_parameters." or "rope_parameters.") into `g`. */
inline int ministral3_read_rope(Geom& g, const RadModelMeta* meta, const char* rope_prefix) {
    const std::string pre(rope_prefix ? rope_prefix : "rope_parameters.");
    auto val = [&](const char* key, const char* fallback = nullptr) {
        return rad_meta_gets(meta, (pre + key).c_str(), fallback);
    };
    const char* type = val("rope_type", val("type"));
    if (!type || std::strcmp(type, "yarn")) return RAD_E_UNSUPPORTED;
    const double factor = rad_meta_getf(meta, (pre + "factor").c_str(), 0);
    const double num = rad_meta_getf(meta, (pre + "mscale").c_str(), NAN);
    const double den = rad_meta_getf(meta, (pre + "mscale_all_dim").c_str(), NAN);
    if (!(factor >= 1) || !std::isfinite(factor) || !std::isfinite(num) || !std::isfinite(den) ||
        num < 0 || den < 0)
        return RAD_E_INVAL;
    auto magnitude = [&](double m) { return factor > 1 ? 1 + 0.1 * m * std::log(factor) : 1; };
    const double mag = num && den ? magnitude(num) / magnitude(den) : magnitude(1);
    if (!(mag > 0) || !std::isfinite(mag)) return RAD_E_INVAL;

    const std::string k_mscale = pre + "mscale";
    const std::string k_mscale_all = pre + "mscale_all_dim";
    const std::string k_attn_factor = pre + "attention_factor";
    std::vector<const char*> keys, vals;
    for (int i = 0; i < meta->n_kv; ++i) {
        const char* k = meta->kv_key[i];
        if (!std::strcmp(k, k_mscale.c_str()) || !std::strcmp(k, k_mscale_all.c_str())) continue;
        keys.push_back(k);
        vals.push_back(meta->kv_val[i]);
    }
    char mag_text[48];
    std::snprintf(mag_text, sizeof mag_text, "%.17g", mag);
    const std::string derived = mag_text;
    if (!val("attention_factor")) {
        keys.push_back(k_attn_factor.c_str());
        vals.push_back(derived.c_str());
    }
    RadModelMeta view = *meta;
    view.n_kv = (int)keys.size();
    view.kv_key = keys.data();
    view.kv_val = vals.data();
    return yarn_from(g, &view, "", g.head_dim);
}

struct Ministral3LayerKTQ {
    rad_weight norm = 0, ff_norm = 0;
    KtqDenseWeight wt_q{}, wt_k{}, wt_v{}, wt_o{}, wt_gate_up{}, wt_down{};
    KtqAq aq_qkv{}, aq_o{}, aq_gu{}, aq_down{};
    KtqNtPrep prep_qkv{}, prep_gu{};
    KtqI8In i8_qkv{}, i8_o{}, i8_gu{}, i8_down{};
    rad_op in_norm = 0, in_gain = 0;
    rad_op op_q = 0, op_pack_q = 0, op_k = 0, op_pack_k = 0, op_v = 0;
    rad_op rope = 0, qscale = 0, attn = 0, op_o = 0, add_attn = 0;
    rad_op pre_ff = 0, ff_gain = 0, op_gate_up = 0, act = 0, gate_mul = 0, op_down = 0, add_ff = 0;
};

struct Ministral3TrunkKTQ {
    struct Config {
        const char* plugin_name = "ministral3_ktq";
        const char* source_scope = "";         /* Names prefix for checkpoint source keys */
        const char* ckpt_prefix = "model.";    /* e.g. "language_model." or "model." */
        const char* rope_prefix = "rope_parameters.";
        double      beta = 0.0;
        int64_t     original = 0;
    };

    Geom g{};
    Names nm{""}, source{""};
    KtqAqBuf aq_buf{};
    KtqNtPrepBuf prep_buf{};
    rad_buf x = 0, h = 0, q = 0, k = 0, v = 0, qkv = 0, attn = 0, o = 0, gu = 0, ff = 0;
    int64_t ffn_rows = 0; /* rows of gu and ff: ffn-chunk (0: max_tok), at most max_tok */
    rad_weight tok = 0, norm = 0;
    rad_op embed = 0, final_norm = 0, final_gain = 0;
    std::vector<Ministral3LayerKTQ> layers;

    static int bf16_only(RadBuilder* b, const char* plugin_name, const char* name) {
        const RadEncoding plain = rad_enc_plain(RAD_BF16);
        RadEncoding enc{};
        const int rc = rad_weight_encoding(b, name, &enc, nullptr, nullptr);
        if (rc == RAD_E_NOTFOUND) return RAD_OK;
        if (rc < 0) return rc;
        if (rad_enc_equal(&enc, &plain)) return RAD_OK;
        std::fprintf(stderr, "radiance: %s requires BF16 weight '%s'\n", plugin_name, name);
        return RAD_E_UNSUPPORTED;
    }

    int declare_trunk(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx,
                      const Config& cfg, int64_t* out_n_ktq, int64_t* out_n_aq) {
        nm = Names(ctx->scope);
        source = Names(cfg.source_scope ? cfg.source_scope : "");
        RAD_ARCH_TRY(geom_from(g, meta, ctx, "bf16", RAD_BF16));
        if (g.n_head_kv <= 0 || g.n_head % g.n_head_kv || g.head_dim % 2) return RAD_E_INVAL;
        RAD_ARCH_TRY(ministral3_read_rope(g, meta, cfg.rope_prefix));

        const KtqKernelOpts kopt = ktq_kernel_opts_build(
            b, cfg.plugin_name, (int)g.n_layer,
            {"blk.%d.attn_q.weight", "blk.%d.attn_k.weight", "blk.%d.attn_v.weight",
             "blk.%d.attn_o.weight", "blk.%d.ffn_gate_up.weight", "blk.%d.ffn_down.weight"},
            [&](const char* pat, int l) { return nm.f(pat, l); },
            !ctx->shape_probe && ctx->rank == 0);
        KtqKernelOptsScope kopt_scope(&kopt);

        const int64_t T = g.max_tok, E = g.n_embd, Q = g.q_dim(), K = g.kv_dim(), F = g.n_ff;
        const int64_t chunk = rad_param_geti(meta->options, meta->n_options, "ffn-chunk",
                                             rad_meta_geti(meta, "ffn-chunk", kMinistral3FfnChunk));
        if (chunk < 0) {
            std::fprintf(stderr,
                         "radiance: %s: ffn-chunk is %lld; it takes 0 (the whole step) or a token count\n",
                         cfg.plugin_name, (long long)chunk);
            return RAD_E_INVAL;
        }
        const int64_t C = ffn_rows = chunk ? std::min(T, chunk) : T;

        x = decl_b(b, nm.f("x"), RAD_BF16, {T, E});
        h = decl_b(b, nm.f("h"), RAD_BF16, {T, E});
        qkv = decl_b(b, nm.f("qkv"), RAD_BF16, {T, Q + 2 * K});
        attn = decl_b(b, nm.f("attn"), RAD_BF16, {T, Q});
        o = decl_b(b, nm.f("o"), RAD_BF16, {T, E});
        gu = decl_b(b, nm.f("gate_up"), RAD_BF16, {C, 2 * F});
        ff = decl_b(b, nm.f("ff"), RAD_BF16, {C, F});

        aq_buf.name = nm.f("ktq_aq");
        aq_buf.rows = T;
        aq_buf.width = ktq_aq_row_width({{E, 3}, {Q, 1}, {F, 1}});
        aq_buf.name_xb = nm.f("ktq_aq_xb");
        aq_buf.rows_xb = std::min<int64_t>(T, KTQI_AQ_XB_MAX_ROWS);
        aq_buf.width_xb = ktq_aq_xb_row_width({{E, 3}, {Q, 1}, {F, 1}});
        const char* nm_aq_f16 = nm.f("ktq_aq_f16");
        aq_buf.name_f16 = nullptr;
        aq_buf.rows_f16 = 0;
        aq_buf.width_f16 = ktq_aq_f16_row_width({{F, 1}});

        prep_buf.name = nm.f("ktq_nt_prep");
        prep_buf.rows = T;
        prep_buf.width = ktq_nt_prep_row_width({{E, 3}, {E, 2}});

        auto bf16_weight = [&](const char* dest, const char* src,
                               std::initializer_list<int64_t> shape, RadWeightGroup group) {
            if (map_copy(b, dest, src) < 0) return rad_weight(0);
            return decl_w(b, dest, RAD_BF16, shape, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, group);
        };
        auto rms = [&] {
            /* Ministral rounds the weightless norm before multiplying by the BF16 gain. */
            return RAD_OP(b, "rmsnorm_p",
                          RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_F64("eps", g.eps),
                                     RAD_STR("dtype", "bf16")),
                          RAD_NOWEIGHTS);
        };
        auto gain = [&](rad_weight w) {
            return RAD_OP(b, "mul_weight",
                          RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(w));
        };
        auto add = [&] {
            return RAD_OP(b, "add",
                          RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_STR("dtype", "bf16")),
                          RAD_NOWEIGHTS);
        };

        const char* cp = cfg.ckpt_prefix ? cfg.ckpt_prefix : "model.";
        RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), source.f("%sembed_tokens.weight", cp)));
        tok = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, E}, RAD_ACCESS_VOCAB,
                     RAD_SHARD_NONE, grp_model());
        norm = bf16_weight(nm.f("output_norm.weight"), source.f("%snorm.weight", cp), {E},
                           grp_model());
        embed = rw(b,
                   RAD_OP(b, "embed_lookup",
                          RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                     RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(tok)),
                   {}, {x});

        int64_t n_ktq = 0, n_aq_sites = 0;
        const int64_t gu_parts[2] = {F, F};
        layers.resize((size_t)g.n_layer);

        /* Pass 1: declare weights so non-ktqi scratch buffers (q/k/v) and aq_buf.rows_f16 are exact. */
        bool need_q = false, need_k = false, need_v = false;
        int64_t aq_f16_rows = 0;
        for (int64_t i = 0; i < g.n_layer; ++i) {
            Ministral3LayerKTQ& l = layers[(size_t)i];
            const auto group = grp_layer((int)i);
            const auto n = (long long)i;

            l.norm = bf16_weight(nm.f("blk.%lld.attn_norm.weight", n),
                                 source.f("%slayers.%lld.input_layernorm.weight", cp, n), {E},
                                 group);
            l.ff_norm = bf16_weight(
                nm.f("blk.%lld.ffn_norm.weight", n),
                source.f("%slayers.%lld.post_attention_layernorm.weight", cp, n), {E}, group);

            const char* wq = nm.f("blk.%lld.attn_q.weight", n);
            const char* wk = nm.f("blk.%lld.attn_k.weight", n);
            const char* wv = nm.f("blk.%lld.attn_v.weight", n);
            const char* wo = nm.f("blk.%lld.attn_o.weight", n);
            const char* wgu = nm.f("blk.%lld.ffn_gate_up.weight", n);
            const char* wdn = nm.f("blk.%lld.ffn_down.weight", n);

            RAD_ARCH_TRY(
                map_copy(b, wq, source.f("%slayers.%lld.self_attn.q_proj.weight", cp, n)));
            RAD_ARCH_TRY(
                map_copy(b, wk, source.f("%slayers.%lld.self_attn.k_proj.weight", cp, n)));
            RAD_ARCH_TRY(
                map_copy(b, wv, source.f("%slayers.%lld.self_attn.v_proj.weight", cp, n)));
            RAD_ARCH_TRY(
                map_copy(b, wo, source.f("%slayers.%lld.self_attn.o_proj.weight", cp, n)));
            RAD_ARCH_TRY(map_concat(b, wgu,
                                    {source.f("%slayers.%lld.mlp.gate_proj.weight", cp, n),
                                     source.f("%slayers.%lld.mlp.up_proj.weight", cp, n)},
                                    0));
            RAD_ARCH_TRY(map_copy(b, wdn, source.f("%slayers.%lld.mlp.down_proj.weight", cp, n)));

            RAD_ARCH_TRY(
                decl_ktq_weight(b, wq, Q, E, RAD_SHARD_NONE, group, 0, nullptr, &l.wt_q, 1));
            RAD_ARCH_TRY(
                decl_ktq_weight(b, wk, K, E, RAD_SHARD_NONE, group, 0, nullptr, &l.wt_k, 1));
            RAD_ARCH_TRY(
                decl_ktq_weight(b, wv, K, E, RAD_SHARD_NONE, group, 0, nullptr, &l.wt_v, 1));
            RAD_ARCH_TRY(ktq_act_same("attn_qkv", (int)i, {&l.wt_q, &l.wt_k, &l.wt_v}));
            RAD_ARCH_TRY(
                decl_ktq_weight(b, wo, E, Q, RAD_SHARD_NONE, group, 0, nullptr, &l.wt_o, 1));
            RAD_ARCH_TRY(decl_ktq_weight(b, wgu, 2 * F, E, RAD_SHARD_NONE, group, 2, gu_parts,
                                         &l.wt_gate_up, 1));
            RAD_ARCH_TRY(
                decl_ktq_weight(b, wdn, E, F, RAD_SHARD_NONE, group, 0, nullptr, &l.wt_down, 1));

            for (const KtqDenseWeight* w :
                 {&l.wt_q, &l.wt_k, &l.wt_v, &l.wt_o, &l.wt_gate_up, &l.wt_down}) {
                if (w->is_ktq) ++n_ktq;
            }
            if (!l.wt_q.is_ktqi) need_q = true;
            if (!l.wt_k.is_ktqi) need_k = true;
            if (!l.wt_v.is_ktqi) need_v = true;
            if (ktq_aq_f16_weight(l.wt_down)) {
                if (ktq_act_is_twopass_prefill_str(l.wt_down.act)) {
                    aq_f16_rows = std::max(aq_f16_rows,
                                           std::min<int64_t>(C, (int64_t)KTQI_FP8_MIN_ROWS - 1));
                } else {
                    aq_f16_rows = C;
                }
            } else if (ktq_aq_weight(l.wt_down)) {
                aq_f16_rows = std::max(aq_f16_rows, std::min<int64_t>(C, ktq_aq_f16_max_rows()));
            }
        }
        if (need_q) q = decl_b(b, nm.f("q"), RAD_BF16, {T, Q});
        if (need_k) k = decl_b(b, nm.f("k"), RAD_BF16, {T, K});
        if (need_v) v = decl_b(b, nm.f("v"), RAD_BF16, {T, K});
        if (!x || !h || !qkv || !attn || !o || !gu || !ff ||
            (need_q && !q) || (need_k && !k) || (need_v && !v))
            return RAD_E_INVAL;
        aq_buf.rows_f16 = aq_f16_rows;

        /* Pass 2: declare ops across all layers. */
        for (int64_t i = 0; i < g.n_layer; ++i) {
            Ministral3LayerKTQ& l = layers[(size_t)i];
            const auto n = (long long)i;

            l.in_norm = rw(b, rms(), {x}, {h});
            l.in_gain = rw(b, gain(l.norm), {h}, {h});

            RAD_ARCH_TRY(l.aq_qkv.declare(b, T, E, "none", 0.0, 0.0, RAD_BF16,
                                          {&l.wt_q, &l.wt_k, &l.wt_v}, &aq_buf, h, 0, 0, 0));
            if (l.aq_qkv.any()) ++n_aq_sites;
            RAD_ARCH_TRY(
                l.i8_qkv.declare(b, nm.f("blk.%lld.attn_in", n), T, E, h,
                                 {&l.wt_q, &l.wt_k, &l.wt_v}));
            if (!l.i8_qkv.op_q) {
                RAD_ARCH_TRY(l.prep_qkv.declare(b, T, E, RAD_BF16,
                                                {&l.wt_q, &l.wt_k, &l.wt_v}, &prep_buf, h,
                                                &l.aq_qkv));
            }
            const KtqNtPrep* pqkv = l.prep_qkv.op ? &l.prep_qkv : nullptr;
            if (l.wt_q.is_ktqi) {
                l.op_q = decl_ktq_proj(b, T, Q, E, "bf16", l.wt_q, h, qkv, &l.aq_qkv, 0, pqkv);
            } else {
                l.op_q = decl_ktq_proj(b, T, Q, E, "bf16", l.wt_q, h, q, &l.aq_qkv, 0, pqkv);
                l.op_pack_q = rw(b,
                                 RAD_OP(b, "cast",
                                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", Q),
                                                   RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                                        RAD_NOWEIGHTS),
                                 {q}, {qkv});
            }
            if (l.wt_k.is_ktqi) {
                l.op_k = decl_ktq_proj(b, T, K, E, "bf16", l.wt_k, h, qkv, &l.aq_qkv, 1, pqkv);
            } else {
                l.op_k = decl_ktq_proj(b, T, K, E, "bf16", l.wt_k, h, k, &l.aq_qkv, 1, pqkv);
                l.op_pack_k = rw(b,
                                 RAD_OP(b, "cast",
                                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", K),
                                                   RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                                        RAD_NOWEIGHTS),
                                 {k}, {qkv});
            }
            l.op_v = decl_ktq_proj(b, T, K, E, "bf16", l.wt_v, h, l.wt_v.is_ktqi ? qkv : v,
                                   &l.aq_qkv, 2, pqkv);

            l.rope = rw(b,
                        decl_rotary(b, g, "ministral_rope",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", g.head_dim),
                                               RAD_INT("n_head", g.n_head),
                                               RAD_INT("n_head_kv", g.n_head_kv),
                                               RAD_F64("theta", g.theta), RAD_STR("dtype", "bf16")),
                                    RAD_NOWEIGHTS),
                        {qkv}, {qkv});
            l.qscale = rw(b,
                          RAD_OP(b, "position_scale",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", Q),
                                            RAD_INT("original", cfg.original),
                                            RAD_F64("beta", cfg.beta), RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                          {qkv}, {qkv});
            const rad_op attn_op =
                RAD_OP(b, "attn_dense",
                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", g.head_dim),
                                  RAD_INT("gqa", g.gqa()), RAD_INT("causal", 0),
                                  RAD_INT("max_seqlen", std::min(T, g.max_ctx)),
                                  RAD_STR("dtype", "bf16"),
                                  RAD_F64("scale", 1.0 / std::sqrt((double)g.head_dim))),
                       RAD_NOWEIGHTS);
            l.attn = l.wt_v.is_ktqi ? rw(b, attn_op, {qkv}, {attn})
                                    : rw(b, attn_op, {qkv, v}, {attn});

            RAD_ARCH_TRY(l.aq_o.declare(b, T, Q, "none", 0.0, 0.0, RAD_BF16, {&l.wt_o}, &aq_buf,
                                        attn, 0, 0, 0));
            if (l.aq_o.any()) ++n_aq_sites;
            RAD_ARCH_TRY(
                l.i8_o.declare(b, nm.f("blk.%lld.attn_out_in", n), T, Q, attn, {&l.wt_o}));
            l.op_o = decl_ktq_proj(b, T, E, Q, "bf16", l.wt_o, attn, o, &l.aq_o, 0);
            l.add_attn = rw(b, add(), {x, o}, {x});

            l.pre_ff = rw(b, rms(), {x}, {h});
            l.ff_gain = rw(b, gain(l.ff_norm), {h}, {h});

            RAD_ARCH_TRY(l.aq_gu.declare(b, C, E, "none", 0.0, 0.0, RAD_BF16, {&l.wt_gate_up},
                                         &aq_buf, h, 0, 0, 0));
            if (l.aq_gu.any()) ++n_aq_sites;
            RAD_ARCH_TRY(
                l.i8_gu.declare(b, nm.f("blk.%lld.ffn_in", n), T, E, h, {&l.wt_gate_up}));
            if (!l.i8_gu.op_q) {
                RAD_ARCH_TRY(l.prep_gu.declare(b, C, E, RAD_BF16, {&l.wt_gate_up}, &prep_buf, h,
                                               &l.aq_gu));
            }
            l.op_gate_up = decl_ktq_proj(b, C, 2 * F, E, "bf16", l.wt_gate_up, h, gu, &l.aq_gu, 0,
                                         l.prep_gu.op ? &l.prep_gu : nullptr);

            l.act = rw(b,
                       RAD_OP(b, "silu",
                              RAD_PARAMS(RAD_RANGE("M", 1, C), RAD_INT("n", F),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                       {gu}, {gu});
            l.gate_mul = rw(b,
                            RAD_OP(b, "mul",
                                   RAD_PARAMS(RAD_RANGE("M", 1, C), RAD_INT("n", F),
                                              RAD_STR("dtype", "bf16")),
                                   RAD_NOWEIGHTS),
                            {gu}, {ff});
            aq_buf.name_f16 = nm_aq_f16;
            aq_buf.allow_f16_weights = true;
            RAD_ARCH_TRY(l.aq_down.declare(b, C, F, "silu_mul", 0.0, 0.0, RAD_BF16, {&l.wt_down},
                                           &aq_buf, gu, 0, 0, 0));
            aq_buf.allow_f16_weights = false;
            aq_buf.name_f16 = nullptr;
            if (l.aq_down.any()) ++n_aq_sites;
            RAD_ARCH_TRY(
                l.i8_down.declare(b, nm.f("blk.%lld.ffn_down_in", n), C, F, ff, {&l.wt_down}));
            l.op_down = decl_ktq_proj(b, C, E, F, "bf16", l.wt_down, ff, o, &l.aq_down, 0);
            l.add_ff = rw(b, add(), {x, o}, {x});

            if (!l.norm || !l.ff_norm || !l.op_q || !l.op_k || !l.op_v || !l.op_o ||
                !l.op_gate_up || !l.op_down)
                return RAD_E_INVAL;
        }

        final_norm = rw(b, rms(), {x}, {h});
        final_gain = rw(b, gain(norm), {h}, {h});
        if (!tok || !norm || !embed || !final_norm || !final_gain) return RAD_E_INVAL;

        RAD_ARCH_TRY(bf16_only(b, cfg.plugin_name, nm.f("token_embd.weight")));
        RAD_ARCH_TRY(bf16_only(b, cfg.plugin_name, nm.f("output_norm.weight")));
        for (int64_t i = 0; i < g.n_layer; ++i) {
            RAD_ARCH_TRY(bf16_only(b, cfg.plugin_name, nm.f("blk.%lld.attn_norm.weight", (long long)i)));
            RAD_ARCH_TRY(bf16_only(b, cfg.plugin_name, nm.f("blk.%lld.ffn_norm.weight", (long long)i)));
        }

        if (out_n_ktq) *out_n_ktq = n_ktq;
        if (out_n_aq) *out_n_aq = n_aq_sites;
        return RAD_OK;
    }

    void step_layers(RadCtx* c, int64_t T, const RadOperand& pos, const RadOperand& cu) const {
        const int64_t E = g.n_embd, Q = g.q_dim(), K = g.kv_dim(), F = g.n_ff;
        const int64_t step_c = ffn_rows > 0 ? ffn_rows : T;
        for (const Ministral3LayerKTQ& l : layers) {
            RAD_ISSUE_N(c, l.in_norm, T, brows(x, T), brows(h, T));
            RAD_ISSUE_N(c, l.in_gain, T, brows(h, T), RAD_W(l.norm), brows(h, T));

            const KtqAq* aq_qkv = l.aq_qkv.issue(c, T);
            const KtqNtPrep* prep_qkv = aq_qkv ? nullptr : l.prep_qkv.issue(c, T);
            l.i8_qkv.issue(c, T);
            if (l.wt_q.is_ktqi) {
                issue_ktq_proj_out_opd(c, l.op_q, T, l.wt_q, h, bcol(qkv, 0, Q, T), aq_qkv, prep_qkv);
            } else {
                issue_ktq_proj(c, l.op_q, T, l.wt_q, h, q, aq_qkv, prep_qkv);
                RAD_ISSUE_N(c, l.op_pack_q, T, brows(q, T), bcol(qkv, 0, Q, T));
            }
            if (l.wt_k.is_ktqi) {
                issue_ktq_proj_out_opd(c, l.op_k, T, l.wt_k, h, bcol(qkv, Q, K, T), aq_qkv, prep_qkv);
            } else {
                issue_ktq_proj(c, l.op_k, T, l.wt_k, h, k, aq_qkv, prep_qkv);
                RAD_ISSUE_N(c, l.op_pack_k, T, brows(k, T), bcol(qkv, Q, K, T));
            }
            if (l.wt_v.is_ktqi) {
                issue_ktq_proj_out_opd(c, l.op_v, T, l.wt_v, h, bcol(qkv, Q + K, K, T),
                                       aq_qkv, prep_qkv);
            } else {
                issue_ktq_proj(c, l.op_v, T, l.wt_v, h, v, aq_qkv, prep_qkv);
            }

            RAD_ISSUE_N(c, l.rope, T, brows(qkv, T), pos);
            RAD_ISSUE_N(c, l.qscale, T, bcol(qkv, 0, Q, T), pos);
            RAD_ISSUE_N(c, l.attn, T, bcol(qkv, 0, Q, T), bcol(qkv, Q, K, T),
                        l.wt_v.is_ktqi ? bcol(qkv, Q + K, K, T) : brows(v, T), cu, brows(attn, T));

            const KtqAq* aq_o = l.aq_o.issue(c, T);
            l.i8_o.issue(c, T);
            issue_ktq_proj(c, l.op_o, T, l.wt_o, attn, o, aq_o);
            RAD_ISSUE_N(c, l.add_attn, T, brows(x, T), brows(o, T), brows(x, T));

            RAD_ISSUE_N(c, l.pre_ff, T, brows(x, T), brows(h, T));
            RAD_ISSUE_N(c, l.ff_gain, T, brows(h, T), RAD_W(l.ff_norm), brows(h, T));

            for (int64_t r0 = 0; r0 < T; r0 += step_c) {
                const int64_t n = std::min(step_c, T - r0);
                const KtqAq* aq_gu = l.aq_gu.issue_rows(c, r0, n);
                const KtqNtPrep* prep_gu = aq_gu ? nullptr : l.prep_gu.issue_rows(c, r0, n);
                l.i8_gu.issue_rows(c, r0, n);
                issue_ktq_proj_rows(c, l.op_gate_up, n, r0, l.wt_gate_up, h, E, gu, 2 * F,
                                    aq_gu, 0, prep_gu);

                const KtqAq* aq_dn = l.aq_down.issue(c, n);
                if (!aq_dn) {
                    RAD_ISSUE_N(c, l.act, n, bcol(gu, 0, F, n), bcol(gu, 0, F, n));
                    RAD_ISSUE_N(c, l.gate_mul, n, bcol(gu, 0, F, n), bcol(gu, F, F, n),
                                brows(ff, n));
                }
                l.i8_down.issue(c, n);
                issue_ktq_proj_rows(c, l.op_down, n, 0, l.wt_down, ff, F, o, E, aq_dn, r0);
            }
            RAD_ISSUE_N(c, l.add_ff, T, brows(x, T), brows(o, T), brows(x, T));
        }
        RAD_ISSUE_N(c, final_norm, T, brows(x, T), brows(h, T));
        RAD_ISSUE_N(c, final_gain, T, brows(h, T), RAD_W(norm), brows(h, T));
    }
};

}  // namespace rad::ktq

#endif  // RAD_BLOCK_MINISTRAL3_KTQ_H
