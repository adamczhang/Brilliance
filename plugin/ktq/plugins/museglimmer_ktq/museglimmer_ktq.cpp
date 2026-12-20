// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance arch/museglimmer (v2.10.1), modified for KTQ.
/* museglimmer_ktq.cpp -- Meta Muse Glimmer 1.0 and 1.5 30B dense KTQ architecture plugin (ABI 51).
 *
 * Serves Meta's Muse Glimmer dense family (52 layers, hidden 6656, ffn 19968, vocab 202048,
 * 32 Q heads / 2 KV heads x 128, repeating [sliding(2048, RoPE 500k), sliding, sliding, full(NoPE)],
 * separate self_attn.gate_proj sigmoid output gate, weightless embed RMSNorm, weightless Q/K
 * RMSNorm with qk_scale_factor=3.87, four Gemma-2 centered RMSNorms per layer at 1e-5 / 1e-8,
 * plain final norm with output_multiplier, and final_logit_softcapping=20.0) under KTQ-v1
 * (`ktqi_dense` 1/8-step fractional rates on codebook `mad`, with `KtqAq` producer-fused
 * quantisation and automatic `int8_verify` up to 5.1 bpw), stock rotated int8 (`i8a8h` via
 * `KtqI8In`), or BF16 fallback per linear.
 *
 * Vocabulary edges support hybrid deployment:
 *   - `token_embd.weight`: plain BF16 (`embed_lookup`), host-table (`KtqHostTable` `i8` planes or
 *     `ktq_hpack`), trellis (`embed_ktqi`), or codebook (`embed_tq`).
 *   - `output.weight` (`lm_head.weight`): plain BF16 (`logits_gemm`), stock `i8` per-128
 *     (`logits_gemm`), or `ktqi` trellis (`ktqi_dense`, including replicated R16 row-span split
 *     at TP > 1 and `ktqi_rerank` for DFlash-2 candidate rescoring).
 *
 * Multimodal vision keeps the complete BF16 vision tower (`rad_block_museglimmer_vision_ktq.h`),
 * supporting Muse Glimmer 1.5 `use_ij_pos_encoding=true` and `video_compression_ratio=4`.
 * Speculation supports the official Muse Glimmer 1.5 DFlash-2 drafter (`DFlash2DraftModel` via
 * `rad_block_dflash2_ktq.h`) as well as Muse Glimmer 1.0 DFlash-1 (`rad_block_dflash1.h`).
 */
#include <arch/rad_arch.h>
#include <arch/rad_block_dflash1.h>
#include <arch/rad_block_vit.h>
#include <arch/rad_linear.h>
#include "ktq_dense_op.h"
#include "ktq_host_table.h"
#include "ktq_kernel_opts.h"
#include "rad_block_dflash2_ktq.h"
#include "rad_block_museglimmer_vision_ktq.h"
#include "rad_museglimmer_chat_ktq.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace museglimmer_ktq {

using namespace rad::arch;
using namespace rad::ktq;

static bool muse_draft_is_dflash2(const RadModelMeta* meta) {
    const char* da = rad_meta_gets(meta, "draft.architectures", "");
    return da && std::strstr(da, "DFlash2");
}

static bool muse_env_on(const char* name, bool dflt = true) {
    const char* v = std::getenv(name);
    if (!v || !*v) return dflt;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 && std::strcmp(v, "false") != 0;
}

constexpr int64_t kMuseArMaxM = 64;

/* Token embedding supporting BF16 (`embed_lookup`), host tables (`KtqHostTable`: i8/u8/i4/u4
 * planes or ktq_hpack), `embed_ktqi`, and `embed_tq`, with exact TP>1 media scatter semantics. */
struct MuseEmbed {
    rad_buf      dst      = 0;
    rad_weight   w_tok    = 0;
    rad_weight   w_scale  = 0;
    rad_weight   w_table  = 0;
    rad_weight   w_suh    = 0;
    rad_weight   w_svh    = 0;
    int          tok_bits = 0;
    int          tok_m    = 0;
    int          tok_cb   = 0;
    int          tok_r16  = 0;
    int64_t      n_embd   = 0;
    KtqHostTable host_table{};
    rad_buf      dst_host = 0;
    rad_op       op       = 0;
    rad_op       op_copy  = 0;
    rad_op       op_zero  = 0;
    rad_op       op_ar    = 0;

    bool is_bf16() const { return !host_table.active() && !tok_bits && !tok_m; }

    static rad_op decl_ktqi(RadBuilder* b, const Geom& g, int64_t max_rows, rad_buf out,
                            rad_weight tok, rad_weight suh, rad_weight svh,
                            int m, int cb, int r16) {
        const rad_weight wt[3] = { tok, suh, svh };
        return rw(b, RAD_OP(b, "embed_ktqi",
                            RAD_PARAMS(RAD_RANGE("M", 1, max_rows), RAD_INT("n_embd", g.n_embd),
                                       RAD_INT("n_vocab", g.n_vocab_all), RAD_INT("m", m),
                                       RAD_STR("codebook", ktqi_codebook_name(cb)),
                                       RAD_INT("r16", r16)),
                            wt, 3),
                  {}, {out});
    }

    int declare(RadBuilder* b, Names& nm, const Geom& g, int64_t max_rows, rad_buf out,
                bool with_media) {
        *this = MuseEmbed{};
        dst = out;
        n_embd = g.n_embd;
        if (!dst || max_rows <= 0) return RAD_E_INVAL;

        const char* src = nm.f("token_embd.weight");
        RadEncoding te{};
        if (rad_weight_encoding(b, src, &te, nullptr, nullptr) == RAD_OK &&
            !(rad_enc_is(&te, "plain") && te.n_planes == 1 && te.plane[0].dtype == RAD_BF16)) {
            int er_m = 0, er_cb = 0, er_stk = 0, er_r16 = 0;
            int64_t er_rows = 0, er_cols = 0;
            if (KtqHostTable::probe(te, g.n_vocab_all, g.n_embd, &host_table)) {
                RAD_ARCH_TRY(host_table.declare_weights(b, nm, src, "token_embd", g.n_vocab_all,
                                                        g.n_embd, te, true));
                w_tok = host_table.w0;
            } else if (ktqi_encoding_is(&te) &&
                       ktqi_encoding_read_r16(&te, &er_m, &er_cb, &er_stk, &er_rows, &er_cols,
                                              &er_r16) == RAD_OK) {
                if (er_stk || er_rows != g.n_vocab_all || er_cols != g.n_embd ||
                    g.n_vocab_all % 16 || g.n_embd % 16) {
                    fprintf(stderr, "radiance: museglimmer_ktq: token_embd ktqi shape mismatch "
                                    "(%lldx%lld, stacked=%d, expected %lldx%lld)\n",
                            (long long)er_rows, (long long)er_cols, er_stk,
                            (long long)g.n_vocab_all, (long long)g.n_embd);
                    return RAD_E_SHAPE;
                }
                tok_m = er_m;
                tok_cb = er_cb;
                tok_r16 = er_r16;
                w_tok = decl_view(b, nm.f("token_embd.record"), src, "record", RAD_U32,
                                  {g.n_vocab_all / 16, ktqi_row_words(g.n_embd, tok_m)},
                                  RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
                w_suh = decl_view(b, nm.f("token_embd.suh"), src, "suh", RAD_F16, {1, g.n_embd},
                                  RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
                w_svh = decl_view(b, nm.f("token_embd.svh"), src, "svh", RAD_F16,
                                  {g.n_vocab_all, 1}, RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
                if (!w_tok || !w_suh || !w_svh) return RAD_E_INVAL;
            } else if (rad_enc_is(&te, "affine") && !std::strcmp(te.transform, "fwht128")) {
                const RadEncPlane* cp = rad_enc_plane(&te, "codes");
                const RadEncPlane* sp = rad_enc_plane(&te, "scale");
                const RadEncPlane* tp = rad_enc_plane(&te, "table");
                const int bits = cp ? rad_dtype_bits(cp->dtype) : 0;
                if (!cp || !sp || !tp || bits < 1 || bits > 8 || g.n_embd % 128 ||
                    sp->dtype != RAD_BF16 || sp->block[0] != 1 || sp->block[1] != 128 ||
                    tp->dtype != RAD_F32) {
                    fprintf(stderr, "radiance: museglimmer_ktq: unsupported fwht128 token_embd "
                                    "encoding (bits=%d)\n", bits);
                    return RAD_E_DTYPE;
                }
                tok_bits = bits;
                w_tok = decl_view(b, src, nullptr, "codes", cp->dtype, {g.n_vocab_all, g.n_embd},
                                  RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
                w_scale = decl_view(b, nm.f("token_embd.scale"), src, "scale", RAD_BF16,
                                    {g.n_vocab_all, g.n_embd / 128}, RAD_ACCESS_VOCAB,
                                    RAD_SHARD_NONE, grp_model());
                w_table = decl_view(b, nm.f("token_embd.table"), src, "table", RAD_F32,
                                    {1, (int64_t)1 << tok_bits}, RAD_ACCESS_PER_TOKEN,
                                    RAD_SHARD_NONE, grp_model());
                if (!w_tok || !w_scale || !w_table) return RAD_E_INVAL;
            } else {
                char fmt[256];
                rad_enc_format(&te, fmt, sizeof fmt);
                fprintf(stderr, "radiance: museglimmer_ktq: token_embd.weight has unsupported "
                                "encoding %s\n", fmt);
                return RAD_E_DTYPE;
            }
        } else {
            w_tok = decl_w(b, src, RAD_BF16, {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB,
                           RAD_SHARD_ROW, grp_model());
            if (!w_tok) return RAD_E_INVAL;
        }

        if (host_table.active()) {
            dst_host = decl_b(b, nm.f("x_host"), g.act_dtype, {max_rows, g.n_embd},
                              RAD_BUF_TRANSIENT, RAD_DOMAIN_HOST);
            if (!dst_host) return RAD_E_INVAL;
            op = host_table.declare_op(b, max_rows, g.dtype, 1.0, 0, dst_host);
            op_copy = cast_op(b, max_rows, g.n_embd, g.dtype, g.dtype, dst_host, dst);
            if (!op || !op_copy) return RAD_E_INVAL;
        } else if (tok_bits) {
            const rad_weight wt[3] = { w_tok, w_scale, w_table };
            op = rw(b, RAD_OP(b, "embed_tq",
                              RAD_PARAMS(RAD_RANGE("M", 1, max_rows), RAD_INT("n_embd", g.n_embd),
                                         RAD_INT("n_vocab", g.n_vocab_all),
                                         RAD_INT("bits", tok_bits)),
                              wt, 3),
                    {}, {dst});
        } else if (tok_m) {
            op = decl_ktqi(b, g, max_rows, dst, w_tok, w_suh, w_svh, tok_m, tok_cb, tok_r16);
        } else {
            op = rw(b, RAD_OP(b, "embed_lookup",
                              RAD_PARAMS(RAD_RANGE("M", 1, max_rows), RAD_INT("n_embd", g.n_embd),
                                         RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                         RAD_INT("vocab_offset", g.vocab_off)),
                              RAD_WEIGHTS(w_tok)),
                    {}, {dst});
        }
        if (!op) return RAD_E_INVAL;

        const bool unsharded = !is_bf16();
        if (g.world > 1 && (!unsharded || with_media)) {
            if (unsharded && g.rank > 0) {
                op_zero = rw(b, RAD_OP(b, "fill",
                                       RAD_PARAMS(RAD_RANGE("M", 1, max_rows),
                                                  RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype),
                                                  RAD_F64("value", 0.0)),
                                       RAD_NOWEIGHTS),
                             {}, {dst});
                if (!op_zero) return RAD_E_INVAL;
            }
            op_ar = decl_all_reduce_exact(b, g, dst);
            if (!op_ar) return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    void issue_embed(RadCtx* c, const RadBatch* batch, int64_t T) const {
        if (host_table.active()) {
            host_table.issue(c, op, T, praw(batch->token_ids, RAD_I32, T), brows(dst_host, T));
            RAD_ISSUE_N(c, op_copy, T, brows(dst_host, T), brows(dst, T));
        } else if (tok_bits) {
            RAD_ISSUE_N(c, op, T, praw(batch->token_ids, RAD_I32, T), RAD_W(w_tok), RAD_W(w_scale),
                        RAD_W(w_table), brows(dst, T));
        } else if (tok_m) {
            RAD_ISSUE_N(c, op, T, praw(batch->token_ids, RAD_I32, T), RAD_W(w_tok), RAD_W(w_suh),
                        RAD_W(w_svh), brows(dst, T));
        } else {
            RAD_ISSUE(c, op, praw(batch->token_ids, RAD_I32, T), RAD_W(w_tok), brows(dst, T));
        }
    }

    void step(RadCtx* c, const RadBatch* batch, int64_t T, rad_op op_media_rows) const {
        const bool mm_active = op_media_rows != 0 && batch->n_mm_rows > 0;
        if (!is_bf16()) {
            if (mm_active && op_ar) {
                if (op_zero) RAD_ISSUE_N(c, op_zero, T, brows(dst, T));
                else issue_embed(c, batch, T);
                RAD_ISSUE_N(c, op_media_rows, batch->n_mm_rows,
                            praw2(batch->mm_embd, RAD_BF16, batch->n_mm_rows, n_embd),
                            praw(batch->mm_rows, RAD_I32, batch->n_mm_rows), brows(dst, T));
                RAD_ISSUE_N(c, op_ar, T * n_embd, brows(dst, T), RAD_NONE);
            } else {
                issue_embed(c, batch, T);
                if (mm_active)
                    RAD_ISSUE_N(c, op_media_rows, batch->n_mm_rows,
                                praw2(batch->mm_embd, RAD_BF16, batch->n_mm_rows, n_embd),
                                praw(batch->mm_rows, RAD_I32, batch->n_mm_rows), brows(dst, T));
            }
            return;
        }
        issue_embed(c, batch, T);
        if (mm_active)
            RAD_ISSUE_N(c, op_media_rows, batch->n_mm_rows,
                        praw2(batch->mm_embd, RAD_BF16, batch->n_mm_rows, n_embd),
                        praw(batch->mm_rows, RAD_I32, batch->n_mm_rows), brows(dst, T));
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * n_embd, brows(dst, T), RAD_NONE);
    }
};

struct Layer {
    int full = 0;
    int rope = 0;

    rad_weight w_norm = 0, w_post = 0;
    rad_weight w_fnorm = 0, w_fpost = 0;

    KtqDenseWeight wq{}, wgate{}, wk{}, wv{}, wo{}, wgu{}, wdown{};
    KtqAq          aq_attn{}, aq_o{}, aq_ffn{}, aq_down{};
    KtqI8In        i8_attn{}, i8_o{}, i8_ffn{}, i8_down{};

    rad_op op_norm = 0;
    rad_op op_q = 0, op_gate = 0, op_k = 0, op_v = 0;
    rad_op op_qn = 0, op_kn = 0, op_rq = 0, op_rk = 0;
    rad_op op_kv = 0, op_qkrk = 0, op_attn = 0, op_sig = 0, op_mul = 0, op_sigmul = 0;
    rad_op op_o = 0, op_ar = 0;
    rad_op op_post = 0, op_add = 0, op_post_add = 0, op_sw_attn_ffn = 0;
    rad_op op_ar_post = 0, op_ar_sw_attn_ffn = 0;
    rad_op op_fnorm = 0, op_gu = 0, op_act = 0, op_down = 0, op_far = 0;
    rad_op op_fpost = 0, op_fadd = 0, op_fpost_add = 0, op_sw_ffn_next = 0;
    rad_op op_ar_fpost = 0, op_ar_sw_ffn_next = 0;
};

struct Model {
    Names   nm{""};
    Geom    g{};
    Geom    g_rope{};
    float   qk_mult  = 0;
    float   post_eps = 0;
    float   out_mult = 0;
    float   softcap  = 0;
    int64_t window   = 0;

    rad_kvgroup kv_win = 0, kv_full = 0;

    /* Residual stream and trunk activations */
    rad_buf  b_x = 0, b_h = 0, b_hout = 0, b_logits = 0;
    rad_buf  b_q = 0, b_gate = 0, b_k = 0, b_v = 0, b_attn = 0;
    rad_buf  b_gu = 0, b_ffn = 0;
    KtqAqBuf aq{};

    /* Vocabulary edges */
    MuseEmbed      embed{};
    rad_weight     w_out_norm = 0, w_lm_head = 0;
    KtqDenseWeight wt_head{};
    rad_buf        b_logits_span = 0;
    rad_op         op_embed_norm = 0, op_final_norm = 0, op_gather = 0;
    rad_op         op_logits = 0, op_logits_span = 0, op_logits_gather = 0, op_cap = 0;
    int64_t        head_span_rows = 0;

    /* Vision tower (complete BF16) */
    bool         media = false;
    rad_op       op_media_rows = 0;
    MuseTowerKTQ vit{};

    /* Drafter: DFlash-2 (1.5) or DFlash-1 (1.0 fallback) */
    bool             have_df = false, have_df2 = false;
    MuseDflash       df{};
    MuseDflash::Wire dfw{};
    Dflash2          df2{};
    Dflash2::Wire    df2w{};
    MuseTaps         taps{};
    rad_kvgroup      kv_draft = 0;

    std::vector<Layer> layers;
};

static Model g_model[MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;

    KtqActScope act_scope(meta, "museglimmer_ktq");

    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));

    if (meta->n_expert > 0) {
        fprintf(stderr, "radiance: museglimmer_ktq refuses a checkpoint with %lld experts\n",
                (long long)meta->n_expert);
        return RAD_E_UNSUPPORTED;
    }

    Geom&  g  = m.g;
    Names& nm = m.nm;

    m.qk_mult  = (float)meta_text_getf(meta, "qk_scale_factor", 3.87);
    m.post_eps = (float)meta_text_getf(meta, "post_norm_eps", 1e-8);
    m.out_mult = (float)meta_text_getf(meta, "output_multiplier", 0.19611613513818404);
    m.softcap  = (float)meta_text_getf(meta, "final_logit_softcapping", 20.0);
    m.window   = meta_text_geti(meta, "sliding_window", 2048);
    const double theta_rope = meta_text_getf(meta, "rope_parameters.rope_theta",
                                    meta_text_getf(meta, "rope_theta", 0.0));
    if (!(m.qk_mult > 0.0f) || !(m.out_mult > 0.0f) || !(m.post_eps > 0.0f) || m.window <= 0 ||
        !(theta_rope > 0.0)) {
        fprintf(stderr, "radiance: museglimmer_ktq: qk_scale_factor %g output_multiplier %g "
                        "post_norm_eps %g sliding_window %lld rope theta %g are all required\n",
                (double)m.qk_mult, (double)m.out_mult, (double)m.post_eps,
                (long long)m.window, theta_rope);
        return RAD_E_INVAL;
    }
    if (g.rope_mc) {
        fprintf(stderr, "radiance: museglimmer_ktq: the trunk has one-component rotary; "
                        "mrope_section is not supported\n");
        return RAD_E_UNSUPPORTED;
    }

    const int64_t n_rot = g.head_dim;

    std::vector<int> full;
    const char* kinds = meta_text_gets(meta, "layer_types", nullptr);
    if (kinds && *kinds)
        RAD_ARCH_TRY(parse_layer_kinds("museglimmer_ktq", kinds, {"full_attention"},
                                       "sliding_attention", &full));
    const int64_t interval = 4;
    if ((int64_t)full.size() < g.n_layer) {
        full.assign((size_t)g.n_layer, 0);
        for (int64_t l = 0; l < g.n_layer; ++l) full[(size_t)l] = is_full_attention(l, interval);
    } else {
        for (int64_t l = 0; l < g.n_layer; ++l) {
            if ((full[(size_t)l] != 0) != is_full_attention(l, interval)) {
                fprintf(stderr, "radiance: museglimmer_ktq: layer_types makes layer %lld %s and "
                                "interval %lld makes it %s\n", (long long)l,
                        full[(size_t)l] ? "full" : "sliding", (long long)interval,
                        is_full_attention(l, interval) ? "full" : "sliding");
                return RAD_E_UNSUPPORTED;
            }
        }
    }

    std::vector<float> theta((size_t)g.n_layer, 0.0f);
    const char* thetas = meta_text_gets(meta, "layer_rope_theta", nullptr);
    if (thetas && *thetas) {
        size_t i = 0;
        for_each_token(thetas, [&](const char* t, size_t n) {
            if (i >= theta.size()) return false;
            const std::string tok(t, n);
            char* e = nullptr;
            const double v = std::strtod(tok.c_str(), &e);
            theta[i++] = e == tok.c_str() ? -1.0f : (float)v;
            return true;
        });
        if (i < theta.size()) {
            fprintf(stderr, "radiance: museglimmer_ktq: layer_rope_theta names %zu layers and the "
                            "model has %lld\n", i, (long long)g.n_layer);
            return RAD_E_INVAL;
        }
    } else {
        for (int64_t l = 0; l < g.n_layer; ++l)
            theta[(size_t)l] = full[(size_t)l] ? 0.0f : (float)theta_rope;
    }
    for (int64_t l = 0; l < g.n_layer; ++l) {
        if (!(theta[(size_t)l] >= 0.0f)) {
            fprintf(stderr, "radiance: museglimmer_ktq: layer_rope_theta[%lld] is not a number\n",
                    (long long)l);
            return RAD_E_INVAL;
        }
    }

    m.g_rope       = g;
    m.g_rope.theta = (float)theta_rope;
    RAD_ARCH_TRY(yarn_from(m.g_rope, meta, "", g.head_dim));

    const int64_t q_dim  = g.q_dim();
    const int64_t kv_dim = g.kv_dim();

    const KtqKernelOpts kopts = ktq_kernel_opts_build(
        b, "museglimmer_ktq", (int)g.n_layer,
        { "blk.%d.attn_q.weight", "blk.%d.attn_gate.weight", "blk.%d.attn_k.weight",
          "blk.%d.attn_v.weight", "blk.%d.attn_output.weight",
          "blk.%d.ffn_gate_up.weight", "blk.%d.ffn_down.weight" },
        [&](const char* pat, int l) { return nm.f(pat, l); },
        !ctx->shape_probe && ctx->rank == 0);
    KtqKernelOptsScope kopts_scope(&kopts);

    /* Two KV groups: sliding window pool and full-context pool. */
    const uint32_t kvdt = rad_kv_cache_dtype(ctx, RAD_BF16);
    RadKVGroupDecl sd{};
    sd.kind      = RAD_KV_WINDOW;
    sd.dtype     = kvdt;
    sd.window    = m.window;
    sd.n_head_kv = g.n_head_kv;
    sd.head_dim  = g.head_dim;
    m.kv_win = rad_decl_kv_group(b, nm.f("kv_sliding"), &sd);
    RadKVGroupDecl gd{};
    gd.kind      = RAD_KV_FULL;
    gd.dtype     = kvdt;
    gd.n_head_kv = g.n_head_kv;
    gd.head_dim  = g.head_dim;
    m.kv_full = rad_decl_kv_group(b, nm.f("kv_full"), &gd);
    g.kv_dtype = rad_dtype_name(kvdt);
    if (m.kv_win == 0 || m.kv_full == 0) {
        fprintf(stderr, "radiance: museglimmer_ktq: a KV group failed to declare\n");
        return RAD_E_INVAL;
    }
    if (g.n_head_kv_all > 0) {
        const int64_t head_off = g.world > g.n_head_kv_all
            ? (int64_t)(g.rank / (g.world / g.n_head_kv_all))
            : (int64_t)g.rank * g.n_head_kv;
        RAD_ARCH_TRY(rad_kv_group_head_span(b, m.kv_win, head_off, g.n_head_kv_all));
        RAD_ARCH_TRY(rad_kv_group_head_span(b, m.kv_full, head_off, g.n_head_kv_all));
    }

    /* Trunk activation buffers. */
    m.b_x    = decl_b(b, nm.f("x"),         g.act_dtype, {g.max_tok, g.n_embd});
    m.b_h    = decl_b(b, nm.f("h"),         g.act_dtype, {g.max_tok, g.n_embd});
    m.b_q    = decl_b(b, nm.f("attn_q"),    g.act_dtype, {g.max_tok, q_dim});
    m.b_gate = decl_b(b, nm.f("attn_gate"), g.act_dtype, {g.max_tok, q_dim});
    m.b_k    = decl_b(b, nm.f("attn_k"),    g.act_dtype, {g.max_tok, kv_dim});
    m.b_v    = decl_b(b, nm.f("attn_v"),    g.act_dtype, {g.max_tok, kv_dim});
    m.b_attn = decl_b(b, nm.f("attn_out"),  g.act_dtype, {g.max_tok, q_dim});
    m.b_gu   = decl_b(b, nm.f("gate_up"),   g.act_dtype, {g.max_tok, 2 * g.n_ff});
    m.b_ffn  = decl_b(b, nm.f("ffn"),       g.act_dtype, {g.max_tok, g.n_ff});
    m.b_hout = decl_b(b, nm.f("h_out"),     g.act_dtype, {g.max_logit_rows, g.n_embd});
    if (!m.b_x || !m.b_h || !m.b_q || !m.b_gate || !m.b_k || !m.b_v || !m.b_attn ||
        !m.b_gu || !m.b_ffn || !m.b_hout)
        return RAD_E_INVAL;

    m.aq.name     = nm.f("ktqi_aq");
    m.aq.rows     = g.max_tok;
    m.aq.width    = ktq_aq_row_width({ {g.n_embd, 4}, {q_dim, 1}, {g.n_ff, 1} });
    m.aq.name_xb  = nm.f("ktqi_aq_xb");
    m.aq.rows_xb  = std::min<int64_t>(g.max_tok, KTQI_AQ_XB_ISSUE_ROWS);
    m.aq.width_xb = ktq_aq_xb_row_width({ {g.n_embd, 4}, {q_dim, 1}, {g.n_ff, 1} });

    /* Drafter taps declared before the layers so lifetimes span the trunk. */
    if (ctx->max_spec > 0 && m.taps.read(meta, g.n_layer) > 0) {
        RAD_ARCH_TRY(m.taps.declare(b, nm, g, g.max_tok, m.b_x, g.act_dtype));
        if (m.taps.n <= 0) {
            fprintf(stderr, "radiance: museglimmer_ktq: draft.target_layer_ids names no layer of "
                            "this %lld-layer trunk\n", (long long)g.n_layer);
            return RAD_E_INVAL;
        }
    }

    /* Vocabulary edges: map checkpoint tensors first. */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"),
                          nm.ckpt("model.language_model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"),
                          nm.ckpt("model.language_model.norm.weight")));
    RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("lm_head.weight"),
                              nm.ckpt("model.language_model.embed_tokens.weight")));

    m.media = MuseTowerKTQ::present(meta) && ctx->max_enc_patches > 0;
    RAD_ARCH_TRY(m.embed.declare(b, nm, g, g.max_tok, m.b_x, m.media));
    if (m.media) {
        m.op_media_rows = rw(b, RAD_OP(b, "scatter_rows",
                                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                  RAD_INT("n", g.n_embd),
                                                  RAD_STR("dtype", g.dtype)),
                                       RAD_NOWEIGHTS),
                             {m.b_x}, {m.b_x});
        if (!m.op_media_rows) return RAD_E_INVAL;
    }

    /* Weightless embedding RMSNorm (after vocabulary shard reduction). */
    m.op_embed_norm = rw(b, RAD_OP(b, "rmsnorm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                              RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype)),
                                   RAD_NOWEIGHTS),
                         {m.b_x}, {m.b_x});
    if (!m.op_embed_norm) return RAD_E_INVAL;

    m.w_out_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    if (!m.w_out_norm) return RAD_E_INVAL;

    /* LM head: ktqi trellis, or stock BF16 / int8 per-128 via logits_gemm. */
    bool head_is_ktqi = false;
    {
        RadEncoding he{};
        if (rad_weight_encoding(b, nm.f("output.weight"), &he, nullptr, nullptr) == RAD_OK &&
            ktqi_encoding_is(&he))
            head_is_ktqi = true;
    }
    if (head_is_ktqi) {
        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("output.weight"), g.n_vocab, g.n_embd,
                                     RAD_SHARD_ROW, grp_model(), 0, nullptr, &m.wt_head, g.world));
    } else {
        m.w_lm_head = decl_w(b, nm.f("output.weight"),
                             weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                             {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
        if (!m.w_lm_head) return RAD_E_INVAL;
    }

    const int64_t head_vocab = m.wt_head.replicated ? g.n_vocab_all : g.n_vocab;
    m.b_logits = decl_b(b, nm.f("logits"), RAD_F32, {g.max_logit_rows, head_vocab});
    if (!m.b_logits) return RAD_E_INVAL;
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    /* Trunk layers. */
    const bool fuse_qk_kv = muse_env_on("RADIANCE_MUSE_FUSE_QK_KV", true) &&
                            g.head_dim == 128 &&
                            (kvdt == RAD_BF16 || kvdt == RAD_I8 || kvdt == RAD_F8E4M3) &&
                            rad_op_declared(b, "muse_qk_norm_rope_kv");
    const bool fuse_elem  = muse_env_on("RADIANCE_MUSE_FUSE_ELEM", true);
    const bool have_sigmul = fuse_elem && rad_op_declared(b, "muse_sigmoid_mul");
    const bool have_padd   = fuse_elem && rad_op_declared(b, "muse_post_norm_add");
    const bool have_sw     = fuse_elem && rad_op_declared(b, "muse_sandwich_norm");
    const bool fuse_ar_sw  = muse_env_on("RADIANCE_MUSE_FUSE_AR_SW", true) &&
                             g.world == 2 && (g.n_embd % 64) == 0 &&
                             rad_op_declared(b, "muse_ar_post_norm_add");
    const bool have_ar_sw  = fuse_ar_sw && rad_op_declared(b, "muse_ar_sandwich_norm");
    const int64_t ar_max_m = std::min<int64_t>(g.max_tok, kMuseArMaxM);

    const char* const pre = "model.language_model.layers";
    m.layers.resize((size_t)g.n_layer);

    for (int l = 0; l < g.n_layer; ++l) {
        Layer&      lay  = m.layers[(size_t)l];
        lay.full         = full[(size_t)l];
        lay.rope         = theta[(size_t)l] > 0.0f;
        const bool  glob = lay.full != 0;
        rad_kvgroup kg   = glob ? m.kv_full : m.kv_win;
        const Geom& gr   = lay.rope ? m.g_rope : m.g;
        const RadWeightGroup wg = grp_layer(l);

        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l),
                              nm.ckpt("%s.%d.input_layernorm.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_post.weight", l),
                              nm.ckpt("%s.%d.post_attention_layernorm.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l),
                              nm.ckpt("%s.%d.pre_feedforward_layernorm.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_post.weight", l),
                              nm.ckpt("%s.%d.post_feedforward_layernorm.weight", pre, l)));

        lay.w_norm  = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_F32, {g.n_embd},
                             RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        lay.w_post  = decl_w(b, nm.f("blk.%d.attn_post.weight", l), RAD_F32, {g.n_embd},
                             RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        lay.w_fnorm = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l), RAD_F32, {g.n_embd},
                             RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        lay.w_fpost = decl_w(b, nm.f("blk.%d.ffn_post.weight", l), RAD_F32, {g.n_embd},
                             RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        if (!lay.w_norm || !lay.w_post || !lay.w_fnorm || !lay.w_fpost) return RAD_E_INVAL;

        /* Map and declare attention input linears (q, gate, k, v). */
        const char* wn_q    = nm.f("blk.%d.attn_q.weight", l);
        const char* wn_gate = nm.f("blk.%d.attn_gate.weight", l);
        const char* wn_k    = nm.f("blk.%d.attn_k.weight", l);
        const char* wn_v    = nm.f("blk.%d.attn_v.weight", l);
        const char* wn_o    = nm.f("blk.%d.attn_output.weight", l);
        const char* wn_gu   = nm.f("blk.%d.ffn_gate_up.weight", l);
        const char* wn_dn   = nm.f("blk.%d.ffn_down.weight", l);

        RAD_ARCH_TRY(map_copy(b, wn_q,    nm.ckpt("%s.%d.self_attn.q_proj.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, wn_gate, nm.ckpt("%s.%d.self_attn.gate_proj.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, wn_k,    nm.ckpt("%s.%d.self_attn.k_proj.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, wn_v,    nm.ckpt("%s.%d.self_attn.v_proj.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, wn_o,    nm.ckpt("%s.%d.self_attn.o_proj.weight", pre, l)));
        RAD_ARCH_TRY(map_concat(b, wn_gu, { nm.ckpt("%s.%d.mlp.gate_proj.weight", pre, l),
                                            nm.ckpt("%s.%d.mlp.up_proj.weight", pre, l) }));
        RAD_ARCH_TRY(map_copy(b, wn_dn,   nm.ckpt("%s.%d.mlp.down_proj.weight", pre, l)));

        const bool kv_spanned = g.world > g.n_head_kv_all;
        const int64_t kv_span_lo  = kv_spanned ? g.kv_off : 0;
        const int64_t kv_span_hi  = kv_spanned ? g.kv_off + kv_dim : 0;
        const int64_t kv_span_tot = kv_spanned ? g.n_head_kv_all * g.head_dim : 0;

        RAD_ARCH_TRY(decl_ktq_weight(b, wn_q, q_dim, g.n_embd, RAD_SHARD_ROW, wg, 0, nullptr,
                                     &lay.wq, g.world));
        RAD_ARCH_TRY(decl_ktq_weight(b, wn_gate, q_dim, g.n_embd, RAD_SHARD_ROW, wg, 0, nullptr,
                                     &lay.wgate, g.world));
        RAD_ARCH_TRY(decl_ktq_weight_span(b, wn_k, kv_dim, g.n_embd, RAD_SHARD_ROW, wg, 0, nullptr,
                                          &lay.wk, g.world, kv_span_lo, kv_span_hi, kv_span_tot));
        RAD_ARCH_TRY(decl_ktq_weight_span(b, wn_v, kv_dim, g.n_embd, RAD_SHARD_ROW, wg, 0, nullptr,
                                          &lay.wv, g.world, kv_span_lo, kv_span_hi, kv_span_tot));
        RAD_ARCH_TRY(ktq_act_same("attn", l, { &lay.wq, &lay.wgate, &lay.wk, &lay.wv }));

        lay.op_norm = rw(b, RAD_OP(b, "rmsnorm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                              RAD_F64("eps", g.eps), RAD_F64("wadd", 1.0),
                                              RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(lay.w_norm)),
                         {m.b_x}, {m.b_h});
        if (!lay.op_norm) return RAD_E_INVAL;

        RAD_ARCH_TRY(lay.i8_attn.declare(b, nm.f("blk.%d.attn_in", l), g.max_tok, g.n_embd, m.b_h,
                                         { &lay.wq, &lay.wgate, &lay.wk, &lay.wv }));
        RAD_ARCH_TRY(lay.aq_attn.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, 1.0,
                                         g.act_dtype, { &lay.wq, &lay.wgate, &lay.wk, &lay.wv },
                                         &m.aq, m.b_x, 0, lay.w_norm, 0));

        const KtqAq* aqa = lay.aq_attn.op ? &lay.aq_attn : nullptr;
        lay.op_q    = decl_ktq_proj(b, g.max_tok, q_dim,  g.n_embd, g.dtype, lay.wq,    m.b_h, m.b_q,
                                    aqa, aqa ? 0 : 0);
        lay.op_gate = decl_ktq_proj(b, g.max_tok, q_dim,  g.n_embd, g.dtype, lay.wgate, m.b_h, m.b_gate,
                                    aqa, aqa ? 1 : 0);
        lay.op_k    = decl_ktq_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, lay.wk,    m.b_h, m.b_k,
                                    aqa, aqa ? 2 : 0);
        lay.op_v    = decl_ktq_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, lay.wv,    m.b_h, m.b_v,
                                    aqa, aqa ? 3 : 0);
        if (!lay.op_q || !lay.op_gate || !lay.op_k || !lay.op_v) return RAD_E_INVAL;

        lay.op_qn = rw(b, RAD_OP(b, "rmsnorm",
                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                            RAD_INT("n", g.head_dim), RAD_F64("eps", g.eps),
                                            RAD_F64("mult", (double)m.qk_mult),
                                            RAD_STR("dtype", g.dtype)),
                                 RAD_NOWEIGHTS),
                       {m.b_q}, {m.b_q});
        lay.op_kn = rw(b, RAD_OP(b, "rmsnorm",
                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head_kv),
                                            RAD_INT("n", g.head_dim), RAD_F64("eps", g.eps),
                                            RAD_STR("dtype", g.dtype)),
                                 RAD_NOWEIGHTS),
                       {m.b_k}, {m.b_k});
        if (!lay.op_qn || !lay.op_kn) return RAD_E_INVAL;

        if (lay.rope) {
            lay.op_rq = rw(b, decl_rope(b, gr, g.max_tok, g.head_dim, g.n_head, 0, n_rot, "neox"),
                           {m.b_q}, {m.b_q});
            lay.op_rk = rw(b, decl_rope(b, gr, g.max_tok, g.head_dim, g.n_head_kv, 0, n_rot, "neox"),
                           {m.b_k}, {m.b_k});
            if (!lay.op_rq || !lay.op_rk) return RAD_E_INVAL;
        }

        lay.op_attn = rw(b, rad_decl_op(b, "attn_paged",
                                        RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                                   RAD_INT("head_dim", g.head_dim),
                                                   RAD_INT("gqa", g.gqa()),
                                                   RAD_INT("causal", 1),
                                                   RAD_INT("window", glob ? 0 : m.window),
                                                   RAD_INT("n_head", g.n_head),
                                                   RAD_INT("block_size", RAD_KV_BLOCK),
                                                   RAD_INT("max_seqs", g.max_seqs),
                                                   RAD_INT("max_ctx", g.max_ctx),
                                                   RAD_STR("q_dtype", g.dtype),
                                                   RAD_STR("kv_dtype", g.kv_dtype)),
                                        RAD_NOWEIGHTS),
                         {m.b_q}, {m.b_attn});
        lay.op_kv = rw(b, RAD_OP(b, "kv_store",
                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                            RAD_INT("head_dim", g.head_dim),
                                            RAD_INT("n_head_kv", g.n_head_kv),
                                            RAD_INT("block_size", rad_kv_block_size(b, kg)),
                                            RAD_STR("kv_dtype", g.kv_dtype)),
                                 RAD_NOWEIGHTS),
                       {m.b_k, m.b_v}, {});
        if (fuse_qk_kv) {
            std::vector<RadParam> qp = {
                RAD_RANGE("M", 1, g.max_tok),
                RAD_INT("head_dim", g.head_dim),
                RAD_INT("n_head", g.n_head),
                RAD_INT("n_head_kv", g.n_head_kv),
                RAD_INT("block_size", rad_kv_block_size(b, kg)),
                RAD_F64("eps", g.eps),
                RAD_F64("q_mult", (double)m.qk_mult),
                RAD_INT("rotary_dim", lay.rope ? n_rot : 0),
                RAD_STR("kv_dtype", g.kv_dtype),
            };
            if (lay.rope) {
                qp.push_back(RAD_F64("theta", (double)gr.theta));
                qp.push_back(RAD_F64("scale", (double)gr.rope_scale));
                if (gr.yarn.factor != 0.0f) {
                    qp.push_back(RAD_F64("yarn_factor", (double)gr.yarn.factor));
                    qp.push_back(RAD_F64("yarn_low", (double)gr.yarn.low));
                    qp.push_back(RAD_F64("yarn_high", (double)gr.yarn.high));
                    qp.push_back(RAD_F64("yarn_magnitude", (double)gr.yarn.magnitude));
                }
            }
            const rad_op oq = rad_decl_op(b, "muse_qk_norm_rope_kv", qp.data(), (int)qp.size(),
                                          nullptr, 0);
            if (oq && rad_op_resolved(b, oq))
                lay.op_qkrk = rw(b, oq, {m.b_q, m.b_k, m.b_v}, {m.b_q, m.b_k});
        }
        lay.op_sig = rw(b, RAD_OP(b, "sigmoid",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                             RAD_INT("n", g.head_dim), RAD_STR("dtype", g.dtype)),
                                  RAD_NOWEIGHTS),
                        {m.b_gate}, {m.b_gate});
        lay.op_mul = rw(b, RAD_OP(b, "mul",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", q_dim),
                                             RAD_STR("dtype", g.dtype)),
                                  RAD_NOWEIGHTS),
                        {m.b_attn, m.b_gate}, {m.b_attn});
        if (have_sigmul) {
            const rad_op os = RAD_OP(b, "muse_sigmoid_mul",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", q_dim),
                                                RAD_STR("dtype", g.dtype)),
                                     RAD_NOWEIGHTS);
            if (os && rad_op_resolved(b, os))
                lay.op_sigmul = rw(b, os, {m.b_attn, m.b_gate}, {m.b_attn});
        }
        if (!lay.op_attn || !lay.op_kv || !lay.op_sig || !lay.op_mul) return RAD_E_INVAL;

        RAD_ARCH_TRY(decl_ktq_weight(b, wn_o, g.n_embd, q_dim, RAD_SHARD_COL, wg, 0, nullptr,
                                     &lay.wo, g.world));
        RAD_ARCH_TRY(lay.i8_o.declare(b, nm.f("blk.%d.attn_out", l), g.max_tok, q_dim, m.b_attn,
                                      { &lay.wo }));
        RAD_ARCH_TRY(lay.aq_o.declare(b, g.max_tok, q_dim, "sigmoid_mul", 0.0, 0.0, g.act_dtype,
                                      { &lay.wo }, &m.aq, m.b_attn, m.b_gate, 0, 0));
        lay.op_o = decl_ktq_proj(b, g.max_tok, g.n_embd, q_dim, g.dtype, lay.wo, m.b_attn, m.b_h,
                                 lay.aq_o.op ? &lay.aq_o : nullptr, 0);
        if (!lay.op_o) return RAD_E_INVAL;

        if (g.world > 1) {
            lay.op_ar = decl_all_reduce(b, g, m.b_h);
            if (!lay.op_ar) return RAD_E_INVAL;
        }
        lay.op_post = rw(b, RAD_OP(b, "rmsnorm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                              RAD_F64("eps", m.post_eps), RAD_F64("wadd", 1.0),
                                              RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(lay.w_post)),
                         {m.b_h}, {m.b_h});
        lay.op_add = rw(b, RAD_OP(b, "add",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                             RAD_STR("dtype", g.dtype)),
                                  RAD_NOWEIGHTS),
                        {m.b_x, m.b_h}, {m.b_x});
        if (!lay.op_post || !lay.op_add) return RAD_E_INVAL;
        if (have_padd) {
            const rad_op op = RAD_OP(b, "muse_post_norm_add",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                RAD_F64("eps", m.post_eps), RAD_F64("wadd", 1.0),
                                                RAD_STR("dtype", g.dtype)),
                                     RAD_WEIGHTS(lay.w_post));
            if (op && rad_op_resolved(b, op))
                lay.op_post_add = rw(b, op, {m.b_x, m.b_h}, {m.b_x});
        }
        if (fuse_ar_sw) {
            const rad_op oa = RAD_OP(b, "muse_ar_post_norm_add",
                                     RAD_PARAMS(RAD_INT("world_size", g.world),
                                                RAD_RANGE("M", 1, ar_max_m), RAD_INT("n", g.n_embd),
                                                RAD_F64("post_eps", m.post_eps),
                                                RAD_F64("wadd", 1.0), RAD_STR("dtype", g.dtype),
                                                RAD_INT("exact", g.wire_exact),
                                                RAD_INT("min_bytes", g.wire_min_bytes)),
                                     RAD_WEIGHTS(lay.w_post));
            if (oa && rad_op_resolved(b, oa))
                lay.op_ar_post = rw(b, oa, {m.b_x, m.b_h}, {m.b_x});
        }

        /* Feed-forward (SwiGLU with Gemma-2 double centered norms). */
        const int64_t gu_parts[2] = { g.n_ff, g.n_ff };
        RAD_ARCH_TRY(decl_ktq_weight(b, wn_gu, 2 * g.n_ff, g.n_embd, RAD_SHARD_ROW, wg, 2,
                                     gu_parts, &lay.wgu, g.world));
        lay.op_fnorm = rw(b, RAD_OP(b, "rmsnorm",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                               RAD_F64("eps", g.eps), RAD_F64("wadd", 1.0),
                                               RAD_STR("dtype", g.dtype)),
                                    RAD_WEIGHTS(lay.w_fnorm)),
                          {m.b_x}, {m.b_h});
        if (!lay.op_fnorm) return RAD_E_INVAL;

        RAD_ARCH_TRY(lay.i8_ffn.declare(b, nm.f("blk.%d.ffn_in", l), g.max_tok, g.n_embd, m.b_h,
                                        { &lay.wgu }));
        RAD_ARCH_TRY(lay.aq_ffn.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, 1.0, g.act_dtype,
                                        { &lay.wgu }, &m.aq, m.b_x, 0, lay.w_fnorm, 0));
        lay.op_gu = decl_ktq_proj(b, g.max_tok, 2 * g.n_ff, g.n_embd, g.dtype, lay.wgu, m.b_h,
                                  m.b_gu, lay.aq_ffn.op ? &lay.aq_ffn : nullptr, 0);
        lay.op_act = rw(b, RAD_OP(b, "silu_mul",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff),
                                             RAD_STR("dtype", g.dtype)),
                                  RAD_NOWEIGHTS),
                        {m.b_gu}, {m.b_ffn});
        if (!lay.op_gu || !lay.op_act) return RAD_E_INVAL;

        RAD_ARCH_TRY(decl_ktq_weight(b, wn_dn, g.n_embd, g.n_ff, RAD_SHARD_COL, wg, 0, nullptr,
                                     &lay.wdown, g.world));
        RAD_ARCH_TRY(lay.i8_down.declare(b, nm.f("blk.%d.ffn_down_in", l), g.max_tok, g.n_ff,
                                         m.b_ffn, { &lay.wdown }));
        RAD_ARCH_TRY(lay.aq_down.declare(b, g.max_tok, g.n_ff, "silu_mul", 0.0, 0.0, g.act_dtype,
                                         { &lay.wdown }, &m.aq, m.b_gu, 0, 0, 0));
        lay.op_down = decl_ktq_proj(b, g.max_tok, g.n_embd, g.n_ff, g.dtype, lay.wdown, m.b_ffn,
                                    m.b_h, lay.aq_down.op ? &lay.aq_down : nullptr, 0);
        if (!lay.op_down) return RAD_E_INVAL;

        if (g.world > 1) {
            lay.op_far = decl_all_reduce(b, g, m.b_h);
            if (!lay.op_far) return RAD_E_INVAL;
        }
        lay.op_fpost = rw(b, RAD_OP(b, "rmsnorm",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                               RAD_F64("eps", m.post_eps), RAD_F64("wadd", 1.0),
                                               RAD_STR("dtype", g.dtype)),
                                    RAD_WEIGHTS(lay.w_fpost)),
                          {m.b_h}, {m.b_h});
        lay.op_fadd = rw(b, RAD_OP(b, "add",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                              RAD_STR("dtype", g.dtype)),
                                   RAD_NOWEIGHTS),
                         {m.b_x, m.b_h}, {m.b_x});
        if (!lay.op_fpost || !lay.op_fadd) return RAD_E_INVAL;
        if (have_padd) {
            const rad_op op = RAD_OP(b, "muse_post_norm_add",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                RAD_F64("eps", m.post_eps), RAD_F64("wadd", 1.0),
                                                RAD_STR("dtype", g.dtype)),
                                     RAD_WEIGHTS(lay.w_fpost));
            if (op && rad_op_resolved(b, op))
                lay.op_fpost_add = rw(b, op, {m.b_x, m.b_h}, {m.b_x});
        }
        if (fuse_ar_sw) {
            const rad_op oa = RAD_OP(b, "muse_ar_post_norm_add",
                                     RAD_PARAMS(RAD_INT("world_size", g.world),
                                                RAD_RANGE("M", 1, ar_max_m), RAD_INT("n", g.n_embd),
                                                RAD_F64("post_eps", m.post_eps),
                                                RAD_F64("wadd", 1.0), RAD_STR("dtype", g.dtype),
                                                RAD_INT("exact", g.wire_exact),
                                                RAD_INT("min_bytes", g.wire_min_bytes)),
                                     RAD_WEIGHTS(lay.w_fpost));
            if (oa && rad_op_resolved(b, oa))
                lay.op_ar_fpost = rw(b, oa, {m.b_x, m.b_h}, {m.b_x});
        }

        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, kg));
    }

    /* Post-layer pass: declare inter-block sandwich fusions (ktqi_actq sandwich with post_eps=1e-8
     * for T=1 and T>=17, plus libr4d_museglimmer BF16/TP2-AR sandwich ops for T=2..16). */
    for (int l = 0; l < g.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        lay.aq_ffn.declare_sandwich(b, &m.aq, m.b_x, m.b_h, lay.w_fnorm, lay.w_post, 0,
                                    g.eps, 1.0, true, m.post_eps);
        if (have_sw) {
            const rad_op os = RAD_OP(b, "muse_sandwich_norm",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                RAD_F64("post_eps", m.post_eps),
                                                RAD_F64("pre_eps", g.eps), RAD_F64("wadd", 1.0),
                                                RAD_STR("dtype", g.dtype)),
                                     RAD_WEIGHTS(lay.w_post, lay.w_fnorm));
            if (os && rad_op_resolved(b, os))
                lay.op_sw_attn_ffn = rw(b, os, {m.b_x, m.b_h}, {m.b_x, m.b_h});
        }
        if (have_ar_sw) {
            const rad_op oa = RAD_OP(b, "muse_ar_sandwich_norm",
                                     RAD_PARAMS(RAD_INT("world_size", g.world),
                                                RAD_RANGE("M", 1, ar_max_m), RAD_INT("n", g.n_embd),
                                                RAD_F64("post_eps", m.post_eps),
                                                RAD_F64("pre_eps", g.eps), RAD_F64("wadd", 1.0),
                                                RAD_STR("dtype", g.dtype),
                                                RAD_INT("exact", g.wire_exact),
                                                RAD_INT("min_bytes", g.wire_min_bytes)),
                                     RAD_WEIGHTS(lay.w_post, lay.w_fnorm));
            if (oa && rad_op_resolved(b, oa))
                lay.op_ar_sw_attn_ffn = rw(b, oa, {m.b_x, m.b_h}, {m.b_x, m.b_h});
        }

        if (l + 1 < g.n_layer) {
            Layer& nx = m.layers[(size_t)(l + 1)];
            nx.aq_attn.declare_sandwich(b, &m.aq, m.b_x, m.b_h, nx.w_norm, lay.w_fpost, 0,
                                        g.eps, 1.0, true, m.post_eps);
            if (have_sw) {
                const rad_op os = RAD_OP(b, "muse_sandwich_norm",
                                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                    RAD_INT("n", g.n_embd),
                                                    RAD_F64("post_eps", m.post_eps),
                                                    RAD_F64("pre_eps", g.eps), RAD_F64("wadd", 1.0),
                                                    RAD_STR("dtype", g.dtype)),
                                         RAD_WEIGHTS(lay.w_fpost, nx.w_norm));
                if (os && rad_op_resolved(b, os))
                    lay.op_sw_ffn_next = rw(b, os, {m.b_x, m.b_h}, {m.b_x, m.b_h});
            }
            if (have_ar_sw) {
                const rad_op oa = RAD_OP(b, "muse_ar_sandwich_norm",
                                         RAD_PARAMS(RAD_INT("world_size", g.world),
                                                    RAD_RANGE("M", 1, ar_max_m),
                                                    RAD_INT("n", g.n_embd),
                                                    RAD_F64("post_eps", m.post_eps),
                                                    RAD_F64("pre_eps", g.eps), RAD_F64("wadd", 1.0),
                                                    RAD_STR("dtype", g.dtype),
                                                    RAD_INT("exact", g.wire_exact),
                                                    RAD_INT("min_bytes", g.wire_min_bytes)),
                                         RAD_WEIGHTS(lay.w_fpost, nx.w_norm));
                if (oa && rad_op_resolved(b, oa))
                    lay.op_ar_sw_ffn_next = rw(b, oa, {m.b_x, m.b_h}, {m.b_x, m.b_h});
            }
        }
    }

    /* Gather logit rows first, then run final plain RMSNorm carrying output_multiplier in-place
     * on b_hout (cuts final-norm work by up to max_tok / n_out on prefill while preserving the
     * declared logits_hidden_buf contract). */
    m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                          RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
                               RAD_NOWEIGHTS),
                     {m.b_x}, {m.b_hout});
    m.op_final_norm = rw(b, RAD_OP(b, "rmsnorm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                              RAD_INT("n", g.n_embd),
                                              RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                              RAD_F64("mult", (double)m.out_mult),
                                              RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(m.w_out_norm)),
                         {m.b_hout}, {m.b_hout});
    if (!m.op_final_norm || !m.op_gather) return RAD_E_INVAL;

    if (head_is_ktqi) {
        m.op_logits = decl_ktq_proj(b, g.max_logit_rows, head_vocab, g.n_embd, g.dtype,
                                    m.wt_head, m.b_hout, m.b_logits);
        if (!m.op_logits) return RAD_E_INVAL;
        if (m.wt_head.replicated && g.world > 1 && g.n_vocab_all % (16 * g.world) == 0) {
            const int64_t span_n = g.n_vocab_all / g.world;
            const int64_t span_rows = std::min<int64_t>(g.max_logit_rows, 16);
            rad_buf bspan = decl_b(b, nm.f("logits_span"), RAD_F32, {span_rows, span_n});
            const rad_op os = bspan
                ? decl_ktq_proj_span(b, span_rows, span_n, g.n_embd, m.wt_head,
                                     (int64_t)g.rank * span_n, g.n_vocab_all, m.b_hout, bspan)
                : 0;
            if (os && rad_op_resolved(b, os)) {
                const rad_op og = rw(b, RAD_OP(b, "all_gather",
                                               RAD_PARAMS(RAD_INT("world_size", g.world),
                                                          RAD_RANGE("numel", span_n,
                                                                    span_rows * span_n),
                                                          RAD_STR("dtype", "f32"),
                                                          RAD_INT("row", span_n)),
                                               RAD_NOWEIGHTS),
                                     {bspan}, {m.b_logits});
                if (og && rad_op_resolved(b, og)) {
                    m.b_logits_span    = bspan;
                    m.op_logits_span   = os;
                    m.op_logits_gather = og;
                    m.head_span_rows   = span_rows;
                }
            }
        }
    } else {
        m.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                              RAD_INT("n_vocab", g.n_vocab),
                                              RAD_INT("n_embd", g.n_embd),
                                              RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(m.w_lm_head)),
                         {m.b_hout}, {m.b_logits});
        if (!m.op_logits) return RAD_E_INVAL;
    }

    if (m.softcap > 0.0f) {
        m.op_cap = rw(b, RAD_OP(b, "logit_softcap",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                           RAD_INT("n", head_vocab),
                                           RAD_F64("cap", (double)m.softcap),
                                           RAD_STR("dtype", "f32")),
                                RAD_NOWEIGHTS),
                      {m.b_logits}, {m.b_logits});
        if (!m.op_cap)
            rad_note(b, "warning: no kernel serves logit_softcap; skipping %g * tanh(x / %g)",
                     (double)m.softcap, (double)m.softcap);
    }

    /* Complete BF16 vision tower, declared after trunk buffers so activations share the arena. */
    if (m.media) {
        const char* tower_srcs[] = {
            nm.ckpt("model.vision_tower.patch_embedder.patch_embedding.weight"),
            nm.ckpt("model.vision_tower.layers.0.attn.q_proj.weight"),
            nm.ckpt("model.vision_tower.layers.0.mlp.fc1.weight"),
            nm.ckpt("model.vision_adapter.fc1.weight"),
            nm.ckpt("model.vision_projection.weight"),
        };
        for (const char* src : tower_srcs) {
            RadEncoding te{};
            if (!weight_enc(b, src, &te)) continue;
            const bool plain = rad_enc_is(&te, "plain") && te.n_planes == 1 &&
                               te.plane[0].dtype == RAD_BF16;
            if (plain || linear_is_w8(te)) continue;
            if (const char* gone = linear_retired(te))
                return linear_refuse_retired(src, gone);
            char ten[256];
            rad_enc_format(&te, ten, sizeof ten);
            fprintf(stderr, "radiance: museglimmer_ktq: '%s' is %s; a vision linear must be BF16 "
                            "or int8 with a bf16 scale per (row, 128 of K)\n", src, ten);
            return RAD_E_DTYPE;
        }
        RAD_ARCH_TRY(m.vit.declare(b, meta, ctx, nm, g.n_embd, (int)g.n_layer));
    }

    /* Drafter: DFlash-2 (Muse Glimmer 1.5 official assistant) or DFlash-1 (1.0 compatibility). */
    if (m.taps.n > 0) {
        if (m.embed.tok_bits) {
            fprintf(stderr, "radiance: museglimmer_ktq: DFlash speculation does not support "
                            "embed_tq (%d-bit) token_embd; use BF16, host-table i8, or ktqi\n",
                    m.embed.tok_bits);
            return RAD_E_UNSUPPORTED;
        }
        if (muse_draft_is_dflash2(meta)) {
            struct WireCtx { Model* m; bool head_is_ktqi; } wctx{ &m, head_is_ktqi };
            Dflash2MetaOpts o{};
            o.log_prefix   = "radiance: museglimmer_ktq";
            o.base_layer   = (int)g.n_layer;
            o.n_taps       = m.taps.n;
            o.prefetch     = (int64_t)12 << 20;
            o.src_buf      = m.taps.src;
            o.tok_embd     = m.embed.is_bf16() ? m.embed.w_tok : 0;
            o.head_w       = head_is_ktqi ? 0 : m.w_lm_head;
            o.kv_repl_ok   = true;
            o.check_embd   = true;
            o.short_block  = true;
            o.allow_escale = true;
            o.allow_logits = true;
            o.allow_couple = true;
            o.on_wire_ctx  = &wctx;
            o.on_wire      = [](RadBuilder* wb, const Geom& dg, int64_t qr, int64_t sr,
                                Dflash2& df, Dflash2::Wire& dw, void* u) -> int {
                WireCtx* wc = static_cast<WireCtx*>(u);
                Model& mm = *wc->m;
                if (mm.embed.host_table.active()) {
                    df.emb_host = mm.embed.host_table;
                } else if (mm.embed.tok_m) {
                    const rad_op eo = MuseEmbed::decl_ktqi(wb, mm.g, qr, dw.x, mm.embed.w_tok,
                                                           mm.embed.w_suh, mm.embed.w_svh,
                                                           mm.embed.tok_m, mm.embed.tok_cb,
                                                           mm.embed.tok_r16);
                    if (!eo) return RAD_E_INVAL;
                    df.op_embed_ext = eo;
                    df.emb_w[0] = mm.embed.w_tok;
                    df.emb_w[1] = mm.embed.w_suh;
                    df.emb_w[2] = mm.embed.w_svh;
                }
                if (wc->head_is_ktqi && !df.w_lm) {
                    const char* rn = mm.nm.f("dflash.rerank_head.weight");
                    RAD_ARCH_TRY(map_copy(wb, rn, mm.nm.ckpt("lm_head.weight")));
                    const uint32_t hd = weight_codes_dtype(wb, rn, RAD_BF16);
                    const bool dh_shard = Dflash2::head_sharded(dg);
                    if ((hd == RAD_F8E4M3 || hd == RAD_I8) && (dh_shard || dg.world <= 1)) {
                        df.w_lm = decl_w(wb, rn, hd, {dg.n_vocab, dg.n_embd}, RAD_ACCESS_VOCAB,
                                         RAD_SHARD_ROW, grp_model());
                        if (!df.w_lm) return RAD_E_INVAL;
                        df.top_w = Dflash2::kRerankR;
                    } else {
                        const rad_op ro = decl_ktqi_rerank(wb, mm.wt_head, mm.g, sr,
                                                           Dflash2::kRerankR, dh_shard, df.rr_w);
                        if (ro) {
                            df.op_rr_ext = ro;
                            df.top_w = Dflash2::kRerankR;
                        }
                    }
                }
                return RAD_OK;
            };
            RAD_ARCH_TRY(declare_dflash2_from_meta(b, nm, meta, ctx, g, o,
                                                   &m.df2, &m.df2w, &m.kv_draft));
            if (m.df2.op_rr_ext) {
                const bool dh_shard = m.df2w.dpair != 0;
                const rad_buf rd[2] = { m.df2w.sel_h, m.df2w.cand };
                const rad_buf wr[3] = { m.df2w.cand, m.df2w.unary, m.df2w.dpair };
                rad_op_reads(b, m.df2.op_rr_ext, rd, 2);
                rad_op_writes(b, m.df2.op_rr_ext, wr, dh_shard ? 3 : 2);
            }
            m.have_df2 = true;
        } else {
            if (!m.embed.is_bf16() || head_is_ktqi) {
                fprintf(stderr, "radiance: museglimmer_ktq: DFlash (v1) requires BF16 token_embd "
                                "and BF16/i8 lm_head; use DFlash2 for quantized vocabulary edges\n");
                return RAD_E_UNSUPPORTED;
            }
            RAD_ARCH_TRY(declare_muse_dflash(&m.df, &m.dfw, &m.kv_draft, b, nm, meta, ctx, g,
                                             m.taps, (int)g.n_layer, m.embed.w_tok, m.w_lm_head));
            m.have_df = true;
        }
    }

    int64_t nfull = 0, nrope = 0;
    for (int64_t l = 0; l < g.n_layer; ++l) {
        nfull += full[(size_t)l];
        nrope += theta[(size_t)l] > 0.0f;
    }
    rad_note(b, "museglimmer_ktq rank %d/%d: %lld layers (%lld full NoPE, %lld sliding window %lld "
                "RoPE theta %g), n_head=%lld n_head_kv=%lld head_dim=%lld n_ff=%lld",
             g.rank, g.world, (long long)g.n_layer, (long long)nfull,
             (long long)(g.n_layer - nfull), (long long)m.window, theta_rope,
             (long long)g.n_head, (long long)g.n_head_kv, (long long)g.head_dim,
             (long long)g.n_ff);

    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];

    if (batch->enc) {
        m.vit.step(c, batch);
        return;
    }

    if (batch->draft_pass != 0) {
        if (m.have_df2) {
            if (batch->draft_pass > 0) m.df2.step(c, batch);
            else                       m.df2.context(c, batch);
            return;
        }
        if (!m.have_df) {
            rad_step_fail(c, "this serve stages a draft pass but the container carries no drafter");
            return;
        }
        if (batch->draft_pass > 0) m.df.step(c, batch);
        else                       m.df.context(c, batch);
        return;
    }

    const int64_t T = batch->n_tok;
    m.embed.step(c, batch, T, m.op_media_rows);
    RAD_ISSUE(c, m.op_embed_norm, brows(m.b_x, T), RAD_NONE, brows(m.b_x, T));

    const KtqAq* next_aq_attn = nullptr;
    bool         next_h_ready = false;

    for (size_t li = 0; li < m.layers.size(); ++li) {
        const Layer& l = m.layers[li];
        const rad_kvgroup kg = l.full ? m.kv_full : m.kv_win;
        const RadKVGroupBatch* kvb = kv_batch(batch, kg);
        const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
        const int32_t* table = kvb ? kvb->block_table  : nullptr;
        const int32_t* used  = kvb ? kvb->seqused      : nullptr;

        /* Attention input projections (carried from previous layer's sandwich junction or issued). */
        const KtqAq* aqa     = next_aq_attn;
        const bool   h_ready = next_h_ready;
        next_aq_attn = nullptr;
        next_h_ready = false;
        if (!aqa && !h_ready) {
            aqa = l.aq_attn.issue(c, T);
            if (!aqa) {
                RAD_ISSUE(c, l.op_norm, brows(m.b_x, T), RAD_W(l.w_norm), brows(m.b_h, T));
                l.i8_attn.issue(c, T);
            }
        }
        issue_ktq_proj(c, l.op_q,    T, l.wq,    m.b_h, m.b_q,    aqa);
        issue_ktq_proj(c, l.op_gate, T, l.wgate, m.b_h, m.b_gate, aqa);
        issue_ktq_proj(c, l.op_k,    T, l.wk,    m.b_h, m.b_k,    aqa);
        issue_ktq_proj(c, l.op_v,    T, l.wv,    m.b_h, m.b_v,    aqa);

        if (l.op_qkrk) {
            RAD_ISSUE_N(c, l.op_qkrk, T,
                        brows(m.b_q, T), brows(m.b_k, T), brows(m.b_v, T),
                        l.rope ? rope_posmc(m.g, batch, T) : RAD_NONE,
                        praw(slot, RAD_I32, T), kv_cache(kg, (int)li));
        } else {
            RAD_ISSUE_N(c, l.op_qn, T * m.g.n_head,    brows(m.b_q, T), RAD_NONE, brows(m.b_q, T));
            RAD_ISSUE_N(c, l.op_kn, T * m.g.n_head_kv, brows(m.b_k, T), RAD_NONE, brows(m.b_k, T));
            if (l.rope) {
                RAD_ISSUE(c, l.op_rq, brows(m.b_q, T), rope_posmc(m.g, batch, T));
                RAD_ISSUE(c, l.op_rk, brows(m.b_k, T), rope_posmc(m.g, batch, T));
            }
            RAD_ISSUE(c, l.op_kv,
                      brows(m.b_k, T), brows(m.b_v, T), praw(slot, RAD_I32, T),
                      kv_cache(kg, (int)li));
        }
        RAD_ISSUE_N(c, l.op_attn, batch->max_q_len,
                    brows(m.b_q, T), kv_cache(kg, (int)li),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq),
                    RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                    brows(m.b_attn, T));

        /* Gated attention output: fuse sigmoid*mul into KtqAq when active, else libr4d_museglimmer. */
        const KtqAq* aqo = l.aq_o.issue(c, T);
        if (!aqo) {
            if (l.op_sigmul) {
                RAD_ISSUE_N(c, l.op_sigmul, T,
                            brows(m.b_attn, T), brows(m.b_gate, T), brows(m.b_attn, T));
            } else {
                RAD_ISSUE_N(c, l.op_sig, T * m.g.n_head, brows(m.b_gate, T), brows(m.b_gate, T));
                RAD_ISSUE(c, l.op_mul, brows(m.b_attn, T), brows(m.b_gate, T), brows(m.b_attn, T));
            }
            l.i8_o.issue(c, T);
        }
        issue_ktq_proj(c, l.op_o, T, l.wo, m.b_attn, m.b_h, aqo);

        /* Attention -> FFN sandwich junction (AR + post_norm(1e-8) + add + ffn_norm(1e-5)). */
        const KtqAq* aqf = nullptr;
        if (m.g.world == 1) {
            aqf = l.aq_ffn.issue_sandwich(c, T);
            if (!aqf) {
                if (l.op_sw_attn_ffn) {
                    RAD_ISSUE_N(c, l.op_sw_attn_ffn, T, brows(m.b_x, T), brows(m.b_h, T),
                                RAD_W(l.w_post), RAD_W(l.w_fnorm), brows(m.b_h, T));
                } else {
                    if (l.op_post_add) {
                        RAD_ISSUE_N(c, l.op_post_add, T, brows(m.b_x, T), brows(m.b_h, T),
                                    RAD_W(l.w_post));
                    } else {
                        RAD_ISSUE(c, l.op_post, brows(m.b_h, T), RAD_W(l.w_post), brows(m.b_h, T));
                        RAD_ISSUE(c, l.op_add,  brows(m.b_x, T), brows(m.b_h, T), brows(m.b_x, T));
                    }
                    RAD_ISSUE(c, l.op_fnorm, brows(m.b_x, T), RAD_W(l.w_fnorm), brows(m.b_h, T));
                }
                l.i8_ffn.issue(c, T);
            }
        } else if (l.op_ar_sw_attn_ffn && T <= kMuseArMaxM && !l.aq_ffn.takes(T)) {
            RAD_ISSUE_N(c, l.op_ar_sw_attn_ffn, T, brows(m.b_x, T), brows(m.b_h, T),
                        RAD_W(l.w_post), RAD_W(l.w_fnorm), brows(m.b_h, T));
            l.i8_ffn.issue(c, T);
        } else if (l.op_ar_post && T <= kMuseArMaxM) {
            RAD_ISSUE_N(c, l.op_ar_post, T, brows(m.b_x, T), brows(m.b_h, T), RAD_W(l.w_post));
            aqf = l.aq_ffn.issue(c, T);
            if (!aqf) {
                RAD_ISSUE(c, l.op_fnorm, brows(m.b_x, T), RAD_W(l.w_fnorm), brows(m.b_h, T));
                l.i8_ffn.issue(c, T);
            }
        } else {
            if (l.op_ar) RAD_ISSUE_N(c, l.op_ar, T * m.g.n_embd, brows(m.b_h, T), RAD_NONE);
            aqf = l.aq_ffn.issue_sandwich(c, T);
            if (!aqf) {
                if (l.op_sw_attn_ffn) {
                    RAD_ISSUE_N(c, l.op_sw_attn_ffn, T, brows(m.b_x, T), brows(m.b_h, T),
                                RAD_W(l.w_post), RAD_W(l.w_fnorm), brows(m.b_h, T));
                } else {
                    if (l.op_post_add) {
                        RAD_ISSUE_N(c, l.op_post_add, T, brows(m.b_x, T), brows(m.b_h, T),
                                    RAD_W(l.w_post));
                    } else {
                        RAD_ISSUE(c, l.op_post, brows(m.b_h, T), RAD_W(l.w_post), brows(m.b_h, T));
                        RAD_ISSUE(c, l.op_add,  brows(m.b_x, T), brows(m.b_h, T), brows(m.b_x, T));
                    }
                    RAD_ISSUE(c, l.op_fnorm, brows(m.b_x, T), RAD_W(l.w_fnorm), brows(m.b_h, T));
                }
                l.i8_ffn.issue(c, T);
            }
        }

        /* Feed-forward (SwiGLU). */
        issue_ktq_proj(c, l.op_gu, T, l.wgu, m.b_h, m.b_gu, aqf);

        const KtqAq* aqd = l.aq_down.issue(c, T);
        if (!aqd) {
            RAD_ISSUE(c, l.op_act, brows(m.b_gu, T), brows(m.b_ffn, T));
            l.i8_down.issue(c, T);
        }
        issue_ktq_proj(c, l.op_down, T, l.wdown, m.b_ffn, m.b_h, aqd);

        /* FFN -> next layer Attention sandwich junction (or final layer post_norm + add). */
        if (li + 1 < m.layers.size()) {
            const Layer& nx = m.layers[li + 1];
            if (m.g.world == 1) {
                next_aq_attn = nx.aq_attn.issue_sandwich(c, T);
                if (!next_aq_attn) {
                    if (l.op_sw_ffn_next) {
                        RAD_ISSUE_N(c, l.op_sw_ffn_next, T, brows(m.b_x, T), brows(m.b_h, T),
                                    RAD_W(l.w_fpost), RAD_W(nx.w_norm), brows(m.b_h, T));
                        nx.i8_attn.issue(c, T);
                        next_h_ready = true;
                    } else if (l.op_fpost_add) {
                        RAD_ISSUE_N(c, l.op_fpost_add, T, brows(m.b_x, T), brows(m.b_h, T),
                                    RAD_W(l.w_fpost));
                    } else {
                        RAD_ISSUE(c, l.op_fpost, brows(m.b_h, T), RAD_W(l.w_fpost), brows(m.b_h, T));
                        RAD_ISSUE(c, l.op_fadd,  brows(m.b_x, T), brows(m.b_h, T), brows(m.b_x, T));
                    }
                }
            } else if (l.op_ar_sw_ffn_next && T <= kMuseArMaxM && !nx.aq_attn.takes(T)) {
                RAD_ISSUE_N(c, l.op_ar_sw_ffn_next, T, brows(m.b_x, T), brows(m.b_h, T),
                            RAD_W(l.w_fpost), RAD_W(nx.w_norm), brows(m.b_h, T));
                nx.i8_attn.issue(c, T);
                next_h_ready = true;
            } else if (l.op_ar_fpost && T <= kMuseArMaxM) {
                RAD_ISSUE_N(c, l.op_ar_fpost, T, brows(m.b_x, T), brows(m.b_h, T), RAD_W(l.w_fpost));
            } else {
                if (l.op_far) RAD_ISSUE_N(c, l.op_far, T * m.g.n_embd, brows(m.b_h, T), RAD_NONE);
                next_aq_attn = nx.aq_attn.issue_sandwich(c, T);
                if (!next_aq_attn) {
                    if (l.op_sw_ffn_next) {
                        RAD_ISSUE_N(c, l.op_sw_ffn_next, T, brows(m.b_x, T), brows(m.b_h, T),
                                    RAD_W(l.w_fpost), RAD_W(nx.w_norm), brows(m.b_h, T));
                        nx.i8_attn.issue(c, T);
                        next_h_ready = true;
                    } else if (l.op_fpost_add) {
                        RAD_ISSUE_N(c, l.op_fpost_add, T, brows(m.b_x, T), brows(m.b_h, T),
                                    RAD_W(l.w_fpost));
                    } else {
                        RAD_ISSUE(c, l.op_fpost, brows(m.b_h, T), RAD_W(l.w_fpost), brows(m.b_h, T));
                        RAD_ISSUE(c, l.op_fadd,  brows(m.b_x, T), brows(m.b_h, T), brows(m.b_x, T));
                    }
                }
            }
        } else {
            if (l.op_ar_fpost && T <= kMuseArMaxM) {
                RAD_ISSUE_N(c, l.op_ar_fpost, T, brows(m.b_x, T), brows(m.b_h, T), RAD_W(l.w_fpost));
            } else {
                if (l.op_far) RAD_ISSUE_N(c, l.op_far, T * m.g.n_embd, brows(m.b_h, T), RAD_NONE);
                if (l.op_fpost_add) {
                    RAD_ISSUE_N(c, l.op_fpost_add, T, brows(m.b_x, T), brows(m.b_h, T),
                                RAD_W(l.w_fpost));
                } else {
                    RAD_ISSUE(c, l.op_fpost, brows(m.b_h, T), RAD_W(l.w_fpost), brows(m.b_h, T));
                    RAD_ISSUE(c, l.op_fadd,  brows(m.b_x, T), brows(m.b_h, T), brows(m.b_x, T));
                }
            }
        }

        /* Drafter taps capture the completed post-layer residual b_x (b_h/aq untouched). */
        m.taps.step(c, m.b_x, T, (int64_t)li, m.g.n_embd);
    }

    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.op_gather, batch->n_out,
                    brows(m.b_x, T), praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.b_hout, batch->n_out));
        RAD_ISSUE_N(c, m.op_final_norm, batch->n_out,
                    brows(m.b_hout, batch->n_out), RAD_W(m.w_out_norm),
                    brows(m.b_hout, batch->n_out));
        if (m.wt_head.is_ktqi) {
            if (m.op_logits_span && batch->n_out <= m.head_span_rows) {
                issue_ktq_proj(c, m.op_logits_span, batch->n_out, m.wt_head, m.b_hout,
                               m.b_logits_span);
                RAD_ISSUE_N(c, m.op_logits_gather, batch->n_out * (m.g.n_vocab_all / m.g.world),
                            brows(m.b_logits_span, batch->n_out), brows(m.b_logits, batch->n_out));
            } else {
                issue_ktq_proj(c, m.op_logits, batch->n_out, m.wt_head, m.b_hout, m.b_logits);
            }
        } else {
            RAD_ISSUE_N(c, m.op_logits, batch->n_out,
                        brows(m.b_hout, batch->n_out), RAD_W(m.w_lm_head),
                        brows(m.b_logits, batch->n_out));
        }
        if (m.op_cap)
            RAD_ISSUE_N(c, m.op_cap, batch->n_out, brows(m.b_logits, batch->n_out),
                        brows(m.b_logits, batch->n_out));
    }
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    out->shape_probe_ok = 0;
    if (MuseTowerKTQ::present(meta)) {
        const int64_t vcr = MuseTowerKTQ::compression_ratio(meta);
        const int64_t pool = muse_vcr_pool_factor(vcr);
        out->enc_merge = pool > 0 ? 4 * vcr : 4;
    }
    if (muse_draft_is_dflash2(meta)) {
        const long long bs = rad_meta_geti(meta, "draft.dflash_config.block_size", 16);
        out->draft_depth = bs > 1 ? (int)(bs - 1) : 15;
        out->draft_depth_fixed = 1;
        return RAD_OK;
    }
    const long long bs = rad_meta_geti(meta, "draft.block_size", 0);
    if (bs > 1) {
        out->draft_depth = (int)(bs - 1);
        out->draft_depth_fixed = 1;
    }
    return RAD_OK;
}

static const RadChatFormat* chat_format(const RadModelMeta*) {
    return museglimmer_ktq::muse_chat_format();
}

}  /* namespace museglimmer_ktq */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(museglimmer_ktq)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN_CLAIMS(museglimmer_ktq, "0.1.0",
                       "Meta Muse Glimmer 1.0 / 1.5 dense KTQ (ktqi mad fractional rates, "
                       "gated attention with sliding RoPE and full NoPE layers, Gemma-2 double "
                       "norms, BF16 vision tower with video compression support, and DFlash2 / "
                       "DFlash1 drafter)",
                       { "museglimmer", "ktq",  RAD_ARCH_CLAIM_NO_IMPORTS, 0 },
                       { "museglimmer", "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0 })
RAD_ARCH_CHAT_FORMAT(museglimmer_ktq)
#endif
