// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance arch/museglimmer (v2.10.1), modified for KTQ.
/* museglimmer_ktq.cpp -- Meta Muse Glimmer 1.0 and 1.5 30B dense KTQ architecture plugin (ABI 53).
 *
 * Serves the Meta Muse Glimmer dense family (52 layers, hidden 6656, ffn 19968, vocab 202048,
 * 32 Q heads / 2 KV heads x 128, repeating [sliding(2048, RoPE 500k), sliding, sliding, full(NoPE)],
 * separate self_attn.gate_proj sigmoid output gate, weightless embed RMSNorm, weightless Q/K
 * RMSNorm with qk_scale_factor=3.87, four Gemma-2 centered RMSNorms per layer at 1e-5 / 1e-8,
 * plain final norm with output_multiplier, and final_logit_softcapping=20.0). Supports KTQ-v1
 * (`ktqi_dense` 1/8-step fractional rates on codebook `mad`, with `KtqAq` producer-fused
 * quantization and automatic `int8_verify` up to 5.1 bpw), stock rotated int8 (`i8a8h` via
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
 * `rad_block_dflash2_ktq.h`) and Muse Glimmer 1.0 DFlash-1 (`rad_block_dflash1.h`).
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

/* Older ABI-52 hosts lack this optional query. Keep the private head there.
 * Modified for Brilliance on Windows: a weak reference is never bound to a DLL's import, so there it
 * would stay null under every host and the drafter would never share the target's head. */
#if !defined(_WIN32)
#pragma weak rad_same_bf16_matrix
#endif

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

static int64_t muse_env_i64(const char* name, int64_t dflt) {
    const char* v = std::getenv(name);
    if (!v || !*v) return dflt;
    char* e = nullptr;
    const long long x = std::strtoll(v, &e, 10);
    return (e != v && x >= 0) ? (int64_t)x : dflt;
}

constexpr int64_t kMuseArMaxM        = 128;
constexpr int64_t kMuseAttnGateMaxQ  = 64;
constexpr int64_t kMuseTreeMaxQ      = 64;
constexpr int64_t kMuseLogitsCapMaxM = 64;
constexpr int64_t kMusePipeMinSlice  = 256;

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
    bool attn_has_bf16 = false;
    bool attn_prep_h   = false;

    rad_weight w_norm = 0, w_post = 0;
    rad_weight w_fnorm = 0, w_fpost = 0;

    KtqDenseWeight wq{}, wgate{}, wk{}, wv{}, wo{}, wgu{}, wdown{};
    KtqAq          aq_attn{}, aq_o{}, aq_ffn{}, aq_down{};
    KtqNtPrep      prep_attn{}, prep_ffn{};
    KtqI8In        i8_attn{}, i8_o{}, i8_ffn{}, i8_down{};

    rad_op op_norm = 0;
    rad_op op_q = 0, op_gate = 0, op_k = 0, op_v = 0;
    rad_op op_qn = 0, op_kn = 0, op_rq = 0, op_rk = 0;
    rad_op op_kv = 0, op_qkrk = 0, op_qkv_store = 0;
    rad_op op_attn = 0, op_attn_gate = 0, op_attn_gate_rot = 0;
    rad_op op_attn_tree = 0, op_attn_gate_tree = 0, op_attn_gate_tree_rot = 0;
    rad_op op_sig = 0, op_mul = 0, op_sigmul = 0, op_act_mul = 0;
    rad_op op_o = 0, op_ar = 0, op_ar_ov = 0;
    rad_op op_post = 0, op_add = 0, op_post_add = 0, op_sw_attn_ffn = 0, op_sw_attn_ffn_rot = 0;
    rad_op op_ar_post = 0, op_ar_sw_attn_ffn = 0, op_ar_sw_attn_ffn_rot = 0;
    rad_op op_fnorm = 0, op_gu = 0, op_act = 0, op_down = 0, op_far = 0, op_far_ov = 0;
    rad_op op_fpost = 0, op_fadd = 0, op_fpost_add = 0, op_sw_ffn_next = 0, op_sw_ffn_next_rot = 0;
    rad_op op_ar_fpost = 0, op_ar_sw_ffn_next = 0, op_ar_sw_ffn_next_rot = 0;
    rad_weight pf_gu_w = 0, pf_next_w = 0;
    rad_weight ar_pf_gu_w = 0, ar_pf_next_w = 0;  /* Wave 17 hop-1 pf_w: next GEMM (gu / nx q) */
    rad_op     op_pf_gu = 0, op_pf_next = 0;
};

struct SliceTrim {
    rad_kvgroup kv = 0;
    rad_op      op = 0;
    rad_buf     used = 0;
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
    rad_buf  b_rope_cs = 0;
    rad_op   op_rope_cs = 0;
    KtqAqBuf     aq{};
    KtqNtPrepBuf nt_prep{};

    /* FV-A3 last-layer non-output prefill elision */
    bool    fv_kv_only = false;
    bool    fv_on      = false;
    rad_buf b_fv_x = 0, b_fv_attn = 0, b_fv_gate = 0;
    rad_op  op_fv_gx = 0, op_fv_cx = 0;
    rad_op  op_fv_ga = 0, op_fv_ca = 0;
    rad_op  op_fv_gg = 0, op_fv_cg = 0;
    rad_op  op_fv_ch = 0;

    /* 2-lane TP prefill AR/GEMM overlap, per-slice attention trim, and DFlash-2 tree verify */
    bool      overlap    = false;
    bool      slice_attn = false;
    SliceTrim trim[2]{};
    int       n_trim     = 0;
    bool      tree       = false;
    int64_t   tree_hi    = 0;

    /* Vocabulary edges */
    MuseEmbed      embed{};
    rad_weight     w_out_norm = 0, w_lm_head = 0;
    KtqDenseWeight wt_head{};
    rad_buf        b_logits_span = 0, b_logits_pad = 0;
    rad_op         op_embed_norm = 0, op_final_norm = 0, op_gather = 0;
    rad_op         op_logits = 0, op_logits_cap = 0, op_logits_span = 0, op_logits_gather = 0;
    rad_op         op_logits_slice = 0, op_cap = 0;
    int64_t        head_span_rows = 0, head_rows = 0, head_vocab = 0, head_col_off = 0;
    bool           cap_from_pad = false;
    bool           head_softcap_fused = false;  /* ktqi head carries softcap in its f32 epilogue: no separate logit_softcap */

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
    const int slot = rad_build_slot(ctx);
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        (!ctx->shape_probe && (slot < 0 || slot >= MAX_SLOTS)))
        return RAD_E_INVAL;

    KtqActScope act_scope(meta, "museglimmer_ktq");

    static thread_local Model probe_model;
    Model& m = ctx->shape_probe ? probe_model : g_model[slot];
    m = Model{};
    struct ProbeReset {
        Model* pm;
        ~ProbeReset() { if (pm) *pm = Model{}; }
    } probe_reset{ ctx->shape_probe ? &probe_model : nullptr };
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
        if (kinds && *kinds) {
            fprintf(stderr, "radiance: museglimmer_ktq: layer_types named %zu layer(s) for a "
                            "%lld-layer model\n",
                    full.size(), (long long)g.n_layer);
            return RAD_E_UNSUPPORTED;
        }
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
        b, meta, "museglimmer_ktq", (int)g.n_layer,
        { "blk.%d.attn_q.weight", "blk.%d.attn_gate.weight", "blk.%d.attn_k.weight",
          "blk.%d.attn_v.weight", "blk.%d.attn_output.weight",
          "blk.%d.ffn_gate_up.weight", "blk.%d.ffn_down.weight" },
        [&](const char* pat, int l) { return nm.f(pat, l); },
        !ctx->shape_probe && ctx->rank == 0);
    KtqKernelOptsScope kopts_scope(&kopts);

    /* Two KV groups: sliding window pool and full-context pool.
     * Issue #64: opt-in swa-kv-bf16 gives the sliding window a BF16 pool while the full-context
     * pool (and the DFlash2 draft pools below) stay i8. Off by default: both groups follow
     * --kv-cache-dtype unchanged. Explicit true with anything other than i8 is refused so no
     * unrequested dtype combination is silently built. */
    const bool swa_kv_bf16 =
        rad_param_geti(meta->options, meta->n_options, "swa-kv-bf16", 0) != 0;
    const uint32_t kvdt = rad_kv_cache_dtype(ctx, RAD_BF16);
    if (swa_kv_bf16 && kvdt != RAD_I8) {
        fprintf(stderr, "radiance: museglimmer_ktq: swa-kv-bf16=true requires "
                        "--kv-cache-dtype i8 (got %s); sliding-window KV stays bf16 while "
                        "full-context and DFlash2 KV remain i8\n",
                ctx && ctx->kv_dtype != RAD_DT_INVALID
                    ? rad_dtype_name((uint32_t)ctx->kv_dtype) : "bf16 (default)");
        return RAD_E_UNSUPPORTED;
    }
    const uint32_t kvdt_win = swa_kv_bf16 ? (uint32_t)RAD_BF16 : kvdt;
    const char* const kv_dtype_win  = rad_dtype_name(kvdt_win);
    const char* const kv_dtype_full = rad_dtype_name(kvdt);
    RadKVGroupDecl sd{};
    sd.kind      = RAD_KV_WINDOW;
    sd.dtype     = kvdt_win;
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

    /* Probe trunk ffn_gate_up and ffn_down encodings at TP > 1 before sizing activation buffers:
     * hybrid IQ8R (group=256) and W8hForm::Trellis (tcq_rows=256, kFK=256) trunks on TP4 where
     * n_ff_all / world is not a multiple of 256 (for example 19968 / 4 = 4992) use an uneven
     * block-aligned split [ff_lo, ff_hi). Map each weight once here so rad-convert sees the
     * container encoding and never duplicates the name map. */
    const char* const pre = "model.language_model.layers";
    int64_t ff_lo = 0, ff_hi = 0;
    bool ff_down_mapped = false;
    bool ff_gu_mapped = false;
    if (g.world > 1) {
        int64_t ff_align = 0;
        for (int l = 0; l < g.n_layer; ++l) {
            const char* wn_gu = nm.f("blk.%d.ffn_gate_up.weight", l);
            const char* wn_dn = nm.f("blk.%d.ffn_down.weight", l);
            RAD_ARCH_TRY(map_concat(b, wn_gu, { nm.ckpt("%s.%d.mlp.gate_proj.weight", pre, l),
                                                nm.ckpt("%s.%d.mlp.up_proj.weight", pre, l) }));
            RAD_ARCH_TRY(map_copy(b, wn_dn, nm.ckpt("%s.%d.mlp.down_proj.weight", pre, l)));
            RadEncoding e{};
            if (rad_weight_encoding(b, wn_gu, &e, nullptr, nullptr) == RAD_OK) {
                if (ktq_i8_encoding(e)) {
                    ff_align = ktq_i8_lcm(ff_align, ktq_i8_row_align(e));
                } else if (ktqi_encoding_is(&e)) {
                    ff_align = ktq_i8_lcm(ff_align, 128);
                }
            }
            if (rad_weight_encoding(b, wn_dn, &e, nullptr, nullptr) == RAD_OK) {
                if (ktq_i8_encoding(e)) {
                    ff_align = ktq_i8_lcm(ff_align, ktq_i8_col_align(e));
                } else if (ktqi_encoding_is(&e)) {
                    ff_align = ktq_i8_lcm(ff_align, 128);
                }
            }
        }
        ff_gu_mapped = true;
        ff_down_mapped = true;
        if (ff_align == 0 && (g.n_ff % 128) != 0) ff_align = 128;
        if (ff_align > 0 && (g.n_ff_all % ff_align) == 0 && (g.n_ff % ff_align) != 0 &&
            g.n_ff_all >= (int64_t)g.world * ff_align) {
            const int64_t blocks     = g.n_ff_all / ff_align;
            const int64_t base       = blocks / g.world;
            const int64_t rem        = blocks % g.world;
            const int64_t my_blocks  = base + (g.rank < rem ? 1 : 0);
            const int64_t off_blocks = (int64_t)g.rank * base + std::min<int64_t>(g.rank, rem);
            ff_lo  = off_blocks * ff_align;
            ff_hi  = (off_blocks + my_blocks) * ff_align;
            g.n_ff = ff_hi - ff_lo;
            m.g_rope.n_ff = g.n_ff;
        }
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

    m.aq.name              = nm.f("ktqi_aq");
    m.aq.rows              = g.max_tok;
    m.aq.width             = ktq_aq_row_width({ {g.n_embd, 4}, {q_dim, 1}, {g.n_ff, 1} });
    m.aq.name_xb           = nm.f("ktqi_aq_xb");
    m.aq.rows_xb           = std::min<int64_t>(g.max_tok, KTQI_AQ_XB_ISSUE_ROWS);
    m.aq.width_xb          = ktq_aq_xb_row_width({ {g.n_embd, 4}, {q_dim, 1}, {g.n_ff, 1} });
    m.aq.name_f16          = nm.f("ktqi_aq_f16");
    /* Cap aq_f16 to the decode/verify band (<= 128 rows, KTQI_AQ_MIN_ROWS - 1) so act="f16" keeps
     * fused rotations through c=8 verify (even when auto int8_verify=1 at <=5.10 bpw), T2 prefill
     * keeps compact 2*K scratch stride, and the activation arena stays ~200 MiB smaller for KV. */
    m.aq.rows_f16          = std::min<int64_t>(g.max_tok, (int64_t)(KTQI_AQ_MIN_ROWS - 1));
    m.aq.width_f16         = ktq_aq_f16_row_width({ {g.n_embd, 4}, {q_dim, 1}, {g.n_ff, 1} });
    m.aq.allow_f16_weights = true;
    m.nt_prep.name         = nm.f("ktqi_nt_prep");
    m.nt_prep.rows         = g.max_tok;
    m.nt_prep.width        = ktq_nt_prep_row_width({ {g.n_embd, 4} });

    /* Drafter taps declared before the layers so lifetimes span the trunk. */
    if (rad_ctx_draft_head(ctx) && m.taps.read(meta, g.n_layer) > 0) {
        RAD_ARCH_TRY(m.taps.declare(b, nm, g, g.max_tok, m.b_x, g.act_dtype));
        if (m.taps.n <= 0) {
            fprintf(stderr, "radiance: museglimmer_ktq: draft.target_layer_ids names no layer of "
                            "this %lld-layer trunk\n", (long long)g.n_layer);
            return RAD_E_INVAL;
        }
    }

    /* Vocabulary edges: map checkpoint tensors first.
     * Optional 128-row padding for ktqi LM heads on vocabularies not divisible by 128
     * (for example Muse Glimmer 1.5 vocab_size=202048 -> 202112): pass --set ktq.head_pad=1
     * or --set ktq.head_pad_rows=202112 to rad-convert so RAD_MAP_PAD zero-pads lm_head.weight
     * before quantisation. Serve-time detection reads the stored row count automatically. */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"),
                          nm.ckpt("model.language_model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"),
                          nm.ckpt("model.language_model.norm.weight")));
    int64_t head_pad_req = rad_meta_geti(meta, "ktq.head_pad_rows", 0);
    if (head_pad_req == 0 && rad_meta_geti(meta, "ktq.head_pad", 0) != 0)
        head_pad_req = (g.n_vocab_all + 127) & ~(int64_t)127;
    if (head_pad_req != 0 &&
        (head_pad_req < g.n_vocab_all || (head_pad_req % 128) != 0 ||
         (head_pad_req - g.n_vocab_all) >= 512)) {
        fprintf(stderr, "radiance: museglimmer_ktq: invalid ktq.head_pad_rows=%lld for "
                        "vocab_size=%lld (expected a multiple of 128 in [%lld, %lld))\n",
                (long long)head_pad_req, (long long)g.n_vocab_all,
                (long long)g.n_vocab_all, (long long)(g.n_vocab_all + 512));
        return RAD_E_SHAPE;
    }
    if (head_pad_req > g.n_vocab_all) {
        RAD_ARCH_TRY(map_pad_alt(b, nm.f("output.weight"), nm.ckpt("lm_head.weight"),
                                 nm.ckpt("model.language_model.embed_tokens.weight"),
                                 0, head_pad_req));
    } else {
        RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("lm_head.weight"),
                                  nm.ckpt("model.language_model.embed_tokens.weight")));
    }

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

    /* LM head: ktqi trellis (unpadded or 128-row padded), or stock BF16 / int8 per-128 via logits_gemm. */
    bool     head_is_ktqi    = false;
    bool     head_plain_bf16 = false;
    bool     head_r16        = false;
    int64_t  head_enc_rows   = g.n_vocab_all;
    uint32_t head_dt         = RAD_BF16;
    {
        RadEncoding he{};
        int64_t hshape[RAD_MAX_RANK] = {0};
        uint32_t hrank = 0;
        const bool have_he =
            rad_weight_encoding(b, nm.f("output.weight"), &he, hshape, &hrank) == RAD_OK;
        if (have_he && ktqi_encoding_is(&he)) {
            head_is_ktqi = true;
            int hm = 0, hcb = 0, hstk = 0, hr16 = 0;
            int64_t her = 0, hec = 0;
            if (ktqi_encoding_read_r16(&he, &hm, &hcb, &hstk, &her, &hec, &hr16) == RAD_OK && her > 0) {
                head_enc_rows = her;
                head_r16 = hr16 != 0;
            } else if (hrank == 2 && hshape[0] > 0) {
                head_enc_rows = hshape[0];
            }
        } else if (have_he && hrank == 2 && hshape[0] > 0) {
            head_enc_rows = hshape[0];
        }
        head_plain_bf16 = !have_he ||
            (rad_enc_is(&he, "plain") && he.n_planes == 1 && he.plane[0].dtype == RAD_BF16);
    }
    const bool head_padded = head_enc_rows > g.n_vocab_all;
    if (head_padded &&
        (!head_is_ktqi || (head_enc_rows % 128) != 0 || (head_enc_rows - g.n_vocab_all) >= 512)) {
        fprintf(stderr, "radiance: museglimmer_ktq: padded output.weight rows %lld for "
                        "vocab_size=%lld requires a ktqi head aligned to 128 (< +512)\n",
                (long long)head_enc_rows, (long long)g.n_vocab_all);
        return RAD_E_SHAPE;
    }
    bool head_sharded_pad = false;
    if (head_is_ktqi) {
        if (head_padded) {
            const int64_t span_lo = (g.vocab_off / 128) * 128;
            const int64_t span_hi = ((g.vocab_off + g.n_vocab + 127) / 128) * 128;
            const int64_t span_n  = span_hi - span_lo;
            if (!head_r16 && g.world > 1 && span_hi <= head_enc_rows && span_n > 0) {
                /* Natural-order padded ktqi head at TP > 1: shard by 128-row Hadamard blocks
                 * covering [vocab_off, vocab_off + n_vocab) so each rank reads only ~1/world of
                 * the head with zero all_gather, then slices [col_off, col_off + n_vocab) into
                 * the sharded logits buffer (overlapping at most one 128-row seam block). */
                RAD_ARCH_TRY(decl_ktq_weight_span(b, nm.f("output.weight"), span_n, g.n_embd,
                                                  RAD_SHARD_ROW, grp_model(), 0, nullptr,
                                                  &m.wt_head, g.world, span_lo, span_hi,
                                                  head_enc_rows));
                m.head_rows = span_n;
                m.head_col_off = g.vocab_off - span_lo;
                head_sharded_pad = true;
            } else {
                /* TP1 or replicated R16 padded ktqi head (e.g. 202048 -> 202112 / 202240):
                 * serve whole so non-128-multiple vocab sizes stay 128-aligned for ktqi_dense
                 * and ktqi_rerank, then slice [0, n_vocab_all). */
                RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("output.weight"), head_enc_rows, g.n_embd,
                                             RAD_SHARD_NONE, grp_model(), 0, nullptr, &m.wt_head,
                                             g.world));
                if (g.world > 1) m.wt_head.replicated = true;
                m.head_rows = head_enc_rows;
                m.head_col_off = 0;
            }
        } else {
            RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("output.weight"), g.n_vocab, g.n_embd,
                                         RAD_SHARD_ROW, grp_model(), 0, nullptr, &m.wt_head, g.world));
            m.head_rows = m.wt_head.replicated ? g.n_vocab_all : g.n_vocab;
            m.head_col_off = 0;
        }
    } else {
        head_dt = weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16);
        m.w_lm_head = decl_w(b, nm.f("output.weight"), head_dt,
                             {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
        if (!m.w_lm_head) return RAD_E_INVAL;
    }

    const int64_t head_vocab = ((head_padded && !head_sharded_pad) || m.wt_head.replicated)
                                   ? g.n_vocab_all : g.n_vocab;
    m.head_vocab = head_vocab;
    m.b_logits = decl_b(b, nm.f("logits"), RAD_F32, {g.max_logit_rows, head_vocab});
    if (!m.b_logits) return RAD_E_INVAL;
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    /* Trunk layers. */
    const bool fuse_qk_kv = muse_env_on("RADIANCE_MUSE_FUSE_QK_KV", true) &&
                            g.head_dim == 128 &&
                            (kvdt == RAD_BF16 || kvdt == RAD_I8 || kvdt == RAD_F8E4M3) &&
                            rad_op_declared(b, "muse_qk_norm_rope_kv");
    bool any_rope = false, single_rope_theta = true;
    for (int64_t l = 0; l < g.n_layer; ++l) {
        if (theta[(size_t)l] > 0.0f) {
            any_rope = true;
            if (theta[(size_t)l] != m.g_rope.theta) single_rope_theta = false;
        }
    }
    if (fuse_qk_kv && any_rope && single_rope_theta &&
        muse_env_on("RADIANCE_MUSE_ROPE_TABLE", true) &&
        rad_op_declared(b, "muse_rope_table")) {
        std::vector<RadParam> rp = {
            RAD_RANGE("M", 1, g.max_tok),
            RAD_INT("head_dim", g.head_dim),
            RAD_F64("theta", (double)m.g_rope.theta),
            RAD_F64("scale", (double)m.g_rope.rope_scale),
        };
        if (m.g_rope.yarn.factor != 0.0f) {
            rp.push_back(RAD_F64("yarn_factor", (double)m.g_rope.yarn.factor));
            rp.push_back(RAD_F64("yarn_low", (double)m.g_rope.yarn.low));
            rp.push_back(RAD_F64("yarn_high", (double)m.g_rope.yarn.high));
            rp.push_back(RAD_F64("yarn_magnitude", (double)m.g_rope.yarn.magnitude));
        }
        const rad_op ort = rad_decl_op_optional(b, "muse_rope_table", rp.data(), (int)rp.size(),
                                                nullptr, 0);
        if (ort && rad_op_resolved(b, ort)) {
            m.b_rope_cs = decl_b(b, nm.f("rope_cs"), RAD_F32, {g.max_tok, g.head_dim});
            if (!m.b_rope_cs) return RAD_E_INVAL;
            m.op_rope_cs = rw(b, ort, {}, {m.b_rope_cs});
        }
    }

    const bool fuse_elem  = muse_env_on("RADIANCE_MUSE_FUSE_ELEM", true);
    const bool have_sigmul = fuse_elem && rad_op_declared(b, "muse_sigmoid_mul");
    const bool have_padd   = fuse_elem && rad_op_declared(b, "muse_post_norm_add");
    const bool have_sw     = fuse_elem && rad_op_declared(b, "muse_sandwich_norm");
    const bool fuse_ar_sw  = muse_env_on("RADIANCE_MUSE_FUSE_AR_SW", true) &&
                             (g.world == 2 || g.world == 4) && (g.n_embd % 64) == 0 &&
                             rad_op_declared(b, "muse_ar_post_norm_add");
    const bool have_ar_sw  = fuse_ar_sw && rad_op_declared(b, "muse_ar_sandwich_norm");
    const bool fuse_sw_rot = muse_env_on("RADIANCE_MUSE_AR_SANDWICH_ROT", true) &&
                             fuse_elem && (g.n_embd % 128) == 0 &&
                             rad_op_declared(b, "muse_sandwich_norm_rot");
    const bool fuse_ar_sw_rot = muse_env_on("RADIANCE_MUSE_AR_SANDWICH_ROT", true) &&
                                fuse_ar_sw && (g.n_embd % 128) == 0 &&
                                rad_op_declared(b, "muse_ar_sandwich_norm_rot");
    const int64_t ar_max_m = std::min<int64_t>(g.max_tok, kMuseArMaxM);

    const bool fuse_attn_gate = muse_env_on("RADIANCE_MUSE_FUSE_ATTN_GATE", true) &&
                                g.head_dim == 128 && (g.gqa() == 16 || g.gqa() == 8) &&
                                (kvdt == RAD_BF16 || kvdt == RAD_I8) &&
                                rad_op_declared(b, "muse_attn_paged_gate");
    const bool fuse_attn_gate_rot = muse_env_on("RADIANCE_MUSE_ATTN_GATE_ROT", true) &&
                                    fuse_attn_gate &&
                                    rad_op_declared(b, "muse_attn_paged_gate_rot");
    const int64_t attn_gate_hi = g.max_tok;

    const bool tree_want = rad_ctx_draft_head(ctx) && m.taps.n > 0 &&
                           muse_draft_is_dflash2(meta) && ctx->draft_tree != 0 &&
                           !ctx->draft_coupling;
    const int64_t tree_hi = std::min<int64_t>(
        g.max_tok, std::min<int64_t>(kMuseTreeMaxQ, std::max<int64_t>(17, (int64_t)ctx->max_spec + 1)));
    m.tree_hi = tree_hi;
    bool tree_all = tree_want;
    const bool have_attn_tree          = tree_want && rad_op_declared(b, "attn_paged_qrow_tree");
    const bool have_attn_gate_tree     = tree_want && fuse_attn_gate &&
                                         rad_op_declared(b, "muse_attn_paged_gate_tree");
    const bool have_attn_gate_tree_rot = tree_want && fuse_attn_gate_rot &&
                                         rad_op_declared(b, "muse_attn_paged_gate_tree_rot");

    m.layers.resize((size_t)g.n_layer);

    for (int l = 0; l < g.n_layer; ++l) {
        Layer&      lay  = m.layers[(size_t)l];
        lay.full         = full[(size_t)l];
        lay.rope         = theta[(size_t)l] > 0.0f;
        const bool  glob = lay.full != 0;
        const char* const kv_dt = glob ? kv_dtype_full : kv_dtype_win;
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
        if (!ff_gu_mapped)
            RAD_ARCH_TRY(map_concat(b, wn_gu, { nm.ckpt("%s.%d.mlp.gate_proj.weight", pre, l),
                                                nm.ckpt("%s.%d.mlp.up_proj.weight", pre, l) }));
        if (!ff_down_mapped)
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
        /* Filter ktqi members of {q, gate, k, v} so non-KTQ (BF16 or i8a8h) siblings do not block
         * aq_attn or prep_attn on the KTQ projections. Mixed f16 + a8g128 siblings leave aq_attn
         * off and share prep_attn over the f16 siblings while writing normalized BF16 m.b_h. */
        const KtqDenseWeight* ex[4] = {};
        int nex = 0;
        if (lay.wq.is_ktqi)    ex[nex++] = &lay.wq;
        if (lay.wgate.is_ktqi) ex[nex++] = &lay.wgate;
        if (lay.wk.is_ktqi)    ex[nex++] = &lay.wk;
        if (lay.wv.is_ktqi)    ex[nex++] = &lay.wv;
        lay.attn_prep_h = !ktq_aq_f16_weight(lay.wq) || !ktq_aq_f16_weight(lay.wgate) ||
                          !ktq_aq_f16_weight(lay.wk) || !ktq_aq_f16_weight(lay.wv);

        lay.op_norm = rw(b, RAD_OP(b, "rmsnorm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                              RAD_F64("eps", g.eps), RAD_F64("wadd", 1.0),
                                              RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(lay.w_norm)),
                         {m.b_x}, {m.b_h});
        if (!lay.op_norm) return RAD_E_INVAL;

        RAD_ARCH_TRY(lay.i8_attn.declare(b, nm.f("blk.%d.attn_in", l), g.max_tok, g.n_embd, m.b_h,
                                         { &lay.wq, &lay.wgate, &lay.wk, &lay.wv },
                                         /*allow_ktqi=*/true));
        if (lay.i8_attn.active()) {
            if (nex == 3)      RAD_ARCH_TRY(ktq_act_same("attn", l, { ex[0], ex[1], ex[2] }));
            else if (nex == 2) RAD_ARCH_TRY(ktq_act_same("attn", l, { ex[0], ex[1] }));
        }
        lay.attn_has_bf16 = lay.i8_attn.active() ||
                            (!lay.wq.is_ktqi && !lay.wq.is_i8) ||
                            (!lay.wgate.is_ktqi && !lay.wgate.is_i8) ||
                            (!lay.wk.is_ktqi && !lay.wk.is_i8) ||
                            (!lay.wv.is_ktqi && !lay.wv.is_i8);
        const rad_buf attn_h_out = lay.attn_has_bf16 ? m.b_h : 0;
        const rad_buf prep_h_out = lay.attn_prep_h   ? m.b_h : 0;
        if (nex > 0) {
            if (nex == 4) {
                RAD_ARCH_TRY(lay.aq_attn.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, 1.0,
                                                 g.act_dtype, { ex[0], ex[1], ex[2], ex[3] },
                                                 &m.aq, m.b_x, 0, lay.w_norm, attn_h_out));
                RAD_ARCH_TRY(lay.prep_attn.declare(b, g.max_tok, g.n_embd, g.act_dtype,
                                                   { ex[0], ex[1], ex[2], ex[3] },
                                                   &m.nt_prep, m.b_x, &lay.aq_attn,
                                                   "rmsnorm", g.eps, 1.0, 0, lay.w_norm, prep_h_out));
            } else if (nex == 3) {
                RAD_ARCH_TRY(lay.aq_attn.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, 1.0,
                                                 g.act_dtype, { ex[0], ex[1], ex[2] },
                                                 &m.aq, m.b_x, 0, lay.w_norm, attn_h_out));
                RAD_ARCH_TRY(lay.prep_attn.declare(b, g.max_tok, g.n_embd, g.act_dtype,
                                                   { ex[0], ex[1], ex[2] },
                                                   &m.nt_prep, m.b_x, &lay.aq_attn,
                                                   "rmsnorm", g.eps, 1.0, 0, lay.w_norm, prep_h_out));
            } else if (nex == 2) {
                RAD_ARCH_TRY(lay.aq_attn.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, 1.0,
                                                 g.act_dtype, { ex[0], ex[1] },
                                                 &m.aq, m.b_x, 0, lay.w_norm, attn_h_out));
                RAD_ARCH_TRY(lay.prep_attn.declare(b, g.max_tok, g.n_embd, g.act_dtype,
                                                   { ex[0], ex[1] },
                                                   &m.nt_prep, m.b_x, &lay.aq_attn,
                                                   "rmsnorm", g.eps, 1.0, 0, lay.w_norm, prep_h_out));
            } else if (nex == 1) {
                RAD_ARCH_TRY(lay.aq_attn.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, 1.0,
                                                 g.act_dtype, { ex[0] },
                                                 &m.aq, m.b_x, 0, lay.w_norm, attn_h_out));
            }
        }

        const KtqAq*     aqa   = lay.aq_attn.any() ? &lay.aq_attn : nullptr;
        const KtqNtPrep* prepa = lay.prep_attn.op ? &lay.prep_attn : nullptr;
        auto aq_plane_for = [&](const KtqDenseWeight* w) -> int {
            if (nex == 4) return KtqAq::plane_of({ ex[0], ex[1], ex[2], ex[3] }, w);
            if (nex == 3) return KtqAq::plane_of({ ex[0], ex[1], ex[2] }, w);
            if (nex == 2) return KtqAq::plane_of({ ex[0], ex[1] }, w);
            if (nex == 1) return KtqAq::plane_of({ ex[0] }, w);
            return -1;
        };
        const int pq    = lay.wq.is_ktqi    ? aq_plane_for(&lay.wq)    : -1;
        const int pgate = lay.wgate.is_ktqi ? aq_plane_for(&lay.wgate) : -1;
        const int pk    = lay.wk.is_ktqi    ? aq_plane_for(&lay.wk)    : -1;
        const int pv    = lay.wv.is_ktqi    ? aq_plane_for(&lay.wv)    : -1;
        const int ppq    = prepa ? lay.prep_attn.plane_of(&lay.wq)    : -1;
        const int ppgate = prepa ? lay.prep_attn.plane_of(&lay.wgate) : -1;
        const int ppk    = prepa ? lay.prep_attn.plane_of(&lay.wk)    : -1;
        const int ppv    = prepa ? lay.prep_attn.plane_of(&lay.wv)    : -1;
        lay.op_q    = decl_ktq_proj(b, g.max_tok, q_dim,  g.n_embd, g.dtype, lay.wq,    m.b_h, m.b_q,
                                    pq >= 0 ? aqa : nullptr,    pq >= 0 ? pq : 0,
                                    ppq >= 0 ? prepa : nullptr);
        lay.op_gate = decl_ktq_proj(b, g.max_tok, q_dim,  g.n_embd, g.dtype, lay.wgate, m.b_h, m.b_gate,
                                    pgate >= 0 ? aqa : nullptr, pgate >= 0 ? pgate : 0,
                                    ppgate >= 0 ? prepa : nullptr);
        lay.op_k    = decl_ktq_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, lay.wk,    m.b_h, m.b_k,
                                    pk >= 0 ? aqa : nullptr,    pk >= 0 ? pk : 0,
                                    ppk >= 0 ? prepa : nullptr);
        lay.op_v    = decl_ktq_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, lay.wv,    m.b_h, m.b_v,
                                    pv >= 0 ? aqa : nullptr,    pv >= 0 ? pv : 0,
                                    ppv >= 0 ? prepa : nullptr);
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
                                                   RAD_STR("kv_dtype", kv_dt)),
                                        RAD_NOWEIGHTS),
                         {m.b_q}, {m.b_attn});
        if (fuse_attn_gate && attn_gate_hi > 0) {
            const rad_op og = RAD_OP_OPT(b, "muse_attn_paged_gate",
                                         RAD_PARAMS(RAD_RANGE("q_len", 1, attn_gate_hi),
                                                    RAD_INT("head_dim", g.head_dim),
                                                    RAD_INT("gqa", g.gqa()),
                                                    RAD_INT("causal", 1),
                                                    RAD_INT("window", glob ? 0 : m.window),
                                                    RAD_INT("n_head", g.n_head),
                                                    RAD_INT("block_size", RAD_KV_BLOCK),
                                                    RAD_INT("max_seqs", g.max_seqs),
                                                    RAD_INT("max_ctx", g.max_ctx),
                                                    RAD_STR("q_dtype", g.dtype),
                                                    RAD_STR("kv_dtype", kv_dt)),
                                         RAD_NOWEIGHTS);
            if (og && rad_op_resolved(b, og))
                lay.op_attn_gate = rw(b, og, {m.b_q, m.b_gate}, {m.b_attn});
        }
        if (have_attn_tree && tree_hi > 0) {
            const rad_op ot = RAD_OP_OPT(b, "attn_paged_qrow_tree",
                                         RAD_PARAMS(RAD_RANGE("q_len", 1, tree_hi),
                                                    RAD_INT("head_dim", g.head_dim),
                                                    RAD_INT("gqa", g.gqa()),
                                                    RAD_INT("causal", 1),
                                                    RAD_INT("window", glob ? 0 : m.window),
                                                    RAD_INT("n_head", g.n_head),
                                                    RAD_INT("block_size", RAD_KV_BLOCK),
                                                    RAD_INT("max_seqs", g.max_seqs),
                                                    RAD_INT("max_ctx", g.max_ctx),
                                                    RAD_STR("q_dtype", g.dtype),
                                                    RAD_STR("kv_dtype", kv_dt)),
                                         RAD_NOWEIGHTS);
            if (ot && rad_op_resolved(b, ot))
                lay.op_attn_tree = rw(b, ot, {m.b_q}, {m.b_attn});
        }
        if (have_attn_gate_tree && tree_hi > 0) {
            const rad_op ogt = RAD_OP_OPT(b, "muse_attn_paged_gate_tree",
                                          RAD_PARAMS(RAD_RANGE("q_len", 1, tree_hi),
                                                     RAD_INT("head_dim", g.head_dim),
                                                     RAD_INT("gqa", g.gqa()),
                                                     RAD_INT("causal", 1),
                                                     RAD_INT("window", glob ? 0 : m.window),
                                                     RAD_INT("n_head", g.n_head),
                                                     RAD_INT("block_size", RAD_KV_BLOCK),
                                                     RAD_INT("max_seqs", g.max_seqs),
                                                     RAD_INT("max_ctx", g.max_ctx),
                                                     RAD_STR("q_dtype", g.dtype),
                                                     RAD_STR("kv_dtype", kv_dt)),
                                          RAD_NOWEIGHTS);
            if (ogt && rad_op_resolved(b, ogt))
                lay.op_attn_gate_tree = rw(b, ogt, {m.b_q, m.b_gate}, {m.b_attn});
        }
        if (tree_want && !lay.op_attn_tree) tree_all = false;

        lay.op_kv = rw(b, RAD_OP(b, "kv_store",
                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                            RAD_INT("head_dim", g.head_dim),
                                            RAD_INT("n_head_kv", g.n_head_kv),
                                            RAD_INT("block_size", rad_kv_block_size(b, kg)),
                                            RAD_STR("kv_dtype", kv_dt)),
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
                RAD_STR("kv_dtype", kv_dt),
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
            const rad_op oq = rad_decl_op_optional(b, "muse_qk_norm_rope_kv", qp.data(),
                                                   (int)qp.size(), nullptr, 0);
            if (oq && rad_op_resolved(b, oq)) {
                if (lay.rope && m.op_rope_cs)
                    lay.op_qkrk = rw(b, oq, {m.b_q, m.b_k, m.b_v, m.b_rope_cs}, {m.b_q, m.b_k});
                else
                    lay.op_qkrk = rw(b, oq, {m.b_q, m.b_k, m.b_v}, {m.b_q, m.b_k});
            }
        }
        if (!lay.op_qkrk &&
            (g.head_dim == 128 || g.head_dim == 256 || g.head_dim == 512) &&
            !std::strcmp(g.dtype, "bf16") && rad_op_declared(b, "qkv_norm_rope_kv_store")) {
            const RadParam qp[] = {
                RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", g.n_head_kv),
                RAD_F64("theta", gr.theta), RAD_F64("eps", g.eps),
                RAD_F64("scale", gr.rope_scale), RAD_STR("mode", "neox"),
                RAD_INT("rotary_dim", lay.rope ? n_rot : 0),
                RAD_F64("q_mult", (double)m.qk_mult), RAD_INT("v_norm", 0),
                RAD_STR("dtype", g.dtype), RAD_INT("block_size", rad_kv_block_size(b, kg)),
                RAD_STR("kv_dtype", g.kv_dtype),
            };
            const Geom& qg = lay.rope ? gr : g;
            const rad_op oq = decl_rotary(b, qg, "qkv_norm_rope_kv_store", qp,
                                          (int)(sizeof(qp) / sizeof(qp[0])), nullptr, 0, true);
            if (oq && rad_op_resolved(b, oq))
                lay.op_qkv_store = rw(b, oq, {m.b_q, m.b_k, m.b_v}, {m.b_q, m.b_k});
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
            const rad_op os = RAD_OP_OPT(b, "muse_sigmoid_mul",
                                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", q_dim),
                                                    RAD_STR("dtype", g.dtype)),
                                         RAD_NOWEIGHTS);
            if (os && rad_op_resolved(b, os))
                lay.op_sigmul = rw(b, os, {m.b_attn, m.b_gate}, {m.b_attn});
        }
        if (!lay.op_sigmul && rad_op_declared(b, "act_mul")) {
            const rad_op oa = RAD_OP_OPT(b, "act_mul",
                                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", q_dim),
                                                    RAD_STR("act", "sigmoid"),
                                                    RAD_STR("dtype", g.dtype)),
                                         RAD_NOWEIGHTS);
            if (oa && rad_op_resolved(b, oa))
                lay.op_act_mul = rw(b, oa, {m.b_gate, m.b_attn}, {m.b_attn});
        }
        if (!lay.op_attn || !lay.op_kv || !lay.op_sig || !lay.op_mul) return RAD_E_INVAL;

        RAD_ARCH_TRY(decl_ktq_weight(b, wn_o, g.n_embd, q_dim, RAD_SHARD_COL, wg, 0, nullptr,
                                     &lay.wo, g.world));
        RAD_ARCH_TRY(lay.i8_o.declare(b, nm.f("blk.%d.attn_out", l), g.max_tok, q_dim, m.b_attn,
                                      { &lay.wo }));
        RAD_ARCH_TRY(lay.aq_o.declare(b, g.max_tok, q_dim, "sigmoid_mul", 0.0, 0.0, g.act_dtype,
                                      { &lay.wo }, &m.aq, m.b_attn, m.b_gate, 0, 0));
        lay.op_o = decl_ktq_proj(b, g.max_tok, g.n_embd, q_dim, g.dtype, lay.wo, m.b_attn, m.b_h,
                                 lay.aq_o.any() ? &lay.aq_o : nullptr, 0);
        if (!lay.op_o) return RAD_E_INVAL;
        if (lay.aq_o.aq_f16 != 0 && lay.wo.is_ktqi && !lay.wo.r16 &&
            ktq_f16_or_fp8_cb(lay.wo.codebook) && lay.wo.w_suh != 0 && !lay.wo.w_suh1) {
            const int64_t attn_gate_rot_hi =
                std::min<int64_t>(g.max_tok, std::min<int64_t>(kMuseAttnGateMaxQ, lay.aq_o.f16_max_rows));
            if (fuse_attn_gate_rot && attn_gate_rot_hi > 0) {
                const rad_op ogr = RAD_OP_OPT(b, "muse_attn_paged_gate_rot",
                                              RAD_PARAMS(RAD_RANGE("q_len", 1, attn_gate_rot_hi),
                                                         RAD_INT("head_dim", g.head_dim),
                                                         RAD_INT("gqa", g.gqa()),
                                                         RAD_INT("causal", 1),
                                                         RAD_INT("window", glob ? 0 : m.window),
                                                         RAD_INT("n_head", g.n_head),
                                                         RAD_INT("block_size", RAD_KV_BLOCK),
                                                         RAD_INT("max_seqs", g.max_seqs),
                                                         RAD_INT("max_ctx", g.max_ctx),
                                                         RAD_STR("q_dtype", g.dtype),
                                                         RAD_STR("kv_dtype", kv_dt)),
                                              RAD_WEIGHTS(lay.wo.w_suh));
                if (ogr && rad_op_resolved(b, ogr))
                    lay.op_attn_gate_rot = rw(b, ogr, {m.b_q, m.b_gate}, {lay.aq_o.aq_f16});
            }
            if (have_attn_gate_tree_rot && tree_hi > 0) {
                const rad_op ogtr = RAD_OP_OPT(b, "muse_attn_paged_gate_tree_rot",
                                               RAD_PARAMS(RAD_RANGE("q_len", 1, tree_hi),
                                                          RAD_INT("head_dim", g.head_dim),
                                                          RAD_INT("gqa", g.gqa()),
                                                          RAD_INT("causal", 1),
                                                          RAD_INT("window", glob ? 0 : m.window),
                                                          RAD_INT("n_head", g.n_head),
                                                          RAD_INT("block_size", RAD_KV_BLOCK),
                                                          RAD_INT("max_seqs", g.max_seqs),
                                                          RAD_INT("max_ctx", g.max_ctx),
                                                          RAD_STR("q_dtype", g.dtype),
                                                          RAD_STR("kv_dtype", kv_dt)),
                                               RAD_WEIGHTS(lay.wo.w_suh));
                if (ogtr && rad_op_resolved(b, ogtr))
                    lay.op_attn_gate_tree_rot = rw(b, ogtr, {m.b_q, m.b_gate}, {lay.aq_o.aq_f16});
            }
            if ((lay.op_attn_gate_rot || lay.op_attn_gate_tree_rot) &&
                rad_op_reads(b, lay.op_o, &m.b_gate, 1) < 0)
                return RAD_E_INVAL;
        }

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
            const rad_op op = RAD_OP_OPT(b, "muse_post_norm_add",
                                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                    RAD_F64("eps", m.post_eps), RAD_F64("wadd", 1.0),
                                                    RAD_STR("dtype", g.dtype)),
                                         RAD_WEIGHTS(lay.w_post));
            if (op && rad_op_resolved(b, op))
                lay.op_post_add = rw(b, op, {m.b_x, m.b_h}, {m.b_x});
        }
        if (fuse_ar_sw) {
            const rad_op oa = RAD_OP_OPT(b, "muse_ar_post_norm_add",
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
        if (ff_hi > 0) {
            RAD_ARCH_TRY(decl_ktq_weight_span(b, wn_gu, 2 * g.n_ff, g.n_embd, RAD_SHARD_ROW, wg, 2,
                                              gu_parts, &lay.wgu, g.world, ff_lo, ff_hi, g.n_ff_all));
        } else {
            RAD_ARCH_TRY(decl_ktq_weight(b, wn_gu, 2 * g.n_ff, g.n_embd, RAD_SHARD_ROW, wg, 2,
                                         gu_parts, &lay.wgu, g.world));
        }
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
        if (!lay.i8_ffn.op_q) {
            RAD_ARCH_TRY(lay.prep_ffn.declare(b, g.max_tok, g.n_embd, g.act_dtype, { &lay.wgu },
                                              &m.nt_prep, m.b_x, &lay.aq_ffn,
                                              "rmsnorm", g.eps, 1.0, 0, lay.w_fnorm, 0));
        }
        lay.op_gu = decl_ktq_proj(b, g.max_tok, 2 * g.n_ff, g.n_embd, g.dtype, lay.wgu, m.b_h,
                                  m.b_gu, lay.aq_ffn.any() ? &lay.aq_ffn : nullptr, 0,
                                  lay.prep_ffn.op ? &lay.prep_ffn : nullptr);
        lay.op_act = rw(b, RAD_OP(b, "silu_mul",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff),
                                             RAD_STR("dtype", g.dtype)),
                                  RAD_NOWEIGHTS),
                        {m.b_gu}, {m.b_ffn});
        if (!lay.op_gu || !lay.op_act) return RAD_E_INVAL;

        if (ff_hi > 0) {
            RAD_ARCH_TRY(decl_ktq_weight_span(b, wn_dn, g.n_embd, g.n_ff, RAD_SHARD_COL, wg, 0,
                                              nullptr, &lay.wdown, g.world, ff_lo, ff_hi, g.n_ff_all));
        } else {
            RAD_ARCH_TRY(decl_ktq_weight(b, wn_dn, g.n_embd, g.n_ff, RAD_SHARD_COL, wg, 0, nullptr,
                                         &lay.wdown, g.world));
        }
        RAD_ARCH_TRY(lay.i8_down.declare(b, nm.f("blk.%d.ffn_down_in", l), g.max_tok, g.n_ff,
                                         m.b_ffn, { &lay.wdown }));
        RAD_ARCH_TRY(lay.aq_down.declare(b, g.max_tok, g.n_ff, "silu_mul", 0.0, 0.0, g.act_dtype,
                                         { &lay.wdown }, &m.aq, m.b_gu, 0, 0, 0));
        lay.op_down = decl_ktq_proj(b, g.max_tok, g.n_embd, g.n_ff, g.dtype, lay.wdown, m.b_ffn,
                                    m.b_h, lay.aq_down.any() ? &lay.aq_down : nullptr, 0);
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
            const rad_op op = RAD_OP_OPT(b, "muse_post_norm_add",
                                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                    RAD_F64("eps", m.post_eps), RAD_F64("wadd", 1.0),
                                                    RAD_STR("dtype", g.dtype)),
                                         RAD_WEIGHTS(lay.w_fpost));
            if (op && rad_op_resolved(b, op))
                lay.op_fpost_add = rw(b, op, {m.b_x, m.b_h}, {m.b_x});
        }
        if (fuse_ar_sw) {
            const rad_op oa = RAD_OP_OPT(b, "muse_ar_post_norm_add",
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
     * for T=1 and T>=17, plus libr4d_museglimmer BF16/TP2/TP4-AR sandwich ops). */
    for (int l = 0; l < g.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        lay.aq_ffn.declare_sandwich(b, &m.aq, m.b_x, m.b_h, lay.w_fnorm, lay.w_post, 0,
                                    g.eps, 1.0, true, m.post_eps);
        lay.prep_ffn.declare_sandwich(b, &m.nt_prep, m.b_x, m.b_h, lay.w_fnorm, lay.w_post, 0,
                                      g.eps, 1.0, m.post_eps, 0);
        lay.prep_ffn.declare_plain(b, m.b_h);
        if (have_sw) {
            const rad_op os = RAD_OP_OPT(b, "muse_sandwich_norm",
                                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                    RAD_F64("post_eps", m.post_eps),
                                                    RAD_F64("pre_eps", g.eps), RAD_F64("wadd", 1.0),
                                                    RAD_STR("dtype", g.dtype)),
                                         RAD_WEIGHTS(lay.w_post, lay.w_fnorm));
            if (os && rad_op_resolved(b, os))
                lay.op_sw_attn_ffn = rw(b, os, {m.b_x, m.b_h}, {m.b_x, m.b_h});
        }
        if (fuse_sw_rot && lay.aq_ffn.aq_f16 != 0 && lay.aq_ffn.planes >= 1 &&
            lay.aq_ffn.planes <= 4) {
            const rad_op osr = RAD_OP_OPT(b, "muse_sandwich_norm_rot",
                                          RAD_PARAMS(RAD_RANGE("M", 1, lay.aq_ffn.f16_max_rows),
                                                     RAD_INT("n", g.n_embd),
                                                     RAD_INT("planes", lay.aq_ffn.planes),
                                                     RAD_F64("post_eps", m.post_eps),
                                                     RAD_F64("pre_eps", g.eps), RAD_F64("wadd", 1.0),
                                                     RAD_STR("dtype", g.dtype)),
                                          RAD_WEIGHTS(lay.w_post, lay.w_fnorm,
                                                      lay.aq_ffn.s[0], lay.aq_ffn.s[1],
                                                      lay.aq_ffn.s[2], lay.aq_ffn.s[3]));
            if (osr && rad_op_resolved(b, osr))
                lay.op_sw_attn_ffn_rot = rw(b, osr, {m.b_x, m.b_h}, {m.b_x, lay.aq_ffn.aq_f16});
        }
        if (have_ar_sw) {
            lay.ar_pf_gu_w = lay.wgu.pf_weight();
            const rad_op oa = RAD_OP_OPT(b, "muse_ar_sandwich_norm",
                                         RAD_PARAMS(RAD_INT("world_size", g.world),
                                                    RAD_RANGE("M", 1, ar_max_m), RAD_INT("n", g.n_embd),
                                                    RAD_F64("post_eps", m.post_eps),
                                                    RAD_F64("pre_eps", g.eps), RAD_F64("wadd", 1.0),
                                                    RAD_STR("dtype", g.dtype),
                                                    RAD_INT("exact", g.wire_exact),
                                                    RAD_INT("min_bytes", g.wire_min_bytes)),
                                         RAD_WEIGHTS(lay.w_post, lay.w_fnorm, lay.ar_pf_gu_w));
            if (oa && rad_op_resolved(b, oa))
                lay.op_ar_sw_attn_ffn = rw(b, oa, {m.b_x, m.b_h}, {m.b_x, m.b_h});
        }
        if (fuse_ar_sw_rot && lay.aq_ffn.aq_f16 != 0 && lay.aq_ffn.planes >= 1 &&
            lay.aq_ffn.planes <= 4) {
            const rad_op oar = RAD_OP_OPT(b, "muse_ar_sandwich_norm_rot",
                                          RAD_PARAMS(RAD_INT("world_size", g.world),
                                                     RAD_RANGE("M", 1, ar_max_m),
                                                     RAD_INT("n", g.n_embd),
                                                     RAD_INT("planes", lay.aq_ffn.planes),
                                                     RAD_F64("post_eps", m.post_eps),
                                                     RAD_F64("pre_eps", g.eps), RAD_F64("wadd", 1.0),
                                                     RAD_STR("dtype", g.dtype),
                                                     RAD_INT("exact", g.wire_exact),
                                                     RAD_INT("min_bytes", g.wire_min_bytes)),
                                          RAD_WEIGHTS(lay.w_post, lay.w_fnorm,
                                                      lay.aq_ffn.s[0], lay.aq_ffn.s[1],
                                                      lay.aq_ffn.s[2], lay.aq_ffn.s[3], lay.ar_pf_gu_w));
            if (oar && rad_op_resolved(b, oar))
                lay.op_ar_sw_attn_ffn_rot = rw(b, oar, {m.b_x, m.b_h}, {m.b_x, lay.aq_ffn.aq_f16});
        }

        if (l + 1 < g.n_layer) {
            Layer& nx = m.layers[(size_t)(l + 1)];
            nx.aq_attn.declare_sandwich(b, &m.aq, m.b_x, m.b_h, nx.w_norm, lay.w_fpost, 0,
                                        g.eps, 1.0, true, m.post_eps);
            nx.prep_attn.declare_sandwich(b, &m.nt_prep, m.b_x, m.b_h, nx.w_norm, lay.w_fpost, 0,
                                          g.eps, 1.0, m.post_eps,
                                          nx.attn_prep_h ? m.b_h : 0);
            nx.prep_attn.declare_plain(b, m.b_h);
            if (have_sw) {
                const rad_op os = RAD_OP_OPT(b, "muse_sandwich_norm",
                                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                        RAD_INT("n", g.n_embd),
                                                        RAD_F64("post_eps", m.post_eps),
                                                        RAD_F64("pre_eps", g.eps), RAD_F64("wadd", 1.0),
                                                        RAD_STR("dtype", g.dtype)),
                                             RAD_WEIGHTS(lay.w_fpost, nx.w_norm));
                if (os && rad_op_resolved(b, os))
                    lay.op_sw_ffn_next = rw(b, os, {m.b_x, m.b_h}, {m.b_x, m.b_h});
            }
            if (fuse_sw_rot && nx.aq_attn.aq_f16 != 0 && nx.aq_attn.planes >= 1 &&
                nx.aq_attn.planes <= 4) {
                const rad_op osr = RAD_OP_OPT(b, "muse_sandwich_norm_rot",
                                              RAD_PARAMS(RAD_RANGE("M", 1, nx.aq_attn.f16_max_rows),
                                                         RAD_INT("n", g.n_embd),
                                                         RAD_INT("planes", nx.aq_attn.planes),
                                                         RAD_F64("post_eps", m.post_eps),
                                                         RAD_F64("pre_eps", g.eps), RAD_F64("wadd", 1.0),
                                                         RAD_STR("dtype", g.dtype)),
                                              RAD_WEIGHTS(lay.w_fpost, nx.w_norm,
                                                          nx.aq_attn.s[0], nx.aq_attn.s[1],
                                                          nx.aq_attn.s[2], nx.aq_attn.s[3]));
                if (osr && rad_op_resolved(b, osr)) {
                    if (nx.attn_has_bf16)
                        lay.op_sw_ffn_next_rot = rw(b, osr, {m.b_x, m.b_h},
                                                    {m.b_x, nx.aq_attn.aq_f16, m.b_h});
                    else
                        lay.op_sw_ffn_next_rot = rw(b, osr, {m.b_x, m.b_h},
                                                    {m.b_x, nx.aq_attn.aq_f16});
                }
            }
            if (have_ar_sw) {
                lay.ar_pf_next_w = nx.wq.pf_weight();
                const rad_op oa = RAD_OP_OPT(b, "muse_ar_sandwich_norm",
                                             RAD_PARAMS(RAD_INT("world_size", g.world),
                                                        RAD_RANGE("M", 1, ar_max_m),
                                                        RAD_INT("n", g.n_embd),
                                                        RAD_F64("post_eps", m.post_eps),
                                                        RAD_F64("pre_eps", g.eps), RAD_F64("wadd", 1.0),
                                                        RAD_STR("dtype", g.dtype),
                                                        RAD_INT("exact", g.wire_exact),
                                                        RAD_INT("min_bytes", g.wire_min_bytes)),
                                             RAD_WEIGHTS(lay.w_fpost, nx.w_norm, lay.ar_pf_next_w));
                if (oa && rad_op_resolved(b, oa))
                    lay.op_ar_sw_ffn_next = rw(b, oa, {m.b_x, m.b_h}, {m.b_x, m.b_h});
            }
            if (fuse_ar_sw_rot && nx.aq_attn.aq_f16 != 0 && nx.aq_attn.planes >= 1 &&
                nx.aq_attn.planes <= 4) {
                const rad_op oar = RAD_OP_OPT(b, "muse_ar_sandwich_norm_rot",
                                              RAD_PARAMS(RAD_INT("world_size", g.world),
                                                         RAD_RANGE("M", 1, ar_max_m),
                                                         RAD_INT("n", g.n_embd),
                                                         RAD_INT("planes", nx.aq_attn.planes),
                                                         RAD_F64("post_eps", m.post_eps),
                                                         RAD_F64("pre_eps", g.eps), RAD_F64("wadd", 1.0),
                                                         RAD_STR("dtype", g.dtype),
                                                         RAD_INT("exact", g.wire_exact),
                                                         RAD_INT("min_bytes", g.wire_min_bytes)),
                                              RAD_WEIGHTS(lay.w_fpost, nx.w_norm,
                                                          nx.aq_attn.s[0], nx.aq_attn.s[1],
                                                          nx.aq_attn.s[2], nx.aq_attn.s[3], lay.ar_pf_next_w));
                if (oar && rad_op_resolved(b, oar)) {
                    if (nx.attn_has_bf16)
                        lay.op_ar_sw_ffn_next_rot = rw(b, oar, {m.b_x, m.b_h},
                                                       {m.b_x, nx.aq_attn.aq_f16, m.b_h});
                    else
                        lay.op_ar_sw_ffn_next_rot = rw(b, oar, {m.b_x, m.b_h},
                                                       {m.b_x, nx.aq_attn.aq_f16});
                }
            }
        }
    }

    /* FV-A3: elide non-output prefill rows on the last layer when it is not tapped by DFlash. */
    bool last_tapped = false;
    for (int t = 0; t < m.taps.n; ++t)
        if (m.taps.layer[t] == g.n_layer - 1) last_tapped = true;
    m.fv_kv_only = muse_env_on("RADIANCE_MUSE_FVA3", true) && g.n_layer >= 1 && !last_tapped;
    if (m.fv_kv_only && g.max_logit_rows > 0) {
        m.b_fv_x    = decl_b(b, nm.f("fv_x"),    g.act_dtype, {g.max_logit_rows, g.n_embd});
        m.b_fv_attn = decl_b(b, nm.f("fv_attn"), g.act_dtype, {g.max_logit_rows, q_dim});
        m.b_fv_gate = decl_b(b, nm.f("fv_gate"), g.act_dtype, {g.max_logit_rows, q_dim});
        if (!m.b_fv_x || !m.b_fv_attn || !m.b_fv_gate) return RAD_E_INVAL;
        m.op_fv_gx = rw(b, RAD_OP(b, "gather_rows",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                             RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
                                  RAD_NOWEIGHTS),
                        {m.b_x}, {m.b_fv_x});
        m.op_fv_ga = rw(b, RAD_OP(b, "gather_rows",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                             RAD_INT("n", q_dim), RAD_STR("dtype", g.dtype)),
                                  RAD_NOWEIGHTS),
                        {m.b_attn}, {m.b_fv_attn});
        m.op_fv_gg = rw(b, RAD_OP(b, "gather_rows",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                             RAD_INT("n", q_dim), RAD_STR("dtype", g.dtype)),
                                  RAD_NOWEIGHTS),
                        {m.b_gate}, {m.b_fv_gate});
        m.op_fv_cx = cast_op(b, g.max_logit_rows, g.n_embd, g.dtype, g.dtype, m.b_fv_x, m.b_x);
        m.op_fv_ca = cast_op(b, g.max_logit_rows, q_dim,    g.dtype, g.dtype, m.b_fv_attn, m.b_attn);
        m.op_fv_cg = cast_op(b, g.max_logit_rows, q_dim,    g.dtype, g.dtype, m.b_fv_gate, m.b_gate);
        m.op_fv_ch = cast_op(b, g.max_logit_rows, g.n_embd, g.dtype, g.dtype, m.b_x, m.b_hout);
        if (!m.op_fv_gx || !m.op_fv_ga || !m.op_fv_gg ||
            !m.op_fv_cx || !m.op_fv_ca || !m.op_fv_cg || !m.op_fv_ch)
            return RAD_E_INVAL;
        m.fv_on = true;
    }

    /* Bounded leading-weight prefetch into the 64 MiB Infinity Cache beside TP decode collectives
     * for temporal-load weights (cub under default KTQI_PLAIN_DEC=1, non-KTQ BF16/i8, or mad when
     * KTQI_PLAIN_DEC=2 / RADIANCE_KTQ_PREFETCH_MAD=1; RADIANCE_KTQ_PREFETCH_KB=0 disables). */
    if (g.world > 1 && !ctx->weight_prefetch_off && rad_op_declared(b, "prefetch")) {
        int64_t pf_kb = 8192;
        if (const char* pfe = std::getenv("RADIANCE_KTQ_PREFETCH_KB")) {
            char* end = nullptr;
            const int64_t v = std::strtol(pfe, &end, 10);
            if (end != pfe && *end == '\0' && v >= 0 && v <= 65536) pf_kb = (int64_t)v;
        }
        const int64_t pf_cap = pf_kb << 10;
        const char* pde = std::getenv("KTQI_PLAIN_DEC");
        const int pmode = (pde && *pde) ? std::atoi(pde) : 0;
        const char* pfc = std::getenv("RADIANCE_KTQ_PREFETCH_CUB");
        const char* pfk = std::getenv("RADIANCE_KTQ_PREFETCH_KTQ");
        const char* pfm = std::getenv("RADIANCE_KTQ_PREFETCH_MAD");
        const bool force_ktq = pfk && (std::strcmp(pfk, "1") == 0 || std::strcmp(pfk, "on") == 0);
        const bool plain_cub = pf_cap > 0 &&
                               (pmode > 0 || force_ktq ||
                                (pfc && (std::strcmp(pfc, "1") == 0 || std::strcmp(pfc, "on") == 0)));
        const bool plain_mad = pf_cap > 0 &&
                               (pmode >= 2 || force_ktq ||
                                (pfm && (std::strcmp(pfm, "1") == 0 || std::strcmp(pfm, "on") == 0)));
        auto ktq_pf_w = [plain_cub, plain_mad](const KtqDenseWeight& w) -> rad_weight {
            if (w.is_ktqi)
                return (w.codebook == KTQI_CB_CUB ? plain_cub : plain_mad) ? w.w_codes : (rad_weight)0;
            return w.is_i8 ? w.w_i8 : w.w_bf16;
        };
        if (pf_cap > 0) {
            for (size_t li = 0; li < m.layers.size(); ++li) {
                Layer& lay = m.layers[li];
                lay.pf_gu_w = ktq_pf_w(lay.wgu);
                const int64_t gu_b = std::min<int64_t>(lay.wgu.codes_bytes, pf_cap);
                if (lay.pf_gu_w && gu_b >= 16)
                    lay.op_pf_gu = decl_prefetch(b, lay.pf_gu_w, gu_b);
                if (li + 1 < m.layers.size()) {
                    const Layer& nx = m.layers[li + 1];
                    lay.pf_next_w = ktq_pf_w(nx.wq);
                    const int64_t nx_b = std::min<int64_t>(nx.wq.codes_bytes, pf_cap);
                    if (lay.pf_next_w && nx_b >= 16)
                        lay.op_pf_next = decl_prefetch(b, lay.pf_next_w, nx_b);
                } else {
                    lay.pf_next_w = ktq_pf_w(m.wt_head);
                    const int64_t hd_b = std::min<int64_t>(m.wt_head.codes_bytes, pf_cap);
                    if (lay.pf_next_w && hd_b >= 16)
                        lay.op_pf_next = decl_prefetch(b, lay.pf_next_w, hd_b);
                }
            }
        }
    }

    /* 2-lane TP2/TP4 prefill overlap: default ON only on exact wire; default OFF on lossy
     * wht6/ti8 wires where 2-slice splits double trellis weight decodes and saturate 8-CU
     * wht6_lane. Keep the op graph invariant during shape_probe using the real step budget. */
    const int64_t real_tok = (ctx->shape_probe && slot >= 0 && slot < MAX_SLOTS && g_model[slot].g.max_tok > 0)
                                 ? g_model[slot].g.max_tok : g.max_tok;
    m.overlap = muse_env_on("RADIANCE_MUSE_PREFILL_PIPE", g.wire_exact != 0) && g.world > 1 &&
                real_tok >= 2 * kMusePipeMinSlice;
    for (const Layer& lay : m.layers)
        m.overlap = m.overlap && lay.op_ar && lay.op_far;
    if (m.overlap) {
        auto lane_ar = [&]() -> rad_op {
            const RadParam lp[] = {
                RAD_INT("world_size", g.world),
                RAD_RANGE("numel", std::min<int64_t>(kMusePipeMinSlice, g.max_tok) * g.n_embd,
                          std::max(real_tok, g.max_tok) * g.n_embd),
                RAD_STR("dtype", g.dtype),
                RAD_INT("exact", g.wire_exact),
                RAD_INT("min_bytes", g.wire_min_bytes),
                RAD_INT("overlap", 1),
            };
            const rad_op o = g.wire_exact
                ? rad_decl_op(b, "all_reduce", lp, (int)(sizeof lp / sizeof lp[0]), nullptr, 0)
                : rad_decl_op_optional(b, "all_reduce", lp, (int)(sizeof lp / sizeof lp[0]),
                                       nullptr, 0);
            if (!o || !rad_op_resolved(b, o)) return 0;
            return rw(b, o, {m.b_h}, {m.b_h});
        };
        bool lane_ok = true;
        for (Layer& lay : m.layers) {
            lay.op_ar_ov  = lane_ar();
            lay.op_far_ov = lane_ar();
            if (!lay.op_ar_ov || !lay.op_far_ov) lane_ok = false;
        }
        if (!lane_ok) {
            for (Layer& lay : m.layers) lay.op_ar_ov = lay.op_far_ov = 0;
            m.overlap = false;
        }
    }
    if (m.overlap) {
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_h));
        if (m.nt_prep.buf) RAD_ARCH_TRY(rad_buf_concurrent(b, m.nt_prep.buf));
    }
    /* Per-slice attention via kv_len_trim on 1-sequence steps so each Lane-1 all_reduce overlaps
     * an entire Attention or MLP block instead of only Slice B's o_proj / QKV. */
    if (m.overlap && muse_env_on("RADIANCE_MUSE_SLICE_ATTN", true)) {
        bool ok = !g.rope_mc && rad_op_declared(b, "kv_len_trim");
        for (const Layer& lay : m.layers)
            ok = ok && (lay.op_qkrk != 0 || lay.op_qkv_store != 0) && lay.op_attn != 0;
        const rad_kvgroup kvs[2] = { m.kv_win, m.kv_full };
        for (int k = 0; k < 2 && ok; ++k) {
            SliceTrim& t = m.trim[m.n_trim];
            t.kv = kvs[k];
            t.used = decl_b(b, nm.f("slice_used_%d", m.n_trim), RAD_I32, {g.max_seqs});
            ok = t.used && rad_buf_concurrent(b, t.used) == RAD_OK;
            t.op = ok ? rw(b, RAD_OP(b, "kv_len_trim",
                                     RAD_PARAMS(RAD_RANGE("trim", 1, g.max_tok),
                                                RAD_INT("max_seqs", g.max_seqs)),
                                     RAD_NOWEIGHTS),
                           {}, {t.used})
                      : 0;
            ok = ok && t.op;
            if (ok) ++m.n_trim;
        }
        m.slice_attn = ok && m.n_trim == 2;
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
        rad_buf logits_dst = m.b_logits;
        const int64_t logits_n = head_padded ? m.head_rows : head_vocab;
        if (head_padded) {
            m.b_logits_pad = decl_b(b, nm.f("logits_pad"), RAD_F32, {g.max_logit_rows, m.head_rows});
            if (!m.b_logits_pad) return RAD_E_INVAL;
            logits_dst = m.b_logits_pad;
        }
        m.op_logits = decl_ktq_proj(b, g.max_logit_rows, logits_n, g.n_embd, g.dtype,
                                    m.wt_head, m.b_hout, logits_dst, nullptr, 0, nullptr,
                                    m.softcap > 0.0f ? (double)m.softcap : 0.0);
        if (!m.op_logits) return RAD_E_INVAL;
        /* The head writes f32 logits, so ktqi_dense's epilogue can cap them in-register (v11). */
        m.head_softcap_fused = m.wt_head.is_ktqi && m.softcap > 0.0f && rad_op_resolved(b, m.op_logits);
        if (m.wt_head.replicated && m.wt_head.r16 && g.world > 1) {
            const int64_t V = head_padded ? m.head_rows : g.n_vocab_all;
            const int64_t span_n = V / g.world;
            if (V % (128 * g.world) == 0 && (span_n / 8) % 4 == 0) {
                const int64_t span_rows = std::min<int64_t>(g.max_logit_rows, KTQI_SPAN_MAX_ROWS);
                rad_buf bspan = decl_b(b, nm.f("logits_span"), RAD_F32, {span_rows, span_n});
                const rad_op os = bspan
                    ? decl_ktq_proj_span(b, span_rows, span_n, g.n_embd, m.wt_head,
                                         (int64_t)g.rank * span_n, V, m.b_hout, bspan,
                                         m.softcap > 0.0f ? (double)m.softcap : 0.0)
                    : 0;
                if (os && rad_op_resolved(b, os)) {
                    const rad_op og = rw(b, RAD_OP(b, "all_gather",
                                                   RAD_PARAMS(RAD_INT("world_size", g.world),
                                                              RAD_RANGE("numel", span_n,
                                                                        span_rows * span_n),
                                                              RAD_STR("dtype", "f32"),
                                                              RAD_INT("row", span_n / 8)),
                                                   RAD_NOWEIGHTS),
                                         {bspan}, {logits_dst});
                    if (og && rad_op_resolved(b, og)) {
                        m.b_logits_span    = bspan;
                        m.op_logits_span   = os;
                        m.op_logits_gather = og;
                        m.head_span_rows   = span_rows;
                    }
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

        /* Single-pass chained WMMA BF16 lm_head + fused in-register softcap (M <= 64). */
        const int64_t lcap_hi = std::min<int64_t>(g.max_logit_rows, kMuseLogitsCapMaxM);
        if (head_plain_bf16 && head_dt == RAD_BF16 && m.softcap > 0.0f && (g.n_embd % 16) == 0 &&
            lcap_hi > 0 && muse_env_on("RADIANCE_MUSE_FUSE_LOGITS_CAP", true) &&
            rad_op_declared(b, "muse_logits_gemm_softcap")) {
            const rad_op olc = RAD_OP_OPT(b, "muse_logits_gemm_softcap",
                                          RAD_PARAMS(RAD_RANGE("M", 1, lcap_hi),
                                                     RAD_INT("n_vocab", g.n_vocab),
                                                     RAD_INT("n_embd", g.n_embd),
                                                     RAD_F64("cap", (double)m.softcap),
                                                     RAD_STR("dtype", g.dtype)),
                                          RAD_WEIGHTS(m.w_lm_head));
            if (olc && rad_op_resolved(b, olc))
                m.op_logits_cap = rw(b, olc, {m.b_hout}, {m.b_logits});
        }
    }

    /* When softcap is active on a padded ktqi head, fuse the [head_col_off, head_col_off + head_vocab)
     * column slice directly into chained logit_softcap (both libr4d_museglimmer and libgeneric support
     * pitched x -> contiguous y in one vectorized pass), avoiding a separate cast_f32_f32 copy.
     * A fused ktqi head (head_softcap_fused) already caps in-register, so no separate pass is declared. */
    if (m.softcap > 0.0f && !m.head_softcap_fused) {
        const rad_buf cap_in = m.b_logits_pad ? m.b_logits_pad : m.b_logits;
        m.op_cap = rw(b, RAD_OP(b, "logit_softcap",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                           RAD_INT("n", head_vocab),
                                           RAD_F64("cap", (double)m.softcap),
                                           RAD_STR("dtype", "f32")),
                                RAD_NOWEIGHTS),
                      {cap_in}, {m.b_logits});
        if (m.op_cap) {
            m.cap_from_pad = (m.b_logits_pad != 0);
        } else {
            rad_note(b, "warning: no kernel serves logit_softcap; skipping %g * tanh(x / %g)",
                     (double)m.softcap, (double)m.softcap);
        }
    }
    if (m.b_logits_pad && !m.cap_from_pad) {
        m.op_logits_slice = cast_op(b, g.max_logit_rows, head_vocab, "f32", "f32",
                                    m.b_logits_pad, m.b_logits);
        if (!m.op_logits_slice) return RAD_E_INVAL;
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
        const int64_t draft_groups = (m.taps.n > 0)
            ? std::max<int64_t>(0, rad_meta_geti(meta, "draft.num_hidden_layers", 0)) : 0;
        RAD_ARCH_TRY(m.vit.declare(b, meta, ctx, nm, g.n_embd, (int)(g.n_layer + draft_groups)));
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
            if (ctx->draft_tree && ctx->draft_coupling)
                rad_note(b, "DFlash2: --draft-coupling samples a chain; the drafter proposes no tree");
            else if (tree_want && !tree_all)
                rad_note(b, "DFlash2 tree: no library serves tree attention for every layer here "
                            "(attn_paged_qrow_tree); the drafter proposes a chain");
            m.tree = tree_all;
            struct WireCtx { Model* m; bool head_is_ktqi; } wctx{ &m, head_is_ktqi };
            Dflash2MetaOpts o{};
            o.log_prefix           = "radiance: museglimmer_ktq";
            o.base_layer           = (int)g.n_layer;
            o.n_taps               = m.taps.n;
            o.prefetch             = muse_env_i64("RADIANCE_MUSE_DFLASH_PREFETCH", (int64_t)12 << 20);
            o.src_buf              = m.taps.src;
            o.tok_embd             = m.embed.is_bf16() ? m.embed.w_tok : 0;
            o.head_w               = head_is_ktqi ? 0 : m.w_lm_head;
            o.rerank_bf16          = true;
            o.kv_repl_ok           = true;
            /* Opt-in via RADIANCE_MUSE_DF2_REPL=1 (default off): replicate the drafter layers (and
             * their KV) on every rank instead of sharding heads/FFN. Confirmed in
             * arch/common/rad_arch.h drafter_geom(..., repl_layers=true): dg.n_head =
             * n_head_all (32), dg.n_head_kv = n_head_kv_all (8), dg.n_ff = n_ff_all
             * (19968), dg.kv_off = 0, no divisibility requirement (sharded path divides
             * by world instead). Per-layer weights declare RAD_SHARD_NONE with w_tp=1,
             * the two generic decl_all_reduce per layer (rad_block_dflash2_ktq.h:1377)
             * drop out, and fc is whole: fc_rows==0 (l.2408 guard !repl_layers) so the
             * gemm writes w.c directly instead of a cpart slice + all_gather cpart->c.
             * Prefetch is disabled (l.2236). Embedding / lm_head stay vocab-sharded
             * (dg.world is unchanged), so only the few drafter layers cost ~3x the
             * sharded VRAM per rank (~0.37 GiB/layer at Glimmer geometry, codes+scales)
             * and the KV pool holds all 8 KV heads per rank. Exact: every rank computes
             * the identical unsharded row. TP1 is always false; default 0 stays sharded. */
            o.repl_layers          = (g.world > 1) && muse_env_on("RADIANCE_MUSE_DF2_REPL", false);
            o.check_embd           = true;
            o.short_block          = true;
            o.short_half_on_tree16 = true;
            o.allow_escale         = true;
            o.allow_logits         = true;
            /* Share the target logits kernel only for an identical, unsharded BF16 head.
             * Leave quantized drafts and paths with a separate logit transform alone. */
            auto equal = rad_same_bf16_matrix;
            if (equal && !head_is_ktqi && m.w_lm_head && g.world == 1 && g.act_dtype == RAD_BF16 &&
                rad_meta_getf(meta, "draft.dflash_config.final_logit_softcapping", 0.0) == 0.0 &&
                equal(b, "output.weight", "dflash.draft_head.weight", g.n_vocab_all, g.n_embd)) {
                m.df2.w_thead = m.w_lm_head;
                rad_note(b, "DFlash2 shares the identical BF16 target head (F32 logits)");
            }
            o.allow_couple         = true;
            o.tree                 = &m.tree;
            o.on_wire_ctx          = &wctx;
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

    int64_t nfull = 0, nrope = 0, n_ag = 0, n_agr = 0, n_tr = 0, n_trr = 0, n_prep = 0;
    int64_t n_aqf16 = 0, n_arsr = 0;
    for (int64_t l = 0; l < g.n_layer; ++l) {
        const Layer& lay = m.layers[(size_t)l];
        nfull += full[(size_t)l];
        nrope += theta[(size_t)l] > 0.0f;
        if (lay.op_attn_gate) ++n_ag;
        if (lay.op_attn_gate_rot) ++n_agr;
        if (lay.op_attn_gate_tree) ++n_tr;
        if (lay.op_attn_gate_tree_rot) ++n_trr;
        if (lay.prep_attn.op) ++n_prep;
        if (lay.prep_ffn.op) ++n_prep;
        if (lay.aq_attn.op_f16 || lay.aq_ffn.op_f16 || lay.aq_down.op_f16 || lay.aq_o.op_f16) ++n_aqf16;
        if (lay.op_ar_sw_attn_ffn_rot) ++n_arsr;
        if (lay.op_ar_sw_ffn_next_rot) ++n_arsr;
    }
    rad_note(b, "museglimmer_ktq rank %d/%d: %lld layers (%lld full NoPE, %lld sliding window %lld "
                "RoPE theta %g), n_head=%lld n_head_kv=%lld head_dim=%lld n_ff=%lld "
                "[rope_tab=%d attn_gate=%lld(rot=%lld) tree=%d(%lld,rot=%lld) ar_sw_rot=%lld "
                "aq_f16=%lld fva3=%d pipe=%d lcap=%d nt_prep=%lld]",
             g.rank, g.world, (long long)g.n_layer, (long long)nfull,
             (long long)(g.n_layer - nfull), (long long)m.window, theta_rope,
             (long long)g.n_head, (long long)g.n_head_kv, (long long)g.head_dim,
             (long long)g.n_ff, m.op_rope_cs ? 1 : 0, (long long)n_ag, (long long)n_agr,
             m.tree ? 1 : 0, (long long)n_tr, (long long)n_trr, (long long)n_arsr,
             (long long)n_aqf16, m.fv_on ? 1 : 0, m.overlap ? 1 : 0,
             m.op_logits_cap ? 1 : 0, (long long)n_prep);

    return RAD_OK;
}

/* 2-lane TP prefill overlap: splits row-independent compute into slices A [0, cut) and B [cut, T)
 * so Lane-1 all_reduce on one slice overlaps Lane-0 o_proj / MLP / QKV GEMMs on the other slice.
 * Attention runs whole on all T rows (supports multi-seq and media batches without rewriting cu). */
static void trunk_overlap(RadCtx* c, const Model& m, const RadBatch* batch, int64_t cut,
                          bool stop_before_last) {
    const int64_t T = batch->n_tok;
    const int64_t E = m.g.n_embd, q_dim = m.g.q_dim(), kv_dim = m.g.kv_dim(), n_ff = m.g.n_ff;
    const int64_t a0 = 0, an = cut, b0 = cut, bn = T - cut;
    const size_t L_all = m.layers.size();
    const size_t L = (stop_before_last && L_all > 0) ? (L_all - 1) : L_all;
    if (L == 0) return;

    bool lanes_ok = true;
    auto reduce = [&](rad_op op, int64_t r0, int64_t n) {
        lanes_ok = lanes_ok && rad_lane_join(c, 0, 1) == RAD_OK && rad_lane(c, 1) == RAD_OK;
        RAD_ISSUE_N(c, op, n * E, brow_slice(m.b_h, r0, n, E), RAD_NONE);
        lanes_ok = rad_lane(c, 0) == RAD_OK && lanes_ok;
    };
    auto join_back = [&]() {
        lanes_ok = rad_lane_join(c, 1, 0) == RAD_OK && lanes_ok;
    };

    auto run_attn_in = [&](size_t li, int64_t r0, int64_t n, const KtqAq* aqa,
                           const KtqNtPrep* prepa, bool h_ready) {
        const Layer& l = m.layers[li];
        if (!aqa && !prepa && !h_ready) {
            aqa = l.aq_attn.issue_rows(c, r0, n);
            if (!aqa) {
                prepa = l.prep_attn.issue_rows(c, r0, n);
                if (!prepa) {
                    RAD_ISSUE_N(c, l.op_norm, n, brow_slice(m.b_x, r0, n, E), RAD_W(l.w_norm),
                                brow_slice(m.b_h, r0, n, E));
                }
            }
        } else if (!aqa && !prepa && h_ready) {
            prepa = l.prep_attn.issue_plain_rows(c, r0, n);
        }
        l.i8_attn.issue_rows(c, r0, n);
        issue_ktq_proj_rows(c, l.op_q,    n, r0, l.wq,    m.b_h, E, m.b_q,    q_dim,  aqa, -1, prepa);
        issue_ktq_proj_rows(c, l.op_gate, n, r0, l.wgate, m.b_h, E, m.b_gate, q_dim,  aqa, -1, prepa);
        issue_ktq_proj_rows(c, l.op_k,    n, r0, l.wk,    m.b_h, E, m.b_k,    kv_dim, aqa, -1, prepa);
        issue_ktq_proj_rows(c, l.op_v,    n, r0, l.wv,    m.b_h, E, m.b_v,    kv_dim, aqa, -1, prepa);
    };

    auto run_attend_whole = [&](size_t li) {
        const Layer& l = m.layers[li];
        const rad_kvgroup kg = l.full ? m.kv_full : m.kv_win;
        const RadKVGroupBatch* kvb = kv_batch(batch, kg);
        const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
        const int32_t* table = kvb ? kvb->block_table  : nullptr;
        const int32_t* used  = kvb ? kvb->seqused      : nullptr;
        if (l.op_qkrk) {
            RAD_ISSUE_N(c, l.op_qkrk, T,
                        brows(m.b_q, T), brows(m.b_k, T), brows(m.b_v, T),
                        l.rope ? rope_posmc(m.g, batch, T) : RAD_NONE,
                        praw(slot, RAD_I32, T), kv_cache(kg, (int)li),
                        (l.rope && m.op_rope_cs) ? brows(m.b_rope_cs, T) : RAD_NONE);
        } else if (l.op_qkv_store) {
            RAD_ISSUE_N(c, l.op_qkv_store, T,
                        brows(m.b_q, T), brows(m.b_k, T), brows(m.b_v, T),
                        l.rope ? rope_posmc(m.g, batch, T) : RAD_NONE,
                        RAD_NONE, RAD_NONE,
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
    };

    auto run_attend_rows = [&](size_t li, int64_t r0, int64_t n, RadOperand used_op) {
        const Layer& l = m.layers[li];
        const rad_kvgroup kg = l.full ? m.kv_full : m.kv_win;
        const RadKVGroupBatch* kvb = kv_batch(batch, kg);
        const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
        const int32_t* table = kvb ? kvb->block_table  : nullptr;
        if (l.op_qkrk) {
            RAD_ISSUE_N(c, l.op_qkrk, n,
                        brow_slice(m.b_q, r0, n, q_dim),
                        brow_slice(m.b_k, r0, n, kv_dim),
                        brow_slice(m.b_v, r0, n, kv_dim),
                        l.rope ? praw(batch->positions ? batch->positions + r0 : nullptr, RAD_I32, n)
                               : RAD_NONE,
                        praw(slot ? slot + r0 : nullptr, RAD_I32, n),
                        kv_cache(kg, (int)li),
                        (l.rope && m.op_rope_cs) ? brow_slice(m.b_rope_cs, r0, n, m.g.head_dim)
                                                 : RAD_NONE);
        } else {
            RAD_ISSUE_N(c, l.op_qkv_store, n,
                        brow_slice(m.b_q, r0, n, q_dim),
                        brow_slice(m.b_k, r0, n, kv_dim),
                        brow_slice(m.b_v, r0, n, kv_dim),
                        l.rope ? praw(batch->positions ? batch->positions + r0 : nullptr, RAD_I32, n)
                               : RAD_NONE,
                        RAD_NONE, RAD_NONE,
                        praw(slot ? slot + r0 : nullptr, RAD_I32, n),
                        kv_cache(kg, (int)li));
        }
        RAD_ISSUE_N(c, l.op_attn, n,
                    brow_slice(m.b_q, r0, n, q_dim), kv_cache(kg, (int)li),
                    praw2(table, RAD_I32, 1, kvb ? kvb->block_table_pitch : 0),
                    used_op, RAD_NONE, RAD_NONE, RAD_NONE,
                    brow_slice(m.b_attn, r0, n, q_dim));
    };

    auto run_o_slice = [&](size_t li, int64_t r0, int64_t n) {
        const Layer& l = m.layers[li];
        const KtqAq* aqo = l.aq_o.issue_rows(c, r0, n);
        if (!aqo) {
            if (l.op_sigmul) {
                RAD_ISSUE_N(c, l.op_sigmul, n,
                            brow_slice(m.b_attn, r0, n, q_dim),
                            brow_slice(m.b_gate, r0, n, q_dim),
                            brow_slice(m.b_attn, r0, n, q_dim));
            } else if (l.op_act_mul) {
                RAD_ISSUE_N(c, l.op_act_mul, n,
                            brow_slice(m.b_gate, r0, n, q_dim),
                            brow_slice(m.b_attn, r0, n, q_dim),
                            brow_slice(m.b_attn, r0, n, q_dim));
            } else {
                RAD_ISSUE_N(c, l.op_sig, n * m.g.n_head,
                            brow_slice(m.b_gate, r0, n, q_dim),
                            brow_slice(m.b_gate, r0, n, q_dim));
                RAD_ISSUE_N(c, l.op_mul, n,
                            brow_slice(m.b_attn, r0, n, q_dim),
                            brow_slice(m.b_gate, r0, n, q_dim),
                            brow_slice(m.b_attn, r0, n, q_dim));
            }
            l.i8_o.issue_rows(c, r0, n);
        }
        issue_ktq_proj_rows(c, l.op_o, n, r0, l.wo, m.b_attn, q_dim, m.b_h, E, aqo);
    };

    auto run_mlp_slice = [&](size_t li, int64_t r0, int64_t n) {
        const Layer& l = m.layers[li];
        const KtqAq*     aqf   = nullptr;
        const KtqNtPrep* prepf = nullptr;
        if (l.op_sw_attn_ffn_rot && l.aq_ffn.f16_buf_at(n)) {
            RAD_ISSUE_N(c, l.op_sw_attn_ffn_rot, n, brow_slice(m.b_x, r0, n, E),
                        brow_slice(m.b_h, r0, n, E), RAD_W(l.w_post), RAD_W(l.w_fnorm),
                        RAD_W(l.aq_ffn.s[0]), RAD_W(l.aq_ffn.s[1]),
                        RAD_W(l.aq_ffn.s[2]), RAD_W(l.aq_ffn.s[3]),
                        brows(m.aq.buf_f16, n), RAD_NONE);
            aqf = &l.aq_ffn;
        } else {
            aqf = l.aq_ffn.issue_sandwich_rows(c, r0, n);
            if (!aqf) prepf = l.prep_ffn.issue_sandwich_rows(c, r0, n);
        }
        if (!aqf && !prepf) {
            if (l.op_sw_attn_ffn && !l.aq_ffn.takes(n) && !l.prep_ffn.sandwich_at(n)) {
                RAD_ISSUE_N(c, l.op_sw_attn_ffn, n, brow_slice(m.b_x, r0, n, E),
                            brow_slice(m.b_h, r0, n, E), RAD_W(l.w_post), RAD_W(l.w_fnorm),
                            brow_slice(m.b_h, r0, n, E));
                prepf = l.prep_ffn.issue_plain_rows(c, r0, n);
            } else {
                if (l.op_post_add) {
                    RAD_ISSUE_N(c, l.op_post_add, n, brow_slice(m.b_x, r0, n, E),
                                brow_slice(m.b_h, r0, n, E), RAD_W(l.w_post));
                } else {
                    RAD_ISSUE_N(c, l.op_post, n, brow_slice(m.b_h, r0, n, E), RAD_W(l.w_post),
                                brow_slice(m.b_h, r0, n, E));
                    RAD_ISSUE_N(c, l.op_add, n, brow_slice(m.b_x, r0, n, E),
                                brow_slice(m.b_h, r0, n, E), brow_slice(m.b_x, r0, n, E));
                }
                prepf = l.prep_ffn.issue_rows(c, r0, n);
                if (!prepf) {
                    RAD_ISSUE_N(c, l.op_fnorm, n, brow_slice(m.b_x, r0, n, E), RAD_W(l.w_fnorm),
                                brow_slice(m.b_h, r0, n, E));
                }
            }
            if (!prepf) l.i8_ffn.issue_rows(c, r0, n);
        }
        issue_ktq_proj_rows(c, l.op_gu, n, r0, l.wgu, m.b_h, E, m.b_gu, 2 * n_ff, aqf, -1, prepf);
        const KtqAq* aqd = l.aq_down.issue_rows(c, r0, n);
        if (!aqd) {
            RAD_ISSUE_N(c, l.op_act, n, brow_slice(m.b_gu, r0, n, 2 * n_ff),
                        brow_slice(m.b_ffn, r0, n, n_ff));
            l.i8_down.issue_rows(c, r0, n);
        }
        issue_ktq_proj_rows(c, l.op_down, n, r0, l.wdown, m.b_ffn, n_ff, m.b_h, E, aqd);
    };

    auto join_ff = [&](size_t li, int64_t r0, int64_t n, bool fuse_next,
                       const KtqNtPrep*& prep_next_out, bool& h_ready_out) -> const KtqAq* {
        const Layer& l = m.layers[li];
        const KtqAq* aq_next = nullptr;
        prep_next_out = nullptr;
        h_ready_out = false;
        if (fuse_next && li + 1 < L_all) {
            const Layer& nx = m.layers[li + 1];
            if (l.op_sw_ffn_next_rot && nx.aq_attn.f16_buf_at(n)) {
                RAD_ISSUE_N(c, l.op_sw_ffn_next_rot, n, brow_slice(m.b_x, r0, n, E),
                            brow_slice(m.b_h, r0, n, E), RAD_W(l.w_fpost), RAD_W(nx.w_norm),
                            RAD_W(nx.aq_attn.s[0]), RAD_W(nx.aq_attn.s[1]),
                            RAD_W(nx.aq_attn.s[2]), RAD_W(nx.aq_attn.s[3]),
                            brows(m.aq.buf_f16, n),
                            nx.attn_has_bf16 ? brow_slice(m.b_h, r0, n, E) : RAD_NONE);
                aq_next = &nx.aq_attn;
                h_ready_out = nx.attn_has_bf16;
            } else {
                aq_next = nx.aq_attn.issue_sandwich_rows(c, r0, n);
                if (aq_next) {
                    h_ready_out = (nx.aq_attn.h != 0);
                } else {
                    prep_next_out = nx.prep_attn.issue_sandwich_rows(c, r0, n);
                    if (prep_next_out) h_ready_out = (nx.prep_attn.sw_h != 0);
                }
            }
            if (!aq_next && !prep_next_out) {
                if (l.op_sw_ffn_next && !nx.aq_attn.takes(n) && !nx.prep_attn.sandwich_at(n)) {
                    RAD_ISSUE_N(c, l.op_sw_ffn_next, n, brow_slice(m.b_x, r0, n, E),
                                brow_slice(m.b_h, r0, n, E), RAD_W(l.w_fpost), RAD_W(nx.w_norm),
                                brow_slice(m.b_h, r0, n, E));
                    h_ready_out = true;
                } else if (l.op_fpost_add) {
                    RAD_ISSUE_N(c, l.op_fpost_add, n, brow_slice(m.b_x, r0, n, E),
                                brow_slice(m.b_h, r0, n, E), RAD_W(l.w_fpost));
                } else {
                    RAD_ISSUE_N(c, l.op_fpost, n, brow_slice(m.b_h, r0, n, E), RAD_W(l.w_fpost),
                                brow_slice(m.b_h, r0, n, E));
                    RAD_ISSUE_N(c, l.op_fadd, n, brow_slice(m.b_x, r0, n, E),
                                brow_slice(m.b_h, r0, n, E), brow_slice(m.b_x, r0, n, E));
                }
            }
        } else {
            if (l.op_fpost_add) {
                RAD_ISSUE_N(c, l.op_fpost_add, n, brow_slice(m.b_x, r0, n, E),
                            brow_slice(m.b_h, r0, n, E), RAD_W(l.w_fpost));
            } else {
                RAD_ISSUE_N(c, l.op_fpost, n, brow_slice(m.b_h, r0, n, E), RAD_W(l.w_fpost),
                            brow_slice(m.b_h, r0, n, E));
                RAD_ISSUE_N(c, l.op_fadd, n, brow_slice(m.b_x, r0, n, E),
                            brow_slice(m.b_h, r0, n, E), brow_slice(m.b_x, r0, n, E));
            }
        }
        if (m.taps.op) {
            for (int t = 0; t < m.taps.n; ++t) {
                if (m.taps.layer[t] == (int)li)
                    RAD_ISSUE_N(c, m.taps.op, n, brow_slice(m.b_x, r0, n, E),
                                bcol_at(m.taps.src, r0, (int64_t)m.taps.n * E,
                                        (int64_t)t * E, E, n));
            }
        }
        return aq_next;
    };

    if (m.slice_attn && batch->n_seq == 1) {
        auto used_of = [&](rad_kvgroup kg, bool slice_a) -> RadOperand {
            if (slice_a) {
                for (int i = 0; i < m.n_trim; ++i)
                    if (m.trim[i].kv == kg) return brows(m.trim[i].used, 1);
            }
            const RadKVGroupBatch* kvb = kv_batch(batch, kg);
            return praw(kvb ? kvb->seqused : nullptr, RAD_I32, 1);
        };
        for (int i = 0; i < m.n_trim; ++i) {
            const RadKVGroupBatch* kvb = kv_batch(batch, m.trim[i].kv);
            RAD_ISSUE_N(c, m.trim[i].op, bn,
                        praw(kvb ? kvb->seqused : nullptr, RAD_I32, 1),
                        praw(batch->positions ? batch->positions + b0 : nullptr, RAD_I32, bn),
                        brows(m.trim[i].used, 1));
        }
        for (size_t li = 0; li < L; ++li) {
            const Layer& l = m.layers[li];
            const rad_kvgroup kg = l.full ? m.kv_full : m.kv_win;
            const rad_op ar_att = l.op_ar_ov ? l.op_ar_ov : l.op_ar;
            const rad_op ar_ff  = l.op_far_ov ? l.op_far_ov : l.op_far;
            bool hr_a = false, hr_b = false;
            const KtqNtPrep* prep_a = nullptr;
            const KtqNtPrep* prep_b = nullptr;
            const KtqAq* aq_a = li > 0 ? join_ff(li - 1, a0, an, true, prep_a, hr_a) : nullptr;
            run_attn_in(li, a0, an, aq_a, prep_a, hr_a);
            run_attend_rows(li, a0, an, used_of(kg, true));
            run_o_slice(li, a0, an);
            if (li > 0) join_back();               /* previous layer FFN AR, slice B */
            reduce(ar_att, a0, an);
            const KtqAq* aq_b = li > 0 ? join_ff(li - 1, b0, bn, true, prep_b, hr_b) : nullptr;
            run_attn_in(li, b0, bn, aq_b, prep_b, hr_b);
            run_attend_rows(li, b0, bn, used_of(kg, false));
            run_o_slice(li, b0, bn);
            join_back();                           /* attention AR, slice A */
            reduce(ar_att, b0, bn);
            run_mlp_slice(li, a0, an);
            join_back();                           /* attention AR, slice B */
            reduce(ar_ff, a0, an);
            run_mlp_slice(li, b0, bn);
            join_back();                           /* FFN AR, slice A */
            reduce(ar_ff, b0, bn);
        }
        bool dummy_hr = false;
        const KtqNtPrep* dummy_prep = nullptr;
        join_ff(L - 1, a0, an, false, dummy_prep, dummy_hr);
        join_back();                               /* last layer FFN AR, slice B */
        join_ff(L - 1, b0, bn, false, dummy_prep, dummy_hr);
        if (!lanes_ok)
            rad_step_fail(c, "museglimmer_ktq: prefill overlap failed to synchronize second lane");
        return;
    }

    for (size_t li = 0; li < L; ++li) {
        const Layer& l = m.layers[li];
        const rad_op ar_att = l.op_ar_ov ? l.op_ar_ov : l.op_ar;
        const rad_op ar_ff  = l.op_far_ov ? l.op_far_ov : l.op_far;
        if (li == 0) {
            run_attn_in(0, a0, an, nullptr, nullptr, false);
            run_attn_in(0, b0, bn, nullptr, nullptr, false);
        } else {
            bool hr_a = false, hr_b = false;
            const KtqNtPrep* prep_a = nullptr;
            const KtqNtPrep* prep_b = nullptr;
            const KtqAq* aq_a = join_ff(li - 1, a0, an, true, prep_a, hr_a);
            run_attn_in(li, a0, an, aq_a, prep_a, hr_a);
            join_back();                       /* previous layer FFN AR, slice B */
            const KtqAq* aq_b = join_ff(li - 1, b0, bn, true, prep_b, hr_b);
            run_attn_in(li, b0, bn, aq_b, prep_b, hr_b);
        }
        run_attend_whole(li);
        run_o_slice(li, a0, an);
        reduce(ar_att, a0, an);
        run_o_slice(li, b0, bn);
        join_back();                           /* attention AR, slice A */
        reduce(ar_att, b0, bn);
        run_mlp_slice(li, a0, an);
        join_back();                           /* attention AR, slice B */
        reduce(ar_ff, a0, an);
        run_mlp_slice(li, b0, bn);
        join_back();                           /* FFN AR, slice A */
        reduce(ar_ff, b0, bn);
    }

    bool dummy_hr = false;
    const KtqNtPrep* dummy_prep = nullptr;
    join_ff(L - 1, a0, an, false, dummy_prep, dummy_hr);
    join_back();                               /* last layer FFN AR, slice B */
    join_ff(L - 1, b0, bn, false, dummy_prep, dummy_hr);
    if (!lanes_ok)
        rad_step_fail(c, "museglimmer_ktq: prefill overlap failed to synchronize second lane");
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
    if (m.op_rope_cs)
        RAD_ISSUE_N(c, m.op_rope_cs, T, rope_posmc(m.g, batch, T), brows(m.b_rope_cs, T));

    const bool fv_kv   = m.fv_kv_only && batch->n_out == 0 && T > 0;
    const bool fv_rows = m.fv_on && batch->n_out > 0 && batch->n_out < T &&
                         batch->n_out <= m.g.max_logit_rows && batch->out_ids != nullptr &&
                         !batch->spec_parent;
    const bool fv      = fv_kv || fv_rows;

    const int64_t cut = (m.overlap && !batch->spec_parent && T >= 2 * kMusePipeMinSlice)
                            ? ((T / 2) / 128 * 128) : 0;
    const bool use_overlap = cut >= kMusePipeMinSlice && (T - cut) >= kMusePipeMinSlice;

    size_t li_start = 0;
    if (use_overlap) {
        trunk_overlap(c, m, batch, cut, fv);
        li_start = (fv && !m.layers.empty()) ? (m.layers.size() - 1) : m.layers.size();
    }

    const KtqAq*     next_aq_attn   = nullptr;
    const KtqNtPrep* next_prep_attn = nullptr;
    bool             next_h_ready   = false;
    bool             hout_ready     = false;

    for (size_t li = li_start; li < m.layers.size(); ++li) {
        const Layer& l = m.layers[li];
        const bool is_last = (li + 1 == m.layers.size());
        const rad_kvgroup kg = l.full ? m.kv_full : m.kv_win;
        const RadKVGroupBatch* kvb = kv_batch(batch, kg);
        const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
        const int32_t* table = kvb ? kvb->block_table  : nullptr;
        const int32_t* used  = kvb ? kvb->seqused      : nullptr;

        /* Attention input projections (carried from previous layer's sandwich junction or issued). */
        const KtqAq*     aqa     = next_aq_attn;
        const KtqNtPrep* prepa   = next_prep_attn;
        const bool       h_ready = next_h_ready;
        next_aq_attn   = nullptr;
        next_prep_attn = nullptr;
        next_h_ready   = false;
        const bool need_attn_prep = !(fv_kv && is_last) ||
                                    l.prep_attn.serves(&l.wk) || l.prep_attn.serves(&l.wv);
        if (!aqa && !prepa && !h_ready) {
            aqa = l.aq_attn.issue(c, T);
            if (!aqa) {
                if (need_attn_prep) prepa = l.prep_attn.issue(c, T);
                if (!prepa) {
                    RAD_ISSUE(c, l.op_norm, brows(m.b_x, T), RAD_W(l.w_norm), brows(m.b_h, T));
                }
            }
        } else if (!aqa && !prepa && h_ready && need_attn_prep) {
            prepa = l.prep_attn.issue_plain(c, T);
        }
        l.i8_attn.issue(c, T);
        /* FV-A3 mid-chunk prefill: last layer only populates its KV cache and exits. */
        if (fv_kv && is_last) {
            issue_ktq_proj(c, l.op_k, T, l.wk, m.b_h, m.b_k, aqa, prepa);
            issue_ktq_proj(c, l.op_v, T, l.wv, m.b_h, m.b_v, aqa, prepa);
            RAD_ISSUE_N(c, l.op_kn, T * m.g.n_head_kv, brows(m.b_k, T), RAD_NONE, brows(m.b_k, T));
            if (l.rope) RAD_ISSUE(c, l.op_rk, brows(m.b_k, T), rope_posmc(m.g, batch, T));
            RAD_ISSUE(c, l.op_kv, brows(m.b_k, T), brows(m.b_v, T), praw(slot, RAD_I32, T),
                      kv_cache(kg, (int)li));
            return;
        }

        issue_ktq_proj(c, l.op_q,    T, l.wq,    m.b_h, m.b_q,    aqa, prepa);
        issue_ktq_proj(c, l.op_gate, T, l.wgate, m.b_h, m.b_gate, aqa, prepa);
        issue_ktq_proj(c, l.op_k,    T, l.wk,    m.b_h, m.b_k,    aqa, prepa);
        issue_ktq_proj(c, l.op_v,    T, l.wv,    m.b_h, m.b_v,    aqa, prepa);

        if (l.op_qkrk) {
            RAD_ISSUE_N(c, l.op_qkrk, T,
                        brows(m.b_q, T), brows(m.b_k, T), brows(m.b_v, T),
                        l.rope ? rope_posmc(m.g, batch, T) : RAD_NONE,
                        praw(slot, RAD_I32, T), kv_cache(kg, (int)li),
                        (l.rope && m.op_rope_cs) ? brows(m.b_rope_cs, T) : RAD_NONE);
        } else if (l.op_qkv_store) {
            RAD_ISSUE_N(c, l.op_qkv_store, T,
                        brows(m.b_q, T), brows(m.b_k, T), brows(m.b_v, T),
                        l.rope ? rope_posmc(m.g, batch, T) : RAD_NONE,
                        RAD_NONE, RAD_NONE,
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

        const bool fv_last_rows = fv_rows && is_last;
        const bool tree_step    = m.tree && l.op_attn_tree && batch->spec_parent &&
                                  batch->draft_pass == 0 && batch->n_seq_decode > 0;
        /* Keep muse_attn_paged_gate[_rot] active for q_len <= 64: never let form="f16" aq_o
         * disable gated attention fusion (only int8/xb aq_o paths require separate attention). */
        const bool can_gate_rot = !fv_last_rows && l.aq_o.f16_buf_at(T);
        const bool aq_o_wants_int8_or_xb = l.aq_o.op != 0 && !l.aq_o.f16_at(T) && l.aq_o.takes(T);
        const bool can_fuse_gate = !fv_last_rows && !aq_o_wants_int8_or_xb;
        bool       gate_done     = false;
        bool       gate_rot_done = false;

        if (tree_step) {
            const int64_t Td = batch->n_tok_decode, Sd = batch->n_seq_decode;
            if (Sd < batch->n_seq) {
                /* Mixed batch (Sd < n_seq): deliberately NOT gate-fused here. The decode
                 * slice is the row prefix brows(..., Td), but the downstream gate epilogue
                 * is a whole-R flag (gate_done/gate_rot_done): a gate_tree launch on Td
                 * alone would double-sigmoid the prefix (if gate_done stayed false) or
                 * leave the suffix ungated (if set true), and gate_rot would write only
                 * the prefix of aq_f16. Plain op_attn (T) + op_attn_tree (Td) + whole-R
                 * sigmul stays exact; fuse only when Sd == n_seq (branches below). */
                RAD_ISSUE_N(c, l.op_attn, batch->max_q_len,
                            brows(m.b_q, T), kv_cache(kg, (int)li),
                            praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                            praw(used, RAD_I32, batch->n_seq),
                            RAD_NONE, RAD_NONE,
                            praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                            brows(m.b_attn, T));
                RAD_ISSUE_N(c, l.op_attn_tree, batch->max_q_len_decode,
                            brows(m.b_q, Td), kv_cache(kg, (int)li),
                            praw2(table, RAD_I32, Sd, kvb ? kvb->block_table_pitch : 0),
                            praw(used, RAD_I32, Sd),
                            RAD_NONE, RAD_NONE,
                            praw(batch->cu_seqlens, RAD_I32, Sd + 1),
                            brows(m.b_attn, Td), praw(batch->spec_parent, RAD_I32, Td));
            } else if (l.op_attn_gate_tree_rot && can_gate_rot && Td == T &&
                       batch->max_q_len_decode <= m.tree_hi) {
                RAD_ISSUE_N(c, l.op_attn_gate_tree_rot, batch->max_q_len_decode,
                            brows(m.b_q, Td), kv_cache(kg, (int)li),
                            praw2(table, RAD_I32, Sd, kvb ? kvb->block_table_pitch : 0),
                            praw(used, RAD_I32, Sd),
                            RAD_NONE, RAD_NONE,
                            praw(batch->cu_seqlens, RAD_I32, Sd + 1),
                            brows(m.b_gate, Td), brows(m.aq.buf_f16, Td),
                            praw(batch->spec_parent, RAD_I32, Td), RAD_W(l.wo.w_suh));
                gate_done = true;
                gate_rot_done = true;
            } else if (l.op_attn_gate_tree && can_fuse_gate &&
                       batch->max_q_len_decode <= m.tree_hi) {
                RAD_ISSUE_N(c, l.op_attn_gate_tree, batch->max_q_len_decode,
                            brows(m.b_q, Td), kv_cache(kg, (int)li),
                            praw2(table, RAD_I32, Sd, kvb ? kvb->block_table_pitch : 0),
                            praw(used, RAD_I32, Sd),
                            RAD_NONE, RAD_NONE,
                            praw(batch->cu_seqlens, RAD_I32, Sd + 1),
                            brows(m.b_gate, Td), brows(m.b_attn, Td),
                            praw(batch->spec_parent, RAD_I32, Td));
                gate_done = true;
            } else {
                RAD_ISSUE_N(c, l.op_attn_tree, batch->max_q_len_decode,
                            brows(m.b_q, Td), kv_cache(kg, (int)li),
                            praw2(table, RAD_I32, Sd, kvb ? kvb->block_table_pitch : 0),
                            praw(used, RAD_I32, Sd),
                            RAD_NONE, RAD_NONE,
                            praw(batch->cu_seqlens, RAD_I32, Sd + 1),
                            brows(m.b_attn, Td), praw(batch->spec_parent, RAD_I32, Td));
            }
        } else if (l.op_attn_gate_rot && can_gate_rot && batch->max_q_len <= kMuseAttnGateMaxQ &&
                   batch->max_q_len <= l.aq_o.f16_max_rows) {
            RAD_ISSUE_N(c, l.op_attn_gate_rot, batch->max_q_len,
                        brows(m.b_q, T), kv_cache(kg, (int)li),
                        praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                        praw(used, RAD_I32, batch->n_seq),
                        RAD_NONE, RAD_NONE,
                        praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                        brows(m.b_gate, T), brows(m.aq.buf_f16, T), RAD_W(l.wo.w_suh));
            gate_done = true;
            gate_rot_done = true;
        } else if (l.op_attn_gate && can_fuse_gate) {
            RAD_ISSUE_N(c, l.op_attn_gate, batch->max_q_len,
                        brows(m.b_q, T), kv_cache(kg, (int)li),
                        praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                        praw(used, RAD_I32, batch->n_seq),
                        RAD_NONE, RAD_NONE,
                        praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                        brows(m.b_gate, T), brows(m.b_attn, T));
            gate_done = true;
        } else {
            RAD_ISSUE_N(c, l.op_attn, batch->max_q_len,
                        brows(m.b_q, T), kv_cache(kg, (int)li),
                        praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                        praw(used, RAD_I32, batch->n_seq),
                        RAD_NONE, RAD_NONE,
                        praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                        brows(m.b_attn, T));
        }

        int64_t R = T;
        if (fv_last_rows) {
            R = batch->n_out;
            RAD_ISSUE_N(c, m.op_fv_gx, R, brows(m.b_x, T), praw(batch->out_ids, RAD_I32, R),
                        brows(m.b_fv_x, R));
            RAD_ISSUE_N(c, m.op_fv_ga, R, brows(m.b_attn, T), praw(batch->out_ids, RAD_I32, R),
                        brows(m.b_fv_attn, R));
            RAD_ISSUE_N(c, m.op_fv_gg, R, brows(m.b_gate, T), praw(batch->out_ids, RAD_I32, R),
                        brows(m.b_fv_gate, R));
            RAD_ISSUE_N(c, m.op_fv_cx, R, brows(m.b_fv_x, R), brows(m.b_x, R));
            RAD_ISSUE_N(c, m.op_fv_ca, R, brows(m.b_fv_attn, R), brows(m.b_attn, R));
            RAD_ISSUE_N(c, m.op_fv_cg, R, brows(m.b_fv_gate, R), brows(m.b_gate, R));
        }

        /* Gated attention output: folded into attention (with or without FWHT128 rotation), or
         * KtqAq / sigmul on prefill. When gate_rot_done, pass b_gate as operand 0 (only its [R, K]
         * shape is read; b_attn was not written) and m.aq.buf_f16 as KTQI_OPD_AQ. */
        if (gate_rot_done) {
            RAD_ISSUE_N(c, l.op_o, R, brows(m.b_gate, R),
                        RAD_W(l.wo.w_codes), RAD_W(l.wo.w_suh), RAD_W(l.wo.w_svh),
                        l.wo.w_suh1 ? RAD_W(l.wo.w_suh1) : RAD_NONE,
                        brows(m.b_h, R), brows(m.aq.buf_f16, R));
        } else {
            const KtqAq* aqo = nullptr;
            if (!gate_done) {
                aqo = l.aq_o.issue(c, R);
                if (!aqo) {
                    if (l.op_sigmul) {
                        RAD_ISSUE_N(c, l.op_sigmul, R,
                                    brows(m.b_attn, R), brows(m.b_gate, R), brows(m.b_attn, R));
                    } else if (l.op_act_mul) {
                        RAD_ISSUE_N(c, l.op_act_mul, R,
                                    brows(m.b_gate, R), brows(m.b_attn, R), brows(m.b_attn, R));
                    } else {
                        RAD_ISSUE_N(c, l.op_sig, R * m.g.n_head, brows(m.b_gate, R), brows(m.b_gate, R));
                        RAD_ISSUE_N(c, l.op_mul, R, brows(m.b_attn, R), brows(m.b_gate, R),
                                    brows(m.b_attn, R));
                    }
                    l.i8_o.issue(c, R);
                }
            } else {
                l.i8_o.issue(c, R);
            }
            issue_ktq_proj(c, l.op_o, R, l.wo, m.b_attn, m.b_h, aqo);
        }
        if (batch->phase == RAD_PHASE_DECODE && m.g.world > 1)
            prefetch_beside(c, l.op_pf_gu, l.pf_gu_w, R);

        /* Attention -> FFN sandwich junction (AR + post_norm(1e-8) + add + ffn_norm(1e-5)). */
        const KtqAq*     aqf   = nullptr;
        const KtqNtPrep* prepf = nullptr;
        if (m.g.world == 1) {
            if (l.op_sw_attn_ffn_rot && l.aq_ffn.f16_buf_at(R)) {
                RAD_ISSUE_N(c, l.op_sw_attn_ffn_rot, R, brows(m.b_x, R), brows(m.b_h, R),
                            RAD_W(l.w_post), RAD_W(l.w_fnorm),
                            RAD_W(l.aq_ffn.s[0]), RAD_W(l.aq_ffn.s[1]),
                            RAD_W(l.aq_ffn.s[2]), RAD_W(l.aq_ffn.s[3]),
                            brows(m.aq.buf_f16, R), RAD_NONE);
                aqf = &l.aq_ffn;
            } else {
                aqf = l.aq_ffn.issue_sandwich(c, R);
                if (!aqf) prepf = l.prep_ffn.issue_sandwich(c, R);
            }
            if (!aqf && !prepf) {
                if (l.op_sw_attn_ffn && !l.aq_ffn.takes(R) && !l.prep_ffn.sandwich_at(R)) {
                    RAD_ISSUE_N(c, l.op_sw_attn_ffn, R, brows(m.b_x, R), brows(m.b_h, R),
                                RAD_W(l.w_post), RAD_W(l.w_fnorm), brows(m.b_h, R));
                    prepf = l.prep_ffn.issue_plain(c, R);
                } else {
                    if (l.op_post_add) {
                        RAD_ISSUE_N(c, l.op_post_add, R, brows(m.b_x, R), brows(m.b_h, R),
                                    RAD_W(l.w_post));
                    } else {
                        RAD_ISSUE_N(c, l.op_post, R, brows(m.b_h, R), RAD_W(l.w_post),
                                    brows(m.b_h, R));
                        RAD_ISSUE_N(c, l.op_add, R, brows(m.b_x, R), brows(m.b_h, R),
                                    brows(m.b_x, R));
                    }
                    prepf = l.prep_ffn.issue(c, R);
                    if (!prepf) {
                        RAD_ISSUE_N(c, l.op_fnorm, R, brows(m.b_x, R), RAD_W(l.w_fnorm),
                                    brows(m.b_h, R));
                    }
                }
                if (!prepf) l.i8_ffn.issue(c, R);
            }
        } else if (l.op_ar_sw_attn_ffn_rot && R <= kMuseArMaxM && l.aq_ffn.f16_buf_at(R)) {
            RAD_ISSUE_N(c, l.op_ar_sw_attn_ffn_rot, R, brows(m.b_x, R), brows(m.b_h, R),
                        RAD_W(l.w_post), RAD_W(l.w_fnorm),
                        RAD_W(l.aq_ffn.s[0]), RAD_W(l.aq_ffn.s[1]),
                        RAD_W(l.aq_ffn.s[2]), RAD_W(l.aq_ffn.s[3]),
                        brows(m.aq.buf_f16, R), RAD_NONE, RAD_W(l.ar_pf_gu_w));
            aqf = &l.aq_ffn;
        } else if (l.op_ar_sw_attn_ffn && R <= kMuseArMaxM && !l.aq_ffn.takes(R)) {
            RAD_ISSUE_N(c, l.op_ar_sw_attn_ffn, R, brows(m.b_x, R), brows(m.b_h, R),
                        RAD_W(l.w_post), RAD_W(l.w_fnorm), brows(m.b_h, R), RAD_W(l.ar_pf_gu_w));
            prepf = l.prep_ffn.issue_plain(c, R);
            if (!prepf) l.i8_ffn.issue(c, R);
        } else if (l.op_ar_post && R <= kMuseArMaxM) {
            RAD_ISSUE_N(c, l.op_ar_post, R, brows(m.b_x, R), brows(m.b_h, R), RAD_W(l.w_post));
            aqf = l.aq_ffn.issue(c, R);
            if (!aqf) {
                prepf = l.prep_ffn.issue(c, R);
                if (!prepf) {
                    RAD_ISSUE_N(c, l.op_fnorm, R, brows(m.b_x, R), RAD_W(l.w_fnorm), brows(m.b_h, R));
                    l.i8_ffn.issue(c, R);
                }
            }
        } else {
            if (l.op_ar) RAD_ISSUE_N(c, l.op_ar, R * m.g.n_embd, brows(m.b_h, R), RAD_NONE);
            if (l.op_sw_attn_ffn_rot && l.aq_ffn.f16_buf_at(R)) {
                RAD_ISSUE_N(c, l.op_sw_attn_ffn_rot, R, brows(m.b_x, R), brows(m.b_h, R),
                            RAD_W(l.w_post), RAD_W(l.w_fnorm),
                            RAD_W(l.aq_ffn.s[0]), RAD_W(l.aq_ffn.s[1]),
                            RAD_W(l.aq_ffn.s[2]), RAD_W(l.aq_ffn.s[3]),
                            brows(m.aq.buf_f16, R), RAD_NONE);
                aqf = &l.aq_ffn;
            } else {
                aqf = l.aq_ffn.issue_sandwich(c, R);
                if (!aqf) prepf = l.prep_ffn.issue_sandwich(c, R);
            }
            if (!aqf && !prepf) {
                if (l.op_sw_attn_ffn && !l.aq_ffn.takes(R) && !l.prep_ffn.sandwich_at(R)) {
                    RAD_ISSUE_N(c, l.op_sw_attn_ffn, R, brows(m.b_x, R), brows(m.b_h, R),
                                RAD_W(l.w_post), RAD_W(l.w_fnorm), brows(m.b_h, R));
                    prepf = l.prep_ffn.issue_plain(c, R);
                } else {
                    if (l.op_post_add) {
                        RAD_ISSUE_N(c, l.op_post_add, R, brows(m.b_x, R), brows(m.b_h, R),
                                    RAD_W(l.w_post));
                    } else {
                        RAD_ISSUE_N(c, l.op_post, R, brows(m.b_h, R), RAD_W(l.w_post),
                                    brows(m.b_h, R));
                        RAD_ISSUE_N(c, l.op_add, R, brows(m.b_x, R), brows(m.b_h, R),
                                    brows(m.b_x, R));
                    }
                    prepf = l.prep_ffn.issue(c, R);
                    if (!prepf) {
                        RAD_ISSUE_N(c, l.op_fnorm, R, brows(m.b_x, R), RAD_W(l.w_fnorm),
                                    brows(m.b_h, R));
                    }
                }
                if (!prepf) l.i8_ffn.issue(c, R);
            }
        }

        /* Feed-forward (SwiGLU). */
        issue_ktq_proj(c, l.op_gu, R, l.wgu, m.b_h, m.b_gu, aqf, prepf);

        const KtqAq* aqd = l.aq_down.issue(c, R);
        if (!aqd) {
            RAD_ISSUE_N(c, l.op_act, R, brows(m.b_gu, R), brows(m.b_ffn, R));
            l.i8_down.issue(c, R);
        }
        issue_ktq_proj(c, l.op_down, R, l.wdown, m.b_ffn, m.b_h, aqd);
        if (batch->phase == RAD_PHASE_DECODE && m.g.world > 1)
            prefetch_beside(c, l.op_pf_next, l.pf_next_w, R);

        /* FFN -> next layer Attention sandwich junction (or final layer post_norm + add). */
        if (!is_last) {
            const Layer& nx = m.layers[li + 1];
            if (m.g.world == 1) {
                if (l.op_sw_ffn_next_rot && nx.aq_attn.f16_buf_at(T)) {
                    RAD_ISSUE_N(c, l.op_sw_ffn_next_rot, T, brows(m.b_x, T), brows(m.b_h, T),
                                RAD_W(l.w_fpost), RAD_W(nx.w_norm),
                                RAD_W(nx.aq_attn.s[0]), RAD_W(nx.aq_attn.s[1]),
                                RAD_W(nx.aq_attn.s[2]), RAD_W(nx.aq_attn.s[3]),
                                brows(m.aq.buf_f16, T),
                                nx.attn_has_bf16 ? brows(m.b_h, T) : RAD_NONE);
                    next_aq_attn = &nx.aq_attn;
                    next_h_ready = nx.attn_has_bf16;
                } else {
                    next_aq_attn = nx.aq_attn.issue_sandwich(c, T);
                    if (next_aq_attn) {
                        next_h_ready = (nx.aq_attn.h != 0);
                    } else {
                        next_prep_attn = nx.prep_attn.issue_sandwich(c, T);
                        if (next_prep_attn) next_h_ready = (nx.prep_attn.sw_h != 0);
                    }
                }
                if (!next_aq_attn && !next_prep_attn) {
                    if (l.op_sw_ffn_next && !nx.aq_attn.takes(T) && !nx.prep_attn.sandwich_at(T)) {
                        RAD_ISSUE_N(c, l.op_sw_ffn_next, T, brows(m.b_x, T), brows(m.b_h, T),
                                    RAD_W(l.w_fpost), RAD_W(nx.w_norm), brows(m.b_h, T));
                        next_h_ready = true;
                    } else if (l.op_fpost_add) {
                        RAD_ISSUE_N(c, l.op_fpost_add, T, brows(m.b_x, T), brows(m.b_h, T),
                                    RAD_W(l.w_fpost));
                    } else {
                        RAD_ISSUE(c, l.op_fpost, brows(m.b_h, T), RAD_W(l.w_fpost), brows(m.b_h, T));
                        RAD_ISSUE(c, l.op_fadd,  brows(m.b_x, T), brows(m.b_h, T), brows(m.b_x, T));
                    }
                }
            } else if (l.op_ar_sw_ffn_next_rot && T <= kMuseArMaxM && nx.aq_attn.f16_buf_at(T)) {
                RAD_ISSUE_N(c, l.op_ar_sw_ffn_next_rot, T, brows(m.b_x, T), brows(m.b_h, T),
                            RAD_W(l.w_fpost), RAD_W(nx.w_norm),
                            RAD_W(nx.aq_attn.s[0]), RAD_W(nx.aq_attn.s[1]),
                            RAD_W(nx.aq_attn.s[2]), RAD_W(nx.aq_attn.s[3]),
                            brows(m.aq.buf_f16, T),
                            nx.attn_has_bf16 ? brows(m.b_h, T) : RAD_NONE, RAD_W(l.ar_pf_next_w));
                next_aq_attn = &nx.aq_attn;
                next_h_ready = nx.attn_has_bf16;
            } else if (l.op_ar_sw_ffn_next && T <= kMuseArMaxM && !nx.aq_attn.takes(T)) {
                RAD_ISSUE_N(c, l.op_ar_sw_ffn_next, T, brows(m.b_x, T), brows(m.b_h, T),
                            RAD_W(l.w_fpost), RAD_W(nx.w_norm), brows(m.b_h, T), RAD_W(l.ar_pf_next_w));
                next_h_ready = true;
            } else if (l.op_ar_fpost && T <= kMuseArMaxM) {
                RAD_ISSUE_N(c, l.op_ar_fpost, T, brows(m.b_x, T), brows(m.b_h, T), RAD_W(l.w_fpost));
            } else {
                if (l.op_far) RAD_ISSUE_N(c, l.op_far, T * m.g.n_embd, brows(m.b_h, T), RAD_NONE);
                if (l.op_sw_ffn_next_rot && nx.aq_attn.f16_buf_at(T)) {
                    RAD_ISSUE_N(c, l.op_sw_ffn_next_rot, T, brows(m.b_x, T), brows(m.b_h, T),
                                RAD_W(l.w_fpost), RAD_W(nx.w_norm),
                                RAD_W(nx.aq_attn.s[0]), RAD_W(nx.aq_attn.s[1]),
                                RAD_W(nx.aq_attn.s[2]), RAD_W(nx.aq_attn.s[3]),
                                brows(m.aq.buf_f16, T),
                                nx.attn_has_bf16 ? brows(m.b_h, T) : RAD_NONE);
                    next_aq_attn = &nx.aq_attn;
                    next_h_ready = nx.attn_has_bf16;
                } else {
                    next_aq_attn = nx.aq_attn.issue_sandwich(c, T);
                    if (next_aq_attn) {
                        next_h_ready = (nx.aq_attn.h != 0);
                    } else {
                        next_prep_attn = nx.prep_attn.issue_sandwich(c, T);
                        if (next_prep_attn) next_h_ready = (nx.prep_attn.sw_h != 0);
                    }
                }
                if (!next_aq_attn && !next_prep_attn) {
                    if (l.op_sw_ffn_next && !nx.aq_attn.takes(T) && !nx.prep_attn.sandwich_at(T)) {
                        RAD_ISSUE_N(c, l.op_sw_ffn_next, T, brows(m.b_x, T), brows(m.b_h, T),
                                    RAD_W(l.w_fpost), RAD_W(nx.w_norm), brows(m.b_h, T));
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
            /* Drafter taps capture the completed post-layer residual b_x (b_h/aq untouched). */
            m.taps.step(c, m.b_x, T, (int64_t)li, m.g.n_embd);
        } else {
            if (l.op_ar_fpost && R <= kMuseArMaxM) {
                RAD_ISSUE_N(c, l.op_ar_fpost, R, brows(m.b_x, R), brows(m.b_h, R), RAD_W(l.w_fpost));
            } else {
                if (l.op_far) RAD_ISSUE_N(c, l.op_far, R * m.g.n_embd, brows(m.b_h, R), RAD_NONE);
                if (l.op_fpost_add) {
                    RAD_ISSUE_N(c, l.op_fpost_add, R, brows(m.b_x, R), brows(m.b_h, R),
                                RAD_W(l.w_fpost));
                } else {
                    RAD_ISSUE_N(c, l.op_fpost, R, brows(m.b_h, R), RAD_W(l.w_fpost),
                                brows(m.b_h, R));
                    RAD_ISSUE_N(c, l.op_fadd, R, brows(m.b_x, R), brows(m.b_h, R),
                                brows(m.b_x, R));
                }
            }
            if (fv_last_rows) {
                RAD_ISSUE_N(c, m.op_fv_ch, R, brows(m.b_x, R), brows(m.b_hout, R));
                hout_ready = true;
            } else {
                m.taps.step(c, m.b_x, T, (int64_t)li, m.g.n_embd);
            }
        }
    }

    if (batch->n_out > 0) {
        if (!hout_ready)
            RAD_ISSUE_N(c, m.op_gather, batch->n_out,
                        brows(m.b_x, T), praw(batch->out_ids, RAD_I32, batch->n_out),
                        brows(m.b_hout, batch->n_out));
        RAD_ISSUE_N(c, m.op_final_norm, batch->n_out,
                    brows(m.b_hout, batch->n_out), RAD_W(m.w_out_norm),
                    brows(m.b_hout, batch->n_out));
        bool cap_done = false;
        if (m.wt_head.is_ktqi) {
            const rad_buf logits_dst = m.b_logits_pad ? m.b_logits_pad : m.b_logits;
            if (m.op_logits_span && batch->n_out <= m.head_span_rows) {
                const int64_t span_v = (m.b_logits_pad ? m.head_rows : m.g.n_vocab_all) / m.g.world;
                issue_ktq_proj(c, m.op_logits_span, batch->n_out, m.wt_head, m.b_hout,
                               m.b_logits_span);
                RAD_ISSUE_N(c, m.op_logits_gather, batch->n_out * span_v,
                            brows(m.b_logits_span, batch->n_out), brows(logits_dst, batch->n_out));
            } else {
                issue_ktq_proj(c, m.op_logits, batch->n_out, m.wt_head, m.b_hout, logits_dst);
            }
            if (m.op_logits_slice) {
                RAD_ISSUE_N(c, m.op_logits_slice, batch->n_out,
                            bcol(m.b_logits_pad, m.head_col_off, m.head_vocab, batch->n_out),
                            brows(m.b_logits, batch->n_out));
            }
        } else if (m.op_logits_cap && batch->n_out <= kMuseLogitsCapMaxM) {
            RAD_ISSUE_N(c, m.op_logits_cap, batch->n_out,
                        brows(m.b_hout, batch->n_out), RAD_W(m.w_lm_head),
                        brows(m.b_logits, batch->n_out));
            cap_done = true;
        } else {
            RAD_ISSUE_N(c, m.op_logits, batch->n_out,
                        brows(m.b_hout, batch->n_out), RAD_W(m.w_lm_head),
                        brows(m.b_logits, batch->n_out));
        }
        if (m.head_softcap_fused) cap_done = true;
        if (m.op_cap && !cap_done) {
            if (m.cap_from_pad)
                RAD_ISSUE_N(c, m.op_cap, batch->n_out,
                            bcol(m.b_logits_pad, m.head_col_off, m.head_vocab, batch->n_out),
                            brows(m.b_logits, batch->n_out));
            else
                RAD_ISSUE_N(c, m.op_cap, batch->n_out, brows(m.b_logits, batch->n_out),
                            brows(m.b_logits, batch->n_out));
        }
    }
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    out->shape_probe_ok = 1;
    out->ar_slots_bounded = 1;
    if (MuseTowerKTQ::present(meta)) {
        const int64_t vcr = MuseTowerKTQ::compression_ratio(meta);
        out->enc_merge = (vcr == 4) ? 16 : 4;
    }
    if (muse_draft_is_dflash2(meta)) {
        const long long bs = rad_meta_geti(meta, "draft.dflash_config.block_size", 16);
        out->draft_depth = bs > 1 ? (int)(bs - 1) : 15;
        out->draft_depth_fixed = 1;
        out->tree_pays = muse_env_on("RADIANCE_MUSE_DRAFT_TREE", false) ? 1 : 0;
        return RAD_OK;
    }
    const long long bs = rad_meta_geti(meta, "draft.block_size", 0);
    if (bs > 1) {
        out->draft_depth = (int)(bs - 1);
        out->draft_depth_fixed = 1;
    }
    return RAD_OK;
}

static const char* const kOptAutoOnOffVals[] = { "auto", "on", "off" };

static const RadOptionSpec kOptions[] = {
    { "swa-kv-bf16", RAD_OPT_BOOL, "false", nullptr, 0,
      "Use a BF16 sliding-window KV cache with an i8 full-context cache "
      "(museglimmer_ktq; requires --kv-cache-dtype i8)" },
    { "int8-verify", RAD_OPT_ENUM, "auto", kOptAutoOnOffVals, 3,
      "int8 verify activations (auto follows ktq_kernel_opts default, on forces 1, off forces 0)" },
};

inline int option_count() {
    return (int)(sizeof(kOptions) / sizeof(kOptions[0]));
}

inline const RadOptionSpec* option_at(int i) {
    const int n = option_count();
    return (i >= 0 && i < n) ? &kOptions[i] : nullptr;
}

static const RadChatFormat* chat_format(const RadModelMeta*) {
    return museglimmer_ktq::muse_chat_format();
}

}  /* namespace museglimmer_ktq */

#ifndef RAD_ARCH_NO_EXPORTS
extern "C" int rad_plugin_option_count(void) {
    return museglimmer_ktq::option_count();
}
extern "C" const RadOptionSpec* rad_plugin_option_at(int i) {
    return museglimmer_ktq::option_at(i);
}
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
