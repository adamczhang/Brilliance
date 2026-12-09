// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Deadcode and the radiance contributors; KTQ/OOT adaptations Copyright 2026 keptn42
/* rad_block_mtp_hc_ktq.h -- KTQ multi-token-prediction head for wide gated-residual
 * (HyperConn) streams in Qwen4-Exp / Qwen4-MoE.
 *
 * Mirrors Radiance's arch/common/rad_block_mtp_hc.h, wiring AttnQsaKTQ, MoeQKTQ, HyperConn,
 * QsaIndexer, and the trunk's KTQ or BF16 lm_head so the 1-layer QSA MTP head works cleanly
 * whether its weights are KTQ or BF16.
 */
#ifndef RAD_BLOCK_MTP_HC_KTQ_H
#define RAD_BLOCK_MTP_HC_KTQ_H

#include <arch/rad_block_hc.h>
#include <arch/rad_block_vit.h>
#include "rad_qsa_ktq.h"
#include "rad_block_attn_qsa_ktq.h"
#include "rad_block_mlp_hc_ktq.h"
#include "rad_block_moe_q_ktq.h"
#include "ktq_dense_op.h"

#include <cstdio>

namespace qwen4exp_ktq {

using namespace rad::arch;
using namespace rad::ktq;

struct MtpHcKTQ {
    struct Wire {
        rad_buf             src    = 0;   /* [max_tok, hc * n_embd] trunk wide stream */
        rad_buf             hin    = 0;   /* [max_tok, hc * n_embd] round carry input */
        rad_buf             hw     = 0;   /* [max_tok, hc * n_embd] head wide stream */
        rad_buf             e      = 0;   /* [max_tok, n_embd] embedded next token */
        rad_buf             inj    = 0;   /* [max_tok, hc] HyperConn write gains */
        rad_buf             hout   = 0;   /* [max_logit_rows, n_embd] mixer output for lm_head */
        rad_buf             logits = 0;   /* [max_logit_rows, n_vocab] trunk logits buffer */
        rad_buf             x      = 0;   /* [max_tok, n_embd] narrow block input */
        AttnQsaKTQ::Wire   attn{};
        MoeQKTQ::Wire      mlp{};
        QsaIndexer::Wire    qsa{};
    };

    struct Src {
        const char*        fc_hidden          = nullptr;
        const char*        fc_embedding       = nullptr;
        const char*        pre_norm_hidden    = nullptr;
        const char*        pre_norm_embedding = nullptr;
        HyperConn::Src     hc_attn{}, hc_mlp{}, hc_mix{};
        AttnQsaKTQ::Src   attn{};
        MoeQKTQ::Src      mlp{};
        QsaIndexer::Config qsa{};
    };

    Geom    g{};
    Wire    w{};
    int     layer  = 0;
    int64_t rows   = 0;
    int     depth  = 0;
    int64_t ngroup = 0;

    rad_weight             w_tok = 0;
    const KtqDenseWeight* wt_lm = nullptr;
    rad_weight             w_fc_h = 0, w_fc_e = 0, w_pre_h = 0, w_pre_e = 0;

    HyperConn        hc_attn{}, hc_mlp{}, mixer{};
    AttnQsaKTQ      attn{};
    QsaIndexerKTQ   qsa{};
    MoeQKTQ         mlp{};
    const int32_t*   qsa_win_cu = nullptr;

    bool      media = false;
    MediaRows mrows{};

    rad_op op_gather = 0, op_embed = 0, op_embed_ar = 0, op_enter = 0, op_carry = 0;
    rad_op op_dsel = 0, op_dback = 0, op_logits = 0;

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup kv,
                 rad_kvgroup* qsa_bk, int64_t rotary_dim, rad_weight tok_embd,
                 const KtqDenseWeight* lm_head, const HyperConn::Config& hc,
                 const MoeQKTQ::Config& moecfg, int draft_depth, const Wire& wire,
                 const Src& src);
    void step(RadCtx* c, const RadBatch* batch) const;
};

inline int MtpHcKTQ::declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup kv,
                              rad_kvgroup* qsa_bk, int64_t rotary_dim, rad_weight tok_embd,
                              const KtqDenseWeight* lm_head, const HyperConn::Config& hc,
                              const MoeQKTQ::Config& moecfg, int draft_depth, const Wire& wire,
                              const Src& src) {
    g = geom;
    w = wire;
    layer = l;
    w_tok = tok_embd;
    wt_lm = lm_head;
    rows = g.max_tok;
    depth = draft_depth;
    ngroup = hc.hc;

    if (rows <= 0 || !w_tok || !wt_lm || hc.hc <= 1) return RAD_E_INVAL;
    if (!w.src || !w.hin || !w.hw || !w.e || !w.hout || !w.logits || !w.x) return RAD_E_INVAL;
    const int64_t HN = hc.hc * g.n_embd;

    const char* nph = nm.f("mtp.pre_fc_norm_hidden.weight");
    const char* npe = nm.f("mtp.pre_fc_norm_embedding.weight");
    const char* nfh = nm.f("mtp.fc_hidden.weight");
    const char* nfe = nm.f("mtp.fc_embedding.weight");
    RAD_ARCH_TRY(map_copy(b, nph, src.pre_norm_hidden));
    RAD_ARCH_TRY(map_copy(b, npe, src.pre_norm_embedding));
    RAD_ARCH_TRY(map_copy(b, nfh, src.fc_hidden));
    RAD_ARCH_TRY(map_copy(b, nfe, src.fc_embedding));

    const uint32_t fdt = weight_codes_dtype(b, nfh, RAD_BF16);
    if (weight_codes_dtype(b, nfe, RAD_BF16) != fdt || (fdt != RAD_BF16 && fdt != RAD_F8E4M3)) {
        std::fprintf(stderr, "radiance: MTP fc_hidden is %s and fc_embedding %s; expected both "
                             "bf16 or both f8e4m3\n",
                     rad_dtype_name(fdt),
                     rad_dtype_name(weight_codes_dtype(b, nfe, RAD_BF16)));
        return RAD_E_DTYPE;
    }

    w_pre_h = decl_w(b, nph, RAD_F32, {HN}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_pre_e = decl_w(b, npe, RAD_F32, {g.n_embd}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                     grp_layer(l));
    w_fc_h  = decl_w(b, nfh, fdt, {g.n_embd, g.n_embd}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                     grp_layer(l));
    w_fc_e  = decl_w(b, nfe, fdt, {g.n_embd, g.n_embd}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                     grp_layer(l));
    if (!w_pre_h || !w_pre_e || !w_fc_h || !w_fc_e) return RAD_E_INVAL;

    op_gather = rw(b, RAD_OP(b, "gather_rows",
                       RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", HN),
                                  RAD_STR("dtype", g.dtype)),
                       RAD_NOWEIGHTS),
                   {w.src}, {w.hin});
    op_embed = rw(b, RAD_OP(b, "embed_lookup",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n_embd", g.n_embd),
                                 RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                 RAD_INT("vocab_offset", g.vocab_off)),
                      RAD_WEIGHTS(w_tok)),
                  {}, {w.e});
    if (media) RAD_ARCH_TRY(mrows.declare(b, rows, g.n_embd, w.e));
    if (g.world > 1)
        op_embed_ar = decl_all_reduce_exact(b, g, w.e, g.n_embd, rows, g.dtype);

    op_enter = rw(b, RAD_OP(b, "mtp_enter",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                 RAD_INT("hc", hc.hc), RAD_F64("eps", g.eps),
                                 RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd),
                                 RAD_INT("ngroup", ngroup),
                                 RAD_STR("fc", fdt == RAD_F8E4M3 ? "e4m3" : "bf16")),
                      RAD_WEIGHTS(w_pre_h, w_pre_e, w_fc_h, w_fc_e)),
                  {w.hin, w.e}, {w.hw});

    HyperConn::Config hcc = hc;
    hcc.quant = 0;
    hcc.codes_i8 = 0;
    Geom gm = g;
    gm.w_bf16 = true;
    HyperConn::Wire hwa{};
    hwa.h = w.hw;
    hwa.x.x = w.x;
    hwa.inj = w.inj;
    RAD_ARCH_TRY(hc_attn.declare(b, nm, gm, nm.f("mtp.attn_hc"), hcc, hwa, src.hc_attn));

    attn.trunk_i8 = false;
    RAD_ARCH_TRY(attn.declare(b, nm, gm, l, kv, rotary_dim, w.attn, src.attn));
    if (src.qsa.qk_proj) {
        ActQ qin{};
        qin.x = w.x;
        RAD_ARCH_TRY(qsa.declare(b, nm, gm, l, src.qsa, w.qsa, qin, qsa_bk));
    }

    op_dsel = rw(b, RAD_OP(b, "gather_rows",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", HN),
                                RAD_STR("dtype", g.dtype)),
                     RAD_NOWEIGHTS),
                 {w.hw}, {w.hin});
    op_dback = cast_op(b, g.max_logit_rows, HN, g.dtype, g.dtype, w.hin, w.hw);
    if (!op_dsel || !op_dback) return RAD_E_INVAL;

    HyperConn::Wire hwm{};
    hwm.h = w.hw;
    hwm.x.x = w.x;
    hwm.inj = w.inj;
    RAD_ARCH_TRY(hc_mlp.declare(b, nm, g, nm.f("mtp.ffn_hc"), hcc, hwm, src.hc_mlp));

    MoeQKTQ::Src ms = src.mlp;
    ms.cfg = moecfg;
    ms.cfg.rows = moecfg.rows > 0 ? moecfg.rows : rows;
    ms.cfg.probed_layer = -1;
    ms.cfg.probed_expert = ms.cfg.expert_base;
    ms.cfg.probed_count = 0;
    {
        /* Probe the MTP layer's routed experts so levels with mtp_bits=0 (BF16 MTP alongside
         * KTQ trunk experts) fall back cleanly to BF16 moe_gemm at TP1, TP2, and TP4. */
        MoeQKTQ::Config pcfg = ms.cfg;
        pcfg.expert_ktqi = 0;
        pcfg.expert_bf16  = 0;
        RAD_ARCH_TRY(MoeQKTQ::probe(b, nm, l, ms, &pcfg));
        ms.cfg.probed_layer  = pcfg.probed_layer;
        ms.cfg.probed_expert = pcfg.probed_expert;
        ms.cfg.probed_count  = pcfg.probed_count;
        if (pcfg.expert_bf16) {
            ms.cfg.expert_ktqi = 0;
            ms.cfg.expert_bf16  = 1;
        }
    }
    mlp.ar_out_take = hc_mlp.ar_take();
    RAD_ARCH_TRY(mlp.declare(b, nm, g, l, w.mlp, ms, false, false, kArNone,
                             hc_mlp.op_ar_write != 0));
    {
        HyperConn::GatherSrc gs{};
        gs.ye     = mlp.w.edn;
        gs.ew     = mlp.w.ew;
        gs.sorted = mlp.w.sorted;
        if (mlp.gfold) {
            gs.sh = mlp.w.sout;
            gs.sg = mlp.w.sgate;
        }
        gs.top_k = mlp.c.top_k;
        gs.rows  = mlp.c.rows;
        RAD_ARCH_TRY(hc_mlp.declare_gather(b, gs));
        mlp.gather_out_rows  = hc_mlp.gather_rows;
        mlp.gather_out_rows6 = hc_mlp.gather_rows6;
    }

    op_carry = cast_op(b, rows, HN, g.dtype, g.dtype, w.hw, w.hin);

    HyperConn::Config hcm = hc;
    hcm.inject = 0;
    hcm.quant = 0;
    hcm.reduce = 0;
    HyperConn::Wire hwx{};
    hwx.h = w.hw;
    hwx.x.x = w.hout;
    RAD_ARCH_TRY(mixer.declare(b, nm, g, nm.f("mtp.output_hc"), hcm, hwx, src.hc_mix));

    if (wt_lm->is_ktq) {
        const int64_t lrows = wt_lm->replicated ? g.n_vocab_all : g.n_vocab;
        op_logits = decl_ktq_proj(b, g.max_logit_rows, lrows, g.n_embd, g.dtype, *wt_lm,
                                   w.hout, w.logits);
    } else {
        op_logits = rw(b, RAD_OP(b, "logits_gemm",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                      RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", g.n_embd),
                                      RAD_STR("dtype", g.dtype)),
                           RAD_WEIGHTS(wt_lm->w_bf16)),
                       {w.hout}, {w.logits});
    }
    if (!op_gather || !op_embed || !op_enter || !op_carry || !op_logits) return RAD_E_INVAL;
    if (rad_op_reads(b, op_logits, &w.hin, 1) < 0) return RAD_E_INVAL;
    return RAD_OK;
}

inline void MtpHcKTQ::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    const int     r = batch->draft_pass;

    if (r == 1) {
        rad_step_fail(c, "MTP head received draft_pass == 1; round 1 runs on the history pass");
        return;
    }
    if (r < 0 && batch->n_out > 0) {
        RAD_ISSUE_N(c, op_gather, batch->n_out,
                    RAD_B(w.src), praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(w.hin, batch->n_out));
    }
    RAD_ISSUE_N(c, op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(w_tok), brows(w.e, T));
    if (media) mrows.step(c, batch, w.e, T);
    if (op_embed_ar) RAD_ISSUE_N(c, op_embed_ar, T * g.n_embd, brows(w.e, T), RAD_NONE);

    RAD_ISSUE_N(c, op_enter, T,
                brows(w.hin, T), brows(w.e, T),
                RAD_W(w_pre_h), RAD_W(w_pre_e), RAD_W(w_fc_h), RAD_W(w_fc_e),
                brows(w.hw, T));

    hc_attn.read_pieces(c, T);
    if (r < 0 && batch->n_draft_out <= 0) {
        if (qsa.on()) {
            ActQ qin{};
            qin.x = w.x;
            qsa.store(c, qin, batch);
        }
        attn.store_kv(c, batch);
        return;
    }

    if (qsa.on()) {
        const int use = attn.qsa_use(batch);
        ActQ qin{};
        qin.x = w.x;
        qsa.step(c, qin, batch, qsa_win_cu, use, true);
    }
    attn.step(c, batch, !hc_attn.takes_ar(T));
    hc_attn.write(c, T, 0, T);

    int64_t L = T;
    if (r < 0) {
        L = batch->n_draft_out;
        RAD_ISSUE_N(c, op_dsel, L, RAD_B(w.hw), praw(batch->draft_out_ids, RAD_I32, L),
                    brows(w.hin, L));
        RAD_ISSUE_N(c, op_dback, L, brows(w.hin, L), brows(w.hw, L));
    }

    hc_mlp.read_pieces(c, L);
    mlp.step_rows(c, L);
    hc_mlp.write(c, L, 0, L);

    if (r < 0 ? depth > 1 : r < depth)
        RAD_ISSUE_N(c, op_carry, L, brows(w.hw, L), brows(w.hin, L));

    mixer.read(c, L, 0, L);
    if (wt_lm->is_ktq) {
        issue_ktq_proj(c, op_logits, L, *wt_lm, w.hout, w.logits);
    } else {
        RAD_ISSUE_N(c, op_logits, L,
                    brows(w.hout, L), RAD_W(wt_lm->w_bf16), brows(w.logits, L));
    }
}

/* Dense twin of MtpHcKTQ for Qwen4 dense (`model_type: qwen4`): identical HyperConn + QSA
 * attention leg with a dense SwiGLU MLP (`MlpHcKTQ`) instead of routed MoE. */
struct MtpHcDenseKTQ {
    struct Wire {
        rad_buf             src    = 0;
        rad_buf             hin    = 0;
        rad_buf             hw     = 0;
        rad_buf             e      = 0;
        rad_buf             inj    = 0;
        rad_buf             hout   = 0;
        rad_buf             logits = 0;
        rad_buf             x      = 0;
        AttnQsaKTQ::Wire   attn{};
        MlpHcKTQ::Wire     mlp{};
        QsaIndexer::Wire    qsa{};
    };

    struct Src {
        const char*        fc_hidden          = nullptr;
        const char*        fc_embedding       = nullptr;
        const char*        pre_norm_hidden    = nullptr;
        const char*        pre_norm_embedding = nullptr;
        HyperConn::Src     hc_attn{}, hc_mlp{}, hc_mix{};
        AttnQsaKTQ::Src   attn{};
        MlpHcKTQ::Src     mlp{};
        QsaIndexer::Config qsa{};
    };

    Geom    g{};
    Wire    w{};
    int     layer  = 0;
    int64_t rows   = 0;
    int     depth  = 0;
    int64_t ngroup = 0;

    rad_weight             w_tok = 0;
    const KtqDenseWeight* wt_lm = nullptr;
    rad_weight             w_fc_h = 0, w_fc_e = 0, w_pre_h = 0, w_pre_e = 0;

    HyperConn        hc_attn{}, hc_mlp{}, mixer{};
    AttnQsaKTQ      attn{};
    QsaIndexerKTQ   qsa{};
    MlpHcKTQ        mlp{};
    const int32_t*   qsa_win_cu = nullptr;

    bool      media = false;
    MediaRows mrows{};

    rad_op op_gather = 0, op_embed = 0, op_embed_ar = 0, op_enter = 0, op_carry = 0;
    rad_op op_dsel = 0, op_dback = 0, op_logits = 0;

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup kv,
                 rad_kvgroup* qsa_bk, int64_t rotary_dim, rad_weight tok_embd,
                 const KtqDenseWeight* lm_head, const HyperConn::Config& hc,
                 int draft_depth, const Wire& wire, const Src& src);
    void step(RadCtx* c, const RadBatch* batch) const;
};

inline int MtpHcDenseKTQ::declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                                   rad_kvgroup kv, rad_kvgroup* qsa_bk, int64_t rotary_dim,
                                   rad_weight tok_embd, const KtqDenseWeight* lm_head,
                                   const HyperConn::Config& hc, int draft_depth, const Wire& wire,
                                   const Src& src) {
    g = geom;
    w = wire;
    layer = l;
    w_tok = tok_embd;
    wt_lm = lm_head;
    rows = g.max_tok;
    depth = draft_depth;
    ngroup = hc.hc;

    if (rows <= 0 || !w_tok || !wt_lm || hc.hc <= 1) return RAD_E_INVAL;
    if (!w.src || !w.hin || !w.hw || !w.e || !w.hout || !w.logits || !w.x) return RAD_E_INVAL;
    const int64_t HN = hc.hc * g.n_embd;

    const char* nph = nm.f("mtp.pre_fc_norm_hidden.weight");
    const char* npe = nm.f("mtp.pre_fc_norm_embedding.weight");
    const char* nfh = nm.f("mtp.fc_hidden.weight");
    const char* nfe = nm.f("mtp.fc_embedding.weight");
    RAD_ARCH_TRY(map_copy(b, nph, src.pre_norm_hidden));
    RAD_ARCH_TRY(map_copy(b, npe, src.pre_norm_embedding));
    RAD_ARCH_TRY(map_copy(b, nfh, src.fc_hidden));
    RAD_ARCH_TRY(map_copy(b, nfe, src.fc_embedding));

    const uint32_t fdt = weight_codes_dtype(b, nfh, RAD_BF16);
    if (weight_codes_dtype(b, nfe, RAD_BF16) != fdt || (fdt != RAD_BF16 && fdt != RAD_F8E4M3)) {
        std::fprintf(stderr, "radiance: MTP fc_hidden is %s and fc_embedding %s; expected both "
                             "bf16 or both f8e4m3\n",
                     rad_dtype_name(fdt),
                     rad_dtype_name(weight_codes_dtype(b, nfe, RAD_BF16)));
        return RAD_E_DTYPE;
    }

    w_pre_h = decl_w(b, nph, RAD_F32, {HN}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_pre_e = decl_w(b, npe, RAD_F32, {g.n_embd}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                     grp_layer(l));
    w_fc_h  = decl_w(b, nfh, fdt, {g.n_embd, g.n_embd}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                     grp_layer(l));
    w_fc_e  = decl_w(b, nfe, fdt, {g.n_embd, g.n_embd}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                     grp_layer(l));
    if (!w_pre_h || !w_pre_e || !w_fc_h || !w_fc_e) return RAD_E_INVAL;

    op_gather = rw(b, RAD_OP(b, "gather_rows",
                       RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", HN),
                                  RAD_STR("dtype", g.dtype)),
                       RAD_NOWEIGHTS),
                   {w.src}, {w.hin});
    op_embed = rw(b, RAD_OP(b, "embed_lookup",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n_embd", g.n_embd),
                                 RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                 RAD_INT("vocab_offset", g.vocab_off)),
                      RAD_WEIGHTS(w_tok)),
                  {}, {w.e});
    if (media) RAD_ARCH_TRY(mrows.declare(b, rows, g.n_embd, w.e));
    if (g.world > 1)
        op_embed_ar = decl_all_reduce_exact(b, g, w.e, g.n_embd, rows, g.dtype);

    op_enter = rw(b, RAD_OP(b, "mtp_enter",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                 RAD_INT("hc", hc.hc), RAD_F64("eps", g.eps),
                                 RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd),
                                 RAD_INT("ngroup", ngroup),
                                 RAD_STR("fc", fdt == RAD_F8E4M3 ? "e4m3" : "bf16")),
                      RAD_WEIGHTS(w_pre_h, w_pre_e, w_fc_h, w_fc_e)),
                  {w.hin, w.e}, {w.hw});

    HyperConn::Config hcc = hc;
    hcc.quant = 0;
    hcc.codes_i8 = 0;
    Geom gm = g;
    gm.w_bf16 = true;
    HyperConn::Wire hwa{};
    hwa.h = w.hw;
    hwa.x.x = w.x;
    hwa.inj = w.inj;
    RAD_ARCH_TRY(hc_attn.declare(b, nm, gm, nm.f("mtp.attn_hc"), hcc, hwa, src.hc_attn));

    attn.trunk_i8 = false;
    RAD_ARCH_TRY(attn.declare(b, nm, gm, l, kv, rotary_dim, w.attn, src.attn));
    if (src.qsa.qk_proj) {
        ActQ qin{};
        qin.x = w.x;
        RAD_ARCH_TRY(qsa.declare(b, nm, gm, l, src.qsa, w.qsa, qin, qsa_bk));
    }

    op_dsel = rw(b, RAD_OP(b, "gather_rows",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", HN),
                                RAD_STR("dtype", g.dtype)),
                     RAD_NOWEIGHTS),
                 {w.hw}, {w.hin});
    op_dback = cast_op(b, g.max_logit_rows, HN, g.dtype, g.dtype, w.hin, w.hw);
    if (!op_dsel || !op_dback) return RAD_E_INVAL;

    HyperConn::Wire hwm{};
    hwm.h = w.hw;
    hwm.x.x = w.x;
    hwm.inj = w.inj;
    RAD_ARCH_TRY(hc_mlp.declare(b, nm, g, nm.f("mtp.ffn_hc"), hcc, hwm, src.hc_mlp));
    RAD_ARCH_TRY(mlp.declare(b, nm, g, l, w.mlp, src.mlp));

    op_carry = cast_op(b, rows, HN, g.dtype, g.dtype, w.hw, w.hin);

    HyperConn::Config hcm = hc;
    hcm.inject = 0;
    hcm.quant = 0;
    hcm.reduce = 0;
    HyperConn::Wire hwx{};
    hwx.h = w.hw;
    hwx.x.x = w.hout;
    RAD_ARCH_TRY(mixer.declare(b, nm, g, nm.f("mtp.output_hc"), hcm, hwx, src.hc_mix));

    if (wt_lm->is_ktq) {
        const int64_t lrows = wt_lm->replicated ? g.n_vocab_all : g.n_vocab;
        op_logits = decl_ktq_proj(b, g.max_logit_rows, lrows, g.n_embd, g.dtype, *wt_lm,
                                   w.hout, w.logits);
    } else {
        op_logits = rw(b, RAD_OP(b, "logits_gemm",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                      RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", g.n_embd),
                                      RAD_STR("dtype", g.dtype)),
                           RAD_WEIGHTS(wt_lm->w_bf16)),
                       {w.hout}, {w.logits});
    }
    if (!op_gather || !op_embed || !op_enter || !op_carry || !op_logits) return RAD_E_INVAL;
    if (rad_op_reads(b, op_logits, &w.hin, 1) < 0) return RAD_E_INVAL;
    return RAD_OK;
}

inline void MtpHcDenseKTQ::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    const int     r = batch->draft_pass;

    if (r == 1) {
        rad_step_fail(c, "MTP head received draft_pass == 1; round 1 runs on the history pass");
        return;
    }
    if (r < 0 && batch->n_out > 0) {
        RAD_ISSUE_N(c, op_gather, batch->n_out,
                    RAD_B(w.src), praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(w.hin, batch->n_out));
    }
    RAD_ISSUE_N(c, op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(w_tok), brows(w.e, T));
    if (media) mrows.step(c, batch, w.e, T);
    if (op_embed_ar) RAD_ISSUE_N(c, op_embed_ar, T * g.n_embd, brows(w.e, T), RAD_NONE);

    RAD_ISSUE_N(c, op_enter, T,
                brows(w.hin, T), brows(w.e, T),
                RAD_W(w_pre_h), RAD_W(w_pre_e), RAD_W(w_fc_h), RAD_W(w_fc_e),
                brows(w.hw, T));

    hc_attn.read_pieces(c, T);
    if (r < 0 && batch->n_draft_out <= 0) {
        if (qsa.on()) {
            ActQ qin{};
            qin.x = w.x;
            qsa.store(c, qin, batch);
        }
        attn.store_kv(c, batch);
        return;
    }

    if (qsa.on()) {
        const int use = attn.qsa_use(batch);
        ActQ qin{};
        qin.x = w.x;
        qsa.step(c, qin, batch, qsa_win_cu, use, true);
    }
    attn.step(c, batch, !hc_attn.takes_ar(T));
    hc_attn.write(c, T, 0, T);

    int64_t L = T;
    if (r < 0) {
        L = batch->n_draft_out;
        RAD_ISSUE_N(c, op_dsel, L, RAD_B(w.hw), praw(batch->draft_out_ids, RAD_I32, L),
                    brows(w.hin, L));
        RAD_ISSUE_N(c, op_dback, L, brows(w.hin, L), brows(w.hw, L));
    }

    hc_mlp.read_pieces(c, L);
    mlp.step_rows(c, L, !hc_mlp.takes_ar(L));
    hc_mlp.write(c, L, 0, L);

    if (r < 0 ? depth > 1 : r < depth)
        RAD_ISSUE_N(c, op_carry, L, brows(w.hw, L), brows(w.hin, L));

    mixer.read(c, L, 0, L);
    if (wt_lm->is_ktq) {
        issue_ktq_proj(c, op_logits, L, *wt_lm, w.hout, w.logits);
    } else {
        RAD_ISSUE_N(c, op_logits, L,
                    brows(w.hout, L), RAD_W(wt_lm->w_bf16), brows(w.logits, L));
    }
}

}  /* namespace qwen4exp_ktq */

#endif /* RAD_BLOCK_MTP_HC_KTQ_H */
