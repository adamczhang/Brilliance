// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance arch/bailing_hybrid and kernels/libr4d (v2.9.0), modified for KTQ.
/* rad_block_bailing_mtp_ktq.h -- Ling-3.0 serial MTP draft head over KTQ layers.
 *
 * Derived from arch/common/rad_block_glm_mtp.h: keeps enorm, hnorm, eh_proj, final_layernorm,
 * and the serial drafter declaration, and routes the head logits through decl_ktq_proj over
 * the trunk's KtqDenseWeight lm_head (with logits_gemm fallback when lm_head is BF16).
 */
#ifndef RAD_BLOCK_BAILING_MTP_KTQ_H
#define RAD_BLOCK_BAILING_MTP_KTQ_H

#include <arch/rad_arch.h>
#include <arch/rad_block_vit.h>
#include <arch/rad_linear.h>
#include <rad_spechub.h>
#include "ktq_dense_op.h"
#include "ktq_fuse.h"

namespace bailing_ktq {

using namespace rad::arch;
using namespace rad::ktq;

struct BailingMtpKtq {
    struct Wire {
        rad_buf final_hidden = 0, logits = 0, logits_span = 0;
        rad_weight token = 0;
        rad_weight tok_suh = 0, tok_svh = 0;
        int tok_m = 0, tok_cb = 0, tok_r16 = 0;
        const KtqDenseWeight* head = nullptr;
        int64_t head_vocab = 0;
        bool coupled = false;
    };

    static constexpr int kDepth = 3;
    static constexpr int64_t kCoupleR = 8;
    int64_t     width = 2560;
    const char* prefix = "model.layers.42";
    int         layer = 42;
    const char* norm_src = "final_layernorm.weight";
    Geom g{};
    Wire w{};
    bool head_sharded = false;
    rad_buf x = 0, hidden = 0, embedding = 0, concat = 0, logits_span = 0;
    rad_buf didx = 0, dval = 0, dpairs = 0, dgath = 0;
    rad_buf couple_draws = 0, couple_state = 0;
    rad_weight en = 0, hn = 0, norm = 0;
    KtqDenseWeight wt_eh{};
    KtqI8In i8_eh{};
    rad_op op_prev = 0, op_embed = 0, op_embed_ar = 0, op_en = 0, op_hn = 0, op_eh = 0;
    rad_op op_residual = 0, op_select = 0, op_back = 0;
    rad_op op_add = 0, op_addnorm = 0, op_arn = 0, op_norm = 0, op_head = 0;
    rad_op op_head_span = 0, op_head_gather = 0;
    int64_t head_span_rows = 0;
    rad_op op_dtopk = 0, op_dgather = 0, op_dmerge = 0;
    rad_op op_couple[RAD_MTP_COUPLE_MAX_ROUNDS] = {};
    MediaRows mrows{};

    int declare_inputs(RadBuilder* b, Names& nm, const Geom& geom, const Wire& wire, bool media) {
        g = geom;
        w = wire;
        if (!b || !w.final_hidden || !w.logits || !w.token || !w.head || w.head_vocab <= 0 ||
            g.max_spec < 1 || g.max_tok < 1 || g.max_logit_rows < 1)
            return RAD_E_INVAL;
        const int64_t E = width;
        x = decl_b(b, nm.f("mtp.x"), RAD_BF16, { g.max_tok, E });
        hidden = decl_b(b, nm.f("mtp.hidden"), RAD_BF16, { g.max_tok, E }, RAD_BUF_PERSIST);
        embedding = decl_b(b, nm.f("mtp.embedding"), RAD_BF16, { g.max_tok, E });
        concat = decl_b(b, nm.f("mtp.concat"), RAD_BF16, { g.max_tok, 2 * E });
        const char* pre = prefix;
        auto gain = [&](const char* n, const char* src) {
            const char* name = nm.f("mtp.%s", n);
            if (map_copy(b, name, nm.ckpt("%s.%s", pre, src)) < 0) return (rad_weight)0;
            return decl_w(b, name, RAD_F32, { E }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                          grp_layer(layer));
        };
        en = gain("enorm.weight", "enorm.weight");
        hn = gain("hnorm.weight", "hnorm.weight");
        norm = gain("output_norm.weight", norm_src);
        RAD_ARCH_TRY(map_copy(b, nm.f("mtp.eh_proj.weight"), nm.ckpt("%s.eh_proj.weight", pre)));
        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("mtp.eh_proj.weight"), E, 2 * E, RAD_SHARD_NONE,
                                      grp_layer(layer), 0, nullptr, &wt_eh, g.world));
        if (!x || !hidden || !embedding || !concat || !en || !hn || !norm)
            return RAD_E_INVAL;
        op_prev = rw(b,
                     RAD_OP(b, "gather_rows",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", E),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_NOWEIGHTS),
                     { w.final_hidden }, { hidden });
        if (w.tok_m > 0) {
            const rad_weight ew[3] = { w.token, w.tok_suh, w.tok_svh };
            op_embed = rw(b,
                          RAD_OP(b, "embed_ktqi",
                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", E),
                                            RAD_INT("n_vocab", g.n_vocab_all),
                                            RAD_INT("m", w.tok_m),
                                            RAD_STR("codebook", ktqi_codebook_name(w.tok_cb)),
                                            RAD_INT("r16", w.tok_r16)),
                                 ew, 3),
                          {}, { embedding });
        } else {
            op_embed = rw(b,
                          RAD_OP(b, "embed_lookup",
                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", E),
                                            RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                            RAD_INT("vocab_offset", g.vocab_off)),
                                 RAD_WEIGHTS(w.token)),
                          {}, { embedding });
        }
        if (media && g.world > 1 && w.tok_m > 0) return RAD_E_UNSUPPORTED;
        if (media) RAD_ARCH_TRY(mrows.declare(b, g.max_tok, E, embedding));
        if (g.world > 1 && w.tok_m == 0)
            op_embed_ar = decl_all_reduce_exact(b, g, embedding, E, g.max_tok, g.dtype);
        op_en = rmsnorm(b, en, embedding, concat);
        op_hn = rmsnorm(b, hn, hidden, concat);
        /* Single-consumer eh_proj has no fusable pre-op: skip KtqAq so decode stays 1-launch DOT. */
        RAD_ARCH_TRY(i8_eh.declare(b, nm.f("mtp.eh_in"), g.max_tok, 2 * E, concat, { &wt_eh }));
        op_eh = decl_ktq_proj(b, g.max_tok, E, 2 * E, g.dtype, wt_eh, concat, x);
        return op_prev && op_embed && op_en && op_hn && op_eh &&
               (g.world == 1 || w.tok_m > 0 || op_embed_ar)
                   ? RAD_OK
                   : RAD_E_INVAL;
    }

    int declare_join(RadBuilder* b, rad_buf y) {
        const int64_t head_max = std::min(g.max_logit_rows, g.max_tok);
        op_residual = rw(b,
                         RAD_OP(b, "add",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", width),
                                           RAD_STR("dtype", g.dtype)),
                                RAD_NOWEIGHTS),
                         { x, y }, { x });
        op_select = rw(b,
                       RAD_OP(b, "gather_rows",
                              RAD_PARAMS(RAD_RANGE("M", 1, head_max), RAD_INT("n", width),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                       { x }, { hidden });
        op_back = cast(b, hidden, x);
        return op_residual && op_select && op_back ? RAD_OK : RAD_E_INVAL;
    }

    /* `delta`: when non-zero, the draft MoE left its delta in `delta` (and on TP2 exact wire,
     * its all_reduce too if op_arn resolves). Writes the normed hidden directly into `hidden`.
     * Keep op_head without KtqAq because lm_head may use r16 row order (nt.c refuses r16 + aq past T > 8). */
    int declare_head(RadBuilder* b, Names& nm, rad_buf delta = 0) {
        const int64_t head_max = std::min(g.max_logit_rows, g.max_tok);
        op_norm = rmsnorm(b, norm, x, hidden);
        if (delta) {
            op_add = rw(b,
                        RAD_OP(b, "add",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", width),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_NOWEIGHTS),
                        { x, delta }, { x });
            op_addnorm = decl_addnorm_to(b, g, g.wadd, norm, x, delta, hidden);
            op_arn = decl_ar_rmsnorm(b, g, norm, delta, x, hidden);
        }
        if (w.head->is_ktq) {
            op_head = decl_ktq_proj(b, head_max, w.head_vocab, width, g.dtype, *w.head,
                                     hidden, w.logits);
        } else {
            op_head = rw(b,
                         RAD_OP(b, "logits_gemm",
                                RAD_PARAMS(RAD_RANGE("M", 1, head_max),
                                           RAD_INT("n_vocab", w.head_vocab), RAD_INT("n_embd", width),
                                           RAD_STR("dtype", g.dtype)),
                                RAD_WEIGHTS(w.head->w_bf16)),
                         { hidden }, { w.logits });
        }
        if (!op_norm || !op_head || (delta && !op_add)) return RAD_E_INVAL;
        op_head_span = op_head_gather = 0;
        head_span_rows = 0;
        logits_span = 0;
        if (w.head->is_ktqi && w.head->replicated && w.head->r16 && g.world > 1 &&
            rad_op_declared(b, "all_gather")) {
            const int64_t V = w.head_vocab, Vr = V / g.world;
            if (V % (128 * g.world) == 0 && (Vr / 8) % 4 == 0) {
                const int64_t rows = std::min<int64_t>(head_max, KTQI_SPAN_MAX_ROWS);
                logits_span = w.logits_span
                    ? w.logits_span
                    : decl_b(b, nm.f("mtp.logits_span"), RAD_F32, { rows, Vr });
                if (!logits_span) return RAD_E_INVAL;
                op_head_span = decl_ktq_proj_span(b, rows, Vr, width, *w.head, g.rank * Vr, V,
                                                  hidden, logits_span);
                op_head_gather = rw(b, RAD_OP(b, "all_gather",
                                              RAD_PARAMS(RAD_INT("world_size", g.world),
                                                         RAD_RANGE("numel", Vr, rows * Vr),
                                                         RAD_STR("dtype", "f32"),
                                                         RAD_INT("row", Vr / 8)),
                                              RAD_NOWEIGHTS),
                                    { logits_span }, { w.logits });
                if (op_head_span && op_head_gather && rad_op_resolved(b, op_head_span) &&
                    rad_op_resolved(b, op_head_gather))
                    head_span_rows = rows;
                else
                    op_head_span = op_head_gather = 0;
            }
        }
        head_sharded = g.world > 1 && !w.head->replicated;
        if (w.coupled) {
            if (g.max_spec < 1 || g.max_spec > RAD_MTP_COUPLE_MAX_ROUNDS) {
                std::fprintf(stderr, "radiance: bailing_ktq: --draft-coupling on requires "
                                     "1..%d draft rounds (got %d)\n",
                             RAD_MTP_COUPLE_MAX_ROUNDS, g.max_spec);
                return RAD_E_UNSUPPORTED;
            }
            if (!rad_op_declared(b, "mtp_couple_propose") || !rad_op_declared(b, "row_topk") ||
                (head_sharded &&
                 (!rad_op_declared(b, "all_gather") || !rad_op_declared(b, "row_topk_merge")))) {
                std::fprintf(stderr, "radiance: bailing_ktq: --draft-coupling on requires "
                                     "mtp_couple_propose and row_topk%s in a loaded kernel library\n",
                             head_sharded ? " (with all_gather and row_topk_merge)" : "");
                return RAD_E_UNSUPPORTED;
            }
            didx = decl_b(b, nm.f("mtp.didx"), RAD_I32, { g.max_seqs, kCoupleR });
            dval = decl_b(b, nm.f("mtp.dval"), RAD_F32, { g.max_seqs, kCoupleR });
            if (head_sharded) {
                dpairs = decl_b(b, nm.f("mtp.dpairs"), RAD_F32, { g.max_seqs, kCoupleR, 2 });
                dgath  = decl_b(b, nm.f("mtp.dgath"), RAD_F32,
                                { g.max_seqs, (int64_t)g.world * kCoupleR, 2 });
            }
            couple_draws = decl_b(b, nm.f("mtp_couple_draws"), RAD_U32,
                                  { g.max_seqs, RAD_MTP_COUPLE_DRAW_WORDS }, RAD_BUF_PERSIST);
            couple_state = decl_b(b, nm.f("mtp_couple_state"), RAD_U32,
                                  { g.max_spec, g.max_seqs, RAD_MTP_COUPLE_STATE_WORDS },
                                  RAD_BUF_PERSIST);
            if (!didx || !dval || (head_sharded && (!dpairs || !dgath)) ||
                !couple_draws || !couple_state)
                return RAD_E_INVAL;
            op_dtopk = head_sharded
                ? rw(b, RAD_OP(b, "row_topk",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs),
                                          RAD_INT("N", w.head_vocab),
                                          RAD_INT("R", kCoupleR),
                                          RAD_INT("vocab_off", g.vocab_off),
                                          RAD_STR("dtype", "f32")),
                               RAD_NOWEIGHTS),
                     { w.logits }, { didx, dval, dpairs })
                : rw(b, RAD_OP(b, "row_topk",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs),
                                          RAD_INT("N", w.head_vocab),
                                          RAD_INT("R", kCoupleR),
                                          RAD_STR("dtype", "f32")),
                               RAD_NOWEIGHTS),
                     { w.logits }, { didx, dval });
            if (!op_dtopk) return RAD_E_INVAL;
            if (head_sharded) {
                op_dgather = rw(b, RAD_OP(b, "all_gather",
                                          RAD_PARAMS(RAD_INT("world_size", g.world),
                                                     RAD_RANGE("numel", kCoupleR * 2,
                                                               g.max_seqs * kCoupleR * 2),
                                                     RAD_STR("dtype", "f32"),
                                                     RAD_INT("row", kCoupleR * 2)),
                                          RAD_NOWEIGHTS),
                                { dpairs }, { dgath });
                op_dmerge = rw(b, RAD_OP(b, "row_topk_merge",
                                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs),
                                                    RAD_INT("R", kCoupleR),
                                                    RAD_INT("world_size", g.world),
                                                    RAD_STR("dtype", "f32")),
                                         RAD_NOWEIGHTS),
                               { dgath }, { didx, dval });
                if (!op_dgather || !op_dmerge) return RAD_E_INVAL;
            }
            for (int rd = 1; rd <= g.max_spec; ++rd) {
                op_couple[rd - 1] = rw(b, RAD_OP(b, "mtp_couple_propose",
                                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs),
                                                            RAD_INT("n_vocab", g.n_vocab_all),
                                                            RAD_INT("round", rd),
                                                            RAD_INT("max_rounds", g.max_spec)),
                                                 RAD_NOWEIGHTS),
                                       { didx, dval, couple_draws }, { didx, couple_state });
                if (!op_couple[rd - 1]) return RAD_E_INVAL;
            }
            if (rad_op_reads(b, op_couple[g.max_spec - 1], &hidden, 1) < 0) return RAD_E_INVAL;
        }
        RadDrafterDecl dd{};
        dd.name = "mtp";
        dd.kind = RAD_DRAFT_SERIAL;
        dd.depth = g.max_spec;
        dd.proposal = w.coupled ? didx : 0;
        dd.proposal_pitch = w.coupled ? kCoupleR : 1;
        dd.mask_token = -1;
        return rad_declare_drafter(b, &dd);
    }

    static int64_t head_rows(const RadBatch* batch) {
        return batch->draft_pass < 0 ? batch->n_draft_out : batch->n_tok;
    }

    void step_inputs(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok;
        if (batch->draft_pass < 0 && batch->n_out > 0)
            RAD_ISSUE_N(c, op_prev, batch->n_out, RAD_B(w.final_hidden),
                        praw(batch->out_ids, RAD_I32, batch->n_out), brows(hidden, batch->n_out));
        if (w.tok_m > 0)
            RAD_ISSUE_N(c, op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(w.token),
                        RAD_W(w.tok_suh), RAD_W(w.tok_svh), brows(embedding, T));
        else
            RAD_ISSUE_N(c, op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(w.token),
                        brows(embedding, T));
        mrows.step(c, batch, embedding, T);
        if (op_embed_ar) RAD_ISSUE_N(c, op_embed_ar, T * width, brows(embedding, T), RAD_NONE);
        RAD_ISSUE_N(c, op_en, T, brows(embedding, T), RAD_W(en), bcol(concat, 0, width, T));
        RAD_ISSUE_N(c, op_hn, T, brows(hidden, T), RAD_W(hn), bcol(concat, width, width, T));
        i8_eh.issue(c, T);
        issue_ktq_proj(c, op_eh, T, wt_eh, concat, x);
    }

    void step_join(RadCtx* c, const RadBatch* batch, rad_buf y) const {
        const int64_t T = batch->n_tok, L = head_rows(batch);
        RAD_ISSUE_N(c, op_residual, T, brows(x, T), brows(y, T), brows(x, T));
        if (batch->draft_pass < 0) {
            RAD_ISSUE_N(c, op_select, L, RAD_B(x), praw(batch->draft_out_ids, RAD_I32, L),
                        brows(hidden, L));
            RAD_ISSUE_N(c, op_back, L, brows(hidden, L), brows(x, L));
        }
    }

    void step_head(RadCtx* c, const RadBatch* batch, rad_buf delta = 0, bool pend = false) const {
        const int r = batch->draft_pass;
        if (w.coupled && (r == 0 || r > g.max_spec)) {
            rad_step_fail(c, "bailing_ktq MTP coupled round outside the declared draft depth");
            return;
        }
        const int64_t L = head_rows(batch);
        if (w.coupled && (!batch->seq_ids || L < 1 || L > g.max_seqs || batch->n_seq > g.max_seqs)) {
            rad_step_fail(c, "bailing_ktq MTP coupled step requires seq_ids within max_seqs");
            return;
        }
        if (delta && op_arn && ar_wire_is_exact(g, L)) {
            RAD_ISSUE_N(c, op_arn, L, brows(delta, L), brows(x, L), RAD_W(norm), brows(hidden, L));
        } else if (delta && pend && op_addnorm) {
            RAD_ISSUE_N(c, op_addnorm, L, brows(x, L), brows(delta, L), RAD_W(norm),
                        brows(hidden, L));
        } else {
            if (delta && pend)
                RAD_ISSUE_N(c, op_add, L, brows(x, L), brows(delta, L), brows(x, L));
            RAD_ISSUE_N(c, op_norm, L, brows(x, L), RAD_W(norm), brows(hidden, L));
        }
        if (op_head_span && L <= head_span_rows) {
            const int64_t Vr = w.head_vocab / g.world;
            issue_ktq_proj(c, op_head_span, L, *w.head, hidden, logits_span);
            RAD_ISSUE_N(c, op_head_gather, L * Vr, brows(logits_span, L), brows(w.logits, L));
        } else {
            issue_ktq_proj(c, op_head, L, *w.head, hidden, w.logits);
        }
        if (w.coupled) {
            if (head_sharded) {
                RAD_ISSUE_N(c, op_dtopk, L, brows(w.logits, L), brows(didx, L), brows(dval, L),
                            brows(dpairs, L));
                RAD_ISSUE_N(c, op_dgather, L * kCoupleR * 2, brows(dpairs, L), brows(dgath, L));
                RAD_ISSUE_N(c, op_dmerge, L, brows(dgath, L), brows(didx, L), brows(dval, L));
            } else {
                RAD_ISSUE_N(c, op_dtopk, L, brows(w.logits, L), brows(didx, L), brows(dval, L),
                            RAD_NONE);
            }
            const int rd = r < 0 ? 1 : r;
            RAD_ISSUE_N(c, op_couple[rd - 1], L, brows(didx, L), brows(dval, L),
                        praw(batch->seq_ids, RAD_I32, batch->n_seq),
                        brows(couple_draws, L), RAD_B(couple_state));
        }
    }

private:
    rad_op rmsnorm(RadBuilder* b, rad_weight gain, rad_buf in, rad_buf out_buf) const {
        return rw(b,
                  RAD_OP(b, "rmsnorm",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", width),
                                    RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                    RAD_STR("dtype", g.dtype)),
                         RAD_WEIGHTS(gain)),
                  { in }, { out_buf });
    }
    rad_op cast(RadBuilder* b, rad_buf in, rad_buf out_buf) const {
        return cast_op(b, std::min(g.max_logit_rows, g.max_tok), width, g.dtype, g.dtype,
                       in, out_buf);
    }
};

}  /* namespace bailing_ktq */

#endif /* RAD_BLOCK_BAILING_MTP_KTQ_H */
