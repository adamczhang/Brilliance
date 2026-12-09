// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Deadcode and the radiance contributors; OOT adaptations Copyright 2026 keptn42
/* rad_qsa_ktq.h -- thin OOT wrapper around Radiance's QsaIndexer adding chained QSA key-side
 * fusion (`qsa_work_bkey_tail`) without modifying the Radiance SDK header.
 *
 * Controlled by KTQ_FUSE_QSA_WPT (default ON; "=0" reverts to unfused qsa_work + qsa_block_key +
 * qsa_tail_store). Preserves exact ckpt_cut snapshots and the prefill alias bound
 * (T - S <= ring - ratio).
 */
#ifndef RAD_QSA_KTQ_H
#define RAD_QSA_KTQ_H

#include <arch/rad_qsa.h>
#include "ktq_fuse.h"

#include <cstring>

namespace qwen4exp_ktq {

using namespace rad::arch;
using namespace rad::ktq;

struct QsaIndexerKTQ : QsaIndexer {
    rad_op op_wpt = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Config& cfg,
                const Wire& wire, const ActQ& in, rad_kvgroup* bk) {
        RAD_ARCH_TRY(QsaIndexer::declare(b, nm, geom, l, cfg, wire, in, bk));
        op_wpt = 0;
        if (!on()) return RAD_OK;
        /* Brilliance: this tree's stock QsaIndexer declares and issues the same fusion itself
         * (Radiance #892/#893); when it has, its op serves (store_keys falls through to it) and the
         * plugin declares no second copy. */
        if (QsaIndexer::op_wpt) return RAD_OK;
        if (!ktq_fuse_env_on("KTQ_FUSE_QSA_WPT", KTQ_FUSE_QSA_WPT)) return RAD_OK;
        if (std::strcmp(g.dtype, "bf16") != 0) return RAD_OK;
        if ((c.head_dim != 128 && c.head_dim != 256) || c.ratio != 4) return RAD_OK;
        if (c.rot < 2 || c.rot > c.head_dim || (c.rot & 1) != 0) return RAD_OK;
        if (!rad_op_declared(b, "qsa_work_bkey_tail")) return RAD_OK;

        const bool mode_ok = !g.rope_mc ||
                             std::strcmp(g.rope_mode, "mrope") == 0 ||
                             std::strcmp(g.rope_mode, "imrope") == 0;
        if (!mode_ok) return RAD_OK;

        const RadParam ps[] = {
            RAD_RANGE("M", 1, g.max_tok),
            RAD_INT("n", c.head_dim),
            RAD_INT("ratio", c.ratio),
            RAD_INT("ring", c.ring),
            RAD_INT("seqs", g.max_seqs),
            RAD_INT("work", c.max_work),
            RAD_INT("rotary_dim", c.rot),
            /* Brilliance: no `block_size`: the upstream qsa_work_bkey_tail schema (#893, abi/) has
             * none; keptn's libr4d_qwen4moe one, not built here, did. */
            RAD_F64("eps", g.eps),
            RAD_F64("theta", g.theta),
            RAD_F64("scale", g.rope_scale),
            RAD_F64("wadd", g.wadd_qk),
            RAD_STR("dtype", g.dtype),
            RAD_STR("mode", g.rope_mode),
            RAD_STR("sections", g.rope_sections),
        };
        const int n_ps = (int)(sizeof(ps) / sizeof(ps[0])) - (g.rope_mc ? 0 : 2);
        const rad_op h = decl_rotary(b, g, "qsa_work_bkey_tail", ps, n_ps, &w_kn, 1);
        if (h && rad_op_resolved(b, h))
            op_wpt = rw(b, h, {w.qk}, {w.page, w.bpos, w.nc});
        return RAD_OK;
    }

    bool store_keys(RadCtx* c_, const RadBatch* batch, int part = 0) const {
        if (!op_wpt) return QsaIndexer::store_keys(c_, batch, part);

        const int64_t T = batch->n_tok, S = batch->n_seq;
        const bool has_ckpt = (S == 1 && batch->ckpt_cut > 0 && batch->ckpt_cut < T &&
                               batch->ckpt_cu);
        if (has_ckpt) return QsaIndexer::store_keys(c_, batch, part);

        const int64_t nw   = (c.heads + 1) * c.head_dim;
        const int64_t koff = c.heads * c.head_dim;
        const RadKVGroupBatch* bkb = kv_batch(batch, kv_bk);
        const RadKVGroupBatch* tlb = kv_batch(batch, c.kv_tail);
        if (!bkb || !tlb) return false;
        const int64_t tw   = tlb->state_index_pitch > 0 ? tlb->state_index_pitch : 1;
        const int64_t work = (T + c.ratio - 1) / c.ratio + S;
        const bool mc      = g.rope_mc && batch->rope_pos;
        RadOperand bpos    = g.rope_mc ? RAD_B_COL(w.bpos, 0, mc ? 3 : 1) : brows(w.bpos, work);
        if (g.rope_mc) bpos.rows = work;

        if (part == 1) return true;
        if (part == 0 || part == 2) {
            RAD_ISSUE_N(c_, op_wpt, T,
                        bcol_at(w.qk, 0, nw, koff, c.head_dim, T),
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S + 1),
                        kv_cache(c.kv_tail, layer),
                        praw2(tlb->state_index, RAD_I32, S, tw),
                        praw2(bkb->block_table, RAD_I32, S, bkb->block_table_pitch),
                        RAD_W(w_kn),
                        mc ? praw2(batch->rope_pos, RAD_I32, 3, T) : RAD_NONE,
                        brows(w.page, work),
                        bpos,
                        brows(w.nc, S),
                        kv_cache(kv_bk, layer));
        }
        if (part == 2) return true;
        const int64_t max_q = batch->max_q_len > 0 ? batch->max_q_len : T;
        if ((part == 0 || part == 3) && (max_q > c.ring - c.ratio + 1)) {
            RAD_ISSUE_N(c_, op_tail, T,
                        bcol_at(w.qk, 0, nw, koff, c.head_dim, T),
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S + 1),
                        kv_cache(c.kv_tail, layer),
                        praw2(tlb->state_index, RAD_I32, S, tw));
        }
        return true;
    }

    void step_part(RadCtx* c_, const RadBatch* batch, int part) const {
        (void)store_keys(c_, batch, part);
    }

    void store(RadCtx* c_, const ActQ& in, const RadBatch* batch) const {
        if (!on()) return;
        proj.step(c_, in, w.qk, batch->n_tok);
        (void)store_keys(c_, batch);
    }

    void step(RadCtx* c_, const ActQ& in, const RadBatch* batch,
              const int32_t* win_cu = nullptr, int use = kQsaSelect, bool first = true) const {
        if (!on()) return;
        if (!op_wpt) {
            QsaIndexer::step(c_, in, batch, win_cu, use, first);
            return;
        }
        const int64_t T  = batch->n_tok, S = batch->n_seq;
        const int64_t qw = c.heads * c.head_dim;
        const int64_t nw = (c.heads + 1) * c.head_dim;

        if (use == kQsaOnce) use = first ? kQsaSelect : kQsaUnread;
        if (use != kQsaUnread) use = kQsaSelect;
        if (qsa_eager()) use = kQsaSelect;

        proj.step(c_, in, w.qk, T);
        if (use == kQsaSelect) {
            if (op_qprep && T <= qprep_rows && !rope_mixed(batch)) {
                RAD_ISSUE_N(c_, op_qprep, T,
                            RAD_NONE, brows(w.qk, T), RAD_B(w.cos_sin), rope_pos1(batch, T),
                            RAD_NONE, RAD_W(w_qn),
                            RAD_NONE, brows(w.q, T), RAD_NONE);
            } else {
                for (int64_t h = 0; h < c.heads; ++h)
                    RAD_ISSUE_N(c_, op_norm, T,
                                bcol_at(w.qk, 0, nw, h * c.head_dim, c.head_dim, T), RAD_W(w_qn),
                                bcol_at(w.q,  0, qw, h * c.head_dim, c.head_dim, T));
                RAD_ISSUE_N(c_, op_rope, T, brows(w.q, T), rope_posmc(g, batch, T));
            }
        }

        const RadKVGroupBatch* bkb = kv_batch(batch, kv_bk);
        const RadKVGroupBatch* atb = kv_batch(batch, c.kv_attn);
        if (!atb || !store_keys(c_, batch)) return;
        if (!c.emit_sel || use == kQsaUnread) return;

        const int64_t reach = (int64_t)batch->max_ctx_len + batch->n_tok + batch->n_spec + c.ratio;
        int64_t live = reach / c.ratio + 1;
        if (live > c.max_blocks) live = c.max_blocks;
        if (live < 1) live = 1;

        const int64_t PR = c.plane_rows > 0 ? c.plane_rows : T;
        if (T > PR) {
            if (S != 1 || !win_cu) {
                rad_step_fail(c_, "qsa: a step wider than the score plane must be one sequence "
                                  "with its window bounds (RadBuildCtx::max_mixed_tok)");
                return;
            }
            for (int64_t w0 = 0;;) {
                RAD_ISSUE_N(c_, op_score, PR,
                            brow_slice(w.q, w0, PR, qw), kv_cache(kv_bk, layer),
                            praw2(bkb->block_table, RAD_I32, S, bkb->block_table_pitch),
                            praw(win_cu, RAD_I32, 2), brows(w.nc, S),
                            bcol_at(w.score, 0, c.max_blocks, 0, live, PR));
                RAD_ISSUE_N(c_, op_select, PR,
                            bcol_at(w.score, 0, c.max_blocks, 0, live, PR),
                            praw2(atb->block_table, RAD_I32, S, atb->block_table_pitch),
                            brows(w.nc, S), praw(batch->positions + w0, RAD_I32, PR),
                            praw(win_cu, RAD_I32, 2),
                            brow_slice(w.sel, w0, PR, c.topk + 1), brow_slice(w.nsel, w0, PR, 1),
                            brow_slice(w.sequ, w0, PR, 1));
                if (w0 + PR >= T) break;
                w0 = w0 + PR + PR <= T ? w0 + PR : T - PR;
            }
            return;
        }
        RAD_ISSUE_N(c_, op_score, T,
                    brows(w.q, T), kv_cache(kv_bk, layer),
                    praw2(bkb->block_table, RAD_I32, S, bkb->block_table_pitch),
                    praw(batch->cu_seqlens, RAD_I32, S + 1), brows(w.nc, S),
                    bcol_at(w.score, 0, c.max_blocks, 0, live, T));
        RAD_ISSUE_N(c_, op_select, T,
                    bcol_at(w.score, 0, c.max_blocks, 0, live, T),
                    praw2(atb->block_table, RAD_I32, S, atb->block_table_pitch),
                    brows(w.nc, S), praw(batch->positions, RAD_I32, T),
                    praw(batch->cu_seqlens, RAD_I32, S + 1),
                    brows(w.sel, T), brows(w.nsel, T), brows(w.sequ, T));
    }
};

}  /* namespace qwen4exp_ktq */

#endif /* RAD_QSA_KTQ_H */
