// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance arch/common (v2.9.0), modified for KTQ.
/* rad_block_mlp_ktq.h -- SwiGLU feed-forward block, one stacked KTQ gate_up GEMM.
 *
 * Derived from Radiance arch/common/rad_block_mlp.h: the importer stacks gate and up
 * projections into one weight (ktqquant ffn_gate_up rule: gate in rows [0, n_ff) on suh,
 * up in rows [n_ff, 2*n_ff) on suh.1). One stacked KTQ dense op (N = 2*n_ff) feeds
 * silu_mul and op_down, keeping RMSNorm, silu_mul, all-reduce, and residual add.
 * The residual add can fold into the next block norm, and this norm can fold the previous add (ktq_fuse.h). */
#ifndef RAD_BLOCK_MLP_KTQ_H
#define RAD_BLOCK_MLP_KTQ_H

#include <arch/rad_arch.h>
#include <arch/rad_linear.h>
#include "ktq_dense_op.h"
#include "ktq_fuse.h"

#include <cmath>

namespace rad::ktq {

using namespace rad::arch;

struct MlpKTQ {
    struct Wire {
        rad_buf x    = 0;   /* [max_tok, n_embd] the residual stream */
        rad_buf h    = 0;   /* [max_tok, n_embd] normed input, then down output */
        rad_buf gate_up = 0; /* [max_tok, 2*n_ff] the stacked gate | up */
        rad_buf ffn  = 0;   /* [max_tok, n_ff] */
        KtqAqBuf* aq = nullptr;   /* AQ's shared row buffer (ktq_dense_op.h) */
        KtqNtPrepBuf* nt_prep = nullptr;   /* shared multi-plane f16 rotation buffer */
    };

    struct Src {
        const char* norm = nullptr;   /* post_attention_layernorm.weight */
        const char* gate = nullptr;   /* mlp.gate_proj -- map_concat with up into the stacked weight */
        const char* up   = nullptr;   /* mlp.up_proj */
        const char* down = nullptr;
    };

    Geom g{};
    Wire w{};
    int  layer = 0;

    rad_weight w_norm = 0;
    KtqDenseWeight wt_gate_up{}, wt_down{};
    KtqAq aq_in{}, aq_down{};   /* AQ: the norm for gate_up (its two planes), silu_mul for down */
    KtqNtPrep prep_in{}, prep_down{}; /* fused rmsnorm / silu_mul + f16 rotation fallback */
    KtqI8In i8_in{}, i8_down{};   /* int8 weights (ktq_dense_op.h): gate_up's pair from h, down's from ffn */

    rad_op op_norm = 0, op_gate_up = 0, op_act = 0, op_down = 0, op_ar = 0, op_add = 0;
    rad_op op_addnorm = 0;   /* ktq_fuse.h addnorm: the previous block's add and this norm, 0 if not served */
    /* TP2 exact-wire fused all_reduce + add + rmsnorm (ktq_fuse.h ar_rmsnorm) for the previous block's all-reduce,
     * declared with declare's want_arn; 0 if not served */
    rad_op op_arn = 0;
    /* this step's rows take op_arn: the rows the AQ site does not take on xb/int8, on the exact wire */
    bool arn_at(int64_t T) const {
        return op_arn && ar_wire_is_exact(g, T) &&
               !(aq_in.xb_at(T) || (aq_in.op && T >= aq_in.min_rows));
    }
    /* Optional row bounds on folding all_reduce into the next block's op_arn (0 = unbounded). */
    int64_t ar_out_min_rows = 0;
    int64_t ar_out_max_rows = 0;
    /* Optional pre-AR weight prefetch (decl_prefetch, rad_arch.h) issued immediately before op_ar. */
    rad_op     op_pf = 0;
    rad_weight pf_w  = 0;
    /* Set before declare: capped SiTU (`situ_mul`, BF16 plane only, no Aq/NtPrep pre-stage). */
    bool   situ = false;
    double situ_gate_cap = 0.0, situ_up_cap = 0.0;
    /* Set before declare: overlap level for issue_ar's all-reduce collective (0 = none). */
    int    ar_overlap = 0;
    rad_op op_ar_ov = 0;

    struct Beside {
        rad_op     op_pf = 0;
        rad_weight w     = 0;
        int64_t    pf_h  = 1;
    };

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                 const Src& src, bool want_arn = false, double swiglu_limit = 0.0);
    /* pend: the previous block left its residual add to this norm; defer: leave this block's to the next;
     * pend_ar: the previous block left its all-reduce too (the caller asked arn_at); skip_ar: leave this block's
     * all-reduce to the next block's op_arn (needs defer) */
    void step(RadCtx* c, const RadBatch* batch, bool pend = false, bool defer = false,
              const Beside* beside = nullptr, bool pend_ar = false, bool skip_ar = false) const;
    /* the same over the stream's first `rows` rows: a trunk layer runs the batch's every token, the dense MTP head's
     * leg only its draft rows (rad_block_mtp_ktq.h; MoeQKTQ::step_rows is the routed twin) */
    void step_rows(RadCtx* c, int64_t rows, bool pend = false, bool defer = false,
                   const Beside* beside = nullptr, bool pend_ar = false, bool skip_ar = false) const;
    /* One row slice of the whole block; `rows <= 0` means the rest of the step. */
    void slice(RadCtx* c, int64_t T, int64_t r0, int64_t rows, bool pend = false, bool defer = false,
               const Beside* beside = nullptr, bool pend_ar = false, bool skip_ar = false) const;
    /* The slice in its parts, for a caller that runs the norm and tail elsewhere. */
    void body(RadCtx* c, int64_t T, int64_t r0, int64_t rows) const;
    void tail(RadCtx* c, int64_t r0, int64_t rows, bool defer = false,
              const Beside* beside = nullptr, bool skip_ar = false) const;
    /* The block's all-reduce over rows [r0, r0 + rows) of the output, at `ar_overlap` where declared. */
    void issue_ar(RadCtx* c, int64_t r0, int64_t rows) const {
        if (op_ar_ov || op_ar)
            RAD_ISSUE_N(c, op_ar_ov ? op_ar_ov : op_ar, rows * g.n_embd,
                        brow_slice(w.h, r0, rows, g.n_embd), RAD_NONE);
    }

private:
    void body_impl(RadCtx* c, int64_t r0, int64_t rows, const KtqAq* aqi,
                   const KtqNtPrep* prepi, bool allow_xb) const;
};

inline int MlpKTQ::declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                           const Src& src, bool want_arn, double swiglu_limit) {
    if (!std::isfinite(swiglu_limit) || swiglu_limit < 0.0) return RAD_E_INVAL;
    if (situ && swiglu_limit > 0.0) return RAD_E_INVAL;
    const double gate_cap = situ_gate_cap > 0.0 ? situ_gate_cap : 4.0;
    const double up_cap   = situ_up_cap > 0.0 ? situ_up_cap : 25.0;
    if (situ && (!(situ_gate_cap >= 0.0) || !(situ_up_cap >= 0.0) ||
                 !(gate_cap > 0.0) || !(up_cap > 0.0) ||
                 !std::isfinite(gate_cap) || !std::isfinite(up_cap)))
        return RAD_E_INVAL;

    g = geom; w = wire; layer = l;

    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l), src.norm));
    /* The stacked entry is sized by map_concat (spec section 2.4: the checkpoint's gate and up
     * concatenated along dim 0); its data is the ktqi import's stacked gate|up. */
    RAD_ARCH_TRY(map_concat(b, nm.f("blk.%d.ffn_gate_up.weight", l), { src.gate, src.up }, 0));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_down.weight", l), src.down));

    w_norm = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l), RAD_F32, {g.n_embd},
                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));

    /* stacked gate | up: row-sharded as two parts, so each rank holds its slice of gate AND of up
     * (N = 2 * g.n_ff per rank; the kernel's stacked path reads the suh.1 plane for the up half) */
    const int64_t gu_parts[2] = {g.n_ff, g.n_ff};
    RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.ffn_gate_up.weight", l), 2 * g.n_ff, g.n_embd,
                                 RAD_SHARD_ROW, grp_layer(l), 2, gu_parts, &wt_gate_up, g.world));

    /* down projection: col-sharded, N = g.n_embd, K = g.n_ff */
    RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.ffn_down.weight", l), g.n_embd, g.n_ff,
                                 RAD_SHARD_COL, grp_layer(l), 0, nullptr, &wt_down, g.world));

    op_norm = rw(b, RAD_OP(b, "rmsnorm",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
                     RAD_WEIGHTS(w_norm)),
                 {w.x}, {w.h});
    op_addnorm = decl_addnorm(b, g, g.wadd, w_norm, w.x, w.h);

    if (want_arn) op_arn = decl_ar_rmsnorm(b, g, w_norm, w.h, w.x, w.h);
    const bool suppress_f16_for_arn =
        op_arn && g.world == 2 && g.wire_exact && w.aq && w.aq->name_f16 != nullptr;
    if (suppress_f16_for_arn) {
        const char* saved_f16 = w.aq->name_f16;
        w.aq->name_f16 = nullptr;
        RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd, g.act_dtype, {&wt_gate_up}, w.aq, w.x,
                                   0, w_norm, 0));
        w.aq->name_f16 = saved_f16;
    } else {
        RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd, g.act_dtype, {&wt_gate_up}, w.aq, w.x,
                                   0, w_norm, 0));
    }
    if (ktq_fuse_on(KTQ_FUSE_ADDNORM)) aq_in.declare_res(b, w.h);   /* the previous block's add (ktq_fuse.h) */
    if (w.nt_prep) {
        RAD_ARCH_TRY(prep_in.declare(b, g.max_tok, g.n_embd, g.act_dtype, {&wt_gate_up}, w.nt_prep, w.x,
                                     aq_in.op ? &aq_in : nullptr, "rmsnorm", g.eps, g.wadd, 0, w_norm, 0));
        if (ktq_fuse_on(KTQ_FUSE_ADDNORM)) prep_in.declare_res(b, w.h);
        prep_in.declare_plain(b, w.h);
    }
    RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.ffn_in", l), g.max_tok, g.n_embd, w.h, {&wt_gate_up}));
    op_gate_up = decl_ktq_proj(b, g.max_tok, 2 * g.n_ff, g.n_embd, g.dtype, wt_gate_up, w.h, w.gate_up, &aq_in, 0,
                               prep_in.op ? &prep_in : nullptr);

    if (situ) {
        op_act = rw(b, RAD_OP(b, "situ_mul",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff),
                                   RAD_F64("gate_cap", gate_cap), RAD_F64("up_cap", up_cap),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {w.gate_up}, {w.ffn});
    } else if (swiglu_limit > 0.0) {
        op_act = rw(b, RAD_OP(b, "swiglu_clamped",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff),
                                   RAD_F64("limit", swiglu_limit), RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {w.gate_up}, {w.ffn});
    } else {
        op_act = rw(b, RAD_OP(b, "silu_mul",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {w.gate_up}, {w.ffn});
    }

    if (!situ) {
        const char* down_pre = swiglu_limit > 0.0 ? "swiglu_clamped" : "silu_mul";
        if (w.aq && ktq_act_is_twopass_prefill_str(wt_down.act)) {
            const bool prev_f16w = w.aq->allow_f16_weights;
            w.aq->allow_f16_weights = true;
            const int rc_aqd = aq_down.declare(b, g.max_tok, g.n_ff, down_pre, 0.0, 0.0, g.act_dtype,
                                               {&wt_down}, w.aq, w.gate_up, 0, 0, 0, true, swiglu_limit);
            w.aq->allow_f16_weights = prev_f16w;
            RAD_ARCH_TRY(rc_aqd);
        } else {
            RAD_ARCH_TRY(aq_down.declare(b, g.max_tok, g.n_ff, down_pre, 0.0, 0.0, g.act_dtype,
                                         {&wt_down}, w.aq, w.gate_up, 0, 0, 0, true, swiglu_limit));
        }
        if (w.nt_prep && w.nt_prep->width >= g.n_ff)
            RAD_ARCH_TRY(prep_down.declare(b, g.max_tok, g.n_ff, g.act_dtype, {&wt_down}, w.nt_prep, w.gate_up,
                                           &aq_down, down_pre, 0.0, 0.0, 0, 0, 0, true, swiglu_limit));
    }
    RAD_ARCH_TRY(i8_down.declare(b, nm.f("blk.%d.ffn_down_in", l), g.max_tok, g.n_ff, w.ffn, {&wt_down}));
    op_down = decl_ktq_proj(b, g.max_tok, g.n_embd, g.n_ff, g.dtype, wt_down, w.ffn, w.h, &aq_down, 0,
                            prep_down.op ? &prep_down : nullptr);

    if (g.world > 1)
        op_ar = rw(b, RAD_OP(b, "all_reduce",
                       RAD_PARAMS(RAD_INT("world_size", g.world),
                                  RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                  RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                                  RAD_INT("min_bytes", g.wire_min_bytes)),
                       RAD_NOWEIGHTS),
                   {w.h}, {w.h});
    if (g.world > 1 && ar_overlap > 0)
        op_ar_ov = decl_all_reduce_overlap(b, g, w.h, ar_overlap);

    op_add = rw(b, RAD_OP(b, "add",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                               RAD_STR("dtype", g.dtype)),
                    RAD_NOWEIGHTS),
                {w.x, w.h}, {w.x});

    if (!w_norm || !op_norm || !op_gate_up || !op_act || !op_down ||
        (g.world > 1 && !op_ar) || !op_add)
        return RAD_E_INVAL;

    return RAD_OK;
}

inline void MlpKTQ::step(RadCtx* c, const RadBatch* batch, bool pend, bool defer,
                         const Beside* beside, bool pend_ar, bool skip_ar) const {
    if (!beside && op_pf && pf_w) {
        const int64_t pf_h =
            (batch->phase == RAD_PHASE_DECODE && batch->n_tok <= 32) ? 1 : INT64_MAX;
        const Beside auto_b{ op_pf, pf_w, pf_h };
        step_rows(c, batch->n_tok, pend, defer, &auto_b, pend_ar, skip_ar);
        return;
    }
    step_rows(c, batch->n_tok, pend, defer, beside, pend_ar, skip_ar);
}

inline void MlpKTQ::body_impl(RadCtx* c, int64_t r0, int64_t rows, const KtqAq* aqi,
                               const KtqNtPrep* prepi, bool allow_xb) const {
    if (r0 == 0 && allow_xb) {
        i8_in.issue(c, rows);
        issue_ktq_proj(c, op_gate_up, rows, wt_gate_up, w.h, w.gate_up, aqi, prepi);
        const KtqAq* aqd = aq_down.issue(c, rows);
        const KtqNtPrep* prepd = aqd ? nullptr : prep_down.issue(c, rows);
        if (!aqd && !prepd) RAD_ISSUE_N(c, op_act, rows, brows(w.gate_up, rows), brows(w.ffn, rows));
        i8_down.issue(c, rows);
        issue_ktq_proj(c, op_down, rows, wt_down, w.ffn, w.h, aqd, prepd);
        return;
    }
    i8_in.issue_rows(c, r0, rows);
    issue_ktq_proj_rows(c, op_gate_up, rows, r0, wt_gate_up, w.h, g.n_embd, w.gate_up, 2 * g.n_ff,
                        aqi, -1, prepi);
    const KtqAq* aqd = (r0 == 0 && allow_xb) ? aq_down.issue(c, rows) : aq_down.issue_rows(c, r0, rows);
    const KtqNtPrep* prepd = aqd ? nullptr
                                 : ((r0 == 0 && allow_xb) ? prep_down.issue(c, rows)
                                                          : prep_down.issue_rows(c, r0, rows));
    if (!aqd && !prepd)
        RAD_ISSUE_N(c, op_act, rows, brow_slice(w.gate_up, r0, rows, 2 * g.n_ff),
                    brow_slice(w.ffn, r0, rows, g.n_ff));
    i8_down.issue_rows(c, r0, rows);
    issue_ktq_proj_rows(c, op_down, rows, r0, wt_down, w.ffn, g.n_ff, w.h, g.n_embd, aqd, -1, prepd);
}

inline void MlpKTQ::body(RadCtx* c, int64_t T, int64_t r0, int64_t rows) const {
    (void)T;
    if (rows <= 0) return;
    body_impl(c, r0, rows, nullptr, nullptr, r0 == 0);
}

inline void MlpKTQ::tail(RadCtx* c, int64_t r0, int64_t rows, bool defer,
                         const Beside* beside, bool skip_ar) const {
    if (rows <= 0) return;
    if (op_ar) {
        if (beside && beside->op_pf && beside->w)
            prefetch_beside(c, beside->op_pf, beside->w, beside->pf_h);
        else if (!beside && op_pf && pf_w)
            prefetch_beside(c, op_pf, pf_w, rows);
        const bool fold_ar = skip_ar &&
                             (ar_out_min_rows <= 0 || rows >= ar_out_min_rows) &&
                             (ar_out_max_rows <= 0 || rows <= ar_out_max_rows);
        if (!fold_ar) RAD_ISSUE_N(c, op_ar, rows * g.n_embd, brow_slice(w.h, r0, rows, g.n_embd), RAD_NONE);
    }
    if (!defer)
        RAD_ISSUE_N(c, op_add, rows, brow_slice(w.x, r0, rows, g.n_embd),
                    brow_slice(w.h, r0, rows, g.n_embd), brow_slice(w.x, r0, rows, g.n_embd));
}

inline void MlpKTQ::slice(RadCtx* c, int64_t T, int64_t r0, int64_t rows, bool pend, bool defer,
                          const Beside* beside, bool pend_ar, bool skip_ar) const {
    if (rows <= 0) rows = T - r0;
    if (rows <= 0) return;
    const KtqAq* aqi = nullptr;
    const KtqNtPrep* prepi = nullptr;
    if (r0 == 0) {
        if (pend && pend_ar && arn_at(rows)) {
            RAD_ISSUE_N(c, op_arn, rows, brows(w.h, rows), brows(w.x, rows), RAD_W(w_norm), brows(w.h, rows));
            prepi = prep_in.issue_plain(c, rows);
        } else {
            aqi = issue_in_norm_prep(c, rows, pend, op_add, op_addnorm, op_norm, aq_in, prep_in,
                                     w.x, w.h, w_norm, &prepi);
        }
        body_impl(c, 0, rows, aqi, prepi, true);
    } else {
        if (pend && !op_addnorm) {
            RAD_ISSUE_N(c, op_add, rows, brow_slice(w.x, r0, rows, g.n_embd),
                        brow_slice(w.h, r0, rows, g.n_embd), brow_slice(w.x, r0, rows, g.n_embd));
            pend = false;
        }
        if (!pend) {
            aqi = aq_in.issue_rows(c, r0, rows);
            if (!aqi) prepi = prep_in.issue_rows(c, r0, rows);
        }
        if (!aqi && !prepi) {
            if (pend)
                RAD_ISSUE_N(c, op_addnorm, rows, brow_slice(w.x, r0, rows, g.n_embd),
                            brow_slice(w.h, r0, rows, g.n_embd), RAD_W(w_norm),
                            brow_slice(w.h, r0, rows, g.n_embd));
            else
                RAD_ISSUE_N(c, op_norm, rows, brow_slice(w.x, r0, rows, g.n_embd), RAD_W(w_norm),
                            brow_slice(w.h, r0, rows, g.n_embd));
        }
        body_impl(c, r0, rows, aqi, prepi, false);
    }
    tail(c, r0, rows, defer, beside, skip_ar);
}

inline void MlpKTQ::step_rows(RadCtx* c, int64_t T, bool pend, bool defer,
                              const Beside* beside, bool pend_ar, bool skip_ar) const {
    slice(c, T, 0, T, pend, defer, beside, pend_ar, skip_ar);
}

}  /* namespace rad::ktq */

#endif /* RAD_BLOCK_MLP_KTQ_H */
