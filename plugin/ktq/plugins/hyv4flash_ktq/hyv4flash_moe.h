// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
/* hyv4flash_moe.h -- Hy4-flash's feed-forward: layer 0's dense MLP and the latent MoE of the rest.
 *
 *   dense   y = rmsnorm(down(silu(gate(x)) * up(x)))                       (post_fc2_norm)
 *   MoE     the router scores x in f32 (sigmoid, the correction bias for the selection only,
 *           top-k normalised, times routed_scaling_factor); the routed experts run in the latent
 *           (routed_expert_down_proj in front, routed_expert_up_proj behind) with the clamped
 *           SwiGLU (gate <= limit, |up| <= limit); the shared expert reads x and is unclamped;
 *           y = rmsnorm(routed + shared)                                    (combine_output_norm)
 *
 * The routed arm is MoeFP8 at the latent's width (nemotronh's LatentMoe arrangement): its input is
 * latent_in's output, its router reads x over Config::router_k, and its gather writes the routed
 * sum back into the latent plane, which latent_out widens. Its router is GlmRouter's, so it
 * declares the router as `blk.<l>.glm_router.weight` / `.correction`. */
#ifndef HYV4FLASH_MOE_H
#define HYV4FLASH_MOE_H

#include "rad_block_moe_q_ktq.h"

#include "hyv4flash_common.h"

namespace hyv4flash {
using MoeFP8 = rad::ktq::MoeQKTQ;

/* A gated MLP over `x`: gate and up fused (gate rows first), SiLU, down. `ff_w` is this rank's
 * share of the width: gate_up's rows of each half (RAD_SHARD_ROW over two row parts), down's
 * columns (RAD_SHARD_COL); its output is the rank's partial sum. */
struct GatedMlp {
    Lin gate_up{}, down{};
    GateQuantFP8 act{};
    rad_buf gu = 0;
    ActFP8 ff{};
    /* The product's rotated int8 codes written by the gate itself (gated_had_quant_i8g,
     * fused_quant_on), where down is rotated int8 and libr4d serves it: `ff` carries the codes and
     * down declares no quantiser. Byte-identical to silu_mul followed by had_quant_act_i8g. */
    bool gfuse = false;
    /* The same fold one launch further (decl_gated_fold_iqr, `gemm_nt_q_gated` at i8a8h): the
     * gate_up GEMM's epilogue writes the codes the pair's gated_had_quant_i8g writes, for the rows
     * that row serves (M <= 16, `gated_rows`), and the pair stays for the longer ones. Declared
     * over an IQR gate_up weight only: gemm_iqr_gated decodes that layout. Byte-identical to the
     * pair (radiance:docs/OPS.md, "gemm_nt_q_gated"; K-23). It writes the codes only, like the fused gate
     * it replaces. */
    rad_op  op_gated = 0;
    int64_t gated_rows = 0;
    rad::ktq::KtqAq aq_in{}, aq_down{};
    rad::ktq::KtqNtPrep prep_in{};
    /* `feed`: gate_up reads the codes that linear wrote of the same input (Lin::feed). */
    int declare(RadBuilder* b, Names& nm, const Geom& g, const Shape& s, int l, const char* gu_name,
                const char* dn_name, const char* mp, int64_t ff_w, rad_buf x, rad_buf y,
                rad_buf gu_buf, rad_buf ff_buf, const Lin* feed = nullptr,
                const ActFP8* in_codes = nullptr, rad_buf* ff_slot = nullptr,
                const char* ff_name = "dense_ff") {
        gu = gu_buf;
        ff = ActFP8{};
        ff.x = ff_buf;
        ActFP8 in{};
        in.x = x;
        const auto grp = grp_layer(l);
        gate_up.feed = feed;
        gate_up.fed_codes = in_codes;   /* the junction's codes of x (G-3b), taken where the form matches */
        if (!gate_up.ktq_weight_ready) {
            RAD_ARCH_TRY(gate_up.declare_weight(b, nm, g, gu_name, 2 * ff_w, s.n_embd, RAD_SHARD_ROW,
                                                grp, { nm.ckpt("%s.gate_proj.weight", mp),
                                                       nm.ckpt("%s.up_proj.weight", mp) },
                                                { ff_w, ff_w }));
        }
        if (gate_up.is_ktq() && !gate_up.ktq_aq && !gate_up.ktq_prep) {
            if (Codes* cs = codes_of(b)) {
                RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, s.n_embd, "none", 0.0, 0.0, RAD_BF16,
                                           { &gate_up.ktq }, &cs->ktq_aq, x, 0, 0, 0));
                RAD_ARCH_TRY(prep_in.declare(b, g.max_tok, s.n_embd, RAD_BF16, { &gate_up.ktq },
                                             &cs->ktq_prep, x, &aq_in));
                gate_up.ktq_aq = aq_in.any() ? &aq_in : nullptr;
                gate_up.ktq_aq_plane = 0;
                gate_up.ktq_prep = prep_in.op ? &prep_in : nullptr;
            }
        }
        RAD_ARCH_TRY(gate_up.declare(b, nm, g, gu_name, 2 * ff_w, s.n_embd, RAD_SHARD_ROW, grp,
                                     { nm.ckpt("%s.gate_proj.weight", mp),
                                       nm.ckpt("%s.up_proj.weight", mp) },
                                     in, gu, 0, { ff_w, ff_w }));
        gate_up.fed_codes = nullptr;
        const char* dw = nm.f("%s.weight", dn_name);
        RAD_ARCH_TRY(map_linear(b, dw, { nm.ckpt("%s.down_proj.weight", mp) }));
        down.mapped = true;
        RAD_ARCH_TRY(down.declare_weight(b, nm, g, dn_name, s.n_embd, ff_w, RAD_SHARD_COL, grp,
                                         { nm.ckpt("%s.down_proj.weight", mp) }));
        if (down.is_ktq()) {
            gfuse = false;
            if (ff_slot && !*ff_slot) {
                *ff_slot = decl_b(b, nm.f("%s", ff_name), RAD_BF16, { g.max_tok, ff_w });
                if (!*ff_slot) return RAD_E_INVAL;
            }
            if (ff_slot) ff.x = *ff_slot;
            RAD_ARCH_TRY(act.declare(b, g, gu, ff, ff_w, "silu"));
            if (Codes* cs = codes_of(b)) {
                RAD_ARCH_TRY(aq_down.declare(b, g.max_tok, ff_w, "silu_mul", 0.0, 0.0, RAD_BF16,
                                             { &down.ktq }, &cs->ktq_aq, gu, 0, 0, 0));
                down.ktq_aq = aq_down.any() ? &aq_down : nullptr;
                down.ktq_aq_plane = 0;
            }
            RAD_ARCH_TRY(down.declare(b, nm, g, dn_name, s.n_embd, ff_w, RAD_SHARD_COL, grp,
                                      { nm.ckpt("%s.down_proj.weight", mp) }, ff, y));
            return RAD_OK;
        }
        const CodeForm fd = code_form(b, dw);
        gfuse = fused_quant_on() && fd.rot && ff_w % fd.g8 == 0 &&
                rad_op_declared(b, "gated_had_quant_i8g");
        if (gfuse) {
            Codes* cs = codes_of(b);
            const Codes::Pair* pr = cs ? cs->get(ff_w, fd.g8, "gated") : nullptr;
            if (!pr) return RAD_E_INVAL;
            ff.q8 = pr->q8;
            ff.s8 = pr->s8;
            ff.g8 = fd.g8;
            ff.q8_fed = ff.q8_rot = true;
            Geom gq = g;
            gq.w_bf16 = false;
            act = GateQuantFP8{};
            /* Only the codes: nothing reads the bf16 product. */
            ActFP8 ffa = ff;
            if (!ffa.x) ffa.x = gu; /* stock GateQuant::declare requires non-zero a.x even when bf16_out=false */
            if (act.declare(b, gq, gu, ffa, ff_w, "silu", 0, false) != RAD_OK || !act.op || act.want_x) {
                gfuse = false;
                ff = ActFP8{};
                ff.x = ff_buf;
                act = GateQuantFP8{};
            } else {
                act.a.x = ff.x;
            }
        }
        /* The product plane (P-11b): only the unfused pair reads or writes it, so it is declared
         * here, where the form is settled, and once for the model -- `ff_slot` is the model's, and
         * the first layer that needs the plane declares it for every later one. Both gated MLPs of
         * the model work this way: the dense one (`dense_ff`) and the shared expert of a MoE layer
         * (`moe.shared_ff`), which is a second width and so a second slot. A model that folds every
         * gate of a width charges the arena nothing for it, which is the point: charged for the
         * whole program, the plane sat in the fixed region and cost its size at every step size. */
        if (!gfuse && ff_slot && !*ff_slot) {
            *ff_slot = decl_b(b, nm.f("%s", ff_name), RAD_BF16, { g.max_tok, ff_w });
            if (!*ff_slot) return RAD_E_INVAL;
            ff.x = *ff_slot;
        }
        if (!gfuse) RAD_ARCH_TRY(act.declare(b, g, gu, ff, ff_w, "silu"));
        /* The fold: gate_up, the gate and the codes of the product in one epilogue (the rule every
         * gated MLP shares, gated_fold_iqr_ok). Declared beside the pair, after `act`, so the codes
         * it writes exist; the gate write the codes alone (the fold has no bf16 product) and the
         * library must serve the op (a CPU-only engine keeps the pair). A gate_up whose input codes
         * are fed (the shared expert behind the latent linear, Lin::feed) declares no quantiser, so
         * the fold reads the producer's pair; the others quantise their input in front of it. */
        const ActFP8 in_fold = gate_up.with_codes(in);
        if (gfuse && !act.want_x && gate_up.iqr && in_fold.q8 && in_fold.q8_rot &&
            ff.q8 && ff.q8_rot && rad_op_declared(b, "gemm_nt_q_gated"))
            op_gated = decl_gated_fold_iqr(b, g.max_tok, gate_up.N, gate_up.K, gate_up.w,
                                           gate_up.ws, { in_fold.q8, in_fold.s8 },
                                           { ff.q8, ff.s8 }, &gated_rows);
        down.fed_codes = gfuse ? &ff : nullptr;
        RAD_ARCH_TRY(down.declare(b, nm, g, dn_name, s.n_embd, ff_w, RAD_SHARD_COL, grp,
                                  { nm.ckpt("%s.down_proj.weight", mp) }, ff, y));
        down.fed_codes = nullptr;
        return RAD_OK;
    }
    /* Whether the fold serves rows [r0, r0 + n) (op_gated, gated_rows). */
    bool folds(int64_t n) const { return op_gated && n > 0 && n <= gated_rows; }
    /* gate_up, the gate and its quantiser over rows [r0, r0 + n): the fold where it serves these
     * rows, the pair otherwise. */
    void gate(RadCtx* c, const ActFP8& in, int64_t T, int64_t r0, int64_t n) const {
        if (folds(n)) {
            const ActFP8 a = gate_up.with_codes(in);
            gate_up.quantise(c, a, T, r0, n);   /* nothing when the codes are fed */
            RAD_ISSUE_N(c, op_gated, n, brow_slice(a.q8, r0, n, gate_up.K),
                        brow_slice(a.s8, r0, n, gate_up.K / a.g8), RAD_W(gate_up.w),
                        RAD_W(gate_up.ws), brow_slice(ff.q8, r0, n, down.K),
                        brow_slice(ff.s8, r0, n, down.K / ff.g8));
            return;
        }
        gate_up.step(c, in, gu, T, r0, n);
        act.step(c, gu, T, r0, n);
    }
    void step_ex(RadCtx* c, rad_buf x, rad_buf y, int64_t T,
                 const rad::ktq::KtqAq* ext_aq = nullptr,
                 const rad::ktq::KtqNtPrep* ext_prep = nullptr) const {
        ActFP8 in{};
        in.x = x;
        if (gate_up.is_ktq()) {
            const rad::ktq::KtqAq* aqi = ext_aq ? ext_aq : aq_in.issue(c, T);
            const rad::ktq::KtqNtPrep* prepi = aqi ? nullptr : (ext_prep ? ext_prep : prep_in.issue(c, T));
            gate_up.step_ktq(c, x, gu, T, 0, T, -1, aqi, prepi);
            if (!down.is_ktq()) act.step(c, gu, T, 0, T);
        } else if (down.is_ktq()) {
            gate_up.step(c, in, gu, T, 0, T);
        } else {
            gate(c, in, T, 0, T);
        }
        if (down.is_ktq()) {
            const rad::ktq::KtqAq* aqd = aq_down.issue(c, T);
            if (!aqd) act.step(c, gu, T, 0, T);
            down.step_ktq(c, ff.x, y, T, 0, T, -1, aqd, nullptr);
        } else {
            down.step(c, ff, y, T);
        }
    }
    void step(RadCtx* c, rad_buf x, rad_buf y, int64_t T) const {
        step_ex(c, x, y, T);
    }
    /* Stage `k` of step() (SharedSide issues them apart): 0 the fold where it serves the T rows,
     * gate_up otherwise; 1 the gate, nothing after the fold; 2 down. The three in turn issue what
     * step() issues, launch for launch. */
    void stage(RadCtx* c, rad_buf x, rad_buf y, int64_t T, int k,
               const rad::ktq::KtqAq* ext_aq = nullptr,
               const rad::ktq::KtqNtPrep* ext_prep = nullptr) const {
        ActFP8 in{};
        in.x = x;
        if (k == 0) {
            if (gate_up.is_ktq()) {
                const rad::ktq::KtqAq* aqi = ext_aq ? ext_aq : aq_in.issue(c, T);
                const rad::ktq::KtqNtPrep* prepi =
                    aqi ? nullptr : (ext_prep ? ext_prep : prep_in.issue(c, T));
                gate_up.step_ktq(c, x, gu, T, 0, T, -1, aqi, prepi);
            } else if (!down.is_ktq() && folds(T)) {
                gate(c, in, T, 0, T);
            } else {
                gate_up.step(c, in, gu, T, 0, T);
            }
        } else if (k == 1) {
            if (down.is_ktq()) {
                if (!aq_down.takes(T)) act.step(c, gu, T, 0, T);
            } else if (!folds(T)) {
                act.step(c, gu, T, 0, T);
            }
        } else {
            if (down.is_ktq()) {
                const rad::ktq::KtqAq* aqd = aq_down.issue(c, T);
                down.step_ktq(c, ff.x, y, T, 0, T, -1, aqd, nullptr);
            } else {
                down.step(c, ff, y, T);
            }
        }
    }
    /* Whether the arm writes only buffers of its own: neither linear quantises for itself, which
     * would write a width's shared code pair (Codes) that another linear in between may use. Fed
     * (or bf16) gate_up -- the fold's quantiser then issues nothing -- and a down fed by the
     * gate's codes (gfuse, which the fold writes too) or bf16. */
    bool writes_own_only() const {
        return (!gate_up.q8 || gate_up.fed) && (!down.q8 || down.fed);
    }
    /* Every buffer the arm writes (gate_up's product, the gate's code planes -- the fold's too --
     * its product, the output, and gate_up's input codes where it quantises them): excluded from
     * sharing when it is issued ahead of its declared place (SharedSide). */
    int mark_concurrent(RadBuilder* b, rad_buf y) const {
        const rad_buf gq8 = gate_up.fed ? 0 : gate_up.q8, gs8 = gate_up.fed ? 0 : gate_up.s8;
        const rad_buf ea = gate_up.ktq_aq ? gate_up.ktq_aq->aq : 0;
        const rad_buf ex = gate_up.ktq_aq ? gate_up.ktq_aq->aq_xb : 0;
        const rad_buf ef = gate_up.ktq_aq ? gate_up.ktq_aq->aq_f16 : 0;
        const rad_buf ep = gate_up.ktq_prep ? gate_up.ktq_prep->buf : 0;
        for (rad_buf v : { gu, y, ff.x, ff.q, ff.s, ff.q8, ff.s8, act.a.x, act.a.q, act.a.s,
                           act.a.q8, act.a.s8, gq8, gs8, aq_in.aq, aq_in.aq_xb, aq_in.aq_f16,
                           prep_in.buf, aq_down.aq, aq_down.aq_xb, aq_down.aq_f16,
                           ea, ex, ef, ep })
            if (v) RAD_ARCH_TRY(rad_buf_concurrent(b, v));
        return RAD_OK;
    }
    /* Rows [r0, r0 + n): the pipelined prefill runs the arm a piece at a time. */
    void step_rows_ex(RadCtx* c, rad_buf x, rad_buf y, int64_t T, int64_t r0, int64_t n,
                      const rad::ktq::KtqAq* ext_aq = nullptr,
                      const rad::ktq::KtqNtPrep* ext_prep = nullptr) const {
        ActFP8 in{};
        in.x = x;
        if (gate_up.is_ktq()) {
            const rad::ktq::KtqAq* aqi = ext_aq ? ext_aq : aq_in.issue_rows(c, r0, n);
            const rad::ktq::KtqNtPrep* prepi =
                aqi ? nullptr : (ext_prep ? ext_prep : prep_in.issue_rows(c, r0, n));
            gate_up.step_ktq(c, x, gu, T, r0, n, -1, aqi, prepi);
            if (!down.is_ktq()) act.step(c, gu, T, r0, n);
        } else if (down.is_ktq()) {
            gate_up.step(c, in, gu, T, r0, n);
        } else {
            gate(c, in, T, r0, n);
        }
        if (down.is_ktq()) {
            const rad::ktq::KtqAq* aqd = aq_down.issue_rows(c, r0, n);
            if (!aqd) act.step(c, gu, T, r0, n);
            down.step_ktq(c, ff.x, y, T, r0, n, -1, aqd, nullptr);
        } else {
            down.step(c, ff, y, T, r0, n);
        }
    }
    void step(RadCtx* c, rad_buf x, rad_buf y, int64_t T, int64_t r0, int64_t n) const {
        step_rows_ex(c, x, y, T, r0, n);
    }
};

/* P-01: a MoE layer's shared expert issued beside the routed GEMMs, stage by stage where MoeFP8
 * issues its own (MoeFP8::step's `side`), rather than after latent_out. Byte-identical: the same
 * ops on the same operands; the join and the junction are unchanged. Off:
 * RADIANCE_HY4_SHARED_SIDE=0 (today's order, and no buffer marked). */
inline bool shared_side_on() {
    const char* e = std::getenv("RADIANCE_HY4_SHARED_SIDE");
    return !(e && *e && std::strcmp(e, "0") == 0);
}

/* Force whole-expert EP placement over width-sharding when either env toggle is "1". */
inline bool experts_whole_env() {
    return rad::ktq::experts_whole_env("RADIANCE_HY4_EXPERTS_WHOLE");
}

/* The shared arm's stages for MoeFP8's `side` (SideOps): through stage k at at(k), whatever is
 * left at flush(). */
struct SharedSide {
    RadCtx*         c = nullptr;
    const GatedMlp* m = nullptr;
    rad_buf         x = 0, y = 0;
    int64_t         T = 0;
    int             next = 0;
    const rad::ktq::KtqAq* ext_aq = nullptr;
    const rad::ktq::KtqNtPrep* ext_prep = nullptr;
    void upto(int k) {
        while (next <= k && next < 3) m->stage(c, x, y, T, next++, ext_aq, ext_prep);
    }
    void flush() { upto(2); }
    static void at(void* u, int k) { ((SharedSide*)u)->upto(k); }
};

/* The routed arm's planes and the shared arm's, shared by every MoE layer. */
struct MoeWire {
    ActFP8 lat{};          /* [T, latent] latent_in's output, then the routed sum */
    /* The routed sum's rotated int8 codes and scales, where ffn_latent_out takes them and the
     * gather writes them (K-19): see Ffn::declare. Empty (g8 0) otherwise. */
    ActFP8 sum{};
    rad_buf routed = 0;    /* [T, n] latent_out's output, then routed + shared */
    rad_buf sgu = 0;       /* [T, 2 * ff_shared] */
    rad_buf sff = 0;       /* [T, ff_shared]; 0 while every shared arm folds (GatedMlp::declare) */
    rad_buf sout = 0;      /* [T, n] */
    MoeFP8::Wire moe{};
    int declare(RadBuilder* b, Names& nm, const Shape& s, const Geom& g, int = 0) {
        /* The rank's experts (n_expert_r of the full width); the router scores all of them. */
        const int64_t T = g.max_tok, k = s.top_k, F = s.n_ff_exp_r, L = s.latent;
        auto bf = [&](const char* n, std::initializer_list<int64_t> shape) {
            return decl_b(b, nm.f("%s", n), RAD_BF16, shape);
        };
        lat.x = bf("moe.latent", { T, L });
        routed = bf("moe.routed", { T, s.n_embd });
        sgu = bf("moe.shared_gate_up", { T, 2 * s.n_ff_shared_r });
        /* `sff` -- the shared expert's product plane -- is not declared here (P-11b): only an
         * unfused shared arm reads or writes it, so GatedMlp::declare takes the slot and declares
         * it at the first layer that needs it. Declared on the wire it was charged for the whole
         * program, and the fixed region carried it at every step size. */
        sout = bf("moe.shared_out", { T, s.n_embd });
        auto& w = moe;
        w.logits = decl_b(b, nm.f("moe.router_logits"), RAD_F32, { T, s.n_expert });
        w.ids = decl_b(b, nm.f("moe.expert_ids"), RAD_I32, { T, k });
        w.ew = decl_b(b, nm.f("moe.expert_weights"), RAD_F32, { T, k });
        w.eoff = decl_b(b, nm.f("moe.expert_offsets"), RAD_I32, { s.n_expert_r + 1 });
        /* P-02: the model's routing table (rad_route_table), a row a layer at the model's expert
         * count -- the core's pitch, whatever share of the experts this rank computes -- each
         * router writing its layer's row (Wire::ecnt_pitch), so a report copies nothing. PERSIST:
         * no declared op reads the counts (the report is a handoff, not an op), so as a transient
         * a later buffer could alias them and a wide prefill chunk would corrupt the heat counts
         * (qwen4exp_fp8.cpp's moe_ecnt). */
        w.ecnt = decl_b(b, nm.f("moe.expert_counts"), RAD_I32, { s.n_layer, s.n_expert },
                        RAD_BUF_PERSIST);
        if (w.ecnt) RAD_ARCH_TRY(rad_route_table(b, w.ecnt));
        w.ecnt_pitch = s.n_expert;
        w.sorted = decl_b(b, nm.f("moe.expert_sorted"), RAD_I32, { T * k });
        /* The sort's inverse table, so `moe_scatter_inv` writes the gather's slot table and
         * `moe_gather_inv` reads it: without it a pass above the gather's self-scan bound adds two
         * prepass launches and loses the chained form (K-18). */
        w.inv = decl_b(b, nm.f("moe.expert_slot"), RAD_I32, { T * k });
        w.egu = bf("moe.expert_gate_up", { T * k, 2 * F });
        w.eff.x = bf("moe.expert_ff", { T * k, F });
        w.edn = bf("moe.expert_down", { T * k, L });
        return lat.x && routed && sgu && sout && w.logits && w.ids && w.ew && w.eoff &&
                       w.ecnt && w.sorted && w.inv && w.egu && w.eff.x && w.edn
                   ? RAD_OK
                   : RAD_E_INVAL;
    }
};

struct Ffn {
    bool moe_layer = false;
    Geom g{};
    int layer = 0;
    int64_t n_embd = 0;
    rad_buf xf = 0, yf = 0;
    /* dense */
    GatedMlp mlp{};
    rad_buf mo = 0;
    /* MoE */
    rad::ktq::KtqAq aq_ffn{}, aq_lat_out{};
    rad::ktq::KtqNtPrep prep_ffn{};
    MoeWire w{};
    Lin lat_in{}, lat_out{};
    MoeFP8 moe{};
    GatedMlp shared{};
    /* The shared arm rides MoeFP8's pass (SharedSide, shared_side_on): its buffers are marked
     * concurrent at declare. */
    bool shared_side = false;
    rad_op op_join = 0, op_ar = 0, op_pf = 0;
    rad_weight post_gain = 0, pf_w = 0;
    rad_op op_post_norm = 0;
    Tap t_logits{}, t_ids{}, t_w{}, t_routed_in{}, t_experts_out{}, t_routed_out{}, t_shared{},
        t_out{};

    /* The routed arm's format, read from layer l's first expert this rank maps before any buffer
     * is declared. */
    static int probe(RadBuilder* b, Names& nm, const Shape& s, int l, MoeFP8::Src* src,
                     bool file_tier = false) {
        const char* mp = nm.ckpt("model.layers.%d.mlp", l);
        MoeFP8::Config& c = src->cfg;
        c.n_expert = c.n_expert_all = s.n_expert;
        c.top_k = s.top_k;
        c.n_ff_exp = s.n_ff_exp;
        c.n_ff_shared = 0;            /* the shared expert reads x: this file's */
        c.sigmoid_router = 1;
        /* The selection and the expert sort in one launch (router_sigmoid_topk_scatter) wherever a
         * pass fits the sort's one workgroup (decode and verify heights); the separate pair
         * otherwise and on the host. Byte-identical (rad_block_moe_fp8.h), a launch fewer a layer.
         * RADIANCE_HY4_ROUTER_FUSE=0 keeps the pair. */
        c.router_fuse = router_fuse_on() ? 1 : 0;
        /* The clamped SwiGLU and the rotated int8 quantiser its down projection reads in one launch
         * (G-3a; RADIANCE_HY4_FUSE_SWIGLU=0 keeps the pair). */
        c.swiglu_quant = fuse_on("RADIANCE_HY4_FUSE_SWIGLU") ? 1 : 0;
        c.norm_topk = s.norm_topk;
        c.route_scale = s.route_scale;
        c.n_group = 1;
        c.topk_group = 1;
        c.swiglu_limit = s.swiglu_limit;
        c.router_k = s.n_embd;
        c.no_reduce = 1;
        /* The first expert this rank maps: expert 0 when width-sharding is eligible, else this
         * rank's first EP expert. */
        c.probed_expert =
            (!file_tier && s.world > 1 && s.n_ff_exp % (128 * s.world) == 0 && !experts_whole_env())
                ? 0
                : (int64_t)s.rank * (s.n_expert / s.world);
        src->norm = nullptr;          /* the input is the latent, prepared here */
        src->router = nm.ckpt("%s.gate.weight", mp);
        src->router_bias = nm.ckpt("%s.gate.e_score_correction_bias", mp);
        /* The stacked experts: gate_up [E, 2 * ff, latent] gate rows first, down [E, latent, ff]. */
        src->experts_gate_up = nm.ckpt("%s.experts.gate_up_proj", mp);
        src->experts_down = nm.ckpt("%s.experts.down_proj", mp);
        RAD_ARCH_TRY(MoeFP8::probe(b, nm, l, *src, &c));
        if (!c.expert_bf16 && !c.expert_ktqi) {
            fprintf(stderr, "radiance: hyv4flash: layer %d routed experts are served only as "
                            "KTQ (ktqi) or plain bf16\n", l);
            return RAD_E_UNSUPPORTED;
        }
        return RAD_OK;
    }

    /* The routed experts' placement over the ranks, after the probe: width-sharded across ranks
     * when every MoE layer uses KTQ and n_ff_exp divides 128 * world, else whole experts per
     * rank. */
    static int place(Shape& s, bool ktqi = false) {
        s.n_expert_r = s.n_expert;
        s.expert_base = 0;
        s.n_ff_exp_r = s.n_ff_exp;
        s.experts_whole = true;
        if (s.world <= 1) return RAD_OK;
        if (ktqi && s.n_ff_exp % (128 * s.world) == 0 && !experts_whole_env()) {
            s.experts_whole = false;
            s.n_expert_r = s.n_expert;
            s.expert_base = 0;
            s.n_ff_exp_r = s.n_ff_exp / s.world;
            return RAD_OK;
        }
        if (s.n_expert % s.world) {
            fprintf(stderr, "radiance: hyv4flash: %lld routed experts do not split whole over "
                            "%d ranks\n", (long long)s.n_expert, s.world);
            return RAD_E_UNSUPPORTED;
        }
        s.n_expert_r = s.n_expert / s.world;
        s.expert_base = (int64_t)s.rank * s.n_expert_r;
        return RAD_OK;
    }
    /* A layer's routed-arm configuration for the placement. */
    static void apply(const Shape& s, MoeFP8::Config& c) {
        c.n_expert = s.n_expert_r;
        c.n_expert_all = s.n_expert;
        c.expert_base = s.expert_base;
        c.n_ff_exp = s.n_ff_exp_r;
    }
    static int arm(const MoeFP8::Src&) { return 0; }

    /* G-3b: the mapped latent_in's code form (a MoE layer's first linear over the junction's xn),
     * so the junction in front can decide to write the codes. */
    CodeForm premap_in(RadBuilder* b, Names& nm, const Shape& s, int l) {
        if (!s.is_moe[(size_t)l]) return CodeForm{};
        const char* mp = nm.ckpt("model.layers.%d.mlp", l);
        const char* wn = nm.f("blk.%d.ffn_latent_in.weight", l);
        if (map_linear(b, wn, { nm.ckpt("%s.routed_expert_down_proj.weight", mp) }) != RAD_OK)
            return CodeForm{};
        lat_in.mapped = true;
        return code_form(b, wn);
    }

    /* `in_codes` (G-3b): the rotated int8 codes of `x` the junction in front writes.
     * `shared_ff` is the model's slot for the shared expert's product plane, the same arrangement as
     * `dense_ff`: this Ffn is one layer's and copies the wire each layer, so the slot cannot live on
     * its own copy -- it is the model's, and the first layer whose shared arm is unfused declares
     * the plane into it for every later one (P-11b). */
    int declare(RadBuilder* b, Names& nm, const Shape& s, const Geom& geom, int l, rad_buf x,
                rad_buf y, const MoeWire& wire, rad_buf dense_gu, rad_buf* dense_ff,
                rad_buf dense_out, MoeFP8::Src* src, const ActFP8* in_codes = nullptr,
                rad_buf* shared_ff = nullptr) {
        g = geom;
        layer = l;
        n_embd = s.n_embd;
        moe_layer = s.is_moe[(size_t)l] != 0;
        xf = x;
        yf = y;
        const int64_t T = g.max_tok;
        const auto grp = grp_layer(l);
        const char* mp = nm.ckpt("model.layers.%d.mlp", l);
        auto act = [](rad_buf v) {
            ActFP8 a{};
            a.x = v;
            return a;
        };
        rad_buf sum = 0;
        const char* post_src = nullptr;
        if (!moe_layer) {
            mo = dense_out;
            RAD_ARCH_TRY(mlp.declare(b, nm, g, s, l, nm.f("blk.%d.ffn_gate_up", l),
                                     nm.f("blk.%d.ffn_down", l), mp, s.n_ff_r, xf, mo, dense_gu,
                                     dense_ff ? *dense_ff : 0, nullptr, nullptr, dense_ff));
            sum = mo;
            post_src = nm.ckpt("%s.post_fc2_norm.weight", mp);
        } else {
            w = wire;
            /* The checkpoint names the latent pair by direction in width: routed_expert_down_proj
             * narrows x into the latent in front of the experts, routed_expert_up_proj widens their
             * sum back. */
            /* The latent's and the shared expert's gate_up read x: one quantiser (Lin::feed). */
            RAD_ARCH_TRY(lat_in.declare_weight(b, nm, g, nm.f("blk.%d.ffn_latent_in", l), s.latent,
                                               s.n_embd, RAD_SHARD_NONE, grp,
                                               { nm.ckpt("%s.routed_expert_down_proj.weight", mp) }));
            RAD_ARCH_TRY(shared.gate_up.declare_weight(
                b, nm, g, nm.f("blk.%d.ffn_gate_up_shexp", l), 2 * s.n_ff_shared_r, s.n_embd,
                RAD_SHARD_ROW, grp,
                { nm.ckpt("%s.shared_experts.gate_proj.weight", mp),
                  nm.ckpt("%s.shared_experts.up_proj.weight", mp) },
                { s.n_ff_shared_r, s.n_ff_shared_r }));
            if (Codes* cs = codes_of(b)) {
                const rad::ktq::KtqDenseWeight* kw[2] = {};
                int nkw = 0, npl = 0;
                if (lat_in.is_ktq()) {
                    kw[nkw++] = &lat_in.ktq;
                    npl += lat_in.ktq.w_suh1 ? 2 : 1;
                }
                if (shared.gate_up.is_ktq()) {
                    kw[nkw++] = &shared.gate_up.ktq;
                    npl += shared.gate_up.ktq.w_suh1 ? 2 : 1;
                }
                if (nkw >= 1) {
                    auto decl_group = [&](std::initializer_list<const rad::ktq::KtqDenseWeight*> ws) -> int {
                        RAD_ARCH_TRY(aq_ffn.declare(b, g.max_tok, s.n_embd, "none", 0.0, 0.0,
                                                    RAD_BF16, ws, &cs->ktq_aq, xf, 0, 0, 0));
                        if (npl >= 2)
                            RAD_ARCH_TRY(prep_ffn.declare(b, g.max_tok, s.n_embd, RAD_BF16, ws,
                                                          &cs->ktq_prep, xf, &aq_ffn));
                        const rad::ktq::KtqAq* aqp = aq_ffn.any() ? &aq_ffn : nullptr;
                        const rad::ktq::KtqNtPrep* prepp = prep_ffn.op ? &prep_ffn : nullptr;
                        if (lat_in.is_ktq()) {
                            const int ap = aqp ? rad::ktq::KtqAq::plane_of(ws, &lat_in.ktq) : -1;
                            const int pp = prepp ? prep_ffn.plane_of(&lat_in.ktq) : -1;
                            lat_in.ktq_aq = ap >= 0 ? aqp : nullptr;
                            lat_in.ktq_aq_plane = ap >= 0 ? ap : 0;
                            lat_in.ktq_prep = pp >= 0 ? prepp : nullptr;
                        }
                        if (shared.gate_up.is_ktq()) {
                            const int ap = aqp ? rad::ktq::KtqAq::plane_of(ws, &shared.gate_up.ktq) : -1;
                            const int pp = prepp ? prep_ffn.plane_of(&shared.gate_up.ktq) : -1;
                            shared.gate_up.ktq_aq = ap >= 0 ? aqp : nullptr;
                            shared.gate_up.ktq_aq_plane = ap >= 0 ? ap : 0;
                            shared.gate_up.ktq_prep = pp >= 0 ? prepp : nullptr;
                        }
                        return RAD_OK;
                    };
                    if (nkw == 2) RAD_ARCH_TRY(decl_group({ kw[0], kw[1] }));
                    else          RAD_ARCH_TRY(decl_group({ kw[0] }));
                }
            }
            lat_in.lead = "ffn_in";
            lat_in.fed_codes = in_codes;
            RAD_ARCH_TRY(lat_in.declare(b, nm, g, nm.f("blk.%d.ffn_latent_in", l), s.latent,
                                        s.n_embd, RAD_SHARD_NONE, grp,
                                        { nm.ckpt("%s.routed_expert_down_proj.weight", mp) },
                                        act(xf), w.lat.x));
            lat_in.fed_codes = nullptr;
            Geom ge = g;
            ge.n_embd = s.latent;
            ge.n_ff_all = s.n_ff_exp;
            ge.n_ff = s.n_ff_exp_r;
            MoeFP8::Wire mw = w.moe;
            mw.h = w.lat;
            mw.route = xf;
            /* K-19: map latent_out first to probe its code form, then request rotated int8
             * codes from moe_gather_inv_i8g when latent_out reads them. */
            const char* lat_out_wn = nm.f("blk.%d.ffn_latent_out.weight", l);
            if (!lat_out.mapped) {
                RAD_ARCH_TRY(map_linear(b, lat_out_wn,
                                        { nm.ckpt("%s.routed_expert_up_proj.weight", mp) }));
                lat_out.mapped = true;
            }
            const CodeForm fl = code_form(b, lat_out_wn);
            if (gather_q8_on() && fl.i8 && fl.rot && (fl.g8 == 128 || fl.g8 == 256) &&
                (s.latent % 256 == 0) && (s.top_k == 16) &&
                rad_op_declared(b, "moe_gather_inv_i8g")) {
                Codes* cs = codes_of(b);
                const Codes::Pair* pr = cs ? cs->get(s.latent, fl.g8, "moe_sum") : nullptr;
                if (!pr) return RAD_E_INVAL;
                w.sum.q8 = pr->q8;
                w.sum.s8 = pr->s8;
                w.sum.g8 = pr->g8;
                w.sum.q8_rot = true;
                mw.gather_q8 = pr->q8;
                mw.gather_s8 = pr->s8;
                mw.gather_g8 = pr->g8;
            }
            /* bf16 and ktqi experts read the bf16 plane. */
            ge.w_bf16 = true;
            RAD_ARCH_TRY(moe.declare(b, nm, ge, l, mw, *src, false, false));
            /* Fuse routed MoE down + deterministic int32 gather on prefill (step_rows >= 65)
             * when moe_gather_inv_i8g is not active. */
            if (!moe.gather_q8) moe.declare_ktqi_down_gather(b);
            lat_out.fed_codes = moe.gather_q8 ? &w.sum : nullptr;
            RAD_ARCH_TRY(lat_out.declare_weight(b, nm, g, nm.f("blk.%d.ffn_latent_out", l), s.n_embd,
                                                s.latent, RAD_SHARD_NONE, grp,
                                                { nm.ckpt("%s.routed_expert_up_proj.weight", mp) }));
            if (lat_out.is_ktq()) {
                if (Codes* cs = codes_of(b)) {
                    RAD_ARCH_TRY(aq_lat_out.declare(b, g.max_tok, s.latent, "none", 0.0, 0.0,
                                                    RAD_BF16, { &lat_out.ktq }, &cs->ktq_aq, w.lat.x,
                                                    0, 0, 0));
                    lat_out.ktq_aq = aq_lat_out.any() ? &aq_lat_out : nullptr;
                    lat_out.ktq_aq_plane = 0;
                }
            }
            RAD_ARCH_TRY(lat_out.declare(b, nm, g, nm.f("blk.%d.ffn_latent_out", l), s.n_embd,
                                         s.latent, RAD_SHARD_NONE, grp,
                                         { nm.ckpt("%s.routed_expert_up_proj.weight", mp) }, w.lat,
                                         w.routed));
            lat_out.fed_codes = nullptr;
            RAD_ARCH_TRY(shared.declare(b, nm, g, s, l, nm.f("blk.%d.ffn_gate_up_shexp", l),
                                        nm.f("blk.%d.ffn_down_shexp", l),
                                        nm.ckpt("%s.shared_experts", mp), s.n_ff_shared_r, xf,
                                        w.sout, w.sgu, shared_ff ? *shared_ff : 0, &lat_in, in_codes,
                                        shared_ff, "moe.shared_ff"));
            /* Issued inside MoeFP8's pass, ahead of their declared place behind latent_out, the
             * arm's buffers are excluded from sharing (SideOps' rule). It reads x's codes (or x),
             * which nothing in the routed span writes, and writes only its own buffers. */
            shared_side = shared_side_on() && shared.writes_own_only();
            if (shared_side) RAD_ARCH_TRY(shared.mark_concurrent(b, w.sout));
            op_join = mk(b, "add",
                         { RAD_RANGE("M", 1, T), RAD_INT("n", s.n_embd), RAD_STR("dtype", "bf16") },
                         {}, { w.routed, w.sout }, { w.routed });
            HY4_NEED(op_join, "add");
            sum = w.routed;
            post_src = nm.ckpt("%s.combine_output_norm.weight", mp);
            RAD_ARCH_TRY(t_logits.declare(b, nm, T, "router_logits", l, RAD_F32, s.n_expert,
                                          w.moe.logits));
            RAD_ARCH_TRY(t_ids.declare(b, nm, T, "router_topk_idx", l, RAD_I32, s.top_k,
                                       w.moe.ids));
            RAD_ARCH_TRY(t_w.declare(b, nm, T, "router_topk_w", l, RAD_F32, s.top_k, w.moe.ew));
            RAD_ARCH_TRY(t_routed_in.declare(b, nm, T, "moe_routed_in", l, RAD_BF16, s.latent,
                                             w.lat.x));
            /* The arms' outputs are a rank's partial sums: tapped at one rank. */
            if (s.world == 1) {
                RAD_ARCH_TRY(t_experts_out.declare(b, nm, T, "moe_experts_out", l, RAD_BF16,
                                                   s.latent, w.lat.x));
                RAD_ARCH_TRY(t_routed_out.declare(b, nm, T, "moe_routed_out", l, RAD_BF16,
                                                  s.n_embd, w.routed));
                RAD_ARCH_TRY(t_shared.declare(b, nm, T, "moe_shared_out", l, RAD_BF16, s.n_embd,
                                              w.sout));
            }
        }
        /* One reduction a block, before the sandwich norm: the dense MLP's partial, or the routed
         * arm's (the rank's experts, widened by the replicated latent_out) plus the shared
         * expert's slice (MoeFP8 runs with no_reduce). */
        {
            int rc = RAD_OK;
            op_ar = decl_all_reduce(b, g, s.n_embd, sum, &rc);
            RAD_ARCH_TRY(rc);
        }
        /* One role, one declared name: the dense layer's sandwich norm is the layer's
         * (`post_fc2_norm`), a MoE layer's the block's (`combine_output_norm`). */
        post_gain = decl_f32(b, nm.f("blk.%d.ffn_post_norm.weight", l), post_src, { s.n_embd },
                             grp);
        if (!post_gain) return RAD_E_INVAL;
        op_post_norm = decl_rmsnorm(b, T, s.n_embd, s.eps, post_gain, sum, yf);
        HY4_NEED(op_post_norm, "rmsnorm");
        RAD_ARCH_TRY(t_out.declare(b, nm, T, "mlp_out", l, RAD_BF16, s.n_embd, yf));
        return RAD_OK;
    }

    /* The junction's operands: the reduction's message and the addend in front of it. */
    rad_buf junction_a() const { return moe_layer ? w.routed : mo; }
    rad_buf junction_b() const { return moe_layer ? w.sout : 0; }
    /* `fused_tail`: stop in front of the join; the layer's Junction runs it, the reduction and
     * the sandwich norm (and tail_taps() the tap behind them). */
    void tail_taps(RadCtx* c, int64_t T) const { t_out.step(c, brows(yf, T), T); }
    /* Rows [r0, r0 + n) of the arm, up to (not including) the join: what the pipelined prefill
     * runs on the compute lane beside the other piece's Junction. The debug taps are declared at
     * the step's height and not per piece, so the pipeline runs only with taps off; the reduction
     * and the sandwich norm stay the layer's Junction, exactly as in `step(c, batch, true)`. */
    void body(RadCtx* c, int64_t T, int64_t r0, int64_t n) const {
        auto act = [](rad_buf v) {
            ActFP8 a{};
            a.x = v;
            return a;
        };
        if (!moe_layer) {
            mlp.step(c, xf, mo, T, r0, n);
            return;
        }
        const rad::ktq::KtqAq* aqf = aq_ffn.issue_rows(c, r0, n);
        const rad::ktq::KtqNtPrep* prepf = aqf ? nullptr : prep_ffn.issue_rows(c, r0, n);
        if (lat_in.is_ktq()) lat_in.step_ktq(c, xf, w.lat.x, T, r0, n, -1, aqf, prepf);
        else                 lat_in.step(c, act(xf), w.lat.x, T, r0, n);
        moe.pass(c, T, r0, n, false);
        shared.step_rows_ex(c, xf, w.sout, T, r0, n, aqf, prepf);
        if (lat_out.is_ktq()) {
            const rad::ktq::KtqAq* aql = aq_lat_out.issue_rows(c, r0, n);
            lat_out.step_ktq(c, w.lat.x, w.routed, T, r0, n, -1, aql, nullptr);
        } else {
            lat_out.step(c, w.lat, w.routed, T, r0, n);
        }
    }
    /* The step's routing histogram for the heat engine, once after the last piece: `step` ends its
     * passes with it, and without it the expert tiers have nothing to promote on (measured: 12% of
     * a 4K prefill step). */
    void route_report(RadCtx* c) const {
        if (moe_layer) moe.route_report(c);
    }
    bool step(RadCtx* c, const RadBatch* batch, bool fused_tail = false) const {
        const int64_t T = batch->n_tok;
        auto act = [](rad_buf v) {
            ActFP8 a{};
            a.x = v;
            return a;
        };
        rad_buf sum = mo;
        if (!moe_layer) {
            mlp.step(c, xf, mo, T);
            if (fused_tail) return true;
        } else {
            const rad::ktq::KtqAq* aqf = aq_ffn.issue(c, T);
            const rad::ktq::KtqNtPrep* prepf = aqf ? nullptr : prep_ffn.issue(c, T);
            if (lat_in.is_ktq()) lat_in.step_ktq(c, xf, w.lat.x, T, 0, T, -1, aqf, prepf);
            else                 lat_in.step(c, act(xf), w.lat.x, T);
            t_routed_in.step(c, brows(w.lat.x, T), T);
            if (shared_side) {
                /* The shared arm behind the router's and the routed GEMMs' launches (P-01). */
                SharedSide sd;
                sd.c = c;
                sd.m = &shared;
                sd.x = xf;
                sd.y = w.sout;
                sd.T = T;
                sd.ext_aq = aqf;
                sd.ext_prep = prepf;
                const SideOps so{ SharedSide::at, &sd };
                moe.step(c, batch, &so);
                sd.flush();
            } else {
                moe.step(c, batch);
            }
            t_logits.step(c, brows(w.moe.logits, T), T);
            t_ids.step(c, brows(w.moe.ids, T), T);
            t_w.step(c, brows(w.moe.ew, T), T);
            t_experts_out.step(c, brows(w.lat.x, T), T);
            if (lat_out.is_ktq()) {
                const rad::ktq::KtqAq* aql = aq_lat_out.issue(c, T);
                lat_out.step_ktq(c, w.lat.x, w.routed, T, 0, T, -1, aql, nullptr);
            } else {
                lat_out.step(c, w.lat, w.routed, T);
            }
            t_routed_out.step(c, brows(w.routed, T), T);
            if (!shared_side) shared.step_ex(c, xf, w.sout, T, aqf, prepf);
            t_shared.step(c, brows(w.sout, T), T);
            if (fused_tail) return true;
            RAD_ISSUE_N(c, op_join, T, brows(w.routed, T), brows(w.sout, T), brows(w.routed, T));
            sum = w.routed;
        }
        prefetch_beside(c, op_pf, pf_w, prefetch_height(batch));
        issue_all_reduce(c, op_ar, sum, T, n_embd);
        RAD_ISSUE_N(c, op_post_norm, T, brows(sum, T), RAD_W(post_gain), brows(yf, T));
        t_out.step(c, brows(yf, T), T);
        return true;
    }
};

}  // namespace hyv4flash
#endif
