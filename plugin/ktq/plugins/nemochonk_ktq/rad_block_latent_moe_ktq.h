// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 hazyumps
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance#1394 (mistrallarge5), modified for hybrid KTQ-v1 + MXFP4 MoE.
/* rad_block_latent_moe_ktq.h: NemoChonk feed-forward blocks (shortcut latent MoE `E` and dense
 * clamped-ReLU^2 FFN `-`). The architecture plugin owns the surrounding wide-residual ports.
 *
 * Shortcut latent MoE (`NemoChonkMoe`):
 *   - Router: BF16/F32 GEMM over `shortcut.x`, normalized sigmoid with score-space bias, top-k
 *     renormalized unbiased weights scaled by `route_scale`.
 *   - Routed arm: `routed_expert_down_proj` (hidden -> latent) -> grouped experts (`ktqi`,
 *     OCP MXFP4, or BF16) with ungated clamped ReLU^2 -> latent all-reduce across TP ranks ->
 *     `routed_expert_norm` -> `routed_expert_up_proj` (latent -> hidden).
 *   - Shared arm: `shared_experts.w1` -> clamped ReLU^2 -> `shared_experts.w2` over `in`.
 *   - Routed and shared outputs combine either locally (`Config::combine`) or inside WideWrite.
 *
 * Dense FFN (`NemoChonkDense`):
 *   - `ffn.ffn.w1` -> clamped ReLU^2 (`limit = 16`, F32) -> `ffn.ffn.w2`.
 */
#ifndef RAD_BLOCK_NEMOCHONK_LATENT_MOE_KTQ_H
#define RAD_BLOCK_NEMOCHONK_LATENT_MOE_KTQ_H

#include <arch/rad_linear.h>
#define RAD_ML5_RELU2_ROUND 1
#include "rad_ml5_linear.h"
#include <rad_expert_split.h>
#include "rad_nemo_trellis.h"
#include "rad_block_moe_q_ktq.h"
#include "rad_block_wide_resid.h"
#include "rad_weight_ahead.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace rad {
namespace arch {

using rad::ktq::MoeQKTQ;
using rad::ktq::KtqiMoeBank;


/* The released geometry (params.json). The arch unit fills it from metadata; check() refuses a
 * geometry these blocks were not written for. */
struct NemoChonkFfnShape {
    int64_t embd = 3072;          /* dim */
    int64_t dense_ff = 12288;     /* hidden_dim, the `-` FFN's width */
    int64_t experts = 512;        /* moe.num_experts */
    int64_t top_k = 10;           /* moe.num_experts_per_tok */
    int64_t expert_ff = 4096;     /* moe.expert_hidden_dim */
    int64_t latent = 768;         /* moe.expert_latent_dim */
    int64_t shared_ff = 4096;     /* expert_hidden_dim * num_shared_experts */
    double  route_scale = 3.16;   /* moe.routed_scale, applied once by the router */
    double  clamp = 16.0;         /* squared_relu_tanh_clamp_scale */
    double  eps = 1e-5;           /* norm_eps, routed_expert_norm's */
    bool    router_bias_logit = false; /* true for moe.router_bias_space == "logit" (Flash) */

    int check() const {
        const bool ok = embd > 0 && dense_ff > 0 && experts >= 1 && experts <= 512 && top_k >= 1 &&
                        top_k <= experts && expert_ff > 0 && latent > 0 && shared_ff >= 0 &&
                        std::isfinite(route_scale) && route_scale > 0 && std::isfinite(clamp) &&
                        clamp > 0 && std::isfinite(eps) && eps > 0 &&
                        /* MXFP4 rows are K/2 bytes under an E8M0 a 32 of K, and the grouped GEMM
                         * takes K in 128s (moe_gemm_mxfp4a8): both expert K's. */
                        latent % 128 == 0 && expert_ff % 128 == 0 && embd % RAD_MX_GROUP == 0;
        if (!ok)
            fprintf(stderr, "radiance: mistrallarge5: feed-forward geometry (dim %lld, latent %lld, "
                            "expert ff %lld, %lld experts top-%lld, clamp %g) is not one these "
                            "blocks serve\n",
                    (long long)embd, (long long)latent, (long long)expert_ff, (long long)experts,
                    (long long)top_k, clamp);
        return ok ? RAD_OK : RAD_E_UNSUPPORTED;
    }
};

/* The routed experts' side of a geometry: their activation pairs and MoeQ are declared with codes
 * even on a BF16 trunk (see PRECISION). */
inline Geom mistrallarge5_expert_geom(const Geom& g, int64_t width) {
    Geom ge = g;
    ge.w_bf16 = false;
    ge.n_embd = width;
    return ge;
}

/* One ungated clamped-relu^2 MLP: up [ff, embd] -> relu2_clamped (f32, one rounding: the
 * dense/shared-expert kernel) -> down [embd, ff]. Supports TP sharding
 * (RAD_SHARD_ROW on up, RAD_SHARD_COL on down + all_reduce) when width divides world * i8_group. */
struct NemoChonkRelu2Mlp {
    NemoLinKTQ up{}, down{};
    GateQuant  act{};
    ActQ       in{}, ff{};
    rad_buf    hup = 0, out = 0;
    rad_op     op_act_i8 = 0, op_up_relu2_i8g = 0, op_ar = 0;
    int64_t    n_ff = 0, n_embd = 0, up_relu2_rows = 0;
    bool       sharded = false;
    bool       own_reduce = true;
    rad::ktq::KtqAqBuf*     aq_buf = nullptr;
    rad::ktq::KtqNtPrepBuf* nt_prep_buf = nullptr;

    static bool want_fuse_up_relu2() {
        const char* e = std::getenv("RADIANCE_NEMO_FUSE_UP_RELU2");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool can_shard_tp(const Geom& g, int64_t width, int64_t down_g8 = 0) {
        if (g.world <= 1 || width % g.world != 0) return false;
        const int64_t local = width / g.world;
        const int64_t align = down_g8 > 0 ? down_g8
                                          : (g.i8_group > 0 ? g.i8_group : (int64_t)RAD_SCALE_GROUP);
        return local % align == 0;
    }
    static bool want_shard_shared() {
        const char* e = std::getenv("RADIANCE_NEMO_SHARD_SHARED");
        return !(e && e[0] == '0' && !e[1]);
    }
    static int64_t local_width(const Geom& g, int64_t width, bool shard, int64_t down_g8 = 0) {
        return (shard && can_shard_tp(g, width, down_g8)) ? (width / g.world) : width;
    }
    /* Stock libr4d serves relu2_clamped_had_quant_i8g at group=128 only; group=256 is provided by
     * libr4d_nemochonk. Probe via an optional op so stock-only runs keep the BF16 intermediate
     * plane and fall back to relu2_clamped + had_quant_act_i8g. */
    static bool can_fuse_act_i8(RadBuilder* b, int64_t fg8) {
        if (!rad_op_declared(b, "relu2_clamped_had_quant_i8g")) return false;
        if (fg8 == RAD_SCALE_GROUP) return true;
        if (fg8 != 256) return false;
        const RadParam ps[6] = {
            RAD_RANGE("M", 1, 1),
            RAD_INT("n", 256),
            RAD_INT("group", 256),
            RAD_F64("limit", 16.0),
            RAD_INT("round", 0),
            RAD_STR("dtype", "bf16"),
        };
        const rad_op h = rad_decl_op_optional(b, "relu2_clamped_had_quant_i8g",
                                              ps, 6, RAD_NOWEIGHTS);
        return h != 0 && rad_op_resolved(b, h) != 0;
    }

    int declare(RadBuilder* b, Names& nm, const Geom& g, int layer, const char* up_base,
                const char* down_base, const char* src_up, const char* src_down, int64_t width,
                double clamp, const ActQ& input, rad_buf up_out, const ActQ& inter,
                rad_buf output, bool shard = true) {
        in = input;
        ff = inter;
        hup = up_out;
        out = output;
        n_embd = g.n_embd;
        if (!up.mapped) RAD_ARCH_TRY(up.probe(b, nm, g, up_base, { src_up }));
        if (!down.mapped) RAD_ARCH_TRY(down.probe(b, nm, g, down_base, { src_down }));
        int64_t shard_align = down.probed_i8 ? down.probed_g8 : 0;
        if ((up.is_ktqi || down.is_ktqi) && shard_align < 128) shard_align = 128;
        {
            RadEncoding up_enc{}, dn_enc{};
            if (weight_enc(b, nm.f("%s.weight", up_base), &up_enc) && linear_is_trellis(up_enc)) {
                const int64_t ra = linear_w8h_row_align(up_enc);
                if (ra > shard_align) shard_align = ra;
            }
            if (weight_enc(b, nm.f("%s.weight", down_base), &dn_enc) && linear_is_trellis(dn_enc)) {
                const int64_t ca = linear_w8h_col_align(dn_enc);
                if (ca > shard_align) shard_align = ca;
            }
        }
        const bool do_shard = shard && can_shard_tp(g, width, shard_align);
        sharded = do_shard;
        n_ff = do_shard ? (width / g.world) : width;
        op_act_i8 = 0;
        op_up_relu2_i8g = 0;
        up_relu2_rows = 0;
        op_ar = 0;
        if (!in.x || !hup || !out || n_ff <= 0 || !(clamp > 0)) return RAD_E_INVAL;
        RAD_ARCH_TRY(check_trellis_align(b, nm.f("%s.weight", up_base), n_ff, g.n_embd));
        RAD_ARCH_TRY(check_trellis_align(b, nm.f("%s.weight", down_base), g.n_embd, n_ff));
        const RadWeightGroup grp = grp_layer(layer);
        up.aq_buf = aq_buf;
        up.nt_prep_buf = nt_prep_buf;
        RAD_ARCH_TRY(up.declare(b, nm, g, up_base, n_ff, g.n_embd,
                                do_shard ? RAD_SHARD_ROW : RAD_SHARD_NONE, grp,
                                { src_up }, in, hup));
        /* Probe the down projection first: a plain (bf16) one reads the product itself, so the
         * activation writes no codes nobody reads. */
        const int64_t fg8 = ff.g8 > 0 ? ff.g8 : g.i8_group;
        bool fuse_act_i8 = false;
        if (down.probed_i8 && down.probed_g8 == fg8 && fg8 > 0 &&
            (fg8 == 128 || fg8 == 256) && (n_ff % fg8) == 0 && ff.q8 && ff.s8 &&
            ml5_rotated(b, nm, down_base) &&
            rad_op_declared(b, "relu2_clamped_had_quant_i8g")) {
            const RadParam ps[6] = {
                RAD_RANGE("M", 1, g.max_tok),
                RAD_INT("n", n_ff),
                RAD_INT("group", fg8),
                RAD_F64("limit", clamp),
                RAD_INT("round", 0),
                RAD_STR("dtype", "bf16"),
            };
            const rad_op h = rad_decl_op_optional(b, "relu2_clamped_had_quant_i8g",
                                                  ps, 6, RAD_NOWEIGHTS);
            if (h && rad_op_resolved(b, h)) {
                op_act_i8 = rw(b, h, { hup }, { ff.q8, ff.s8 });
                if (!op_act_i8) return RAD_E_INVAL;
                ff.q8_fed = true;
                ff.q8_rot = true;
                fuse_act_i8 = true;
            }
        }
        if (!fuse_act_i8) {
            if (!ff.x) return RAD_E_INVAL;
            act.silu_only = down.reads_x || (down.probed_i8 && !ff.q8_fed);
            act.relu2_round = false;
            RAD_ARCH_TRY(act.declare(b, g, hup, ff, n_ff, "relu2", 0, true, false, clamp));
        }
        const int64_t ig8 = in.g8;
        const bool ig8_ok = (ig8 == RAD_SCALE_GROUP || ig8 == 256);
        const bool fg8_ok = (fg8 == RAD_SCALE_GROUP || fg8 == 256);
        const bool ws_ok = (ig8 == RAD_SCALE_GROUP && up.ws_dtype == RAD_BF16) ||
                           (ig8 == 256 && (up.ws_dtype == RAD_U8 || up.ws_dtype == RAD_BF16));
        if (want_fuse_up_relu2() && fuse_act_i8 && ig8_ok && fg8_ok &&
            up.i8 && up.i8_rot && !up.iqr && !up.op_q &&
            up.w_dtype == RAD_I8 && ws_ok &&
            up.w_group == ig8 && std::strcmp(up.qdt_name, "i8a8h") == 0 &&
            in.q8_fed && in.q8_rot && in.q8 && in.s8 &&
            (n_ff % fg8) == 0 && (g.n_embd % ig8) == 0 &&
            rad_op_declared(b, "gemm_nt_q_relu2_had_i8g")) {
            auto try_up_relu2 = [&](int64_t max_r) -> rad_op {
                const RadParam ps[7] = {
                    RAD_RANGE("M", 1, max_r),
                    RAD_INT("N", n_ff),
                    RAD_INT("K", g.n_embd),
                    RAD_INT("group", ig8),
                    RAD_F64("limit", clamp),
                    RAD_INT("round", 0),
                    RAD_STR("dtype", "i8a8h"),
                };
                const rad_weight ws[2] = { up.w, up.ws };
                return rad_decl_op_optional(b, "gemm_nt_q_relu2_had_i8g", ps, 7, ws, 2);
            };
            const int64_t hi = (ig8 == RAD_SCALE_GROUP && fg8 == RAD_SCALE_GROUP) ? 64 : 16;
            if (hi >= 1) {
                rad_op h = try_up_relu2(hi);
                int64_t resolved_hi = hi;
                if ((!h || !rad_op_resolved(b, h)) && hi > 8) {
                    h = try_up_relu2(8);
                    resolved_hi = 8;
                }
                if (h && rad_op_resolved(b, h)) {
                    op_up_relu2_i8g = rw(b, h, { in.q8, in.s8 }, { ff.q8, ff.s8 });
                    if (op_up_relu2_i8g) up_relu2_rows = resolved_hi;
                }
            }
        }
        down.aq_buf = aq_buf;
        down.nt_prep_buf = nt_prep_buf;
        RAD_ARCH_TRY(down.declare(b, nm, g, down_base, g.n_embd, n_ff,
                                  do_shard ? RAD_SHARD_COL : RAD_SHARD_NONE, grp,
                                  { src_down }, ff, out));
        if (do_shard && own_reduce) {
            op_ar = WideResid::decl_stock_ar(b, g, out);
            if (!op_ar) return RAD_E_INVAL;
        }
        return RAD_OK;
    }
    void step_up_slice(RadCtx* c, int64_t T, int64_t r0, int64_t rn) const {
        if (op_up_relu2_i8g && rn <= up_relu2_rows) {
            const int64_t fg8 = ff.g8 > 0 ? ff.g8 : (int64_t)RAD_SCALE_GROUP;
            RAD_ISSUE_N(c, op_up_relu2_i8g, rn,
                        brow_slice(in.q8, r0, rn, n_embd),
                        brow_slice(in.s8, r0, rn, n_embd / in.g8),
                        RAD_W(up.w), RAD_W(up.ws),
                        brow_slice(ff.q8, r0, rn, n_ff),
                        brow_slice(ff.s8, r0, rn, n_ff / fg8),
                        RAD_NONE);
            return;
        }
        up.step(c, in, hup, T, r0, rn);
    }
    void step_act_slice(RadCtx* c, int64_t T, int64_t r0, int64_t rn) const {
        if (op_up_relu2_i8g && rn <= up_relu2_rows) return;
        if (op_act_i8) {
            const int64_t fg8 = ff.g8 > 0 ? ff.g8 : (int64_t)RAD_SCALE_GROUP;
            RAD_ISSUE_N(c, op_act_i8, rn,
                        brow_slice(hup, r0, rn, n_ff),
                        brow_slice(ff.q8, r0, rn, n_ff),
                        brow_slice(ff.s8, r0, rn, n_ff / fg8), RAD_NONE);
        } else {
            act.step(c, hup, T, r0, rn);
        }
    }
    void step_down_slice(RadCtx* c, int64_t T, int64_t r0, int64_t rn, bool skip_ar = false) const {
        down.step(c, ff, out, T, r0, rn);
        if (op_ar && !skip_ar)
            RAD_ISSUE_N(c, op_ar, rn * n_embd, brow_slice(out, r0, rn, n_embd), RAD_NONE);
    }
    void step_slice(RadCtx* c, int64_t T, int64_t r0, int64_t rn, bool skip_ar = false) const {
        step_up_slice(c, T, r0, rn);
        step_act_slice(c, T, r0, rn);
        step_down_slice(c, T, r0, rn, skip_ar);
    }
    void step_up(RadCtx* c, int64_t T) const { step_up_slice(c, T, 0, T); }
    void step_act(RadCtx* c, int64_t T) const { step_act_slice(c, T, 0, T); }
    void step_down(RadCtx* c, int64_t T) const { step_down_slice(c, T, 0, T); }
    void step(RadCtx* c, int64_t T) const { step_slice(c, T, 0, T); }
};

/* ================================================================== `-`: the dense FFN */
struct NemoChonkDense {
    struct Wire {
        ActQ    in{};      /* [max_tok, embd]      ffn_norm's output, set by the caller */
        rad_buf out = 0;   /* [max_tok, embd]      bf16, the update; set by the caller */
        rad_buf up = 0;    /* [max_tok, dense_ff]  bf16, w1's output */
        ActQ    ff{};      /* [max_tok, dense_ff]  the clamped relu^2 (+ codes for a quantised w2) */
        rad::ktq::KtqAqBuf*     aq = nullptr;
        rad::ktq::KtqNtPrepBuf* nt_prep = nullptr;
    };
    Geom              g{};
    Wire              w{};
    NemoChonkRelu2Mlp mlp{};

    /* The scratch, once for every dense layer; `in` and `out` are the caller's. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, const NemoChonkFfnShape& s,
                            Wire* w, int64_t ff_g8 = 0, bool need_ff_x = true,
                            int64_t shard_align = 0) {
        if (!b || !w) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        const int64_t dff = NemoChonkRelu2Mlp::local_width(
            g, s.dense_ff, true, shard_align > 0 ? shard_align : ff_g8);
        w->up = decl_b(b, nm.f("mistrallarge5_dense.up"), RAD_BF16, { g.max_tok, dff });
        w->ff.x = need_ff_x
            ? decl_b(b, nm.f("mistrallarge5_dense.ff"), RAD_BF16, { g.max_tok, dff })
            : 0;
        if (!w->up || (need_ff_x && !w->ff.x)) return RAD_E_INVAL;
        /* An int8 trunk (Geom::i8_group) reads the down projection's codes; a bf16 trunk keeps the
         * FP8 pair the activation has always carried. */
        const bool i8 = g.i8_group != 0 || ff_g8 > 0;
        const int64_t g8 = ff_g8 > 0 ? ff_g8 : (i8 ? g.i8_group : (int64_t)RAD_SCALE_GROUP);
        return w->ff.declare_qs(b, nm, g, "mistrallarge5_dense.ff", dff, 0, i8, !i8, g8);
    }

    /* `pre`: the checkpoint's "layers.L" for the `-` sublayer itself (dense tensors are filed under
     * the `-` index). */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const NemoChonkFfnShape& s,
                const Wire& wire, const char* pre) {
        g = geom;
        w = wire;
        if (!b || !pre) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        if (g.n_embd != s.embd || !w.in.x || !w.out || !w.up ||
            (!w.ff.x && !(w.ff.q8 && w.ff.s8))) {
            fprintf(stderr, "radiance: layer %d: the dense FFN reads Wire::in and writes Wire::out "
                            "at width %lld; its scratch is NemoChonkDense::declare_wire's\n",
                    l, (long long)s.embd);
            return RAD_E_INVAL;
        }
        char up_buf[64], dn_buf[64];
        std::snprintf(up_buf, sizeof up_buf, "blk.%d.ffn_up", l);
        std::snprintf(dn_buf, sizeof dn_buf, "blk.%d.ffn_down", l);
        auto res = [&](const char* stem) -> const char* {
            RadEncoding e{};
            if (weight_enc(b, nm.f("%s.weight", stem), &e)) return stem;
            const char* legacy = nm.f("%s", stem);
            if (std::strcmp(legacy, stem) != 0 && weight_enc(b, nm.f("%s.weight", legacy), &e))
                return legacy;
            return stem;
        };
        mlp.aq_buf = w.aq;
        mlp.nt_prep_buf = w.nt_prep;
        return mlp.declare(b, nm, g, l, res(up_buf), res(dn_buf),
                           nm.ckpt("%s.ffn.ffn.w1.weight", pre),
                           nm.ckpt("%s.ffn.ffn.w2.weight", pre), s.dense_ff, s.clamp, w.in, w.up,
                           w.ff, w.out);
    }
    /* in -> out, overwriting out. */
    void step(RadCtx* c, const RadBatch* batch) const { mlp.step(c, batch->n_tok); }
    void step_slice(RadCtx* c, int64_t T, int64_t r0, int64_t rn, bool skip_ar = false) const {
        mlp.step_slice(c, T, r0, rn, skip_ar);
    }
};

/* ================================================================== `E`: the latent MoE */
struct NemoChonkMoe {
    struct Config {
        /* This rank's experts [expert_base, expert_base + n_expert) of the model's. 0: all. */
        int64_t n_expert = 0, expert_base = 0;
        /* This rank's routed expert intermediate width (0: full s.expert_ff; < s.expert_ff when
         * width-sharded across TP ranks with n_expert == s.experts, expert_base == 0). */
        int64_t n_ff_exp = 0;
        /* Tokens per routed pass (MoeQ::Config::rows); 0 is capped at 2048. */
        int64_t rows = 0;
        /* Add the shared expert into `out` (bf16). Off: `out` is the routed update and `sout` the
         * shared one, for a wide-residual write that sums them in f32. */
        bool    combine = true;
        /* Round the routed experts' clamp to bf16 before squaring (matching the reference); off squares
         * in f32 like the shared expert. A parity knob. */
        bool    routed_round = true;
        /* Bypass GlmRouter row-split and column-split all_gather collectives during dual-lane
         * prefill overlap (pre-empts upstream #1453 deadlock). */
        bool    no_router_row_split = false;
    };
    struct Wire {
        ActQ    shortcut{};    /* [max_tok, embd]   shortcut_moe_pre_norm's output; caller's */
        ActQ    in{};          /* [max_tok, embd]   ffn_norm's output; caller's */
        rad_buf out = 0;       /* [max_tok, embd]   the routed update (+ shared); caller's */
        rad_buf sout = 0;      /* [max_tok, embd]   the shared expert's output */
        rad_buf sup = 0;       /* [max_tok, shared_ff] */
        ActQ    sff{};         /* [max_tok, shared_ff] */
        /* routed_expert_down_proj's output with its MXFP8 pair (32/ue8m0); then MoeQ's gather,
         * the routed latent sum, all-reduced in place at world > 1. */
        ActQ    lat{};         /* [max_tok, latent] */
        ActQ    ln{};          /* [max_tok, latent] routed_expert_norm's output */
        /* The routed arm's planes (logits, ids, f32 ew, eoff, ecnt, sorted, egu, eff at group 32,
         * edn); its `h` and `route` are set at declare. */
        MoeQKTQ::Wire moe{};
        rad::ktq::KtqAqBuf*     aq = nullptr;
        rad::ktq::KtqAqBuf*     aq_route = nullptr;
        rad::ktq::KtqNtPrepBuf* nt_prep = nullptr;
        rad::ktq::KtqNtPrepBuf* nt_prep_route = nullptr;
    };

    struct PackAr3840Desc {
        rad_buf    u = 0, S = 0;
        rad_weight wl = 0, rl = 0, r1 = 0, w1 = 0;
        ActQ       ffn_out{};
        int64_t    streams = 3;
        double     max_forget = 0.1;
        bool       want_x1 = false;
    };

    Geom              g{};
    NemoChonkFfnShape s{};
    Config            cfg{};
    Wire              w{};
    int               layer = 0;
    bool              has_lat_q = false;
    rad_weight        w_lnorm = 0;
    NemoLinKTQ        fc1{}, fc2{};
    QuantAct          lat_q{};
    NormQuant         ln_nq{};
    NemoChonkRelu2Mlp shared{};
    MoeQKTQ           moe{};
    rad_op            op_fc1_qfp8 = 0;
    int64_t           fc1_qfp8_rows = 0;
    WeightAhead       fc2_ahead{};     /* beside the latent all-reduce (the MTP layer only) */
    rad_op            op_lat_ar = 0, op_lat_ar_ov = 0, op_ln_arn6_ov = 0,
                      op_ln_arn4 = 0, op_ln_arn4_ov = 0, op_ln_arn6_nrank = 0,
                      op_ln_arn6_nrank_ov = 0, op_lat_gather_ar = 0, op_pack_ar3840 = 0,
                      op_fc2_ar = 0, op_add = 0;
    int64_t           lat_gather_ar_max_rows = 0, pack_ar3840_max_rows = 0;
    PackAr3840Desc    pk_desc{};
    bool              shared_own_reduce = true;
    bool              fc2_sharded = false;
    bool              fc2_own_reduce = true;

    /* Rank-0 latent + routing tap for exact offline KTQ calibration (0 MiB extra VRAM).
     * Enabled only when RADIANCE_NEMO_LAT_TAP_DIR is set; captures w.lat.x BEFORE moe.step()
     * (which overwrites w.lat.x in gather) and w.moe.{ids,ew} AFTER moe.step() on prefill steps. */
    bool                          lat_tap_on = false;
    std::string                   lat_tap_dir;
    int64_t                       lat_tap_target = 0;
    mutable int64_t               lat_tap_written = 0;
    mutable bool                  lat_tap_done = false;
    mutable FILE*                 lat_fp = nullptr;
    mutable FILE*                 ids_fp = nullptr;
    mutable FILE*                 ew_fp = nullptr;
    mutable std::vector<uint16_t> tap_lat_host;
    mutable std::vector<int32_t>  tap_ids_i32;
    mutable std::vector<uint16_t> tap_ids_u16;
    mutable std::vector<float>    tap_ew_host;

    ~NemoChonkMoe() {
        if (lat_fp) std::fclose(lat_fp);
        if (ids_fp) std::fclose(ids_fp);
        if (ew_fp)  std::fclose(ew_fp);
    }

    static bool want_fuse_fc1_qfp8() {
        const char* e = std::getenv("RADIANCE_NEMO_FUSE_FC1_QFP8");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool want_pack_ar3840() {
        const char* e = std::getenv("RADIANCE_NEMO_PACK_AR3840");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool want_fuse_lat_gather_ar() {
        const char* e = std::getenv("RADIANCE_NEMO_FUSE_LAT_GATHER_AR");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool want_side_shared() {
        const char* e = std::getenv("RADIANCE_NEMO_SIDE_SHARED");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool want_prefill_overlap() {
        const char* e = std::getenv("RADIANCE_NEMO_PREFILL_OVERLAP");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool want_shard_fc2() {
        const char* e = std::getenv("RADIANCE_NEMO_SHARD_FC2");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool want_width_split() {
        const char* e = std::getenv("RADIANCE_NEMO_WIDTH_SPLIT");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool want_mtp_width_split() {
        const char* e = std::getenv("RADIANCE_NEMO_MTP_WIDTH_SPLIT");
        if (e && *e) return !(e[0] == '0' && !e[1]);
        return want_width_split();
    }
    static bool can_width_split(const NemoChonkFfnShape& s, int world) {
        return world > 1 && (s.expert_ff % ((int64_t)world * 128)) == 0 && (s.experts % 2) == 0;
    }

    static const char* resolve_stem(RadBuilder* b, Names& nm, const char* stem) {
        RadEncoding e{};
        if (weight_enc(b, nm.f("%s.weight", stem), &e)) return stem;
        const char* legacy = nm.f("%s", stem);
        if (std::strcmp(legacy, stem) != 0 && weight_enc(b, nm.f("%s.weight", legacy), &e))
            return legacy;
        return stem;
    }

    static int64_t pass_rows(const Geom& g, const Config& c) {
        const int64_t cap = c.rows > 0 ? c.rows : 2048;
        return cap < g.max_tok ? cap : g.max_tok;
    }
    static int64_t local_experts(const NemoChonkFfnShape& s, const Config& c) {
        return c.n_expert > 0 ? c.n_expert : s.experts;
    }
    static int64_t local_expert_ff(const NemoChonkFfnShape& s, const Config& c) {
        return c.n_ff_exp > 0 ? c.n_ff_exp : s.expert_ff;
    }

    static int check_config(const NemoChonkFfnShape& s, const Config& c) {
        const int64_t ne = local_experts(s, c);
        const int64_t ff = local_expert_ff(s, c);
        if (ne < 1 || c.expert_base < 0 || c.expert_base + ne > s.experts || c.rows < 0 ||
            ff < 128 || ff > s.expert_ff || (ff % 128) != 0) {
            fprintf(stderr, "radiance: mistrallarge5: invalid routed expert slice [%lld, %lld) "
                            "of %lld or local width %lld of %lld\n",
                    (long long)c.expert_base, (long long)(c.expert_base + ne),
                    (long long)s.experts, (long long)ff, (long long)s.expert_ff);
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    /* This rank's whole experts [expert_base, expert_base + n_expert) of the model's: an even
     * split over `world` ranks, or `split` (RadBuildCtx::expert_split, rad_expert_split.h) when
     * it names one. Even counts: the grouped MoE GEMM takes two tables by parity. */
    static int expert_window(const NemoChonkFfnShape& s, int world, int rank, Config* c,
                             const char* split = nullptr) {
        if (!c || world < 1 || rank < 0) return RAD_E_INVAL;
        bool given = false;
        if (!rad_expert_split(s.experts, world, rank, 2, split, &c->n_expert, &c->expert_base,
                              &given)) {
            if (given)
                fprintf(stderr, "radiance: mistrallarge5: expert-split %s does not split %lld "
                                "experts over %d ranks (one even count a rank, comma-separated, "
                                "summing to the model's)\n",
                        split ? split : "", (long long)s.experts, world);
            else
                fprintf(stderr, "radiance: mistrallarge5: %lld experts do not split over %d ranks "
                                "(an even count of whole experts each)\n",
                        (long long)s.experts, world);
            return RAD_E_UNSUPPORTED;
        }
        c->n_ff_exp = s.expert_ff;
        return RAD_OK;
    }

    /* Configure routed expert TP sharding: explicit uneven `--expert-split` always uses expert
     * parallelism; otherwise width-split (all experts, expert_ff / world per rank) when requested
     * and divisible by world * 128, else even expert-parallel whole experts. */
    static int configure_tp(const NemoChonkFfnShape& s, int world, int rank, bool width_split,
                            Config* c, const char* split = nullptr) {
        if (!c || world < 1 || rank < 0) return RAD_E_INVAL;
        if (split && *split) return expert_window(s, world, rank, c, split);
        if (width_split && can_width_split(s, world)) {
            c->n_expert = s.experts;
            c->expert_base = 0;
            c->n_ff_exp = s.expert_ff / world;
            return RAD_OK;
        }
        return expert_window(s, world, rank, c, nullptr);
    }

    static void fill_moe_src(Names& nm, const Geom& g, const NemoChonkFfnShape& s,
                             const Config& c, const char* pre, MoeQKTQ::Src* ms) {
        *ms = MoeQKTQ::Src{};
        ms->router = nm.ckpt("%s.gate.weight", pre);
        ms->router_bias = nm.ckpt("%s.router_biases", pre);
        ms->experts = nm.ckpt("%s.experts", pre);
        /* Ungated: w1 is the only up shard and w2 the down projection. */
        ms->expert_up = "w1";
        ms->expert_down = "w2";
        MoeQKTQ::Config& mc = ms->cfg;
        mc.n_expert = local_experts(s, c);
        mc.n_expert_all = s.experts;
        mc.expert_base = c.expert_base;
        mc.top_k = s.top_k;
        mc.n_ff_exp = local_expert_ff(s, c);
        mc.n_ff_exp_full = s.expert_ff;
        /* NORMALIZED_SIGMOID: sigmoid scores, the F32 bias added to the scores for selection only
         * (router_bias_space "score"), the kept unbiased scores renormalised then x routed_scale. */
        mc.sigmoid_router = 1;
        mc.router_bias_logit = s.router_bias_logit ? 1 : 0;
        mc.router_fuse = 1;
        mc.norm_topk = 1;
        mc.route_scale = s.route_scale;
        mc.router_k = s.embd;
        mc.no_router_row_split = c.no_router_row_split;
        mc.ungated = 1;
        mc.relu2_limit = s.clamp;
        mc.relu2_round = c.routed_round ? 1 : 0;
        mc.allow_mxfp4 = 1;
        mc.no_reduce = 1;   /* fused into ln_nq (ar_rmsnorm_had_quant_iq8r) or issued via op_lat_ar */
        mc.rows = pass_rows(g, c);
        mc.probed_expert = c.expert_base;
    }

    /* Probe layer `l`'s expert format: accepts KTQ-v1 (ktqi), native MXFP4, or BF16. */
    static int probe(RadBuilder* b, Names& nm, const Geom& g, int l, const NemoChonkFfnShape& s,
                     const Config& c, const char* pre, MoeQKTQ::Src* out) {
        if (!b || !pre || !out) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        RAD_ARCH_TRY(check_config(s, c));
        fill_moe_src(nm, g, s, c, pre, out);
        MoeQKTQ::Config& mc = out->cfg;
        const bool even_split =
            (c.n_expert == s.experts && c.expert_base == 0) ||
            (g.world > 0 && (s.experts % g.world) == 0 &&
             c.n_expert == s.experts / g.world &&
             c.expert_base == (int64_t)g.rank * c.n_expert);
        if (even_split && g.world >= 1 && g.world <= 8 && (8 % g.world) == 0 &&
            (s.experts % 8) == 0) {
            const int64_t rk_nc = 8 / g.world;
            const int64_t rk_c0 = (int64_t)g.rank * rk_nc;
            const int64_t rk_ce = s.experts / 8;
            const char* rk0_decl = nm.f("blk.%d.ffn_up_exps.rk.%lld", l, (long long)rk_c0);
            const char* rk0_src  = nm.ckpt("blk.%d.ffn_up_exps.rk.%lld", l, (long long)rk_c0);
            RAD_ARCH_TRY(map_copy(b, rk0_decl, rk0_src));
            RadEncoding re{};
            int64_t rs[RAD_MAX_RANK]{};
            uint32_t rr = 0;
            if (rad_weight_encoding(b, rk0_decl, &re, rs, &rr) == RAD_OK &&
                rad_enc_is(&re, "plain") && re.n_planes == 1 &&
                (re.plane[0].dtype == RAD_U32 || re.plane[0].dtype == RAD_U8) &&
                rr == 3 && ktqi_rate_ok((int)rs[0]) && rs[1] >= 1 && rs[2] >= 1) {
                mc.n_expert         = s.experts / g.world;
                mc.expert_base      = (int64_t)g.rank * mc.n_expert;
                mc.n_ff_exp         = s.expert_ff;
                mc.expert_ragged    = 1;
                mc.rk_chunk_exp     = rk_ce;
                mc.rk_chunk_base    = rk_c0;
                mc.rk_n_chunks      = rk_nc;
                mc.rk_chunk0_mapped = 1;
                return RAD_OK;
            }
        }
        RAD_ARCH_TRY(MoeQKTQ::probe(b, nm, l, *out, &mc));
        RadEncoding e{};
        const char* pn = nm.f("blk.%d.ffn_up_exps.%lld.weight", l,
                              (long long)(mc.probed_expert + mc.probed_count - 1));
        if (!weight_enc(b, pn, &e)) {
            mc.expert_mx = 1;
            return RAD_OK;
        }
        if (!mc.expert_ktqi && !mc.expert_mx && !mc.expert_bf16 && !mc.expert_heph) {
            char en[256] = {};
            rad_enc_format(&e, en, sizeof en);
            fprintf(stderr, "radiance: nemochonk_ktq: '%s' is %s; routed experts must be "
                            "ktqi, ragged ktqi, heph, OCP MXFP4, or BF16\n", pn, en);
            return RAD_E_DTYPE;
        }
        return RAD_OK;
    }

    /* Declare the routed intermediates (`egu` and `eff` + optional MXFP8 pair) for one local
     * expert width `eff_w`. Models with per-layer pruned expert widths call this once per unique
     * `eff_w` so `brows()` keeps the exact trailing stride (the arena aliases them automatically).
     * When `tag` is null or empty, keeps the legacy names (`mistrallarge5_moe.{egu,eff}`). */
    static int declare_expert_wire(RadBuilder* b, Names& nm, const Geom& g,
                                   const NemoChonkFfnShape& s, const Config& c, int64_t eff_w,
                                   const char* tag, MoeQKTQ::Wire* m, bool need_eff_x = true,
                                   bool need_mx_act = true) {
        if (!b || !m || eff_w <= 0) return RAD_E_INVAL;
        const int64_t slots = pass_rows(g, c) * s.top_k;
        auto decl_exp_act = [&](ActQ& a, const char* name, int64_t width, int64_t rows) {
            a.group = RAD_MX_GROUP;
            a.ue8m0 = true;
            return a.declare_qs(b, nm, mistrallarge5_expert_geom(g, width), name, width, rows);
        };
        char egu_name[96], eff_name[96];
        if (tag && *tag) {
            std::snprintf(egu_name, sizeof egu_name, "mistrallarge5_moe.egu%s", tag);
            std::snprintf(eff_name, sizeof eff_name, "mistrallarge5_moe.eff%s", tag);
        } else {
            std::snprintf(egu_name, sizeof egu_name, "mistrallarge5_moe.egu");
            std::snprintf(eff_name, sizeof eff_name, "mistrallarge5_moe.eff");
        }
        /* Ungated: the first GEMM is local expert_ff wide, not twice it. Omit the BF16 eff.x plane
         * when all MoE layers use fused MXFP4 activation or KTQ (frees ~160-320 MiB/card arena). */
        m->egu = decl_b(b, nm.f("%s", egu_name), RAD_BF16, { slots, eff_w });
        m->eff = ActQ{};
        m->eff.x = need_eff_x ? decl_b(b, nm.f("%s", eff_name), RAD_BF16, { slots, eff_w }) : 0;
        if (!m->egu || (need_eff_x && !m->eff.x)) return RAD_E_INVAL;
        if (need_mx_act) RAD_ARCH_TRY(decl_exp_act(m->eff, eff_name, eff_w, slots));
        return RAD_OK;
    }

    /* The scratch, once for every MoE layer (with `with_expert_wire=false`, the caller declares
     * `egu`/`eff` per unique local expert width via declare_expert_wire); `shortcut`, `in` and
     * `out` are the caller's. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, const NemoChonkFfnShape& s,
                            const Config& c, Wire* w, bool need_eff_x = true, int64_t fc2_g8 = 0,
                            int64_t sff_g8 = 0, bool need_mx_act = true, bool need_sff_x = true,
                            bool with_expert_wire = true, int64_t sff_align = 0) {
        if (!b || !w) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        RAD_ARCH_TRY(check_config(s, c));
        const int64_t T = g.max_tok, slots = pass_rows(g, c) * s.top_k;
        const int64_t ne = local_experts(s, c), ff = local_expert_ff(s, c);
        const bool i8 = g.i8_group > 0 || sff_g8 > 0;
        const int64_t g8 = sff_g8 > 0 ? sff_g8 : (g.i8_group > 0 ? g.i8_group : (int64_t)RAD_SCALE_GROUP);
        const int64_t sff = NemoChonkRelu2Mlp::local_width(
            g, s.shared_ff, NemoChonkRelu2Mlp::want_shard_shared(),
            sff_align > 0 ? sff_align : sff_g8);
        w->sup = decl_b(b, nm.f("mistrallarge5_moe.shared_up"), RAD_BF16, { T, sff });
        w->sff.x = need_sff_x
            ? decl_b(b, nm.f("mistrallarge5_moe.shared_ff"), RAD_BF16, { T, sff })
            : 0;
        w->sout = decl_b(b, nm.f("mistrallarge5_moe.shared_out"), RAD_BF16, { T, s.embd });
        w->lat.x = decl_b(b, nm.f("mistrallarge5_moe.latent"), RAD_BF16, { T, s.latent });
        w->ln.x = decl_b(b, nm.f("mistrallarge5_moe.latent_norm"), RAD_BF16, { T, s.latent });
        if (!w->sup || (need_sff_x && !w->sff.x) || !w->sout || !w->lat.x || !w->ln.x)
            return RAD_E_INVAL;
        RAD_ARCH_TRY(w->sff.declare_qs(b, nm, g, "mistrallarge5_moe.shared_ff", sff, 0,
                                       i8, !i8, g8));
        if (want_prefill_overlap() && g.world > 1) {
            /* Exclude shared-arm scratch from routed-arm buffer aliasing so SideOps can overlap.
             * Skip concurrent buffer registration when RADIANCE_NEMO_PREFILL_OVERLAP=0 so opt-out
             * runs open zero lane-1 scratch regions or second AQL queues. */
            RAD_ARCH_TRY(rad_buf_concurrent(b, w->sup));
            if (w->sff.x)  RAD_ARCH_TRY(rad_buf_concurrent(b, w->sff.x));
            if (w->sff.q8) RAD_ARCH_TRY(rad_buf_concurrent(b, w->sff.q8));
            if (w->sff.s8) RAD_ARCH_TRY(rad_buf_concurrent(b, w->sff.s8));
            if (w->sff.q)  RAD_ARCH_TRY(rad_buf_concurrent(b, w->sff.q));
            if (w->sff.s)  RAD_ARCH_TRY(rad_buf_concurrent(b, w->sff.s));
            RAD_ARCH_TRY(rad_buf_concurrent(b, w->sout));
        }
        if (!g.w_bf16) {
            if (fc2_g8 > 0 && fc2_g8 != g.i8_group && g.i8_group > 0) {
                RAD_ARCH_TRY(w->ln.declare_pair(b, nm, g, "mistrallarge5_moe.latent_norm",
                                                s.latent, 0, true, fc2_g8, "rmsnorm_had_quant_i8g"));
            } else {
                RAD_ARCH_TRY(w->ln.declare_trunk(b, nm, g, "mistrallarge5_moe.latent_norm",
                                                 s.latent));
            }
        }
        /* MXFP8 activations for the MXFP4 experts: per-32 E4M3 under E8M0 scales. Omitted on pure
         * KTQ-v1 / BF16 containers where no layer uses MXFP4 experts (saves arena VRAM). */
        auto decl_exp_act = [&](ActQ& a, const char* name, int64_t width, int64_t rows) {
            a.group = RAD_MX_GROUP;
            a.ue8m0 = true;
            return a.declare_qs(b, nm, mistrallarge5_expert_geom(g, width), name, width, rows);
        };
        if (need_mx_act)
            RAD_ARCH_TRY(decl_exp_act(w->lat, "mistrallarge5_moe.latent", s.latent, 0));

        MoeQKTQ::Wire& m = w->moe;
        const int64_t route_pitch = m.ecnt_pitch;    /* above 0: the caller's routing table */
        const rad_buf route_table = route_pitch > 0 ? m.ecnt : 0;
        m = MoeQKTQ::Wire{};
        m.logits = decl_b(b, nm.f("mistrallarge5_moe.logits"), RAD_F32, { T, s.experts });
        m.ids = decl_b(b, nm.f("mistrallarge5_moe.ids"), RAD_I32, { T, s.top_k });
        m.ew = decl_b(b, nm.f("mistrallarge5_moe.ew"), RAD_F32, { T, s.top_k });
        m.eoff = decl_b(b, nm.f("mistrallarge5_moe.eoff"), RAD_I32, { ne + 1 });
        m.ecnt = route_table ? route_table
                             : decl_b(b, nm.f("mistrallarge5_moe.ecnt"), RAD_I32, { ne },
                                      RAD_BUF_PERSIST);
        m.ecnt_pitch = route_pitch;
        m.sorted = decl_b(b, nm.f("mistrallarge5_moe.sorted"), RAD_I32, { slots });
        m.edn = decl_b(b, nm.f("mistrallarge5_moe.edn"), RAD_BF16, { slots, s.latent });
        if (!m.logits || !m.ids || !m.ew || !m.eoff || !m.ecnt || !m.sorted || !m.edn)
            return RAD_E_INVAL;
        if (!with_expert_wire) return RAD_OK;
        return declare_expert_wire(b, nm, g, s, c, ff, nullptr, &m, need_eff_x, need_mx_act);
    }

    /* Phase 1 of declare: routed_expert_down_proj (fc1), optional MXFP8 activation quant, router,
     * and routed experts up to edn (before the latent all-reduce). */
    int declare_pre_ar(RadBuilder* b, Names& nm, const Geom& geom, int l,
                       const NemoChonkFfnShape& shape, const Config& config, const Wire& wire,
                       const char* pre, const MoeQKTQ::Src* probed = nullptr) {
        g = geom;
        s = shape;
        cfg = config;
        w = wire;
        layer = l;
        op_fc1_qfp8 = 0;
        fc1_qfp8_rows = 0;
        op_lat_ar = op_lat_ar_ov = op_ln_arn6_ov = op_ln_arn4 = op_ln_arn4_ov =
            op_ln_arn6_nrank = op_ln_arn6_nrank_ov = op_lat_gather_ar = op_pack_ar3840 =
            op_fc2_ar = op_add = 0;
        lat_gather_ar_max_rows = pack_ar3840_max_rows = 0;
        pk_desc = {};
        if (!b || !pre) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        RAD_ARCH_TRY(check_config(s, cfg));
        if (g.n_embd != s.embd || !w.shortcut.x || !w.in.x || !w.out || !w.sout || !w.sup ||
            (!w.sff.x && !(w.sff.q8 && w.sff.s8)) || !w.lat.x || !w.ln.x || !w.moe.logits ||
            !w.moe.ids || !w.moe.ew) {
            fprintf(stderr, "radiance: layer %d: the latent MoE reads Wire::shortcut and Wire::in "
                            "and writes Wire::out at width %lld; its scratch is "
                            "NemoChonkMoe::declare_wire's\n", l, (long long)s.embd);
            return RAD_E_INVAL;
        }
        const RadWeightGroup grp = grp_layer(l);

        /* ---- routed_expert_down_proj: hidden -> latent over the shortcut. */
        char lat_in_buf[64];
        std::snprintf(lat_in_buf, sizeof lat_in_buf, "blk.%d.ffn_latent_in", l);
        const char* lat_in = resolve_stem(b, nm, lat_in_buf);
        const char* fc1_src = nm.ckpt("%s.routed_expert_down_proj.weight", pre);
        if (!fc1.mapped) RAD_ARCH_TRY(fc1.probe(b, nm, g, lat_in, { fc1_src }));
        RAD_ARCH_TRY(check_trellis_align(b, nm.f("%s.weight", lat_in), s.latent, s.embd));
        fc1.aq_buf = w.aq_route ? w.aq_route : w.aq;
        fc1.nt_prep_buf = w.nt_prep_route ? w.nt_prep_route : w.nt_prep;
        RAD_ARCH_TRY(fc1.declare(b, nm, g, lat_in, s.latent, s.embd,
                                 RAD_SHARD_NONE, grp, { fc1_src }, w.shortcut, w.lat.x));

        /* ---- probe routed experts before declaring lat_q (KTQ and BF16 experts read BF16 lat.x directly). */
        MoeQKTQ::Src ms{};
        if (probed) {
            ms = *probed;
        } else {
            RAD_ARCH_TRY(probe(b, nm, g, l, s, cfg, pre, &ms));
        }
        if (!ms.cfg.expert_ktqi && !ms.cfg.expert_mx && !ms.cfg.expert_bf16 && !ms.cfg.expert_ragged &&
            !ms.cfg.expert_heph)
            return RAD_E_DTYPE;
        if (ms.cfg.expert_bf16 && !w.moe.eff.x) {
            fprintf(stderr, "radiance: layer %d: plain bf16 routed experts require Wire::moe.eff.x\n", l);
            return RAD_E_INVAL;
        }

        const Geom gl = mistrallarge5_expert_geom(g, s.latent);
        has_lat_q = ms.cfg.expert_mx || ms.cfg.expert_heph;   /* HEPH: the same activations */
        if (has_lat_q) {
            const bool lat_ok = w.lat.q && w.lat.s && w.lat.group == RAD_MX_GROUP && w.lat.ue8m0 &&
                                !w.lat.q8_fed && w.moe.eff.q && w.moe.eff.s &&
                                w.moe.eff.group == RAD_MX_GROUP && w.moe.eff.ue8m0;
            if (!lat_ok) {
                fprintf(stderr, "radiance: layer %d: MXFP4 and HEPH routed experts require Wire::lat.{q,s} "
                                "and Wire::moe.eff.{q,s}\n", l);
                return RAD_E_INVAL;
            }
            RAD_ARCH_TRY(lat_q.declare(b, gl, w.lat, s.latent));
            if (want_fuse_fc1_qfp8() && !g.w_bf16 &&
                fc1.i8 && fc1.i8_rot && !fc1.iqr && !fc1.op_q &&
                fc1.w_dtype == RAD_I8 && fc1.ws_dtype == RAD_BF16 &&
                fc1.w_group == RAD_SCALE_GROUP && std::strcmp(fc1.qdt_name, "i8a8h") == 0 &&
                w.shortcut.q8_fed && w.shortcut.q8_rot && w.shortcut.q8 && w.shortcut.s8 &&
                w.shortcut.g8 == RAD_SCALE_GROUP &&
                w.lat.group == RAD_MX_GROUP && w.lat.ue8m0 && !w.lat.q8_fed &&
                (s.latent % RAD_MX_GROUP) == 0 && (s.embd % RAD_SCALE_GROUP) == 0 &&
                rad_op_declared(b, "gemm_nt_q_quant_fp8")) {
                const int64_t hi = std::min<int64_t>(g.max_tok, 64);
                if (hi >= 1) {
                    const rad_op h = RAD_OP_OPT(b, "gemm_nt_q_quant_fp8",
                                                RAD_PARAMS(RAD_RANGE("M", 1, hi),
                                                           RAD_INT("N", s.latent),
                                                           RAD_INT("K", s.embd),
                                                           RAD_INT("group", RAD_SCALE_GROUP),
                                                           RAD_INT("out_group", RAD_MX_GROUP),
                                                           RAD_INT("ue8m0", 1),
                                                           RAD_STR("dtype", "i8a8h")),
                                                RAD_WEIGHTS(fc1.w, fc1.ws));
                    if (h && rad_op_resolved(b, h)) {
                        op_fc1_qfp8 = rw(b, h, { w.shortcut.q8, w.shortcut.s8 },
                                         { w.lat.q, w.lat.s });
                        if (op_fc1_qfp8) fc1_qfp8_rows = hi;
                    }
                }
            }
        }

        Geom ge = gl;
        ge.n_ff_all = s.expert_ff;
        if (ms.cfg.expert_ktqi || ms.cfg.expert_bf16 || ms.cfg.expert_ragged) ge.w_bf16 = true;
        MoeQKTQ::Wire mw = w.moe;
        mw.h = w.lat;
        mw.route = w.shortcut.x;
        RAD_ARCH_TRY(moe.declare(b, nm, ge, l, mw, ms, false, false));
        moe.declare_ktqi_down_gather(b);
        lat_tap_on = false;
        if (g.rank == 0) {
            const char* td = std::getenv("RADIANCE_NEMO_LAT_TAP_DIR");
            if (td && *td) {
                lat_tap_on = true;
                lat_tap_dir = td;
                const char* tt = std::getenv("RADIANCE_NEMO_LAT_TAP_TOKENS");
                const long long tgt = (tt && *tt) ? std::strtoll(tt, nullptr, 10) : 131072LL;
                lat_tap_target = tgt > 0 ? (int64_t)tgt : 131072;
            }
        }
        return RAD_OK;
    }

    /* Phase 2 of declare: latent all-reduce + norm (including optional n=768 wire=6 AR and packed
     * 3072+768=3840 mixer+latent collective), fc2, and the shared expert. */
    int declare_post_ar(RadBuilder* b, Names& nm, const char* pre,
                        const PackAr3840Desc* pk = nullptr) {
        const RadWeightGroup grp = grp_layer(layer);
        char lat_out_buf[64], sh_up_buf[64], sh_dn_buf[64];
        std::snprintf(lat_out_buf, sizeof lat_out_buf, "blk.%d.ffn_latent_out", layer);
        std::snprintf(sh_up_buf,   sizeof sh_up_buf,   "blk.%d.ffn_up_shexp", layer);
        std::snprintf(sh_dn_buf,   sizeof sh_dn_buf,   "blk.%d.ffn_down_shexp", layer);
        const char* fc2_base = resolve_stem(b, nm, lat_out_buf);
        const char* sh_up    = resolve_stem(b, nm, sh_up_buf);
        const char* sh_dn    = resolve_stem(b, nm, sh_dn_buf);
        const char* fc2_src  = nm.ckpt("%s.routed_expert_up_proj.weight", pre);
        {
            const char* nn = nm.f("blk.%d.ffn_latent_norm.weight", layer);
            RAD_ARCH_TRY(map_copy(b, nn, nm.ckpt("%s.routed_expert_norm.weight", pre)));
            w_lnorm = decl_w(b, nn, RAD_F32, { s.latent }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                             grp);
            if (!w_lnorm) return RAD_E_INVAL;
            if (!fc2.mapped) RAD_ARCH_TRY(fc2.probe(b, nm, g, fc2_base, { fc2_src }));
            op_lat_ar = 0;
            op_lat_ar_ov = 0;
            if (g.world > 1) {
                op_lat_ar = WideResid::decl_stock_ar(b, g, w.lat.x, s.latent, g.max_tok, g.dtype);
                if (!op_lat_ar) return RAD_E_INVAL;
                if (want_prefill_overlap())
                    op_lat_ar_ov = WideResid::decl_stock_ar_overlap(b, g, w.lat.x, s.latent,
                                                                    g.max_tok, g.dtype, 1);
            }
            Geom gn = g;
            gn.n_embd = s.latent;
            gn.eps = s.eps;
            int fuse_ar = (g.world == 2 && !g.w_bf16 && fc2.probed_i8 &&
                           w.ln.q8_fed && w.ln.q8_rot &&
                           rad_op_declared(b, "ar_rmsnorm_had_quant_i8g"))
                              ? kArAny : kArNone;
            /* Brilliance: a declared schema does not mean this rank's transport has a kernel for
             * the fused reduction (Windows TP2), and NormQuant fails the load when it declares one
             * that resolves to none. Probe it first and keep the plain all-reduce otherwise. */
            if (fuse_ar != kArNone &&
                !RAD_OP_OPT(b, "ar_rmsnorm_had_quant_i8g",
                            RAD_PARAMS(RAD_RANGE("M", 1, gn.max_tok), RAD_INT("n", s.latent),
                                       RAD_F64("eps", gn.eps), RAD_INT("group", w.ln.cg()),
                                       RAD_INT("world_size", gn.world), RAD_STR("dtype", gn.dtype),
                                       RAD_F64("wadd", gn.wadd)),
                            RAD_WEIGHTS(w_lnorm)))
                fuse_ar = kArNone;
            RAD_ARCH_TRY(ln_nq.declare(b, gn, w_lnorm, w.lat.x, w.ln, s.latent, 0, 0, fuse_ar));
            /* SDK NormQuant skips wire=6 when n % 512 != 0 (s.latent == 768); probe wire=6 via
             * RAD_OP_OPT so stock libr4d's n=768 wire=6 kernel activates automatically. */
            if (fuse_ar == kArAny && !ln_nq.op_arn6 && gn.world == 2 && !gn.wire_exact &&
                (s.latent == 768 || (s.latent % 512) == 0) && w.ln.q8 && w.ln.s8 && w.ln.x) {
                const rad_op h6 = RAD_OP_OPT(
                    b, "ar_rmsnorm_had_quant_i8g",
                    RAD_PARAMS(RAD_RANGE("M", 1, gn.max_tok), RAD_INT("n", s.latent),
                               RAD_F64("eps", gn.eps), RAD_INT("group", w.ln.cg()),
                               RAD_INT("world_size", gn.world), RAD_STR("dtype", gn.dtype),
                               RAD_F64("wadd", gn.wadd), RAD_INT("wire", 6)),
                    RAD_WEIGHTS(w_lnorm));
                if (h6 && rad_op_resolved(b, h6)) {
                    const rad_buf rds6[1] = { w.lat.x };
                    const rad_buf wrs6[4] = { w.ln.q8, w.ln.s8, w.ln.x, w.lat.x };
                    rad_op_reads(b, h6, rds6, 1);
                    rad_op_writes(b, h6, wrs6, 4);
                    ln_nq.op_arn6 = h6;
                }
            }
            /* Optional TP2 wire=6 overlap=1 variant for lane-1 prefill overlap. */
            op_ln_arn6_ov = 0;
            if (fuse_ar == kArAny && ln_nq.op_arn6 && gn.world == 2 && !gn.wire_exact &&
                want_prefill_overlap() && w.ln.q8 && w.ln.s8 && w.ln.x) {
                const rad_op h6o = RAD_OP_OPT(
                    b, "ar_rmsnorm_had_quant_i8g",
                    RAD_PARAMS(RAD_RANGE("M", 1, gn.max_tok), RAD_INT("n", s.latent),
                               RAD_F64("eps", gn.eps), RAD_INT("group", w.ln.cg()),
                               RAD_INT("world_size", gn.world), RAD_STR("dtype", gn.dtype),
                               RAD_F64("wadd", gn.wadd), RAD_INT("wire", 6),
                               RAD_INT("overlap", 1)),
                    RAD_WEIGHTS(w_lnorm));
                if (h6o && rad_op_resolved(b, h6o)) {
                    const rad_buf rds6[1] = { w.lat.x };
                    const rad_buf wrs6[4] = { w.ln.q8, w.ln.s8, w.ln.x, w.lat.x };
                    rad_op_reads(b, h6o, rds6, 1);
                    rad_op_writes(b, h6o, wrs6, 4);
                    op_ln_arn6_ov = h6o;
                }
            }
            /* Optional TP4/TP8 exact-wire (wire=0) AR + RMSNorm + FWHT128 + i8g (group in {128, 256}),
             * probed for both wire=exact and wire=wht6 (exact-threshold rows) plus overlap=1 when
             * prefill overlap is enabled. */
            op_ln_arn4 = 0;
            op_ln_arn4_ov = 0;
            if ((gn.world == 4 || gn.world == 8) && !g.w_bf16 && fc2.probed_i8 &&
                w.ln.q8_fed && w.ln.q8_rot && w.ln.q8 && w.ln.s8 && w.ln.x &&
                (w.ln.g8 == 128 || w.ln.g8 == 256) && (s.latent % w.ln.g8) == 0 &&
                rad_op_declared(b, "ar_rmsnorm_had_quant_i8g")) {
                const rad_op h4 = RAD_OP_OPT(
                    b, "ar_rmsnorm_had_quant_i8g",
                    RAD_PARAMS(RAD_RANGE("M", 1, gn.max_tok), RAD_INT("n", s.latent),
                               RAD_F64("eps", gn.eps), RAD_INT("group", w.ln.g8),
                               RAD_INT("world_size", gn.world), RAD_STR("dtype", gn.dtype),
                               RAD_F64("wadd", gn.wadd), RAD_INT("wire", 0)),
                    RAD_WEIGHTS(w_lnorm));
                if (h4 && rad_op_resolved(b, h4)) {
                    const rad_buf rds4[1] = { w.lat.x };
                    const rad_buf wrs4[4] = { w.ln.q8, w.ln.s8, w.ln.x, w.lat.x };
                    rad_op_reads(b, h4, rds4, 1);
                    rad_op_writes(b, h4, wrs4, 4);
                    op_ln_arn4 = h4;
                }
                if (want_prefill_overlap() && op_ln_arn4) {
                    const rad_op h4o = RAD_OP_OPT(
                        b, "ar_rmsnorm_had_quant_i8g",
                        RAD_PARAMS(RAD_RANGE("M", 1, gn.max_tok), RAD_INT("n", s.latent),
                                   RAD_F64("eps", gn.eps), RAD_INT("group", w.ln.g8),
                                   RAD_INT("world_size", gn.world), RAD_STR("dtype", gn.dtype),
                                   RAD_F64("wadd", gn.wadd), RAD_INT("wire", 0),
                                   RAD_INT("overlap", 1)),
                        RAD_WEIGHTS(w_lnorm));
                    if (h4o && rad_op_resolved(b, h4o)) {
                        const rad_buf rds4[1] = { w.lat.x };
                        const rad_buf wrs4[4] = { w.ln.q8, w.ln.s8, w.ln.x, w.lat.x };
                        rad_op_reads(b, h4o, rds4, 1);
                        rad_op_writes(b, h4o, wrs4, 4);
                        op_ln_arn4_ov = h4o;
                    }
                }
            }
            /* Optional TP4/TP8 wire=6 latent AR + RMSNorm + FWHT128 + i8g (plus overlap=1 when
             * prefill overlap is enabled) for n_lat >= 768 (n_lat % 256 == 0) and group in {128, 256}. */
            op_ln_arn6_nrank = 0;
            op_ln_arn6_nrank_ov = 0;
            if ((gn.world == 4 || gn.world == 8) && !gn.wire_exact && !g.w_bf16 && fc2.probed_i8 &&
                w.ln.q8_fed && w.ln.q8_rot && w.ln.q8 && w.ln.s8 && w.ln.x &&
                (w.ln.g8 == 128 || w.ln.g8 == 256) &&
                (s.latent % 256) == 0 && s.latent >= 768 && (s.latent % w.ln.g8) == 0 &&
                rad_op_declared(b, "ar_rmsnorm_had_quant_i8g")) {
                const rad_op h6n = RAD_OP_OPT(
                    b, "ar_rmsnorm_had_quant_i8g",
                    RAD_PARAMS(RAD_RANGE("M", 1, gn.max_tok), RAD_INT("n", s.latent),
                               RAD_F64("eps", gn.eps), RAD_INT("group", w.ln.g8),
                               RAD_INT("world_size", gn.world), RAD_STR("dtype", gn.dtype),
                               RAD_F64("wadd", gn.wadd), RAD_INT("wire", 6)),
                    RAD_WEIGHTS(w_lnorm));
                if (h6n && rad_op_resolved(b, h6n)) {
                    const rad_buf rds6[1] = { w.lat.x };
                    const rad_buf wrs6[4] = { w.ln.q8, w.ln.s8, w.ln.x, w.lat.x };
                    rad_op_reads(b, h6n, rds6, 1);
                    rad_op_writes(b, h6n, wrs6, 4);
                    op_ln_arn6_nrank = h6n;
                }
                if (want_prefill_overlap() && op_ln_arn6_nrank) {
                    const rad_op h6no = RAD_OP_OPT(
                        b, "ar_rmsnorm_had_quant_i8g",
                        RAD_PARAMS(RAD_RANGE("M", 1, gn.max_tok), RAD_INT("n", s.latent),
                                   RAD_F64("eps", gn.eps), RAD_INT("group", w.ln.g8),
                                   RAD_INT("world_size", gn.world), RAD_STR("dtype", gn.dtype),
                                   RAD_F64("wadd", gn.wadd), RAD_INT("wire", 6),
                                   RAD_INT("overlap", 1)),
                        RAD_WEIGHTS(w_lnorm));
                    if (h6no && rad_op_resolved(b, h6no)) {
                        const rad_buf rds6[1] = { w.lat.x };
                        const rad_buf wrs6[4] = { w.ln.q8, w.ln.s8, w.ln.x, w.lat.x };
                        rad_op_reads(b, h6no, rds6, 1);
                        rad_op_writes(b, h6no, wrs6, 4);
                        op_ln_arn6_nrank_ov = h6no;
                    }
                }
            }
            op_lat_gather_ar = 0;
            lat_gather_ar_max_rows = 0;
            if ((g.world == 2 || g.world == 4 || g.world == 8) && !g.w_bf16 && fc2.probed_i8 &&
                (s.latent == 768 || s.latent == 1536) && !moe.op_combine &&
                w.ln.q8_fed && w.ln.q8_rot && w.ln.q8 && w.ln.s8 &&
                (w.ln.g8 == 128 || w.ln.g8 == 256) && want_fuse_lat_gather_ar() &&
                rad_op_declared(b, "ar_moe_gather_rmsnorm_had_quant_i8g")) {
                const int64_t cap = WideResid::ar_oneshot_row_cap(
                    g.world, s.latent,
                    std::min<int64_t>(std::min<int64_t>(g.max_tok, moe.c.rows), 64));
                const RadParam lps[] = {
                    RAD_INT("world_size", g.world), RAD_RANGE("M", 1, cap),
                    RAD_INT("n", s.latent), RAD_INT("top_k", s.top_k),
                    RAD_INT("group", w.ln.g8), RAD_F64("eps", s.eps),
                    RAD_STR("dtype", "bf16"),
                };
                const rad_weight lws[] = { w_lnorm };
                rad_op lh = rad_decl_op_optional(b, "ar_moe_gather_rmsnorm_had_quant_i8g",
                                                 lps, (int)(sizeof lps / sizeof lps[0]), lws, 1);
                if (lh && rad_op_resolved(b, lh)) {
                    const rad_buf rds[] = { w.moe.edn, w.moe.ew, w.moe.sorted };
                    const rad_buf wrs[] = { w.ln.q8, w.ln.s8 };
                    rad_op_reads(b, lh, rds, 3);
                    rad_op_writes(b, lh, wrs, 2);
                    op_lat_gather_ar = lh;
                    lat_gather_ar_max_rows = cap;
                    moe.gather_lat_ar_rows = cap;
                }
            }
            op_pack_ar3840 = 0;
            pack_ar3840_max_rows = 0;
            const bool pack_geom_ok = (g.n_embd == 3072 && s.latent == 768) ||
                                      (g.n_embd == 5632 && s.latent == 1536);
            if (pk && want_pack_ar3840() && want_fuse_lat_gather_ar() &&
                (g.world == 2 || g.world == 4 || g.world == 8) && !g.w_bf16 && fc2.probed_i8 &&
                pack_geom_ok && !moe.op_combine && pk->u && pk->S && pk->wl && pk->rl &&
                pk->r1 && pk->w1 &&
                pk->ffn_out.q8_fed && pk->ffn_out.q8_rot && pk->ffn_out.q8 && pk->ffn_out.s8 &&
                (pk->ffn_out.g8 == 128 || pk->ffn_out.g8 == 256) &&
                w.ln.q8_fed && w.ln.q8_rot && w.ln.q8 && w.ln.s8 &&
                (w.ln.g8 == 128 || w.ln.g8 == 256) &&
                rad_op_declared(b, "ar_wres_write_read_moe_gather_norm_had_quant_i8g")) {
                const int64_t cap = WideResid::ar_oneshot_row_cap(
                    g.world, g.n_embd + s.latent,
                    std::min<int64_t>(std::min<int64_t>(g.max_tok, moe.c.rows), 64));
                const RadParam pps[] = {
                    RAD_INT("world_size", g.world), RAD_RANGE("M", 1, cap),
                    RAD_INT("n", g.n_embd), RAD_INT("n_lat", s.latent),
                    RAD_INT("top_k", s.top_k), RAD_INT("streams", pk->streams),
                    RAD_INT("group", pk->ffn_out.g8), RAD_INT("lat_group", w.ln.g8),
                    RAD_F64("max_forget", pk->max_forget), RAD_F64("eps", g.eps),
                    RAD_F64("lat_eps", s.eps), RAD_STR("dtype", "bf16"),
                };
                const rad_weight pws[5] = { pk->wl, pk->rl, pk->r1, pk->w1, w_lnorm };
                rad_op ph = rad_decl_op_optional(
                    b, "ar_wres_write_read_moe_gather_norm_had_quant_i8g",
                    pps, (int)(sizeof pps / sizeof pps[0]), pws, 5);
                if (ph && rad_op_resolved(b, ph)) {
                    const rad_buf rds[5] = { pk->u, pk->S, w.moe.edn, w.moe.ew, w.moe.sorted };
                    rad_buf wrs[6];
                    int nwrs = 0;
                    wrs[nwrs++] = pk->S;
                    wrs[nwrs++] = pk->ffn_out.q8;
                    wrs[nwrs++] = pk->ffn_out.s8;
                    if (pk->want_x1 && pk->ffn_out.x) wrs[nwrs++] = pk->ffn_out.x;
                    wrs[nwrs++] = w.ln.q8;
                    wrs[nwrs++] = w.ln.s8;
                    rad_op_reads(b, ph, rds, 5);
                    rad_op_writes(b, ph, wrs, nwrs);
                    op_pack_ar3840 = ph;
                    pack_ar3840_max_rows = cap;
                    pk_desc = *pk;
                    if (cap > moe.gather_lat_ar_rows) moe.gather_lat_ar_rows = cap;
                }
            }
        }
        /* Column-shard fc2 on TP2 (k_loc=384 for Nano latent=768) and TP4 (k_loc=384 for Flash
         * latent=1536) when g8=128 and k_loc satisfies the encoding's column alignment (128 for
         * rotated i8, 256 for W8hForm::Trellis); never shard on TP8 (k_loc=192 % 128 != 0) or on
         * trellis weights where k_loc=384 % 256 != 0. */
        int64_t fc2_ca = 128;
        {
            RadEncoding fc2_enc{};
            if (weight_enc(b, nm.f("%s.weight", fc2_base), &fc2_enc)) {
                const int64_t ca = linear_w8h_col_align(fc2_enc);
                if (ca > fc2_ca) fc2_ca = ca;
            }
        }
        fc2_sharded = (want_shard_fc2() && (g.world == 2 || g.world == 4) &&
                       fc2.probed_i8 && fc2.probed_g8 == 128 &&
                       w.ln.q8_fed && w.ln.q8_rot && w.ln.g8 == 128 &&
                       (s.latent % ((int64_t)g.world * fc2_ca)) == 0);
        RAD_ARCH_TRY(check_trellis_align(b, nm.f("%s.weight", fc2_base), s.embd,
                                         fc2_sharded ? (s.latent / g.world) : s.latent));
        op_fc2_ar = 0;
        fc2.aq_buf = w.aq;
        fc2.nt_prep_buf = w.nt_prep;
        if (fc2_sharded) {
            const int64_t k_loc = s.latent / g.world;
            fc2.a_full_k = s.latent;
            fc2.a_col_off = (int64_t)g.rank * k_loc;
            RAD_ARCH_TRY(fc2.declare(b, nm, g, fc2_base, s.embd, k_loc, RAD_SHARD_COL, grp,
                                     { fc2_src }, w.ln, w.out));
            if (fc2_own_reduce || cfg.combine) {
                op_fc2_ar = WideResid::decl_stock_ar(b, g, w.out);
                if (!op_fc2_ar) return RAD_E_INVAL;
            }
        } else {
            RAD_ARCH_TRY(fc2.declare(b, nm, g, fc2_base, s.embd, s.latent, RAD_SHARD_NONE, grp,
                                     { fc2_src }, w.ln, w.out));
        }

        /* ---- the shared expert over ffn_in, and the combine. */
        shared.own_reduce = shared_own_reduce || cfg.combine;
        shared.aq_buf = w.aq;
        shared.nt_prep_buf = w.nt_prep;
        RAD_ARCH_TRY(shared.declare(b, nm, g, layer, sh_up, sh_dn,
                                    nm.ckpt("%s.shared_experts.w1.weight", pre),
                                    nm.ckpt("%s.shared_experts.w2.weight", pre), s.shared_ff,
                                    s.clamp, w.in, w.sup, w.sff, w.sout,
                                    NemoChonkRelu2Mlp::want_shard_shared()));
        op_add = 0;
        if (cfg.combine) {
            op_add = rw(b, RAD_OP(b, "add",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", s.embd),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                        { w.out, w.sout }, { w.out });
            if (!op_add) return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const NemoChonkFfnShape& shape,
                const Config& config, const Wire& wire, const char* pre,
                const MoeQKTQ::Src* probed = nullptr) {
        RAD_ARCH_TRY(declare_pre_ar(b, nm, geom, l, shape, config, wire, pre, probed));
        return declare_post_ar(b, nm, pre, nullptr);
    }

    bool takes_pack_ar3840(int64_t T) const {
        return op_pack_ar3840 != 0 && T <= pack_ar3840_max_rows && moe.gather_lat_ar_takes(T);
    }
    bool ln_takes_ar(int64_t T) const {
        return ln_nq.takes_ar(T) ||
               (ln_nq.op_arn6 != 0 && !ar_wire_is_exact(ln_nq.gm, T)) ||
               (op_ln_arn4 != 0 && (ln_nq.gm.wire_exact || ar_wire_is_exact(ln_nq.gm, T))) ||
               (op_ln_arn6_nrank != 0 && !ln_nq.gm.wire_exact && !ar_wire_is_exact(ln_nq.gm, T));
    }
    void step_ln_nq_slice(RadCtx* c, int64_t T, int64_t r0, int64_t rn, bool lane1_ov = false) const {
        const int64_t lg8 = w.ln.cg();
        if (op_ln_arn6_nrank && !ln_nq.gm.wire_exact && !ar_wire_is_exact(ln_nq.gm, rn)) {
            const rad_op h = (lane1_ov && op_ln_arn6_nrank_ov) ? op_ln_arn6_nrank_ov
                                                               : op_ln_arn6_nrank;
            RAD_ISSUE_N(c, h, rn, brow_slice(w.lat.x, r0, rn, s.latent), RAD_NONE, RAD_W(w_lnorm),
                        brow_slice(w.ln.q8, r0, rn, s.latent),
                        brow_slice(w.ln.s8, r0, rn, s.latent / lg8),
                        brow_slice(w.ln.x, r0, rn, s.latent));
            return;
        }
        if (op_ln_arn4 && (ln_nq.gm.wire_exact || ar_wire_is_exact(ln_nq.gm, rn))) {
            const rad_op h = (lane1_ov && op_ln_arn4_ov) ? op_ln_arn4_ov : op_ln_arn4;
            RAD_ISSUE_N(c, h, rn, brow_slice(w.lat.x, r0, rn, s.latent), RAD_NONE, RAD_W(w_lnorm),
                        brow_slice(w.ln.q8, r0, rn, s.latent),
                        brow_slice(w.ln.s8, r0, rn, s.latent / lg8),
                        brow_slice(w.ln.x, r0, rn, s.latent));
            return;
        }
        if (lane1_ov && op_ln_arn6_ov && !ln_nq.gm.wire_exact && !ar_wire_is_exact(ln_nq.gm, rn)) {
            RAD_ISSUE_N(c, op_ln_arn6_ov, rn, brow_slice(w.lat.x, r0, rn, s.latent), RAD_NONE,
                        RAD_W(w_lnorm), brow_slice(w.ln.q8, r0, rn, s.latent),
                        brow_slice(w.ln.s8, r0, rn, s.latent / lg8),
                        brow_slice(w.ln.x, r0, rn, s.latent));
            return;
        }
        if (!ln_nq.takes_ar(rn) && ln_nq.op_arn6 != 0 && !ar_wire_is_exact(ln_nq.gm, rn)) {
            RAD_ISSUE_N(c, ln_nq.op_arn6, rn, brow_slice(w.lat.x, r0, rn, s.latent), RAD_NONE,
                        RAD_W(w_lnorm), brow_slice(w.ln.q8, r0, rn, s.latent),
                        brow_slice(w.ln.s8, r0, rn, s.latent / lg8),
                        brow_slice(w.ln.x, r0, rn, s.latent));
            return;
        }
        ln_nq.step(c, T, r0, rn);
    }
    void step_ln_nq(RadCtx* c, int64_t T, bool lane1_ov = false) const {
        step_ln_nq_slice(c, T, 0, T, lane1_ov);
    }

    bool can_overlap() const {
        return g.world > 1 && moe.op_ar == 0 && !shared.op_ar && !op_add &&
               (op_lat_ar != 0 || op_lat_ar_ov != 0 || ln_nq.op_arn6 != 0 || op_ln_arn6_ov != 0 ||
                ln_nq.op_arn != 0 || op_ln_arn4 != 0 || op_ln_arn4_ov != 0 ||
                op_ln_arn6_nrank != 0 || op_ln_arn6_nrank_ov != 0);
    }

    /* Whether step_route() may issue this step's routing ahead of step_pre_ar(): a step of one
     * MoE pass, nothing tapping it. */
    bool can_route_ahead(int64_t T) const {
        return T <= moe.c.rows && !moe.c.calib && !(lat_tap_on && !lat_tap_done);
    }
    /* The front of step_pre_ar(): fc1 (and the MXFP8 latent), router, top-k, scatter. It reads
     * only the shortcut input, so it can run beside the mixer. step_pre_ar(c, batch, true) then
     * starts at the experts. */
    void step_route(RadCtx* c, const RadBatch* batch) const {
        step_route_part(c, batch, 0);
        step_route_part(c, batch, 1);
    }
    /* step_route() in its two parts: 0 fc1, 1 the rest. */
    void step_route_part(RadCtx* c, const RadBatch* batch, int part) const {
        if (part == 0) step_fc1(c, batch, batch->n_tok);
        else           moe.route(c, 0, batch->n_tok, batch->vl_mask);
    }

    void step_pre_ar(RadCtx* c, const RadBatch* batch, bool routed = false) const {
        const int64_t T = batch->n_tok;
        if (routed) {
            moe.step(c, batch, nullptr, nullptr, true);
            return;
        }
        const bool do_tap = lat_tap_on && !lat_tap_done && batch && batch->phase != RAD_PHASE_DECODE && T > 0;
        int64_t tap_n = 0;
        if (do_tap) {
            fc1.step(c, w.shortcut, w.lat.x, T);
            tap_n = std::min<int64_t>(T, lat_tap_target - lat_tap_written);
            if (tap_n > 0) lat_tap_capture_lat(c, tap_n);
            const bool skip_lat_q = (moe.use_mx_up_relu2(T) || moe.heph_up_reads_x(T)) &&
                                    (!batch || !(batch->ckpt_cut > 0 && batch->ckpt_cut < T && batch->ckpt_cu));
            if (has_lat_q && !skip_lat_q) lat_q.step(c, T);
        } else {
            step_fc1(c, batch, T);
        }
        moe.step(c, batch, nullptr);
        if (tap_n > 0) lat_tap_capture_route_and_write(c, tap_n);
    }

    void step_pre_ar_slice(RadCtx* c, const RadBatch* batch, int64_t r0, int64_t rn,
                           bool do_report = false) const {
        const int64_t T = batch->n_tok;
        step_fc1_slice(c, batch, T, r0, rn);
        moe.pass(c, T, r0, rn, true, nullptr, batch ? batch->vl_mask : nullptr, nullptr, nullptr, false);
        if (do_report) moe.route_report(c);
    }

    void step_routed_ar_norm_slice(RadCtx* c, int64_t T, int64_t r0, int64_t rn,
                                   bool lane1_ov = false) const {
        if (op_lat_ar && !ln_takes_ar(rn)) {
            const rad_op ar_op = (lane1_ov && op_lat_ar_ov) ? op_lat_ar_ov : op_lat_ar;
            RAD_ISSUE_N(c, ar_op, rn * s.latent, brow_slice(w.lat.x, r0, rn, s.latent), RAD_NONE);
        }
        step_ln_nq_slice(c, T, r0, rn, lane1_ov);
    }

    void step_shared_slice(RadCtx* c, int64_t T, int64_t r0, int64_t rn) const {
        shared.step_slice(c, T, r0, rn);
    }

    void step_routed_finish_slice(RadCtx* c, int64_t T, int64_t r0, int64_t rn,
                                  bool skip_ar = false) const {
        fc2.step(c, w.ln, w.out, T, r0, rn);
        if (op_fc2_ar && !skip_ar)
            RAD_ISSUE_N(c, op_fc2_ar, rn * s.embd, brow_slice(w.out, r0, rn, s.embd), RAD_NONE);
        if (op_add)
            RAD_ISSUE_N(c, op_add, rn, brow_slice(w.out, r0, rn, s.embd),
                        brow_slice(w.sout, r0, rn, s.embd), brow_slice(w.out, r0, rn, s.embd));
    }

    void step_routed_ar_norm(RadCtx* c, int64_t T, bool lane1_ov = false) const {
        step_routed_ar_norm_slice(c, T, 0, T, lane1_ov);
    }

    void step_shared(RadCtx* c, int64_t T) const {
        shared.step(c, T);
    }

    void step_routed_finish(RadCtx* c, int64_t T) const {
        step_routed_finish_slice(c, T, 0, T, false);
    }

    void step_post_ar(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok;
        if (takes_pack_ar3840(T)) {
            RAD_ISSUE_N(c, op_pack_ar3840, T,
                        brows(pk_desc.u, T), RAD_W(pk_desc.wl), RAD_W(pk_desc.rl),
                        brows(pk_desc.S, T), RAD_W(pk_desc.r1), RAD_W(pk_desc.w1),
                        brows(pk_desc.ffn_out.q8, T), brows(pk_desc.ffn_out.s8, T),
                        (pk_desc.want_x1 && pk_desc.ffn_out.x) ? brows(pk_desc.ffn_out.x, T)
                                                               : RAD_NONE,
                        brows(w.moe.edn, T * s.top_k), brows(w.moe.ew, T),
                        brows(w.moe.sorted, T * s.top_k), RAD_W(w_lnorm),
                        brows(w.ln.q8, T), brows(w.ln.s8, T));
        } else if (op_lat_gather_ar && moe.gather_lat_ar_takes(T)) {
            RAD_ISSUE_N(c, op_lat_gather_ar, T,
                        brows(w.moe.edn, T * s.top_k),
                        brows(w.moe.ew, T),
                        brows(w.moe.sorted, T * s.top_k),
                        RAD_W(w_lnorm),
                        brows(w.ln.q8, T),
                        brows(w.ln.s8, T),
                        RAD_NONE);
        } else {
            if (op_lat_ar && !ln_takes_ar(T))
                RAD_ISSUE_N(c, op_lat_ar, T * s.latent, brows(w.lat.x, T), RAD_NONE);
            step_ln_nq(c, T);
        }
        fc2.step(c, w.ln, w.out, T);
        if (op_fc2_ar) RAD_ISSUE_N(c, op_fc2_ar, T * s.embd, brows(w.out, T), RAD_NONE);
        shared.step(c, T);
        if (op_add)
            RAD_ISSUE_N(c, op_add, T, brow_slice(w.out, 0, T, s.embd),
                        brow_slice(w.sout, 0, T, s.embd), brow_slice(w.out, 0, T, s.embd));
    }

    /* shortcut, in -> out (and sout), overwriting both. In declaration order. */
    void step(RadCtx* c, const RadBatch* batch) const { step_impl(c, batch, batch->n_tok); }
    /* The same over the first `T` rows of the wires only (the MTP head's history pass runs its
     * MoE at the proposal rows, gathered to the front: rad_block_ml5_mtp.h). */
    void step_rows(RadCtx* c, int64_t T) const { step_impl(c, nullptr, T); }

private:
    void step_fc1_slice(RadCtx* c, const RadBatch* batch, int64_t T, int64_t r0, int64_t rn) const {
        const bool skip_lat_q = (moe.use_mx_up_relu2(rn) || moe.heph_up_reads_x(rn)) &&
                                (!batch || !(batch->ckpt_cut > 0 && batch->ckpt_cut < T && batch->ckpt_cu));
        if (has_lat_q && !skip_lat_q && op_fc1_qfp8 && rn <= fc1_qfp8_rows) {
            RAD_ISSUE_N(c, op_fc1_qfp8, rn,
                        brow_slice(w.shortcut.q8, r0, rn, s.embd),
                        brow_slice(w.shortcut.s8, r0, rn, s.embd / w.shortcut.g8),
                        RAD_W(fc1.w), RAD_W(fc1.ws),
                        brow_slice(w.lat.q, r0, rn, s.latent),
                        brow_slice(w.lat.s, r0, rn, s.latent / w.lat.cg()),
                        RAD_NONE);
            return;
        }
        fc1.step(c, w.shortcut, w.lat.x, T, r0, rn);
        if (has_lat_q && !skip_lat_q) lat_q.step_n(c, T, r0, rn);
    }

    void step_fc1(RadCtx* c, const RadBatch* batch, int64_t T) const {
        step_fc1_slice(c, batch, T, 0, T);
    }

    struct SharedSide {
        RadCtx* c;
        const NemoChonkRelu2Mlp* sh;
        int64_t T;
        int next = 0;
        static void thunk(void* u, int stage) {
            auto* s = static_cast<SharedSide*>(u);
            if (stage == 0 && s->next <= 0) { s->sh->step_up(s->c, s->T);   s->next = 1; }
            if (stage == 1 && s->next <= 1) { s->sh->step_act(s->c, s->T);  s->next = 2; }
            if (stage == 2 && s->next <= 2) { s->sh->step_down(s->c, s->T); s->next = 3; }
        }
        void flush() {
            if (next <= 0) { sh->step_up(c, T);   next = 1; }
            if (next <= 1) { sh->step_act(c, T);  next = 2; }
            if (next <= 2) { sh->step_down(c, T); next = 3; }
        }
    };

    void lat_tap_capture_lat(RadCtx* c, int64_t take) const {
        void* p = rad_buf_ptr(c, w.lat.x);
        if (!p || take <= 0) return;
        const size_t n_el = (size_t)take * (size_t)s.latent;
        tap_lat_host.resize(n_el);
        const RadStream st = rad_stream(c);
        rad_memcpy_async(tap_lat_host.data(), p, (int64_t)(n_el * sizeof(uint16_t)), st);
        rad_stream_sync(st);
    }

    void lat_tap_capture_route_and_write(RadCtx* c, int64_t take) const {
        void* pi = rad_buf_ptr(c, w.moe.ids);
        void* pw = rad_buf_ptr(c, w.moe.ew);
        if (!pi || !pw || take <= 0) return;
        const size_t n_id = (size_t)take * (size_t)s.top_k;
        tap_ids_i32.resize(n_id);
        tap_ids_u16.resize(n_id);
        tap_ew_host.resize(n_id);
        const RadStream st = rad_stream(c);
        rad_memcpy_async(tap_ids_i32.data(), pi, (int64_t)(n_id * sizeof(int32_t)), st);
        rad_memcpy_async(tap_ew_host.data(), pw, (int64_t)(n_id * sizeof(float)), st);
        rad_stream_sync(st);
        for (size_t i = 0; i < n_id; ++i) {
            const int32_t v = tap_ids_i32[i];
            tap_ids_u16[i] = (v >= 0 && v < (int32_t)s.experts) ? (uint16_t)v : (uint16_t)0;
        }
        if (!lat_fp) {
            char p_lat[1024], p_ids[1024], p_ew[1024];
            std::snprintf(p_lat, sizeof p_lat, "%s/blk_%d.lat.bin", lat_tap_dir.c_str(), layer);
            std::snprintf(p_ids, sizeof p_ids, "%s/blk_%d.ids.bin", lat_tap_dir.c_str(), layer);
            std::snprintf(p_ew,  sizeof p_ew,  "%s/blk_%d.ew.bin",  lat_tap_dir.c_str(), layer);
            lat_fp = std::fopen(p_lat, "wb");
            ids_fp = std::fopen(p_ids, "wb");
            ew_fp  = std::fopen(p_ew,  "wb");
            if (!lat_fp || !ids_fp || !ew_fp) {
                std::fprintf(stderr, "radiance: nemochonk lat_tap: cannot open outputs in %s for blk_%d\n",
                             lat_tap_dir.c_str(), layer);
                lat_tap_done = true;
                return;
            }
        }
        const size_t n_lat = (size_t)take * (size_t)s.latent;
        const bool ok = (std::fwrite(tap_lat_host.data(), sizeof(uint16_t), n_lat, lat_fp) == n_lat) &&
                        (std::fwrite(tap_ids_u16.data(), sizeof(uint16_t), n_id, ids_fp) == n_id) &&
                        (std::fwrite(tap_ew_host.data(), sizeof(float), n_id, ew_fp) == n_id);
        std::fflush(lat_fp);
        std::fflush(ids_fp);
        std::fflush(ew_fp);
        if (!ok) {
            std::fprintf(stderr, "radiance: nemochonk lat_tap: write error on blk_%d\n", layer);
            lat_tap_done = true;
            return;
        }
        lat_tap_written += take;
        if (lat_tap_written >= lat_tap_target) {
            std::fclose(lat_fp); lat_fp = nullptr;
            std::fclose(ids_fp); ids_fp = nullptr;
            std::fclose(ew_fp);  ew_fp  = nullptr;
            tap_lat_host.clear(); tap_lat_host.shrink_to_fit();
            tap_ids_i32.clear();  tap_ids_i32.shrink_to_fit();
            tap_ids_u16.clear();  tap_ids_u16.shrink_to_fit();
            tap_ew_host.clear();  tap_ew_host.shrink_to_fit();
            char p_meta[1024];
            std::snprintf(p_meta, sizeof p_meta, "%s/blk_%d.meta.json", lat_tap_dir.c_str(), layer);
            if (FILE* mf = std::fopen(p_meta, "wb")) {
                std::fprintf(mf, "{\"layer\": %d, \"tokens\": %lld, \"latent\": %lld, \"top_k\": %lld, \"experts\": %lld}\n",
                             layer, (long long)lat_tap_written, (long long)s.latent,
                             (long long)s.top_k, (long long)s.experts);
                std::fclose(mf);
            }
            lat_tap_done = true;
            std::fprintf(stderr, "radiance: nemochonk lat_tap: completed blk_%d (%lld tokens -> %s)\n",
                         layer, (long long)lat_tap_written, lat_tap_dir.c_str());
        }
    }

    void step_impl(RadCtx* c, const RadBatch* batch, int64_t T) const {
        const bool do_tap = lat_tap_on && !lat_tap_done && batch && batch->phase != RAD_PHASE_DECODE && T > 0;
        int64_t tap_n = 0;
        if (do_tap) {
            fc1.step(c, w.shortcut, w.lat.x, T);
            tap_n = std::min<int64_t>(T, lat_tap_target - lat_tap_written);
            if (tap_n > 0) lat_tap_capture_lat(c, tap_n);
            const bool skip_lat_q = (moe.use_mx_up_relu2(T) || moe.heph_up_reads_x(T)) &&
                                    (!batch || !(batch->ckpt_cut > 0 && batch->ckpt_cut < T && batch->ckpt_cu));
            if (has_lat_q && !skip_lat_q) lat_q.step(c, T);
        } else {
            step_fc1(c, batch, T);
        }
        const bool use_side = T > 64 && want_side_shared() && want_prefill_overlap() &&
                              g.world > 1 && T <= moe.c.rows;
        SharedSide sd{ c, &shared, T, 0 };
        const SideOps so{ &SharedSide::thunk, &sd };
        const SideOps* sop = use_side ? &so : nullptr;
        if (batch) moe.step(c, batch, sop);
        else       moe.step_rows(c, T, nullptr, nullptr, nullptr, sop);
        if (tap_n > 0) lat_tap_capture_route_and_write(c, tap_n);
        const bool has_lat_gather_ar = op_lat_gather_ar && moe.gather_lat_ar_takes(T);
        const bool has_lat_ar = !has_lat_gather_ar && (op_lat_ar || ln_takes_ar(T));
        if (has_lat_gather_ar || has_lat_ar) fc2_ahead.step(c, T);
        if (has_lat_gather_ar) {
            RAD_ISSUE_N(c, op_lat_gather_ar, T,
                        brows(w.moe.edn, T * s.top_k),
                        brows(w.moe.ew, T),
                        brows(w.moe.sorted, T * s.top_k),
                        RAD_W(w_lnorm),
                        brows(w.ln.q8, T),
                        brows(w.ln.s8, T),
                        RAD_NONE);
        } else {
            if (op_lat_ar && !ln_takes_ar(T))
                RAD_ISSUE_N(c, op_lat_ar, T * s.latent, brows(w.lat.x, T), RAD_NONE);
            step_ln_nq(c, T);
        }
        fc2.step(c, w.ln, w.out, T);
        if (op_fc2_ar) RAD_ISSUE_N(c, op_fc2_ar, T * s.embd, brows(w.out, T), RAD_NONE);
        if (use_side) sd.flush();
        else          shared.step(c, T);
        if (op_add)
            RAD_ISSUE_N(c, op_add, T, brow_slice(w.out, 0, T, s.embd),
                        brow_slice(w.sout, 0, T, s.embd), brow_slice(w.out, 0, T, s.embd));
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_NEMOCHONK_LATENT_MOE_KTQ_H */
