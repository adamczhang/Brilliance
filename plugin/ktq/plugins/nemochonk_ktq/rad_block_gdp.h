// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 hazyumps
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance#1394 (mistrallarge5), modified for KTQ and libr4d_nemochonk.
/* rad_block_gdp.h: NemoChonk Gated DeltaProduct (GDP) linear-attention mixer over LinearQ.
 *
 * Mixer pipeline per `M` sublayer (32 sublayers in Nano-95B, 40 in Flash-422B):
 *   x               normed hidden state from the wide-residual reader
 *   [q | k | v | z] = [wq; wk; wv; wo_gate] x     fused LinearQ (`gdp_in`)
 *   [a | b]         = [w_decay; w_beta] x         BF16 GEMM (`gdp_ab`, 24 + 72 rows)
 *   [q | k | v]    <- silu(causal conv1d, 4 taps) `ple_conv`
 *   o               = gdp_update / gdp_chunk(q, k, v, a, b; A_log, dt_bias)
 *   y               = rmsnorm_groups(o * silu(z), head_v, 1e-5) * o_norm
 *   out             = wo y                        column-sharded `gdp_out`, then reduced
 *
 * State caches (bound per layer by the caller):
 *   recurrent: RAD_KV_LINEAR, F32, n_head_kv = heads / world, state_dim = { head_v, head_k }.
 *   conv:      RAD_KV_CONV, BF16, n_head_kv = 1, head_dim = conv_dim / world, conv_width = 4.
 *
 * Step execution and speculation:
 *   Steps run decode-first via batch_split(). Decode sequences run `ple_conv` plus `gdp_update`
 *   (or stock 22-operand fused `gdp_update` when group=128 and per-seq len <= 48).
 *   Prefill sequences run `ple_conv` plus `gdp_chunk`. When max_spec > 0, `gdp_update` uses
 *   `state_form = "anchor"` so speculative verify windows replay cleanly from committed state.
 *   Tensor parallelism splits whole heads evenly across ranks.
 */
#ifndef RAD_BLOCK_GDP_H
#define RAD_BLOCK_GDP_H

#include <arch/rad_linear.h>
#include <rad_gdp_anchor.h>
#include "rad_nemo_trellis.h"
#include "rad_ml5_linear.h"
#include "rad_op_schemas.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace rad {
namespace arch {

struct GdpQ {
    /* The release's geometry (params.json `gdp`). Head counts are this rank's. */
    struct Config {
        int64_t n_head      = 0;    /* this rank's heads (24 / world) */
        int64_t n_head_all  = 0;    /* the checkpoint's (24) */
        int64_t head_k      = 128;  /* qk_head_dim */
        int64_t head_v      = 64;   /* v_head_dim */
        int64_t householder = 3;    /* num_householder */
        int64_t conv_width  = 4;    /* conv_kernel_size */
        int64_t chunk       = 64;   /* gdp_chunk's block, in steps (FLA's BT) */
        double  norm_eps          = 1e-5;      /* o_norm's eps (norm_eps) */
        double  l2_eps            = 1e-6;      /* q/k L2 eps, inside the root */
        double  decay_lower_bound = -INFINITY; /* gdp.decay.lower_bound (-20.0 on Flash, -inf on Nano) */

        int64_t q_dim()    const { return n_head * head_k; }
        int64_t k_dim()    const { return n_head * householder * head_k; }
        int64_t v_dim()    const { return n_head * householder * head_v; }
        int64_t z_dim()    const { return n_head * head_v; }
        int64_t conv_dim() const { return q_dim() + k_dim() + v_dim(); }
        int64_t in_dim()   const { return conv_dim() + z_dim(); }
        int64_t ab_dim()   const { return n_head + n_head * householder; }
    };

    /* The buffers, declared by the architecture (or by buffers() below). */
    struct Wire {
        ActQ    h{};        /* [max_tok, n_embd]     the normed input, written by the caller */
        rad_buf in   = 0;   /* [max_tok, in_dim]     [q|k|v] pre-conv, then the gate z */
        rad_buf ab   = 0;   /* [max_tok, ab_dim]     decay logits a, then beta logits b */
        rad_buf qkv  = 0;   /* [max_tok, conv_dim]   the convolution's output */
        rad_buf core = 0;   /* [max_tok, z_dim]      the recurrence's output o */
        ActQ    o{};        /* [max_tok, z_dim]      the gated norm's output, wo's input */
        rad_buf out  = 0;   /* [max_tok, n_embd]     wo's output (this rank's partial sum) */
        rad::ktq::KtqAqBuf*     aq = nullptr;
        rad::ktq::KtqNtPrepBuf* nt_prep = nullptr;
    };

    /* Checkpoint names, Mistral-native (`layers.N.attention.*`). */
    struct Src {
        const char *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo_gate = nullptr;
        const char *w_decay = nullptr, *w_beta = nullptr;
        const char *q_conv = nullptr, *k_conv = nullptr, *v_conv = nullptr;
        const char *a_log = nullptr, *dt_bias = nullptr, *o_norm = nullptr, *wo = nullptr;
        /* All of the above from one prefix, e.g. "layers.0.attention". */
        static Src from(Names& nm, const char* pre) {
            Src s;
            s.wq      = nm.ckpt("%s.wq.weight", pre);
            s.wk      = nm.ckpt("%s.wk.weight", pre);
            s.wv      = nm.ckpt("%s.wv.weight", pre);
            s.wo_gate = nm.ckpt("%s.wo_gate.weight", pre);
            s.w_decay = nm.ckpt("%s.w_decay.weight", pre);
            s.w_beta  = nm.ckpt("%s.w_beta.weight", pre);
            s.q_conv  = nm.ckpt("%s.q_conv1d.weight", pre);
            s.k_conv  = nm.ckpt("%s.k_conv1d.weight", pre);
            s.v_conv  = nm.ckpt("%s.v_conv1d.weight", pre);
            s.a_log   = nm.ckpt("%s.decay.A_log", pre);
            s.dt_bias = nm.ckpt("%s.decay.dt_bias", pre);
            s.o_norm  = nm.ckpt("%s.o_norm.weight", pre);
            s.wo      = nm.ckpt("%s.wo.weight", pre);
            return s;
        }
    };

    Geom        g{};
    Config      cfg{};
    Wire        w{};
    int         layer = 0;
    rad_kvgroup kv_state = 0, kv_conv = 0;

    NemoLinKTQ in{}, out{};
    QuantAct   q_o{};
    rad_weight w_ab = 0, w_conv = 0, w_a_log = 0, w_dt_bias = 0, w_gain = 0;
    rad_op     op_ab = 0, op_conv = 0, op_update = 0, op_update_fused22 = 0,
               op_chunk = 0;
    rad_op     op_gate = 0, op_norm = 0, op_gain = 0, op_post_i8 = 0, op_ar = 0;
    int64_t    f22_min_seqs = 1;
    /* Set at declare when op_update_fused22 emits BF16 w.o.x without FWHT128/int8 outputs
     * (e.g. Flash TP8 odd H=5 / zd=320 or plain BF16 gdp_out). */
    bool       f22_bf16_out = false;
    /* Set before declare when the caller reduces `w.out` itself (a fused residual write). */
    bool       own_reduce = true;

    /* The transient buffers of Wire at this geometry, `w.h` and `w.out` excepted (the caller's).
     * `i8`/`g8` as ActQ::declare_qs takes them for the out projection's input. */
    static int buffers(RadBuilder* b, Names& nm, const Geom& g, const Config& c, Wire* w,
                       bool i8 = false, int64_t g8 = RAD_SCALE_GROUP) {
        const int64_t T = g.max_tok;
        w->in   = decl_b(b, nm.f("gdp_in"),   RAD_BF16, { T, c.in_dim() });
        w->ab   = decl_b(b, nm.f("gdp_ab"),   RAD_BF16, { T, c.ab_dim() });
        w->qkv  = decl_b(b, nm.f("gdp_qkv"),  RAD_BF16, { T, c.conv_dim() });
        w->core = decl_b(b, nm.f("gdp_core"), RAD_BF16, { T, c.z_dim() });
        w->o.x  = decl_b(b, nm.f("gdp_o"),    RAD_BF16, { T, c.z_dim() });
        if (!w->in || !w->ab || !w->qkv || !w->core || !w->o.x) return RAD_E_INVAL;
        if (!i8 && g.i8_group != 0) return RAD_OK;
        return w->o.declare_qs(b, nm, g, "gdp_o", c.z_dim(), 0, i8, !i8, g8);
    }

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c, int l,
                 rad_kvgroup state, rad_kvgroup conv, const Wire& wire, const Src& s);
    /* `beside(c, arg)`: other work the caller issues next to the recurrence, which leaves most of
     * the card idle: right before the prefill rows' gdp_chunk, or right behind the fused decode
     * update. That work reads nothing of this block, so a recorded pass runs it beside the update
     * on the same lane (the core's overlap analysis); behind gdp_out it could not. Called at most
     * once, and not on a mixed step without prefill rows. */
    void step(RadCtx* c, const RadBatch* batch, void (*beside)(RadCtx*, void*) = nullptr,
              void* arg = nullptr) const;
    /* Pure-prefill single-sequence row slice [r0, r0 + rn) over device cu_piece = {0, rn}.
     * Used by Asymmetric Ping-Pong TBO (2x2048): piece A updates conv and recurrent caches before
     * piece B runs with warm_init=true. */
    void step_piece(RadCtx* c, const RadBatch* batch, int64_t r0, int64_t rn,
                    const int32_t* cu_piece, bool warm_init, bool lane1_ar = false) const;
};

inline int GdpQ::declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c, int l,
                         rad_kvgroup state, rad_kvgroup conv, const Wire& wire, const Src& s) {
    g = geom;
    cfg = c;
    w = wire;
    layer = l;
    kv_state = state;
    kv_conv = conv;
    if (cfg.n_head < 1 || cfg.n_head_all != cfg.n_head * g.world || cfg.head_k < 1 ||
        cfg.head_k > 128 || cfg.head_v < 1 || cfg.head_v > 128 || cfg.householder < 1 ||
        cfg.householder > 4 || cfg.conv_width < 2 || cfg.chunk < 1 ||
        std::isnan(cfg.decay_lower_bound) || cfg.decay_lower_bound > 0.0) {
        fprintf(stderr, "radiance: gdp: %lld heads a rank of %lld at world %d, head_k %lld, "
                        "head_v %lld, %lld Householder steps is not a geometry this block serves "
                        "(whole heads a rank, dims <= 128, 1..4 steps)\n",
                (long long)cfg.n_head, (long long)cfg.n_head_all, g.world, (long long)cfg.head_k,
                (long long)cfg.head_v, (long long)cfg.householder);
        return RAD_E_UNSUPPORTED;
    }
    if (!w.h.x || !w.in || !w.ab || !w.qkv || !w.core || !w.o.x || !w.out) return RAD_E_INVAL;
    const auto grp = grp_layer(l);
    const int64_t H = cfg.n_head, n = cfg.householder;
    const int64_t qd = cfg.q_dim(), kd = cfg.k_dim(), vd = cfg.v_dim(), zd = cfg.z_dim();
    const int64_t conv_dim = cfg.conv_dim(), ab_dim = cfg.ab_dim();
    RAD_ARCH_TRY(rad_bind_layer_kv(b, l, state));
    RAD_ARCH_TRY(rad_bind_layer_kv(b, l, conv));

    /* Maps before weights: encodings are looked up through the map. */
    const char *ab_n = nm.f("blk.%d.gdp_ab.weight", l), *cv_n = nm.f("blk.%d.gdp_conv1d.weight", l),
               *al_n = nm.f("blk.%d.gdp_a_log", l), *dt_n = nm.f("blk.%d.gdp_dt.bias", l),
               *gn_n = nm.f("blk.%d.gdp_norm.weight", l);
    RAD_ARCH_TRY(map_concat(b, ab_n, { s.w_decay, s.w_beta }, 0));
    RAD_ARCH_TRY(map_concat(b, cv_n, { s.q_conv, s.k_conv, s.v_conv }, 0));
    RAD_ARCH_TRY(map_copy(b, al_n, s.a_log));
    RAD_ARCH_TRY(map_copy(b, dt_n, s.dt_bias));
    RAD_ARCH_TRY(map_copy(b, gn_n, s.o_norm));

    /* [a | b]: one decay row a head, then `householder` beta rows a head (head-major). The
     * two-part split gives a rank its heads' rows of each. */
    w_ab = decl_w(b, ab_n, RAD_BF16, { ab_dim, g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                  grp, 0, { H, n * H });
    /* The taps shard with their channels, [q|k|v] in three parts. */
    w_conv = decl_w(b, cv_n, RAD_BF16, { conv_dim, cfg.conv_width }, RAD_ACCESS_PER_TOKEN,
                    RAD_SHARD_ROW, grp, 0, { qd, kd, vd });
    /* Promoted from bf16 checkpoint tensors to f32 in the model. */
    w_a_log   = decl_w(b, al_n, RAD_F32, { H }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
    w_dt_bias = decl_w(b, dt_n, RAD_F32, { H }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
    /* Per element, all heads (used raw: no +1). */
    w_gain    = decl_w(b, gn_n, RAD_F32, { zd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
    if (!w_ab || !w_conv || !w_a_log || !w_dt_bias || !w_gain) return RAD_E_INVAL;

    /* [wq; wk; wv; wo_gate] as one GEMM over the same input (vLLM's wqkv_gate).
     * Four row parts, so a rank owns its heads' slice of each. */
    const char* in_base = nm.f("blk.%d.gdp_in", l);
    if (!in.mapped)
        RAD_ARCH_TRY(in.probe(b, nm, g, in_base, { s.wq, s.wk, s.wv, s.wo_gate }));
    RAD_ARCH_TRY(check_trellis_align(b, nm.f("%s.weight", in_base), cfg.in_dim(), g.n_embd,
                                     { qd, kd, vd, zd }));
    in.aq_buf = w.aq;
    in.nt_prep_buf = w.nt_prep;
    RAD_ARCH_TRY(in.declare(b, nm, g, in_base, cfg.in_dim(), g.n_embd,
                            RAD_SHARD_ROW, grp, { s.wq, s.wk, s.wv, s.wo_gate }, w.h, w.in, 0,
                            { qd, kd, vd, zd }));
    op_ab = rw(b, RAD_OP(b, "gemm_nt",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", ab_dim),
                                    RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                         RAD_WEIGHTS(w_ab)),
               { w.h.x }, { w.ab });

    /* The short convolution: depthwise, causal, no bias, silu; its window holds raw inputs.
     * ple_conv at dilation one with no residual is exactly that. */
    op_conv = rw(b, RAD_OP(b, "ple_conv",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", conv_dim),
                                      RAD_INT("width", cfg.conv_width), RAD_INT("dilation", 1),
                                      RAD_STR("dtype", "bf16")),
                           RAD_WEIGHTS(w_conv)),
                 { w.in }, { w.qkv });

    const double scale = 1.0 / std::sqrt((double)cfg.head_k);   /* 128^-0.5 on q^ */
    const bool bounded_decay = std::isfinite(cfg.decay_lower_bound) && cfg.decay_lower_bound < 0.0;
    const bool has_rsplit = rad_op_declared(b, "nemo_gdp_update_rsplit") != 0;
    const bool has_nemo_chunk =
        rad_op_declared(b, "nemo_gdp_chunk") != 0 && cfg.head_k == 128 &&
        (cfg.head_v == 32 || cfg.head_v == 64 || cfg.head_v == 96 || cfg.head_v == 128) &&
        cfg.householder >= 2 && cfg.householder <= 4 && cfg.chunk == 64;
    const char* gdp_upd_op = has_rsplit ? "nemo_gdp_update_rsplit" : "gdp_update";
    const char* gdp_lb_key = has_rsplit ? "decay_lower_bound" : "lower_bound";
    if (bounded_decay) {
        op_update = rw(b, RAD_OP(b, gdp_upd_op,
                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", H),
                                            RAD_INT("head_k", cfg.head_k),
                                            RAD_INT("head_v", cfg.head_v), RAD_INT("householder", n),
                                            RAD_F64("scale", scale), RAD_F64("l2_eps", cfg.l2_eps),
                                            RAD_STR("mode", "verify"), RAD_STR("dtype", "bf16"),
                                            RAD_STR("state_form",
                                                    g.max_spec > 0 ? "anchor" : "per_candidate"),
                                            RAD_F64(gdp_lb_key, cfg.decay_lower_bound)),
                                 RAD_WEIGHTS(w_a_log, w_dt_bias)),
                       { w.qkv, w.ab }, { w.core });
    } else {
        op_update = rw(b, RAD_OP(b, gdp_upd_op,
                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", H),
                                            RAD_INT("head_k", cfg.head_k),
                                            RAD_INT("head_v", cfg.head_v), RAD_INT("householder", n),
                                            RAD_F64("scale", scale), RAD_F64("l2_eps", cfg.l2_eps),
                                            RAD_STR("mode", "verify"), RAD_STR("dtype", "bf16"),
                                            RAD_STR("state_form",
                                                    g.max_spec > 0 ? "anchor" : "per_candidate")),
                                 RAD_WEIGHTS(w_a_log, w_dt_bias)),
                       { w.qkv, w.ab }, { w.core });
    }
    op_chunk = 0;
    if (has_nemo_chunk) {
        const rad_op hc = bounded_decay
            ? RAD_OP_OPT(b, "nemo_gdp_chunk",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", H),
                                    RAD_INT("head_k", cfg.head_k), RAD_INT("head_v", cfg.head_v),
                                    RAD_INT("householder", n), RAD_INT("chunk", cfg.chunk),
                                    RAD_F64("scale", scale), RAD_F64("l2_eps", cfg.l2_eps),
                                    RAD_STR("dtype", "bf16"),
                                    RAD_F64("decay_lower_bound", cfg.decay_lower_bound)),
                         RAD_WEIGHTS(w_a_log, w_dt_bias))
            : RAD_OP_OPT(b, "nemo_gdp_chunk",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", H),
                                    RAD_INT("head_k", cfg.head_k), RAD_INT("head_v", cfg.head_v),
                                    RAD_INT("householder", n), RAD_INT("chunk", cfg.chunk),
                                    RAD_F64("scale", scale), RAD_F64("l2_eps", cfg.l2_eps),
                                    RAD_STR("dtype", "bf16")),
                         RAD_WEIGHTS(w_a_log, w_dt_bias));
        if (hc && rad_op_resolved(b, hc)) {
            op_chunk = rw(b, hc, { w.qkv, w.ab }, { w.core });
            if (!op_chunk) return RAD_E_INVAL;
        }
    }
    if (!op_chunk) {
        const rad_op hs = bounded_decay
            ? RAD_OP(b, "gdp_chunk",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", H),
                                RAD_INT("head_k", cfg.head_k),
                                RAD_INT("head_v", cfg.head_v), RAD_INT("householder", n),
                                RAD_INT("chunk", cfg.chunk), RAD_F64("scale", scale),
                                RAD_F64("l2_eps", cfg.l2_eps), RAD_STR("dtype", "bf16"),
                                RAD_F64("lower_bound", cfg.decay_lower_bound)),
                     RAD_WEIGHTS(w_a_log, w_dt_bias))
            : RAD_OP(b, "gdp_chunk",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", H),
                                RAD_INT("head_k", cfg.head_k),
                                RAD_INT("head_v", cfg.head_v), RAD_INT("householder", n),
                                RAD_INT("chunk", cfg.chunk), RAD_F64("scale", scale),
                                RAD_F64("l2_eps", cfg.l2_eps), RAD_STR("dtype", "bf16")),
                     RAD_WEIGHTS(w_a_log, w_dt_bias));
        op_chunk = rw(b, hs, { w.qkv, w.ab }, { w.core });
    }

    const char* on = nm.f("blk.%d.gdp_out", l);
    if (!out.mapped) RAD_ARCH_TRY(out.probe(b, nm, g, on, { s.wo }));
    RAD_ARCH_TRY(check_trellis_align(b, nm.f("%s.weight", on), g.n_embd, zd));

    /* Support per-linear int8 scale groups (128 or 256) so TP4 gdp_out (K/rank=384) can run
     * IQ8R group=128 natively while the rest of the trunk stays group=256. */
    const int64_t og8 = out.probed_i8 ? out.probed_g8 : g.i8_group;
    if (out.probed_i8 && (og8 == 128 || og8 == 256) && (zd % og8) == 0) {
        if (!w.o.q8)
            w.o.q8 = decl_b(b, nm.f("blk.%d.gdp_o.q8", l), RAD_I8, { g.max_tok, zd });
        if (!w.o.s8 || w.o.g8 != og8)
            w.o.s8 = decl_b(b, nm.f("blk.%d.gdp_o.s8", l), RAD_F32, { g.max_tok, zd / og8 });
        if (!w.o.q8 || !w.o.s8) return RAD_E_INVAL;
        w.o.g8 = og8;
    }

    /* Fused 4-in-1 GDP post-update (silu*core + head_v=64 RMSNorm + gain + FWHT128 + int8 quant)
     * when libr4d_nemochonk is loaded and gdp_out consumes rotated int8 activations; falls back to
     * stock gdp_gate_norm_had_quant_i8g (same operand order) when OOT op is absent. */
    op_post_i8 = 0;
    op_gate = op_norm = op_gain = 0;
    const bool post_shape_ok = (out.probed_i8 && (og8 == 128 || og8 == 256) &&
                                cfg.head_v == 64 && (zd % og8) == 0 && w.o.q8 && w.o.s8 &&
                                ml5_rotated(b, nm, on));
    if (post_shape_ok && rad_op_declared(b, "gdp_post_had_quant_i8g")) {
        const rad_op hp = RAD_OP_OPT(b, "gdp_post_had_quant_i8g",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", zd),
                                                RAD_INT("head_v", cfg.head_v),
                                                RAD_INT("group", og8),
                                                RAD_F64("eps", cfg.norm_eps),
                                                RAD_STR("dtype", "bf16")),
                                     RAD_WEIGHTS(w_gain));
        if (hp && rad_op_resolved(b, hp)) {
            op_post_i8 = rw(b, hp, { w.in, w.core }, { w.o.q8, w.o.s8 });
            if (!op_post_i8) return RAD_E_INVAL;
        }
    }
    if (!op_post_i8 && post_shape_ok && rad_op_declared(b, "gdp_gate_norm_had_quant_i8g")) {
        const rad_op hg = RAD_OP_OPT(b, "gdp_gate_norm_had_quant_i8g",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", zd),
                                                RAD_INT("head_dim", cfg.head_v),
                                                RAD_F64("eps", cfg.norm_eps),
                                                RAD_INT("group", og8),
                                                RAD_STR("dtype", "bf16")),
                                     RAD_WEIGHTS(w_gain));
        if (hg && rad_op_resolved(b, hg)) {
            op_post_i8 = rw(b, hg, { w.in, w.core }, { w.o.q8, w.o.s8 });
            if (!op_post_i8) return RAD_E_INVAL;
        }
    }
    if (op_post_i8) {
        w.o.q8_fed = true;
        w.o.q8_rot = true;
    } else {
        /* The mamba2 gate (see the header): silu(z) * o, the norm over each head's head_v, the gain. */
        op_gate = rw(b, RAD_OP(b, "act_mul",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", zd),
                                          RAD_STR("act", "silu"), RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { w.in, w.core }, { w.o.x });
        op_norm = rw(b, RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * H),
                                          RAD_INT("n", cfg.head_v), RAD_F64("eps", cfg.norm_eps),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { w.o.x }, { w.o.x });
        op_gain = rw(b, RAD_OP(b, "mul_weight",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", zd),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(w_gain)),
                     { w.o.x }, { w.o.x });
        if (!op_gate || !op_norm || !op_gain) return RAD_E_INVAL;
        if (!out.reads_x) RAD_ARCH_TRY(q_o.declare(b, g, w.o, zd));
    }
    if (!op_ab || !op_conv || !op_update || !op_chunk) return RAD_E_INVAL;
    /* Optional fused gdp_update: folds [a|b] projection, 4-tap causal conv + SiLU,
     * anchor/per_candidate recurrence, Mamba-2 gated RMSNorm (bf16 rounded once), and optional
     * FWHT128 int8 quantisation (group in {128, 256}) into one launch on decode/verify steps
     * (head_k=128, head_v=64, conv_width=4, per-seq len <= 48). Prefers OOT nemo_gdp_update_rsplit
     * whenever libr4d_nemochonk is loaded (supporting both even-H int8-out and any-H BF16-out such
     * as Flash TP8 H=5 / zd=320); falls back to stock gdp_update for even-H group=128 int8-out. */
    op_update_fused22 = 0;
    f22_bf16_out = false;
    f22_min_seqs = 1;
    if (const char* e = std::getenv("RADIANCE_NEMO_GDP_FUSED22_MIN_SEQS")) {
        const long long v = std::atoll(e);
        if (v >= 1 && v <= 1024) f22_min_seqs = (int64_t)v;
    }
    const char* env_f22 = std::getenv("RADIANCE_NEMO_GDP_FUSED22");
    const bool want_f22 = !(env_f22 && env_f22[0] == '0' && !env_f22[1]);
    const bool f22_base_ok =
        want_f22 && w.h.x && cfg.head_k == 128 && cfg.head_v == 64 && cfg.conv_width == 4 &&
        g.n_embd >= 8 && (g.n_embd & 7) == 0 && (!g.dtype || !std::strcmp(g.dtype, "bf16"));
    const bool f22_i8_ok =
        f22_base_ok && op_post_i8 && w.o.q8_fed && w.o.q8_rot && w.o.q8 && w.o.s8 &&
        (w.o.g8 == 128 || w.o.g8 == 256) && (H % 2) == 0 && (zd % w.o.g8) == 0;
    const bool f22_bf16_ok = f22_base_ok && !op_post_i8 && has_rsplit && H >= 1;
    /* Brilliance: its stock gdp_update has had a 13-operand schema without norm_eps. RAD_OP_OPT still
     * validates parameters, so the stock declaration is skipped wherever the operands are missing. */
    constexpr bool has_f22 = sizeof(kRadSo_gdp_update)/sizeof(kRadSo_gdp_update[0]) == 22;
    if (f22_i8_ok || f22_bf16_ok) {
        rad_op h22 = 0;
        if (has_rsplit) {
            h22 = bounded_decay
                ? RAD_OP_OPT(
                      b, "nemo_gdp_update_rsplit",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", H),
                                 RAD_INT("head_k", cfg.head_k), RAD_INT("head_v", cfg.head_v),
                                 RAD_INT("householder", n), RAD_F64("scale", scale),
                                 RAD_F64("l2_eps", cfg.l2_eps), RAD_STR("mode", "verify"),
                                 RAD_STR("dtype", "bf16"),
                                 RAD_STR("state_form", g.max_spec > 0 ? "anchor" : "per_candidate"),
                                 RAD_F64("norm_eps", cfg.norm_eps),
                                 RAD_F64("decay_lower_bound", cfg.decay_lower_bound)),
                      RAD_WEIGHTS(w_a_log, w_dt_bias, w_conv, w_ab, w_gain))
                : RAD_OP_OPT(
                      b, "nemo_gdp_update_rsplit",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", H),
                                 RAD_INT("head_k", cfg.head_k), RAD_INT("head_v", cfg.head_v),
                                 RAD_INT("householder", n), RAD_F64("scale", scale),
                                 RAD_F64("l2_eps", cfg.l2_eps), RAD_STR("mode", "verify"),
                                 RAD_STR("dtype", "bf16"),
                                 RAD_STR("state_form", g.max_spec > 0 ? "anchor" : "per_candidate"),
                                 RAD_F64("norm_eps", cfg.norm_eps)),
                      RAD_WEIGHTS(w_a_log, w_dt_bias, w_conv, w_ab, w_gain));
        }
        if ((!h22 || !rad_op_resolved(b, h22)) && has_f22 && f22_i8_ok && w.o.g8 == 128 &&
            rad_op_declared(b, "gdp_update")) {
            h22 = bounded_decay
                ? RAD_OP_OPT(
                      b, "gdp_update",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", H),
                                 RAD_INT("head_k", cfg.head_k), RAD_INT("head_v", cfg.head_v),
                                 RAD_INT("householder", n), RAD_F64("scale", scale),
                                 RAD_F64("l2_eps", cfg.l2_eps), RAD_STR("mode", "verify"),
                                 RAD_STR("dtype", "bf16"),
                                 RAD_STR("state_form", g.max_spec > 0 ? "anchor" : "per_candidate"),
                                 RAD_F64("norm_eps", cfg.norm_eps),
                                 RAD_F64("lower_bound", cfg.decay_lower_bound)),
                      RAD_WEIGHTS(w_a_log, w_dt_bias, w_conv, w_ab, w_gain))
                : RAD_OP_OPT(
                      b, "gdp_update",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", H),
                                 RAD_INT("head_k", cfg.head_k), RAD_INT("head_v", cfg.head_v),
                                 RAD_INT("householder", n), RAD_F64("scale", scale),
                                 RAD_F64("l2_eps", cfg.l2_eps), RAD_STR("mode", "verify"),
                                 RAD_STR("dtype", "bf16"),
                                 RAD_STR("state_form", g.max_spec > 0 ? "anchor" : "per_candidate"),
                                 RAD_F64("norm_eps", cfg.norm_eps)),
                      RAD_WEIGHTS(w_a_log, w_dt_bias, w_conv, w_ab, w_gain));
        }
        if (h22 && rad_op_resolved(b, h22)) {
            f22_bf16_out = !f22_i8_ok;
            op_update_fused22 = f22_bf16_out
                ? rw(b, h22, { w.in, w.h.x }, { w.o.x })
                : rw(b, h22, { w.in, w.h.x }, { w.o.x, w.o.q8, w.o.s8 });
            if (!op_update_fused22) return RAD_E_INVAL;
        }
    }
    out.aq_buf = w.aq;
    out.nt_prep_buf = w.nt_prep;
    RAD_ARCH_TRY(out.declare(b, nm, g, on, g.n_embd, zd, RAD_SHARD_COL, grp, { s.wo }, w.o,
                             w.out));
    if (own_reduce && g.world > 1) {
        op_ar = WideResid::decl_stock_ar(b, g, w.out);
        if (!op_ar) return RAD_E_INVAL;
    }
    return RAD_OK;
}

inline void GdpQ::step(RadCtx* c, const RadBatch* batch, void (*beside)(RadCtx*, void*),
                       void* arg) const {
    const RadKVGroupBatch *st = kv_batch(batch, kv_state), *cv = kv_batch(batch, kv_conv);
    if (!st || !cv || !st->state_index || !cv->state_index) {
        rad_step_fail(c, "mistrallarge5 GDP requires recurrent and convolution state indices");
        return;
    }
    const int64_t T = batch->n_tok, S = batch->n_seq;
    const int64_t pitch = st->state_index_pitch > 0 ? st->state_index_pitch : 1;
    const int64_t H = cfg.n_head;
    const int64_t qd = cfg.q_dim(), kd = cfg.k_dim(), vd = cfg.v_dim(), zd = cfg.z_dim();
    const int64_t conv_dim = cfg.conv_dim();

    in.step(c, w.h, w.in, T);

    /* Decode sequences [0, D) over rows [0, DT), then prefill sequences [D, S). Per-sequence
     * arrays are offset; token operands are not, since cu offsets are absolute. */
    int64_t D = 0, DT = 0;
    batch_split(batch, &D, &DT);
    const int32_t qd_len = (batch->phase == RAD_PHASE_MIXED) ? batch->max_q_len_decode
                                                             : batch->max_q_len;
    const bool use_fused22 = op_update_fused22 && D >= f22_min_seqs &&
                             (qd_len > 0 ? qd_len <= 48 : DT <= 48);
    if (!use_fused22 || D < S)
        RAD_ISSUE_N(c, op_ab, T, brows(w.h.x, T), RAD_W(w_ab), brows(w.ab, T));
    for (int verify = 1; verify >= 0; --verify) {
        const int64_t seq0 = verify ? 0 : D, seqs = verify ? D : S - D, rows = verify ? DT : T;
        if (!seqs) continue;
        const RadOperand cu = praw(batch->cu_seqlens + seq0, RAD_I32, seqs + 1);
        const RadOperand init = praw(batch->ctx_lens + seq0, RAD_I32, seqs);
        const RadOperand accepted = verify ? praw(batch->num_accepted, RAD_I32, seqs) : RAD_NONE;
        const RadOperand cidx = praw(cv->state_index + seq0, RAD_I32, seqs);
        const RadOperand idx = praw2(st->state_index + seq0 * pitch, RAD_I32, seqs, pitch);
        if (verify && use_fused22) {
            const RadOperand q = bcol(w.in, 0, qd, rows), k = bcol(w.in, qd, kd, rows),
                             v = bcol(w.in, qd + kd, vd, rows), z = bcol(w.in, conv_dim, zd, rows);
            RAD_ISSUE_N(c, op_update_fused22, rows, q, k, v, RAD_NONE, RAD_NONE, RAD_W(w_a_log),
                        RAD_W(w_dt_bias), kv_cache(kv_state, layer), idx, cu, accepted, init,
                        brows(w.o.x, rows), RAD_W(w_conv), kv_cache(kv_conv, layer), cidx,
                        brows(w.h.x, rows), RAD_W(w_ab), z, RAD_W(w_gain),
                        f22_bf16_out ? RAD_NONE : brows(w.o.q8, rows),
                        f22_bf16_out ? RAD_NONE : brows(w.o.s8, rows));
            if (beside && D == S) beside(c, arg);
        } else {
            RAD_ISSUE_N(c, op_conv, rows, bcol(w.in, 0, conv_dim, rows), RAD_W(w_conv),
                        kv_cache(kv_conv, layer), cu, RAD_NONE, cidx, init, accepted,
                        brows(w.qkv, rows));
            const RadOperand q = bcol(w.qkv, 0, qd, rows), k = bcol(w.qkv, qd, kd, rows),
                             v = bcol(w.qkv, qd + kd, vd, rows), a = bcol(w.ab, 0, H, rows),
                             bb = bcol(w.ab, H, H * cfg.householder, rows);
            if (verify) {
                RAD_ISSUE_N(c, op_update, rows, q, k, v, a, bb, RAD_W(w_a_log), RAD_W(w_dt_bias),
                            kv_cache(kv_state, layer), idx, cu, accepted, init, brows(w.core, rows));
            } else {
                if (beside) beside(c, arg);
                RAD_ISSUE_N(c, op_chunk, rows, q, k, v, a, bb, RAD_W(w_a_log), RAD_W(w_dt_bias),
                            kv_cache(kv_state, layer), idx, cu, init, brows(w.core, rows));
            }
        }
    }
    if (op_post_i8) {
        if (use_fused22 && DT > 0) {
            if (T > DT) {
                const int64_t n_pre = T - DT;
                RAD_ISSUE_N(c, op_post_i8, n_pre,
                            bcol_at(w.in, DT, cfg.in_dim(), conv_dim, zd, n_pre),
                            brow_slice(w.core, DT, n_pre, zd), RAD_W(w_gain),
                            brow_slice(w.o.q8, DT, n_pre, zd),
                            brow_slice(w.o.s8, DT, n_pre, zd / w.o.g8), RAD_NONE);
            }
        } else {
            RAD_ISSUE_N(c, op_post_i8, T, bcol(w.in, conv_dim, zd, T), brows(w.core, T),
                        RAD_W(w_gain), brows(w.o.q8, T), brows(w.o.s8, T), RAD_NONE);
        }
    } else {
        if (use_fused22 && DT > 0) {
            if (T > DT) {
                const int64_t n_pre = T - DT;
                RAD_ISSUE_N(c, op_gate, n_pre,
                            bcol_at(w.in, DT, cfg.in_dim(), conv_dim, zd, n_pre),
                            brow_slice(w.core, DT, n_pre, zd),
                            brow_slice(w.o.x, DT, n_pre, zd));
                RAD_ISSUE_N(c, op_norm, n_pre * H,
                            brow_slice(w.o.x, DT, n_pre, zd), RAD_NONE,
                            brow_slice(w.o.x, DT, n_pre, zd));
                RAD_ISSUE_N(c, op_gain, n_pre,
                            brow_slice(w.o.x, DT, n_pre, zd), RAD_W(w_gain),
                            brow_slice(w.o.x, DT, n_pre, zd));
            }
        } else {
            RAD_ISSUE_N(c, op_gate, T, bcol(w.in, conv_dim, zd, T), brows(w.core, T), brows(w.o.x, T));
            RAD_ISSUE_N(c, op_norm, T * H, brows(w.o.x, T), RAD_NONE, brows(w.o.x, T));
            RAD_ISSUE_N(c, op_gain, T, brows(w.o.x, T), RAD_W(w_gain), brows(w.o.x, T));
        }
        q_o.step(c, T);
    }
    out.step(c, w.o, w.out, T);
    if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.out, T), RAD_NONE);
}

inline void GdpQ::step_piece(RadCtx* c, const RadBatch* batch, int64_t r0, int64_t rn,
                             const int32_t* cu_piece, bool warm_init, bool lane1_ar) const {
    const RadKVGroupBatch *st = kv_batch(batch, kv_state), *cv = kv_batch(batch, kv_conv);
    if (!st || !cv || !st->state_index || !cv->state_index || !cu_piece) {
        rad_step_fail(c, "mistrallarge5 GDP piece requires recurrent and convolution state indices");
        return;
    }
    const int64_t T = batch->n_tok;
    const int64_t pitch = st->state_index_pitch > 0 ? st->state_index_pitch : 1;
    const int64_t H = cfg.n_head;
    const int64_t qd = cfg.q_dim(), kd = cfg.k_dim(), vd = cfg.v_dim(), zd = cfg.z_dim();
    const int64_t conv_dim = cfg.conv_dim(), in_dim = cfg.in_dim(), ab_dim = cfg.ab_dim();

    in.step(c, w.h, w.in, T, r0, rn);
    RAD_ISSUE_N(c, op_ab, rn, brow_slice(w.h.x, r0, rn, g.n_embd), RAD_W(w_ab),
                brow_slice(w.ab, r0, rn, ab_dim));

    const RadOperand cu   = praw(cu_piece, RAD_I32, 2);
    const RadOperand init = warm_init ? praw(batch->positions + r0, RAD_I32, 1)
                                      : praw(batch->ctx_lens, RAD_I32, 1);
    const RadOperand cidx = praw(cv->state_index, RAD_I32, 1);
    const RadOperand idx  = praw2(st->state_index, RAD_I32, 1, pitch);
    RAD_ISSUE_N(c, op_conv, rn, bcol_at(w.in, r0, in_dim, 0, conv_dim, rn), RAD_W(w_conv),
                kv_cache(kv_conv, layer), cu, RAD_NONE, cidx, init, RAD_NONE,
                brow_slice(w.qkv, r0, rn, conv_dim));

    const RadOperand q  = bcol_at(w.qkv, r0, conv_dim, 0, qd, rn);
    const RadOperand k  = bcol_at(w.qkv, r0, conv_dim, qd, kd, rn);
    const RadOperand v  = bcol_at(w.qkv, r0, conv_dim, qd + kd, vd, rn);
    const RadOperand a  = bcol_at(w.ab,  r0, ab_dim,   0, H, rn);
    const RadOperand bb = bcol_at(w.ab,  r0, ab_dim,   H, H * cfg.householder, rn);
    RAD_ISSUE_N(c, op_chunk, rn, q, k, v, a, bb, RAD_W(w_a_log), RAD_W(w_dt_bias),
                kv_cache(kv_state, layer), idx, cu, init, brow_slice(w.core, r0, rn, zd));

    if (op_post_i8) {
        RAD_ISSUE_N(c, op_post_i8, rn,
                    bcol_at(w.in, r0, in_dim, conv_dim, zd, rn),
                    brow_slice(w.core, r0, rn, zd), RAD_W(w_gain),
                    brow_slice(w.o.q8, r0, rn, zd),
                    brow_slice(w.o.s8, r0, rn, zd / w.o.g8), RAD_NONE);
    } else {
        RAD_ISSUE_N(c, op_gate, rn, bcol_at(w.in, r0, in_dim, conv_dim, zd, rn),
                    brow_slice(w.core, r0, rn, zd), brow_slice(w.o.x, r0, rn, zd));
        RAD_ISSUE_N(c, op_norm, rn * H, brow_slice(w.o.x, r0, rn, zd), RAD_NONE,
                    brow_slice(w.o.x, r0, rn, zd));
        RAD_ISSUE_N(c, op_gain, rn, brow_slice(w.o.x, r0, rn, zd), RAD_W(w_gain),
                    brow_slice(w.o.x, r0, rn, zd));
        q_o.step_n(c, T, r0, rn);
    }
    out.step(c, w.o, w.out, T, r0, rn);
    if (op_ar) {
        if (lane1_ar && rad_lane_join(c, 0, 1) == RAD_OK && rad_lane(c, 1) == RAD_OK) {
            RAD_ISSUE_N(c, op_ar, rn * g.n_embd, brow_slice(w.out, r0, rn, g.n_embd), RAD_NONE);
            rad_lane(c, 0);
            rad_lane_join(c, 1, 0);
        } else {
            rad_lane(c, 0);
            RAD_ISSUE_N(c, op_ar, rn * g.n_embd, brow_slice(w.out, r0, rn, g.n_embd), RAD_NONE);
        }
    }
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_GDP_H */
