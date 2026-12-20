// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 hazyumps
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows: P2P-only fusions are optional; split read ops.
// Derived from StillDeadcode/radiance#1394 (mistrallarge5), modified for libr4d_nemochonk fused wide-resid.
/* rad_block_wide_resid.h -- NemoChonk's wide ("shortcut") residual: three copies of the hidden
 * state in one packed row, read through learned per-stream gains and written back with retention
 * (nemochonk-ref spec/skeleton.md sec.3; vLLM's mistral_large5 wide_residual.py is the reference).
 *
 *   state    S = [S_0 | S_1 | S_2]               [T, 3 n], stream k at columns [k n, (k+1) n),
 *                                                bf16 (the release sets no residual_in_fp32)
 *   enter    S_k = e                             the embedding copied into every stream (hc_enter)
 *   read     x = RMSNorm(sum_k sigmoid(r_k) S_k; g)        wres_read, then the port's norm
 *   write    S_k = (1 - m sigmoid(-rho_k)) S_k + 2 sigmoid(w_k) U      wres_write, in place
 *   readout  h = RMSNorm(sum_k sigmoid(r_out,k) S_k; norm)  the final read port and norm
 *
 * The read gains are independent sigmoids (not a softmax, not normalised). Every coefficient is a
 * constant of the layer, so the ops take the logits as weights and compute the gains themselves
 * (libref/ref_wres.cpp holds the rounding rules). m is `max_forget` (0.1); U is the branch output,
 * the same for every stream.
 *
 * A port's norm is a separate op over the read's bf16 output, as in the reference (the read rounds
 * once, then the norm reads it); NormQuant also writes the codes the next linear reads when the
 * trunk is quantised. Every rank holds the whole stream and runs the ports redundantly: the branch
 * outputs a port writes are already summed over the ranks by the block that made them, so the
 * streams stay identical across ranks with no collective here.
 *
 * Who reads where (skeleton.md sec.3.5): a mixer reads through `attention_connection.reader` and
 * `attention_norm` and writes through `attention_connection.writer`; a dense FFN or the shortcut
 * MoE's shared expert reads through `ffn_connection.reader` and `ffn_norm` after the mixer's write;
 * the shortcut MoE's routed arm reads the BLOCK INPUT (before the mixer writes) through
 * `shortcut_moe_reader` and `shortcut_moe_pre_norm`, which has no write port of its own: the
 * routed and shared outputs are summed (in bf16) and written once through `ffn_connection.writer`
 * (wres_write's optional `u2`).
 *
 * Rounding against the reference's torch path: the norm here is Radiance's `rmsnorm` (one rounding
 * of x * rsqrt * g) where torch's RMSNorm rounds x * rsqrt to bf16 before the gain; a one-ulp class
 * difference. The ops follow the torch path elsewhere (ref_wres.cpp). */
#ifndef RAD_NEMOCHONK_WIDE_RESID_H
#define RAD_NEMOCHONK_WIDE_RESID_H

#include <arch/rad_linear.h>

#include <cmath>
#include <cstdlib>

namespace rad {
namespace arch {

struct WideResid {
    struct Config {
        int64_t streams    = 3;     /* residual.wide_residual.num_residuals */
        double  max_forget = 0.1;   /* residual.wide_residual.retention.max_forget */
    };
    static bool config_ok(const Config& c) {
        return c.streams >= 1 && c.streams <= 8 && std::isfinite(c.max_forget) &&
               c.max_forget >= 0.0 && c.max_forget <= 1.0;
    }
};

/* The stream's first value: `streams` copies of the embedding (hc_enter). */
struct WideEnter {
    rad_op op = 0;
    int declare(RadBuilder* b, const Geom& g, const WideResid::Config& c, rad_buf e, rad_buf S) {
        if (!WideResid::config_ok(c) || !e || !S) return RAD_E_INVAL;
        /* hc_enter takes hc > 1; one stream is a plain copy. */
        if (c.streams == 1) {
            op = cast_op(b, g.max_tok, g.n_embd, "bf16", "bf16", e, S);
        } else {
            op = rw(b, RAD_OP(b, "hc_enter",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_INT("hc", c.streams), RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { e }, { S });
        }
        return op ? RAD_OK : RAD_E_INVAL;
    }
    void step(RadCtx* c, rad_buf e, rad_buf S, int64_t T) const {
        RAD_ISSUE_N(c, op, T, brows(e, T), brows(S, T));
    }
};

/* One read port and its RMSNorm: `x` (an ActQ, so the next linear's codes are written too) from
 * the streams. `rd` is the read's bf16 output, a scratch every port may share: each port's norm
 * consumes it before the next port writes it. */
struct WideRead {
    struct Src {
        const char* logit = nullptr;   /* checkpoint: `...reader.read_logit` [streams] */
        const char* gain  = nullptr;   /* checkpoint: the port's RMSNorm weight [n] */
    };
    WideResid::Config cfg{};
    rad_weight logit = 0, gain = 0;
    rad_op     op_read = 0, op_fused_i8 = 0;
    NormQuant  norm{};
    ActQ       out_act{};
    rad_buf    S = 0, rd = 0;
    bool       write_x = true;

    /* Declare only the port weights (allows a preceding WideWrite to fuse this read). */
    int declare_weights(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c,
                        int layer, const char* name, const Src& src) {
        cfg = c;
        if (!WideResid::config_ok(c) || !name || !src.logit || !src.gain) return RAD_E_INVAL;
        if (logit && gain) return RAD_OK;
        const char* ln = nm.f("%s.logit", name);
        const char* gn = nm.f("%s_norm.weight", name);
        RAD_ARCH_TRY(map_copy(b, ln, src.logit));
        RAD_ARCH_TRY(map_copy(b, gn, src.gain));
        logit = decl_w(b, ln, RAD_F32, { c.streams }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                       grp_layer(layer));
        gain = decl_w(b, gn, RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                      grp_layer(layer));
        return (logit && gain) ? RAD_OK : RAD_E_INVAL;
    }

    /* `name` is the declared stem ("blk.3.attn_read"); the logit is declared `<name>.logit` and
     * the gain `<name>_norm.weight`. When `decl_ops` is false, only the weights are mapped and
     * declared (for WideRead2 dual-port fusion). */
    int declare(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c, int layer,
                const char* name, const Src& src, rad_buf streams, rad_buf scratch,
                const ActQ& out, bool want_x = true, bool decl_ops = true) {
        S = streams;
        rd = scratch;
        out_act = out;
        write_x = want_x;
        op_read = 0;
        op_fused_i8 = 0;
        if (!S || !rd || !out.x) return RAD_E_INVAL;
        RAD_ARCH_TRY(declare_weights(b, nm, g, c, layer, name, src));
        return decl_ops ? declare_ops(b, g, c) : RAD_OK;
    }

    /* Brilliance: the read's ops apart from its weights, so a block whose dual read
     * (WideRead2) is declined can still declare its two single reads. */
    int declare_ops(RadBuilder* b, const Geom& g, const WideResid::Config& c) {
        const ActQ& out = out_act;
        const bool can_fuse = (g.n_embd == 3072 && out.q8_fed && out.q8_rot && out.q8 && out.s8 &&
                               (out.g8 == 128 || out.g8 == 256) &&
                               rad_op_declared(b, "wres_read_norm_had_quant_i8g"));
        if (can_fuse) {
            op_fused_i8 = rad_decl_op_optional(b, "wres_read_norm_had_quant_i8g",
                                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                 RAD_INT("n", g.n_embd),
                                                 RAD_INT("streams", c.streams),
                                                 RAD_INT("group", out.g8),
                                                 RAD_F64("eps", g.eps),
                                                 RAD_STR("dtype", "bf16")),
                                      RAD_WEIGHTS(logit, gain));
            if (write_x) op_fused_i8 = rw(b, op_fused_i8, { S }, { out.q8, out.s8, out.x });
            else        op_fused_i8 = rw(b, op_fused_i8, { S }, { out.q8, out.s8 });
            if (op_fused_i8) return RAD_OK;
        }
        op_read = rw(b, RAD_OP(b, "wres_read",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_INT("streams", c.streams),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(logit)),
                     { S }, { rd });
        if (!op_read) return RAD_E_INVAL;
        return norm.declare(b, g, gain, rd, out, g.n_embd);
    }
    void step(RadCtx* c, int64_t T) const {
        if (op_fused_i8) {
            RAD_ISSUE_N(c, op_fused_i8, T, brows(S, T), RAD_W(logit), RAD_W(gain),
                        brows(out_act.q8, T), brows(out_act.s8, T),
                        write_x ? brows(out_act.x, T) : RAD_NONE);
            return;
        }
        RAD_ISSUE_N(c, op_read, T, brows(S, T), RAD_W(logit), brows(rd, T));
        norm.step(c, T);
    }
};

/* Dual read port for shortcut-MoE blocks: reads S ONCE and emits both attention and router ports. */
struct WideRead2 {
    rad_op     op = 0;
    rad_buf    S = 0;
    rad_weight r1 = 0, w1 = 0, r2 = 0, w2 = 0;
    ActQ       out1{}, out2{};

    int declare(RadBuilder* b, const Geom& g, const WideResid::Config& c, rad_buf streams,
                const WideRead& a, const WideRead& r, const ActQ& oa, const ActQ& or_) {
        op = 0;
        S = streams;
        r1 = a.logit; w1 = a.gain;
        r2 = r.logit; w2 = r.gain;
        out1 = oa; out2 = or_;
        if (!S || !r1 || !w1 || !r2 || !w2 || !oa.q8 || !oa.s8 || !oa.x ||
            !or_.q8 || !or_.s8 || !or_.x || oa.g8 != or_.g8)
            return RAD_E_INVAL;
        op = rw(b, RAD_OP_OPT(b, "wres_read2_norm_had_quant_i8g",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                     RAD_INT("streams", c.streams), RAD_INT("group", oa.g8),
                                     RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(r1, w1, r2, w2)),
                { S }, { oa.q8, oa.s8, oa.x, or_.q8, or_.s8, or_.x });
        return RAD_OK;  /* A declined fusion falls back to the two individual reads. */
    }
    void step(RadCtx* c, int64_t T) const {
        RAD_ISSUE_N(c, op, T, brows(S, T), RAD_W(r1), RAD_W(w1), RAD_W(r2), RAD_W(w2),
                    brows(out1.q8, T), brows(out1.s8, T), brows(out1.x, T),
                    brows(out2.q8, T), brows(out2.s8, T), brows(out2.x, T));
    }
};

/* One write port with retention: S_k = gamma_k S_k + beta_k U, U = u (+ u2).
 * When `fuse_ar` is true at TP2, `branch` is this rank's partial sum and `branch2` (optional) is
 * already replicated across ranks: ar_wres_write reduces `branch` + adds `branch2` + writes S in
 * one chained launch up to ar_write_max_rows, falling back to all_reduce + wres_write on prefill. */
struct WideWrite {
    struct Src {
        const char* write_logit     = nullptr;   /* `...writer.write_logit` [streams] */
        const char* retention_logit = nullptr;   /* `...writer.discount.retention_logit` */
    };
    struct NextRead {
        int        ports = 0;          /* 0 = none, 1 = single read, 2 = dual shortcut read, 3 = readout */
        rad_weight r1 = 0, w1 = 0;
        rad_weight r2 = 0, w2 = 0;
        ActQ       out1{}, out2{};
        rad_buf    readout_y = 0;      /* ports == 3: final_hidden BF16 output */
        bool       want_x1 = true, want_x2 = true;
    };
    WideResid::Config cfg{};
    rad_weight wl = 0, rl = 0;
    rad_op     op = 0, op_ar_write = 0, op_ar_write_read = 0, op_ar_fallback = 0, op_pre_add_u2 = 0;
    rad_buf    S = 0, u = 0, u2 = 0;
    int64_t    n_embd = 0, ar_write_max_rows = 0;
    NextRead   nr{};

    int64_t fused_read_rows() const { return op_ar_write_read ? ar_write_max_rows : 0; }

    static bool want_fuse_ar_read() {
        const char* e = std::getenv("RADIANCE_NEMO_FUSE_AR_READ");
        return !(e && e[0] == '0' && !e[1]);
    }

    /* `u2` 0 for a plain branch; the shortcut MoE passes its replicated routed output there when
     * `branch` is the partial shared output (or vice versa when `fuse_ar` is false). When `next`
     * names 1 or 2 following i8 wide-residual reads, TP2 fuses AR + write + next read(s) into one
     * chained collective launch for M <= 64, falling back to plain prefill ops above 64 rows. */
    int declare(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c, int layer,
                const char* name, const Src& src, rad_buf branch, rad_buf branch2,
                rad_buf streams, bool fuse_ar = false, const NextRead* next = nullptr,
                bool reduce_u2 = false) {
        cfg = c;
        S = streams;
        u = branch;
        u2 = branch2;
        n_embd = g.n_embd;
        op = op_ar_write = op_ar_write_read = op_ar_fallback = op_pre_add_u2 = 0;
        ar_write_max_rows = 0;
        nr = next ? *next : NextRead{};
        const bool red_u2 = reduce_u2 && (u2 != 0);
        if (!WideResid::config_ok(c) || !name || !src.write_logit || !src.retention_logit || !S ||
            !u || u == S || u2 == S)
            return RAD_E_INVAL;
        const char* wn = nm.f("%s.write_logit", name);
        const char* rn = nm.f("%s.retention_logit", name);
        RAD_ARCH_TRY(map_copy(b, wn, src.write_logit));
        RAD_ARCH_TRY(map_copy(b, rn, src.retention_logit));
        wl = decl_w(b, wn, RAD_F32, { c.streams }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                    grp_layer(layer));
        rl = decl_w(b, rn, RAD_F32, { c.streams }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                    grp_layer(layer));
        if (!wl || !rl) return RAD_E_INVAL;

        bool fused_read = false;
        if (fuse_ar && g.world == 2 && g.n_embd == 3072 && want_fuse_ar_read() &&
            nr.ports == 3 && nr.r1 && nr.w1 && nr.readout_y &&
            rad_op_declared(b, "ar_wres_write_readout_rmsnorm")) {
            ar_write_max_rows = std::min<int64_t>(g.max_tok, 64);
            const RadParam aps[] = {
                RAD_INT("world_size", g.world), RAD_RANGE("M", 1, ar_write_max_rows),
                RAD_INT("n", g.n_embd), RAD_INT("streams", c.streams),
                RAD_F64("max_forget", c.max_forget), RAD_F64("eps", g.eps),
                RAD_STR("dtype", "bf16"), RAD_INT("reduce_u2", red_u2 ? 1 : 0),
            };
            const rad_weight ws[] = { wl, rl, nr.r1, nr.w1 };
            /* Brilliance: optional, as a P2P-only row resolves to no kernel when peer access is
             * off (always on Windows); the unfused write and readout then run. */
            rad_op h = rad_decl_op_optional(b, "ar_wres_write_readout_rmsnorm",
                                            aps, (int)(sizeof aps / sizeof aps[0]), ws, 4);
            if (h) {
                rad_buf rds[3]; int nrds = 0;
                rds[nrds++] = u; if (u2) rds[nrds++] = u2; rds[nrds++] = S;
                const rad_buf wrs[2] = { S, nr.readout_y };
                rad_op_reads(b, h, rds, nrds);
                rad_op_writes(b, h, wrs, 2);
                op_ar_write_read = h;
                op_ar_fallback = decl_all_reduce(b, g, u);
                if (!op_ar_fallback) return RAD_E_INVAL;
                fused_read = true;
            }
        }
        if (!fused_read && fuse_ar && g.world == 2 && g.n_embd == 3072 && want_fuse_ar_read() &&
            (nr.ports == 1 || nr.ports == 2) &&
            nr.r1 && nr.w1 && nr.out1.q8_fed && nr.out1.q8_rot && nr.out1.q8 && nr.out1.s8 &&
            (nr.out1.g8 == 128 || nr.out1.g8 == 256)) {
            const bool p2_ok = (nr.ports == 2 && nr.r2 && nr.w2 && nr.out2.q8_fed &&
                                nr.out2.q8_rot && nr.out2.q8 && nr.out2.s8 &&
                                nr.out2.g8 == nr.out1.g8 &&
                                rad_op_declared(b, "ar_wres_write_read2_norm_had_quant_i8g"));
            const bool p1_ok = (nr.ports == 1 &&
                                rad_op_declared(b, "ar_wres_write_read_norm_had_quant_i8g"));
            if (p1_ok || p2_ok) {
                ar_write_max_rows = std::min<int64_t>(g.max_tok, 64);
                const RadParam aps[] = {
                    RAD_INT("world_size", g.world), RAD_RANGE("M", 1, ar_write_max_rows),
                    RAD_INT("n", g.n_embd), RAD_INT("streams", c.streams),
                    RAD_INT("group", nr.out1.g8), RAD_F64("max_forget", c.max_forget),
                    RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16"),
                    RAD_INT("reduce_u2", red_u2 ? 1 : 0),
                };
                if (p2_ok) {
                    const rad_weight ws[] = { wl, rl, nr.r1, nr.w1, nr.r2, nr.w2 };
                    rad_op h = rad_decl_op_optional(b, "ar_wres_write_read2_norm_had_quant_i8g",
                                           aps, (int)(sizeof aps / sizeof aps[0]), ws, 6);
                    if (h) {
                    rad_buf rds[3]; int nrds = 0;
                    rds[nrds++] = u; if (u2) rds[nrds++] = u2; rds[nrds++] = S;
                    rad_buf wrs[7]; int nwrs = 0;
                    wrs[nwrs++] = S;
                    wrs[nwrs++] = nr.out1.q8; wrs[nwrs++] = nr.out1.s8;
                    if (nr.want_x1 && nr.out1.x) wrs[nwrs++] = nr.out1.x;
                    wrs[nwrs++] = nr.out2.q8; wrs[nwrs++] = nr.out2.s8;
                    if (nr.want_x2 && nr.out2.x) wrs[nwrs++] = nr.out2.x;
                    rad_op_reads(b, h, rds, nrds);
                    rad_op_writes(b, h, wrs, nwrs);
                    op_ar_write_read = h;
                    }
                } else {
                    const rad_weight ws[] = { wl, rl, nr.r1, nr.w1 };
                    rad_op h = rad_decl_op_optional(b, "ar_wres_write_read_norm_had_quant_i8g",
                                           aps, (int)(sizeof aps / sizeof aps[0]), ws, 4);
                    if (h) {
                    rad_buf rds[3]; int nrds = 0;
                    rds[nrds++] = u; if (u2) rds[nrds++] = u2; rds[nrds++] = S;
                    rad_buf wrs[4]; int nwrs = 0;
                    wrs[nwrs++] = S;
                    wrs[nwrs++] = nr.out1.q8; wrs[nwrs++] = nr.out1.s8;
                    if (nr.want_x1 && nr.out1.x) wrs[nwrs++] = nr.out1.x;
                    rad_op_reads(b, h, rds, nrds);
                    rad_op_writes(b, h, wrs, nwrs);
                    op_ar_write_read = h;
                    }
                }
                /* Brilliance: a declined (P2P-only) fusion leaves the plain write below. */
                if (op_ar_write_read) {
                    op_ar_fallback = decl_all_reduce(b, g, u);
                    if (!op_ar_fallback) return RAD_E_INVAL;
                    fused_read = true;
                }
            }
        }
        if (!fused_read && fuse_ar && g.world == 2) {
            if ((!u2 || red_u2) && rad_op_declared(b, "ar_wres_write")) {
                ar_write_max_rows = std::min<int64_t>(g.max_tok, 64);
                const RadParam aps[] = {
                    RAD_RANGE("M", 1, ar_write_max_rows), RAD_INT("n", g.n_embd),
                    RAD_INT("streams", c.streams), RAD_F64("max_forget", c.max_forget),
                    RAD_INT("world_size", g.world), RAD_STR("dtype", "bf16"),
                };
                const rad_weight ws[] = { wl, rl };
                op_ar_write = rad_decl_op(b, "ar_wres_write", aps, (int)(sizeof aps / sizeof aps[0]),
                                          ws, 2);
                if (u2) op_ar_write = rw(b, op_ar_write, { u, u2, S }, { S });
                else    op_ar_write = rw(b, op_ar_write, { u, S }, { S });
                if (!op_ar_write) return RAD_E_INVAL;
            }
            op_ar_fallback = decl_all_reduce(b, g, u);
            if (!op_ar_fallback)
                return RAD_E_INVAL;
        }
        /* When both partial branches u and u2 require all-reduce on prefill (T > 64), add u2 into
         * u locally before one all_reduce(u) instead of running two separate BF16 all-reduces. */
        const bool pre_add_u2 = (op_ar_fallback != 0 && red_u2);
        if (pre_add_u2) {
            op_pre_add_u2 = rw(b, RAD_OP(b, "add",
                                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                    RAD_INT("n", g.n_embd),
                                                    RAD_STR("dtype", "bf16")),
                                         RAD_NOWEIGHTS),
                               { u, u2 }, { u });
            if (!op_pre_add_u2) return RAD_E_INVAL;
        }
        const RadParam ps[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                RAD_INT("streams", c.streams), RAD_F64("max_forget", c.max_forget),
                                RAD_STR("dtype", "bf16") };
        const rad_weight ws[] = { wl, rl };
        op = rad_decl_op(b, "wres_write", ps, (int)(sizeof ps / sizeof ps[0]), ws, 2);
        if (u2 && !pre_add_u2) op = rw(b, op, { u, u2, S }, { S });
        else                   op = rw(b, op, { u, S }, { S });
        return op ? RAD_OK : RAD_E_INVAL;
    }
    void step(RadCtx* c, int64_t T) const {
        if (op_ar_write_read && T <= ar_write_max_rows) {
            if (nr.ports == 3) {
                RAD_ISSUE_N(c, op_ar_write_read, T, brows(u, T), u2 ? brows(u2, T) : RAD_NONE,
                            RAD_W(wl), RAD_W(rl), brows(S, T),
                            RAD_W(nr.r1), RAD_W(nr.w1), brows(nr.readout_y, T));
            } else if (nr.ports == 2) {
                RAD_ISSUE_N(c, op_ar_write_read, T, brows(u, T), u2 ? brows(u2, T) : RAD_NONE,
                            RAD_W(wl), RAD_W(rl), brows(S, T),
                            RAD_W(nr.r1), RAD_W(nr.w1), RAD_W(nr.r2), RAD_W(nr.w2),
                            brows(nr.out1.q8, T), brows(nr.out1.s8, T),
                            (nr.want_x1 && nr.out1.x) ? brows(nr.out1.x, T) : RAD_NONE,
                            brows(nr.out2.q8, T), brows(nr.out2.s8, T),
                            (nr.want_x2 && nr.out2.x) ? brows(nr.out2.x, T) : RAD_NONE);
            } else {
                RAD_ISSUE_N(c, op_ar_write_read, T, brows(u, T), u2 ? brows(u2, T) : RAD_NONE,
                            RAD_W(wl), RAD_W(rl), brows(S, T),
                            RAD_W(nr.r1), RAD_W(nr.w1),
                            brows(nr.out1.q8, T), brows(nr.out1.s8, T),
                            (nr.want_x1 && nr.out1.x) ? brows(nr.out1.x, T) : RAD_NONE);
            }
            return;
        }
        if (op_ar_write && T <= ar_write_max_rows) {
            RAD_ISSUE_N(c, op_ar_write, T, brows(u, T), u2 ? brows(u2, T) : RAD_NONE,
                        RAD_W(wl), RAD_W(rl), brows(S, T));
            return;
        }
        if (op_pre_add_u2)
            RAD_ISSUE_N(c, op_pre_add_u2, T, brows(u, T), brows(u2, T), brows(u, T));
        if (op_ar_fallback) RAD_ISSUE_N(c, op_ar_fallback, T * n_embd, brows(u, T), RAD_NONE);
        RAD_ISSUE_N(c, op, T, brows(u, T),
                    (u2 && !op_pre_add_u2) ? brows(u2, T) : RAD_NONE,
                    RAD_W(wl), RAD_W(rl), brows(S, T));
    }
};

/* The final read port and the model's norm, into the plain bf16 plane the head gathers from. */
struct WideReadout {
    rad_weight logit = 0, gain = 0;
    rad_op     op_read = 0, op_norm = 0;
    rad_buf    S = 0, rd = 0, out = 0;

    int declare_weights(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c,
                        const char* logit_src, const char* gain_src) {
        if (!WideResid::config_ok(c) || !logit_src || !gain_src) return RAD_E_INVAL;
        if (logit && gain) return RAD_OK;
        const char* ln = nm.f("output_read.logit");
        const char* gn = nm.f("output_norm.weight");
        RAD_ARCH_TRY(map_copy(b, ln, logit_src));
        RAD_ARCH_TRY(map_copy(b, gn, gain_src));
        logit = decl_w(b, ln, RAD_F32, { c.streams }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                       grp_model());
        gain = decl_w(b, gn, RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                      grp_model());
        return (logit && gain) ? RAD_OK : RAD_E_INVAL;
    }
    int declare(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c,
                const char* logit_src, const char* gain_src, rad_buf streams, rad_buf scratch,
                rad_buf hidden) {
        S = streams;
        rd = scratch;
        out = hidden;
        if (!WideResid::config_ok(c) || !logit_src || !gain_src || !S || !rd || !out)
            return RAD_E_INVAL;
        RAD_ARCH_TRY(declare_weights(b, nm, g, c, logit_src, gain_src));
        op_read = rw(b, RAD_OP(b, "wres_read",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_INT("streams", c.streams),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(logit)),
                     { S }, { rd });
        op_norm = rmsnorm_op(b, g.max_tok, g.n_embd, g.eps, gain, rd, out);
        return op_read && op_norm ? RAD_OK : RAD_E_INVAL;
    }
    void step(RadCtx* c, int64_t T) const {
        RAD_ISSUE_N(c, op_read, T, brows(S, T), RAD_W(logit), brows(rd, T));
        RAD_ISSUE_N(c, op_norm, T, brows(rd, T), RAD_W(gain), brows(out, T));
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_NEMOCHONK_WIDE_RESID_H */
