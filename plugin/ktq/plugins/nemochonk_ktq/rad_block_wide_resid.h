// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 hazyumps
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance#1394 (mistrallarge5), modified for libr4d_nemochonk fused wide-resid.
/* rad_block_wide_resid.h: NemoChonk wide ("shortcut") residual ports.
 *
 * Stores three BF16 streams in one packed [T, 3 * n] row:
 *   enter:   S_k = e                                        (hc_enter)
 *   read:    x = RMSNorm(sum_k sigmoid(r_k) S_k; g)         (wres_read + norm, or fused i8g)
 *   write:   S_k = (1 - m sigmoid(-rho_k)) S_k + 2 sigmoid(w_k) U   (in place)
 *   readout: h = RMSNorm(sum_k sigmoid(r_out,k) S_k; norm)  (final read + model norm)
 *
 * Every rank holds the full stream and runs reads redundantly because each block reduces its
 * branch output before writing S. On TP2 decode/verify, WideWrite fuses all-reduce, optional
 * branch2 combination, stream update, and the next block's 1- or 2-port read or final readout
 * into one chained collective launch. */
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
    static bool n_ok(int64_t n) { return n == 3072 || n == 5632; }
    static bool world_ok(int w) { return w == 2 || w == 4 || w == 8; }
    /* Stock libr4d all_reduce supports lossy wire (exact=0) only for world_size in {2, 3, 4, 6}.
     * On world_size == 8 (or > 6), declare stock all_reduce fallbacks with exact=1 so --tp-wire
     * wht6 loads cleanly while OOT fused WHT6 collectives (ar_wres_write_read*_wht6_* and
     * ar_rmsnorm_had_quant_i8g wire=6) still run on all prefill sublayers. */
    static bool stock_ar_lossy_ok(int w) { return w == 2 || w == 3 || w == 4 || w == 6; }
    static int  stock_ar_exact(const Geom& g) {
        return (g.wire_exact || !stock_ar_lossy_ok(g.world)) ? 1 : 0;
    }
    static rad_op decl_stock_ar(RadBuilder* b, const Geom& g, rad_buf x,
                                int64_t n, int64_t rows, const char* dtype) {
        return rw(b, RAD_OP(b, "all_reduce",
                            RAD_PARAMS(RAD_INT("world_size", g.world),
                                       RAD_RANGE("numel", n, rows * n),
                                       RAD_STR("dtype", dtype),
                                       RAD_INT("exact", stock_ar_exact(g)),
                                       RAD_INT("min_bytes", g.wire_min_bytes)),
                            RAD_NOWEIGHTS),
                  { x }, { x });
    }
    static rad_op decl_stock_ar(RadBuilder* b, const Geom& g, rad_buf x) {
        return decl_stock_ar(b, g, x, g.n_embd, g.max_tok, g.dtype);
    }
    static rad_op decl_stock_ar_overlap(RadBuilder* b, const Geom& g, rad_buf x,
                                        int64_t n, int64_t rows, const char* dtype, int overlap) {
        return rw(b, RAD_OP(b, "all_reduce",
                            RAD_PARAMS(RAD_INT("world_size", g.world),
                                       RAD_RANGE("numel", n, rows * n),
                                       RAD_STR("dtype", dtype),
                                       RAD_INT("exact", stock_ar_exact(g)),
                                       RAD_INT("min_bytes", g.wire_min_bytes),
                                       RAD_INT("overlap", overlap)),
                            RAD_NOWEIGHTS),
                  { x }, { x });
    }
    /* 8-rank one-shot P2P AR crosses over to two-shot WHT6 / stock AR around 36K elements on
     * 8x RDNA 4 PCIe hosts (covers M=5 of 7168 = 35840 and M=6 of 5632 = 33792); override via
     * RADIANCE_NEMO_TP8_ONESHOT_MAX_ELEMS. */
    static int64_t tp8_oneshot_max_elems() {
        const char* e = std::getenv("RADIANCE_NEMO_TP8_ONESHOT_MAX_ELEMS");
        if (e && *e) {
            const long long v = std::strtoll(e, nullptr, 10);
            if (v > 0) return (int64_t)v;
        }
        return 36864;
    }
    static int64_t ar_oneshot_row_cap(int world, int64_t width, int64_t hard_cap) {
        int64_t cap = hard_cap;
        if (world == 8 && width > 0) {
            const int64_t by_elem = std::max<int64_t>(1, tp8_oneshot_max_elems() / width);
            if (by_elem < cap) cap = by_elem;
        }
        return cap;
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
    int64_t    n_embd = 0;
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
        n_embd = g.n_embd;
        write_x = want_x;
        op_read = 0;
        op_fused_i8 = 0;
        if (!S || !rd || (want_x && !out.x)) return RAD_E_INVAL;
        RAD_ARCH_TRY(declare_weights(b, nm, g, c, layer, name, src));
        if (!decl_ops) return RAD_OK;

        if (WideResid::n_ok(g.n_embd) && out.q8_fed && out.q8_rot && out.q8 && out.s8 &&
            (out.g8 == 128 || out.g8 == 256) &&
            rad_op_declared(b, "wres_read_norm_had_quant_i8g")) {
            const rad_op h = RAD_OP_OPT(b, "wres_read_norm_had_quant_i8g",
                                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                   RAD_INT("n", g.n_embd),
                                                   RAD_INT("streams", c.streams),
                                                   RAD_INT("group", out.g8),
                                                   RAD_F64("eps", g.eps),
                                                   RAD_STR("dtype", "bf16")),
                                        RAD_WEIGHTS(logit, gain));
            if (h && rad_op_resolved(b, h)) {
                if (want_x && out.x) op_fused_i8 = rw(b, h, { S }, { out.q8, out.s8, out.x });
                else                 op_fused_i8 = rw(b, h, { S }, { out.q8, out.s8 });
                return op_fused_i8 ? RAD_OK : RAD_E_INVAL;
            }
        }
        /* Stock v2.13.0 fallback when OOT wres_read_norm_had_quant_i8g is unavailable
         * (supports both group=128 and group=256 with REG_CACHE and optional BF16 output). */
        if (out.q8_fed && out.q8_rot && out.q8 && out.s8 &&
            (out.g8 == 128 || out.g8 == 256) && (g.n_embd % out.g8) == 0 &&
            rad_op_declared(b, "wres_read_had_quant_i8g")) {
            const rad_op h = RAD_OP_OPT(b, "wres_read_had_quant_i8g",
                                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                   RAD_INT("n", g.n_embd),
                                                   RAD_INT("streams", c.streams),
                                                   RAD_F64("eps", g.eps),
                                                   RAD_F64("wadd", 0.0),
                                                   RAD_INT("group", out.g8),
                                                   RAD_STR("dtype", "bf16")),
                                        RAD_WEIGHTS(logit, gain));
            if (h && rad_op_resolved(b, h)) {
                if (want_x && out.x) op_fused_i8 = rw(b, h, { S }, { out.q8, out.s8, out.x });
                else                 op_fused_i8 = rw(b, h, { S }, { out.q8, out.s8 });
                return op_fused_i8 ? RAD_OK : RAD_E_INVAL;
            }
        }
        if (!out.x) return RAD_E_INVAL;
        op_read = rw(b, RAD_OP(b, "wres_read",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_INT("streams", c.streams),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(logit)),
                     { S }, { rd });
        if (!op_read) return RAD_E_INVAL;
        return norm.declare(b, g, gain, rd, out, g.n_embd);
    }
    void step_slice(RadCtx* c, int64_t T, int64_t r0, int64_t rn) const {
        if (op_fused_i8) {
            RAD_ISSUE_N(c, op_fused_i8, rn,
                        brow_slice(S, r0, rn, cfg.streams * n_embd),
                        RAD_W(logit), RAD_W(gain),
                        brow_slice(out_act.q8, r0, rn, n_embd),
                        brow_slice(out_act.s8, r0, rn, n_embd / out_act.g8),
                        (write_x && out_act.x) ? brow_slice(out_act.x, r0, rn, n_embd) : RAD_NONE);
            return;
        }
        RAD_ISSUE_N(c, op_read, rn, brow_slice(S, r0, rn, cfg.streams * n_embd),
                    RAD_W(logit), brow_slice(rd, r0, rn, n_embd));
        norm.step(c, T, r0, rn);
    }
    void step(RadCtx* c, int64_t T, bool lane1_ov = false) const {
        (void)lane1_ov;
        step_slice(c, T, 0, T);
    }
};

/* Dual read port for shortcut-MoE blocks: reads S ONCE and emits both attention and router ports. */
struct WideRead2 {
    rad_op     op = 0;
    rad_buf    S = 0;
    rad_weight r1 = 0, w1 = 0, r2 = 0, w2 = 0;
    ActQ       out1{}, out2{};
    int64_t    n_embd = 0, streams = 0;
    bool       write_x1 = true, write_x2 = true;

    int declare(RadBuilder* b, const Geom& g, const WideResid::Config& c, rad_buf streams_buf,
                const WideRead& a, const WideRead& r, const ActQ& oa, const ActQ& or_,
                bool want_x1 = true, bool want_x2 = true) {
        op = 0;
        S = streams_buf;
        n_embd = g.n_embd;
        streams = c.streams;
        r1 = a.logit; w1 = a.gain;
        r2 = r.logit; w2 = r.gain;
        out1 = oa; out2 = or_;
        write_x1 = want_x1 && oa.x != 0;
        write_x2 = want_x2 && or_.x != 0;
        if (!S || !r1 || !w1 || !r2 || !w2 || !oa.q8 || !oa.s8 || (want_x1 && !oa.x) ||
            !or_.q8 || !or_.s8 || (want_x2 && !or_.x) || oa.g8 != or_.g8)
            return RAD_E_INVAL;
        auto bind_wr = [&](rad_op h) -> rad_op {
            rad_buf wrs[6];
            int nwrs = 0;
            wrs[nwrs++] = oa.q8;
            wrs[nwrs++] = oa.s8;
            if (write_x1) wrs[nwrs++] = oa.x;
            wrs[nwrs++] = or_.q8;
            wrs[nwrs++] = or_.s8;
            if (write_x2) wrs[nwrs++] = or_.x;
            const rad_buf rds[1] = { S };
            rad_op_reads(b, h, rds, 1);
            rad_op_writes(b, h, wrs, nwrs);
            return h;
        };
        if (WideResid::n_ok(g.n_embd) && rad_op_declared(b, "wres_read2_norm_had_quant_i8g")) {
            const rad_op h = RAD_OP_OPT(b, "wres_read2_norm_had_quant_i8g",
                                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                   RAD_INT("n", g.n_embd),
                                                   RAD_INT("streams", c.streams),
                                                   RAD_INT("group", oa.g8),
                                                   RAD_F64("eps", g.eps),
                                                   RAD_STR("dtype", "bf16")),
                                        RAD_WEIGHTS(r1, w1, r2, w2));
            if (h && rad_op_resolved(b, h)) {
                op = bind_wr(h);
                if (op) return RAD_OK;
            }
        }
        if ((oa.g8 == 128 || oa.g8 == 256) && (g.n_embd % oa.g8) == 0 &&
            rad_op_declared(b, "wres_read_had_quant_i8g_dual")) {
            const rad_op h = RAD_OP_OPT(b, "wres_read_had_quant_i8g_dual",
                                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                   RAD_INT("n", g.n_embd),
                                                   RAD_INT("streams", c.streams),
                                                   RAD_F64("eps", g.eps),
                                                   RAD_F64("wadd", 0.0),
                                                   RAD_INT("group", oa.g8),
                                                   RAD_STR("dtype", "bf16")),
                                        RAD_WEIGHTS(r1, w1, r2, w2));
            if (h && rad_op_resolved(b, h)) {
                op = bind_wr(h);
                if (op) return RAD_OK;
            }
        }
        return RAD_OK;
    }
    void step_slice(RadCtx* c, int64_t /*T*/, int64_t r0, int64_t rn) const {
        RAD_ISSUE_N(c, op, rn, brow_slice(S, r0, rn, streams * n_embd),
                    RAD_W(r1), RAD_W(w1), RAD_W(r2), RAD_W(w2),
                    brow_slice(out1.q8, r0, rn, n_embd),
                    brow_slice(out1.s8, r0, rn, n_embd / out1.g8),
                    write_x1 ? brow_slice(out1.x, r0, rn, n_embd) : RAD_NONE,
                    brow_slice(out2.q8, r0, rn, n_embd),
                    brow_slice(out2.s8, r0, rn, n_embd / out2.g8),
                    write_x2 ? brow_slice(out2.x, r0, rn, n_embd) : RAD_NONE);
    }
    void step(RadCtx* c, int64_t T, bool lane1_ov = false) const {
        (void)lane1_ov;
        step_slice(c, T, 0, T);
    }
};

/* Write port with retention: S_k = gamma_k S_k + beta_k U, U = u (+ u2).
 * When `fuse_ar` is true at TP2, `branch` is this rank's partial sum and `branch2` (optional) is
 * either replicated (`reduce_u2 = false`) or partial (`reduce_u2 = true`). Standalone `ar_wres_write`
 * adds partial `u2` locally before the all-reduce (stock semantics), while fused
 * `ar_wres_write_read*` and `ar_wres_write_readout_rmsnorm` handle both modes via `reduce_u2`. */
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
    rad_op     op = 0, op_ar_write = 0, op_ar_write_pf = 0, op_ar_write_read = 0,
               op_ar_write_read_pf = 0, op_ar_write_read_wht6_pf = 0, op_ar_write_read_wht6_ov = 0,
               op_write_read = 0, op_ar_fallback = 0, op_ar_fallback_ov = 0, op_pre_add_u2 = 0;
    rad_buf    S = 0, u = 0, u2 = 0;
    int64_t    n_embd = 0, max_tok = 0, ar_write_max_rows = 0, wht6_pf_min_rows = 0;
    NextRead   nr{};

    bool all_rows_fused_read() const {
        const bool wht6_all = (op_ar_write_read_wht6_pf != 0 &&
                               (op_write_read != 0 ||
                                (ar_write_max_rows == 0 && wht6_pf_min_rows <= 1) ||
                                (op_ar_write_read != 0 &&
                                 ar_write_max_rows + 1 >= wht6_pf_min_rows)));
        const bool lo_ok = (ar_write_max_rows == 0)
            ? (op_ar_write_read_pf != 0 ||
               (op_ar_write_read_wht6_pf != 0 && wht6_pf_min_rows <= 1) ||
               (op_write_read != 0 && !op_ar_write))
            : (op_ar_write_read != 0);
        return lo_ok && (op_ar_write_read_pf != 0 || wht6_all || op_write_read != 0);
    }

    int64_t fused_read_rows() const {
        const bool wht6_all = (op_ar_write_read_wht6_pf != 0 &&
                               (op_write_read != 0 ||
                                (ar_write_max_rows == 0 && wht6_pf_min_rows <= 1) ||
                                (op_ar_write_read != 0 &&
                                 ar_write_max_rows + 1 >= wht6_pf_min_rows)));
        const bool lo_ok = (ar_write_max_rows == 0)
            ? (op_ar_write_read_pf != 0 ||
               (op_ar_write_read_wht6_pf != 0 && wht6_pf_min_rows <= 1) ||
               (op_write_read != 0 && !op_ar_write))
            : (op_ar_write_read != 0);
        if (!lo_ok) return 0;
        if (max_tok <= ar_write_max_rows) return max_tok;
        if (op_ar_write_read_pf != 0 || wht6_all || op_write_read != 0) return max_tok;
        return ar_write_max_rows;
    }

    static bool want_fuse_ar_read() {
        const char* e = std::getenv("RADIANCE_NEMO_FUSE_AR_READ");
        return !(e && e[0] == '0' && !e[1]);
    }

    static bool want_wht6_wres_fuse() {
        const char* e = std::getenv("RADIANCE_NEMO_WHT6_WRES_FUSE");
        return !(e && e[0] == '0' && !e[1]);
    }

    /* `u2` 0 for a plain branch; the shortcut MoE passes its replicated routed output there when
     * `branch` is the partial shared output (or vice versa when `fuse_ar` is false). When `next`
     * names 1, 2, or 3 following wide-residual reads, TP2 fuses AR + write + next read(s) into one
     * chained collective launch for M <= 64, and prefill fuses AR + write + next read(s) via stock
     * ar_wres_write_read_had_quant_i8g (TP2 exact), optional ar_wres_write_read*_wht6_* (TP2 wht6),
     * or local wres_write_read* (fallback / TP1 / TP4). */
    int declare(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c, int layer,
                const char* name, const Src& src, rad_buf branch, rad_buf branch2,
                rad_buf streams, bool fuse_ar = false, const NextRead* next = nullptr,
                bool reduce_u2 = false, bool ar_overlap = false) {
        cfg = c;
        S = streams;
        u = branch;
        u2 = branch2;
        n_embd = g.n_embd;
        max_tok = g.max_tok;
        op = op_ar_write = op_ar_write_pf = op_ar_write_read = op_ar_write_read_pf =
            op_ar_write_read_wht6_pf = op_ar_write_read_wht6_ov = op_write_read =
            op_ar_fallback = op_ar_fallback_ov = op_pre_add_u2 = 0;
        ar_write_max_rows = 0;
        wht6_pf_min_rows = 0;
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

        const bool p1_shape_ok = (nr.ports == 1 && nr.r1 && nr.w1 &&
                                  nr.out1.q8_fed && nr.out1.q8_rot && nr.out1.q8 && nr.out1.s8 &&
                                  (nr.out1.g8 == 128 || nr.out1.g8 == 256));
        const bool p2_shape_ok = (nr.ports == 2 && nr.r1 && nr.w1 && nr.r2 && nr.w2 &&
                                  nr.out1.q8_fed && nr.out1.q8_rot && nr.out1.q8 && nr.out1.s8 &&
                                  nr.out2.q8_fed && nr.out2.q8_rot && nr.out2.q8 && nr.out2.s8 &&
                                  (nr.out1.g8 == 128 || nr.out1.g8 == 256) &&
                                  nr.out2.g8 == nr.out1.g8);
        const bool p3_shape_ok = (nr.ports == 3 && nr.r1 && nr.w1 && nr.readout_y);

        bool fused_read = false;
        if (fuse_ar && WideResid::world_ok(g.world) && WideResid::n_ok(g.n_embd) &&
            want_fuse_ar_read() && p3_shape_ok &&
            rad_op_declared(b, "ar_wres_write_readout_rmsnorm")) {
            const int64_t cap = WideResid::ar_oneshot_row_cap(g.world, g.n_embd, 64);
            const RadParam aps[] = {
                RAD_INT("world_size", g.world), RAD_RANGE("M", 1, cap),
                RAD_INT("n", g.n_embd), RAD_INT("streams", c.streams),
                RAD_F64("max_forget", c.max_forget), RAD_F64("eps", g.eps),
                RAD_STR("dtype", "bf16"), RAD_INT("reduce_u2", red_u2 ? 1 : 0),
            };
            const rad_weight ws[] = { wl, rl, nr.r1, nr.w1 };
            rad_op h = rad_decl_op_optional(b, "ar_wres_write_readout_rmsnorm",
                                            aps, (int)(sizeof aps / sizeof aps[0]), ws, 4);
            if (h && rad_op_resolved(b, h)) {
                rad_buf rds[3]; int nrds = 0;
                rds[nrds++] = u; if (u2) rds[nrds++] = u2; rds[nrds++] = S;
                const rad_buf wrs[2] = { S, nr.readout_y };
                rad_op_reads(b, h, rds, nrds);
                rad_op_writes(b, h, wrs, 2);
                op_ar_write_read = h;
                ar_write_max_rows = cap;
                fused_read = true;
            }
        }
        if (!fused_read && fuse_ar && WideResid::world_ok(g.world) && WideResid::n_ok(g.n_embd) &&
            want_fuse_ar_read() && (p1_shape_ok || p2_shape_ok)) {
            const bool p2_ok = p2_shape_ok &&
                               rad_op_declared(b, "ar_wres_write_read2_norm_had_quant_i8g");
            const bool p1_ok = p1_shape_ok &&
                               rad_op_declared(b, "ar_wres_write_read_norm_had_quant_i8g");
            if (p1_ok || p2_ok) {
                const int64_t cap = WideResid::ar_oneshot_row_cap(g.world, g.n_embd, 64);
                const RadParam aps[] = {
                    RAD_INT("world_size", g.world), RAD_RANGE("M", 1, cap),
                    RAD_INT("n", g.n_embd), RAD_INT("streams", c.streams),
                    RAD_INT("group", nr.out1.g8), RAD_F64("max_forget", c.max_forget),
                    RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16"),
                    RAD_INT("reduce_u2", red_u2 ? 1 : 0),
                };
                if (p2_ok) {
                    const rad_weight ws[] = { wl, rl, nr.r1, nr.w1, nr.r2, nr.w2 };
                    rad_op h = rad_decl_op_optional(b, "ar_wres_write_read2_norm_had_quant_i8g",
                                                    aps, (int)(sizeof aps / sizeof aps[0]), ws, 6);
                    if (h && rad_op_resolved(b, h)) {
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
                    if (h && rad_op_resolved(b, h)) {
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
                if (op_ar_write_read) {
                    ar_write_max_rows = cap;
                    fused_read = true;
                }
            }
        }
        /* Stock exact-wire TP2 prefill AR + wide-residual write + 1/2-port read + FWHT128
         * + i8g (lossless ARC2 coded P2P + non-temporal S streaming). Sums u + u2 locally before
         * all-reduce, so u2 is eligible only when both branches need reduction (!u2 || red_u2). */
        if (fuse_ar && g.world == 2 && g.wire_exact != 0 && WideResid::n_ok(g.n_embd) &&
            want_fuse_ar_read() && (!u2 || red_u2) &&
            (p1_shape_ok || p2_shape_ok) &&
            rad_op_declared(b, "ar_wres_write_read_had_quant_i8g")) {
            const int64_t pf_lo = ar_write_max_rows > 0 ? (ar_write_max_rows + 1) : 1;
            const int64_t pf_hi = std::max<int64_t>(g.max_tok, pf_lo);
            const RadParam pfps[] = {
                RAD_RANGE("M", pf_lo, pf_hi), RAD_INT("n", g.n_embd),
                RAD_INT("streams", c.streams), RAD_F64("max_forget", c.max_forget),
                RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                RAD_INT("group", nr.out1.g8), RAD_INT("world_size", g.world),
                RAD_STR("dtype", "bf16"),
            };
            rad_weight ws[6] = { wl, rl, nr.r1, nr.w1, 0, 0 };
            int nws = 4;
            if (p2_shape_ok) { ws[nws++] = nr.r2; ws[nws++] = nr.w2; }
            rad_op h = rad_decl_op_optional(b, "ar_wres_write_read_had_quant_i8g",
                                            pfps, (int)(sizeof pfps / sizeof pfps[0]), ws, nws);
            if (h && rad_op_resolved(b, h)) {
                rad_buf rds[3]; int nrds = 0;
                rds[nrds++] = u; if (u2) rds[nrds++] = u2; rds[nrds++] = S;
                rad_buf wrs[7]; int nwrs = 0;
                wrs[nwrs++] = S;
                wrs[nwrs++] = nr.out1.q8; wrs[nwrs++] = nr.out1.s8;
                if (nr.want_x1 && nr.out1.x) wrs[nwrs++] = nr.out1.x;
                if (p2_shape_ok) {
                    wrs[nwrs++] = nr.out2.q8; wrs[nwrs++] = nr.out2.s8;
                    if (nr.want_x2 && nr.out2.x) wrs[nwrs++] = nr.out2.x;
                }
                rad_op_reads(b, h, rds, nrds);
                rad_op_writes(b, h, wrs, nwrs);
                op_ar_write_read_pf = h;
                if (!op_ar_fallback) {
                    op_ar_fallback = WideResid::decl_stock_ar(b, g, u);
                    if (!op_ar_fallback) return RAD_E_INVAL;
                }
                fused_read = true;
            }
        }
        /* Optional TP2/TP4/TP8 wht6 prefill AR + wide-residual write + 1/2-port read or readout
         * (libr4d_nemochonk). Uses RAD_OP_OPT so older plugins fall back cleanly to all_reduce +
         * local wres_write_read*. */
        if (fuse_ar && WideResid::world_ok(g.world) && !g.wire_exact &&
            WideResid::n_ok(g.n_embd) && want_fuse_ar_read() && want_wht6_wres_fuse() &&
            (p1_shape_ok || p2_shape_ok || p3_shape_ok)) {
            const int64_t pf_lo = (g.world >= 4)
                                      ? (ar_write_max_rows > 0 ? (ar_write_max_rows + 1) : 1)
                                      : std::max<int64_t>(65, ar_write_max_rows + 1);
            const int64_t pf_hi = std::max<int64_t>(g.max_tok, pf_lo);
            const char* wht_op = p3_shape_ok
                ? "ar_wres_write_readout_wht6_rmsnorm"
                : (p2_shape_ok ? "ar_wres_write_read2_wht6_had_quant_i8g"
                               : "ar_wres_write_read_wht6_had_quant_i8g");
            if (rad_op_declared(b, wht_op)) {
                auto decl_wht6 = [&](bool ov) -> rad_op {
                    if (p3_shape_ok) {
                        RadParam wps[9] = {
                            RAD_INT("world_size", g.world), RAD_RANGE("M", pf_lo, pf_hi),
                            RAD_INT("n", g.n_embd), RAD_INT("streams", c.streams),
                            RAD_F64("max_forget", c.max_forget), RAD_F64("eps", g.eps),
                            RAD_STR("dtype", "bf16"), RAD_INT("reduce_u2", red_u2 ? 1 : 0),
                        };
                        int nwps = 8;
                        if (ov) wps[nwps++] = RAD_INT("overlap", 1);
                        const rad_weight ws[] = { wl, rl, nr.r1, nr.w1 };
                        return rad_decl_op_optional(b, wht_op, wps, nwps, ws, 4);
                    }
                    RadParam wps[10] = {
                        RAD_INT("world_size", g.world), RAD_RANGE("M", pf_lo, pf_hi),
                        RAD_INT("n", g.n_embd), RAD_INT("streams", c.streams),
                        RAD_INT("group", nr.out1.g8), RAD_F64("max_forget", c.max_forget),
                        RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16"),
                        RAD_INT("reduce_u2", red_u2 ? 1 : 0),
                    };
                    int nwps = 9;
                    if (ov) wps[nwps++] = RAD_INT("overlap", 1);
                    rad_weight ws[6] = { wl, rl, nr.r1, nr.w1, 0, 0 };
                    int nws = 4;
                    if (p2_shape_ok) { ws[nws++] = nr.r2; ws[nws++] = nr.w2; }
                    return rad_decl_op_optional(b, wht_op, wps, nwps, ws, nws);
                };
                const rad_op h = decl_wht6(false);
                if (h && rad_op_resolved(b, h)) {
                    rad_buf rds[3]; int nrds = 0;
                    rds[nrds++] = u; if (u2) rds[nrds++] = u2; rds[nrds++] = S;
                    rad_buf wrs[7]; int nwrs = 0;
                    wrs[nwrs++] = S;
                    if (p3_shape_ok) {
                        wrs[nwrs++] = nr.readout_y;
                    } else {
                        wrs[nwrs++] = nr.out1.q8; wrs[nwrs++] = nr.out1.s8;
                        if (nr.want_x1 && nr.out1.x) wrs[nwrs++] = nr.out1.x;
                        if (p2_shape_ok) {
                            wrs[nwrs++] = nr.out2.q8; wrs[nwrs++] = nr.out2.s8;
                            if (nr.want_x2 && nr.out2.x) wrs[nwrs++] = nr.out2.x;
                        }
                    }
                    rad_op_reads(b, h, rds, nrds);
                    rad_op_writes(b, h, wrs, nwrs);
                    op_ar_write_read_wht6_pf = h;
                    wht6_pf_min_rows = pf_lo;
                    fused_read = true;
                    if (ar_overlap) {
                        const rad_op ho = decl_wht6(true);
                        if (ho && rad_op_resolved(b, ho)) {
                            rad_op_reads(b, ho, rds, nrds);
                            rad_op_writes(b, ho, wrs, nwrs);
                            op_ar_write_read_wht6_ov = ho;
                        }
                    }
                }
            }
        }
        const bool wht6_full = (op_ar_write_read_wht6_pf != 0 &&
                                op_ar_write_read != 0 &&
                                ar_write_max_rows + 1 >= wht6_pf_min_rows);
        if (!fused_read && fuse_ar && WideResid::world_ok(g.world)) {
            if ((!u2 || red_u2) && rad_op_declared(b, "ar_wres_write")) {
                const int64_t cap = WideResid::ar_oneshot_row_cap(g.world, g.n_embd, 64);
                const RadParam aps[] = {
                    RAD_RANGE("M", 1, cap), RAD_INT("n", g.n_embd),
                    RAD_INT("streams", c.streams), RAD_F64("max_forget", c.max_forget),
                    RAD_INT("world_size", g.world), RAD_STR("dtype", "bf16"),
                };
                const rad_weight ws[] = { wl, rl };
                const rad_op h = rad_decl_op_optional(b, "ar_wres_write",
                                                      aps, (int)(sizeof aps / sizeof aps[0]),
                                                      ws, 2);
                if (h && rad_op_resolved(b, h)) {
                    if (u2) op_ar_write = rw(b, h, { u, u2, S }, { S });
                    else    op_ar_write = rw(b, h, { u, S }, { S });
                    if (!op_ar_write) return RAD_E_INVAL;
                    ar_write_max_rows = cap;
                }
                /* Stock v2.13.0 windowed 16 MiB coded two-shot ar_wres_write_4rank covers prefill
                 * rows above the oneshot decode/verify cap on TP4 exact wire (n % 64 == 0). */
                if (g.world == 4 && g.wire_exact && (g.n_embd & 63) == 0 &&
                    g.max_tok > ar_write_max_rows) {
                    const int64_t pf_lo = ar_write_max_rows > 0 ? (ar_write_max_rows + 1) : 1;
                    const RadParam pfps[] = {
                        RAD_RANGE("M", pf_lo, g.max_tok), RAD_INT("n", g.n_embd),
                        RAD_INT("streams", c.streams), RAD_F64("max_forget", c.max_forget),
                        RAD_INT("world_size", g.world), RAD_STR("dtype", "bf16"),
                    };
                    const rad_op hp = rad_decl_op_optional(b, "ar_wres_write",
                                                           pfps, (int)(sizeof pfps / sizeof pfps[0]),
                                                           ws, 2);
                    if (hp && rad_op_resolved(b, hp)) {
                        if (u2) op_ar_write_pf = rw(b, hp, { u, u2, S }, { S });
                        else    op_ar_write_pf = rw(b, hp, { u, S }, { S });
                        if (!op_ar_write_pf) return RAD_E_INVAL;
                    }
                }
            }
            op_ar_fallback = WideResid::decl_stock_ar(b, g, u);
            if (!op_ar_fallback)
                return RAD_E_INVAL;
        } else if (fuse_ar && g.world > 1 && !op_ar_fallback && !wht6_full) {
            op_ar_fallback = WideResid::decl_stock_ar(b, g, u);
            if (!op_ar_fallback)
                return RAD_E_INVAL;
        }
        if (ar_overlap && op_ar_fallback && g.world > 1)
            op_ar_fallback_ov = WideResid::decl_stock_ar_overlap(b, g, u, g.n_embd, g.max_tok, g.dtype, 1);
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
        /* Optional local fused write + 1/2-port read or readout (libr4d_nemochonk), used after
         * op_ar_fallback on wht6 prefill fallback, final readout, TP1, TP4, and TP8. */
        if (!op_ar_write && !wht6_full && WideResid::n_ok(g.n_embd) && want_fuse_ar_read()) {
            const int64_t wr_lo = (op_ar_write_read && ar_write_max_rows > 0)
                                      ? (ar_write_max_rows + 1) : 1;
            const int64_t wr_hi = std::max<int64_t>(g.max_tok, wr_lo);
            if (p3_shape_ok && rad_op_declared(b, "wres_write_readout_rmsnorm")) {
                const RadParam wps[] = {
                    RAD_RANGE("M", wr_lo, wr_hi), RAD_INT("n", g.n_embd),
                    RAD_INT("streams", c.streams), RAD_F64("max_forget", c.max_forget),
                    RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16"),
                };
                const rad_weight ws[] = { wl, rl, nr.r1, nr.w1 };
                rad_op h = rad_decl_op_optional(b, "wres_write_readout_rmsnorm",
                                                wps, (int)(sizeof wps / sizeof wps[0]), ws, 4);
                if (h && rad_op_resolved(b, h)) {
                    rad_buf rds[3]; int nrds = 0;
                    rds[nrds++] = u;
                    if (u2 && !pre_add_u2) rds[nrds++] = u2;
                    rds[nrds++] = S;
                    const rad_buf wrs[2] = { S, nr.readout_y };
                    rad_op_reads(b, h, rds, nrds);
                    rad_op_writes(b, h, wrs, 2);
                    op_write_read = h;
                }
            } else if ((p1_shape_ok || p2_shape_ok) && !op_ar_write_read_pf) {
                const char* wop = p2_shape_ok ? "wres_write_read2_norm_had_quant_i8g"
                                              : "wres_write_read_norm_had_quant_i8g";
                if (rad_op_declared(b, wop)) {
                    const RadParam wps[] = {
                        RAD_RANGE("M", wr_lo, wr_hi), RAD_INT("n", g.n_embd),
                        RAD_INT("streams", c.streams), RAD_INT("group", nr.out1.g8),
                        RAD_F64("max_forget", c.max_forget), RAD_F64("eps", g.eps),
                        RAD_STR("dtype", "bf16"),
                    };
                    rad_weight ws[6] = { wl, rl, nr.r1, nr.w1, 0, 0 };
                    int nws = 4;
                    if (p2_shape_ok) { ws[nws++] = nr.r2; ws[nws++] = nr.w2; }
                    rad_op h = rad_decl_op_optional(b, wop, wps, (int)(sizeof wps / sizeof wps[0]),
                                                    ws, nws);
                    if (h && rad_op_resolved(b, h)) {
                        rad_buf rds[3]; int nrds = 0;
                        rds[nrds++] = u;
                        if (u2 && !pre_add_u2) rds[nrds++] = u2;
                        rds[nrds++] = S;
                        rad_buf wrs[7]; int nwrs = 0;
                        wrs[nwrs++] = S;
                        wrs[nwrs++] = nr.out1.q8; wrs[nwrs++] = nr.out1.s8;
                        if (nr.want_x1 && nr.out1.x) wrs[nwrs++] = nr.out1.x;
                        if (p2_shape_ok) {
                            wrs[nwrs++] = nr.out2.q8; wrs[nwrs++] = nr.out2.s8;
                            if (nr.want_x2 && nr.out2.x) wrs[nwrs++] = nr.out2.x;
                        }
                        rad_op_reads(b, h, rds, nrds);
                        rad_op_writes(b, h, wrs, nwrs);
                        op_write_read = h;
                    }
                }
            }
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
    void step_slice(RadCtx* c, int64_t /*T*/, int64_t r0, int64_t rn, bool lane1_ov = false) const {
        const int64_t s_pitch = cfg.streams * n_embd;
        const RadOperand opd_u = brow_slice(u, r0, rn, n_embd);
        const RadOperand opd_u2 = u2 ? brow_slice(u2, r0, rn, n_embd) : RAD_NONE;
        const RadOperand opd_S = brow_slice(S, r0, rn, s_pitch);
        auto opd_o1_q8 = [&]() { return brow_slice(nr.out1.q8, r0, rn, n_embd); };
        auto opd_o1_s8 = [&]() { return brow_slice(nr.out1.s8, r0, rn, n_embd / nr.out1.g8); };
        auto opd_o1_x  = [&]() {
            return (nr.want_x1 && nr.out1.x) ? brow_slice(nr.out1.x, r0, rn, n_embd) : RAD_NONE;
        };
        auto opd_o2_q8 = [&]() { return brow_slice(nr.out2.q8, r0, rn, n_embd); };
        auto opd_o2_s8 = [&]() { return brow_slice(nr.out2.s8, r0, rn, n_embd / nr.out2.g8); };
        auto opd_o2_x  = [&]() {
            return (nr.want_x2 && nr.out2.x) ? brow_slice(nr.out2.x, r0, rn, n_embd) : RAD_NONE;
        };
        if (op_ar_write_read && rn <= ar_write_max_rows) {
            if (nr.ports == 3) {
                RAD_ISSUE_N(c, op_ar_write_read, rn, opd_u, opd_u2,
                            RAD_W(wl), RAD_W(rl), opd_S,
                            RAD_W(nr.r1), RAD_W(nr.w1), brow_slice(nr.readout_y, r0, rn, n_embd));
            } else if (nr.ports == 2) {
                RAD_ISSUE_N(c, op_ar_write_read, rn, opd_u, opd_u2,
                            RAD_W(wl), RAD_W(rl), opd_S,
                            RAD_W(nr.r1), RAD_W(nr.w1), RAD_W(nr.r2), RAD_W(nr.w2),
                            opd_o1_q8(), opd_o1_s8(), opd_o1_x(),
                            opd_o2_q8(), opd_o2_s8(), opd_o2_x());
            } else {
                RAD_ISSUE_N(c, op_ar_write_read, rn, opd_u, opd_u2,
                            RAD_W(wl), RAD_W(rl), opd_S,
                            RAD_W(nr.r1), RAD_W(nr.w1),
                            opd_o1_q8(), opd_o1_s8(), opd_o1_x());
            }
            return;
        }
        if (op_ar_write_read_wht6_pf && rn >= wht6_pf_min_rows) {
            const rad_op wht_h = (lane1_ov && op_ar_write_read_wht6_ov)
                                     ? op_ar_write_read_wht6_ov
                                     : op_ar_write_read_wht6_pf;
            if (nr.ports == 3) {
                RAD_ISSUE_N(c, wht_h, rn, opd_u, opd_u2,
                            RAD_W(wl), RAD_W(rl), opd_S,
                            RAD_W(nr.r1), RAD_W(nr.w1), brow_slice(nr.readout_y, r0, rn, n_embd));
            } else if (nr.ports == 2) {
                RAD_ISSUE_N(c, wht_h, rn, opd_u, opd_u2,
                            RAD_W(wl), RAD_W(rl), opd_S,
                            RAD_W(nr.r1), RAD_W(nr.w1), RAD_W(nr.r2), RAD_W(nr.w2),
                            opd_o1_q8(), opd_o1_s8(), opd_o1_x(),
                            opd_o2_q8(), opd_o2_s8(), opd_o2_x());
            } else {
                RAD_ISSUE_N(c, wht_h, rn, opd_u, opd_u2,
                            RAD_W(wl), RAD_W(rl), opd_S,
                            RAD_W(nr.r1), RAD_W(nr.w1),
                            opd_o1_q8(), opd_o1_s8(), opd_o1_x());
            }
            return;
        }
        if (op_ar_write_read_pf && rn > ar_write_max_rows) {
            RAD_ISSUE_N(c, op_ar_write_read_pf, rn,
                        opd_u, opd_u2,
                        RAD_W(wl), RAD_W(rl), opd_S,
                        RAD_W(nr.r1), RAD_W(nr.w1),
                        opd_o1_q8(), opd_o1_s8(), opd_o1_x(),
                        nr.ports == 2 ? RAD_W(nr.r2) : RAD_NONE,
                        nr.ports == 2 ? RAD_W(nr.w2) : RAD_NONE,
                        nr.ports == 2 ? opd_o2_q8() : RAD_NONE,
                        nr.ports == 2 ? opd_o2_s8() : RAD_NONE,
                        nr.ports == 2 ? opd_o2_x() : RAD_NONE);
            return;
        }
        if (op_ar_write && rn <= ar_write_max_rows) {
            RAD_ISSUE_N(c, op_ar_write, rn, opd_u, opd_u2, RAD_W(wl), RAD_W(rl), opd_S);
            return;
        }
        if (op_ar_write_pf && rn > ar_write_max_rows) {
            RAD_ISSUE_N(c, op_ar_write_pf, rn, opd_u, opd_u2, RAD_W(wl), RAD_W(rl), opd_S);
            return;
        }
        if (op_pre_add_u2)
            RAD_ISSUE_N(c, op_pre_add_u2, rn, opd_u, opd_u2, opd_u);
        if (op_ar_fallback) {
            const rad_op ar_op = (lane1_ov && op_ar_fallback_ov) ? op_ar_fallback_ov : op_ar_fallback;
            RAD_ISSUE_N(c, ar_op, rn * n_embd, opd_u, RAD_NONE);
        }
        const RadOperand u2_opd = (u2 && !op_pre_add_u2) ? opd_u2 : RAD_NONE;
        if (op_write_read) {
            if (nr.ports == 3) {
                RAD_ISSUE_N(c, op_write_read, rn, opd_u, u2_opd,
                            RAD_W(wl), RAD_W(rl), opd_S,
                            RAD_W(nr.r1), RAD_W(nr.w1), brow_slice(nr.readout_y, r0, rn, n_embd));
            } else if (nr.ports == 2) {
                RAD_ISSUE_N(c, op_write_read, rn, opd_u, u2_opd,
                            RAD_W(wl), RAD_W(rl), opd_S,
                            RAD_W(nr.r1), RAD_W(nr.w1), RAD_W(nr.r2), RAD_W(nr.w2),
                            opd_o1_q8(), opd_o1_s8(), opd_o1_x(),
                            opd_o2_q8(), opd_o2_s8(), opd_o2_x());
            } else {
                RAD_ISSUE_N(c, op_write_read, rn, opd_u, u2_opd,
                            RAD_W(wl), RAD_W(rl), opd_S,
                            RAD_W(nr.r1), RAD_W(nr.w1),
                            opd_o1_q8(), opd_o1_s8(), opd_o1_x());
            }
            return;
        }
        RAD_ISSUE_N(c, op, rn, opd_u, u2_opd, RAD_W(wl), RAD_W(rl), opd_S);
    }
    void step(RadCtx* c, int64_t T, bool lane1_ov = false) const {
        step_slice(c, T, 0, T, lane1_ov);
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
    void step(RadCtx* c, int64_t T, bool lane1_ov = false) const {
        RAD_ISSUE_N(c, op_read, T, brows(S, T), RAD_W(logit), brows(rd, T));
        RAD_ISSUE_N(c, op_norm, T, brows(rd, T), RAD_W(gain), brows(out, T));
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_NEMOCHONK_WIDE_RESID_H */
