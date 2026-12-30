// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* heph_moe_bank.h -- a layer's routed experts as HEPH records (heph_record.h): declare and issue.
 *
 * The experts come in place order, one contiguous run a (up rate, down rate) pair (MoeQKTQ groups them and reorders the router). A rank holds whole experts or an even width
 * slice of each: up rows at multiples of the ring, down columns at multiples of HEPH_SEG, or at 1024. A slice narrower than HEPH_SEG loads the exponents of the whole segment it lies in, and the down
 * op's layout hook keeps its part (heph_abi.h, `col`).
 *
 * Launches: an op takes HEPH_TABLES tables of equally many experts and a rate a table (heph_abi.h). So a layer is one launch a projection when every run is a multiple of
 * n / HEPH_TABLES experts, one rate included; else each run is a launch. */
#ifndef HEPH_MOE_BANK_H
#define HEPH_MOE_BANK_H

#include <arch/rad_arch.h>
#include "heph_record.h"
#include "heph_abi.h"

#include <cstdio>
#include <string>
#include <vector>

namespace rad::ktq {

struct HephMoeBank {
    struct Run { int64_t base = 0, len = 0; int r4[2] = { 0, 0 }; int ring[2] = { 0, 0 }; };
    struct Launch { int64_t base = 0, len = 0; rad_op op[2] = { 0, 0 }; };
    struct Shape {
        int64_t n = 0;                 /* experts on this rank */
        int64_t top_k = 0, rows = 0;   /* rows: tokens a pass */
        int64_t D = 0, F = 0;          /* the experts' input width, this rank's intermediate width */
        int64_t F_full = 0, F_at = 0;  /* the whole width, and where this rank's slice of it begins */
        double  limit = 0;             /* the clamp of the relu^2 */
        int     round = 0;
    };
    Shape               s{};
    std::vector<Launch> launches;

    /* One projection's encoding, checked against its shape. */
    static int read(RadBuilder* b, const char* name, int64_t rows, int64_t cols, HephWeight* w) {
        RadEncoding e{};
        const char* why = "no encoding the builder knows";
        const int rc = rad_weight_encoding(b, name, &e, nullptr, nullptr);
        if (rc != RAD_OK || heph_encoding_read(&e, w, &why) != RAD_OK) {
            std::fprintf(stderr, "radiance: '%s': %s\n", name, why);
            return RAD_E_DTYPE;
        }
        if (w->rows != rows || w->cols != cols) {
            std::fprintf(stderr, "radiance: '%s' is %lld x %lld and the config's experts are %lld x %lld\n", name, (long long)w->rows, (long long)w->cols,
                         (long long)rows, (long long)cols);
            return RAD_E_SHAPE;
        }
        return RAD_OK;
    }

    /* Whether an even slice of F columns can be cut from the records and has kernels. */
    static bool slice_ok(int64_t F) { return F > 0 && F % 128 == 0 && heph_down_k_ok(F); }
    /* Whether layer l's experts are HEPH records that can't be served in slices of F columns. */
    static bool refuses_slice(RadBuilder* b, rad::arch::Names& nm, int l, int64_t F) {
        RadEncoding e{};
        return !slice_ok(F) && rad_weight_encoding(b, nm.f("blk.%d.ffn_down_exps.0.weight", l), &e, nullptr, nullptr) == RAD_OK && heph_encoding_is(&e);
    }
    /* Whether this rank's slice of the width cuts the records where they can be cut. */
    static int check_slice(int l, const Shape& s, const Run& r) {
        if (s.F == s.F_full || (s.F % r.ring[0] == 0 && s.F_at % s.F == 0 && slice_ok(s.F))) return RAD_OK;
        std::fprintf(stderr, "radiance: layer %d: HEPH experts of width %lld can't be sliced to %lld a rank (supported slices: %s); "
                             "serve them as whole experts a rank (RADIANCE_NEMO_WIDTH_SPLIT=0) or on fewer ranks\n",
                     l, (long long)s.F_full, (long long)s.F, HEPH_DOWN_K);
        return RAD_E_UNSUPPORTED;
    }

    /* `labels` and `exps` of both projections get one handle an expert in place order; the handles of a vector are consecutive, so a table is RAD_WTAB(run[base], count) and
     * the four loops must not be merged. gid(place) is the expert's number in the file. */
    template <class Gid>
    int declare(RadBuilder* b, rad::arch::Names& nm, int l, const Shape& shape, const std::vector<Run>& runs, Gid&& gid, std::vector<rad_weight>* const labels[2],
                std::vector<rad_weight>* const exps[2], rad_buf in_x, const rad_buf in[2], const rad_buf mid[2], rad_buf sorted, rad_buf eoff, rad_buf out) {
        if (!rad_op_declared(b, HEPH_OP_UP) || !rad_op_declared(b, HEPH_OP_DOWN)) {
            std::fprintf(stderr, "radiance: this model has HEPH experts and no loaded kernel library runs them: add ktqi_heph to `kernels:` (or leave `kernels:` out, which loads every installed library)\n");
            return RAD_E_UNSUPPORTED;
        }
        s = shape;
        launches.clear();
        /* Source record segments, read from the first expert of each projection: the down
         * decls and span below are in the record's own segment (e2s256 for a 1792 shard),
         * and `seg` is handed to the down op so its layout hook converts to device layout. */
        int64_t seg[2] = { HEPH_SEG, HEPH_SEG };
        if (!runs.empty()) {
            RadEncoding e{}; HephWeight w{}; const char* why = nullptr;
            for (int p = 0; p < 2; ++p)   /* seg only: shapes are shard-dependent, checked elsewhere */
                if (rad_weight_encoding(b, nm.f("blk.%d.%s.%lld.weight", l, p ? "ffn_down_exps" : "ffn_up_exps", (long long)gid(runs[0].base)), &e, nullptr, nullptr) == RAD_OK &&
                    heph_encoding_read(&e, &w, &why) == RAD_OK)
                    seg[p] = w.seg;
        }
        const bool slice = s.F != s.F_full, piece = slice && s.F % seg[1] != 0;      /* piece: of a segment of the down exponents */
        int ring[2] = { 1, 1 };      /* of the runs with a code; raw ones have none and take any */
        for (const Run& r : runs) {
            const int rc = check_slice(l, s, r);
            if (rc != RAD_OK) return rc;
            for (int p = 0; p < 2; ++p) {
                if (r.r4[p] == HEPH_RAW) continue;
                if (ring[p] != 1 && r.ring[p] != ring[p]) {
                    std::fprintf(stderr, "radiance: layer %d: its HEPH experts have rings of different sizes; the ops take one a projection\n", l);
                    return RAD_E_DTYPE;
                }
                ring[p] = r.ring[p];
            }
        }
        static const char* const stem[2] = { "ffn_up_exps", "ffn_down_exps" };
        const bool one_seg = piece && (seg[1] % s.F == 0);
        for (int p = 0; p < 2; ++p) {
            const int64_t R = p ? s.D : s.F, C = p ? s.F : s.D;
            const int shard = !slice ? RAD_SHARD_NONE : p ? RAD_SHARD_COL : RAD_SHARD_ROW;
            for (int plane = 0; plane < 2; ++plane) {
                const bool cut = piece && p && plane;
                const int64_t seg_bytes = heph_exp_bytes_seg(seg[1], seg[1]), at = s.F_at / seg[1] * seg_bytes;
                const int64_t decl_c = cut ? (one_seg ? seg_bytes : heph_exp_bytes_seg(s.F_full, seg[1]))
                                           : (plane ? heph_exp_bytes_seg(C, seg[p]) : 0);
                const int w_shard = (cut && !one_seg) ? RAD_SHARD_NONE : shard;
                std::vector<rad_weight>& v = *(plane ? exps : labels)[p];
                v.clear();
                for (const Run& r : runs)
                    for (int64_t j = r.base; j < r.base + r.len; ++j) {
                        const std::string w = nm.f("blk.%d.%s.%lld.weight", l, stem[p], (long long)gid(j));
                        const char* role = plane ? "exps" : "labels";
                        const rad_weight h = rad::arch::decl_view(
                            b, nm.f("%s.%s", w.c_str(), role), w.c_str(), role,
                            plane ? (uint32_t)RAD_U8 : (uint32_t)RAD_U32,
                            { R, plane ? decl_c : heph_row_words(C, r.r4[p]) }, RAD_ACCESS_CONDITIONAL, w_shard,
                            rad::arch::grp_expert_slot(l, (int)j, p));
                        if (!h) return RAD_E_INVAL;
                        if (cut && one_seg) RAD_ARCH_TRY(rad_weight_shard_span(b, h, at, at + seg_bytes));
                        v.push_back(h);
                    }
            }
        }
        bool one = s.n % HEPH_TABLES == 0;
        for (const Run& r : runs) one = one && r.len % (s.n / HEPH_TABLES) == 0;
        if (one || runs.size() == 1) launches.push_back({ 0, s.n });
        else for (const Run& r : runs) launches.push_back({ r.base, r.len });
        for (const Launch& a : launches)
            if (a.len < HEPH_TABLES) {
                std::fprintf(stderr, "radiance: layer %d: %lld HEPH experts share a rate or a rank; the ops take at least %d\n", l, (long long)a.len, (int)HEPH_TABLES);
                return RAD_E_UNSUPPORTED;
            }
        static const char* const r4_key[HEPH_TABLES] = { "r4", "r4_1", "r4_2", "r4_3", "r4_4", "r4_5", "r4_6", "r4_7" };
        for (int p = 0; p < 2; ++p)
            for (Launch& a : launches) {
                std::vector<rad_weight> tab;
                std::vector<RadParam> ps = { RAD_RANGE("M", 1, s.rows), RAD_INT("N", p ? s.D : s.F), RAD_INT("K", p ? s.F : s.D), RAD_INT("n_expert", a.len),
                                             RAD_INT("top_k", s.top_k), RAD_INT("ring", ring[p]) };
                for (int t = 0; t < HEPH_TABLES; ++t) {
                    const int64_t at = a.base + heph_table_at((int)a.len, t), end = a.base + heph_table_at((int)a.len, t + 1);
                    for (const std::vector<rad_weight>* v : { labels[p], exps[p] }) tab.insert(tab.end(), v->begin() + at, v->begin() + end);
                    for (const Run& r : runs)
                        if (at >= r.base && at < r.base + r.len) ps.push_back(RAD_INT(r4_key[t], r.r4[p]));
                }
                if (!p) { ps.push_back(RAD_F64("limit", s.limit)); ps.push_back(RAD_INT("round", s.round)); }
                else if (piece) { ps.push_back(RAD_INT("col", one_seg ? (s.F_at % seg[1]) : s.F_at)); if (seg[1] != HEPH_SEG) ps.push_back(RAD_INT("seg", seg[1])); }
                const rad_op h = rad_decl_op(b, p ? HEPH_OP_DOWN : HEPH_OP_UP, ps.data(), (int)ps.size(), tab.data(), (int)tab.size());
                a.op[p] = p ? rad::arch::rw(b, h, { mid[0], mid[1], sorted, eoff }, { out }) : rad::arch::rw(b, h, { in_x, in[0], in[1], sorted, eoff }, { mid[0], mid[1] });
                if (!a.op[p]) return RAD_E_INVAL;
            }
        std::string d;
        for (const Run& r : runs) {
            char k0[HEPH_RATE_STR], k1[HEPH_RATE_STR];
            d += (d.empty() ? "" : " + ") + std::to_string(r.len) + "x K " + heph_rate_str(r.r4[0], k0) + " / " + heph_rate_str(r.r4[1], k1);
        }
        rad_note(b, "layer %d: HEPH experts up / down %s, %s, %zu launch%s a projection", l, d.c_str(), slice ? "a width slice of each" : "whole", launches.size(),
                 launches.size() > 1 ? "es" : "");
        return RAD_OK;
    }

    /* The up op quantises its bf16 input itself to this many rows, so the pair is not needed there. */
    static bool up_reads_x(int64_t rows) { return rows <= HEPH_X_ROWS; }

    void issue_up(RadCtx* c, int64_t rows, const std::vector<rad_weight>& labels, const std::vector<rad_weight>& exps, RadOperand x, RadOperand a, RadOperand as, rad_buf sorted,
                  rad_buf eoff, RadOperand q, RadOperand qs) const {
        for (const Launch& l : launches) {
            RadOperand o[HEPH_UP_N];
            const bool rx = up_reads_x(rows);
            o[HEPH_UP_X] = rx ? x : RAD_NONE;
            o[HEPH_UP_A] = rx ? RAD_NONE : a;
            o[HEPH_UP_AS] = rx ? RAD_NONE : as;
            tables(o, l, HEPH_UP_SORTED, HEPH_UP_OFFSET, HEPH_UP_W0, rows, labels, exps, sorted, eoff);
            o[HEPH_UP_Q] = q;
            o[HEPH_UP_S] = qs;
            rad_issue(c, l.op[0], o, HEPH_UP_N, rows);
        }
    }
    void issue_down(RadCtx* c, int64_t rows, const std::vector<rad_weight>& labels, const std::vector<rad_weight>& exps, RadOperand a, RadOperand as, rad_buf sorted, rad_buf eoff,
                    RadOperand y) const {
        for (const Launch& l : launches) {
            RadOperand o[HEPH_DN_N];
            o[HEPH_DN_A] = a;
            o[HEPH_DN_AS] = as;
            tables(o, l, HEPH_DN_SORTED, HEPH_DN_OFFSET, HEPH_DN_W0, rows, labels, exps, sorted, eoff);
            o[HEPH_DN_Y] = y;
            rad_issue(c, l.op[1], o, HEPH_DN_N, rows);
        }
    }

private:
    void tables(RadOperand* o, const Launch& l, int at_sorted, int at_offset, int w0, int64_t rows, const std::vector<rad_weight>& labels, const std::vector<rad_weight>& exps,
                rad_buf sorted, rad_buf eoff) const {
        o[at_sorted] = rad::arch::brows(sorted, rows * s.top_k);
        o[at_offset] = rad::arch::brow_slice(eoff, l.base, l.len + 1, 1);
        for (int t = 0; t < HEPH_TABLES; ++t) {
            const int64_t at = l.base + heph_table_at((int)l.len, t), len = heph_table_at((int)l.len, t + 1) - heph_table_at((int)l.len, t);
            o[w0 + 2 * t] = RAD_WTAB(labels[(size_t)at], len);
            o[w0 + 2 * t + 1] = RAD_WTAB(exps[(size_t)at], len);
        }
    }
};

}  // namespace rad::ktq

#endif  // HEPH_MOE_BANK_H
