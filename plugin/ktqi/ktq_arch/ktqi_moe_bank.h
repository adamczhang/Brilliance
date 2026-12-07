/* ktqi_moe_bank.h -- shared KTQ routed expert bank (probe, declare, issue).
 *
 * Single source of truth for KTQ routed MoE experts across all OOT architecture
 * plugins (`MoeQKTQ` in `rad_block_moe_q_ktq.h` and `Gemma4Moe` in `gemma4_ktq.cpp`).
 *
 * Supports:
 *   - Whole experts per rank (TP1 or expert parallelism, RAD_SHARD_NONE).
 *   - Width-sharded TP2/TP4 experts (`!ep && world > 1`, F = F_all / world, F % 128 == 0):
 *     gate_up record and svh use RAD_SHARD_ROW (with 2 row_parts {F/16, F/16} / {F, F}
 *     when gated), down record and suh use RAD_SHARD_COL, gate_up suh/suh.1 and down svh
 *     stay RAD_SHARD_NONE.
 *   - Both gated (`KTQI_OP_MOE_GU`, default silu or explicit `glu` e.g. "gelu_tanh",
 *     optional `limit > 0`) and ungated (`KTQI_OP_MOE_UP`, `act = "relu2"`).
 *   - Dual-read compatibility for legacy "exl3i" expert containers until r0.9.0 (issue #71).
 */
#ifndef KTQI_MOE_BANK_H
#define KTQI_MOE_BANK_H

#include <arch/rad_arch.h>
#include "ktqi_moe_abi.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace rad::ktq {

/* Force whole-expert EP placement over width-sharding when RADIANCE_EXPERTS_WHOLE=1
 * (or optional arch-specific env override such as RADIANCE_HY4_EXPERTS_WHOLE=1). */
inline bool experts_whole_env(const char* extra_env = nullptr) {
    if (extra_env && *extra_env) {
        const char* s = std::getenv(extra_env);
        if (s && std::strcmp(s, "1") == 0) return true;
    }
    const char* e = std::getenv("RADIANCE_EXPERTS_WHOLE");
    return e && std::strcmp(e, "1") == 0;
}

struct KtqiMoeBank {
    int                     m[2] = { 0, 0 };
    char                    rate[2][16] = { "", "" };
    const char*             cb[2] = { nullptr, nullptr };
    std::vector<rad_weight> gu[4];
    std::vector<rad_weight> dn[3];
    rad_op                  op_gu = 0;
    rad_op                  op_dn = 0;

    /* Inspect every local expert's two container encodings (`gate_up`/`up` and `down`).
     * `F_full` is the unsharded intermediate width stored in the container. `gid_fn(e)`
     * returns the checkpoint global expert index for local expert `e`. */
    template <class GidFn>
    int probe(RadBuilder* b, rad::arch::Names& nm, int l, int64_t n_local, int64_t D,
              int64_t F_full, bool ungated, GidFn&& gid_fn, const char* diag_tag = "ktq") {
        m[0] = m[1] = 0;
        rate[0][0] = rate[1][0] = '\0';
        cb[0] = cb[1] = nullptr;
        const int64_t gu_mult = ungated ? 1 : 2;
        const char* const stem[2] = { ungated ? "ffn_up_exps" : "ffn_gate_up_exps", "ffn_down_exps" };
        for (int proj = 0; proj < 2; ++proj) {
            const int64_t rows = proj == 0 ? gu_mult * F_full : D;
            const int64_t cols = proj == 0 ? D : F_full;
            const int want_stacked = (proj == 0 && !ungated) ? 1 : 0;
            for (int64_t e = 0; e < n_local; ++e) {
                const long long ge = (long long)gid_fn(e);
                const std::string name = nm.f("blk.%d.%s.%lld.weight", l, stem[proj], ge);
                RadEncoding enc{};
                if (rad_weight_encoding(b, name.c_str(), &enc, nullptr, nullptr) != RAD_OK) {
                    std::fprintf(stderr,
                                 "radiance: %s: '%s' has no encoding the builder knows; the routed "
                                 "experts are served as KTQ records (ktqi), so convert the "
                                 "experts with a ktqi recipe\n",
                                 diag_tag, name.c_str());
                    return RAD_E_DTYPE;
                }
                int em = 0, ecb = 0, st = 0, r16 = 0;
                int64_t er = 0, ec = 0;
                if (ktqi_encoding_read_r16(&enc, &em, &ecb, &st, &er, &ec, &r16) != RAD_OK ||
                    st != want_stacked || r16) {
                    char en[256];
                    rad_enc_format(&enc, en, sizeof en);
                    std::fprintf(stderr,
                                 "radiance: %s: '%s' is %s, which the KTQ expert ops do not "
                                 "read (the routed experts are ktqi records, %s, in natural row "
                                 "order); convert the experts with a ktqi recipe\n",
                                 diag_tag, name.c_str(), en,
                                 want_stacked ? "gate_up stacked" : (proj == 0 ? "up plain" : "down plain"));
                    return RAD_E_DTYPE;
                }
                if (er != rows || ec != cols) {
                    std::fprintf(stderr,
                                 "radiance: %s: '%s' is %lld x %lld and the config's experts are "
                                 "%lld x %lld (moe_intermediate_size %lld, hidden %lld); convert "
                                 "the padded checkpoint\n",
                                 diag_tag, name.c_str(), (long long)er, (long long)ec,
                                 (long long)rows, (long long)cols, (long long)F_full, (long long)D);
                    return RAD_E_SHAPE;
                }
                if (!m[proj]) {
                    m[proj] = em;
                    cb[proj] = ktqi_codebook_name(ecb);
                    ktqi_rate_str(em, rate[proj]);
                } else if (em != m[proj] || std::strcmp(ktqi_codebook_name(ecb), cb[proj]) != 0) {
                    char r[16];
                    std::fprintf(stderr,
                                 "radiance: %s: '%s' is %s/k%s and layer %d's first expert %s/k%s; "
                                 "the experts of one layer and projection must share one rate and "
                                 "codebook (one table of experts takes one encoding). Requantise "
                                 "the layer's experts at one rate\n",
                                 diag_tag, name.c_str(), ktqi_codebook_name(ecb),
                                 ktqi_rate_str(em, r), l, cb[proj], rate[proj]);
                    return RAD_E_DTYPE;
                }
            }
        }
        if (!cb[0] || !cb[1] || std::strcmp(cb[0], cb[1]) != 0) {
            std::fprintf(stderr,
                         "radiance: %s: layer %d's experts: gate_up is %s and down %s; the two "
                         "ops take one codebook\n",
                         diag_tag, l, cb[0] ? cb[0] : "(none)", cb[1] ? cb[1] : "(none)");
            return RAD_E_DTYPE;
        }
        return RAD_OK;
    }

    /* Declare parity-ordered weight plane views and the two KTQ expert ops.
     * `F` is this rank's local intermediate width (`F_full / world` when `!ep && world > 1`,
     * or `F_full` when EP / TP1). */
    template <class GidFn>
    int declare(RadBuilder* b, rad::arch::Names& nm, int l, int world, bool ep, int64_t n_local,
                int64_t top_k, int64_t rows, int64_t D, int64_t F, bool ungated,
                double swiglu_limit, const char* glu, GidFn&& gid_fn, rad_buf buf_in,
                rad_buf buf_sorted, rad_buf buf_eoff, rad_buf buf_h, rad_buf buf_edn) {
        if (n_local < 2 || n_local % 2) {
            std::fprintf(stderr,
                         "radiance: layer %d holds %lld KTQ experts on this rank; the ops "
                         "take two equal parity tables\n",
                         l, (long long)n_local);
            return RAD_E_INVAL;
        }
        if (!m[0] || !m[1] || !cb[0] || !cb[1] || std::strcmp(cb[0], cb[1]) != 0) {
            std::fprintf(stderr,
                         "radiance: layer %d's KTQ experts: encodings unknown (no model "
                         "behind the builder) or gate_up and down in different codebooks\n",
                         l);
            return RAD_E_DTYPE;
        }
        if (top_k < 1 || rows < 1 || world < 1 || D < 128 || F < 128) return RAD_E_INVAL;
        if (D % 128 || F % 128) return RAD_E_SHAPE;

        const int64_t half = n_local / 2;
        const int64_t gu_mult = ungated ? 1 : 2;
        const bool shard_w = !ep && world > 1;
        const int sh_row = shard_w ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        const int sh_col = shard_w ? RAD_SHARD_COL : RAD_SHARD_NONE;
        const int gu_nparts = (shard_w && !ungated) ? 2 : 0;
        static const char* const gu_role[4] = { "record", "suh", "suh.1", "svh" };
        static const char* const dn_role[3] = { "record", "suh", "svh" };

        for (int proj = 0; proj < 2; ++proj) {
            const bool has_suh1 = (proj == 0 && !ungated);
            const int np = has_suh1 ? 4 : 3;
            const char* stem = proj == 0 ? (ungated ? "ffn_up_exps" : "ffn_gate_up_exps") : "ffn_down_exps";
            const int64_t R = proj == 0 ? gu_mult * F : D;
            const int64_t C = proj == 0 ? D : F;
            for (int p = 0; p < np; ++p) {
                const char* role = has_suh1 ? gu_role[p] : dn_role[p];
                const bool rec = p == 0;
                const bool per_row = std::strcmp(role, "svh") == 0;
                const int64_t r_dim = rec ? R / 16 : per_row ? R : 1;
                const int64_t c_dim = rec ? ktqi_row_words(C, m[proj]) : per_row ? 1 : C;
                const int shard = proj == 0 ? ((rec || per_row) ? sh_row : RAD_SHARD_NONE)
                                            : (!per_row ? sh_col : RAD_SHARD_NONE);
                const int n_parts = (proj == 0 && (rec || per_row)) ? gu_nparts : 0;
                const int64_t parts[2] = { rec ? F / 16 : F, rec ? F / 16 : F };
                std::vector<rad_weight>& run = proj == 0 ? gu[p] : dn[p];
                run.clear();
                run.reserve((size_t)n_local);
                for (int q = 0; q < 2; ++q) {
                    for (int64_t e = q; e < n_local; e += 2) {
                        const long long ge = (long long)gid_fn(e);
                        const std::string weight = nm.f("blk.%d.%s.%lld.weight", l, stem, ge);
                        const rad_weight h = rad::arch::decl_view(
                            b, nm.f("blk.%d.%s.%lld.weight.%s", l, stem, ge, role),
                            weight.c_str(), role, rec ? (uint32_t)RAD_U32 : (uint32_t)RAD_F16,
                            { r_dim, c_dim }, RAD_ACCESS_CONDITIONAL, shard,
                            rad::arch::grp_expert_slot(l, (int)e, proj),
                            n_parts ? parts : nullptr, n_parts);
                        if (!h) return RAD_E_INVAL;
                        run.push_back(h);
                    }
                }
            }
        }

        std::vector<rad_weight> tab;
        const auto tables = [&](bool first_proj) {
            tab.clear();
            const int n_t = first_proj ? (ungated ? 4 : 5) : 3;
            const int own_t = first_proj ? (ungated ? 3 : 4) : 3;
            for (int q = 0; q < 2; ++q) {
                for (int t = 0; t < n_t; ++t) {
                    const std::vector<rad_weight>& run =
                        first_proj ? (t < own_t ? gu[t] : dn[1]) : dn[t];
                    for (int64_t i = 0; i < half; ++i)
                        tab.push_back(run[(size_t)(q * half + i)]);
                }
            }
        };

        tables(true);
        if (ungated) {
            std::vector<RadParam> gp = {
                RAD_RANGE("M", 1, rows), RAD_INT("N", F), RAD_INT("K", D),
                RAD_INT("n_expert", n_local), RAD_INT("top_k", top_k),
                RAD_STR("dtype", rate[0]), RAD_STR("codebook", cb[0]),
                RAD_INT("N_odd", F), RAD_INT("K_odd", D), RAD_INT("h_rot", 1),
                RAD_STR("act", "relu2")
            };
            op_gu = rad::arch::rw(
                b, rad_decl_op(b, KTQI_OP_MOE_UP, gp.data(), (int)gp.size(),
                               tab.data(), (int)tab.size()),
                { buf_in, buf_sorted, buf_eoff }, { buf_h });
        } else {
            std::vector<RadParam> gp = {
                RAD_RANGE("M", 1, rows), RAD_INT("N", 2 * F), RAD_INT("K", D),
                RAD_INT("n_expert", n_local), RAD_INT("top_k", top_k),
                RAD_STR("dtype", rate[0]), RAD_STR("codebook", cb[0]),
                RAD_INT("N_odd", 2 * F), RAD_INT("K_odd", D), RAD_INT("h_rot", 1),
                RAD_INT("a_rot", 0)
            };
            if (swiglu_limit > 0.0) gp.push_back(RAD_F64("limit", swiglu_limit));
            if (glu && *glu) gp.push_back(RAD_STR("glu", glu));
            op_gu = rad::arch::rw(
                b, rad_decl_op(b, KTQI_OP_MOE_GU, gp.data(), (int)gp.size(),
                               tab.data(), (int)tab.size()),
                { buf_in, buf_sorted, buf_eoff }, { buf_h });
        }

        tables(false);
        std::vector<RadParam> dp = {
            RAD_RANGE("M", 1, rows), RAD_INT("N", D), RAD_INT("K", F),
            RAD_INT("n_expert", n_local), RAD_INT("top_k", top_k),
            RAD_STR("dtype", rate[1]), RAD_STR("codebook", cb[1]),
            RAD_INT("N_odd", D), RAD_INT("K_odd", F), RAD_INT("h_rot", 1)
        };
        op_dn = rad::arch::rw(
            b, rad_decl_op(b, KTQI_OP_MOE_DN, dp.data(), (int)dp.size(),
                           tab.data(), (int)tab.size()),
            { buf_h, buf_sorted, buf_eoff }, { buf_edn });
        if (!op_gu || !op_dn) return RAD_E_INVAL;

        if (glu && *glu) {
            rad_note(b, "layer %d: KTQ experts %s k%s / down k%s (%s), %lld a rank (%s), %s",
                     l, ungated ? "up" : "gate_up", rate[0], rate[1], cb[0], (long long)n_local,
                     shard_w ? "width-sharded" : "whole", glu);
        } else {
            rad_note(b, "layer %d: KTQ experts %s k%s / down k%s (%s), %lld a rank, swiglu limit %g",
                     l, ungated ? "up" : "gate_up", rate[0], rate[1], cb[0], (long long)n_local,
                     swiglu_limit);
        }
        return RAD_OK;
    }

    void issue(RadCtx* c, rad_op op_h, int op, int64_t n_local, int64_t top_k, int64_t rows,
               RadOperand in, rad_buf buf_sorted, rad_buf buf_eoff, RadOperand out) const {
        const KtqiMoePos* pos = ktqi_moe_positions(op);
        if (!pos) return;
        const KtqiMoePos& at = *pos;
        static const int slot_gu[5] = { KTQI_MP_RECORD, KTQI_MP_SUH, KTQI_MP_SUH1,
                                        KTQI_MP_SVH, KTQI_MP_DN_SUH };
        static const int slot_up[4] = { KTQI_MP_RECORD, KTQI_MP_SUH,
                                        KTQI_MP_SVH, KTQI_MP_DN_SUH };
        static const int slot_dn[3] = { KTQI_MP_RECORD, KTQI_MP_SUH, KTQI_MP_SVH };
        const bool gate_up = op == KTQI_MOE_GATE_UP;
        const bool is_up = op == KTQI_MOE_UP;
        const int n_tabs = gate_up ? 5 : is_up ? 4 : 3;
        const int* slots = gate_up ? slot_gu : is_up ? slot_up : slot_dn;
        const int64_t half = n_local / 2;
        RadOperand opd[KTQI_GU_N_OPD];
        static_assert((int)KTQI_GU_N_OPD >= (int)KTQI_UP_N_OPD &&
                      (int)KTQI_GU_N_OPD >= (int)KTQI_DN_N_OPD,
                      "opd buffer must hold every MoE KTQI op");
        for (RadOperand& o : opd) o = RAD_NONE;
        opd[at.x] = in;
        opd[at.sorted] = rad::arch::brows(buf_sorted, rows * top_k);
        opd[at.offset] = rad::arch::brows(buf_eoff, n_local + 1);
        opd[at.y] = out;
        for (int q = 0; q < 2; ++q) {
            for (int t = 0; t < n_tabs; ++t) {
                const std::vector<rad_weight>& run =
                    (gate_up || is_up) ? (t < n_tabs - 1 ? gu[t] : dn[1]) : dn[t];
                opd[at.plane[q][slots[t]]] = RAD_WTAB(run[(size_t)(q * half)], half);
            }
        }
        rad_issue(c, op_h, opd, at.n_opd, rows);
    }
};

}  // namespace rad::ktq

#endif  // KTQI_MOE_BANK_H
