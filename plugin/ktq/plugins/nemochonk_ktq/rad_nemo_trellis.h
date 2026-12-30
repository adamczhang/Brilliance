// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* rad_nemo_trellis.h: W8hForm::Trellis alignment helpers and NemoLinKTQ dual-path linear
 * wrapper (serving ktqi cub/mad via ktqi_dense + KtqNtPrep, or LinearQ i8a8h/fp8/bf16/trellis).
 *
 * libr4d IQR gemm_nt_q requires:
 *   - K divisible by 256 (narrow tile K step)
 *   - N divisible by lcm(128, tcq_run) (tiled prefill N tile and trellis run alignment)
 *   - scale group == 128
 * Unaligned projections (for example Flash TP4 gdp_out K=640 or sharded fc2 K=384) stay on
 * standard rotated int8 group=128 or ktqi 128-aligned tiles. */
#ifndef RAD_NEMO_TRELLIS_H
#define RAD_NEMO_TRELLIS_H

#include <arch/rad_linear.h>
#include "ktq_dense_op.h"
#include "ktqi_encoding.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>

namespace rad {
namespace arch {

inline bool linear_is_trellis(const RadEncoding& enc) {
    return linear_w8h_form(enc) == W8hForm::Trellis;
}

inline int64_t linear_trellis_run(const RadEncoding& enc) {
    if (!linear_is_trellis(enc)) return 1;
    const RadEncPlane* tp = rad_enc_plane(&enc, "trellis");
    return (tp && tp->block[0] > 0) ? tp->block[0] : 1;
}

inline int64_t linear_w8h_row_align(const RadEncoding& enc) {
    if (!linear_is_trellis(enc)) return 16;
    const int64_t run = linear_trellis_run(enc);
    int64_t a = RAD_SCALE_GROUP;
    if (run > 1) {
        int64_t x = a, y = run;
        while (y != 0) {
            const int64_t t = x % y;
            x = y;
            y = t;
        }
        a = (a / x) * run;
    }
    return a;
}

inline int64_t linear_w8h_col_align(const RadEncoding& enc) {
    if (linear_is_trellis(enc)) return 256;
    if (linear_is_w8(enc) || linear_is_w8h(enc) || linear_is_wnh(enc))
        return linear_w8h_group(enc);
    return 1;
}

inline int check_trellis_align(RadBuilder* b, const char* wn, int64_t N, int64_t K,
                               std::initializer_list<int64_t> row_parts = {}) {
    RadEncoding enc{};
    if (!weight_enc(b, wn, &enc) || !linear_is_trellis(enc)) return RAD_OK;
    const int64_t ra = linear_w8h_row_align(enc);
    const int64_t ca = linear_w8h_col_align(enc);
    if ((N % ra) != 0 || (K % ca) != 0) {
        fprintf(stderr,
                "radiance: nemochonk_ktq: trellis weight '%s' is %lldx%lld per rank; "
                "requires N %% %lld == 0 and K %% %lld == 0 (keep unaligned projections on "
                "i8 g=128)\n",
                wn, (long long)N, (long long)K, (long long)ra, (long long)ca);
        return RAD_E_UNSUPPORTED;
    }
    for (int64_t p : row_parts) {
        if ((p % ra) != 0) {
            fprintf(stderr,
                    "radiance: nemochonk_ktq: trellis weight '%s' row part %lld is not a "
                    "multiple of %lld\n",
                    wn, (long long)p, (long long)ra);
            return RAD_E_UNSUPPORTED;
        }
    }
    return RAD_OK;
}

/* Dual-path linear projection for nemochonk_ktq:
 *   - When `<base>.weight` is encoded as `ktqi` (or legacy `exl3i`), declares KTQ planes
 *     (`record`, `suh`, `svh`, optional `suh.1`), `KtqAq` (`i8g128`/`fp8g128`/`f16`/`a8g128`),
 *     fallback `KtqNtPrep`, and `ktqi_dense` (`cub` K4.5..K8.0 and `mad` K0.125..K8.0).
 *   - Otherwise falls back 1:1 to `LinearQ` (`i8a8h`, `IQ8R`, `W8hForm::Trellis`, `fp8`, `bf16`). */
struct NemoLinKTQ : LinearQ {
    rad::ktq::KtqDenseWeight ktq_w{};
    rad::ktq::KtqAq          aq{};
    rad::ktq::KtqAqBuf*      aq_buf = nullptr;
    rad::ktq::KtqNtPrep      nt_prep{};
    rad::ktq::KtqNtPrepBuf*  nt_prep_buf = nullptr;
    bool                     is_ktqi = false;
    bool                     expect_span_parts = false;
    int                      ktq_n_parts = 0;
    int64_t                  ktq_parts[RAD_MAX_ROW_PARTS] = { 0 };
    int64_t                  ktq_er = 0;

    int probe(RadBuilder* b, Names& nm, const Geom& g, const char* base,
              std::initializer_list<const char*> src) {
        if (src.size() == 0) return RAD_E_INVAL;
        const char* wn = nm.f("%s.weight", base);
        if (!mapped && !stored) {
            RAD_ARCH_TRY(map_linear(b, wn, src));
            mapped = true;
        }
        const char* sw = stored ? stored : wn;
        RadEncoding enc{};
        const bool known = weight_enc(b, sw, &enc);
        if (known && ktqi_encoding_is(&enc)) {
            is_ktqi = true;
            probed_i8 = false;
            probed_g8 = RAD_SCALE_GROUP;
            bf16 = false;
            i8 = false;
            i8_rot = false;
            iqr = false;
            reads_x = true;
            return RAD_OK;
        }
        is_ktqi = false;
        const bool plain = known && rad_enc_is(&enc, "plain") && enc.n_planes == 1 &&
                           enc.plane[0].dtype == RAD_BF16;
        probed_i8 = known && (linear_is_w8(enc) || linear_is_w8h(enc) || linear_is_wnh(enc));
        probed_g8 = known ? linear_w8h_group(enc) : (int64_t)RAD_SCALE_GROUP;
        const bool blocks = known && ggml_type_of(enc);
        reads_x = g.w_bf16 || plain || probed_i8 || blocks ||
                  (known && (linear_is_w4(enc) || linear_is_row_i8(enc)));
        return RAD_OK;
    }

    int declare_ktqi_uneven_parts(RadBuilder* b, const char* wn, const RadEncoding& enc,
                                  int64_t n_out, int64_t n_in, RadWeightGroup grp,
                                  std::initializer_list<int64_t> row_parts) {
        int m = 0, cb = 0, stacked = 0, r16 = 0;
        int64_t er = 0, ec = 0;
        if (ktqi_encoding_read_r16(&enc, &m, &cb, &stacked, &er, &ec, &r16) != RAD_OK) {
            fprintf(stderr, "radiance: nemochonk_ktq: '%s' has an unsupported ktqi encoding\n", wn);
            return RAD_E_FORMAT;
        }
        if (r16) {
            fprintf(stderr, "radiance: nemochonk_ktq: '%s' is R16 and cannot take row span_parts\n",
                    wn);
            return RAD_E_UNSUPPORTED;
        }
        if (ec != n_in || (n_out % 128) != 0 || (n_in % 128) != 0) {
            fprintf(stderr, "radiance: nemochonk_ktq: '%s' [%lld, %lld] declared as [%lld, %lld] "
                            "(requires 128-aligned local extents and matching K)\n",
                    wn, (long long)er, (long long)ec, (long long)n_out, (long long)n_in);
            return RAD_E_SHAPE;
        }
        ktq_n_parts = 0;
        int64_t psum = 0;
        for (int64_t p : row_parts) {
            if (ktq_n_parts >= RAD_MAX_ROW_PARTS || p <= 0 || (p % 128) != 0) return RAD_E_SHAPE;
            ktq_parts[ktq_n_parts++] = p;
            psum += p;
        }
        if (ktq_n_parts < 2 || psum != n_out) return RAD_E_SHAPE;
        ktq_er = er;

        ktq_w = rad::ktq::KtqDenseWeight{};
        ktq_w.is_ktq = true;
        ktq_w.is_ktqi = true;
        ktq_w.rows = n_out;
        ktq_w.r16 = 0;
        ktqi_rate_str(m, ktq_w.rate);
        ktq_w.bits = m;
        ktq_w.codebook = cb;
        ktq_w.cb_name = ktqi_codebook_name(cb);
        if (rad::ktq::ktq_act_of(wn, ktq_w.act) != RAD_OK) return RAD_E_FORMAT;
        if (!rad::ktq::ktq_grid_cb(cb) && !rad::ktq::ktq_act_is_twopass_prefill_str(ktq_w.act)) {
            std::snprintf(ktq_w.act, sizeof ktq_w.act, "f16");
        }

        auto fmt_plane = [&](char* dst, size_t cap, const char* suf) -> bool {
            const int n = std::snprintf(dst, cap, "%s.%s", wn, suf);
            return n > 0 && (size_t)n < cap;
        };
        char wname[256];

        RadWeightDecl dc{};
        dc.source = wn;
        dc.planes = "record";
        dc.dtype = RAD_U32;
        dc.rank = 2;
        dc.shape[0] = n_out / 16;
        dc.shape[1] = ktqi_row_words(n_in, m);
        dc.access = access;
        dc.shard = RAD_SHARD_ROW;
        dc.group = grp;
        dc.n_row_parts = ktq_n_parts;
        for (int i = 0; i < ktq_n_parts; ++i) dc.row_parts[i] = ktq_parts[i] / 16;
        if (!fmt_plane(wname, sizeof wname, "record")) return RAD_E_INVAL;
        ktq_w.w_codes = rad_decl_weight(b, wname, &dc);
        ktq_w.codes_bytes = (n_out / 16) * ktqi_row_words(n_in, m) * 4;

        RadWeightDecl dsuh{};
        dsuh.source = wn;
        dsuh.planes = "suh";
        dsuh.dtype = RAD_F16;
        dsuh.rank = 2;
        dsuh.shape[0] = 1;
        dsuh.shape[1] = n_in;
        dsuh.access = access;
        dsuh.shard = RAD_SHARD_NONE;
        dsuh.group = grp;
        if (!fmt_plane(wname, sizeof wname, "suh")) return RAD_E_INVAL;
        ktq_w.w_suh = rad_decl_weight(b, wname, &dsuh);

        RadWeightDecl dsvh{};
        dsvh.source = wn;
        dsvh.planes = "svh";
        dsvh.dtype = RAD_F16;
        dsvh.rank = 2;
        dsvh.shape[0] = n_out;
        dsvh.shape[1] = 1;
        dsvh.access = access;
        dsvh.shard = RAD_SHARD_ROW;
        dsvh.group = grp;
        dsvh.n_row_parts = ktq_n_parts;
        for (int i = 0; i < ktq_n_parts; ++i) dsvh.row_parts[i] = ktq_parts[i];
        if (!fmt_plane(wname, sizeof wname, "svh")) return RAD_E_INVAL;
        ktq_w.w_svh = rad_decl_weight(b, wname, &dsvh);

        if (stacked) {
            RadWeightDecl dsuh1{};
            dsuh1.source = wn;
            dsuh1.planes = "suh.1";
            dsuh1.dtype = RAD_F16;
            dsuh1.rank = 2;
            dsuh1.shape[0] = 1;
            dsuh1.shape[1] = n_in;
            dsuh1.access = access;
            dsuh1.shard = RAD_SHARD_NONE;
            dsuh1.group = grp;
            if (!fmt_plane(wname, sizeof wname, "suh1")) return RAD_E_INVAL;
            ktq_w.w_suh1 = rad_decl_weight(b, wname, &dsuh1);
        }

        if (!ktq_w.w_codes || !ktq_w.w_suh || !ktq_w.w_svh || (stacked && !ktq_w.w_suh1))
            return RAD_E_INVAL;
        return RAD_OK;
    }

    int declare(RadBuilder* b, Names& nm, const Geom& g, const char* base,
                int64_t n_out, int64_t n_in, int shard, RadWeightGroup grp,
                std::initializer_list<const char*> src,
                const ActQ& a, rad_buf y, int64_t max_rows = 0,
                std::initializer_list<int64_t> row_parts = {},
                int64_t span_lo = 0, int64_t span_hi = 0,
                int64_t span_total = 0) {
        if (n_out <= 0 || n_in <= 0 || src.size() == 0) return RAD_E_INVAL;
        const char* wn = nm.f("%s.weight", base);
        if (!mapped && !stored) {
            RAD_ARCH_TRY(map_linear(b, wn, src));
            mapped = true;
        }
        const char* sw = stored ? stored : wn;
        RadEncoding enc{};
        if (weight_enc(b, sw, &enc) && ktqi_encoding_is(&enc)) {
            if (stored || !y) return RAD_E_INVAL;
            if (!a.x) {
                fprintf(stderr, "radiance: nemochonk_ktq: '%s' is a ktqi weight and its input has "
                                "no bf16 plane\n", wn);
                return RAD_E_DTYPE;
            }
            if (a_full_k > 0) return RAD_E_UNSUPPORTED;
            bf16 = false;
            i8 = false;
            i8_rot = false;
            iqr = false;
            w4 = false;
            row_i8 = false;
            ggml = nullptr;
            op = 0;
            op2 = 0;
            op_q = 0;
            w = 0;
            ws = 0;
            ktq_w = rad::ktq::KtqDenseWeight{};
            aq = rad::ktq::KtqAq{};
            nt_prep = rad::ktq::KtqNtPrep{};
            ktq_n_parts = 0;
            ktq_er = 0;
            N = n_out;
            K = n_in;
            is_ktqi = true;
            probed_i8 = false;
            reads_x = true;

            if (expect_span_parts && g.world > 1 && shard == RAD_SHARD_ROW &&
                row_parts.size() >= 2) {
                RAD_ARCH_TRY(declare_ktqi_uneven_parts(b, wn, enc, n_out, n_in, grp, row_parts));
            } else {
                int64_t parts[RAD_MAX_ROW_PARTS] = { 0 };
                int np = 0;
                for (int64_t p : row_parts) {
                    if (np >= RAD_MAX_ROW_PARTS) return RAD_E_INVAL;
                    parts[np++] = p;
                }
                RAD_ARCH_TRY(rad::ktq::decl_ktq_weight_span(
                    b, wn, n_out, n_in, shard, grp, np, np > 0 ? parts : nullptr,
                    &ktq_w, g.world, span_lo, span_hi, span_total));
            }

            const int64_t hi = max_rows > 0 ? max_rows : g.max_tok;
            if (aq_buf) {
                RAD_ARCH_TRY(aq.declare(b, hi, K, "none", 0.0, 0.0, g.act_dtype,
                                        { &ktq_w }, aq_buf, a.x, 0, 0, 0));
            }
            if (nt_prep_buf) {
                RAD_ARCH_TRY(nt_prep.declare(b, hi, K, g.act_dtype, { &ktq_w }, nt_prep_buf, a.x,
                                             aq.any() ? &aq : nullptr));
            }
            op = rad::ktq::decl_ktq_proj(b, hi, N, K, g.dtype, ktq_w, a.x, y,
                                         aq.any() ? &aq : nullptr, 0,
                                         nt_prep.op ? &nt_prep : nullptr);
            w = ktq_w.w_codes;
            return op ? RAD_OK : RAD_E_INVAL;
        }

        is_ktqi = false;
        ktq_w = rad::ktq::KtqDenseWeight{};
        aq = rad::ktq::KtqAq{};
        nt_prep = rad::ktq::KtqNtPrep{};
        return LinearQ::declare(b, nm, g, base, n_out, n_in, shard, grp, src, a, y, max_rows,
                                row_parts, span_lo, span_hi);
    }

    int span_parts(RadBuilder* b, const int64_t* lo, const int64_t* hi, const int64_t* total,
                   int n) const {
        if (!is_ktqi) return LinearQ::span_parts(b, lo, hi, total, n);
        if (!b || !lo || !hi || !total || n < 2 || n > RAD_MAX_ROW_PARTS || n != ktq_n_parts)
            return RAD_E_INVAL;
        int64_t lo16[RAD_MAX_ROW_PARTS] = { 0 };
        int64_t hi16[RAD_MAX_ROW_PARTS] = { 0 };
        int64_t tot16[RAD_MAX_ROW_PARTS] = { 0 };
        int64_t tot_sum = 0;
        for (int i = 0; i < n; ++i) {
            if (lo[i] < 0 || hi[i] <= lo[i] || hi[i] > total[i]) return RAD_E_INVAL;
            if ((hi[i] - lo[i]) != ktq_parts[i]) return RAD_E_SHAPE;
            if ((lo[i] % 128) != 0 || (hi[i] % 128) != 0 || (total[i] % 128) != 0)
                return RAD_E_SHAPE;
            tot_sum += total[i];
            lo16[i] = lo[i] / 16;
            hi16[i] = hi[i] / 16;
            tot16[i] = total[i] / 16;
        }
        if (ktq_er > 0 && tot_sum != ktq_er) return RAD_E_SHAPE;
        RAD_ARCH_TRY(rad_weight_shard_span_parts(b, ktq_w.w_codes, lo16, hi16, tot16, n));
        RAD_ARCH_TRY(rad_weight_shard_span_parts(b, ktq_w.w_svh, lo, hi, total, n));
        return RAD_OK;
    }

    void step(RadCtx* c, const ActQ& a, rad_buf y, int64_t T, int64_t r0 = 0,
              int64_t rows = 0, int64_t y0 = -1, bool codes_ready = false) const {
        if (!is_ktqi) {
            LinearQ::step(c, a, y, T, r0, rows, y0, codes_ready);
            return;
        }
        const int64_t n = rows > 0 ? rows : (T - r0);
        if (n <= 0) return;
        if (r0 == 0 && n == T && y0 < 0) {
            const rad::ktq::KtqAq* aqp = aq.issue(c, T);
            const rad::ktq::KtqNtPrep* p = aqp ? nullptr : nt_prep.issue(c, T);
            rad::ktq::issue_ktq_proj(c, op, T, ktq_w, a.x, y, aqp, p);
        } else {
            const rad::ktq::KtqAq* aqp = aq.issue_rows(c, r0, n);
            const rad::ktq::KtqNtPrep* p = aqp ? nullptr : nt_prep.issue_rows(c, r0, n);
            rad::ktq::issue_ktq_proj_rows(c, op, n, r0, ktq_w, a.x, K, y, N, aqp, y0, p);
        }
    }
};

}  // namespace arch
}  // namespace rad

#endif  /* RAD_NEMO_TRELLIS_H */
