#ifndef KTQ_DENSE_OP_H
#define KTQ_DENSE_OP_H

#include "ktqi_encoding.h"
#include "ktq_act.h"
#include "ktqi_abi.h"   /* AQ: ktqi_actq's operands, KTQI_AQ_* */
#include "ktqi_rerank.h"
#include "ktq_kernel_opts.h"   /* the model's kernel options (int8_verify) */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <climits>
#include <algorithm>
#include <initializer_list>
#include <rad_abi.h>
#include <rad_builder.h>
#include <vector>

namespace rad::ktq {

/* The dense op for KTQ weights (include/ktqi_encoding.h: any rate in 1/8 steps, mad), served by the
 * ktqi kernel library (include/ktqi_abi.h). */
constexpr const char* kKtqiDenseOp = KTQI_OP_NT;

/* Context tag printed in stderr diagnostics; set per declare via KtqActScope. */
inline const char*& ktq_log_tag() { static thread_local const char* tag = "ktq"; return tag; }

/* Holds declared weight handles for a KTQ linear projection. */
struct KtqDenseWeight {
    rad_weight w_codes = 0;   /* ktqi: the record plane */
    rad_weight w_suh = 0;
    rad_weight w_svh = 0;
    rad_weight w_suh1 = 0;    /* optional, present when stacked */

    /* BF16 fallback if unquantized */
    rad_weight w_bf16 = 0;

    bool is_ktq = false;      /* a ktqi (or legacy exl3i) trellis weight with suh / svh, served by the dense op */
    bool is_ktqi = false;     /* the op is ktqi_dense (== is_ktq: ktqi is the only trellis scheme served) */
    int  r16 = 0;             /* ktqi: the rows are stored in R16 order (the head) */
    bool replicated = false;  /* ktqi, R16 at world > 1: an R16 head's rows are permuted in stored form, so a rank's
                               * vocab slice is not a slice of the record; the weight serves whole on every rank
                               * (the engine's whole-vocab logits layout, read from rank 0) */
    char rate[16] = "";       /* ktqi: the rate's canonical text */
    int bits = 4;
    int codebook = KTQI_CB_MAD;
    const char* cb_name = "mad";
    char act[KTQ_ACT_STR] = "f16";   /* the activation mode (ktq_act.h), from the container's metadata */

    /* The primary weight handle read from memory during decode, for prefetch_beside. */
    rad_weight pf_weight() const { return is_ktq ? w_codes : w_bf16; }
};

/* The container metadata the weights' activation modes are read from (ktq_act.h keys), set for the length of one
 * declare by KtqActScope: the block helpers declare weights without the model metadata in hand. */
inline const RadModelMeta*& ktq_act_meta() { static thread_local const RadModelMeta* m = nullptr; return m; }
struct KtqActScope {
    const RadModelMeta* prev_meta = nullptr;
    const char* prev_tag = nullptr;
    explicit KtqActScope(const RadModelMeta* m, const char* tag = "ktq")
        : prev_meta(ktq_act_meta()), prev_tag(ktq_log_tag()) {
        ktq_act_meta() = m;
        ktq_log_tag() = tag ? tag : "ktq";
    }
    ~KtqActScope() {
        ktq_act_meta() = prev_meta;
        ktq_log_tag() = prev_tag;
    }
    KtqActScope(const KtqActScope&) = delete;
    KtqActScope& operator=(const KtqActScope&) = delete;
};

/* The mode of weight `name`: its key's value ("ktq.act.<name>", or legacy "exl3.act.<name>" until r0.9.0, issue #71),
 * "f16" when absent. RAD_E_FORMAT for a value ktq_act.h does not parse (never read as f16: the weight was chosen for
 * some mode). */
inline int ktq_act_of(const char* name, char* out) {
    char key[320];
    KtqAct a{};
    std::snprintf(out, KTQ_ACT_STR, "f16");
    const RadModelMeta* m = ktq_act_meta();
    if (!m || ktq_act_key(name, key, sizeof key) != 0) return RAD_OK;
    const char* v = rad_meta_gets(m, key, nullptr);
    if (!v) {
        char legacy_key[320];
        if (ktq_act_legacy_key(name, legacy_key, sizeof legacy_key) == 0) {
            v = rad_meta_gets(m, legacy_key, nullptr);
            if (v) {
                std::snprintf(key, sizeof key, "%s", legacy_key);
                static int warned_legacy_act = 0;
                if (__atomic_exchange_n(&warned_legacy_act, 1, __ATOMIC_RELAXED) == 0) {
                    std::fprintf(stderr,
                                 "radiance: %s: note: reading legacy 'exl3.act.*' activation metadata "
                                 "(compatibility alias; will be removed in r0.9.0)\n",
                                 ktq_log_tag());
                }
            }
        }
    }
    if (!v) return RAD_OK;
    if (ktq_act_parse(v, &a) != 0) {
        std::fprintf(stderr, "radiance: %s: '%s' = '%s': not an activation mode (f16, a8t, a8g<N>)\n",
                     ktq_log_tag(), key, v);
        return RAD_E_FORMAT;
    }
    ktq_act_str(&a, out);
    return RAD_OK;
}

/* A shared-input group (attention q / k / v, GDN qkv / z; gate_up is one weight) runs one activation mode: the
 * mix writes one mode for the group, and a container whose metadata gives its members different
 * modes is refused here, by name, instead of serving a mode mix no search priced. */
inline int ktq_act_same(const char* group, int layer, std::initializer_list<const KtqDenseWeight*> ws) {
    const KtqDenseWeight* first = nullptr;
    for (const KtqDenseWeight* w : ws) {
        if (!first) { first = w; continue; }
        if (std::strcmp(first->act, w->act) != 0) {
            std::fprintf(stderr, "radiance: %s: blk.%d %s: one activation mode a shared-input group, got '%s' and '%s'\n",
                         ktq_log_tag(), layer, group, first->act, w->act);
            return RAD_E_FORMAT;
        }
    }
    return RAD_OK;
}

/* Helper to declare weight planes for ktqi (record / suh / svh; accepts legacy exl3i containers until r0.9.0) or
 * fallback to BF16. `world` is the serve's tensor parallelism: a sharded ktqi weight's planes are this rank's slice
 * of the container's (record rows /16, svh rows, suh K along the weight's shard; the core cuts a single-plane
 * declaration in the plane's own elements at load), so `rows` / `cols` are the rank's extents and the container's are
 * `rows * world` / `cols * world` down the sharded dimension. When `span_total > 0`, the rank reads [span_lo, span_hi)
 * of `span_total` rows (RAD_SHARD_ROW, leaving `w_suh` unspanned) or columns (RAD_SHARD_COL, slicing `w_codes` and
 * `w_suh`/`w_suh1` and leaving `w_svh` unspanned). An R16 weight (the head's row order) cannot be cut that way: at
 * world > 1 it serves whole on every rank (out->replicated) with the container's extents. */
inline int decl_ktq_weight_span(RadBuilder* b, const char* name, int64_t rows, int64_t cols,
                                int shard, RadWeightGroup grp, int n_parts, const int64_t* parts,
                                KtqDenseWeight* out, int world = 1,
                                int64_t span_lo = 0, int64_t span_hi = 0, int64_t span_total = 0) {
    if (!b || !name || !out || rows <= 0 || cols <= 0 || world < 1 || span_total < 0 ||
        n_parts < 0 || n_parts > RAD_MAX_ROW_PARTS || (n_parts > 0 && !parts))
        return RAD_E_INVAL;
    if (n_parts > 0 && span_total > INT64_MAX / n_parts)
        return RAD_E_INVAL;
    const bool spanned = span_total > 0;
    if (!spanned && shard == RAD_SHARD_ROW && rows > INT64_MAX / world)
        return RAD_E_INVAL;
    if (!spanned && shard == RAD_SHARD_COL && cols > INT64_MAX / world)
        return RAD_E_INVAL;
    if (spanned) {
        if (world == 1) return RAD_E_INVAL;
        if (shard != RAD_SHARD_ROW && shard != RAD_SHARD_COL) return RAD_E_INVAL;
        if (shard == RAD_SHARD_COL && n_parts > 0) return RAD_E_INVAL;
        if (span_lo < 0 || span_lo >= span_hi || span_hi > span_total) return RAD_E_INVAL;
        const int64_t span_w = span_hi - span_lo;
        if (shard == RAD_SHARD_ROW && n_parts > 0) {
            int64_t sum = 0;
            for (int i = 0; i < n_parts; ++i) {
                if (parts[i] != span_w || sum > INT64_MAX - parts[i]) return RAD_E_INVAL;
                sum += parts[i];
            }
            if (sum != rows) return RAD_E_INVAL;
        } else if (span_w != (shard == RAD_SHARD_ROW ? rows : cols)) {
            return RAD_E_INVAL;
        }
    }
    *out = KtqDenseWeight{};

    RadEncoding enc{};
    int64_t logical_shape[RAD_MAX_RANK] = {0};
    uint32_t rank = 0;
    int stacked = 0;

    auto apply_row_span = [&](rad_weight hw, int64_t div) -> int {
        if (n_parts >= 2) {
            int64_t lo[RAD_MAX_ROW_PARTS], hi[RAD_MAX_ROW_PARTS], tot[RAD_MAX_ROW_PARTS];
            for (int i = 0; i < n_parts; ++i) {
                lo[i]  = span_lo / div;
                hi[i]  = span_hi / div;
                tot[i] = span_total / div;
            }
            return rad_weight_shard_span_parts(b, hw, lo, hi, tot, n_parts) == RAD_OK
                       ? RAD_OK : RAD_E_SHAPE;
        }
        return rad_weight_shard_span(b, hw, span_lo / div, span_hi / div) == RAD_OK
                   ? RAD_OK : RAD_E_SHAPE;
    };

    /* The encoding is the container entry's: at convert time the recipe decides it, at load time
     * it is the entry itself. Querying the checkpoint's source name would answer bf16 (the
     * checkpoint's own) and fall every weight back to a gemm_nt. */
    int status = rad_weight_encoding(b, name, &enc, logical_shape, &rank);
    if (status == RAD_OK && ktqi_encoding_is(&enc)) {
        int m = 0, cb = 0, r16 = 0;
        int64_t er = 0, ec = 0;
        if (ktqi_encoding_read_r16(&enc, &m, &cb, &stacked, &er, &ec, &r16) != RAD_OK) {
            std::fprintf(stderr, "radiance: %s: '%s' is a ktqi weight with an encoding ktqi does not serve "
                                 "(mad, any rate in 1/8 steps): refused at load\n", ktq_log_tag(), name);
            return RAD_E_FORMAT;
        }
        if (r16 && spanned) {
            std::fprintf(stderr, "radiance: %s: '%s' is an R16 weight and does not take a row span\n",
                         ktq_log_tag(), name);
            return RAD_E_UNSUPPORTED;
        }
        out->r16 = r16;
        const int64_t erw = (spanned && shard == RAD_SHARD_ROW)
                                ? (n_parts > 0 ? span_total * n_parts : span_total)
                                : ((shard == RAD_SHARD_ROW) ? rows * world : rows);
        const int64_t ecw = (spanned && shard == RAD_SHARD_COL)
                                ? span_total : ((shard == RAD_SHARD_COL) ? cols * world : cols);
        if (er != erw || ec != ecw) {
            std::fprintf(stderr, "radiance: %s: '%s' is a ktqi weight [%lld, %lld] declared as [%lld, %lld] "
                                 "at %d rank(s): the record splits by row (and the scales follow it) only along the "
                                 "shard, and an R16 weight serves whole\n", ktq_log_tag(), name, (long long)er,
                         (long long)ec, (long long)rows, (long long)cols, world);
            return RAD_E_SHAPE;
        }
        if (r16 && world > 1) {   /* the R16 head: its stored rows are not the vocab's, so a rank's slice is not one */
            rows = er;
            cols = ec;
            shard = RAD_SHARD_NONE;
            out->replicated = true;
        }
        out->is_ktq = true;
        out->is_ktqi = true;
        ktqi_rate_str(m, out->rate);
        out->bits = m;   /* ktqi: 16 K */
        out->codebook = cb;
        out->cb_name = ktqi_codebook_name(cb);
        if (ktq_act_of(name, out->act) != RAD_OK) return RAD_E_FORMAT;

        /* ktqi_dense takes K and N in whole 128-feature blocks (the rank's extents at tp > 1) */
        if ((rows % 128 != 0) || (cols % 128 != 0)) {
            std::fprintf(stderr, "radiance: %s: '%s' is a ktqi weight of [%lld, %lld] on this rank: "
                                 "ktqi_dense takes rows and columns in multiples of 128\n", ktq_log_tag(), name,
                         (long long)rows, (long long)cols);
            return RAD_E_SHAPE;
        }
        if (spanned && shard == RAD_SHARD_ROW &&
            ((span_lo % 128 != 0) || (span_hi % 128 != 0) || (span_total % 128 != 0))) {
            std::fprintf(stderr, "radiance: %s: '%s' span [%lld, %lld) / %lld must align to 128-row blocks\n",
                         ktq_log_tag(), name, (long long)span_lo, (long long)span_hi, (long long)span_total);
            return RAD_E_SHAPE;
        }
        if (spanned && shard == RAD_SHARD_COL &&
            ((span_lo % 128 != 0) || ((span_hi - span_lo) % 128 != 0))) {
            std::fprintf(stderr, "radiance: %s: '%s' column span [%lld, %lld) must align to 128-col blocks\n",
                         ktq_log_tag(), name, (long long)span_lo, (long long)span_hi);
            return RAD_E_SHAPE;
        }

        auto fmt_plane = [&](char* dst, size_t cap, const char* suf) -> bool {
            const int n = std::snprintf(dst, cap, "%s.%s", name, suf);
            return n > 0 && (size_t)n < cap;
        };

        /* The record table: one row a 16 weight rows, (cols / 16) m / 2 words. `source` names the logical
         * weight these planes are a view OF -- the builder answers the weight's encoding from it (looking up
         * the 'name.record' view itself would find nothing and hand the hook a plain single-plane encoding it
         * cannot read); the encoding is the container entry's. */
        RadWeightDecl dc{};
        dc.source = name;
        dc.planes = "record";
        dc.dtype = RAD_U32;
        dc.rank = 2;
        dc.shape[0] = rows / 16;
        dc.shape[1] = ktqi_row_words(cols, m);
        dc.access = RAD_ACCESS_PER_TOKEN;
        dc.shard = shard;
        dc.group = grp;
        if (n_parts > 0 && parts) {
            dc.n_row_parts = n_parts;
            for (int i = 0; i < n_parts; ++i) {
                if (parts[i] % 128) return RAD_E_SHAPE;
                dc.row_parts[i] = parts[i] / 16;
            }
        }
        char wname[256];
        if (!fmt_plane(wname, sizeof wname, "record")) return RAD_E_INVAL;
        out->w_codes = rad_decl_weight(b, wname, &dc);

        /* 2. suh [1, K] */
        RadWeightDecl dsuh{};
        dsuh.source = name;
        dsuh.planes = "suh";
        dsuh.dtype = RAD_F16;
        dsuh.rank = 2;
        dsuh.shape[0] = 1;
        dsuh.shape[1] = cols;
        dsuh.access = RAD_ACCESS_PER_TOKEN;
        /* suh runs along K: a column-sharded weight's rank owns its K slice of it, a row-sharded one reads it whole */
        dsuh.shard = shard == RAD_SHARD_COL ? RAD_SHARD_COL : RAD_SHARD_NONE;
        dsuh.group = grp;
        if (!fmt_plane(wname, sizeof wname, "suh")) return RAD_E_INVAL;
        out->w_suh = rad_decl_weight(b, wname, &dsuh);

        /* 3. svh [N, 1] */
        RadWeightDecl dsvh{};
        dsvh.source = name;
        dsvh.planes = "svh";
        dsvh.dtype = RAD_F16;
        dsvh.rank = 2;
        dsvh.shape[0] = rows;
        dsvh.shape[1] = 1;
        dsvh.access = RAD_ACCESS_PER_TOKEN;
        /* svh runs along N: split with the rows, whole when the weight is split by columns */
        dsvh.shard = shard == RAD_SHARD_ROW ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        dsvh.group = grp;
        if (n_parts > 0 && parts && dsvh.shard == RAD_SHARD_ROW) {   /* svh's rows follow the codes' parts */
            dsvh.n_row_parts = n_parts;
            for (int i = 0; i < n_parts; ++i) dsvh.row_parts[i] = parts[i];
        }
        if (!fmt_plane(wname, sizeof wname, "svh")) return RAD_E_INVAL;
        out->w_svh = rad_decl_weight(b, wname, &dsvh);

        /* 4. optional suh1 [1, K] if stacked */
        if (stacked) {
            RadWeightDecl dsuh1{};
            dsuh1.source = name;
            dsuh1.planes = "suh.1";
            dsuh1.dtype = RAD_F16;
            dsuh1.rank = 2;
            dsuh1.shape[0] = 1;
            dsuh1.shape[1] = cols;
            dsuh1.access = RAD_ACCESS_PER_TOKEN;
            dsuh1.shard = shard == RAD_SHARD_COL ? RAD_SHARD_COL : RAD_SHARD_NONE;
            dsuh1.group = grp;
            if (!fmt_plane(wname, sizeof wname, "suh1")) return RAD_E_INVAL;
            out->w_suh1 = rad_decl_weight(b, wname, &dsuh1);
        }

        if (!out->w_codes || !out->w_suh || !out->w_svh || (stacked && !out->w_suh1))
            return RAD_E_INVAL;

        if (spanned && world > 1) {
            if (shard == RAD_SHARD_ROW) {
                RAD_ARCH_TRY(apply_row_span(out->w_codes, 16));
                RAD_ARCH_TRY(apply_row_span(out->w_svh, 1));
            } else {
                if (rad_weight_shard_span(b, out->w_codes, ktqi_row_words(span_lo, m),
                                          ktqi_row_words(span_hi, m)) != RAD_OK)
                    return RAD_E_SHAPE;
                if (rad_weight_shard_span(b, out->w_suh, span_lo, span_hi) != RAD_OK) return RAD_E_SHAPE;
                if (out->w_suh1 &&
                    rad_weight_shard_span(b, out->w_suh1, span_lo, span_hi) != RAD_OK)
                    return RAD_E_SHAPE;
            }
        }
    } else {
        out->is_ktq = false;
        if (n_parts > 0 && parts) {
            out->w_bf16 = rad::arch::decl_w_n(b, name, RAD_BF16, {rows, cols},
                                              RAD_ACCESS_PER_TOKEN, shard, grp, 0, parts, n_parts);
        } else {
            out->w_bf16 = rad::arch::decl_w(b, name, RAD_BF16, {rows, cols},
                                            RAD_ACCESS_PER_TOKEN, shard, grp);
        }
        if (!out->w_bf16) return RAD_E_INVAL;
        if (spanned && world > 1) {
            if (shard == RAD_SHARD_ROW && n_parts >= 2) {
                RAD_ARCH_TRY(apply_row_span(out->w_bf16, 1));
            } else if (rad_weight_shard_span(b, out->w_bf16, span_lo, span_hi) != RAD_OK) {
                return RAD_E_SHAPE;
            }
        }
    }
    return RAD_OK;
}

inline int decl_ktq_weight(RadBuilder* b, const char* name, int64_t rows, int64_t cols,
                           int shard, RadWeightGroup grp, int n_parts, const int64_t* parts,
                           KtqDenseWeight* out, int world = 1) {
    return decl_ktq_weight_span(b, name, rows, cols, shard, grp, n_parts, parts, out, world, 0, 0, 0);
}

/* ---- AQ (ktqi_abi.h version 3): the producer writes its consumers' int8 planes.
 * At a prefill step of KTQI_AQ_MIN_ROWS rows or more (the A8 path's threshold, KTQI_A8_MIN_ROWS in ktqi) a producer
 * whose consumers are all ktqi A8 weights (a8g128, mad: ktq_aq_weight) runs as ktqi_actq with its stage folded in
 * (pre rmsnorm / silu_mul / mul: the same bf16 values, ktqi_abi.h), writing each consumer's plane to the shared row
 * buffer `aq`; the consumers read their planes there instead of quantising the bf16 output themselves. Below the
 * threshold (decode) the producer and the consumers are issued as before -- except at KTQI_AQ_XB_ISSUE_ROWS (1) row
 * when every consumer is mad (version 4): the site's xb op writes the GEMV's rows (form xb) to its own small buffer.
 * The test pins aq_off and aq_xb_off (KtqTestPins) leave AQ out, or the decode band's alone. */

struct KtqTestPins {
    bool aq_off = false;      /* no AQ site: each consumer quantises the bf16 output itself */
    bool aq_xb_off = false;   /* no decode-band AQ site (form xb): each mad GEMV quantises its rows */
    bool rerank_off = false;  /* no ktqi_rerank: the drafter keeps the coarse head's scores */
    int  fuse_off = 0;        /* KTQ_FUSE_* bits (ktq_fuse.h): those step fusions are not declared */
};
inline KtqTestPins& ktq_test_pins() {
    static KtqTestPins p;
    return p;
}

inline bool ktq_aq_weight(const KtqDenseWeight& w) {
    /* R16 weights (lm_head) do not accept aq past T > 8 (nt.c); never attach KtqAq to them. */
    return w.is_ktqi && !w.r16 && w.codebook == KTQI_CB_MAD && std::strcmp(w.act, "a8g128") == 0;
}
inline bool ktq_aq_enabled() { return !ktq_test_pins().aq_off; }
/* The decode band's AQ (form xb, mad consumers). */
inline bool ktq_aq_xb_enabled() { return !ktq_test_pins().aq_xb_off; }
/* ktqi's A8 threshold (ktqi_abi.h); with the model's int8_verify option (ktq_kernel_opts.h) ktqi reads the int8 form
 * from KTQI_AQ_I8V_MIN_ROWS rows, so the sites issue from there -- the same option decl_ktq_proj gives every consumer */
inline int64_t ktq_aq_min_rows() {
    return ktq_kernel_opts().int8_verify ? KTQI_AQ_I8V_MIN_ROWS : KTQI_AQ_MIN_ROWS;
}

/* The row buffer every site shares (u8 [max_tok, width]), declared by the first site that turns on: a container AQ
 * serves nowhere (f16 weights) carries none. The decode band's (ktqi_abi.h version 4, form xb: the mad GEMV's
 * rows, at most KTQI_AQ_XB_MAX_ROWS) is its own small buffer, [rows_xb, width_xb], declared likewise. */
struct KtqAqBuf {
    const char* name = nullptr;
    int64_t     rows = 0, width = 0;
    rad_buf     buf = 0;
    const char* name_xb = nullptr;
    int64_t     rows_xb = 0, width_xb = 0;
    rad_buf     buf_xb = 0;
    rad_buf get(RadBuilder* b) {
        if (!buf && name && rows > 0 && width > 0) buf = rad::arch::decl_b(b, name, RAD_U8, { rows, width });
        return buf;
    }
    rad_buf get_xb(RadBuilder* b) {
        if (!buf_xb && name_xb && rows_xb > 0 && width_xb > 0) buf_xb = rad::arch::decl_b(b, name_xb, RAD_U8, { rows_xb, width_xb });
        return buf_xb;
    }
};

/* One producer site: ktqi_actq over x [T, K] (x2: mul's second factor; g: rmsnorm's gain; h: where the stage's bf16
 * value also goes, for a reader that is not a consumer) for consumers `ws` (a stacked weight takes two planes). */
struct KtqAq {
    rad_op  op = 0;   /* 0: AQ does not serve this site */
    rad_op  op_xb = 0;   /* the decode band's (form xb), when every consumer is mad: 0 off */
    rad_op  op_res = 0, op_xb_res = 0;   /* version 5 (declare_res): op / op_xb with the residual add x += res first */
    rad_buf aq = 0, aq_xb = 0, x = 0, x2 = 0, h = 0, res = 0;
    rad_weight g = 0;
    rad_weight s[KTQI_AQ_MAX_PLANES] = {};
    int     planes = 0;
    int64_t min_rows = 0;
    int64_t max_tok = 0, K = 0, x_width = 0;   /* declare's, for declare_res / issue_rows */
    double  eps = 0, wadd = 0;

    /* The plane consumer i's weight starts at (its aq_plane). */
    static int plane_of(std::initializer_list<const KtqDenseWeight*> ws, const KtqDenseWeight* w) {
        int p = 0;
        for (const KtqDenseWeight* v : ws) {
            if (v == w) return p;
            p += v->w_suh1 ? 2 : 1;
        }
        return -1;
    }

    /* Declares the site when every consumer is an AQ weight and the planes fit; else leaves op 0 (the caller declares
     * its consumers without aq). */
    int declare(RadBuilder* b, int64_t max_tok, int64_t K, const char* pre, double eps, double wadd, uint32_t act_dtype,
                std::initializer_list<const KtqDenseWeight*> ws, KtqAqBuf* ab, rad_buf x_buf, rad_buf x2_buf,
                rad_weight gain, rad_buf h_buf) {
        *this = KtqAq{};
        if (!b || !pre || !x_buf || max_tok <= 0 || K <= 0) return RAD_E_INVAL;
        const bool norm = std::strcmp(pre, "rmsnorm") == 0;
        if (norm && !gain) return RAD_E_INVAL;
        if (!ktq_aq_enabled() || !ab || act_dtype != RAD_BF16 || K % 128) return RAD_OK;
        if (!rad_op_declared(b, KTQI_OP_ACTQ)) return RAD_OK;   /* a ktqi from before version 3 */
        int n = 0;
        for (const KtqDenseWeight* w : ws) {
            if (!w || !ktq_aq_weight(*w)) return RAD_OK;
            if (n + (w->w_suh1 ? 2 : 1) > KTQI_AQ_MAX_PLANES) return RAD_OK;
            s[n++] = w->w_suh;
            if (w->w_suh1) s[n++] = w->w_suh1;
        }
        if (n == 0) return RAD_OK;
        if (ab->rows < max_tok || ab->width < ktqi_aq_row_bytes(K, n)) return RAD_E_INVAL;
        for (int i = n; i < KTQI_AQ_MAX_PLANES; ++i) s[i] = s[0];   /* weights fill their slots in order: s0 stands in */
        RadParam p[] = { RAD_RANGE("M", 1, max_tok), RAD_INT("K", K), RAD_INT("planes", n), RAD_STR("pre", pre),
                         RAD_F64("eps", eps), RAD_F64("wadd", wadd) };
        std::vector<rad_weight> wts(s, s + KTQI_AQ_MAX_PLANES);
        if (norm) wts.push_back(gain);
        rad_op o = rad_decl_op(b, KTQI_OP_ACTQ, p, norm ? 6 : 4, wts.data(), (int)wts.size());
        if (!o || !rad_op_resolved(b, o)) return RAD_OK;   /* no kernel: the site stays off */
        const rad_buf aq_buf = ab->get(b);
        if (!aq_buf) return RAD_E_INVAL;
        if (x2_buf && h_buf) rad::arch::rw(b, o, { x_buf, x2_buf }, { aq_buf, h_buf });
        else if (x2_buf)     rad::arch::rw(b, o, { x_buf, x2_buf }, { aq_buf });
        else if (h_buf)      rad::arch::rw(b, o, { x_buf }, { aq_buf, h_buf });
        else                 rad::arch::rw(b, o, { x_buf }, { aq_buf });
        op = o; aq = aq_buf; x = x_buf; x2 = x2_buf; h = h_buf; g = norm ? gain : 0; planes = n;
        min_rows = ktq_aq_min_rows();
        const bool pair_x = std::strcmp(pre, "silu_mul") == 0 || std::strcmp(pre, "gelu_mul") == 0;
        this->max_tok = max_tok; this->K = K; this->x_width = pair_x ? 2 * K : K;
        this->eps = eps; this->wadd = wadd;
        /* version 4: the decode band's rows in the mad GEMV's form, when every consumer is mad */
        bool all_mad = true;
        for (const KtqDenseWeight* w : ws) all_mad = all_mad && w->codebook == KTQI_CB_MAD;
        if (all_mad && ktq_aq_xb_enabled()) {
            const int64_t mx = std::min<int64_t>(max_tok, KTQI_AQ_XB_ISSUE_ROWS);
            RadParam px[] = { RAD_RANGE("M", 1, mx), RAD_INT("K", K), RAD_INT("planes", n), RAD_STR("pre", pre),
                              RAD_STR("form", "xb"), RAD_F64("eps", eps), RAD_F64("wadd", wadd) };
            rad_op ox = rad_decl_op(b, KTQI_OP_ACTQ, px, norm ? 7 : 5, wts.data(), (int)wts.size());
            if (ox && rad_op_resolved(b, ox) && ab->name_xb) {
                if (ab->rows_xb < mx || ab->width_xb < ktqi_aq_xb_row_bytes(K, n)) return RAD_E_INVAL;
                const rad_buf xb_buf = ab->get_xb(b);
                if (!xb_buf) return RAD_E_INVAL;
                if (x2_buf && h_buf) rad::arch::rw(b, ox, { x_buf, x2_buf }, { xb_buf, h_buf });
                else if (x2_buf)     rad::arch::rw(b, ox, { x_buf, x2_buf }, { xb_buf });
                else if (h_buf)      rad::arch::rw(b, ox, { x_buf }, { xb_buf, h_buf });
                else                 rad::arch::rw(b, ox, { x_buf }, { xb_buf });
                op_xb = ox; aq_xb = xb_buf;
            }
        }
        return RAD_OK;
    }

    /* Version 5, an rmsnorm site that is on: its forms (int8, and xb where op_xb is) with the residual add folded in --
     * x = bf16(x + res) written back to x, the norm of that (libr4d's add_rmsnorm; ktqi_abi.h res / xo). `res_buf`
     * the block output the previous block left unadded (ktq_fuse.h addnorm); h may be it. A form ktqi does not
     * serve stays 0 (the add is then issued alone before the site). */
    void declare_res(RadBuilder* b, rad_buf res_buf) {
        if (!op || !g || !res_buf) return;
        std::vector<rad_weight> wts(s, s + KTQI_AQ_MAX_PLANES);
        wts.push_back(g);
        for (int xb = 0; xb < 2; ++xb) {
            if (xb && !op_xb) continue;
            const int64_t mx = xb ? std::min<int64_t>(max_tok, KTQI_AQ_XB_ISSUE_ROWS) : max_tok;
            RadParam p[] = { RAD_RANGE("M", 1, mx), RAD_INT("K", K), RAD_INT("planes", planes), RAD_STR("pre", "rmsnorm"),
                             RAD_F64("eps", eps), RAD_F64("wadd", wadd), RAD_INT("res", 1), RAD_STR("form", "xb") };
            const rad_op o = rad_decl_op(b, KTQI_OP_ACTQ, p, xb ? 8 : 7, wts.data(), (int)wts.size());
            if (!o || !rad_op_resolved(b, o)) continue;
            const rad_buf out = xb ? aq_xb : aq;
            if (h) rad::arch::rw(b, o, { x, res_buf }, { out, h, x });
            else   rad::arch::rw(b, o, { x, res_buf }, { out, x });
            (xb ? op_xb_res : op_res) = o;
        }
        if (op_res || op_xb_res) res = res_buf;
    }

    /* This step's rows take the decode band's form (the xb site): below the A8 threshold, at most
     * KTQI_AQ_XB_ISSUE_ROWS rows (batch-1 decode: where every mad consumer takes the GEMV). */
    bool xb_at(int64_t T) const { return op_xb && T > 0 && T < min_rows && T <= KTQI_AQ_XB_ISSUE_ROWS; }
    /* This step's rows are the site's (issue() returns it): the decode band's or the A8 path's. A caller that would
     * fold the producer's stage into another op (ktq_fuse.h) asks here first. */
    bool takes(int64_t T) const { return T > 0 && (xb_at(T) || (op && T >= min_rows)); }
    /* ... and the form it takes has the residual add (declare_res) */
    bool res_at(int64_t T) const { return T > 0 && (xb_at(T) ? op_xb_res != 0 : op_res && op && T >= min_rows); }

    /* Issues the fused producer when this step takes it (T at the threshold or above) and returns the site for the
     * consumers' issue_ktq_proj; null: the caller issues the producer and the consumers as without AQ. `add`: with
     * the residual add folded in (the caller has checked res_at). */
    const KtqAq* issue(RadCtx* c, int64_t T, bool add = false) const {
        using rad::arch::brows;
        if (T <= 0) return nullptr;
        const bool xb = xb_at(T);
        if (!xb && (!op || T < min_rows)) return nullptr;
        const rad_op o = xb ? (add ? op_xb_res : op_xb) : (add ? op_res : op);
        if (!o || (add && !res)) return nullptr;
        const rad_buf out = xb ? aq_xb : aq;
        if (add)
            RAD_ISSUE_N(c, o, T, brows(x, T),
                        RAD_W(s[0]), RAD_W(s[1]), RAD_W(s[2]), RAD_W(s[3]), RAD_W(s[4]), RAD_W(s[5]),
                        brows(out, T), RAD_NONE, RAD_W(g), h ? brows(h, T) : RAD_NONE, brows(res, T), brows(x, T));
        else
            RAD_ISSUE_N(c, o, T, brows(x, T),
                        RAD_W(s[0]), RAD_W(s[1]), RAD_W(s[2]), RAD_W(s[3]), RAD_W(s[4]), RAD_W(s[5]),
                        brows(out, T), x2 ? brows(x2, T) : RAD_NONE, g ? RAD_W(g) : RAD_NONE,
                        h ? brows(h, T) : RAD_NONE);
        return this;
    }

    /* Issues the fused producer over rows [r0, r0 + n) of x into rows [0, n) of aq (for prefill
     * overlap slices executed sequentially on lane 0; never in the xb decode band). */
    const KtqAq* issue_rows(RadCtx* c, int64_t r0, int64_t n) const {
        using rad::arch::brows;
        using rad::arch::brow_slice;
        if (!op || n < min_rows) return nullptr;
        RAD_ISSUE_N(c, op, n, brow_slice(x, r0, n, x_width),
                    RAD_W(s[0]), RAD_W(s[1]), RAD_W(s[2]), RAD_W(s[3]), RAD_W(s[4]), RAD_W(s[5]),
                    brows(aq, n), x2 ? brow_slice(x2, r0, n, K) : RAD_NONE,
                    g ? RAD_W(g) : RAD_NONE, h ? brow_slice(h, r0, n, K) : RAD_NONE);
        return this;
    }
};

/* The shared row buffer's width: the widest site's row (ktqi_aq_row_bytes), in 16-byte steps. */
inline int64_t ktq_aq_row_width(std::initializer_list<std::pair<int64_t, int>> sites) {
    int64_t w = 0;
    for (const auto& s : sites) w = std::max<int64_t>(w, ktqi_aq_row_bytes(s.first, s.second));
    return (w + 15) / 16 * 16;
}
/* The decode band's (form xb): the widest site's ktqi_aq_xb_row_bytes (256-byte steps already). */
inline int64_t ktq_aq_xb_row_width(std::initializer_list<std::pair<int64_t, int>> sites) {
    int64_t w = 0;
    for (const auto& s : sites) w = std::max<int64_t>(w, ktqi_aq_xb_row_bytes(s.first, s.second));
    return w;
}

/* Helper to declare projection op: ktqi_dense (if ktqi) or gemm_nt (if BF16). aq (a site that is on, so every consumer
 * is an AQ weight): the op also reads the producer-quantised rows, its planes from aq_plane (ktqi_abi.h). */
inline rad_op decl_ktq_proj(RadBuilder* b, int64_t max_tok, int64_t N, int64_t K,
                            const char* default_dtype, const KtqDenseWeight& wt,
                            rad_buf in_act, rad_buf out_act,
                            const KtqAq* site = nullptr, int aq_plane = 0) {
    if (wt.is_ktq) {
        std::vector<rad_weight> wts = { wt.w_codes, wt.w_suh, wt.w_svh };
        if (wt.w_suh1) wts.push_back(wt.w_suh1);

        const bool aq = wt.is_ktqi && site && site->op;
        if (aq && (aq_plane < 0 || aq_plane + (wt.w_suh1 ? 1 : 0) >= site->planes)) return 0;
        RadParam params[] = {
            RAD_RANGE("M", 1, max_tok),
            RAD_INT("N", N),
            RAD_INT("K", K),
            RAD_STR("rate", wt.rate),
            RAD_STR("codebook", wt.cb_name),
            RAD_STR("act", wt.act),         /* ktqi_abi.h: every declaration, f16 included */
            RAD_INT("int8_verify", ktq_kernel_opts().int8_verify),   /* version 8: the model's kernel options */
            RAD_INT("aq_plane", aq_plane),
            RAD_INT("aq_planes", aq ? site->planes : 0)
        };
        rad_op op = rad_decl_op(b, kKtqiDenseOp, params, aq ? 9 : 7, wts.data(), (int)wts.size());
        if (!op) return 0;
        /* with aq the rows `a` names are the site's input (KtqAq::rows): read for its row count only */
        if (aq && site->aq_xb) return rad::arch::rw(b, op, { in_act, site->aq, site->aq_xb, site->x }, { out_act });
        if (aq) return rad::arch::rw(b, op, { in_act, site->aq, site->x }, { out_act });
        return rad::arch::rw(b, op, { in_act }, { out_act });
    } else {
        RadParam params[] = {
            RAD_RANGE("M", 1, max_tok),
            RAD_INT("N", N),
            RAD_INT("K", K),
            RAD_STR("dtype", default_dtype)
        };
        rad_op op = rad_decl_op(b, "gemm_nt", params, 4, &wt.w_bf16, 1);
        if (!op) return 0;
        return rad::arch::rw(b, op, { in_act }, { out_act });
    }
}

/* Helper to issue projection at step time. aq: the site quantised this step's rows (KtqAq::issue returned true), the op
 * reads its planes there, and `a` names the site's input (its rows; in_act the producer did not write); null: in_act. */
inline void issue_ktq_proj(RadCtx* c, rad_op op, int64_t T,
                           const KtqDenseWeight& wt, rad_buf in_act, rad_buf out_act, const KtqAq* aq = nullptr) {
    /* RAD_ISSUE_N: the band is T's (the logits run at n_out rows, not the step's n_tok) */
    if (wt.is_ktq && aq) {
        RAD_ISSUE_N(c, op, T, rad::arch::brows(aq->x, T),
                  RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh), wt.w_suh1 ? RAD_W(wt.w_suh1) : RAD_NONE,
                  rad::arch::brows(out_act, T), rad::arch::brows(aq->xb_at(T) ? aq->aq_xb : aq->aq, T));
    } else if (wt.is_ktq) {
        if (wt.w_suh1) {
            RAD_ISSUE_N(c, op, T, rad::arch::brows(in_act, T),
                      RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh), RAD_W(wt.w_suh1),
                      rad::arch::brows(out_act, T));
        } else {
            RAD_ISSUE_N(c, op, T, rad::arch::brows(in_act, T),
                      RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh), RAD_NONE,
                      rad::arch::brows(out_act, T));
        }
    } else {
        RAD_ISSUE_N(c, op, T, rad::arch::brows(in_act, T), RAD_W(wt.w_bf16), rad::arch::brows(out_act, T));
    }
}

/* Helper to issue projection over a row slice [r0, r0 + rows) for multi-pass blocks. */
inline void issue_ktq_proj_rows(RadCtx* c, rad_op op, int64_t rows, int64_t r0,
                                const KtqDenseWeight& wt, rad_buf in_act, int64_t in_w,
                                rad_buf out_act, int64_t out_w, const KtqAq* aq = nullptr) {
    using rad::arch::brow_slice;
    if (wt.is_ktq && aq) {
        const int64_t aw = aq->x_width > 0 ? aq->x_width : in_w;
        RAD_ISSUE_N(c, op, rows, brow_slice(aq->x, r0, rows, aw),
                    RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh),
                    wt.w_suh1 ? RAD_W(wt.w_suh1) : RAD_NONE,
                    brow_slice(out_act, r0, rows, out_w),
                    rad::arch::brows(aq->xb_at(rows) ? aq->aq_xb : aq->aq, rows));
    } else if (wt.is_ktq) {
        if (wt.w_suh1) {
            RAD_ISSUE_N(c, op, rows, brow_slice(in_act, r0, rows, in_w),
                        RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh), RAD_W(wt.w_suh1),
                        brow_slice(out_act, r0, rows, out_w));
        } else {
            RAD_ISSUE_N(c, op, rows, brow_slice(in_act, r0, rows, in_w),
                        RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh), RAD_NONE,
                        brow_slice(out_act, r0, rows, out_w));
        }
    } else {
        RAD_ISSUE_N(c, op, rows, brow_slice(in_act, r0, rows, in_w),
                    RAD_W(wt.w_bf16), brow_slice(out_act, r0, rows, out_w));
    }
}

/* Declare ktqi_rerank against a KTQ trunk head (natural or replicated R16) for DFlash2 candidate
 * rescoring. Returns the resolved op handle (0 if not applicable or unresolved) and fills
 * rr_w[0..2] with {w_codes, w_suh, w_svh}. */
inline rad_op decl_ktqi_rerank(RadBuilder* b, const KtqDenseWeight& head, const rad::arch::Geom& g,
                               int64_t sr, int64_t rerank_r, bool dh_shard, rad_weight rr_w[3]) {
    if (!head.is_ktqi || (!dh_shard && g.world > 1) || !rad_op_declared(b, KTQI_OP_RERANK))
        return 0;
    if (ktq_test_pins().rerank_off) return 0;
    const rad_weight hw[3] = { head.w_codes, head.w_suh, head.w_svh };
    RadParam rp[7] = {
        RAD_RANGE("M", 1, sr),
        RAD_INT("R", rerank_r),
        RAD_INT("N", head.replicated ? g.n_vocab_all : g.n_vocab),
        RAD_INT("K", g.n_embd),
        RAD_STR("rate", head.rate),
        RAD_STR("codebook", head.cb_name),
        RAD_INT("vocab_off", head.replicated ? 0 : g.vocab_off),
    };
    const rad_op o = rad_decl_op(b, KTQI_OP_RERANK, rp, dh_shard ? 7 : 6, hw, 3);
    if (!o || !rad_op_resolved(b, o)) return 0;
    if (rr_w) {
        for (int i = 0; i < 3; ++i) rr_w[i] = hw[i];
    }
    return o;
}

} /* namespace rad::ktq */

#endif /* KTQ_DENSE_OP_H */
