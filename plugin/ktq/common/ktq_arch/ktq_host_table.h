/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 keptn42 */
/* ktq_host_table.h -- shared host-table declaration and issue helper (Issue #326).
 *
 * Supports three unsharded model-level host-table encodings alongside stock BF16 / E4M3 tables:
 *   1. Planes (`embed_lookup_planes`): affine int8/u8/i4/u4 codes + per-row (`block=1x*` where
 *      `block[1] == 0`) or per-group `bf16`/`f32` scale + optional unsigned LUT plane.
 *   2. Packed (`embed_lookup_packed`): self-contained `ktq_hpack` canonical Huffman packed table
 *      (576-byte header, uint64 row offsets, contiguous bitstream, optional scale plane).
 *   3. EBlock (`embed_lookup_eblock`): lossless `ktq_eblock` BF16 table in fixed-size blocks
 *      (blocks, 256-byte header, exception vectors).
 *
 * Every plane is declared as a model-level weight (`grp_model()`, `RAD_SHARD_NONE`) read only by
 * the table's own op into a `RAD_DOMAIN_HOST` output buffer, so the Radiance planner reads the
 * table in place in the mapped container (`Tier::Mapped` / `Site::Host`) with zero VRAM. The
 * engine's --ngram-placement moves `embed_lookup_q` and `embed_lookup_planes` tables only.
 */
#ifndef KTQ_HOST_TABLE_H
#define KTQ_HOST_TABLE_H

#include <arch/rad_arch.h>
#include <rad_plugin.h>
#include "ktq_eblock.h"
#include "ktq_hpack.h"

#include <cstdlib>
#include <cstring>
#include <vector>

namespace rad {
namespace ktq {

inline const char* eblock_placement_normalize(const char* v) {
    if (!v || !*v || std::strcmp(v, "auto") == 0) return nullptr;
    if (std::strcmp(v, "ram") == 0) return "ram";
    if (std::strcmp(v, "vram") == 0) return "vram";
    if (std::strcmp(v, "disk") == 0) return "disk";
    return nullptr;
}

inline const char* eblock_placement_from(const RadModelMeta* meta) {
    if (const char* r = eblock_placement_normalize(std::getenv("RADIANCE_KTQ_EBLOCK_PLACEMENT")))
        return r;
    if (meta) {
        if (meta->options && meta->n_options > 0) {
            for (const char* k : { "engram-placement", RAD_OPTION_PARAM_PREFIX "engram-placement" }) {
                if (const char* r = eblock_placement_normalize(
                        rad_param_gets(meta->options, meta->n_options, k, nullptr)))
                    return r;
            }
        }
        for (const char* k : { RAD_OPTION_PARAM_PREFIX "engram-placement", "engram-placement" }) {
            if (const char* r = eblock_placement_normalize(rad_meta_gets(meta, k, nullptr)))
                return r;
        }
    }
    return "disk";
}

inline const char* eblock_placement_env() {
    return eblock_placement_from(nullptr);
}

struct KtqHostTable {
    enum class Kind {
        None   = 0,
        Planes = 1,
        Packed = 2,
        EBlock = 3,
    };

    Kind       kind         = Kind::None;
    int64_t    rows         = 0;
    int64_t    width        = 0;
    int64_t    group        = 0;
    int64_t    stream_cap   = 0;
    int64_t    exc_cap      = 0;
    uint32_t   codes_dtype  = 0;
    uint32_t   scale_dtype  = 0;
    uint32_t   lut_dtype    = 0;
    int64_t    lut_ext0     = 0;
    int64_t    lut_ext1     = 0;
    bool       has_scale    = false;
    bool       global_scale = false;
    bool       has_lut      = false;
    const char* eblock_site = "disk"; /* "disk" (host mmap), "ram" (pinned zero-copy), "vram" */

    /* Planes: w0=codes, w1=scale, w2=table(opt)
     * Packed: w0=header, w1=offsets, w2=stream, w3=scale(opt)
     * EBlock: w0=codes, w1=header, w2=exc */
    rad_weight w0 = 0;
    rad_weight w1 = 0;
    rad_weight w2 = 0;
    rad_weight w3 = 0;

    bool active() const { return kind != Kind::None; }
    bool is_planes() const { return kind == Kind::Planes; }
    bool is_packed() const { return kind == Kind::Packed; }
    bool is_eblock() const { return kind == Kind::EBlock; }
    bool eblock_device() const {
        return is_eblock() && eblock_site &&
               (std::strcmp(eblock_site, "ram") == 0 || std::strcmp(eblock_site, "vram") == 0 ||
                std::strcmp(eblock_site, "device") == 0);
    }
    /* The rows are the checkpoint's BF16 values, bit for bit. */
    bool lossless_bf16() const { return is_eblock() || (is_packed() && !has_scale); }

    const char* op_name() const {
        if (kind == Kind::Planes) return "embed_lookup_planes";
        if (kind == Kind::Packed) return "embed_lookup_packed";
        if (kind == Kind::EBlock) return "embed_lookup_eblock";
        return "none";
    }

    const char* form() const {
        if (kind == Kind::Planes) return "planes (embed_lookup_planes)";
        if (kind == Kind::Packed) return "ktq_hpack (embed_lookup_packed)";
        if (kind == Kind::EBlock) return "ktq_eblock (embed_lookup_eblock)";
        return "none";
    }

    static bool probe(const RadEncoding& te, int64_t n_rows, int64_t n_cols,
                      KtqHostTable* out = nullptr, const RadModelMeta* meta = nullptr) {
        if (n_rows <= 0 || n_cols <= 0) return false;
        KtqHostTable t{};
        t.rows = n_rows;
        t.width = n_cols;

        if (ktq_hpack_encoding_is(&te)) {
            int64_t enc_cols = 0, scap = 0, sc_bc = 0;
            int has_sc = 0, gsc = 0;
            uint32_t sdt = 0;
            if (ktq_hpack_encoding_read(&te, &enc_cols, &scap, &has_sc, &sdt, &sc_bc, &gsc) != RAD_OK)
                return false;
            if (enc_cols != n_cols || scap <= 0) return false;
            if (has_sc) {
                if (sdt != RAD_BF16 && sdt != RAD_F32) return false;
                if (!gsc) {
                    const int64_t grp = (sc_bc == 0) ? n_cols : sc_bc;
                    if (grp <= 0 || (n_cols % grp) != 0) return false;
                    t.group = grp;
                }
            }
            t.kind = Kind::Packed;
            t.stream_cap = scap;
            t.has_scale = has_sc != 0;
            t.global_scale = gsc != 0;
            t.scale_dtype = sdt;
            if (out) *out = t;
            return true;
        }

        if (ktq_eblock_encoding_is(&te)) {
            int64_t enc_cols = 0;
            if (ktq_eblock_encoding_read(&te, &enc_cols, &t.exc_cap) != RAD_OK ||
                enc_cols != n_cols)
                return false;
            t.kind = Kind::EBlock;
            t.codes_dtype = RAD_U11;
            t.eblock_site = eblock_placement_from(meta);
            if (out) *out = t;
            return true;
        }

        if (rad_enc_is(&te, "affine") && !te.transform[0]) {
            const RadEncPlane* cp = rad_enc_plane(&te, "codes");
            const RadEncPlane* sp = rad_enc_plane(&te, "scale");
            const RadEncPlane* tp = rad_enc_plane(&te, "table");
            if (!cp || !sp) return false;
            if (te.n_planes != 2 + (tp ? 1 : 0)) return false;
            if (cp->dtype != RAD_I8 && cp->dtype != RAD_U8 &&
                cp->dtype != RAD_I4 && cp->dtype != RAD_U4)
                return false;
            if (cp->block[0] != 1 || cp->block[1] != 1) return false;
            if (sp->dtype != RAD_BF16 && sp->dtype != RAD_F32) return false;
            if (sp->block[0] != 1 || sp->block[1] < 0) return false;
            const int64_t grp = (sp->block[1] == 0) ? n_cols : sp->block[1];
            if (grp <= 0 || (n_cols % grp) != 0) return false;
            if (tp) {
                if (cp->dtype == RAD_I8 || cp->dtype == RAD_I4) return false;
                const int64_t need = (int64_t)1 << rad_dtype_bits(cp->dtype);
                if (tp->extent[0] <= 0 || tp->extent[1] <= 0 ||
                    tp->extent[0] * tp->extent[1] < need)
                    return false;
                t.has_lut = true;
                t.lut_dtype = tp->dtype;
                t.lut_ext0 = tp->extent[0];
                t.lut_ext1 = tp->extent[1];
            }
            t.kind = Kind::Planes;
            t.group = grp;
            t.codes_dtype = cp->dtype;
            t.has_scale = true;
            t.scale_dtype = sp->dtype;
            if (out) *out = t;
            return true;
        }
        return false;
    }

    int declare_weights(RadBuilder* b, rad::arch::Names& nm, const char* src, const char* stem,
                        int64_t n_rows, int64_t n_cols, const RadEncoding& te,
                        bool primary_name_is_src = false, const RadModelMeta* meta = nullptr) {
        if (!probe(te, n_rows, n_cols, this, meta)) return RAD_E_DTYPE;
        using namespace rad::arch;
        if (kind == Kind::Planes) {
            w0 = primary_name_is_src
                     ? decl_view(b, src, nullptr, "codes", codes_dtype, { rows, width },
                                 RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model())
                     : decl_view(b, nm.f("%s.codes", stem), src, "codes", codes_dtype,
                                 { rows, width }, RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
            w1 = decl_view(b, nm.f("%s.scale", stem), src, "scale", scale_dtype,
                           { rows, width / group }, RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
            w2 = has_lut ? decl_view(b, nm.f("%s.table", stem), src, "table", lut_dtype,
                                     { lut_ext0, lut_ext1 }, RAD_ACCESS_PER_TOKEN,
                                     RAD_SHARD_NONE, grp_model())
                         : 0;
            w3 = 0;
            return (w0 && w1 && (!has_lut || w2)) ? RAD_OK : RAD_E_INVAL;
        }
        if (kind == Kind::EBlock) {
            const bool ram_pin = eblock_site && std::strcmp(eblock_site, "ram") == 0;
            const int acc_bulk = ram_pin ? RAD_ACCESS_PER_REQUEST : RAD_ACCESS_VOCAB;
            const int acc_hdr  = ram_pin ? RAD_ACCESS_PER_REQUEST : RAD_ACCESS_PER_TOKEN;
            w0 = primary_name_is_src
                     ? decl_view(b, src, nullptr, "codes", codes_dtype, { rows, width },
                                 acc_bulk, RAD_SHARD_NONE, grp_model())
                     : decl_view(b, nm.f("%s.codes", stem), src, "codes", codes_dtype,
                                 { rows, width }, acc_bulk, RAD_SHARD_NONE, grp_model());
            w1 = decl_view(b, nm.f("%s.header", stem), src, "header", RAD_U8,
                           { 1, KTQ_EBLOCK_HEADER_BYTES }, acc_hdr, RAD_SHARD_NONE,
                           grp_model());
            w2 = decl_view(b, nm.f("%s.exc", stem), src, "exc", RAD_U8, { exc_cap, width + 4 },
                           acc_bulk, RAD_SHARD_NONE, grp_model());
            w3 = 0;
            return (w0 && w1 && w2) ? RAD_OK : RAD_E_INVAL;
        }
        w0 = decl_view(b, nm.f("%s.header", stem), src, "header", RAD_U8,
                       { 1, KTQ_HPACK_HEADER_BYTES }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                       grp_model());
        w1 = decl_view(b, nm.f("%s.offsets", stem), src, "codes", RAD_I64, { rows, 1 },
                       RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
        w2 = decl_view(b, nm.f("%s.stream", stem), src, "stream", RAD_U8, { 1, stream_cap },
                       RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
        if (has_scale) {
            if (global_scale) {
                w3 = decl_view(b, nm.f("%s.scale", stem), src, "scale", scale_dtype, { 1, 1 },
                               RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
            } else {
                w3 = decl_view(b, nm.f("%s.scale", stem), src, "scale", scale_dtype,
                               { rows, width / group }, RAD_ACCESS_VOCAB, RAD_SHARD_NONE,
                               grp_model());
            }
        } else {
            w3 = 0;
        }
        return (w0 && w1 && w2 && (!has_scale || w3)) ? RAD_OK : RAD_E_INVAL;
    }

    /* `in_ahead`: the buffer of the ids a later step will look up, which only EBlock reads. */
    rad_op declare_op(RadBuilder* b, int64_t max_rows, const char* dtype, double mult,
                      rad_buf in_ids, rad_buf out_host, rad_buf in_ahead = 0) const {
        if (!active() || max_rows <= 0 || !out_host) return 0;
        if (kind == Kind::EBlock && mult != 1.0) return 0;   /* lossless rows, no scale */
        using namespace rad::arch;
        std::vector<RadParam> ps;
        ps.push_back(RAD_RANGE("M", 1, max_rows));
        ps.push_back(RAD_INT("n_embd", width));
        ps.push_back(RAD_INT("n_vocab", rows));
        if (kind == Kind::Planes) {
            ps.push_back(RAD_INT("group", group));
            ps.push_back(RAD_STR("dtype", dtype));
            if (mult != 1.0) ps.push_back(RAD_F64("mult", mult));
            const rad_weight wt[3] = { w0, w1, w2 };
            const rad_op raw = rad_decl_op(b, "embed_lookup_planes", ps.data(), (int)ps.size(), wt,
                                           w2 ? 3 : 2);
            return in_ids ? rw(b, raw, { in_ids }, { out_host }) : rw(b, raw, {}, { out_host });
        }
        if (kind == Kind::EBlock) {
            ps.push_back(RAD_STR("dtype", dtype));
            if (eblock_device()) ps.push_back(RAD_STR("site", eblock_site));
            const rad_weight wt[3] = { w0, w1, w2 };
            const rad_op raw = rad_decl_op(b, "embed_lookup_eblock", ps.data(), (int)ps.size(), wt, 3);
            if (in_ids && in_ahead && !eblock_device()) return rw(b, raw, { in_ids, in_ahead }, { out_host });
            return in_ids ? rw(b, raw, { in_ids }, { out_host }) : rw(b, raw, {}, { out_host });
        }
        if (has_scale && !global_scale && group > 0) ps.push_back(RAD_INT("group", group));
        if (mult != 1.0) ps.push_back(RAD_F64("mult", mult));
        ps.push_back(RAD_STR("dtype", dtype));
        const rad_weight wt[4] = { w0, w1, w2, w3 };
        const rad_op raw = rad_decl_op(b, "embed_lookup_packed", ps.data(), (int)ps.size(), wt,
                                       w3 ? 4 : 3);
        return in_ids ? rw(b, raw, { in_ids }, { out_host }) : rw(b, raw, {}, { out_host });
    }

    void issue(RadCtx* c, rad_op op, int64_t n_rows, const RadOperand& ids_opd,
               const RadOperand& out_opd, const RadOperand& ahead_opd = RAD_NONE) const {
        if (kind == Kind::EBlock) {
            RAD_ISSUE_N(c, op, n_rows, ids_opd, RAD_W(w0), RAD_W(w1), RAD_W(w2), out_opd,
                        eblock_device() ? RAD_NONE : ahead_opd);
        } else if (kind == Kind::Planes) {
            RAD_ISSUE_N(c, op, n_rows, ids_opd, RAD_W(w0), RAD_W(w1),
                        w2 ? RAD_W(w2) : RAD_NONE, out_opd);
        } else if (kind == Kind::Packed) {
            RAD_ISSUE_N(c, op, n_rows, ids_opd, RAD_W(w0), RAD_W(w1), RAD_W(w2),
                        w3 ? RAD_W(w3) : RAD_NONE, out_opd);
        }
    }
};

}  /* namespace ktq */
}  /* namespace rad */

#endif /* KTQ_HOST_TABLE_H */
