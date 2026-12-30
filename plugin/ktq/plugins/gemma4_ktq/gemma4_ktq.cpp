// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance arch/gemma4_bf16 (v2.9.0), modified for KTQ.
/* gemma4_ktq.cpp -- Gemma 4 and MedGemma 2 dense and MoE KTQ architecture plugin (Plugin ABI 53).
 *
 * Extends stock arch/gemma4_bf16/gemma4_bf16.cpp with KTQ trellis trunk linears (G4Linear),
 * per-tensor rotated int8 (i8a8h), quantized and host token tables (G4TokTable), sandwich AQ,
 * FV-A3 last-layer prefill elision, and KTQ routed experts (Gemma4Moe). At tensor parallelism
 * above 1, each rank declares its even share (or replicated KV head span via decl_ktq_weight_span)
 * and refuses uneven row shares by name.
 *
 * Routed checkpoints (Gemma 4 26B-A4B and MedGemma 2 26B-A4B) use Gemma4Moe. They keep the dense
 * KTQ arm and run routed experts through moe_ktq_gate_up (gelu_tanh) and moe_ktq_down /
 * moe_ktq_down_gather under width-sharded TP or expert parallelism, with norm_add_norm,
 * join_add_scale, residual junctions, and SideOps overlap.
 *
 * Keep this copy in step with upstream arch/gemma4_bf16/gemma4_bf16.cpp on ABI updates.
 */
#include <arch/rad_arch.h>
#include <arch/rad_block_gemma4_audio.h>
#include "rad_block_gemma4_unified.h"
#include <arch/rad_block_gemma4_vision.h>
#include <arch/rad_gemma4_chat.h>
#include <arch/rad_gemma4_common.h>
#include <arch/rad_block_dflash1.h>
#include "rad_block_dflash2_ktq.h"
#include <arch/rad_block_hc.h>
#include "ktq_dense_op.h"     /* common/ktq_arch: dense KTQ projection helpers */
#include "ktq_host_table.h"   /* common/ktq_arch: int8 per-row and ktq_hpack host tables */
#include "ktq_kernel_opts.h"  /* common/ktq_arch: per-model kernel options (int8_verify) */
#include "ktqi_moe_abi.h"     /* common/ktqimport: routed-expert ops contract (moe_ktq_*) */
#include "ktqi_moe_bank.h"  /* common/ktq_arch: shared KTQ routed expert bank */

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace gemma4_ktq {

using namespace rad::arch;
using rad::ktq::Dflash2;
using rad::ktq::experts_whole_env;

/* Residual junctions as one op each. A w4a8 block opens with rmsnorm -> quant_act_i8 and closes
 * with rmsnorm (post) -> add -> [scale], so between two blocks the stream runs five single-row
 * dispatches: the previous post-norm, the add, the layer scalar, this block's norm and its
 * quantiser. libr4d's `rmsnorm_quant_i8` is that chain in one byte-identical dispatch, and q, k and
 * v read one quantised pair instead of three. `qkv_norm_rope` does the same for the attention
 * prologue's five ops, `gelu_mul_quant_i8` for down's input, and at two ranks
 * `ar_rmsnorm_quant_i8` also folds in the all-reduce before each junction. A kernel set without an
 * op keeps that op's chain.
 *
 * The linears on quant_act_i8g's grid (i8a8, a4 and its five-bit form) take the `_i8g` twins of the
 * three: the same junctions with a scale per (row, 128) instead of per row. An a4 linear reads no
 * int8 pair up to its decode band (G4Linear::kA4Split rows) but an f16 copy of the bf16 norm output
 * (`cast`, then w4a16_asym or w5a16), so there its junction also writes that norm output where the
 * unfused norm would, into the linear's input row, and the cast and the skinny GEMM run as before. */

/* A linear's weight is its checkpoint's `X.weight`. Google's CT-INT4 (QAT) release ships
 * `X.weight_packed` and `X.weight_scale`, which the checkpoint reader imports as `X.weight`
 * (core/format/checkpoint.h), so one name map serves both releases. */

/* The two attention classes share the residual stream and the FFN (arch/rad_gemma4_common.h
 * defines ClassGeom, g4_parse_types, and g4_schedule). */

/* ---- one linear, plain bf16 or w4a8. The recipe quantises GEMM weights to int4 codes with an
 * f16 scale per [1 x 128]; a weight no rule matches stays bf16. The weight's encoding picks the
 * op: `gemm_nt` for plain bf16, `gemm_nt_q` at w4a8 for codes + scale. w4a8 reads an int8
 * activation and an f32 per-row scale, written by a quant_act_i8 declared here over the bf16
 * activation, in the GEMM's fragment byte order. Not quant_act_i8g (row-major, per-(row, group)
 * scale; i8a8's producer), and not w4a16, whose row expects an f16 activation and does not check
 * the operand dtype, so bf16 bits would be misread as f16. The name map is made before the weight
 * is queried (Builder::finish() needs the map entry before the declaration). */
struct G4Linear {
    rad_weight w = 0, ws = 0;   /* the codes + scale (w4a8), or the single bf16 weight */
    rad_op     op = 0, op_q = 0;   /* the quantised GEMM and, for w4a8, its activation quantiser */
    rad_buf    q8 = 0, s8 = 0;     /* the int8 pair (i8 codes + f32 row scale) the quantiser writes */
    int64_t    N = 0, K = 0;
    bool       quant = false;   /* true: w4a8 / w8a8 over a per-row int8 activation */
    /* true: i8a8 as arch/gemma3's G3Linear: int8 codes with a bf16 scale per [1 x 128] (libquant
     * `codes=i8 group=128 scale=bf16`) over quant_act_i8g, an activation scale per (row, 128).
     * Gemma 4 E4B's activations carry a few channels 40-200 times the row's median (the down
     * projection's input most), and one int8 scale a row spends its codes on them. Its junctions
     * are the `_i8g` twins (see "Residual junctions" above). */
    bool       i8g = false;
    /* true: asymmetric int4 as arch/gemma3's G3Linear: u4 codes, a u8 zero point and an f16 scale
     * per [1 x 128] (libquant `codes=u4 zero=u8 group=128 scale=f16`), gemm_nt_q at w4a8i8_asym
     * over the same per-(row, 128) int8 activation as i8g. */
    bool       a4 = false;
    /* true with a4: the same grid at five bits, u5 codes and a zero point 0..31 (libquant
     * `codes=u5 zero=u8 group=128 scale=f16`), ParoQuant int5's grid with no rotation. Read by
     * w5a8i8 and w5a16 where a4 reads w4a8i8_asym and w4a16_asym, over the same activations. */
    bool       w5 = false;
    /* true: stock rotated int8 / IQR (i8a8h via linear_is_w8h: I8/IQ8R, Signed, Zero, Table,
     * Grid, and Trellis under fwht128), served per tensor beside ktqi weights via
     * had_quant_act_i8g + gemm_nt_q("i8a8h"). */
    bool       i8h = false;
    int64_t    i8h_group = RAD_SCALE_GROUP;
    bool       grouped() const { return i8g || a4; }
    /* reads an int8 pair a junction can write, at either grid */
    bool       pair() const { return quant || grouped(); }
    /* the pair's scales a row: one, or one per scale group */
    int64_t    scale_w() const { return i8h ? K / i8h_group : grouped() ? K / RAD_SCALE_GROUP : 1; }
    rad_buf    in = 0;            /* the bf16 input row `a` given at declare */
    /* a4 at decode heights, as LinearQ's w4 (rad_linear.h): up to kA4Split rows the bf16 input is
     * cast to f16 (`a16`) for w4a16_asym's skinny kernel; w4a8i8_asym has only a prefill kernel,
     * which at one row does 16 times the matrix work and reads its weight a quarter as fast. */
    static constexpr int64_t kA4Split = 64;
    int64_t    a4_split = 0;      /* rows up to which op_dec serves; 0: no decode band */
    rad_buf    a16 = 0;
    rad_op     op_a16 = 0, op_dec = 0;
    /* Reads another linear's int8 pair. q, k and v quantise the same norm output on the same
     * per-row grid, so with `in_from` set at declare this linear reads that linear's pair and
     * declares no quantiser of its own: one dispatch instead of three. */
    bool       shared_in = false;
    /* true: a KTQ trellis weight (ktqi, ktq_dense_op.h). One dense KTQ op reads the bf16
     * input row and applies the weight's activation mode (the container's, per weight) itself, so
     * there is no int8 pair: pair() stays false, and a junction into this linear writes the bf16
     * norm row `in` (G4Junction). Above one rank, a ktqi weight holds this rank's share. */
    bool       ktq = false;
    /* true: every rank holds this weight whole (a KV head replicated on every rank, e.g. Gemma 4 12B's
     * one global KV head at tensor parallelism 2 or 4). A ktqi weight then serves whole on every rank:
     * its rows are not a share the loader can cut. Only the ktqi path reads it. */
    bool       whole_rows = false;
    rad::ktq::KtqDenseWeight xw{};

    int  declare(RadBuilder* b, Names& nm, const Geom& g, const char* base,
                 std::initializer_list<const char*> src,
                 int64_t n_out, int64_t n_in, int shard, RadWeightGroup grp,
                 rad_buf a, rad_buf y,
                 std::initializer_list<int64_t> row_parts = {},
                 const G4Linear* in_from = nullptr,
                 bool defer_ktq_proj = false,
                 int64_t span_lo = 0, int64_t span_hi = 0, int64_t span_total = 0);
    /* Declare the deferred KTQ projection op once a shared KtqAq / KtqNtPrep site exists. */
    int  finalize_ktq_proj(RadBuilder* b, const Geom& g, rad_buf a, rad_buf y,
                            const rad::ktq::KtqAq* site = nullptr, int aq_plane = 0,
                            const rad::ktq::KtqNtPrep* prep = nullptr);
    void step(RadCtx* c, rad_buf a, rad_buf y, int64_t T,
              const rad::ktq::KtqAq* aq = nullptr,
              const rad::ktq::KtqNtPrep* prep = nullptr,
              bool i8h_ready = false) const;
    /* the GEMM alone, for a caller that wrote the int8 pair itself (a fused norm + quantiser); an
     * a4 linear's decode band reads the bf16 input row instead, which that caller then wrote */
    void gemm(RadCtx* c, rad_buf y, int64_t T,
              const rad::ktq::KtqAq* aq = nullptr,
              const rad::ktq::KtqNtPrep* prep = nullptr,
              bool i8h_ready = false) const;
    /* The same two over rows [r0, r0 + n) of the step: a slice of the prefill overlap. The
     * quantiser and the GEMM are a row at a time above their bands, so a slice's rows are the
     * whole step's (see "the prefill overlap" below). */
    void step_rows(RadCtx* c, rad_buf a, rad_buf y, int64_t r0, int64_t n,
                   const rad::ktq::KtqAq* aq = nullptr, int64_t out_r0 = -1,
                   const rad::ktq::KtqNtPrep* prep = nullptr,
                   bool i8h_ready = false) const;
    void gemm_rows(RadCtx* c, rad_buf y, int64_t r0, int64_t n,
                   const rad::ktq::KtqAq* aq = nullptr, int64_t out_r0 = -1,
                   const rad::ktq::KtqNtPrep* prep = nullptr,
                   bool i8h_ready = false) const;
    /* The dense KTQ op over rows [r0, r0 + n) of `a`: issue_ktq_proj's operand order
     * (ktq_dense_op.h) over this rank's slices of the prefill overlap. */
    void ktq_rows(RadCtx* c, rad_buf a, rad_buf y, int64_t r0, int64_t n,
                   const rad::ktq::KtqAq* aq = nullptr, int64_t out_r0 = -1,
                   const rad::ktq::KtqNtPrep* prep = nullptr) const;
    /* The primary weight handle read from memory during decode, for prefetch_beside. */
    rad_weight pf_weight() const { return ktq ? xw.w_codes : w; }
    bool pf_cached(bool plain_cub, bool plain_mad) const {
        if (!ktq) return w != 0;
        if (!xw.is_ktqi) return false;
        return xw.codebook == KTQI_CB_CUB ? plain_cub : plain_mad;
    }
    int64_t pf_bytes(int64_t ktq_cap, int64_t plain_cap) const {
        return ktq ? std::min<int64_t>(xw.codes_bytes, ktq_cap) : plain_cap;
    }
    /* This rank's rows of each row part where they are not an even share (a replicated KV head),
     * on the weight and on its scale plane: every grid here keeps one scale row a weight row. */
    int  span_parts(RadBuilder* b, const int64_t* lo, const int64_t* hi, const int64_t* total,
                    int n) const {
        for (rad_weight x : { w, ws }) {
            if (!x) continue;
            RAD_ARCH_TRY(n == 1 ? rad_weight_shard_span(b, x, lo[0], hi[0])
                                : rad_weight_shard_span_parts(b, x, lo, hi, total, n));
        }
        return RAD_OK;
    }
};

/* A weight on the w4a8 / w8a8 grid: i4 or i8 codes with an f16 scale per [1 x 128], the encoding
 * gemm_nt_q reads against quant_act_i8's pair. */
static bool g4_grid_w4(const RadEncoding& enc) {
    const RadEncPlane* sc = rad_enc_plane(&enc, "scale");
    const uint32_t cdt = enc.n_planes > 0 ? enc.plane[0].dtype : 0;
    return rad_enc_is(&enc, "affine") && enc.n_planes == 2 && !enc.transform[0] &&
           (cdt == RAD_I4 || cdt == RAD_I8) && enc.plane[0].block[1] == 1 &&
           sc && sc->dtype == RAD_F16 && sc->block[0] == 1 && sc->block[1] == 128;
}

/* Declare views and span checks for W8hForm encodings outside ktq_i8_encoding() (Signed, Zero,
 * Table, Grid), matching common/ktq_arch/ktq_dense_op.h's decl_ktq_weight_span() for I8/Trellis. */
static int g4_decl_w8h_weight_span(RadBuilder* b, const char* name, const RadEncoding& enc,
                                   int64_t rows, int64_t cols, int shard, RadWeightGroup grp,
                                   int n_parts, const int64_t* parts, rad::ktq::KtqDenseWeight* out,
                                   int world, int64_t span_lo, int64_t span_hi,
                                   int64_t span_total) {
    if (!b || !name || !out || rows <= 0 || cols <= 0 || world < 1 || span_total < 0 ||
        n_parts < 0 || n_parts > RAD_MAX_ROW_PARTS || (n_parts > 0 && !parts))
        return RAD_E_INVAL;
    if (n_parts > 0 && span_total > INT64_MAX / n_parts) return RAD_E_INVAL;
    const bool spanned = span_total > 0;
    if (!spanned && shard == RAD_SHARD_ROW && rows > INT64_MAX / world) return RAD_E_INVAL;
    if (!spanned && shard == RAD_SHARD_COL && cols > INT64_MAX / world) return RAD_E_INVAL;
    if (spanned) {
        if (world == 1 || (shard != RAD_SHARD_ROW && shard != RAD_SHARD_COL)) return RAD_E_INVAL;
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
    *out = rad::ktq::KtqDenseWeight{};

    RadEncoding probed{};
    int64_t logical_shape[RAD_MAX_RANK] = {0};
    uint32_t rank = 0;
    const int status = rad_weight_encoding(b, name, &probed, logical_shape, &rank);
    if (status != RAD_OK) return status;
    const int64_t erw = (spanned && shard == RAD_SHARD_ROW)
                            ? (n_parts > 0 ? span_total * n_parts : span_total)
                            : ((shard == RAD_SHARD_ROW) ? rows * world : rows);
    const int64_t ecw = (spanned && shard == RAD_SHARD_COL)
                            ? span_total : ((shard == RAD_SHARD_COL) ? cols * world : cols);
    if (rank != 0 && (rank != 2 || logical_shape[0] != erw || logical_shape[1] != ecw)) {
        fprintf(stderr, "radiance: gemma4_ktq: '%s' is a rotated weight [%lld, %lld] declared as "
                        "[%lld, %lld] at %d rank(s)\n",
                name, (long long)logical_shape[0], (long long)logical_shape[1],
                (long long)rows, (long long)cols, world);
        return RAD_E_SHAPE;
    }

    const int64_t wg = linear_w8h_group(enc);
    const int64_t row_align = 16;
    const int64_t col_align = wg;
    bool parts_ok = true;
    for (int i = 0; i < n_parts; ++i)
        if (parts[i] % row_align != 0) parts_ok = false;
    if (rows % row_align || cols % col_align || !parts_ok ||
        (spanned && shard == RAD_SHARD_ROW && (span_lo % row_align || span_hi % row_align)) ||
        (spanned && shard == RAD_SHARD_COL && (span_lo % col_align || span_hi % col_align))) {
        fprintf(stderr, "radiance: gemma4_ktq: '%s' is an i8a8h weight of [%lld, %lld] on this "
                        "rank: it takes rows in %lld-row blocks and K in whole %lld-column "
                        "blocks\n",
                name, (long long)rows, (long long)cols, (long long)row_align, (long long)col_align);
        return RAD_E_SHAPE;
    }

    RowParts rp;
    for (int i = 0; i < n_parts; ++i) rp.w[i] = rp.s[i] = parts[i];
    rp.n = n_parts;
    std::string base(name);
    if (base.size() > 7 && base.compare(base.size() - 7, 7, ".weight") == 0)
        base.resize(base.size() - 7);
    const char* sn = rad::ktq::ktq_name(base + ".scale");
    bool two = false;
    int64_t w_rb = 0;
    RAD_ARCH_TRY(decl_w8h_views(b, name, sn, enc, rows, cols, wg, /*asym=*/false,
                                RAD_ACCESS_PER_TOKEN, shard, grp, rp,
                                &out->w_i8, &out->w_i8_scale, &two, &w_rb));
    if (spanned && world > 1) {
        if (shard == RAD_SHARD_ROW) {
            auto span_row = [&](rad_weight hw) -> int {
                if (n_parts >= 2) {
                    int64_t lo[RAD_MAX_ROW_PARTS], hi[RAD_MAX_ROW_PARTS], tot[RAD_MAX_ROW_PARTS];
                    for (int i = 0; i < n_parts; ++i) {
                        lo[i] = span_lo; hi[i] = span_hi; tot[i] = span_total;
                    }
                    return rad_weight_shard_span_parts(b, hw, lo, hi, tot, n_parts) == RAD_OK
                               ? RAD_OK : RAD_E_SHAPE;
                }
                return rad_weight_shard_span(b, hw, span_lo, span_hi) == RAD_OK
                           ? RAD_OK : RAD_E_SHAPE;
            };
            RAD_ARCH_TRY(span_row(out->w_i8));
            RAD_ARCH_TRY(span_row(out->w_i8_scale));
        } else {
            if (rad_weight_shard_span(b, out->w_i8, span_lo, span_hi) != RAD_OK)
                return RAD_E_SHAPE;
            const bool by_group = !two;
            if (rad_weight_shard_span(b, out->w_i8_scale, by_group ? span_lo / wg : span_lo,
                                      by_group ? span_hi / wg : span_hi) != RAD_OK)
                return RAD_E_SHAPE;
        }
    }
    out->is_i8 = true;
    out->i8_group = wg;
    out->i8_w_rb = w_rb;
    out->rows = rows;
    out->name = rad::ktq::ktq_name(name);
    const int bpw = (enc.n_planes > 0 && rad_dtype_bits(enc.plane[0].dtype) > 0)
                        ? (int)rad_dtype_bits(enc.plane[0].dtype) : 8;
    const int64_t vec_cols = (enc.n_planes > 0 && enc.plane[0].block[1] > 1)
                                 ? enc.plane[0].block[1] : 1;
    out->bits = bpw;
    std::snprintf(out->rate, sizeof out->rate, "i%d", bpw);
    out->codes_bytes = (rows * cols * (int64_t)bpw / vec_cols + 7) / 8;
    return RAD_OK;
}

/* An empty `src` means the caller made the weight's name map (a probe asked it first). */
inline int G4Linear::declare(RadBuilder* b, Names& nm, const Geom& g, const char* base,
                            std::initializer_list<const char*> src,
                            int64_t n_out, int64_t n_in, int shard, RadWeightGroup grp,
                            rad_buf a, rad_buf y,
                            std::initializer_list<int64_t> row_parts,
                            const G4Linear* in_from,
                            bool defer_ktq_proj,
                            int64_t span_lo, int64_t span_hi, int64_t span_total) {
    N = n_out; K = n_in; in = a;
    if (N <= 0 || K <= 0) return RAD_E_INVAL;
    const char* wn = nm.f("%s.weight", base);
    if (src.size() == 1)     RAD_ARCH_TRY(map_copy(b, wn, *src.begin()));
    else if (src.size() > 1) RAD_ARCH_TRY(map_concat(b, wn, src, 0));
    RadEncoding enc{};
    const bool known = weight_enc(b, wn, &enc);
    /* A builder with no model behind it (a test, a synthetic tool) answers RAD_E_NOTFOUND, and
     * the weight is read as plain bf16. */
    const bool plain = !known || (rad_enc_is(&enc, "plain") && enc.n_planes == 1 &&
                                  enc.plane[0].dtype == RAD_BF16);
    int64_t parts[RAD_MAX_ROW_PARTS] = {0};
    int np = 0;
    for (int64_t p : row_parts) if (np < RAD_MAX_ROW_PARTS) parts[np++] = p;

    if (known && ktqi_encoding_is(&enc)) {
        /* N or K is this rank's share at tensor parallelism above 1: the helper declares the share at
         * the rank's extents (the loader cuts the record and its scales, or a replicated span when
         * 1 < n_head_kv_all < world) and refuses rows that are not an even share or 128-aligned. */
        RAD_ARCH_TRY(rad::ktq::decl_ktq_weight_span(
            b, wn, N, K, whole_rows ? RAD_SHARD_NONE : shard, grp, np,
            np ? parts : nullptr, &xw, g.world,
            whole_rows ? 0 : span_lo, whole_rows ? 0 : span_hi, whole_rows ? 0 : span_total));
        ktq = true;
        if (defer_ktq_proj) return RAD_OK;
        op = rad::ktq::decl_ktq_proj(b, g.max_tok, N, K, g.dtype, xw, a, y);
        return op ? RAD_OK : RAD_E_INVAL;
    }

    if (known && (rad::ktq::ktq_i8_encoding(enc) || rad::arch::linear_is_w8h(enc))) {
        const int eff_shard = whole_rows ? RAD_SHARD_NONE : shard;
        const int64_t eff_lo = whole_rows ? 0 : span_lo;
        const int64_t eff_hi = whole_rows ? 0 : span_hi;
        const int64_t eff_tot = whole_rows ? 0 : span_total;
        if (rad::ktq::ktq_i8_encoding(enc)) {
            RAD_ARCH_TRY(rad::ktq::decl_ktq_weight_span(
                b, wn, N, K, eff_shard, grp, np, np ? parts : nullptr, &xw, g.world,
                eff_lo, eff_hi, eff_tot));
        } else {
            RAD_ARCH_TRY(g4_decl_w8h_weight_span(
                b, wn, enc, N, K, eff_shard, grp, np, np ? parts : nullptr, &xw, g.world,
                eff_lo, eff_hi, eff_tot));
        }
        i8h = true;
        i8h_group = xw.i8_group;
        w = xw.w_i8;
        ws = xw.w_i8_scale;
        if (in_from && in_from->i8h && in_from->q8 && in_from->K == K &&
            in_from->i8h_group == i8h_group) {
            q8 = in_from->q8;
            s8 = in_from->s8;
            shared_in = true;
        } else {
            q8 = decl_b(b, nm.f("%s.q8", base), RAD_I8,  { g.max_tok, K });
            s8 = decl_b(b, nm.f("%s.s8", base), RAD_F32, { g.max_tok, K / i8h_group });
            if (!q8 || !s8) return RAD_E_INVAL;
            op_q = decl_quant_act(b, "had_quant_act_i8g", g.max_tok, K, (int)i8h_group, a, q8, s8);
            if (!op_q || !rad_op_resolved(b, op_q)) {
                fprintf(stderr, "radiance: gemma4_ktq: '%s': int8 weights need had_quant_act_i8g "
                                "(libr4d), which no loaded kernel library serves\n", wn);
                return RAD_E_UNSUPPORTED;
            }
        }
        op = rad::ktq::decl_ktq_i8_gemm(b, g.max_tok, N, K, xw, q8, s8, y);
        return op ? RAD_OK : RAD_E_INVAL;
    }

    if (plain) {
        w = decl_w(b, wn, RAD_BF16, { N, K }, RAD_ACCESS_PER_TOKEN, shard, grp, 0, row_parts);
        if (!w) return RAD_E_INVAL;
        op = rw(b, RAD_OP(b, "gemm_nt",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", N), RAD_INT("K", K), RAD_STR("dtype", g.dtype)),
                    RAD_WEIGHTS(w)),
                { a }, { y });
        return op ? RAD_OK : RAD_E_INVAL;
    }

    /* A w4 weight: i4 codes and an f16 scale per [1 x 128]. gemm_nt_q at w4a8 reads an int8
     * activation and an f32 per-row scale, so a quantiser over the bf16 plane `a` writes the int8
     * pair (q8, s8). The codes + scale layout is the same as w4a16's, so containers serve
     * unchanged. An 8-bit weight on the same grid (i8 codes, f16 scale per [1 x 128]): gemm_nt_q
     * at w8a8 reads the same int8 activation and per-row scale as w4a8, so the quantiser is
     * shared. A recipe uses it for linears int4 hurts (attention, down_proj). */
    const uint32_t cdt = known && enc.n_planes > 0 ? enc.plane[0].dtype : 0;
    i8g = known && linear_is_w8(enc);
    {
        const RadEncPlane* sp = rad_enc_plane(&enc, "scale");
        const RadEncPlane* zp = rad_enc_plane(&enc, "zero");
        a4 = known && rad_enc_is(&enc, "affine") && enc.n_planes == 3 && !enc.transform[0] &&
             (cdt == RAD_U4 || cdt == RAD_U5) && enc.plane[0].block[1] == 1 && sp &&
             sp->dtype == RAD_F16 && sp->block[0] == 1 && sp->block[1] == RAD_SCALE_GROUP && zp &&
             zp->dtype == RAD_U8 && zp->block[0] == 1 && zp->block[1] == RAD_SCALE_GROUP;
        w5 = a4 && cdt == RAD_U5;
    }
    if (i8g || a4) {
        if (N % 16 || K % RAD_SCALE_GROUP) {
            fprintf(stderr, "radiance: '%s' is %lldx%lld per rank; it takes rows in 16s and K in "
                            "whole %d-column activation scale groups\n", base, (long long)N,
                    (long long)K, RAD_SCALE_GROUP);
            return RAD_E_INVAL;
        }
        if (a4) {
            w  = decl_view(b, wn, nullptr, "codes", w5 ? RAD_U5 : RAD_U4, { N, K }, RAD_ACCESS_PER_TOKEN,
                           shard, grp, parts, np);
            ws = decl_view(b, nm.f("%s.scale", base), wn, "scale,zero", RAD_F16, { N, K },
                           RAD_ACCESS_PER_TOKEN, shard, grp, parts, np);
        } else {
            w  = decl_view(b, wn, nullptr, "codes", RAD_I8, { N, K }, RAD_ACCESS_PER_TOKEN, shard, grp, parts, np);
            ws = decl_view(b, nm.f("%s.scale", base), wn, "scale", RAD_BF16, { N, K / RAD_SCALE_GROUP },
                           RAD_ACCESS_PER_TOKEN, shard, grp, parts, np);
        }
        if (!w || !ws) return RAD_E_INVAL;
        /* not an a4 linear's pair: below its decode band it writes none */
        if (in_from && in_from->grouped() && !in_from->a4 && in_from->q8 && in_from->K == K) {
            q8 = in_from->q8;
            s8 = in_from->s8;
            shared_in = true;
        } else {
            q8 = decl_b(b, nm.f("%s.q8", base), RAD_I8,  { g.max_tok, K });
            s8 = decl_b(b, nm.f("%s.s8", base), RAD_F32, { g.max_tok, K / RAD_SCALE_GROUP });
            if (!q8 || !s8) return RAD_E_INVAL;
            op_q = rw(b, RAD_OP(b, "quant_act_i8g",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", K),
                                   RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
                    { a }, { q8, s8 });
            if (!op_q) return RAD_E_INVAL;
        }
        op = rw(b, RAD_OP(b, "gemm_nt_q",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", N), RAD_INT("K", K),
                               RAD_INT("group", RAD_SCALE_GROUP),
                               RAD_STR("dtype", w5 ? "w5a8i8" : a4 ? "w4a8i8_asym" : "i8a8")),
                    RAD_WEIGHTS(w, ws)),
                { q8, s8 }, { y });
        if (!op) return RAD_E_INVAL;
        if (a4) {
            a4_split = std::min<int64_t>(kA4Split, g.max_tok);
            a16 = decl_b(b, nm.f("%s.a16", base), RAD_F16, { a4_split, K });
            if (!a16) return RAD_E_INVAL;
            op_a16 = rw(b, RAD_OP(b, "cast",
                           RAD_PARAMS(RAD_RANGE("M", 1, a4_split), RAD_INT("n", K),
                                      RAD_STR("from", g.dtype), RAD_STR("to", "f16")),
                           RAD_NOWEIGHTS),
                        { a }, { a16 });
            op_dec = rw(b, RAD_OP(b, "gemm_nt_q",
                            RAD_PARAMS(RAD_RANGE("M", 1, a4_split), RAD_INT("N", N), RAD_INT("K", K),
                                       RAD_INT("group", RAD_SCALE_GROUP),
                                       RAD_STR("dtype", w5 ? "w5a16" : "w4a16_asym")),
                            RAD_WEIGHTS(w, ws)),
                        { a16 }, { y });
            if (!op_a16 || !op_dec) return RAD_E_INVAL;
        }
        return RAD_OK;
    }
    if (known && g4_grid_w4(enc)) {
        if (N % 16 || K % 128) {
            fprintf(stderr, "radiance: '%s' is %lldx%lld per rank; a w4 weight takes rows in "
                            "16s and K in whole 128-column scale groups.\n", base,
                    (long long)N, (long long)K);
            return RAD_E_INVAL;
        }
        const char* sn = nm.f("%s.scale", base);
        w  = decl_view(b, wn, nullptr, "codes", cdt, { N, K }, RAD_ACCESS_PER_TOKEN, shard, grp, parts, np);
        ws = decl_view(b, sn, wn, "scale", RAD_F16, { N, K / 128 }, RAD_ACCESS_PER_TOKEN, shard, grp, parts, np);
        if (!w || !ws) return RAD_E_INVAL;
        if (in_from && in_from->quant && in_from->q8 && in_from->K == K) {
            q8 = in_from->q8;
            s8 = in_from->s8;
            shared_in = true;
        } else {
            q8 = decl_b(b, nm.f("%s.q8", base), RAD_I8,  { g.max_tok, K });
            s8 = decl_b(b, nm.f("%s.s8", base), RAD_F32, { g.max_tok, 1 });
        }
        if (!q8 || !s8) return RAD_E_INVAL;
        /* quant_act_i8, not quant_act_i8g: the w4a8 and w8a8 GEMMs read codes in the int8 WMMA's
         * step order with one f32 scale a row (radiance:docs/OPS.md). quant_act_i8g writes row-major codes
         * with a scale per (row, group) for i8a8; paired with these GEMMs it produces NaN logits.
         * `group` only sizes the optional code sums, which this symmetric grid does not take. */
        if (!shared_in)
            op_q = rw(b, RAD_OP(b, "quant_act_i8",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", K),
                                   RAD_INT("group", 128), RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
                    { a }, { q8, s8 });
        op = rw(b, RAD_OP(b, "gemm_nt_q",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", N), RAD_INT("K", K),
                               RAD_INT("group", 128), RAD_STR("dtype", cdt == RAD_I8 ? "w8a8" : "w4a8")),
                    RAD_WEIGHTS(w, ws)),
                { q8, s8 }, { y });
        quant = true;
        return ((op_q || shared_in) && op) ? RAD_OK : RAD_E_INVAL;
    }

    char en[256];
    rad_enc_format(&enc, en, sizeof en);
    fprintf(stderr, "radiance: '%s' is %s, and this model's linears are plain bf16, w4a8, w8a8, "
                    "int8 a 128 (i8a8) or asymmetric int4 or int5 a 128 -- none matches\n", wn, en);
    return RAD_E_DTYPE;
}

inline int G4Linear::finalize_ktq_proj(RadBuilder* b, const Geom& g, rad_buf a, rad_buf y,
                                        const rad::ktq::KtqAq* site, int aq_plane,
                                        const rad::ktq::KtqNtPrep* prep) {
    if (!ktq) return RAD_OK;
    op = rad::ktq::decl_ktq_proj(b, g.max_tok, N, K, g.dtype, xw, a, y, site, aq_plane, prep);
    return op ? RAD_OK : RAD_E_INVAL;
}

inline void G4Linear::step(RadCtx* c, rad_buf a, rad_buf y, int64_t T,
                           const rad::ktq::KtqAq* aq, const rad::ktq::KtqNtPrep* prep,
                           bool i8h_ready) const {
    if (ktq) {
        rad::ktq::issue_ktq_proj(c, op, T, xw, a, y, aq, prep);
    } else if (i8h) {
        if (!shared_in && !i8h_ready)
            RAD_ISSUE_N(c, op_q, T, brows(a, T), brows(q8, T), brows(s8, T));
        RAD_ISSUE_N(c, op, T, brows(q8, T), brows(s8, T), RAD_W(w), RAD_W(ws),
                    brows(y, T), RAD_NONE, RAD_NONE);
    } else if (quant) {
        /* Quantise the bf16 activation into the int8 pair, then run the GEMM. quant_act_i8 takes
         * x, q, scale, asum; `asum` (the per-group row sums asymmetric grids subtract) is absent on
         * this symmetric grid and passed as a null tensor, since operands are positional. */
        if (!shared_in)
            RAD_ISSUE_N(c, op_q, T, brows(a, T), brows(q8, T), brows(s8, T), RAD_NONE);
        gemm(c, y, T);
    } else if (a4 && T <= a4_split) {
        /* the decode band: f16 copy of the input, the skinny kernel; operands as LinearQ's w4 */
        RAD_ISSUE_N(c, op_a16, T, brows(a, T), brows(a16, T));
        RAD_ISSUE_N(c, op_dec, T, brows(a16, T), RAD_NONE, RAD_W(w), RAD_W(ws), brows(y, T),
                    RAD_NONE, RAD_NONE);
    } else if (grouped()) {
        /* quant_act_i8g takes x, q, scale: no optional `asum`. */
        if (!shared_in)
            RAD_ISSUE_N(c, op_q, T, brows(a, T), brows(q8, T), brows(s8, T));
        gemm(c, y, T);
    } else
        RAD_ISSUE(c, op, brows(a, T), RAD_W(w), brows(y, T));
}

inline void G4Linear::gemm(RadCtx* c, rad_buf y, int64_t T,
                           const rad::ktq::KtqAq* aq, const rad::ktq::KtqNtPrep* prep,
                           bool i8h_ready) const {
    if (ktq) {   /* the norm output is `in`: a junction or the block's own norm wrote it */
        rad::ktq::issue_ktq_proj(c, op, T, xw, in, y, aq, prep);
        return;
    }
    if (i8h) {
        if (!shared_in && !i8h_ready)
            RAD_ISSUE_N(c, op_q, T, brows(in, T), brows(q8, T), brows(s8, T));
        RAD_ISSUE_N(c, op, T, brows(q8, T), brows(s8, T), RAD_W(w), RAD_W(ws),
                    brows(y, T), RAD_NONE, RAD_NONE);
        return;
    }
    if (a4 && T <= a4_split) {
        /* the decode band reads no pair: the junction wrote the norm output into `in` instead */
        RAD_ISSUE_N(c, op_a16, T, brows(in, T), brows(a16, T));
        RAD_ISSUE_N(c, op_dec, T, brows(a16, T), RAD_NONE, RAD_W(w), RAD_W(ws), brows(y, T),
                    RAD_NONE, RAD_NONE);
        return;
    }
    RAD_ISSUE_N(c, op, T, brows(q8, T), brows(s8, T), RAD_W(w), RAD_W(ws),
                brows(y, T), RAD_NONE, RAD_NONE);
}

inline void G4Linear::ktq_rows(RadCtx* c, rad_buf a, rad_buf y, int64_t r0, int64_t n,
                                const rad::ktq::KtqAq* aq, int64_t out_r0,
                                const rad::ktq::KtqNtPrep* prep) const {
    rad::ktq::issue_ktq_proj_rows(c, op, n, r0, xw, a, K, y, N, aq, out_r0, prep);
}

inline void G4Linear::step_rows(RadCtx* c, rad_buf a, rad_buf y, int64_t r0, int64_t n,
                                const rad::ktq::KtqAq* aq, int64_t out_r0,
                                const rad::ktq::KtqNtPrep* prep, bool i8h_ready) const {
    const int64_t yr0 = out_r0 >= 0 ? out_r0 : r0;
    if (ktq) {
        ktq_rows(c, a, y, r0, n, aq, yr0, prep);
        return;
    }
    if (i8h) {
        if (!shared_in && !i8h_ready)
            RAD_ISSUE_N(c, op_q, n, brow_slice(a, r0, n, K), brow_slice(q8, r0, n, K),
                        brow_slice(s8, r0, n, scale_w()));
        RAD_ISSUE_N(c, op, n, brow_slice(q8, r0, n, K), brow_slice(s8, r0, n, scale_w()),
                    RAD_W(w), RAD_W(ws), brow_slice(y, yr0, n, N), RAD_NONE, RAD_NONE);
        return;
    }
    if (a4 && n <= a4_split) {
        RAD_ISSUE_N(c, op_a16, n, brow_slice(a, r0, n, K), brows(a16, n));
        RAD_ISSUE_N(c, op_dec, n, brows(a16, n), RAD_NONE, RAD_W(w), RAD_W(ws),
                    brow_slice(y, yr0, n, N), RAD_NONE, RAD_NONE);
        return;
    }
    if (!quant && !grouped()) {
        RAD_ISSUE_N(c, op, n, brow_slice(a, r0, n, K), RAD_W(w), brow_slice(y, yr0, n, N));
        return;
    }
    if (!shared_in && grouped())
        RAD_ISSUE_N(c, op_q, n, brow_slice(a, r0, n, K), brow_slice(q8, r0, n, K),
                    brow_slice(s8, r0, n, scale_w()));
    else if (!shared_in)
        RAD_ISSUE_N(c, op_q, n, brow_slice(a, r0, n, K), brow_slice(q8, r0, n, K),
                    brow_slice(s8, r0, n, 1), RAD_NONE);
    gemm_rows(c, y, r0, n, nullptr, yr0);
}

/* A slice of the prefill overlap only, which is above every decode band (kOverlapRows). */
inline void G4Linear::gemm_rows(RadCtx* c, rad_buf y, int64_t r0, int64_t n,
                                const rad::ktq::KtqAq* aq, int64_t out_r0,
                                const rad::ktq::KtqNtPrep* prep, bool i8h_ready) const {
    const int64_t yr0 = out_r0 >= 0 ? out_r0 : r0;
    if (ktq) {
        ktq_rows(c, in, y, r0, n, aq, yr0, prep);
        return;
    }
    if (i8h) {
        if (!shared_in && !i8h_ready)
            RAD_ISSUE_N(c, op_q, n, brow_slice(in, r0, n, K), brow_slice(q8, r0, n, K),
                        brow_slice(s8, r0, n, scale_w()));
        RAD_ISSUE_N(c, op, n, brow_slice(q8, r0, n, K), brow_slice(s8, r0, n, scale_w()),
                    RAD_W(w), RAD_W(ws), brow_slice(y, yr0, n, N), RAD_NONE, RAD_NONE);
        return;
    }
    RAD_ISSUE_N(c, op, n, brow_slice(q8, r0, n, K), brow_slice(s8, r0, n, scale_w()), RAD_W(w),
                RAD_W(ws), brow_slice(y, yr0, n, N), RAD_NONE, RAD_NONE);
}

/* ---- one attention block, parameterised by class. */
struct Gemma4Attn {
    /* `qkv` is the fused projection's row, [max_tok, q | k | v], declared by the first layer of its
     * class that has one (the model's slot passed to declare). */
    struct Wire {
        rad_buf x = 0, h = 0, q = 0, k = 0, v = 0, attn = 0, qkv = 0, rope_cs = 0;
        rad::ktq::KtqAqBuf* aq = nullptr;
        rad::ktq::KtqNtPrepBuf* nt_prep = nullptr;
        bool aq_norm_pre = false;   /* true when G4Junction is off: fold rmsnorm into aq_qkv */
    };

    Wire      w{};
    Geom      g{};
    ClassGeom cls{};
    int         layer = 0;
    rad_kvgroup kv    = 0;
    /* KV sharing (num_kv_shared_layers, Gemma 4 E2B/E4B): a shared layer has no k or v of its own
     * and attends over the cache of `kv_layer`, the last earlier layer of its class that keeps
     * one. A layer with its own cache has kv_layer == layer. */
    bool        shared   = false;
    int         kv_layer = 0;

    rad_weight w_norm = 0, w_qn = 0, w_kn = 0, w_post = 0;   /* the norms (always bf16) */
    G4Linear   ln_q{}, ln_k{}, ln_v{}, ln_o{};              /* the GEMM weights (bf16 or w4a8) */
    rad::ktq::KtqAq aq_qkv{};                             /* shared KTQ A8/xb quantiser for q/k/v */
    rad::ktq::KtqAq aq_o{};                               /* KTQ A8/int8_verify quantiser for o_proj (no xb) */
    rad::ktq::KtqNtPrep prep_qkv{};                       /* single-read multi-suh f16 rotation for q/k[/v] */
    /* q, k and v as one linear, where the container holds them so (blk.N.attn_qkv): one GEMM a
     * layer instead of three. q, k and v are then column slices of `w.qkv`. */
    G4Linear   ln_qkv{};
    bool       fused = false;
    rad_op op_norm = 0, op_norm_i8h = 0, op_vn = 0, op_qn = 0, op_kn = 0,
           op_rq = 0, op_rk = 0, op_attn = 0, op_attn_q8 = 0, op_kv = 0,
           op_post = 0, op_ar = 0, op_add = 0;
    /* the five prologue ops (v norm, q norm, k norm, two rotaries) as one, where it resolves */
    rad_op op_qnr = 0;
    /* fused per-head Q RMSNorm + RoPE (q_norm_rope) on KV-shared layers, where it resolves */
    rad_op op_qnr_only = 0;
    /* ...and that with kv_store folded in (qkv_norm_rope_kv_store), issued in place of op_qnr and
     * op_kv where it resolves; op_kv is then not declared */
    rad_op op_qnr_kv = 0;
    /* Precomputed-table RDNA 4 fast path (g4_qkv_norm_rope_kv): reads per-step cos/sin table and
     * writes only Q and kv_cache (skipping dead BF16 k/v writebacks). */
    rad_op op_qnr_kv_fast = 0;
    /* Fused only: attention reading q where it lies in the row (attn_paged_qrow), where it resolves
     * to the kernel attn_paged would take anyway -- at every height (op_attn_row), or at decode
     * heights up to dec_hi query rows a sequence (op_attn_dec); else the copy of q into its own rows
     * (`cast`) that a step of more than one row issues ahead of attn_paged. Without qkv_norm_rope
     * the copies of k and v too, ahead of the unfused prologue, which reads them dense. */
    rad_op op_attn_row = 0, op_attn_dec = 0, op_lift_q = 0, op_lift_k = 0, op_lift_v = 0;
    int64_t dec_hi = 0;
    /* Tree verification (rad_drafter_tree): attention that honours RadBatch::spec_parent over a
     * step's decode rows, reading q in the row (attn_paged_qrow_tree) or dense (attn_paged_tree,
     * after op_tree_lift copies it out). Declared only when `tree` is set before declare; 0 where
     * no library serves it, which the model reads as "no trees". */
    bool   tree = false;
    rad_op op_attn_tree = 0, op_tree_lift = 0;
    /* Pictures read both ways (Model::bidi, set before declare; sliding layers only): attention
     * again over a run's keys without the causal bound (RadBatch::n_bidi), reading q in the row
     * (op_bidi_row) where the step's attention does, else in its own rows (op_bidi); 0 where no
     * kernel serves it. */
    bool   want_bidi = false;
    rad_op op_bidi = 0, op_bidi_row = 0;
    /* The same where the window bounds the keys behind a row only: a run longer than the window
     * (op_ahead_row where q is read in the row); 0 where no kernel serves it. */
    rad_op op_ahead = 0, op_ahead_row = 0;
    bool   bidi_ok() const { return op_bidi || op_bidi_row; }
    /* the feed-forward's gate_up read into the cache beside this block's all-reduce, or 0 (see
     * "Prefetch beside the reductions") */
    rad_op     op_pf = 0;
    rad_weight pf_w  = 0;
    /* the feed-forward's down_proj read into the cache beside the attention itself, or 0 */
    rad_op     op_pfd = 0;
    rad_weight pfd_w  = 0;
    /* Set on the last layer of dense non-PLE trunks so FV-A3 mid-prefill chunks (n_out == 0)
     * can store K/V without Q projection or attention even when op_qnr_kv resolved. */
    bool       need_kv_only = false;

    /* The linear whose int8 pair a junction writes, and whether every projection reads it. KTQ
     * linears read no pair but the bf16 norm row `in`, which the junction writes too (out_bf16):
     * q, k and v then read that one row. */
    const G4Linear& ln_in() const { return fused ? ln_qkv : ln_q; }
    bool reads_pair() const {
        if (shared) return ln_q.pair() || ln_q.ktq || ln_q.i8h;
        if (fused) return ln_qkv.pair() || ln_qkv.i8h;
        if (ln_q.ktq)
            return ln_k.ktq && ln_k.in == ln_q.in &&
                   (!cls.has_v || (ln_v.ktq && ln_v.in == ln_q.in));
        if (ln_q.i8h)
            return ln_k.i8h && ln_k.shared_in && (!cls.has_v || (ln_v.i8h && ln_v.shared_in));
        return ln_q.pair() && ln_k.shared_in && (!cls.has_v || ln_v.shared_in);
    }

    /* `kv_src` < 0: the layer keeps its own cache; else the layer whose cache it reads. */
    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const ClassGeom& cgeo,
                 rad_kvgroup group, const Wire& wire, const char* pre, rad_buf* qkv_slot,
                 int kv_src = -1);
    int  declare_shared(RadBuilder* b, Names& nm, const char* pre);
    /* `entry_done`: a junction op already wrote this block's quantised input (ln_q's pair).
     * `norm_done`: join_add_scale already wrote the bf16 normed input into w.h.
     * `tail_fused`: the caller issues the post-norm and the add as a junction op. */
    void step(RadCtx* c, const RadBatch* batch, bool entry_done = false, bool tail_fused = false,
              bool ar_fused = false, const rad::ktq::KtqAq* aq_in = nullptr,
              bool norm_done = false, bool i8h_ready = false,
              const rad::ktq::KtqNtPrep* prep_in = nullptr) const;
    /* step()'s two halves for FV-A3 last-layer output-rows-only prefill elision:
     * step_front runs Q/K/V, KV store, and attention over all batch->n_tok rows;
     * step_back runs o_proj, AR, post-norm, and residual add over the first T rows. */
    bool step_front(RadCtx* c, const RadBatch* batch, bool entry_done = false,
                    const rad::ktq::KtqAq* aq_in = nullptr, bool norm_done = false,
                    bool i8h_ready = false,
                    const rad::ktq::KtqNtPrep* prep_in = nullptr,
                    bool allow_q8 = true) const;
    void step_back(RadCtx* c, const RadBatch* batch, int64_t T, bool tail_fused = false,
                   bool ar_fused = false, bool q8_done = false) const;
    /* FV-A3 mid-prefill chunk (n_out == 0): store K and V into the cache only, skipping Q,
     * attention, o_proj, and the residual close. */
    void store_kv(RadCtx* c, const RadBatch* batch, bool entry_done = false,
                  const rad::ktq::KtqAq* aq_in = nullptr, bool i8h_ready = false,
                  const rad::ktq::KtqNtPrep* prep_in = nullptr) const;
    /* step()'s parts, for the prefill overlap: the projections over rows [r0, r0 + n) from the
     * pair a junction wrote, everything between the projections and o_proj over the whole step
     * (it reads every row's keys), and o_proj over rows [r0, r0 + n). */
    void project(RadCtx* c, int64_t r0, int64_t n, bool entry_done = true,
                 const rad::ktq::KtqAq* aq_in = nullptr, bool i8h_ready = false,
                 const rad::ktq::KtqNtPrep* prep_in = nullptr, bool norm_done = false) const;
    bool attend(RadCtx* c, const RadBatch* batch, bool allow_q8 = true) const;
    void out_proj(RadCtx* c, int64_t r0, int64_t n, bool q8_done = false) const;
    /* The prologue and the attention over rows [r0, r0 + n) of a one-sequence step alone (the
     * prefill overlap's slices), `used` the context the slice ends at (kv_len_trim for a slice
     * that ends before the step does). Only with the one-launch prologue and a prefill-height
     * attention that reads q dense or in the row (slicable). */
    bool slicable() const { return (op_qnr_kv_fast || op_qnr_kv) && (op_attn_row || op_attn); }
    bool attend_rows(RadCtx* c, const RadBatch* batch, int64_t r0, int64_t n,
                     RadOperand used) const;
    /* The rows of each run read both ways, attended again (see op_bidi); `q_dense`: the step's
     * attention left q in its own rows. */
    void attend_bidi(RadCtx* c, const RadBatch* batch, bool q_dense) const;
};

int Gemma4Attn::declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const ClassGeom& cgeo,
                        rad_kvgroup group, const Wire& wire, const char* pre, rad_buf* qkv_slot,
                        int kv_src) {
    g = geom; cls = cgeo; layer = l; kv = group; w = wire;
    shared = kv_src >= 0;
    kv_layer = shared ? kv_src : l;
    if (shared) return declare_shared(b, nm, pre);
    const int64_t qd = cls.q_dim(), kvd = cls.kv_dim();
    const int64_t qkvd = qd + kvd + (cls.has_v ? kvd : 0);

    /* The norms: always bf16 (no rule matches them), name map first. */
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l),      nm.ckpt("%s.%lld.input_layernorm.weight",   pre, (long long)l)));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q_norm.weight", l),    nm.ckpt("%s.%lld.self_attn.q_norm.weight",   pre, (long long)l)));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_k_norm.weight", l),    nm.ckpt("%s.%lld.self_attn.k_norm.weight",   pre, (long long)l)));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_post_norm.weight", l), nm.ckpt("%s.%lld.post_attention_layernorm.weight", pre, (long long)l)));
    /* Declared bf16, not f32: the checkpoint holds them bf16, and a widened weight cannot be
     * served from the mapped tier. Reading the gain as bf16 gives the same values. */
    w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_BF16, {g.n_embd},
                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_qn = decl_w(b, nm.f("blk.%d.attn_q_norm.weight", l), RAD_BF16, {cls.head_dim},
                 RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_kn = decl_w(b, nm.f("blk.%d.attn_k_norm.weight", l), RAD_BF16, {cls.head_dim},
                 RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_post = decl_w(b, nm.f("blk.%d.attn_post_norm.weight", l), RAD_BF16, {g.n_embd},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));

    /* The GEMM weights: bf16 or w4a8, probed by G4Linear.
     *
     * q, k and v are one linear, `blk.N.attn_qkv` (q | k | v, or q | k on a k_eq_v class), where
     * the weight is on the w4a8 / w8a8 grid: a recipe that names it (rad-convert answers the
     * probe from the recipe) or a container converted with one. Each rank takes its slice of each
     * part, so the row holds this rank's q, k and v heads. The rows are q's, k's and v's rows, and
     * the grid's groups never cross a row, so the codes are the three linears' codes (libr4d's
     * skinny GEMM picks its K split from N, so on a card k and v may round differently in the last
     * bit). One GEMM a layer reads the three weights in one pass where three paid the skinny GEMM's
     * fixed cost each: on the R9700 at decode (--profile-ops, tp 4) q, k and v take 17 + 13.5 +
     * 13.5 us and a 4096-row GEMM of the same K 25 us. A container that holds the three apart, or
     * bf16 weights, keeps three linears reading q's int8 pair. */
    const char* q_src = nm.ckpt("%s.%lld.self_attn.q_proj.weight", pre, (long long)l);
    const char* k_src = nm.ckpt("%s.%lld.self_attn.k_proj.weight", pre, (long long)l);
    const char* v_src = nm.ckpt("%s.%lld.self_attn.v_proj.weight", pre, (long long)l);
    const char* qkv_wn = nm.f("blk.%d.attn_qkv.weight", l);
    {
        /* One q|k|v GEMM wherever the container holds attn_qkv on a quantised grid (w4a8/w8a8,
         * i8a8, i8a8h, a4/w5); skip the attn_qkv map on KTQ or per-tensor int8 containers where
         * attn_q is stored separately. */
        RadEncoding qe{};
        const bool q_sep = weight_enc(b, nm.f("blk.%d.attn_q.weight", l), &qe) &&
                            (ktqi_encoding_is(&qe) || rad::arch::linear_is_w8h(qe));
        if (!q_sep) {
            if (cls.has_v) RAD_ARCH_TRY(map_concat(b, qkv_wn, { q_src, k_src, v_src }));
            else           RAD_ARCH_TRY(map_concat(b, qkv_wn, { q_src, k_src }));
            RadEncoding e{};
            fused = weight_enc(b, qkv_wn, &e) && (g4_grid_w4(e) || linear_is_w8(e) ||
                                                  rad::arch::linear_is_w8h(e) ||
                                                  (rad_enc_is(&e, "affine") && e.n_planes == 3 &&
                                                   (e.plane[0].dtype == RAD_U4 ||
                                                    e.plane[0].dtype == RAD_U5)));
        }
    }
    if (fused) {
        if (!qkv_slot) return RAD_E_INVAL;
        if (!*qkv_slot)
            /* named by class, not by the value path: a global class with its own v (E2B/E4B,
             * attention_k_eq_v false) has one too, and the two rows differ in width */
            *qkv_slot = decl_b(b, nm.f(cls.head_ladder ? "attn_qkvg" : "attn_qkvs"), g.act_dtype,
                               {g.max_tok, qkvd});
        w.qkv = *qkv_slot;
        if (cls.has_v)
            RAD_ARCH_TRY(ln_qkv.declare(b, nm, g, nm.f("blk.%d.attn_qkv", l), {}, qkvd, g.n_embd,
                                        RAD_SHARD_ROW, grp_layer(l), w.h, w.qkv, {qd, kvd, kvd}));
        else
            RAD_ARCH_TRY(ln_qkv.declare(b, nm, g, nm.f("blk.%d.attn_qkv", l), {}, qkvd, g.n_embd,
                                        RAD_SHARD_ROW, grp_layer(l), w.h, w.qkv, {qd, kvd}));
    } else {
        RAD_ARCH_TRY(ln_q.declare(b, nm, g, nm.f("blk.%d.attn_q", l), { q_src },
                                  qd, g.n_embd, RAD_SHARD_ROW, grp_layer(l), w.h, w.q,
                                  {}, nullptr, true));
        const G4Linear* qin = &ln_q;   /* k and v read q's int8 pair */
        /* A single replicated KV head serves whole on every rank; 1 < n_head_kv_all < world uses
         * decl_ktq_weight_span so each rank reads its 128-aligned slice of the container weight. */
        const int64_t kv_all = cls.n_head_kv_all * cls.head_dim;
        const bool rep_whole = cls.kv_rep && kvd == kv_all;
        const bool rep_span  = cls.kv_rep && !rep_whole;
        const int64_t kv_lo  = rep_span ? cls.kv_off : 0;
        const int64_t kv_hi  = rep_span ? cls.kv_off + kvd : 0;
        const int64_t kv_tot = rep_span ? kv_all : 0;
        ln_k.whole_rows = ln_v.whole_rows = rep_whole;
        RAD_ARCH_TRY(ln_k.declare(b, nm, g, nm.f("blk.%d.attn_k", l), { k_src },
                                  kvd, g.n_embd, RAD_SHARD_ROW, grp_layer(l), w.h, w.k,
                                  {}, qin, true, kv_lo, kv_hi, kv_tot));
        if (cls.has_v)
            RAD_ARCH_TRY(ln_v.declare(b, nm, g, nm.f("blk.%d.attn_v", l), { v_src },
                                      kvd, g.n_embd, RAD_SHARD_ROW, grp_layer(l), w.h, w.v,
                                      {}, qin, true, kv_lo, kv_hi, kv_tot));
        const bool any_i8h = ln_q.i8h || ln_k.i8h || (cls.has_v && ln_v.i8h);
        const bool all_i8h = ln_q.i8h && ln_k.i8h && (!cls.has_v || ln_v.i8h);
        if (any_i8h && !all_i8h) {
            fprintf(stderr, "radiance: gemma4_ktq: blk.%d attn_q/k%s: a shared-input group is "
                            "int8 as a whole or not at all\n", l, cls.has_v ? "/v" : "");
            return RAD_E_FORMAT;
        }
        if (all_i8h && (ln_k.i8h_group != ln_q.i8h_group ||
                        (cls.has_v && ln_v.i8h_group != ln_q.i8h_group))) {
            fprintf(stderr, "radiance: gemma4_ktq: blk.%d attn_q/k%s: rotated int8 scale groups "
                            "must match across the shared-input group\n", l, cls.has_v ? "/v" : "");
            return RAD_E_FORMAT;
        }
        const bool shared_qkv_suh = !ln_q.xw.w_suh1 && !ln_k.xw.w_suh1 &&
                                    (!cls.has_v || !ln_v.xw.w_suh1) &&
                                    rad::ktq::ktq_shared_suh_of(nm.f("blk.%d.attn_qkv", l));
        if (w.aq && ln_q.ktq && ln_k.ktq && (!cls.has_v || ln_v.ktq)) {
            const char* pre_op = w.aq_norm_pre ? "rmsnorm" : "none";
            const rad_buf x_in = w.aq_norm_pre ? w.x : w.h;
            const rad_weight gn = w.aq_norm_pre ? w_norm : 0;
            if (cls.has_v)
                RAD_ARCH_TRY(aq_qkv.declare(b, g.max_tok, g.n_embd, pre_op, g.eps, g.wadd, g.act_dtype,
                                            { &ln_q.xw, &ln_k.xw, &ln_v.xw }, w.aq, x_in, 0, gn, 0,
                                            true, 0.0, false, shared_qkv_suh));
            else
                RAD_ARCH_TRY(aq_qkv.declare(b, g.max_tok, g.n_embd, pre_op, g.eps, g.wadd, g.act_dtype,
                                            { &ln_q.xw, &ln_k.xw }, w.aq, x_in, 0, gn, 0,
                                            true, 0.0, false, shared_qkv_suh));
            const bool any_aq = rad::ktq::ktq_aq_weight(ln_q.xw) ||
                                rad::ktq::ktq_aq_weight(ln_k.xw) ||
                                (cls.has_v && rad::ktq::ktq_aq_weight(ln_v.xw));
            if (any_aq && !aq_qkv.op)
                rad_note(b, "layer %d attn_q/k%s: mixed KTQ act modes keep shared ktqi_actq off",
                         l, cls.has_v ? "/v" : "");
        }
        if (w.nt_prep) {
            const char* pre_op = w.aq_norm_pre ? "rmsnorm" : "none";
            const rad_buf x_in = w.aq_norm_pre ? w.x : w.h;
            const rad_weight gn = w.aq_norm_pre ? w_norm : 0;
            const bool attn_has_non_f16 =
                !rad::ktq::ktq_aq_f16_weight(ln_q.xw) ||
                !rad::ktq::ktq_aq_f16_weight(ln_k.xw) ||
                (cls.has_v && !rad::ktq::ktq_aq_f16_weight(ln_v.xw));
            const rad_buf h_out = (w.aq_norm_pre && attn_has_non_f16) ? w.h : 0;
            if (cls.has_v)
                RAD_ARCH_TRY(prep_qkv.declare(b, g.max_tok, g.n_embd, g.act_dtype,
                                              { &ln_q.xw, &ln_k.xw, &ln_v.xw }, w.nt_prep, x_in,
                                              aq_qkv.op ? &aq_qkv : nullptr, pre_op, g.eps, g.wadd,
                                              0, gn, h_out, false, 0.0, shared_qkv_suh));
            else
                RAD_ARCH_TRY(prep_qkv.declare(b, g.max_tok, g.n_embd, g.act_dtype,
                                              { &ln_q.xw, &ln_k.xw }, w.nt_prep, x_in,
                                              aq_qkv.op ? &aq_qkv : nullptr, pre_op, g.eps, g.wadd,
                                              0, gn, h_out, false, 0.0, shared_qkv_suh));
        }
        const rad::ktq::KtqAq* site = aq_qkv.op ? &aq_qkv : nullptr;
        const rad::ktq::KtqNtPrep* psite = prep_qkv.op ? &prep_qkv : nullptr;
        const bool has_planes = site != nullptr || psite != nullptr;
        const bool sh = (site && site->shared_suh) || (psite && psite->shared_suh);
        const int pq = has_planes ? (cls.has_v ? rad::ktq::KtqAq::plane_of({ &ln_q.xw, &ln_k.xw, &ln_v.xw }, &ln_q.xw, sh)
                                               : rad::ktq::KtqAq::plane_of({ &ln_q.xw, &ln_k.xw }, &ln_q.xw, sh))
                                  : 0;
        const int pk = has_planes ? (cls.has_v ? rad::ktq::KtqAq::plane_of({ &ln_q.xw, &ln_k.xw, &ln_v.xw }, &ln_k.xw, sh)
                                               : rad::ktq::KtqAq::plane_of({ &ln_q.xw, &ln_k.xw }, &ln_k.xw, sh))
                                  : 0;
        const int pv = (has_planes && cls.has_v) ? rad::ktq::KtqAq::plane_of({ &ln_q.xw, &ln_k.xw, &ln_v.xw }, &ln_v.xw, sh) : 0;
        RAD_ARCH_TRY(ln_q.finalize_ktq_proj(b, g, w.h, w.q, site, pq, psite));
        RAD_ARCH_TRY(ln_k.finalize_ktq_proj(b, g, w.h, w.k, site, pk, psite));
        if (cls.has_v)
            RAD_ARCH_TRY(ln_v.finalize_ktq_proj(b, g, w.h, w.v, site, pv, psite));
    }
    RAD_ARCH_TRY(ln_o.declare(b, nm, g, nm.f("blk.%d.attn_o", l),
                              { nm.ckpt("%s.%lld.self_attn.o_proj.weight", pre, (long long)l) },
                              g.n_embd, qd, RAD_SHARD_COL, grp_layer(l), w.attn, w.h,
                              {}, nullptr, true));
    /* Single-consumer o_proj AQ (no xb at T=1): enables int8_verify / i8g128 wcache on attn_o. */
    if (w.aq && ln_o.ktq &&
        (rad::ktq::ktq_kernel_opts().int8_verify || rad::ktq::ktq_aq_i8g128_weight(ln_o.xw))) {
        RAD_ARCH_TRY(aq_o.declare(b, g.max_tok, qd, "none", 0.0, 0.0, g.act_dtype,
                                  { &ln_o.xw }, w.aq, w.attn, 0, 0, 0, /*allow_xb=*/false));
    }
    RAD_ARCH_TRY(ln_o.finalize_ktq_proj(b, g, w.attn, w.h, aq_o.op ? &aq_o : nullptr, 0));

    /* A replicated KV head: this rank's k and v rows are its head's, not an even share. q stays
     * an even share; a rank's q heads all read that head. */
    if (cls.kv_rep) {
        const int64_t kv_all = cls.n_head_kv_all * cls.head_dim, q0 = (int64_t)g.rank * qd;
        if (fused) {
            const int64_t lo[3]  = { q0, cls.kv_off, cls.kv_off };
            const int64_t hi[3]  = { q0 + qd, cls.kv_off + kvd, cls.kv_off + kvd };
            const int64_t tot[3] = { qd * g.world, kv_all, kv_all };
            RAD_ARCH_TRY(ln_qkv.span_parts(b, lo, hi, tot, cls.has_v ? 3 : 2));
        } else {
            const int64_t lo = cls.kv_off, hi = cls.kv_off + kvd;
            if (!ln_k.ktq && !ln_k.i8h) RAD_ARCH_TRY(ln_k.span_parts(b, &lo, &hi, &kv_all, 1));
            if (cls.has_v && !ln_v.ktq && !ln_v.i8h) RAD_ARCH_TRY(ln_v.span_parts(b, &lo, &hi, &kv_all, 1));
        }
    }

    /* input norm: x_hat * w over the residual stream, or fused rmsnorm_had_quant_i8g on i8h. */
    op_norm = rw(b, RAD_OP(b, "rmsnorm",
                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                             RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
                  RAD_WEIGHTS(w_norm)),
                 {w.x}, {w.h});
    {
        const G4Linear& lin = ln_in();
        if (lin.i8h && !lin.shared_in && std::strcmp(g.dtype, "bf16") == 0 &&
            (g.n_embd % lin.i8h_group) == 0 && rad_op_declared(b, "rmsnorm_had_quant_i8g")) {
            op_norm_i8h = RAD_OP_OPT(b, "rmsnorm_had_quant_i8g",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_F64("eps", g.eps), RAD_INT("group", lin.i8h_group),
                                         RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd)),
                              RAD_WEIGHTS(w_norm));
            if (op_norm_i8h && rad_op_resolved(b, op_norm_i8h))
                op_norm_i8h = rw(b, op_norm_i8h, {w.x}, {lin.q8, lin.s8});
            else
                op_norm_i8h = 0;
        }
    }

    /* Gemma normalises the value with a weightless RMS norm (the checkpoint has no v_norm gain).
     * A sliding class normalises v in place; a k_eq_v class derives v from the raw k into its own
     * buffer, which must happen before k_norm rewrites k. */
    op_vn = rw(b, RAD_OP(b, "rmsnorm_p",
               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * cls.n_head_kv), RAD_INT("n", cls.head_dim),
                          RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype)),
               RAD_NOWEIGHTS),
              {cls.has_v ? w.v : w.k}, {w.v});

    op_qn = rw(b, RAD_OP(b, "rmsnorm",
               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * cls.n_head), RAD_INT("n", cls.head_dim),
                          RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
               RAD_WEIGHTS(w_qn)),
             {w.q}, {w.q});
    op_kn = rw(b, RAD_OP(b, "rmsnorm",
               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * cls.n_head_kv), RAD_INT("n", cls.head_dim),
                          RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
               RAD_WEIGHTS(w_kn)),
             {w.k}, {w.k});

    /* sliding: standard RoPE over the full width, theta_s. global: proportional over the partial
     * width (the "head" ladder), theta_g. q names its query heads; k its kv heads. */
    op_rq = rw(b, RAD_OP(b, "rope",
                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", cls.head_dim),
                            RAD_INT("n_head", cls.n_head), RAD_INT("n_head_kv", 0),
                            RAD_F64("theta", cls.theta), RAD_F64("scale", cls.scale),
                            RAD_STR("mode", "neox"), RAD_INT("rotary_dim", cls.n_rot),
                            RAD_STR("ladder", cls.head_ladder ? "head" : "rotary")),
                 RAD_NOWEIGHTS),
                {w.q}, {w.q});
    /* The rope kernel rotates n_head + n_head_kv heads of a fused QKV row and requires
     * n_head > 0. K is a separate buffer, so it is rotated as a Q-only form over the K heads:
     * n_head = n_head_kv and n_head_kv = 0, a row of n_head_kv*head_dim, exactly K's width. Q and K
     * share theta and positions, so this matches the reference's separate K rope. */
    op_rk = rw(b, RAD_OP(b, "rope",
                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", cls.head_dim),
                             RAD_INT("n_head", cls.n_head_kv), RAD_INT("n_head_kv", 0),
                             RAD_F64("theta", cls.theta), RAD_F64("scale", cls.scale),
                             RAD_STR("mode", "neox"), RAD_INT("rotary_dim", cls.n_rot),
                             RAD_STR("ladder", cls.head_ladder ? "head" : "rotary")),
                  RAD_NOWEIGHTS),
                 {w.k}, {w.k});

    /* Gemma 4 scores Q.K without the 1/sqrt(head_dim) factor (HF Gemma4TextAttention and vLLM
     * use scaling = 1.0; the q/k norm gains absorb it). attn_paged defaults to 1/sqrt(head_dim),
     * so 1.0 is passed explicitly. */
    auto attn = [&](const char* op, std::initializer_list<rad_buf> rd, int64_t q_hi = 0,
                    int causal = 1) {
        return rw(b, RAD_OP(b, op,
                     RAD_PARAMS(RAD_RANGE("q_len", 1, q_hi > 0 ? q_hi : g.max_tok),
                                RAD_INT("head_dim", cls.head_dim),
                                RAD_INT("gqa", cls.gqa()), RAD_INT("causal", causal),
                                RAD_INT("window", cls.window), RAD_INT("n_head", cls.n_head),
                                RAD_INT("block_size", RAD_KV_BLOCK),
                                RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                RAD_F64("scale", 1.0),
                                RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                     RAD_NOWEIGHTS),
                  rd, {w.attn});
    };

    /* The prologue as one op: libr4d's `qkv_norm_rope` is rmsnorm_p + rmsnorm + rmsnorm + rope +
     * rope over the three projections, byte-identical, one workgroup per (token, head). Declared
     * beside the unfused five and used only where it resolves; a multi-component or YaRN rotary
     * keeps the five, as does an engine whose libraries do not declare it (CPU-only), where asking
     * for it would stop the declare. It reads q, k and v at their own row pitches, so on a fused
     * layer it works in place on the row's column slices. */
    /* What the prologue reads and writes, either form. A k_eq_v class derives v from the raw k:
     * v is written, never read. */
    auto qnr_rw = [&](rad_op op) {
        if (fused)
            return cls.has_v ? rw(b, op, {w.qkv}, {w.qkv}) : rw(b, op, {w.qkv}, {w.qkv, w.v});
        return cls.has_v ? rw(b, op, {w.q, w.k, w.v}, {w.q, w.k, w.v})
                         : rw(b, op, {w.q, w.k}, {w.q, w.k, w.v});
    };
    auto decl_qnr = [&]() {
        if (g.rope_mc || g.yarn.factor != 0.0f || !rad_op_declared(b, "qkv_norm_rope")) return;
        op_qnr = RAD_OP(b, "qkv_norm_rope",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", cls.head_dim),
                                 RAD_INT("n_head", cls.n_head), RAD_INT("n_head_kv", cls.n_head_kv),
                                 RAD_F64("theta", cls.theta), RAD_F64("eps", g.eps),
                                 RAD_F64("scale", cls.scale), RAD_STR("mode", "neox"),
                                 RAD_INT("rotary_dim", cls.n_rot),
                                 RAD_STR("ladder", cls.head_ladder ? "head" : "rotary"),
                                 RAD_F64("wadd", g.wadd_qk), RAD_INT("v_from_k", cls.has_v ? 0 : 1),
                                 RAD_STR("dtype", g.dtype)),
                      RAD_WEIGHTS(w_qn, w_kn));
        op_qnr = qnr_rw(op_qnr);
    };

    /* A column slice of the fused row copied into its own rows (`cast`, bf16 to bf16, which every
     * library takes with pitched operands). */
    auto lift = [&](int64_t n, rad_buf dst) {
        return rw(b, RAD_OP(b, "cast",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", n),
                                RAD_STR("from", g.dtype), RAD_STR("to", g.dtype)),
                     RAD_NOWEIGHTS),
                  {w.qkv}, {dst});
    };

    if (!fused) {
        /* Global layers (head_dim > 256) use attn_paged_qrow even when unfused: libr4d only
         * lists attn_qrow_h512_* in rad_kernel_chain (same windowed kernel as attn_paged, reading
         * dense w.q with pitch q_dim), avoiding 10 AQL chain breaks per decode step on 31B. */
        if (cls.head_dim > 256 && rad_op_declared(b, "attn_paged_qrow"))
            op_attn_row = attn("attn_paged_qrow", {w.q});
        if (!op_attn_row) op_attn = attn("attn_paged", {w.q});
        decl_qnr();
    } else {
        /* The prologue first: what attention reads depends on it. Without it the unfused five read
         * q, k and v dense, so all three are copied out of the row ahead of them. */
        decl_qnr();
        if (!op_qnr) {
            op_lift_k = lift(kvd, w.k);
            if (cls.has_v) op_lift_v = lift(kvd, w.v);
        }
        /* With it attention reads q in the row where that costs nothing. libr4d's dedicated paged
         * kernels stop at head_dim 256; at 512 (the global class) attn_paged takes the windowed
         * kernel, which is the kernel attn_paged_qrow takes, so the row is read in place at every
         * height. At 256 the dedicated h256 kernels serve attn_paged in 0.26-0.71 of the windowed
         * kernel's time (libr4d/r4d_plugin.h, R4D_PRIO_ATTN_WINDOW). Their split-KV decode reads q
         * at a pitch under attn_paged_qrow too, over its band (q_len * gqa <= 64: 32 query rows a
         * sequence at the sliding class's gqa 2), so the sliding class reads the row there -- a
         * verify step included -- and keeps attn_paged above it, a prefill copying q out first. */
        const bool qrow = op_qnr && rad_op_declared(b, "attn_paged_qrow");
        if (qrow && cls.head_dim > 256) {
            op_attn_row = attn("attn_paged_qrow", {w.qkv});
        } else if (qrow) {
            dec_hi = std::min<int64_t>(g.max_tok, 64 / cls.gqa());
            op_attn_dec = attn("attn_paged_qrow", {w.qkv}, dec_hi);
            if (!op_attn_dec) dec_hi = 0;
        }
        if (!op_attn_row) {
            op_lift_q = lift(qd, w.q);
            op_attn = attn("attn_paged", {w.q, w.qkv});
        }
    }
    {
        const bool q8_kv_ok = std::strcmp(g.kv_dtype, "bf16") == 0 || std::strcmp(g.kv_dtype, "i8") == 0;
        const bool q8_hd_ok = cls.head_dim >= 64 && cls.head_dim <= 512 && (cls.head_dim % 64) == 0;
        if (ln_o.quant && !ln_o.shared_in && !fused &&
            std::strcmp(g.dtype, "bf16") == 0 && q8_kv_ok && q8_hd_ok && RAD_KV_BLOCK == 16 &&
            rad_op_declared(b, "attn_paged_quant_i8")) {
            const rad_buf qsrc = w.q;
            op_attn_q8 = RAD_OP_OPT(b, "attn_paged_quant_i8",
                              RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                         RAD_INT("head_dim", cls.head_dim),
                                         RAD_INT("gqa", cls.gqa()), RAD_INT("causal", 1),
                                         RAD_INT("window", cls.window), RAD_INT("n_head", cls.n_head),
                                         RAD_INT("block_size", RAD_KV_BLOCK),
                                         RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                         RAD_F64("scale", 1.0),
                                         RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                              RAD_NOWEIGHTS);
            if (op_attn_q8 && rad_op_resolved(b, op_attn_q8)) {
                const rad_buf wr[3] = { w.attn, ln_o.q8, ln_o.s8 };
                rad_op_reads (b, op_attn_q8, &qsrc, 1);
                rad_op_writes(b, op_attn_q8, wr, 3);
            } else {
                op_attn_q8 = 0;
            }
        }
    }
    if (want_bidi) {
        if (op_attn_row && fused) {
            op_bidi_row = attn("attn_paged_qrow", {w.qkv}, 0, 0);
            if (rad_op_declared(b, "attn_paged_qrow_ahead"))
                op_ahead_row = attn("attn_paged_qrow_ahead", {w.qkv}, 0, 0);
        } else {
            op_bidi = attn("attn_paged", {w.q}, 0, 0);
            if (rad_op_declared(b, "attn_paged_ahead"))
                op_ahead = attn("attn_paged_ahead", {w.q}, 0, 0);
        }
    }

    /* The tree form over the decode rows: a verify block of 1 + n_spec rows a sequence, so the
     * split-KV band (q_len * gqa <= 64) covers it at every class here. In the row where the
     * prologue leaves q there, or directly over dense w.q on unfused KTQ layers (libr4d only
     * registers h512 and h256_gqa2 tree kernels under attn_paged_qrow_tree). */
    if (tree) {
        const int64_t thi = std::min<int64_t>(
            g.max_tok, std::max<int64_t>({ (int64_t)1, 64 / cls.gqa(), (int64_t)g.max_spec + 1 }));
        if (fused && op_qnr && rad_op_declared(b, "attn_paged_qrow_tree"))
            op_attn_tree = attn("attn_paged_qrow_tree", {w.qkv}, thi);
        else if (!fused && rad_op_declared(b, "attn_paged_qrow_tree"))
            op_attn_tree = attn("attn_paged_qrow_tree", {w.q}, thi);
        if (!op_attn_tree && rad_op_declared(b, "attn_paged_tree")) {
            op_attn_tree = attn("attn_paged_tree", {w.q}, thi);
            if (op_attn_tree && fused && op_qnr) op_tree_lift = lift(qd, w.q);
        }
    }

    /* With the cache store folded into the prologue where a library serves it
     * (qkv_norm_rope_kv_store: the same prologue, then kv_store of the finished k and v from the
     * same launch, byte for byte), one launch a layer fewer. Declared after the attention ops,
     * since its block_size comes off the resolved attention kernel (rad_kv_block_size), and
     * issued in place of op_qnr and op_kv. */
    if (op_qnr && rad_op_declared(b, "qkv_norm_rope_kv_store")) {
        op_qnr_kv = RAD_OP_OPT(b, "qkv_norm_rope_kv_store",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", cls.head_dim),
                                 RAD_INT("n_head", cls.n_head), RAD_INT("n_head_kv", cls.n_head_kv),
                                 RAD_F64("theta", cls.theta), RAD_F64("eps", g.eps),
                                 RAD_F64("scale", cls.scale), RAD_STR("mode", "neox"),
                                 RAD_INT("rotary_dim", cls.n_rot),
                                 RAD_STR("ladder", cls.head_ladder ? "head" : "rotary"),
                                 RAD_F64("wadd", g.wadd_qk), RAD_INT("v_from_k", cls.has_v ? 0 : 1),
                                 RAD_STR("dtype", g.dtype),
                                 RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                 RAD_STR("kv_dtype", g.kv_dtype)),
                      RAD_WEIGHTS(w_qn, w_kn));
        if (op_qnr_kv) op_qnr_kv = qnr_rw(op_qnr_kv);
    }
    if (w.rope_cs && !g.rope_mc && g.yarn.factor == 0.0f &&
        (cls.head_dim == 256 || cls.head_dim == 512) &&
        (cls.n_rot == cls.head_dim || cls.head_ladder) &&
        rad_op_declared(b, "g4_qkv_norm_rope_kv")) {
        op_qnr_kv_fast = RAD_OP_OPT(b, "g4_qkv_norm_rope_kv",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", cls.head_dim),
                                      RAD_INT("n_head", cls.n_head), RAD_INT("n_head_kv", cls.n_head_kv),
                                      RAD_F64("eps", g.eps), RAD_INT("rotary_dim", cls.n_rot),
                                      RAD_STR("ladder", cls.head_ladder ? "head" : "rotary"),
                                      RAD_F64("wadd", g.wadd_qk), RAD_INT("v_from_k", cls.has_v ? 0 : 1),
                                      RAD_STR("dtype", g.dtype), RAD_INT("v_norm", 1),
                                      RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                      RAD_STR("kv_dtype", g.kv_dtype)),
                           RAD_WEIGHTS(w_qn, w_kn));
        if (op_qnr_kv_fast && rad_op_resolved(b, op_qnr_kv_fast)) {
            if (fused && op_qnr) op_qnr_kv_fast = rw(b, op_qnr_kv_fast, {w.qkv, w.rope_cs}, {w.qkv});
            else if (cls.has_v)  op_qnr_kv_fast = rw(b, op_qnr_kv_fast, {w.q, w.k, w.v, w.rope_cs}, {w.q});
            else                 op_qnr_kv_fast = rw(b, op_qnr_kv_fast, {w.q, w.k, w.rope_cs}, {w.q});
        } else {
            op_qnr_kv_fast = 0;
        }
    }
    /* On a fused layer with the one-op prologue, k and v are stored from the row (kv_store takes
     * them at their own pitches); a k_eq_v class's v is its own buffer either way. Declared when
     * op_qnr_kv did not resolve, or on the last layer (need_kv_only) for FV-A3 R == 0 store_kv. */
    if ((!op_qnr_kv && !op_qnr_kv_fast) || (need_kv_only && !fused)) {
        op_kv = RAD_OP(b, "kv_store",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", cls.head_dim),
                               RAD_INT("n_head_kv", cls.n_head_kv),
                               RAD_INT("block_size", rad_kv_block_size(b, kv)),
                               RAD_STR("kv_dtype", g.kv_dtype)),
                    RAD_NOWEIGHTS);
        if (!(fused && op_qnr)) op_kv = rw(b, op_kv, {w.k, w.v}, {});
        else if (cls.has_v)     op_kv = rw(b, op_kv, {w.qkv}, {});
        else                    op_kv = rw(b, op_kv, {w.qkv, w.v}, {});
    }

    /* o_proj is column-sharded: the rank's partial sum is reduced first, then normed. */
    if (g.world > 1)
        op_ar = rw(b, RAD_OP(b, "all_reduce",
                   RAD_PARAMS(RAD_INT("world_size", g.world), RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                              RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                              RAD_INT("min_bytes", g.wire_min_bytes)),
                   RAD_NOWEIGHTS),
                  {w.h}, {w.h});

    /* The second norm: the reduced attention output is normed before the residual add. */
    op_post = rw(b, RAD_OP(b, "rmsnorm",
                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                            RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
                 RAD_WEIGHTS(w_post)),
                {w.h}, {w.h});

    op_add = rw(b, RAD_OP(b, "add",
               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
               RAD_NOWEIGHTS),
              {w.x, w.h}, {w.x});
    const bool have_attn = op_attn || op_attn_row;
    const bool have_kv = op_qnr_kv_fast || op_qnr_kv || op_kv;
    if (!op_norm || !op_vn || !op_qn || !op_kn || !op_rq || !op_rk || !have_attn || !have_kv ||
        !op_post || !op_add || (g.world > 1 && !op_ar))
        return RAD_E_INVAL;
    return RAD_OK;
}

/* A KV-shared layer (transformers' Gemma4TextAttention with is_kv_shared_layer): q_proj, the per-head
 * q norm and the class's rotary, attention over the source layer's cache, o_proj and the two norms.
 * No k or v projection, no k or v norm and no cache store: the source layer, earlier in the same
 * step, wrote the keys and values these queries read. The checkpoint's k_proj / v_proj / k_norm of
 * these layers (the "frozen shared kv" file) are unused, as in the reference. */
int Gemma4Attn::declare_shared(RadBuilder* b, Names& nm, const char* pre) {
    const int l = layer;
    const int64_t qd = cls.q_dim();
    fused = false;
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l),      nm.ckpt("%s.%lld.input_layernorm.weight",   pre, (long long)l)));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q_norm.weight", l),    nm.ckpt("%s.%lld.self_attn.q_norm.weight",   pre, (long long)l)));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_post_norm.weight", l), nm.ckpt("%s.%lld.post_attention_layernorm.weight", pre, (long long)l)));
    w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_BF16, {g.n_embd},
                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_qn = decl_w(b, nm.f("blk.%d.attn_q_norm.weight", l), RAD_BF16, {cls.head_dim},
                 RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_post = decl_w(b, nm.f("blk.%d.attn_post_norm.weight", l), RAD_BF16, {g.n_embd},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    RAD_ARCH_TRY(ln_q.declare(b, nm, g, nm.f("blk.%d.attn_q", l),
                              { nm.ckpt("%s.%lld.self_attn.q_proj.weight", pre, (long long)l) },
                              qd, g.n_embd, RAD_SHARD_ROW, grp_layer(l), w.h, w.q,
                              {}, nullptr, true));
    /* Fold rmsnorm + xb when aq_norm_pre is set; otherwise declare pre="none" without standalone xb
     * (zero overhead at T=1..16) while reserving xb width so sandwich ktqi_actq and int8_verify /
     * prefill actq serve KV-shared layers on E2B/E4B. */
    if (w.aq && ln_q.ktq) {
        const bool prev_f16w = w.aq->allow_f16_weights;
        w.aq->allow_f16_weights = true;
        int rc_aqq = RAD_OK;
        if (w.aq_norm_pre) {
            rc_aqq = aq_qkv.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd, g.act_dtype,
                                    { &ln_q.xw }, w.aq, w.x, 0, w_norm, 0);
        } else {
            rc_aqq = aq_qkv.declare(b, g.max_tok, g.n_embd, "none", 0.0, 0.0, g.act_dtype,
                                    { &ln_q.xw }, w.aq, w.h, 0, 0, 0,
                                    /*allow_xb=*/false, /*limit=*/0.0, /*reserve_xb=*/true);
        }
        w.aq->allow_f16_weights = prev_f16w;
        RAD_ARCH_TRY(rc_aqq);
    }
    RAD_ARCH_TRY(ln_q.finalize_ktq_proj(b, g, w.h, w.q, aq_qkv.any() ? &aq_qkv : nullptr, 0));
    RAD_ARCH_TRY(ln_o.declare(b, nm, g, nm.f("blk.%d.attn_o", l),
                              { nm.ckpt("%s.%lld.self_attn.o_proj.weight", pre, (long long)l) },
                              g.n_embd, qd, RAD_SHARD_COL, grp_layer(l), w.attn, w.h,
                              {}, nullptr, true));
    /* Single-consumer o_proj AQ (no xb at T=1): enables int8_verify / i8g128 wcache on attn_o. */
    if (w.aq && ln_o.ktq &&
        (rad::ktq::ktq_kernel_opts().int8_verify || rad::ktq::ktq_aq_i8g128_weight(ln_o.xw))) {
        RAD_ARCH_TRY(aq_o.declare(b, g.max_tok, qd, "none", 0.0, 0.0, g.act_dtype,
                                  { &ln_o.xw }, w.aq, w.attn, 0, 0, 0, /*allow_xb=*/false));
    }
    RAD_ARCH_TRY(ln_o.finalize_ktq_proj(b, g, w.attn, w.h, aq_o.op ? &aq_o : nullptr, 0));
    op_norm = rw(b, RAD_OP(b, "rmsnorm",
                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                             RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
                  RAD_WEIGHTS(w_norm)),
                 {w.x}, {w.h});
    if (ln_q.i8h && !ln_q.shared_in && std::strcmp(g.dtype, "bf16") == 0 &&
        (g.n_embd % ln_q.i8h_group) == 0 && rad_op_declared(b, "rmsnorm_had_quant_i8g")) {
        op_norm_i8h = RAD_OP_OPT(b, "rmsnorm_had_quant_i8g",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                     RAD_F64("eps", g.eps), RAD_INT("group", ln_q.i8h_group),
                                     RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd)),
                          RAD_WEIGHTS(w_norm));
        if (op_norm_i8h && rad_op_resolved(b, op_norm_i8h))
            op_norm_i8h = rw(b, op_norm_i8h, {w.x}, {ln_q.q8, ln_q.s8});
        else
            op_norm_i8h = 0;
    }
    op_qn = rw(b, RAD_OP(b, "rmsnorm",
               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * cls.n_head), RAD_INT("n", cls.head_dim),
                          RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
               RAD_WEIGHTS(w_qn)),
             {w.q}, {w.q});
    op_rq = rw(b, RAD_OP(b, "rope",
                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", cls.head_dim),
                            RAD_INT("n_head", cls.n_head), RAD_INT("n_head_kv", 0),
                            RAD_F64("theta", cls.theta), RAD_F64("scale", cls.scale),
                            RAD_STR("mode", "neox"), RAD_INT("rotary_dim", cls.n_rot),
                            RAD_STR("ladder", cls.head_ladder ? "head" : "rotary")),
                 RAD_NOWEIGHTS),
                {w.q}, {w.q});
    const bool qnr_hd_ok = cls.head_dim == 128 || cls.head_dim == 256 || cls.head_dim == 512;
    if (!g.rope_mc && g.yarn.factor == 0.0f && std::strcmp(g.dtype, "bf16") == 0 && qnr_hd_ok &&
        rad_op_declared(b, "q_norm_rope")) {
        op_qnr_only = RAD_OP_OPT(b, "q_norm_rope",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", cls.head_dim),
                                     RAD_INT("n_head", cls.n_head), RAD_F64("theta", cls.theta),
                                     RAD_F64("eps", g.eps), RAD_F64("scale", cls.scale),
                                     RAD_STR("mode", "neox"), RAD_INT("rotary_dim", cls.n_rot),
                                     RAD_STR("ladder", cls.head_ladder ? "head" : "rotary"),
                                     RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
                          RAD_WEIGHTS(w_qn));
        if (op_qnr_only && rad_op_resolved(b, op_qnr_only))
            op_qnr_only = rw(b, op_qnr_only, {w.q}, {w.q});
        else
            op_qnr_only = 0;
    }
    auto decl_shared_attn = [&](const char* op) {
        return rw(b, RAD_OP(b, op,
                            RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                       RAD_INT("head_dim", cls.head_dim),
                                       RAD_INT("gqa", cls.gqa()), RAD_INT("causal", 1),
                                       RAD_INT("window", cls.window), RAD_INT("n_head", cls.n_head),
                                       RAD_INT("block_size", RAD_KV_BLOCK),
                                       RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                       RAD_F64("scale", 1.0),
                                       RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                            RAD_NOWEIGHTS),
                  {w.q}, {w.attn});
    };
    if (cls.head_dim > 256 && rad_op_declared(b, "attn_paged_qrow"))
        op_attn = decl_shared_attn("attn_paged_qrow");
    if (!op_attn) op_attn = decl_shared_attn("attn_paged");
    if (want_bidi) {
        auto bidi = [&](const char* op) {
            return rw(b, RAD_OP(b, op,
                          RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                     RAD_INT("head_dim", cls.head_dim),
                                     RAD_INT("gqa", cls.gqa()), RAD_INT("causal", 0),
                                     RAD_INT("window", cls.window), RAD_INT("n_head", cls.n_head),
                                     RAD_INT("block_size", RAD_KV_BLOCK),
                                     RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                     RAD_F64("scale", 1.0),
                                     RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                          RAD_NOWEIGHTS),
                       {w.q}, {w.attn});
        };
        op_bidi = bidi("attn_paged");
        if (rad_op_declared(b, "attn_paged_ahead"))
            op_ahead = bidi("attn_paged_ahead");
    }
    if (g.world > 1)
        op_ar = rw(b, RAD_OP(b, "all_reduce",
                   RAD_PARAMS(RAD_INT("world_size", g.world), RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                              RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                              RAD_INT("min_bytes", g.wire_min_bytes)),
                   RAD_NOWEIGHTS),
                  {w.h}, {w.h});
    op_post = rw(b, RAD_OP(b, "rmsnorm",
                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                            RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
                 RAD_WEIGHTS(w_post)),
                {w.h}, {w.h});
    op_add = rw(b, RAD_OP(b, "add",
               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
               RAD_NOWEIGHTS),
              {w.x, w.h}, {w.x});
    return (op_norm && op_qn && op_rq && op_attn && op_post && op_add && (g.world == 1 || op_ar))
               ? RAD_OK
               : RAD_E_INVAL;
}

/* ---- Prefetch beside the reductions (prefetch_beside, rad_arch.h). The all-reduce in front of
 * each GEMM leaves the card's memory idle for its round trip (~20 us at a DFlash2 verify's rows on
 * 4x R9700), so the trunk reads the next GEMM's leading bytes in that window -- gate_up's after
 * o_proj, the next layer's q|k|v after down_proj -- and the GEMM finds them in the 64 MB on-die
 * cache. The attention leaves it mostly idle too at a verify's few rows and a chat's context, so
 * down_proj's weight is read beside it, after q|k|v. On four cards (a microbenchmark of the
 * two-shot and a GEMM-like stream of a cold 29 MB weight) 16 MB read beside the reduction took a
 * layer from 84.0 us to 70.1; read on the same lane it gained nothing. */

/* The height prefetch_beside judges a trunk step by: its rows on a decode step (decode and verify
 * rows only), and none at all on one that carries a prompt's rows (rad_arch.h, kPrefetchRows): the
 * row ceiling keeps long prefills out, and this keeps out the short ones it would let in. */
static int64_t prefetch_height(const RadBatch* batch) {
    return batch->phase == RAD_PHASE_DECODE ? batch->n_tok : INT64_MAX;
}

void Gemma4Attn::step(RadCtx* c, const RadBatch* batch, bool entry_done, bool tail_fused,
                      bool ar_fused, const rad::ktq::KtqAq* aq_in, bool norm_done,
                      bool i8h_ready, const rad::ktq::KtqNtPrep* prep_in) const {
    const bool q8_done = step_front(c, batch, entry_done, aq_in, norm_done, i8h_ready, prep_in);
    step_back(c, batch, batch->n_tok, tail_fused, ar_fused, q8_done);
}

bool Gemma4Attn::step_front(RadCtx* c, const RadBatch* batch, bool entry_done,
                            const rad::ktq::KtqAq* aq_in, bool norm_done, bool i8h_ready,
                            const rad::ktq::KtqNtPrep* prep_in, bool allow_q8) const {
    const int64_t T = batch->n_tok;

    if (shared) {
        if (entry_done) {
            const rad::ktq::KtqAq* aqi = aq_in ? aq_in : (aq_qkv.g == 0 ? aq_qkv.issue(c, T) : nullptr);
            ln_q.gemm(c, w.q, T, aqi, nullptr, i8h_ready);
        } else if (norm_done) {
            const rad::ktq::KtqAq* aqi = aq_in ? aq_in : (aq_qkv.g == 0 ? aq_qkv.issue(c, T) : nullptr);
            ln_q.step(c, w.h, w.q, T, aqi);
        } else if (op_norm_i8h) {
            RAD_ISSUE_N(c, op_norm_i8h, T, brows(w.x, T), RAD_NONE, RAD_W(w_norm),
                        brows(ln_q.q8, T), brows(ln_q.s8, T), RAD_NONE);
            ln_q.gemm(c, w.q, T, nullptr, nullptr, /*i8h_ready=*/true);
        } else if (aq_qkv.g != 0) {
            const rad::ktq::KtqAq* aqi = aq_qkv.issue(c, T);
            if (!aqi) RAD_ISSUE(c, op_norm, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
            ln_q.step(c, w.h, w.q, T, aqi);
        } else {
            RAD_ISSUE(c, op_norm, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
            const rad::ktq::KtqAq* aqi = aq_qkv.issue(c, T);
            ln_q.step(c, w.h, w.q, T, aqi);
        }
    } else if (fused) {
        if (!entry_done && !norm_done && op_norm_i8h) {
            RAD_ISSUE_N(c, op_norm_i8h, T, brows(w.x, T), RAD_NONE, RAD_W(w_norm),
                        brows(ln_qkv.q8, T), brows(ln_qkv.s8, T), RAD_NONE);
            ln_qkv.gemm(c, w.qkv, T, nullptr, nullptr, /*i8h_ready=*/true);
        } else {
            if (!entry_done && !norm_done) RAD_ISSUE(c, op_norm, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
            if (entry_done) ln_qkv.gemm(c, w.qkv, T, nullptr, nullptr, i8h_ready);
            else            ln_qkv.step(c, w.h, w.qkv, T);
        }
    } else if (entry_done) {
        const rad::ktq::KtqAq* aqi = aq_in ? aq_in : (aq_qkv.g == 0 ? aq_qkv.issue(c, T) : nullptr);
        const rad::ktq::KtqNtPrep* prepi = prep_in ? prep_in
                                                   : (aqi ? nullptr : prep_qkv.issue_plain(c, T));
        ln_q.gemm(c, w.q, T, aqi, prepi, i8h_ready);
        ln_k.gemm(c, w.k, T, aqi, prepi, i8h_ready);
        if (cls.has_v) ln_v.gemm(c, w.v, T, aqi, prepi, i8h_ready);
    } else if (norm_done) {
        const rad::ktq::KtqAq* aqi = aq_in ? aq_in : (aq_qkv.g == 0 ? aq_qkv.issue(c, T) : nullptr);
        const rad::ktq::KtqNtPrep* prepi = prep_in ? prep_in
                                                   : (aqi ? nullptr : prep_qkv.issue_plain(c, T));
        ln_q.step(c, w.h, w.q, T, aqi, prepi);
        ln_k.step(c, w.h, w.k, T, aqi, prepi);
        if (cls.has_v) ln_v.step(c, w.h, w.v, T, aqi, prepi);
    } else if (op_norm_i8h) {
        RAD_ISSUE_N(c, op_norm_i8h, T, brows(w.x, T), RAD_NONE, RAD_W(w_norm),
                    brows(ln_q.q8, T), brows(ln_q.s8, T), RAD_NONE);
        ln_q.gemm(c, w.q, T, nullptr, nullptr, /*i8h_ready=*/true);
        ln_k.gemm(c, w.k, T, nullptr, nullptr, /*i8h_ready=*/true);
        if (cls.has_v) ln_v.gemm(c, w.v, T, nullptr, nullptr, /*i8h_ready=*/true);
    } else {
        const rad::ktq::KtqAq* aqi = nullptr;
        const rad::ktq::KtqNtPrep* prepi = nullptr;
        if (aq_qkv.g != 0) {
            aqi = aq_qkv.issue(c, T);
            if (!aqi) prepi = prep_qkv.issue(c, T);
            if (!aqi && !prepi) RAD_ISSUE(c, op_norm, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
        } else if (prep_qkv.g != 0) {
            prepi = prep_qkv.issue(c, T);
            if (!prepi) {
                RAD_ISSUE(c, op_norm, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
                aqi = aq_qkv.issue(c, T);
            }
        } else {
            RAD_ISSUE(c, op_norm, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
            aqi = aq_qkv.issue(c, T);
            if (!aqi) prepi = prep_qkv.issue(c, T);
        }
        ln_q.step(c, w.h, w.q, T, aqi, prepi);
        ln_k.step(c, w.h, w.k, T, aqi, prepi);
        if (cls.has_v) ln_v.step(c, w.h, w.v, T, aqi, prepi);
    }
    prefetch_beside(c, op_pfd, pfd_w, prefetch_height(batch));
    return attend(c, batch, allow_q8);
}

void Gemma4Attn::step_back(RadCtx* c, const RadBatch* batch, int64_t T, bool tail_fused,
                           bool ar_fused, bool q8_done) const {
    if (q8_done) {
        ln_o.gemm(c, w.h, T);
    } else {
        const rad::ktq::KtqAq* aqo = aq_o.issue(c, T);
        ln_o.step(c, w.attn, w.h, T, aqo);
    }
    prefetch_beside(c, op_pf, pf_w, prefetch_height(batch));
    /* The all-reduce comes before the post-norm: o_proj is column-sharded, so each rank holds a
     * partial sum, and the norm is of the whole output (sum_r rmsnorm(p_r) != rmsnorm(sum_r p_r)). */
    if (op_ar && !(tail_fused && ar_fused)) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
    if (tail_fused) return;
    RAD_ISSUE_N(c, op_post, T, brows(w.h, T), RAD_W(w_post), brows(w.h, T));
    RAD_ISSUE_N(c, op_add, T, brows(w.x, T), brows(w.h, T), brows(w.x, T));
}

void Gemma4Attn::store_kv(RadCtx* c, const RadBatch* batch, bool entry_done,
                          const rad::ktq::KtqAq* aq_in, bool i8h_ready,
                          const rad::ktq::KtqNtPrep* prep_in) const {
    if (shared) return;
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot = kvb ? kvb->slot_mapping : nullptr;
    const int64_t T = batch->n_tok;
    const int64_t qd = cls.q_dim(), kvd = cls.kv_dim();
    if (fused) {
        if (!entry_done && op_norm_i8h) {
            RAD_ISSUE_N(c, op_norm_i8h, T, brows(w.x, T), RAD_NONE, RAD_W(w_norm),
                        brows(ln_qkv.q8, T), brows(ln_qkv.s8, T), RAD_NONE);
            ln_qkv.gemm(c, w.qkv, T, nullptr, nullptr, /*i8h_ready=*/true);
        } else {
            if (!entry_done) RAD_ISSUE(c, op_norm, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
            if (entry_done) ln_qkv.gemm(c, w.qkv, T, nullptr, nullptr, i8h_ready);
            else            ln_qkv.step(c, w.h, w.qkv, T);
        }
        const bool row = op_qnr != 0;
        const RadOperand Q = row ? bcol(w.qkv, 0, qd, T) : brows(w.q, T);
        const RadOperand K = row ? bcol(w.qkv, qd, kvd, T) : brows(w.k, T);
        const RadOperand V = row && cls.has_v ? bcol(w.qkv, qd + kvd, kvd, T) : brows(w.v, T);
        if (op_qnr_kv_fast) {
            RAD_ISSUE(c, op_qnr_kv_fast, Q, K, cls.has_v ? V : RAD_NONE, brows(w.rope_cs, T),
                      RAD_W(w_qn), RAD_W(w_kn), praw(slot, RAD_I32, T), kv_cache(kv, layer));
            return;
        }
        if (op_qnr_kv) {
            RAD_ISSUE(c, op_qnr_kv, Q, K, V, rope_posmc(g, batch, T), RAD_W(w_qn), RAD_W(w_kn),
                      praw(slot, RAD_I32, T), kv_cache(kv, layer));
            return;
        }
        if (op_qnr) {
            RAD_ISSUE(c, op_qnr, Q, K, V, rope_posmc(g, batch, T), RAD_W(w_qn), RAD_W(w_kn));
        } else {
            RAD_ISSUE_N(c, op_lift_k, T, bcol(w.qkv, qd, kvd, T), brows(w.k, T));
            if (cls.has_v) RAD_ISSUE_N(c, op_lift_v, T, bcol(w.qkv, qd + kvd, kvd, T), brows(w.v, T));
            RAD_ISSUE_N(c, op_vn, T * cls.n_head_kv, brows(cls.has_v ? w.v : w.k, T), brows(w.v, T));
            RAD_ISSUE_N(c, op_kn, T * cls.n_head_kv, brows(w.k, T), RAD_W(w_kn), brows(w.k, T));
            RAD_ISSUE(c, op_rk, brows(w.k, T), rope_posmc(g, batch, T));
        }
        RAD_ISSUE(c, op_kv, K, V, praw(slot, RAD_I32, T), kv_cache(kv, layer));
        return;
    }
    if (entry_done) {
        const rad::ktq::KtqAq* aqi = aq_in ? aq_in : (aq_qkv.g == 0 ? aq_qkv.issue(c, T) : nullptr);
        const rad::ktq::KtqNtPrep* prepi = prep_in ? prep_in
                                                   : (aqi ? nullptr : prep_qkv.issue_plain(c, T));
        if (ln_q.i8h && !ln_q.shared_in && !i8h_ready)
            RAD_ISSUE_N(c, ln_q.op_q, T, brows(w.h, T), brows(ln_q.q8, T), brows(ln_q.s8, T));
        ln_k.gemm(c, w.k, T, aqi, prepi, /*i8h_ready=*/true);
        if (cls.has_v) ln_v.gemm(c, w.v, T, aqi, prepi, /*i8h_ready=*/true);
    } else if (op_norm_i8h) {
        RAD_ISSUE_N(c, op_norm_i8h, T, brows(w.x, T), RAD_NONE, RAD_W(w_norm),
                    brows(ln_q.q8, T), brows(ln_q.s8, T), RAD_NONE);
        ln_k.gemm(c, w.k, T, nullptr, nullptr, /*i8h_ready=*/true);
        if (cls.has_v) ln_v.gemm(c, w.v, T, nullptr, nullptr, /*i8h_ready=*/true);
    } else {
        const rad::ktq::KtqAq* aqi = nullptr;
        const rad::ktq::KtqNtPrep* prepi = nullptr;
        if (aq_qkv.g != 0) {
            aqi = aq_qkv.issue(c, T);
            if (!aqi) prepi = prep_qkv.issue(c, T);
            if (!aqi && !prepi) RAD_ISSUE(c, op_norm, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
        } else if (prep_qkv.g != 0) {
            prepi = prep_qkv.issue(c, T);
            if (!prepi) {
                RAD_ISSUE(c, op_norm, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
                aqi = aq_qkv.issue(c, T);
            }
        } else {
            RAD_ISSUE(c, op_norm, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
            aqi = aq_qkv.issue(c, T);
            if (!aqi) prepi = prep_qkv.issue(c, T);
        }
        if (ln_q.i8h && !ln_q.shared_in)
            RAD_ISSUE_N(c, ln_q.op_q, T, brows(w.h, T), brows(ln_q.q8, T), brows(ln_q.s8, T));
        ln_k.step(c, w.h, w.k, T, aqi, prepi);
        if (cls.has_v) ln_v.step(c, w.h, w.v, T, aqi, prepi);
    }
    /* Normalise v first: on a k_eq_v class v derives from the raw k, before k_norm rewrites it. */
    RAD_ISSUE_N(c, op_vn, T * cls.n_head_kv, brows(cls.has_v ? w.v : w.k, T), brows(w.v, T));
    RAD_ISSUE_N(c, op_kn, T * cls.n_head_kv, brows(w.k, T), RAD_W(w_kn), brows(w.k, T));
    RAD_ISSUE(c, op_rk, brows(w.k, T), rope_posmc(g, batch, T));
    RAD_ISSUE(c, op_kv, brows(w.k, T), brows(w.v, T), praw(slot, RAD_I32, T), kv_cache(kv, layer));
}

void Gemma4Attn::project(RadCtx* c, int64_t r0, int64_t n, bool entry_done,
                         const rad::ktq::KtqAq* aq_in, bool i8h_ready,
                         const rad::ktq::KtqNtPrep* prep_in, bool norm_done) const {
    if (fused) {
        if (!entry_done && !norm_done && op_norm_i8h) {
            RAD_ISSUE_N(c, op_norm_i8h, n, brow_slice(w.x, r0, n, g.n_embd), RAD_NONE,
                        RAD_W(w_norm), brow_slice(ln_qkv.q8, r0, n, g.n_embd),
                        brow_slice(ln_qkv.s8, r0, n, ln_qkv.scale_w()), RAD_NONE);
            ln_qkv.gemm_rows(c, w.qkv, r0, n, nullptr, -1, nullptr, /*i8h_ready=*/true);
            return;
        }
        if (!entry_done && !norm_done)
            RAD_ISSUE_N(c, op_norm, n, brow_slice(w.x, r0, n, g.n_embd), RAD_W(w_norm),
                        brow_slice(w.h, r0, n, g.n_embd));
        if (entry_done) ln_qkv.gemm_rows(c, w.qkv, r0, n, nullptr, -1, nullptr, i8h_ready);
        else            ln_qkv.step_rows(c, w.h, w.qkv, r0, n);
        return;
    }
    if (!entry_done && !norm_done && !aq_in && op_norm_i8h) {
        RAD_ISSUE_N(c, op_norm_i8h, n, brow_slice(w.x, r0, n, g.n_embd), RAD_NONE,
                    RAD_W(w_norm), brow_slice(ln_q.q8, r0, n, g.n_embd),
                    brow_slice(ln_q.s8, r0, n, ln_q.scale_w()), RAD_NONE);
        ln_q.gemm_rows(c, w.q, r0, n, nullptr, -1, nullptr, /*i8h_ready=*/true);
        if (shared) return;
        ln_k.gemm_rows(c, w.k, r0, n, nullptr, -1, nullptr, /*i8h_ready=*/true);
        if (cls.has_v) ln_v.gemm_rows(c, w.v, r0, n, nullptr, -1, nullptr, /*i8h_ready=*/true);
        return;
    }
    const rad::ktq::KtqAq* aqi = aq_in;
    const rad::ktq::KtqNtPrep* prepi = prep_in;
    if (!aqi && !prepi && (entry_done || norm_done)) {
        aqi = aq_qkv.g == 0 ? aq_qkv.issue_rows(c, r0, n) : nullptr;
        if (!aqi) prepi = prep_qkv.issue_plain_rows(c, r0, n);
    } else if (!aqi && !prepi && aq_qkv.g != 0) {
        aqi = aq_qkv.issue_rows(c, r0, n);
        if (!aqi) prepi = prep_qkv.issue_rows(c, r0, n);
        if (!aqi && !prepi)
            RAD_ISSUE_N(c, op_norm, n, brow_slice(w.x, r0, n, g.n_embd), RAD_W(w_norm),
                        brow_slice(w.h, r0, n, g.n_embd));
    } else if (!aqi && !prepi && prep_qkv.g != 0) {
        prepi = prep_qkv.issue_rows(c, r0, n);
        if (!prepi) {
            RAD_ISSUE_N(c, op_norm, n, brow_slice(w.x, r0, n, g.n_embd), RAD_W(w_norm),
                        brow_slice(w.h, r0, n, g.n_embd));
            aqi = aq_qkv.issue_rows(c, r0, n);
        }
    } else if (!aqi && !prepi) {
        RAD_ISSUE_N(c, op_norm, n, brow_slice(w.x, r0, n, g.n_embd), RAD_W(w_norm),
                    brow_slice(w.h, r0, n, g.n_embd));
        aqi = aq_qkv.issue_rows(c, r0, n);
        if (!aqi) prepi = prep_qkv.issue_rows(c, r0, n);
    }
    if (shared) {
        if (entry_done) ln_q.gemm_rows(c, w.q, r0, n, aqi, -1, nullptr, i8h_ready);
        else            ln_q.step_rows(c, w.h, w.q, r0, n, aqi, -1, nullptr, i8h_ready);
        return;
    }
    if (entry_done) {
        ln_q.gemm_rows(c, w.q, r0, n, aqi, -1, prepi, i8h_ready);
        ln_k.gemm_rows(c, w.k, r0, n, aqi, -1, prepi, i8h_ready);
        if (cls.has_v) ln_v.gemm_rows(c, w.v, r0, n, aqi, -1, prepi, i8h_ready);
    } else {
        ln_q.step_rows(c, w.h, w.q, r0, n, aqi, -1, prepi, i8h_ready);
        ln_k.step_rows(c, w.h, w.k, r0, n, aqi, -1, prepi, i8h_ready);
        if (cls.has_v) ln_v.step_rows(c, w.h, w.v, r0, n, aqi, -1, prepi, i8h_ready);
    }
}

void Gemma4Attn::out_proj(RadCtx* c, int64_t r0, int64_t n, bool q8_done) const {
    if (q8_done) {
        ln_o.gemm_rows(c, w.h, r0, n);
    } else {
        const rad::ktq::KtqAq* aqo = aq_o.issue_rows(c, r0, n);
        ln_o.step_rows(c, w.attn, w.h, r0, n, aqo);
    }
}

bool Gemma4Attn::attend(RadCtx* c, const RadBatch* batch, bool allow_q8) const {
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
    const int32_t* table = kvb ? kvb->block_table  : nullptr;
    const int32_t* used  = kvb ? kvb->seqused      : nullptr;
    const int64_t T = batch->n_tok;
    const int64_t qd = cls.q_dim(), kvd = cls.kv_dim();
    if (shared) {
        /* q only: fused q_norm_rope where served, else separate q_norm + rotary, then attention
         * over the source layer's cache. */
        if (op_qnr_only) {
            RAD_ISSUE_N(c, op_qnr_only, T, brows(w.q, T), rope_posmc(g, batch, T), RAD_W(w_qn));
        } else {
            RAD_ISSUE_N(c, op_qn, T * cls.n_head, brows(w.q, T), RAD_W(w_qn), brows(w.q, T));
            RAD_ISSUE(c, op_rq, brows(w.q, T), rope_posmc(g, batch, T));
        }
        RAD_ISSUE_N(c, op_attn, batch->max_q_len,
                    brows(w.q, T), kv_cache(kv, kv_layer),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq),
                    RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                    brows(w.attn, T));
        attend_bidi(c, batch, true);
        return false;
    }
    /* q, k and v where the prologue works on them: their own buffers, or on a fused layer with the
     * one-op prologue the row's column slices (a k_eq_v class's v is its own buffer either way). */
    const bool row = fused && op_qnr;
    const RadOperand Q = row ? bcol(w.qkv, 0, qd, T) : brows(w.q, T);
    const RadOperand K = row ? bcol(w.qkv, qd, kvd, T) : brows(w.k, T);
    const RadOperand V = row && cls.has_v ? bcol(w.qkv, qd + kvd, kvd, T) : brows(w.v, T);

    if (op_qnr_kv_fast) {
        RAD_ISSUE(c, op_qnr_kv_fast, Q, K, cls.has_v ? V : RAD_NONE, brows(w.rope_cs, T),
                  RAD_W(w_qn), RAD_W(w_kn), praw(slot, RAD_I32, T), kv_cache(kv, layer));
    } else if (op_qnr_kv) {
        RAD_ISSUE(c, op_qnr_kv, Q, K, V, rope_posmc(g, batch, T), RAD_W(w_qn), RAD_W(w_kn),
                  praw(slot, RAD_I32, T), kv_cache(kv, layer));
    } else if (op_qnr) {
        RAD_ISSUE(c, op_qnr, Q, K, V, rope_posmc(g, batch, T), RAD_W(w_qn), RAD_W(w_kn));
    } else {
        if (fused) {   /* the unfused five read q, k and v dense */
            RAD_ISSUE_N(c, op_lift_q, T, bcol(w.qkv, 0, qd, T), brows(w.q, T));
            RAD_ISSUE_N(c, op_lift_k, T, bcol(w.qkv, qd, kvd, T), brows(w.k, T));
            if (cls.has_v) RAD_ISSUE_N(c, op_lift_v, T, bcol(w.qkv, qd + kvd, kvd, T), brows(w.v, T));
        }
        /* Normalise v first: on a k_eq_v class v derives from the raw k, before k_norm rewrites it. */
        RAD_ISSUE_N(c, op_vn, T * cls.n_head_kv, brows(cls.has_v ? w.v : w.k, T), brows(w.v, T));
        RAD_ISSUE_N(c, op_qn, T * cls.n_head,    brows(w.q, T), RAD_W(w_qn), brows(w.q, T));
        RAD_ISSUE_N(c, op_kn, T * cls.n_head_kv, brows(w.k, T), RAD_W(w_kn), brows(w.k, T));

        RAD_ISSUE(c, op_rq, brows(w.q, T), rope_posmc(g, batch, T));
        RAD_ISSUE(c, op_rk, brows(w.k, T), rope_posmc(g, batch, T));
    }

    if (!op_qnr_kv_fast && !op_qnr_kv && op_kv) RAD_ISSUE(c, op_kv, K, V, praw(slot, RAD_I32, T), kv_cache(kv, layer));

    /* A tree step (rad_drafter_tree): every decode row's verify block sees, inside the block,
     * only that row's ancestors (RadBatch::spec_parent), so the decode rows go through the tree
     * form. On a step of decode rows alone that is the step's attention; beside a prefill chunk the
     * ordinary form runs over every row first and the tree form then rewrites the decode rows,
     * which come first (spec sec. 8). */
    const bool tree_step = op_attn_tree && batch->spec_parent && batch->draft_pass == 0 &&
                           batch->n_seq_decode > 0;
    const bool use_q8 = allow_q8 && op_attn_q8 && !tree_step && !(batch->n_bidi > 0 && bidi_ok());
    if (use_q8) {
        RAD_ISSUE_N(c, op_attn_q8, batch->max_q_len,
                    brows(w.q, T), kv_cache(kv, layer),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq),
                    RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                    brows(w.attn, T), brows(ln_o.q8, T), brows(ln_o.s8, T));
        return true;
    }
    bool q_dense = true;
    if (!tree_step || batch->n_seq_decode < batch->n_seq) {
        /* attn_paged reads q dense: one row of the row's slice is, a taller step copies q out. */
        rad_op a_op = op_attn;
        RadOperand a_q = brows(w.q, T);
        if (op_attn_row) {
            a_op = op_attn_row;
            a_q  = Q;
        } else if (op_attn_dec && batch->max_q_len <= dec_hi) {
            a_op = op_attn_dec;
            a_q  = Q;
            q_dense = false;
        } else if (row) {
            if (T == 1) { a_q = Q; q_dense = false; }
            else        RAD_ISSUE_N(c, op_lift_q, T, Q, brows(w.q, T));
        }
        RAD_ISSUE_N(c, a_op, batch->max_q_len,
                    a_q, kv_cache(kv, layer),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq),
                    RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                    brows(w.attn, T));
    }
    if (tree_step) {
        const int64_t Td = batch->n_tok_decode, Sd = batch->n_seq_decode;
        RadOperand tq = row ? bcol(w.qkv, 0, qd, Td) : brows(w.q, Td);
        if (op_tree_lift) {
            RAD_ISSUE_N(c, op_tree_lift, Td, bcol(w.qkv, 0, qd, Td), brows(w.q, Td));
            tq = brows(w.q, Td);
        }
        RAD_ISSUE_N(c, op_attn_tree, batch->max_q_len_decode,
                    tq, kv_cache(kv, layer),
                    praw2(table, RAD_I32, Sd, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, Sd),
                    RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, Sd + 1),
                    brows(w.attn, Td),
                    praw(batch->spec_parent, RAD_I32, Td));
    }
    attend_bidi(c, batch, q_dense);
    return false;
}

/* A run's rows (RadBatch::n_bidi) see every key of their run, later ones included: attention over
 * their sequence's cache up to the run's end without the causal bound, written over what the
 * causal pass left in their rows, on a sliding layer. Its window stays: (causal or the run) and
 * the window, as transformers' mask has it. The window bounds the keys behind a row; within it a
 * run's far end is in reach of every row up to the window's length, and a longer run is read with
 * attn_paged_ahead, whose window bounds the keys behind only. The keys are all in the cache: the
 * step stored its own, and a run's earlier rows are this step's or a prefix hit's. */
void Gemma4Attn::attend_bidi(RadCtx* c, const RadBatch* batch, bool q_dense) const {
    if (batch->n_bidi <= 0 || !bidi_ok()) return;
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* table = kvb ? kvb->block_table : nullptr;
    const int64_t pitch = kvb ? kvb->block_table_pitch : 0;
    const int64_t qd = cls.q_dim(), kvd = cls.kv_dim();
    const int64_t qkvd = qd + kvd + (cls.has_v ? kvd : 0);
    for (int64_t i = 0; i < batch->n_bidi; ++i) {
        const int64_t r0 = batch->bidi_row[i], n = batch->bidi_n[i], s = batch->bidi_seq[i];
        const RadOperand tb = praw2(table ? table + s * pitch : nullptr, RAD_I32, 1, pitch);
        const RadOperand used = praw(batch->bidi_used + i, RAD_I32, 1);
        const RadOperand out = brow_slice(w.attn, r0, n, qd);
        /* A run longer than the window has rows that miss its far end under a two-sided window;
         * transformers' mask bounds only the keys behind. */
        const bool ahead = n > cls.window;
        if (ahead && !(op_bidi_row ? op_ahead_row : op_ahead)) {
            rad_step_fail(c, "gemma4_ktq: bidirectional vision run exceeds sliding window and no "
                             "attn_paged_*_ahead kernel is available");
            return;
        }
        const rad_op bidi_row = ahead ? op_ahead_row : op_bidi_row;
        const rad_op bidi     = ahead ? op_ahead : op_bidi;
        if (op_bidi_row) {
            RAD_ISSUE_N(c, bidi_row, n, bcol_at(w.qkv, r0, qkvd, 0, qd, n),
                        kv_cache(kv, kv_layer), tb, used, RAD_NONE, RAD_NONE, RAD_NONE, out);
            continue;
        }
        if (!q_dense)
            RAD_ISSUE_N(c, op_lift_q, n, bcol_at(w.qkv, r0, qkvd, 0, qd, n),
                        brow_slice(w.q, r0, n, qd));
        RAD_ISSUE_N(c, bidi, n, brow_slice(w.q, r0, n, qd), kv_cache(kv, kv_layer), tb, used,
                    RAD_NONE, RAD_NONE, RAD_NONE, out);
    }
}

/* A slice's rows see exactly the keys they see in the whole step: the cache holds the step's
 * earlier rows (the slices run in order, each storing its own keys first), `used` ends the context
 * at the slice's last row, the kernel counts each row's position back from there, and the key
 * tiles start at the sequence's first key in both cases. The prologue is a row at a time. */
bool Gemma4Attn::attend_rows(RadCtx* c, const RadBatch* batch, int64_t r0, int64_t n,
                             RadOperand used) const {
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
    const int32_t* table = kvb ? kvb->block_table  : nullptr;
    const int64_t qd = cls.q_dim(), kvd = cls.kv_dim();
    const int64_t qkvd = qd + kvd + (cls.has_v ? kvd : 0);
    const bool row = fused && op_qnr;
    const RadOperand Q = row ? bcol_at(w.qkv, r0, qkvd, 0, qd, n) : brow_slice(w.q, r0, n, qd);
    const RadOperand K = row ? bcol_at(w.qkv, r0, qkvd, qd, kvd, n) : brow_slice(w.k, r0, n, kvd);
    const RadOperand V = row && cls.has_v ? bcol_at(w.qkv, r0, qkvd, qd + kvd, kvd, n)
                                          : brow_slice(w.v, r0, n, kvd);
    if (op_qnr_kv_fast) {
        RAD_ISSUE_N(c, op_qnr_kv_fast, n, Q, K, cls.has_v ? V : RAD_NONE,
                    brow_slice(w.rope_cs, r0, n, cls.n_rot), RAD_W(w_qn), RAD_W(w_kn),
                    praw(slot ? slot + r0 : nullptr, RAD_I32, n), kv_cache(kv, layer));
    } else {
        RAD_ISSUE_N(c, op_qnr_kv, n, Q, K, V,
                    praw(batch->positions ? batch->positions + r0 : nullptr, RAD_I32, n), RAD_W(w_qn),
                    RAD_W(w_kn), praw(slot ? slot + r0 : nullptr, RAD_I32, n), kv_cache(kv, layer));
    }
    if (op_attn_q8) {
        RAD_ISSUE_N(c, op_attn_q8, n, brow_slice(w.q, r0, n, qd), kv_cache(kv, layer),
                    praw2(table, RAD_I32, 1, kvb ? kvb->block_table_pitch : 0), used,
                    RAD_NONE, RAD_NONE, RAD_NONE,
                    brow_slice(w.attn, r0, n, qd),
                    brow_slice(ln_o.q8, r0, n, qd),
                    brow_slice(ln_o.s8, r0, n, ln_o.scale_w()));
        return true;
    }
    rad_op a_op = op_attn;
    RadOperand a_q = brow_slice(w.q, r0, n, qd);
    if (op_attn_row) {
        a_op = op_attn_row;
        a_q  = Q;
    } else if (row) {
        RAD_ISSUE_N(c, op_lift_q, n, Q, a_q);
    }
    RAD_ISSUE_N(c, a_op, n, a_q, kv_cache(kv, layer),
                praw2(table, RAD_I32, 1, kvb ? kvb->block_table_pitch : 0), used,
                RAD_NONE, RAD_NONE, RAD_NONE, brow_slice(w.attn, r0, n, qd));
    return false;
}

/* ---- the feed-forward: GELU (not SwiGLU), with a second norm on the down-projection output. */
struct Gemma4Mlp {
    struct Wire {
        rad_buf x = 0, h = 0, gu = 0, ffn = 0;
        rad::ktq::KtqAqBuf* aq = nullptr;
        rad::ktq::KtqNtPrepBuf* nt_prep = nullptr;
        bool aq_norm_pre = false;   /* true when G4Junction is off: fold rmsnorm into aq_gu */
    };

    Wire  w{};
    Geom  g{};              /* g.n_ff is this layer's width (double-wide layers are wider) */
    int   layer = 0;
    rad_weight w_norm = 0, w_post = 0;   /* the norms (always bf16) */
    G4Linear   ln_gu{}, ln_down{};      /* the GEMM weights (bf16 or w4a8) */
    rad::ktq::KtqAq aq_gu{}, aq_down{};   /* KTQ A8/xb quantisers for gate_up and down */
    rad::ktq::KtqNtPrep prep_gu{};        /* single-read 2-plane f16 rotation for stacked gate_up */
    rad_op op_norm = 0, op_norm_i8h = 0, op_act = 0, op_post = 0, op_ar = 0, op_add = 0;
    /* gelu_mul and down's quantiser as one, where it resolves (libr4d `gelu_mul_quant_i8`, or its
     * `_i8g` twin before a down_proj on quant_act_i8g's grid); not in an a4 down_proj's decode
     * band, which reads bf16 (gq_lo: the most rows that band takes, else 0) */
    rad_op  op_gq = 0;
    int64_t gq_lo = 0;
    /* the next layer's q|k|v read into the cache beside this block's all-reduce, or 0 (see
     * "Prefetch beside the reductions") */
    rad_op     op_pf = 0;
    rad_weight pf_w  = 0;

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire, const char* pre,
                 int64_t n_ff);
    void step(RadCtx* c, const RadBatch* batch, bool entry_done = false, bool tail_fused = false,
              bool ar_fused = false, const rad::ktq::KtqAq* aq_in = nullptr,
              bool i8h_ready = false, const rad::ktq::KtqNtPrep* prep_in = nullptr) const;
    void step_rows(RadCtx* c, const RadBatch* batch, int64_t T, bool entry_done = false,
                   bool tail_fused = false, bool ar_fused = false,
                   const rad::ktq::KtqAq* aq_in = nullptr, bool i8h_ready = false,
                   const rad::ktq::KtqNtPrep* prep_in = nullptr) const;
    /* For the prefill overlap, over rows [r0, r0 + n): the arm from the pair a junction wrote to
     * down_proj's partial in `h`, and the post-norm and add the last layer takes unfused. */
    void arm(RadCtx* c, int64_t r0, int64_t n, const rad::ktq::KtqAq* aq_in = nullptr,
             bool i8h_ready = false, const rad::ktq::KtqNtPrep* prep_in = nullptr) const;
    void tail(RadCtx* c, int64_t r0, int64_t n) const;
};

void Gemma4Mlp::arm(RadCtx* c, int64_t r0, int64_t n, const rad::ktq::KtqAq* aq_in,
                    bool i8h_ready, const rad::ktq::KtqNtPrep* prep_in) const {
    const int64_t F = g.n_ff;
    const rad::ktq::KtqAq* aqi = aq_in ? aq_in : (aq_gu.g == 0 ? aq_gu.issue_rows(c, r0, n) : nullptr);
    const rad::ktq::KtqNtPrep* prepi = prep_in ? prep_in
                                               : (aqi ? nullptr : prep_gu.issue_plain_rows(c, r0, n));
    ln_gu.gemm_rows(c, w.gu, r0, n, aqi, -1, prepi, i8h_ready);
    const rad::ktq::KtqAq* aqd = aq_down.issue_rows(c, r0, n);
    if (aqd) {
        ln_down.step_rows(c, w.ffn, w.h, r0, n, aqd);
    } else if (op_gq && n > gq_lo) {
        RAD_ISSUE_N(c, op_gq, n, brow_slice(w.gu, r0, n, 2 * F), brow_slice(ln_down.q8, r0, n, F),
                    brow_slice(ln_down.s8, r0, n, ln_down.scale_w()), RAD_NONE);
        ln_down.gemm_rows(c, w.h, r0, n);
    } else {
        RAD_ISSUE_N(c, op_act, n, brow_slice(w.gu, r0, n, 2 * F), brow_slice(w.ffn, r0, n, F));
        ln_down.step_rows(c, w.ffn, w.h, r0, n);
    }
}

void Gemma4Mlp::tail(RadCtx* c, int64_t r0, int64_t n) const {
    const int64_t E = g.n_embd;
    RAD_ISSUE_N(c, op_post, n, brow_slice(w.h, r0, n, E), RAD_W(w_post), brow_slice(w.h, r0, n, E));
    RAD_ISSUE_N(c, op_add, n, brow_slice(w.x, r0, n, E), brow_slice(w.h, r0, n, E),
                brow_slice(w.x, r0, n, E));
}

int Gemma4Mlp::declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                       const char* pre, int64_t n_ff) {
    g = geom; layer = l; w = wire; g.n_ff = n_ff;

    /* The norms: always bf16 (no rule matches them), name map first. */
    RAD_ARCH_TRY(map_copy (b, nm.f("blk.%d.ffn_norm.weight", l), nm.ckpt("%s.%lld.pre_feedforward_layernorm.weight", pre, (long long)l)));
    RAD_ARCH_TRY(map_copy (b, nm.f("blk.%d.ffn_post_norm.weight", l), nm.ckpt("%s.%lld.post_feedforward_layernorm.weight", pre, (long long)l)));
    /* bf16, not f32, as for the attention norms: a widened weight cannot be served from the
     * mapped tier. */
    w_norm = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l), RAD_BF16, {g.n_embd},
                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_post = decl_w(b, nm.f("blk.%d.ffn_post_norm.weight", l), RAD_BF16, {g.n_embd},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));

    /* The GEMM weights: bf16 or w4a8, probed by G4Linear. gate_up is the gate|up fusion. */
    RAD_ARCH_TRY(ln_gu.declare(b, nm, g, nm.f("blk.%d.ffn_gate_up", l),
                               { nm.ckpt("%s.%lld.mlp.gate_proj.weight", pre, (long long)l),
                                 nm.ckpt("%s.%lld.mlp.up_proj.weight", pre, (long long)l) },
                               2 * g.n_ff, g.n_embd, RAD_SHARD_ROW, grp_layer(l), w.h, w.gu,
                               { g.n_ff, g.n_ff }, nullptr, true));
    /* gate_up is stacked (2 suh planes): with aq_norm_pre fold rmsnorm + xb; otherwise allow
     * 2-plane xb at T=1 when AR-fused junctions skip sandwich AQ (eliminating per-layer internal
     * ktqi_nt_prep launches on TP2/TP4 T=1), plus int8_verify (17..128) and prefill actq (>= 129). */
    if (w.aq && ln_gu.ktq) {
        if (w.aq_norm_pre) {
            RAD_ARCH_TRY(aq_gu.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd, g.act_dtype,
                                       { &ln_gu.xw }, w.aq, w.x, 0, w_norm, 0));
        } else if (rad::ktq::ktq_kernel_opts().int8_verify || ln_gu.xw.w_suh1 ||
                   rad::ktq::ktq_aq_i8g128_weight(ln_gu.xw)) {
            RAD_ARCH_TRY(aq_gu.declare(b, g.max_tok, g.n_embd, "none", 0.0, 0.0, g.act_dtype,
                                       { &ln_gu.xw }, w.aq, w.h, 0, 0, 0,
                                       /*allow_xb=*/(ln_gu.xw.w_suh1 != 0), /*limit=*/0.0,
                                       /*reserve_xb=*/true));
        }
    }
    if (w.nt_prep && ln_gu.ktq && ln_gu.xw.w_suh1 != 0) {
        const char* pre_op = w.aq_norm_pre ? "rmsnorm" : "none";
        const rad_buf x_in = w.aq_norm_pre ? w.x : w.h;
        const rad_weight gn = w.aq_norm_pre ? w_norm : 0;
        RAD_ARCH_TRY(prep_gu.declare(b, g.max_tok, g.n_embd, g.act_dtype,
                                     { &ln_gu.xw }, w.nt_prep, x_in,
                                     aq_gu.op ? &aq_gu : nullptr, pre_op, g.eps, g.wadd,
                                     0, gn, 0));
    }
    RAD_ARCH_TRY(ln_gu.finalize_ktq_proj(b, g, w.h, w.gu,
                                         aq_gu.op ? &aq_gu : nullptr, 0,
                                         prep_gu.op ? &prep_gu : nullptr));

    RAD_ARCH_TRY(ln_down.declare(b, nm, g, nm.f("blk.%d.ffn_down", l),
                                 { nm.ckpt("%s.%lld.mlp.down_proj.weight", pre, (long long)l) },
                                 g.n_embd, g.n_ff, RAD_SHARD_COL, grp_layer(l), w.ffn, w.h,
                                 {}, nullptr, true));
    if (w.aq && ln_down.ktq) {
        const bool prev_f16w = w.aq->allow_f16_weights;
        w.aq->allow_f16_weights = true;
        const int rc_aqd = aq_down.declare(b, g.max_tok, g.n_ff, "gelu_mul", 0.0, 0.0, g.act_dtype,
                                           { &ln_down.xw }, w.aq, w.gu, 0, 0, 0);
        w.aq->allow_f16_weights = prev_f16w;
        RAD_ARCH_TRY(rc_aqd);
    }
    RAD_ARCH_TRY(ln_down.finalize_ktq_proj(b, g, w.ffn, w.h, aq_down.any() ? &aq_down : nullptr, 0));

    op_norm = rw(b, RAD_OP(b, "rmsnorm",
                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                           RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
                RAD_WEIGHTS(w_norm)),
               {w.x}, {w.h});
    if (ln_gu.i8h && !ln_gu.shared_in && std::strcmp(g.dtype, "bf16") == 0 &&
        (g.n_embd % ln_gu.i8h_group) == 0 && rad_op_declared(b, "rmsnorm_had_quant_i8g")) {
        op_norm_i8h = RAD_OP_OPT(b, "rmsnorm_had_quant_i8g",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                     RAD_F64("eps", g.eps), RAD_INT("group", ln_gu.i8h_group),
                                     RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd)),
                          RAD_WEIGHTS(w_norm));
        if (op_norm_i8h && rad_op_resolved(b, op_norm_i8h))
            op_norm_i8h = rw(b, op_norm_i8h, {w.x}, {ln_gu.q8, ln_gu.s8});
        else
            op_norm_i8h = 0;
    }
    op_act = rw(b, RAD_OP(b, "gelu_mul",
               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff), RAD_STR("dtype", g.dtype)),
               RAD_NOWEIGHTS),
              {w.gu}, {w.ffn});
    const char* gq = ln_down.quant ? "gelu_mul_quant_i8"
                   : ln_down.grouped() ? "gelu_mul_quant_i8g" : nullptr;
    if (gq && !ln_down.shared_in && rad_op_declared(b, gq)) {
        op_gq = rw(b, RAD_OP(b, gq,
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff), RAD_STR("dtype", g.dtype)),
                     RAD_NOWEIGHTS),
                   {w.gu}, {ln_down.q8, ln_down.s8});
        gq_lo = ln_down.a4 ? ln_down.a4_split : 0;
    }
    /* down_proj is column-sharded: reduce first, then the post-norm. */
    if (g.world > 1)
        op_ar = rw(b, RAD_OP(b, "all_reduce",
                   RAD_PARAMS(RAD_INT("world_size", g.world), RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                              RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                              RAD_INT("min_bytes", g.wire_min_bytes)),
                   RAD_NOWEIGHTS),
                  {w.h}, {w.h});
    op_post = rw(b, RAD_OP(b, "rmsnorm",
               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                          RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
               RAD_WEIGHTS(w_post)),
              {w.h}, {w.h});
    op_add = rw(b, RAD_OP(b, "add",
               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
               RAD_NOWEIGHTS),
              {w.x, w.h}, {w.x});
    if (!op_norm || !op_act || !op_post || !op_add || (g.world > 1 && !op_ar))
        return RAD_E_INVAL;
    return RAD_OK;
}

void Gemma4Mlp::step(RadCtx* c, const RadBatch* batch, bool entry_done, bool tail_fused,
                     bool ar_fused, const rad::ktq::KtqAq* aq_in, bool i8h_ready,
                     const rad::ktq::KtqNtPrep* prep_in) const {
    step_rows(c, batch, batch->n_tok, entry_done, tail_fused, ar_fused, aq_in, i8h_ready, prep_in);
}

void Gemma4Mlp::step_rows(RadCtx* c, const RadBatch* batch, int64_t T, bool entry_done,
                          bool tail_fused, bool ar_fused, const rad::ktq::KtqAq* aq_in,
                          bool i8h_ready, const rad::ktq::KtqNtPrep* prep_in) const {
    if (entry_done) {
        const rad::ktq::KtqAq* aqi = aq_in ? aq_in : (aq_gu.g == 0 ? aq_gu.issue(c, T) : nullptr);
        const rad::ktq::KtqNtPrep* prepi = prep_in ? prep_in
                                                   : (aqi ? nullptr : prep_gu.issue_plain(c, T));
        ln_gu.gemm(c, w.gu, T, aqi, prepi, i8h_ready);
    } else if (op_norm_i8h) {
        RAD_ISSUE_N(c, op_norm_i8h, T, brows(w.x, T), RAD_NONE, RAD_W(w_norm),
                    brows(ln_gu.q8, T), brows(ln_gu.s8, T), RAD_NONE);
        ln_gu.gemm(c, w.gu, T, nullptr, nullptr, /*i8h_ready=*/true);
    } else if (aq_gu.g != 0) {
        const rad::ktq::KtqAq* aqi = aq_gu.issue(c, T);
        const rad::ktq::KtqNtPrep* prepi = aqi ? nullptr : prep_gu.issue(c, T);
        if (!aqi && !prepi) RAD_ISSUE_N(c, op_norm, T, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
        ln_gu.step(c, w.h, w.gu, T, aqi, prepi);
    } else if (prep_gu.g != 0) {
        const rad::ktq::KtqNtPrep* prepi = prep_gu.issue(c, T);
        const rad::ktq::KtqAq* aqi = nullptr;
        if (!prepi) {
            RAD_ISSUE_N(c, op_norm, T, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
            aqi = aq_gu.issue(c, T);
        }
        ln_gu.step(c, w.h, w.gu, T, aqi, prepi);
    } else {
        RAD_ISSUE_N(c, op_norm, T, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
        const rad::ktq::KtqAq* aqi = aq_gu.issue(c, T);
        const rad::ktq::KtqNtPrep* prepi = aqi ? nullptr : prep_gu.issue(c, T);
        ln_gu.step(c, w.h, w.gu, T, aqi, prepi);
    }
    const rad::ktq::KtqAq* aqd = aq_down.issue(c, T);
    if (aqd) {
        ln_down.step(c, w.ffn, w.h, T, aqd);
    } else if (op_gq && T > gq_lo) {
        RAD_ISSUE_N(c, op_gq, T, brows(w.gu, T), brows(ln_down.q8, T), brows(ln_down.s8, T), RAD_NONE);
        ln_down.gemm(c, w.h, T);
    } else {
        RAD_ISSUE_N(c, op_act, T, brows(w.gu, T), brows(w.ffn, T));
        ln_down.step(c, w.ffn, w.h, T);
    }
    prefetch_beside(c, op_pf, pf_w, prefetch_height(batch));
    /* The all-reduce before the post-norm, as in the attention block: down_proj is column-sharded. */
    if (op_ar && !(tail_fused && ar_fused)) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
    if (tail_fused) return;
    RAD_ISSUE_N(c, op_post, T, brows(w.h, T), RAD_W(w_post), brows(w.h, T));
    RAD_ISSUE_N(c, op_add, T, brows(w.x, T), brows(w.h, T), brows(w.x, T));
}

/* ---- one residual junction as one op: [post-norm of the branch `x`, the add into `res`, the
 * layer scalar,] the next block's norm and its int8 quantiser (libr4d `rmsnorm_quant_i8`, or
 * `rmsnorm_quant_i8g` before a linear on quant_act_i8g's grid). With `res` null it is the plain
 * norm of `x`, the first block's entry. Before an a4 linear the op also writes the bf16 norm output
 * into the linear's input row (`out_bf16`, `y`) in a step its decode band takes; that row is `x`
 * itself past the first block, as the unfused chain normalises into `h`. */
/* The four-rank fold's band. libr4d's four-rank row serves it in three forms, all byte-identical
 * to all_reduce + rmsnorm_quant_i8. Up to 4 rows it is the exact one-shot with the junction as its
 * epilogue: three times the message per rank and one fenced handshake a row, which wins at one row
 * (plain decode about 5% faster on 4x R9700) and loses to the standalone two-shot by 16. From 5
 * rows it is that two-shot with the junction as its tail (axis `tail`), behind a card-local count,
 * so the junction costs neither a handshake nor a launch. Above kAr4FoldRows a step issues the
 * pair. */
static constexpr int64_t kAr4FoldRows = 16;
/* From kArSpMinRows rows to kArSpMaxRows, libr4d's four-rank row takes `sp`: the all-reduce split
 * around the junction. Each rank reduces only the rows it owns (a quarter, in rank order), runs the
 * junction on them and gathers the int8 codes the next GEMM reads, so the second hop carries a byte
 * a column instead of two and the junction runs on a quarter of the rows. q and the scales are
 * the whole form's bytes; the residual stream then holds this rank's rows only, which is all the
 * next junction reads. A junction whose stream anything else reads next asks for every row (sp 2):
 * the layers the drafter taps, and the last layer's attention junction, since that layer's
 * feed-forward closes with its own all-reduce, post-norm and add over every row. Below 4 rows a
 * rank would idle (on 4x R9700, 31.7 against 18.7 us at one row); at 24-64 rows, where the pair
 * runs, the split form lost about 10% of aggregate throughput under load. */
static constexpr int64_t kArSpMinRows = 4;
static constexpr int64_t kArSpMaxRows = 16;

/* TP2 lossy-wire (wht6) crossover floor for fused chained AR junctions:
 * keep c=2 verify (for example M=14 x 5376 = 150,528 B < 160 KiB) on chained
 * ar_sandwich_rmsnorm while M=16 (172,032 B >= 160 KiB) and above use compressed wht6.
 * RADIANCE_G4_WHT6_EXACT_KB overrides the floor in KiB (0 = use g.wire_min_bytes). */
static int64_t g4_wht6_exact_floor_bytes(const Geom& g) {
    int64_t floor_b = std::max<int64_t>(g.wire_min_bytes, (int64_t)163840);
    const char* env = std::getenv("RADIANCE_G4_WHT6_EXACT_KB");
    if (env && *env) {
        char* end = nullptr;
        const long kb = std::strtol(env, &end, 10);
        if (end != env && *end == '\0' && kb >= 0 && kb <= 65536)
            floor_b = std::max<int64_t>(g.wire_min_bytes, (int64_t)kb * 1024);
    }
    return floor_b;
}

/* Whether the exact fused AR+junction kernel can absorb the all-reduce at T rows:
 * always on --tp-wire exact, and under lossy wires (e.g. wht6) whenever the message sits below
 * the TP2 fused crossover floor (or TP4 exact wire threshold / untiled). During RAD_PHASE_DECODE
 * (c=1..8 speculative verify up to T=64 rows = 672 KiB on 31B), lift the default floor to 768 KiB
 * so c=3..8 verify never breaks 120 AQL chains onto 240 unchained wht6 launches. */
static bool g4_junc_ar_exact(const Geom& g, int64_t T, int phase = RAD_PHASE_PREFILL) {
    if (g.world == 2) {
        if (ar_wire_is_exact(g, T)) return true;
        const int64_t numel = T * g.n_embd;
        int64_t floor_b = g4_wht6_exact_floor_bytes(g);
        const char* env = std::getenv("RADIANCE_G4_WHT6_EXACT_KB");
        if (phase == RAD_PHASE_DECODE && !(env && *env))
            floor_b = std::max<int64_t>(floor_b, (int64_t)786432);
        return numel > 0 && numel * 2 < floor_b;
    }
    if (g.world == 4) {
        const int64_t numel = T * g.n_embd;
        if (numel <= 0) return false;
        if (g.wire_exact) return true;
        if (numel % 128) return true;
        return numel * 2 < g.wire_min_bytes;
    }
    return false;
}

static bool g4_ar_sandwich_rot_enabled() {
    const char* env = std::getenv("RADIANCE_G4_AR_SANDWICH_ROT");
    return !(env && env[0] == '0' && env[1] == '\0');
}

struct G4Junction {
    rad_op     op = 0;
    rad_op     op_sw_bf16 = 0; /* single-card pure-BF16 g4_sandwich_rmsnorm (zero dead q8/s8), or 0 */
    rad_op     op_ar = 0;     /* exact AR + rmsnorm_quant_i8[g] fallback, or 0 */
    rad_op     op_ar_sw = 0;  /* pure-BF16 ar_sandwich_rmsnorm (zero dead q8/s8), or 0 */
    rad_op     op_ar_sw_rot = 0; /* TP2/TP4 g4_ar_sandwich_rmsnorm_rot -> aq_f16 / nt_prep, or 0 */
    rad_op     op_rhq = 0;    /* entry rmsnorm_had_quant_i8g for i8h (no residual/post), or 0 */
    rad_op     op_ar_phq = 0; /* TP2/TP4 ar_rmsnorm_post_had_quant_i8g for i8h (group=256), or 0 */
    int64_t    ar_rows = 0;   /* max rows AR-fused junction serves */
    rad_op     op_sp = 0;     /* ...with the all-reduce split around it (four ranks), or 0 */
    int64_t    sp_hi = 0;     /* the most rows op_sp serves, from kArSpMinRows */
    rad_buf    x = 0, res = 0, q8 = 0, s8 = 0;
    rad_buf    i8_q8 = 0, i8_s8 = 0;   /* i8h activation pair written by op_rhq / op_ar_phq */
    rad_weight w = 0, wp = 0, sc = 0;
    int64_t    sw = 1;        /* the pair's scales a row (G4Linear::scale_w) */
    rad_buf    y = 0;         /* bf16 norm output (KTQ always, a4 in decode band), or 0 */
    int64_t    y_hi = 0;      /* ...that band's most rows */
    const rad::ktq::KtqAq*     rot_aq = nullptr;
    const rad::ktq::KtqNtPrep* rot_prep = nullptr;
    rad_buf    rot_buf = 0;
    rad_weight rot_s[4] = {};
    int        rot_planes = 0;
    int64_t    rot_lo = 0, rot_hi = 0, rot_n = 0;
    bool       rot_need_y = false;

    bool active() const { return op != 0 || op_rhq != 0; }
    bool has_ar() const { return op_ar_sw != 0 || op_ar_phq != 0 || op_ar != 0; }

    int declare_raw(RadBuilder* b, const Geom& g, rad_buf x_, rad_buf res_, rad_weight w_,
                    rad_weight wp_, rad_weight sc_, bool grp, rad_buf q8_, rad_buf s8_,
                    int64_t sw_, rad_buf y_, int64_t y_hi_, bool full_res = false,
                    bool allow_ar = true, bool pure_bf16 = false,
                    bool allow_no_res_ar = false, int64_t real_tok = 0) {
        x = x_; res = res_; w = w_; wp = wp_; sc = sc_; q8 = q8_; s8 = s8_;
        sw = sw_; y = y_; y_hi = y_hi_;
        if (!q8 || !s8 || !w || (sc && !wp) || ((wp || sc) && !res)) return RAD_E_INVAL;
        const char* rq  = grp ? "rmsnorm_quant_i8g" : "rmsnorm_quant_i8";
        const char* arq = grp ? "ar_rmsnorm_quant_i8g" : "ar_rmsnorm_quant_i8";
        const RadParam p[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                               RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype),
                               RAD_F64("wadd", g.wadd) };
        const rad_weight ws[3] = { w, wp, sc };
        const int nw = sc ? 3 : (wp ? 2 : 1);
        /* Not declared by any loaded library (CPU-only) or not resolved: the caller keeps the
         * unfused chain. */
        if (rad_op_declared(b, rq))
            op = rad_decl_op(b, rq, p, (int)(sizeof p / sizeof p[0]), ws, nw);
        if (!op) return RAD_OK;
        const rad_buf rd[2] = { x, res };
        rad_buf wr[4] = { q8, s8, 0, 0 };
        int nwr = 2;
        if (res) wr[nwr++] = res;
        if (y)   wr[nwr++] = y;
        rad_op_reads (b, op, rd, res ? 2 : 1);
        rad_op_writes(b, op, wr, nwr);
        if (pure_bf16 && y && std::strcmp(g.dtype, "bf16") == 0 && (g.n_embd % 16) == 0 &&
            g.n_embd <= 30720 && rad_op_declared(b, "g4_sandwich_rmsnorm")) {
            op_sw_bf16 = rad_decl_op_optional(b, "g4_sandwich_rmsnorm", p,
                                              (int)(sizeof p / sizeof p[0]), ws, nw);
            if (op_sw_bf16 && rad_op_resolved(b, op_sw_bf16)) {
                rad_buf wbf[2] = { 0, 0 };
                int nwbf = 0;
                if (res) wbf[nwbf++] = res;
                if (!res || y != res) wbf[nwbf++] = y;
                rad_op_reads (b, op_sw_bf16, rd, res ? 2 : 1);
                rad_op_writes(b, op_sw_bf16, wbf, nwbf);
            } else {
                op_sw_bf16 = 0;
            }
        }
        /* Declare AR-fused junction whenever the 2-rank or 4-rank exact kernel exists; step()
         * gates its use on g4_junc_ar_exact(g, T). For pure-BF16 consumers (KTQ, i8h, j_last,
         * Gemma4Head), prefer ar_sandwich_rmsnorm (zero dead q8/s8 writes) and fall back cleanly
         * to ar_rmsnorm_quant_i8 when ar_sandwich_rmsnorm is absent or unresolved. */
        const bool four = g.world == 4;
        const int64_t hi = four ? std::min<int64_t>(kAr4FoldRows, g.max_tok) : g.max_tok;
        if (allow_ar && (res || allow_no_res_ar) && (g.world == 2 || (four && !grp)) && hi >= 1) {
            if (pure_bf16 && y && std::strcmp(g.dtype, "bf16") == 0 && (g.n_embd % 8) == 0 &&
                g.n_embd <= 30720 && rad_op_declared(b, "ar_sandwich_rmsnorm")) {
                const RadParam psw[] = { RAD_RANGE("M", 1, hi), RAD_INT("n", g.n_embd),
                                         RAD_F64("eps", g.eps), RAD_INT("world_size", g.world),
                                         RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd) };
                op_ar_sw = rad_decl_op_optional(b, "ar_sandwich_rmsnorm", psw,
                                                (int)(sizeof psw / sizeof psw[0]), ws, nw);
                if (op_ar_sw && rad_op_resolved(b, op_ar_sw)) {
                    const bool y_distinct = y != x;
                    rad_buf wsw[3] = { x, 0, 0 };
                    int nwsw = 1;
                    if (res) wsw[nwsw++] = res;
                    if (y_distinct) wsw[nwsw++] = y;
                    rad_op_reads (b, op_ar_sw, rd, res ? 2 : 1);
                    rad_op_writes(b, op_ar_sw, wsw, nwsw);
                    ar_rows = hi;
                } else {
                    op_ar_sw = 0;
                }
            }
            if (!op_ar_sw && rad_op_declared(b, arq)) {
                const RadParam pa[] = { RAD_RANGE("M", 1, hi), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_INT("world_size", g.world),
                                        RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd) };
                op_ar = rad_decl_op(b, arq, pa, (int)(sizeof pa / sizeof pa[0]), ws, nw);
                if (op_ar) {
                    const bool y_distinct = y && y != x;
                    rad_buf wa[5] = { x, q8, s8, 0, 0 };
                    int nwa = 3;
                    if (res) wa[nwa++] = res;
                    if (y_distinct) wa[nwa++] = y;
                    rad_op_reads (b, op_ar, rd, res ? 2 : 1);
                    rad_op_writes(b, op_ar, wa, nwa);
                    ar_rows = hi;
                }
                /* The split form from kArSpMinRows to kArSpMaxRows rows (only when y == 0, because
                 * ar_rmsnorm_quant_i8_sp_kernel does not write out_bf16). Keep op_sp invariant under
                 * shape_probe using real_tok. */
                const int64_t eff_tok = real_tok > 0 ? real_tok : g.max_tok;
                const int64_t top = std::min<int64_t>(eff_tok, kArSpMaxRows);
                if (op_ar && res && four && wp && !grp && !y && top >= kArSpMinRows) {
                    const RadParam ps[] = { RAD_RANGE("M", 1, top), RAD_INT("n", g.n_embd),
                                            RAD_F64("eps", g.eps), RAD_INT("world_size", g.world),
                                            RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd),
                                            RAD_INT("sp", full_res ? 2 : 1) };
                    op_sp = rad_decl_op(b, "ar_rmsnorm_quant_i8", ps, (int)(sizeof ps / sizeof ps[0]),
                                        ws, nw);
                    if (op_sp) {
                        const rad_buf wa[4] = { x, q8, s8, res };
                        rad_op_reads (b, op_sp, rd, 2);
                        rad_op_writes(b, op_sp, wa, 4);
                        sp_hi = top;
                    }
                }
            }
        }
        return RAD_OK;
    }

    /* `full_res`: something besides the next junction reads the residual stream after this one,
     * so the split form must leave it on every row. `jq8` / `js8`: the model's scratch pair for a
     * junction into a KTQ or i8h linear (used only when ar_sandwich_rmsnorm / rmsnorm_had_quant_i8g
     * are not active). */
    int declare(RadBuilder* b, const Geom& g, rad_buf x_, rad_buf res_, rad_weight w_,
                rad_weight wp_, rad_weight sc_, const G4Linear& into, bool full_res = false,
                rad_buf jq8 = 0, rad_buf js8 = 0, bool allow_ar = true, int64_t real_tok = 0) {
        if (into.shared_in) return RAD_E_INVAL;
        /* Entry norm (no residual/post/scalar) directly into rotated int8 (i8h): fuse rmsnorm
         * + had_quant_act_i8g into stock rmsnorm_had_quant_i8g without touching jq8/js8. */
        if (into.i8h && !res_ && !wp_ && !sc_) {
            if (std::strcmp(g.dtype, "bf16") == 0 && (g.n_embd % into.i8h_group) == 0 &&
                rad_op_declared(b, "rmsnorm_had_quant_i8g")) {
                const RadParam pr[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_INT("group", into.i8h_group),
                                        RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd) };
                op_rhq = rad_decl_op_optional(b, "rmsnorm_had_quant_i8g", pr,
                                              (int)(sizeof pr / sizeof pr[0]), &w_, 1);
                if (op_rhq && rad_op_resolved(b, op_rhq)) {
                    x = x_; w = w_; i8_q8 = into.q8; i8_s8 = into.s8;
                    const rad_buf rd[1] = { x };
                    const rad_buf wr[2] = { i8_q8, i8_s8 };
                    rad_op_reads (b, op_rhq, rd, 1);
                    rad_op_writes(b, op_rhq, wr, 2);
                } else {
                    op_rhq = 0;
                }
            }
            return RAD_OK;
        }
        rad_buf q8_ = into.q8, s8_ = into.s8, y_ = 0;
        int64_t sw_ = into.scale_w(), y_hi_ = 0;
        const bool pure_bf16 = into.ktq || into.i8h;
        if (pure_bf16) {
            q8_ = jq8; s8_ = js8; sw_ = 1;
            y_ = into.in; y_hi_ = g.max_tok;
            if (!y_) return RAD_E_INVAL;
        } else if (!into.pair()) {
            return RAD_E_INVAL;
        }
        if (into.a4) {
            y_ = into.in; y_hi_ = into.a4_split;
            if (!y_) return RAD_E_INVAL;
        }
        const bool grp = into.grouped();
        RAD_ARCH_TRY(declare_raw(b, g, x_, res_, w_, wp_, sc_, grp, q8_, s8_, sw_, y_, y_hi_,
                                 full_res, allow_ar, pure_bf16, false, real_tok));
        /* TP2/TP4 attention -> i8h(group=256) sandwich junction (no scalar): fuse AR + post-norm +
         * residual add + next norm + Hadamard + int8 quant via stock ar_rmsnorm_post_had_quant_i8g. */
        const bool four = g.world == 4;
        const int64_t hi = four ? std::min<int64_t>(kAr4FoldRows, g.max_tok) : g.max_tok;
        if (op && allow_ar && res && wp && !sc && into.i8h && into.i8h_group == 256 &&
            (g.world == 2 || four) && (g.n_embd % 256) == 0 && g.n_embd <= 28672 &&
            std::strcmp(g.dtype, "bf16") == 0 && hi >= 1 &&
            rad_op_declared(b, "ar_rmsnorm_post_had_quant_i8g")) {
            const RadParam pp[] = { RAD_RANGE("M", 1, hi), RAD_INT("n", g.n_embd),
                                    RAD_F64("eps", g.eps), RAD_F64("post_eps", g.eps),
                                    RAD_INT("group", into.i8h_group), RAD_INT("world_size", g.world),
                                    RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd),
                                    RAD_INT("wire", 0) };
            const rad_weight pw[2] = { w, wp };
            op_ar_phq = rad_decl_op_optional(b, "ar_rmsnorm_post_had_quant_i8g", pp,
                                             (int)(sizeof pp / sizeof pp[0]), pw, 2);
            if (op_ar_phq && rad_op_resolved(b, op_ar_phq)) {
                i8_q8 = into.q8; i8_s8 = into.s8;
                const rad_buf rd[2] = { x, res };
                const rad_buf wr[4] = { x, res, i8_q8, i8_s8 };
                rad_op_reads (b, op_ar_phq, rd, 2);
                rad_op_writes(b, op_ar_phq, wr, 4);
                ar_rows = hi;
            } else {
                op_ar_phq = 0;
            }
        }
        return RAD_OK;
    }
    /* Optional TP2/TP4 fused AR + sandwich RMSNorm + 1..4 plane suh + FWHT128 FP16 rotation
     * (g4_ar_sandwich_rmsnorm_rot): writes directly into KtqNtPrep::buf (act="f16") or
     * KtqAq::aq_f16 (act="a8*" in its f16 band), eliminating separate ktqi_nt_prep / ktqi_actq
     * kernel launches and intermediate b_h HBM round-trips. */
    void declare_rot(RadBuilder* b, const Geom& g, const rad::ktq::KtqAq& aq,
                     const rad::ktq::KtqNtPrep& prep, bool need_y = false,
                     bool allow_no_res_ar = false) {
        if (!b || !op_ar_sw || ar_rows < 1 || (!res && !allow_no_res_ar) || !w ||
            !g4_ar_sandwich_rot_enabled())
            return;
        if ((g.world != 2 && g.world != 4) || std::strcmp(g.dtype, "bf16") != 0 ||
            g.n_embd < 128 || (g.n_embd % 128) != 0 || g.n_embd > 30720)
            return;
        if (!rad_op_declared(b, "g4_ar_sandwich_rmsnorm_rot")) return;
        bool use_prep = false;
        int pl = 0;
        int64_t lo = 0, hi = 0;
        rad_buf out_buf = 0;
        const rad_weight* s_src = nullptr;
        if (prep.op != 0 && prep.buf != 0 && prep.planes >= 1 && prep.planes <= 4) {
            use_prep = true;
            pl = prep.planes;
            lo = std::max<int64_t>(1, prep.min_rows);
            hi = std::min<int64_t>(ar_rows, prep.max_rows);
            out_buf = prep.buf;
            s_src = prep.s;
        } else if (aq.op_f16 != 0 && aq.aq_f16 != 0 && aq.planes >= 1 && aq.planes <= 4) {
            use_prep = false;
            pl = aq.planes;
            lo = std::max<int64_t>(1, aq.f16_min_rows);
            hi = std::min<int64_t>(ar_rows, aq.f16_max_rows);
            out_buf = aq.aq_f16;
            s_src = aq.s;
        } else {
            return;
        }
        if (hi < lo || !out_buf || !s_src) return;
        for (int p = 0; p < pl; ++p)
            if (!s_src[p]) return;
        rad_weight ws_rot[7] = {};
        ws_rot[0] = w;
        for (int p = 0; p < 4; ++p) ws_rot[1 + p] = s_src[p < pl ? p : 0];
        int nw = 5;
        if (wp) ws_rot[nw++] = wp;
        if (sc) ws_rot[nw++] = sc;
        const RadParam prot[] = { RAD_RANGE("M", lo, hi), RAD_INT("n", g.n_embd),
                                  RAD_INT("planes", pl), RAD_F64("eps", g.eps),
                                  RAD_INT("world_size", g.world), RAD_STR("dtype", g.dtype),
                                  RAD_F64("wadd", g.wadd) };
        const rad_op o = rad_decl_op_optional(b, "g4_ar_sandwich_rmsnorm_rot", prot,
                                              (int)(sizeof prot / sizeof prot[0]), ws_rot, nw);
        if (!o || !rad_op_resolved(b, o)) return;
        const rad_buf rd[2] = { x, res };
        rad_buf wr[4] = { x, 0, 0, 0 };
        int nwr = 1;
        if (res) wr[nwr++] = res;
        wr[nwr++] = out_buf;
        if (need_y && y && y != x && y != res) wr[nwr++] = y;
        rad_op_reads (b, o, rd, res ? 2 : 1);
        rad_op_writes(b, o, wr, nwr);
        op_ar_sw_rot = o;
        rot_prep     = use_prep ? &prep : nullptr;
        rot_aq       = use_prep ? nullptr : &aq;
        rot_buf      = out_buf;
        for (int p = 0; p < 4; ++p) rot_s[p] = ws_rot[1 + p];
        rot_planes   = pl;
        rot_lo       = lo;
        rot_hi       = hi;
        rot_n        = g.n_embd;
        rot_need_y   = need_y;
    }

    /* The most rows a step may have for step(..., true): the fold's band, and the split form's. */
    int64_t ar_top() const { return op_sp ? std::max(ar_rows, sp_hi) : ar_rows; }
    /* Returns true when the junction already populated the downstream i8h (q8, s8) pair. */
    bool step(RadCtx* c, int64_t T, bool with_ar = false,
              const rad::ktq::KtqAq** out_aq = nullptr,
              const rad::ktq::KtqNtPrep** out_prep = nullptr) const {
        if (out_aq)   *out_aq   = nullptr;
        if (out_prep) *out_prep = nullptr;
        if (op_rhq) {
            RAD_ISSUE_N(c, op_rhq, T, brows(x, T), RAD_NONE, RAD_W(w),
                        brows(i8_q8, T), brows(i8_s8, T), RAD_NONE);
            return true;
        }
        if (with_ar && op_ar_phq) {
            RAD_ISSUE_N(c, op_ar_phq, T, brows(x, T), brows(res, T), RAD_W(w),
                        brows(i8_q8, T), brows(i8_s8, T), RAD_NONE, RAD_W(wp));
            return true;
        }
        if (with_ar && op_ar_sw_rot && rot_buf && T >= rot_lo && T <= rot_hi &&
            ((rot_prep && out_prep) || (rot_aq && out_aq))) {
            RAD_ISSUE_N(c, op_ar_sw_rot, T, brows(x, T), res ? brows(res, T) : RAD_NONE, RAD_W(w),
                        RAD_W(rot_s[0]), RAD_W(rot_s[1]), RAD_W(rot_s[2]), RAD_W(rot_s[3]),
                        bcol(rot_buf, 0, (int64_t)rot_planes * rot_n, T),
                        rot_need_y && y && T <= y_hi ? brows(y, T) : RAD_NONE,
                        wp ? RAD_W(wp) : RAD_NONE, sc ? RAD_W(sc) : RAD_NONE);
            if (rot_prep) *out_prep = rot_prep;
            else          *out_aq   = rot_aq;
            return false;
        }
        if (with_ar && op_ar_sw && y && T <= y_hi) {
            RAD_ISSUE_N(c, op_ar_sw, T, brows(x, T), res ? brows(res, T) : RAD_NONE, RAD_W(w),
                        brows(y, T), wp ? RAD_W(wp) : RAD_NONE, sc ? RAD_W(sc) : RAD_NONE);
            return false;
        }
        if (!with_ar && op_sw_bf16 && y && T <= y_hi) {
            RAD_ISSUE_N(c, op_sw_bf16, T, brows(x, T), res ? brows(res, T) : RAD_NONE, RAD_W(w),
                        brows(y, T), wp ? RAD_W(wp) : RAD_NONE, sc ? RAD_W(sc) : RAD_NONE);
            return false;
        }
        const rad_op o = !with_ar ? op : (op_sp && T >= kArSpMinRows && T <= sp_hi) ? op_sp : op_ar;
        RAD_ISSUE_N(c, o, T, brows(x, T), res ? brows(res, T) : RAD_NONE, RAD_W(w),
                    brows(q8, T), brows(s8, T), y && T <= y_hi ? brows(y, T) : RAD_NONE,
                    wp ? RAD_W(wp) : RAD_NONE, sc ? RAD_W(sc) : RAD_NONE);
        return false;
    }
    /* Rows [r0, r0 + n), without the all-reduce: a slice of the prefill overlap, whose reduction
     * rode the second lane. A slice is above every decode band, so an a4 linear reads no bf16 row
     * there (y_hi is its band); a KTQ linear reads the bf16 row on every row (y_hi is max_tok),
     * so the slice writes it: without it the KTQ linears of a tensor-parallel prefill read a
     * stale row. */
    void step_rows(RadCtx* c, int64_t E, int64_t r0, int64_t n) const {
        if (op_sw_bf16 && y && r0 + n <= y_hi) {
            RAD_ISSUE_N(c, op_sw_bf16, n, brow_slice(x, r0, n, E),
                        res ? brow_slice(res, r0, n, E) : RAD_NONE, RAD_W(w),
                        brow_slice(y, r0, n, E), wp ? RAD_W(wp) : RAD_NONE,
                        sc ? RAD_W(sc) : RAD_NONE);
            return;
        }
        RAD_ISSUE_N(c, op, n, brow_slice(x, r0, n, E), res ? brow_slice(res, r0, n, E) : RAD_NONE,
                    RAD_W(w), brow_slice(q8, r0, n, E), brow_slice(s8, r0, n, sw),
                    y && r0 + n <= y_hi ? brow_slice(y, r0, n, E) : RAD_NONE,
                    wp ? RAD_W(wp) : RAD_NONE, sc ? RAD_W(sc) : RAD_NONE);
    }
};

/* ---- a vocabulary table: the token table (token_embd, n_embd wide) or the per-layer table of the
 * E-series (ple_token_embd, n_layer x n_ple wide), in one of the five forms gemma4_ktq serves:
 *   bf16       the checkpoint's, gathered by embed_lookup from this rank's vocabulary slice
 *   tq         codebook-quantised under fwht128, gathered by embed_tq. Recipe: `<stem>.weight rtn
 *              table=w4nl group=128 scale=bf16 transform=fwht128 rule=search` (any 2^B values, B <= 8)
 *   ktqi       a trellis, gathered by embed_ktqi. Recipe: `<stem>.weight ktqi src=<level>
 *              codebook=mad [rows=r16]`
 *   planes     affine per-row/group host table, gathered by embed_lookup_planes
 *   ktq_hpack  Huffman-packed host table, gathered by embed_lookup_packed
 * Both quantised gathers read the whole vocabulary, so their tables are declared at n_vocab_all and
 * not sharded: every rank holds all of it. The placement pins in host memory a table that a token
 * gather alone reads (is_embedding_table, which counts embed_tq and embed_ktqi as token gathers),
 * so each plane of a quantised table goes where the plain table would. The tied head
 * (output.weight) is a copy of its own and is not touched. */
struct G4TokTable {
    int        bits = 0;                 /* > 0: tq, with codes of this many bits */
    int        m = 0, cb = 0, r16 = 0;   /* m > 0: ktqi at rate m / 16; `w` is its record */
    rad::ktq::KtqHostTable host{};       /* active(): planes or ktq_hpack host table */
    int64_t    width = 0;                /* a row's values */
    rad_weight w = 0, w_scale = 0, w_table = 0, w_suh = 0, w_svh = 0;

    bool quantised() const { return bits > 0 || m > 0 || host.active(); }
    const char* form() const {
        if (host.active()) return host.form();
        return bits ? "tq (embed_tq)" : m ? "ktqi (embed_ktqi)" : "bf16";
    }
    /* `stem` names the weight (`<stem>.weight`, the planes `<stem>.codes` ...), `width` a row. */
    int  declare(RadBuilder* b, Names& nm, const Geom& g, const char* stem, int64_t width);
    /* The gather of a quantised table into x [rows, width], unscaled, and its issue; for bf16
     * each caller keeps its own embed_lookup, with its `mult`. For host tables (`host.active()`),
     * stages into a RAD_DOMAIN_HOST buffer (`b_host_out`) and emits a device copy (`op_copy_out`). */
    rad_op gather(RadBuilder* b, const Geom& g, int64_t rows, rad_buf x,
                  const char* host_buf_name = nullptr, rad_buf* b_host_out = nullptr,
                  rad_op* op_copy_out = nullptr) const;
    void   issue(RadCtx* c, rad_op op, const int32_t* ids, int64_t n, rad_buf x,
                 rad_buf b_host = 0, rad_op op_copy = 0) const;
};

int G4TokTable::declare(RadBuilder* b, Names& nm, const Geom& g, const char* stem, int64_t wd) {
    width = wd;
    host = rad::ktq::KtqHostTable{};
    const char* src = nm.f("%s.weight", stem);
    RadEncoding te{};
    const bool known = weight_enc(b, src, &te);
    bool is_host = false;
    if (known && rad_enc_is(&te, "affine") && rad_enc_find(&te, "table") >= 0 &&
        rad_enc_fwht(&te) == 128) {
        const int ic = rad_enc_find(&te, "codes");
        const RadEncPlane* sp = rad_enc_plane(&te, "scale");
        bits = ic >= 0 ? (int)rad_dtype_bits(te.plane[ic].dtype) : 0;
        if (bits < 1 || bits > 8) {
            fprintf(stderr, "radiance: gemma4_ktq: %s is table-quantised with %d-bit codes; "
                            "embed_tq takes 1 to 8 bits: refused at load\n", stem, bits);
            return RAD_E_DTYPE;
        }
        if (width % 128 != 0 || !sp || sp->dtype != RAD_BF16 || sp->block[0] != 1 || sp->block[1] != 128) {
            fprintf(stderr, "radiance: gemma4_ktq: %s is table-quantised without a bf16 [1, 128] "
                            "scale plane or 128-aligned width (%lld): refused at load\n",
                    stem, (long long)width);
            bits = 0;
            return RAD_E_FORMAT;
        }
    } else if (known && ktqi_encoding_is(&te)) {
        int st = 0;
        int64_t er = 0, ec = 0;
        if (ktqi_encoding_read_r16(&te, &m, &cb, &st, &er, &ec, &r16) != RAD_OK || st ||
            er != g.n_vocab_all || ec != width) {
            fprintf(stderr, "radiance: gemma4_ktq: %s is ktqi but not a [%lld, %lld] unstacked "
                            "table (mad, any rate in 1/8 steps): refused at load\n", stem,
                    (long long)g.n_vocab_all, (long long)width);
            m = 0;
            return RAD_E_FORMAT;
        }
    } else if (known && rad::ktq::KtqHostTable::probe(te, g.n_vocab_all, width)) {
        is_host = true;
    } else if (known && !(rad_enc_is(&te, "plain") && te.n_planes == 1 &&
                          te.plane[0].dtype == RAD_BF16)) {
        char en[256];
        rad_enc_format(&te, en, sizeof en);
        fprintf(stderr, "radiance: gemma4_ktq: %s is %s; token tables must be bf16, "
                        "fwht128 table-quantised, ktqi, affine planes, or ktq_hpack: "
                        "refused at load\n", stem, en);
        return RAD_E_DTYPE;
    }
    /* Both gathers write bf16 rows, and the stream they start is the model's dtype. */
    if ((bits > 0 || m > 0 || is_host) &&
        (g.act_dtype != RAD_BF16 || std::strcmp(g.dtype, "bf16") != 0)) {
        fprintf(stderr, "radiance: gemma4_ktq: %s: a %s table writes bf16 rows; this "
                        "deployment runs in %s: refused at load\n", stem,
                is_host ? "host" : form(), g.dtype);
        return RAD_E_UNSUPPORTED;
    }
    if (is_host) {
        RAD_ARCH_TRY(host.declare_weights(b, nm, src, stem, g.n_vocab_all, width, te));
        w = host.w0;
        return RAD_OK;
    }
    if (bits) {
        char cdt[4];
        std::snprintf(cdt, sizeof cdt, "u%d", bits);
        w = decl_view(b, nm.f("%s.codes", stem), src, "codes", rad_dtype_parse(cdt),
                      {g.n_vocab_all, width}, RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
        w_scale = decl_view(b, nm.f("%s.scale", stem), src, "scale", RAD_BF16,
                            {g.n_vocab_all, width / 128}, RAD_ACCESS_VOCAB, RAD_SHARD_NONE,
                            grp_model());
        w_table = decl_view(b, nm.f("%s.table", stem), src, "table", RAD_F32,
                            {1, (int64_t)1 << bits}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                            grp_model());
        return w && w_scale && w_table ? RAD_OK : RAD_E_INVAL;
    }
    if (m) {
        w = decl_view(b, nm.f("%s.record", stem), src, "record", RAD_U32,
                      {g.n_vocab_all / 16, ktqi_row_words(width, m)}, RAD_ACCESS_VOCAB,
                      RAD_SHARD_NONE, grp_model());
        w_suh = decl_view(b, nm.f("%s.suh", stem), src, "suh", RAD_F16, {1, width},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
        w_svh = decl_view(b, nm.f("%s.svh", stem), src, "svh", RAD_F16, {g.n_vocab_all, 1},
                          RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
        return w && w_suh && w_svh ? RAD_OK : RAD_E_INVAL;
    }
    w = decl_w(b, src, RAD_BF16, {g.n_vocab, width}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    return w ? RAD_OK : RAD_E_INVAL;
}

rad_op G4TokTable::gather(RadBuilder* b, const Geom& g, int64_t rows, rad_buf x,
                          const char* host_buf_name, rad_buf* b_host_out,
                          rad_op* op_copy_out) const {
    if (b_host_out) *b_host_out = 0;
    if (op_copy_out) *op_copy_out = 0;
    if (host.active()) {
        if (!b_host_out || !op_copy_out) return 0;
        rad_buf bh = decl_b(b, host_buf_name ? host_buf_name : "tok_host", g.act_dtype,
                            {rows, width}, RAD_BUF_TRANSIENT, RAD_DOMAIN_HOST);
        if (!bh) return 0;
        const rad_op og = host.declare_op(b, rows, g.dtype, 1.0, 0, bh);
        const rad_op oc = cast_op(b, rows, width, g.dtype, g.dtype, bh, x);
        if (!og || !oc) return 0;
        *b_host_out = bh;
        *op_copy_out = oc;
        return og;
    }
    if (bits) {
        const rad_weight wt[3] = { w, w_scale, w_table };
        return rw(b, RAD_OP(b, "embed_tq",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n_embd", width),
                                 RAD_INT("n_vocab", g.n_vocab_all), RAD_INT("bits", bits)),
                      wt, 3),
                  {}, {x});
    }
    if (m) {
        const rad_weight wt[3] = { w, w_suh, w_svh };
        return rw(b, RAD_OP(b, "embed_ktqi",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n_embd", width),
                                 RAD_INT("n_vocab", g.n_vocab_all), RAD_INT("m", m),
                                 RAD_STR("codebook", ktqi_codebook_name(cb)), RAD_INT("r16", r16)),
                      wt, 3),
                  {}, {x});
    }
    return 0;
}

void G4TokTable::issue(RadCtx* c, rad_op op, const int32_t* ids, int64_t n, rad_buf x,
                       rad_buf b_host, rad_op op_copy) const {
    if (host.active()) {
        host.issue(c, op, n, praw(ids, RAD_I32, n), brows(b_host, n));
        RAD_ISSUE_N(c, op_copy, n, brows(b_host, n), brows(x, n));
    } else if (bits)
        RAD_ISSUE_N(c, op, n, praw(ids, RAD_I32, n), RAD_W(w), RAD_W(w_scale), RAD_W(w_table),
                    brows(x, n));
    else if (m)
        RAD_ISSUE_N(c, op, n, praw(ids, RAD_I32, n), RAD_W(w), RAD_W(w_suh), RAD_W(w_svh),
                    brows(x, n));
}

/* x *= a bf16 scale after a quantised gather, which does not scale its row: a `mul` by one row
 * `fill`ed with the scale (the token table's gemma4::embed_scale(n_embd), the per-layer table's
 * sqrt(n_ple)). These are embed_lookup's bits under its `mult` when the scale is a bf16 value: a
 * bf16 value times it is exact in f32, and both round that product once to bf16. The fill runs
 * every step (one row), since the arena may lend the row to another buffer between steps. */
struct G4EmbedScale {
    rad_buf b_s = 0;   /* [1, width] */
    rad_op  op_fill = 0, op_mul = 0;

    int declare(RadBuilder* b, Names& nm, const char* name, const Geom& g, int64_t rows,
                rad_buf x, int64_t width, double value) {
        b_s = decl_b(b, nm.f("%s", name), g.act_dtype, {1, width});
        op_fill = rw(b, RAD_OP(b, "fill",
                         RAD_PARAMS(RAD_INT("M", 1), RAD_INT("n", width),
                                    RAD_STR("dtype", g.dtype), RAD_F64("value", value)),
                         RAD_NOWEIGHTS),
                     {}, {b_s});
        op_mul = rw(b, RAD_OP(b, "mul",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", width),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {x, b_s}, {x});
        return b_s && op_fill && op_mul ? RAD_OK : RAD_E_INVAL;
    }
    void step(RadCtx* c, rad_buf x, int64_t n) const {
        RAD_ISSUE_N(c, op_fill, 1, brows(b_s, 1));
        RAD_ISSUE_N(c, op_mul, n, brows(x, n), brows(b_s, 1), brows(x, n));
    }
};

/* ==================================================================== the assistant head
 *
 * Gemma 4's draft head, the "assistant" (Gemma4AssistantForCausalLM), merged under `draft.` by
 * `rad-convert --draft-model <gemma-4-*-it-assistant>`. From the checkpoint and three references:
 * transformers' modeling_gemma4_assistant.py with its candidate generator, vLLM's gemma4_mtp.py
 * with spec_decode/gemma4.py, and llama.cpp's gemma4-assistant.cpp:
 *
 *     x  = pre_projection( concat( E_trunk[tok] * sqrt(n_trunk), h_trunk ) )        2*n_trunk -> n
 *     x  = the head's layers over x (31B: sliding, sliding, sliding, full)
 *     hd = norm(x)
 *     logits = lm_head(hd)       the head's own table, tied to its embed_tokens; no soft-cap
 *     h' = post_projection(hd)                                                       n -> n_trunk
 *
 * `h_trunk` is the trunk's final-normed hidden state (the trunk lm_head's input) and `E_trunk` the
 * trunk's embedding table, scaled as the trunk scales it. The head's own embed_tokens serves only
 * as its lm_head (vLLM uses the trunk's table on the input side). The concatenation is embedding
 * first, then hidden state; all three references agree.
 *
 * A head layer is a trunk layer without key and value: q_proj, the per-head q norm, its class's
 * rotary, attention over the trunk's cache at scale 1, o_proj, the same four plain-gain norms, the
 * GELU feed-forward and the per-layer scalar. Each layer reads the last trunk layer of its class
 * (58 and 59 on the 31B; vLLM's _setup_gemma4_kv_sharing), so the head's q heads and the trunk's
 * kv heads must share geometry, which declare checks.
 *
 * The head keeps no cache of its own (rad_drafter_shared_kv): no history pass, one row per
 * drafting sequence, every round at the committed position over the committed context. Round 1
 * embeds the token the trunk chose and continues from the trunk's hidden state; round r embeds
 * round r-1's proposal and continues from its h'. Those two are the only path from one round to
 * the next, by design of the head.
 *
 * Tensor-parallel split as the trunk's: q heads row-sharded, so each rank's queries meet its share
 * of the trunk's kv heads; o_proj and the feed-forward down projection column-sharded, each
 * followed by an all-reduce before its post-norm. The two projections and every norm are
 * replicated, since they read and write the replicated stream. The lm_head is vocab-sharded like
 * the trunk's and goes through the same sampler chain, greedy. */
/* Where the head's rows sit for the rotary, relative to the committed position
 * (rad_drafter_shared_kv), and the depth `--num-speculative-tokens auto` takes. */
static constexpr int kHeadPosOffset = 0;
static constexpr int kHeadDepth     = 3;

struct Gemma4Head {
    struct HLayer {
        bool        global = false;
        int         trunk_layer = 0;   /* the trunk layer whose cache this layer reads */
        rad_kvgroup kv = 0;
        ClassGeom   cls{};
        rad_buf     q = 0, attn = 0;   /* the class's own rows: the two widths differ */
        rad_weight  w_norm = 0, w_qn = 0, w_post = 0, w_fnorm = 0, w_fpost = 0, w_scalar = 0;
        G4Linear    ln_q{}, ln_o{}, ln_gu{}, ln_down{};
        rad::ktq::KtqAq     aq_q{}, aq_o{}, aq_gu{}, aq_down{};
        rad::ktq::KtqNtPrep prep_gu{};
        rad_op      op_norm = 0, op_qn = 0, op_rq = 0, op_qnr = 0, op_attn = 0, op_ar = 0, op_post = 0,
                    op_add = 0, op_fnorm = 0, op_act = 0, op_far = 0, op_fpost = 0, op_fadd = 0,
                    op_scale = 0;
        G4Junction  j_am{}, j_ma{};
    };

    Geom    g{};            /* the trunk's, with max_tok cut to the head's rows */
    Geom    hg{};           /* head-width Geom (n_embd = n, wadd = 0) for G4Junction */
    int64_t n = 0;          /* the head's width (1024 on the 31B) */
    int64_t n_trunk = 0;    /* the trunk's width, which the two projections join */
    int64_t n_ff = 0;       /* this rank's share of the feed-forward */
    int64_t rows = 0;       /* the most rows one pass carries: one per drafting sequence */
    double  softcap = 0.0;  /* 0: none, which is what the 31B's head says */
    std::vector<HLayer> layers;
    rad::ktq::KtqAqBuf     mtp_aq{};
    rad::ktq::KtqNtPrepBuf mtp_prep{};
    G4Junction j_pre{}, j_last{};
    bool       shard_pre = false;
    bool       fuse = false;
    bool       fuse_ar = false;
    int64_t    ar_rows = 0;

    rad_buf src = 0;        /* the trunk's final-normed hidden state, [max_tok, n_trunk] */
    rad_buf logits = 0;     /* the trunk's logits plane: the sampler reads the head's from it */
    rad_buf b_c = 0, b_e = 0, b_x = 0, b_h = 0, b_gu = 0, b_ffn = 0, b_hd = 0, b_hn = 0;
    rad_buf pre_in = 0;
    rad_buf b_logits_span = 0;
    rad_weight w_tok = 0, w_norm = 0, w_lm = 0;
    rad::ktq::KtqDenseWeight wt_lm{};
    G4TokTable   tok{};   /* the trunk's; w_tok is its weight, or a quantised one's first plane */
    rad_buf      b_e_host = 0;
    rad_op       op_embed_copy = 0;
    G4EmbedScale esc{};   /* after a quantised table's gather */
    G4Linear   ln_pre{}, ln_post{};
    rad_op op_hsrc = 0, op_hcopy = 0, op_embed = 0, op_embed_ar = 0, op_ecopy = 0, op_pre_ar = 0,
           op_norm = 0, op_logits = 0, op_logits_span = 0, op_logits_gather = 0, op_cap = 0;
    int64_t head_span_rows = 0, logits_vocab = 0;
    bool    sharded_gather = false;
    bool    head_softcap_fused = false;

    int  declare(RadBuilder* b, Names& nm, const RadModelMeta* meta, const Geom& trunk,
                 const ClassGeom& cs, const ClassGeom& cg, rad_kvgroup kv_s, rad_kvgroup kv_g,
                 int last_sliding, int last_full, int64_t n_main, const G4TokTable& tok_embd,
                 rad_buf trunk_h, rad_buf trunk_logits, int64_t trunk_logits_vocab);
    void step(RadCtx* c, const RadBatch* batch) const;
};

/* Does the container carry an assistant head at all? The 12B's is the same head under another
 * name (Gemma4UnifiedAssistantForCausalLM). */
static bool has_assistant(const RadModelMeta* m) {
    const char* a = rad_meta_gets(m, "draft.architectures", "");
    return a && (std::strstr(a, "Gemma4Assistant") || std::strstr(a, "Gemma4UnifiedAssistant"));
}

int Gemma4Head::declare(RadBuilder* b, Names& nm, const RadModelMeta* meta, const Geom& trunk,
                        const ClassGeom& cs, const ClassGeom& cg, rad_kvgroup kv_s,
                        rad_kvgroup kv_g, int last_sliding, int last_full, int64_t n_main,
                        const G4TokTable& tok_embd, rad_buf trunk_h, rad_buf trunk_logits,
                        int64_t trunk_logits_vocab) {
    g = trunk;
    rows = trunk.max_seqs > 0 ? trunk.max_seqs : 1;
    g.max_tok = rows;
    src = trunk_h;
    logits = trunk_logits;
    tok = tok_embd;
    w_tok = tok_embd.w;

    /* ---- the head's own geometry, and what it must share with the trunk's. */
    n       = meta_text_geti(meta, "hidden_size", 0, "draft.");
    n_trunk = rad_meta_geti(meta, "draft.backbone_hidden_size", 0);
    const long long n_l      = meta_text_geti(meta, "num_hidden_layers", 0, "draft.");
    const long long n_h      = meta_text_geti(meta, "num_attention_heads", 0, "draft.");
    const long long n_kv     = meta_text_geti(meta, "num_key_value_heads", 0, "draft.");
    const long long n_kv_g   = meta_text_geti(meta, "num_global_key_value_heads", n_kv, "draft.");
    const long long head_s   = meta_text_geti(meta, "head_dim", 0, "draft.");
    const long long head_g   = meta_text_geti(meta, "global_head_dim", head_s, "draft.");
    const long long ff       = meta_text_geti(meta, "intermediate_size", 0, "draft.");
    const long long win      = meta_text_geti(meta, "sliding_window", 0, "draft.");
    const long long vocab    = meta_text_geti(meta, "vocab_size", 0, "draft.");
    const long long ordered  = rad_meta_geti(meta, "draft.use_ordered_embeddings", 0);
    const double    eps      = meta_text_getf(meta, "rms_norm_eps", 0.0, "draft.");
    const double    theta_s  = meta_text_getf(meta, "rope_parameters.sliding_attention.rope_theta", 0.0, "draft.");
    const double    theta_g  = meta_text_getf(meta, "rope_parameters.full_attention.rope_theta", 0.0, "draft.");
    double          prf      = meta_text_getf(meta, "rope_parameters.full_attention.partial_rotary_factor", -1.0, "draft.");
    softcap = meta_text_getf(meta, "final_logit_softcapping", 0.0, "draft.");
    if (!(prf > 0.0)) prf = 1.0;

    if (n <= 0 || n_l <= 0 || n_h <= 0 || ff <= 0 || !(eps > 0.0)) {
        fprintf(stderr, "radiance: gemma4 assistant: the `draft.` config is incomplete (hidden %lld, "
                        "layers %lld, heads %lld, ffn %lld, eps %g)\n",
                (long long)n, n_l, n_h, ff, eps);
        return RAD_E_INVAL;
    }
    /* The head reads the trunk's cache, so everything the cache's shape depends on must agree:
     * the two head widths, the two kv head counts and the window. A head that disagrees was trained
     * with another trunk. The counts are the model's, not a rank's: a replicated kv head (fewer
     * than ranks) is one head on every rank. */
    if (n_trunk != trunk.n_embd || vocab != trunk.n_vocab_all || head_s != cs.head_dim ||
        head_g != cg.head_dim || n_kv != cs.n_head_kv_all || n_kv_g != cg.n_head_kv_all ||
        win != cs.window) {
        fprintf(stderr, "radiance: gemma4 assistant: this head was not made for this trunk -- it "
                        "states width %lld, vocabulary %lld, heads %lld/%lld x %lld/%lld kv over a "
                        "window of %lld; the trunk's cache is %lld/%lld kv heads of %lld/%lld over "
                        "%lld, at width %lld and vocabulary %lld\n",
                (long long)n_trunk, vocab, n_kv, n_kv_g, head_s, head_g, win,
                (long long)cs.n_head_kv_all, (long long)cg.n_head_kv_all,
                (long long)cs.head_dim, (long long)cg.head_dim, (long long)cs.window,
                (long long)trunk.n_embd, (long long)trunk.n_vocab_all);
        return RAD_E_INVAL;
    }
    /* The queries must rotate as the trunk's keys did, or q.k measures the wrong distance. */
    const int64_t rot_g = (int64_t)(head_g * prf + 0.5);
    if (theta_s != cs.theta || theta_g != cg.theta || rot_g != cg.n_rot) {
        fprintf(stderr, "radiance: gemma4 assistant: its rotary (theta %g / %g, %lld of %lld global "
                        "dims) is not the trunk's (%g / %g, %lld): its queries would meet the "
                        "trunk's keys at the wrong angle\n",
                theta_s, theta_g, (long long)rot_g, head_g, cs.theta, cg.theta,
                (long long)cg.n_rot);
        return RAD_E_INVAL;
    }
    /* Centroid masking (use_ordered_embeddings) scores a top-k of vocabulary clusters instead of
     * the whole head. The 31B's head does not use it and it is not implemented, so it is refused. */
    if (ordered) {
        fprintf(stderr, "radiance: gemma4 assistant: use_ordered_embeddings (centroid-masked logits) "
                        "is not implemented\n");
        return RAD_E_UNSUPPORTED;
    }
    int64_t nh = 0;
    if (divide_or_fail(n_h, trunk.world, "draft num_attention_heads", &nh) < 0) return RAD_E_INVAL;
    if (divide_or_fail(ff, trunk.world, "draft intermediate_size", &n_ff) < 0) return RAD_E_INVAL;
    if (nh % cs.n_head_kv || nh % cg.n_head_kv) {
        fprintf(stderr, "radiance: gemma4 assistant: %lld query heads a rank do not group over %lld "
                        "sliding / %lld global kv heads\n",
                (long long)nh, (long long)cs.n_head_kv, (long long)cg.n_head_kv);
        return RAD_E_INVAL;
    }

    /* The layer schedule: `layer_types` names every layer, as the trunk's does. */
    std::vector<int> is_global;
    {
        const char* lt = rad_meta_gets(meta, "draft.text_config.layer_types",
                                       rad_meta_gets(meta, "draft.layer_types", nullptr));
        if (!lt || !*lt || g4_parse_types(lt, n_l, is_global) < 0) {
            fprintf(stderr, "radiance: gemma4 assistant: the `draft.` config's layer_types does not "
                            "name its %lld layers\n", n_l);
            return RAD_E_INVAL;
        }
    }

    const int64_t base = n_main;   /* the head's weight groups, past the trunk's layers */
    g.eps = (float)eps;

    /* ---- the rows. The two classes keep their own query and attention rows, as in the trunk.
     * At TP2 (n_trunk % 256 == 0), column-shard pre_projection [n, 2*n_trunk] across the two
     * natural halves (Rank 0 multiplies b_e, Rank 1 multiplies b_hn), cutting HBM reads by 50%
     * and eliminating b_c, op_hcopy, op_ecopy, and layer 0's standalone rmsnorm via j_pre. */
    shard_pre = (g.world == 2) && ((n_trunk % 256) == 0);
    ClassGeom hs = cs; hs.n_head = nh;
    ClassGeom hgc = cg; hgc.n_head = nh;
    mtp_aq.name              = nm.f("mtp_ktq_aq");
    mtp_aq.rows              = rows;
    mtp_aq.width             = rad::ktq::ktq_aq_row_width({ {n, 2}, {hs.q_dim(), 1}, {hgc.q_dim(), 1}, {n_ff, 1} });
    mtp_aq.name_xb           = nm.f("mtp_ktq_aq_xb");
    mtp_aq.rows_xb           = std::min<int64_t>(rows, KTQI_AQ_XB_MAX_ROWS);
    mtp_aq.width_xb          = rad::ktq::ktq_aq_xb_row_width({ {n, 2}, {hs.q_dim(), 1}, {hgc.q_dim(), 1}, {n_ff, 1} });
    mtp_aq.name_f16          = nm.f("mtp_ktq_aq_f16");
    mtp_aq.rows_f16          = std::min<int64_t>(rows, (int64_t)(KTQI_AQ_MIN_ROWS - 1));
    mtp_aq.width_f16         = rad::ktq::ktq_aq_f16_row_width({ {n, 2}, {hs.q_dim(), 1}, {hgc.q_dim(), 1}, {n_ff, 1} });
    mtp_aq.allow_f16_weights = true;
    mtp_prep.name            = nm.f("mtp_ktq_nt_prep");
    mtp_prep.rows            = rows;
    mtp_prep.width           = rad::ktq::ktq_nt_prep_row_width({ {n, 2} });
    if (!shard_pre) b_c = decl_b(b, nm.f("mtp_c"), g.act_dtype, {rows, 2 * n_trunk});
    b_e   = decl_b(b, nm.f("mtp_e"),   g.act_dtype, {rows, n_trunk});
    b_x   = decl_b(b, nm.f("mtp_x"),   g.act_dtype, {rows, n});
    b_h   = decl_b(b, nm.f("mtp_h"),   g.act_dtype, {rows, n});
    b_gu  = decl_b(b, nm.f("mtp_gu"),  g.act_dtype, {rows, 2 * n_ff});
    b_ffn = decl_b(b, nm.f("mtp_ffn"), g.act_dtype, {rows, n_ff});
    b_hd  = decl_b(b, nm.f("mtp_hd"),  g.act_dtype, {rows, n});
    b_hn  = decl_b(b, nm.f("mtp_hn"),  g.act_dtype, {rows, n_trunk},
                   shard_pre ? RAD_BUF_PERSIST : RAD_BUF_TRANSIENT);
    const rad_buf q_s = decl_b(b, nm.f("mtp_qs"), g.act_dtype, {rows, hs.q_dim()});
    const rad_buf a_s = decl_b(b, nm.f("mtp_as"), g.act_dtype, {rows, hs.q_dim()});
    const rad_buf q_g = decl_b(b, nm.f("mtp_qg"), g.act_dtype, {rows, hgc.q_dim()});
    const rad_buf a_g = decl_b(b, nm.f("mtp_ag"), g.act_dtype, {rows, hgc.q_dim()});

    /* ---- the entry: either TP2 column-sharded halves (b_e on Rank 0, b_hn on Rank 1) or the
     * joined 2*n_trunk row `b_c` (left half b_e, right half src/b_hn). */
    op_hsrc = rw(b, RAD_OP(b, "gather_rows",
                   RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n_trunk), RAD_STR("dtype", g.dtype)),
                   RAD_NOWEIGHTS),
                 {src}, {shard_pre ? b_hn : b_c});
    if (!shard_pre) {
        op_hcopy = rw(b, RAD_OP(b, "cast",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n_trunk),
                                   RAD_STR("from", g.dtype), RAD_STR("to", g.dtype)),
                        RAD_NOWEIGHTS),
                      {b_hn}, {b_c});
    }
    /* A quantised table: every rank gathers whole rows (G4TokTable), so there is nothing to sum. */
    if (tok.quantised()) {
        op_embed = tok.gather(b, g, rows, b_e, nm.f("mtp_e_host"), &b_e_host, &op_embed_copy);
        RAD_ARCH_TRY(esc.declare(b, nm, "mtp_escale", g, rows, b_e, g.n_embd,
                                 gemma4::embed_scale(g.n_embd)));
    } else {
        op_embed = rw(b, RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n_embd", n_trunk),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                   RAD_INT("vocab_offset", g.vocab_off),
                                   RAD_F64("mult", gemma4::embed_scale(n_trunk))),
                        RAD_WEIGHTS(w_tok)),
                      {}, {b_e});
    }
    if (g.world > 1 && !tok.quantised())
        op_embed_ar = rw(b, RAD_OP(b, "all_reduce",
                             RAD_PARAMS(RAD_INT("world_size", g.world),
                                        RAD_RANGE("numel", n_trunk, rows * n_trunk),
                                        RAD_STR("dtype", g.dtype), RAD_INT("exact", 1)),
                             RAD_NOWEIGHTS),
                         {b_e}, {b_e});
    if (!shard_pre) {
        op_ecopy = rw(b, RAD_OP(b, "cast",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n_trunk),
                                   RAD_STR("from", g.dtype), RAD_STR("to", g.dtype)),
                        RAD_NOWEIGHTS),
                      {b_e}, {b_c});
    }
    if (!op_hsrc || !op_embed || (!shard_pre && (!op_hcopy || !op_ecopy)) ||
        (g.world > 1 && !tok.quantised() && !op_embed_ar))
        return RAD_E_INVAL;

    pre_in = shard_pre ? ((g.rank == 0) ? b_e : b_hn) : b_c;
    RAD_ARCH_TRY(ln_pre.declare(b, nm, g, nm.f("mtp.pre_proj"), { nm.ckpt("draft.pre_projection.weight") },
                                n, shard_pre ? n_trunk : (2 * n_trunk),
                                shard_pre ? RAD_SHARD_COL : RAD_SHARD_NONE,
                                grp_layer((int)(base + n_l)),
                                pre_in, b_x));

    /* The head's n-wide norm (plain gain), residual add and all-reduce. */
    auto norm = [&](rad_weight w, rad_buf x, rad_buf y) {
        return rw(b, RAD_OP(b, "rmsnorm",
                     RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("eps", eps),
                                RAD_F64("wadd", 0.0), RAD_STR("dtype", g.dtype)),
                     RAD_WEIGHTS(w)),
                  {x}, {y});
    };
    auto add = [&]() {
        return rw(b, RAD_OP(b, "add",
                     RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_STR("dtype", g.dtype)),
                     RAD_NOWEIGHTS),
                  {b_x, b_h}, {b_x});
    };
    auto all_reduce_buf = [&](rad_buf buf) {
        return rw(b, RAD_OP(b, "all_reduce",
                     RAD_PARAMS(RAD_INT("world_size", g.world), RAD_RANGE("numel", n, rows * n),
                                RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                                RAD_INT("min_bytes", g.wire_min_bytes)),
                     RAD_NOWEIGHTS),
                  {buf}, {buf});
    };
    auto all_reduce = [&]() { return all_reduce_buf(b_h); };
    if (shard_pre) {
        op_pre_ar = all_reduce_buf(b_x);
        if (!op_pre_ar) return RAD_E_INVAL;
    }

    /* ---- the layers. */
    layers.resize((size_t)n_l);
    for (int64_t l = 0; l < n_l; ++l) {
        HLayer& L = layers[(size_t)l];
        const int gl = (int)(base + l);
        L.global = is_global[(size_t)l] == 1;
        L.cls = L.global ? hgc : hs;
        L.trunk_layer = L.global ? last_full : last_sliding;
        L.kv = L.global ? kv_g : kv_s;
        L.q = L.global ? q_g : q_s;
        L.attn = L.global ? a_g : a_s;
        if (L.trunk_layer < 0) {
            fprintf(stderr, "radiance: gemma4 assistant: layer %lld reads a %s trunk layer and the "
                            "trunk has none\n", (long long)l, L.global ? "full" : "sliding");
            return RAD_E_INVAL;
        }
        const char* pre = "draft.model.layers";
        RAD_ARCH_TRY(map_copy(b, nm.f("mtp.blk.%lld.attn_norm.weight", (long long)l),
                              nm.ckpt("%s.%lld.input_layernorm.weight", pre, (long long)l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("mtp.blk.%lld.attn_q_norm.weight", (long long)l),
                              nm.ckpt("%s.%lld.self_attn.q_norm.weight", pre, (long long)l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("mtp.blk.%lld.attn_post_norm.weight", (long long)l),
                              nm.ckpt("%s.%lld.post_attention_layernorm.weight", pre, (long long)l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("mtp.blk.%lld.ffn_norm.weight", (long long)l),
                              nm.ckpt("%s.%lld.pre_feedforward_layernorm.weight", pre, (long long)l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("mtp.blk.%lld.ffn_post_norm.weight", (long long)l),
                              nm.ckpt("%s.%lld.post_feedforward_layernorm.weight", pre, (long long)l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("mtp.blk.%lld.layer_scalar", (long long)l),
                              nm.ckpt("%s.%lld.layer_scalar", pre, (long long)l)));
        L.w_norm   = decl_w(b, nm.f("mtp.blk.%lld.attn_norm.weight", (long long)l), RAD_BF16, {n},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(gl));
        L.w_qn     = decl_w(b, nm.f("mtp.blk.%lld.attn_q_norm.weight", (long long)l), RAD_BF16,
                            {L.cls.head_dim}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(gl));
        L.w_post   = decl_w(b, nm.f("mtp.blk.%lld.attn_post_norm.weight", (long long)l), RAD_BF16, {n},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(gl));
        L.w_fnorm  = decl_w(b, nm.f("mtp.blk.%lld.ffn_norm.weight", (long long)l), RAD_BF16, {n},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(gl));
        L.w_fpost  = decl_w(b, nm.f("mtp.blk.%lld.ffn_post_norm.weight", (long long)l), RAD_BF16, {n},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(gl));
        L.w_scalar = decl_w(b, nm.f("mtp.blk.%lld.layer_scalar", (long long)l), RAD_BF16, {1},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(gl));

        RAD_ARCH_TRY(L.ln_q.declare(b, nm, g, nm.f("mtp.blk.%lld.attn_q", (long long)l),
                                    { nm.ckpt("%s.%lld.self_attn.q_proj.weight", pre, (long long)l) },
                                    L.cls.q_dim(), n, RAD_SHARD_ROW, grp_layer(gl), b_h, L.q,
                                    {}, nullptr, true));
        if (L.ln_q.ktq) {
            if (l == 0) {
                RAD_ARCH_TRY(L.aq_q.declare(b, rows, n, "rmsnorm", eps, 0.0, g.act_dtype,
                                            { &L.ln_q.xw }, &mtp_aq, b_x, 0, L.w_norm, 0,
                                            /*allow_xb=*/false, /*limit=*/0.0, /*reserve_xb=*/true));
            } else {
                RAD_ARCH_TRY(L.aq_q.declare(b, rows, n, "none", 0.0, 0.0, g.act_dtype,
                                            { &L.ln_q.xw }, &mtp_aq, b_h, 0, 0, 0,
                                            /*allow_xb=*/false, /*limit=*/0.0, /*reserve_xb=*/true));
            }
        }
        RAD_ARCH_TRY(L.ln_q.finalize_ktq_proj(b, g, b_h, L.q, L.aq_q.any() ? &L.aq_q : nullptr, 0));

        RAD_ARCH_TRY(L.ln_o.declare(b, nm, g, nm.f("mtp.blk.%lld.attn_o", (long long)l),
                                    { nm.ckpt("%s.%lld.self_attn.o_proj.weight", pre, (long long)l) },
                                    n, L.cls.q_dim(), RAD_SHARD_COL, grp_layer(gl), L.attn, b_h,
                                    {}, nullptr, true));
        if (L.ln_o.ktq &&
            (rad::ktq::ktq_kernel_opts().int8_verify || rad::ktq::ktq_aq_i8g128_weight(L.ln_o.xw))) {
            RAD_ARCH_TRY(L.aq_o.declare(b, rows, L.cls.q_dim(), "none", 0.0, 0.0, g.act_dtype,
                                        { &L.ln_o.xw }, &mtp_aq, L.attn, 0, 0, 0, /*allow_xb=*/false));
        }
        RAD_ARCH_TRY(L.ln_o.finalize_ktq_proj(b, g, L.attn, b_h, L.aq_o.op ? &L.aq_o : nullptr, 0));

        RAD_ARCH_TRY(L.ln_gu.declare(b, nm, g, nm.f("mtp.blk.%lld.ffn_gate_up", (long long)l),
                                     { nm.ckpt("%s.%lld.mlp.gate_proj.weight", pre, (long long)l),
                                       nm.ckpt("%s.%lld.mlp.up_proj.weight",   pre, (long long)l) },
                                     2 * n_ff, n, RAD_SHARD_ROW, grp_layer(gl), b_h, b_gu,
                                     { n_ff, n_ff }, nullptr, true));
        if (L.ln_gu.ktq && rad::ktq::ktq_aq_weight(L.ln_gu.xw) &&
            (rad::ktq::ktq_kernel_opts().int8_verify || L.ln_gu.xw.w_suh1 ||
             rad::ktq::ktq_aq_i8g128_weight(L.ln_gu.xw))) {
            RAD_ARCH_TRY(L.aq_gu.declare(b, rows, n, "none", 0.0, 0.0, g.act_dtype,
                                         { &L.ln_gu.xw }, &mtp_aq, b_h, 0, 0, 0,
                                         /*allow_xb=*/(L.ln_gu.xw.w_suh1 != 0), /*limit=*/0.0,
                                         /*reserve_xb=*/true));
        }
        if (L.ln_gu.ktq && L.ln_gu.xw.w_suh1 != 0) {
            RAD_ARCH_TRY(L.prep_gu.declare(b, rows, n, g.act_dtype,
                                           { &L.ln_gu.xw }, &mtp_prep, b_h,
                                           L.aq_gu.op ? &L.aq_gu : nullptr));
        }
        RAD_ARCH_TRY(L.ln_gu.finalize_ktq_proj(b, g, b_h, b_gu,
                                               L.aq_gu.any() ? &L.aq_gu : nullptr, 0,
                                               L.prep_gu.op ? &L.prep_gu : nullptr));

        RAD_ARCH_TRY(L.ln_down.declare(b, nm, g, nm.f("mtp.blk.%lld.ffn_down", (long long)l),
                                       { nm.ckpt("%s.%lld.mlp.down_proj.weight", pre, (long long)l) },
                                       n, n_ff, RAD_SHARD_COL, grp_layer(gl), b_ffn, b_h,
                                       {}, nullptr, true));
        if (L.ln_down.ktq) {
            RAD_ARCH_TRY(L.aq_down.declare(b, rows, n_ff, "gelu_mul", 0.0, 0.0, g.act_dtype,
                                           { &L.ln_down.xw }, &mtp_aq, b_gu, 0, 0, 0));
        }
        RAD_ARCH_TRY(L.ln_down.finalize_ktq_proj(b, g, b_ffn, b_h,
                                                 L.aq_down.any() ? &L.aq_down : nullptr, 0));

        L.op_norm = norm(L.w_norm, b_x, b_h);
        L.op_qn = rw(b, RAD_OP(b, "rmsnorm",
                       RAD_PARAMS(RAD_RANGE("M", 1, rows * L.cls.n_head), RAD_INT("n", L.cls.head_dim),
                                  RAD_F64("eps", eps), RAD_F64("wadd", 0.0), RAD_STR("dtype", g.dtype)),
                       RAD_WEIGHTS(L.w_qn)),
                     {L.q}, {L.q});
        L.op_rq = rw(b, RAD_OP(b, "rope",
                       RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", L.cls.head_dim),
                                  RAD_INT("n_head", L.cls.n_head), RAD_INT("n_head_kv", 0),
                                  RAD_F64("theta", L.cls.theta), RAD_F64("scale", L.cls.scale),
                                  RAD_STR("mode", "neox"), RAD_INT("rotary_dim", L.cls.n_rot),
                                  RAD_STR("ladder", L.cls.head_ladder ? "head" : "rotary")),
                       RAD_NOWEIGHTS),
                     {L.q}, {L.q});
        const bool qnr_hd_ok = L.cls.head_dim == 128 || L.cls.head_dim == 256 || L.cls.head_dim == 512;
        if (!g.rope_mc && g.yarn.factor == 0.0f && std::strcmp(g.dtype, "bf16") == 0 && qnr_hd_ok &&
            rad_op_declared(b, "q_norm_rope")) {
            L.op_qnr = RAD_OP_OPT(b, "q_norm_rope",
                           RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", L.cls.head_dim),
                                      RAD_INT("n_head", L.cls.n_head), RAD_F64("theta", L.cls.theta),
                                      RAD_F64("eps", eps), RAD_F64("scale", L.cls.scale),
                                      RAD_STR("mode", "neox"), RAD_INT("rotary_dim", L.cls.n_rot),
                                      RAD_STR("ladder", L.cls.head_ladder ? "head" : "rotary"),
                                      RAD_F64("wadd", 0.0), RAD_STR("dtype", g.dtype)),
                           RAD_WEIGHTS(L.w_qn));
            if (L.op_qnr && rad_op_resolved(b, L.op_qnr))
                L.op_qnr = rw(b, L.op_qnr, {L.q}, {L.q});
            else
                L.op_qnr = 0;
        }
        /* One query row per sequence over the trunk's cache, at scale 1 like the trunk. Global
         * h512 layers use attn_paged_qrow so libr4d chains them (matching the trunk). */
        const char* head_attn_op =
            (L.cls.head_dim > 256 && rad_op_declared(b, "attn_paged_qrow")) ? "attn_paged_qrow" : "attn_paged";
        L.op_attn = rw(b, RAD_OP(b, head_attn_op,
                         RAD_PARAMS(RAD_RANGE("q_len", 1, 1), RAD_INT("head_dim", L.cls.head_dim),
                                    RAD_INT("gqa", L.cls.gqa()), RAD_INT("causal", 1),
                                    RAD_INT("window", L.cls.window), RAD_INT("n_head", L.cls.n_head),
                                    RAD_INT("block_size", RAD_KV_BLOCK), RAD_INT("max_seqs", rows),
                                    RAD_INT("max_ctx", g.max_ctx), RAD_F64("scale", 1.0),
                                    RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                         RAD_NOWEIGHTS),
                       {L.q}, {L.attn});
        if (g.world > 1) L.op_ar = all_reduce();
        L.op_post  = norm(L.w_post, b_h, b_h);
        L.op_add   = add();
        L.op_fnorm = norm(L.w_fnorm, b_x, b_h);
        L.op_act = rw(b, RAD_OP(b, "gelu_mul",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n_ff), RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                      {b_gu}, {b_ffn});
        if (g.world > 1) L.op_far = all_reduce();
        L.op_fpost = norm(L.w_fpost, b_h, b_h);
        L.op_fadd  = add();
        L.op_scale = rw(b, RAD_OP(b, "scale",
                          RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_STR("dtype", g.dtype)),
                          RAD_WEIGHTS(L.w_scalar)),
                        {b_x}, {b_x});
        if (!L.op_norm || !L.op_qn || !L.op_rq || !L.op_attn || !L.op_post || !L.op_add ||
            !L.op_fnorm || !L.op_act || !L.op_fpost || !L.op_fadd || !L.op_scale ||
            (g.world > 1 && (!L.op_ar || !L.op_far)))
            return RAD_E_INVAL;
    }

    /* ---- the exit: the final norm, the head's own lm_head, and h' for the next round. */
    RAD_ARCH_TRY(map_copy(b, nm.f("mtp.output_norm.weight"), nm.ckpt("draft.model.norm.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("mtp.output.weight"), nm.ckpt("draft.model.embed_tokens.weight")));
    w_norm = decl_w(b, nm.f("mtp.output_norm.weight"), RAD_BF16, {n}, RAD_ACCESS_PER_TOKEN,
                    RAD_SHARD_NONE, grp_layer((int)(base + n_l)));
    /* Vocab-sharded like the trunk's: the draft's logits go through the same sampler chain, which
     * merges the ranks' candidates. Declared at its codes' dtype (bf16 as shipped, or int8 / block
     * fp8 where a recipe makes it so), selecting the matching logits_gemm kernel. It is a round's
     * largest read, and quantising it only affects proposals, which the trunk verifies. */
    logits_vocab = trunk_logits_vocab;
    {
        RadEncoding lm_enc{};
        const bool lm_known = weight_enc(b, nm.f("mtp.output.weight"), &lm_enc);
        if (lm_known && rad::arch::linear_is_w8h(lm_enc)) {
            fprintf(stderr, "radiance: gemma4_ktq: 'mtp.output.weight' is a rotated int8 weight; "
                            "the head is served as a ktqi, bf16, or plain int8/fp8 weight\n");
            return RAD_E_FORMAT;
        }
        if (lm_known && ktqi_encoding_is(&lm_enc)) {
            RAD_ARCH_TRY(rad::ktq::decl_ktq_weight(b, nm.f("mtp.output.weight"), g.n_vocab, n,
                                                   RAD_SHARD_ROW, grp_layer((int)(base + n_l)),
                                                   0, nullptr, &wt_lm, g.world));
            if (wt_lm.replicated && logits_vocab != g.n_vocab_all) {
                fprintf(stderr, "radiance: gemma4_ktq: mtp.output.weight is replicated R16 ktqi "
                                "while trunk output.weight is sharded; encode both as R16 ktqi\n");
                return RAD_E_UNSUPPORTED;
            }
        } else {
            w_lm = decl_w(b, nm.f("mtp.output.weight"),
                          weight_codes_dtype(b, nm.f("mtp.output.weight"), RAD_BF16),
                          {g.n_vocab, n}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW,
                          grp_layer((int)(base + n_l)));
            if (!w_lm) return RAD_E_INVAL;
        }
    }
    op_norm = norm(w_norm, b_x, b_hd);
    /* Fuse the assistant head's per-layer residual junctions (all-reduce, post-norm, residual add,
     * [layer_scalar], next norm) via non-grouped rmsnorm_quant_i8 / ar_rmsnorm_quant_i8 when
     * served: saves 28 launches per draft round at TP2/TP4 (20 at TP1) with bit-identical math. */
    hg = g;
    hg.n_embd = n;
    hg.eps = (float)eps;
    hg.wadd = 0.0f;
    if (!layers.empty() && (n % 16) == 0 && rad_op_declared(b, "rmsnorm_quant_i8")) {
        const rad_buf jq8 = decl_b(b, nm.f("mtp.junction.q8"), RAD_I8,  { rows, n }, RAD_BUF_PERSIST);
        const rad_buf js8 = decl_b(b, nm.f("mtp.junction.s8"), RAD_F32, { rows, 1 }, RAD_BUF_PERSIST);
        bool ok = jq8 && js8;
        if (ok && shard_pre) {
            RAD_ARCH_TRY(j_pre.declare_raw(b, hg, b_x, 0, layers[0].w_norm, 0, 0,
                                           /*grp=*/false, jq8, js8, 1, b_h, rows, /*full_res=*/true,
                                           /*allow_ar=*/true, /*pure_bf16=*/true,
                                           /*allow_no_res_ar=*/true));
            ok = j_pre.op != 0;
            if (ok && layers[0].ln_q.ktq)
                j_pre.declare_rot(b, hg, layers[0].aq_q, rad::ktq::KtqNtPrep{},
                                  /*need_y=*/false, /*allow_no_res_ar=*/true);
        }
        for (size_t l = 0; ok && l < layers.size(); ++l) {
            HLayer& L = layers[l];
            RAD_ARCH_TRY(L.j_am.declare_raw(b, hg, b_h, b_x, L.w_fnorm, L.w_post, 0,
                                            /*grp=*/false, jq8, js8, 1, b_h, rows, /*full_res=*/true,
                                            /*allow_ar=*/true, /*pure_bf16=*/true));
            ok = L.j_am.op != 0;
            if (ok && L.ln_gu.ktq)
                L.j_am.declare_rot(b, hg, L.aq_gu, L.prep_gu, /*need_y=*/false);
            if (ok && l + 1 < layers.size()) {
                HLayer& nx = layers[l + 1];
                RAD_ARCH_TRY(L.j_ma.declare_raw(b, hg, b_h, b_x, nx.w_norm, L.w_fpost,
                                                L.w_scalar, /*grp=*/false, jq8, js8, 1, b_h, rows,
                                                /*full_res=*/true, /*allow_ar=*/true,
                                                /*pure_bf16=*/true));
                ok = L.j_ma.op != 0;
                if (ok && nx.ln_q.ktq)
                    L.j_ma.declare_rot(b, hg, nx.aq_q, rad::ktq::KtqNtPrep{}, /*need_y=*/false);
            }
        }
        if (ok) {
            const HLayer& last_l = layers.back();
            RAD_ARCH_TRY(j_last.declare_raw(b, hg, b_h, b_x, w_norm, last_l.w_fpost,
                                            last_l.w_scalar, /*grp=*/false, jq8, js8, 1, b_hd,
                                            rows, /*full_res=*/true, /*allow_ar=*/true,
                                            /*pure_bf16=*/true));
            ok = j_last.op != 0;
        }
        if (ok) {
            for (size_t l = 0; l < layers.size(); ++l) {
                HLayer& L = layers[l];
                if (L.ln_gu.ktq) {
                    L.aq_gu.declare_sandwich(b, &mtp_aq, b_x, b_h, L.w_fnorm, L.w_post, 0,
                                             hg.eps, hg.wadd);
                    L.prep_gu.declare_sandwich(b, &mtp_prep, b_x, b_h, L.w_fnorm, L.w_post, 0,
                                               hg.eps, hg.wadd);
                    L.prep_gu.declare_plain(b, b_h);
                }
                if (l + 1 < layers.size() && layers[l + 1].ln_q.ktq)
                    layers[l + 1].aq_q.declare_sandwich(b, &mtp_aq, b_x, b_h,
                                                        layers[l + 1].w_norm, L.w_fpost, L.w_scalar,
                                                        hg.eps, hg.wadd);
            }
        }
        fuse = ok;
        bool ar = ok && (g.world == 2 || g.world == 4);
        int64_t rlim = rows;
        if (ar && shard_pre) {
            ar = j_pre.has_ar();
            if (ar) rlim = std::min(rlim, j_pre.ar_top());
        }
        for (size_t l = 0; ar && l < layers.size(); ++l) {
            const HLayer& L = layers[l];
            ar = L.j_am.has_ar() && (l + 1 >= layers.size() || L.j_ma.has_ar());
            if (ar) rlim = std::min(rlim, L.j_am.ar_top());
            if (ar && l + 1 < layers.size()) rlim = std::min(rlim, L.j_ma.ar_top());
        }
        if (ar) {
            ar = j_last.has_ar();
            if (ar) rlim = std::min(rlim, j_last.ar_top());
        }
        fuse_ar = ar;
        ar_rows = ar ? rlim : 0;
    }
    const int64_t mtp_vocab = (wt_lm.is_ktq && wt_lm.replicated) ? g.n_vocab_all : g.n_vocab;
    const bool need_sharded_gather = (mtp_vocab != logits_vocab);
    sharded_gather = need_sharded_gather;
    if (need_sharded_gather) {
        if (g.world <= 1 || logits_vocab != g.n_vocab_all || (g.n_vocab / 8) % 4 != 0 ||
            !rad_op_declared(b, "all_gather"))
            return RAD_E_UNSUPPORTED;
        b_logits_span = decl_b(b, nm.f("mtp.logits_span"), RAD_F32, {rows, g.n_vocab});
        if (!b_logits_span) return RAD_E_INVAL;
    }
    const rad_buf mtp_lout = need_sharded_gather ? b_logits_span : logits;
    bool cap_fused = false;
    if (wt_lm.is_ktq) {
        if (softcap > 0.0 && wt_lm.is_ktqi) {
            op_logits = rad::ktq::decl_ktq_proj(b, rows, mtp_vocab, n, g.dtype, wt_lm, b_hd, mtp_lout,
                                                nullptr, 0, nullptr, softcap);
            if (op_logits && rad_op_resolved(b, op_logits)) {
                cap_fused = true;
            } else {
                op_logits = 0;
            }
        }
        if (!op_logits)
            op_logits = rad::ktq::decl_ktq_proj(b, rows, mtp_vocab, n, g.dtype, wt_lm, b_hd, mtp_lout);
        if (wt_lm.replicated && wt_lm.r16 && g.world > 1 && rad_op_declared(b, "all_gather")) {
            const int64_t V = g.n_vocab_all, Vr = V / g.world;
            if (V % (128 * g.world) == 0 && (Vr / 8) % 4 == 0) {
                const int64_t srows = std::min<int64_t>(rows, KTQI_SPAN_MAX_ROWS);
                b_logits_span = decl_b(b, nm.f("mtp.logits_span"), RAD_F32, {srows, Vr});
                if (!b_logits_span) return RAD_E_INVAL;
                op_logits_span = rad::ktq::decl_ktq_proj_span(b, srows, Vr, n, wt_lm, g.rank * Vr,
                                                              V, b_hd, b_logits_span,
                                                              cap_fused ? softcap : 0.0);
                op_logits_gather = rw(b, RAD_OP(b, "all_gather",
                                                RAD_PARAMS(RAD_INT("world_size", g.world),
                                                           RAD_RANGE("numel", Vr, srows * Vr),
                                                           RAD_STR("dtype", "f32"),
                                                           RAD_INT("row", Vr / 8)),
                                                RAD_NOWEIGHTS),
                                      {b_logits_span}, {logits});
                if (op_logits_span && op_logits_gather &&
                    rad_op_resolved(b, op_logits_span) &&
                    rad_op_resolved(b, op_logits_gather)) {
                    head_span_rows = srows;
                } else {
                    op_logits_span = op_logits_gather = 0;
                }
            }
        }
    } else {
        op_logits = rw(b, RAD_OP(b, "logits_gemm",
                         RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n_vocab", g.n_vocab),
                                    RAD_INT("n_embd", n), RAD_STR("dtype", g.dtype)),
                         RAD_WEIGHTS(w_lm)),
                       {b_hd}, {mtp_lout});
    }
    if (need_sharded_gather) {
        op_logits_gather = rw(b, RAD_OP(b, "all_gather",
                                        RAD_PARAMS(RAD_INT("world_size", g.world),
                                                   RAD_RANGE("numel", g.n_vocab, rows * g.n_vocab),
                                                   RAD_STR("dtype", "f32"),
                                                   RAD_INT("row", g.n_vocab / 8)),
                                        RAD_NOWEIGHTS),
                              {b_logits_span}, {logits});
        if (!op_logits_gather || !rad_op_resolved(b, op_logits_gather))
            return RAD_E_UNSUPPORTED;
    }
    head_softcap_fused = cap_fused;
    if (softcap > 0.0 && !head_softcap_fused)
        op_cap = rw(b, RAD_OP(b, "logit_softcap",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", logits_vocab),
                                 RAD_F64("cap", softcap), RAD_STR("dtype", "f32")),
                      RAD_NOWEIGHTS),
                    {logits}, {logits});
    if (!op_norm || !op_logits || (softcap > 0.0 && !head_softcap_fused && !op_cap)) return RAD_E_INVAL;
    /* post_projection last: h' is the next round's input, read by the head's first op
     * (op_hcopy). Declared here, its buffer lives across the whole head, so nothing in a pass can
     * overwrite it before the next round reads it. */
    RAD_ARCH_TRY(ln_post.declare(b, nm, g, nm.f("mtp.post_proj"), { nm.ckpt("draft.post_projection.weight") },
                                 n_trunk, n, RAD_SHARD_NONE, grp_layer((int)(base + n_l)),
                                 b_hd, b_hn));

    rad_note(b, "the assistant head is declared: %lld layer(s) of width %lld at absolute %lld..%lld, "
                "reading the trunk's cache at layer %d (sliding) and %d (full); no cache of its own, "
                "every round at the committed position",
             (long long)n_l, (long long)n, (long long)base, (long long)(base + n_l - 1),
             last_sliding, last_full);
    return RAD_OK;
}

/* One pass, over the batch staged for a head with no cache of its own: one row per drafting
 * sequence, at the committed position, with the context ending there. */
void Gemma4Head::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    if (T <= 0) return;
    if (batch->draft_pass < 0) {
        /* Every row must be a drafting row, as rad_drafter_shared_kv requested; anything else
         * was built for a head with its own cache. */
        if (batch->n_draft_out != T || batch->n_out != T) {
            rad_step_fail(c, "the gemma4 assistant head was handed a history pass that is not one row "
                             "a drafting sequence; it keeps no cache of its own and drafts from that "
                             "shape only (rad_drafter_shared_kv)");
            return;
        }
        if (shard_pre) {
            RAD_ISSUE_N(c, op_hsrc, T, RAD_B(src), praw(batch->out_ids, RAD_I32, T), brows(b_hn, T));
        } else {
            RAD_ISSUE_N(c, op_hsrc, T, RAD_B(src), praw(batch->out_ids, RAD_I32, T),
                        bcol(b_c, n_trunk, n_trunk, T));
        }
    } else if (!shard_pre) {
        RAD_ISSUE_N(c, op_hcopy, T, brows(b_hn, T), bcol(b_c, n_trunk, n_trunk, T));
    }
    if (tok.quantised()) {
        tok.issue(c, op_embed, batch->token_ids, T, b_e, b_e_host, op_embed_copy);
        esc.step(c, b_e, T);
    } else {
        RAD_ISSUE(c, op_embed, praw(batch->token_ids, RAD_I32, T), RAD_W(w_tok), brows(b_e, T));
    }
    if (op_embed_ar) RAD_ISSUE_N(c, op_embed_ar, T * n_trunk, brows(b_e, T), RAD_NONE);
    if (!shard_pre)
        RAD_ISSUE_N(c, op_ecopy, T, brows(b_e, T), bcol(b_c, 0, n_trunk, T));
    ln_pre.step(c, pre_in, b_x, T);

    const bool far = fuse_ar && T <= ar_rows && g4_junc_ar_exact(hg, T, batch->phase);
    const rad::ktq::KtqAq*     aq_q_in   = nullptr;
    const rad::ktq::KtqNtPrep* prep_q_in = nullptr;
    bool l0_norm_done = false;
    if (shard_pre) {
        if (fuse && far && j_pre.has_ar()) {
            j_pre.step(c, T, /*with_ar=*/true, &aq_q_in, &prep_q_in);
            l0_norm_done = true;
        } else {
            RAD_ISSUE_N(c, op_pre_ar, T * n, brows(b_x, T), RAD_NONE);
        }
    }
    for (size_t li = 0; li < layers.size(); ++li) {
        const HLayer& L = layers[li];
        const bool last = li + 1 == layers.size();
        const RadKVGroupBatch* kvb = kv_batch(batch, L.kv);
        const rad::ktq::KtqAq* aqq = aq_q_in;
        if (!fuse || (li == 0 && !l0_norm_done)) {
            prep_q_in = nullptr;
            aqq = (li == 0 && L.aq_q.g != 0) ? L.aq_q.issue(c, T) : nullptr;
            if (!aqq) RAD_ISSUE(c, L.op_norm, brows(b_x, T), RAD_W(L.w_norm), brows(b_h, T));
        } else if (!aqq && !prep_q_in && L.aq_q.g == 0) {
            aqq = L.aq_q.issue(c, T);
        }
        L.ln_q.step(c, b_h, L.q, T, aqq, prep_q_in);
        aq_q_in = nullptr;
        prep_q_in = nullptr;
        if (L.op_qnr) {
            RAD_ISSUE_N(c, L.op_qnr, T, brows(L.q, T), rope_posmc(g, batch, T), RAD_W(L.w_qn));
        } else {
            RAD_ISSUE_N(c, L.op_qn, T * L.cls.n_head, brows(L.q, T), RAD_W(L.w_qn), brows(L.q, T));
            RAD_ISSUE(c, L.op_rq, brows(L.q, T), rope_posmc(g, batch, T));
        }
        RAD_ISSUE_N(c, L.op_attn, batch->max_q_len,
                    brows(L.q, T), kv_cache(L.kv, L.trunk_layer),
                    praw2(kvb ? kvb->block_table : nullptr, RAD_I32, batch->n_seq,
                          kvb ? kvb->block_table_pitch : 0),
                    praw(kvb ? kvb->seqused : nullptr, RAD_I32, batch->n_seq),
                    RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                    brows(L.attn, T));
        const rad::ktq::KtqAq* aqo = L.aq_o.issue(c, T);
        L.ln_o.step(c, L.attn, b_h, T, aqo);
        const rad::ktq::KtqAq*     aq_gu_in   = nullptr;
        const rad::ktq::KtqNtPrep* prep_gu_in = nullptr;
        if (fuse) {
            if (L.op_ar && !far) RAD_ISSUE_N(c, L.op_ar, T * n, brows(b_h, T), RAD_NONE);
            if (!far) {
                aq_gu_in = L.aq_gu.issue_sandwich(c, T);
                if (!aq_gu_in) prep_gu_in = L.prep_gu.issue_sandwich(c, T);
            }
            if (!aq_gu_in && !prep_gu_in) L.j_am.step(c, T, far, &aq_gu_in, &prep_gu_in);
        } else {
            if (L.op_ar) RAD_ISSUE_N(c, L.op_ar, T * n, brows(b_h, T), RAD_NONE);
            RAD_ISSUE_N(c, L.op_post, T, brows(b_h, T), RAD_W(L.w_post), brows(b_h, T));
            RAD_ISSUE(c, L.op_add, brows(b_x, T), brows(b_h, T), brows(b_x, T));
            RAD_ISSUE(c, L.op_fnorm, brows(b_x, T), RAD_W(L.w_fnorm), brows(b_h, T));
        }
        const rad::ktq::KtqAq* aqgu = aq_gu_in ? aq_gu_in
                                               : (prep_gu_in ? nullptr
                                                             : ((L.aq_gu.op != 0 && L.aq_gu.g == 0) ? L.aq_gu.issue(c, T) : nullptr));
        const rad::ktq::KtqNtPrep* pgu = aqgu ? nullptr : (prep_gu_in ? prep_gu_in : L.prep_gu.issue(c, T));
        L.ln_gu.step(c, b_h, b_gu, T, aqgu, pgu);
        const rad::ktq::KtqAq* aqd = L.aq_down.issue(c, T);
        if (aqd) {
            L.ln_down.step(c, b_ffn, b_h, T, aqd);
        } else {
            RAD_ISSUE(c, L.op_act, brows(b_gu, T), brows(b_ffn, T));
            L.ln_down.step(c, b_ffn, b_h, T);
        }
        if (fuse) {
            if (L.op_far && !far) RAD_ISSUE_N(c, L.op_far, T * n, brows(b_h, T), RAD_NONE);
            if (!last) {
                if (!far) aq_q_in = layers[li + 1].aq_q.issue_sandwich(c, T);
                if (!aq_q_in) L.j_ma.step(c, T, far, &aq_q_in, &prep_q_in);
            } else {
                j_last.step(c, T, far);
            }
        } else {
            if (L.op_far) RAD_ISSUE_N(c, L.op_far, T * n, brows(b_h, T), RAD_NONE);
            RAD_ISSUE_N(c, L.op_fpost, T, brows(b_h, T), RAD_W(L.w_fpost), brows(b_h, T));
            RAD_ISSUE(c, L.op_fadd, brows(b_x, T), brows(b_h, T), brows(b_x, T));
            RAD_ISSUE(c, L.op_scale, brows(b_x, T), RAD_W(L.w_scalar), brows(b_x, T));
        }
    }

    if (!fuse) RAD_ISSUE(c, op_norm, brows(b_x, T), RAD_W(w_norm), brows(b_hd, T));
    if (wt_lm.is_ktq) {
        if (op_logits_span && T <= head_span_rows) {
            const int64_t Vr = g.n_vocab_all / g.world;
            rad::ktq::issue_ktq_proj(c, op_logits_span, T, wt_lm, b_hd, b_logits_span);
            RAD_ISSUE_N(c, op_logits_gather, T * Vr, brows(b_logits_span, T), brows(logits, T));
        } else if (sharded_gather) {
            rad::ktq::issue_ktq_proj(c, op_logits, T, wt_lm, b_hd, b_logits_span);
            RAD_ISSUE_N(c, op_logits_gather, T * g.n_vocab, brows(b_logits_span, T), brows(logits, T));
        } else {
            rad::ktq::issue_ktq_proj(c, op_logits, T, wt_lm, b_hd, logits);
        }
    } else if (sharded_gather) {
        RAD_ISSUE_N(c, op_logits, T, brows(b_hd, T), RAD_W(w_lm), brows(b_logits_span, T));
        RAD_ISSUE_N(c, op_logits_gather, T * g.n_vocab, brows(b_logits_span, T), brows(logits, T));
    } else {
        RAD_ISSUE_N(c, op_logits, T, brows(b_hd, T), RAD_W(w_lm), brows(logits, T));
    }
    if (op_cap) RAD_ISSUE_N(c, op_cap, T, brows(logits, T), brows(logits, T));
    ln_post.step(c, b_hd, b_hn, T);
}

/* The prefill overlap's smallest slice (trunk_overlap). It is above every row band the sliced
 * kernels have, with room to spare: the int8 GEMMs' skinny band (64) and r4d_act_threads' last
 * width change at these widths (120 rows), which fixes the norms' and the quantisers'
 * sum-of-squares partition. And it is large enough that a slice's reduction is worth a second
 * lane. */
static constexpr int64_t kOverlapRows = 512;
/* ...and above an a4 linear's decode band, so a slice always reads the int8 pair a junction's
 * slice writes (G4Linear::gemm_rows, G4Junction::step_rows). */
static_assert(kOverlapRows > G4Linear::kA4Split, "a prefill slice inside an a4 decode band");

/* ---- Routed layer feed-forward (Gemma 4 26B-A4B). Follows arch/gemma4/gemma4.cpp and replaces
 * the two grouped GEMMs with KTQ `moe_ktq_gate_up` and `moe_ktq_down`.
 *
 * Both arms read the residual stream and write partial sums into one [2T, n_embd] buffer (dense rows
 * first, routed rows second). One all-reduce reduces both arms across ranks:
 *
 *   dense    pre_feedforward_layernorm -> gate|up (gelu-tanh) -> down        rows [0, T)
 *   routed   router: rmsnorm(x) x router.scale x n_embd^-0.5 -> bf16 GEMM -> softmax -> top k ->
 *            renormalised -> x per_expert_scale[e];  pre_feedforward_layernorm_2 -> experts   rows [T, 2T)
 *   then     all-reduce, post_feedforward_layernorm_1 and _2 on their halves, sum,
 *            post_feedforward_layernorm, add into the stream
 *
 * Gemma4Mlp handles one arm with one post-norm. MoeFP8 uses a normed-input router and a sigmoid
 * shared-expert gate. Gemma's router reads the raw residual through its own gain, and the dense arm
 * replaces the shared expert, so this plugin defines Gemma4Moe (matching stock gemma4).
 *
 * Routed models still disable prefill overlap, while residual junctions and weight prefetch can
 * run across routed layers. Because a routed layer has three residual readers (dense norm, router
 * norm, expert norm), j_am is declared with full_res so every rank keeps the full residual stream
 * in b_x, and j_ma runs after op_sum without an extra all-reduce.
 *
 * Experts use width-sharded TP2/TP4 when moe_intermediate_size divides 128 * world (and
 * RADIANCE_EXPERTS_WHOLE != 1), and expert parallelism (n_expert / world whole experts per rank)
 * otherwise. Every rank replicates the router and reads the same residual, so all ranks route
 * identically without a collective. KTQ expert ops take two parity tables (expert e at
 * entry e / 2 of class e % 2), so each rank must hold an even number of experts. */
struct MoeGeom {
    int64_t n_expert = 0;       /* the model's */
    int64_t n_local = 0;        /* this rank's: all experts (width-sharded) or whole experts (EP) */
    int64_t expert_base = 0;    /* the model's index of this rank's first expert */
    int64_t top_k = 0;
    int64_t n_ffe = 0;          /* an expert's width on this rank */
    int64_t n_ffe_all = 0;      /* an expert's unsharded width in the container */
    int64_t rows = 0;           /* a routed pass: the most tokens one scatter / expert launch takes */
    bool    ep = false;         /* true for expert parallelism (whole experts at world > 1) */
};

/* Validate routed geometry and report errors by field name. KTQ experts and dense linears use
 * 128-wide groups, so this function refuses unpadded checkpoints (Gemma 4 26B-A4B ships 704 and
 * 2112) before kernel selection. Padding adds zero rows to gate/up and zero columns to down, so
 * gelu(0) * 0 leaves outputs unchanged. */
static int g4_moe_geometry(const RadModelMeta* meta, const RadBuildCtx* ctx, const Geom& g,
                           MoeGeom* mo) {
    const char* pad = "pad the checkpoint first: experts to 768 and the dense arm to 2560, zero rows "
                      "and columns";
    if (!meta_text_getb(meta, "enable_moe_block", false)) {
        fprintf(stderr, "radiance: gemma4_ktq: enable_moe_block is not true, and the checkpoint holds "
                        "%lld experts; this arch serves routed experts only as Gemma 4's second "
                        "feed-forward arm\n", (long long)meta->n_expert);
        return RAD_E_UNSUPPORTED;
    }
    const int64_t ne = meta_text_geti(meta, "num_experts", meta->n_expert);
    const int64_t k  = meta_text_geti(meta, "top_k_experts", meta->n_expert_used);
    const int64_t f  = meta_text_geti(meta, "moe_intermediate_size", 0);
    if (ne <= 0 || k <= 0 || k > ne || f <= 0) {
        fprintf(stderr, "radiance: gemma4_ktq: enable_moe_block with num_experts %lld, top_k_experts "
                        "%lld, moe_intermediate_size %lld\n", (long long)ne, (long long)k, (long long)f);
        return RAD_E_INVAL;
    }
    if (f % 128) {
        fprintf(stderr, "radiance: gemma4_ktq: moe_intermediate_size %lld is not a multiple of 128; a "
                        "KTQ expert reads whole 128-wide groups. %s\n", (long long)f, pad);
        return RAD_E_SHAPE;
    }
    if (g.n_ff % 128) {
        fprintf(stderr, "radiance: gemma4_ktq: intermediate_size %lld (the dense arm; %lld a rank at "
                        "%d ranks) is not a multiple of 128; its gate_up and down are KTQ records "
                        "over 128-wide groups. %s\n", (long long)g.n_ff_all, (long long)g.n_ff,
                g.world, pad);
        return RAD_E_SHAPE;
    }
    const bool shard_w = g.world > 1 && (f % (g.world * 128) == 0) && !experts_whole_env();
    if (shard_w) {
        if (ne < 2 || (ne % 2)) {
            fprintf(stderr, "radiance: gemma4_ktq: num_experts %lld; the KTQ expert ops take "
                            "two equal parity tables, so width-sharded serving requires an even "
                            "number of experts\n", (long long)ne);
            return RAD_E_INVAL;
        }
    } else {
        if (ne % g.world) {
            fprintf(stderr, "radiance: gemma4_ktq: num_experts %lld does not split into whole experts "
                            "over %d ranks; the routed arm is expert-parallel (whole experts, %lld / "
                            "world a rank). Serve at a world size that divides it\n", (long long)ne,
                    g.world, (long long)ne);
            return RAD_E_INVAL;
        }
        if ((ne / g.world) % 2) {
            fprintf(stderr, "radiance: gemma4_ktq: num_experts %lld over %d ranks is %lld a rank; the "
                            "KTQ expert ops take two equal parity tables, so a rank holds an even "
                            "number of experts\n", (long long)ne, g.world, (long long)(ne / g.world));
            return RAD_E_INVAL;
        }
    }
    /* The assistant head reads trunk planes only, so it may well work over this trunk; it has not
     * been tried, and a head declared over an arm it does not know would sample fluent nonsense. */
    if (rad_ctx_draft_head(ctx) && has_assistant(meta)) {
        fprintf(stderr, "radiance: gemma4_ktq: the container carries an assistant (MTP) head (`draft.`) "
                        "and this serve speculates (max_spec %d); the head is not served over a "
                        "routed-expert trunk yet. Serve without speculation\n", ctx->max_spec);
        return RAD_E_UNSUPPORTED;
    }
    mo->n_expert    = ne;
    mo->ep          = g.world > 1 && !shard_w;
    mo->n_local     = shard_w ? ne : (ne / g.world);
    mo->expert_base = shard_w ? 0 : ((int64_t)g.rank * mo->n_local);
    mo->top_k       = k;
    mo->n_ffe_all   = f;
    mo->n_ffe       = shard_w ? (f / g.world) : f;
    /* A pass bounds the [rows * top_k, ...] expert planes; 2048 tokens is one pass at the default
     * chunk size. */
    mo->rows        = g.max_tok < 2048 ? g.max_tok : 2048;
    return RAD_OK;
}

struct Gemma4Moe {
    /* The step-wide buffers every routed layer shares (declared once, in Model). */
    struct Wire {
        rad_buf x = 0, h = 0, gu = 0, ffn = 0, ff2 = 0;
        rad_buf rn = 0, hx = 0, logit = 0, ids = 0, ew = 0, es = 0;
        rad_buf sorted = 0, eoff = 0, ecnt = 0, x3h = 0, edn = 0;
        rad::ktq::KtqAqBuf* aq = nullptr;
        rad::ktq::KtqNtPrepBuf* nt_prep = nullptr;
        bool aq_norm_pre = false;   /* true when G4Junction j_am is off: fold rmsnorm into aq_gu */
    };

    /* Dense-arm stages for SideOps overlap with the routed KTQ expert GEMMs (mirrors
     * MoeQKTQ::pass() / hyv4flash SharedSide). */
    struct DenseSide {
        const Gemma4Moe* self = nullptr;
        RadCtx*          c = nullptr;
        int64_t          r0 = 0, n = 0, ff2_r0 = 0;
        bool             entry_done = false;
        bool             norm_done = false;
        bool             i8h_ready = false;
        const rad::ktq::KtqAq* aq_in = nullptr;
        const rad::ktq::KtqNtPrep* prep_in = nullptr;
        const rad::ktq::KtqAq* aqd = nullptr;
        int              next = 0;
        void stage(int s) {
            const int64_t E = self->g.n_embd, F = self->g.n_ff;
            const bool whole = (r0 == 0 && ff2_r0 == 0);
            if (s == 0) {
                if (whole) {
                    if (entry_done) {
                        const rad::ktq::KtqAq* aqi =
                            aq_in ? aq_in : (self->aq_gu.g == 0 ? self->aq_gu.issue(c, n) : nullptr);
                        const rad::ktq::KtqNtPrep* prepi = prep_in
                            ? prep_in
                            : (aqi ? nullptr : self->prep_gu.issue_plain(c, n));
                        self->ln_gu.gemm(c, self->w.gu, n, aqi, prepi, i8h_ready);
                    } else if (norm_done) {
                        const rad::ktq::KtqAq* aqi =
                            aq_in ? aq_in : (self->aq_gu.g == 0 ? self->aq_gu.issue(c, n) : nullptr);
                        const rad::ktq::KtqNtPrep* prepi = prep_in
                            ? prep_in
                            : (aqi ? nullptr : self->prep_gu.issue_plain(c, n));
                        self->ln_gu.step(c, self->w.h, self->w.gu, n, aqi, prepi);
                    } else if (self->op_norm_i8h) {
                        RAD_ISSUE_N(c, self->op_norm_i8h, n, brows(self->w.x, n), RAD_NONE,
                                    RAD_W(self->w_norm), brows(self->ln_gu.q8, n),
                                    brows(self->ln_gu.s8, n), RAD_NONE);
                        self->ln_gu.gemm(c, self->w.gu, n, nullptr, nullptr, /*i8h_ready=*/true);
                    } else if (self->aq_gu.g != 0) {
                        const rad::ktq::KtqAq* aqi = self->aq_gu.issue(c, n);
                        const rad::ktq::KtqNtPrep* prepi = aqi ? nullptr : self->prep_gu.issue(c, n);
                        if (!aqi && !prepi)
                            RAD_ISSUE(c, self->op_norm, brows(self->w.x, n), RAD_W(self->w_norm),
                                      brows(self->w.h, n));
                        self->ln_gu.step(c, self->w.h, self->w.gu, n, aqi, prepi);
                    } else if (self->prep_gu.g != 0) {
                        const rad::ktq::KtqNtPrep* prepi = self->prep_gu.issue(c, n);
                        const rad::ktq::KtqAq* aqi = nullptr;
                        if (!prepi) {
                            RAD_ISSUE(c, self->op_norm, brows(self->w.x, n), RAD_W(self->w_norm),
                                      brows(self->w.h, n));
                            aqi = self->aq_gu.issue(c, n);
                        }
                        self->ln_gu.step(c, self->w.h, self->w.gu, n, aqi, prepi);
                    } else {
                        RAD_ISSUE(c, self->op_norm, brows(self->w.x, n), RAD_W(self->w_norm),
                                  brows(self->w.h, n));
                        const rad::ktq::KtqAq* aqi = self->aq_gu.issue(c, n);
                        const rad::ktq::KtqNtPrep* prepi = aqi ? nullptr : self->prep_gu.issue(c, n);
                        self->ln_gu.step(c, self->w.h, self->w.gu, n, aqi, prepi);
                    }
                } else if (entry_done) {
                    const rad::ktq::KtqAq* aqi =
                        aq_in ? aq_in : (self->aq_gu.g == 0 ? self->aq_gu.issue_rows(c, r0, n) : nullptr);
                    const rad::ktq::KtqNtPrep* prepi = prep_in
                        ? prep_in
                        : (aqi ? nullptr : self->prep_gu.issue_plain_rows(c, r0, n));
                    self->ln_gu.gemm_rows(c, self->w.gu, r0, n, aqi, -1, prepi, i8h_ready);
                } else if (norm_done) {
                    const rad::ktq::KtqAq* aqi =
                        aq_in ? aq_in : (self->aq_gu.g == 0 ? self->aq_gu.issue_rows(c, r0, n) : nullptr);
                    const rad::ktq::KtqNtPrep* prepi = prep_in
                        ? prep_in
                        : (aqi ? nullptr : self->prep_gu.issue_plain_rows(c, r0, n));
                    self->ln_gu.step_rows(c, self->w.h, self->w.gu, r0, n, aqi, -1, prepi);
                } else if (self->op_norm_i8h) {
                    RAD_ISSUE_N(c, self->op_norm_i8h, n, brow_slice(self->w.x, r0, n, E), RAD_NONE,
                                RAD_W(self->w_norm), brow_slice(self->ln_gu.q8, r0, n, E),
                                brow_slice(self->ln_gu.s8, r0, n, self->ln_gu.scale_w()), RAD_NONE);
                    self->ln_gu.gemm_rows(c, self->w.gu, r0, n, nullptr, -1, nullptr, /*i8h_ready=*/true);
                } else {
                    const rad::ktq::KtqAq* aqi = nullptr;
                    const rad::ktq::KtqNtPrep* prepi = nullptr;
                    if (self->aq_gu.g != 0) {
                        aqi = self->aq_gu.issue_rows(c, r0, n);
                        if (!aqi) prepi = self->prep_gu.issue_rows(c, r0, n);
                        if (!aqi && !prepi)
                            RAD_ISSUE_N(c, self->op_norm, n, brow_slice(self->w.x, r0, n, E),
                                        RAD_W(self->w_norm), brow_slice(self->w.h, r0, n, E));
                    } else if (self->prep_gu.g != 0) {
                        prepi = self->prep_gu.issue_rows(c, r0, n);
                        if (!prepi) {
                            RAD_ISSUE_N(c, self->op_norm, n, brow_slice(self->w.x, r0, n, E),
                                        RAD_W(self->w_norm), brow_slice(self->w.h, r0, n, E));
                            aqi = self->aq_gu.issue_rows(c, r0, n);
                        }
                    } else {
                        RAD_ISSUE_N(c, self->op_norm, n, brow_slice(self->w.x, r0, n, E),
                                    RAD_W(self->w_norm), brow_slice(self->w.h, r0, n, E));
                        aqi = self->aq_gu.issue_rows(c, r0, n);
                        if (!aqi) prepi = self->prep_gu.issue_rows(c, r0, n);
                    }
                    self->ln_gu.step_rows(c, self->w.h, self->w.gu, r0, n, aqi, -1, prepi);
                }
            } else if (s == 1) {
                aqd = whole ? self->aq_down.issue(c, n) : self->aq_down.issue_rows(c, r0, n);
                if (!aqd) {
                    if (whole) RAD_ISSUE(c, self->op_act, brows(self->w.gu, n), brows(self->w.ffn, n));
                    else       RAD_ISSUE_N(c, self->op_act, n, brow_slice(self->w.gu, r0, n, 2 * F),
                                           brow_slice(self->w.ffn, r0, n, F));
                }
            } else if (s == 2) {
                if (whole) self->ln_down.step(c, self->w.ffn, self->w.ff2, n, aqd);
                else       self->ln_down.step_rows(c, self->w.ffn, self->w.ff2, r0, n, aqd, ff2_r0);
            }
        }
        void upto(int k) { while (next <= k && next < 3) stage(next++); }
        void flush() { upto(2); }
        static void at(void* u, int k) { ((DenseSide*)u)->upto(k); }
    };

    Wire    w{};
    Geom    g{};              /* g.n_ff is the dense arm's width on this rank */
    MoeGeom mo{};
    int     layer = 0;
    /* the norms and the routed arm's small weights: plain bf16 casts, never ktq */
    rad_weight w_norm = 0, w_post = 0, w_post1 = 0, w_post2 = 0;
    rad_weight w_rscale = 0, w_enorm = 0, w_router = 0, w_escale = 0;
    G4Linear   ln_gu{}, ln_down{};   /* the dense arm */
    rad::ktq::KtqAq aq_gu{}, aq_down{};   /* KTQ A8/xb quantisers for the dense arm */
    rad::ktq::KtqNtPrep prep_gu{};        /* single-read 2-plane f16 rotation for stacked gate_up */
    rad_op op_norm = 0, op_norm_i8h = 0, op_act = 0, op_ar = 0, op_post1 = 0, op_post2 = 0,
           op_sum = 0, op_post = 0, op_add = 0;
    rad_op op_rnorm = 0, op_router = 0, op_topk = 0, op_escale = 0, op_emul = 0, op_expert_scale = 0,
           op_enorm = 0, op_scatter = 0, op_gather = 0, op_dn_gather = 0;
    /* libr4d's fused forms of the router, its top-k and the sort, where they resolve (the same two
     * as arch/gemma4): the pair up to `topk_scatter_rows`, the router GEMM in front of it up to
     * `router_fused_rows`. A pass past their rows issues the separate ops, declared either way. */
    rad_op  op_topk_scatter = 0, op_router_fused = 0;
    int64_t topk_scatter_rows = 0, router_fused_rows = 0;
    /* Shared KTQ routed expert bank (common/ktq_arch/ktqi_moe_bank.h). */
    rad::ktq::KtqiMoeBank ktq_bank{};
    /* Next layer's q|k|v (or lm_head after the last layer) prefetched beside op_ar. */
    rad_op     op_pf = 0;
    rad_weight pf_w  = 0;
    static constexpr int64_t kSharedFirstRows = 100;
    static constexpr int64_t kDownGatherMinRows = 256;

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire, const char* pre,
                 const MoeGeom& mg, bool ext_join_a = false, bool ext_join_f = false);
    void step(RadCtx* c, const RadBatch* batch, bool entry_done = false, bool tail_fused = false,
              const rad::ktq::KtqAq* aq_in = nullptr, bool norm_done = false,
              bool i8h_ready = false, const rad::ktq::KtqNtPrep* prep_in = nullptr) const;
    void arms(RadCtx* c, int64_t T, int64_t r0, int64_t n, bool entry_done = false,
              const rad::ktq::KtqAq* aq_in = nullptr, bool norm_done = false,
              bool i8h_ready = false, const rad::ktq::KtqNtPrep* prep_in = nullptr) const;
    void routed(RadCtx* c, int64_t T, int64_t r0_lo, int64_t n_tot, int64_t ff2_base,
                const SideOps* side = nullptr) const;
};

int Gemma4Moe::declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                       const char* pre, const MoeGeom& mg, bool ext_join_a, bool ext_join_f) {
    g = geom; layer = l; w = wire; mo = mg;
    const int64_t E = g.n_embd, NL = mo.n_local, NE = mo.n_expert, K = mo.top_k, P = mo.rows;
    const long long ll = (long long)l;

    /* The name maps first (a probe asks the map before the weight): the norms and the router's small
     * weights as stock gemma4 names them, and each expert a dim-0 slice of the checkpoint's stacked
     * `experts.gate_up_proj` (gate rows first, as the stacked op wants) and `experts.down_proj`, as
     * arch/gemma4. The level's per-expert names (`experts.<E>.gate_proj`) are ktqquant's to resolve. */
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l),
                          nm.ckpt("%s.%lld.pre_feedforward_layernorm.weight", pre, ll)));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_post_norm.weight", l),
                          nm.ckpt("%s.%lld.post_feedforward_layernorm.weight", pre, ll)));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm_exps.weight", l),
                          nm.ckpt("%s.%lld.pre_feedforward_layernorm_2.weight", pre, ll)));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_gate_inp.scale", l), nm.ckpt("%s.%lld.router.scale", pre, ll)));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_post_norm1.weight", l),
                          nm.ckpt("%s.%lld.post_feedforward_layernorm_1.weight", pre, ll)));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_post_norm2.weight", l),
                          nm.ckpt("%s.%lld.post_feedforward_layernorm_2.weight", pre, ll)));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_gate_inp.weight", l),
                          nm.ckpt("%s.%lld.router.proj.weight", pre, ll)));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_exp_scale", l),
                          nm.ckpt("%s.%lld.router.per_expert_scale", pre, ll)));
    const char* sgu = nm.ckpt("%s.%lld.experts.gate_up_proj", pre, ll);
    const char* sdn = nm.ckpt("%s.%lld.experts.down_proj", pre, ll);
    for (int64_t e = 0; e < NL; ++e) {
        const long long ge = (long long)(mo.expert_base + e);
        RAD_ARCH_TRY(map_slice(b, nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l, ge), sgu, (int)ge));
        RAD_ARCH_TRY(map_slice(b, nm.f("blk.%d.ffn_down_exps.%lld.weight", l, ge), sdn, (int)ge));
    }
    RAD_ARCH_TRY(ktq_bank.probe(b, nm, l, NL, E, mo.n_ffe_all, false,
                                 [&](int64_t e) { return mo.expert_base + e; }, "gemma4_ktq"));

    /* The norms and the router's weights are bf16 and replicated, as every rank routes every token
     * the same way from the same residual stream. */
    auto norm_w = [&](const char* name) {
        return decl_w(b, name, RAD_BF16, {E}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    };
    w_norm   = norm_w(nm.f("blk.%d.ffn_norm.weight", l));
    w_post   = norm_w(nm.f("blk.%d.ffn_post_norm.weight", l));
    w_enorm  = norm_w(nm.f("blk.%d.ffn_norm_exps.weight", l));
    w_rscale = norm_w(nm.f("blk.%d.ffn_gate_inp.scale", l));
    w_post1  = norm_w(nm.f("blk.%d.ffn_post_norm1.weight", l));
    w_post2  = norm_w(nm.f("blk.%d.ffn_post_norm2.weight", l));
    w_router = decl_w(b, nm.f("blk.%d.ffn_gate_inp.weight", l), RAD_BF16, {NE, E}, RAD_ACCESS_PER_TOKEN,
                      RAD_SHARD_NONE, grp_layer(l));
    w_escale = decl_w(b, nm.f("blk.%d.ffn_exp_scale", l), RAD_BF16, {NE}, RAD_ACCESS_PER_TOKEN,
                      RAD_SHARD_NONE, grp_layer(l));
    if (!w_norm || !w_post || !w_enorm || !w_rscale || !w_post1 || !w_post2 || !w_router || !w_escale)
        return RAD_E_INVAL;

    auto rmsnorm = [&](int64_t rows, rad_weight wt, double mult, rad_buf in, rad_buf out) {
        return rw(b, RAD_OP(b, "rmsnorm",
                         RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", E), RAD_F64("eps", g.eps),
                                    RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype),
                                    RAD_F64("mult", mult)),
                         RAD_WEIGHTS(wt)),
                  {in}, {out});
    };
    auto binop = [&](const char* op, int64_t rows, int64_t n, rad_buf a, rad_buf c, rad_buf out) {
        return rw(b, RAD_OP(b, op, RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_STR("dtype", g.dtype)),
                            RAD_NOWEIGHTS),
                  {a, c}, {out});
    };

    /* ---- the dense arm into rows [0, T) of ff2: the MLP's declare, with its own post-norm below. */
    if (!ext_join_a) op_norm = rmsnorm(g.max_tok, w_norm, 1.0, w.x, w.h);
    RAD_ARCH_TRY(ln_gu.declare(b, nm, g, nm.f("blk.%d.ffn_gate_up", l),
                               { nm.ckpt("%s.%lld.mlp.gate_proj.weight", pre, ll),
                                 nm.ckpt("%s.%lld.mlp.up_proj.weight", pre, ll) },
                               2 * g.n_ff, E, RAD_SHARD_ROW, grp_layer(l), w.h, w.gu,
                               { g.n_ff, g.n_ff }, nullptr, true));
    /* gate_up is stacked (2 suh planes): with aq_norm_pre fold rmsnorm + xb; otherwise allow
     * 2-plane xb at T=1 when AR-fused junctions skip sandwich AQ, plus int8_verify (17..128) and
     * single-read 2-plane prefill actq (>= 129) on all MoE dense-arm layers. */
    if (w.aq && ln_gu.ktq) {
        if (w.aq_norm_pre) {
            RAD_ARCH_TRY(aq_gu.declare(b, g.max_tok, E, "rmsnorm", g.eps, g.wadd, g.act_dtype,
                                       { &ln_gu.xw }, w.aq, w.x, 0, w_norm, 0));
        } else if (rad::ktq::ktq_kernel_opts().int8_verify || ln_gu.xw.w_suh1 ||
                   rad::ktq::ktq_aq_i8g128_weight(ln_gu.xw)) {
            RAD_ARCH_TRY(aq_gu.declare(b, g.max_tok, E, "none", 0.0, 0.0, g.act_dtype,
                                       { &ln_gu.xw }, w.aq, w.h, 0, 0, 0,
                                       /*allow_xb=*/(ln_gu.xw.w_suh1 != 0), /*limit=*/0.0,
                                       /*reserve_xb=*/true));
        }
    }
    if (w.nt_prep && ln_gu.ktq && ln_gu.xw.w_suh1 != 0) {
        const char* pre_op = w.aq_norm_pre ? "rmsnorm" : "none";
        const rad_buf x_in = w.aq_norm_pre ? w.x : w.h;
        const rad_weight gn = w.aq_norm_pre ? w_norm : 0;
        RAD_ARCH_TRY(prep_gu.declare(b, g.max_tok, E, g.act_dtype,
                                     { &ln_gu.xw }, w.nt_prep, x_in,
                                     aq_gu.op ? &aq_gu : nullptr, pre_op, g.eps, g.wadd,
                                     0, gn, 0));
    }
    RAD_ARCH_TRY(ln_gu.finalize_ktq_proj(b, g, w.h, w.gu,
                                         aq_gu.op ? &aq_gu : nullptr, 0,
                                         prep_gu.op ? &prep_gu : nullptr));
    if (!ext_join_a && ln_gu.i8h && !ln_gu.shared_in && std::strcmp(g.dtype, "bf16") == 0 &&
        (E % ln_gu.i8h_group) == 0 && rad_op_declared(b, "rmsnorm_had_quant_i8g")) {
        op_norm_i8h = RAD_OP_OPT(b, "rmsnorm_had_quant_i8g",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", E),
                                     RAD_F64("eps", g.eps), RAD_INT("group", ln_gu.i8h_group),
                                     RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd)),
                          RAD_WEIGHTS(w_norm));
        if (op_norm_i8h && rad_op_resolved(b, op_norm_i8h))
            op_norm_i8h = rw(b, op_norm_i8h, {w.x}, {ln_gu.q8, ln_gu.s8});
        else
            op_norm_i8h = 0;
    }
    op_act = rw(b, RAD_OP(b, "gelu_mul",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff), RAD_STR("dtype", g.dtype)),
                          RAD_NOWEIGHTS),
                {w.gu}, {w.ffn});
    RAD_ARCH_TRY(ln_down.declare(b, nm, g, nm.f("blk.%d.ffn_down", l),
                                 { nm.ckpt("%s.%lld.mlp.down_proj.weight", pre, ll) },
                                 E, g.n_ff, RAD_SHARD_COL, grp_layer(l), w.ffn, w.ff2,
                                 {}, nullptr, true));
    if (w.aq && ln_down.ktq) {
        const bool prev_f16w = w.aq->allow_f16_weights;
        w.aq->allow_f16_weights = true;
        const int rc_aqd = aq_down.declare(b, g.max_tok, g.n_ff, "gelu_mul", 0.0, 0.0, g.act_dtype,
                                           { &ln_down.xw }, w.aq, w.gu, 0, 0, 0);
        w.aq->allow_f16_weights = prev_f16w;
        RAD_ARCH_TRY(rc_aqd);
    }
    RAD_ARCH_TRY(ln_down.finalize_ktq_proj(b, g, w.ffn, w.ff2, aq_down.any() ? &aq_down : nullptr, 0));
    /* Non-KTQ dense-arm scratch buffers used inside SideOps must not alias routed transients. */
    for (rad_buf sb : { ln_gu.q8, ln_gu.s8, ln_gu.a16, ln_down.q8, ln_down.s8, ln_down.a16 })
        if (sb) RAD_ARCH_TRY(rad_buf_concurrent(b, sb));

    /* ---- the routed arm into rows [T, 2T) of ff2. */
    op_rnorm = rmsnorm(P, w_rscale, 1.0 / std::sqrt((double)E), w.x, w.rn);
    op_router = rw(b, RAD_OP(b, "gemm_nt",
                             RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("N", NE), RAD_INT("K", E),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(w_router)),
                   {w.rn}, {w.logit});
    op_topk = rw(b, RAD_OP(b, "router_topk",
                           RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n_expert", NE), RAD_INT("top_k", K),
                                      RAD_INT("norm", 1), RAD_STR("dtype", g.dtype)),
                           RAD_NOWEIGHTS),
                 {w.logit}, {w.ids, w.ew});
    /* per_expert_scale[expert] times the routing weight: one launch where `expert_scale` is served,
     * otherwise the [n_expert, 1] table gathered by id and a `mul`; the same bf16 product either way. */
    if (rad_op_declared(b, "expert_scale"))
        op_expert_scale = rw(b, RAD_OP(b, "expert_scale",
                                       RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n_expert", NE),
                                                  RAD_INT("top_k", K), RAD_STR("dtype", g.dtype)),
                                       RAD_WEIGHTS(w_escale)),
                             {w.ids, w.ew}, {w.ew});
    if (!op_expert_scale) {
        op_escale = rw(b, RAD_OP(b, "embed_lookup",
                                 RAD_PARAMS(RAD_RANGE("M", 1, P * K), RAD_INT("n_embd", 1),
                                            RAD_INT("n_vocab", NE), RAD_STR("dtype", g.dtype)),
                                 RAD_WEIGHTS(w_escale)),
                       {w.ids}, {w.es});
        op_emul = binop("mul", P, K, w.ew, w.es, w.ew);
    }
    /* The experts' input is pre_feedforward_layernorm_2 of the stream, in bf16: the KTQ ops
     * rotate and quantise it themselves. */
    op_enorm = rmsnorm(P, w_enorm, 1.0, w.x, w.hx);
    op_scatter = rw(b, RAD_OP(b, "moe_scatter",
                              RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n_expert", NL), RAD_INT("top_k", K),
                                         RAD_INT("expert_base", mo.expert_base)),
                              RAD_NOWEIGHTS),
                    {w.ids}, {w.sorted, w.eoff, w.ecnt});
    /* The router, its top-k and the sort in one launch at decode heights, as arch/gemma4: both are
     * byte-identical to the separate launches (radiance:docs/OPS.md). Declared after every buffer they name;
     * a late declaration only lengthens a buffer's planned life. */
    {
        static const int64_t kSortRows = 1024, kRouterFusedRows = 64;
        const int64_t sort_rows = P * K <= kSortRows ? P : kSortRows / K;
        if (sort_rows > 0 && rad_op_declared(b, "router_topk_scatter"))
            op_topk_scatter = rw(b, RAD_OP(b, "router_topk_scatter",
                                           RAD_PARAMS(RAD_RANGE("M", 1, sort_rows), RAD_INT("n_expert", NE),
                                                      RAD_INT("n_local", NL), RAD_INT("top_k", K),
                                                      RAD_INT("norm", 1), RAD_STR("dtype", g.dtype),
                                                      RAD_INT("expert_base", mo.expert_base)),
                                           RAD_NOWEIGHTS),
                                 {w.logit}, {w.ids, w.ew, w.sorted, w.eoff, w.ecnt});
        if (op_topk_scatter) {
            topk_scatter_rows = sort_rows;
            const int64_t fr = sort_rows < kRouterFusedRows ? sort_rows : kRouterFusedRows;
            if (rad_op_declared(b, "router_gemm_topk_scatter"))
                op_router_fused = rw(b, RAD_OP(b, "router_gemm_topk_scatter",
                                               RAD_PARAMS(RAD_RANGE("M", 1, fr), RAD_INT("K", E),
                                                          RAD_INT("n_expert", NE), RAD_INT("n_local", NL),
                                                          RAD_INT("top_k", K), RAD_INT("norm", 1),
                                                          RAD_STR("dtype", g.dtype),
                                                          RAD_INT("expert_base", mo.expert_base)),
                                               RAD_WEIGHTS(w_router)),
                                     {w.rn}, {w.logit, w.ids, w.ew, w.sorted, w.eoff, w.ecnt});
            if (op_router_fused) router_fused_rows = fr;
        }
    }
    RAD_ARCH_TRY(ktq_bank.declare(b, nm, l, g.world, mo.ep, NL, K, P, E, mo.n_ffe, false, 0.0,
                                   "gelu_tanh", [&](int64_t e) { return mo.expert_base + e; },
                                   w.hx, w.sorted, w.eoff, w.x3h, w.edn));
    op_dn_gather = ktq_bank.declare_down_gather(b, NL, K, P, E, mo.n_ffe, /*hc=*/0, /*sig=*/false,
                                                w.x3h, w.sorted, w.eoff, w.ew, w.ff2, 0, 0, 0, 0);
    {
        rad_buf rd[3] = { w.edn, w.ew, w.sorted };
        rad_buf wr[1] = { w.ff2 };
        op_gather = RAD_OP(b, "moe_gather",
                           RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", E), RAD_INT("top_k", K),
                                      RAD_STR("dtype", g.dtype), RAD_STR("act", "none")),
                           RAD_NOWEIGHTS);
        if (!op_gather) return RAD_E_INVAL;
        rad_op_reads(b, op_gather, rd, 3);
        rad_op_writes(b, op_gather, wr, 1);
    }
    if ((!ext_join_a && !op_norm) || !op_act || !op_rnorm || !op_router || !op_topk || !op_enorm ||
        !op_scatter || (!op_expert_scale && !(op_escale && op_emul)))
        return RAD_E_INVAL;

    /* ---- the join. Both arms' partial sums are in ff2, so one all-reduce carries them; each arm is
     * normed apart, since a post-norm of a sum is not the sum of the post-norms. When join_add_scale
     * is served (ext_join_f), it fuses both arm post-norms, their sum, the join norm, the residual add,
     * and the layer scalar (plus optional next-layer norm) into one launch. */
    if (g.world > 1)
        op_ar = rw(b, RAD_OP(b, "all_reduce",
                             RAD_PARAMS(RAD_INT("world_size", g.world),
                                        RAD_RANGE("numel", E, 2 * g.max_tok * E), RAD_STR("dtype", g.dtype),
                                        RAD_INT("exact", g.wire_exact), RAD_INT("min_bytes", g.wire_min_bytes)),
                             RAD_NOWEIGHTS),
                   {w.ff2}, {w.ff2});
    if (g.world > 1 && !op_ar) return RAD_E_INVAL;
    if (!ext_join_f) {
        op_post1 = rmsnorm(g.max_tok, w_post1, 1.0, w.ff2, w.ff2);
        op_post2 = rmsnorm(g.max_tok, w_post2, 1.0, w.ff2, w.ff2);
        op_sum   = binop("add", g.max_tok, E, w.ff2, w.ff2, w.h);
        op_post  = rmsnorm(g.max_tok, w_post, 1.0, w.h, w.h);
        op_add   = binop("add", g.max_tok, E, w.x, w.h, w.x);
        if (!op_post1 || !op_post2 || !op_sum || !op_post || !op_add)
            return RAD_E_INVAL;
    }
    return RAD_OK;
}

/* The routed arm over rows [r0_lo, r0_lo + n_tot) of a step of T tokens, in passes of
 * mo.rows, into rows [ff2_base, ff2_base + n_tot) of ff2. When `side` is non-null (single-pass,
 * n_tot <= mo.rows), the dense arm's three stages interleave behind the routed KTQ GEMMs. */
void Gemma4Moe::routed(RadCtx* c, int64_t T, int64_t r0_lo, int64_t n_tot, int64_t ff2_base,
                       const SideOps* side) const {
    const int64_t E = g.n_embd, K = mo.top_k, NL = mo.n_local, NE = mo.n_expert;
    for (int64_t off = 0; off < n_tot; off += mo.rows) {
        const int64_t r0 = r0_lo + off;
        const int64_t n  = (n_tot - off < mo.rows) ? (n_tot - off) : mo.rows;
        /* Bind the persistent ecnt buffer, never rad_route_counts raw memory: a raw-pointer
         * operand does not survive step-tape replay on decode, leaving route counts zeroed. */
        const RadOperand ecnt = brows(w.ecnt, NL);
        RAD_ISSUE_N(c, op_rnorm, n, brow_slice(w.x, r0, n, E), RAD_W(w_rscale), brow_slice(w.rn, r0, n, E));
        /* Hoist op_enorm right after op_rnorm so it overlaps with router/topk/scatter ops. */
        RAD_ISSUE_N(c, op_enorm, n, brow_slice(w.x, r0, n, E), RAD_W(w_enorm), brow_slice(w.hx, r0, n, E));
        /* The router, its top-k and the sort in one, two or three launches (see declare). */
        const bool rfused = op_router_fused && n <= router_fused_rows;
        const bool pair = !rfused && op_topk_scatter && n <= topk_scatter_rows;
        if (rfused) {
            RAD_ISSUE_N(c, op_router_fused, n, brow_slice(w.rn, r0, n, E), RAD_W(w_router), RAD_NONE,
                        brow_slice(w.logit, r0, n, NE), brow_slice(w.ids, r0, n, K),
                        brow_slice(w.ew, r0, n, K), brows(w.sorted, n * K), brows(w.eoff, NL + 1), ecnt,
                        RAD_NONE);
        } else {
            RAD_ISSUE_N(c, op_router, n, brow_slice(w.rn, r0, n, E), RAD_W(w_router),
                        brow_slice(w.logit, r0, n, NE));
            if (pair)
                RAD_ISSUE_N(c, op_topk_scatter, n, brow_slice(w.logit, r0, n, NE), brow_slice(w.ids, r0, n, K),
                            brow_slice(w.ew, r0, n, K), brows(w.sorted, n * K), brows(w.eoff, NL + 1), ecnt);
            else
                RAD_ISSUE_N(c, op_topk, n, brow_slice(w.logit, r0, n, NE), brow_slice(w.ids, r0, n, K),
                            brow_slice(w.ew, r0, n, K));
        }
        /* The ids and gathered scales are read as flat [n * K] vectors over the same bytes. */
        int32_t* ids = (int32_t*)rad_buf_ptr(c, w.ids);
        uint16_t* es = w.es ? (uint16_t*)rad_buf_ptr(c, w.es) : nullptr;
        if (op_expert_scale) {
            RAD_ISSUE_N(c, op_expert_scale, n, brow_slice(w.ids, r0, n, K), RAD_W(w_escale),
                        brow_slice(w.ew, r0, n, K));
        } else {
            RAD_ISSUE_N(c, op_escale, n * K, praw(ids ? ids + r0 * K : nullptr, RAD_I32, n * K),
                        RAD_W(w_escale), praw2(es ? es + r0 * K : nullptr, RAD_BF16, n * K, 1));
            RAD_ISSUE_N(c, op_emul, n, brow_slice(w.ew, r0, n, K), brow_slice(w.es, r0, n, K),
                        brow_slice(w.ew, r0, n, K));
        }
        if (!rfused && !pair)
            RAD_ISSUE_N(c, op_scatter, n, brow_slice(w.ids, r0, n, K), brows(w.sorted, n * K),
                        brows(w.eoff, NL + 1), ecnt);
        const bool side_first = side && n * K >= kSharedFirstRows;
        if (side_first) side->at(0);
        ktq_bank.issue(c, ktq_bank.op_gu, KTQI_MOE_GATE_UP, NL, K, n,
                        brow_slice(w.hx, r0, n, E), w.sorted, w.eoff, brows(w.x3h, n * K));
        if (side && !side_first) side->at(0);
        if (side) side->at(1);
        const bool side_dn_first = side && n >= 2 && n <= 32;
        if (side_dn_first) side->at(2);
        if (op_dn_gather && n >= kDownGatherMinRows) {
            /* Prefill fused down + int32 gather into ff2 (skips edn write/read + moe_gather);
             * keep decode and c=8 verify (n < 256) on op_dn + op_gather so verify stays chained. */
            ktq_bank.issue_down_gather(c, op_dn_gather, NL, K, n, brows(w.x3h, n * K), w.sorted,
                                       w.eoff, brow_slice(w.ew, r0, n, K),
                                       brow_slice(w.ff2, ff2_base + off, n, E),
                                       RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE);
            if (side && !side_dn_first) side->at(2);
        } else {
            ktq_bank.issue(c, ktq_bank.op_dn, KTQI_MOE_DOWN, NL, K, n,
                            brows(w.x3h, n * K), w.sorted, w.eoff, brows(w.edn, n * K));
            if (side && !side_dn_first) side->at(2);
            /* The routed partial into its rows of the join. */
            RAD_ISSUE_N(c, op_gather, n, brows(w.edn, n * K), brow_slice(w.ew, r0, n, K),
                        brows(w.sorted, n * K), RAD_NONE, RAD_NONE,
                        brow_slice(w.ff2, ff2_base + off, n, E));
        }
        if (r0 + n >= T) {
            RadRouting rt{};
            rt.expert_ids    = ids;
            rt.expert_w      = nullptr;   /* bf16 weights; the field is const float* */
            rt.expert_count  = (const int32_t*)rad_buf_ptr(c, w.ecnt);
            rt.sorted_tok    = (const int32_t*)rad_buf_ptr(c, w.sorted);
            rt.expert_offset = (const int32_t*)rad_buf_ptr(c, w.eoff);
            rt.top_k         = K;
            rt.n_expert      = NL;
            rad_route_report(c, layer, &rt);
        }
    }
}

void Gemma4Moe::arms(RadCtx* c, int64_t T, int64_t r0, int64_t n, bool entry_done,
                     const rad::ktq::KtqAq* aq_in, bool norm_done, bool i8h_ready,
                     const rad::ktq::KtqNtPrep* prep_in) const {
    DenseSide sd{ this, c, r0, n, 2 * r0, entry_done, norm_done, i8h_ready, aq_in, prep_in, nullptr, 0 };
    if (n <= mo.rows) {
        const SideOps so{ DenseSide::at, &sd };
        routed(c, T, r0, n, 2 * r0 + n, &so);
        sd.flush();
    } else {
        sd.flush();
        routed(c, T, r0, n, 2 * r0 + n, nullptr);
    }
}

void Gemma4Moe::step(RadCtx* c, const RadBatch* batch, bool entry_done, bool tail_fused,
                     const rad::ktq::KtqAq* aq_in, bool norm_done, bool i8h_ready,
                     const rad::ktq::KtqNtPrep* prep_in) const {
    const int64_t T = batch->n_tok, E = g.n_embd;
    DenseSide sd{ this, c, 0, T, 0, entry_done, norm_done, i8h_ready, aq_in, prep_in, nullptr, 0 };
    if (T <= mo.rows) {
        const SideOps so{ DenseSide::at, &sd };
        routed(c, T, 0, T, T, &so);
        sd.flush();
    } else {
        sd.flush();
        routed(c, T, 0, T, T, nullptr);
    }
    prefetch_beside(c, op_pf, pf_w, prefetch_height(batch));
    /* One reduction for both arms' partials: down_proj is column-sharded and the experts are
     * either width-sharded (down column-sharded) or whole on their rank (EP), so both are partial
     * sums over ranks. */
    if (op_ar) RAD_ISSUE_N(c, op_ar, 2 * T * E, brows(w.ff2, 2 * T), RAD_NONE);
    if (!op_post1) return;
    RAD_ISSUE(c, op_post1, brows(w.ff2, T), RAD_W(w_post1), brows(w.ff2, T));
    RAD_ISSUE(c, op_post2, brow_slice(w.ff2, T, T, E), RAD_W(w_post2), brow_slice(w.ff2, T, T, E));
    RAD_ISSUE(c, op_sum, brows(w.ff2, T), brow_slice(w.ff2, T, T, E), brows(w.h, T));
    if (tail_fused) return;
    RAD_ISSUE(c, op_post, brows(w.h, T), RAD_W(w_post), brows(w.h, T));
    RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h, T), brows(w.x, T));
}

struct Layer {
    bool       global = false;
    Gemma4Attn attn{};
    Gemma4Mlp  mlp{};
    Gemma4Moe  moe{};          /* a routed model's feed-forward, in place of mlp */
    rad_weight w_scalar = 0;   /* the per-layer [1] residual scalar, `cur = cur * scalar` */
    rad_op     op_scale = 0;
    /* Per-layer embeddings (Gemma 4 E2B/E4B), after the feed-forward's residual add and before the
     * scalar: x += norm(proj(gelu(gate(x)) * pli[l])). `ple_post` is the norm's gain. */
    G4Linear   ln_pg{}, ln_pp{};
    rad::ktq::KtqAq aq_pg{}, aq_pp{};
    rad_weight w_ple_post = 0;
    rad_op     op_ple_act = 0, op_ple_post = 0, op_ple_add = 0;
    /* The fused junctions (see "Residual junctions" above): attention -> this layer's
     * feed-forward, and this layer's feed-forward -> the next layer's attention, scalar included.
     * The last layer has no j_ma: its stream goes to the final norm, which feeds the lm_head, not
     * a quantiser. */
    G4Junction j_am{}, j_ma{};
    /* Stock MoE norm_add_norm and join_add_scale fusions (f32 views over the bf16 norm gains). */
    rad_weight w_anorm_f32 = 0, w_apost_f32 = 0, w_fnorm_f32 = 0;
    rad_weight w_fpost1_f32 = 0, w_fpost2_f32 = 0, w_fpost_f32 = 0, w_next_f32 = 0;
    rad_op     op_join_a = 0, op_join_f7 = 0, op_join_f9 = 0;
    /* the DFlash drafter's tap: this layer's output into its column slice of `dflash_src` */
    rad_op     op_tap = 0;
    /* per-layer control vector projection, declared when ctx->cvec is set */
    HcProject  proj{};
    /* The prefill overlap's reductions (trunk_overlap): attn.op_ar and mlp.op_ar at `overlap` 1,
     * the narrow launch that leaves the CUs to the other slice's compute; 0 where not declared. */
    rad_op     op_ar_att_ov = 0, op_ar_ff_ov = 0;
};

/* The prefill overlap's attention per slice (trunk_overlap): slice A's context end, one
 * kv_len_trim a KV group the attention reads. */
struct SliceTrim {
    rad_kvgroup kv = 0;
    rad_op      op = 0;
    rad_buf     used = 0;   /* [max_seqs] int32 */
};

struct Model {
    Names      nm{""};
    Geom       g{};
    ClassGeom  cs{};   /* sliding class */
    ClassGeom  cg{};   /* global class  */
    int64_t    n_main = 0;

    rad_kvgroup kv_s = 0, kv_g = 0;

    rad_buf b_x = 0, b_h = 0, b_hout = 0, b_logits = 0, b_logits_span = 0, b_proj_on = 0;
    rad_buf b_qs = 0, b_ks = 0, b_vs = 0, b_attns = 0;   /* sliding rows */
    rad_buf b_qg = 0, b_kg = 0, b_vg = 0, b_atting = 0;  /* global rows  */
    rad_buf b_qkvs = 0, b_qkvg = 0;   /* the fused projections' rows, where a layer has one */
    rad_buf b_gu = 0, b_ffn = 0, b_ff2 = 0;
    /* A checkpoint with experts: the routed arm's geometry. Every layer is then a routed layer
     * (Gemma4Moe), and the layers' mlp is left undeclared. */
    bool    moe = false;
    MoeGeom mg{};
    /* ...and the double-wide layers' own pair, since a GEMM reads its activation packed (a narrow
     * layer in the wide buffer would read a padded row). Declared only for use_double_wide_mlp. */
    rad_buf b_gu_w = 0, b_ffn_w = 0;

    rad_weight w_tok = 0, w_out = 0, w_out_f32 = 0, w_lm = 0;
    rad::ktq::KtqDenseWeight wt_lm{};
    rad_op op_embed = 0, op_embed_ar = 0, op_final = 0, op_gather = 0,
           op_logits = 0, op_logits_span = 0, op_logits_gather = 0, op_cap = 0;
    int64_t head_span_rows = 0, head_vocab = 0;
    bool    head_softcap_fused = false;
    /* A quantised token table (G4TokTable; w_tok is then its first plane): every rank gathers,
     * rank 0 scales, every other rank writes zeros over its rows (op_embed_zero), and the
     * all-reduce stays. */
    G4TokTable   tok{};
    rad_buf      b_x_host = 0;
    rad_op       op_embed_copy = 0;
    G4EmbedScale esc{};
    rad_op       op_embed_zero = 0;

    /* Per-layer embeddings (hidden_size_per_layer_input > 0): the token-identity table
     * (embed_tokens_per_layer, n_layer x n_ple wide), the context projection of the scaled
     * embedding and its per-(token, layer) norm, combined into `b_ple` [max_tok, n_layer * n_ple]
     * that every layer reads its slice of. At two ranks the table is vocab-sharded like the token
     * table, and its lookup is reduced the same way (op_ple_ar). The rest of the branch is
     * replicated, so no layer reduces it. */
    int64_t    n_ple = 0;
    rad_weight w_ple_tok = 0, w_ple_norm = 0;
    /* The per-layer table as G4TokTable reads it (w_ple_tok is its weight, or a quantised one's
     * first plane); a quantised one is scaled by ple_esc and needs no op_ple_ar. */
    G4TokTable   ple{};
    rad_buf      b_ple_host = 0;
    rad_op       op_ple_copy = 0;
    G4EmbedScale ple_esc{};
    G4Linear   ln_ple_proj{};
    rad::ktq::KtqAq aq_ple_proj{};
    rad_buf    b_ple = 0, b_ple_tok = 0, b_pg = 0;
    rad_op     op_ple_tok = 0, op_ple_ar = 0, op_ple_norm = 0, op_ple_add = 0;
    /* An image's placeholder positions take the token-identity row of pad_token_id, as the
     * reference looks them up (Gemma4Model.forward: llm_input_ids = pad where multimodal): that row
     * times sqrt(n_ple), made as fill(sqrt(n_ple)) * the row, scattered over the image rows. */
    rad_weight w_ple_pad = 0;
    rad_buf    b_ple_pad = 0;
    rad_op     op_ple_pfill = 0, op_ple_pmul = 0, op_ple_pscat = 0;

    std::vector<Layer> layers;

    /* The assistant head, declared only when the container carries one and the deployment
     * speculates (`max_spec` > 0). */
    Gemma4Head head{};
    bool       have_head = false;

    /* The vision tower and the audio encoder, each declared when the container carries it and
     * the deployment serves that medium; `op_mm` writes their rows over the placeholders'
     * embeddings. */
    Gemma4Vision vis{};
    Gemma4Audio  aud{};
    Gemma4UnifiedVision uvis{};   /* the 12B's embedders, in place of the tower and encoder */
    Gemma4UnifiedAudio  uaud{};
    rad_op       op_mm = 0;
    /* A picture's or video frame's placeholders attend to each other both ways
     * (use_bidirectional_attention "vision"): every sliding layer attends a run's rows again
     * (Gemma4Attn::op_bidi), and the encoder says so (RadEncoderDecl::bidirectional). */
    bool         bidi = false;

    G4Junction j0{};       /* the first block's entry: norm + quantiser of the embedding stream */
    G4Junction j_last{};   /* the last layer's close + scalar + final norm (non-MoE, non-PLE) */
    bool       fuse = false;
    bool       fuse_ar = false;   /* every junction also carries the all-reduce in front of it */
    int64_t    ar_rows = 0;       /* ...in a step of at most this many rows (G4Junction::ar_rows) */
    /* A prefill step of 2 * kOverlapRows rows or more runs as two slices, each slice's
     * all-reduces on the second lane beside the other's compute (trunk_overlap). Set at declare. */
    bool       overlap = false;

    /* z-lab's DFlash drafter (arch/common/rad_gemma4_dflash.h), declared only when the container
     * carries one and the deployment speculates: the trunk layers it taps, the [max_tok, taps x
     * n_embd] plane the taps fill, the block and its own KV group. */
    enum { MAX_TAPS = Dflash1::MAX_TAPS };
    int             n_taps = 0;
    int             tap_layer[MAX_TAPS] = {};
    rad_buf         b_dfsrc = 0;
    Dflash1 df{};
    rad_kvgroup     kv_draft = 0;
    bool            have_df = false;
    /* Or a DFlash2 drafter (arch/common/rad_block_dflash2.h): RedHatAI's speculators-format one
     * for the 31B. Same taps and plane; its own block, buffers and KV group. */
    Dflash2         df2{};
    Dflash2::Wire   df2w{};
    bool            have_df2 = false;
    /* Tree verification (RadBuildCtx::draft_tree): every layer's attention has its tree form, and
     * the drafter proposes trees once it has declared dflash_tree too. */
    bool            tree = false;
    /* The prefill overlap runs attention per slice: a trim a KV group (sliding, global). */
    SliceTrim       trim[2]{};
    int             n_trim = 0;
    bool            slice_attn = false;
    rad_buf         b_rope_s = 0, b_rope_g = 0;
    rad_op          op_rope_s = 0, op_rope_g = 0;
    rad::ktq::KtqAqBuf aq{};           /* shared AQ / xb scratch buffers for a8g128 KTQ sites */
    rad::ktq::KtqNtPrepBuf nt_prep{};  /* shared multi-suh f16 rotation buffer for ktqi_nt_prep */
    /* FV-A3: on prefill steps with fewer output rows than tokens, run the last layer past K/V
     * on the output rows only (or K/V only when n_out == 0). Disabled for MoE, PLE, or a tapped
     * or steered last layer. With the Assistant Head, op_fv_sh scatters the R output rows back
     * into b_h[out_ids] so Gemma4Head::step's op_hsrc gather reads the exact hidden states. */
    rad_buf         b_fv_x = 0, b_fv_attn = 0;
    rad_op          op_fv_gx = 0, op_fv_ga = 0, op_fv_cx = 0, op_fv_ca = 0, op_fv_ch = 0,
                    op_fv_sh = 0;
    bool            fv_on = false;
    bool            fv_kv_only = false;
};

static Model g_model[MAX_SLOTS];

/* The DFlash2 drafter: RedHatAI/gemma-4-31B-it-speculator.dflash2, a speculators-format DFlash2
 * (z-lab's architecture, trained by Red Hat on gemma-4-31B-it's outputs) in place of z-lab's
 * DFlash. rad_block_dflash2.h is the block; this reads its config and wires it to the trunk.
 *
 * From the checkpoint and speculators' code (models/dflash2, models/dflash/core.py):
 *
 *   - five Qwen3-shaped layers at the trunk's width, every one sliding (2048) and non-causal;
 *   - the target's table as a plain nn.Embedding: no Gemma sqrt(hidden) scale (z-lab's DFlash
 *     goes through the target's scaled module; this one does not), so the block's unscaled
 *     lookup is right;
 *   - the target's head as a plain linear, no soft-cap, which the block's head is;
 *   - taps counted as vLLM captures them, the residual entering a layer (gemma4::dflash2_taps);
 *   - block 8: the anchor predicts nothing, seven drafts (sample_from_anchor false).
 *
 * The head reads the 8-bit copy the -df2 recipe makes (rad_block_dflash2.h, head_i8), so the
 * selector ranks what an 8-bit head proposes. Nothing here is defaulted quietly: a config this
 * block does not implement is refused by name. */
static int declare_dflash2(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx,
                           Model& m) {
    Names& nm = m.nm;
    Geom   dg{};
    RAD_ARCH_TRY(drafter_geom(dg, m.g, meta, "gemma4 DFlash2"));
    const char* lp = drafter_layer_prefix(meta);
    char key[160];
    std::snprintf(key, sizeof key, "%shidden_size", lp);
    if (rad_meta_geti(meta, key, dg.n_embd) != dg.n_embd) {
        fprintf(stderr, "radiance: gemma4: the DFlash2 drafter is %lld wide and the trunk %lld; its "
                        "fc and residual stream are the trunk's width\n",
                rad_meta_geti(meta, key, 0), (long long)dg.n_embd);
        return RAD_E_UNSUPPORTED;
    }
    std::snprintf(key, sizeof key, "%shidden_act", lp);
    const char* act = rad_meta_gets(meta, key, "silu");
    if (std::strcmp(act, "silu")) {
        fprintf(stderr, "radiance: gemma4: the DFlash2 drafter's MLP uses %s; the block's is silu\n",
                act);
        return RAD_E_UNSUPPORTED;
    }
    if (dflash_meta_geti(meta, "sample_from_anchor", 0, true)) {
        fprintf(stderr, "radiance: gemma4: this DFlash2 drafter samples from its anchor row; the "
                        "block's anchor predicts nothing\n");
        return RAD_E_UNSUPPORTED;
    }

    Dflash2::Config dc{};
    dc.n_taps   = m.n_taps;
    dc.block    = ctx->max_spec + 1;
    /* A tree (m.tree, asked before the trunk) is `max_spec` nodes grown over the lattice of the
     * block the drafter was trained at, whatever its width: the block is the trained one and
     * --num-speculative-tokens counts nodes. */
    if (m.tree && dflash_block(meta) > 1) {
        dc.block      = dflash_block(meta);
        dc.tree_nodes = ctx->max_spec;
    }
    dc.taps     = dflash_meta_geti(meta, "conv_kernel_size", 2, true);
    dc.group    = dflash_meta_geti(meta, "conv_group_size", 16, true);
    dc.sel_rank = dflash_meta_geti(meta, "selector_rank", 0, true);
    dc.sel_topk = dflash_meta_geti(meta, "selector_top_k", 0, true);
    dc.prefetch = (dg.world > 1 && !ctx->weight_prefetch_off) ? gemma4::kPrefetchBytes : 0;
    if (dc.sel_rank <= 0 || dc.sel_topk <= 0) {
        fprintf(stderr, "radiance: gemma4: the DFlash2 drafter states no selector geometry (rank "
                        "%lld, top_k %lld)\n", (long long)dc.sel_rank, (long long)dc.sel_topk);
        return RAD_E_INVAL;
    }
    /* Attention: one window for every layer, since the block issues one attention op. A sliding
     * window non-causal within the block is speculators' sliding_window_non_causal; z-lab's
     * layout says is_causal. */
    {
        std::snprintf(key, sizeof key, "%slayer_types", lp);
        std::vector<int> sliding;
        if (const char* lt = rad_meta_gets(meta, key, nullptr))
            RAD_ARCH_TRY(parse_layer_kinds("gemma4 DFlash2", lt, {"sliding_attention"},
                                           "full_attention", &sliding));
        const bool any_full = std::find(sliding.begin(), sliding.end(), 0) != sliding.end();
        const bool any_slide = std::find(sliding.begin(), sliding.end(), 1) != sliding.end();
        if (any_full && any_slide) {
            fprintf(stderr, "radiance: gemma4: the DFlash2 drafter mixes sliding and full layers; "
                            "the block takes one attention width for all of them\n");
            return RAD_E_UNSUPPORTED;
        }
        std::snprintf(key, sizeof key, "%ssliding_window", lp);
        const long long win = rad_meta_geti(meta, key, 0);
        std::snprintf(key, sizeof key, "%suse_sliding_window", lp);
        if (any_slide || rad_meta_geti(meta, key, 0))
            dc.window = dflash_meta_geti(meta, "swa_window_size", win, true);
        const long long nc = rad_meta_geti(meta, "draft.sliding_window_non_causal", -1);
        dc.causal = nc >= 0 ? (nc ? 0 : 1) : (rad_meta_geti(meta, "draft.is_causal", 0) ? 1 : 0);
    }

    /* The query block must be a power of two (the convolution masks a row's position with
     * block_size - 1), and the depth the probe named is the trained one. */
    const long long trained = dflash_block(meta);
    if (dc.block < 2 || (dc.block & (dc.block - 1))) {
        fprintf(stderr, "radiance: gemma4: DFlash2's convolution masks the block position with "
                        "block_size - 1, so the query block must be a power of two; %d draft "
                        "tokens make it %lld (trained at %lld)\n",
                ctx->max_spec, (long long)dc.block, trained);
        return RAD_E_UNSUPPORTED;
    }
    if (trained > 0 && trained != dc.block)
        rad_note(b, "DFlash2 was trained at block_size %lld (%lld draft tokens) and runs at %lld; "
                    "it accepts less away from its trained block", trained, trained - 1,
                 (long long)dc.block);
    /* The three scalars rad_block_dflash2.h does not apply (z-lab's names; speculators has none). */
    if (rad_meta_getf(meta, "draft.dflash_config.input_embedding_scale", 1.0) != 1.0 ||
        rad_meta_getf(meta, "draft.dflash_config.output_multiplier", 1.0) != 1.0 ||
        rad_meta_getf(meta, "draft.dflash_config.final_logit_softcapping", 0.0) != 0.0) {
        fprintf(stderr, "radiance: gemma4: this DFlash2 checkpoint scales its embedding or its "
                        "logits, or soft-caps them; the block applies none of the three\n");
        return RAD_E_UNSUPPORTED;
    }

    RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, dg, dc.window, (int)m.n_main, &m.kv_draft));

    const int64_t qd  = dg.n_head * dg.head_dim;
    const int64_t kvd = dg.n_head_kv * dg.head_dim;
    int64_t qr = dg.max_seqs * dc.block;
    if (qr > dg.max_tok) qr = dg.max_tok;
    const int64_t sr   = dg.max_seqs * dc.steps();
    const int64_t spad = ((sr + 15) / 16) * 16;

    Dflash2::Wire& dw = m.df2w;
    dw.src     = m.b_dfsrc;
    dw.c       = decl_b(b, nm.f("df_c"),    dg.act_dtype, {dg.max_tok, dg.n_embd});
    dw.ck      = decl_b(b, nm.f("df_ck"),   dg.act_dtype, {dg.max_tok, kvd});
    dw.cv      = decl_b(b, nm.f("df_cv"),   dg.act_dtype, {dg.max_tok, kvd});
    dw.x       = decl_b(b, nm.f("df_x"),    dg.act_dtype, {qr, dg.n_embd});
    dw.h       = decl_b(b, nm.f("df_h"),    dg.act_dtype, {qr, dg.n_embd});
    dw.h2      = decl_b(b, nm.f("df_h2"),   dg.act_dtype, {qr, dg.n_embd});
    dw.coef    = decl_b(b, nm.f("df_coef"), dg.act_dtype, {qr, dc.coef_dim(dg.n_embd)});
    dw.q       = decl_b(b, nm.f("df_q"),    dg.act_dtype, {qr, qd});
    dw.k       = decl_b(b, nm.f("df_k"),    dg.act_dtype, {qr, kvd});
    dw.v       = decl_b(b, nm.f("df_v"),    dg.act_dtype, {qr, kvd});
    dw.attn    = decl_b(b, nm.f("df_attn"), dg.act_dtype, {qr, qd});
    dw.gate_up = decl_b(b, nm.f("df_gate_up"), dg.act_dtype, {qr, 2 * dg.n_ff});
    dw.ffn     = decl_b(b, nm.f("df_ffn"),  dg.act_dtype, {qr, dg.n_ff});
    /* The codes the drafter's linears read: int8 with one f32 scale per (row, group) for linears
     * stored rotated int8 (the -df2 recipe's), which the drafter's `fc` tells; E4M3 with a scale
     * per 128 for an MXFP4 drafter (rad_linear.h's DenseQ). */
    RAD_ARCH_TRY(Dflash2::probe_i8(b, nm, "draft", &dc.act_i8, &dc.act_g8));
    dc.fc_mapped = true;
    const uint32_t dqt = dc.act_i8 ? RAD_I8 : RAD_F8E4M3;
    const int64_t  dqg = dc.act_i8 ? dc.act_g8 : (int64_t)RAD_SCALE_GROUP;
    if (dc.act_i8 && ((dc.n_taps * dg.n_embd) % dqg || dg.n_embd % dqg || qd % dqg ||
                      dg.n_ff % dqg)) {
        fprintf(stderr, "radiance: a rotated int8 drafter takes widths in whole %lld-column scale "
                        "groups; this one is n_embd %lld, q %lld, n_ff %lld\n", (long long)dqg,
                (long long)dg.n_embd, (long long)qd, (long long)dg.n_ff);
        return RAD_E_INVAL;
    }
    auto dqs = [&](int64_t n) { return (n + dqg - 1) / dqg; };
    dw.srcq    = decl_b(b, nm.f("df_srcq"), dqt,     {dg.max_tok, dc.n_taps * dg.n_embd});
    dw.srcs    = decl_b(b, nm.f("df_srcs"), RAD_F32, {dg.max_tok, dqs(dc.n_taps * dg.n_embd)});
    dw.cq      = decl_b(b, nm.f("df_cq"),   dqt,     {dg.max_tok, dg.n_embd});
    dw.cs      = decl_b(b, nm.f("df_cs"),   RAD_F32, {dg.max_tok, dqs(dg.n_embd)});
    dw.h2q     = decl_b(b, nm.f("df_h2q"),  dqt,     {qr, dg.n_embd});
    dw.h2s     = decl_b(b, nm.f("df_h2s"),  RAD_F32, {qr, dqs(dg.n_embd)});
    dw.atq     = decl_b(b, nm.f("df_atq"),  dqt,     {qr, qd});
    dw.ats     = decl_b(b, nm.f("df_ats"),  RAD_F32, {qr, dqs(qd)});
    dw.ffq     = decl_b(b, nm.f("df_ffq"),  dqt,     {qr, dg.n_ff});
    dw.ffs     = decl_b(b, nm.f("df_ffs"),  RAD_F32, {qr, dqs(dg.n_ff)});
    dw.sel_h   = decl_b(b, nm.f("df_selh"), dg.act_dtype, {sr, dg.n_embd});
    dw.hp      = decl_b(b, nm.f("df_hp"),   dg.act_dtype, {sr, dc.sel_rank});
    dw.dq      = decl_b(b, nm.f("df_dq"),   RAD_I8,  {sr, dg.n_embd});
    dw.ds      = decl_b(b, nm.f("df_ds"),   RAD_F32, {sr, 1});
    dw.dsum    = decl_b(b, nm.f("df_dsum"), RAD_F32, {dg.n_embd / 128, spad});
    dw.dlog    = decl_b(b, nm.f("df_dlog"), dg.act_dtype, {sr, Dflash2::head_rows(dg)});
    /* Rescore candidates via ktqi_rerank when the trunk head is KTQ and draft.lm_head is 2-bit
     * (when draft.lm_head is already 8-bit or bf16, keep its direct scores without rescoring). */
    const bool dh_shard = Dflash2::head_sharded(dg);
    if (m.wt_lm.is_ktq) {
        const char* dh_name = nm.f("draft.lm_head.weight");
        RAD_ARCH_TRY(map_copy(b, dh_name, nm.ckpt("model.language_model.embed_tokens.weight")));
        const uint32_t dhd = weight_codes_dtype(b, dh_name, RAD_BF16);
        if (dhd != RAD_I8 && dhd != RAD_F8E4M3 && dhd != RAD_BF16) {
            const rad_op o = rad::ktq::decl_ktqi_rerank(b, m.wt_lm, m.g, sr, Dflash2::kRerankR,
                                                        dh_shard, m.df2.rr_w);
            if (o) {
                m.df2.op_rr_ext = o;
                m.df2.top_w = Dflash2::kRerankR;
            }
        }
    }
    const int64_t tw = (m.df2.w_lm || m.df2.op_rr_ext) ? m.df2.top_w : dc.sel_topk;
    dw.cand    = decl_b(b, nm.f("df_cand"),  RAD_I32, {sr, tw});
    dw.unary   = decl_b(b, nm.f("df_unary"), RAD_F32, {sr, tw});
    if (dh_shard) {
        dw.dpair = decl_b(b, nm.f("df_dpair"), RAD_F32, {sr, tw, 2});
        dw.dgath = decl_b(b, nm.f("df_dgath"), RAD_F32, {sr, (int64_t)dg.world * tw, 2});
    }
    if (m.df2.op_rr_ext) {
        const rad_buf rd[2] = { dw.sel_h, dw.cand };
        const rad_buf wr[3] = { dw.cand, dw.unary, dw.dpair };
        rad_op_reads (b, m.df2.op_rr_ext, rd, 2);
        rad_op_writes(b, m.df2.op_rr_ext, wr, dh_shard ? 3 : 2);
    }
    const int64_t nodes = dc.tree_nodes > 0 ? dc.tree_nodes : dc.steps();
    dw.tokens  = decl_b(b, nm.f("dflash_tokens"), RAD_I32, {dg.max_seqs, nodes});
    /* Trees (RadBuildCtx::draft_tree; the trunk's attention already has its tree form): the
     * selector's lattice grown best-first into `steps` nodes, each edge weighed by the softmax of
     * its scores over a temperature. 1.25 measured best at 7 nodes on the speculator benchmarks
     * (greedy, and sampled at 0.7 and 1.0); its path probabilities are calibrated there. */
    if (m.tree) {
        dc.tree = true;
        dc.tree_temp = 1.25;
        dw.parents = decl_b(b, nm.f("dflash_parents"), RAD_I32, {dg.max_seqs, nodes});
        /* A block of 16 (the DBloom drafter): its 15-node tree's verify rows pay at one sequence
         * and not at many, so the query pass is declared at half the block too, over which the
         * drafter grows a 7-node tree of its own: the drafter's short block
         * (rad_drafter_short_block), which the core runs from two decoding sequences on
         * (--draft-short-from auto). A shorter block's tree verifies as few rows as that already. */
        if (dc.block >= 16 && (dc.block & (dc.block - 1)) == 0) {
            dc.short_block = 1;
            dc.short_rows  = dc.block / 2;
        }
    }

    if (ctx->draft_coupling) {   /* --draft-coupling: as qwen35_fp8 (abi/rad_spechub.h) */
        if (!rad_op_declared(b, "dflash_couple_propose")) {
            fprintf(stderr, "radiance: gemma4: --draft-coupling on requires dflash_couple_propose, "
                            "which no loaded kernel library serves\n");
            return RAD_E_UNSUPPORTED;
        }
        if (dc.steps() > RAD_MTP_COUPLE_MAX_ROUNDS || dc.sel_topk > RAD_DFLASH_COUPLE_MAX_K ||
            dc.sel_rank % RAD_DFLASH_EDGE_PARTS || dc.sel_rank > RAD_DFLASH_COUPLE_MAX_R) {
            fprintf(stderr, "radiance: gemma4: --draft-coupling on: DFlash2's coupled walk takes "
                            "at most %d drafts, %d candidates and a selector rank that is a "
                            "multiple of %d up to %d\n",
                    RAD_MTP_COUPLE_MAX_ROUNDS, RAD_DFLASH_COUPLE_MAX_K, RAD_DFLASH_EDGE_PARTS,
                    RAD_DFLASH_COUPLE_MAX_R);
            return RAD_E_UNSUPPORTED;
        }
        dc.q_temp = 0.6;
        dw.couple_draws = decl_b(b, nm.f("mtp_couple_draws"), RAD_U32,
                                 {dg.max_seqs, RAD_MTP_COUPLE_DRAW_WORDS}, RAD_BUF_PERSIST);
        dw.couple_state = decl_b(b, nm.f("mtp_couple_state"), RAD_U32,
                                 {dc.steps(), dg.max_seqs, RAD_MTP_COUPLE_STATE_WORDS},
                                 RAD_BUF_PERSIST);
        if (!dw.couple_draws || !dw.couple_state) return RAD_E_INVAL;
    }

    /* The head copy comes from the tied table, under the block's own name; the recipe makes it
     * 8-bit. */
    RAD_ARCH_TRY(m.df2.declare(b, nm, dg, dc, (int)m.n_main, m.kv_draft, m.w_tok, "draft",
                               nm.ckpt("model.language_model.embed_tokens.weight"), dw));
    m.have_df2 = true;
    m.tree = m.df2.cfg.tree;   /* false where dflash_tree did not resolve */
    if (!m.tree && nodes != dc.steps()) {
        fprintf(stderr, "radiance: gemma4: a DFlash2 tree of %lld nodes needs dflash_tree, which no "
                        "library serves here; the block's chain is %lld\n", (long long)nodes,
                (long long)dc.steps());
        return RAD_E_UNSUPPORTED;
    }

    RadDrafterDecl drf{};
    drf.name           = "dflash2";
    drf.kind           = RAD_DRAFT_BLOCK;
    drf.depth          = ctx->max_spec;
    drf.block          = dc.block;
    drf.proposal       = dw.tokens;
    drf.proposal_pitch = nodes;
    drf.window         = dc.window;
    drf.mask_token     = (int32_t)dflash_meta_geti(meta, "mask_token_id", -1, true);
    if (drf.mask_token < 0) {
        fprintf(stderr, "radiance: gemma4: this DFlash2 checkpoint declares no mask_token_id, and "
                        "every drafted position embeds it\n");
        return RAD_E_FORMAT;
    }
    RAD_ARCH_TRY(rad_declare_drafter(b, &drf));
    if (m.tree) {
        RAD_ARCH_TRY(rad_drafter_tree(b, dw.parents));
        if (m.df2.block_lo > 0) {
            RAD_ARCH_TRY(rad_drafter_short_block(b, m.df2.block_lo));
            rad_note(b, "DFlash2 drafter: a short block of %lld rows, a tree of %lld nodes over it",
                     (long long)m.df2.block_lo, (long long)m.df2.sel_lo_nodes);
        }
        rad_note(b, "DFlash2 drafter: a tree of %lld nodes a step (softmax temperature %.3g) over "
                    "the lattice of its %lld-row block, verified in %lld rows", (long long)nodes,
                 dc.tree_temp, (long long)dc.block, (long long)nodes + 1);
    }

    rad_note(b, "DFlash2 drafter: %lld layers at absolute %lld.., %lld heads / %lld kv x %lld, ffn "
                "%lld, %s attention with a %lld-token window, %d trunk taps; one forward proposes "
                "%lld tokens through the candidate selector, its head %s",
             (long long)dg.n_layer, (long long)m.n_main, (long long)dg.n_head_all,
             (long long)dg.n_head_kv_all, (long long)dg.head_dim, (long long)dg.n_ff_all,
             dc.causal ? "causal" : "non-causal", (long long)dc.window, m.n_taps,
             (long long)dc.steps(), m.df2.head_i8 ? "8-bit" : m.df2.head_bf16 ? "bf16" : "2-bit");
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (meta->quant && std::strcmp(meta->quant, "exl3") == 0) {
        rad_note(b, "deprecated legacy quant='exl3' container claim; migrate to quant='ktq' (exl3 compat removed in r0.9.0)");
    }
    const int slot = rad_build_slot(ctx);
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || (!ctx->shape_probe && (slot < 0 || slot >= MAX_SLOTS)))
        return RAD_E_INVAL;

    static thread_local Model probe_model;
    Model& m = ctx->shape_probe ? probe_model : g_model[slot];
    m = Model{};
    struct ProbeReset {
        Model* pm;
        ~ProbeReset() { if (pm) *pm = Model{}; }
    } probe_reset{ ctx->shape_probe ? &probe_model : nullptr };
    rad::ktq::KtqActScope act_scope(meta, "gemma4_ktq");   /* the weights' activation modes (ktq_act.h keys) for decl_ktq_weight */
    m.nm = Names(ctx->scope);
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));

    m.moe = meta->n_expert > 0 || meta_text_geti(meta, "num_experts", 0) > 0;
    if (m.moe) RAD_ARCH_TRY(g4_moe_geometry(meta, ctx, m.g, &m.mg));

    Geom&  g  = m.g;
    Names& nm = m.nm;
    /* Keep conditional op declarations (overlap lane AR, TP4 split AR) invariant under shape_probe
     * using the live step budget so Radiance lends the activation arena. */
    const int64_t real_tok = (ctx->shape_probe && slot >= 0 && slot < MAX_SLOTS &&
                              g_model[slot].g.max_tok > 0)
                                 ? g_model[slot].g.max_tok
                                 : g.max_tok;
    /* Per-model kernel options (ktq_kernel_opts.h: int8_verify from surveyed KTQ weight rates). */
    const rad::ktq::KtqKernelOpts kopts = rad::ktq::ktq_kernel_opts_build(
        b, "gemma4_ktq", (int)g.n_layer,
        { "blk.%d.attn_qkv.weight", "blk.%d.attn_q.weight", "blk.%d.attn_k.weight",
          "blk.%d.attn_v.weight", "blk.%d.attn_o.weight",
          "blk.%d.ffn_gate_up.weight", "blk.%d.ffn_down.weight" },
        [&](const char* pattern, int l) { return nm.f(pattern, l); },
        !ctx->shape_probe && ctx->rank == 0);
    rad::ktq::KtqKernelOptsScope kopts_scope(&kopts);

    /* ---- geometry RadModelMeta does not name. */
    /* num_global_key_value_heads may be null (Gemma 4 E2B/E4B): the global layers then take the
     * model's num_key_value_heads, as transformers' per-layer config does. */
    const int64_t kv_g_all    = meta_text_geti(meta, "num_global_key_value_heads",
                                               meta_text_geti(meta, "num_key_value_heads", 0));
    const int64_t head_g      = meta_text_geti(meta, "global_head_dim", 0);
    const int64_t sliding_win = meta_text_geti(meta, "sliding_window", 0);
    const int64_t kv_shared   = meta_text_geti(meta, "num_kv_shared_layers", 0);
    const int64_t interval    = meta_text_geti(meta, "full_attention_interval", 0);
    /* Whether the global layers read V from K (attention_k_eq_v; the 31B's do, and have no
     * v_proj). A checkpoint that does not say is refused rather than guessed. */
    const long long k_eq_v    = meta_text_geti(meta, "attention_k_eq_v", -1);
    if (k_eq_v != 0 && k_eq_v != 1) {
        fprintf(stderr, "radiance: gemma4: the config does not say whether the global layers read "
                        "V from K (attention_k_eq_v)\n");
        return RAD_E_INVAL;
    }
    const double  theta_s     = meta_text_getf(meta, "rope_parameters.sliding_attention.rope_theta", 0.0);
    const double  theta_g     = meta_text_getf(meta, "rope_parameters.full_attention.rope_theta", 0.0);
    const double  softcap     = meta_text_getf(meta, "final_logit_softcapping", 0.0);
    double        prf         = meta_text_getf(meta, "rope_parameters.full_attention.partial_rotary_factor", -1.0);

    if (head_g <= 0 || kv_g_all <= 0) {
        fprintf(stderr, "radiance: gemma4: global_head_dim %lld / num_global_key_value_heads %lld; both required\n",
                (long long)head_g, (long long)kv_g_all);
        return RAD_E_INVAL;
    }
    if (head_g & 1) { fprintf(stderr, "radiance: gemma4: global head_dim %lld is odd\n", (long long)head_g); return RAD_E_INVAL; }
    if (!(theta_s > 0.0) || !(theta_g > 0.0)) {
        fprintf(stderr, "radiance: gemma4: both rope_parameters...rope_theta are required\n");
        return RAD_E_INVAL;
    }
    if (softcap < 0.0) { fprintf(stderr, "radiance: gemma4: final_logit_softcapping %g is negative\n", softcap); return RAD_E_INVAL; }
    if (kv_shared < 0) { fprintf(stderr, "radiance: gemma4: num_kv_shared_layers %lld is negative\n", (long long)kv_shared); return RAD_E_INVAL; }
    if (kv_shared >= g.n_layer) {
        fprintf(stderr, "radiance: gemma4: num_kv_shared_layers %lld leaves no layer with a cache of "
                        "its own (%lld layers)\n", (long long)kv_shared, (long long)g.n_layer);
        return RAD_E_INVAL;
    }
    if (sliding_win <= 0) { fprintf(stderr, "radiance: gemma4: sliding_window %lld is required\n", (long long)sliding_win); return RAD_E_INVAL; }
    m.n_ple = meta_text_geti(meta, "hidden_size_per_layer_input", 0);
    if (m.n_ple < 0) { fprintf(stderr, "radiance: gemma4: hidden_size_per_layer_input %lld is negative\n", (long long)m.n_ple); return RAD_E_INVAL; }
    if (m.n_ple > 0) {
        const int64_t v_ple = meta_text_geti(meta, "vocab_size_per_layer_input", g.n_vocab_all);
        if (v_ple != g.n_vocab_all) {
            fprintf(stderr, "radiance: gemma4: vocab_size_per_layer_input %lld differs from the "
                            "vocabulary (%lld)\n", (long long)v_ple, (long long)g.n_vocab_all);
            return RAD_E_UNSUPPORTED;
        }
    }
    if (!(prf > 0.0)) prf = 1.0;
    const int64_t n_rot_g = (int64_t)(head_g * prf + 0.5);
    if (n_rot_g <= 0 || n_rot_g > head_g || (n_rot_g & 1)) {
        fprintf(stderr, "radiance: gemma4: global rotary width %lld out of range for head_dim %lld\n",
                (long long)n_rot_g, (long long)head_g);
        return RAD_E_INVAL;
    }

    /* The global class's KV heads, replicated like the sliding class's when there are fewer than
     * ranks (geom_from): each rank keeps one, at row kv_off_g. */
    int64_t kv_g = 0, kv_off_g = 0;
    if (g.world > kv_g_all) {
        if (g.world % kv_g_all) {
            fprintf(stderr, "radiance: gemma4: %d ranks cannot replicate %lld global KV heads; the "
                            "world must be a multiple of the KV head count\n",
                    g.world, (long long)kv_g_all);
            return RAD_E_INVAL;
        }
        kv_g = 1;
        kv_off_g = (int64_t)(g.rank / (g.world / kv_g_all)) * head_g;
    } else if (divide_or_fail(kv_g_all, g.world, "num_global_key_value_heads", &kv_g) < 0) {
        return RAD_E_INVAL;
    }

    /* Plain RMSNorm, x_hat * w, on every norm including the post-projection ones. Unlike
     * Gemma 2/3, Gemma 4 does not use the (1 + w) form: vLLM's stock RMSNorm, HF's Gemma4RMSNorm
     * (weight init 1.0) and llama.cpp's LLM_NORM_RMS all multiply by the weight alone. */
    g.wadd    = 0.0f;
    g.wadd_qk = 0.0f;
    const float final_wadd = 0.0f;

    m.n_main = g.n_layer;
    std::vector<int> is_global;
    RAD_ARCH_TRY(g4_schedule(meta, g.n_layer, interval, is_global));
    int n_global = 0;
    for (int v : is_global) n_global += v;

    /* KV sharing: from layer n_layer - num_kv_shared_layers on, a layer keeps no cache and reads the
     * last earlier non-shared layer of its own class (transformers' store_full_length_kv; E4B:
     * sliding layers read 22, full layers 23). kv_src[l] is that layer, or -1 for an own cache. */
    const int64_t first_shared = g.n_layer - kv_shared;
    std::vector<int> kv_src((size_t)g.n_layer, -1);
    if (kv_shared > 0) {
        int last_s = -1, last_f = -1;
        for (int64_t l = 0; l < first_shared; ++l) (is_global[(size_t)l] ? last_f : last_s) = (int)l;
        for (int64_t l = first_shared; l < g.n_layer; ++l) {
            const int src = is_global[(size_t)l] ? last_f : last_s;
            if (src < 0) {
                fprintf(stderr, "radiance: gemma4: KV-shared layer %lld is %s and no earlier layer of "
                                "that class keeps a cache\n", (long long)l,
                        is_global[(size_t)l] ? "full" : "sliding");
                return RAD_E_INVAL;
            }
            kv_src[(size_t)l] = src;
        }
    }

    /* A double-wide MLP (use_double_wide_mlp, Gemma 4 E2B): the layers from first_shared on have
     * 2 * intermediate_size, as transformers' Gemma4TextMLP builds them (`use_double_wide_mlp and
     * is_kv_shared_layer`). Each layer declares its own weights and op widths, and the two widths
     * keep a pair of activation buffers each (b_gu_w). */
    const bool wide_mlp = meta_text_getb(meta, "use_double_wide_mlp", false) && kv_shared > 0;
    const int64_t n_ff_wide = 2 * g.n_ff;

    /* The sliding class comes from geom_from (head_dim 256, 16 kv heads, full rotation, theta_s);
     * the global class is built from the container header. */
    m.cs.n_head = g.n_head;      m.cs.n_head_kv = g.n_head_kv; m.cs.head_dim = g.head_dim;
    m.cs.n_rot  = g.head_dim;    m.cs.window = sliding_win;    m.cs.theta = theta_s;
    m.cs.scale  = g.rope_scale;  m.cs.head_ladder = false;     m.cs.has_v = true;
    m.cg.n_head = g.n_head;      m.cg.n_head_kv = kv_g;        m.cg.head_dim = head_g;
    m.cg.n_rot  = n_rot_g;       m.cg.window = 0;              m.cg.theta = theta_g;
    m.cg.scale  = g.rope_scale;  m.cg.head_ladder = true;      m.cg.has_v = k_eq_v == 0;
    m.cs.kv_rep = g.world > g.n_head_kv_all;  m.cs.kv_off = g.kv_off;
    m.cs.n_head_kv_all = g.n_head_kv_all;
    m.cg.kv_rep = g.world > kv_g_all;         m.cg.kv_off = kv_off_g;
    m.cg.n_head_kv_all = kv_g_all;

    /* ---- the KV groups. */
    const uint32_t kvdt = rad_kv_cache_dtype(ctx, RAD_BF16);
    if (kvdt == RAD_DT_INVALID) return RAD_E_UNSUPPORTED;
    bool has_sliding = false, has_global = false;
    for (int64_t l = 0; l < g.n_layer; ++l) {
        if (is_global[(size_t)l]) has_global = true;
        else                      has_sliding = true;
    }
    if (has_sliding) {
        RadKVGroupDecl sd{};
        sd.kind = RAD_KV_WINDOW;  sd.dtype = kvdt;  sd.window = sliding_win;
        sd.n_head_kv = g.n_head_kv;  sd.head_dim = g.head_dim;
        m.kv_s = rad_decl_kv_group(b, nm.f("kv_sliding"), &sd);
        if (m.kv_s == 0) {
            fprintf(stderr, "radiance: gemma4: kv_sliding KV group failed to declare\n");
            return RAD_E_INVAL;
        }
    }
    if (has_global) {
        RadKVGroupDecl gd{};
        gd.kind = RAD_KV_FULL;    gd.dtype = kvdt;  gd.window = 0;
        gd.n_head_kv = kv_g;      gd.head_dim = head_g;
        m.kv_g = rad_decl_kv_group(b, nm.f("kv_global"), &gd);
        if (m.kv_g == 0) {
            fprintf(stderr, "radiance: gemma4: kv_global KV group failed to declare\n");
            return RAD_E_INVAL;
        }
    }
    g.kv_dtype = rad_dtype_name(kvdt);

    /* ---- buffers. The two classes have different row widths, so they keep their own rows. */
    m.b_x  = decl_b(b, nm.f("x"), g.act_dtype, {g.max_tok, g.n_embd});
    m.b_proj_on = HcProject::declare_mask(b, nm.f("projection_on"), g, ctx->cvec);
    const rad_buf b_row_gates = HcProject::declare_row_gates(b, nm.f("cvec_row_gates"), g, ctx->cvec);
    m.b_h  = decl_b(b, nm.f("h"), g.act_dtype, {g.max_tok, g.n_embd});
    m.b_qs    = decl_b(b, nm.f("attn_qs"),   g.act_dtype, {g.max_tok, m.cs.q_dim()});
    m.b_ks    = decl_b(b, nm.f("attn_ks"),   g.act_dtype, {g.max_tok, m.cs.kv_dim()});
    m.b_vs    = decl_b(b, nm.f("attn_vs"),   g.act_dtype, {g.max_tok, m.cs.kv_dim()});
    m.b_attns = decl_b(b, nm.f("attn_outs"), g.act_dtype, {g.max_tok, m.cs.q_dim()});
    m.b_qg    = decl_b(b, nm.f("attn_qg"),    g.act_dtype, {g.max_tok, m.cg.q_dim()});
    m.b_kg    = decl_b(b, nm.f("attn_kg"),    g.act_dtype, {g.max_tok, m.cg.kv_dim()});
    m.b_vg    = decl_b(b, nm.f("attn_vg"),    g.act_dtype, {g.max_tok, m.cg.kv_dim()});
    m.b_atting= decl_b(b, nm.f("attn_outg"),  g.act_dtype, {g.max_tok, m.cg.q_dim()});
    /* Per-step RoPE cos/sin tables [max_tok, 2 * nfreq] for g4_qkv_norm_rope_kv (computed once
     * per step per attention class instead of repeating powf/sincosf across every head and layer). */
    if (!g.rope_mc && g.yarn.factor == 0.0f && std::strcmp(g.dtype, "bf16") == 0 &&
        rad_op_declared(b, "g4_rope_table") && rad_op_declared(b, "g4_qkv_norm_rope_kv")) {
        auto decl_rope_tab = [&](const ClassGeom& cg_in, const char* bname,
                                 rad_buf& out_b, rad_op& out_op) -> int {
            if ((cg_in.head_dim != 256 && cg_in.head_dim != 512) || cg_in.n_rot <= 0) return RAD_OK;
            if (cg_in.n_rot != cg_in.head_dim && !cg_in.head_ladder) return RAD_OK;
            rad_op o = RAD_OP_OPT(b, "g4_rope_table",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", cg_in.head_dim),
                                      RAD_F64("theta", cg_in.theta), RAD_F64("scale", cg_in.scale),
                                      RAD_INT("rotary_dim", cg_in.n_rot),
                                      RAD_STR("ladder", cg_in.head_ladder ? "head" : "rotary")),
                           RAD_NOWEIGHTS);
            if (!o || !rad_op_resolved(b, o)) return RAD_OK;
            out_b = decl_b(b, bname, RAD_F32, {g.max_tok, cg_in.n_rot});
            if (!out_b) return RAD_E_INVAL;
            out_op = rw(b, o, {}, {out_b});
            return RAD_OK;
        };
        if (has_sliding) RAD_ARCH_TRY(decl_rope_tab(m.cs, nm.f("rope_cs_s"), m.b_rope_s, m.op_rope_s));
        if (has_global)  RAD_ARCH_TRY(decl_rope_tab(m.cg, nm.f("rope_cs_g"), m.b_rope_g, m.op_rope_g));
    }
    m.b_gu   = decl_b(b, nm.f("gate_up"), g.act_dtype, {g.max_tok, 2 * g.n_ff});
    m.b_ffn  = decl_b(b, nm.f("ffn"),     g.act_dtype, {g.max_tok, g.n_ff});
    /* The routed layers' buffers, shared by every layer: the join's [2T, n_embd] (dense rows, then
     * routed), the router's norm and logits, the experts' input, the routing planes (a pass tall, as
     * `rows` bounds them), and the experts' f16 h and bf16 output. Names and shapes as arch/gemma4. */
    Gemma4Moe::Wire moew{};
    if (m.moe) {
        const MoeGeom& mo = m.mg;
        const int64_t T = g.max_tok, E = g.n_embd, P = mo.rows, K = mo.top_k;
        moew.x = m.b_x; moew.h = m.b_h; moew.gu = m.b_gu; moew.ffn = m.b_ffn;
        moew.ff2    = decl_b(b, nm.f("ff2"),        RAD_BF16, {2 * T, E});
        m.b_ff2     = moew.ff2;
        moew.rn     = decl_b(b, nm.f("moe_rn"),     RAD_BF16, {T, E});
        moew.hx     = decl_b(b, nm.f("moe_h"),      RAD_BF16, {T, E});
        moew.logit  = decl_b(b, nm.f("moe_logits"), RAD_BF16, {T, mo.n_expert});
        const bool need_es = !rad_op_declared(b, "expert_scale");
        moew.ids    = decl_b(b, nm.f("moe_ids"),    RAD_I32,  {T, K});
        moew.ew     = decl_b(b, nm.f("moe_w"),      RAD_BF16, {T, K});
        moew.es     = need_es ? decl_b(b, nm.f("moe_es"), RAD_BF16, {T, K}) : 0;
        moew.sorted = decl_b(b, nm.f("moe_sorted"), RAD_I32,  {P * K});
        moew.eoff   = decl_b(b, nm.f("moe_eoff"),   RAD_I32,  {mo.n_local + 1});
        moew.ecnt   = decl_b(b, nm.f("moe_ecnt"),   RAD_I32,  {mo.n_local}, RAD_BUF_PERSIST);
        moew.x3h    = decl_b(b, nm.f("moe_ktq_h"), RAD_F16,  {P * K, mo.n_ffe});
        moew.edn    = decl_b(b, nm.f("moe_edn"),    RAD_BF16, {P * K, E});
        if (!moew.ff2 || !moew.rn || !moew.hx || !moew.logit || !moew.ids || !moew.ew ||
            (need_es && !moew.es) || !moew.sorted || !moew.eoff || !moew.ecnt || !moew.x3h ||
            !moew.edn)
            return RAD_E_INVAL;
        /* Mark dense-arm buffers concurrent so SideOps overlap with the routed arm never aliases
         * routed transient buffers (matching MoeQKTQ SideOps). */
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_h));
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_gu));
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_ffn));
        RAD_ARCH_TRY(rad_buf_concurrent(b, moew.ff2));
    }
    if (wide_mlp) {
        m.b_gu_w  = decl_b(b, nm.f("gate_up_wide"), g.act_dtype, {g.max_tok, 2 * n_ff_wide});
        m.b_ffn_w = decl_b(b, nm.f("ffn_wide"),     g.act_dtype, {g.max_tok, n_ff_wide});
        if (!m.b_gu_w || !m.b_ffn_w) return RAD_E_INVAL;
    }
    {
        m.b_hout = decl_b(b, nm.f("h_out"), g.act_dtype, {g.max_logit_rows, g.n_embd});
        RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("lm_head.weight"),
                                  nm.ckpt("model.language_model.embed_tokens.weight")));
        RadEncoding lm_enc{};
        const bool lm_known = weight_enc(b, nm.f("output.weight"), &lm_enc);
        if (lm_known && rad::arch::linear_is_w8h(lm_enc)) {
            fprintf(stderr, "radiance: gemma4_ktq: 'output.weight' is a rotated int8 weight; "
                            "the head is served as a ktqi, bf16, or plain int8/fp8 weight\n");
            return RAD_E_FORMAT;
        }
        if (lm_known && ktqi_encoding_is(&lm_enc)) {
            RAD_ARCH_TRY(rad::ktq::decl_ktq_weight(b, nm.f("output.weight"), g.n_vocab, g.n_embd,
                                                   RAD_SHARD_ROW, grp_model(), 0, nullptr,
                                                   &m.wt_lm, g.world));
        }
    }
    m.head_vocab = (m.wt_lm.is_ktq && m.wt_lm.replicated)
                       ? g.n_vocab_all : g.n_vocab;
    m.b_logits = decl_b(b, nm.f("logits"), RAD_F32, {g.max_logit_rows, m.head_vocab});
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    /* ---- the DFlash drafter's taps, declared when the container carries z-lab's drafter and this
     * serve speculates. The plane is declared here and written by an op declared inside each layer
     * it taps, because the buffer planner's liveness is declaration order (the tap below). */
    {
        const int n = dflash_kind(meta) == 2
            ? gemma4::dflash2_taps(meta, ctx, g.n_layer, m.tap_layer, Model::MAX_TAPS)
            : Dflash1::taps(meta, ctx, g.n_layer, m.tap_layer, Model::MAX_TAPS);
        if (n < 0) return n;
        m.n_taps = n;
        if (n > 0)
            m.b_dfsrc = decl_b(b, nm.f("dflash_src"), g.act_dtype,
                               {g.max_tok, (int64_t)n * g.n_embd});
    }

    /* ---- the vocabulary edges. Gemma 4 ties the head to the embedding. */
    const char* pre = "model.language_model.layers";
    const bool want_head = rad_ctx_draft_head(ctx) && has_assistant(meta);
    {
        RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("model.language_model.embed_tokens.weight")));
        RAD_ARCH_TRY(m.tok.declare(b, nm, g, "token_embd", g.n_embd));
        m.w_tok = m.tok.w;
        /* Both DFlash drafters embed through the bf16 table, and DFlash2 copies its head from it. */
        if (m.n_taps > 0 && m.tok.quantised()) {
            fprintf(stderr, "radiance: gemma4_ktq: the DFlash drafter embeds through the bf16 token "
                            "table; this container's token_embd is %s: convert it with a bf16 table to "
                            "speculate with DFlash, or use the assistant head\n", m.tok.form());
            return RAD_E_UNSUPPORTED;
        }
    }
    {
        RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("model.language_model.norm.weight")));
        /* bf16, not f32: the model group is pinned to the mapped tier (token_embd's embed_lookup is
         * host-only), and a widened output_norm could not be served from the mapping. */
        m.w_out = decl_w(b, nm.f("output_norm.weight"), RAD_BF16, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
        if (!m.wt_lm.is_ktq) {
            m.w_lm = decl_w(b, nm.f("output.weight"),
                            weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                            {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
        }
        if (!m.w_out || (!m.wt_lm.is_ktq && !m.w_lm)) return RAD_E_INVAL;
    }

    {
        if (!m.tok.quantised()) {
            m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                                       RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                       RAD_INT("vocab_offset", g.vocab_off),
                                       RAD_F64("mult", gemma4::embed_scale(g.n_embd))),
                            RAD_WEIGHTS(m.w_tok)),
                           {}, {m.b_x});
        } else {
            m.op_embed = m.tok.gather(b, g, g.max_tok, m.b_x, nm.f("x_host"), &m.b_x_host,
                                      &m.op_embed_copy);
            if (g.rank == 0)
                RAD_ARCH_TRY(m.esc.declare(b, nm, "embed_scale", g, g.max_tok, m.b_x, g.n_embd,
                                           gemma4::embed_scale(g.n_embd)));
            else if (!(m.op_embed_zero = rw(b, RAD_OP(b, "fill",
                                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                           RAD_INT("n", g.n_embd),
                                                           RAD_STR("dtype", g.dtype),
                                                           RAD_F64("value", 0.0)),
                                                RAD_NOWEIGHTS),
                                            {}, {m.b_x})))
                return RAD_E_INVAL;
        }
        if (!m.op_embed) return RAD_E_INVAL;
        if (g.world > 1) {
            m.op_embed_ar = rw(b, RAD_OP(b, "all_reduce",
                                   RAD_PARAMS(RAD_INT("world_size", g.world),
                                              RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                              RAD_STR("dtype", g.dtype), RAD_INT("exact", 1)),
                                   RAD_NOWEIGHTS),
                              {m.b_x}, {m.b_x});
            if (!m.op_embed_ar) return RAD_E_INVAL;
        }
        /* Media rows (an image's or an audio clip's) overwrite their placeholders' embeddings after
         * the lookup and before its all-reduce (RadBatch::mm_embd: rank 0 holds the rows, every other
         * rank zeros). The reference scales token embeddings by sqrt(n_embd) and scatters the media
         * features in unscaled. */
        if (((Gemma4Vision::present(meta) || Gemma4UnifiedVision::present(meta)) &&
             ctx->max_enc_patches > 0) ||
            ((Gemma4Audio::present(meta) || Gemma4UnifiedAudio::present(meta)) &&
             ctx->max_audio_frames > 0)) {
            m.op_mm = rw(b, RAD_OP(b, "scatter_rows",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                              RAD_STR("dtype", "bf16")),
                                   RAD_NOWEIGHTS),
                         {m.b_x}, {m.b_x});
            if (!m.op_mm) return RAD_E_INVAL;
        }
    }

    /* ---- shared KTQ AQ and NT-prep buffers (allocated lazily only if sites turn on). */
    {
        const int64_t ff_max = wide_mlp ? n_ff_wide : g.n_ff;
        const int64_t qd_max = std::max(m.cs.q_dim(), m.cg.q_dim());
        bool all_qkv_shared = true;
        bool all_gu_shared = true;
        for (int64_t l = 0; l < m.n_main; ++l) {
            if (kv_src[(size_t)l] < 0 && !rad::ktq::ktq_shared_suh_of(nm.f("blk.%d.attn_qkv", (int)l)))
                all_qkv_shared = false;
            if (!rad::ktq::ktq_shared_suh_of(nm.f("blk.%d.ffn_gate_up.weight", (int)l)))
                all_gu_shared = false;
        }
        const int max_e_planes = all_qkv_shared ? (all_gu_shared ? 1 : 2) : 3;
        m.aq.name     = nm.f("ktq_aq");
        m.aq.rows     = g.max_tok;
        m.aq.width    = rad::ktq::ktq_aq_row_width({ { g.n_embd, max_e_planes }, { ff_max, 1 }, { qd_max, 1 } });
        m.aq.name_xb  = nm.f("ktq_aq_xb");
        m.aq.rows_xb  = std::min<int64_t>(g.max_tok, KTQI_AQ_XB_ISSUE_ROWS);
        m.aq.width_xb = rad::ktq::ktq_aq_xb_row_width({ { g.n_embd, max_e_planes }, { ff_max, 1 } });
        m.aq.name_f16  = nm.f("ktq_aq_f16");
        m.aq.rows_f16  = std::min<int64_t>(g.max_tok, (int64_t)(KTQI_AQ_MIN_ROWS - 1));
        m.aq.width_f16 = rad::ktq::ktq_aq_f16_row_width({ { g.n_embd, max_e_planes }, { ff_max, 1 }, { qd_max, 1 } });
        m.nt_prep.name  = nm.f("ktq_nt_prep");
        m.nt_prep.rows  = g.max_tok;
        m.nt_prep.width = rad::ktq::ktq_nt_prep_row_width({ { g.n_embd, max_e_planes } });
    }
    if (m.moe) { moew.aq = &m.aq; moew.nt_prep = &m.nt_prep; }

    /* ---- per-layer embeddings (transformers' get_per_layer_inputs / project_per_layer_inputs):
     *   tok = embed_tokens_per_layer[id] * sqrt(n_ple)                      (bf16, sqrt(256) = 16)
     *   ctx = rmsnorm( (e @ W_proj^T) * n_embd^-0.5 ) per (token, layer)   over n_ple, gain w_norm
     *   pli = (ctx + tok) * 2^-0.5
     * `e` is the scaled embedding (after any image rows are scattered in). The projection's scale
     * is folded into the norm's eps, as embgemma2 does: rmsnorm(s x, eps) = rmsnorm(x, eps / s^2),
     * so no bf16 rounding of s x. The table is read a row a token, so the placement puts it in the
     * pinned host pool by default (--embedding-placement ram), off the card.
     *
     * The table may be quantised as the token table may (G4TokTable: embed_tq, embed_ktqi). Then
     * every rank gathers whole rows, so the rows need no all-reduce, and every rank reads the table
     * (the placement finds a table by its readers on each rank). The scale is applied as for the
     * token table, by a fill and a mul; sqrt(n_ple) must be a bf16 value for that to give
     * embed_lookup's bits, which it is for every E-series model (n_ple 256: 16). */
    if (m.n_ple > 0) {
        const int64_t P = g.n_layer * m.n_ple;
        RAD_ARCH_TRY(map_copy(b, nm.f("ple_token_embd.weight"),
                              nm.ckpt("model.language_model.embed_tokens_per_layer.weight")));
        RAD_ARCH_TRY(map_copy(b, nm.f("ple_proj_norm.weight"),
                              nm.ckpt("model.language_model.per_layer_projection_norm.weight")));
        RAD_ARCH_TRY(m.ple.declare(b, nm, g, "ple_token_embd", P));
        m.w_ple_tok = m.ple.w;
        const double ple_scale = std::sqrt((double)m.n_ple);
        if (m.ple.quantised() && gemma4::embed_scale(m.n_ple) != ple_scale) {
            fprintf(stderr, "radiance: gemma4_ktq: ple_token_embd is %s, and its scale sqrt(%lld) "
                            "is not a bf16 value, so the scaled rows would differ from "
                            "embed_lookup's: refused at load\n", m.ple.form(), (long long)m.n_ple);
            return RAD_E_UNSUPPORTED;
        }
        m.w_ple_norm = decl_w(b, nm.f("ple_proj_norm.weight"), RAD_BF16, {m.n_ple},
                              RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
        m.b_ple     = decl_b(b, nm.f("ple_in"),  g.act_dtype, {g.max_tok, P});
        m.b_ple_tok = decl_b(b, nm.f("ple_tok"), g.act_dtype, {g.max_tok, P});
        m.b_pg      = decl_b(b, nm.f("ple_gate"), g.act_dtype, {g.max_tok, m.n_ple});
        if (!m.w_ple_tok || !m.w_ple_norm || !m.b_ple || !m.b_ple_tok || !m.b_pg) return RAD_E_INVAL;
        if (m.ple.quantised()) {
            m.op_ple_tok = m.ple.gather(b, g, g.max_tok, m.b_ple_tok, nm.f("ple_tok_host"),
                                        &m.b_ple_host, &m.op_ple_copy);
            RAD_ARCH_TRY(m.ple_esc.declare(b, nm, "ple_scale", g, g.max_tok, m.b_ple_tok, P,
                                           ple_scale));
        } else {
            m.op_ple_tok = rw(b, RAD_OP(b, "embed_lookup",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", P),
                                         RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                         RAD_INT("vocab_offset", g.vocab_off),
                                         RAD_F64("mult", ple_scale)),
                              RAD_WEIGHTS(m.w_ple_tok)),
                             {}, {m.b_ple_tok});
        }
        if (!m.op_ple_tok) return RAD_E_INVAL;
        /* A rank's lookup writes zeros for ids outside its vocabulary slice; the all-reduce makes
         * every row whole. A quantised table's gather writes whole rows on every rank. */
        if (g.world > 1 && !m.ple.quantised()) {
            m.op_ple_ar = rw(b, RAD_OP(b, "all_reduce",
                                 RAD_PARAMS(RAD_INT("world_size", g.world),
                                            RAD_RANGE("numel", P, g.max_tok * P),
                                            RAD_STR("dtype", g.dtype), RAD_INT("exact", 1)),
                                 RAD_NOWEIGHTS),
                             {m.b_ple_tok}, {m.b_ple_tok});
            if (!m.op_ple_ar) return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(m.ln_ple_proj.declare(b, nm, g, nm.f("ple_model_proj"),
                                           { nm.ckpt("model.language_model.per_layer_model_projection.weight") },
                                           P, g.n_embd, RAD_SHARD_NONE, grp_model(), m.b_x, m.b_ple,
                                           {}, nullptr, /*defer_ktq_proj=*/true));
        if (m.ln_ple_proj.ktq) {
            RAD_ARCH_TRY(m.aq_ple_proj.declare(b, g.max_tok, g.n_embd, "none", 0.0, 0.0,
                                               g.act_dtype, { &m.ln_ple_proj.xw }, &m.aq,
                                               m.b_x, 0, 0, 0, /*allow_xb=*/false));
        }
        RAD_ARCH_TRY(m.ln_ple_proj.finalize_ktq_proj(b, g, m.b_x, m.b_ple,
                                                     m.aq_ple_proj.any() ? &m.aq_ple_proj : nullptr, 0));
        m.op_ple_norm = rw(b, RAD_OP(b, "rmsnorm",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_layer), RAD_INT("n", m.n_ple),
                                      RAD_F64("eps", (double)g.eps * (double)g.n_embd),
                                      RAD_F64("wadd", 0.0), RAD_STR("dtype", g.dtype)),
                           RAD_WEIGHTS(m.w_ple_norm)),
                          {m.b_ple}, {m.b_ple});
        m.op_ple_add = rw(b, RAD_OP(b, "add",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", P),
                                     RAD_STR("dtype", g.dtype), RAD_F64("div", std::sqrt(2.0))),
                          RAD_NOWEIGHTS),
                         {m.b_ple, m.b_ple_tok}, {m.b_ple});
        if (!m.op_ple_tok || !m.op_ple_norm || !m.op_ple_add) return RAD_E_INVAL;
        if (m.op_mm) {
            const int pad = (int)meta_text_geti(meta, "pad_token_id", 0);
            RAD_ARCH_TRY(map_slice(b, nm.f("ple_pad_row.weight"),
                                   nm.ckpt("model.language_model.embed_tokens_per_layer.weight"), pad));
            m.w_ple_pad = decl_w(b, nm.f("ple_pad_row.weight"), RAD_BF16, {P}, RAD_ACCESS_PER_TOKEN,
                                 RAD_SHARD_NONE, grp_model());
            m.b_ple_pad = decl_b(b, nm.f("ple_pad"), g.act_dtype, {g.max_tok, P});
            if (!m.w_ple_pad || !m.b_ple_pad) return RAD_E_INVAL;
            m.op_ple_pfill = rw(b, RAD_OP(b, "fill",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", P),
                                               RAD_STR("dtype", g.dtype),
                                               RAD_F64("value", std::sqrt((double)m.n_ple))),
                                    RAD_NOWEIGHTS),
                                {}, {m.b_ple_pad});
            m.op_ple_pmul = rw(b, RAD_OP(b, "mul_weight",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", P),
                                              RAD_STR("dtype", g.dtype), RAD_INT("scalar", 0)),
                                   RAD_WEIGHTS(m.w_ple_pad)),
                               {m.b_ple_pad}, {m.b_ple_pad});
            m.op_ple_pscat = rw(b, RAD_OP(b, "scatter_rows",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", P),
                                               RAD_STR("dtype", "bf16")),
                                    RAD_NOWEIGHTS),
                                {m.b_ple_pad, m.b_ple_tok}, {m.b_ple_tok});
            if (!m.op_ple_pfill || !m.op_ple_pmul || !m.op_ple_pscat) return RAD_E_INVAL;
        }
    }

    /* ---- the layers. */
    const bool has_join_a = m.moe && rad_op_declared(b, "norm_add_norm") != 0;
    const bool has_join_f = m.moe && rad_op_declared(b, "join_add_scale") != 0;
    const bool aq_norm_pre = m.b_proj_on != 0 ||
                             (!rad_op_declared(b, "rmsnorm_quant_i8") &&
                              !rad_op_declared(b, "rmsnorm_quant_i8g"));
    if (m.moe) moew.aq_norm_pre = !has_join_a && aq_norm_pre;
    Gemma4Attn::Wire sw{}; sw.x = m.b_x; sw.h = m.b_h; sw.q = m.b_qs; sw.k = m.b_ks; sw.v = m.b_vs;        sw.attn = m.b_attns; sw.rope_cs = m.op_rope_s ? m.b_rope_s : 0; sw.aq = &m.aq; sw.nt_prep = &m.nt_prep; sw.aq_norm_pre = aq_norm_pre;
    Gemma4Attn::Wire gw{}; gw.x = m.b_x; gw.h = m.b_h; gw.q = m.b_qg; gw.k = m.b_kg; gw.v = m.b_vg;        gw.attn = m.b_atting; gw.rope_cs = m.op_rope_g ? m.b_rope_g : 0; gw.aq = &m.aq; gw.nt_prep = &m.nt_prep; gw.aq_norm_pre = aq_norm_pre;
    Gemma4Mlp::Wire  mw{}; mw.x = m.b_x; mw.h = m.b_h; mw.gu = m.b_gu; mw.ffn = m.b_ffn; mw.aq = &m.aq; mw.nt_prep = &m.nt_prep; mw.aq_norm_pre = aq_norm_pre;

    /* Tree verification for a DFlash2 drafter (RadBuildCtx::draft_tree, which the engine sets
     * from this plugin's probe; rad_drafter_tree): asked of every layer's attention here, before
     * the drafter, and used only if every layer has it. Not where a layer reads another layer's
     * cache (KV sharing, Gemma 4 E2B/E4B): untested there. */
    const bool tree_want = rad_ctx_draft_head(ctx) && m.n_taps > 0 &&
                           dflash_kind(meta) == 2 && kv_shared == 0 && ctx->draft_tree != 0;
    bool tree_all = tree_want;

    /* Pictures read both ways where the model was trained so, on the sliding layers alone: the
     * global layers stay causal (transformers' create_masks_for_vision_model, "Gemma 4 explicitly
     * disables bidirectional attention on global attention layers"; KerasHub's Gemma 4 decoder
     * block and vLLM agree). */
    const char* bidi_cfg = meta_text_gets(meta, "use_bidirectional_attention", "");
    const bool want_bidi = bidi_cfg &&
                           !std::strcmp(bidi_cfg, "vision") && ctx->max_enc_patches > 0 &&
                           (Gemma4Vision::present(meta) || Gemma4UnifiedVision::present(meta));
    m.layers.resize((size_t)m.n_main);
    for (int64_t l = 0; l < m.n_main; ++l) {
        Layer& lay = m.layers[(size_t)l];
        lay.global = (is_global[(size_t)l] == 1);
        lay.attn.want_bidi = want_bidi && !lay.global;
        const ClassGeom&        cgeo = lay.global ? m.cg : m.cs;
        const rad_kvgroup       kg   = lay.global ? m.kv_g : m.kv_s;
        Gemma4Attn::Wire        aw   = lay.global ? gw : sw;
        if (l == 0 || has_join_f) aw.aq_norm_pre = true;
        /* A KV-shared layer is not bound: the group's pages hold only the layers that write. */
        if (kv_src[(size_t)l] < 0) RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, kg));
        lay.attn.tree = tree_want && !ctx->draft_coupling;
        lay.attn.need_kv_only = (l + 1 == m.n_main && !m.moe && m.n_ple == 0);
        RAD_ARCH_TRY(lay.attn.declare(b, nm, g, (int)l, cgeo, kg, aw, pre,
                                      lay.global ? &m.b_qkvg : &m.b_qkvs, kv_src[(size_t)l]));
        if (tree_want && !lay.attn.op_attn_tree) tree_all = false;
        /* The double-wide layers write their own pair of buffers (see b_gu_w). */
        Gemma4Mlp::Wire lw = mw;
        const bool wide = wide_mlp && l >= first_shared;
        if (wide) { lw.gu = m.b_gu_w; lw.ffn = m.b_ffn_w; }
        if (m.moe)
            RAD_ARCH_TRY(lay.moe.declare(b, nm, g, (int)l, moew, pre, m.mg, has_join_a, has_join_f));
        else
            RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, (int)l, lw, pre, wide ? 2 * g.n_ff : g.n_ff));

        /* The per-layer scalar: `cur = cur * scalar`, a [1] bf16 over the residual stream. */
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.layer_scalar", (int)l),
                              nm.ckpt("%s.%lld.layer_scalar", pre, (long long)l)));
        lay.w_scalar = decl_w(b, nm.f("blk.%d.layer_scalar", (int)l), RAD_BF16, {1},
                              RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer((int)l));
        if (!lay.w_scalar) return RAD_E_INVAL;
        if (!has_join_f) {
            lay.op_scale = rw(b, RAD_OP(b, "scale",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                           RAD_STR("dtype", g.dtype)),
                                RAD_WEIGHTS(lay.w_scalar)),
                               {mw.x}, {mw.x});
            if (!lay.op_scale) return RAD_E_INVAL;
        }

        /* The per-layer embedding branch (transformers' Gemma4TextDecoderLayer, after the
         * feed-forward's residual add): gate n_embd -> n_ple, gelu_tanh times this layer's slice of
         * `ple_in`, projection back to n_embd into `h`, its norm, the residual add. The scalar
         * follows it. */
        if (m.n_ple > 0) {
            RAD_ARCH_TRY(lay.ln_pg.declare(b, nm, g, nm.f("blk.%d.ple_gate", (int)l),
                                           { nm.ckpt("%s.%lld.per_layer_input_gate.weight", pre, (long long)l) },
                                           m.n_ple, g.n_embd, RAD_SHARD_NONE, grp_layer((int)l),
                                           m.b_x, m.b_pg, {}, nullptr, /*defer_ktq_proj=*/true));
            if (lay.ln_pg.ktq) {
                RAD_ARCH_TRY(lay.aq_pg.declare(b, g.max_tok, g.n_embd, "none", 0.0, 0.0,
                                               g.act_dtype, { &lay.ln_pg.xw }, &m.aq,
                                               m.b_x, 0, 0, 0, /*allow_xb=*/false));
            }
            RAD_ARCH_TRY(lay.ln_pg.finalize_ktq_proj(b, g, m.b_x, m.b_pg,
                                                     lay.aq_pg.any() ? &lay.aq_pg : nullptr, 0));
            lay.op_ple_act = rw(b, RAD_OP(b, "act_mul",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", m.n_ple),
                                               RAD_STR("act", "gelu_tanh"), RAD_STR("dtype", g.dtype)),
                                    RAD_NOWEIGHTS),
                                {m.b_pg, m.b_ple}, {m.b_pg});
            RAD_ARCH_TRY(lay.ln_pp.declare(b, nm, g, nm.f("blk.%d.ple_proj", (int)l),
                                           { nm.ckpt("%s.%lld.per_layer_projection.weight", pre, (long long)l) },
                                           g.n_embd, m.n_ple, RAD_SHARD_NONE, grp_layer((int)l),
                                           m.b_pg, m.b_h, {}, nullptr, /*defer_ktq_proj=*/true));
            if (lay.ln_pp.ktq) {
                if (!m.aq.buf)
                    m.aq.width = std::max(m.aq.width, rad::ktq::ktq_aq_row_width({ { m.n_ple, 1 } }));
                if (!m.aq.buf_xb)
                    m.aq.width_xb = std::max(m.aq.width_xb, rad::ktq::ktq_aq_xb_row_width({ { m.n_ple, 1 } }));
                if (!m.aq.buf_f16)
                    m.aq.width_f16 = std::max(m.aq.width_f16, rad::ktq::ktq_aq_f16_row_width({ { m.n_ple, 1 } }));
                if (m.aq.width >= ktqi_aq_row_bytes(m.n_ple, 1) &&
                    m.aq.width_f16 >= ktqi_aq_f16_row_elems(m.n_ple, 1)) {
                    RAD_ARCH_TRY(lay.aq_pp.declare(b, g.max_tok, m.n_ple, "none", 0.0, 0.0,
                                                   g.act_dtype, { &lay.ln_pp.xw }, &m.aq,
                                                   m.b_pg, 0, 0, 0, /*allow_xb=*/false));
                }
            }
            RAD_ARCH_TRY(lay.ln_pp.finalize_ktq_proj(b, g, m.b_pg, m.b_h,
                                                     lay.aq_pp.any() ? &lay.aq_pp : nullptr, 0));
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ple_post_norm.weight", (int)l),
                                  nm.ckpt("%s.%lld.post_per_layer_input_norm.weight", pre, (long long)l)));
            lay.w_ple_post = decl_w(b, nm.f("blk.%d.ple_post_norm.weight", (int)l), RAD_BF16, {g.n_embd},
                                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer((int)l));
            lay.op_ple_post = rw(b, RAD_OP(b, "rmsnorm",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                                RAD_STR("dtype", g.dtype)),
                                     RAD_WEIGHTS(lay.w_ple_post)),
                                 {m.b_h}, {m.b_h});
            lay.op_ple_add = rw(b, RAD_OP(b, "add",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                               RAD_STR("dtype", g.dtype)),
                                    RAD_NOWEIGHTS),
                                {m.b_x, m.b_h}, {m.b_x});
            if (!lay.w_ple_post || !lay.op_ple_act || !lay.op_ple_post || !lay.op_ple_add)
                return RAD_E_INVAL;
        }

        /* The tap: a row copy of the layer's output (after the scalar, HF's hidden_states[l + 1])
         * into the column slice the tap owns. It is declared here, in the layer it is issued
         * after, because the buffer planner's liveness is declaration order. Declared after the
         * trunk, `dflash_src` would look born at its end and free to share with what every layer
         * writes: the drafts would fail while the reply stays fluent. */
        RAD_ARCH_TRY(lay.proj.declare(b, nm.f("blk.%lld.proj", (long long)l), g, l, ctx->cvec,
                                      m.b_proj_on, m.b_x, 1, 0, b_row_gates));
        for (int t = 0; t < m.n_taps; ++t)
            if (m.tap_layer[t] == (int)l && !lay.op_tap) {
                lay.op_tap = rw(b, RAD_OP(b, "cast",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                               RAD_STR("from", g.dtype), RAD_STR("to", g.dtype)),
                                    RAD_NOWEIGHTS),
                                {m.b_x}, {m.b_dfsrc});
                if (!lay.op_tap) return RAD_E_INVAL;
            }
    }
    if (m.moe) {
        if (m.aq.buf)      RAD_ARCH_TRY(rad_buf_concurrent(b, m.aq.buf));
        if (m.aq.buf_xb)   RAD_ARCH_TRY(rad_buf_concurrent(b, m.aq.buf_xb));
        if (m.aq.buf_f16)  RAD_ARCH_TRY(rad_buf_concurrent(b, m.aq.buf_f16));
        if (m.nt_prep.buf) RAD_ARCH_TRY(rad_buf_concurrent(b, m.nt_prep.buf));
    }

    /* ---- Stock MoE norm_add_norm and join_add_scale fusions (arch/gemma4 parity). */
    if (m.moe && (has_join_a || has_join_f) && m.n_main > 0) {
        auto f32_view = [&](const char* vname, const char* sname, int gl) {
            return decl_view(b, vname, sname, nullptr, RAD_F32, {g.n_embd},
                             RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(gl));
        };
        for (int64_t l = 0; l < m.n_main; ++l) {
            Layer& lay = m.layers[(size_t)l];
            const int li = (int)l;
            if (has_join_a) {
                lay.w_apost_f32 = f32_view(nm.f("blk.%d.attn_post_norm.f32", li),
                                           nm.f("blk.%d.attn_post_norm.weight", li), li);
                lay.w_fnorm_f32 = f32_view(nm.f("blk.%d.ffn_norm.f32", li),
                                           nm.f("blk.%d.ffn_norm.weight", li), li);
                if (!lay.w_apost_f32 || !lay.w_fnorm_f32) return RAD_E_INVAL;
                lay.op_join_a = rw(b, RAD_OP(b, "norm_add_norm",
                                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                   RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype)),
                                        RAD_WEIGHTS(lay.w_apost_f32, lay.w_fnorm_f32)),
                                   {m.b_h, m.b_x}, {m.b_x, m.b_h});
                if (!lay.op_join_a) return RAD_E_INVAL;
            }
            if (has_join_f) {
                if (!m.b_proj_on && l > 0) {
                    lay.w_anorm_f32 = f32_view(nm.f("blk.%d.attn_norm.f32", li),
                                               nm.f("blk.%d.attn_norm.weight", li), li);
                    if (!lay.w_anorm_f32) return RAD_E_INVAL;
                }
                lay.w_fpost1_f32 = f32_view(nm.f("blk.%d.ffn_post_norm1.f32", li),
                                            nm.f("blk.%d.ffn_post_norm1.weight", li), li);
                lay.w_fpost2_f32 = f32_view(nm.f("blk.%d.ffn_post_norm2.f32", li),
                                            nm.f("blk.%d.ffn_post_norm2.weight", li), li);
                lay.w_fpost_f32  = f32_view(nm.f("blk.%d.ffn_post_norm.f32", li),
                                            nm.f("blk.%d.ffn_post_norm.weight", li), li);
                if (!lay.w_fpost1_f32 || !lay.w_fpost2_f32 || !lay.w_fpost_f32) return RAD_E_INVAL;
            }
        }
        if (has_join_f) {
            if (!m.b_proj_on) {
                const int last_gl = (int)(m.n_main - 1);
                m.w_out_f32 = f32_view(nm.f("output_norm.f32"), nm.f("output_norm.weight"), last_gl);
                if (!m.w_out_f32) return RAD_E_INVAL;
            }
            for (int64_t l = 0; l < m.n_main; ++l) {
                Layer& lay = m.layers[(size_t)l];
                const bool last = (l + 1 == m.n_main);
                const bool can_f9 = !m.b_proj_on;
                const bool need_f7 = !can_f9 || (!last && (m.layers[(size_t)(l + 1)].attn.aq_qkv.op != 0 ||
                                                           m.layers[(size_t)(l + 1)].attn.prep_qkv.op != 0));
                if (need_f7) {
                    lay.op_join_f7 = rw(b, RAD_OP(b, "join_add_scale",
                                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                       RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype)),
                                            RAD_WEIGHTS(lay.w_fpost1_f32, lay.w_fpost2_f32,
                                                        lay.w_fpost_f32, lay.w_scalar)),
                                       {m.b_ff2, m.b_x}, {m.b_x});
                    if (!lay.op_join_f7) return RAD_E_INVAL;
                }
                if (can_f9) {
                    lay.w_next_f32 = !last ? m.layers[(size_t)(l + 1)].w_anorm_f32 : m.w_out_f32;
                    if (!lay.w_next_f32) return RAD_E_INVAL;
                    lay.op_join_f9 = rw(b, RAD_OP(b, "join_add_scale",
                                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                       RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype)),
                                            RAD_WEIGHTS(lay.w_fpost1_f32, lay.w_fpost2_f32,
                                                        lay.w_fpost_f32, lay.w_scalar, lay.w_next_f32)),
                                       {m.b_ff2, m.b_x}, {m.b_x, m.b_h});
                    if (!lay.op_join_f9) return RAD_E_INVAL;
                }
            }
        }
    }

    /* ---- the junctions, declared once every layer exists (j_ma reads the next layer's gain).
     * Used only when all resolved and every linear a junction feeds reads its int8 pair (q, k and
     * v through q's, and gate_up), at either grid: a junction writes that pair, not the bf16 norm
     * output (an a4 linear's decode band aside), so a bf16 k or v beside an int8 q would read a
     * stale buffer. Otherwise the blocks keep their own norms, quantisers, post-norms and adds. */
    if (m.n_main > 0) {
        const bool ple_active = m.n_ple > 0;
        /* Disable junctions when control vectors are active: a junction folds the next block's
         * norm and quantiser into the residual close, bypassing HcProject. On TP1 MoE with both
         * norm_add_norm and join_add_scale served, G4Junction is unneeded (saving junction.q8/s8),
         * while TP2/TP4 MoE keeps j_am for ar_rmsnorm_quant_i8 decode folding. */
        bool ok = !m.b_proj_on && !(m.moe && has_join_a && has_join_f && g.world == 1);
        for (const Layer& lay : m.layers) {
            ok = ok && lay.attn.reads_pair() &&
                 (m.moe ? (lay.moe.ln_gu.pair() || lay.moe.ln_gu.ktq || lay.moe.ln_gu.i8h)
                        : (lay.mlp.ln_gu.pair() || lay.mlp.ln_gu.ktq || lay.mlp.ln_gu.i8h));
        }
        /* One scratch pair for every junction into a KTQ or rotated int8 linear: the codes are written and
         * never read, so one buffer of the junction's shape serves them all. It is persistent,
         * not transient: liveness runs over the declared op list, where the junctions come after
         * every layer, but a step issues them between the layers. A transient pair could then
         * share bytes with a buffer the layers read across the step (the per-layer embeddings'
         * `ple_in`, written once and read by every layer) and overwrite it. Its cost is the
         * pair's size once, max_tok x n_embd bytes and the scales. */
        rad_buf jq8 = 0, js8 = 0;
        bool any_ktq = false;
        for (const Layer& lay : m.layers) {
            any_ktq = any_ktq || lay.attn.ln_in().ktq || lay.attn.ln_in().i8h ||
                       (m.moe ? (lay.moe.ln_gu.ktq || lay.moe.ln_gu.i8h)
                              : (lay.mlp.ln_gu.ktq || lay.mlp.ln_gu.i8h));
        }
        if (ok && any_ktq) {
            jq8 = decl_b(b, nm.f("junction.q8"), RAD_I8,  { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
            js8 = decl_b(b, nm.f("junction.s8"), RAD_F32, { g.max_tok, 1 }, RAD_BUF_PERSIST);
            ok = jq8 && js8;
        }
        if (ok) {
            /* KTQ layer 0 skips m.j0 so attn_norm / aq_qkv runs directly on m.b_x.
             * i8h layer 0 declares optional rmsnorm_had_quant_i8g via m.j0 (skips if absent). */
            if (!m.layers[0].attn.ln_in().ktq) {
                const bool i8_entry = m.layers[0].attn.ln_in().i8h;
                RAD_ARCH_TRY(m.j0.declare(b, g, m.b_x, 0, m.layers[0].attn.w_norm, 0, 0,
                                          m.layers[0].attn.ln_in(), false, jq8, js8));
                if (!i8_entry) ok = m.j0.active();
            }
            for (int64_t l = 0; ok && l < m.n_main; ++l) {
                Layer& lay = m.layers[(size_t)l];
                const bool last = (l + 1 == m.n_main);
                /* the split form's residual on every row: before the last layer's feed-forward
                 * (its own reduction, post-norm and add over every row), and where the drafter
                 * taps the stream */
                bool tapped = false;
                for (int t = 0; t < m.n_taps; ++t) tapped = tapped || m.tap_layer[t] == (int)l;
                /* every row also where the per-layer branch or routed MoE follows */
                const G4Linear& into_ffn = m.moe ? lay.moe.ln_gu : lay.mlp.ln_gu;
                const rad_weight w_ffn   = m.moe ? lay.moe.w_norm : lay.mlp.w_norm;
                RAD_ARCH_TRY(lay.j_am.declare(b, g, m.b_h, m.b_x, w_ffn, lay.attn.w_post, 0,
                                              into_ffn, m.moe || last || ple_active,
                                              jq8, js8, true, real_tok));
                ok = lay.j_am.op != 0;
                if (ok && !m.moe && lay.mlp.ln_gu.ktq)
                    lay.j_am.declare_rot(b, g, lay.mlp.aq_gu, lay.mlp.prep_gu, /*need_y=*/false);
                if (ok && !last && !has_join_f) {
                    const Layer& nx = m.layers[(size_t)l + 1];
                    const rad_weight w_ffn_post = m.moe ? lay.moe.w_post : lay.mlp.w_post;
                    /* With per-layer embeddings the junction closes the PLE branch instead of the
                     * feed-forward (whose post-norm and add then run apart): the branch's norm,
                     * its add, the scalar, the next norm and quantiser, in the reference's order. */
                    RAD_ARCH_TRY(lay.j_ma.declare(b, g, m.b_h, m.b_x, nx.attn.w_norm,
                                                  ple_active ? lay.w_ple_post : w_ffn_post,
                                                  lay.w_scalar, nx.attn.ln_in(), tapped, jq8, js8,
                                                  /*allow_ar=*/!m.moe && !ple_active, real_tok));
                    ok = lay.j_ma.op != 0;
                    if (ok && !m.moe && !ple_active && !nx.attn.shared && !nx.attn.fused &&
                        nx.attn.ln_q.ktq && nx.attn.ln_k.ktq &&
                        (!nx.attn.cls.has_v || nx.attn.ln_v.ktq)) {
                        lay.j_ma.declare_rot(b, g, nx.attn.aq_qkv, nx.attn.prep_qkv,
                                             /*need_y=*/false);
                    }
                }
            }
            /* Fuse the last layer's close ([all-reduce,] post-norm, residual add, layer_scalar) with
             * the final output norm into m.b_h for dense, PLE, and fallback MoE KTQ trunks. */
            if (ok && any_ktq && !has_join_f) {
                const Layer& last_l = m.layers.back();
                const rad_weight last_post = ple_active ? last_l.w_ple_post
                                                        : (m.moe ? last_l.moe.w_post : last_l.mlp.w_post);
                RAD_ARCH_TRY(m.j_last.declare_raw(b, g, m.b_h, m.b_x, m.w_out, last_post,
                                                  last_l.w_scalar, /*grp=*/false, jq8, js8, 1,
                                                  m.b_h, g.max_tok, /*full_res=*/true,
                                                  /*allow_ar=*/!m.moe && !ple_active,
                                                  /*pure_bf16=*/true, false, real_tok));
            }
        }
        /* Fuse Gemma 4 sandwich norms directly into ktqi_actq (KTQI_IFACE_VERSION 10):
         * replaces rmsnorm_quant_i8 / norm_add_norm + ktqi_actq(pre="none") at TP1 and non-AR-fused
         * TP2/TP4 steps (prefill, int8_verify, overlap slices, and PLE/MoE j_ma), eliminating
         * dead junction.q8/s8 writes, b_h round-trips, and libgeneric chain breaks. */
        if (!m.b_proj_on && any_ktq && (ok || (m.moe && has_join_a))) {
            for (int64_t l = 0; l < m.n_main; ++l) {
                Layer& lay = m.layers[(size_t)l];
                rad::ktq::KtqAq& gu_aq = m.moe ? lay.moe.aq_gu : lay.mlp.aq_gu;
                rad::ktq::KtqNtPrep& gu_prep = m.moe ? lay.moe.prep_gu : lay.mlp.prep_gu;
                const rad_weight gu_norm = m.moe ? lay.moe.w_norm : lay.mlp.w_norm;
                gu_aq.declare_sandwich(b, &m.aq, m.b_x, m.b_h, gu_norm,
                                       lay.attn.w_post, 0, g.eps, g.wadd);
                gu_prep.declare_sandwich(b, &m.nt_prep, m.b_x, m.b_h, gu_norm,
                                         lay.attn.w_post, 0, g.eps, g.wadd);
                gu_prep.declare_plain(b, m.b_h);
                if (!has_join_f && l + 1 < m.n_main) {
                    Layer& nx = m.layers[(size_t)l + 1];
                    const rad_weight close_post = ple_active ? lay.w_ple_post
                                                             : (m.moe ? lay.moe.w_post : lay.mlp.w_post);
                    nx.attn.aq_qkv.declare_sandwich(b, &m.aq, m.b_x, m.b_h, nx.attn.w_norm,
                                                    close_post, lay.w_scalar, g.eps, g.wadd);
                    nx.attn.prep_qkv.declare_sandwich(
                        b, &m.nt_prep, m.b_x, m.b_h, nx.attn.w_norm, close_post, lay.w_scalar,
                        g.eps, g.wadd, 0.0, nx.attn.prep_qkv.has_non_prep ? m.b_h : 0);
                    nx.attn.prep_qkv.declare_plain(b, m.b_h);
                }
            }
        }
        m.fuse = ok;
        bool ar = ok && (g.world == 2 || g.world == 4);
        int64_t rows = g.max_tok;
        for (int64_t l = 0; ar && l < m.n_main; ++l) {
            const Layer& lay = m.layers[(size_t)l];
            const bool last = (l + 1 == m.n_main);
            ar = lay.j_am.has_ar() &&
                 (m.moe || ple_active || has_join_f || last || lay.j_ma.has_ar());
            if (ar) rows = std::min(rows, lay.j_am.ar_top());
            if (ar && !m.moe && !ple_active && !has_join_f && !last)
                rows = std::min(rows, lay.j_ma.ar_top());
        }
        if (ar && m.j_last.op && !m.moe && !ple_active) {
            ar = m.j_last.has_ar();
            if (ar) rows = std::min(rows, m.j_last.ar_top());
        }
        m.fuse_ar = ar;
        m.ar_rows = ar ? rows : 0;
    }

    /* ---- prefetch beside the reductions (see prefetch_beside): with cached temporal loads enabled
     * on cub decode (KTQI_PLAIN_DEC=1), warming a bounded 8 MiB leading slice of the next cub or
     * non-KTQ GEMM's weight beside each TP decode all_reduce hides P2P latency without evicting KV
     * from the 64 MiB MALL cache, while NT-loaded mad weights continue skipping MALL prefetch unless
     * KTQI_PLAIN_DEC=2 or RADIANCE_KTQ_PREFETCH_MAD=1 opts in (RADIANCE_KTQ_PREFETCH_KB=0 disables). */
    if (g.world > 1 && !ctx->weight_prefetch_off && rad_op_declared(b, "prefetch")) {
        int64_t ktq_pf_kb = 8192;
        if (const char* pfe = std::getenv("RADIANCE_KTQ_PREFETCH_KB")) {
            char* end = nullptr;
            const long v = std::strtol(pfe, &end, 10);
            if (end != pfe && *end == '\0' && v >= 0 && v <= 65536) ktq_pf_kb = (int64_t)v;
        }
        const int64_t ktq_pf_cap = ktq_pf_kb << 10;
        const char* pde = std::getenv("KTQI_PLAIN_DEC");
        const int pmode = (pde && *pde) ? std::atoi(pde) : 0;
        const char* pfc = std::getenv("RADIANCE_KTQ_PREFETCH_CUB");
        const char* pfk = std::getenv("RADIANCE_KTQ_PREFETCH_KTQ");
        const char* pfm = std::getenv("RADIANCE_KTQ_PREFETCH_MAD");
        const bool force_ktq = pfk && (std::strcmp(pfk, "1") == 0 || std::strcmp(pfk, "on") == 0);
        const bool plain_cub = ktq_pf_cap > 0 &&
                               (pmode > 0 || force_ktq ||
                                (pfc && (std::strcmp(pfc, "1") == 0 || std::strcmp(pfc, "on") == 0)));
        const bool plain_mad = ktq_pf_cap > 0 &&
                               (pmode >= 2 || force_ktq ||
                                (pfm && (std::strcmp(pfm, "1") == 0 || std::strcmp(pfm, "on") == 0)));
        for (int64_t l = 0; l < m.n_main; ++l) {
            Layer& lay = m.layers[(size_t)l];
            const G4Linear& gu = m.moe ? lay.moe.ln_gu : lay.mlp.ln_gu;
            const int64_t gu_b = gu.pf_bytes(ktq_pf_cap, gemma4::kPrefetchBytes);
            if (gu.pf_cached(plain_cub, plain_mad) && gu_b >= 16) {
                lay.attn.pf_w  = gu.pf_weight();
                lay.attn.op_pf = decl_prefetch(b, lay.attn.pf_w, gu_b);
            }
            /* after the last layer the lm_head is the next weight streamed */
            rad_weight pf_next_w = 0;
            int64_t pf_next_b = 0;
            if (l + 1 < m.n_main) {
                const Gemma4Attn& nx = m.layers[(size_t)l + 1].attn;
                const G4Linear& nxl = nx.fused ? nx.ln_qkv : nx.ln_q;
                if (nxl.pf_cached(plain_cub, plain_mad)) {
                    pf_next_w = nxl.pf_weight();
                    pf_next_b = nxl.pf_bytes(ktq_pf_cap, gemma4::kPrefetchBytes);
                }
            } else if (!m.wt_lm.is_ktq) {
                pf_next_w = m.w_lm;
                pf_next_b = gemma4::kPrefetchBytes;
            } else if (m.wt_lm.is_ktqi &&
                       (m.wt_lm.codebook == KTQI_CB_CUB ? plain_cub : plain_mad)) {
                pf_next_w = m.wt_lm.w_codes;
                pf_next_b = std::min<int64_t>(m.wt_lm.codes_bytes, ktq_pf_cap);
            }
            if (pf_next_w && pf_next_b >= 16) {
                if (m.moe) {
                    lay.moe.pf_w  = pf_next_w;
                    lay.moe.op_pf = decl_prefetch(b, lay.moe.pf_w, pf_next_b);
                } else {
                    lay.mlp.pf_w  = pf_next_w;
                    lay.mlp.op_pf = decl_prefetch(b, lay.mlp.pf_w, pf_next_b);
                }
            }
            const G4Linear& dn = m.moe ? lay.moe.ln_down : lay.mlp.ln_down;
            if (!dn.ktq) {
                lay.attn.pfd_w  = dn.pf_weight();
                lay.attn.op_pfd = decl_prefetch(b, lay.attn.pfd_w, gemma4::kPrefetchDownBytes);
            }
        }
    }

    /* ---- the prefill overlap (trunk_overlap). On exact wire, PCIe DMA all-reduce runs with low
     * CU usage and overlaps compute cleanly. On lossy (wht6 / ti8) wire, 8-CU FWHT + 6-bit
     * quantization stretches each 2048-row AR to ~562 us (vs 94 us on 64 CUs) and doubles GEMM /
     * attention launches per 4096-token chunk, so dense lossy wire defaults to overlap=0 unless
     * RADIANCE_G4_WHT6_OVERLAP=1/on/true opts in; routed MoE overlap requires exact wire and
     * fused norm_add_norm + join_add_scale so each slice's 2-arm reduction hides on lane 1. */
    auto g4_wht6_overlap_on = []() {
        const char* env = std::getenv("RADIANCE_G4_WHT6_OVERLAP");
        if (!env || !*env) return false;
        return std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0 ||
               std::strcmp(env, "true") == 0;
    };
    const int64_t real_mg_rows = std::min<int64_t>(real_tok, 2048);
    const bool wht6_ov_allow = m.moe ? g.wire_exact : (g.wire_exact || g4_wht6_overlap_on());
    if (m.moe) {
        m.overlap = g.world > 1 && g.wire_exact && !m.b_proj_on && has_join_a && has_join_f &&
                    m.n_ple == 0 && real_tok >= 2 * real_mg_rows && real_mg_rows >= kOverlapRows;
        for (const Layer& lay : m.layers) {
            m.overlap = m.overlap && lay.attn.op_ar && lay.moe.op_ar && lay.op_join_a &&
                        (lay.op_join_f7 || lay.op_join_f9);
        }
    } else {
        m.overlap = g.world > 1 && wht6_ov_allow && m.fuse &&
                    m.n_ple == 0 && real_tok >= 2 * kOverlapRows;
        for (const Layer& lay : m.layers) {
            m.overlap = m.overlap && lay.attn.op_ar && lay.mlp.op_ar;
        }
    }
    /* The reductions the overlap runs on lane 1 are their own ops at `overlap` 1. Under lossy
     * wires (wht6/ti8), declare them optional so a backend without lane-1 compressed all_reduce
     * falls back cleanly to non-overlapping prefill. */
    bool lane_ar_ok = true;
    if (m.overlap) {
        const int64_t ov_rows_lo = m.moe ? real_mg_rows : kOverlapRows;
        const int64_t ov_rows_hi = std::max(real_tok, g.max_tok);
        auto lane_ar = [&](rad_buf buf, int64_t mult) {
            const RadParam lp[] = { RAD_INT("world_size", g.world),
                                    RAD_RANGE("numel", mult * ov_rows_lo * g.n_embd,
                                              mult * ov_rows_hi * g.n_embd),
                                    RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                                    RAD_INT("min_bytes", g.wire_min_bytes),
                                    RAD_INT("overlap", 1) };
            const rad_op o = g.wire_exact
                ? rad_decl_op(b, "all_reduce", lp, (int)(sizeof lp / sizeof lp[0]), nullptr, 0)
                : rad_decl_op_optional(b, "all_reduce", lp, (int)(sizeof lp / sizeof lp[0]),
                                       nullptr, 0);
            if (!o || !rad_op_resolved(b, o)) return (rad_op)0;
            return rw(b, o, {buf}, {buf});
        };
        for (Layer& lay : m.layers) {
            lay.op_ar_att_ov = lane_ar(m.b_h, 1);
            lay.op_ar_ff_ov  = lane_ar(m.moe ? m.b_ff2 : m.b_h, m.moe ? 2 : 1);
            if (!lay.op_ar_att_ov || !lay.op_ar_ff_ov) lane_ar_ok = false;
        }
        if (!lane_ar_ok) {
            for (Layer& lay : m.layers) lay.op_ar_att_ov = lay.op_ar_ff_ov = 0;
            m.overlap = false;
        }
    }
    if (m.overlap) RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_h));
    /* ...and with attention per slice. Run whole between the slices, a layer's attention leaves
     * slice A's attention-side reduction only slice B's o_proj to hide behind, and slice B's
     * feed-forward reduction only slice A's junction and q|k|v. Per slice (A's projection,
     * prologue, attention and o_proj, then B's), each of the four reductions sits beside a whole
     * block: on 4x R9700 the exact two-shot of a 1024-row slice takes ~1.05 ms alone and ~1.4x
     * that beside card-filling compute, so the reductions want whole blocks to hide behind. Slice
     * A's attention reads its context end from kv_len_trim, one a KV group. A one-sequence step
     * only (the slices' rows are then one sequence's), with the one-launch prologue and no
     * multi-component rotary. A slice's attention rows see exactly the keys they see in the whole
     * step, so the output is the whole attention's byte for byte. */
    if (m.overlap) {
        bool ok = !g.rope_mc && rad_op_declared(b, "kv_len_trim");
        for (const Layer& lay : m.layers) ok = ok && lay.attn.slicable();
        for (const Layer& lay : m.layers) {
            if (!ok) break;
            int i = 0;
            while (i < m.n_trim && m.trim[i].kv != lay.attn.kv) ++i;
            if (i < m.n_trim) continue;
            if (m.n_trim == 2) { ok = false; break; }
            SliceTrim& t = m.trim[m.n_trim];
            t.kv = lay.attn.kv;
            t.used = decl_b(b, nm.f("slice_used_%d", m.n_trim), RAD_I32, {g.max_seqs});
            ok = t.used && rad_buf_concurrent(b, t.used) == RAD_OK;
            t.op = ok ? rw(b, RAD_OP(b, "kv_len_trim",
                                RAD_PARAMS(RAD_RANGE("trim", 1, g.max_tok),
                                           RAD_INT("max_seqs", g.max_seqs)),
                                RAD_NOWEIGHTS),
                           {}, {t.used})
                      : 0;
            ok = ok && t.op;
            ++m.n_trim;
        }
        m.slice_attn = ok && m.n_trim > 0;
    }

    /* ---- the tail: final norm, the sampled rows, the lm_head, and the soft-cap. */
    {
        m.op_final = rw(b, RAD_OP(b, "rmsnorm",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                     RAD_F64("eps", g.eps), RAD_F64("wadd", final_wadd), RAD_STR("dtype", g.dtype)),
                          RAD_WEIGHTS(m.w_out)),
                         {m.b_x}, {m.b_h});
        m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
                          RAD_NOWEIGHTS),
                         {m.b_h}, {m.b_hout});
        bool cap_fused = false;
        if (m.wt_lm.is_ktq) {
            if (softcap > 0.0 && m.wt_lm.is_ktqi) {
                m.op_logits = rad::ktq::decl_ktq_proj(b, g.max_logit_rows, m.head_vocab, g.n_embd,
                                                      g.dtype, m.wt_lm, m.b_hout, m.b_logits,
                                                      nullptr, 0, nullptr, softcap);
                if (m.op_logits && rad_op_resolved(b, m.op_logits)) {
                    cap_fused = true;
                } else {
                    m.op_logits = 0;
                }
            }
            if (!m.op_logits)
                m.op_logits = rad::ktq::decl_ktq_proj(b, g.max_logit_rows, m.head_vocab, g.n_embd,
                                                      g.dtype, m.wt_lm, m.b_hout, m.b_logits);
            if (m.wt_lm.replicated && m.wt_lm.r16 && g.world > 1 &&
                rad_op_declared(b, "all_gather")) {
                const int64_t V = g.n_vocab_all, Vr = V / g.world;
                if (V % (128 * g.world) == 0 && (Vr / 8) % 4 == 0) {
                    const int64_t srows = std::min<int64_t>(g.max_logit_rows, KTQI_SPAN_MAX_ROWS);
                    m.b_logits_span = decl_b(b, nm.f("logits_span"), RAD_F32, {srows, Vr});
                    if (!m.b_logits_span) return RAD_E_INVAL;
                    m.op_logits_span = rad::ktq::decl_ktq_proj_span(b, srows, Vr, g.n_embd, m.wt_lm,
                                                                    g.rank * Vr, V, m.b_hout,
                                                                    m.b_logits_span,
                                                                    cap_fused ? softcap : 0.0);
                    m.op_logits_gather = rw(b, RAD_OP(b, "all_gather",
                                                      RAD_PARAMS(RAD_INT("world_size", g.world),
                                                                 RAD_RANGE("numel", Vr, srows * Vr),
                                                                 RAD_STR("dtype", "f32"),
                                                                 RAD_INT("row", Vr / 8)),
                                                      RAD_NOWEIGHTS),
                                            {m.b_logits_span}, {m.b_logits});
                    if (m.op_logits_span && m.op_logits_gather &&
                        rad_op_resolved(b, m.op_logits_span) &&
                        rad_op_resolved(b, m.op_logits_gather)) {
                        m.head_span_rows = srows;
                    } else {
                        m.op_logits_span = m.op_logits_gather = 0;
                    }
                }
            }
        } else {
            m.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                         RAD_INT("n_vocab", g.n_vocab),
                                         RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", g.dtype)),
                              RAD_WEIGHTS(m.w_lm)),
                             {m.b_hout}, {m.b_logits});
        }
        m.head_softcap_fused = cap_fused;
        if (softcap > 0.0 && !m.head_softcap_fused) {
            if (rad_op_declared(b, "logit_softcap")) {
                m.op_cap = RAD_OP_OPT(b, "logit_softcap",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", m.head_vocab),
                                             RAD_F64("cap", softcap), RAD_STR("dtype", "f32")),
                                  RAD_NOWEIGHTS);
            }
            if (m.op_cap && rad_op_resolved(b, m.op_cap)) {
                m.op_cap = rw(b, m.op_cap, {m.b_logits}, {m.b_logits});
            } else {
                m.op_cap = 0;
                rad_note(b, "warning: no kernel serves `logit_softcap` (load libr4d or libavx), so "
                            "the logits skip %g * tanh(x / %g): greedy output is unchanged, sampled "
                            "output draws from a sharper distribution", softcap, softcap);
            }
        }
        if (!m.op_final || !m.op_gather || !m.op_logits) return RAD_E_INVAL;

        /* ---- FV-A3 last-layer output-rows-only prefill elision (dense non-PLE trunks). */
        if (!m.moe && m.n_ple == 0 && !m.layers.empty()) {
            const Layer& last_l = m.layers.back();
            const int last = (int)m.layers.size() - 1;
            bool tapped = false;
            for (int t = 0; t < m.n_taps; ++t) tapped = tapped || m.tap_layer[t] == last;
            if (!tapped && !last_l.proj.steered()) {
                m.fv_kv_only = last_l.attn.shared || last_l.attn.fused || last_l.attn.op_kv != 0;
                const int64_t R = g.max_logit_rows;
                const int64_t qd = last_l.attn.cls.q_dim();
                m.b_fv_x    = decl_b(b, nm.f("fv_x"),    g.act_dtype, {R, g.n_embd});
                m.b_fv_attn = decl_b(b, nm.f("fv_attn"), g.act_dtype, {R, qd});
                if (!m.b_fv_x || !m.b_fv_attn) return RAD_E_INVAL;
                auto fv_gather = [&](int64_t n, rad_buf src, rad_buf dst) {
                    return rw(b, RAD_OP(b, "gather_rows",
                                    RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", n),
                                               RAD_STR("dtype", g.dtype)),
                                    RAD_NOWEIGHTS),
                              {src}, {dst});
                };
                auto fv_copy = [&](int64_t n, rad_buf src, rad_buf dst) {
                    return rw(b, RAD_OP(b, "cast",
                                    RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", n),
                                               RAD_STR("from", g.dtype), RAD_STR("to", g.dtype)),
                                    RAD_NOWEIGHTS),
                              {src}, {dst});
                };
                m.op_fv_gx = fv_gather(g.n_embd, m.b_x, m.b_fv_x);
                m.op_fv_ga = fv_gather(qd, last_l.attn.w.attn, m.b_fv_attn);
                m.op_fv_cx = fv_copy(g.n_embd, m.b_fv_x, m.b_x);
                m.op_fv_ca = fv_copy(qd, m.b_fv_attn, last_l.attn.w.attn);
                m.op_fv_ch = fv_copy(g.n_embd, m.b_h, m.b_hout);
                if (want_head) {
                    m.op_fv_sh = rw(b, RAD_OP(b, "scatter_rows",
                                        RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", g.n_embd),
                                                   RAD_STR("dtype", g.dtype)),
                                        RAD_NOWEIGHTS),
                                    {m.b_hout, m.b_h}, {m.b_h});
                }
                m.fv_on = m.op_fv_gx && m.op_fv_ga && m.op_fv_cx && m.op_fv_ca && m.op_fv_ch &&
                          rad_op_resolved(b, m.op_fv_gx) && rad_op_resolved(b, m.op_fv_ga) &&
                          rad_op_resolved(b, m.op_fv_cx) && rad_op_resolved(b, m.op_fv_ca) &&
                          rad_op_resolved(b, m.op_fv_ch) &&
                          (!want_head || (m.op_fv_sh && rad_op_resolved(b, m.op_fv_sh)));
            }
        }

        /* ---- the assistant head, when the container carries one (`rad-convert --draft-model`) and
         * the deployment speculates; otherwise its ~0.5 GB of weights stay off the card. */
        if (want_head) {
            if (ctx->draft_coupling) {
                fprintf(stderr, "radiance: gemma4: --draft-coupling on is not supported with the "
                                "assistant head; use a DFlash2 drafter or omit --draft-coupling\n");
                return RAD_E_UNSUPPORTED;
            }
            int last_s = -1, last_f = -1;
            /* the last layer of each class that keeps a cache */
            for (int64_t l = 0; l < m.n_main; ++l)
                if (kv_src[(size_t)l] < 0)
                    (is_global[(size_t)l] ? last_f : last_s) = (int)l;
            RAD_ARCH_TRY(m.head.declare(b, nm, meta, g, m.cs, m.cg, m.kv_s, m.kv_g, last_s, last_f,
                                        m.n_main, m.tok, m.b_h, m.b_logits, m.head_vocab));
            m.have_head = true;

            /* Serial drafter: `max_spec` dependent passes, each embedding the last one's proposal,
             * through the ordinary sampler chain (proposal 0). The head has no cache of its own, so
             * the core stages every pass at the committed position. */
            RadDrafterDecl dd{};
            dd.name           = "mtp";
            dd.kind           = RAD_DRAFT_SERIAL;
            dd.depth          = ctx->max_spec;
            dd.proposal       = 0;
            dd.proposal_pitch = 1;
            dd.mask_token     = -1;
            RAD_ARCH_TRY(rad_declare_drafter(b, &dd));
            RAD_ARCH_TRY(rad_drafter_shared_kv(b, kHeadPosOffset));
        }

        /* ---- or z-lab's DFlash drafter, past the trunk's layers. It is declared last because
         * declaration order is the buffer planner's liveness. It reads the taps the trunk copied into
         * `dflash_src` and the trunk's tied table, as its embedding and, where the container holds no
         * 8-bit copy, as its head. */
        if (tree_want && ctx->draft_coupling)
            rad_note(b, "DFlash2: --draft-coupling samples a chain; the drafter proposes no tree");
        else if (tree_want && !tree_all)
            rad_note(b, "DFlash2 tree: no library serves tree attention for every layer here "
                        "(attn_paged_qrow_tree / attn_paged_tree); the drafter proposes a chain");
        m.tree = tree_all && !ctx->draft_coupling;
        if (m.n_taps > 0 && dflash_kind(meta) == 2) {
            RAD_ARCH_TRY(declare_dflash2(b, meta, ctx, m));
        } else if (m.n_taps > 0) {
            if (ctx->draft_coupling) {
                fprintf(stderr, "radiance: gemma4: --draft-coupling on is not supported with "
                                "DFlash (v1); use a DFlash2 drafter or omit --draft-coupling\n");
                return RAD_E_UNSUPPORTED;
            }
            Dflash1::Trunk t{};
            t.n_taps     = m.n_taps;
            t.escale     = gemma4::embed_scale(g.n_embd);
            t.src        = m.b_dfsrc;
            t.w_tok      = m.w_tok;
            t.tok_src    = nm.ckpt("model.language_model.embed_tokens.weight");
            t.base_layer = (int)m.n_main;
            RAD_ARCH_TRY(Dflash1::declare_drafter(b, meta, ctx, nm, g, t, &m.df, &m.kv_draft));
            m.have_df = true;
        }
    }

    /* ---- the vision tower, its weight groups past the trunk's and the draft model's: the
     * assistant's layers and its exit, or the DFlash drafter's layers. They are counted even when
     * the draft model is not declared, so the groups do not move with max_spec. The audio
     * encoder's groups follow the tower's. */
    m.bidi = want_bidi;
    for (const Layer& lay : m.layers) {
        m.bidi = m.bidi && (lay.global || lay.attn.bidi_ok());
    }
    if (want_bidi && !m.bidi)
        rad_note(b, "pictures are read causally: no kernel attends a run's rows without the "
                    "causal bound");
    {
        int64_t head_groups = 0;
        if (has_assistant(meta))
            head_groups = meta_text_geti(meta, "num_hidden_layers", 0, "draft.") + 1;
        else if (dflash_kind(meta) == 1)
            head_groups = meta_text_geti(meta, "num_hidden_layers", 0, "draft.");
        else if (dflash_kind(meta) == 2) {
            char k[160];
            std::snprintf(k, sizeof k, "%snum_hidden_layers", drafter_layer_prefix(meta));
            head_groups = rad_meta_geti(meta, k, 0);
        }
        m.vis.bidirectional = m.uvis.bidirectional = m.bidi;
        RAD_ARCH_TRY(m.vis.declare(b, meta, ctx, nm, g.n_embd, (int)(m.n_main + head_groups),
                                   "model.", "gemma4_ktq"));
        RAD_ARCH_TRY(m.aud.declare(b, meta, ctx, nm, g.n_embd,
                                   (int)(m.n_main + head_groups) + (int)m.vis.L.size(), "model.",
                                   "gemma4_ktq"));
        RAD_ARCH_TRY(m.uvis.declare(b, meta, ctx, nm, g.n_embd, "gemma4_ktq"));
        RAD_ARCH_TRY(m.uaud.declare(b, meta, ctx, nm, g.n_embd, "gemma4_ktq"));
    }

    rad_note(b, "rank %d/%d: %lld layers (%lld global, %lld sliding), sliding window %lld, "
                "slider %lld heads x %lld, global %lld heads x %lld, %s",
             g.rank, g.world, (long long)g.n_layer, (long long)n_global,
             (long long)(g.n_layer - n_global), (long long)sliding_win,
              (long long)g.n_head, (long long)g.head_dim, (long long)g.n_head, (long long)head_g,
             (m.op_cap || m.head_softcap_fused) ? "soft-capped logits" : "no logit soft-cap");
    if (m.moe)
        rad_note(b, "routed arm: %lld local experts from %lld of %lld, top %lld, %lld wide (KTQ, "
                    "gelu_tanh), the dense arm %lld wide a rank; passes of %lld tokens",
                 (long long)m.mg.n_local, (long long)m.mg.expert_base, (long long)m.mg.n_expert,
                 (long long)m.mg.top_k, (long long)m.mg.n_ffe, (long long)g.n_ff, (long long)m.mg.rows);
    if (kv_shared > 0) {
        int src_s = -1, src_f = -1;
        for (int64_t l = first_shared; l < g.n_layer; ++l)
            (is_global[(size_t)l] ? src_f : src_s) = kv_src[(size_t)l];
        rad_note(b, "KV sharing: layers %lld..%lld keep no cache and read the last earlier layer of "
                    "their class (sliding %d, full %d); %lld of %lld layers hold KV",
                 (long long)first_shared, (long long)(g.n_layer - 1), src_s, src_f,
                 (long long)first_shared, (long long)g.n_layer);
    }
    {
        int64_t n_owned = 0, n_fused = 0, n_row = 0, n_dec = 0, dec_hi = 0, n_ktq_q = 0, n_prep = 0;
        for (const Layer& lay : m.layers) {
            ++n_owned;
            n_fused  += lay.attn.fused ? 1 : 0;
            n_row    += lay.attn.op_attn_row ? 1 : 0;
            n_ktq_q  += lay.attn.ln_q.ktq ? 1 : 0;
            n_prep   += (lay.attn.prep_qkv.op ? 1 : 0) +
                        (m.moe ? (lay.moe.prep_gu.op ? 1 : 0) : (lay.mlp.prep_gu.op ? 1 : 0));
            if (lay.attn.op_attn_dec) { ++n_dec; dec_hi = lay.attn.dec_hi; }
        }
        if (n_fused)
            rad_note(b, "q, k and v as one linear (blk.*.attn_qkv) on %lld of %lld layers; attention "
                        "reads q in the row at every height on %lld, up to %lld query rows a "
                        "sequence on %lld, and copies it out above that or one row",
                     (long long)n_fused, (long long)n_owned, (long long)n_row,
                     (long long)dec_hi, (long long)n_dec);
        else if (n_ktq_q)
            rad_note(b, "q, k and v as separate linears (%lld of %lld KTQ layers share input "
                        "quantisation through ktqi_actq; %lld ktqi_nt_prep site(s))",
                     (long long)n_ktq_q, (long long)n_owned, (long long)n_prep);
        else
            rad_note(b, "q, k and v as three linears (a container converted before attn_qkv, or "
                        "bf16 weights): convert with a recipe naming blk.*.attn_qkv.weight for one");
    }
    if (g.world > 1) {
        if (m.overlap)
            rad_note(b, "prefill overlap: a step of %lld rows or more runs as two slices (%s wire), "
                        "each slice's all-reduces on a second stream beside the other's compute",
                     (long long)(2 * (m.moe ? m.mg.rows : kOverlapRows)),
                     g.wire_exact ? "exact" : "lossy");
        else
            rad_note(b, "prefill overlap: off (%s)",
                     !wht6_ov_allow         ? (m.moe ? "requires exact wire" : "lossy wire; set RADIANCE_G4_WHT6_OVERLAP=1 to enable")
                     : !lane_ar_ok          ? "overlap lane all_reduce unavailable"
                     : (!m.moe && !m.fuse)  ? "the residual junctions are not fused"
                     : (m.moe && !(has_join_a && has_join_f)) ? "MoE join fusions are unavailable"
                     : m.n_ple > 0          ? "the per-layer branch is not split into slices"
                                            : "a step holds fewer than two slices");
    }
    if (m.fuse && (g.world == 2 || g.world == 4)) {
        const bool any_ar_sw = !m.layers.empty() && m.layers[0].j_am.op_ar_sw != 0;
        if (!m.fuse_ar)
            rad_note(b, "residual junctions: the all-reduce in front of each issued apart");
        else if (g.world == 4 && m.layers[0].j_am.op_sp)
            rad_note(b, "residual junctions: the all-reduce in front of each folded in at steps of "
                        "%lld rows or fewer (libr4d's four-rank row: the fold to %lld rows, the "
                        "all-reduce split around the junction from %lld), issued apart above",
                     (long long)m.ar_rows, (long long)kArSpMinRows - 1, (long long)kArSpMinRows);
        else if (g.world == 4)
            rad_note(b, "residual junctions: the all-reduce in front of each folded in at steps of "
                        "%lld rows or fewer (%s), issued apart above",
                     (long long)m.ar_rows,
                     any_ar_sw ? "ar_sandwich_rmsnorm" : "the four-rank one-shot");
        else
            rad_note(b, "residual junctions: the all-reduce in front of each folded in (%s)",
                     any_ar_sw ? "ar_sandwich_rmsnorm" : "ar_rmsnorm_quant_i8");
    }
    if (m.fv_kv_only || m.fv_on)
        rad_note(b, "FV-A3: last layer skips compute on non-output prefill rows (kv_only=%d, sparse_rows=%d)",
                 m.fv_kv_only ? 1 : 0, m.fv_on ? 1 : 0);
    return RAD_OK;
}

/* Host test switch for FV-A3 (plugin-local, never placed in KtqTestPins). */
static bool& fv_test_off() {
    static bool off = false;
    return off;
}

static bool fv_takes_kv(const Model& m, const RadBatch* batch) {
    return m.fv_kv_only && !fv_test_off() && batch->n_out == 0 && batch->n_tok > 0;
}

static bool fv_takes_rows(const Model& m, const RadBatch* batch) {
    if (!m.fv_on || fv_test_off()) return false;
    const int64_t T = batch->n_tok, R = batch->n_out;
    return R > 0 && R < T && R <= m.g.max_logit_rows && batch->out_ids != nullptr;
}

/* ==================================================================== the prefill overlap
 *
 * A prefill step in two slices, each slice's all-reduces on the runtime's second lane (rad_lane)
 * beside the other slice's compute: arch/gemma4's trunk_overlap, on this trunk. A layer reduces
 * T x n_embd twice, after o_proj and after down_proj, both column-sharded; run whole, the
 * reductions and the compute take turns. Cut in two, a slice's reduction runs while the other
 * slice computes:
 *
 *   lane 0  o(A) o(B) . jam(A) arm(A) . jam(B) arm(B) . jma(A) qkv(A) . jma(B) qkv(B) attn o(A) ..
 *   lane 1       ar(A)       ar(B)              ar(A)              ar(B)
 *
 * Attention runs whole (the prologue, the cache write and attn_paged): it reads every row's keys,
 * and its batch bounds describe the whole step. The rest is a row at a time: the projections, the
 * junctions, the feed-forward arm and the reductions.
 *
 * The same kernels give the same bits (core/runtime/ctx.h, the second lane's rule four). Both slices
 * are at least kOverlapRows rows: above the int8 GEMMs' skinny band, whose prefill and tiled
 * kernels take each row's K in order whatever M is; above r4d_act_threads' last width change, so
 * every junction, quantiser and norm folds a row's sum of squares as the whole step's does; and the
 * exact all-reduce folds a word in fp32 in ascending rank order whatever message carries it. On
 * the exact wire only.
 *
 * One buffer carries both reductions: o_proj and down_proj both write `h`, and the junctions read
 * it. So the order below never lets lane 0 write rows of `h` lane 1 is reducing: slice A's arm
 * writes h[A] only after A's attention reduction was waited for, while lane 1 reduces h[B]. Every
 * reduction rides lane 1 behind a join from lane 0, which holds its producer; lane 0 waits for lane
 * 1 before the reduction's consumer; each wait goes in after the lane-0 work that does not need it.
 * The embedding's reduction stays on lane 0, ahead of everything lane 1 is first joined behind, so
 * the collectives keep one order on every rank. At two ranks the junctions here carry no
 * all-reduce (the reduction rode lane 1); a step that runs whole keeps the fused one. */
static int64_t split_at(const Model& m, int64_t T) {
    if (!m.overlap) return 0;
    if (m.moe) {
        if (T < 2 * m.mg.rows) return 0;
        const int64_t P = m.mg.rows;
        return P * ((T + P) / (2 * P));
    }
    if (T < 2 * kOverlapRows) return 0;
    return (T / 2) / 128 * 128;   /* slice A whole 128-row tiles; both slices >= kOverlapRows */
}

static bool trunk_overlap(RadCtx* c, const Model& m, const RadBatch* batch, int64_t cut,
                          bool stop_before_last = false) {
    const int64_t T = batch->n_tok, E = m.g.n_embd;
    const int64_t a0 = 0, an = cut, b0 = cut, bn = T - cut;
    bool lanes_ok = true;
    /* An all-reduce in place over `rows` rows of `buf` from `row`, on lane 1 behind everything
     * lane 0 has issued -- its producer among it. */
    auto reduce = [&](rad_op op, rad_buf buf, int64_t row, int64_t rows) {
        lanes_ok = lanes_ok && rad_lane_join(c, 0, 1) == RAD_OK && rad_lane(c, 1) == RAD_OK;
        RAD_ISSUE_N(c, op, rows * E, brow_slice(buf, row, rows, E), RAD_NONE);
        lanes_ok = rad_lane(c, 0) == RAD_OK && lanes_ok;
    };
    /* Lane 0 behind every reduction issued so far. */
    auto join_back = [&] { lanes_ok = rad_lane_join(c, 1, 0) == RAD_OK && lanes_ok; };
    bool final_done = false;
    /* Rows [r0, r0 + n) of layer li's end, once their feed-forward reduction is in: the junction
     * into the next layer (or join_add_scale on MoE) -- or the last layer's post-norm, add and
     * scalar -- and the drafter's taps of those rows. */
    auto join_ff = [&](size_t li, int64_t r0, int64_t n, bool use_sw,
                       const rad::ktq::KtqNtPrep** prep_next_out = nullptr,
                       bool* norm_done_out = nullptr) -> const rad::ktq::KtqAq* {
        const Layer& y = m.layers[li];
        const rad::ktq::KtqAq* aq_next = nullptr;
        if (prep_next_out) *prep_next_out = nullptr;
        if (norm_done_out) *norm_done_out = false;
        const bool last = (li + 1 == m.layers.size());
        if (m.moe && (y.op_join_f7 || y.op_join_f9)) {
            const bool nx_aq_takes = use_sw && !last &&
                (m.layers[li + 1].attn.aq_qkv.takes(n) ||
                 m.layers[li + 1].attn.prep_qkv.takes(n));
            if (y.op_join_f9 && !nx_aq_takes) {
                RAD_ISSUE_N(c, y.op_join_f9, n, brow_slice(m.b_ff2, 2 * r0, n, E),
                            RAD_W(y.w_fpost1_f32), brow_slice(m.b_ff2, 2 * r0 + n, n, E),
                            RAD_W(y.w_fpost2_f32), RAD_W(y.w_fpost_f32),
                            brow_slice(m.b_x, r0, n, E), RAD_W(y.w_scalar),
                            RAD_W(y.w_next_f32), brow_slice(m.b_h, r0, n, E));
                if (!last) {
                    if (norm_done_out) *norm_done_out = true;
                } else {
                    final_done = true;
                }
            } else {
                RAD_ISSUE_N(c, y.op_join_f7, n, brow_slice(m.b_ff2, 2 * r0, n, E),
                            RAD_W(y.w_fpost1_f32), brow_slice(m.b_ff2, 2 * r0 + n, n, E),
                            RAD_W(y.w_fpost2_f32), RAD_W(y.w_fpost_f32),
                            brow_slice(m.b_x, r0, n, E), RAD_W(y.w_scalar));
                if (nx_aq_takes) {
                    const Layer& nx = m.layers[li + 1];
                    aq_next = nx.attn.aq_qkv.issue_rows(c, r0, n);
                    if (!aq_next && nx.attn.prep_qkv.takes(n)) {
                        const rad::ktq::KtqNtPrep* pn = nx.attn.prep_qkv.issue_rows(c, r0, n);
                        if (prep_next_out) *prep_next_out = pn;
                    }
                }
            }
        } else if (!last) {
            const Layer& nx = m.layers[li + 1];
            if (use_sw && nx.attn.aq_qkv.sandwich_rows_at(n))
                aq_next = nx.attn.aq_qkv.issue_sandwich_rows(c, r0, n);
            else if (use_sw && nx.attn.prep_qkv.sandwich_at(n)) {
                const rad::ktq::KtqNtPrep* pn = nx.attn.prep_qkv.issue_sandwich_rows(c, r0, n);
                if (prep_next_out) *prep_next_out = pn;
            } else
                y.j_ma.step_rows(c, E, r0, n);
        } else if (m.j_last.op) {
            m.j_last.step_rows(c, E, r0, n);
            final_done = true;
        } else {
            y.mlp.tail(c, r0, n);
            RAD_ISSUE_N(c, y.op_scale, n, brow_slice(m.b_x, r0, n, E), RAD_W(y.w_scalar),
                        brow_slice(m.b_x, r0, n, E));
        }
        for (int t = 0; t < m.n_taps && y.op_tap; ++t)
            if (m.tap_layer[t] == (int)li)
                RAD_ISSUE_N(c, y.op_tap, n, brow_slice(m.b_x, r0, n, E),
                            bcol_at(m.b_dfsrc, r0, (int64_t)m.n_taps * E, (int64_t)t * E, E, n));
        return aq_next;
    };
    auto run_ff_slice = [&](const Layer& y, int64_t r0, int64_t n) {
        if (m.moe) {
            const rad::ktq::KtqAq* maq = y.moe.aq_gu.sandwich_rows_at(n)
                                             ? y.moe.aq_gu.issue_sandwich_rows(c, r0, n) : nullptr;
            const rad::ktq::KtqNtPrep* mprep = (!maq && y.moe.prep_gu.sandwich_at(n))
                                                   ? y.moe.prep_gu.issue_sandwich_rows(c, r0, n) : nullptr;
            bool moe_entry = (maq != nullptr || mprep != nullptr);
            bool moe_norm  = false;
            if (!moe_entry && y.op_join_a) {
                RAD_ISSUE_N(c, y.op_join_a, n, brow_slice(m.b_h, r0, n, E),
                            RAD_W(y.w_apost_f32), brow_slice(m.b_x, r0, n, E),
                            RAD_W(y.w_fnorm_f32), brow_slice(m.b_h, r0, n, E));
                moe_norm = true;
            }
            y.moe.arms(c, T, r0, n, moe_entry, maq, moe_norm, false, mprep);
            return;
        }
        const rad::ktq::KtqAq* maq = y.mlp.aq_gu.sandwich_rows_at(n)
                                         ? y.mlp.aq_gu.issue_sandwich_rows(c, r0, n) : nullptr;
        const rad::ktq::KtqNtPrep* mprep = (!maq && y.mlp.prep_gu.sandwich_at(n))
                                               ? y.mlp.prep_gu.issue_sandwich_rows(c, r0, n) : nullptr;
        if (!maq && !mprep) y.j_am.step_rows(c, E, r0, n);
        y.mlp.arm(c, r0, n, maq, false, mprep);
    };

    const bool j0_i8_ready = m.j0.active() ? m.j0.step(c, T) : false;
    const size_t L_all = m.layers.size();
    const size_t L = stop_before_last && L_all > 0 ? L_all - 1 : L_all;
    if (L == 0) return false;
    const rad_buf ff_buf = m.moe ? m.b_ff2 : m.b_h;
    const int64_t ff_mul = m.moe ? 2 : 1;
    if (m.slice_attn && batch->n_seq == 1 && batch->n_bidi == 0) {
        auto used_of = [&](rad_kvgroup kv, bool slice_a) -> RadOperand {
            if (slice_a)
                for (int i = 0; i < m.n_trim; ++i)
                    if (m.trim[i].kv == kv) return brows(m.trim[i].used, 1);
            const RadKVGroupBatch* kvb = kv_batch(batch, kv);
            return praw(kvb ? kvb->seqused : nullptr, RAD_I32, 1);
        };
        for (int i = 0; i < m.n_trim; ++i) {
            const RadKVGroupBatch* kvb = kv_batch(batch, m.trim[i].kv);
            RAD_ISSUE_N(c, m.trim[i].op, bn, praw(kvb ? kvb->seqused : nullptr, RAD_I32, 1),
                        praw(batch->positions ? batch->positions + b0 : nullptr, RAD_I32, bn),
                        brows(m.trim[i].used, 1));
        }
        for (size_t li = 0; li < L; ++li) {
            const Layer& y = m.layers[li];
            const bool attn_i8_ready = (li == 0 && j0_i8_ready);
            const rad_op ar_att = y.op_ar_att_ov ? y.op_ar_att_ov : y.attn.op_ar;
            const rad_op ar_ff  = y.op_ar_ff_ov ? y.op_ar_ff_ov : (m.moe ? y.moe.op_ar : y.mlp.op_ar);
            const rad::ktq::KtqNtPrep* prep_a = nullptr;
            bool norm_done_a = false;
            const rad::ktq::KtqAq* aq_a =
                li > 0 ? join_ff(li - 1, a0, an, true, &prep_a, &norm_done_a) : nullptr;
            const bool attn_entry_a = (aq_a != nullptr || prep_a != nullptr) ||
                                      (!norm_done_a && (!m.moe || li == 0) && (li > 0 || m.j0.active()));
            y.attn.project(c, a0, an, attn_entry_a, aq_a, attn_i8_ready, prep_a, norm_done_a);
            const bool qa = y.attn.attend_rows(c, batch, a0, an, used_of(y.attn.kv, true));
            y.attn.out_proj(c, a0, an, qa);
            if (li > 0) join_back();                 /* the last layer's feed-forward, slice B */
            reduce(ar_att, m.b_h, a0, an);
            const rad::ktq::KtqNtPrep* prep_b = nullptr;
            bool norm_done_b = false;
            const rad::ktq::KtqAq* aq_b =
                li > 0 ? join_ff(li - 1, b0, bn, true, &prep_b, &norm_done_b) : nullptr;
            const bool attn_entry_b = (aq_b != nullptr || prep_b != nullptr) ||
                                      (!norm_done_b && (!m.moe || li == 0) && (li > 0 || m.j0.active()));
            y.attn.project(c, b0, bn, attn_entry_b, aq_b, attn_i8_ready, prep_b, norm_done_b);
            const bool qb = y.attn.attend_rows(c, batch, b0, bn, used_of(y.attn.kv, false));
            y.attn.out_proj(c, b0, bn, qb);
            join_back();                             /* attention, slice A */
            reduce(ar_att, m.b_h, b0, bn);
            run_ff_slice(y, a0, an);
            join_back();                             /* attention, slice B */
            reduce(ar_ff, ff_buf, ff_mul * a0, ff_mul * an);
            run_ff_slice(y, b0, bn);
            join_back();                             /* the feed-forward, slice A */
            reduce(ar_ff, ff_buf, ff_mul * b0, ff_mul * bn);
        }
        join_ff(L - 1, a0, an, false);
        join_back();                                 /* the last feed-forward, slice B */
        join_ff(L - 1, b0, bn, false);
        if (!lanes_ok)
            rad_step_fail(c, "gemma4_ktq: the prefill overlap could not order its second lane "
                             "against the first");
        return final_done;
    }
    for (size_t li = 0; li < L; ++li) {
        const Layer& y = m.layers[li];
        const bool attn_i8_ready = (li == 0 && j0_i8_ready);
        if (li == 0) {
            const bool attn_entry = m.j0.active();
            y.attn.project(c, a0, an, attn_entry, nullptr, attn_i8_ready);
            y.attn.project(c, b0, bn, attn_entry, nullptr, attn_i8_ready);
        } else {
            const rad::ktq::KtqNtPrep* prep_a = nullptr;
            bool norm_done_a = false;
            const rad::ktq::KtqAq* aq_a = join_ff(li - 1, a0, an, true, &prep_a, &norm_done_a);
            const bool attn_entry_a = (aq_a != nullptr || prep_a != nullptr) || (!norm_done_a && !m.moe);
            y.attn.project(c, a0, an, attn_entry_a, aq_a, false, prep_a, norm_done_a);
            join_back();                     /* the last layer's feed-forward, slice B */
            const rad::ktq::KtqNtPrep* prep_b = nullptr;
            bool norm_done_b = false;
            const rad::ktq::KtqAq* aq_b = join_ff(li - 1, b0, bn, true, &prep_b, &norm_done_b);
            const bool attn_entry_b = (aq_b != nullptr || prep_b != nullptr) || (!norm_done_b && !m.moe);
            y.attn.project(c, b0, bn, attn_entry_b, aq_b, false, prep_b, norm_done_b);
        }
        const bool q8 = y.attn.attend(c, batch);
        const rad_op ar_att = y.op_ar_att_ov ? y.op_ar_att_ov : y.attn.op_ar;
        const rad_op ar_ff  = y.op_ar_ff_ov ? y.op_ar_ff_ov : (m.moe ? y.moe.op_ar : y.mlp.op_ar);
        y.attn.out_proj(c, a0, an, q8);
        reduce(ar_att, m.b_h, a0, an);
        y.attn.out_proj(c, b0, bn, q8);
        join_back();                         /* attention, slice A */
        reduce(ar_att, m.b_h, b0, bn);
        run_ff_slice(y, a0, an);
        join_back();                         /* attention, slice B */
        reduce(ar_ff, ff_buf, ff_mul * a0, ff_mul * an);
        run_ff_slice(y, b0, bn);
        join_back();                         /* the feed-forward, slice A */
        reduce(ar_ff, ff_buf, ff_mul * b0, ff_mul * bn);
    }
    join_ff(L - 1, a0, an, false);
    join_back();                             /* the last feed-forward, slice B */
    join_ff(L - 1, b0, bn, false);
    if (!lanes_ok)
        rad_step_fail(c, "gemma4_ktq: the prefill overlap could not order its second lane against "
                         "the first");
    return final_done;
}

static void step(RadCtx* c, const RadBatch* batch) {
    if (!c || !batch) return;
    const int slot = rad_slot(c);
    if (slot < 0 || slot >= MAX_SLOTS) {
        rad_step_fail(c, "gemma4_ktq: slot out of range");
        return;
    }
    Model& m = g_model[slot];

    /* An encoder pass runs only its encoder. */
    if (batch->enc) {
        if (batch->enc == RAD_MM_AUDIO) {
            if (m.uaud.on) m.uaud.step(c, batch);
            else           m.aud.step(c, batch);
        } else if (m.uvis.on) {
            m.uvis.step(c, batch);
        } else {
            m.vis.step(c, batch);
        }
        return;
    }
    /* A draft pass runs only the draft model. The trunk already left its final-normed hidden state
     * in `h`, which the assistant's history pass gathers from, and its taps in `dflash_src`, which
     * the DFlash drafter's context pass reads. */
    if (batch->draft_pass != 0) {
        if (m.have_df) {
            if (batch->draft_pass > 0) m.df.step(c, batch);
            else                       m.df.context(c, batch);
            return;
        }
        if (m.have_df2) {
            if (batch->draft_pass > 0) m.df2.step(c, batch);
            else                       m.df2.context(c, batch);
            return;
        }
        if (!m.have_head) {
            rad_step_fail(c, "the batch asks for a drafter pass and no drafter is declared: the "
                             "container carries no `draft.` assistant or DFlash drafter, or declare "
                             "ran at max_spec 0");
            return;
        }
        m.head.step(c, batch);
        return;
    }
    if (batch->n_tok <= 0) return;
    const int64_t T = batch->n_tok;
    const int64_t E = m.g.n_embd;
    {
        if (!m.tok.quantised()) {
            RAD_ISSUE(c, m.op_embed,
                      praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok),
                      brows(m.b_x, T));
        } else {
            m.tok.issue(c, m.op_embed, batch->token_ids, T, m.b_x, m.b_x_host, m.op_embed_copy);
            if (m.op_embed_zero)
                RAD_ISSUE_N(c, m.op_embed_zero, T, brows(m.b_x, T));
            else
                m.esc.step(c, m.b_x, T);
        }
        /* Before the all-reduce: after it, every rank past 0 would write zeros over its image rows. */
        if (m.op_mm && batch->n_mm_rows > 0)
            RAD_ISSUE_N(c, m.op_mm, batch->n_mm_rows,
                        praw2(batch->mm_embd, RAD_BF16, batch->n_mm_rows, E),
                        praw(batch->mm_rows, RAD_I32, batch->n_mm_rows), brows(m.b_x, T));
        if (m.op_embed_ar)
            RAD_ISSUE_N(c, m.op_embed_ar, T * E, brows(m.b_x, T), RAD_NONE);

        if (m.n_ple > 0) {
            if (m.ple.quantised()) {
                m.ple.issue(c, m.op_ple_tok, batch->token_ids, T, m.b_ple_tok, m.b_ple_host,
                            m.op_ple_copy);
                m.ple_esc.step(c, m.b_ple_tok, T);
            } else {
                RAD_ISSUE(c, m.op_ple_tok, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_ple_tok),
                          brows(m.b_ple_tok, T));
            }
            /* before the pad rows of image positions go in: every rank writes those whole */
            if (m.op_ple_ar)
                RAD_ISSUE_N(c, m.op_ple_ar, T * m.g.n_layer * m.n_ple, brows(m.b_ple_tok, T), RAD_NONE);
            if (m.op_ple_pscat && batch->n_mm_rows > 0) {
                const int64_t nm_rows = batch->n_mm_rows;
                RAD_ISSUE_N(c, m.op_ple_pfill, nm_rows, brows(m.b_ple_pad, nm_rows));
                RAD_ISSUE_N(c, m.op_ple_pmul, nm_rows, brows(m.b_ple_pad, nm_rows), RAD_W(m.w_ple_pad),
                            brows(m.b_ple_pad, nm_rows));
                RAD_ISSUE_N(c, m.op_ple_pscat, nm_rows, brows(m.b_ple_pad, nm_rows),
                            praw(batch->mm_rows, RAD_I32, nm_rows), brows(m.b_ple_tok, T));
            }
            const rad::ktq::KtqAq* ple_aq = m.aq_ple_proj.issue(c, T);
            m.ln_ple_proj.step(c, m.b_x, m.b_ple, T, ple_aq);
            /* [T, n_layer * n_ple] read as [T * n_layer, n_ple]: one norm row per (token, layer). */
            RAD_ISSUE_N(c, m.op_ple_norm, T * m.g.n_layer, brows(m.b_ple, T), RAD_W(m.w_ple_norm),
                        brows(m.b_ple, T));
            RAD_ISSUE(c, m.op_ple_add, brows(m.b_ple, T), brows(m.b_ple_tok, T), brows(m.b_ple, T));
        }
        if (m.op_rope_s)
            RAD_ISSUE_N(c, m.op_rope_s, T, praw(batch->positions, RAD_I32, T), brows(m.b_rope_s, T));
        if (m.op_rope_g)
            RAD_ISSUE_N(c, m.op_rope_g, T, praw(batch->positions, RAD_I32, T), brows(m.b_rope_g, T));
    }
    const int64_t cut = split_at(m, T);
    const bool fv_kv = fv_takes_kv(m, batch);
    const bool fv_rows = !fv_kv && fv_takes_rows(m, batch);
    const bool fv = fv_kv || fv_rows;
    bool j0_i8_ready = false;
    bool final_done = false;
    if (cut > 0) final_done = trunk_overlap(c, m, batch, cut, fv);
    else if (m.fuse && m.j0.active()) j0_i8_ready = m.j0.step(c, T);
    /* the junctions carry the reductions in front of them when the exact wire runs */
    const bool far = m.fuse_ar && T <= m.ar_rows && g4_junc_ar_exact(m.g, T, batch->phase);
    const bool use_jlast = m.fuse && m.j_last.op != 0;
    const int64_t lo = 0;
    const int64_t hi = (int64_t)m.layers.size();
    const int64_t hi_full = (fv && hi > lo) ? hi - 1 : hi;
    const rad::ktq::KtqAq* next_attn_aq = nullptr;
    const rad::ktq::KtqNtPrep* next_attn_prep = nullptr;
    bool next_norm_done = false;
    for (int64_t li = lo; cut == 0 && li < hi_full; ++li) {
        const Layer& l = m.layers[(size_t)li];
        const bool last = (li + 1 == hi);
        const bool li_norm_done = next_norm_done;
        next_norm_done = false;
        const bool attn_entry = !li_norm_done &&
            (next_attn_aq != nullptr || next_attn_prep != nullptr ||
             (m.fuse && ((li == lo && m.j0.active()) ||
                         (li > lo && m.layers[(size_t)(li - 1)].j_ma.active()))));
        const bool attn_i8_ready = (li == lo && j0_i8_ready);
        const bool attn_tail_fused = m.fuse || l.op_join_a != 0;
        const bool attn_ar_fused   = m.fuse && far;
        l.attn.step(c, batch, attn_entry, attn_tail_fused, attn_ar_fused, next_attn_aq,
                    li_norm_done, attn_i8_ready, next_attn_prep);
        next_attn_aq = nullptr;
        next_attn_prep = nullptr;
        const bool ple = m.n_ple > 0;
        const rad::ktq::KtqAq& gu_aq = m.moe ? l.moe.aq_gu : l.mlp.aq_gu;
        const rad::ktq::KtqNtPrep& gu_prep = m.moe ? l.moe.prep_gu : l.mlp.prep_gu;
        const rad::ktq::KtqAq* mlp_aq =
            (attn_tail_fused && !attn_ar_fused && gu_aq.sandwich_at(T))
                ? gu_aq.issue_sandwich(c, T) : nullptr;
        const rad::ktq::KtqNtPrep* mlp_prep =
            (!mlp_aq && attn_tail_fused && !attn_ar_fused && gu_prep.sandwich_at(T))
                ? gu_prep.issue_sandwich(c, T) : nullptr;
        bool moe_entry_done = (mlp_aq != nullptr || mlp_prep != nullptr);
        bool moe_norm_done = false;
        bool mlp_i8_ready = false;
        if (!mlp_aq && !mlp_prep) {
            if (attn_ar_fused) {
                mlp_i8_ready = l.j_am.step(c, T, true,
                                           !m.moe ? &mlp_aq : nullptr,
                                           !m.moe ? &mlp_prep : nullptr);
                moe_entry_done = true;
            } else if (l.op_join_a) {
                RAD_ISSUE(c, l.op_join_a, brows(m.b_h, T), RAD_W(l.w_apost_f32), brows(m.b_x, T),
                          RAD_W(l.w_fnorm_f32), brows(m.b_h, T));
                moe_norm_done = true;
            } else if (m.fuse) {
                mlp_i8_ready = l.j_am.step(c, T, far,
                                           !m.moe ? &mlp_aq : nullptr,
                                           !m.moe ? &mlp_prep : nullptr);
                moe_entry_done = true;
            }
        }
        const bool mlp_tail_fused = m.fuse && !ple && (!last || use_jlast);
        if (m.moe) l.moe.step(c, batch, moe_entry_done, mlp_tail_fused, mlp_aq, moe_norm_done,
                              mlp_i8_ready, mlp_prep);
        else       l.mlp.step(c, batch, moe_entry_done, mlp_tail_fused, far, mlp_aq, mlp_i8_ready,
                              mlp_prep);
        if (ple) {
            const rad::ktq::KtqAq* pg_aq = l.aq_pg.issue(c, T);
            l.ln_pg.step(c, m.b_x, m.b_pg, T, pg_aq);
            RAD_ISSUE(c, l.op_ple_act, brows(m.b_pg, T),
                      bcol(m.b_ple, li * m.n_ple, m.n_ple, T), brows(m.b_pg, T));
            const rad::ktq::KtqAq* pp_aq = l.aq_pp.issue(c, T);
            l.ln_pp.step(c, m.b_pg, m.b_h, T, pp_aq);
            if (!(m.fuse && (!last || use_jlast))) {
                RAD_ISSUE(c, l.op_ple_post, brows(m.b_h, T), RAD_W(l.w_ple_post), brows(m.b_h, T));
                RAD_ISSUE(c, l.op_ple_add, brows(m.b_x, T), brows(m.b_h, T), brows(m.b_x, T));
            }
        }
        if (m.moe && (l.op_join_f7 || l.op_join_f9)) {
            const bool nx_aq_takes = !last &&
                (m.layers[(size_t)(li + 1)].attn.aq_qkv.takes(T) ||
                 m.layers[(size_t)(li + 1)].attn.prep_qkv.takes(T));
            if (l.op_join_f9 && !nx_aq_takes) {
                RAD_ISSUE(c, l.op_join_f9, brows(m.b_ff2, T), RAD_W(l.w_fpost1_f32),
                          brow_slice(m.b_ff2, T, T, E), RAD_W(l.w_fpost2_f32), RAD_W(l.w_fpost_f32),
                          brows(m.b_x, T), RAD_W(l.w_scalar), RAD_W(l.w_next_f32), brows(m.b_h, T));
                if (!last) next_norm_done = true;
                else       final_done = true;
            } else {
                RAD_ISSUE(c, l.op_join_f7, brows(m.b_ff2, T), RAD_W(l.w_fpost1_f32),
                          brow_slice(m.b_ff2, T, T, E), RAD_W(l.w_fpost2_f32), RAD_W(l.w_fpost_f32),
                          brows(m.b_x, T), RAD_W(l.w_scalar));
            }
        } else if (m.fuse && !last) {
            /* [all-reduce,] post-norm, add, layer scalar, next block's norm and quantiser: one op.
             * With per-layer embeddings or routed MoE, the output is already whole on every rank
             * (the feed-forward's reduction ran above): no all-reduce in front. On MoE and PLE,
             * j_ma never folds an all-reduce, so sandwich ktqi_actq replaces j_ma even when far is true. */
            const Layer& nx = m.layers[li + 1];
            if ((!far || m.moe || ple) && nx.attn.aq_qkv.sandwich_at(T))
                next_attn_aq = nx.attn.aq_qkv.issue_sandwich(c, T);
            else if ((!far || m.moe || ple) && nx.attn.prep_qkv.sandwich_at(T))
                next_attn_prep = nx.attn.prep_qkv.issue_sandwich(c, T);
            else
                l.j_ma.step(c, T, far && !ple && !m.moe, &next_attn_aq, &next_attn_prep);
        } else if (last && use_jlast) {
            /* [all-reduce,] last layer post-norm, add, layer scalar, and final output norm into m.b_h. */
            m.j_last.step(c, T, far && !ple && !m.moe);
            final_done = true;
        } else {
            /* The per-layer scalar, `cur = cur * scalar` over the residual stream, applied after
             * the mlp add, as vLLM's `hidden_states = hidden_states * self.layer_scalar`. The
             * checkpoint's values (0.03-0.99) are trained weights that rescale the residual toward
             * O(1). */
            RAD_ISSUE(c, l.op_scale, brows(m.b_x, T), RAD_W(l.w_scalar), brows(m.b_x, T));
        }
        l.proj.step(c, batch, 0, T);
        /* The drafter's taps, once the layer's output is whole. Either way that is after the
         * scalar, since the junction applies it to the stream it writes. */
        for (int t = 0; t < m.n_taps && l.op_tap; ++t)
            if (m.tap_layer[t] == (int)li)
                RAD_ISSUE(c, l.op_tap, brows(m.b_x, T),
                          bcol(m.b_dfsrc, (int64_t)t * E, E, T));
    }

    if (fv && hi > lo) {
        const Layer& l = m.layers[(size_t)(hi - 1)];
        const bool attn_entry = !next_norm_done &&
            (next_attn_aq != nullptr || next_attn_prep != nullptr ||
             (m.fuse && (hi - lo > 1 || m.j0.active())));
        const bool attn_i8_ready = (hi - lo == 1 && j0_i8_ready);
        if (fv_kv) {
            l.attn.store_kv(c, batch, attn_entry, next_attn_aq, attn_i8_ready, next_attn_prep);
            return;
        }
        const int64_t R = batch->n_out;
        l.attn.step_front(c, batch, attn_entry, next_attn_aq, next_norm_done, attn_i8_ready,
                          next_attn_prep, /*allow_q8=*/false);
        RAD_ISSUE_N(c, m.op_fv_gx, R, brows(m.b_x, T), praw(batch->out_ids, RAD_I32, R),
                    brows(m.b_fv_x, R));
        RAD_ISSUE_N(c, m.op_fv_ga, R, brows(l.attn.w.attn, T), praw(batch->out_ids, RAD_I32, R),
                    brows(m.b_fv_attn, R));
        RAD_ISSUE_N(c, m.op_fv_cx, R, brows(m.b_fv_x, R), brows(m.b_x, R));
        RAD_ISSUE_N(c, m.op_fv_ca, R, brows(m.b_fv_attn, R), brows(l.attn.w.attn, R));
        const bool far_r = m.fuse_ar && R <= m.ar_rows && g4_junc_ar_exact(m.g, R, batch->phase);
        l.attn.step_back(c, batch, R, m.fuse, far_r);
        const rad::ktq::KtqAq* mlp_aq_r =
            (m.fuse && !far_r && l.mlp.aq_gu.sandwich_at(R))
                ? l.mlp.aq_gu.issue_sandwich(c, R) : nullptr;
        const rad::ktq::KtqNtPrep* mlp_prep_r =
            (!mlp_aq_r && m.fuse && !far_r && l.mlp.prep_gu.sandwich_at(R))
                ? l.mlp.prep_gu.issue_sandwich(c, R) : nullptr;
        bool mlp_i8_ready_r = false;
        if (m.fuse && !mlp_aq_r && !mlp_prep_r)
            mlp_i8_ready_r = l.j_am.step(c, R, far_r,
                                         !m.moe ? &mlp_aq_r : nullptr,
                                         !m.moe ? &mlp_prep_r : nullptr);
        const bool mlp_tail_fused = m.fuse && use_jlast;
        l.mlp.step_rows(c, batch, R, m.fuse, mlp_tail_fused, far_r, mlp_aq_r, mlp_i8_ready_r,
                        mlp_prep_r);
        if (use_jlast) {
            const bool ple_r = m.n_ple > 0;
            m.j_last.step(c, R, far_r && !ple_r && !m.moe);
        } else {
            RAD_ISSUE_N(c, l.op_scale, R, brows(m.b_x, R), RAD_W(l.w_scalar), brows(m.b_x, R));
            RAD_ISSUE_N(c, m.op_final, R, brows(m.b_x, R), RAD_W(m.w_out), brows(m.b_h, R));
        }
        RAD_ISSUE_N(c, m.op_fv_ch, R, brows(m.b_h, R), brows(m.b_hout, R));
        if (m.have_head)
            RAD_ISSUE_N(c, m.op_fv_sh, R, brows(m.b_hout, R), praw(batch->out_ids, RAD_I32, R),
                        brows(m.b_h, T));
        auto issue_head = [&](int64_t nr) {
            if (m.wt_lm.is_ktq) {
                if (m.op_logits_span && nr <= m.head_span_rows) {
                    const int64_t Vr = m.g.n_vocab_all / m.g.world;
                    rad::ktq::issue_ktq_proj(c, m.op_logits_span, nr, m.wt_lm,
                                             m.b_hout, m.b_logits_span);
                    RAD_ISSUE_N(c, m.op_logits_gather, nr * Vr,
                                brows(m.b_logits_span, nr), brows(m.b_logits, nr));
                } else {
                    rad::ktq::issue_ktq_proj(c, m.op_logits, nr, m.wt_lm,
                                             m.b_hout, m.b_logits);
                }
            } else {
                RAD_ISSUE_N(c, m.op_logits, nr, brows(m.b_hout, nr), RAD_W(m.w_lm),
                            brows(m.b_logits, nr));
            }
            if (m.op_cap) RAD_ISSUE_N(c, m.op_cap, nr, brows(m.b_logits, nr), brows(m.b_logits, nr));
        };
        issue_head(R);
        return;
    }

    if (!use_jlast && !final_done)
        RAD_ISSUE(c, m.op_final,
                  brows(m.b_x, T), RAD_W(m.w_out), brows(m.b_h, T));

    if (batch->n_out > 0) {
        const int64_t nr = batch->n_out;
        RAD_ISSUE_N(c, m.op_gather, nr,
                    brows(m.b_h, T),
                    praw(batch->out_ids, RAD_I32, nr),
                    brows(m.b_hout, nr));
        if (m.wt_lm.is_ktq) {
            if (m.op_logits_span && nr <= m.head_span_rows) {
                const int64_t Vr = m.g.n_vocab_all / m.g.world;
                rad::ktq::issue_ktq_proj(c, m.op_logits_span, nr, m.wt_lm,
                                         m.b_hout, m.b_logits_span);
                RAD_ISSUE_N(c, m.op_logits_gather, nr * Vr,
                            brows(m.b_logits_span, nr), brows(m.b_logits, nr));
            } else {
                rad::ktq::issue_ktq_proj(c, m.op_logits, nr, m.wt_lm,
                                         m.b_hout, m.b_logits);
            }
        } else {
            RAD_ISSUE_N(c, m.op_logits, nr,
                        brows(m.b_hout, nr), RAD_W(m.w_lm),
                        brows(m.b_logits, nr));
        }
        if (m.op_cap)
            RAD_ISSUE_N(c, m.op_cap, nr,
                        brows(m.b_logits, nr),
                        brows(m.b_logits, nr));
    }
}

/* The reply format: the model's, shared with arch/gemma4 (arch/rad_gemma4_chat.h). */
const RadChatFormat* chat_format(const RadModelMeta*) { return gemma4_chat_format(); }

/* The default draft depth for `--num-speculative-tokens auto`. A serial head's depth is an
 * operating point, not a trained depth: every depth runs. A DFlash drafter's is the block it was
 * trained at, fixed. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    *out = RadArchProbe{};
    /* declare() keeps conditional overlap and TP4 split-AR ops invariant under shape_probe via
     * real_tok, and every activation buffer scales along dim 0, so Radiance can lend the arena. */
    out->shape_probe_ok = 1;
    out->control_vector_ok = 1;
    const bool is_moe = meta->n_expert > 0 || meta_text_geti(meta, "num_experts", 0) > 0;
    if (has_assistant(meta) && !is_moe) {
        out->draft_depth = kHeadDepth;
        out->draft_depth_fixed = 0;
    }
    /* A DFlash drafter names the block it was trained at, and only that (rad_gemma4_dflash.h); a
     * DFlash2 one too (rad_block_dflash2.h). */
    (void)gemma4::dflash_probe(meta, out);
    (void)gemma4::dflash2_probe(meta, out);
    /* Chained launches as gemma4_bf16: ktqi emits r4dchain forms at decode/verify heights, so
     * trunk linears, actq, MoE experts, norms, junctions, attention, and the head all chain. */
    out->chain_pays = RAD_CHAIN_ALWAYS;
    /* The tower's pooling window, so a pass size the core picks itself is whole windows. */
    if (Gemma4Vision::present(meta)) {
        const int64_t k = rad_meta_geti(meta, "vision_config.pooling_kernel_size", 0);
        if (k > 0 && k <= INT64_MAX / k) out->enc_merge = k * k;
    }
    if (Gemma4Audio::present(meta)) out->audio_frames = Gemma4Audio::frames_for(meta);
    /* The 12B's embedders: a patch and an audio frame are a row each. */
    if (Gemma4UnifiedVision::present(meta)) out->enc_merge = 1;
    if (Gemma4UnifiedAudio::present(meta)) out->audio_frames = Gemma4UnifiedAudio::frames_for(meta);
    return RAD_OK;
}

}  /* namespace gemma4_ktq */

#ifndef RAD_ARCH_NO_EXPORTS
/* As gemma4_bf16, multi-instance: every per-instance state is indexed by slot (rad_build_slot /
 * rad_slot). The KTQ state sits in Model with the rest (the records, the junction scratch pair),
 * and the one piece outside it -- ktq_act_meta, ktq_dense_op.h -- is thread_local, held only
 * while a declare runs, so several engines may share this plugin at once. */
RAD_ARCH_PLUGIN_CLAIMS_NAMED(
    gemma4_ktq,
    "gemma4_ktq",
    "0.2.0",
    "Gemma 4 (26B-A4B MoE and dense) with KTQ trunk linears and experts: "
    "sliding-window and proportional-RoPE global attention over a plain RMSNorm stream "
    "with GELU feed-forward, per-layer scalar scaling and soft-capped logits; the rest "
    "as gemma4_bf16",
    {"gemma4", "ktq",  RAD_ARCH_CLAIM_NO_IMPORTS, 0},
    {"gemma4", "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0})
RAD_ARCH_CHAT_FORMAT(gemma4_ktq)
RAD_ARCH_PROBE(gemma4_ktq)
RAD_ARCH_MULTI_INSTANCE()
#endif
