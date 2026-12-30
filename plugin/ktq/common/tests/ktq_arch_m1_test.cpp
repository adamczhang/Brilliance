// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 Nunze
/* ktq_arch_m1_test.cpp -- host unit tests for common/ktq_arch, common/ktqimport, and plugin contracts:
 *   1. ktq_kernel_opts.h scope and automatic int8_verify rules.
 *   2. decl_ktq_weight_span with RAD_SHARD_COL and row_parts (TP4 uneven spans, stacked suh.1, refusals).
 *   3. MoeQKTQ with ungated && expert_ktqi, width-sharded TP2/EP, moe_gather_inv_i8g, and protected BF16.
 *   4. MoeQKTQ SideOps and hyv4flash shared_side overlap across TP1/TP2/TP4, BF16/KTQ shared experts, and multi-pass.
 *   5. M1 hardening contracts (KtqAq, ktq_fuse.h, MlpKTQ, KtqiMoeBank, MoeQKTQ) and dual-read compatibility
 *      (ktqi + legacy exl3i, ktq.act.* + exl3.act.*, C99 decoder oracle).
 *   6. Round-2 audit contracts (span overflow, rerank_row, hpack, and r4d_rows_pitch_ge). */

#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include <arch/rad_arch.h>
#include "ktq_decode.h"
#include "ktqi_decode.h"
#include "ktqi_encoding.h"
#include "ktq_hpack.h"
#include "ktq_dense_op.h"
#include "ktq_fuse.h"
#include "rad_block_mlp_ktq.h"
#include "rad_block_moe_q_ktq.h"
#include "../r4d/r4d_args.h"
#include "../../plugins/hyv4flash_ktq/hyv4flash_moe.h"

#include <cassert>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

static void test_decl_ktq_weight_span_col() {
    std::printf("[TEST] Checking decl_ktq_weight_span RAD_SHARD_COL spans and refusals...\n");
    RadEncoding enc_dn{}, enc_gu{};
    assert(ktqi_encoding_make(64, KTQI_CB_MAD, 0, 2688, 5376, &enc_dn) == RAD_OK);
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 256, 5376, &enc_gu) == RAD_OK);

    auto make_builder = [&]() {
        RadBuilder b{};
        b.encs.push_back({ "blk.0.ffn_down_shexp.weight", enc_dn });
        b.encs.push_back({ "blk.0.ffn_gate_up_shexp.weight", enc_gu });
        return b;
    };

    /* TP4 uneven 5376-col split: rank 0 [0, 1408), rank 2 [2816, 4096) */
    {
        RadBuilder b = make_builder();
        rad::ktq::KtqDenseWeight w{};
        assert(rad::ktq::decl_ktq_weight_span(&b, "blk.0.ffn_down_shexp.weight", 2688, 1408,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 0, nullptr,
                                                &w, 4, 0, 1408, 5376) == RAD_OK);
        assert(w.is_ktqi && !w.w_suh1);
        const RecWeight& rc = b.weights[w.w_codes - 1];
        const RecWeight& rs = b.weights[w.w_suh - 1];
        const RecWeight& rv = b.weights[w.w_svh - 1];
        assert(rc.span_set && rc.span_lo == 0 && rc.span_hi == ktqi_row_words(1408, 64));
        assert(rc.d.shard == RAD_SHARD_COL && rc.d.shape[0] == 2688 / 16 && rc.d.shape[1] == ktqi_row_words(1408, 64));
        assert(rs.span_set && rs.span_lo == 0 && rs.span_hi == 1408 && rs.d.shard == RAD_SHARD_COL);
        assert(!rv.span_set && rv.d.shard == RAD_SHARD_NONE && rv.d.shape[0] == 2688);
    }
    {
        RadBuilder b = make_builder();
        rad::ktq::KtqDenseWeight w{};
        assert(rad::ktq::decl_ktq_weight_span(&b, "blk.0.ffn_down_shexp.weight", 2688, 1280,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 0, nullptr,
                                                &w, 4, 2816, 4096, 5376) == RAD_OK);
        const RecWeight& rc = b.weights[w.w_codes - 1];
        const RecWeight& rs = b.weights[w.w_suh - 1];
        const RecWeight& rv = b.weights[w.w_svh - 1];
        assert(rc.span_set && rc.span_lo == ktqi_row_words(2816, 64) && rc.span_hi == ktqi_row_words(4096, 64));
        assert(rs.span_set && rs.span_lo == 2816 && rs.span_hi == 4096);
        assert(!rv.span_set);
    }
    {   /* stacked weight: suh.1 gets the same column span */
        RadBuilder b = make_builder();
        rad::ktq::KtqDenseWeight w{};
        assert(rad::ktq::decl_ktq_weight_span(&b, "blk.0.ffn_gate_up_shexp.weight", 256, 1408,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 0, nullptr,
                                                &w, 4, 1408, 2816, 5376) == RAD_OK);
        assert(w.w_suh1 != 0);
        const RecWeight& rs1 = b.weights[w.w_suh1 - 1];
        assert(rs1.span_set && rs1.span_lo == 1408 && rs1.span_hi == 2816 && rs1.d.shard == RAD_SHARD_COL);
    }
    {   /* refusals: unaligned lo, unaligned width, n_parts > 0, span != cols */
        RadBuilder b = make_builder();
        rad::ktq::KtqDenseWeight w{};
        const int64_t parts[2] = { 128, 128 };
        assert(rad::ktq::decl_ktq_weight_span(&b, "blk.0.ffn_down_shexp.weight", 2688, 1408,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 0, nullptr,
                                                &w, 4, 64, 1472, 5376) == RAD_E_SHAPE);
        assert(rad::ktq::decl_ktq_weight_span(&b, "blk.0.ffn_down_shexp.weight", 2688, 1344,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 0, nullptr,
                                                &w, 4, 0, 1344, 5376) == RAD_E_SHAPE);
        assert(rad::ktq::decl_ktq_weight_span(&b, "blk.0.ffn_down_shexp.weight", 2688, 1408,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 2, parts,
                                                &w, 4, 0, 1408, 5376) == RAD_E_INVAL);
        assert(rad::ktq::decl_ktq_weight_span(&b, "blk.0.ffn_down_shexp.weight", 2688, 1280,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 0, nullptr,
                                                &w, 4, 0, 1408, 5376) == RAD_E_INVAL);
    }
    std::printf("  -> OK\n");
}

static void test_decl_ktq_weight_span_row_parts() {
    std::printf("[TEST] Checking decl_ktq_weight_span RAD_SHARD_ROW with n_parts and BF16 fallback...\n");
    RadEncoding enc_gu{}, enc_odd{};
    assert(ktqi_encoding_make(64, KTQI_CB_MAD, 1, 1536, 2560, &enc_gu) == RAD_OK);
    assert(ktqi_encoding_make(64, KTQI_CB_MAD, 1, 1520, 2560, &enc_odd) == RAD_OK);

    auto make_builder = [&](bool with_ktqi) {
        RadBuilder b{};
        if (with_ktqi) {
            b.encs.push_back({ "blk.2.ffn_gate_up_shexp.weight", enc_gu });
            b.encs.push_back({ "blk.3.ffn_gate_up_shexp.weight", enc_odd });
        }
        return b;
    };

    /* TP4 uneven 768-per-part split on stacked ktqi: rank 0 [0, 256), rank 3 [640, 768) */
    {
        RadBuilder b = make_builder(true);
        rad::ktq::KtqDenseWeight w{};
        const int64_t parts[2] = { 256, 256 };
        assert(rad::ktq::decl_ktq_weight_span(&b, "blk.2.ffn_gate_up_shexp.weight", 512, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(2), 2, parts,
                                                &w, 4, 0, 256, 768) == RAD_OK);
        assert(w.is_ktqi && w.w_suh1 != 0);
        const RecWeight& rc = b.weights[w.w_codes - 1];
        const RecWeight& rv = b.weights[w.w_svh - 1];
        const RecWeight& rs = b.weights[w.w_suh - 1];
        const RecWeight& rs1 = b.weights[w.w_suh1 - 1];
        assert(rc.d.shard == RAD_SHARD_ROW && rc.d.n_row_parts == 2 && rc.n_part_spans == 2);
        assert(rc.part_lo[0] == 0 && rc.part_hi[0] == 16 && rc.part_total[0] == 48);
        assert(rc.part_lo[1] == 0 && rc.part_hi[1] == 16 && rc.part_total[1] == 48);
        assert(rv.d.shard == RAD_SHARD_ROW && rv.d.n_row_parts == 2 && rv.n_part_spans == 2);
        assert(rv.part_lo[0] == 0 && rv.part_hi[0] == 256 && rv.part_total[0] == 768);
        assert(rv.part_lo[1] == 0 && rv.part_hi[1] == 256 && rv.part_total[1] == 768);
        assert(rs.d.shard == RAD_SHARD_NONE && rs.n_part_spans == 0);
        assert(rs1.d.shard == RAD_SHARD_NONE && rs1.n_part_spans == 0);
    }
    {
        RadBuilder b = make_builder(true);
        rad::ktq::KtqDenseWeight w{};
        const int64_t parts[2] = { 128, 128 };
        assert(rad::ktq::decl_ktq_weight_span(&b, "blk.2.ffn_gate_up_shexp.weight", 256, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(2), 2, parts,
                                                &w, 4, 640, 768, 768) == RAD_OK);
        const RecWeight& rc = b.weights[w.w_codes - 1];
        const RecWeight& rv = b.weights[w.w_svh - 1];
        assert(rc.n_part_spans == 2);
        assert(rc.part_lo[0] == 40 && rc.part_hi[0] == 48 && rc.part_total[0] == 48);
        assert(rc.part_lo[1] == 40 && rc.part_hi[1] == 48 && rc.part_total[1] == 48);
        assert(rv.n_part_spans == 2);
        assert(rv.part_lo[0] == 640 && rv.part_hi[0] == 768 && rv.part_total[0] == 768);
        assert(rv.part_lo[1] == 640 && rv.part_hi[1] == 768 && rv.part_total[1] == 768);
    }
    {   /* BF16 fallback with n_parts = 2 records part spans on w_bf16 */
        RadBuilder b = make_builder(false);
        rad::ktq::KtqDenseWeight w{};
        const int64_t parts[2] = { 128, 128 };
        assert(rad::ktq::decl_ktq_weight_span(&b, "blk.2.ffn_gate_up_shexp.weight", 256, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(2), 2, parts,
                                                &w, 4, 640, 768, 768) == RAD_OK);
        assert(!w.is_ktq && w.w_bf16 != 0);
        const RecWeight& rb = b.weights[w.w_bf16 - 1];
        assert(rb.d.shard == RAD_SHARD_ROW && rb.d.n_row_parts == 2 && rb.n_part_spans == 2);
        assert(rb.part_lo[0] == 640 && rb.part_hi[0] == 768 && rb.part_total[0] == 768);
        assert(rb.part_lo[1] == 640 && rb.part_hi[1] == 768 && rb.part_total[1] == 768);
    }
    {   /* refusals: RAD_SHARD_COL + n_parts, mismatched parts, unaligned lo/total, n_parts > MAX */
        RadBuilder b = make_builder(true);
        rad::ktq::KtqDenseWeight w{};
        const int64_t parts_256[2] = { 256, 256 };
        const int64_t parts_bad[2] = { 256, 128 };
        int64_t parts_many[RAD_MAX_ROW_PARTS + 1] = {};
        for (int i = 0; i <= RAD_MAX_ROW_PARTS; ++i) parts_many[i] = 128;

        assert(rad::ktq::decl_ktq_weight_span(&b, "blk.2.ffn_gate_up_shexp.weight", 512, 2560,
                                                RAD_SHARD_COL, rad::arch::grp_layer(2), 2, parts_256,
                                                &w, 4, 0, 256, 768) == RAD_E_INVAL);
        assert(rad::ktq::decl_ktq_weight_span(&b, "blk.2.ffn_gate_up_shexp.weight", 384, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(2), 2, parts_bad,
                                                &w, 4, 0, 256, 768) == RAD_E_INVAL);
        assert(rad::ktq::decl_ktq_weight_span(&b, "blk.2.ffn_gate_up_shexp.weight", 256, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(2), 2, parts_256,
                                                &w, 4, 0, 256, 768) == RAD_E_INVAL);
        assert(rad::ktq::decl_ktq_weight_span(&b, "blk.2.ffn_gate_up_shexp.weight", 512, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(2), 2, parts_256,
                                                &w, 4, 8, 264, 768) == RAD_E_SHAPE);
        assert(rad::ktq::decl_ktq_weight_span(&b, "blk.3.ffn_gate_up_shexp.weight", 512, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(3), 2, parts_256,
                                                &w, 4, 0, 256, 760) == RAD_E_SHAPE);
        assert(rad::ktq::decl_ktq_weight_span(&b, "blk.2.ffn_gate_up_shexp.weight", 512, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(2),
                                                RAD_MAX_ROW_PARTS + 1, parts_many,
                                                &w, 4, 0, 128, 768) == RAD_E_INVAL);
        /* M1 hardening: world == 1 spanned, non-positive dims, 128-row Hadamard alignment, overflow */
        assert(rad::ktq::decl_ktq_weight_span(&b, "blk.2.ffn_gate_up_shexp.weight", 512, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(2), 2, parts_256,
                                                &w, 1, 0, 256, 768) == RAD_E_INVAL);
        assert(rad::ktq::decl_ktq_weight_span(&b, "blk.2.ffn_gate_up_shexp.weight", 0, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(2), 0, nullptr,
                                                &w, 1) == RAD_E_INVAL);
        assert(rad::ktq::decl_ktq_weight_span(&b, "blk.2.ffn_gate_up_shexp.weight", 512, 0,
                                                RAD_SHARD_COL, rad::arch::grp_layer(2), 0, nullptr,
                                                &w, 1) == RAD_E_INVAL);
        const int64_t parts_64[2] = { 64, 64 };
        RadEncoding enc_128{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 256, 2560, &enc_128) == RAD_OK);
        RadBuilder b_row{};
        b_row.encs.push_back({ "blk.4.ffn_gate_up_shexp.weight", enc_128 });
        assert(rad::ktq::decl_ktq_weight_span(&b_row, "blk.4.ffn_gate_up_shexp.weight", 128, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(4), 2, parts_64,
                                                &w, 2, 0, 64, 128) == RAD_E_SHAPE);
        const int64_t parts_big[2] = { INT64_MAX, 128 };
        assert(rad::ktq::decl_ktq_weight_span(&b_row, "blk.4.ffn_gate_up_shexp.weight", 128, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(4), 2, parts_big,
                                                &w, 2, 0, INT64_MAX, INT64_MAX) == RAD_E_INVAL);
        assert(rad::ktq::decl_ktq_weight_span(&b_row, "blk.4.ffn_gate_up_shexp.weight", INT64_MAX, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(4), 0, nullptr,
                                                &w, 2) == RAD_E_INVAL);
    }
    std::printf("  -> OK\n");
}

static void test_moe_ktqi_ungated() {
    std::printf("[TEST] Checking MoeQKTQ ungated relu2 (moe_ktq_up + moe_ktq_down)...\n");
    using rad::arch::Geom;
    using rad::arch::Names;
    using rad::ktq::MoeQKTQ;

    auto setup_builder = [](int up_stacked) {
        RadBuilder b{};
        RadEncoding enc_up{}, enc_dn{};
        assert(ktqi_encoding_make(64, KTQI_CB_MAD, up_stacked, 256, 1024, &enc_up) == RAD_OK);
        assert(ktqi_encoding_make(64, KTQI_CB_MAD, 0, 1024, 256, &enc_dn) == RAD_OK);
        for (int e = 0; e < 8; ++e) {
            const std::string up_name = "blk.0.ffn_up_exps." + std::to_string(e) + ".weight";
            const std::string dn_name = "blk.0.ffn_down_exps." + std::to_string(e) + ".weight";
            b.encs.push_back({ up_name, enc_up });
            b.encs.push_back({ dn_name, enc_dn });
            b.shapes[up_name] = { 256, 1024 };
            b.shapes[dn_name] = { 1024, 256 };
        }
        return b;
    };

    auto make_geom_and_src = [](Geom* g, MoeQKTQ::Src* src) {
        *g = Geom{};
        g->n_embd = 1024;
        g->max_tok = 16;
        g->dtype = "bf16";
        g->w_bf16 = false;   /* verify ext_in allows act_bf16() even when w_bf16 is false */
        *src = MoeQKTQ::Src{};
        src->cfg.n_expert = 8;
        src->cfg.n_expert_all = 8;
        src->cfg.top_k = 4;
        src->cfg.n_ff_exp = 256;
        src->cfg.ungated = 1;
        src->cfg.sigmoid_router = 1;
        src->cfg.router_k = 2688;
        src->cfg.no_reduce = 1;
        src->cfg.rows = 16;
        src->norm = nullptr;
        src->shared = nullptr;
        src->router = "blk.0.ffn_gate_inp.weight";
        src->router_bias = "blk.0.exp_probs_b.bias";
        src->experts = "blk.0.experts";
    };

    auto make_wire = [](RadBuilder* b, const Geom& g, const MoeQKTQ::Config& c) {
        MoeQKTQ::Wire w{};
        w.x = rad::arch::decl_b(b, "x", RAD_BF16, { g.max_tok, g.n_embd });
        w.h.x = rad::arch::decl_b(b, "hx", RAD_BF16, { g.max_tok, g.n_embd });
        w.route = rad::arch::decl_b(b, "route", RAD_BF16, { g.max_tok, c.router_k });
        w.logits = rad::arch::decl_b(b, "logits", RAD_BF16, { g.max_tok, c.n_expert_all });
        w.ids = rad::arch::decl_b(b, "ids", RAD_I32, { g.max_tok, c.top_k });
        w.ew = rad::arch::decl_b(b, "ew", RAD_F32, { g.max_tok, c.top_k });
        w.eoff = rad::arch::decl_b(b, "eoff", RAD_I32, { c.n_expert + 1 });
        w.ecnt = rad::arch::decl_b(b, "ecnt", RAD_I32, { c.n_expert });
        w.sorted = rad::arch::decl_b(b, "sorted", RAD_I32, { c.rows * c.top_k });
        w.edn = rad::arch::decl_b(b, "edn", RAD_BF16, { c.rows * c.top_k, g.n_embd });
        return w;
    };

    {   /* valid ungated ktqi probe + declare + step */
        RadBuilder b = setup_builder(0);
        Names nm;
        Geom g{};
        MoeQKTQ::Src src{};
        make_geom_and_src(&g, &src);
        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        assert(src.cfg.expert_ktqi == 1);
        bool saw_up_map = false;
        for (const auto& mp : b.maps)
            if (mp.declared == "blk.0.ffn_up_exps.0.weight") saw_up_map = true;
        assert(saw_up_map);
        MoeQKTQ::Wire w = make_wire(&b, g, src.cfg);
        /* Explicit f16 prefill opt-out to test the f16 KtqNtPrep + aq_f16 fallback contract. */
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");

        const RecOp *up_op = nullptr, *dn_op = nullptr;
        for (const auto& op : b.ops) {
            if (op.op == KTQI_OP_MOE_UP) up_op = &op;
            if (op.op == KTQI_OP_MOE_DN) dn_op = &op;
            assert(op.op != KTQI_OP_MOE_GU);
        }
        assert(up_op && dn_op);
        assert((int)up_op->w.size() == 4 * 8);
        assert((int)dn_op->w.size() == 3 * 8);
        bool saw_act = false, saw_N = false, saw_K = false, saw_hrot = false;
        for (const auto& pr : up_op->p) {
            if (pr.key == "act" && pr.sval == "relu2") saw_act = true;
            if (pr.key == "N" && pr.ival == 256) saw_N = true;
            if (pr.key == "K" && pr.ival == 1024) saw_K = true;
            if (pr.key == "h_rot" && pr.ival == 1) saw_hrot = true;
        }
        assert(saw_act && saw_N && saw_K && saw_hrot);

        RadCtx c{};
        int32_t toks[4] = {0}, out[1] = {0}, cu[3] = {0, 4, 4};
        RadBatch batch{};
        batch.n_tok = 4; batch.n_seq = 1; batch.n_out = 1;
        batch.token_ids = toks; batch.out_ids = out; batch.cu_seqlens = cu;
        moe.step(&c, &batch);
        bool issued_up = false, issued_dn = false;
        for (const auto& is : c.issues) {
            const RecOp* d = b.op_of(is.op);
            if (!d) continue;
            if (d->op == KTQI_OP_MOE_UP) issued_up = true;
            if (d->op == KTQI_OP_MOE_DN) issued_dn = true;
        }
        assert(issued_up && issued_dn);
    }
    {   /* stacked up weight refused */
        RadBuilder b = setup_builder(1);
        Names nm;
        Geom g{};
        MoeQKTQ::Src src{};
        make_geom_and_src(&g, &src);
        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        MoeQKTQ::Wire w = make_wire(&b, g, src.cfg);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_E_DTYPE);
    }
    std::printf("  -> OK\n");
}

static RadEncoding make_iqr_trellis_enc() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_U4, 1, 1);
    const int tp = rad_enc_add_table(&e, "trellis", RAD_I8, 256, 1);
    e.plane[tp].block[0] = 1;
    e.plane[tp].block[1] = 1;
    rad_enc_add_table(&e, "trellis.mad", RAD_U32, 1, 4);
    rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
    rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
    return e;
}

static int find_issue_idx(const RadBuilder& b, const RadCtx& c, const std::string& name,
                          int nth = 0, size_t from = 0) {
    for (size_t i = from; i < c.issues.size(); ++i) {
        const RecOp* o = b.op_of(c.issues[i].op);
        if (o && o->op == name && nth-- == 0) return (int)i;
    }
    return -1;
}

struct MockSideState {
    RadCtx* ctx = nullptr;
    rad_op op_s0 = 0;
    rad_op op_s1 = 0;
    rad_op op_s2 = 0;
    rad_buf x = 0;
    rad_buf sgu = 0;
    rad_buf sff = 0;
    rad_buf sout = 0;
    rad::ktq::KtqDenseWeight wt_gu{};
    rad::ktq::KtqDenseWeight wt_dn{};
    int64_t E = 0;
    int64_t sh_r = 0;
    int64_t T = 0;
    int next = 0;
    std::vector<int> stages_seen;
    static void at(void* u, int k) {
        auto* s = static_cast<MockSideState*>(u);
        while (s->next <= k && s->next < 3) {
            const int st = s->next++;
            s->stages_seen.push_back(st);
            if (st == 0)
                rad::ktq::issue_ktq_proj_rows(s->ctx, s->op_s0, s->T, 0, s->wt_gu, s->x,
                                                s->E, s->sgu, 2 * s->sh_r);
            else if (st == 1)
                RAD_ISSUE_N(s->ctx, s->op_s1, s->T, rad::arch::brows(s->sgu, s->T),
                            rad::arch::brows(s->sff, s->T));
            else
                rad::ktq::issue_ktq_proj_rows(s->ctx, s->op_s2, s->T, 0, s->wt_dn, s->sff,
                                                s->sh_r, s->sout, s->E);
        }
    }
    void flush() { at(this, 2); }
};

struct BesideRec {
    int at_issue = -1;
    static void fn(RadCtx* c, void* arg) {
        static_cast<BesideRec*>(arg)->at_issue = (int)c->issues.size();
    }
};

static void test_moe_side_ops_tp_and_multipass() {
    std::printf("[TEST] Checking MoeQKTQ SideOps across TP1/TP2/TP4, BF16/KTQ side ops, and multi-pass step_rows...\n");
    using rad::arch::Geom;
    using rad::arch::Names;
    using rad::ktq::MoeQKTQ;

    const int worlds[] = { 1, 2, 4 };
    for (int world : worlds) {
        for (int rank = 0; rank < world; ++rank) {
            for (int side_ktq = 0; side_ktq <= 1; ++side_ktq) {
                RadBuilder b{};
                Names nm;
                const int64_t E = 512, FF_EXP = 256, NE = 8, TOPK = 4, ROWS = 16, SH_FF = 512;
                const int64_t NE_R = NE / world;
                const int64_t SH_R = SH_FF / world;

                RadEncoding enc_gu{}, enc_dn{};
                assert(ktqi_encoding_make(64, KTQI_CB_MAD, 1, 2 * FF_EXP, E, &enc_gu) == RAD_OK);
                assert(ktqi_encoding_make(64, KTQI_CB_MAD, 0, E, FF_EXP, &enc_dn) == RAD_OK);
                for (int e = 0; e < NE; ++e) {
                    const std::string gun = "blk.0.ffn_gate_up_exps." + std::to_string(e) + ".weight";
                    const std::string dnn = "blk.0.ffn_down_exps." + std::to_string(e) + ".weight";
                    b.encs.push_back({ gun, enc_gu });
                    b.encs.push_back({ dnn, enc_dn });
                    b.shapes[gun] = { 2 * FF_EXP, E };
                    b.shapes[dnn] = { E, FF_EXP };
                }
                if (side_ktq) {
                    RadEncoding enc_sh_gu{}, enc_sh_dn{};
                    assert(ktqi_encoding_make(64, KTQI_CB_MAD, 1, 2 * SH_FF, E, &enc_sh_gu) == RAD_OK);
                    assert(ktqi_encoding_make(64, KTQI_CB_MAD, 0, E, SH_FF, &enc_sh_dn) == RAD_OK);
                    b.encs.push_back({ "side.gu.weight", enc_sh_gu });
                    b.encs.push_back({ "side.dn.weight", enc_sh_dn });
                }

                Geom g{};
                g.n_embd = E;
                g.max_tok = 32;
                g.dtype = "bf16";
                g.w_bf16 = true;
                g.world = world;
                g.rank = rank;

                MoeQKTQ::Src src{};
                src.cfg.n_expert = NE_R;
                src.cfg.n_expert_all = NE;
                src.cfg.expert_base = (int64_t)rank * NE_R;
                src.cfg.probed_expert = src.cfg.expert_base;
                src.cfg.top_k = TOPK;
                src.cfg.n_ff_exp = FF_EXP;
                src.cfg.sigmoid_router = 1;
                src.cfg.no_reduce = 1;
                src.cfg.rows = ROWS;
                src.norm = nullptr;
                src.shared = nullptr;
                src.router = "blk.0.ffn_gate_inp.weight";
                src.router_bias = "blk.0.exp_probs_b.bias";
                src.experts = "blk.0.experts";
                assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
                assert(src.cfg.expert_ktqi == 1);

                MoeQKTQ::Wire w{};
                w.x = rad::arch::decl_b(&b, "x", RAD_BF16, { g.max_tok, E }, RAD_BUF_PERSIST);
                w.h.x = rad::arch::decl_b(&b, "hx", RAD_BF16, { g.max_tok, E }, RAD_BUF_PERSIST);
                w.logits = rad::arch::decl_b(&b, "logits", RAD_F32, { g.max_tok, NE });
                w.ids = rad::arch::decl_b(&b, "ids", RAD_I32, { g.max_tok, TOPK });
                w.ew = rad::arch::decl_b(&b, "ew", RAD_F32, { g.max_tok, TOPK });
                w.eoff = rad::arch::decl_b(&b, "eoff", RAD_I32, { NE_R + 1 });
                w.ecnt = rad::arch::decl_b(&b, "ecnt", RAD_I32, { NE_R });
                w.sorted = rad::arch::decl_b(&b, "sorted", RAD_I32, { ROWS * TOPK });
                w.inv = rad::arch::decl_b(&b, "inv", RAD_I32, { ROWS * TOPK });
                w.egu = rad::arch::decl_b(&b, "egu", RAD_BF16, { ROWS * TOPK, 2 * FF_EXP });
                w.eff.x = rad::arch::decl_b(&b, "eff", RAD_BF16, { ROWS * TOPK, FF_EXP });
                w.edn = rad::arch::decl_b(&b, "edn", RAD_BF16, { ROWS * TOPK, E });

                MoeQKTQ moe{};
                assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);

                /* Declare independent side-arm ops (BF16 gemm_nt or KTQ ktqi_dense) after MoeQKTQ,
                 * marking all side buffers concurrent so SideOps overlap is planner-safe. */
                const rad_buf sgu = rad::arch::decl_b(&b, "side.sgu", RAD_BF16, { g.max_tok, 2 * SH_R });
                const rad_buf sff = rad::arch::decl_b(&b, "side.sff", RAD_BF16, { g.max_tok, SH_R });
                const rad_buf sout = rad::arch::decl_b(&b, "side.sout", RAD_BF16, { g.max_tok, E });
                assert(rad_buf_concurrent(&b, sgu) == RAD_OK);
                assert(rad_buf_concurrent(&b, sff) == RAD_OK);
                assert(rad_buf_concurrent(&b, sout) == RAD_OK);

                rad::ktq::KtqDenseWeight wt_gu{}, wt_dn{};
                const int64_t sh_lo = world > 1 ? (int64_t)rank * SH_R : 0;
                const int64_t sh_hi = world > 1 ? sh_lo + SH_R : 0;
                const int64_t sh_tot = world > 1 ? SH_FF : 0;
                const int64_t sh_parts[2] = { SH_R, SH_R };
                assert(rad::ktq::decl_ktq_weight_span(&b, "side.gu.weight", 2 * SH_R, E,
                                                        RAD_SHARD_ROW, rad::arch::grp_layer(0),
                                                        2, sh_parts, &wt_gu, world,
                                                        sh_lo, sh_hi, sh_tot) == RAD_OK);
                assert(rad::ktq::decl_ktq_weight_span(&b, "side.dn.weight", E, SH_R,
                                                        RAD_SHARD_COL, rad::arch::grp_layer(0),
                                                        0, nullptr, &wt_dn, world,
                                                        sh_lo, sh_hi, sh_tot) == RAD_OK);
                assert(wt_gu.is_ktqi == (side_ktq != 0));
                assert(wt_dn.is_ktqi == (side_ktq != 0));
                const char* gemm_op = side_ktq ? rad::ktq::kKtqiDenseOp : "gemm_nt";
                const rad_op op_s0 = rad::ktq::decl_ktq_proj(&b, g.max_tok, 2 * SH_R, E, "bf16",
                                                               wt_gu, w.h.x, sgu);
                const rad_op op_s1 = rad::arch::rw(
                    &b,
                    RAD_OP(&b, "silu_mul",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", SH_R),
                                      RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS),
                    { sgu }, { sff });
                const rad_op op_s2 = rad::ktq::decl_ktq_proj(&b, g.max_tok, E, SH_R, "bf16",
                                                               wt_dn, sff, sout);
                assert(op_s0 && op_s1 && op_s2);

                /* 1. side == nullptr unchanged: 2-arg step() matches explicit nullptr step(). */
                {
                    auto k = rad_fake::kit(b, { 4 }, {});
                    std::vector<std::unique_ptr<RadCtx>> v1, v2;
                    v1.push_back(std::make_unique<RadCtx>());
                    v1[0]->b = &b; v1[0]->batch = &k->b; v1[0]->rank = rank; v1[0]->world = world;
                    moe.step(v1[0].get(), &k->b);

                    v2.push_back(std::make_unique<RadCtx>());
                    v2[0]->b = &b; v2[0]->batch = &k->b; v2[0]->rank = rank; v2[0]->world = world;
                    moe.step(v2[0].get(), &k->b, nullptr);

                    assert(rad_fake::issue_hash(b, v1, { k.get() }) ==
                           rad_fake::issue_hash(b, v2, { k.get() }));
                    assert(rad_fake::report_lint(rad_fake::lint_step(b, rad_fake::view(v1))) == 0);
                }

                /* 2. SideOps supplied (T <= c.rows): verify stage 0/1/2 ordering and lint_step == 0. */
                {
                    auto k = rad_fake::kit(b, { 4 }, {});
                    RadCtx c{};
                    c.b = &b; c.batch = &k->b; c.rank = rank; c.world = world;
                    MockSideState sd{ &c, op_s0, op_s1, op_s2, w.h.x, sgu, sff, sout, wt_gu, wt_dn,
                                      E, SH_R, k->b.n_tok };
                    const rad::arch::SideOps so{ MockSideState::at, &sd };
                    BesideRec br{};
                    const MoeQKTQ::Beside beside{ BesideRec::fn, &br };
                    moe.step(&c, &k->b, beside, &so);
                    sd.flush();

                    assert(sd.stages_seen == (std::vector<int>{ 0, 1, 2 }));
                    const int i_gu = find_issue_idx(b, c, KTQI_OP_MOE_GU);
                    const int i_s0 = find_issue_idx(b, c, gemm_op, 0);
                    const int i_s1 = find_issue_idx(b, c, "silu_mul");
                    const int i_dn = find_issue_idx(b, c, KTQI_OP_MOE_DN);
                    const int i_s2 = find_issue_idx(b, c, gemm_op, 1);
                    const int i_gather = find_issue_idx(b, c, moe.gather_inv ? "moe_gather_inv" : "moe_gather");
                    assert(i_gu >= 0 && i_s0 > i_gu && br.at_issue > i_s0);
                    assert(i_s1 >= br.at_issue && i_dn > i_s1);
                    assert(i_s2 > i_dn && i_gather > i_s2);
                    assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
                }

                /* 3. Multi-pass step_rows (T = 24 > c.rows = 16): side is skipped inside pass(),
                 *    then flush() issues all 3 stages cleanly after step_rows(). */
                {
                    auto k = rad_fake::kit(b, {}, { 24 });
                    RadCtx c{};
                    c.b = &b; c.batch = &k->b; c.rank = rank; c.world = world;
                    MockSideState sd{ &c, op_s0, op_s1, op_s2, w.h.x, sgu, sff, sout, wt_gu, wt_dn,
                                      E, SH_R, k->b.n_tok };
                    const rad::arch::SideOps so{ MockSideState::at, &sd };
                    moe.step_rows(&c, k->b.n_tok, nullptr, nullptr, nullptr, &so);
                    assert(sd.stages_seen.empty());
                    sd.flush();
                    assert(sd.stages_seen == (std::vector<int>{ 0, 1, 2 }));
                    const int i_last_gather = find_issue_idx(b, c, moe.gather_inv ? "moe_gather_inv" : "moe_gather", 1);
                    const int i_s0 = find_issue_idx(b, c, gemm_op, 0);
                    assert(i_last_gather >= 0 && i_s0 > i_last_gather);
                    assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
                }

                /* 4. ckpt_cut multi-pass (T = 24 > c.rows = 16): step(c, batch, &so) skips side inside pass(). */
                {
                    auto k = rad_fake::kit(b, {}, { 24 });
                    int32_t ckpt_cu[3] = { 0, 12, 24 };
                    k->b.ckpt_cut = 12;
                    k->b.ckpt_cu = ckpt_cu;
                    RadCtx c{};
                    c.b = &b; c.batch = &k->b; c.rank = rank; c.world = world;
                    MockSideState sd{ &c, op_s0, op_s1, op_s2, w.h.x, sgu, sff, sout, wt_gu, wt_dn,
                                      E, SH_R, k->b.n_tok };
                    const rad::arch::SideOps so{ MockSideState::at, &sd };
                    moe.step(&c, &k->b, &so);
                    assert(sd.stages_seen.empty());
                    sd.flush();
                    assert(sd.stages_seen == (std::vector<int>{ 0, 1, 2 }));
                    assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
                }
            }
        }
    }

    /* Verify side_first (gu_trellis && rows * k >= kSharedFirstRows) and side_dn_first ordering. */
    {
        RadBuilder b{};
        Names nm;
        const int64_t E = 512, FF_EXP = 256, NE = 4, TOPK = 4, ROWS = 32;
        const RadEncoding enc_iqr = make_iqr_trellis_enc();
        for (int e = 0; e < NE; ++e) {
            const std::string gun = "blk.0.ffn_gate_up_exps." + std::to_string(e) + ".weight";
            const std::string dnn = "blk.0.ffn_down_exps." + std::to_string(e) + ".weight";
            b.encs.push_back({ gun, enc_iqr });
            b.encs.push_back({ dnn, enc_iqr });
            b.shapes[gun] = { 2 * FF_EXP, E };
            b.shapes[dnn] = { E, FF_EXP };
        }
        Geom g{};
        g.n_embd = E;
        g.max_tok = 32;
        g.dtype = "bf16";
        g.w_bf16 = false;
        MoeQKTQ::Src src{};
        src.cfg.n_expert = NE;
        src.cfg.n_expert_all = NE;
        src.cfg.top_k = TOPK;
        src.cfg.n_ff_exp = FF_EXP;
        src.cfg.sigmoid_router = 1;
        src.cfg.no_reduce = 1;
        src.cfg.rows = ROWS;
        src.norm = nullptr;
        src.shared = nullptr;
        src.router = "blk.0.ffn_gate_inp.weight";
        src.router_bias = "blk.0.exp_probs_b.bias";
        src.experts = "blk.0.experts";
        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        assert(src.cfg.expert_iqr == 1);

        MoeQKTQ::Wire w{};
        w.x = rad::arch::decl_b(&b, "x", RAD_BF16, { g.max_tok, E }, RAD_BUF_PERSIST);
        w.h.x = rad::arch::decl_b(&b, "hx", RAD_BF16, { g.max_tok, E }, RAD_BUF_PERSIST);
        assert(w.h.declare_qs(&b, nm, g, "hx", E) == RAD_OK);
        w.hr.x = w.h.x;
        assert(w.hr.declare_qs(&b, nm, g, "hr", E, 0, true, false) == RAD_OK);
        w.hr.q8_fed = w.hr.q8_rot = true;
        w.logits = rad::arch::decl_b(&b, "logits", RAD_F32, { g.max_tok, NE });
        w.ids = rad::arch::decl_b(&b, "ids", RAD_I32, { g.max_tok, TOPK });
        w.ew = rad::arch::decl_b(&b, "ew", RAD_F32, { g.max_tok, TOPK });
        w.eoff = rad::arch::decl_b(&b, "eoff", RAD_I32, { NE + 1 });
        w.ecnt = rad::arch::decl_b(&b, "ecnt", RAD_I32, { NE });
        w.sorted = rad::arch::decl_b(&b, "sorted", RAD_I32, { ROWS * TOPK });
        w.inv = rad::arch::decl_b(&b, "inv", RAD_I32, { ROWS * TOPK });
        w.egu = rad::arch::decl_b(&b, "egu", RAD_BF16, { ROWS * TOPK, 2 * FF_EXP });
        w.eff.x = rad::arch::decl_b(&b, "eff", RAD_BF16, { ROWS * TOPK, FF_EXP });
        assert(w.eff.declare_qs(&b, nm, g, "eff", FF_EXP, ROWS * TOPK, true, false) == RAD_OK);
        w.eff.q8_fed = w.eff.q8_rot = true;
        w.edn = rad::arch::decl_b(&b, "edn", RAD_BF16, { ROWS * TOPK, E });

        /* Explicit f16 prefill opt-out to test the f16 KtqNtPrep + aq_f16 fallback contract. */
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        assert(moe.gu_trellis);
        moe.sh_down_first_lo = 25;
        moe.sh_down_first_hi = 32;

        const rad_buf sgu = rad::arch::decl_b(&b, "side.sgu", RAD_BF16, { g.max_tok, 256 });
        const rad_buf sff = rad::arch::decl_b(&b, "side.sff", RAD_BF16, { g.max_tok, 128 });
        const rad_buf sout = rad::arch::decl_b(&b, "side.sout", RAD_BF16, { g.max_tok, E });
        assert(rad_buf_concurrent(&b, sgu) == RAD_OK);
        assert(rad_buf_concurrent(&b, sff) == RAD_OK);
        assert(rad_buf_concurrent(&b, sout) == RAD_OK);
        rad::ktq::KtqDenseWeight wt_gu{}, wt_dn{};
        wt_gu.w_bf16 = rad::arch::decl_w(&b, "side.gu.w", RAD_BF16, { 256, E },
                                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, rad::arch::grp_layer(0));
        wt_dn.w_bf16 = rad::arch::decl_w(&b, "side.dn.w", RAD_BF16, { E, 128 },
                                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, rad::arch::grp_layer(0));
        const rad_op op_s0 = rad::ktq::decl_ktq_proj(&b, g.max_tok, 256, E, "bf16", wt_gu, w.h.x, sgu);
        const rad_op op_s1 = rad::arch::rw(&b, RAD_OP(&b, "silu_mul",
            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", 128), RAD_STR("dtype", "bf16")),
            RAD_NOWEIGHTS), { sgu }, { sff });
        const rad_op op_s2 = rad::ktq::decl_ktq_proj(&b, g.max_tok, E, 128, "bf16", wt_dn, sff, sout);

        /* rows * k = 26 * 4 = 104 >= kSharedFirstRows (100) and T = 26 in [25, 32]. */
        auto k = rad_fake::kit(b, {}, { 26 });
        RadCtx c{};
        c.b = &b; c.batch = &k->b; c.rank = 0; c.world = 1;
        MockSideState sd{ &c, op_s0, op_s1, op_s2, w.h.x, sgu, sff, sout, wt_gu, wt_dn, E, 128, 26 };
        const rad::arch::SideOps so{ MockSideState::at, &sd };
        moe.step(&c, &k->b, &so);
        sd.flush();

        const int i_s0 = find_issue_idx(b, c, "gemm_nt", 0);
        const int i_gu = find_issue_idx(b, c, "moe_gemm_q", 0);
        const int i_s1 = find_issue_idx(b, c, "silu_mul");
        const int i_s2 = find_issue_idx(b, c, "gemm_nt", 1);
        const int i_dn = find_issue_idx(b, c, "moe_gemm_q", 1);
        assert(i_s0 >= 0 && i_gu > i_s0);
        assert(i_s1 > i_gu && i_s2 > i_s1 && i_dn > i_s2);
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
    }

    /* Also confirm MoeQKTQ built-in BF16 and KTQ shared experts work unchanged with side == nullptr. */
    for (int world : worlds) {
        for (int sh_ktq = 0; sh_ktq <= 1; ++sh_ktq) {
            RadBuilder b{};
            Names nm;
            const int64_t E = 512, FF_EXP = 256, SH_FF = 512, NE = 8, TOPK = 4, ROWS = 16;
            const int64_t NE_R = NE / world;
            const int64_t SH_R = SH_FF / world;

            RadEncoding enc_gu{}, enc_dn{};
            assert(ktqi_encoding_make(64, KTQI_CB_MAD, 1, 2 * FF_EXP, E, &enc_gu) == RAD_OK);
            assert(ktqi_encoding_make(64, KTQI_CB_MAD, 0, E, FF_EXP, &enc_dn) == RAD_OK);
            for (int e = 0; e < NE; ++e) {
                const std::string gun = "blk.0.ffn_gate_up_exps." + std::to_string(e) + ".weight";
                const std::string dnn = "blk.0.ffn_down_exps." + std::to_string(e) + ".weight";
                b.encs.push_back({ gun, enc_gu });
                b.encs.push_back({ dnn, enc_dn });
                b.shapes[gun] = { 2 * FF_EXP, E };
                b.shapes[dnn] = { E, FF_EXP };
            }
            if (sh_ktq) {
                RadEncoding enc_sh_gu{}, enc_sh_dn{};
                assert(ktqi_encoding_make(64, KTQI_CB_MAD, 1, 2 * SH_FF, E, &enc_sh_gu) == RAD_OK);
                assert(ktqi_encoding_make(64, KTQI_CB_MAD, 0, E, SH_FF, &enc_sh_dn) == RAD_OK);
                b.encs.push_back({ "blk.0.ffn_gate_up_shexp.weight", enc_sh_gu });
                b.encs.push_back({ "blk.0.ffn_down_shexp.weight", enc_sh_dn });
            }

            Geom g{};
            g.n_embd = E;
            g.max_tok = 16;
            g.dtype = "bf16";
            g.w_bf16 = true;
            g.world = world;
            g.rank = 0;

            MoeQKTQ::Src src{};
            src.cfg.n_expert = NE_R;
            src.cfg.n_expert_all = NE;
            src.cfg.top_k = TOPK;
            src.cfg.n_ff_exp = FF_EXP;
            src.cfg.n_ff_shared = SH_R;
            src.cfg.n_ff_shared_all = SH_FF;
            if (world > 1) {
                src.cfg.shared_lo = 0;
                src.cfg.shared_hi = SH_R;
            }
            src.cfg.sigmoid_router = 1;
            src.cfg.no_reduce = 1;
            src.cfg.rows = ROWS;
            src.norm = nullptr;
            src.shared = "blk.0.shared_expert";
            src.shared_gate = "blk.0.shared_expert_gate.weight";
            src.router = "blk.0.ffn_gate_inp.weight";
            src.router_bias = "blk.0.exp_probs_b.bias";
            src.experts = "blk.0.experts";
            assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);

            MoeQKTQ::Wire w{};
            w.x = rad::arch::decl_b(&b, "x", RAD_BF16, { g.max_tok, E }, RAD_BUF_PERSIST);
            w.h.x = rad::arch::decl_b(&b, "hx", RAD_BF16, { g.max_tok, E }, RAD_BUF_PERSIST);
            w.logits = rad::arch::decl_b(&b, "logits", RAD_F32, { g.max_tok, NE });
            w.ids = rad::arch::decl_b(&b, "ids", RAD_I32, { g.max_tok, TOPK });
            w.ew = rad::arch::decl_b(&b, "ew", RAD_F32, { g.max_tok, TOPK });
            w.eoff = rad::arch::decl_b(&b, "eoff", RAD_I32, { NE_R + 1 });
            w.ecnt = rad::arch::decl_b(&b, "ecnt", RAD_I32, { NE_R });
            w.sorted = rad::arch::decl_b(&b, "sorted", RAD_I32, { ROWS * TOPK });
            w.inv = rad::arch::decl_b(&b, "inv", RAD_I32, { ROWS * TOPK });
            w.egu = rad::arch::decl_b(&b, "egu", RAD_BF16, { ROWS * TOPK, 2 * FF_EXP });
            w.eff.x = rad::arch::decl_b(&b, "eff", RAD_BF16, { ROWS * TOPK, FF_EXP });
            w.edn = rad::arch::decl_b(&b, "edn", RAD_BF16, { ROWS * TOPK, E });
            w.sgu = rad::arch::decl_b(&b, "sgu", RAD_BF16, { g.max_tok, 2 * SH_R });
            w.sff.x = rad::arch::decl_b(&b, "sff", RAD_BF16, { g.max_tok, SH_R });
            w.sout = rad::arch::decl_b(&b, "sout", RAD_BF16, { g.max_tok, E });
            w.sgate = rad::arch::decl_b(&b, "sgate", RAD_BF16, { g.max_tok, 1 });

            MoeQKTQ moe{};
            assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
            assert(moe.sh_gu_ktq == (sh_ktq != 0));
            assert(moe.sh_dn_ktq == (sh_ktq != 0));
            int down_maps = 0;
            for (const auto& mp : b.maps)
                if (mp.declared == "blk.0.ffn_down_shexp.weight") ++down_maps;
            assert(down_maps <= 1);

            auto k = rad_fake::kit(b, { 4 }, {});
            RadCtx c{};
            c.b = &b; c.batch = &k->b; c.rank = 0; c.world = world;
            moe.step(&c, &k->b);
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
        }
    }
    std::printf("  -> OK\n");
}

static void test_hyv4flash_ffn_shared_side() {
    std::printf("[TEST] Checking hyv4flash::Ffn shared_side wiring, writes_own_only, and mark_concurrent...\n");
    using hyv4flash::Codes;
    using hyv4flash::CodesScope;
    using hyv4flash::Ffn;
    using hyv4flash::MoeWire;
    using hyv4flash::Shape;
    using rad::arch::Geom;
    using rad::arch::Names;
    using rad::ktq::MoeQKTQ;

    auto make_shape = [](int world, int rank, int64_t n_embd = 512, int64_t sh_ff = 1024) {
        Shape s{};
        s.n_layer = 2;
        s.n_embd = n_embd;
        s.latent = 256;
        s.n_ff = 1024;
        s.n_expert = 8;
        s.n_ff_exp = 256;
        s.n_ff_shared = sh_ff;
        s.top_k = 4;
        s.route_scale = 1.0;
        s.norm_topk = 1;
        s.is_moe = { 0, 1 };
        s.is_sliding = { 0, 0 };
        s.world = world;
        s.rank = rank;
        s.n_ff_r = s.n_ff / world;
        s.n_ff_shared_r = s.n_ff_shared / world;
        s.n_expert_r = s.n_expert / world;
        s.expert_base = (int64_t)rank * s.n_expert_r;
        s.n_ff_exp_r = s.n_ff_exp;
        s.experts_whole = true;
        return s;
    };

    auto add_routed_ktq = [](RadBuilder& b, int64_t ne, int64_t ff_exp, int64_t latent) {
        RadEncoding enc_gu{}, enc_dn{};
        assert(ktqi_encoding_make(64, KTQI_CB_MAD, 1, 2 * ff_exp, latent, &enc_gu) == RAD_OK);
        assert(ktqi_encoding_make(64, KTQI_CB_MAD, 0, latent, ff_exp, &enc_dn) == RAD_OK);
        for (int64_t e = 0; e < ne; ++e) {
            const std::string gun = "blk.1.ffn_gate_up_exps." + std::to_string(e) + ".weight";
            const std::string dnn = "blk.1.ffn_down_exps." + std::to_string(e) + ".weight";
            b.encs.push_back({ gun, enc_gu });
            b.encs.push_back({ dnn, enc_dn });
            b.shapes[gun] = { 2 * ff_exp, latent };
            b.shapes[dnn] = { latent, ff_exp };
        }
    };

    auto has_conc = [](const RadBuilder& b, rad_buf buf) {
        for (rad_buf v : b.concurrent) if (v == buf) return true;
        return false;
    };

    const char* prev_env = std::getenv("RADIANCE_HY4_SHARED_SIDE");
    const bool had_env = prev_env != nullptr;
    const std::string saved_env = had_env ? prev_env : "";

    /* 1. TP1 / TP2 / TP4 with BF16 shared expert: shared_side == true, buffers concurrent, lint_step == 0. */
    unsetenv("RADIANCE_HY4_SHARED_SIDE");
    const int worlds[] = { 1, 2, 4 };
    for (int world : worlds) {
        RadBuilder b{};
        Names nm;
        Shape s = make_shape(world, 0);
        add_routed_ktq(b, s.n_expert, s.n_ff_exp, s.latent);

        Geom g{};
        g.n_embd = s.n_embd;
        g.max_tok = 32;
        g.dtype = "bf16";
        g.w_bf16 = true;
        g.world = world;
        g.rank = 0;

        Codes codes{ &b, &nm, g.max_tok };
        CodesScope cscope(&codes);

        MoeQKTQ::Src src{};
        assert(Ffn::probe(&b, nm, s, 1, &src) == RAD_OK);
        Ffn::apply(s, src.cfg);
        MoeWire mw{};
        assert(mw.declare(&b, nm, s, g, Ffn::arm(src)) == RAD_OK);

        const rad_buf xf = rad::arch::decl_b(&b, "xf", RAD_BF16, { g.max_tok, s.n_embd }, RAD_BUF_PERSIST);
        const rad_buf yf = rad::arch::decl_b(&b, "yf", RAD_BF16, { g.max_tok, s.n_embd }, RAD_BUF_PERSIST);
        Ffn ffn{};
        assert(ffn.declare(&b, nm, s, g, 1, xf, yf, mw, 0, nullptr, 0, &src, nullptr, &mw.sff) == RAD_OK);
        assert(ffn.shared.writes_own_only());
        assert(ffn.shared_side);
        assert(has_conc(b, ffn.w.sgu));
        assert(has_conc(b, ffn.w.sout));
        assert(has_conc(b, mw.sff));

        auto k = rad_fake::kit(b, { 4 }, {});
        RadCtx c{};
        c.b = &b; c.batch = &k->b; c.rank = 0; c.world = world;
        assert(ffn.step(&c, &k->b));

        /* Shared gate_up (gemm_nt) is issued after moe_ktq_gate_up and before lat_out (gemm_nt);
         * GlmRouter issues gemm_nt_f32. */
        const int i_exp_gu = find_issue_idx(b, c, KTQI_OP_MOE_GU);
        const int i_exp_dn = find_issue_idx(b, c, KTQI_OP_MOE_DN);
        const int i_sh_gu = find_issue_idx(b, c, "gemm_nt", 1); /* 0: lat_in, 1: sh_gu */
        const int i_sh_act = find_issue_idx(b, c, "silu_mul");
        const int i_sh_dn = find_issue_idx(b, c, "gemm_nt", 2); /* 2: sh_dn */
        const int i_lat_out = find_issue_idx(b, c, "gemm_nt", 3); /* 3: lat_out */
        assert(i_exp_gu >= 0 && i_sh_gu > i_exp_gu && i_sh_act > i_sh_gu && i_exp_dn > i_sh_act);
        assert(i_sh_dn > i_exp_dn && i_lat_out > i_sh_dn);
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);

        /* Ffn::body stays sequential (side == nullptr) and lint-clean. */
        RadCtx cb{};
        cb.b = &b; cb.batch = &k->b; cb.rank = 0; cb.world = world;
        ffn.body(&cb, k->b.n_tok, 0, k->b.n_tok);
        const int ib_exp_dn = find_issue_idx(b, cb, KTQI_OP_MOE_DN);
        const int ib_lat_out = find_issue_idx(b, cb, "gemm_nt", 1); /* 0: lat_in, 1: lat_out */
        const int ib_sh_gu = find_issue_idx(b, cb, "gemm_nt", 2);   /* 2: sh_gu */
        assert(ib_exp_dn >= 0 && ib_lat_out > ib_exp_dn && ib_sh_gu > ib_lat_out);
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &cb })) == 0);
    }

    /* 2. IQR fed shared expert (folded M <= 16 and unfolded M > 16): shared_side == true. */
    {
        RadBuilder b{};
        Names nm;
        Shape s = make_shape(2, 0, 512, 1024);
        add_routed_ktq(b, s.n_expert, s.n_ff_exp, s.latent);
        const RadEncoding enc_iqr = make_iqr_trellis_enc();
        b.encs.push_back({ "blk.1.ffn_latent_in.weight", enc_iqr });
        b.encs.push_back({ "blk.1.ffn_gate_up_shexp.weight", enc_iqr });
        b.encs.push_back({ "blk.1.ffn_down_shexp.weight", enc_iqr });

        Geom g{};
        g.n_embd = s.n_embd;
        g.max_tok = 32;
        g.dtype = "bf16";
        g.w_bf16 = true;
        g.world = 2;
        g.rank = 0;

        Codes codes{ &b, &nm, g.max_tok };
        CodesScope cscope(&codes);

        MoeQKTQ::Src src{};
        assert(Ffn::probe(&b, nm, s, 1, &src) == RAD_OK);
        Ffn::apply(s, src.cfg);
        MoeWire mw{};
        assert(mw.declare(&b, nm, s, g, Ffn::arm(src)) == RAD_OK);

        const rad_buf xf = rad::arch::decl_b(&b, "xf", RAD_BF16, { g.max_tok, s.n_embd }, RAD_BUF_PERSIST);
        const rad_buf yf = rad::arch::decl_b(&b, "yf", RAD_BF16, { g.max_tok, s.n_embd }, RAD_BUF_PERSIST);
        Ffn ffn{};
        assert(ffn.declare(&b, nm, s, g, 1, xf, yf, mw, 0, nullptr, 0, &src, nullptr, &mw.sff) == RAD_OK);
        assert(!mw.sff);
        assert(ffn.shared.gate_up.fed && ffn.shared.down.fed);
        assert(ffn.shared.writes_own_only());
        assert(ffn.shared_side);
        assert(has_conc(b, ffn.w.sgu));
        assert(has_conc(b, ffn.w.sout));
        assert(has_conc(b, ffn.shared.ff.q8));
        assert(has_conc(b, ffn.shared.ff.s8));

        /* Folded path (T = 4 <= gated_rows): stage 0 runs gemm_nt_q_gated, stage 1 is no-op, stage 2 runs down. */
        {
            auto k = rad_fake::kit(b, { 4 }, {});
            RadCtx c{};
            c.b = &b; c.batch = &k->b; c.rank = 0; c.world = 2;
            assert(ffn.step(&c, &k->b));
            const int i_exp_gu = find_issue_idx(b, c, KTQI_OP_MOE_GU);
            const int i_folded = find_issue_idx(b, c, "gemm_nt_q_gated");
            const int i_exp_dn = find_issue_idx(b, c, KTQI_OP_MOE_DN);
            const int i_sh_dn = find_issue_idx(b, c, "gemm_nt_q", 1); /* 0: lat_in, 1: sh_dn */
            const int i_lat_out = find_issue_idx(b, c, "gemm_nt", 0); /* 0: lat_out */
            assert(i_exp_gu >= 0 && i_folded > i_exp_gu && i_exp_dn > i_folded);
            assert(i_sh_dn > i_exp_dn && i_lat_out > i_sh_dn);
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
        }

        /* Unfolded path (T = 20 > gated_rows): stage 0 gate_up, stage 1 gated_had_quant_i8g, stage 2 down. */
        {
            auto k = rad_fake::kit(b, {}, { 20 });
            RadCtx c{};
            c.b = &b; c.batch = &k->b; c.rank = 0; c.world = 2;
            assert(ffn.step(&c, &k->b));
            const int i_exp_gu = find_issue_idx(b, c, KTQI_OP_MOE_GU);
            const int i_sh_gu = find_issue_idx(b, c, "gemm_nt_q", 1); /* 0: lat_in, 1: sh_gu */
            const int i_act = find_issue_idx(b, c, "gated_had_quant_i8g");
            const int i_exp_dn = find_issue_idx(b, c, KTQI_OP_MOE_DN);
            const int i_sh_dn = find_issue_idx(b, c, "gemm_nt_q", 2); /* 2: sh_dn */
            assert(i_exp_gu >= 0 && i_sh_gu > i_exp_gu && i_act > i_sh_gu && i_exp_dn > i_act);
            assert(i_sh_dn > i_exp_dn);
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
        }
    }

    /* 3. Unfed IQR gate_up (lat_in BF16, shared IQR): writes_own_only() == false -> shared_side == false. */
    {
        RadBuilder b{};
        Names nm;
        Shape s = make_shape(1, 0);
        add_routed_ktq(b, s.n_expert, s.n_ff_exp, s.latent);
        const RadEncoding enc_iqr = make_iqr_trellis_enc();
        b.encs.push_back({ "blk.1.ffn_gate_up_shexp.weight", enc_iqr });
        b.encs.push_back({ "blk.1.ffn_down_shexp.weight", enc_iqr });

        Geom g{};
        g.n_embd = s.n_embd;
        g.max_tok = 16;
        g.dtype = "bf16";
        g.w_bf16 = true;
        Codes codes{ &b, &nm, g.max_tok };
        CodesScope cscope(&codes);

        MoeQKTQ::Src src{};
        assert(Ffn::probe(&b, nm, s, 1, &src) == RAD_OK);
        Ffn::apply(s, src.cfg);
        MoeWire mw{};
        assert(mw.declare(&b, nm, s, g, Ffn::arm(src)) == RAD_OK);

        const rad_buf xf = rad::arch::decl_b(&b, "xf", RAD_BF16, { g.max_tok, s.n_embd }, RAD_BUF_PERSIST);
        const rad_buf yf = rad::arch::decl_b(&b, "yf", RAD_BF16, { g.max_tok, s.n_embd }, RAD_BUF_PERSIST);
        Ffn ffn{};
        assert(ffn.declare(&b, nm, s, g, 1, xf, yf, mw, 0, nullptr, 0, &src, nullptr, &mw.sff) == RAD_OK);
        assert(!ffn.shared.writes_own_only());
        assert(!ffn.shared_side);
        assert(!has_conc(b, ffn.w.sout));
    }

    /* 4. RADIANCE_HY4_SHARED_SIDE=0 disables shared_side even when writes_own_only() is true. */
    {
        setenv("RADIANCE_HY4_SHARED_SIDE", "0", 1);
        RadBuilder b{};
        Names nm;
        Shape s = make_shape(1, 0);
        add_routed_ktq(b, s.n_expert, s.n_ff_exp, s.latent);

        Geom g{};
        g.n_embd = s.n_embd;
        g.max_tok = 16;
        g.dtype = "bf16";
        g.w_bf16 = true;
        Codes codes{ &b, &nm, g.max_tok };
        CodesScope cscope(&codes);

        MoeQKTQ::Src src{};
        assert(Ffn::probe(&b, nm, s, 1, &src) == RAD_OK);
        Ffn::apply(s, src.cfg);
        MoeWire mw{};
        assert(mw.declare(&b, nm, s, g, Ffn::arm(src)) == RAD_OK);

        const rad_buf xf = rad::arch::decl_b(&b, "xf", RAD_BF16, { g.max_tok, s.n_embd }, RAD_BUF_PERSIST);
        const rad_buf yf = rad::arch::decl_b(&b, "yf", RAD_BF16, { g.max_tok, s.n_embd }, RAD_BUF_PERSIST);
        Ffn ffn{};
        assert(ffn.declare(&b, nm, s, g, 1, xf, yf, mw, 0, nullptr, 0, &src, nullptr, &mw.sff) == RAD_OK);
        assert(ffn.shared.writes_own_only());
        assert(!ffn.shared_side);
        assert(!has_conc(b, ffn.w.sout));

        auto k = rad_fake::kit(b, { 4 }, {});
        RadCtx c{};
        c.b = &b; c.batch = &k->b; c.rank = 0; c.world = 1;
        assert(ffn.step(&c, &k->b));
        const int i_lat_out = find_issue_idx(b, c, "gemm_nt", 1); /* 0: lat_in, 1: lat_out */
        const int i_sh_gu = find_issue_idx(b, c, "gemm_nt", 2);   /* 2: sh_gu */
        assert(i_lat_out >= 0 && i_sh_gu > i_lat_out);
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
    }

    if (had_env) setenv("RADIANCE_HY4_SHARED_SIDE", saved_env.c_str(), 1);
    else unsetenv("RADIANCE_HY4_SHARED_SIDE");
    std::printf("  -> OK\n");
}

static void test_moe_ktqi_width_sharded() {
    std::printf("[TEST] Checking MoeQKTQ width-sharded KTQ experts and refusals...\n");
    using rad::arch::Geom;
    using rad::arch::Names;
    using rad::ktq::MoeQKTQ;

    auto make_gated_builder = [](int64_t ne, int64_t F_all, int64_t D) {
        RadBuilder b{};
        RadEncoding enc_gu{}, enc_dn{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * F_all, D, &enc_gu) == RAD_OK);
        assert(ktqi_encoding_make(64, KTQI_CB_MAD, 0, D, F_all, &enc_dn) == RAD_OK);
        for (int64_t e = 0; e < ne; ++e) {
            const std::string gun = "blk.0.ffn_gate_up_exps." + std::to_string(e) + ".weight";
            const std::string dnn = "blk.0.ffn_down_exps." + std::to_string(e) + ".weight";
            b.encs.push_back({ gun, enc_gu });
            b.encs.push_back({ dnn, enc_dn });
            b.shapes[gun] = { 2 * F_all, D };
            b.shapes[dnn] = { D, F_all };
        }
        return b;
    };

    auto make_wire = [](RadBuilder* b, const Geom& g, const MoeQKTQ::Config& c) {
        MoeQKTQ::Wire w{};
        w.x = rad::arch::decl_b(b, "x", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
        w.h.x = rad::arch::decl_b(b, "hx", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
        w.logits = rad::arch::decl_b(b, "logits", RAD_F32, { g.max_tok, c.n_expert_all });
        w.ids = rad::arch::decl_b(b, "ids", RAD_I32, { g.max_tok, c.top_k });
        w.ew = rad::arch::decl_b(b, "ew", RAD_F32, { g.max_tok, c.top_k });
        w.eoff = rad::arch::decl_b(b, "eoff", RAD_I32, { c.n_expert + 1 });
        w.ecnt = rad::arch::decl_b(b, "ecnt", RAD_I32, { c.n_expert });
        w.sorted = rad::arch::decl_b(b, "sorted", RAD_I32, { c.rows * c.top_k });
        w.inv = rad::arch::decl_b(b, "inv", RAD_I32, { c.rows * c.top_k });
        w.edn = rad::arch::decl_b(b, "edn", RAD_BF16, { c.rows * c.top_k, g.n_embd });
        return w;
    };

    /* 1. Gated width-sharded TP2 (F_all=1536 -> F=768, D=512). */
    {
        const int64_t NE = 8, F_all = 1536, F = 768, D = 512, TOPK = 4, ROWS = 16;
        RadBuilder b = make_gated_builder(NE, F_all, D);
        Names nm;
        Geom g{};
        g.n_embd = D;
        g.max_tok = 16;
        g.dtype = "bf16";
        g.w_bf16 = true;
        g.world = 2;
        g.rank = 1;

        MoeQKTQ::Src src{};
        src.cfg.n_expert = NE;
        src.cfg.n_expert_all = NE;
        src.cfg.expert_base = 0;
        src.cfg.probed_expert = 0;
        src.cfg.top_k = TOPK;
        src.cfg.n_ff_exp = F;
        src.cfg.sigmoid_router = 1;
        src.cfg.no_reduce = 1;
        src.cfg.rows = ROWS;
        src.norm = nullptr;
        src.shared = nullptr;
        src.router = "blk.0.ffn_gate_inp.weight";
        src.router_bias = "blk.0.exp_probs_b.bias";
        src.experts = "blk.0.experts";
        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        assert(src.cfg.expert_ktqi == 1);

        MoeQKTQ::Wire w = make_wire(&b, g, src.cfg);
        /* Explicit f16 prefill opt-out to test the f16 KtqNtPrep + aq_f16 fallback contract. */
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");

        assert((int)moe.ktq_bank.gu[0].size() == NE && (int)moe.ktq_bank.dn[0].size() == NE);
        for (int64_t i = 0; i < NE; ++i) {
            const RecWeight& gu_rec = b.weights[moe.ktq_bank.gu[0][(size_t)i] - 1];
            const RecWeight& gu_suh = b.weights[moe.ktq_bank.gu[1][(size_t)i] - 1];
            const RecWeight& gu_su1 = b.weights[moe.ktq_bank.gu[2][(size_t)i] - 1];
            const RecWeight& gu_svh = b.weights[moe.ktq_bank.gu[3][(size_t)i] - 1];
            assert(gu_rec.d.shard == RAD_SHARD_ROW && gu_rec.d.n_row_parts == 2);
            assert(gu_rec.d.row_parts[0] == F / 16 && gu_rec.d.row_parts[1] == F / 16);
            assert(gu_rec.d.shape[0] == (2 * F) / 16 && gu_rec.d.shape[1] == ktqi_row_words(D, 48));
            assert(gu_suh.d.shard == RAD_SHARD_NONE && gu_suh.d.n_row_parts == 0 && gu_suh.d.shape[1] == D);
            assert(gu_su1.d.shard == RAD_SHARD_NONE && gu_su1.d.n_row_parts == 0 && gu_su1.d.shape[1] == D);
            assert(gu_svh.d.shard == RAD_SHARD_ROW && gu_svh.d.n_row_parts == 2);
            assert(gu_svh.d.row_parts[0] == F && gu_svh.d.row_parts[1] == F && gu_svh.d.shape[0] == 2 * F);

            const RecWeight& dn_rec = b.weights[moe.ktq_bank.dn[0][(size_t)i] - 1];
            const RecWeight& dn_suh = b.weights[moe.ktq_bank.dn[1][(size_t)i] - 1];
            const RecWeight& dn_svh = b.weights[moe.ktq_bank.dn[2][(size_t)i] - 1];
            assert(dn_rec.d.shard == RAD_SHARD_COL && dn_rec.d.n_row_parts == 0);
            assert(dn_rec.d.shape[0] == D / 16 && dn_rec.d.shape[1] == ktqi_row_words(F, 64));
            assert(dn_suh.d.shard == RAD_SHARD_COL && dn_suh.d.n_row_parts == 0 && dn_suh.d.shape[1] == F);
            assert(dn_svh.d.shard == RAD_SHARD_NONE && dn_svh.d.n_row_parts == 0 && dn_svh.d.shape[0] == D);
        }

        auto k = rad_fake::kit(b, { 4 }, {});
        RadCtx c{};
        c.b = &b; c.batch = &k->b; c.rank = 1; c.world = 2;
        moe.step(&c, &k->b);
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
    }

    /* 2. Ungated width-sharded TP2 (F_all=512 -> F=256, D=1024). */
    {
        const int64_t NE = 8, F_all = 512, F = 256, D = 1024, TOPK = 4, ROWS = 16;
        RadBuilder b{};
        RadEncoding enc_up{}, enc_dn{};
        assert(ktqi_encoding_make(64, KTQI_CB_MAD, 0, F_all, D, &enc_up) == RAD_OK);
        assert(ktqi_encoding_make(64, KTQI_CB_MAD, 0, D, F_all, &enc_dn) == RAD_OK);
        for (int64_t e = 0; e < NE; ++e) {
            const std::string upn = "blk.0.ffn_up_exps." + std::to_string(e) + ".weight";
            const std::string dnn = "blk.0.ffn_down_exps." + std::to_string(e) + ".weight";
            b.encs.push_back({ upn, enc_up });
            b.encs.push_back({ dnn, enc_dn });
            b.shapes[upn] = { F_all, D };
            b.shapes[dnn] = { D, F_all };
        }
        Names nm;
        Geom g{};
        g.n_embd = D;
        g.max_tok = 16;
        g.dtype = "bf16";
        g.w_bf16 = true;
        g.world = 2;
        g.rank = 0;

        MoeQKTQ::Src src{};
        src.cfg.n_expert = NE;
        src.cfg.n_expert_all = NE;
        src.cfg.top_k = TOPK;
        src.cfg.n_ff_exp = F;
        src.cfg.ungated = 1;
        src.cfg.sigmoid_router = 1;
        src.cfg.no_reduce = 1;
        src.cfg.rows = ROWS;
        src.norm = nullptr;
        src.shared = nullptr;
        src.router = "blk.0.ffn_gate_inp.weight";
        src.router_bias = "blk.0.exp_probs_b.bias";
        src.experts = "blk.0.experts";
        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);

        MoeQKTQ::Wire w = make_wire(&b, g, src.cfg);
        /* Explicit f16 prefill opt-out to test the f16 KtqNtPrep + aq_f16 fallback contract. */
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");

        for (int64_t i = 0; i < NE; ++i) {
            const RecWeight& up_rec = b.weights[moe.ktq_bank.gu[0][(size_t)i] - 1];
            const RecWeight& up_suh = b.weights[moe.ktq_bank.gu[1][(size_t)i] - 1];
            const RecWeight& up_svh = b.weights[moe.ktq_bank.gu[2][(size_t)i] - 1];
            assert(up_rec.d.shard == RAD_SHARD_ROW && up_rec.d.n_row_parts == 0 && up_rec.d.shape[0] == F / 16);
            assert(up_suh.d.shard == RAD_SHARD_NONE && up_suh.d.n_row_parts == 0 && up_suh.d.shape[1] == D);
            assert(up_svh.d.shard == RAD_SHARD_ROW && up_svh.d.n_row_parts == 0 && up_svh.d.shape[0] == F);

            const RecWeight& dn_rec = b.weights[moe.ktq_bank.dn[0][(size_t)i] - 1];
            const RecWeight& dn_suh = b.weights[moe.ktq_bank.dn[1][(size_t)i] - 1];
            const RecWeight& dn_svh = b.weights[moe.ktq_bank.dn[2][(size_t)i] - 1];
            assert(dn_rec.d.shard == RAD_SHARD_COL && dn_rec.d.n_row_parts == 0);
            assert(dn_suh.d.shard == RAD_SHARD_COL && dn_suh.d.n_row_parts == 0 && dn_suh.d.shape[1] == F);
            assert(dn_svh.d.shard == RAD_SHARD_NONE && dn_svh.d.n_row_parts == 0 && dn_svh.d.shape[0] == D);
        }
    }

    /* 3. TP1 keeps RAD_SHARD_NONE and n_row_parts == 0; EP keeps RAD_SHARD_NONE on all planes. */
    {
        const int64_t NE = 8, F_all = 512, D = 512, TOPK = 4, ROWS = 16;
        RadBuilder b = make_gated_builder(NE, F_all, D);
        Names nm;
        Geom g{};
        g.n_embd = D; g.max_tok = 16; g.dtype = "bf16"; g.w_bf16 = true; g.world = 1; g.rank = 0;
        MoeQKTQ::Src src{};
        src.cfg.n_expert = NE; src.cfg.n_expert_all = NE; src.cfg.top_k = TOPK; src.cfg.n_ff_exp = F_all;
        src.cfg.sigmoid_router = 1; src.cfg.no_reduce = 1; src.cfg.rows = ROWS;
        src.router = "blk.0.ffn_gate_inp.weight"; src.router_bias = "blk.0.exp_probs_b.bias";
        src.experts = "blk.0.experts";
        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        MoeQKTQ::Wire w = make_wire(&b, g, src.cfg);
        /* Explicit f16 prefill opt-out to test the f16 KtqNtPrep + aq_f16 fallback contract. */
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        for (int p = 0; p < 4; ++p)
            assert(b.weights[moe.ktq_bank.gu[p][0] - 1].d.shard == RAD_SHARD_NONE &&
                   b.weights[moe.ktq_bank.gu[p][0] - 1].d.n_row_parts == 0);
        for (int p = 0; p < 3; ++p)
            assert(b.weights[moe.ktq_bank.dn[p][0] - 1].d.shard == RAD_SHARD_NONE &&
                   b.weights[moe.ktq_bank.dn[p][0] - 1].d.n_row_parts == 0);
    }
    {
        const int64_t NE = 8, F_all = 512, D = 512, TOPK = 4, ROWS = 16;
        RadBuilder b = make_gated_builder(NE, F_all, D);
        Names nm;
        Geom g{};
        g.n_embd = D; g.max_tok = 16; g.dtype = "bf16"; g.w_bf16 = true; g.world = 2; g.rank = 1;
        MoeQKTQ::Src src{};
        src.cfg.n_expert = NE / 2; src.cfg.n_expert_all = NE; src.cfg.expert_base = NE / 2;
        src.cfg.probed_expert = src.cfg.expert_base;
        src.cfg.top_k = TOPK; src.cfg.n_ff_exp = F_all;
        src.cfg.sigmoid_router = 1; src.cfg.no_reduce = 1; src.cfg.rows = ROWS;
        src.router = "blk.0.ffn_gate_inp.weight"; src.router_bias = "blk.0.exp_probs_b.bias";
        src.experts = "blk.0.experts";
        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        MoeQKTQ::Wire w = make_wire(&b, g, src.cfg);
        /* Explicit f16 prefill opt-out to test the f16 KtqNtPrep + aq_f16 fallback contract. */
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        for (int p = 0; p < 4; ++p)
            assert(b.weights[moe.ktq_bank.gu[p][0] - 1].d.shard == RAD_SHARD_NONE &&
                   b.weights[moe.ktq_bank.gu[p][0] - 1].d.n_row_parts == 0);
        for (int p = 0; p < 3; ++p)
            assert(b.weights[moe.ktq_bank.dn[p][0] - 1].d.shard == RAD_SHARD_NONE);
    }

    /* 4. Refusals: ff_hi > 0 (2-class without ff_hi4), and n_ff_exp % 128 != 0;
     *    4-class _mod4 (ff_hi4 > 0) is supported via ktq_bank.declare_mod4(). */
    auto expect_refusal = [&](int64_t F, bool set_hi2, bool set_hi4, int want_rc) {
        const int64_t NE = 8, D = 512, TOPK = 4, ROWS = 16;
        RadBuilder b = make_gated_builder(NE, 768, D);
        Names nm;
        Geom g{};
        g.n_embd = D; g.max_tok = 16; g.dtype = "bf16"; g.w_bf16 = true; g.world = 4; g.rank = 0;
        MoeQKTQ::Src src{};
        src.cfg.n_expert = NE; src.cfg.n_expert_all = NE; src.cfg.top_k = TOPK; src.cfg.n_ff_exp = F;
        if (set_hi2) {
            src.cfg.ff_lo[0] = 0; src.cfg.ff_hi[0] = F;
            src.cfg.ff_lo[1] = 0; src.cfg.ff_hi[1] = F;
        }
        if (set_hi4) {
            src.cfg.n_ff_exp_full = 768;
            for (int q = 0; q < 4; ++q) { src.cfg.ff_lo4[q] = 0; src.cfg.ff_hi4[q] = F; }
        }
        src.cfg.sigmoid_router = 1; src.cfg.no_reduce = 1; src.cfg.rows = ROWS;
        src.router = "blk.0.ffn_gate_inp.weight"; src.router_bias = "blk.0.exp_probs_b.bias";
        src.experts = "blk.0.experts";
        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        MoeQKTQ::Wire w = make_wire(&b, g, src.cfg);
        MoeQKTQ moe{};
        const int rc = rad_fake::stderr_of_rc([&] {
            return moe.declare(&b, nm, g, 0, w, src, false, false);
        });
        assert(rc == want_rc);
    };
    expect_refusal(256, true, false, RAD_E_UNSUPPORTED);
    expect_refusal(256, false, true, RAD_OK);
    expect_refusal(192, false, false, RAD_E_INVAL);
    {
        RadBuilder b = make_gated_builder(8, 1024, 512);
        Names nm;
        Geom g{};
        g.n_embd = 512; g.max_tok = 16; g.dtype = "bf16"; g.w_bf16 = true; g.world = 4; g.rank = 0;
        MoeQKTQ::Src src{};
        src.cfg.n_expert = 8; src.cfg.n_expert_all = 8; src.cfg.top_k = 4; src.cfg.n_ff_exp = 256;
        src.cfg.sigmoid_router = 1; src.cfg.no_reduce = 1; src.cfg.rows = 16;
        src.router = "blk.0.ffn_gate_inp.weight"; src.router_bias = "blk.0.exp_probs_b.bias";
        src.experts = "blk.0.experts";
        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        MoeQKTQ::Wire w = make_wire(&b, g, src.cfg);
        /* Explicit f16 prefill opt-out to test the f16 KtqNtPrep + aq_f16 fallback contract. */
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        moe.c.n_ff_exp = 192;
        b.seen_bufs.erase("blk.0.moe_ktqi_h");
        assert(moe.declare_ktqi(&b, nm, 0, { 0, 1, 2, 3, 4, 5, 6, 7 }) == RAD_E_SHAPE);
    }

    std::printf("  -> OK\n");
}

static void test_moe_gather_q8() {
    std::printf("[TEST] Checking MoeQKTQ gather_q8 (moe_gather_inv_i8g 3R/3W + fallback)...\n");
    using rad::arch::Geom;
    using rad::arch::Names;
    using rad::ktq::MoeQKTQ;

    auto run_cfg = [](int64_t g8, int64_t top_k, bool declare_op) {
        const int64_t NE = 16, F = 256, D = 512, ROWS = 16;
        RadBuilder b{};
        if (!declare_op) b.undeclared.insert("moe_gather_inv_i8g");
        RadEncoding enc_gu{}, enc_dn{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * F, D, &enc_gu) == RAD_OK);
        assert(ktqi_encoding_make(64, KTQI_CB_MAD, 0, D, F, &enc_dn) == RAD_OK);
        for (int64_t e = 0; e < NE; ++e) {
            const std::string gun = "blk.0.ffn_gate_up_exps." + std::to_string(e) + ".weight";
            const std::string dnn = "blk.0.ffn_down_exps." + std::to_string(e) + ".weight";
            b.encs.push_back({ gun, enc_gu });
            b.encs.push_back({ dnn, enc_dn });
            b.shapes[gun] = { 2 * F, D };
            b.shapes[dnn] = { D, F };
        }
        Names nm;
        Geom g{};
        g.n_embd = D; g.max_tok = 32; g.dtype = "bf16"; g.w_bf16 = true; g.world = 1; g.rank = 0;

        MoeQKTQ::Src src{};
        src.cfg.n_expert = NE; src.cfg.n_expert_all = NE;
        src.cfg.top_k = top_k; src.cfg.n_ff_exp = F;
        src.cfg.sigmoid_router = 1; src.cfg.no_reduce = 1; src.cfg.rows = ROWS;
        src.norm = nullptr; src.shared = nullptr;
        src.router = "blk.0.ffn_gate_inp.weight";
        src.router_bias = "blk.0.exp_probs_b.bias";
        src.experts = "blk.0.experts";
        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);

        MoeQKTQ::Wire w{};
        w.x = rad::arch::decl_b(&b, "x", RAD_BF16, { g.max_tok, D }, RAD_BUF_PERSIST);
        w.h.x = rad::arch::decl_b(&b, "hx", RAD_BF16, { g.max_tok, D }, RAD_BUF_PERSIST);
        w.logits = rad::arch::decl_b(&b, "logits", RAD_F32, { g.max_tok, NE });
        w.ids = rad::arch::decl_b(&b, "ids", RAD_I32, { g.max_tok, top_k });
        w.ew = rad::arch::decl_b(&b, "ew", RAD_F32, { g.max_tok, top_k });
        w.eoff = rad::arch::decl_b(&b, "eoff", RAD_I32, { NE + 1 });
        w.ecnt = rad::arch::decl_b(&b, "ecnt", RAD_I32, { NE });
        w.sorted = rad::arch::decl_b(&b, "sorted", RAD_I32, { ROWS * top_k });
        w.inv = rad::arch::decl_b(&b, "inv", RAD_I32, { ROWS * top_k });
        w.edn = rad::arch::decl_b(&b, "edn", RAD_BF16, { ROWS * top_k, D });
        w.gather_q8 = rad::arch::decl_b(&b, "gq8", RAD_I8, { g.max_tok, D });
        w.gather_s8 = rad::arch::decl_b(&b, "gs8", RAD_F32, { g.max_tok, g8 > 0 ? D / g8 : 1 });
        w.gather_g8 = g8;

        /* Explicit f16 prefill opt-out to test the f16 KtqNtPrep + aq_f16 fallback contract. */
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        assert(b.asked_undeclared.empty());
        assert(moe.gather_inv);

        const bool expect_q8 = declare_op && (g8 == 128 || g8 == 256) && top_k == 16;
        assert(moe.gather_q8 == expect_q8);
        if (expect_q8) {
            const RecOp* go = rad_fake::find_op(b, "moe_gather_inv_i8g");
            assert(go && !rad_fake::find_op(b, "moe_gather_inv") && !rad_fake::find_op(b, "moe_gather"));
            assert(go->reads.size() == 3 && go->reads[0] == w.edn && go->reads[1] == w.ew && go->reads[2] == w.inv);
            assert(go->writes.size() == 3 && go->writes[0] == w.gather_q8 &&
                   go->writes[1] == w.gather_s8 && go->writes[2] == w.h.x);
            assert(rad_fake::pint(go, "group") == g8 && rad_fake::pint(go, "top_k") == 16 &&
                   rad_fake::pint(go, "n") == D && rad_fake::pstr(go, "dtype") == "bf16");
        } else {
            assert(!rad_fake::find_op(b, "moe_gather_inv_i8g"));
            assert(rad_fake::find_op(b, "moe_gather_inv") != nullptr);
        }

        /* Single-pass step (T = 4) and multi-pass step_rows (T = 24 > ROWS = 16). */
        auto kd = rad_fake::kit(b, { 4 }, {});
        RadCtx cd{};
        cd.b = &b; cd.batch = &kd->b; cd.rank = 0; cd.world = 1;
        moe.step(&cd, &kd->b);
        if (expect_q8) {
            const RecIssue* gi = rad_fake::issue_of(b, cd, "moe_gather_inv_i8g");
            assert(gi && gi->opd.size() == 6);
            assert(gi->opd[3].handle == w.gather_q8 && gi->opd[3].rows == 4 && gi->opd[3].offset == 0);
            assert(gi->opd[4].handle == w.gather_s8 && gi->opd[4].rows == 4 && gi->opd[4].offset == 0);
            assert(gi->opd[5].handle == w.h.x && gi->opd[5].rows == 4 && gi->opd[5].offset == 0);
        } else {
            assert(rad_fake::issue_of(b, cd, "moe_gather_inv") != nullptr);
        }
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &cd })) == 0);

        auto kp = rad_fake::kit(b, {}, { 24 });
        RadCtx cp{};
        cp.b = &b; cp.batch = &kp->b; cp.rank = 0; cp.world = 1;
        moe.step_rows(&cp, kp->b.n_tok);
        if (expect_q8) {
            const RecIssue* gi1 = rad_fake::issue_of(b, cp, "moe_gather_inv_i8g", 1);
            assert(gi1 && gi1->opd.size() == 6);
            assert(gi1->opd[3].handle == w.gather_q8 && gi1->opd[3].rows == 8 &&
                   gi1->opd[3].offset == 16 * D);
            assert(gi1->opd[4].handle == w.gather_s8 && gi1->opd[4].rows == 8 &&
                   gi1->opd[4].offset == 16 * (D / g8));
            assert(gi1->opd[5].handle == w.h.x && gi1->opd[5].rows == 8 &&
                   gi1->opd[5].offset == 16 * D);
        }
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &cp })) == 0);
    };

    run_cfg(256, 16, true);
    run_cfg(128, 16, true);
    run_cfg(256, 16, false);   /* undeclared op -> clean fallback to moe_gather_inv */
    run_cfg(64,  16, true);    /* unsupported group -> fallback to moe_gather_inv */
    run_cfg(256, 8,  true);    /* top_k != 16 -> fallback to moe_gather_inv */
    std::printf("  -> OK\n");
}

static void test_m1_hardening_contracts() {
    std::printf("[TEST] Checking M1 hardening contracts (KtqAq, ktq_fuse, MlpKTQ, KtqiMoeBank, MoeQKTQ)...\n");
    using namespace rad::arch;
    using namespace rad::ktq;

    /* 1. KtqAq::declare bounds, KtqAq::issue add=true guard, and aq_plane bounds */
    {
        const int64_t M = KTQI_AQ_MIN_ROWS;
        RadEncoding enc{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, 256, 256, &enc) == RAD_OK);
        RadBuilder b{};
        b.encs.push_back({ "blk.0.attn_q.weight", enc });
        const rad_buf x = decl_b(&b, "x", RAD_BF16, { M, 256 });
        const rad_buf y = decl_b(&b, "y", RAD_BF16, { M, 256 });
        const rad_buf res = decl_b(&b, "res", RAD_BF16, { M, 256 });
        const rad_weight w_norm = decl_w(&b, "blk.0.attn_norm.weight", RAD_F32, { 256 },
                                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        KtqDenseWeight wt{};
        assert(decl_ktq_weight(&b, "blk.0.attn_q.weight", 256, 256, RAD_SHARD_NONE, grp_layer(0), 0, nullptr, &wt) == RAD_OK);
        /* Force a8g128 path for KtqAq without metadata file */
        std::snprintf(wt.act, sizeof wt.act, "a8g128");
        KtqAqBuf ab{};
        ab.name = "aq";
        ab.rows = M;
        ab.width = ktq_aq_row_width({ { 256, 1 } });
        ab.name_xb = "aq_xb";
        ab.rows_xb = KTQI_AQ_XB_ISSUE_ROWS;
        ab.width_xb = ktq_aq_xb_row_width({ { 256, 1 } });

        KtqAq aq{};
        assert(aq.declare(nullptr, M, 256, "rmsnorm", 1e-6, 0.0, RAD_BF16, { &wt }, &ab, x, 0, w_norm, 0) == RAD_E_INVAL);
        assert(aq.declare(&b, 0, 256, "rmsnorm", 1e-6, 0.0, RAD_BF16, { &wt }, &ab, x, 0, w_norm, 0) == RAD_E_INVAL);
        assert(aq.declare(&b, M, 256, "rmsnorm", 1e-6, 0.0, RAD_BF16, { &wt }, &ab, x, 0, 0, 0) == RAD_E_INVAL);
        KtqAqBuf ab_small = ab;
        ab_small.rows = M - 1;
        assert(aq.declare(&b, M, 256, "rmsnorm", 1e-6, 0.0, RAD_BF16, { &wt }, &ab_small, x, 0, w_norm, 0) == RAD_E_INVAL);
        ab_small = ab;
        ab_small.width = 1;
        assert(aq.declare(&b, M, 256, "rmsnorm", 1e-6, 0.0, RAD_BF16, { &wt }, &ab_small, x, 0, w_norm, 0) == RAD_E_INVAL);
        ab_small = ab;
        ab_small.name = "aq_bad_xb";
        ab_small.width_xb = 1;
        assert(aq.declare(&b, M, 256, "rmsnorm", 1e-6, 0.0, RAD_BF16, { &wt }, &ab_small, x, 0, w_norm, 0) == RAD_E_INVAL);

        assert(aq.declare(&b, M, 256, "rmsnorm", 1e-6, 0.0, RAD_BF16, { &wt }, &ab, x, 0, w_norm, 0) == RAD_OK);
        assert(aq.op != 0);
        assert(!aq.xb_at(0) && !aq.xb_at(-1));
        assert(!aq.takes(0) && !aq.takes(-1));
        assert(!aq.res_at(0) && !aq.res_at(-1));
        assert(aq.xb_at(1) && aq.takes(1) && aq.takes(M));
        assert(decl_ktq_proj(&b, M, 256, 256, "bf16", wt, x, y, &aq, -1) == 0);
        assert(decl_ktq_proj(&b, M, 256, 256, "bf16", wt, x, y, &aq, 1) == 0);
        const rad_op proj = decl_ktq_proj(&b, M, 256, 256, "bf16", wt, x, y, &aq, 0);
        assert(proj != 0);

        RadCtx c{};
        auto k = rad_fake::kit(b, { (int)M }, {});
        c.b = &b; c.batch = &k->b;
        /* declare_res not yet called -> add=true must return nullptr instead of issuing op=0 */
        assert(aq.issue(&c, 0, false) == nullptr);
        assert(aq.issue(&c, -1, false) == nullptr);
        assert(aq.issue(&c, M, true) == nullptr);
        assert(aq.issue(&c, 1, true) == nullptr);
        assert(c.issues.empty());
        aq.declare_res(&b, res);
        assert(!aq.res_at(0) && aq.res_at(1) && aq.res_at(M));
        const KtqAq* used = aq.issue(&c, M, true);
        assert(used == &aq);
        assert(c.issues.size() == 1 && c.issues[0].n == M);
        issue_ktq_proj_rows(&c, proj, M, 0, wt, x, 256, y, 256, used);
        assert(c.issues.size() == 2 && c.issues[1].n == M);
        const KtqAq* used_xb = aq.issue(&c, 1, true);
        assert(used_xb == &aq);
        assert(c.issues.size() == 3 && c.issues[2].n == 1);

        /* R16 + world > 1 shape check must validate declared shape before replication override */
        RadEncoding enc_r16{};
        assert(ktqi_encoding_make_r16(48, KTQI_CB_MAD, 0, 512, 256, &enc_r16) == RAD_OK);
        RadBuilder b_r16{};
        b_r16.encs.push_back({ "output.weight", enc_r16 });
        KtqDenseWeight wt_r16{};
        assert(decl_ktq_weight(&b_r16, "output.weight", 256, 128, RAD_SHARD_ROW, grp_model(),
                                0, nullptr, &wt_r16, 2) == RAD_E_SHAPE);
        assert(decl_ktq_weight(&b_r16, "output.weight", 128, 256, RAD_SHARD_ROW, grp_model(),
                                0, nullptr, &wt_r16, 2) == RAD_E_SHAPE);
        assert(decl_ktq_weight(&b_r16, "output.weight", 256, 256, RAD_SHARD_ROW, grp_model(),
                                0, nullptr, &wt_r16, 2) == RAD_OK);
        assert(wt_r16.r16 == 1 && wt_r16.replicated);

        /* KtqAq::issue_rows issues op_f16 for n < min_rows even when op != 0. */
        RadBuilder b_f16{};
        b_f16.encs.push_back({ "blk.0.attn_q.weight", enc });
        const rad_buf x_f = decl_b(&b_f16, "x", RAD_BF16, { M, 256 });
        const rad_weight wn_f = decl_w(&b_f16, "blk.0.attn_norm.weight", RAD_F32, { 256 },
                                       RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        KtqDenseWeight wt_f{};
        assert(decl_ktq_weight(&b_f16, "blk.0.attn_q.weight", 256, 256, RAD_SHARD_NONE, grp_layer(0), 0, nullptr, &wt_f) == RAD_OK);
        std::snprintf(wt_f.act, sizeof wt_f.act, "a8g128");
        KtqAqBuf ab_f{};
        ab_f.name = "aq";
        ab_f.rows = M;
        ab_f.width = ktq_aq_row_width({ { 256, 1 } });
        ab_f.name_xb = "aq_xb";
        ab_f.rows_xb = KTQI_AQ_XB_ISSUE_ROWS;
        ab_f.width_xb = ktq_aq_xb_row_width({ { 256, 1 } });
        ab_f.name_f16 = "aq_f16";
        ab_f.rows_f16 = M - 1;
        ab_f.width_f16 = ktq_aq_f16_row_width({ { 256, 1 } });
        KtqAq aq_f{};
        assert(aq_f.declare(&b_f16, M, 256, "rmsnorm", 1e-6, 0.0, RAD_BF16, { &wt_f }, &ab_f, x_f, 0, wn_f, 0) == RAD_OK);
        assert(aq_f.op != 0 && aq_f.op_f16 != 0 && aq_f.op_xb != 0);
        auto k_f = rad_fake::kit(b_f16, {}, { (int)M });
        RadCtx cf{};
        cf.b = &b_f16; cf.batch = &k_f->b;
        assert(aq_f.issue_rows(&cf, 0, 1) == nullptr);
        assert(aq_f.issue_rows(&cf, 0, 4) == &aq_f);
        assert(cf.issues.size() == 1 && cf.issues[0].op == aq_f.op_f16);
        assert(aq_f.issue_rows(&cf, 0, M) == &aq_f);
        assert(cf.issues.size() == 2 && cf.issues[1].op == aq_f.op);
    }

    /* 2. ktq_fuse.h hoisted helpers and RAD_ISSUE_N band sizing */
    {
        RadBuilder b{};
        Geom g{};
        g.n_embd = 256; g.max_tok = 8; g.world = 2; g.dtype = "bf16"; g.eps = 1e-6; g.wadd = 0.0;
        const rad_buf x = decl_b(&b, "x", RAD_BF16, { 8, 256 });
        const rad_buf h = decl_b(&b, "h", RAD_BF16, { 8, 256 });
        const rad_buf dst = decl_b(&b, "dst", RAD_BF16, { 8, 256 });
        const rad_weight w_n = decl_w(&b, "norm.w", RAD_F32, { 256 },
                                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        assert(decl_addnorm_to(&b, g, 0.0, w_n, x, h, dst) != 0);
        assert(decl_ar_rmsnorm(&b, g, w_n, h, x, dst) != 0);
        Geom g1 = g; g1.world = 1;
        assert(decl_ar_rmsnorm(&b, g1, w_n, h, x, dst) == 0);
        b.undeclared.insert("ar_rmsnorm");
        assert(decl_ar_rmsnorm(&b, g, w_n, h, x, dst) == 0);

        const rad_op op_norm = rw(&b, RAD_OP(&b, "rmsnorm", RAD_PARAMS(RAD_RANGE("M", 1, 8), RAD_INT("n", 256), RAD_F64("eps", 1e-6), RAD_F64("wadd", 0.0), RAD_STR("dtype", "bf16")), RAD_WEIGHTS(w_n)), { x }, { h });
        const rad_op op_add = rw(&b, RAD_OP(&b, "add", RAD_PARAMS(RAD_RANGE("M", 1, 8), RAD_INT("n", 256), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), { x, h }, { x });
        const rad_op op_an = decl_addnorm(&b, g, 0.0, w_n, x, h);
        RadCtx c{};
        auto k = rad_fake::kit(b, { 8 }, {});
        c.b = &b; c.batch = &k->b;
        const KtqAq no_aq{};
        issue_in_norm(&c, 3, true, op_add, op_an, op_norm, no_aq, x, h, w_n);
        assert(c.issues.size() == 1 && c.issues[0].n == 3);
    }

    /* 3. MlpKTQ declare null check, pre-AR Beside prefetch, and lint_step == 0 */
    {
        RadBuilder b_bad{};
        b_bad.refuse.insert("silu_mul");
        Names nm;
        Geom g{};
        g.n_embd = 256; g.n_ff = 512; g.max_tok = 8; g.world = 2; g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.eps = 1e-6;
        MlpKTQ::Wire mw{};
        mw.x = decl_b(&b_bad, "x", RAD_BF16, { 8, 256 });
        mw.h = decl_b(&b_bad, "h", RAD_BF16, { 8, 256 });
        mw.gate_up = decl_b(&b_bad, "gu", RAD_BF16, { 8, 1024 });
        mw.ffn = decl_b(&b_bad, "ffn", RAD_BF16, { 8, 512 });
        MlpKTQ::Src ms{ "n.w", "g.w", "u.w", "d.w" };
        MlpKTQ mlp_bad{};
        assert(mlp_bad.declare(&b_bad, nm, g, 0, mw, ms) == RAD_E_INVAL);

        RadBuilder b{};
        MlpKTQ::Wire w{};
        w.x = decl_b(&b, "x", RAD_BF16, { 8, 256 });
        w.h = decl_b(&b, "h", RAD_BF16, { 8, 256 });
        w.gate_up = decl_b(&b, "gu", RAD_BF16, { 8, 1024 });
        w.ffn = decl_b(&b, "ffn", RAD_BF16, { 8, 512 });
        const rad_op op_seed = rw(&b, RAD_OP(&b, "fill",
                                             RAD_PARAMS(RAD_RANGE("M", 1, 8), RAD_INT("n", 256),
                                                        RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                                             RAD_NOWEIGHTS),
                                  {}, { w.x });
        MlpKTQ mlp{};
        assert(mlp.declare(&b, nm, g, 0, w, ms) == RAD_OK);
        mlp.pf_w = mlp.wt_gate_up.pf_weight();
        mlp.op_pf = decl_prefetch(&b, mlp.pf_w, 4096);
        assert(mlp.op_pf != 0);

        auto k = rad_fake::kit(b, { 5 }, {});
        RadCtx c{};
        c.b = &b; c.batch = &k->b; c.rank = 0; c.world = 2;
        RAD_ISSUE_N(&c, op_seed, 5, brows(w.x, 5));
        mlp.step(&c, &k->b, false, false);
        const int i_pf = find_issue_idx(b, c, "prefetch");
        const int i_ar = find_issue_idx(b, c, "all_reduce");
        assert(i_pf >= 0 && i_ar == i_pf + 1);
        assert(c.issues[(size_t)find_issue_idx(b, c, "silu_mul")].n == 5);
        assert(c.issues[(size_t)find_issue_idx(b, c, "add")].n == 5);
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);

        RadCtx c_rows{};
        c_rows.b = &b; c_rows.batch = &k->b; c_rows.rank = 0; c_rows.world = 2;
        RAD_ISSUE_N(&c_rows, op_seed, 3, brows(w.x, 3));
        const MlpKTQ::Beside bs{ mlp.op_pf, mlp.pf_w, 1 };
        mlp.step_rows(&c_rows, 3, false, false, &bs);
        assert(c_rows.issues[(size_t)find_issue_idx(b, c_rows, "silu_mul")].n == 3);
        assert(c_rows.issues[(size_t)find_issue_idx(b, c_rows, "add")].n == 3);
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c_rows })) == 0);

        /* MlpKTQ: prep_in coexists with aq_in (int8_verify == 0) and prep_down fuses silu_mul (single plane). */
        RadEncoding enc_k{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 1024, 256, &enc_k) == RAD_OK);
        RadEncoding enc_kd{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, 256, 512, &enc_kd) == RAD_OK);
        RadBuilder bm{};
        bm.encs.push_back({ "blk.0.ffn_gate_up.weight", enc_k });
        bm.encs.push_back({ "blk.0.ffn_down.weight", enc_kd });
        const char* act_keys[] = { "ktq.act.blk.0.ffn_gate_up.weight" };
        const char* act_vals[] = { "a8g128" };
        RadModelMeta ameta{};
        ameta.n_kv = 1; ameta.kv_key = act_keys; ameta.kv_val = act_vals;
        KtqActScope ascope(&ameta, "ktq_m1_mlp_prep");
        Geom gm{};
        gm.n_embd = 256; gm.n_ff = 512; gm.max_tok = 256; gm.world = 1; gm.dtype = "bf16"; gm.act_dtype = RAD_BF16; gm.eps = 1e-6;
        KtqAqBuf aqm{};
        aqm.name = "aq"; aqm.rows = gm.max_tok; aqm.width = ktq_aq_row_width({ { gm.n_embd, 2 }, { gm.n_ff, 1 } });
        aqm.name_xb = "aq_xb"; aqm.rows_xb = KTQI_AQ_XB_ISSUE_ROWS; aqm.width_xb = ktq_aq_xb_row_width({ { gm.n_embd, 2 }, { gm.n_ff, 1 } });
        KtqNtPrepBuf npm{};
        npm.name = "nt_prep"; npm.rows = gm.max_tok; npm.width = ktq_nt_prep_row_width({ { gm.n_embd, 2 }, { gm.n_ff, 1 } });
        MlpKTQ::Wire wm{};
        wm.x = decl_b(&bm, "x", RAD_BF16, { gm.max_tok, gm.n_embd });
        wm.h = decl_b(&bm, "h", RAD_BF16, { gm.max_tok, gm.n_embd });
        wm.gate_up = decl_b(&bm, "gu", RAD_BF16, { gm.max_tok, 2 * gm.n_ff });
        wm.ffn = decl_b(&bm, "ffn", RAD_BF16, { gm.max_tok, gm.n_ff });
        wm.aq = &aqm;
        wm.nt_prep = &npm;
        const rad_op seed_m = rw(&bm, RAD_OP(&bm, "fill",
                                            RAD_PARAMS(RAD_RANGE("M", 1, gm.max_tok), RAD_INT("n", gm.n_embd),
                                                       RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                                            RAD_NOWEIGHTS),
                                 {}, { wm.x });
        MlpKTQ mlpm{};
        assert(mlpm.declare(&bm, nm, gm, 0, wm, ms) == RAD_OK);
        assert(mlpm.aq_in.op != 0 && mlpm.prep_in.op != 0);
        assert(mlpm.prep_down.op != 0 && mlpm.prep_down.pre_kind == KTQI_AQ_PRE_SILU_MUL);
        auto km = rad_fake::kit(bm, { 8 }, {});
        RadCtx cm{};
        cm.b = &bm; cm.batch = &km->b; cm.rank = 0; cm.world = 1;
        RAD_ISSUE_N(&cm, seed_m, 8, brows(wm.x, 8));
        mlpm.step(&cm, &km->b, false, false);
        assert(rad_fake::count_issued(rad_fake::issued_ops(bm, cm), "ktqi_nt_prep") == 2);
        assert(rad_fake::count_issued(rad_fake::issued_ops(bm, cm), "silu_mul") == 0);
        assert(rad_fake::report_lint(rad_fake::lint_step(bm, { &cm })) == 0);
    }

    /* 4. KtqiMoeBank bounds + issue null guard */
    {
        RadEncoding enc_gu{}, enc_dn{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 512, 256, &enc_gu) == RAD_OK);
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, 256, 256, &enc_dn) == RAD_OK);
        RadBuilder b{};
        b.encs.push_back({ "blk.0.ffn_gate_up_exps.", enc_gu });
        b.encs.push_back({ "blk.0.ffn_down_exps.", enc_dn });
        Names nm;
        KtqiMoeBank bank{};
        auto gid = [](int64_t e) { return e; };
        assert(bank.probe(&b, nm, 0, 2, 256, 256, false, gid) == RAD_OK);
        const rad_buf x = decl_b(&b, "x", RAD_BF16, { 4, 256 });
        const rad_buf s = decl_b(&b, "s", RAD_I32, { 8 });
        const rad_buf o = decl_b(&b, "o", RAD_I32, { 3 });
        const rad_buf h = decl_b(&b, "h", RAD_BF16, { 8, 256 });
        const rad_buf d = decl_b(&b, "d", RAD_BF16, { 8, 256 });
        assert(bank.declare(&b, nm, 0, 1, false, 2, 0, 4, 256, 256, false, 0.0, "", gid, x, s, o, h, d) == RAD_E_INVAL);
        assert(bank.declare(&b, nm, 0, 1, false, 2, 2, 0, 256, 256, false, 0.0, "", gid, x, s, o, h, d) == RAD_E_INVAL);
        assert(bank.declare(&b, nm, 0, 0, false, 2, 2, 4, 256, 256, false, 0.0, "", gid, x, s, o, h, d) == RAD_E_INVAL);
        assert(bank.declare(&b, nm, 0, 1, false, 2, 2, 4, 64, 256, false, 0.0, "", gid, x, s, o, h, d) == RAD_E_INVAL);
        assert(bank.declare(&b, nm, 0, 1, false, 2, 2, 4, 256, 64, false, 0.0, "", gid, x, s, o, h, d) == RAD_E_INVAL);
        assert(bank.declare(&b, nm, 0, 1, false, 2, 2, 4, 256, 256, false, 0.0, "", gid, x, s, o, h, d) == RAD_OK);
        RadCtx c{};
        c.b = &b;
        bank.issue(&c, bank.op_gu, 999, 2, 2, 4, brows(x, 4), s, o, brows(h, 4));
        assert(c.issues.empty());
    }

    /* 5. MoeQKTQ w.sgate == 0 (shared_ungated && shared_fp32_combine), pre-AR prefetch, 4-arg ckpt_cut */
    {
        RadEncoding enc_gu{}, enc_dn{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 1024, 256, &enc_gu) == RAD_OK);
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, 256, 512, &enc_dn) == RAD_OK);
        RadBuilder b{};
        b.encs.push_back({ "blk.0.ffn_gate_up_exps.", enc_gu });
        b.encs.push_back({ "blk.0.ffn_down_exps.", enc_dn });
        Names nm;
        Geom g{};
        g.n_embd = 256; g.max_tok = 24; g.world = 2; g.dtype = "bf16"; g.w_bf16 = true; g.eps = 1e-6;
        MoeQKTQ::Src src{};
        src.cfg.n_expert = 4; src.cfg.n_expert_all = 4; src.cfg.top_k = 2;
        src.cfg.n_ff_exp = 256; src.cfg.n_ff_shared = 256;
        src.cfg.shared_ungated = 1; src.cfg.shared_fp32_combine = 1;
        src.cfg.rows = 16; src.cfg.sigmoid_router = 1;
        src.norm = "blk.0.ffn_norm.weight";
        src.router = "blk.0.ffn_gate_inp.weight";
        src.router_bias = "blk.0.exp_probs_b.bias";
        src.experts = "blk.0.experts";
        src.shared = "blk.0.shared_expert";
        src.shared_gate = nullptr;

        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        assert(src.cfg.expert_ktqi == 1);

        MoeQKTQ::Wire w{};
        w.x = decl_b(&b, "x", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
        w.h.x = decl_b(&b, "hx", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
        w.logits = decl_b(&b, "logits", RAD_F32, { g.max_tok, src.cfg.n_expert_all });
        w.ids = decl_b(&b, "ids", RAD_I32, { g.max_tok, src.cfg.top_k });
        w.ew = decl_b(&b, "ew", RAD_F32, { g.max_tok, src.cfg.top_k });
        w.eoff = decl_b(&b, "eoff", RAD_I32, { src.cfg.n_expert + 1 });
        w.ecnt = decl_b(&b, "ecnt", RAD_I32, { src.cfg.n_expert });
        w.sorted = decl_b(&b, "sorted", RAD_I32, { src.cfg.rows * src.cfg.top_k });
        w.inv = decl_b(&b, "inv", RAD_I32, { src.cfg.rows * src.cfg.top_k });
        w.edn = decl_b(&b, "edn", RAD_BF16, { src.cfg.rows * src.cfg.top_k, g.n_embd });
        w.moe = decl_b(&b, "moe", RAD_BF16, { g.max_tok, g.n_embd });
        w.sgu = decl_b(&b, "sgu", RAD_BF16, { g.max_tok, 2 * src.cfg.n_ff_shared });
        w.sff.x = decl_b(&b, "sff", RAD_BF16, { g.max_tok, src.cfg.n_ff_shared });
        w.sout = decl_b(&b, "sout", RAD_BF16, { g.max_tok, g.n_embd });
        w.sgate = 0;
        const rad_op op_seed = rw(&b, RAD_OP(&b, "fill",
                                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                        RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                                             RAD_NOWEIGHTS),
                                  {}, { w.x });

        /* Explicit f16 prefill opt-out to test the f16 KtqNtPrep + aq_f16 fallback contract. */
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        assert(moe.has_shared && moe.op_sgate == 0);
        for (const rad_buf cb : b.concurrent) assert(cb != 0);

        moe.pf_w = moe.w_router;
        moe.op_pf = decl_prefetch(&b, moe.pf_w, 4096);
        assert(moe.op_pf != 0);

        {
            auto k = rad_fake::kit(b, { 4 }, {});
            RadCtx c{};
            c.b = &b; c.batch = &k->b; c.rank = 0; c.world = 2;
            RAD_ISSUE_N(&c, op_seed, 4, brows(w.x, 4));
            const MoeQKTQ::Beside bs{ nullptr, nullptr, moe.op_pf, moe.pf_w, 1 };
            moe.step(&c, &k->b, &bs, nullptr);
            const int i_pf = find_issue_idx(b, c, "prefetch");
            const int i_ar = find_issue_idx(b, c, "all_reduce");
            assert(i_pf >= 0 && i_ar == i_pf + 1);
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
        }
        {
            auto k = rad_fake::kit(b, {}, { 24 });
            int32_t ckpt_cu[3] = { 0, 12, 24 };
            k->b.ckpt_cut = 12;
            k->b.ckpt_cu = ckpt_cu;
            RadCtx c{};
            c.b = &b; c.batch = &k->b; c.rank = 0; c.world = 2;
            RAD_ISSUE_N(&c, op_seed, 24, brows(w.x, 24));
            const MoeQKTQ::Beside bs{};
            moe.step(&c, &k->b, &bs, nullptr);
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
        }
    }

    /* 6. MoeQKTQ shared-expert aq_sh_dn with f16-only band (op == 0 && op_f16 != 0) */
    {
        RadEncoding enc_exp_gu{}, enc_exp_dn{}, enc_gu{}, enc_dn{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 512, 256, &enc_exp_gu) == RAD_OK);
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, 256, 256, &enc_exp_dn) == RAD_OK);
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 1024, 256, &enc_gu) == RAD_OK);
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, 256, 512, &enc_dn) == RAD_OK);
        RadBuilder b{};
        b.encs.push_back({ "blk.0.ffn_gate_up_exps.", enc_exp_gu });
        b.encs.push_back({ "blk.0.ffn_down_exps.", enc_exp_dn });
        b.encs.push_back({ "blk.0.ffn_gate_up_shexp.", enc_gu });
        b.encs.push_back({ "blk.0.ffn_down_shexp.", enc_dn });
        Names nm;
        Geom g{};
        g.n_embd = 256; g.max_tok = 16; g.world = 1; g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.w_bf16 = true; g.eps = 1e-6;
        MoeQKTQ::Src src{};
        src.cfg.n_expert = 4; src.cfg.n_expert_all = 4; src.cfg.top_k = 2;
        src.cfg.n_ff_exp = 256; src.cfg.n_ff_shared = 512;
        src.cfg.shared_ungated = 1;
        src.cfg.rows = 16; src.cfg.sigmoid_router = 1;
        src.router = "blk.0.ffn_gate_inp.weight";
        src.router_bias = "blk.0.exp_probs_b.bias";
        src.experts = "blk.0.experts";
        src.shared = "blk.0.shared_expert";
        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);

        KtqAqBuf aqb{};
        aqb.name = "aq"; aqb.rows = g.max_tok; aqb.width = ktq_aq_row_width({ { 512, 1 } });
        aqb.name_f16 = "aq_f16"; aqb.rows_f16 = g.max_tok; aqb.width_f16 = ktq_aq_f16_row_width({ { 512, 1 } });
        aqb.allow_f16_weights = true;
        KtqNtPrepBuf npb{};
        npb.name = "nt_prep"; npb.rows = g.max_tok; npb.width = ktq_nt_prep_row_width({ { g.n_embd, 2 } });
        KtqAq dummy_aq{};
        MoeQKTQ::Wire w{};
        w.x = decl_b(&b, "x", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
        w.h.x = decl_b(&b, "hx", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
        w.logits = decl_b(&b, "logits", RAD_F32, { g.max_tok, src.cfg.n_expert_all });
        w.ids = decl_b(&b, "ids", RAD_I32, { g.max_tok, src.cfg.top_k });
        w.ew = decl_b(&b, "ew", RAD_F32, { g.max_tok, src.cfg.top_k });
        w.eoff = decl_b(&b, "eoff", RAD_I32, { src.cfg.n_expert + 1 });
        w.ecnt = decl_b(&b, "ecnt", RAD_I32, { src.cfg.n_expert });
        w.sorted = decl_b(&b, "sorted", RAD_I32, { src.cfg.rows * src.cfg.top_k });
        w.inv = decl_b(&b, "inv", RAD_I32, { src.cfg.rows * src.cfg.top_k });
        w.edn = decl_b(&b, "edn", RAD_BF16, { src.cfg.rows * src.cfg.top_k, g.n_embd });
        w.sgu = decl_b(&b, "sgu", RAD_BF16, { g.max_tok, 2 * src.cfg.n_ff_shared });
        w.sff.x = decl_b(&b, "sff", RAD_BF16, { g.max_tok, src.cfg.n_ff_shared });
        w.sout = decl_b(&b, "sout", RAD_BF16, { g.max_tok, g.n_embd });
        w.sgate = decl_b(&b, "sgate", RAD_BF16, { g.max_tok, 1 });
        w.aq = &aqb;
        w.aq_in = &dummy_aq;   /* not active -> must not suppress prep_sh_gu */
        w.nt_prep = &npb;
        const rad_op op_seed = rw(&b, RAD_OP(&b, "fill",
                                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                        RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                                             RAD_NOWEIGHTS),
                                  {}, { w.x, w.h.x });
        /* Explicit f16 prefill opt-out to test the f16 KtqNtPrep + aq_f16 fallback contract. */
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        assert(moe.prep_sh_gu.op != 0 && !moe.sh_gu_uses_aq_in);
        assert(moe.aq_sh_dn.op == 0 && moe.aq_sh_dn.op_f16 != 0);
        auto k = rad_fake::kit(b, { 4 }, {});
        RadCtx c{};
        c.b = &b; c.batch = &k->b; c.rank = 0; c.world = 1;
        RAD_ISSUE_N(&c, op_seed, 4, brows(w.x, 4), brows(w.h.x, 4));
        const MoeQKTQ::Beside bs{};
        moe.step(&c, &k->b, &bs, nullptr);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, c), "ktqi_nt_prep") == 1);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, c), KTQI_OP_ACTQ) == 1);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, c), "silu_mul") == 0);
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
    }

    std::printf("  -> OK\n");
}


static void test_ktq_dual_read_compat() {
    std::printf("[TEST] Checking KTQ dual-read compat (ktqi + legacy exl3i, ktq.act + exl3.act, env, C99 oracle)...\n");
    using namespace rad::arch;
    using namespace rad::ktq;

    /* 1. Encoding dual-read: canonical "ktqi" and legacy "exl3i" (regular, stacked, R16) */
    {
        RadEncoding e_ktq{}, e_leg{}, e_r16_leg{}, e_other{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 512, 256, &e_ktq) == RAD_OK);
        assert(std::strcmp(e_ktq.scheme, KTQI_SCHEME) == 0);
        assert(ktqi_encoding_is(&e_ktq) && !ktqi_encoding_is_legacy(&e_ktq));

        e_leg = e_ktq;
        rad_enc_copy_str(e_leg.scheme, KTQI_LEGACY_SCHEME);
        assert(ktqi_encoding_is(&e_leg) && ktqi_encoding_is_legacy(&e_leg));

        int m = 0, cb = -1, stacked = -1, r16 = -1;
        int64_t rows = 0, cols = 0;
        assert(ktqi_encoding_read_r16(&e_ktq, &m, &cb, &stacked, &rows, &cols, &r16) == RAD_OK);
        assert(m == 48 && cb == KTQI_CB_MAD && stacked == 1 && rows == 512 && cols == 256 && r16 == 0);

        m = 0; cb = -1; stacked = -1; r16 = -1; rows = 0; cols = 0;
        assert(ktqi_encoding_read_r16(&e_leg, &m, &cb, &stacked, &rows, &cols, &r16) == RAD_OK);
        assert(m == 48 && cb == KTQI_CB_MAD && stacked == 1 && rows == 512 && cols == 256 && r16 == 0);

        /* Legacy R16 head encoding */
        assert(ktqi_encoding_make_r16(64, KTQI_CB_MAD, 0, 512, 256, &e_r16_leg) == RAD_OK);
        rad_enc_copy_str(e_r16_leg.scheme, KTQI_LEGACY_SCHEME);
        assert(ktqi_encoding_read_r16(&e_r16_leg, &m, &cb, &stacked, &rows, &cols, &r16) == RAD_OK);
        assert(m == 64 && cb == KTQI_CB_MAD && stacked == 0 && rows == 512 && cols == 256 && r16 == 1);

        /* Malformed legacy "exl3i" is refused with RAD_E_FORMAT, unrelated scheme with RAD_E_UNSUPPORTED */
        RadEncoding e_bad = e_leg;
        rad_enc_copy_str(e_bad.transform, "unknown/h128/k3");
        assert(ktqi_encoding_read_r16(&e_bad, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) == RAD_E_FORMAT);

        rad_enc_clear(&e_other);
        rad_enc_copy_str(e_other.scheme, "affine");
        assert(!ktqi_encoding_is(&e_other));
        assert(ktqi_encoding_read_r16(&e_other, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) == RAD_E_UNSUPPORTED);
    }

    /* 2. Dense weight + activation metadata dual-read (ktq.act.* > exl3.act.*, never silent f16) */
    {
        const char* keys[] = {
            "ktq.act.blk.0.attn_q.weight",
            "exl3.act.blk.0.attn_k.weight",
            "ktq.act.blk.0.attn_v.weight",
            "exl3.act.blk.0.attn_v.weight",
            "exl3.act.blk.0.attn_bad.weight",
            "ktq.act.blk.0.attn_bad2.weight",
            "ktq.act.blk.0.attn_fp8g.weight",
            "ktq.act.blk.0.attn_fp8t.weight",
            "ktq.act.blk.0.attn_fp8bad.weight",
        };
        const char* vals[] = {
            "a8g128",
            "a8g128",
            "a8t",
            "a8g128",
            "bogus_mode",
            "a8g0128",
            "fp8g128",
            "fp8t",
            "fp8g100",
        };
        RadModelMeta meta{};
        meta.n_kv = (int)(sizeof keys / sizeof keys[0]);
        meta.kv_key = keys;
        meta.kv_val = vals;

        KtqActScope scope(&meta, "ktq_test");
        char act[KTQ_ACT_STR] = "";

        /* Default (RADIANCE_KTQ_PREFILL unset) keeps f16 body weights in exact f16; explicit i8g128 opts in. */
        unsetenv("RADIANCE_KTQ_PREFILL");
        unsetenv("RADIANCE_KTQ_FP8_PREFILL");
        assert(ktq_act_of("blk.0.absent.weight", act) == RAD_OK && std::strcmp(act, "f16") == 0);
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        assert(ktq_act_of("blk.0.absent.weight", act) == RAD_OK && std::strcmp(act, "f16") == 0);
        assert(ktq_act_of("blk.0.attn_q.weight", act) == RAD_OK && std::strcmp(act, "a8g128") == 0);
        assert(ktq_act_of("blk.0.attn_k.weight", act) == RAD_OK && std::strcmp(act, "a8g128") == 0);
        assert(ktq_act_of("blk.0.attn_v.weight", act) == RAD_OK && std::strcmp(act, "a8t") == 0);
        assert(ktq_act_of("blk.0.attn_fp8g.weight", act) == RAD_OK && std::strcmp(act, "fp8g128") == 0);
        assert(ktq_act_of("blk.0.attn_fp8t.weight", act) == RAD_OK && std::strcmp(act, "fp8t") == 0);
        assert(rad_fake::stderr_of_rc([&] { return ktq_act_of("blk.0.attn_bad.weight", act); }) == RAD_E_FORMAT);
        assert(rad_fake::stderr_of_rc([&] { return ktq_act_of("blk.0.attn_bad2.weight", act); }) == RAD_E_FORMAT);
        assert(rad_fake::stderr_of_rc([&] { return ktq_act_of("blk.0.attn_fp8bad.weight", act); }) == RAD_E_FORMAT);
        unsetenv("RADIANCE_KTQ_PREFILL");

        /* fp8g128 dense weight -> routes to ktqi_dense without ktqi_actq */
        {
            RadEncoding e_fp8{};
            assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, 256, 256, &e_fp8) == RAD_OK);
            RadBuilder bf{};
            bf.encs.push_back({ "blk.0.attn_fp8g.weight", e_fp8 });
            const rad_buf x = decl_b(&bf, "x", RAD_BF16, { 512, 256 });
            const rad_buf y = decl_b(&bf, "y", RAD_BF16, { 512, 256 });
            KtqDenseWeight wtf{};
            assert(decl_ktq_weight(&bf, "blk.0.attn_fp8g.weight", 256, 256, RAD_SHARD_NONE, grp_layer(0), 0, nullptr, &wtf) == RAD_OK);
            assert(wtf.is_ktq && wtf.is_ktqi && std::strcmp(wtf.act, "fp8g128") == 0);
            assert(!ktq_aq_weight(wtf));
            const rad_op op = decl_ktq_proj(&bf, 512, 256, 256, "bf16", wtf, x, y);
            assert(op != 0);
            const RecOp* ro = rad_fake::find_op(bf, KTQI_OP_NT);
            assert(ro && rad_fake::pstr(ro, "act") == "fp8g128" && rad_fake::pstr(ro, "rate") == "3");
            assert(rad_fake::find_op(bf, KTQI_OP_ACTQ) == nullptr);
        }

        /* Legacy exl3i dense weight + legacy exl3.act.* key -> declares ktqi_dense with act="a8g128" */
        RadEncoding e_leg{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, 256, 256, &e_leg) == RAD_OK);
        rad_enc_copy_str(e_leg.scheme, KTQI_LEGACY_SCHEME);
        RadBuilder b{};
        b.encs.push_back({ "blk.0.attn_k.weight", e_leg });
        const rad_buf x = decl_b(&b, "x", RAD_BF16, { 8, 256 });
        const rad_buf y = decl_b(&b, "y", RAD_BF16, { 8, 256 });
        KtqDenseWeight wt{};
        assert(decl_ktq_weight(&b, "blk.0.attn_k.weight", 256, 256, RAD_SHARD_NONE, grp_layer(0), 0, nullptr, &wt) == RAD_OK);
        assert(wt.is_ktq && wt.is_ktqi && std::strcmp(wt.act, "a8g128") == 0);
        const rad_op op = decl_ktq_proj(&b, 8, 256, 256, "bf16", wt, x, y);
        assert(op != 0);
        const RecOp* ro = rad_fake::find_op(b, KTQI_OP_NT);
        assert(ro && rad_fake::pstr(ro, "act") == "a8g128" && rad_fake::pstr(ro, "rate") == "3");
    }

    /* 2b. Wildcard ktq.act.* / exl3.act.* fallback and exact-weight override precedence */
    {
        const char* wkeys[] = {
            "ktq.act.*",
            "exl3.act.*",
            "ktq.act.blk.0.override_f16.weight",
            "exl3.act.blk.0.override_a8t.weight",
        };
        const char* wvals[] = {
            "a8g128",
            "f16",
            "f16",
            "a8t",
        };
        RadModelMeta wmeta{};
        wmeta.n_kv = (int)(sizeof wkeys / sizeof wkeys[0]);
        wmeta.kv_key = wkeys;
        wmeta.kv_val = wvals;
        KtqActScope wscope(&wmeta, "ktq_test");
        char act[KTQ_ACT_STR] = "";
        assert(ktq_act_of("blk.0.any_weight.weight", act) == RAD_OK && std::strcmp(act, "a8g128") == 0);
        assert(ktq_act_of("blk.0.override_f16.weight", act) == RAD_OK && std::strcmp(act, "f16") == 0);
        setenv("RADIANCE_KTQ_PREFILL", "i8g128", 1);
        assert(ktq_act_of("blk.0.override_f16.weight", act) == RAD_OK && std::strcmp(act, "i8g128") == 0);
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        assert(ktq_act_of("blk.0.override_f16.weight", act) == RAD_OK && std::strcmp(act, "f16") == 0);
        unsetenv("RADIANCE_KTQ_PREFILL");
        assert(ktq_act_of("blk.0.override_a8t.weight", act) == RAD_OK && std::strcmp(act, "a8t") == 0);

        const char* lkeys[] = { "exl3.act.*" };
        const char* lvals[] = { "a8g128" };
        RadModelMeta lmeta{};
        lmeta.n_kv = 1;
        lmeta.kv_key = lkeys;
        lmeta.kv_val = lvals;
        KtqActScope lscope(&lmeta, "ktq_test");
        assert(ktq_act_of("blk.1.any_weight.weight", act) == RAD_OK && std::strcmp(act, "a8g128") == 0);

        const char* bkeys[] = { "ktq.act.*" };
        const char* bvals[] = { "invalid_wildcard" };
        RadModelMeta bmeta{};
        bmeta.n_kv = 1;
        bmeta.kv_key = bkeys;
        bmeta.kv_val = bvals;
        KtqActScope bscope(&bmeta, "ktq_test");
        assert(rad_fake::stderr_of_rc([&] { return ktq_act_of("blk.2.any_weight.weight", act); }) == RAD_E_FORMAT);
    }

    /* 3. MoE routed + shared dual-read with legacy "exl3i" container encodings */
    {
        const int64_t NE = 4, F = 256, D = 256, TOPK = 2, ROWS = 8;
        RadEncoding enc_gu{}, enc_dn{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * F, D, &enc_gu) == RAD_OK);
        assert(ktqi_encoding_make(64, KTQI_CB_MAD, 0, D, F, &enc_dn) == RAD_OK);
        rad_enc_copy_str(enc_gu.scheme, KTQI_LEGACY_SCHEME);
        rad_enc_copy_str(enc_dn.scheme, KTQI_LEGACY_SCHEME);

        RadBuilder b{};
        for (int64_t e = 0; e < NE; ++e) {
            const std::string gun = "blk.0.ffn_gate_up_exps." + std::to_string(e) + ".weight";
            const std::string dnn = "blk.0.ffn_down_exps." + std::to_string(e) + ".weight";
            b.encs.push_back({ gun, enc_gu });
            b.encs.push_back({ dnn, enc_dn });
            b.shapes[gun] = { 2 * F, D };
            b.shapes[dnn] = { D, F };
        }
        b.encs.push_back({ "blk.0.ffn_gate_up_shexp.weight", enc_gu });
        b.encs.push_back({ "blk.0.ffn_down_shexp.weight", enc_dn });

        Names nm;
        Geom g{};
        g.n_embd = D; g.max_tok = 8; g.dtype = "bf16"; g.w_bf16 = true; g.world = 1; g.rank = 0;
        MoeQKTQ::Src src{};
        src.cfg.n_expert = NE; src.cfg.n_expert_all = NE; src.cfg.top_k = TOPK;
        src.cfg.n_ff_exp = F; src.cfg.n_ff_shared = F;
        src.cfg.sigmoid_router = 1; src.cfg.no_reduce = 1; src.cfg.rows = ROWS;
        src.router = "blk.0.ffn_gate_inp.weight";
        src.router_bias = "blk.0.exp_probs_b.bias";
        src.experts = "blk.0.experts";
        src.shared = "blk.0.shared_expert";
        src.shared_gate = "blk.0.shared_expert_gate.weight";

        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        assert(src.cfg.expert_ktqi == 1);

        MoeQKTQ::Wire w{};
        w.x = decl_b(&b, "x", RAD_BF16, { g.max_tok, D }, RAD_BUF_PERSIST);
        w.h.x = decl_b(&b, "hx", RAD_BF16, { g.max_tok, D }, RAD_BUF_PERSIST);
        w.logits = decl_b(&b, "logits", RAD_F32, { g.max_tok, NE });
        w.ids = decl_b(&b, "ids", RAD_I32, { g.max_tok, TOPK });
        w.ew = decl_b(&b, "ew", RAD_F32, { g.max_tok, TOPK });
        w.eoff = decl_b(&b, "eoff", RAD_I32, { NE + 1 });
        w.ecnt = decl_b(&b, "ecnt", RAD_I32, { NE });
        w.sorted = decl_b(&b, "sorted", RAD_I32, { ROWS * TOPK });
        w.inv = decl_b(&b, "inv", RAD_I32, { ROWS * TOPK });
        w.edn = decl_b(&b, "edn", RAD_BF16, { ROWS * TOPK, D });
        w.sgu = decl_b(&b, "sgu", RAD_BF16, { g.max_tok, 2 * F });
        w.sff.x = decl_b(&b, "sff", RAD_BF16, { g.max_tok, F });
        w.sout = decl_b(&b, "sout", RAD_BF16, { g.max_tok, D });
        w.sgate = decl_b(&b, "sgate", RAD_BF16, { g.max_tok, 1 });

        /* Explicit f16 prefill opt-out to test the f16 KtqNtPrep + aq_f16 fallback contract. */
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        assert(moe.sh_gu_ktq && moe.sh_dn_ktq);
        assert(rad_fake::find_op(b, KTQI_OP_MOE_GU) != nullptr);
        assert(rad_fake::find_op(b, KTQI_OP_MOE_DN) != nullptr);
        assert(rad_fake::count_op(b, KTQI_OP_NT) == 2);
    }

    /* 4. C99 decoder oracle (ktq_decode.c + ktqi_decode.c) basic invariants */
    {
        assert(ktq_half_to_float(ktq_half_from_double(1.5)) == 1.5f);
        assert(ktq_half_to_float(ktq_half_from_double(-0.25)) == -0.25f);
        for (int p = 0; p < 256; ++p) {
            int r = -1, c = -1;
            ktq_pos_to_tile(p, &r, &c);
            assert(r >= 0 && r < 16 && c >= 0 && c < 16);
            assert(ktq_tile_to_pos(r, c) == p);
        }
        float v[128];
        for (int i = 0; i < 128; ++i) v[i] = (float)(i - 64) * 0.25f;
        assert(ktq_had128(v, 128) == KTQ_OK);
        assert(ktq_had128(v, 128) == KTQ_OK);
        for (int i = 0; i < 128; ++i) {
            const float want = (float)(i - 64) * 0.25f;
            const float diff = v[i] - want;
            assert(diff > -1e-4f && diff < 1e-4f);
        }
        uint32_t words[24];
        for (int i = 0; i < 24; ++i) words[i] = 0x12345678u * (uint32_t)(i + 1);
        uint16_t vals[256];
        assert(ktqi_decode_tile(words, 48, KTQI_CB_MAD, vals, nullptr) == 0);
    }

    std::printf("  -> OK\n");
}

/* ktq_kernel_opts.h: the rules behind the model's kernel options -- the survey's mean rate, qwen35_ktq's automatic
 * int8_verify (on to its row's bpw), qwen4_ktq's default (on), every other plugin's (off), and the options a declare
 * without a scope reads. */
static void test_kernel_opts_rules() {
    using namespace rad::ktq;
    KtqKoptSurvey sv;
    assert(sv.weights == 0 && sv.bpw() == 0.0);
    KtqKernelOpts o = ktq_kernel_opts_from(sv, "qwen35_ktq");
    assert(o.int8_verify == 0 && o.int8_verify_src == KTQ_KOPT_DEFAULT);   /* nothing surveyed: the default, off */
    sv.add(64, 1024, 512);    /* K4 */
    sv.add(96, 1024, 512);    /* K6: mean 5.0 */
    assert(sv.weights == 2 && sv.bpw() == 5.0);
    const double cap = ktq_kopt_defaults("qwen35_ktq").int8_verify_max_bpw;
    assert(cap > 5.0 && cap < 6.0);
    o = ktq_kernel_opts_from(sv, "qwen35_ktq");
    assert(o.int8_verify == 1 && o.int8_verify_src == KTQ_KOPT_AUTO);      /* 5.00 bpw: on */
    o = ktq_kernel_opts_from(sv, "ricursive_ktq");
    assert(o.int8_verify == 1 && o.int8_verify_src == KTQ_KOPT_AUTO);      /* ricursive_ktq 5.00 bpw: on */
    o = ktq_kernel_opts_from(sv, "gemma4_ktq");
    assert(o.int8_verify == 1 && o.int8_verify_src == KTQ_KOPT_AUTO);      /* gemma4_ktq: 5.00 bpw -> on */
    o = ktq_kernel_opts_from(sv, "other_ktq");
    assert(o.int8_verify == 0 && o.int8_verify_src == KTQ_KOPT_DEFAULT);   /* the "*" row: no rule, off */
    o = ktq_kernel_opts_from(sv, "qwen4_ktq");
    assert(o.int8_verify == 1 && o.int8_verify_src == KTQ_KOPT_DEFAULT);   /* qwen4_ktq: on, whatever the rates */
    sv.add(96, 4096, 512);    /* more K6: mean 5.67 */
    assert(sv.bpw() > cap);
    o = ktq_kernel_opts_from(sv, "qwen35_ktq");
    assert(o.int8_verify == 0 && o.int8_verify_src == KTQ_KOPT_AUTO);      /* past the cap: off */
    o = ktq_kernel_opts_from(sv, "ricursive_ktq");
    assert(o.int8_verify == 0 && o.int8_verify_src == KTQ_KOPT_AUTO);      /* past the cap: off */
    o = ktq_kernel_opts_from(sv, "gemma4_ktq");
    assert(o.int8_verify == 0 && o.int8_verify_src == KTQ_KOPT_AUTO);      /* gemma4_ktq past cap: off */
    assert(ktq_kernel_opts_from(sv, "qwen4_ktq").int8_verify == 1);
    assert(ktq_kernel_opts_from(KtqKoptSurvey{}, "qwen4_ktq").int8_verify == 1);
    assert(ktq_kernel_opts_from(sv, "bailing_ktq").int8_verify == 1);
    assert(ktq_kernel_opts_from(KtqKoptSurvey{}, "bailing_ktq").int8_verify == 1);
    /* the scope: the helpers read the scoped options, and the "*" row's outside it */
    KtqKernelOpts on;
    on.int8_verify = 1;
    {
        KtqKernelOptsScope scope(&on);
        assert(ktq_kernel_opts().int8_verify == 1 && ktq_aq_min_rows() == KTQI_AQ_I8V_MIN_ROWS);
    }
    assert(ktq_kernel_opts().int8_verify == 0 && ktq_aq_min_rows() == KTQI_AQ_MIN_ROWS);
    /* no environment variable moves it any more */
    setenv("KTQI_INT8_VERIFY", "1", 1);
    setenv("EXL3I_INT8_VERIFY", "1", 1);
    assert(ktq_kernel_opts().int8_verify == 0 && ktq_kernel_opts_from(sv, "qwen35_ktq").int8_verify == 0);
    unsetenv("KTQI_INT8_VERIFY");
    unsetenv("EXL3I_INT8_VERIFY");
    /* ABI 53 RadModelMeta::options override layering (int8-verify: auto|on|off). */
    {
        const RadParam p_off[] = { RAD_STR("int8-verify", "off") };
        RadModelMeta m_off{};
        m_off.options = p_off;
        m_off.n_options = 1;
        const KtqKernelOpts ov_off = ktq_kernel_opts_from(KtqKoptSurvey{}, "qwen4_ktq", &m_off);
        assert(ov_off.int8_verify == 0 && ov_off.int8_verify_src == KTQ_KOPT_OVERRIDE);

        const RadParam p_on[] = { RAD_STR("int8-verify", "on") };
        RadModelMeta m_on{};
        m_on.options = p_on;
        m_on.n_options = 1;
        const KtqKernelOpts ov_on = ktq_kernel_opts_from(sv, "qwen35_ktq", &m_on);
        assert(ov_on.int8_verify == 1 && ov_on.int8_verify_src == KTQ_KOPT_OVERRIDE);

        const RadParam p_auto[] = { RAD_STR("int8-verify", "auto") };
        RadModelMeta m_auto{};
        m_auto.options = p_auto;
        m_auto.n_options = 1;
        const KtqKernelOpts ov_auto = ktq_kernel_opts_from(sv, "qwen35_ktq", &m_auto);
        assert(ov_auto.int8_verify == 0 && ov_auto.int8_verify_src == KTQ_KOPT_AUTO);

        RadBuilder bo{};
        const KtqKernelOpts ov_b = ktq_kernel_opts_build(&bo, &m_on, "other_ktq", false);
        assert(ov_b.int8_verify == 1 && ov_b.int8_verify_src == KTQ_KOPT_OVERRIDE);
    }
    std::printf("kernel options rules: ok\n");
}

static void test_moe_ktqi_protected_bf16() {
    std::printf("[TEST] Checking MoeQKTQ protected BF16 outlier experts (TP1, TP2 width-sharded, EP, ungated, refusals)...\n");
    using namespace rad::arch;
    using namespace rad::ktq;

    auto make_plain_bf16 = []() {
        RadEncoding e{};
        rad_enc_copy_str(e.scheme, "plain");
        e.n_planes = 1;
        rad_enc_copy_str(e.plane[0].role, "data");
        e.plane[0].dtype = RAD_BF16;
        return e;
    };
    const RadEncoding enc_bf16 = make_plain_bf16();

    auto make_wire = [](RadBuilder* b, const Geom& g, const MoeQKTQ::Config& c) {
        MoeQKTQ::Wire w{};
        w.x = decl_b(b, "x", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
        w.h.x = decl_b(b, "hx", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
        w.logits = decl_b(b, "logits", RAD_BF16, { g.max_tok, c.n_expert_all });
        w.ids = decl_b(b, "ids", RAD_I32, { g.max_tok, c.top_k });
        w.ew = decl_b(b, "ew", RAD_BF16, { g.max_tok, c.top_k });
        w.eoff = decl_b(b, "eoff", RAD_I32, { c.n_expert + 1 });
        w.ecnt = decl_b(b, "ecnt", RAD_I32, { c.n_expert });
        w.sorted = decl_b(b, "sorted", RAD_I32, { c.rows * c.top_k });
        w.egu = decl_b(b, "egu", RAD_BF16, { c.rows * c.top_k, (c.ungated ? 1 : 2) * c.n_ff_exp });
        w.eff.x = decl_b(b, "eff", RAD_BF16, { c.rows * c.top_k, c.n_ff_exp });
        w.edn = decl_b(b, "edn", RAD_BF16, { c.rows * c.top_k, g.n_embd });
        return w;
    };

    auto find_param_str = [](const RecOp& op, const char* key) -> const char* {
        for (const RecParam& p : op.p) {
            if (p.key == key && p.kind == RAD_P_STR) return p.sval.c_str();
        }
        return nullptr;
    };
    auto find_param_i64 = [](const RecOp& op, const char* key, int64_t def = -1) -> int64_t {
        for (const RecParam& p : op.p) {
            if (p.key == key && p.kind == RAD_P_INT) return (int64_t)p.ival;
        }
        return def;
    };

    /* 1. TP1 with expert 0 and expert 5 protected BF16 (6 KTQ + 2 BF16) */
    {
        RadEncoding enc_gu{}, enc_dn{};
        assert(ktqi_encoding_make(96, KTQI_CB_MAD, 1, 512, 256, &enc_gu) == RAD_OK);
        assert(ktqi_encoding_make(96, KTQI_CB_MAD, 0, 256, 256, &enc_dn) == RAD_OK);
        RadBuilder b{};
        b.encs.push_back({ "blk.0.ffn_gate_up_exps.0.weight", enc_bf16 });
        b.encs.push_back({ "blk.0.ffn_down_exps.0.weight", enc_bf16 });
        b.encs.push_back({ "blk.0.ffn_gate_up_exps.5.weight", enc_bf16 });
        b.encs.push_back({ "blk.0.ffn_down_exps.5.weight", enc_bf16 });
        b.encs.push_back({ "blk.0.ffn_gate_up_exps.", enc_gu });
        b.encs.push_back({ "blk.0.ffn_down_exps.", enc_dn });

        Names nm;
        Geom g{};
        g.n_embd = 256; g.n_ff_all = 256; g.max_tok = 8; g.world = 1;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.w_bf16 = true; g.eps = 1e-6;
        MoeQKTQ::Src src{};
        src.cfg.n_expert = 8; src.cfg.n_expert_all = 8; src.cfg.top_k = 2;
        src.cfg.n_ff_exp = 256; src.cfg.rows = 8;
        src.norm = "blk.0.ffn_norm.weight";
        src.router = "blk.0.ffn_gate_inp.weight";
        src.experts = "blk.0.experts";

        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        assert(src.cfg.expert_ktqi == 1 && src.cfg.probed_count == 2);

        MoeQKTQ::Wire w = make_wire(&b, g, src.cfg);
        const rad_op op_seed = rw(&b, RAD_OP(&b, "fill",
                                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                        RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                                             RAD_NOWEIGHTS),
                                  {}, { w.x });
        /* Explicit f16 prefill opt-out to test the f16 KtqNtPrep + aq_f16 fallback contract. */
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        assert(moe.prot.size() == 2 && moe.prot[0] == 0 && moe.prot[1] == 5);
        assert(moe.n_reg == 6);
        assert(moe.prot_list && std::strcmp(moe.prot_list, "0,5") == 0);
        assert(moe.ktq_bank.gu[0].size() == 6 && moe.ktq_bank.dn[0].size() == 6);
        assert(moe.w_pgu.size() == 2 && moe.w_pdn.size() == 2);
        assert(moe.op_pgu != 0 && moe.op_pdn != 0);

        for (size_t j = 0; j < 2; ++j) {
            const RecWeight& pgu = b.weights[moe.w_pgu[j] - 1];
            const RecWeight& pdn = b.weights[moe.w_pdn[j] - 1];
            assert(pgu.d.dtype == RAD_BF16 && pgu.d.shard == RAD_SHARD_NONE && pgu.d.n_row_parts == 0);
            assert(pdn.d.dtype == RAD_BF16 && pdn.d.shard == RAD_SHARD_NONE);
        }
        const RecOp* op_sc = b.op_of(moe.op_scatter);
        assert(op_sc && find_param_str(*op_sc, "protect") &&
               std::strcmp(find_param_str(*op_sc, "protect"), "0,5") == 0);
        const RecOp* op_gu = b.op_of(moe.op_gu);
        const RecOp* op_dn = b.op_of(moe.op_dn);
        const RecOp* op_pgu = b.op_of(moe.op_pgu);
        const RecOp* op_pdn = b.op_of(moe.op_pdn);
        assert(op_gu && find_param_i64(*op_gu, "n_expert") == 6);
        assert(op_dn && find_param_i64(*op_dn, "n_expert") == 6);
        assert(op_pgu && op_pgu->op == "moe_gemm" &&
               find_param_i64(*op_pgu, "n_expert") == 2);
        assert(op_pdn && op_pdn->op == "moe_gemm" &&
               find_param_i64(*op_pdn, "n_expert") == 2);

        auto k = rad_fake::kit(b, { 4 }, {});
        RadCtx c{};
        c.b = &b; c.batch = &k->b; c.rank = 0; c.world = 1;
        RAD_ISSUE_N(&c, op_seed, 4, brows(w.x, 4));
        moe.step(&c, &k->b);
        const int i_ktq_dn = find_issue_idx(b, c, KTQI_OP_MOE_DN);
        const int i_prot = find_issue_idx(b, c, "moe_gemm");
        assert(i_ktq_dn >= 0 && i_prot > i_ktq_dn);
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
    }

    /* 2. TP2 width-sharded (512 -> 256/rank) with 2 protected BF16 experts */
    {
        RadEncoding enc_gu{}, enc_dn{};
        assert(ktqi_encoding_make(96, KTQI_CB_MAD, 1, 1024, 256, &enc_gu) == RAD_OK);
        assert(ktqi_encoding_make(96, KTQI_CB_MAD, 0, 256, 512, &enc_dn) == RAD_OK);
        RadBuilder b{};
        b.encs.push_back({ "blk.0.ffn_gate_up_exps.2.weight", enc_bf16 });
        b.encs.push_back({ "blk.0.ffn_down_exps.2.weight", enc_bf16 });
        b.encs.push_back({ "blk.0.ffn_gate_up_exps.7.weight", enc_bf16 });
        b.encs.push_back({ "blk.0.ffn_down_exps.7.weight", enc_bf16 });
        b.encs.push_back({ "blk.0.ffn_gate_up_exps.", enc_gu });
        b.encs.push_back({ "blk.0.ffn_down_exps.", enc_dn });

        Names nm;
        Geom g{};
        g.n_embd = 256; g.n_ff_all = 512; g.max_tok = 8; g.world = 2;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.w_bf16 = true; g.eps = 1e-6;
        MoeQKTQ::Src src{};
        src.cfg.n_expert = 8; src.cfg.n_expert_all = 8; src.cfg.top_k = 2;
        src.cfg.n_ff_exp = 256; src.cfg.rows = 8;
        src.norm = "blk.0.ffn_norm.weight";
        src.router = "blk.0.ffn_gate_inp.weight";
        src.experts = "blk.0.experts";

        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        MoeQKTQ::Wire w = make_wire(&b, g, src.cfg);
        const rad_op op_seed = rw(&b, RAD_OP(&b, "fill",
                                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                        RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                                             RAD_NOWEIGHTS),
                                  {}, { w.x });
        /* Explicit f16 prefill opt-out to test the f16 KtqNtPrep + aq_f16 fallback contract. */
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        assert(moe.prot.size() == 2 && moe.n_reg == 6);
        for (size_t j = 0; j < 2; ++j) {
            const RecWeight& pgu = b.weights[moe.w_pgu[j] - 1];
            const RecWeight& pdn = b.weights[moe.w_pdn[j] - 1];
            assert(pgu.d.shard == RAD_SHARD_ROW && pgu.d.n_row_parts == 2 &&
                   pgu.d.row_parts[0] == 256 && pgu.d.row_parts[1] == 256);
            assert(pdn.d.shard == RAD_SHARD_COL && pdn.d.shape[0] == 256 && pdn.d.shape[1] == 256);
        }
        auto k = rad_fake::kit(b, { 4 }, {});
        RadCtx c{};
        c.b = &b; c.batch = &k->b; c.rank = 0; c.world = 2;
        RAD_ISSUE_N(&c, op_seed, 4, brows(w.x, 4));
        moe.step(&c, &k->b);
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
    }

    /* 3. TP2 expert-parallel (EP, expert_base=8) with 2 local protected BF16 experts (global 9, 12) */
    {
        RadEncoding enc_gu{}, enc_dn{};
        assert(ktqi_encoding_make(96, KTQI_CB_MAD, 1, 512, 256, &enc_gu) == RAD_OK);
        assert(ktqi_encoding_make(96, KTQI_CB_MAD, 0, 256, 256, &enc_dn) == RAD_OK);
        RadBuilder b{};
        b.encs.push_back({ "blk.0.ffn_gate_up_exps.9.weight", enc_bf16 });
        b.encs.push_back({ "blk.0.ffn_down_exps.9.weight", enc_bf16 });
        b.encs.push_back({ "blk.0.ffn_gate_up_exps.12.weight", enc_bf16 });
        b.encs.push_back({ "blk.0.ffn_down_exps.12.weight", enc_bf16 });
        b.encs.push_back({ "blk.0.ffn_gate_up_exps.", enc_gu });
        b.encs.push_back({ "blk.0.ffn_down_exps.", enc_dn });

        Names nm;
        Geom g{};
        g.n_embd = 256; g.n_ff_all = 256; g.max_tok = 8; g.world = 2; g.rank = 1;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.w_bf16 = true; g.eps = 1e-6;
        MoeQKTQ::Src src{};
        src.cfg.n_expert = 8; src.cfg.n_expert_all = 16; src.cfg.expert_base = 8;
        src.cfg.probed_expert = 8; src.cfg.top_k = 2; src.cfg.n_ff_exp = 256; src.cfg.rows = 8;
        src.norm = "blk.0.ffn_norm.weight";
        src.router = "blk.0.ffn_gate_inp.weight";
        src.experts = "blk.0.experts";

        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        MoeQKTQ::Wire w = make_wire(&b, g, src.cfg);
        /* Explicit f16 prefill opt-out to test the f16 KtqNtPrep + aq_f16 fallback contract. */
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        assert(moe.prot.size() == 2 && moe.prot[0] == 1 && moe.prot[1] == 4);
        assert(moe.prot_list && std::strcmp(moe.prot_list, "1,4") == 0);
        assert(b.weights[moe.w_pgu[0] - 1].name == "blk.0.ffn_gate_up_exps.9.weight");
        assert(b.weights[moe.w_pgu[1] - 1].name == "blk.0.ffn_gate_up_exps.12.weight");
        assert(b.weights[moe.w_pgu[0] - 1].d.shard == RAD_SHARD_NONE &&
               b.weights[moe.w_pgu[0] - 1].d.n_row_parts == 0);
        assert(b.weights[moe.w_pdn[0] - 1].d.shard == RAD_SHARD_NONE);
    }

    /* 4. Ungated (relu2) TP2 width-sharded with 2 protected BF16 experts */
    {
        RadEncoding enc_up{}, enc_dn{};
        assert(ktqi_encoding_make(64, KTQI_CB_MAD, 0, 512, 256, &enc_up) == RAD_OK);
        assert(ktqi_encoding_make(64, KTQI_CB_MAD, 0, 256, 512, &enc_dn) == RAD_OK);
        RadBuilder b{};
        b.encs.push_back({ "blk.0.ffn_up_exps.1.weight", enc_bf16 });
        b.encs.push_back({ "blk.0.ffn_down_exps.1.weight", enc_bf16 });
        b.encs.push_back({ "blk.0.ffn_up_exps.3.weight", enc_bf16 });
        b.encs.push_back({ "blk.0.ffn_down_exps.3.weight", enc_bf16 });
        b.encs.push_back({ "blk.0.ffn_up_exps.", enc_up });
        b.encs.push_back({ "blk.0.ffn_down_exps.", enc_dn });

        Names nm;
        Geom g{};
        g.n_embd = 256; g.n_ff_all = 512; g.max_tok = 8; g.world = 2;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.w_bf16 = true; g.eps = 1e-6;
        MoeQKTQ::Src src{};
        src.cfg.n_expert = 6; src.cfg.n_expert_all = 6; src.cfg.top_k = 2;
        src.cfg.n_ff_exp = 256; src.cfg.rows = 8; src.cfg.ungated = 1;
        src.norm = "blk.0.ffn_norm.weight";
        src.router = "blk.0.ffn_gate_inp.weight";
        src.experts = "blk.0.experts";

        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        MoeQKTQ::Wire w = make_wire(&b, g, src.cfg);
        const rad_op op_seed = rw(&b, RAD_OP(&b, "fill",
                                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                        RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                                             RAD_NOWEIGHTS),
                                  {}, { w.x });
        /* Explicit f16 prefill opt-out to test the f16 KtqNtPrep + aq_f16 fallback contract. */
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        assert(moe.prot.size() == 2 && moe.n_reg == 4);
        assert(b.weights[moe.w_pgu[0] - 1].d.shard == RAD_SHARD_ROW &&
               b.weights[moe.w_pgu[0] - 1].d.n_row_parts == 0);
        auto k = rad_fake::kit(b, { 4 }, {});
        RadCtx c{};
        c.b = &b; c.batch = &k->b; c.rank = 0; c.world = 2;
        RAD_ISSUE_N(&c, op_seed, 4, brows(w.x, 4));
        moe.step(&c, &k->b);
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
    }

    /* 5. Refusals: odd count, partial BF16 projection, > 8 protected, all BF16 */
    {
        RadEncoding enc_gu{}, enc_dn{};
        assert(ktqi_encoding_make(96, KTQI_CB_MAD, 1, 512, 256, &enc_gu) == RAD_OK);
        assert(ktqi_encoding_make(96, KTQI_CB_MAD, 0, 256, 256, &enc_dn) == RAD_OK);
        Geom g{};
        g.n_embd = 256; g.n_ff_all = 256; g.max_tok = 8; g.world = 1;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.w_bf16 = true; g.eps = 1e-6;

        /* 5a. Odd protected count (1 BF16 -> 7 KTQ) */
        {
            RadBuilder b{};
            b.encs.push_back({ "blk.0.ffn_gate_up_exps.2.weight", enc_bf16 });
            b.encs.push_back({ "blk.0.ffn_down_exps.2.weight", enc_bf16 });
            b.encs.push_back({ "blk.0.ffn_gate_up_exps.", enc_gu });
            b.encs.push_back({ "blk.0.ffn_down_exps.", enc_dn });
            Names nm;
            MoeQKTQ::Src src{};
            src.cfg.n_expert = 8; src.cfg.n_expert_all = 8; src.cfg.top_k = 2;
            src.cfg.n_ff_exp = 256; src.cfg.rows = 8;
            src.norm = "blk.0.ffn_norm.weight"; src.router = "blk.0.ffn_gate_inp.weight"; src.experts = "blk.0.experts";
            assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
            MoeQKTQ::Wire w = make_wire(&b, g, src.cfg);
            MoeQKTQ moe{};
            assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_E_INVAL);
        }
        /* 5b. Partial BF16 (only gate_up is BF16, down is KTQ) */
        {
            RadBuilder b{};
            b.encs.push_back({ "blk.0.ffn_gate_up_exps.2.weight", enc_bf16 });
            b.encs.push_back({ "blk.0.ffn_gate_up_exps.", enc_gu });
            b.encs.push_back({ "blk.0.ffn_down_exps.", enc_dn });
            Names nm;
            MoeQKTQ::Src src{};
            src.cfg.n_expert = 8; src.cfg.n_expert_all = 8; src.cfg.top_k = 2;
            src.cfg.n_ff_exp = 256; src.cfg.rows = 8;
            src.norm = "blk.0.ffn_norm.weight"; src.router = "blk.0.ffn_gate_inp.weight"; src.experts = "blk.0.experts";
            assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
            MoeQKTQ::Wire w = make_wire(&b, g, src.cfg);
            MoeQKTQ moe{};
            assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_E_DTYPE);
        }
        /* 5c. More than kMoeQKTQMaxProtected (10 BF16 of 16) */
        {
            RadBuilder b{};
            for (int e = 2; e < 12; ++e) {
                b.encs.push_back({ "blk.0.ffn_gate_up_exps." + std::to_string(e) + ".weight", enc_bf16 });
                b.encs.push_back({ "blk.0.ffn_down_exps." + std::to_string(e) + ".weight", enc_bf16 });
            }
            b.encs.push_back({ "blk.0.ffn_gate_up_exps.", enc_gu });
            b.encs.push_back({ "blk.0.ffn_down_exps.", enc_dn });
            Names nm;
            MoeQKTQ::Src src{};
            src.cfg.n_expert = 16; src.cfg.n_expert_all = 16; src.cfg.top_k = 2;
            src.cfg.n_ff_exp = 256; src.cfg.rows = 8;
            src.norm = "blk.0.ffn_norm.weight"; src.router = "blk.0.ffn_gate_inp.weight"; src.experts = "blk.0.experts";
            assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
            MoeQKTQ::Wire w = make_wire(&b, g, src.cfg);
            MoeQKTQ moe{};
            assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_E_INVAL);
        }
        /* 5d. All experts BF16 on a KTQ-probed layer -> refused */
        {
            RadBuilder b{};
            b.encs.push_back({ "blk.0.ffn_gate_up_exps.", enc_bf16 });
            b.encs.push_back({ "blk.0.ffn_down_exps.", enc_bf16 });
            Names nm;
            MoeQKTQ::Src src{};
            src.cfg.n_expert = 8; src.cfg.n_expert_all = 8; src.cfg.top_k = 2;
            src.cfg.n_ff_exp = 256; src.cfg.rows = 8;
            src.cfg.expert_ktqi = 1;
            src.norm = "blk.0.ffn_norm.weight"; src.router = "blk.0.ffn_gate_inp.weight"; src.experts = "blk.0.experts";
            MoeQKTQ::Wire w = make_wire(&b, g, src.cfg);
            MoeQKTQ moe{};
            assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_E_DTYPE);
        }
    }

    std::printf("  -> OK\n");
}

static void test_r2_audit_contracts() {
    std::printf("[TEST] Checking Round-2 audit fixes (span overflow, rerank_row, hpack NaN/truncation/threads)...\n");
    {
        int64_t r0 = -1, rr = -1;
        const RadParam p_ok[] = { RAD_INT("row0", 128), RAD_INT("rec_rows", 512) };
        assert(ktqi_span_parse(p_ok, 2, 256, &r0, &rr) == RAD_OK && r0 == 128 && rr == 512);
        assert(ktqi_span_parse(p_ok, 2, 0, &r0, &rr) == RAD_E_SHAPE);
        assert(ktqi_span_parse(p_ok, 2, -128, &r0, &rr) == RAD_E_SHAPE);
        const int64_t big = (INT64_MAX / 128) * 128;
        const RadParam p_ovf[] = { RAD_INT("row0", big), RAD_INT("rec_rows", big) };
        assert(ktqi_span_parse(p_ovf, 2, 256, &r0, &rr) == RAD_E_SHAPE);
        assert(ktqi_rerank_row(3, 4, 0) == 3);
    }
    {
        const int64_t rows = 4, cols = 64;
        std::vector<float> src((size_t)(rows * cols), 0.25f);
        src[0] = NAN;
        uint8_t hdr[KTQ_HPACK_HEADER_BYTES];
        uint64_t offs[4] = {};
        std::vector<uint8_t> stream((size_t)(rows * cols * 2));
        uint16_t scales[4] = {};
        int64_t used = 0;
        assert(ktq_hpack_pack_f32(src.data(), rows, cols, KTQ_HPACK_I8, RAD_BF16, 0,
                                  hdr, offs, stream.data(), (int64_t)stream.size(),
                                  scales, &used) == RAD_OK);
        KtqHpackHeader h{};
        KtqHpackDecLut lut{};
        assert(ktq_hpack_header_read(hdr, &h) == RAD_OK);
        assert(ktq_hpack_build_dec_lut(&h, &lut) == RAD_OK);
        std::vector<uint8_t> out_u8((size_t)cols, 0);
        const int is_raw = (offs[0] & KTQ_HPACK_ROW_RAW_FLAG) ? 1 : 0;
        const uint64_t off0 = offs[0] & KTQ_HPACK_ROW_OFF_MASK;
        const uint64_t off1 = offs[1] & KTQ_HPACK_ROW_OFF_MASK;
        const size_t len0 = (size_t)(off1 - off0);
        assert(ktq_hpack_decode_row_u8(&lut, stream.data() + off0, len0, is_raw, out_u8.data()) == RAD_OK);
        assert((int8_t)out_u8[0] == 0);
        if (!is_raw && len0 > 1) {
            assert(ktq_hpack_decode_row_u8(&lut, stream.data() + off0, 1, 0, out_u8.data()) == RAD_E_FORMAT);
        }
    }
    {
        const int64_t rows = 4, cols = 64;
        std::vector<float> src((size_t)(rows * cols));
        for (int64_t i = 0; i < rows * cols; ++i) src[(size_t)i] = (float)((i % 17) - 8) * 0.125f;
        uint8_t hdr[KTQ_HPACK_HEADER_BYTES];
        uint64_t offs[4] = {};
        std::vector<uint8_t> stream((size_t)(rows * cols * 2));
        uint16_t scales[4] = {};
        int64_t used = 0;
        assert(ktq_hpack_pack_f32(src.data(), rows, cols, KTQ_HPACK_F8E4M3, RAD_BF16, 0,
                                  hdr, offs, stream.data(), (int64_t)stream.size(),
                                  scales, &used) == RAD_OK);
        KtqHpackHeader h{};
        KtqHpackDecLut lut{};
        assert(ktq_hpack_header_read(hdr, &h) == RAD_OK);
        assert(ktq_hpack_build_dec_lut(&h, &lut) == RAD_OK);
        const int is_raw = (offs[0] & KTQ_HPACK_ROW_RAW_FLAG) ? 1 : 0;
        const uint64_t off0 = offs[0] & KTQ_HPACK_ROW_OFF_MASK;
        const uint64_t off1 = offs[1] & KTQ_HPACK_ROW_OFF_MASK;
        const size_t len0 = (size_t)(off1 - off0);
        std::vector<std::thread> ths;
        for (int t = 0; t < 4; ++t) {
            ths.emplace_back([&]() {
                std::vector<float> dst((size_t)cols, 0.0f);
                assert(ktq_hpack_decode_row_to_f32(&lut, stream.data() + off0, len0, is_raw,
                                                   &scales[0], RAD_BF16, 1.0f, dst.data()) == RAD_OK);
                assert(std::fabs(dst[0] - src[0]) < 0.05f);
            });
        }
        for (auto& th : ths) th.join();
    }
    /* Issue #404 contract: r4d_rows_pitch_ge accepts 1D, 2D exact/padded, and 3D [M, H, D]. */
    {
        long long rows = 0;
        RadTensor t3d{};
        t3d.dtype = RAD_BF16;
        t3d.rank = 3;
        t3d.shape[0] = 64; t3d.shape[1] = 24; t3d.shape[2] = 128;
        t3d.stride[0] = 3072; t3d.stride[1] = 128; t3d.stride[2] = 1;
        assert(r4d_rows_pitch_ge(&t3d, 3072, &rows) == 3072 && rows == 64);

        /* Row-padded 3D [64, 24, 128] with stride[0] = 3200. */
        t3d.stride[0] = 3200;
        assert(r4d_rows_pitch_ge(&t3d, 3072, &rows) == 3200 && rows == 64);

        /* Non-contiguous inner axis must refuse. */
        t3d.stride[1] = 160;
        assert(r4d_rows_pitch_ge(&t3d, 3072, &rows) == -1);

        /* 2D padded/column-sliced [64, 4096] read at n=3072. */
        RadTensor t2d{};
        t2d.dtype = RAD_BF16;
        t2d.rank = 2;
        t2d.shape[0] = 64; t2d.shape[1] = 4096;
        t2d.stride[0] = 4096; t2d.stride[1] = 1;
        assert(r4d_rows_pitch_ge(&t2d, 3072, &rows) == 4096 && rows == 64);

        /* 1D [3072] and [6144]. */
        RadTensor t1d{};
        t1d.dtype = RAD_BF16;
        t1d.rank = 1;
        t1d.shape[0] = 3072; t1d.stride[0] = 1;
        assert(r4d_rows_pitch_ge(&t1d, 3072, &rows) == 3072 && rows == 1);
        t1d.shape[0] = 6144;
        assert(r4d_rows_pitch_ge(&t1d, 3072, &rows) == 3072 && rows == 2);
    }
    /* Issue #505 / #552 runtime override: RADIANCE_KTQ_PREFILL and RADIANCE_KTQ_FP8_PREFILL upgrade f16 body
     * weights (mad & cub) to i8g128 or fp8g128 while preserving head/score weights and explicit a8* weights. */
    {
        char act[KTQ_ACT_STR] = {};
        /* Default (unset) keeps f16 body weights in exact f16 while keeping head/score weights f16. */
        unsetenv("RADIANCE_KTQ_PREFILL");
        unsetenv("RADIANCE_KTQ_FP8_PREFILL");
        assert(rad::ktq::ktq_act_of("blk.0.attn_q.weight", act) == RAD_OK && std::string(act) == "f16");
        assert(rad::ktq::ktq_act_of("output.weight", act) == RAD_OK && std::string(act) == "f16");
        assert(rad::ktq::ktq_act_of("mtp.output.weight", act) == RAD_OK && std::string(act) == "f16");
        assert(rad::ktq::ktq_act_of("lm_head.weight", act) == RAD_OK && std::string(act) == "f16");
        assert(rad::ktq::ktq_act_of("dflash.draft_head.weight", act) == RAD_OK && std::string(act) == "f16");
        assert(rad::ktq::ktq_act_of("dflash.rerank_head.weight", act) == RAD_OK && std::string(act) == "f16");
        assert(rad::ktq::ktq_act_of("score.weight", act) == RAD_OK && std::string(act) == "f16");
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        assert(rad::ktq::ktq_act_of("blk.0.attn_q.weight", act) == RAD_OK && std::string(act) == "f16");
        unsetenv("RADIANCE_KTQ_PREFILL");
        setenv("RADIANCE_KTQ_FP8_PREFILL", "fp8g128", 1);
        assert(rad::ktq::ktq_act_of("blk.0.attn_q.weight", act) == RAD_OK && std::string(act) == "fp8g128");
        assert(rad::ktq::ktq_act_of("output.weight", act) == RAD_OK && std::string(act) == "f16");
        assert(rad::ktq::ktq_act_of("mtp.output.weight", act) == RAD_OK && std::string(act) == "f16");
        assert(rad::ktq::ktq_act_of("lm_head.weight", act) == RAD_OK && std::string(act) == "f16");
        assert(rad::ktq::ktq_act_of("score.weight", act) == RAD_OK && std::string(act) == "f16");
        setenv("RADIANCE_KTQ_PREFILL", "i8g128", 1);
        assert(rad::ktq::ktq_act_of("blk.0.attn_q.weight", act) == RAD_OK && std::string(act) == "i8g128");
        assert(rad::ktq::ktq_act_of("output.weight", act) == RAD_OK && std::string(act) == "f16");
        unsetenv("RADIANCE_KTQ_PREFILL");
        setenv("RADIANCE_KTQ_FP8_PREFILL", "i8g128", 1);
        assert(rad::ktq::ktq_act_of("blk.0.attn_q.weight", act) == RAD_OK && std::string(act) == "i8g128");
        setenv("RADIANCE_KTQ_FP8_PREFILL", "a8g128", 1);
        assert(rad::ktq::ktq_act_of("blk.0.attn_q.weight", act) == RAD_E_FORMAT);
        unsetenv("RADIANCE_KTQ_FP8_PREFILL");
    }
    /* Issue #554 contract: KtqAq serves mad/cub i8g128 weights with fused int8 prefill (M >= min_rows),
     * form="f16" (M = 1..min_rows-1), op_xb == 0, and respects KTQI_I8_MIN_ROWS. */
    {
        using namespace rad::arch;
        using namespace rad::ktq;
        const int64_t K = 2048, N = 512, max_tok = 512;
        RadEncoding enc_q{}, enc_gu{};
        assert(ktqi_encoding_make(112, KTQI_CB_CUB, 0, N, K, &enc_q) == RAD_OK);
        assert(ktqi_encoding_make(112, KTQI_CB_CUB, 1, 2 * N, K, &enc_gu) == RAD_OK);

        setenv("RADIANCE_KTQ_PREFILL", "i8g128", 1);
        unsetenv("KTQI_I8_MIN_ROWS");

        RadBuilder b{};
        b.encs.push_back({ "blk.0.attn_q.weight", enc_q });
        b.encs.push_back({ "blk.0.ffn_gate_up.weight", enc_gu });
        KtqActScope scope(nullptr, "ktq_test");

        KtqDenseWeight wq{}, wgu{};
        assert(decl_ktq_weight(&b, "blk.0.attn_q.weight", N, K, RAD_SHARD_NONE, grp_layer(0), 0, nullptr, &wq) == RAD_OK);
        assert(decl_ktq_weight(&b, "blk.0.ffn_gate_up.weight", 2 * N, K, RAD_SHARD_NONE, grp_layer(0), 0, nullptr, &wgu) == RAD_OK);
        assert(std::strcmp(wq.act, "i8g128") == 0 && std::strcmp(wgu.act, "i8g128") == 0);
        assert(ktq_act_same("q_gu", 0, { &wq, &wgu }) == RAD_OK);

        const rad_weight w_norm = decl_w(&b, "blk.0.norm.weight", RAD_BF16, { K }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        const rad_weight w_post = decl_w(&b, "blk.0.post.weight", RAD_BF16, { K }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        const rad_buf bx = decl_b(&b, "x", RAD_BF16, { max_tok, K });
        const rad_buf bres = decl_b(&b, "res", RAD_BF16, { max_tok, K });
        const rad_buf bh = decl_b(&b, "h", RAD_BF16, { max_tok, K });
        const rad_buf by = decl_b(&b, "y", RAD_BF16, { max_tok, 2 * N });

        KtqAqBuf abuf{ "aq", max_tok, ktq_aq_row_width({ { K, 3 } }), 0,
                       "aq_xb", KTQI_AQ_XB_ISSUE_ROWS, ktq_aq_xb_row_width({ { K, 3 } }), 0,
                       "aq_f16", 128, ktq_aq_f16_row_width({ { K, 3 } }), 0 };
        KtqAq aq{};
        assert(aq.declare(&b, max_tok, K, "rmsnorm", 1e-5, 1.0, RAD_BF16,
                          { &wq, &wgu }, &abuf, bx, 0, w_norm, bh) == RAD_OK);
        assert(aq.op != 0 && aq.op_xb == 0 && aq.op_f16 != 0);
        assert(aq.planes == 3 && aq.min_rows == 129 && aq.f16_min_rows == 1 && aq.f16_max_rows == 128);
        aq.declare_res(&b, bres);
        assert(aq.op_res != 0 && aq.op_xb_res == 0 && aq.op_f16_res != 0);
        aq.declare_sandwich(&b, &abuf, bx, bres, w_norm, w_post, 0, 1e-5, 1.0, true);
        assert(aq.op_sw != 0 && aq.op_xb_sw == 0 && aq.op_f16_sw != 0);

        KtqNtPrepBuf pbuf{ "nt_prep", max_tok, ktq_nt_prep_row_width({ { K, 3 } }), 0, 0 };
        KtqNtPrep prep{};
        assert(prep.declare(&b, max_tok, K, RAD_BF16, { &wq, &wgu }, &pbuf, bh, &aq) == RAD_OK);
        assert(prep.op == 0); /* aq.op_f16 covers [1..128] */

        const rad_op op_gu = decl_ktq_proj(&b, max_tok, 2 * N, K, "bf16", wgu, bh, by, &aq, 1);
        assert(op_gu != 0);

        /* KTQI_I8_MIN_ROWS=65 shifts threshold to 65 and form="f16" ceiling to 64. */
        setenv("KTQI_I8_MIN_ROWS", "65", 1);
        KtqAq aq65{};
        assert(aq65.declare(&b, max_tok, K, "rmsnorm", 1e-5, 1.0, RAD_BF16,
                            { &wq, &wgu }, &abuf, bx, 0, w_norm, bh) == RAD_OK);
        assert(aq65.op != 0 && aq65.op_xb == 0 && aq65.min_rows == 65 &&
               aq65.f16_min_rows == 1 && aq65.f16_max_rows == 64);

        unsetenv("KTQI_I8_MIN_ROWS");
        unsetenv("RADIANCE_KTQ_PREFILL");
    }
    std::printf("  -> OK\n");
}

static void test_mlp_v2130_and_check_not_ktqi() {
    std::printf("[TEST] Checking MlpKTQ v2.13.0 parity (swiglu_limit, situ, slice/body/tail, ar_overlap) and ktq_check_not_ktqi...\n");
    using namespace rad::arch;
    using namespace rad::ktq;

    /* 1. ktq_check_not_ktqi refuses ktqi weights and accepts BF16 or missing weights */
    {
        RadEncoding enc_k{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, 256, 256, &enc_k) == RAD_OK);
        RadEncoding enc_b = rad_enc_plain(RAD_BF16);
        RadBuilder b{};
        b.encs.push_back({ "blk.0.ssm_dt.weight", enc_k });
        b.encs.push_back({ "token_embd.weight", enc_b });
        assert(ktq_check_not_ktqi(&b, "blk.0.ssm_dt.weight", "nemotronh_ktq") == RAD_E_DTYPE);
        assert(ktq_check_not_ktqi(&b, "token_embd.weight", "nemotronh_ktq") == RAD_OK);
        assert(ktq_check_not_ktqi(&b, "missing.weight", "nemotronh_ktq") == RAD_OK);
    }

    auto find_param_i64 = [](const RecOp& op, const char* key, int64_t def = -1) -> int64_t {
        for (const RecParam& p : op.p) {
            if (p.key == key && p.kind == RAD_P_INT) return (int64_t)p.ival;
        }
        return def;
    };
    auto find_param_f64 = [](const RecOp& op, const char* key, double def = -1.0) -> double {
        for (const RecParam& p : op.p) {
            if (p.key == key && p.kind == RAD_P_F64) return p.dval;
        }
        return def;
    };

    /* 2. MlpKTQ swiglu_limit + refusals */
    {
        RadEncoding enc_k{}, enc_kd{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 1024, 256, &enc_k) == RAD_OK);
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, 256, 512, &enc_kd) == RAD_OK);
        RadBuilder bm{};
        bm.encs.push_back({ "blk.0.ffn_gate_up.weight", enc_k });
        bm.encs.push_back({ "blk.0.ffn_down.weight", enc_kd });
        const char* act_keys[] = { "ktq.act.blk.0.ffn_gate_up.weight" };
        const char* act_vals[] = { "a8g128" };
        RadModelMeta ameta{};
        ameta.n_kv = 1; ameta.kv_key = act_keys; ameta.kv_val = act_vals;
        KtqActScope ascope(&ameta, "ktq_m1_mlp_clamped");
        Geom gm{};
        gm.n_embd = 256; gm.n_ff = 512; gm.max_tok = 256; gm.world = 1; gm.dtype = "bf16"; gm.act_dtype = RAD_BF16; gm.eps = 1e-6;
        KtqAqBuf aqm{};
        aqm.name = "aq"; aqm.rows = gm.max_tok; aqm.width = ktq_aq_row_width({ { gm.n_embd, 2 }, { gm.n_ff, 1 } });
        aqm.name_xb = "aq_xb"; aqm.rows_xb = KTQI_AQ_XB_ISSUE_ROWS; aqm.width_xb = ktq_aq_xb_row_width({ { gm.n_embd, 2 }, { gm.n_ff, 1 } });
        KtqNtPrepBuf npm{};
        npm.name = "nt_prep"; npm.rows = gm.max_tok; npm.width = ktq_nt_prep_row_width({ { gm.n_embd, 2 }, { gm.n_ff, 1 } });
        MlpKTQ::Wire wm{};
        wm.x = decl_b(&bm, "x", RAD_BF16, { gm.max_tok, gm.n_embd });
        wm.h = decl_b(&bm, "h", RAD_BF16, { gm.max_tok, gm.n_embd });
        wm.gate_up = decl_b(&bm, "gu", RAD_BF16, { gm.max_tok, 2 * gm.n_ff });
        wm.ffn = decl_b(&bm, "ffn", RAD_BF16, { gm.max_tok, gm.n_ff });
        wm.aq = &aqm;
        wm.nt_prep = &npm;
        const rad_op seed_m = rw(&bm, RAD_OP(&bm, "fill",
                                            RAD_PARAMS(RAD_RANGE("M", 1, gm.max_tok), RAD_INT("n", gm.n_embd),
                                                       RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                                            RAD_NOWEIGHTS),
                                 {}, { wm.x });
        Names nm;
        MlpKTQ::Src ms{ "n.w", "g.w", "u.w", "d.w" };

        MlpKTQ mlp_bad{};
        assert(mlp_bad.declare(&bm, nm, gm, 0, wm, ms, false, -1.0) == RAD_E_INVAL);
        mlp_bad.situ = true;
        assert(mlp_bad.declare(&bm, nm, gm, 0, wm, ms, false, 7.0) == RAD_E_INVAL);
        mlp_bad.situ_gate_cap = -1.0;
        assert(mlp_bad.declare(&bm, nm, gm, 0, wm, ms, false, 0.0) == RAD_E_INVAL);

        MlpKTQ mlp_cl{};
        assert(mlp_cl.declare(&bm, nm, gm, 0, wm, ms, false, 7.0) == RAD_OK);
        const RecOp* act_op = bm.op_of(mlp_cl.op_act);
        assert(act_op && act_op->op == "swiglu_clamped" && find_param_f64(*act_op, "limit") == 7.0);
        assert(mlp_cl.prep_down.op != 0 && mlp_cl.prep_down.pre_kind == KTQI_AQ_PRE_SWIGLU_CLAMPED);
        assert(mlp_cl.prep_down.limit == 7.0);
        auto km = rad_fake::kit(bm, { 8 }, {});
        RadCtx cm{};
        cm.b = &bm; cm.batch = &km->b; cm.rank = 0; cm.world = 1;
        RAD_ISSUE_N(&cm, seed_m, 8, brows(wm.x, 8));
        mlp_cl.step(&cm, &km->b);
        assert(rad_fake::count_issued(rad_fake::issued_ops(bm, cm), "ktqi_nt_prep") == 2);
        assert(rad_fake::count_issued(rad_fake::issued_ops(bm, cm), "swiglu_clamped") == 0);
        assert(rad_fake::report_lint(rad_fake::lint_step(bm, { &cm })) == 0);
    }

    /* 3. MlpKTQ situ_mul, ar_overlap, slice, body, tail, and issue_ar */
    {
        RadBuilder bs{};
        Names nm;
        Geom gs{};
        gs.n_embd = 256; gs.n_ff = 512; gs.max_tok = 16; gs.world = 2; gs.dtype = "bf16"; gs.act_dtype = RAD_BF16; gs.eps = 1e-6;
        MlpKTQ::Wire ws{};
        ws.x = decl_b(&bs, "x", RAD_BF16, { gs.max_tok, gs.n_embd });
        ws.h = decl_b(&bs, "h", RAD_BF16, { gs.max_tok, gs.n_embd });
        ws.gate_up = decl_b(&bs, "gu", RAD_BF16, { gs.max_tok, 2 * gs.n_ff });
        ws.ffn = decl_b(&bs, "ffn", RAD_BF16, { gs.max_tok, gs.n_ff });
        const rad_op seed_s = rw(&bs, RAD_OP(&bs, "fill",
                                            RAD_PARAMS(RAD_RANGE("M", 1, gs.max_tok), RAD_INT("n", gs.n_embd),
                                                       RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                                            RAD_NOWEIGHTS),
                                 {}, { ws.x });
        MlpKTQ::Src ms{ "n.w", "g.w", "u.w", "d.w" };
        MlpKTQ mlp_si{};
        mlp_si.situ = true;
        mlp_si.situ_gate_cap = 5.0;
        mlp_si.situ_up_cap = 20.0;
        mlp_si.ar_overlap = 1;
        assert(mlp_si.declare(&bs, nm, gs, 0, ws, ms) == RAD_OK);
        const RecOp* act_si = bs.op_of(mlp_si.op_act);
        assert(act_si && act_si->op == "situ_mul" &&
               find_param_f64(*act_si, "gate_cap") == 5.0 &&
               find_param_f64(*act_si, "up_cap") == 20.0);
        assert(mlp_si.aq_down.op == 0 && mlp_si.prep_down.op == 0);
        const RecOp* ov_op = bs.op_of(mlp_si.op_ar_ov);
        assert(ov_op && ov_op->op == "all_reduce" && find_param_i64(*ov_op, "overlap") == 1);

        auto ks = rad_fake::kit(bs, { 8 }, {});
        RadCtx cs{};
        cs.b = &bs; cs.batch = &ks->b; cs.rank = 0; cs.world = 2;
        RAD_ISSUE_N(&cs, seed_s, 8, brows(ws.x, 8));
        mlp_si.slice(&cs, 8, 0, 4);
        mlp_si.slice(&cs, 8, 4, 0);
        assert(rad_fake::count_issued(rad_fake::issued_ops(bs, cs), "situ_mul") == 2);
        assert(rad_fake::count_issued(rad_fake::issued_ops(bs, cs), "all_reduce") == 2);
        assert(rad_fake::report_lint(rad_fake::lint_step(bs, { &cs })) == 0);

        RadCtx cb{};
        cb.b = &bs; cb.batch = &ks->b; cb.rank = 0; cb.world = 2;
        RAD_ISSUE_N(&cb, seed_s, 4, brows(ws.x, 4));
        RAD_ISSUE_N(&cb, mlp_si.op_norm, 4, brows(ws.x, 4), RAD_W(mlp_si.w_norm), brows(ws.h, 4));
        mlp_si.body(&cb, 4, 0, 4);
        mlp_si.issue_ar(&cb, 0, 4);
        assert(cb.issues.back().op == mlp_si.op_ar_ov);
        assert(rad_fake::report_lint(rad_fake::lint_step(bs, { &cb })) == 0);
    }

    std::printf("  -> OK\n");
}

static void test_moe_v2130_parity() {
    std::printf("[TEST] Checking MoeQKTQ v2.13.0 parity (calib_bf16, ep_no_tail, op_gu_relu2_fp8, w_local, cyclic6, ncls4, quantize_expert_input, ragged codebook)...\n");
    using namespace rad::arch;
    using namespace rad::ktq;

    auto make_mxfp4 = []() {
        RadEncoding e{};
        rad_enc_clear(&e);
        rad_enc_copy_str(e.scheme, "affine");
        rad_enc_add_plane(&e, "codes", RAD_FP4E2M1, 1, 1);
        rad_enc_add_plane(&e, "scale", RAD_E8M0, 1, RAD_MX_GROUP);
        return e;
    };
    auto make_i8a8h = []() {
        RadEncoding e{};
        rad_enc_clear(&e);
        rad_enc_copy_str(e.scheme, "affine");
        rad_enc_copy_str(e.transform, "fwht128");
        rad_enc_add_plane(&e, "codes", RAD_I8, 1, 1);
        rad_enc_add_plane(&e, "scale", RAD_BF16, 1, RAD_SCALE_GROUP);
        return e;
    };
    auto make_bf16 = []() {
        RadEncoding e{};
        rad_enc_clear(&e);
        rad_enc_copy_str(e.scheme, "plain");
        rad_enc_add_plane(&e, "data", RAD_BF16, 0, 0);
        return e;
    };
    auto find_param_str = [](const RecOp& op, const char* key) -> const char* {
        for (const RecParam& p : op.p) {
            if (p.key == key && p.kind == RAD_P_STR) return p.sval.c_str();
        }
        return nullptr;
    };
    auto find_param_i64 = [](const RecOp& op, const char* key, int64_t def = -1) -> int64_t {
        for (const RecParam& p : op.p) {
            if (p.key == key && p.kind == RAD_P_INT) return (int64_t)p.ival;
        }
        return def;
    };

    /* 1. calib_bf16() on MXFP4 experts + quantize_expert_input (decl_trunk_quant) */
    {
        setenv("RADIANCE_CALIB_EXPERTS", "0", 1);
        const RadEncoding enc_mx = make_mxfp4();
        RadBuilder b{};
        b.encs.push_back({ "blk.0.ffn_up_exps.", enc_mx });
        b.encs.push_back({ "blk.0.ffn_down_exps.", enc_mx });

        Names nm;
        Geom g{};
        g.n_embd = 256; g.n_ff_all = 256; g.max_tok = 64; g.world = 1;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.eps = 1e-5;
        MoeQKTQ::Src src{};
        src.cfg.n_expert = 4; src.cfg.n_expert_all = 4; src.cfg.top_k = 2;
        src.cfg.n_ff_exp = 256; src.cfg.rows = 64;
        src.cfg.ungated = 1; src.cfg.relu2_limit = 16.0;
        src.cfg.allow_mxfp4 = 1; src.cfg.quantize_expert_input = 1;
        src.cfg.calib = 1; src.cfg.calib_out = "/tmp/ktq_m1_calib_test";
        src.cfg.calib_rows_target = 128;
        src.router = "blk.0.ffn_gate_inp.weight";
        src.experts = "blk.0.experts";

        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        assert(src.cfg.expert_mx == 1);

        MoeQKTQ::Wire w{};
        w.x = decl_b(&b, "x", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
        w.h.x = decl_b(&b, "hx", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
        w.h.group = RAD_MX_GROUP; w.h.ue8m0 = true;
        w.h.q = decl_b(&b, "hq", RAD_F8E4M3, { g.max_tok, g.n_embd });
        w.h.s = decl_b(&b, "hs", RAD_F32, { g.max_tok, g.n_embd / RAD_MX_GROUP });
        w.logits = decl_b(&b, "logits", RAD_BF16, { g.max_tok, src.cfg.n_expert_all });
        w.ids = decl_b(&b, "ids", RAD_I32, { g.max_tok, src.cfg.top_k });
        w.ew = decl_b(&b, "ew", RAD_BF16, { g.max_tok, src.cfg.top_k });
        w.eoff = decl_b(&b, "eoff", RAD_I32, { src.cfg.n_expert + 1 });
        w.ecnt = decl_b(&b, "ecnt", RAD_I32, { src.cfg.n_expert });
        w.sorted = decl_b(&b, "sorted", RAD_I32, { src.cfg.rows * src.cfg.top_k });
        w.egu = decl_b(&b, "egu", RAD_BF16, { src.cfg.rows * src.cfg.top_k, src.cfg.n_ff_exp });
        w.eff.group = RAD_MX_GROUP; w.eff.ue8m0 = true;
        assert(w.eff.declare_qs(&b, nm, g, "eff", src.cfg.n_ff_exp, src.cfg.rows * src.cfg.top_k, false, true) == RAD_OK);
        w.eff.x = decl_b(&b, "eff.x", RAD_BF16, { src.cfg.rows * src.cfg.top_k, src.cfg.n_ff_exp });
        w.edn = decl_b(&b, "edn", RAD_BF16, { src.cfg.rows * src.cfg.top_k, g.n_embd });

        const rad_op op_seed = rw(&b, RAD_OP(&b, "fill",
                                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                        RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                                             RAD_NOWEIGHTS),
                                  {}, { w.h.x });
        /* Explicit f16 prefill opt-out to test the f16 KtqNtPrep + aq_f16 fallback contract. */
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        assert(moe.calib_bf16());
        assert(moe.gq_exp.want_x);
        assert(moe.op_gu_relu2_fp8 == 0);
        assert(moe.op_hq != 0 && b.op_of(moe.op_hq)->op == "quant_act_fp8");
        assert(find_param_i64(*b.op_of(moe.op_hq), "ue8m0") == 1);
        assert(moe.op_gram_gu != 0 && std::strcmp(find_param_str(*b.op_of(moe.op_gram_gu), "dtype"), "bf16") == 0);
        assert(moe.op_gram_dn != 0 && std::strcmp(find_param_str(*b.op_of(moe.op_gram_dn), "dtype"), "bf16") == 0);

        auto k = rad_fake::kit(b, {}, { 64 });
        RadCtx c{};
        c.b = &b; c.batch = &k->b; c.rank = 0; c.world = 1;
        RAD_ISSUE_N(&c, op_seed, 64, brows(w.h.x, 64));
        moe.step(&c, &k->b);
        const int i_hq = find_issue_idx(b, c, "quant_act_fp8");
        const int i_gu = find_issue_idx(b, c, "moe_gemm_q");
        const int i_gr = find_issue_idx(b, c, "gram_accum");
        assert(i_hq >= 0 && i_gu > i_hq && i_gr > i_gu);
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
        unsetenv("RADIANCE_CALIB_EXPERTS");
    }

    /* 2. ep_no_tail / no_zero_tail + op_gu_relu2_fp8 + RADIANCE_NEMO_MXFP4_PF_FUSED_UP=0 + RAD_E_STATE */
    {
        auto run_ep_mx = [&](const char* pf_fused_env, bool refuse_r2q, int want_rc) {
            if (pf_fused_env) setenv("RADIANCE_NEMO_MXFP4_PF_FUSED_UP", pf_fused_env, 1);
            else unsetenv("RADIANCE_NEMO_MXFP4_PF_FUSED_UP");
            setenv("RADIANCE_NEMO_MXFP4_DECODE", "0", 1);

            const RadEncoding enc_mx = make_mxfp4();
            RadBuilder b{};
            if (refuse_r2q) b.refuse.insert("relu2_clamped_quant_fp8");
            b.encs.push_back({ "blk.0.ffn_up_exps.", enc_mx });
            b.encs.push_back({ "blk.0.ffn_down_exps.", enc_mx });

            Names nm;
            Geom g{};
            g.n_embd = 256; g.n_ff_all = 256; g.max_tok = 64; g.world = 2; g.rank = 0;
            g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.eps = 1e-5;
            MoeQKTQ::Src src{};
            src.cfg.n_expert = 4; src.cfg.n_expert_all = 8; src.cfg.top_k = 2;
            src.cfg.n_ff_exp = 256; src.cfg.rows = 64;
            src.cfg.ungated = 1; src.cfg.relu2_limit = 16.0;
            src.cfg.allow_mxfp4 = 1; src.cfg.quantize_expert_input = 1;
            src.router = "blk.0.ffn_gate_inp.weight";
            src.experts = "blk.0.experts";

            assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);

            MoeQKTQ::Wire w{};
            w.x = decl_b(&b, "x", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
            w.h.x = decl_b(&b, "hx", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
            w.h.group = RAD_MX_GROUP; w.h.ue8m0 = true;
            w.h.q = decl_b(&b, "hq", RAD_F8E4M3, { g.max_tok, g.n_embd });
            w.h.s = decl_b(&b, "hs", RAD_F32, { g.max_tok, g.n_embd / RAD_MX_GROUP });
            w.logits = decl_b(&b, "logits", RAD_BF16, { g.max_tok, src.cfg.n_expert_all });
            w.ids = decl_b(&b, "ids", RAD_I32, { g.max_tok, src.cfg.top_k });
            w.ew = decl_b(&b, "ew", RAD_BF16, { g.max_tok, src.cfg.top_k });
            w.eoff = decl_b(&b, "eoff", RAD_I32, { src.cfg.n_expert + 1 });
            w.ecnt = decl_b(&b, "ecnt", RAD_I32, { src.cfg.n_expert });
            w.sorted = decl_b(&b, "sorted", RAD_I32, { src.cfg.rows * src.cfg.top_k });
            w.egu = decl_b(&b, "egu", RAD_BF16, { src.cfg.rows * src.cfg.top_k, src.cfg.n_ff_exp });
            w.eff.group = RAD_MX_GROUP; w.eff.ue8m0 = true;
            assert(w.eff.declare_qs(&b, nm, g, "eff", src.cfg.n_ff_exp, src.cfg.rows * src.cfg.top_k, false, true) == RAD_OK);
            w.eff.x = decl_b(&b, "eff.x", RAD_BF16, { src.cfg.rows * src.cfg.top_k, src.cfg.n_ff_exp });
            w.edn = decl_b(&b, "edn", RAD_BF16, { src.cfg.rows * src.cfg.top_k, g.n_embd });

            const rad_op op_seed = rw(&b, RAD_OP(&b, "fill",
                                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                            RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                                                 RAD_NOWEIGHTS),
                                      {}, { w.h.x });
            MoeQKTQ moe{};
            const int rc = rad_fake::stderr_of_rc([&] {
                return moe.declare(&b, nm, g, 0, w, src, false, false);
            });
            assert(rc == want_rc);
            if (rc == RAD_OK) {
                assert(moe.gq_exp.clamped_fp8);
                assert(moe.gq_exp.active_rows_buf == w.eoff && moe.gq_exp.active_rows_off == 4);
                assert(find_param_i64(*b.op_of(moe.op_gu), "no_zero_tail") == 1);
                assert(find_param_i64(*b.op_of(moe.op_dn), "no_zero_tail") == 1);
                if (!pf_fused_env || std::strcmp(pf_fused_env, "0") != 0) {
                    assert(moe.op_gu_relu2_fp8 != 0 && moe.cohorts[0].op_gu_relu2_fp8 == moe.op_gu_relu2_fp8);
                    assert(find_param_i64(*b.op_of(moe.op_gu_relu2_fp8), "no_zero_tail") == 1);
                } else {
                    assert(moe.op_gu_relu2_fp8 == 0);
                }

                auto k = rad_fake::kit(b, {}, { 64 });
                RadCtx c{};
                c.b = &b; c.batch = &k->b; c.rank = 0; c.world = 2;
                RAD_ISSUE_N(&c, op_seed, 64, brows(w.h.x, 64));
                moe.step(&c, &k->b);
                const auto ops = rad_fake::issued_ops(b, c);
                if (!pf_fused_env || std::strcmp(pf_fused_env, "0") != 0) {
                    assert(rad_fake::count_issued(ops, "moe_gemm_q_relu2_fp8") == 1);
                    assert(rad_fake::count_issued(ops, "relu2_clamped_quant_fp8") == 0);
                    const RecIssue* ir = rad_fake::issue_of(b, c, "moe_gemm_q_relu2_fp8");
                    assert(ir && ir->opd.size() == 10);
                } else {
                    assert(rad_fake::count_issued(ops, "moe_gemm_q_relu2_fp8") == 0);
                    assert(rad_fake::count_issued(ops, "relu2_clamped_quant_fp8") == 1);
                    const RecIssue* irq = rad_fake::issue_of(b, c, "relu2_clamped_quant_fp8");
                    assert(irq && irq->opd.size() == 5 && irq->opd[4].kind == RAD_OPK_BUF);
                }
                assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
            }
            unsetenv("RADIANCE_NEMO_MXFP4_PF_FUSED_UP");
            unsetenv("RADIANCE_NEMO_MXFP4_DECODE");
        };
        run_ep_mx(nullptr, false, RAD_OK);
        run_ep_mx("0", false, RAD_OK);
        run_ep_mx(nullptr, true, RAD_E_STATE);
    }

    /* 3. co.w_local (two MXFP4 cohorts with different expert intermediate widths, TP1 & TP2) */
    {
        auto run_wlocal = [&](int world, int rank) {
            setenv("RADIANCE_NEMO_MXFP4_DECODE", "0", 1);
            const RadEncoding enc_mx = make_mxfp4();
            RadBuilder b{};
            b.encs.push_back({ "blk.0.ffn_up_exps.", enc_mx });
            b.encs.push_back({ "blk.0.ffn_down_exps.", enc_mx });
            b.shapes["blk.0.ffn_up_exps.0.weight"]   = { 512, 256 };
            b.shapes["blk.0.ffn_down_exps.0.weight"] = { 256, 512 };
            b.shapes["blk.0.ffn_up_exps.1.weight"]   = { 512, 256 };
            b.shapes["blk.0.ffn_down_exps.1.weight"] = { 256, 512 };
            b.shapes["blk.0.ffn_up_exps.2.weight"]   = { 256, 256 };
            b.shapes["blk.0.ffn_down_exps.2.weight"] = { 256, 256 };
            b.shapes["blk.0.ffn_up_exps.3.weight"]   = { 256, 256 };
            b.shapes["blk.0.ffn_down_exps.3.weight"] = { 256, 256 };

            Names nm;
            Geom g{};
            g.n_embd = 256; g.n_ff_all = 512; g.max_tok = 64; g.world = world; g.rank = rank;
            g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.eps = 1e-5;
            MoeQKTQ::Src src{};
            src.cfg.n_expert = 4; src.cfg.n_expert_all = 4; src.cfg.top_k = 2;
            src.cfg.n_ff_exp = 512 / world; src.cfg.rows = 64;
            src.cfg.ungated = 1; src.cfg.relu2_limit = 16.0;
            src.cfg.allow_mxfp4 = 1; src.cfg.quantize_expert_input = 1;
            src.router = "blk.0.ffn_gate_inp.weight";
            src.experts = "blk.0.experts";

            assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);

            MoeQKTQ::Wire w{};
            w.x = decl_b(&b, "x", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
            w.h.x = decl_b(&b, "hx", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
            w.h.group = RAD_MX_GROUP; w.h.ue8m0 = true;
            w.h.q = decl_b(&b, "hq", RAD_F8E4M3, { g.max_tok, g.n_embd });
            w.h.s = decl_b(&b, "hs", RAD_F32, { g.max_tok, g.n_embd / RAD_MX_GROUP });
            w.logits = decl_b(&b, "logits", RAD_BF16, { g.max_tok, src.cfg.n_expert_all });
            w.ids = decl_b(&b, "ids", RAD_I32, { g.max_tok, src.cfg.top_k });
            w.ew = decl_b(&b, "ew", RAD_BF16, { g.max_tok, src.cfg.top_k });
            w.eoff = decl_b(&b, "eoff", RAD_I32, { src.cfg.n_expert + 1 });
            w.ecnt = decl_b(&b, "ecnt", RAD_I32, { src.cfg.n_expert });
            w.sorted = decl_b(&b, "sorted", RAD_I32, { src.cfg.rows * src.cfg.top_k });
            w.egu = decl_b(&b, "egu", RAD_BF16, { src.cfg.rows * src.cfg.top_k, src.cfg.n_ff_exp });
            w.eff.group = RAD_MX_GROUP; w.eff.ue8m0 = true;
            assert(w.eff.declare_qs(&b, nm, g, "eff", src.cfg.n_ff_exp, src.cfg.rows * src.cfg.top_k, false, true) == RAD_OK);
            w.edn = decl_b(&b, "edn", RAD_BF16, { src.cfg.rows * src.cfg.top_k, g.n_embd });

            const rad_op op_seed = rw(&b, RAD_OP(&b, "fill",
                                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                            RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                                                 RAD_NOWEIGHTS),
                                      {}, { w.h.x });
            MoeQKTQ moe{};
            assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
            assert(moe.cohorts.size() == 2);
            assert(moe.cohorts[0].w_local == 0);
            assert(moe.cohorts[1].w_local == 256 / world);
            assert(find_param_i64(*b.op_of(moe.cohorts[0].op[0]), "N") == 512 / world);
            assert(find_param_i64(*b.op_of(moe.cohorts[1].op[0]), "N") == 256 / world);
            assert(find_param_i64(*b.op_of(moe.cohorts[0].op[0]), "no_zero_tail") == 1);
            assert(find_param_i64(*b.op_of(moe.cohorts[1].op[0]), "no_zero_tail") == -1);
            if (world == 2) {
                const RecWeight& rw2 = b.weights[moe.w_gu[2] - 1];
                assert(rw2.span_set && rw2.span_lo == 128 && rw2.span_hi == 256);
            }
            assert(moe.op_gu_relu2_fp8 != 0 && moe.cohorts[1].op_gu_relu2_fp8 != 0);

            auto k = rad_fake::kit(b, {}, { 64 });
            RadCtx c{};
            c.b = &b; c.batch = &k->b; c.rank = rank; c.world = world;
            RAD_ISSUE_N(&c, op_seed, 64, brows(w.h.x, 64));
            moe.step(&c, &k->b);
            const auto ops = rad_fake::issued_ops(b, c);
            assert(rad_fake::count_issued(ops, "moe_gemm_q_relu2_fp8") == 2);
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
            unsetenv("RADIANCE_NEMO_MXFP4_DECODE");
        };
        run_wlocal(1, 0);
        run_wlocal(2, 1);
    }

    /* 4. cyclic6 (moe_gemm_q_sparse6 + local_expert + protected BF16 slice) */
    {
        const RadEncoding enc_i8 = make_i8a8h();
        const RadEncoding enc_bf = make_bf16();
        RadBuilder b{};
        b.encs.push_back({ "blk.1.ffn_gate_up_exps.6.weight", enc_bf });
        b.encs.push_back({ "blk.1.ffn_down_exps.6.weight", enc_bf });
        b.encs.push_back({ "blk.1.ffn_gate_up_exps.7.weight", enc_bf });
        b.encs.push_back({ "blk.1.ffn_down_exps.7.weight", enc_bf });
        b.encs.push_back({ "blk.1.ffn_gate_up_exps.", enc_i8 });
        b.encs.push_back({ "blk.1.ffn_down_exps.", enc_i8 });

        Names nm;
        Geom g{};
        g.n_embd = 256; g.n_ff_all = 640; g.max_tok = 16; g.world = 6; g.rank = 2;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.eps = 1e-5;
        MoeQKTQ::Src src{};
        src.cfg.n_expert = 8; src.cfg.n_expert_all = 8; src.cfg.top_k = 2;
        src.cfg.n_ff_exp = 128; src.cfg.rows = 16;
        src.cfg.cyclic6 = true;
        src.norm = "blk.1.ffn_norm.weight";
        src.router = "blk.1.ffn_gate_inp.weight";
        src.experts = "blk.1.experts";

        assert(MoeQKTQ::probe(&b, nm, 1, src, &src.cfg) == RAD_OK);
        assert(src.cfg.expert_i8 == 1 && src.cfg.expert_rot == 1);

        MoeQKTQ::Wire w{};
        w.x = decl_b(&b, "x", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
        w.h.x = decl_b(&b, "hx", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
        assert(w.h.declare_pair(&b, nm, g, "h", g.n_embd, g.max_tok, true, RAD_SCALE_GROUP, "had_quant_act_i8g") == RAD_OK);
        w.logits = decl_b(&b, "logits", RAD_BF16, { g.max_tok, src.cfg.n_expert_all });
        w.ids = decl_b(&b, "ids", RAD_I32, { g.max_tok, src.cfg.top_k });
        w.ew = decl_b(&b, "ew", RAD_BF16, { g.max_tok, src.cfg.top_k });
        w.eoff = decl_b(&b, "eoff", RAD_I32, { src.cfg.n_expert + 1 });
        w.ecnt = decl_b(&b, "ecnt", RAD_I32, { src.cfg.n_expert });
        w.sorted = decl_b(&b, "sorted", RAD_I32, { src.cfg.rows * src.cfg.top_k });
        w.egu = decl_b(&b, "egu", RAD_BF16, { src.cfg.rows * src.cfg.top_k, 2 * src.cfg.n_ff_exp });
        assert(w.eff.declare_pair(&b, nm, g, "eff", src.cfg.n_ff_exp, src.cfg.rows * src.cfg.top_k, true, RAD_SCALE_GROUP, "gated_had_quant_i8g") == RAD_OK);
        w.eff.x = decl_b(&b, "eff.x", RAD_BF16, { src.cfg.rows * src.cfg.top_k, src.cfg.n_ff_exp });
        w.edn = decl_b(&b, "edn", RAD_BF16, { src.cfg.rows * src.cfg.top_k, g.n_embd });

        const rad_op op_seed = rw(&b, RAD_OP(&b, "fill",
                                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                        RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                                             RAD_NOWEIGHTS),
                                  {}, { w.x });
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 1, w, src, false, false) == RAD_OK);
        assert(moe.ncls == 1 && moe.n_reg == 6 && moe.prot.size() == 2);
        assert(b.op_of(moe.op_gu)->op == "moe_gemm_q_sparse6");
        assert(b.op_of(moe.op_dn)->op == "moe_gemm_q_sparse6");
        assert(find_param_i64(*b.op_of(moe.op_gu), "skip_mod6") == 2);
        assert(moe.w_gu[2] == 0 && moe.w_dn[2] == 0);
        assert(moe.w_gu[0] != 0 && moe.w_gu[1] != 0 && moe.w_gu[3] != 0);
        assert(b.weights[moe.w_pgu[0] - 1].span_set &&
               b.weights[moe.w_pgu[0] - 1].span_lo == 256 &&
               b.weights[moe.w_pgu[0] - 1].span_hi == 384);

        auto k = rad_fake::kit(b, { 8 }, {});
        RadCtx c{};
        c.b = &b; c.batch = &k->b; c.rank = 2; c.world = 6;
        RAD_ISSUE_N(&c, op_seed, 8, brows(w.x, 8));
        moe.step(&c, &k->b);
        const auto ops = rad_fake::issued_ops(b, c);
        assert(rad_fake::count_issued(ops, "moe_gemm_q_sparse6") == 2);
        assert(rad_fake::count_issued(ops, "moe_gemm") == 2);
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
    }

    /* 5. whole odd-expert ncls=4 fallback (EP succeeds with mod4; non-EP odd refuses) */
    {
        auto run_odd = [&](int64_t ne, int64_t ne_all, int want_rc) {
            const RadEncoding enc_i8 = make_i8a8h();
            RadBuilder b{};
            b.encs.push_back({ "blk.0.ffn_gate_up_exps.", enc_i8 });
            b.encs.push_back({ "blk.0.ffn_down_exps.", enc_i8 });

            Names nm;
            Geom g{};
            g.n_embd = 256; g.n_ff_all = 256; g.max_tok = 16; g.world = 2; g.rank = 0;
            g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.eps = 1e-5;
            MoeQKTQ::Src src{};
            src.cfg.n_expert = ne; src.cfg.n_expert_all = ne_all; src.cfg.top_k = 2;
            src.cfg.n_ff_exp = 256; src.cfg.rows = 16;
            src.norm = "blk.0.ffn_norm.weight";
            src.router = "blk.0.ffn_gate_inp.weight";
            src.experts = "blk.0.experts";

            assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);

            MoeQKTQ::Wire w{};
            w.x = decl_b(&b, "x", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
            w.h.x = decl_b(&b, "hx", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
            assert(w.h.declare_pair(&b, nm, g, "h", g.n_embd, g.max_tok, true, RAD_SCALE_GROUP, "had_quant_act_i8g") == RAD_OK);
            w.logits = decl_b(&b, "logits", RAD_BF16, { g.max_tok, src.cfg.n_expert_all });
            w.ids = decl_b(&b, "ids", RAD_I32, { g.max_tok, src.cfg.top_k });
            w.ew = decl_b(&b, "ew", RAD_BF16, { g.max_tok, src.cfg.top_k });
            w.eoff = decl_b(&b, "eoff", RAD_I32, { src.cfg.n_expert + 1 });
            w.ecnt = decl_b(&b, "ecnt", RAD_I32, { src.cfg.n_expert });
            w.sorted = decl_b(&b, "sorted", RAD_I32, { src.cfg.rows * src.cfg.top_k });
            w.egu = decl_b(&b, "egu", RAD_BF16, { src.cfg.rows * src.cfg.top_k, 2 * src.cfg.n_ff_exp });
            assert(w.eff.declare_pair(&b, nm, g, "eff", src.cfg.n_ff_exp, src.cfg.rows * src.cfg.top_k, true, RAD_SCALE_GROUP, "gated_had_quant_i8g") == RAD_OK);
            w.eff.x = decl_b(&b, "eff.x", RAD_BF16, { src.cfg.rows * src.cfg.top_k, src.cfg.n_ff_exp });
            w.edn = decl_b(&b, "edn", RAD_BF16, { src.cfg.rows * src.cfg.top_k, g.n_embd });

            const rad_op op_seed = rw(&b, RAD_OP(&b, "fill",
                                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                            RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                                                 RAD_NOWEIGHTS),
                                      {}, { w.x });
            MoeQKTQ moe{};
            const int rc = rad_fake::stderr_of_rc([&] {
                return moe.declare(&b, nm, g, 0, w, src, false, false);
            });
            assert(rc == want_rc);
            if (rc == RAD_OK) {
                assert(moe.ncls == 4);
                assert(b.op_of(moe.op_gu)->op == "moe_gemm_q_mod4");
                assert(b.op_of(moe.op_dn)->op == "moe_gemm_q_mod4");
                auto k = rad_fake::kit(b, { 8 }, {});
                RadCtx c{};
                c.b = &b; c.batch = &k->b; c.rank = 0; c.world = 2;
                RAD_ISSUE_N(&c, op_seed, 8, brows(w.x, 8));
                moe.step(&c, &k->b);
                assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
            }
        };
        run_odd(7, 14, RAD_OK);
        run_odd(7, 7, RAD_E_INVAL);
    }

    /* 6. Ragged declare_ktqi_down_gather includes codebook="mad" */
    {
        RadEncoding enc_rk{};
        rad_enc_clear(&enc_rk);
        rad_enc_copy_str(enc_rk.scheme, "plain");
        rad_enc_add_plane(&enc_rk, "data", RAD_U32, 0, 0);

        RadBuilder b{};
        b.encs.push_back({ "blk.0.ffn_up_exps.rk.", enc_rk });
        b.encs.push_back({ "blk.0.ffn_down_exps.rk.", enc_rk });
        b.shapes["blk.0.ffn_up_exps.rk.0"]   = { 32, 2, 1024 };
        b.shapes["blk.0.ffn_down_exps.rk.0"] = { 32, 2, 1024 };

        Names nm;
        Geom g{};
        g.n_embd = 256; g.n_ff_all = 256; g.max_tok = 64; g.world = 1;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.eps = 1e-5;
        MoeQKTQ::Src src{};
        src.cfg.n_expert = 4; src.cfg.n_expert_all = 4; src.cfg.top_k = 2;
        src.cfg.n_ff_exp = 256; src.cfg.rows = 64; src.cfg.ungated = 1;
        src.cfg.expert_ragged = 1; src.cfg.rk_chunk_exp = 4; src.cfg.rk_n_chunks = 1;
        src.norm = "blk.0.ffn_norm.weight";
        src.router = "blk.0.ffn_gate_inp.weight";

        MoeQKTQ::Wire w{};
        w.x = decl_b(&b, "x", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
        w.h.x = decl_b(&b, "hx", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
        w.logits = decl_b(&b, "logits", RAD_BF16, { g.max_tok, src.cfg.n_expert_all });
        w.ids = decl_b(&b, "ids", RAD_I32, { g.max_tok, src.cfg.top_k });
        w.ew = decl_b(&b, "ew", RAD_BF16, { g.max_tok, src.cfg.top_k });
        w.eoff = decl_b(&b, "eoff", RAD_I32, { src.cfg.n_expert + 1 });
        w.ecnt = decl_b(&b, "ecnt", RAD_I32, { src.cfg.n_expert });
        w.sorted = decl_b(&b, "sorted", RAD_I32, { src.cfg.rows * src.cfg.top_k });
        w.edn = decl_b(&b, "edn", RAD_BF16, { src.cfg.rows * src.cfg.top_k, g.n_embd });

        /* Explicit f16 prefill opt-out to test the f16 KtqNtPrep + aq_f16 fallback contract. */
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        moe.declare_ktqi_down_gather(&b);
        assert(moe.op_dn_gather != 0);
        const RecOp* rdg = b.op_of(moe.op_dn_gather);
        assert(rdg && rdg->op == "moe_ktq_down_ragged_gather");
        const char* cb = find_param_str(*rdg, "codebook");
        assert(cb && std::strcmp(cb, "mad") == 0);
    }

    std::printf("  -> OK\n");
}

int main() {
    test_kernel_opts_rules();
    test_decl_ktq_weight_span_col();
    test_decl_ktq_weight_span_row_parts();
    test_moe_ktqi_ungated();
    test_moe_side_ops_tp_and_multipass();
    test_hyv4flash_ffn_shared_side();
    test_moe_ktqi_width_sharded();
    test_moe_gather_q8();
    test_m1_hardening_contracts();
    test_ktq_dual_read_compat();
    test_moe_ktqi_protected_bf16();
    test_r2_audit_contracts();
    test_mlp_v2130_and_check_not_ktqi();
    test_moe_v2130_parity();
    std::printf("PASS\n");
    return 0;
}
