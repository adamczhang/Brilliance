// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* hyv4flash_test.cpp -- host unit tests for hyv4flash (KTQ trunk, MoE, Engram, DFly2, KV streaming, HcProject, pass_key). */
#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include "ktqi_encoding.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "../hyv4flash.cpp"

namespace {

using rad::arch::MAX_RANKS;
using rad::arch::MAX_SLOTS;
using rad::arch::RAD_I8_GROUP_WIDE;
using rad::arch::RAD_SCALE_GROUP;

struct ScopedEnv {
    const char* k;
    bool had = false;
    std::string prev;
    ScopedEnv(const char* key, const char* val) : k(key) {
        if (const char* p = std::getenv(key)) { had = true; prev = p; }
        if (val) setenv(key, val, 1);
        else unsetenv(key);
    }
    ~ScopedEnv() {
        if (had) setenv(k, prev.c_str(), 1);
        else unsetenv(k);
    }
};

RadEncoding make_bf16_enc() {
    return rad_enc_plain(RAD_BF16);
}

RadEncoding make_u5_trellis_enc() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_U5, 1, 1);
    const int tp = rad_enc_add_table(&e, "trellis", RAD_I8, 256, 1);
    e.plane[tp].block[0] = 1;
    e.plane[tp].block[1] = 1;
    rad_enc_add_table(&e, "trellis.mad", RAD_U32, 1, 4);
    rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
    rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
    return e;
}

RadEncoding make_i8_w8h_enc() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_I8, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_BF16, 1, RAD_SCALE_GROUP);
    return e;
}

RadEncoding make_i8_w8_enc() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_add_plane(&e, "codes", RAD_I8, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_BF16, 1, RAD_SCALE_GROUP);
    return e;
}

RadEncoding make_iq8r_enc() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_I8, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_U8, 1, RAD_I8_GROUP_WIDE);
    rad_enc_add_plane(&e, "scale.1", RAD_BF16, 1, 0);
    return e;
}

RadEncoding make_engram_fp8_enc() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_add_plane(&e, "codes", RAD_F8E4M3, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_BF16, 1, 0);
    return e;
}

RadEncoding make_expert_e4m3_block_enc() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_add_plane(&e, "codes", RAD_F8E4M3, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_BF16, RAD_SCALE_GROUP, RAD_SCALE_GROUP);
    return e;
}

RadEncoding make_expert_w4nl_enc() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_U4, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F8E4M3, 1, RAD_SCALE_GROUP / 2);
    rad_enc_add_plane(&e, "scale.1", RAD_F32, 0, 0);
    rad_enc_add_table(&e, "table", RAD_F32, 1, 16);
    return e;
}

struct Hy4Meta {
    std::vector<std::string> keys, vals;
    std::vector<const char*> kp, vp;
    RadModelMeta m{};

    Hy4Meta& set(const std::string& k, const std::string& v) {
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == k) {
                vals[i] = v;
                return *this;
            }
        }
        keys.push_back(k);
        vals.push_back(v);
        return *this;
    }

    RadModelMeta* build(bool with_engram = true, bool with_dfly = true, bool engram_fp8_rt = true) {
        keys.clear();
        vals.clear();
        m = RadModelMeta{};
        m.arch_id = "hyv4flash";
        m.name = "hy4-flash-unit";
        m.quant = "";
        m.n_layers = 4;
        m.n_embd = 512;
        m.n_head = 8;
        m.n_head_kv = 8;
        m.head_dim = 128;
        m.n_ff = 512;
        m.n_vocab = 256;
        m.n_ctx_train = 4096;
        m.n_expert = 4;
        m.n_expert_used = 2;
        m.rms_eps = 1e-6f;
        m.rope_theta = 1e4f;
        m.rope_scale = 1.0f;

        set("hc_mult", "2");
        set("q_lora_rank", "512");
        set("kv_lora_rank", "512");
        set("num_attention_heads", "8");
        set("qk_nope_head_dim", "64");
        set("qk_rope_head_dim", "64");
        set("v_head_dim", "64");
        set("intermediate_size", "512");
        set("moe_intermediate_size", "512");
        set("routed_expert_hidden_size", "512");
        set("n_shared_experts", "1");
        set("num_experts_per_tok", "2");
        set("routed_scaling_factor", "1.0");
        set("swiglu_limit", "7.0");
        set("norm_topk_prob", "1");
        set("sliding_window", "16");
        set("index_n_heads", "4");
        set("index_head_dim", "128");
        set("compressed_indexer_compress_ratio", "4");
        set("compressed_indexer_group_topk", "2");
        set("use_mla", "1");
        set("gated_mla", "1");
        set("learnable_sink", "1");
        set("sandwich_norm", "1");
        set("enable_ihc", "1");
        set("use_dsa", "1");
        set("use_compressed_indexer", "1");
        set("attention_bias", "0");
        set("moe_router_use_sigmoid", "1");
        set("moe_router_enable_expert_bias", "1");
        set("layer_types", "sliding_attention deepseek_sparse_attention sliding_attention deepseek_sparse_attention");
        set("mlp_layer_types", "dense sparse sparse sparse");
        set("image_token_id", "2");
        set("video_token_id", "3");

        if (with_engram) {
            set("engram_layer_ids", "2 4");
            set("engram_max_ngram_size", "3");
            set("engram_n_head_per_ngram", "2");
            set("engram_n_embed_per_ngram", "32");
            set("engram_pad_id", "0");
            set("engram_lookup_table_size", "256");
            set("engram_fp8_embedding", engram_fp8_rt ? "1" : "0");
            set("engram_layer_head_vocab_sizes.2", "16 16 16 16");
            set("engram_layer_head_vocab_sizes.4", "16 16 16 16");
        }
        if (with_dfly) {
            set("dfly_num_hidden_layers", "1");
            set("dfly_mask_token_id", "1");
            set("dfly_context_local_window", "0");
            set("dfly_target_index_topk", "8");
            set("dfly_target_kv_layers", "3");
            set("dfly_target_index_layer", "3");
        }
        return refresh();
    }

    RadModelMeta* refresh() {
        kp.resize(keys.size());
        vp.resize(vals.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            kp[i] = keys[i].c_str();
            vp[i] = vals[i].c_str();
        }
        m.n_kv = (int)kp.size();
        m.kv_key = kp.data();
        m.kv_val = vp.data();
        return &m;
    }
};

void add_bf16_experts(RadBuilder& b) {
    b.encs.push_back({ "ffn_gate_up_exps.", make_bf16_enc() });
    b.encs.push_back({ "ffn_down_exps.", make_bf16_enc() });
}

void add_ktq_recipe_encs(RadBuilder& b) {
    const RadEncoding u5 = make_u5_trellis_enc();
    const RadEncoding i8r = make_i8_w8h_enc();
    const RadEncoding i8 = make_i8_w8_enc();
    const RadEncoding iq8r = make_iq8r_enc();
    const RadEncoding efp8 = make_engram_fp8_enc();
    const RadEncoding bf = make_bf16_enc();
    RadEncoding exl_gu{}, exl_dn{};
    assert(ktqi_encoding_make(80, KTQI_CB_MAD, 1, 1024, 512, &exl_gu) == RAD_OK);
    assert(ktqi_encoding_make(80, KTQI_CB_MAD, 0, 512, 512, &exl_dn) == RAD_OK);

    /* DFly2 IQ8R projections + sentinel (must precede trunk substring matches like ".attn_q_a.") */
    b.encs.push_back({ "dfly.blk.0.attn_norm.weight", bf });
    b.encs.push_back({ "dfly.blk.0.attn_q_a.weight", iq8r });
    b.encs.push_back({ "dfly.blk.0.attn_q_b.weight", iq8r });
    b.encs.push_back({ "dfly.blk.0.attn_gate.weight", iq8r });
    b.encs.push_back({ "dfly.blk.0.attn_output.weight", iq8r });
    b.encs.push_back({ "dfly.blk.0.ffn_gate_up.weight", iq8r });
    b.encs.push_back({ "dfly.blk.0.ffn_down.weight", iq8r });
    b.encs.push_back({ "dfly.fusion.weight", iq8r });
    b.encs.push_back({ "dfly.correct_gate.weight", iq8r });
    b.encs.push_back({ "dfly.correct_up.weight", iq8r });
    b.encs.push_back({ "dfly.correct_down.weight", iq8r });
    b.encs.push_back({ "dfly.correct_out.weight", bf });
    /* Trunk u5 trellis */
    b.encs.push_back({ ".attn_q_a.", u5 });
    b.encs.push_back({ ".attn_q_nope.", u5 });
    b.encs.push_back({ ".attn_q_rope.", u5 });
    b.encs.push_back({ ".attn_gate.", u5 });
    b.encs.push_back({ ".ffn_gate_up.", u5 });
    b.encs.push_back({ ".ffn_gate_up_shexp.", u5 });
    b.encs.push_back({ ".ffn_latent_in.", u5 });
    /* Trunk rotated i8 */
    b.encs.push_back({ ".attn_output.", i8r });
    b.encs.push_back({ ".ffn_down.", i8r });
    b.encs.push_back({ ".ffn_down_shexp.", i8r });
    b.encs.push_back({ ".ffn_latent_out.", i8r });
    /* Head unrotated i8 */
    b.encs.push_back({ "output.weight", i8 });
    /* Engram fp8_e4m3 table + hash constants */
    b.encs.push_back({ "engram_table.weight", efp8 });
    b.encs.push_back({ "engram_mult", make_bf16_enc() });
    /* Routed experts KTQ */
    b.encs.push_back({ "ffn_gate_up_exps.", exl_gu });
    b.encs.push_back({ "ffn_down_exps.", exl_dn });
    /* Explicit plain fallback for other weights (embeddings, kv_a, kv_b, norms, etc.) */
    b.encs.push_back({ "token_embd.weight", bf });
    b.encs.push_back({ ".", bf });
}

bool has_buf_prefix(const RadBuilder& b, const std::string& pfx) {
    for (const auto& bf : b.bufs)
        if (bf.name.rfind(pfx, 0) == 0) return true;
    return false;
}

void test_bf16_trunk_and_moe_declare_step() {
    std::printf("[TEST] BF16 trunk + BF16 MoE + Engram + DFly2 declare/step...\n");
    Hy4Meta hm;
    RadModelMeta* meta = hm.build(true, true, true);
    RadBuilder b{};
    b.kv_block = 4;
    add_bf16_experts(b);

    RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 5);
    assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);

    assert(b.drafter.kind == RAD_DRAFT_BLOCK);
    assert(b.drafter.depth == 5);
    assert(b.drafter.block == 6);
    assert(rad_fake::count_op(b, "moe_gemm") > 0);
    assert(rad_fake::count_op(b, "moe_gemm_q") == 0);
    assert(rad_fake::count_op(b, "engram_ids") + rad_fake::count_op(b, "engram_ids_multi") > 0);
    assert(rad_fake::count_op(b, "embed_lookup_q") > 0);
    assert(!has_buf_prefix(b, "eg.pf_"));
    assert(!has_buf_prefix(b, "calib."));

    /* Decode (dense), decode (selecting: ctx > 8), prefill, and DFly2 context + query passes. */
    auto dec_dense = rad_fake::kit(b, { 1, 1 }, {});
    for (size_t i = 0; i < dec_dense->pos.size(); ++i) dec_dense->pos[i] = 2;
    auto dec_sel = rad_fake::kit(b, { 1, 1 }, {});
    for (size_t i = 0; i < dec_sel->pos.size(); ++i) dec_sel->pos[i] = 16;
    auto pf = rad_fake::kit(b, {}, { 16 }, 0);
    auto d_ctx = rad_fake::context_pass(b, *dec_sel);
    auto d_qry = rad_fake::query_pass(b, 2, 6, 5);
    std::vector<int32_t> anchors = { 0, 1 };
    d_qry->b.anchor_rows = anchors.data();

    for (const Kit* k : { dec_dense.get(), dec_sel.get(), pf.get() }) {
        auto v = rad_fake::run_passes(b, hyv4flash::step, { k });
        CHECK_PASSES(b, v);
    }
    auto dv = rad_fake::run_passes(b, hyv4flash::step, { d_ctx.get(), d_qry.get() });
    CHECK_PASSES(b, dv);
    assert(rad_fake::count_issued(rad_fake::issued_ops(b, *dv[0]), "embed_lookup") == 0);
    assert(rad_fake::count_issued(rad_fake::issued_ops(b, *dv[1]), "dfly_sel") == 1);
}

void test_ktq_recipe_u5_ktqi_dfly_iq8r_tp2() {
    std::printf("[TEST] Recipe parity: u5 trellis + i8 + ktqi MoE + fp8_e4m3 Engram + IQ8R DFly2 (TP1 & TP2)...\n");
    Hy4Meta hm;
    RadModelMeta* meta = hm.build(true, true, true);

    for (int world : { 1, 2 }) {
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b{};
            b.kv_block = 4;
            add_ktq_recipe_encs(b);

            RadBuildCtx ctx = rad_fake::spec_ctx(rank, world, 5);
            assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);

            assert(rad_fake::count_op(b, KTQI_OP_MOE_GU) == 3);
            assert(rad_fake::count_op(b, KTQI_OP_MOE_DN) == 3);
            assert(rad_fake::count_op(b, "moe_gemm_q") == 0);
            assert(rad_fake::count_op(b, "moe_gemm") == 0);
            assert(rad_fake::count_op(b, "gemm_nt_q") > 0);
            assert(!has_buf_prefix(b, "eg.pf_"));
            assert(!has_buf_prefix(b, "calib."));

            /* Verify IQ8R group=256 quantisation was declared for DFly2. */
            bool has_iq8r_quant = false;
            for (const auto& op : b.ops) {
                if (op.op == "had_quant_act_i8g" && rad_fake::pint(&op, "group") == 256)
                    has_iq8r_quant = true;
            }
            assert(has_iq8r_quant);

            /* Verify width-sharded placement at TP2. */
            if (world == 2) {
                const auto& mdl = *hyv4flash::models[rad_build_slot(&ctx)];
                assert(!mdl.s.experts_whole);
                assert(mdl.s.n_expert_r == 4);
                assert(mdl.s.expert_base == 0);
                assert(mdl.s.n_ff_exp_r == 256);
            }

            auto dec = rad_fake::kit(b, { 1, 1 }, {});
            for (size_t i = 0; i < dec->pos.size(); ++i) dec->pos[i] = 16;
            auto pf = rad_fake::kit(b, {}, { 16 }, 0);
            auto d_qry = rad_fake::query_pass(b, 2, 6, 5);
            std::vector<int32_t> anchors = { 0, 1 };
            d_qry->b.anchor_rows = anchors.data();

            auto v1 = rad_fake::run_passes(b, hyv4flash::step, { dec.get() }, rank, world);
            CHECK_PASSES(b, v1);
            auto v2 = rad_fake::run_passes(b, hyv4flash::step, { pf.get() }, rank, world);
            CHECK_PASSES(b, v2);
            auto v3 = rad_fake::run_passes(b, hyv4flash::step, { d_qry.get() }, rank, world);
            CHECK_PASSES(b, v3);
        }
    }
}

void test_routed_expert_refusals() {
    std::printf("[TEST] Refuse non-KTQ/non-BF16 routed experts cleanly (RAD_E_UNSUPPORTED)...\n");
    Hy4Meta hm;
    RadModelMeta* meta = hm.build(false, false, false);

    struct BadCase {
        const char* label;
        RadEncoding enc;
    };
    const BadCase cases[] = {
        { "expert_i8", make_i8_w8h_enc() },
        { "expert_iqr", make_u5_trellis_enc() },
        { "expert_e4m3_block", make_expert_e4m3_block_enc() },
        { "expert_e4m3_w4nl", make_expert_w4nl_enc() },
    };

    for (const auto& c : cases) {
        RadBuilder b{};
        b.kv_block = 4;
        b.encs.push_back({ "ffn_gate_up_exps.", c.enc });
        b.encs.push_back({ "ffn_down_exps.", c.enc });
        RadBuildCtx ctx = rad_fake::build_ctx(0, 1);
        int rc = RAD_OK;
        stderr_of([&] { rc = hyv4flash::declare(&b, meta, &ctx); });
        if (rc != RAD_E_UNSUPPORTED) {
            std::fprintf(stderr, "FAIL: expected RAD_E_UNSUPPORTED for %s, got %d\n", c.label, rc);
            assert(false);
        }
    }
}

void test_engram_ram_and_disk_and_no_pf() {
    std::printf("[TEST] Engram RAM + disk placement and absence of dead pf_* buffers...\n");
    Hy4Meta hm;
    /* Test 1: BF16 table with engram_fp8_embedding=1 -> roundtrip quant_act_fp8 + dequant */
    {
        RadModelMeta* meta = hm.build(true, false, true);
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::build_ctx(0, 1);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);

        assert(!has_buf_prefix(b, "eg.pf_"));
        assert(rad_fake::count_op(b, "quant_act_fp8") == 2);
        assert(rad_fake::count_op(b, "dequant") == 2);

        const RecBuf* ids = rad_fake::find_b(b, "eg.ids");
        const RecBuf* ahead = rad_fake::find_b(b, "eg.ids_ahead");
        const RecBuf* rows = rad_fake::find_b(b, "eg.rows");
        assert(ids && ahead && rows);
        assert(ids->d.domain == RAD_DOMAIN_HOST);
        assert(ahead->d.domain == RAD_DOMAIN_HOST);
        assert(rows->d.domain == RAD_DOMAIN_HOST);

        auto pf = rad_fake::kit(b, {}, { 16 }, 0);
        pf->b.n_ahead = 8;
        auto v = rad_fake::run_passes(b, hyv4flash::step, { pf.get() });
        CHECK_PASSES(b, v);
        const rad_fake::RecIssue* ids_is = rad_fake::issue_of(b, *v[0], "engram_ids_multi", 0);
        const rad_fake::RecIssue* gath_is = rad_fake::issue_of(b, *v[0], "embed_lookup_q", 0);
        assert(ids_is && !ids_is->opd.empty() && ids_is->opd.back().kind == RAD_OPK_BUF);
        assert(gath_is && !gath_is->opd.empty() && gath_is->opd.back().kind == RAD_OPK_BUF);
    }

    /* Opt-out check: RADIANCE_HY4_ENGRAM_AHEAD=0 omits the ahead operand even when n_ahead > 0. */
    {
        ScopedEnv no_ahead("RADIANCE_HY4_ENGRAM_AHEAD", "0");
        RadModelMeta* meta = hm.build(true, false, true);
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::build_ctx(0, 1);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);

        auto pf = rad_fake::kit(b, {}, { 16 }, 0);
        pf->b.n_ahead = 8;
        auto v = rad_fake::run_passes(b, hyv4flash::step, { pf.get() });
        CHECK_PASSES(b, v);
        const rad_fake::RecIssue* ids_is = rad_fake::issue_of(b, *v[0], "engram_ids_multi", 0);
        const rad_fake::RecIssue* gath_is = rad_fake::issue_of(b, *v[0], "embed_lookup_q", 0);
        assert(ids_is && !ids_is->opd.empty() && ids_is->opd.back().kind == RAD_OPK_NONE);
        assert(gath_is && !gath_is->opd.empty() && gath_is->opd.back().kind == RAD_OPK_NONE);
    }

    /* Test 2: fp8_e4m3 table -> no roundtrip quant_act_fp8 / dequant, disk/host lookup */
    {
        RadModelMeta* meta = hm.build(true, false, true);
        RadBuilder b{};
        b.kv_block = 4;
        b.encs.push_back({ "engram_table.weight", make_engram_fp8_enc() });
        b.encs.push_back({ "engram_mult", make_bf16_enc() });
        b.encs.push_back({ "ffn_gate_up_exps.", make_bf16_enc() });
        b.encs.push_back({ "ffn_down_exps.", make_bf16_enc() });
        b.encs.push_back({ ".", make_bf16_enc() });
        RadBuildCtx ctx = rad_fake::build_ctx(0, 1);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);

        assert(!has_buf_prefix(b, "eg.pf_"));
        assert(rad_fake::count_op(b, "quant_act_fp8") == 0);
        assert(rad_fake::count_op(b, "dequant") == 0);

        const RecOp* g0 = rad_fake::find_op(b, "embed_lookup_q", 0);
        assert(g0 && g0->w.size() == 2 && g0->w[1] != 0);

        auto dec = rad_fake::kit(b, { 1 }, {});
        auto v = rad_fake::run_passes(b, hyv4flash::step, { dec.get() });
        CHECK_PASSES(b, v);
    }
}

void test_kv_stream_ok_and_streamed_path() {
    std::printf("[TEST] kv_stream_ok streamed path (ring-bound resolve + staged copy + DFly2)...\n");
    Hy4Meta hm;
    RadModelMeta* meta = hm.build(false, true, false);
    RadArchProbe pr{};
    assert(hyv4flash::probe(meta, &pr) == RAD_OK);
    assert(pr.kv_stream_ok == 1);

    RadBuilder b{};
    b.kv_block = 4;
    add_bf16_experts(b);
    RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 5);
    assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);

    assert(rad_fake::count_op(b, "kv_store_streamed") > 0);
    assert(rad_fake::count_op(b, "kv_resolve") > 0);

    const auto& mdl = *hyv4flash::models[rad_build_slot(&ctx)];
    assert(mdl.kv_sparse != 0);

    /* Attach a RadKVStream to the sparse KV group with slots < blocks (ring-bound). */
    constexpr int64_t kBlocks = 16;
    constexpr int64_t kSlots = 4;
    constexpr int64_t kBlockBytes = 4 * 640;
    std::vector<uint8_t> host_mem((size_t)(4 * kBlocks * kBlockBytes), 0);
    std::vector<int32_t> res_arr((size_t)(4 * kBlocks), -1);
    std::vector<int32_t> slot_blk((size_t)(4 * kSlots), -1);
    std::vector<int32_t> slot_st((size_t)(4 * kSlots * 2), 0);
    std::vector<int32_t> ctl(16, 0);

    RadKVStream st{};
    st.host = host_mem.data();
    st.res = res_arr.data();
    st.slot_block = slot_blk.data();
    st.slot_state = slot_st.data();
    st.ctl = ctl.data();
    st.block_bytes = kBlockBytes;
    st.host_layer_stride = kBlocks * kBlockBytes;
    st.slots = kSlots;
    st.host_bytes = (int64_t)host_mem.size();

    /* 1. Ring-bound decode (ctx=2 <= dense_limit, yet ring_bound forces selection + kv_resolve). */
    {
        auto dec = rad_fake::kit(b, { 1 }, {});
        for (size_t i = 0; i < dec->pos.size(); ++i) dec->pos[i] = 2;
        dec->kv[(size_t)(mdl.kv_sparse - 1)].stream = &st;

        RadCtx rc{};
        rc.b = &b;
        rc.batch = &dec->b;
        rc.rank = 0;
        rc.world = 1;
        hyv4flash::step(&rc, &dec->b);
        assert(rc.step_fail.empty());
        assert(report_lint(rad_fake::lint_step(b, { &rc })) == 0);
        const auto ops = rad_fake::issued_ops(b, rc);
        /* 2 sparse layers -> 2 kv_store_streamed, 2 kv_resolve; 2 sliding layers -> 2 mla_row_norm_rope_store */
        assert(rad_fake::count_issued(ops, "kv_store_streamed") == 2);
        assert(rad_fake::count_issued(ops, "mla_row_norm_rope_store") == 2);
        assert(rad_fake::count_issued(ops, "kv_store") == 0);
        assert(rad_fake::count_issued(ops, "kv_resolve") == 2);
    }

    /* 2. Staged prefill pass: kv_store_streamed + staged kv_store, no kv_resolve. */
    {
        auto pf = rad_fake::kit(b, {}, { 16 }, 0);
        pf->kv[(size_t)(mdl.kv_sparse - 1)].stream = &st;

        RadCtx rc{};
        rc.b = &b;
        rc.batch = &pf->b;
        rc.rank = 0;
        rc.world = 1;
        rc.stage_on = true;
        hyv4flash::step(&rc, &pf->b);
        assert(rc.step_fail.empty());
        assert(report_lint(rad_fake::lint_step(b, { &rc })) == 0);
        const auto ops = rad_fake::issued_ops(b, rc);
        assert(rad_fake::count_issued(ops, "kv_store_streamed") == 2);
        assert(rad_fake::count_issued(ops, "mla_row_norm_rope_store") == 2);
        assert(rad_fake::count_issued(ops, "kv_store") == 2);
        assert(rad_fake::count_issued(ops, "kv_resolve") == 0);
        assert(rc.stages.size() == 2);
    }

    /* 3. DFly2 query pass on streamed sparse group. */
    {
        auto d_qry = rad_fake::query_pass(b, 1, 6, 5);
        std::vector<int32_t> anchors = { 0 };
        d_qry->b.anchor_rows = anchors.data();
        d_qry->kv[(size_t)(mdl.kv_sparse - 1)].stream = &st;

        RadCtx rc{};
        rc.b = &b;
        rc.batch = &d_qry->b;
        rc.rank = 0;
        rc.world = 1;
        hyv4flash::step(&rc, &d_qry->b);
        assert(rc.step_fail.empty());
        assert(report_lint(rad_fake::lint_step(b, { &rc })) == 0);
        const auto ops = rad_fake::issued_ops(b, rc);
        assert(rad_fake::count_issued(ops, "kv_store_streamed") == 1);
        assert(rad_fake::count_issued(ops, "kv_resolve") == 1);
    }
}

void test_control_vector_hc_project() {
    std::printf("[TEST] Control vector (control_vector_ok + HcProject declare/step)...\n");
    Hy4Meta hm;
    RadModelMeta* meta = hm.build(false, false, false);
    RadArchProbe pr{};
    assert(hyv4flash::probe(meta, &pr) == RAD_OK);
    assert(pr.control_vector_ok == 1);

    const int64_t n_layers = 4;
    const int64_t n_embd = 512;
    std::vector<float> dirs((size_t)(n_layers * n_embd), 0.125f);
    std::vector<float> scales((size_t)n_layers, 0.0f);
    scales[1] = 1.0f;
    scales[3] = -0.5f;

    RadControlVector cv{};
    cv.dir = dirs.data();
    cv.scales = scales.data();
    cv.n_layers = n_layers;
    cv.n_embd = n_embd;

    RadBuilder b{};
    b.kv_block = 4;
    add_bf16_experts(b);
    RadBuildCtx ctx = rad_fake::build_ctx(0, 1);
    ctx.cvec = &cv;
    assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);

    assert(rad_fake::find_b(b, "projection_on") != nullptr);
    assert(rad_fake::count_op(b, "hc_project") == 2);

    auto dc = rad_fake::kit(b, { 1 }, {});
    dc->b.control_vector = 1;
    auto v_on = rad_fake::run_passes(b, hyv4flash::step, { dc.get() });
    CHECK_PASSES(b, v_on);
    assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v_on[0]), "hc_project") == 2);

    auto dc2 = rad_fake::kit(b, { 1 }, {});
    dc2->b.control_vector = 0;
    auto v_off = rad_fake::run_passes(b, hyv4flash::step, { dc2.get() });
    CHECK_PASSES(b, v_off);
    assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v_off[0]), "hc_project") == 0);

    /* CAST v3 per-token multi-gate control vector (tgate_row_gates buffer + eval/add ops). */
    {
        std::vector<float> tg_tbl((size_t)(2 * n_embd), 0.25f);
        std::vector<float> tg_cfg(5, 0.5f);
        std::vector<float> tg_dir((size_t)n_embd, 0.125f);
        RadControlVector cv_tg{};
        cv_tg.n_layers = n_layers;
        cv_tg.n_embd = n_embd;
        cv_tg.tgate_n_gates = 1;
        cv_tg.tgate_gate_layer = 1;
        cv_tg.tgate_first = 2;
        cv_tg.tgate_last = 3;
        cv_tg.tgate_scale = 0.5f;
        cv_tg.tgate_tbl = tg_tbl.data();
        cv_tg.tgate_cfg = tg_cfg.data();
        cv_tg.tgate_dir = tg_dir.data();

        RadBuilder btg{};
        btg.kv_block = 4;
        add_bf16_experts(btg);
        RadBuildCtx ctxtg = rad_fake::build_ctx(0, 1);
        ctxtg.cvec = &cv_tg;
        assert(hyv4flash::declare(&btg, meta, &ctxtg) == RAD_OK);
        assert(rad_fake::find_b(btg, "tgate_row_gates") != nullptr);
        assert(rad_fake::count_op(btg, "hc_token_gate_eval") == 1);
        assert(rad_fake::count_op(btg, "hc_token_gate_add") == 2);

        auto ktg = rad_fake::kit(btg, { 2 }, {});
        ktg->b.control_vector = 1;
        auto vtg = rad_fake::run_passes(btg, hyv4flash::step, { ktg.get() });
        CHECK_PASSES(btg, vtg);
        const auto opstg = rad_fake::issued_ops(btg, *vtg[0]);
        assert(rad_fake::count_issued(opstg, "hc_token_gate_eval") == 1);
        assert(rad_fake::count_issued(opstg, "hc_token_gate_add") == 2);
    }

    /* --spec-ngram (max_spec > 0 with draft_head_off = 1): leaves DFly2 undeclared while sizing
     * trunk verify buffers for max_spec. */
    {
        Hy4Meta hm_df;
        RadModelMeta* meta_df = hm_df.build(false, true, false);
        RadBuilder bng{};
        bng.kv_block = 4;
        add_bf16_experts(bng);
        RadBuildCtx ctxng = rad_fake::build_ctx(0, 1);
        ctxng.max_spec = 5;
        ctxng.draft_head_off = 1;
        assert(hyv4flash::declare(&bng, meta_df, &ctxng) == RAD_OK);
        assert(bng.drafter.kind == RAD_DRAFT_NONE);
        assert(rad_fake::count_op(bng, "dfly_sel") == 0);
        auto kver = rad_fake::kit(bng, { 6 }, {});
        auto vng = rad_fake::run_passes(bng, hyv4flash::step, { kver.get() });
        CHECK_PASSES(bng, vng);
    }
}

void test_probe_reset_and_step_pass_key_guards() {
    std::printf("[TEST] ProbeReset RAII guard, step() null/bounds guards, and pass_key() edge cases...\n");
    for (auto& slot : hyv4flash::models) slot.reset();

    Hy4Meta hm;
    RadModelMeta* meta = hm.build(false, true, false);

    /* 1. shape_probe=1 resets probe_model on both success and failure. */
    {
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 5);
        ctx.shape_probe = 1;
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        assert(hyv4flash::probe_model == nullptr);
        assert(hyv4flash::models[rad_build_slot(&ctx)] == nullptr);
    }
    {
        RadBuilder b{};
        b.kv_block = 4;
        b.encs.push_back({ "ffn_gate_up_exps.", make_i8_w8h_enc() });
        b.encs.push_back({ "ffn_down_exps.", make_i8_w8h_enc() });
        RadBuildCtx ctx = rad_fake::build_ctx(0, 1);
        ctx.shape_probe = 1;
        int rc = RAD_OK;
        stderr_of([&] { rc = hyv4flash::declare(&b, meta, &ctx); });
        assert(rc == RAD_E_UNSUPPORTED);
        assert(hyv4flash::probe_model == nullptr);
    }

    /* 2. step() and pass_key() null & bounds guards before any model is declared. */
    RadBuilder b{};
    b.kv_block = 4;
    add_bf16_experts(b);
    auto dc = rad_fake::kit(b, { 1 }, {});
    {
        hyv4flash::step(nullptr, &dc->b);
        RadCtx rc{};
        rc.b = &b;
        hyv4flash::step(&rc, nullptr);
        assert(rc.step_fail.empty());

        rc.batch = &dc->b;
        rc.rank = -1;
        hyv4flash::step(&rc, &dc->b);
        assert(!rc.step_fail.empty());

        rc.step_fail.clear();
        rc.rank = MAX_RANKS;
        hyv4flash::step(&rc, &dc->b);
        assert(!rc.step_fail.empty());

        rc.step_fail.clear();
        rc.rank = 0;
        rc.slot_base = MAX_SLOTS;
        hyv4flash::step(&rc, &dc->b);
        assert(!rc.step_fail.empty());

        rc.step_fail.clear();
        rc.slot_base = 3;
        hyv4flash::step(&rc, &dc->b);
        assert(!rc.step_fail.empty());
    }
    {
        assert(hyv4flash::pass_key(nullptr, &dc->b, nullptr) == 0);
        RadCtx rc{};
        assert(hyv4flash::pass_key(&rc, nullptr, nullptr) == 0);
        rc.rank = -1;
        assert(hyv4flash::pass_key(&rc, &dc->b, nullptr) == 0);
        rc.rank = 0;
        rc.slot_base = MAX_SLOTS;
        assert(hyv4flash::pass_key(&rc, &dc->b, nullptr) == 0);
        rc.slot_base = 3;
        assert(hyv4flash::pass_key(&rc, &dc->b, nullptr) == 0);
    }

    /* 3. pass_key() values on a declared slot. */
    RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 5);
    assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
    RadCtx rc{};
    rc.b = &b;
    rc.rank = 0;
    rc.world = 1;
    rc.slot_base = rad_build_slot(&ctx);

    auto k_dec_all = rad_fake::kit(b, { 1, 1 }, {});
    for (size_t i = 0; i < k_dec_all->pos.size(); ++i) k_dec_all->pos[i] = 2;
    k_dec_all->b.positions_h = k_dec_all->pos.data();
    assert(hyv4flash::pass_key(&rc, &k_dec_all->b, nullptr) == (1u | 8u));

    auto k_dec_sel = rad_fake::kit(b, { 1, 1 }, {});
    for (size_t i = 0; i < k_dec_sel->pos.size(); ++i) k_dec_sel->pos[i] = 16;
    k_dec_sel->b.positions_h = k_dec_sel->pos.data();
    assert(hyv4flash::pass_key(&rc, &k_dec_sel->b, nullptr) == (1u | 2u | 8u));

    k_dec_sel->b.n_out = 1;
    assert(hyv4flash::pass_key(&rc, &k_dec_sel->b, nullptr) == (1u | 2u));

    auto k_pf = rad_fake::kit(b, {}, { 8 }, 0);
    assert(hyv4flash::pass_key(&rc, &k_pf->b, nullptr) == 0);

    auto k_dctx = rad_fake::context_pass(b, *k_dec_all);
    assert(hyv4flash::pass_key(&rc, &k_dctx->b, nullptr) == 17u);

    auto k_dqry = rad_fake::query_pass(b, 1, 6, 5);
    assert(hyv4flash::pass_key(&rc, &k_dqry->b, nullptr) == 9u);
}

void test_k19_moe_gather_inv_i8g() {
    std::printf("[TEST] K-19 moe_gather_inv_i8g fusion into ffn_latent_out (g8=128/256 + fallbacks)...\n");
    Hy4Meta hm;
    hm.build(false, false, false);
    hm.m.n_expert = 16;
    hm.m.n_expert_used = 16;
    hm.set("num_experts_per_tok", "16");
    RadModelMeta* meta = hm.refresh();

    auto set_lat_out_enc = [](RadBuilder& b, const RadEncoding& enc) {
        bool found = false;
        for (auto& kv : b.encs) {
            if (kv.first == ".ffn_latent_out.") {
                kv.second = enc;
                found = true;
                break;
            }
        }
        assert(found);
    };

    const char* prev_env = std::getenv("RADIANCE_HY4_FUSE_GATHER_Q8");
    const bool had_env = prev_env != nullptr;
    const std::string saved_env = had_env ? prev_env : "";
    auto restore_env = [&]() {
        if (had_env) setenv("RADIANCE_HY4_FUSE_GATHER_Q8", saved_env.c_str(), 1);
        else unsetenv("RADIANCE_HY4_FUSE_GATHER_Q8");
    };

    auto run_case = [&](const RadEncoding& lat_out_enc, int world, bool env_on, bool op_declared,
                        bool expect_fused, int64_t expect_g8) {
        if (env_on) unsetenv("RADIANCE_HY4_FUSE_GATHER_Q8");
        else setenv("RADIANCE_HY4_FUSE_GATHER_Q8", "0", 1);

        int quant_ops = 0;
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b{};
            b.kv_block = 4;
            if (!op_declared) b.undeclared.insert("moe_gather_inv_i8g");
            add_ktq_recipe_encs(b);
            set_lat_out_enc(b, lat_out_enc);

            RadBuildCtx ctx = rad_fake::build_ctx(rank, world);
            assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
            assert(b.asked_undeclared.empty());

            const auto& mdl = *hyv4flash::models[rad_build_slot(&ctx)];
            assert(mdl.s.top_k == 16 && mdl.s.latent == 512);

            const int expect_q8_ops = expect_fused ? 3 : 0;
            const int expect_inv_ops = expect_fused ? 0 : 3;
            assert(rad_fake::count_op(b, "moe_gather_inv_i8g") == expect_q8_ops);
            assert(rad_fake::count_op(b, "moe_gather_inv") == expect_inv_ops);
            assert(rad_fake::count_op(b, "moe_gather") == 0);

            for (int l = 1; l <= 3; ++l) {
                const auto& ffn = mdl.layers[(size_t)l].ffn;
                assert(ffn.moe.gather_inv);
                assert(ffn.moe.gather_q8 == expect_fused);
                assert(ffn.lat_out.fed == expect_fused);
                if (expect_fused) {
                    assert(ffn.lat_out.op_q == 0);
                    assert(ffn.lat_out.g8 == expect_g8);
                    assert(ffn.w.sum.q8 != 0 && ffn.w.sum.s8 != 0 && ffn.w.sum.g8 == expect_g8);
                    assert(ffn.lat_out.q8 == ffn.w.sum.q8 && ffn.lat_out.s8 == ffn.w.sum.s8);
                    const RecOp* go = rad_fake::find_op(b, "moe_gather_inv_i8g", l - 1);
                    assert(go && go->reads.size() == 3 && go->writes.size() == 3);
                    assert(rad_fake::pint(go, "group") == expect_g8);
                    assert(rad_fake::pint(go, "n") == 512 && rad_fake::pint(go, "top_k") == 16);
                    assert(rad_fake::pstr(go, "dtype") == "bf16");
                    assert(go->writes[0] == ffn.w.sum.q8 && go->writes[1] == ffn.w.sum.s8 &&
                           go->writes[2] == ffn.w.lat.x);
                } else if (ffn.lat_out.i8) {
                    assert(ffn.lat_out.op_q != 0);
                }
                const std::string wn = "blk." + std::to_string(l) + ".ffn_latent_out.weight";
                int n_maps = 0;
                for (const auto& mp : b.maps)
                    if (mp.declared == wn) ++n_maps;
                assert(n_maps == 1);
            }

            auto dec = rad_fake::kit(b, { 1, 1 }, {});
            auto pf = rad_fake::kit(b, {}, { 16 }, 0);
            auto v_dec = rad_fake::run_passes(b, hyv4flash::step, { dec.get() }, rank, world);
            CHECK_PASSES(b, v_dec);
            auto v_pf = rad_fake::run_passes(b, hyv4flash::step, { pf.get() }, rank, world);
            CHECK_PASSES(b, v_pf);

            const auto dec_ops = rad_fake::issued_ops(b, *v_dec[0]);
            assert(rad_fake::count_issued(dec_ops, "moe_gather_inv_i8g") == expect_q8_ops);
            assert(rad_fake::count_issued(dec_ops, "moe_gather_inv") == expect_inv_ops);

            const auto pf_ops = rad_fake::issued_ops(b, *v_pf[0]);
            assert(rad_fake::count_issued(pf_ops, "moe_gather_inv_i8g") == expect_q8_ops);
            assert(rad_fake::count_issued(pf_ops, "moe_gather_inv") == expect_inv_ops);

            quant_ops = rad_fake::count_op(b, "had_quant_act_i8g");
        }
        return quant_ops;
    };

    for (int world : { 1, 2 }) {
        const int q_fused_128 = run_case(make_i8_w8h_enc(), world, true, true, true, 128);
        const int q_off_128 = run_case(make_i8_w8h_enc(), world, false, true, false, 128);
        assert(q_fused_128 + 3 == q_off_128);

        const int q_fused_256 = run_case(make_iq8r_enc(), world, true, true, true, 256);
        const int q_off_256 = run_case(make_iq8r_enc(), world, false, true, false, 256);
        assert(q_fused_256 + 3 == q_off_256);
    }

    run_case(make_iq8r_enc(), 1, true, false, false, 256);  /* undeclared op -> fallback */
    run_case(make_i8_w8_enc(), 1, true, true, false, 128);   /* non-rotated i8 -> fallback */
    run_case(make_bf16_enc(), 1, true, true, false, 0);      /* bf16 -> fallback */

    restore_env();
}

void test_width_sharded_moe_placement_and_fallbacks() {
    std::printf("[TEST] Width-sharded KTQ MoE placement (TP2/TP4 + env/mixed/bf16 fallbacks)...\n");
    const char* prev_hy4 = std::getenv("RADIANCE_HY4_EXPERTS_WHOLE");
    const bool had_hy4 = prev_hy4 != nullptr;
    const std::string saved_hy4 = had_hy4 ? prev_hy4 : "";
    const char* prev_gen = std::getenv("RADIANCE_EXPERTS_WHOLE");
    const bool had_gen = prev_gen != nullptr;
    const std::string saved_gen = had_gen ? prev_gen : "";
    auto restore_env = [&]() {
        if (had_hy4) setenv("RADIANCE_HY4_EXPERTS_WHOLE", saved_hy4.c_str(), 1);
        else unsetenv("RADIANCE_HY4_EXPERTS_WHOLE");
        if (had_gen) setenv("RADIANCE_EXPERTS_WHOLE", saved_gen.c_str(), 1);
        else unsetenv("RADIANCE_EXPERTS_WHOLE");
    };
    unsetenv("RADIANCE_HY4_EXPERTS_WHOLE");
    unsetenv("RADIANCE_EXPERTS_WHOLE");

    /* 1. Ffn::place checks with Hy4-flash dimensions (n_expert=512, n_ff_exp=1536). */
    auto make_place_shape = [](int world, int rank, int64_t n_ff_exp = 1536) {
        hyv4flash::Shape s{};
        s.world = world;
        s.rank = rank;
        s.n_expert = 512;
        s.n_ff_exp = n_ff_exp;
        return s;
    };
    {
        auto s2 = make_place_shape(2, 1);
        assert(hyv4flash::Ffn::place(s2, true) == RAD_OK);
        assert(!s2.experts_whole && s2.n_expert_r == 512 && s2.n_ff_exp_r == 768 && s2.expert_base == 0);

        auto s4 = make_place_shape(4, 3);
        assert(hyv4flash::Ffn::place(s4, true) == RAD_OK);
        assert(!s4.experts_whole && s4.n_expert_r == 512 && s4.n_ff_exp_r == 384 && s4.expert_base == 0);

        auto s_bf = make_place_shape(2, 1);
        assert(hyv4flash::Ffn::place(s_bf, false) == RAD_OK);
        assert(s_bf.experts_whole && s_bf.n_expert_r == 256 && s_bf.n_ff_exp_r == 1536 && s_bf.expert_base == 256);

        auto s_ndiv = make_place_shape(4, 2, 768);
        assert(hyv4flash::Ffn::place(s_ndiv, true) == RAD_OK);
        assert(s_ndiv.experts_whole && s_ndiv.n_expert_r == 128 && s_ndiv.n_ff_exp_r == 768 && s_ndiv.expert_base == 256);

        setenv("RADIANCE_HY4_EXPERTS_WHOLE", "1", 1);
        auto s_hy4w = make_place_shape(2, 1);
        assert(hyv4flash::Ffn::place(s_hy4w, true) == RAD_OK);
        assert(s_hy4w.experts_whole && s_hy4w.n_expert_r == 256 && s_hy4w.n_ff_exp_r == 1536 && s_hy4w.expert_base == 256);
        unsetenv("RADIANCE_HY4_EXPERTS_WHOLE");

        setenv("RADIANCE_EXPERTS_WHOLE", "1", 1);
        auto s_genw = make_place_shape(2, 1);
        assert(hyv4flash::Ffn::place(s_genw, true) == RAD_OK);
        assert(s_genw.experts_whole && s_genw.n_expert_r == 256 && s_genw.n_ff_exp_r == 1536 && s_genw.expert_base == 256);
        unsetenv("RADIANCE_EXPERTS_WHOLE");
    }

    /* 2. Full declare + step with real Hy4 routed dimensions (E=512, top_k=16, F=1536, latent=512). */
    Hy4Meta hm;
    hm.build(false, false, false);
    hm.m.n_expert = 512;
    hm.m.n_expert_used = 16;
    hm.set("num_experts_per_tok", "16");
    hm.set("moe_intermediate_size", "1536");
    RadModelMeta* meta = hm.refresh();

    auto set_ktq_1536 = [](RadBuilder& b) {
        add_ktq_recipe_encs(b);
        RadEncoding exl_gu{}, exl_dn{};
        assert(ktqi_encoding_make(80, KTQI_CB_MAD, 1, 3072, 512, &exl_gu) == RAD_OK);
        assert(ktqi_encoding_make(80, KTQI_CB_MAD, 0, 512, 1536, &exl_dn) == RAD_OK);
        for (auto& kv : b.encs) {
            if (kv.first == "ffn_gate_up_exps.") kv.second = exl_gu;
            if (kv.first == "ffn_down_exps.") kv.second = exl_dn;
        }
    };

    for (int world : { 2, 4 }) {
        const int ranks[2] = { 0, world - 1 };
        for (int rank : ranks) {
            RadBuilder b{};
            b.kv_block = 4;
            set_ktq_1536(b);

            RadBuildCtx ctx = rad_fake::build_ctx(rank, world);
            assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);

            const auto& mdl = *hyv4flash::models[rad_build_slot(&ctx)];
            const int64_t F = 1536 / world;
            assert(!mdl.s.experts_whole);
            assert(mdl.s.n_expert_r == 512);
            assert(mdl.s.expert_base == 0);
            assert(mdl.s.n_ff_exp_r == F);

            const auto& moe = mdl.layers[1].ffn.moe;
            assert(moe.c.probed_expert == 0);
            assert(moe.c.n_expert == 512 && moe.c.n_expert_all == 512 && moe.c.n_ff_exp == F);
            assert((int)moe.ktq_bank.gu[0].size() == 512 && (int)moe.ktq_bank.dn[0].size() == 512);
            for (int idx : { 0, 511 }) {
                const RecWeight& gu_rec = b.weights[moe.ktq_bank.gu[0][(size_t)idx] - 1];
                const RecWeight& gu_suh = b.weights[moe.ktq_bank.gu[1][(size_t)idx] - 1];
                const RecWeight& gu_su1 = b.weights[moe.ktq_bank.gu[2][(size_t)idx] - 1];
                const RecWeight& gu_svh = b.weights[moe.ktq_bank.gu[3][(size_t)idx] - 1];
                assert(gu_rec.d.shard == RAD_SHARD_ROW && gu_rec.d.n_row_parts == 2);
                assert(gu_rec.d.row_parts[0] == F / 16 && gu_rec.d.row_parts[1] == F / 16);
                assert(gu_suh.d.shard == RAD_SHARD_NONE && gu_suh.d.n_row_parts == 0);
                assert(gu_su1.d.shard == RAD_SHARD_NONE && gu_su1.d.n_row_parts == 0);
                assert(gu_svh.d.shard == RAD_SHARD_ROW && gu_svh.d.n_row_parts == 2);
                assert(gu_svh.d.row_parts[0] == F && gu_svh.d.row_parts[1] == F);

                const RecWeight& dn_rec = b.weights[moe.ktq_bank.dn[0][(size_t)idx] - 1];
                const RecWeight& dn_suh = b.weights[moe.ktq_bank.dn[1][(size_t)idx] - 1];
                const RecWeight& dn_svh = b.weights[moe.ktq_bank.dn[2][(size_t)idx] - 1];
                assert(dn_rec.d.shard == RAD_SHARD_COL && dn_rec.d.n_row_parts == 0);
                assert(dn_suh.d.shard == RAD_SHARD_COL && dn_suh.d.n_row_parts == 0);
                assert(dn_svh.d.shard == RAD_SHARD_NONE && dn_svh.d.n_row_parts == 0);
            }
            assert(!b.notes.empty() &&
                   b.notes.back().find("experts sliced per rank") != std::string::npos);

            auto dec = rad_fake::kit(b, { 1, 1 }, {});
            auto pf = rad_fake::kit(b, {}, { 16 }, 0);
            CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { dec.get() }, rank, world));
            CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { pf.get() }, rank, world));
        }
    }

    /* 3. RADIANCE_HY4_EXPERTS_WHOLE=1 forces EP fallback at TP2. */
    {
        setenv("RADIANCE_HY4_EXPERTS_WHOLE", "1", 1);
        RadBuilder b{};
        b.kv_block = 4;
        set_ktq_1536(b);

        RadBuildCtx ctx = rad_fake::build_ctx(1, 2);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);

        const auto& mdl = *hyv4flash::models[rad_build_slot(&ctx)];
        assert(mdl.s.experts_whole);
        assert(mdl.s.n_expert_r == 256);
        assert(mdl.s.expert_base == 256);
        assert(mdl.s.n_ff_exp_r == 1536);

        const auto& moe = mdl.layers[1].ffn.moe;
        assert(moe.c.probed_expert == 256);
        for (int p = 0; p < 4; ++p)
            assert(b.weights[moe.ktq_bank.gu[p][0] - 1].d.shard == RAD_SHARD_NONE &&
                   b.weights[moe.ktq_bank.gu[p][0] - 1].d.n_row_parts == 0);
        for (int p = 0; p < 3; ++p)
            assert(b.weights[moe.ktq_bank.dn[p][0] - 1].d.shard == RAD_SHARD_NONE);
        assert(!b.notes.empty() &&
               b.notes.back().find("experts whole per rank") != std::string::npos);

        auto dec = rad_fake::kit(b, { 1, 1 }, {});
        CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { dec.get() }, 1, 2));
        unsetenv("RADIANCE_HY4_EXPERTS_WHOLE");
    }

    /* 4. Mixed BF16/KTQ and all-BF16 experts preserve experts_whole == true at TP2. */
    {
        RadBuilder b{};
        b.kv_block = 4;
        b.encs.push_back({ "blk.2.ffn_gate_up_exps.", make_bf16_enc() });
        b.encs.push_back({ "blk.2.ffn_down_exps.", make_bf16_enc() });
        RadEncoding exl_gu{}, exl_dn{};
        assert(ktqi_encoding_make(80, KTQI_CB_MAD, 1, 3072, 512, &exl_gu) == RAD_OK);
        assert(ktqi_encoding_make(80, KTQI_CB_MAD, 0, 512, 1536, &exl_dn) == RAD_OK);
        b.encs.push_back({ "ffn_gate_up_exps.", exl_gu });
        b.encs.push_back({ "ffn_down_exps.", exl_dn });
        b.encs.push_back({ ".", make_bf16_enc() });

        RadBuildCtx ctx = rad_fake::build_ctx(1, 2);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);

        const auto& mdl = *hyv4flash::models[rad_build_slot(&ctx)];
        assert(mdl.s.experts_whole);
        assert(mdl.s.n_expert_r == 256);
        assert(mdl.s.expert_base == 256);
        assert(mdl.s.n_ff_exp_r == 1536);
        assert(mdl.layers[1].ffn.moe.c.expert_ktqi == 1);
        assert(mdl.layers[2].ffn.moe.c.expert_bf16 == 1);
        assert(mdl.layers[3].ffn.moe.c.expert_ktqi == 1);

        auto dec = rad_fake::kit(b, { 1, 1 }, {});
        CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { dec.get() }, 1, 2));
    }
    {
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);

        RadBuildCtx ctx = rad_fake::build_ctx(1, 2);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);

        const auto& mdl = *hyv4flash::models[rad_build_slot(&ctx)];
        assert(mdl.s.experts_whole);
        assert(mdl.s.n_expert_r == 256);
        assert(mdl.s.expert_base == 256);
        assert(mdl.s.n_ff_exp_r == 1536);

        auto dec = rad_fake::kit(b, { 1, 1 }, {});
        CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { dec.get() }, 1, 2));
    }

    restore_env();
}

void test_x07_i8_latent_kv() {
    std::printf("[TEST] X-07 i8 latent KV via head_dim sizing (656 B sparse, bf16 sliding, DFly2)...\n");
    Hy4Meta hm;
    RadModelMeta* meta = hm.build(true, true, false); /* 4 layers (sparse + sliding) + DFly2 */

    RadBuilder b{};
    b.kv_block = 4;
    add_ktq_recipe_encs(b);

    RadBuildCtx ctx = rad_fake::spec_ctx(0, 2, 5);
    ctx.kv_dtype = RAD_I8;
    assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
    assert(b.asked_undeclared.empty());

    const auto& mdl = *hyv4flash::models[rad_build_slot(&ctx)];
    assert(mdl.s.kv_i8);
    assert(mdl.kv_sparse != 0 && mdl.kv_sliding != 0);

    const auto& g_sparse = b.kv_groups[mdl.kv_sparse - 1].d;
    const auto& g_sliding = b.kv_groups[mdl.kv_sliding - 1].d;
    /* L=512, R=64 -> row_bytes = 512 + 4*(512/128) + 2*64 = 656 -> head_dim = (656 - 4)/2 = 326. */
    assert(g_sparse.dtype == RAD_I8);
    assert(g_sparse.n_head_kv == 1);
    assert(g_sparse.head_dim == 326);
    assert(rad_kv_row_elems(g_sparse.dtype, g_sparse.head_dim) == 656);
    assert(g_sliding.dtype == RAD_BF16);
    assert(g_sliding.head_dim == 288);

    /* Sparse trunk + DFly2 use hy4_kv_store (i8, rope_dim=64) and wht128 absorb/sinks. */
    assert(rad_fake::count_op(b, "hy4_kv_store") > 0);
    assert(rad_fake::count_op(b, "hy4_kv_store_streamed") > 0);
    const RecOp* hs = rad_fake::find_op(b, "hy4_kv_store", 0);
    assert(hs && rad_fake::pstr(hs, "kv_dtype") == "i8" && rad_fake::pint(hs, "rope_dim") == 64 &&
           rad_fake::pint(hs, "head_dim") == 288);

    bool found_wht128_absorb = false;
    bool found_i8_sel = false;
    for (const auto& op : b.ops) {
        if (op.op == "mla_project_kv" && rad_fake::pstr(&op, "mode") == "absorb" &&
            rad_fake::pstr(&op, "kv_rot") == "wht128")
            found_wht128_absorb = true;
        if (op.op == "mla_attn_sel_sink" && rad_fake::pstr(&op, "kv_dtype") == "i8" &&
            rad_fake::pstr(&op, "kv_rot") == "wht128")
            found_i8_sel = true;
    }
    assert(found_wht128_absorb);
    assert(found_i8_sel);

    auto dec = rad_fake::kit(b, { 1, 1 }, {});
    auto pf = rad_fake::kit(b, {}, { 16 }, 0);
    auto d_ctx = rad_fake::context_pass(b, *dec);
    auto d_qry = rad_fake::query_pass(b, 1, 6, 5);
    std::vector<int32_t> anchors = { 0 };
    d_qry->b.anchor_rows = anchors.data();
    CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { dec.get() }, 0, 2));
    CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { pf.get() }, 0, 2));
    CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { d_ctx.get(), d_qry.get() }, 0, 2));

    /* Refusal check: non-128-multiple sparse kv_lora_rank must be refused cleanly for RAD_I8. */
    Hy4Meta bad_hm;
    bad_hm.build(false, false, false);
    bad_hm.set("kv_lora_rank", "96");
    RadModelMeta* bad_meta = bad_hm.refresh();
    RadBuilder b_bad{};
    b_bad.kv_block = 4;
    RadBuildCtx bad_ctx = rad_fake::build_ctx(0, 1);
    bad_ctx.kv_dtype = RAD_I8;
    assert(hyv4flash::declare(&b_bad, bad_meta, &bad_ctx) == RAD_E_UNSUPPORTED);
}

void test_f12_f20_f27_trunk_fusions() {
    std::printf("[TEST] F12 hc_enter, F20 engram_ids_multi, and F27 engram_gate_ihc_attn...\n");
    Hy4Meta hm;
    RadModelMeta* meta = hm.build(true, false, true);  /* 2 Engram layers */

    /* Fusions ON (default when ops are declared). */
    {
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::build_ctx(0, 1);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);

        assert(rad_fake::count_op(b, "hc_enter") == 1);
        assert(rad_fake::count_op(b, "engram_ids_multi") == 2); /* dec + prefill */
        assert(rad_fake::count_op(b, "engram_ids") == 0);
        assert(rad_fake::count_op(b, "engram_gate_ihc_attn") == 2);

        auto dec = rad_fake::kit(b, { 1, 1 }, {});
        auto pf = rad_fake::kit(b, {}, { 16 }, 0);
        CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { dec.get() }));
        CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { pf.get() }));
    }

    /* Fallbacks OFF via RADIANCE_HY4_FUSE_*=0. */
    {
        ScopedEnv g1("RADIANCE_HY4_FUSE_HC_ENTER", "0");
        ScopedEnv g2("RADIANCE_HY4_FUSE_ENGRAM_MULTI", "0");
        ScopedEnv g3("RADIANCE_HY4_FUSE_ENGRAM_GATE_IHC", "0");

        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::build_ctx(0, 1);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);

        assert(rad_fake::count_op(b, "hc_enter") == 0);
        assert(rad_fake::count_op(b, "engram_ids_multi") == 0);
        assert(rad_fake::count_op(b, "engram_ids") == 4); /* 2 layers x (dec + pf) */
        assert(rad_fake::count_op(b, "engram_gate_ihc_attn") == 0);

        auto dec = rad_fake::kit(b, { 1 }, {});
        CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { dec.get() }));
    }
}

void test_dfly_coupled_and_short_block() {
    std::printf("[TEST] DFly2 draft_coupling=1 and short-block drafting (block_lo=4)...\n");
    Hy4Meta hm;
    RadModelMeta* meta = hm.build(true, true, false);
    RadBuilder b{};
    b.kv_block = 4;
    add_bf16_experts(b);

    RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 5);
    ctx.draft_coupling = 1;
    assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
    assert(b.drafter_short == 4);
    assert(rad_fake::count_op(b, "mtp_couple_propose") == 5);
    assert(rad_fake::find_b(b, "mtp_couple_draws") != nullptr);
    assert(rad_fake::find_b(b, "mtp_couple_state") != nullptr);

    auto dec = rad_fake::kit(b, { 1, 1 }, {});
    for (size_t i = 0; i < dec->pos.size(); ++i) dec->pos[i] = 16;
    auto d_ctx = rad_fake::context_pass(b, *dec);

    /* Short block: 4 rows per sequence, 3 chain rounds. */
    auto d_short = rad_fake::query_pass(b, 2, 4, 3);
    std::vector<int32_t> anchors = { 0, 1 };
    std::vector<int32_t> seq_ids = { 0, 1 };
    d_short->b.anchor_rows = anchors.data();
    d_short->b.seq_ids = seq_ids.data();
    auto v_short = rad_fake::run_passes(b, hyv4flash::step, { d_ctx.get(), d_short.get() });
    CHECK_PASSES(b, v_short);
    assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v_short[1]), "mtp_couple_propose") == 3);
}

void test_mixed_strided_sidx_and_engram() {
    std::printf("[TEST] Mixed decode+prefill batch with strided state_index (pitch=3) and Engram...\n");
    Hy4Meta hm;
    RadModelMeta* meta = hm.build(true, false, true);
    RadBuilder b{};
    b.kv_block = 4;
    add_bf16_experts(b);
    RadBuildCtx ctx = rad_fake::build_ctx(0, 1);
    assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);

    auto mix = rad_fake::kit(b, { 1 }, { 8 }, 0);
    std::vector<int32_t> strided_sidx = { 0, -999, -999, 1, -999, -999 };
    for (auto& g : mix->kv) {
        g.state_index = strided_sidx.data();
        g.state_index_pitch = 3;
    }
    mix->b.n_ahead = 8;
    auto v = rad_fake::run_passes(b, hyv4flash::step, { mix.get() });
    CHECK_PASSES(b, v);
    const auto ops = rad_fake::issued_ops(b, *v[0]);
    assert(rad_fake::count_issued(ops, "engram_ids_multi") == 2);
    assert(rad_fake::count_issued(ops, "qsa_work_pool_tail") >= 1);
}

void test_indexer_fp8_and_int8() {
    std::printf("[TEST] RADIANCE_HY4_INDEXER=fp8 and int8 packed-page indexer modes...\n");
    Hy4Meta hm;
    RadModelMeta* meta = hm.build(false, false, false);
    for (const char* mode : { "fp8", "int8" }) {
        ScopedEnv env("RADIANCE_HY4_INDEXER", mode);
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::build_ctx(0, 1);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        const char* want_op = std::strcmp(mode, "int8") == 0 ? "idx_pool_gated_i8" : "idx_pool_gated_fp8";
        const RecOp* pool = rad_fake::find_op(b, want_op, 0);
        assert(pool != nullptr);
        assert(rad_fake::count_op(b, "qsa_work_pool_tail") == 0);

        auto dec_sel = rad_fake::kit(b, { 1, 1 }, {});
        for (size_t i = 0; i < dec_sel->pos.size(); ++i) dec_sel->pos[i] = 16;
        auto pf = rad_fake::kit(b, {}, { 16 }, 0);
        CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { dec_sel.get() }));
        CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { pf.get() }));
    }
}

void test_pipe_tp2_and_max_out_rows() {
    std::printf("[TEST] RADIANCE_HY4_PIPE=1 at TP2 and ctx.max_out_rows > max_tok...\n");
    ScopedEnv e_pipe("RADIANCE_HY4_PIPE", "1");
    ScopedEnv e_min("RADIANCE_HY4_PIPE_MIN", "16");
    Hy4Meta hm;
    RadModelMeta* meta = hm.build(false, false, false);
    RadBuilder b{};
    b.kv_block = 4;
    add_bf16_experts(b);
    RadBuildCtx ctx = rad_fake::build_ctx(0, 2);
    ctx.max_tok = 64;
    ctx.max_out_rows = 80;
    assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);

    const RecBuf* hout = rad_fake::find_b(b, "logit_input");
    const RecBuf* lgt = rad_fake::find_b(b, "logits");
    assert(hout && hout->d.shape[0] == 80);
    assert(lgt && lgt->d.shape[0] == 80);

    auto pf = rad_fake::kit(b, {}, { 32 }, 0);
    std::vector<int32_t> out_ids(70, 0);
    for (int i = 0; i < 70; ++i) out_ids[(size_t)i] = i % 32;
    pf->b.n_out = 70;
    pf->b.out_ids = out_ids.data();
    auto v = rad_fake::run_passes(b, hyv4flash::step, { pf.get() }, 0, 2);
    CHECK_PASSES(b, v);
}

void test_prefetch_beside() {
    std::printf("[TEST] Issue #101: prefetch_beside (TP1 vs TP2, weight_prefetch_off, lane 1 vs ChainOn, decode vs prefill, unfused fallback)...\n");
    Hy4Meta hm;
    RadModelMeta* meta = hm.build(false, false, false);
    auto count_pf = [](const RadBuilder& b, const RadCtx& ctx, int want_lane = -1) {
        int n = 0;
        for (const RecIssue& is : ctx.issues) {
            if (is.op > 0 && is.op <= b.ops.size() && b.ops[is.op - 1].op == "prefetch") {
                if (want_lane < 0 || is.lane == want_lane) ++n;
            }
        }
        return n;
    };

    /* 1. TP1 declares zero prefetch ops. */
    {
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::build_ctx(0, 1);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        assert(rad_fake::count_op(b, "prefetch") == 0);
    }

    /* 2. TP2 with weight_prefetch_off=1 declares zero prefetch ops. */
    {
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::build_ctx(0, 2);
        ctx.weight_prefetch_off = 1;
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        assert(rad_fake::count_op(b, "prefetch") == 0);
    }

    /* 3. TP2 with weight_prefetch_off=0: declares 2*n_layer prefetches; decode <= 32 issues on
     *    lane 1 (ChainOn=0) and lane 0 (ChainOn=1); prefill, mixed, and decode > 32 issue 0. */
    {
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::build_ctx(0, 2);
        ctx.max_tok = 64;
        ctx.max_seqs = 48;
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        const int want = 2 * 4;  /* Hy4Meta has 2 layers: 2 collectives per layer */
        assert(rad_fake::count_op(b, "prefetch") == want);

        auto dec2 = rad_fake::kit(b, { 1, 1 }, {});
        auto dec40 = rad_fake::kit(b, std::vector<int>(40, 1), {});
        auto pf = rad_fake::kit(b, {}, { 8 }, 0);
        auto mixed = rad_fake::kit(b, { 1 }, { 4 }, 0);
        {
            ChainOn ch(0);
            auto v = rad_fake::run_passes(b, hyv4flash::step,
                                          { dec2.get(), dec40.get(), pf.get(), mixed.get() }, 0, 2);
            CHECK_PASSES(b, v);
            assert(count_pf(b, *v[0], 1) == want);
            assert(count_pf(b, *v[0], 0) == 0);
            assert(count_pf(b, *v[1]) == 0);
            assert(count_pf(b, *v[2]) == 0);
            assert(count_pf(b, *v[3]) == 0);
        }
        {
            ChainOn ch(1);
            auto v = rad_fake::run_passes(b, hyv4flash::step, { dec2.get() }, 0, 2);
            CHECK_PASSES(b, v);
            assert(count_pf(b, *v[0], 0) == want);
            assert(count_pf(b, *v[0], 1) == 0);
        }
    }

    /* 4. Unfused collective fallback (RADIANCE_HY4_JUNCTION=0) also issues prefetch_beside. */
    {
        ScopedEnv e_noj("RADIANCE_HY4_JUNCTION", "0");
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::build_ctx(0, 2);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        const int want = 2 * 4;
        assert(rad_fake::count_op(b, "prefetch") == want);
        auto dec2 = rad_fake::kit(b, { 1, 1 }, {});
        ChainOn ch(1);
        auto v = rad_fake::run_passes(b, hyv4flash::step, { dec2.get() }, 0, 2);
        CHECK_PASSES(b, v);
        assert(count_pf(b, *v[0], 0) == want);
    }
}

void test_engram_host_tables_i8_and_hpack() {
    std::printf("[TEST] Issue #326 Engram host tables (i8 block=1x* and ktq_hpack fp8/bf16)...\n");
    Hy4Meta hm;
    RadModelMeta* meta = hm.build(true, false, true);

    /* 1. affine i8 per-row (block=1x*, block[1]==0) -> embed_lookup_planes, no roundtrip */
    {
        RadBuilder b{};
        b.kv_block = 4;
        b.encs.push_back({ "engram_table.weight", rad_enc_affine(RAD_I8, RAD_BF16, 1, 0) });
        b.encs.push_back({ "engram_mult", make_bf16_enc() });
        b.encs.push_back({ "ffn_gate_up_exps.", make_bf16_enc() });
        b.encs.push_back({ "ffn_down_exps.", make_bf16_enc() });
        b.encs.push_back({ ".", make_bf16_enc() });
        RadBuildCtx ctx = rad_fake::build_ctx(0, 1);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        assert(rad_fake::count_op(b, "embed_lookup_planes") > 0);
        assert(rad_fake::count_op(b, "embed_lookup_q") == 0);
        assert(rad_fake::count_op(b, "quant_act_fp8") == 0);
        auto dec = rad_fake::kit(b, { 1 }, {});
        auto v = rad_fake::run_passes(b, hyv4flash::step, { dec.get() });
        CHECK_PASSES(b, v);
    }

    /* Compute Engram table row count from Hy4Meta fixture (engram_vocab_size_base * heads = 8 * 128 = 1024). */
    int64_t eg_rows = 0, eg_hd = 0;
    {
        RadBuilder probe_b{};
        probe_b.kv_block = 4;
        add_bf16_experts(probe_b);
        RadBuildCtx pctx = rad_fake::build_ctx(0, 1);
        assert(hyv4flash::declare(&probe_b, meta, &pctx) == RAD_OK);
        for (const auto& w : probe_b.weights) {
            if (w.name.find("engram_table.weight") != std::string::npos) {
                eg_rows = w.d.shape[0];
                eg_hd = w.d.shape[1];
                break;
            }
        }
        assert(eg_rows > 0 && eg_hd > 0);
    }

    /* 2. ktq_hpack fp8_e4m3 -> embed_lookup_packed, no roundtrip */
    {
        RadEncoding hp{};
        assert(ktq_hpack_encoding_make(eg_rows, eg_hd, KTQ_HPACK_F8E4M3, RAD_BF16, 0,
                                       eg_rows * eg_hd, &hp) == RAD_OK);
        RadBuilder b{};
        b.kv_block = 4;
        b.encs.push_back({ "engram_table.weight", hp });
        b.encs.push_back({ "engram_mult", make_bf16_enc() });
        b.encs.push_back({ "ffn_gate_up_exps.", make_bf16_enc() });
        b.encs.push_back({ "ffn_down_exps.", make_bf16_enc() });
        b.encs.push_back({ ".", make_bf16_enc() });
        RadBuildCtx ctx = rad_fake::build_ctx(0, 1);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        assert(rad_fake::count_op(b, "embed_lookup_packed") > 0);
        assert(rad_fake::count_op(b, "embed_lookup_q") == 0);
        assert(rad_fake::count_op(b, "quant_act_fp8") == 0);
        auto dec = rad_fake::kit(b, { 1 }, {});
        auto v = rad_fake::run_passes(b, hyv4flash::step, { dec.get() });
        CHECK_PASSES(b, v);
    }

    /* 3. ktq_hpack bf16 -> embed_lookup_packed, keeps E4M3 roundtrip active */
    {
        RadEncoding hp{};
        assert(ktq_hpack_encoding_make(eg_rows, eg_hd, KTQ_HPACK_BF16, 0, 0,
                                       eg_rows * eg_hd * 2, &hp) == RAD_OK);
        RadBuilder b{};
        b.kv_block = 4;
        b.encs.push_back({ "engram_table.weight", hp });
        b.encs.push_back({ "engram_mult", make_bf16_enc() });
        b.encs.push_back({ "ffn_gate_up_exps.", make_bf16_enc() });
        b.encs.push_back({ "ffn_down_exps.", make_bf16_enc() });
        b.encs.push_back({ ".", make_bf16_enc() });
        RadBuildCtx ctx = rad_fake::build_ctx(0, 1);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        assert(rad_fake::count_op(b, "embed_lookup_packed") > 0);
        assert(rad_fake::count_op(b, "quant_act_fp8") > 0);
        auto dec = rad_fake::kit(b, { 1 }, {});
        auto v = rad_fake::run_passes(b, hyv4flash::step, { dec.get() });
        CHECK_PASSES(b, v);
    }

    /* 4. ktq_eblock lossless BF16 -> embed_lookup_eblock; roundtrip follows engram_fp8_embedding */
    {
        for (int fp8_rt : { 1, 0 }) {
            Hy4Meta hm_eb;
            hm_eb.build(true, false, true);
            hm_eb.set("engram_n_embed_per_ngram", "96");  /* 2 heads -> head_dim 48 (>= min 48) */
            hm_eb.set("engram_fp8_embedding", fp8_rt ? "1" : "0");
            RadModelMeta* m_eb = hm_eb.refresh();
            RadEncoding eb{};
            assert(ktq_eblock_encoding_make(48, 1024, &eb) == RAD_OK);
            RadBuilder b{};
            b.kv_block = 4;
            b.encs.push_back({ "engram_table.weight", eb });
            b.encs.push_back({ "engram_mult", make_bf16_enc() });
            b.encs.push_back({ "ffn_gate_up_exps.", make_bf16_enc() });
            b.encs.push_back({ "ffn_down_exps.", make_bf16_enc() });
            b.encs.push_back({ ".", make_bf16_enc() });
            RadBuildCtx ctx = rad_fake::build_ctx(0, 1);
            assert(hyv4flash::declare(&b, m_eb, &ctx) == RAD_OK);
            assert(rad_fake::count_op(b, "embed_lookup_eblock") > 0);
            assert(rad_fake::count_op(b, "embed_lookup_q") == 0);
            assert((rad_fake::count_op(b, "quant_act_fp8") > 0) == (fp8_rt != 0));
            auto dec = rad_fake::kit(b, { 1 }, {});
            auto v = rad_fake::run_passes(b, hyv4flash::step, { dec.get() });
            CHECK_PASSES(b, v);
        }
    }
}

void test_dfly21_hy41_manifest_and_forward() {
    std::printf("[TEST] Hy4.1-flash DFly2.1 manifest, fuse012, logit_correction, TP1/TP2, coupled, short-block, refusals...\n");
    auto make_hy41_meta = [](Hy4Meta& hm, int lc_slots = 7) {
        hm.build(true, true, true);
        hm.set("dfly_block_size", "8");
        hm.set("dfly_sample_from_anchor", "1");
        hm.set("dfly_rms_norm_eps", "1e-5");
        hm.set("dfly_mtp_fusion", "fuse012");
        hm.set("dfly_use_mtp_fuse012", "1");
        hm.set("dfly_enable_hidden_correction", "0");
        hm.set("dfly_enable_logit_correction", "1");
        hm.set("dfly_logit_correction_rank", "128");
        hm.set("dfly_logit_correction_intermediate_size", "512");
        hm.set("dfly_logit_correction_num_slots", std::to_string(lc_slots));
        hm.set("dfly_enable_confidence_head", "1");
        hm.set("dfly_confidence_head_with_lc", "1");
        hm.set("dfly_intermediate_size", "1536");
        hm.set("dfly_mlp_type", "dense");
        hm.set("dfly_attn_causal", "1");
        hm.set("dfly_enable_ihc", "0");
        hm.set("dfly_has_own_lm_head", "0");
        return hm.refresh();
    };

    /* 1. probe() reports default depth 7 for dfly_block_size=8. */
    {
        Hy4Meta hm;
        RadModelMeta* meta = make_hy41_meta(hm, 7);
        RadArchProbe pr{};
        assert(hyv4flash::probe(meta, &pr) == RAD_OK);
        assert(pr.draft_depth == 7 && pr.draft_depth_fixed == 1);
    }

    auto find_w = [](const RadBuilder& b, const std::string& name) -> const RecWeight* {
        for (const auto& w : b.weights)
            if (w.name == name) return &w;
        return nullptr;
    };

    /* 2. BF16 DFly2.1 TP1 & TP2: manifest shapes, eps=1e-5, hoisted lm_head, slot_scale, short block. */
    for (int world : { 1, 2 }) {
        for (int rank = 0; rank < world; ++rank) {
            Hy4Meta hm;
            RadModelMeta* meta = make_hy41_meta(hm, 7);
            RadBuilder b{};
            b.kv_block = 4;
            add_bf16_experts(b);

            RadBuildCtx ctx = rad_fake::spec_ctx(rank, world, 7);
            assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
            assert(b.drafter.kind == RAD_DRAFT_BLOCK);
            assert(b.drafter_name == "dfly2.1");
            assert(b.drafter.depth == 7);
            assert(b.drafter.block == 7);
            assert(b.drafter_short == 4);

            /* Manifest shapes for fuse012 + logit_correction + confidence_head_with_lc. */
            const RecWeight* g1 = find_w(b, "dfly.fusion_gate1");
            const RecWeight* g2 = find_w(b, "dfly.fusion_gate2");
            const RecWeight* lcg = find_w(b, "dfly.correct_gate.weight");
            const RecWeight* lcu = find_w(b, "dfly.correct_up.weight");
            const RecWeight* lcd = find_w(b, "dfly.correct_down.weight");
            const RecWeight* lco = find_w(b, "dfly.correct_out.weight");
            const RecWeight* lcs = find_w(b, "dfly.correct_slot_scale");
            const RecWeight* conf = find_w(b, "dfly.confidence.weight");
            assert(g1 && g1->d.shape[0] == 512);
            assert(g2 && g2->d.shape[0] == 512);
            assert(lcg && lcg->d.shape[0] == 512 / world && lcg->d.shape[1] == 1024);
            assert(lcu && lcu->d.shape[0] == 512 / world && lcu->d.shape[1] == 1024);
            assert(lcd && lcd->d.shape[0] == 128 && lcd->d.shape[1] == 512 / world);
            assert(lco && lco->d.shape[0] == 256 / world && lco->d.shape[1] == 128);
            assert(lcs && lcs->d.shape[0] == 7);
            assert(conf && conf->d.shape[0] == 1 && conf->d.shape[1] == 512 + 128);
            for (int k = 0; k < 7; ++k)
                assert(find_w(b, "dfly.correct_slot_scale." + std::to_string(k)) != nullptr);

            /* Verify scalar=1 mul_weight declared for slot_scale and eps=1e-5 on DFly norms. */
            int scalar_mul = 0;
            bool has_eps_1e5 = false;
            for (const auto& op : b.ops) {
                if (op.op == "mul_weight" && rad_fake::pint(&op, "scalar") == 1) ++scalar_mul;
                if (op.op == "rmsnorm") {
                    for (const auto& p : op.p)
                        if (p.key == "eps" && p.dval > 5e-6 && p.dval < 2e-5) has_eps_1e5 = true;
                }
            }
            assert(scalar_mul == 7);
            assert(has_eps_1e5);

            /* Trunk selecting step + DFly2.1 context + full 7-row query + short 4-row query. */
            auto dec = rad_fake::kit(b, { 1, 1 }, {});
            for (size_t i = 0; i < dec->pos.size(); ++i) dec->pos[i] = 16;
            auto d_ctx = rad_fake::context_pass(b, *dec);
            auto d_full = rad_fake::query_pass(b, 2, 7, 7);
            auto d_short = rad_fake::query_pass(b, 2, 4, 4);
            std::vector<int32_t> anchors = { 0, 1 };
            d_full->b.anchor_rows = anchors.data();
            d_short->b.anchor_rows = anchors.data();

            auto vf = rad_fake::run_passes(b, hyv4flash::step, { d_ctx.get(), d_full.get() }, rank, world);
            CHECK_PASSES(b, vf);
            const auto ops_full = rad_fake::issued_ops(b, *vf[1]);
            /* One batched lm_head across all 7 rounds, 7 cast_row_topk (or row_topk), 3 fusion + 7 slot_scale mul_weights. */
            assert(rad_fake::count_issued(ops_full, "logits_gemm") == 1);
            assert(rad_fake::count_issued(ops_full, "cast_row_topk") +
                   rad_fake::count_issued(ops_full, "row_topk") == 7);
            assert(rad_fake::count_issued(ops_full, "mul_weight") == 10);
            assert(rad_fake::count_issued(ops_full, "all_gather") == (world > 1 ? 7 : 0));
            assert(rad_fake::count_issued(ops_full, "row_topk_merge") == (world > 1 ? 7 : 0));

            auto vs = rad_fake::run_passes(b, hyv4flash::step, { d_ctx.get(), d_short.get() }, rank, world);
            CHECK_PASSES(b, vs);
            const auto ops_short = rad_fake::issued_ops(b, *vs[1]);
            assert(rad_fake::count_issued(ops_short, "logits_gemm") == 1);
            assert(rad_fake::count_issued(ops_short, "cast_row_topk") +
                   rad_fake::count_issued(ops_short, "row_topk") == 4);
            assert(rad_fake::count_issued(ops_short, "mul_weight") == 7);
            assert(rad_fake::count_issued(ops_short, "all_gather") == (world > 1 ? 4 : 0));
            assert(rad_fake::count_issued(ops_short, "row_topk_merge") == (world > 1 ? 4 : 0));
        }
    }

    /* 3. KTQ recipe (IQ8R group=256 on logit_correct_{gate,up,down}, BF16 out_proj) + draft_coupling at TP2. */
    for (int rank = 0; rank < 2; ++rank) {
        Hy4Meta hm;
        RadModelMeta* meta = make_hy41_meta(hm, 7);
        RadBuilder b{};
        b.kv_block = 4;
        add_ktq_recipe_encs(b);

        RadBuildCtx ctx = rad_fake::spec_ctx(rank, 2, 7);
        ctx.draft_coupling = 1;
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        assert(b.drafter.depth == 7 && b.drafter.block == 7 && b.drafter_short == 4);
        assert(rad_fake::count_op(b, "mtp_couple_propose") == 7);

        auto d_full = rad_fake::query_pass(b, 2, 7, 7);
        auto d_short = rad_fake::query_pass(b, 2, 4, 4);
        std::vector<int32_t> anchors = { 0, 1 };
        std::vector<int32_t> seq_ids = { 0, 1 };
        d_full->b.anchor_rows = anchors.data();
        d_full->b.seq_ids = seq_ids.data();
        d_short->b.anchor_rows = anchors.data();
        d_short->b.seq_ids = seq_ids.data();

        auto vf = rad_fake::run_passes(b, hyv4flash::step, { d_full.get() }, rank, 2);
        CHECK_PASSES(b, vf);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *vf[0]), "mtp_couple_propose") == 7);

        auto vs = rad_fake::run_passes(b, hyv4flash::step, { d_short.get() }, rank, 2);
        CHECK_PASSES(b, vs);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *vs[0]), "mtp_couple_propose") == 4);
    }

    /* 4. DFly2.1 without slot_scale (num_slots=0) serves cleanly and passes lint_step. */
    {
        Hy4Meta hm;
        RadModelMeta* meta = make_hy41_meta(hm, 0);
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 7);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        assert(b.drafter.kind == RAD_DRAFT_BLOCK);
        assert(find_w(b, "dfly.correct_slot_scale") == nullptr);
        auto d_full = rad_fake::query_pass(b, 2, 7, 7);
        std::vector<int32_t> anchors = { 0, 1 };
        d_full->b.anchor_rows = anchors.data();
        auto vf = rad_fake::run_passes(b, hyv4flash::step, { d_full.get() });
        CHECK_PASSES(b, vf);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *vf[0]), "mul_weight") == 3);
    }

    /* 4b. depth=1 with sample_from_anchor uses block=2 (ADV_BLOCK >= 2) and serves 1 round. */
    {
        Hy4Meta hm;
        RadModelMeta* meta = make_hy41_meta(hm, 7);
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 1);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        assert(b.drafter.kind == RAD_DRAFT_BLOCK && b.drafter.depth == 1 && b.drafter.block == 2);
        auto d1 = rad_fake::query_pass(b, 1, 2, 1);
        std::vector<int32_t> anchors = { 0 };
        d1->b.anchor_rows = anchors.data();
        auto v1 = rad_fake::run_passes(b, hyv4flash::step, { d1.get() });
        CHECK_PASSES(b, v1);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v1[0]), "logits_gemm") == 1);
    }

    /* 5. Refusals decline serving cleanly while keeping manifest intact. */
    auto expect_not_served = [&](RadModelMeta* meta, int spec_depth) {
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, spec_depth);
        int rc = RAD_OK;
        stderr_of([&] { rc = hyv4flash::declare(&b, meta, &ctx); });
        assert(rc == RAD_OK);
        assert(b.drafter.kind == RAD_DRAFT_NONE);
    };
    {
        Hy4Meta hm;
        RadModelMeta* meta = make_hy41_meta(hm, 7);
        expect_not_served(meta, 8);  /* depth > lc_slots (7) */
    }
    /* Refusal when dfly.correct_out.weight (K=128) is quantized with group=256. */
    {
        Hy4Meta hm;
        RadModelMeta* meta = make_hy41_meta(hm, 7);
        RadBuilder b{};
        b.kv_block = 4;
        add_ktq_recipe_encs(b);
        RadEncoding iq8r{};
        rad_enc_clear(&iq8r);
        rad_enc_copy_str(iq8r.scheme, "affine");
        rad_enc_copy_str(iq8r.transform, "fwht128");
        rad_enc_add_plane(&iq8r, "codes", RAD_I8, 1, 256);
        rad_enc_add_plane(&iq8r, "scale", RAD_U8, 1, 256);
        rad_enc_add_plane(&iq8r, "scale2", RAD_BF16, 1, 0);
        for (auto& kv : b.encs)
            if (kv.first == "dfly.correct_out.weight") kv.second = iq8r;
        RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 7);
        int rc = RAD_OK;
        stderr_of([&] { rc = hyv4flash::declare(&b, meta, &ctx); });
        assert(rc == RAD_OK && b.drafter.kind == RAD_DRAFT_NONE);
    }
    {
        Hy4Meta hm;
        make_hy41_meta(hm, 7);
        hm.set("dfly_enable_hidden_correction", "1");
        expect_not_served(hm.refresh(), 7);
    }
    {
        Hy4Meta hm;
        make_hy41_meta(hm, 5);
        expect_not_served(hm.refresh(), 7);  /* lc_slots < depth */
    }
    {
        Hy4Meta hm;
        make_hy41_meta(hm, 7);
        hm.set("dfly_has_own_lm_head", "1");
        expect_not_served(hm.refresh(), 7);
    }
}

void set_dfly21(Hy4Meta& hm, int64_t lc_rank = 128, int64_t lc_ff = 512,
                int64_t lc_slots = 7, int64_t blk_sz = 8) {
    hm.set("dfly_mtp_fusion", "fuse012");
    hm.set("dfly_use_mtp_fuse012", "1");
    hm.set("dfly_enable_hidden_correction", "0");
    hm.set("dfly_enable_logit_correction", "1");
    hm.set("dfly_logit_correction_rank", std::to_string(lc_rank));
    hm.set("dfly_logit_correction_intermediate_size", std::to_string(lc_ff));
    if (lc_slots > 0) hm.set("dfly_logit_correction_num_slots", std::to_string(lc_slots));
    hm.set("dfly_sample_from_anchor", "1");
    hm.set("dfly_block_size", std::to_string(blk_sz));
    hm.set("dfly_intermediate_size", "1536");
    hm.set("dfly_attn_post_proj_norm", "1");
    hm.set("dfly_has_own_lm_head", "0");
    hm.set("dfly_enable_lm_head_fp32", "0");
    hm.set("dfly_enable_confidence_head", "1");
    hm.set("dfly_confidence_head_with_lc", "1");
    hm.set("dfly_rms_norm_eps", "1e-5");
    hm.set("dfly_mlp_type", "dense");
    hm.set("dfly_enable_ihc", "0");
    hm.set("dfly_attn_causal", "1");
    hm.refresh();
}

void test_dfly21_declare_serve_and_tp_shapes() {
    std::printf("[TEST] DFly2.1 declare/serve (fuse012, logit_correction, sample_from_anchor, TP1/2/4, depth 1 & 7, short block)...\n");

    /* 1. Full DFly2.1 at TP1, TP2, TP4 with depth 7, block 7, short_block 4, concurrent seqs. */
    for (int world : { 1, 2, 4 }) {
        for (int rank = 0; rank < world; ++rank) {
            Hy4Meta hm;
            hm.build(false, true, false);
            hm.m.n_expert = 8;   /* >= 2 experts/rank at TP4 for BF16 grouped MoE parity tables */
            set_dfly21(hm, 128, 512, 7, 8);
            RadModelMeta* meta = hm.refresh();

            RadBuilder b{};
            b.kv_block = 4;
            add_bf16_experts(b);

            RadBuildCtx ctx = rad_fake::spec_ctx(rank, world, 7);
            ctx.max_tok = 64;
            ctx.max_seqs = 4;
            assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
            assert(b.asked_undeclared.empty());

            const auto& mdl = *hyv4flash::models[rad_build_slot(&ctx)];
            assert(mdl.df.served);
            assert(std::strcmp(mdl.df.variant_name(), "DFly2.1") == 0);
            assert(mdl.df.fuse012 && mdl.df.enable_lc && !mdl.df.enable_hc);
            assert(mdl.df.sample_from_anchor && mdl.df.slot_offset == 0);
            assert(b.drafter.kind == RAD_DRAFT_BLOCK);
            assert(b.drafter_name == "dfly2.1");
            assert(b.drafter.depth == 7);
            assert(b.drafter.block == 7);
            assert(b.drafter_short == 4);

            /* Verify manifest names, checkpoint sources, and TP shapes. */
            const int64_t E = meta->n_embd;
            const int64_t Vr = meta->n_vocab / world;
            const int64_t lc_ff_r = 512 / world;

            const RecWeight* g0 = rad_fake::find_w(b, "dfly.fusion_gate");
            const RecWeight* g1 = rad_fake::find_w(b, "dfly.fusion_gate1");
            const RecWeight* g2 = rad_fake::find_w(b, "dfly.fusion_gate2");
            assert(g0 && g1 && g2);
            assert(g1->d.shape[0] == E && g2->d.shape[0] == E);
            assert(rad_fake::find_map(b, "dfly.fusion_gate1")->src[0] == "model.dfly_layers.mtp_fusion.gate1");
            assert(rad_fake::find_map(b, "dfly.fusion_gate2")->src[0] == "model.dfly_layers.mtp_fusion.gate2");

            const RecWeight* cg = rad_fake::find_w(b, "dfly.correct_gate.weight");
            const RecWeight* cu = rad_fake::find_w(b, "dfly.correct_up.weight");
            const RecWeight* cd = rad_fake::find_w(b, "dfly.correct_down.weight");
            const RecWeight* cs = rad_fake::find_w(b, "dfly.correct_slot_scale");
            const RecWeight* co = rad_fake::find_w(b, "dfly.correct_out.weight");
            const RecWeight* cf = rad_fake::find_w(b, "dfly.confidence.weight");
            const RecWeight* cb = rad_fake::find_w(b, "dfly.confidence.bias");
            assert(cg && cu && cd && cs && co && cf && cb);
            assert(cg->d.shape[0] == lc_ff_r && cg->d.shape[1] == 2 * E);
            assert(cu->d.shape[0] == lc_ff_r && cu->d.shape[1] == 2 * E);
            assert(cd->d.shape[0] == 128 && cd->d.shape[1] == lc_ff_r);
            assert(cs->d.rank == 1 && cs->d.shape[0] == 7 && cs->d.dtype == RAD_F32);
            assert(co->d.shape[0] == Vr && co->d.shape[1] == 128);
            assert(cf->d.shape[0] == 1 && cf->d.shape[1] == E + 128);
            assert(cb->d.shape[0] == 1);
            if (world > 1) {
                assert(cg->d.shard == RAD_SHARD_ROW && cu->d.shard == RAD_SHARD_ROW);
                assert(cd->d.shard == RAD_SHARD_COL);
                assert(co->d.shard == RAD_SHARD_ROW);
                assert(cs->d.shard == RAD_SHARD_NONE);
            }
            for (int k = 0; k < 7; ++k) {
                const RecWeight* ak = rad_fake::find_w(b, "dfly.correct_slot_scale." + std::to_string(k));
                assert(ak && ak->d.rank == 1 && ak->d.shape[0] == 1 && ak->d.dtype == RAD_F32);
            }
            assert(rad_fake::find_map(b, "dfly.correct_gate.weight")->src[0] ==
                   "model.dfly_layers.logit_correction.gate_proj.weight");
            assert(rad_fake::find_map(b, "dfly.correct_out.weight")->src[0] ==
                   "model.dfly_layers.logit_correction.out_proj.weight");
            assert(rad_fake::find_map(b, "dfly.correct_slot_scale")->src[0] ==
                   "model.dfly_layers.logit_correction.slot_scale");

            /* Batched base lm_head: 1 trunk logits_gemm + 1 DFly2.1 batched logits_gemm = 2. */
            assert(rad_fake::count_op(b, "logits_gemm") == 2);

            /* Verify slot_offset == 0 rowk iota starts (0..6 full, 0..3 short). */
            int full_rowk = 0, short_rowk = 0;
            for (const auto& op : b.ops) {
                if (op.op == "iota" && rad_fake::pint(&op, "step") == 7 &&
                    op.writes.size() == 1 && b.bufs[op.writes[0] - 1].name == "dfly.rowk") {
                    assert(rad_fake::pint(&op, "start") == full_rowk);
                    ++full_rowk;
                }
                if (op.op == "iota" && rad_fake::pint(&op, "step") == 4 &&
                    op.writes.size() == 1 && b.bufs[op.writes[0] - 1].name == "dfly.rowk") {
                    assert(rad_fake::pint(&op, "start") == short_rowk);
                    ++short_rowk;
                }
            }
            assert(full_rowk == 7 && short_rowk == 4);

            /* Step + lint: decode, mixed decode+prefill, context, full query (n=2), short query (n=2). */
            auto dec = rad_fake::kit(b, { 1, 1 }, {});
            for (size_t i = 0; i < dec->pos.size(); ++i) dec->pos[i] = 16;
            auto mix = rad_fake::kit(b, { 1 }, { 8 }, 0);
            auto d_ctx = rad_fake::context_pass(b, *dec);
            auto d_full = rad_fake::query_pass(b, 2, 7, 7);
            auto d_short = rad_fake::query_pass(b, 2, 4, 4);
            std::vector<int32_t> anchors = { 0, 1 };
            d_full->b.anchor_rows = anchors.data();
            d_short->b.anchor_rows = anchors.data();

            auto vt = rad_fake::run_passes(b, hyv4flash::step, { dec.get(), mix.get() }, rank, world);
            CHECK_PASSES(b, vt);
            auto vd = rad_fake::run_passes(b, hyv4flash::step,
                                           { d_ctx.get(), d_full.get(), d_short.get() }, rank, world);
            CHECK_PASSES(b, vd);
            assert(rad_fake::issued_ops(b, *vd[0]).empty());

            const auto full_ops = rad_fake::issued_ops(b, *vd[1]);
            const auto short_ops = rad_fake::issued_ops(b, *vd[2]);
            /* 1 batched base logits_gemm, 3 fusion scatter_rows, 3 fusion + 7/4 slot_scale mul_weight. */
            assert(rad_fake::count_issued(full_ops, "logits_gemm") == 1);
            assert(rad_fake::count_issued(full_ops, "scatter_rows") == 3);
            assert(rad_fake::count_issued(full_ops, "mul_weight") == 3 + 7);
            assert(rad_fake::count_issued(short_ops, "logits_gemm") == 1);
            assert(rad_fake::count_issued(short_ops, "scatter_rows") == 3);
            assert(rad_fake::count_issued(short_ops, "mul_weight") == 3 + 4);
        }
    }

    /* 2. Edge case depth=1 with sample_from_anchor=true -> block=2, block_lo=0, 1 round at row 0. */
    {
        Hy4Meta hm;
        hm.build(false, true, false);
        set_dfly21(hm, 128, 512, 7, 8);
        RadModelMeta* meta = hm.refresh();
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 1);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        assert(b.drafter.depth == 1 && b.drafter.block == 2 && b.drafter_short == 0);
        auto dec = rad_fake::kit(b, { 1, 1 }, {});
        auto d_qry = rad_fake::query_pass(b, 2, 2, 1);
        std::vector<int32_t> anchors = { 0, 1 };
        d_qry->b.anchor_rows = anchors.data();
        auto v = rad_fake::run_passes(b, hyv4flash::step, { dec.get(), d_qry.get() });
        CHECK_PASSES(b, v);
        const auto ops = rad_fake::issued_ops(b, *v[1]);
        assert(rad_fake::count_issued(ops, "scatter_rows") == 2); /* block=2: slots 0 and 1 only */
        assert(rad_fake::count_issued(ops, "logits_gemm") == 1);
        assert(rad_fake::count_issued(ops, "mul_weight") == 2 + 1); /* gate, gate1, slot_scale[0] */
    }

    /* 3. DFly2.1 without slot_scale (lc_slots absent) -> depth=8 works, lc_low PERSIST. */
    {
        Hy4Meta hm;
        hm.build(false, true, false);
        set_dfly21(hm, 128, 512, 0, 8);
        RadModelMeta* meta = hm.refresh();
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 8);
        ctx.max_tok = 64;
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        assert(b.drafter.depth == 8 && b.drafter.block == 8 && b.drafter_short == 4);
        assert(rad_fake::find_w(b, "dfly.correct_slot_scale") == nullptr);
        const RecBuf* cl = rad_fake::find_b(b, "dfly.lc_low");
        assert(cl && cl->d.kind == RAD_BUF_PERSIST);
        auto dec = rad_fake::kit(b, { 1 }, {});
        auto d_qry = rad_fake::query_pass(b, 1, 8, 8);
        std::vector<int32_t> anchors = { 0 };
        d_qry->b.anchor_rows = anchors.data();
        CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { dec.get(), d_qry.get() }));
    }

    /* 4. DFly2.1 config keys nested under text_config.* also parse and serve cleanly. */
    {
        Hy4Meta hm;
        hm.build(false, false, false);
        hm.set("text_config.dfly_num_hidden_layers", "1");
        hm.set("text_config.dfly_mask_token_id", "1");
        hm.set("text_config.dfly_target_index_topk", "8");
        hm.set("text_config.dfly_target_kv_layers", "3");
        hm.set("text_config.dfly_target_index_layer", "3");
        hm.set("text_config.dfly_mtp_fusion", "fuse012");
        hm.set("text_config.dfly_enable_hidden_correction", "false");
        hm.set("text_config.dfly_enable_logit_correction", "true");
        hm.set("text_config.dfly_logit_correction_rank", "128");
        hm.set("text_config.dfly_logit_correction_intermediate_size", "512");
        hm.set("text_config.dfly_logit_correction_num_slots", "7");
        hm.set("text_config.dfly_sample_from_anchor", "true");
        hm.set("text_config.dfly_block_size", "8");
        RadModelMeta* meta = hm.refresh();
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 7);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        assert(b.drafter_name == "dfly2.1" && b.drafter.depth == 7 && b.drafter.block == 7);
    }
}

void test_dfly21_coupled_and_quantised_tp2() {
    std::printf("[TEST] DFly2.1 coupled mode, quantised IQ8R + i8-g128 out_proj (TP1 & TP2), and shape_probe parity...\n");

    /* 1. Coupled mode (--draft-coupling on) at TP1 and TP2, depth 7, full + short blocks. */
    for (int world : { 1, 2 }) {
        Hy4Meta hm;
        hm.build(false, true, false);
        set_dfly21(hm, 128, 512, 7, 8);
        RadModelMeta* meta = hm.refresh();

        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::spec_ctx(0, world, 7);
        ctx.draft_coupling = 1;
        ctx.max_tok = 64;
        ctx.max_seqs = 4;
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        assert(b.drafter.depth == 7 && b.drafter.block == 7 && b.drafter_short == 4);
        assert(rad_fake::count_op(b, "mtp_couple_propose") == 7);
        const RecBuf* cs = rad_fake::find_b(b, "mtp_couple_state");
        assert(cs && cs->d.shape[0] == 7);

        auto dec = rad_fake::kit(b, { 1, 1 }, {});
        auto d_full = rad_fake::query_pass(b, 2, 7, 7);
        auto d_short = rad_fake::query_pass(b, 2, 4, 4);
        std::vector<int32_t> anchors = { 0, 1 };
        std::vector<int32_t> seq_ids = { 0, 1 };
        d_full->b.anchor_rows = anchors.data();
        d_full->b.seq_ids = seq_ids.data();
        d_short->b.anchor_rows = anchors.data();
        d_short->b.seq_ids = seq_ids.data();

        auto v = rad_fake::run_passes(b, hyv4flash::step, { dec.get(), d_full.get(), d_short.get() },
                                      0, world);
        CHECK_PASSES(b, v);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[1]), "mtp_couple_propose") == 7);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[2]), "mtp_couple_propose") == 4);
    }

    /* 2. Quantised DFly2.1: IQ8R (group=256) on K>=256 linears + i8/fwht128 (group=128) on out_proj. */
    for (int world : { 1, 2 }) {
        for (int rank = 0; rank < world; ++rank) {
            Hy4Meta hm;
            hm.build(true, true, true);
            set_dfly21(hm, 128, 512, 7, 8);
            RadModelMeta* meta = hm.refresh();

            RadBuilder b{};
            b.kv_block = 4;
            /* Specific DFly2.1 out_proj rule (K=128 -> group=128) must precede generic fallbacks. */
            b.encs.push_back({ "dfly.correct_out.weight", make_i8_w8h_enc() });
            add_ktq_recipe_encs(b);

            RadBuildCtx ctx = rad_fake::spec_ctx(rank, world, 7);
            ctx.max_tok = 64;
            ctx.max_seqs = 4;
            assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
            const auto& mdl = *hyv4flash::models[rad_build_slot(&ctx)];
            assert(mdl.df.served);
            /* 6 layer linears + fusion + correct_{gate,up,down,out} = 11 quantised draft linears. */
            assert(mdl.df.n_quant == 11);

            /* Check shape_probe at smaller max_tok keeps identical op list. */
            RadBuilder bp{};
            bp.kv_block = 4;
            bp.encs = b.encs;
            RadBuildCtx pctx = ctx;
            pctx.max_tok = 32;
            pctx.shape_probe = 1;
            assert(hyv4flash::declare(&bp, meta, &pctx) == RAD_OK);
            assert(rad_fake::op_names(b) == rad_fake::op_names(bp));

            auto dec = rad_fake::kit(b, { 1, 1 }, {});
            for (size_t i = 0; i < dec->pos.size(); ++i) dec->pos[i] = 16;
            auto d_full = rad_fake::query_pass(b, 2, 7, 7);
            auto d_short = rad_fake::query_pass(b, 2, 4, 4);
            std::vector<int32_t> anchors = { 0, 1 };
            d_full->b.anchor_rows = anchors.data();
            d_short->b.anchor_rows = anchors.data();
            CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step,
                                                 { dec.get(), d_full.get(), d_short.get() },
                                                 rank, world));
        }
    }
}

void test_dfly21_refusals_and_dfly2_unchanged() {
    std::printf("[TEST] DFly2.1 unsupported variant refusals and DFly2 regression checks...\n");

    auto expect_refused = [](Hy4Meta& hm, int max_spec, int world, int coupling,
                             const char* needle,
                             const std::function<void(RadBuilder&)>& extra_encs = nullptr) {
        RadModelMeta* meta = hm.refresh();
        RadBuilder b{};
        b.kv_block = 4;
        if (extra_encs) extra_encs(b);
        else add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::spec_ctx(0, world, max_spec);
        ctx.draft_coupling = coupling;
        ctx.max_tok = 64;
        int rc = RAD_OK;
        std::string err = stderr_of([&] { rc = hyv4flash::declare(&b, meta, &ctx); });
        assert(rc == RAD_OK);
        const auto& mdl = *hyv4flash::models[rad_build_slot(&ctx)];
        if (mdl.df.served || b.drafter.kind != 0 || mdl.df.why.find(needle) == std::string::npos) {
            std::fprintf(stderr, "FAIL: expected DFly refusal containing '%s', served=%d why='%s'\n",
                         needle, (int)mdl.df.served, mdl.df.why.c_str());
            assert(false);
        }
        assert(err.find(needle) != std::string::npos);
    };

    /* 1. Unsupported dfly_mtp_fusion. */
    {
        Hy4Meta hm; hm.build(false, true, false); set_dfly21(hm);
        hm.set("dfly_mtp_fusion", "fuse01");
        expect_refused(hm, 7, 1, 0, "dfly_mtp_fusion");
    }
    /* 2. Both hidden_correction and logit_correction enabled. */
    {
        Hy4Meta hm; hm.build(false, true, false); set_dfly21(hm);
        hm.set("dfly_enable_hidden_correction", "1");
        expect_refused(hm, 7, 1, 0, "together are not built");
    }
    /* 3. Neither correction enabled. */
    {
        Hy4Meta hm; hm.build(false, true, false); set_dfly21(hm);
        hm.set("dfly_enable_logit_correction", "0");
        hm.set("dfly_confidence_head_with_lc", "0");
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 5);
        assert(hyv4flash::declare(&b, hm.refresh(), &ctx) == RAD_OK);
        assert(b.drafter.depth == 5);
        assert(rad_fake::find_w(b, "dfly.correct_gate.weight") == nullptr);
        assert(rad_fake::find_w(b, "dfly.correct_out.weight") == nullptr);
    }
    /* 4. dfly_has_own_lm_head=1. */
    {
        Hy4Meta hm; hm.build(false, true, false); set_dfly21(hm);
        hm.set("dfly_has_own_lm_head", "1");
        expect_refused(hm, 7, 1, 0, "dfly_has_own_lm_head");
    }
    /* 5. Non-dense dfly_mlp_type. */
    {
        Hy4Meta hm; hm.build(false, true, false); set_dfly21(hm);
        hm.set("dfly_mlp_type", "sparse");
        expect_refused(hm, 7, 1, 0, "dfly_mlp_type");
    }
    /* 6. dfly_enable_ihc=1. */
    {
        Hy4Meta hm; hm.build(false, true, false); set_dfly21(hm);
        hm.set("dfly_enable_ihc", "1");
        expect_refused(hm, 7, 1, 0, "dfly_enable_ihc");
    }
    /* 7. Non-causal attention. */
    {
        Hy4Meta hm; hm.build(false, true, false); set_dfly21(hm);
        hm.set("dfly_attn_causal", "0");
        expect_refused(hm, 7, 1, 0, "dfly_attn_causal");
    }
    /* 8. confidence_head_with_lc without logit_correction. */
    {
        Hy4Meta hm; hm.build(false, true, false);
        hm.set("dfly_confidence_head_with_lc", "1");
        expect_refused(hm, 5, 1, 0, "dfly_confidence_head_with_lc");
    }
    /* 9. Missing / non-positive logit_correction_rank. */
    {
        Hy4Meta hm; hm.build(false, true, false); set_dfly21(hm, 0, 512, 7, 8);
        expect_refused(hm, 7, 1, 0, "dfly_logit_correction_rank");
    }
    /* 10. Depth 8 exceeds 7 slot_scale entries on Hy4.1-flash. */
    {
        Hy4Meta hm; hm.build(false, true, false); set_dfly21(hm, 128, 512, 7, 8);
        expect_refused(hm, 8, 1, 0, "serves 1 to 7");
    }
    /* 11. Depth 16 works greedy (when block_size=16, lc_slots=16) but refused coupled (>15). */
    {
        Hy4Meta hm; hm.build(false, true, false); set_dfly21(hm, 128, 512, 16, 16);
        expect_refused(hm, 16, 1, 1, "RAD_MTP_COUPLE_MAX_ROUNDS");

        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 16);
        ctx.max_tok = 64;
        assert(hyv4flash::declare(&b, hm.refresh(), &ctx) == RAD_OK);
        assert(b.drafter.depth == 16 && b.drafter.block == 16 && b.drafter_short == 4);
    }
    /* 12. Odd lc_ff at TP2 refused cleanly. */
    {
        Hy4Meta hm; hm.build(false, true, false); set_dfly21(hm, 128, 513, 7, 8);
        expect_refused(hm, 7, 2, 0, "split evenly");
    }
    /* 13. Non-multiple-of-8 lc_rank at TP2 refused cleanly (all_reduce 16B alignment). */
    {
        Hy4Meta hm; hm.build(false, true, false); set_dfly21(hm, 12, 512, 7, 8);
        expect_refused(hm, 7, 2, 0, "multiple of 8");
    }
    /* 14. IQ8R (group=256) on K=128 dfly.correct_out.weight refused cleanly and views flushed. */
    {
        Hy4Meta hm; hm.build(false, true, false); set_dfly21(hm, 128, 512, 7, 8);
        expect_refused(hm, 7, 1, 0, "does not divide its K=128", [](RadBuilder& b) {
            b.encs.push_back({ "dfly.correct_out.weight", make_iq8r_enc() });
            b.encs.push_back({ "ffn_gate_up_exps.", make_bf16_enc() });
            b.encs.push_back({ "ffn_down_exps.", make_bf16_enc() });
            b.encs.push_back({ ".", make_bf16_enc() });
        });
    }
    /* 15. Explicit dfly_attn_post_proj_norm=0 skips attn_post_norm.weight cleanly. */
    {
        Hy4Meta hm; hm.build(false, true, false); set_dfly21(hm, 128, 512, 7, 8);
        hm.set("dfly_attn_post_proj_norm", "0");
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 7);
        assert(hyv4flash::declare(&b, hm.refresh(), &ctx) == RAD_OK);
        assert(rad_fake::find_w(b, "dfly.blk.0.attn_post_norm.weight") == nullptr);
        assert(b.drafter.depth == 7);
    }

    /* 16. Legacy DFly2 unchanged: depth 5, block 6, slot_offset=1, no DFly2.1 weights, depth 6 refused. */
    {
        Hy4Meta hm;
        RadModelMeta* meta = hm.build(false, true, false);
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 5);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        assert(b.drafter_name == "dfly2");
        assert(b.drafter.depth == 5 && b.drafter.block == 6 && b.drafter_short == 4);
        assert(rad_fake::find_w(b, "dfly.fusion_gate1") == nullptr);
        assert(rad_fake::find_w(b, "dfly.fusion_gate2") == nullptr);
        assert(rad_fake::find_w(b, "dfly.correct_slot_scale") == nullptr);
        assert(rad_fake::find_w(b, "dfly.correct_out.weight") == nullptr);
        const RecWeight* cf = rad_fake::find_w(b, "dfly.confidence.weight");
        assert(cf && cf->d.shape[0] == 1 && cf->d.shape[1] == meta->n_embd);
        assert(rad_fake::find_map(b, "dfly.correct_gate.weight")->src[0] ==
               "model.dfly_layers.hidden_correction.gate_proj.weight");
        /* Legacy DFly2 still refuses depth 6. */
        expect_refused(hm, 6, 1, 0, "1 to 5");
    }
}

/* The lossless ktq_eblock table: its own host op over three planes, the ids of the following prompt
 * passed on for the read-ahead, and the E4M3 round trip only where the config asks for it (Hy4,
 * not Hy4.1). */
void test_engram_eblock_table() {
    std::printf("[TEST] Engram ktq_eblock table (embed_lookup_eblock)...\n");
    for (const bool fp8 : { true, false }) {
        Hy4Meta hm;
        RadModelMeta* meta = hm.build(true, false, fp8);
        for (size_t i = 0; i < hm.keys.size(); ++i)   /* rows of 96, as the real tables */
            if (hm.keys[i].find("engram_n_embed_per_ngram") != std::string::npos) {
                hm.vals[i] = "192";
                hm.vp[i] = hm.vals[i].c_str();
            }
        RadEncoding eb{}, narrow{};
        assert(ktq_eblock_encoding_make(96, 1024, &eb) == RAD_OK);
        assert(ktq_eblock_encoding_make(48, 1024, &narrow) == RAD_OK);
        for (const int kase : { 0, 1, 2 }) {   /* one rank, the second of two, a wrong table */
            const int world = kase == 1 ? 2 : 1;
            const bool right = kase != 2;
            RadBuilder b{};
            b.kv_block = 4;
            b.encs.push_back({ "engram_table.weight", right ? eb : narrow });
            b.encs.push_back({ "engram_mult", make_bf16_enc() });
            b.encs.push_back({ "ffn_gate_up_exps.", make_bf16_enc() });
            b.encs.push_back({ "ffn_down_exps.", make_bf16_enc() });
            b.encs.push_back({ ".", make_bf16_enc() });
            RadBuildCtx ctx = rad_fake::build_ctx(world - 1, world);
            const int rc = hyv4flash::declare(&b, meta, &ctx);
            if (!right) {   /* a table of another row width */
                assert(rc != RAD_OK);
                continue;
            }
            assert(rc == RAD_OK);
            assert(rad_fake::count_op(b, "embed_lookup_eblock") == 2);
            assert(rad_fake::count_op(b, "embed_lookup_q") == 0);
            assert(rad_fake::count_op(b, "quant_act_fp8") == (fp8 ? 2 : 0));
            int planes = 0;
            for (const auto& w : b.weights) {
                if (w.name == "blk.1.engram_table.weight")
                    planes += w.d.dtype == RAD_U11 && w.d.shape[1] == 96;
                if (w.name == "blk.1.engram_table.header")
                    planes += w.d.dtype == RAD_U8 && w.d.shape[1] == KTQ_EBLOCK_HEADER_BYTES;
                if (w.name == "blk.1.engram_table.exc")
                    planes += w.d.dtype == RAD_U8 && w.d.shape[0] == 1024 && w.d.shape[1] == 100;
            }
            assert(planes == 3);

            auto pf = rad_fake::kit(b, {}, { 16 }, 0);
            pf->b.n_ahead = 8;
            auto v = rad_fake::run_passes(b, hyv4flash::step, { pf.get() }, world - 1, world);
            CHECK_PASSES(b, v);
            const rad_fake::RecIssue* g = rad_fake::issue_of(b, *v[0], "embed_lookup_eblock", 0);
            assert(g && g->opd.size() == 6 && g->opd.back().kind == RAD_OPK_BUF);
        }
    }
}

}  /* namespace */

int main() {
    test_bf16_trunk_and_moe_declare_step();
    test_ktq_recipe_u5_ktqi_dfly_iq8r_tp2();
    test_routed_expert_refusals();
    test_engram_ram_and_disk_and_no_pf();
    test_kv_stream_ok_and_streamed_path();
    test_control_vector_hc_project();
    test_probe_reset_and_step_pass_key_guards();
    test_k19_moe_gather_inv_i8g();
    test_width_sharded_moe_placement_and_fallbacks();
    test_x07_i8_latent_kv();
    test_f12_f20_f27_trunk_fusions();
    test_dfly_coupled_and_short_block();
    test_dfly21_hy41_manifest_and_forward();
    test_mixed_strided_sidx_and_engram();
    test_indexer_fp8_and_int8();
    test_pipe_tp2_and_max_out_rows();
    test_prefetch_beside();
    test_engram_host_tables_i8_and_hpack();
    test_dfly21_declare_serve_and_tp_shapes();
    test_dfly21_coupled_and_quantised_tp2();
    test_dfly21_refusals_and_dfly2_unchanged();
    test_engram_eblock_table();
    assert(radtest::failures().load() == 0);
    std::printf("hyv4flash_test: all checks passed\n");
    return 0;
}
