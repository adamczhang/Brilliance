// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* hyv4flash_test.cpp -- host unit tests for hyv4flash (KTQ trunk, MoE, Engram, DFly2, KV streaming, HcProject, pass_key). */
#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include "ktqi_encoding.h"

extern "C" int rad_op_domain(RadCtx* c, rad_op op) {
    if (!c || !c->b || !op || op > c->b->ops.size()) return RAD_DOMAIN_DEVICE;
    const rad_fake::RecOp& r = c->b->ops[op - 1];
    for (const auto& p : r.p) {
        if (p.key == "site" && (p.sval == "ram" || p.sval == "vram")) return RAD_DOMAIN_DEVICE;
    }
    for (rad_buf h : r.writes) {
        if (h > 0 && h <= c->b->bufs.size() && c->b->bufs[h - 1].d.domain == RAD_DOMAIN_HOST)
            return RAD_DOMAIN_HOST;
    }
    return RAD_DOMAIN_DEVICE;
}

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
        /* 2 sparse layers -> 2 kv_store_streamed (7 operands with slot_block), 2 kv_resolve; 2 sliding layers -> 2 mla_row_norm_rope_store */
        assert(rad_fake::count_issued(ops, "kv_store_streamed") == 2);
        assert(rad_fake::count_issued(ops, "mla_row_norm_rope_store") == 2);
        assert(rad_fake::count_issued(ops, "kv_store") == 0);
        assert(rad_fake::count_issued(ops, "kv_resolve") == 2);
        const rad_fake::RecIssue* ks_dec = rad_fake::issue_of(b, rc, "kv_store_streamed", 0);
        assert(ks_dec && ks_dec->opd.size() == 7 && ks_dec->opd[6].kind == RAD_OPK_RAW);
    }

    /* 2. Staged prefill pass: kv_store_streamed (slot_block=RAD_NONE) + staged kv_store, no kv_resolve. */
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
        const rad_fake::RecIssue* ks_stg = rad_fake::issue_of(b, rc, "kv_store_streamed", 0);
        assert(ks_stg && ks_stg->opd.size() == 7 && ks_stg->opd[6].kind == RAD_OPK_NONE);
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
        const rad_fake::RecIssue* ks_df = rad_fake::issue_of(b, rc, "kv_store_streamed", 0);
        assert(ks_df && ks_df->opd.size() == 7 && ks_df->opd[6].kind == RAD_OPK_RAW);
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

    /* 3. Either the environment override or the file tier selects EP at TP2. */
    for (bool file_tier : { false, true }) {
        if (!file_tier) setenv("RADIANCE_HY4_EXPERTS_WHOLE", "1", 1);
        RadBuilder b{};
        b.kv_block = 4;
        set_ktq_1536(b);

        RadBuildCtx ctx = rad_fake::build_ctx(1, 2);
        ctx.expert_file_tier = file_tier;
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

    /* Sparse trunk + DFly2 use hy4_kv_store and stock kv_store_streamed (i8, rope_dim=64) and wht128 absorb/sinks. */
    assert(rad_fake::count_op(b, "hy4_kv_store") > 0);
    assert(rad_fake::count_op(b, "kv_store_streamed") > 0);
    assert(rad_fake::count_op(b, "hy4_kv_store_streamed") == 0);
    const RecOp* hs = rad_fake::find_op(b, "hy4_kv_store", 0);
    assert(hs && rad_fake::pstr(hs, "kv_dtype") == "i8" && rad_fake::pint(hs, "rope_dim") == 64 &&
           rad_fake::pint(hs, "head_dim") == 288);
    const RecOp* hss = rad_fake::find_op(b, "kv_store_streamed", 0);
    assert(hss && rad_fake::pstr(hss, "kv_dtype") == "i8" && rad_fake::pint(hss, "rope_dim") == 64 &&
           rad_fake::pint(hss, "head_dim") == 288);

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
    for (int k = 0; k < 5; ++k) {
        const RecOp* cp = rad_fake::find_op(b, "mtp_couple_propose", k);
        assert(cp && cp->reads.size() == 3 && cp->writes.size() == (k + 1 < 5 ? 4u : 3u));
    }
    const auto& df_c = hyv4flash::models[rad_build_slot(&ctx)]->df;
    for (const auto& st : df_c.steps) assert(st.op_tok == 0 && st.op_prev == 0);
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
    for (int k = 0; k < 3; ++k) {
        const rad_fake::RecIssue* ci = rad_fake::issue_of(b, *v_short[1], "mtp_couple_propose", k);
        assert(ci && ci->opd.size() == 7 && ci->opd[5].kind == RAD_OPK_BUF &&
               ci->opd[6].kind == (k + 1 < 3 ? RAD_OPK_BUF : RAD_OPK_NONE));
    }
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
    assert(rad_fake::count_issued(ops, "qsa_norm_work_pool_tail") >= 1);
}

void test_indexer_fp8_and_int8() {
    std::printf("[TEST] RADIANCE_HY4_INDEXER=fp8 and int8 packed-page indexer modes (op_norm_front + fallback)...\n");
    Hy4Meta hm;
    RadModelMeta* meta = hm.build(false, false, false);
    for (const char* mode : { "fp8", "int8" }) {
        ScopedEnv env("RADIANCE_HY4_INDEXER", mode);
        const char* want_nf = std::strcmp(mode, "int8") == 0 ? "qsa_norm_work_pool_tail_i8"
                                                             : "qsa_norm_work_pool_tail_fp8";
        const char* want_pool = std::strcmp(mode, "int8") == 0 ? "idx_pool_gated_i8" : "idx_pool_gated_fp8";

        /* 1. Fused single-launch op_norm_front path. */
        {
            RadBuilder b{};
            b.kv_block = 4;
            add_bf16_experts(b);
            RadBuildCtx ctx = rad_fake::build_ctx(0, 1);
            assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
            assert(rad_fake::find_op(b, want_nf, 0) != nullptr);
            assert(rad_fake::count_op(b, want_pool) == 0);
            assert(rad_fake::count_op(b, "qsa_work_pool_tail") == 0);
            assert(rad_fake::count_op(b, "qsa_tail_store") == 0);

            auto dec_sel = rad_fake::kit(b, { 1, 1 }, {});
            for (size_t i = 0; i < dec_sel->pos.size(); ++i) dec_sel->pos[i] = 16;
            auto pf = rad_fake::kit(b, {}, { 16 }, 0);
            CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { dec_sel.get() }));
            CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { pf.get() }));
        }

        /* 2. Fallback when op_norm_front is refused: optional rollback + idx_pool_gated_{fp8,i8}. */
        {
            RadBuilder b{};
            b.kv_block = 4;
            b.refuse.insert(want_nf);
            add_bf16_experts(b);
            RadBuildCtx ctx = rad_fake::build_ctx(0, 1);
            assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
            const RecOp* nf = rad_fake::find_op(b, want_nf, 0);
            assert(nf && !nf->resolved && nf->optional);
            assert(rad_fake::find_op(b, want_pool, 0) != nullptr);
            assert(rad_fake::count_op(b, "qsa_work_pool_tail") == 0);
            assert(rad_fake::count_op(b, "qsa_tail_store") > 0);

            auto dec_sel = rad_fake::kit(b, { 1, 1 }, {});
            for (size_t i = 0; i < dec_sel->pos.size(); ++i) dec_sel->pos[i] = 16;
            auto pf = rad_fake::kit(b, {}, { 16 }, 0);
            CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { dec_sel.get() }));
            CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { pf.get() }));
        }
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

    /* 4. ktq_eblock lossless BF16 -> embed_lookup_eblock; roundtrip follows engram_fp8_embedding,
     * and RADIANCE_KTQ_EBLOCK_PLACEMENT=ram|vram switches eg.ids/eg.rows to RAD_DOMAIN_DEVICE
     * with site="ram"|"vram" and zero ahead-buffer lifetime violations on prefill. */
    {
        for (const char* place : { "disk", "ram", "vram" }) {
            setenv("RADIANCE_KTQ_EBLOCK_PLACEMENT", place, 1);
            const bool is_dev = std::strcmp(place, "disk") != 0;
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
                const int want_dom = is_dev ? RAD_DOMAIN_DEVICE : RAD_DOMAIN_HOST;
                for (const auto& bf : b.bufs) {
                    if (bf.name == "eg.ids" || bf.name == "eg.rows")
                        assert(bf.d.domain == want_dom);
                }
                for (const auto& op : b.ops) {
                    if (op.op != "embed_lookup_eblock") continue;
                    bool saw_site = false;
                    for (const auto& pr : op.p) {
                        if (pr.key == "site") {
                            saw_site = true;
                            assert(is_dev && pr.sval == place);
                        }
                    }
                    assert(saw_site == is_dev);
                }
                auto dec = rad_fake::kit(b, { 1 }, {});
                auto pf  = rad_fake::kit(b, {}, { 8 });
                pf->b.n_ahead = 8;
                auto v = rad_fake::run_passes(b, hyv4flash::step, { pf.get(), dec.get() });
                CHECK_PASSES(b, v);
            }
        }
        unsetenv("RADIANCE_KTQ_EBLOCK_PLACEMENT");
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
            b.undeclared.insert("logits_gemm_k128_scale_add_topk");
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
        for (int k = 0; k < 7; ++k) {
            const RecOp* cp = rad_fake::find_op(b, "mtp_couple_propose", k);
            assert(cp && cp->reads.size() == 3 && cp->writes.size() == (k + 1 < 7 ? 4u : 3u));
        }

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
        for (int k = 0; k < 7; ++k) {
            const rad_fake::RecIssue* ci = rad_fake::issue_of(b, *vf[0], "mtp_couple_propose", k);
            assert(ci && ci->opd.size() == 7 && ci->opd[5].kind == RAD_OPK_BUF &&
                   ci->opd[6].kind == (k + 1 < 7 ? RAD_OPK_BUF : RAD_OPK_NONE));
        }

        auto vs = rad_fake::run_passes(b, hyv4flash::step, { d_short.get() }, rank, 2);
        CHECK_PASSES(b, vs);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *vs[0]), "mtp_couple_propose") == 4);
        for (int k = 0; k < 4; ++k) {
            const rad_fake::RecIssue* ci = rad_fake::issue_of(b, *vs[0], "mtp_couple_propose", k);
            assert(ci && ci->opd.size() == 7 && ci->opd[5].kind == RAD_OPK_BUF &&
                   ci->opd[6].kind == (k + 1 < 4 ? RAD_OPK_BUF : RAD_OPK_NONE));
        }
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

void add_cub_trunk_moe_head_encs(RadBuilder& b, int64_t n_vocab, bool with_dfly21 = false,
                                 bool with_dfly2 = false) {
    const RadEncoding bf = make_bf16_enc();
    const RadEncoding efp8 = make_engram_fp8_enc();
    auto cub = [](int m, int stacked, int64_t rows, int64_t cols) {
        RadEncoding e{};
        assert(ktqi_encoding_make(m, KTQI_CB_CUB, stacked, rows, cols, &e) == RAD_OK);
        return e;
    };

    if (with_dfly21 || with_dfly2) {
        const int64_t dff = with_dfly21 ? 1536 : 1536;
        b.encs.push_back({ "dfly.blk.0.attn_norm.weight", bf });
        b.encs.push_back({ "dfly.blk.0.attn_q_a.weight", cub(80, 0, 512, 512) });
        b.encs.push_back({ "dfly.blk.0.attn_q_b.weight", cub(80, 0, 1024, 512) });
        b.encs.push_back({ "dfly.blk.0.attn_kv_a.weight", bf });
        b.encs.push_back({ "dfly.blk.0.attn_gate.weight", cub(80, 0, 512, 512) });
        b.encs.push_back({ "dfly.blk.0.attn_output.weight", cub(80, 0, 512, 512) });
        b.encs.push_back({ "dfly.blk.0.ffn_gate_up.weight", cub(80, 1, 2 * dff, 512) });
        b.encs.push_back({ "dfly.blk.0.ffn_down.weight", cub(80, 0, 512, dff) });
        b.encs.push_back({ "dfly.fusion.weight", cub(80, 0, 512, 1024) });
        if (with_dfly21) {
            b.encs.push_back({ "dfly.correct_gate.weight", cub(80, 0, 512, 1024) });
            b.encs.push_back({ "dfly.correct_up.weight", cub(80, 0, 512, 1024) });
            b.encs.push_back({ "dfly.correct_down.weight", cub(80, 0, 128, 512) });
            b.encs.push_back({ "dfly.correct_out.weight", cub(80, 0, n_vocab, 128) });
        } else {
            b.encs.push_back({ "dfly.correct_gate.weight", cub(80, 0, 512, 1024) });
            b.encs.push_back({ "dfly.correct_up.weight", cub(80, 0, 512, 1024) });
            b.encs.push_back({ "dfly.correct_down.weight", cub(80, 0, 512, 512) });
        }
    }

    /* Trunk cub K5.0 (m=80) across L0 dense MLP, MLA, latent_in/out, and shared_experts. */
    b.encs.push_back({ ".attn_q_a.", cub(80, 0, 512, 512) });
    b.encs.push_back({ ".attn_q_nope.", cub(80, 0, 512, 512) });
    b.encs.push_back({ ".attn_q_rope.", cub(80, 0, 512, 512) });
    b.encs.push_back({ ".attn_kv_a.", bf });
    b.encs.push_back({ ".attn_gate.", cub(80, 0, 512, 512) });
    b.encs.push_back({ ".attn_output.", cub(80, 0, 512, 512) });
    b.encs.push_back({ ".ffn_gate_up.", cub(80, 1, 1024, 512) });
    b.encs.push_back({ ".ffn_down.", cub(80, 0, 512, 512) });
    b.encs.push_back({ ".ffn_latent_in.", cub(80, 0, 512, 512) });
    b.encs.push_back({ ".ffn_latent_out.", cub(80, 0, 512, 512) });
    b.encs.push_back({ ".ffn_gate_up_shexp.", cub(80, 1, 1024, 512) });
    b.encs.push_back({ ".ffn_down_shexp.", cub(80, 0, 512, 512) });

    /* Natural-order (r16 == 0) cub K6.0 (m=96) output.weight + cub K5.0 routed MoE. */
    b.encs.push_back({ "output.weight", cub(96, 0, n_vocab, 512) });
    b.encs.push_back({ "engram_table.weight", efp8 });
    b.encs.push_back({ "engram_mult", bf });
    b.encs.push_back({ "ffn_gate_up_exps.", cub(80, 1, 1024, 512) });
    b.encs.push_back({ "ffn_down_exps.", cub(80, 0, 512, 512) });
    b.encs.push_back({ "token_embd.weight", bf });
    b.encs.push_back({ ".", bf });
}

void test_cub_fp8g128_trunk_moe_sharded_head_tp1_tp2_tp4() {
    std::printf("[TEST] cub + fp8g128 ktqi trunk + cub routed MoE + sharded natural-order cub output.weight (TP1/TP2/TP4)...\n");

    constexpr int64_t kHy4Vocab = 120832; /* 120832 / {1,2,4} = {120832, 60416, 30208}, all % 128 == 0 */
    for (int world : { 1, 2, 4 }) {
        for (int rank = 0; rank < world; ++rank) {
            Hy4Meta hm;
            hm.build(true, false, true);
            hm.m.n_vocab = kHy4Vocab;
            hm.set("ktq.act.*", "fp8g128");
            hm.set("ktq.act.output.weight", "f16");
            RadModelMeta* meta = hm.refresh();

            RadBuilder b{};
            b.kv_block = 4;
            add_cub_trunk_moe_head_encs(b, kHy4Vocab, false, false);

            RadBuildCtx ctx = rad_fake::build_ctx(rank, world);
            ctx.max_tok = 256;
            ctx.max_ctx = 512;
            assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
            assert(b.asked_undeclared.empty());

            const auto& mdl = *hyv4flash::models[rad_build_slot(&ctx)];
            assert(mdl.wt_head.is_ktqi && mdl.wt_head.codebook == KTQI_CB_CUB);
            assert(!mdl.wt_head.replicated);
            assert(std::strcmp(mdl.wt_head.act, "f16") == 0);
            assert(mdl.head_vocab == kHy4Vocab / world);
            assert(b.logits != 0 && b.bufs[b.logits - 1].d.dtype == RAD_F32);
            assert(rad_fake::count_op(b, "logits_gemm") == 0);
            assert(rad_fake::count_op(b, KTQI_OP_MOE_GU) == 3);
            assert(rad_fake::count_op(b, KTQI_OP_MOE_DN) == 3);
            assert(rad_fake::count_op(b, KTQI_OP_NT) > 0);
            assert(rad_fake::count_op(b, KTQI_OP_ACTQ) > 0);

            bool saw_cub_fp8_dense = false, saw_cub_f32_head = false;
            bool saw_cub_moe = false, saw_silu_aq_f16 = false;
            for (const auto& op : b.ops) {
                if (op.op == KTQI_OP_NT) {
                    assert(rad_fake::pstr(&op, "codebook") == "cub");
                    if (rad_fake::pstr(&op, "act") == "fp8g128") saw_cub_fp8_dense = true;
                    if (rad_fake::pstr(&op, "rate") == "6" &&
                        rad_fake::pint(&op, "N") == kHy4Vocab / world &&
                        rad_fake::pint(&op, "K") == 512 &&
                        !op.writes.empty() && op.writes[0] == b.logits)
                        saw_cub_f32_head = true;
                }
                if (op.op == KTQI_OP_MOE_GU || op.op == KTQI_OP_MOE_DN) {
                    assert(rad_fake::pstr(&op, "codebook") == "cub");
                    saw_cub_moe = true;
                }
                if (op.op == KTQI_OP_ACTQ && rad_fake::pstr(&op, "pre") == "silu_mul" &&
                    rad_fake::pstr(&op, "form") == "f16")
                    saw_silu_aq_f16 = true;
            }
            assert(saw_cub_fp8_dense && saw_cub_f32_head && saw_cub_moe && saw_silu_aq_f16);

            /* Decode (T=2, KtqAq form="f16"), short prefill (T=16), and wide prefill (T=256 >= 129, fp8g128). */
            auto dec = rad_fake::kit(b, { 1, 1 }, {});
            for (size_t i = 0; i < dec->pos.size(); ++i) dec->pos[i] = 16;
            auto pf_short = rad_fake::kit(b, {}, { 16 }, 0);
            auto pf_wide = rad_fake::kit(b, {}, { 256 }, 0);
            CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { dec.get() }, rank, world));
            CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { pf_short.get() }, rank, world));
            CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { pf_wide.get() }, rank, world));
        }
    }

    /* Pipelined prefill (RADIANCE_HY4_PIPE=1) across cub + fp8g128 ktqi trunk at TP2. */
    {
        ScopedEnv pipe_on("RADIANCE_HY4_PIPE", "1");
        ScopedEnv pipe_min("RADIANCE_HY4_PIPE_MIN", "64");
        for (int rank = 0; rank < 2; ++rank) {
            Hy4Meta hm;
            hm.build(true, false, true);
            hm.m.n_vocab = kHy4Vocab;
            hm.set("ktq.act.*", "fp8g128");
            hm.set("ktq.act.output.weight", "f16");
            RadModelMeta* meta = hm.refresh();
            RadBuilder b{};
            b.kv_block = 4;
            add_cub_trunk_moe_head_encs(b, kHy4Vocab, false, false);
            RadBuildCtx ctx = rad_fake::build_ctx(rank, 2);
            ctx.max_tok = 256;
            assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
            auto pf_pipe_f16 = rad_fake::kit(b, {}, { 128 }, 0);  /* 64 + 64 pieces (aq_f16 band) */
            auto pf_pipe_fp8 = rad_fake::kit(b, {}, { 256 }, 0);  /* 128 + 128 / wide pieces */
            CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { pf_pipe_f16.get() }, rank, 2));
            CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { pf_pipe_fp8.get() }, rank, 2));
        }
    }

    /* Exercise KtqNtPrep multi-suh f16 pre-rotation across sibling cub projections (act=f16). */
    {
        ScopedEnv no_aq_f16("KTQ_FUSE_AQ_F16", "0");
        Hy4Meta hm;
        hm.build(false, false, false);
        hm.m.n_vocab = kHy4Vocab;
        RadModelMeta* meta = hm.refresh();
        RadBuilder b{};
        b.kv_block = 4;
        add_cub_trunk_moe_head_encs(b, kHy4Vocab, false, false);
        RadBuildCtx ctx = rad_fake::build_ctx(0, 2);
        ctx.max_tok = 64;
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        assert(rad_fake::count_op(b, KTQI_OP_PREP) > 0);
        auto dec = rad_fake::kit(b, { 1, 1 }, {});
        auto pf = rad_fake::kit(b, {}, { 32 }, 0);
        auto v_dec = rad_fake::run_passes(b, hyv4flash::step, { dec.get() }, 0, 2);
        CHECK_PASSES(b, v_dec);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v_dec[0]), KTQI_OP_PREP) > 0);
        CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { pf.get() }, 0, 2));
    }

    /* Unpadded custom vocab where per-rank shard % 128 != 0 (256 / 4 = 64) is refused cleanly;
     * 128-row padded custom vocab (300 -> 384 via ktq.head_pad=1) shards and slices cleanly at TP1/TP2. */
    {
        Hy4Meta hm_bad;
        hm_bad.build(false, false, false);
        hm_bad.m.n_vocab = 256;
        RadModelMeta* bad_meta = hm_bad.refresh();
        RadBuilder b_bad{};
        b_bad.kv_block = 4;
        add_cub_trunk_moe_head_encs(b_bad, 256, false, false);
        RadBuildCtx ctx_bad = rad_fake::build_ctx(0, 4);
        int rc_bad = RAD_OK;
        stderr_of([&] { rc_bad = hyv4flash::declare(&b_bad, bad_meta, &ctx_bad); });
        assert(rc_bad == RAD_E_SHAPE);

        for (int world : { 1, 2 }) {
            for (int rank = 0; rank < world; ++rank) {
                Hy4Meta hm_pad;
                hm_pad.build(false, false, false);
                hm_pad.m.n_vocab = 300;
                hm_pad.set("ktq.head_pad", "1");
                RadModelMeta* pad_meta = hm_pad.refresh();
                RadBuilder b_pad{};
                b_pad.kv_block = 4;
                add_cub_trunk_moe_head_encs(b_pad, 384, false, false);
                RadBuildCtx ctx_pad = rad_fake::build_ctx(rank, world);
                assert(hyv4flash::declare(&b_pad, pad_meta, &ctx_pad) == RAD_OK);
                const auto& mdl_pad = *hyv4flash::models[rad_build_slot(&ctx_pad)];
                assert(mdl_pad.head_padded && mdl_pad.logits_pad != 0 && mdl_pad.op_logits_slice != 0);
                assert(mdl_pad.head_vocab == 300 / world);
                auto dec_pad = rad_fake::kit(b_pad, { 1, 1 }, {});
                auto pf_pad = rad_fake::kit(b_pad, {}, { 16 }, 0);
                CHECK_PASSES(b_pad, rad_fake::run_passes(b_pad, hyv4flash::step, { dec_pad.get() }, rank, world));
                CHECK_PASSES(b_pad, rad_fake::run_passes(b_pad, hyv4flash::step, { pf_pad.get() }, rank, world));
            }
        }
    }
}

void test_cub_dfly21_and_dfly2_ktqi_head_rerank() {
    std::printf("[TEST] ktqi (cub) DFly2.1 + DFly2 projections + ktqi output.weight (decl_ktqi_rerank) TP1/TP2/TP4...\n");

    constexpr int64_t kHy4Vocab = 120832;
    auto make_hy41_cub_meta = [](Hy4Meta& hm) -> RadModelMeta* {
        hm.build(false, true, false);
        hm.m.n_vocab = kHy4Vocab;
        hm.set("ktq.act.*", "fp8g128");
        hm.set("ktq.act.output.weight", "f16");
        hm.set("dfly_block_size", "8");
        hm.set("dfly_sample_from_anchor", "1");
        hm.set("dfly_rms_norm_eps", "1e-5");
        hm.set("dfly_attn_post_proj_norm", "0");
        hm.set("dfly_mtp_fusion", "fuse012");
        hm.set("dfly_use_mtp_fuse012", "1");
        hm.set("dfly_enable_hidden_correction", "0");
        hm.set("dfly_enable_logit_correction", "1");
        hm.set("dfly_logit_correction_rank", "128");
        hm.set("dfly_logit_correction_intermediate_size", "512");
        hm.set("dfly_logit_correction_num_slots", "7");
        hm.set("dfly_enable_confidence_head", "1");
        hm.set("dfly_confidence_head_with_lc", "1");
        hm.set("dfly_intermediate_size", "1536");
        hm.set("dfly_mlp_type", "dense");
        hm.set("dfly_attn_causal", "1");
        hm.set("dfly_enable_ihc", "0");
        hm.set("dfly_has_own_lm_head", "0");
        return hm.refresh();
    };

    /* 1. DFly2.1 with cub projections (incl. logit_correction.out_proj [120832, 128]) + cub output.weight + coupled rerank. */
    for (int world : { 1, 2, 4 }) {
        for (int rank = 0; rank < world; ++rank) {
            Hy4Meta hm;
            RadModelMeta* meta = make_hy41_cub_meta(hm);
            RadBuilder b{};
            b.kv_block = 4;
            add_cub_trunk_moe_head_encs(b, kHy4Vocab, /*with_dfly21=*/true, /*with_dfly2=*/false);

            RadBuildCtx ctx = rad_fake::spec_ctx(rank, world, 7);
            ctx.draft_coupling = 1;
            assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
            assert(b.asked_undeclared.empty());
            assert(b.drafter.kind == RAD_DRAFT_BLOCK && b.drafter_name == "dfly2.1");
            assert(b.drafter.depth == 7 && b.drafter.block == 7);

            /* 7 rounds of decl_ktqi_rerank resolved against sharded natural-order cub output.weight. */
            assert(rad_fake::count_op(b, KTQI_OP_RERANK) == 7);
            assert(rad_fake::count_op(b, "logits_gemm") == 0);
            bool saw_correct_out_ktq = false;
            for (const auto& op : b.ops) {
                if (op.op == KTQI_OP_RERANK) {
                    assert(op.resolved);
                    assert(rad_fake::pstr(&op, "codebook") == "cub");
                    assert(rad_fake::pint(&op, "N") == kHy4Vocab / world);
                    assert(rad_fake::pint(&op, "K") == 512);
                    assert(rad_fake::pint(&op, "R") == 8);
                    if (world > 1)
                        assert(rad_fake::pint(&op, "vocab_off") == (int64_t)rank * (kHy4Vocab / world));
                }
                if (op.op == KTQI_OP_NT && rad_fake::pint(&op, "K") == 128 &&
                    rad_fake::pint(&op, "N") == kHy4Vocab / world)
                    saw_correct_out_ktq = true;
            }
            assert(saw_correct_out_ktq);

            auto dec = rad_fake::kit(b, { 1, 1 }, {});
            for (size_t i = 0; i < dec->pos.size(); ++i) dec->pos[i] = 16;
            auto d_ctx = rad_fake::context_pass(b, *dec);
            auto d_full = rad_fake::query_pass(b, 2, 7, 7);
            auto d_short = rad_fake::query_pass(b, 2, 4, 4);
            std::vector<int32_t> anchors = { 0, 1 };
            std::vector<int32_t> seq_ids = { 0, 1 };
            d_full->b.anchor_rows = anchors.data();
            d_full->b.seq_ids = seq_ids.data();
            d_short->b.anchor_rows = anchors.data();
            d_short->b.seq_ids = seq_ids.data();

            CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { dec.get() }, rank, world));
            auto vf = rad_fake::run_passes(b, hyv4flash::step, { d_ctx.get(), d_full.get() }, rank, world);
            CHECK_PASSES(b, vf);
            const auto ops_full = rad_fake::issued_ops(b, *vf[1]);
            assert(rad_fake::count_issued(ops_full, "logits_gemm") == 0);
            assert(rad_fake::count_issued(ops_full, KTQI_OP_NT) > 7);
            assert(rad_fake::count_issued(ops_full, "mtp_couple_propose") == 7);

            auto vs = rad_fake::run_passes(b, hyv4flash::step, { d_ctx.get(), d_short.get() }, rank, world);
            CHECK_PASSES(b, vs);
        }
    }

    /* 2. DFly2 (hidden_correction, !enable_lc) issues ktqi_rerank on every draft round + f32 row_topk_merge at TP2. */
    for (int world : { 1, 2 }) {
        for (int rank = 0; rank < world; ++rank) {
            Hy4Meta hm;
            hm.build(false, true, false);
            hm.m.n_vocab = kHy4Vocab;
            hm.set("ktq.act.*", "fp8g128");
            hm.set("ktq.act.output.weight", "f16");
            hm.set("dfly_intermediate_size", "1536");
            RadModelMeta* meta = hm.refresh();
            RadBuilder b{};
            b.kv_block = 4;
            add_cub_trunk_moe_head_encs(b, kHy4Vocab, /*with_dfly21=*/false, /*with_dfly2=*/true);

            RadBuildCtx ctx = rad_fake::spec_ctx(rank, world, 5);
            ctx.draft_coupling = 1;
            assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
            assert(b.drafter.kind == RAD_DRAFT_BLOCK && b.drafter_name == "dfly2");
            assert(rad_fake::count_op(b, KTQI_OP_RERANK) == 5);

            auto dec = rad_fake::kit(b, { 1, 1 }, {});
            for (size_t i = 0; i < dec->pos.size(); ++i) dec->pos[i] = 16;
            auto d_ctx = rad_fake::context_pass(b, *dec);
            auto d_qry = rad_fake::query_pass(b, 2, 6, 5);
            std::vector<int32_t> anchors = { 0, 1 };
            std::vector<int32_t> seq_ids = { 0, 1 };
            d_qry->b.anchor_rows = anchors.data();
            d_qry->b.seq_ids = seq_ids.data();

            auto v = rad_fake::run_passes(b, hyv4flash::step, { d_ctx.get(), d_qry.get() }, rank, world);
            CHECK_PASSES(b, v);
            const auto ops_q = rad_fake::issued_ops(b, *v[1]);
            assert(rad_fake::count_issued(ops_q, KTQI_OP_RERANK) == 5);
            assert(rad_fake::count_issued(ops_q, "mtp_couple_propose") == 5);
        }
    }
}

void test_probe_ar_slots_bounded_and_kv_fp8() {
    std::printf("[TEST] probe() ar_slots_bounded=1 + kv_fp8_ok=0, RAD_F8E4M3 refusal, and cub + i8 KV...\n");
    Hy4Meta hm;
    RadModelMeta* meta = hm.build(false, true, false);
    hm.m.n_vocab = 512;
    hm.set("dfly_intermediate_size", "1536");
    meta = hm.refresh();

    RadArchProbe pr{};
    assert(hyv4flash::probe(meta, &pr) == RAD_OK);
    assert(pr.ar_slots_bounded == 1);
    assert(pr.kv_fp8_ok == 0);
    assert(pr.chain_pays == RAD_CHAIN_ALWAYS);

    /* RAD_F8E4M3 is refused matching stock v2.13.0 (libr4d_hy4flash serves i8 and bf16 only). */
    {
        RadBuilder b_fp8{};
        b_fp8.kv_block = 4;
        add_cub_trunk_moe_head_encs(b_fp8, 512, false, true);
        RadBuildCtx c_fp8 = rad_fake::spec_ctx(0, 2, 5);
        c_fp8.kv_dtype = RAD_F8E4M3;
        int rc = RAD_OK;
        stderr_of([&] { rc = hyv4flash::declare(&b_fp8, meta, &c_fp8); });
        assert(rc == RAD_E_UNSUPPORTED);
    }

    RadBuilder b{};
    b.kv_block = 4;
    add_cub_trunk_moe_head_encs(b, 512, false, true);

    RadBuildCtx ctx = rad_fake::spec_ctx(0, 2, 5);
    ctx.kv_dtype = RAD_I8;
    assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
    assert(b.asked_undeclared.empty());

    const auto& mdl = *hyv4flash::models[rad_build_slot(&ctx)];
    assert(mdl.s.kv_i8);
    assert(mdl.kv_sparse != 0 && mdl.kv_sliding != 0);
    const auto& g_sparse = b.kv_groups[mdl.kv_sparse - 1].d;
    const auto& g_sliding = b.kv_groups[mdl.kv_sliding - 1].d;
    assert(g_sparse.dtype == RAD_I8);
    assert(g_sparse.head_dim == 326);
    assert(rad_kv_row_elems(g_sparse.dtype, g_sparse.head_dim) == 656);
    assert(g_sliding.dtype == RAD_BF16);
    assert(g_sliding.head_dim == 288);

    bool found_i8_store = false, found_i8_sel = false;
    for (const auto& op : b.ops) {
        if (op.op == "hy4_kv_store" && !op.optional &&
            rad_fake::pstr(&op, "kv_dtype") == "i8" && rad_fake::pint(&op, "rope_dim") == 64)
            found_i8_store = true;
        if (op.op == "mla_attn_sel_sink" && rad_fake::pstr(&op, "kv_dtype") == "i8" &&
            rad_fake::pstr(&op, "kv_rot") == "wht128")
            found_i8_sel = true;
    }
    assert(found_i8_store && found_i8_sel);

    auto dec = rad_fake::kit(b, { 1, 1 }, {});
    auto pf = rad_fake::kit(b, {}, { 16 }, 0);
    auto d_ctx = rad_fake::context_pass(b, *dec);
    auto d_qry = rad_fake::query_pass(b, 1, 6, 5);
    std::vector<int32_t> anchors = { 0 };
    d_qry->b.anchor_rows = anchors.data();
    CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { dec.get() }, 0, 2));
    CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { pf.get() }, 0, 2));
    CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { d_ctx.get(), d_qry.get() }, 0, 2));

    /* Unsupported KV dtype (RAD_I4R) and non-128 sparse kv_lora_rank under RAD_I8 are refused. */
    {
        RadBuilder b_i4r{};
        b_i4r.kv_block = 4;
        RadBuildCtx c_i4r = rad_fake::build_ctx(0, 1);
        c_i4r.kv_dtype = RAD_I4R;
        int rc = RAD_OK;
        stderr_of([&] { rc = hyv4flash::declare(&b_i4r, meta, &c_i4r); });
        assert(rc == RAD_E_UNSUPPORTED);
    }
    {
        Hy4Meta bad_hm;
        bad_hm.build(false, false, false);
        bad_hm.set("kv_lora_rank", "96");
        RadModelMeta* bad_meta = bad_hm.refresh();
        RadBuilder b_bad{};
        b_bad.kv_block = 4;
        RadBuildCtx bad_ctx = rad_fake::build_ctx(0, 1);
        bad_ctx.kv_dtype = RAD_I8;
        int rc = RAD_OK;
        stderr_of([&] { rc = hyv4flash::declare(&b_bad, bad_meta, &bad_ctx); });
        assert(rc == RAD_E_UNSUPPORTED);
    }
}

void test_tail_layout_prefill_compaction() {
    std::printf("[TEST] Stock TailLayout (prefill_tail / prefill_tail_anchors) and final-layer compaction...\n");
    struct HookGuard {
        const void* (*prev)(RadCtx*, rad_buf);
        HookGuard(const void* (*fn)(RadCtx*, rad_buf)) : prev(hyv4flash::tail_host_ptr_hook()) {
            hyv4flash::tail_host_ptr_hook() = fn;
        }
        ~HookGuard() { hyv4flash::tail_host_ptr_hook() = prev; }
    };
    static std::vector<int32_t> g_tail_meta;
    auto fake_host_ptr = [](RadCtx*, rad_buf) -> const void* {
        return g_tail_meta.empty() ? nullptr : g_tail_meta.data();
    };
    HookGuard hook(fake_host_ptr);

    /* 1. prefill_tail (no DFly) vs prefill_tail_anchors (DFly served). */
    {
        Hy4Meta hm;
        RadModelMeta* meta_nd = hm.build(false, false, false);
        RadBuilder b_nd{};
        b_nd.kv_block = 4;
        add_bf16_experts(b_nd);
        RadBuildCtx c_nd = rad_fake::build_ctx(0, 1);
        assert(hyv4flash::declare(&b_nd, meta_nd, &c_nd) == RAD_OK);
        const RecBuf* tb_nd = rad_fake::find_b(b_nd, "prefill_tail");
        assert(tb_nd && tb_nd->d.kind == RAD_BUF_DERIVED && tb_nd->d.derive &&
               std::strcmp(tb_nd->d.derive, "prefill_tail") == 0);

        Hy4Meta hm_df;
        RadModelMeta* meta_df = hm_df.build(false, true, false);
        RadBuilder b_df{};
        b_df.kv_block = 4;
        add_bf16_experts(b_df);
        RadBuildCtx c_df = rad_fake::spec_ctx(0, 1, 5);
        assert(hyv4flash::declare(&b_df, meta_df, &c_df) == RAD_OK);
        const RecBuf* tb_df = rad_fake::find_b(b_df, "prefill_tail");
        assert(tb_df && tb_df->d.kind == RAD_BUF_DERIVED && tb_df->d.derive &&
               std::strcmp(tb_df->d.derive, "prefill_tail_anchors") == 0);
    }

    /* 2. Final-layer compaction when P > 0 and meta[0] < T, plus decode/zero-keep/fallback paths. */
    Hy4Meta hm;
    RadModelMeta* meta = hm.build(false, false, false);
    RadBuilder b{};
    b.kv_block = 4;
    add_bf16_experts(b);
    RadBuildCtx ctx = rad_fake::build_ctx(0, 1);
    ctx.max_tok = 64;
    assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
    const auto& mdl = *hyv4flash::models[rad_build_slot(&ctx)];
    assert(mdl.tail_meta != 0 && mdl.pack_h != 0 && mdl.pack_post != 0 && mdl.unpack_hidden != 0);

    auto collect_n = [&](const RadCtx& rc, const std::string& op_name) {
        std::vector<int64_t> ns;
        for (const RecIssue& is : rc.issues) {
            const RecOp* ro = b.op_of(is.op);
            if (ro && ro->op == op_name) ns.push_back(is.n);
        }
        return ns;
    };

    /* 2a. Compacted prefill: T=16, keep 2 anchors [5, 15]. */
    {
        auto pf = rad_fake::kit(b, {}, { 16 }, 0);
        const hyv4flash::TailLayout tl(1, 1, 2, false);
        g_tail_meta.assign((size_t)tl.end, 0);
        g_tail_meta[0] = 2;
        g_tail_meta[1] = 0;
        g_tail_meta[tl.cu] = 0;
        g_tail_meta[tl.cu + 1] = 2;
        g_tail_meta[tl.pf_cu] = 0;
        g_tail_meta[tl.pf_cu + 1] = 2;
        g_tail_meta[tl.ids] = 5;
        g_tail_meta[tl.ids + 1] = 15;
        g_tail_meta[tl.pos] = 5;
        g_tail_meta[tl.pos + 1] = 15;
        auto v = rad_fake::run_passes(b, hyv4flash::step, { pf.get() }, 0, 1);
        CHECK_PASSES(b, v);
        /* Layer 1 (sparse) runs mla_attn_sel_sink at M=16; final layer 3 runs at M=2. */
        const auto attn_ns = collect_n(*v[0], "mla_attn_sel_sink");
        assert(attn_ns.size() == 2 && attn_ns[0] == 16 && attn_ns[1] == 2);
        RadCtx rc{};
        rc.b = &b;
        rc.rank = 0;
        rc.world = 1;
        rc.slot_base = rad_build_slot(&ctx);
        assert(hyv4flash::pass_key(&rc, &pf->b, nullptr) == 0);
    }

    /* 2b. Uncompacted fallback when tail_keeps_decode fails (mixed DT=2, meta[1]=1 < DT). */
    {
        auto mix = rad_fake::kit(b, { 1, 1 }, { 16 }, 0);
        const hyv4flash::TailLayout tl(3, 1, 3, false);
        g_tail_meta.assign((size_t)tl.end, 0);
        g_tail_meta[0] = 3;
        g_tail_meta[1] = 1;  /* less than DT=2 -> tail_keeps_decode returns false */
        g_tail_meta[tl.ids] = 0;
        g_tail_meta[tl.ids + 1] = 1;
        g_tail_meta[tl.ids + 2] = 17;
        auto v = rad_fake::run_passes(b, hyv4flash::step, { mix.get() }, 0, 1);
        CHECK_PASSES(b, v);
        const auto attn_ns = collect_n(*v[0], "mla_attn_sel_sink");
        assert(attn_ns.size() == 4 && attn_ns[0] == 2 && attn_ns[1] == 16 &&
               attn_ns[2] == 2 && attn_ns[3] == 16);
    }

    /* 2c. Zero kept query rows (meta[0] == 0, n_out == 0) skips final-layer core cleanly. */
    {
        auto pf0 = rad_fake::kit(b, {}, { 16 }, 0);
        pf0->b.n_out = 0;
        pf0->b.out_ids = nullptr;
        const hyv4flash::TailLayout tl(1, 1, 0, false);
        g_tail_meta.assign((size_t)tl.end, 0);
        g_tail_meta[0] = 0;
        g_tail_meta[1] = 0;
        auto v = rad_fake::run_passes(b, hyv4flash::step, { pf0.get() }, 0, 1);
        CHECK_PASSES(b, v);
        const auto attn_ns = collect_n(*v[0], "mla_attn_sel_sink");
        assert(attn_ns.size() == 1 && attn_ns[0] == 16);
    }
    g_tail_meta.clear();
}

void test_tp4_junction_rows_128() {
    std::printf("[TEST] TP4 kjRows4 == 128 ar_rmsnorm_ihc_junction up to M=128 and fallback at M=129...\n");
    Hy4Meta hm;
    hm.build(false, false, false);
    hm.m.n_expert = 8;
    RadModelMeta* meta = hm.refresh();
    RadBuilder b{};
    b.kv_block = 4;
    add_bf16_experts(b);

    RadBuildCtx ctx = rad_fake::build_ctx(0, 4);
    ctx.max_tok = 256;
    assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);

    int saw_128 = 0;
    for (const auto& op : b.ops) {
        if (op.op == "ar_rmsnorm_ihc_junction") {
            const RecParam* mp = rad_fake::param(&op, "M");
            assert(mp && mp->ihi == 128);
            ++saw_128;
        }
    }
    assert(saw_128 > 0);

    auto pf128 = rad_fake::kit(b, {}, { 128 }, 0);
    auto v128 = rad_fake::run_passes(b, hyv4flash::step, { pf128.get() }, 0, 4);
    CHECK_PASSES(b, v128);
    assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v128[0]), "ar_rmsnorm_ihc_junction") > 0);

    auto pf129 = rad_fake::kit(b, {}, { 129 }, 0);
    auto v129 = rad_fake::run_passes(b, hyv4flash::step, { pf129.get() }, 0, 4);
    CHECK_PASSES(b, v129);
    assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v129[0]), "ar_rmsnorm_ihc_junction") == 0);
    assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v129[0]), "rmsnorm_ihc_junction") > 0);
}

void test_tp4_dsa_row_shard() {
    std::printf("[TEST] TP4 RADIANCE_DSA_ROW_SHARD (BF16 + M-RoPE, ktqi cub, S>1 and env=0 fallbacks)...\n");
    auto check_case = [](bool use_ktq, bool with_mrope) {
        Hy4Meta hm;
        hm.build(false, false, false);
        hm.m.n_expert = 8;
        if (with_mrope) {
            hm.set("vision_config.num_hidden_layers", "1");
            hm.set("vision_config.hidden_size", "128");
            hm.set("vision_config.intermediate_size", "256");
            hm.set("vision_config.patch_size", "16");
            hm.set("vision_config.num_channels", "3");
            hm.set("vision_config.spatial_merge_size", "2");
            hm.set("vision_config.max_vit_seq_len", "16");
            hm.set("vision_config.num_attention_heads", "2");
            hm.set("rope_parameters.sliding_attention.mrope_section", "8 12 12");
            hm.set("rope_parameters.deepseek_sparse_attention.mrope_section", "8 12 12");
        }
        if (use_ktq) {
            hm.m.n_vocab = 120832;
            hm.set("ktq.act.*", "fp8g128");
            hm.set("ktq.act.output.weight", "f16");
        }
        RadModelMeta* meta = hm.refresh();

        RadBuilder b{};
        b.kv_block = 4;
        if (use_ktq) {
            add_cub_trunk_moe_head_encs(b, 120832, false, false);
            RadEncoding e_qn{}, e_qr{}, e_hd{};
            assert(ktqi_encoding_make(80, KTQI_CB_CUB, 0, 256, 512, &e_qn) == RAD_OK);
            assert(ktqi_encoding_make(80, KTQI_CB_CUB, 0, 256, 512, &e_qr) == RAD_OK);
            assert(ktqi_encoding_make(80, KTQI_CB_CUB, 0, 128, 512, &e_hd) == RAD_OK);
            b.encs.insert(b.encs.begin(), { ".index_query_rope.", e_qr });
            b.encs.insert(b.encs.begin(), { ".index_query_nope.", e_qn });
            b.encs.insert(b.encs.begin(), { ".index_key.", e_hd });
        } else {
            add_bf16_experts(b);
        }

        const int rank = 3;
        RadBuildCtx ctx = rad_fake::build_ctx(rank, 4);
        ctx.max_tok = 256;
        if (with_mrope) ctx.max_enc_patches = 4;
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        const auto& mdl = *hyv4flash::models[rad_build_slot(&ctx)];
        assert(mdl.iw.shard_part == hyv4flash::ix_shard_run_rows(256));
        assert(mdl.layers[1].ix.op_gather_sel != 0);
        assert(!with_mrope || mdl.layers[1].ix.op_rpos_copy != 0);

        /* M=132, S=1 -> Rp = 36, rank 3 runs rn = 132 - 3*36 = 24 rows while all_gather collects 36/rank. */
        auto pf = rad_fake::kit(b, {}, { 132 }, 0);
        for (size_t i = 0; i < pf->pos.size(); ++i) pf->pos[i] = 32 + (int32_t)i;
        std::vector<int32_t> rpos(3 * 132, 7);
        if (with_mrope) pf->b.rope_pos = rpos.data();

        auto v1 = rad_fake::run_passes(b, hyv4flash::step, { pf.get() }, rank, 4);
        CHECK_PASSES(b, v1);
        const auto ops1 = rad_fake::issued_ops(b, *v1[0]);
        /* 2 sparse layers x 2 gathers (sel, len; nsel skipped when !stream && !sel_out) = 4 */
        assert(rad_fake::count_issued(ops1, "all_gather") >= 4);
        int saw_rn24_select = 0;
        for (const RecIssue& is : v1[0]->issues) {
            const RecOp* ro = b.op_of(is.op);
            if (ro && ro->op == "hy4_qsa_select" && is.n == 24) ++saw_rn24_select;
        }
        assert(saw_rn24_select == 2);

        /* S=2 falls back to unsharded indexer (M=128 across 2 sequences). */
        auto pf2 = rad_fake::kit(b, {}, { 64, 64 }, 0);
        for (size_t i = 0; i < pf2->pos.size(); ++i) pf2->pos[i] = 32 + (int32_t)i;
        if (with_mrope) pf2->b.rope_pos = rpos.data();
        auto v2 = rad_fake::run_passes(b, hyv4flash::step, { pf2.get() }, rank, 4);
        CHECK_PASSES(b, v2);
        int saw_full_128_select = 0;
        for (const RecIssue& is : v2[0]->issues) {
            const RecOp* ro = b.op_of(is.op);
            if (ro && ro->op == "hy4_qsa_select" && is.n == 128) ++saw_full_128_select;
        }
        assert(saw_full_128_select == 2);
    };

    check_case(false, false);
    check_case(false, true);
    check_case(true, false);

    /* RADIANCE_DSA_ROW_SHARD=0 disables declaration of row-shard gathers. */
    {
        ScopedEnv off("RADIANCE_DSA_ROW_SHARD", "0");
        Hy4Meta hm;
        hm.build(false, false, false);
        hm.m.n_expert = 8;
        RadModelMeta* meta = hm.refresh();
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::build_ctx(0, 4);
        ctx.max_tok = 256;
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        const auto& mdl = *hyv4flash::models[rad_build_slot(&ctx)];
        assert(mdl.iw.shard_part == 0 && mdl.layers[1].ix.op_gather_sel == 0);
    }
}

void test_dfly21_fusions_and_fallbacks() {
    std::printf("[TEST] DFly2.1 q_split_rope, silu_mul_split, logits_gemm_k128_scale_add_topk + fallbacks...\n");
    auto make_hy41_meta = [](Hy4Meta& hm) -> RadModelMeta* {
        hm.build(false, true, false);
        hm.set("dfly_block_size", "8");
        hm.set("dfly_sample_from_anchor", "1");
        hm.set("dfly_rms_norm_eps", "1e-5");
        hm.set("dfly_mtp_fusion", "fuse012");
        hm.set("dfly_use_mtp_fuse012", "1");
        hm.set("dfly_enable_hidden_correction", "0");
        hm.set("dfly_enable_logit_correction", "1");
        hm.set("dfly_logit_correction_rank", "128");
        hm.set("dfly_logit_correction_intermediate_size", "512");
        hm.set("dfly_logit_correction_num_slots", "7");
        hm.set("dfly_enable_confidence_head", "1");
        hm.set("dfly_confidence_head_with_lc", "1");
        hm.set("dfly_intermediate_size", "1536");
        hm.set("dfly_mlp_type", "dense");
        hm.set("dfly_attn_causal", "1");
        hm.set("dfly_enable_ihc", "0");
        hm.set("dfly_has_own_lm_head", "0");
        return hm.refresh();
    };

    /* 1. All three DFly2.1 fusions ON (plain BF16 lc_out, R=8, TP1 & TP2). */
    for (int world : { 1, 2 }) {
        Hy4Meta hm;
        RadModelMeta* meta = make_hy41_meta(hm);
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::spec_ctx(0, world, 7);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        assert(rad_fake::count_op(b, "q_split_rope") == 1);
        assert(rad_fake::count_op(b, "silu_mul_split") == 7);
        assert(rad_fake::count_op(b, "logits_gemm_k128_scale_add_topk") == 7);
        assert(rad_fake::count_op(b, "logits_gemm") == 2);  /* target m.op_head + hoisted dfly.op_head_all */

        auto dec = rad_fake::kit(b, { 1, 1 }, {});
        for (size_t i = 0; i < dec->pos.size(); ++i) dec->pos[i] = 16;
        auto d_ctx = rad_fake::context_pass(b, *dec);
        auto d_qry = rad_fake::query_pass(b, 2, 7, 7);
        std::vector<int32_t> anchors = { 0, 1 };
        d_qry->b.anchor_rows = anchors.data();
        auto v = rad_fake::run_passes(b, hyv4flash::step, { d_ctx.get(), d_qry.get() }, 0, world);
        CHECK_PASSES(b, v);
        const auto ops = rad_fake::issued_ops(b, *v[1]);
        assert(rad_fake::count_issued(ops, "q_split_rope") == 1);
        assert(rad_fake::count_issued(ops, "silu_mul_split") == 7);
        assert(rad_fake::count_issued(ops, "logits_gemm_k128_scale_add_topk") == 7);
        assert(rad_fake::count_issued(ops, "logits_gemm") == 1);
        /* DFly mla_attn_sel_sink omits rpos when q_split_rope ran (7 operands vs 8). */
        const RecIssue* attn_is = rad_fake::issue_of(b, *v[1], "mla_attn_sel_sink");
        assert(attn_is && attn_is->opd.size() == 7);
    }

    /* 2. Fallback when q_split_rope & silu_mul_split undeclared: cast + rpos on mla_attn_sel_sink + cgu copies. */
    {
        Hy4Meta hm;
        RadModelMeta* meta = make_hy41_meta(hm);
        RadBuilder b{};
        b.kv_block = 4;
        b.undeclared.insert("q_split_rope");
        b.undeclared.insert("silu_mul_split");
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 7);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        assert(rad_fake::count_op(b, "q_split_rope") == 0);
        assert(rad_fake::count_op(b, "silu_mul_split") == 0);

        auto dec = rad_fake::kit(b, { 1 }, {});
        for (size_t i = 0; i < dec->pos.size(); ++i) dec->pos[i] = 16;
        auto d_ctx = rad_fake::context_pass(b, *dec);
        auto d_qry = rad_fake::query_pass(b, 1, 7, 7);
        std::vector<int32_t> anchors = { 0 };
        d_qry->b.anchor_rows = anchors.data();
        auto v = rad_fake::run_passes(b, hyv4flash::step, { d_ctx.get(), d_qry.get() }, 0, 1);
        CHECK_PASSES(b, v);
        const RecIssue* attn_is = rad_fake::issue_of(b, *v[1], "mla_attn_sel_sink");
        assert(attn_is && attn_is->opd.size() == 8);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[1]), "silu_mul") >= 8);
    }

    /* 3. Fallback when dfly.correct_out.weight is ktqi (cub): unfused lc_out runs cleanly. */
    {
        Hy4Meta hm;
        RadModelMeta* meta = make_hy41_meta(hm);
        hm.m.n_vocab = 256;
        RadBuilder b{};
        b.kv_block = 4;
        RadEncoding lc_cub{};
        assert(ktqi_encoding_make(80, KTQI_CB_CUB, 0, 256, 128, &lc_cub) == RAD_OK);
        b.encs.push_back({ "dfly.correct_out.weight", lc_cub });
        b.encs.push_back({ ".", make_bf16_enc() });
        RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 7);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        assert(rad_fake::count_op(b, "logits_gemm_k128_scale_add_topk") == 0);

        auto dec = rad_fake::kit(b, { 1 }, {});
        for (size_t i = 0; i < dec->pos.size(); ++i) dec->pos[i] = 16;
        auto d_ctx = rad_fake::context_pass(b, *dec);
        auto d_qry = rad_fake::query_pass(b, 1, 7, 7);
        std::vector<int32_t> anchors = { 0 };
        d_qry->b.anchor_rows = anchors.data();
        auto v = rad_fake::run_passes(b, hyv4flash::step, { d_ctx.get(), d_qry.get() }, 0, 1);
        CHECK_PASSES(b, v);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[1]), KTQI_OP_NT) == 7);
    }
}

void test_engram_option_placement() {
    std::printf("[TEST] -o engram-placement=ram|vram build option (meta->options and kv fallback)...\n");
    ScopedEnv clear_env("RADIANCE_KTQ_EBLOCK_PLACEMENT", nullptr);

    /* Exported option metadata includes "engram-placement". */
    assert(hyv4flash::kPluginOptionsCount >= 1);
    assert(std::strcmp(hyv4flash::kPluginOptions[0].key, "engram-placement") == 0);

    auto run_opt = [](const char* opt_key, const char* opt_val, bool use_kv,
                      int want_dom, const char* want_site) {
        Hy4Meta hm;
        hm.build(true, false, false);
        hm.set("engram_n_embed_per_ngram", "96");
        if (use_kv && opt_key && opt_val) hm.set(opt_key, opt_val);
        RadModelMeta* meta = hm.refresh();
        RadParam opt_p{};
        if (!use_kv && opt_key && opt_val) {
            opt_p = RAD_STR(opt_key, opt_val);
            meta->options = &opt_p;
            meta->n_options = 1;
        }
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
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        for (const auto& bf : b.bufs) {
            if (bf.name == "eg.ids" || bf.name == "eg.rows")
                assert(bf.d.domain == want_dom);
        }
        bool checked = false;
        for (const auto& op : b.ops) {
            if (op.op != "embed_lookup_eblock") continue;
            checked = true;
            if (want_site) assert(rad_fake::pstr(&op, "site") == want_site);
            else           assert(rad_fake::param(&op, "site") == nullptr);
        }
        assert(checked);
        auto dec = rad_fake::kit(b, { 1 }, {});
        auto v = rad_fake::run_passes(b, hyv4flash::step, { dec.get() });
        CHECK_PASSES(b, v);
    };

    run_opt(nullptr, nullptr, false, RAD_DOMAIN_HOST, nullptr);
    run_opt("engram-placement", "ram", false, RAD_DOMAIN_DEVICE, "ram");
    run_opt(RAD_OPTION_PARAM_PREFIX "engram-placement", "vram", false, RAD_DOMAIN_DEVICE, "vram");
    run_opt("engram-placement", "ram", true, RAD_DOMAIN_DEVICE, "ram");
}

void test_hy4_rework_ktq_features() {
    std::printf("[TEST] xp_next, moe_ktq_down_gather, R16 TP2 span head, padded head + DFly2.1, KtqAq sites, Wave-3 prefetch, kernel_opts...\n");

    /* 1. xp_next + moe_ktq_down_gather + kernel_opts int8_verify + Wave-3 cub prefetch + KtqAq(sigmoid_mul) on attn.out. */
    {
        ScopedEnv plain1("KTQI_PLAIN_DEC", "1");
        ScopedEnv no_kb("RADIANCE_KTQ_PREFETCH_KB", nullptr);
        ScopedEnv no_mad("RADIANCE_KTQ_PREFETCH_MAD", nullptr);

        Hy4Meta hm;
        hm.build(false, false, false);
        hm.m.n_vocab = 120832;
        hm.set("ktq.act.*", "a8g128");
        hm.set("ktq.act.output.weight", "f16");
        RadModelMeta* meta = hm.refresh();

        RadBuilder b{};
        b.kv_block = 4;
        /* Mix cub (m=80, K5.0 <= 5.1 -> int8_verify=1) attn.output + mad (m=80) MoE. */
        RadEncoding cub80{}, mad80{}, head96{};
        assert(ktqi_encoding_make(80, KTQI_CB_CUB, 0, 512, 512, &cub80) == RAD_OK);
        assert(ktqi_encoding_make(80, KTQI_CB_MAD, 0, 512, 512, &mad80) == RAD_OK);
        assert(ktqi_encoding_make(96, KTQI_CB_CUB, 0, 120832, 512, &head96) == RAD_OK);
        RadEncoding exl_gu{}, exl_dn{};
        assert(ktqi_encoding_make(80, KTQI_CB_MAD, 1, 1024, 512, &exl_gu) == RAD_OK);
        assert(ktqi_encoding_make(80, KTQI_CB_MAD, 0, 512, 512, &exl_dn) == RAD_OK);
        b.encs.push_back({ ".attn_output.", mad80 });
        b.encs.push_back({ ".attn_q_a.", cub80 });
        b.encs.push_back({ "ffn_gate_up_exps.", exl_gu });
        b.encs.push_back({ "ffn_down_exps.", exl_dn });
        b.encs.push_back({ "output.weight", head96 });
        b.encs.push_back({ ".", make_bf16_enc() });

        RadBuildCtx ctx = rad_fake::build_ctx(0, 2);
        ctx.max_tok = 128;
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        const auto& mdl = *hyv4flash::models[rad_build_slot(&ctx)];

        /* xp_next chain across MoE layers 1 -> 2 -> 3. */
        assert(mdl.layers[0].ffn.moe.xp_next == nullptr);
        assert(mdl.layers[1].ffn.moe.xp_next == &mdl.layers[2].ffn.moe);
        assert(mdl.layers[2].ffn.moe.xp_next == &mdl.layers[3].ffn.moe);
        assert(mdl.layers[3].ffn.moe.xp_next == nullptr);

        /* moe_ktq_down_gather declared for routed KTQ MoE layers (layers 1..3). */
        assert(rad_fake::count_op(b, "moe_ktq_down_gather") == 3);

        /* KtqAq("sigmoid_mul") on attn.out + int8_verify == 1 from hyv4flash_ktq survey (K5.0). */
        bool saw_sigmul = false, saw_int8_v1 = false;
        for (const auto& op : b.ops) {
            if (op.op == KTQI_OP_ACTQ && rad_fake::pstr(&op, "pre") == "sigmoid_mul")
                saw_sigmul = true;
            if (op.op == KTQI_OP_NT && rad_fake::pint(&op, "int8_verify") == 1)
                saw_int8_v1 = true;
        }
        assert(saw_sigmul && saw_int8_v1);

        /* Wave-3 prefetch: l+1 q_a is cub (allowed at KTQI_PLAIN_DEC=1), head is cub (allowed). */
        assert(rad_fake::count_op(b, "prefetch") > 0);

        /* Prefill T=80 >= 65 uses moe_ktq_down_gather and sigmoid_mul KtqAq (skips gate_mul). */
        auto pf = rad_fake::kit(b, {}, { 80 }, 0);
        auto v_pf = rad_fake::run_passes(b, hyv4flash::step, { pf.get() }, 0, 2);
        CHECK_PASSES(b, v_pf);
        const auto pf_ops = rad_fake::issued_ops(b, *v_pf[0]);
        assert(rad_fake::count_issued(pf_ops, "moe_ktq_down_gather") == 3);
        assert(rad_fake::count_issued(pf_ops, "gate_mul") == 0);
    }

    /* 2. Wave-3 skips nontemporal mad prefetch by default; RADIANCE_KTQ_PREFETCH_MAD=1 enables; KB=0 disables. */
    {
        ScopedEnv plain1("KTQI_PLAIN_DEC", "1");
        Hy4Meta hm;
        hm.build(false, false, false);
        hm.m.n_vocab = 256;
        RadModelMeta* meta = hm.refresh();
        RadEncoding mad80{}, mad_gu0{};
        assert(ktqi_encoding_make(80, KTQI_CB_MAD, 0, 512, 512, &mad80) == RAD_OK);
        assert(ktqi_encoding_make(80, KTQI_CB_MAD, 1, 1024, 512, &mad_gu0) == RAD_OK);
        RadEncoding mad_h{};
        assert(ktqi_encoding_make(80, KTQI_CB_MAD, 0, 256, 512, &mad_h) == RAD_OK);

        auto build_mad = [&](int want_min) {
            RadBuilder b{};
            b.kv_block = 4;
            b.encs.push_back({ "attn_output.weight", make_bf16_enc() });
            b.encs.push_back({ "output.weight", mad_h });
            b.encs.push_back({ "blk.0.ffn_gate_up.weight", mad_gu0 });
            b.encs.push_back({ ".ffn_latent_in.", mad80 });
            b.encs.push_back({ ".attn_q_a.", mad80 });
            b.encs.push_back({ ".", make_bf16_enc() });
            RadBuildCtx ctx = rad_fake::build_ctx(0, 2);
            assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
            assert(rad_fake::count_op(b, "prefetch") >= want_min);
            if (want_min == 0) assert(rad_fake::count_op(b, "prefetch") == 0);
        };
        {
            ScopedEnv m_off("RADIANCE_KTQ_PREFETCH_MAD", nullptr);
            ScopedEnv kb_def("RADIANCE_KTQ_PREFETCH_KB", nullptr);
            build_mad(0);
        }
        {
            ScopedEnv m_on("RADIANCE_KTQ_PREFETCH_MAD", "1");
            ScopedEnv kb_def("RADIANCE_KTQ_PREFETCH_KB", nullptr);
            build_mad(1);
        }
        {
            ScopedEnv m_on("RADIANCE_KTQ_PREFETCH_MAD", "1");
            ScopedEnv kb0("RADIANCE_KTQ_PREFETCH_KB", "0");
            build_mad(0);
        }
    }

    /* 3. Replicated R16 ktqi output.weight at TP2 uses decl_ktq_proj_span + all_gather + pass_key bit 16. */
    {
        Hy4Meta hm;
        hm.build(false, false, false);
        hm.m.n_vocab = 2048;
        hm.set("ktq.act.output.weight", "f16");
        RadModelMeta* meta = hm.refresh();
        RadEncoding head_r16{};
        assert(ktqi_encoding_make_r16(96, KTQI_CB_CUB, 0, 2048, 512, &head_r16) == RAD_OK);

        for (int rank : { 0, 1 }) {
            RadBuilder b{};
            b.kv_block = 4;
            b.encs.push_back({ "attn_output.weight", make_bf16_enc() });
            b.encs.push_back({ "output.weight", head_r16 });
            b.encs.push_back({ ".", make_bf16_enc() });
            RadBuildCtx ctx = rad_fake::build_ctx(rank, 2);
            assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
            const auto& mdl = *hyv4flash::models[rad_build_slot(&ctx)];
            assert(mdl.wt_head.replicated && mdl.op_head_span != 0 && mdl.op_head_gather != 0 &&
                   mdl.logits_span != 0);

            auto dec_all = rad_fake::kit(b, { 1, 1 }, {});
            auto dec_one = rad_fake::kit(b, { 1, 1 }, {});
            dec_one->b.n_out = 1;
            auto v_all = rad_fake::run_passes(b, hyv4flash::step, { dec_all.get() }, rank, 2);
            auto v_one = rad_fake::run_passes(b, hyv4flash::step, { dec_one.get() }, rank, 2);
            CHECK_PASSES(b, v_all);
            CHECK_PASSES(b, v_one);
            assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v_all[0]), "gather_rows") == 0);
            assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v_one[0]), "gather_rows") == 1);
            assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v_all[0]), "all_gather") >= 1);

            RadCtx rc{};
            rc.b = &b;
            rc.rank = rank;
            rc.world = 2;
            rc.slot_base = ctx.slot_base;
            assert((hyv4flash::pass_key(&rc, &dec_all->b, nullptr) & 16u) != 0);
        }
    }

    /* 4. Padded ktq.head_pad_rows (300 -> 384) with DFly2.1 served + {c_g, c_u} shared RAD_BUF_PERSIST KtqAq. */
    {
        Hy4Meta hm;
        hm.build(false, true, false);
        hm.m.n_vocab = 300;
        hm.set("ktq.head_pad", "1");
        hm.set("ktq.act.*", "a8g128");
        hm.set("ktq.act.output.weight", "f16");
        hm.set("dfly_block_size", "8");
        hm.set("dfly_sample_from_anchor", "1");
        hm.set("dfly_rms_norm_eps", "1e-5");
        hm.set("dfly_mtp_fusion", "fuse012");
        hm.set("dfly_use_mtp_fuse012", "1");
        hm.set("dfly_enable_hidden_correction", "0");
        hm.set("dfly_enable_logit_correction", "1");
        hm.set("dfly_logit_correction_rank", "128");
        hm.set("dfly_logit_correction_intermediate_size", "512");
        hm.set("dfly_logit_correction_num_slots", "7");
        hm.set("dfly_enable_confidence_head", "1");
        hm.set("dfly_confidence_head_with_lc", "1");
        hm.set("dfly_intermediate_size", "1536");
        hm.set("dfly_mlp_type", "dense");
        hm.set("dfly_attn_causal", "1");
        hm.set("dfly_enable_ihc", "0");
        hm.set("dfly_has_own_lm_head", "0");
        RadModelMeta* meta = hm.refresh();

        RadBuilder b{};
        b.kv_block = 4;
        RadEncoding head_pad{}, mad_gu{}, mad_dn{};
        assert(ktqi_encoding_make(96, KTQI_CB_CUB, 0, 384, 512, &head_pad) == RAD_OK);
        assert(ktqi_encoding_make(80, KTQI_CB_MAD, 0, 512, 1024, &mad_gu) == RAD_OK);
        assert(ktqi_encoding_make(80, KTQI_CB_MAD, 0, 128, 512, &mad_dn) == RAD_OK);
        b.encs.push_back({ "dfly.correct_gate.weight", mad_gu });
        b.encs.push_back({ "dfly.correct_up.weight", mad_gu });
        b.encs.push_back({ "dfly.correct_down.weight", mad_dn });
        b.encs.push_back({ "dfly.correct_out.weight", make_bf16_enc() });
        b.encs.push_back({ "attn_output.weight", make_bf16_enc() });
        b.encs.push_back({ "output.weight", head_pad });
        b.encs.push_back({ ".", make_bf16_enc() });

        RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 7);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        assert(b.drafter.kind == RAD_DRAFT_BLOCK && b.drafter_name == "dfly2.1");

        const RecBuf* dp = rad_fake::find_b(b, "dfly.logits_pad");
        const RecBuf* cka = rad_fake::find_b(b, "dfly.chain_ktqi_aq");
        assert(dp && dp->d.shape[1] == 384);
        assert(cka && cka->d.kind == RAD_BUF_PERSIST);

        auto dec = rad_fake::kit(b, { 1 }, {});
        for (size_t i = 0; i < dec->pos.size(); ++i) dec->pos[i] = 16;
        auto d_ctx = rad_fake::context_pass(b, *dec);
        auto d_qry = rad_fake::query_pass(b, 1, 7, 7);
        std::vector<int32_t> anchors = { 0 };
        d_qry->b.anchor_rows = anchors.data();
        auto v = rad_fake::run_passes(b, hyv4flash::step, { d_ctx.get(), d_qry.get() }, 0, 1);
        CHECK_PASSES(b, v);
    }
}

void test_prefill_fold_qrope_and_optional_ops() {
    std::printf("[TEST] Prefill fold_qrope (L8) and rad_decl_op_optional rollback...\n");
    Hy4Meta hm;
    RadModelMeta* meta = hm.build(true, true, false);
    {
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 5);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);

        /* Both stable=1 and stable=0 mla_attn_*_sink ops declare rope_mode. */
        for (const char* opname : { "mla_attn_paged_sink", "mla_attn_sel_sink" }) {
            for (int nth = 0;; ++nth) {
                const RecOp* ro = rad_fake::find_op(b, opname, nth);
                if (!ro) break;
                assert(rad_fake::param(ro, "rope_mode") != nullptr);
            }
        }

        /* Selecting prefill: op_sel_pf receives non-null rpos1 (folded query RoPE). */
        auto pf = rad_fake::kit(b, {}, { 16 }, 32);
        auto v = rad_fake::run_passes(b, hyv4flash::step, { pf.get() });
        CHECK_PASSES(b, v);
        const rad_fake::RecIssue* sel_is = rad_fake::issue_of(b, *v[0], "mla_attn_sel_sink", 0);
        assert(sel_is && sel_is->opd.size() == 8 && sel_is->opd[7].kind == RAD_OPK_RAW);
    }

    /* Optional fusion refusals leave optional=true on every declined op. */
    {
        RadBuilder b{};
        b.kv_block = 4;
        for (const char* opt : { "mla_row_norm_rope_store", "mla_expand_gate",
                                 "engram_gate_ihc_attn", "qsa_norm_work_pool_tail",
                                 "qsa_work_pool_tail", "q_split_rope", "silu_mul_split",
                                 "cast_row_topk", "add_rmsnorm", "rmsnorm_ihc_junction" }) {
            b.refuse.insert(opt);
        }
        add_bf16_experts(b);
        RadBuildCtx ctx = rad_fake::spec_ctx(0, 1, 5);
        assert(hyv4flash::declare(&b, meta, &ctx) == RAD_OK);
        for (const RecOp& o : b.ops) {
            if (!o.resolved) assert(o.optional);
        }
        auto dec = rad_fake::kit(b, { 1 }, {});
        auto pf = rad_fake::kit(b, {}, { 8 }, 0);
        CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { dec.get() }));
        CHECK_PASSES(b, rad_fake::run_passes(b, hyv4flash::step, { pf.get() }));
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
    test_cub_fp8g128_trunk_moe_sharded_head_tp1_tp2_tp4();
    test_cub_dfly21_and_dfly2_ktqi_head_rerank();
    test_probe_ar_slots_bounded_and_kv_fp8();
    test_tail_layout_prefill_compaction();
    test_tp4_junction_rows_128();
    test_tp4_dsa_row_shard();
    test_dfly21_fusions_and_fallbacks();
    test_engram_option_placement();
    test_hy4_rework_ktq_features();
    test_prefill_fold_qrope_and_optional_ops();
    assert(radtest::failures().load() == 0);
    std::printf("hyv4flash_test: all checks passed\n");
    return 0;
}
