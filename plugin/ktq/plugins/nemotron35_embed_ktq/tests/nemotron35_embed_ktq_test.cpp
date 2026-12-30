// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* nemotron35_embed_ktq_test.cpp -- host unit tests for nemotron35_embed_ktq (Nemotron-3.5-Embed/Rerank KTQ). */
#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include "ktqi_encoding.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct V3Spec {
    int m = 96; /* 6.0 bpw (96/16) */
    int cb = KTQI_CB_MAD;
    int stacked = 0;
    int64_t rows = 0, cols = 0;
    int i8 = 0;
};

std::unordered_map<std::string, V3Spec> g_v3;
bool g_force_tok_ktqi = false;
bool g_force_score_ktqi = false;

int fake_weight_encoding(RadBuilder* b, const char* source, RadEncoding* out,
                         int64_t* shape, uint32_t* rank) {
    (void)b;
    if (!source || !out) return RAD_E_INVAL;
    auto it = g_v3.find(source);
    if (it != g_v3.end()) {
        const V3Spec& s = it->second;
        if (shape) {
            shape[0] = s.rows;
            shape[1] = s.cols;
        }
        if (rank) *rank = 2;
        if (s.i8) {
            rad_enc_clear(out);
            rad_enc_copy_str(out->scheme, "affine");
            rad_enc_copy_str(out->transform, "fwht128");
            rad_enc_add_plane(out, "codes", RAD_I8, 1, 1);
            rad_enc_add_plane(out, "scale", RAD_BF16, 1, 128);
            return RAD_OK;
        }
        return ktqi_encoding_make(s.m, s.cb, s.stacked, s.rows, s.cols, out);
    }
    if (g_force_tok_ktqi && std::strcmp(source, "token_embd.weight") == 0) {
        if (shape) { shape[0] = 256; shape[1] = 256; }
        if (rank) *rank = 2;
        return ktqi_encoding_make(64, KTQI_CB_MAD, 0, 256, 256, out);
    }
    if (g_force_score_ktqi && std::strcmp(source, "score.weight") == 0) {
        if (shape) { shape[0] = 128; shape[1] = 256; }
        if (rank) *rank = 2;
        return ktqi_encoding_make(64, KTQI_CB_MAD, 0, 128, 256, out);
    }
    *out = rad_enc_plain(RAD_BF16);
    return RAD_OK;
}

}  /* namespace */

#define rad_weight_encoding fake_weight_encoding
#include "../nemotron35_embed_ktq.cpp"
#undef rad_weight_encoding

namespace {

struct MetaBuild {
    RadModelMeta m{};
    std::vector<std::string> keys, vals;
    std::vector<const char*> kp, vp;

    void kv(const std::string& k, const std::string& v) {
        keys.push_back(k);
        vals.push_back(v);
    }

    RadModelMeta* finish(int n_layer, bool rerank, bool vision, int64_t E = 256, int64_t F = 512,
                         int64_t H = 4, int64_t HKV = 2, int64_t HD = 64) {
        m = RadModelMeta{};
        m.arch_id = "mistral3";
        m.quant = "ktq";
        m.n_layers = n_layer;
        m.n_embd = E;
        m.n_ff = F;
        m.n_head = H;
        m.n_head_kv = HKV;
        m.head_dim = HD;
        m.n_vocab = 1024;
        m.n_ctx_train = 32768;
        m.rms_eps = 1e-5;
        m.rope_theta = 1000000.0;

        kv("model_type", "mistral3");
        kv("text_config.model_type", "ministral3");
        kv("is_causal", "false");
        kv("text_config.is_causal", "false");
        kv("text_config.hidden_act", "silu");
        kv("text_config.rope_parameters.rope_type", "yarn");
        kv("text_config.rope_parameters.factor", "1.0");
        kv("text_config.rope_parameters.mscale", "1.0");
        kv("text_config.rope_parameters.mscale_all_dim", "1.0");
        kv("text_config.rope_parameters.llama_4_scaling_beta", "0.1");
        kv("text_config.rope_parameters.original_max_position_embeddings", "16384");
        if (rerank) {
            kv("architectures", "Mistral3ForSequenceClassification");
            kv("pooling", "avg");
            kv("text_config.pooling", "avg");
        } else {
            kv("architectures", "Mistral3Model");
        }
        if (vision) {
            kv("vision_config.model_type", "pixtral");
            kv("vision_config.hidden_act", "silu");
            kv("projector_hidden_act", "gelu");
            kv("multimodal_projector_bias", "false");
            kv("vision_feature_layer", "-1");
            kv("vision_config.rope_parameters.rope_type", "default");
            kv("vision_config.rope_parameters.rope_theta", "10000.0");
            kv("vision_config.hidden_size", "128");
            kv("vision_config.num_attention_heads", "4");
            kv("vision_config.intermediate_size", "256");
            kv("vision_config.num_hidden_layers", "1");
            kv("vision_config.patch_size", "14");
            kv("vision_config.num_channels", "3");
            kv("vision_config.image_size", "56");
            kv("spatial_merge_size", "2");
        }
        rebuild_ptrs();
        return &m;
    }

    void rebuild_ptrs() {
        kp.clear();
        vp.clear();
        for (size_t i = 0; i < keys.size(); ++i) {
            kp.push_back(keys[i].c_str());
            vp.push_back(vals[i].c_str());
        }
        m.n_kv = (int)keys.size();
        m.kv_key = kp.data();
        m.kv_val = vp.data();
    }
};

void register_ktq_trunk(int n_layer, int m_rate, int64_t E = 256, int64_t F = 512,
                        int64_t Q = 256, int64_t K = 128) {
    g_v3.clear();
    for (int l = 0; l < n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        g_v3[p + "attn_q.weight"] = {m_rate, KTQI_CB_MAD, 0, Q, E};
        g_v3[p + "attn_k.weight"] = {m_rate, KTQI_CB_MAD, 0, K, E};
        g_v3[p + "attn_v.weight"] = {m_rate, KTQI_CB_MAD, 0, K, E};
        g_v3[p + "attn_o.weight"] = {m_rate, KTQI_CB_MAD, 0, E, Q};
        g_v3[p + "ffn_gate_up.weight"] = {m_rate, KTQI_CB_MAD, 1, 2 * F, E};
        g_v3[p + "ffn_down.weight"] = {m_rate, KTQI_CB_MAD, 0, E, F};
    }
}

void stamp_a8g128(MetaBuild& mb, int n_layer) {
    for (int l = 0; l < n_layer; ++l) {
        for (const char* w : {"attn_q", "attn_k", "attn_v", "attn_o", "ffn_gate_up", "ffn_down"}) {
            mb.kv("ktq.act.blk." + std::to_string(l) + "." + w + ".weight", "a8g128");
        }
    }
    mb.rebuild_ptrs();
}

RadBuildCtx make_ctx(int max_tok = 256, int max_ctx = 4096, int max_seqs = 4,
                     int max_enc_patches = 0) {
    RadBuildCtx c{};
    c.rank = 0;
    c.world_size = 1;
    c.max_tok = max_tok;
    c.max_ctx = max_ctx;
    c.max_seqs = max_seqs;
    c.max_enc_patches = max_enc_patches;
    return c;
}

int count_issued(const RadBuilder& b, const RadCtx* c, const char* op_name) {
    int n = 0;
    for (const auto& is : c->issues) {
        const RecOp* o = b.op_of(is.op);
        if (o && o->op == op_name) ++n;
    }
    return n;
}

const RecIssue* find_issued_op(const RadCtx& c, rad_op op, int nth = 0) {
    for (const auto& is : c.issues) {
        if (is.op == op && nth-- == 0) return &is;
    }
    return nullptr;
}

void run_text_prefill(RadBuilder& b, int T, int n_mm = 0) {
    std::vector<int32_t> tok((size_t)T, 1);
    std::vector<int32_t> pos((size_t)T);
    for (int i = 0; i < T; ++i) pos[(size_t)i] = i;
    std::vector<int32_t> cu = {0, T};
    std::vector<int32_t> mm_rows((size_t)n_mm);
    for (int i = 0; i < n_mm; ++i) mm_rows[(size_t)i] = i + 1;
    std::vector<uint16_t> mm_embd((size_t)n_mm * 256, 0);

    RadBatch bt{};
    bt.phase = RAD_PHASE_PREFILL;
    bt.n_tok = T;
    bt.n_seq = 1;
    bt.max_q_len = T;
    bt.token_ids = tok.data();
    bt.positions = pos.data();
    bt.cu_seqlens = cu.data();
    if (n_mm > 0) {
        bt.n_mm_rows = n_mm;
        bt.mm_rows = mm_rows.data();
        bt.mm_embd = mm_embd.data();
    }

    RadCtx ctx{};
    ctx.b = &b;
    ctx.rank = 0;
    ctx.world = 1;
    ctx.batch = &bt;
    nemotron35_embed_ktq::step(&ctx, &bt);
    assert(ctx.step_fail.empty());
    assert(report_lint(lint_step(b, {&ctx})) == 0);
}

void test_embed_ktq_f16_and_a8g128() {
    /* 1. m96 (6.0 bpw) explicit f16 activations (RADIANCE_KTQ_PREFILL=off): no AQ buffer declared. */
    {
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        register_ktq_trunk(2, 96);
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(2, /*rerank=*/false, /*vision=*/false);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(256, 4096, 4, 0);
        assert(nemotron35_embed_ktq::declare(&b, meta, &ctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        const auto& m = nemotron35_embed_ktq::g_model[0];
        assert(!m.rerank && !m.vision.on);
        assert(m.ffn_rows == 256);
        assert(m.aq_buf.buf == 0 && m.aq_buf.buf_f16 != 0 && m.aq_buf.rows_f16 == 256);
        assert(count_op(b, "attn_dense") == 2 && count_op(b, "embed_attn") == 0);
        assert(find_b(b, "q") == nullptr && find_b(b, "k") == nullptr && find_b(b, "v") == nullptr);
        assert(m.cast != 0 && m.head == 0);
        for (int l = 0; l < 2; ++l) {
            assert(m.layers[(size_t)l].wt_q.is_ktqi);
            assert(m.layers[(size_t)l].wt_gate_up.is_ktqi && m.layers[(size_t)l].wt_gate_up.w_suh1 != 0);
            assert(m.layers[(size_t)l].aq_qkv.op == 0 && m.layers[(size_t)l].aq_down.op == 0);
        }
        run_text_prefill(b, 32);
    }

    /* 2. m96 (6.0 bpw > 5.1) + a8g128: int8_verify=0 -> AQ fires at T=200 (>=129), skipped at T=32. */
    {
        register_ktq_trunk(2, 96);
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(2, /*rerank=*/false, /*vision=*/false);
        stamp_a8g128(mb, 2);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(256, 4096, 4, 0);
        assert(nemotron35_embed_ktq::declare(&b, meta, &ctx) == RAD_OK);
        const auto& m = nemotron35_embed_ktq::g_model[0];
        assert(m.aq_buf.buf != 0 && m.aq_buf.buf_f16 != 0);
        assert(m.aq_buf.rows_f16 == KTQI_AQ_MIN_ROWS - 1);
        assert(m.layers[0].aq_qkv.op != 0 && m.layers[0].aq_o.op != 0 &&
               m.layers[0].aq_gu.op != 0 && m.layers[0].aq_down.op != 0);
        assert(m.layers[0].aq_qkv.min_rows == KTQI_AQ_MIN_ROWS);

        /* T=32: below 129, int8 AQ stays inactive while form="f16" fuses silu_mul on ffn_down +
         * KtqNtPrep shares f16 rotation across {q, k, v} and gate_up. */
        {
            std::vector<int32_t> tok(32, 1), pos(32), cu = {0, 32};
            for (int i = 0; i < 32; ++i) pos[(size_t)i] = i;
            RadBatch bt{};
            bt.phase = RAD_PHASE_PREFILL; bt.n_tok = 32; bt.n_seq = 1; bt.max_q_len = 32;
            bt.token_ids = tok.data(); bt.positions = pos.data(); bt.cu_seqlens = cu.data();
            RadCtx rc{}; rc.b = &b; rc.world = 1; rc.batch = &bt;
            nemotron35_embed_ktq::step(&rc, &bt);
            assert(rc.step_fail.empty() && report_lint(lint_step(b, {&rc})) == 0);
            assert(count_issued(b, &rc, "attn_dense") == 2);
            assert(count_issued(b, &rc, "ktqi_actq") == 2);
            assert(count_issued(b, &rc, "ktqi_nt_prep") == 4);
            assert(count_issued(b, &rc, "silu") == 0);
            assert(count_issued(b, &rc, "ktqi_dense") == 12);
        }
        /* T=200: >= 129, AQ active -> 8 ktqi_actq (4 sites x 2 layers), 0 separate silu/mul. */
        {
            std::vector<int32_t> tok(200, 1), pos(200), cu = {0, 200};
            for (int i = 0; i < 200; ++i) pos[(size_t)i] = i;
            RadBatch bt{};
            bt.phase = RAD_PHASE_PREFILL; bt.n_tok = 200; bt.n_seq = 1; bt.max_q_len = 200;
            bt.token_ids = tok.data(); bt.positions = pos.data(); bt.cu_seqlens = cu.data();
            RadCtx rc{}; rc.b = &b; rc.world = 1; rc.batch = &bt;
            nemotron35_embed_ktq::step(&rc, &bt);
            assert(rc.step_fail.empty() && report_lint(lint_step(b, {&rc})) == 0);
            assert(count_issued(b, &rc, "ktqi_actq") == 8);
            assert(count_issued(b, &rc, "silu") == 0);
            assert(count_issued(b, &rc, "ktqi_dense") == 12);
        }
    }

    /* 3. m64 (4.0 bpw <= 5.1) + a8g128: int8_verify=1 -> AQ fires at T=32. */
    {
        register_ktq_trunk(1, 64);
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(1, /*rerank=*/false, /*vision=*/false);
        stamp_a8g128(mb, 1);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(256, 4096, 4, 0);
        assert(nemotron35_embed_ktq::declare(&b, meta, &ctx) == RAD_OK);
        assert(nemotron35_embed_ktq::g_model[0].layers[0].aq_qkv.min_rows == KTQI_AQ_I8V_MIN_ROWS);
        assert(nemotron35_embed_ktq::g_model[0].aq_buf.rows_f16 == KTQI_AQ_I8V_MIN_ROWS - 1);

        std::vector<int32_t> tok(32, 1), pos(32), cu = {0, 32};
        for (int i = 0; i < 32; ++i) pos[(size_t)i] = i;
        RadBatch bt{};
        bt.phase = RAD_PHASE_PREFILL; bt.n_tok = 32; bt.n_seq = 1; bt.max_q_len = 32;
        bt.token_ids = tok.data(); bt.positions = pos.data(); bt.cu_seqlens = cu.data();
        RadCtx rc{}; rc.b = &b; rc.world = 1; rc.batch = &bt;
        nemotron35_embed_ktq::step(&rc, &bt);
        assert(rc.step_fail.empty() && report_lint(lint_step(b, {&rc})) == 0);
        assert(count_issued(b, &rc, "ktqi_actq") == 4);
    }

    /* 4. CUB + fp8g128: KtqNtPrep ({q,k,v} + gate_up) & KtqAq(form="f16", pre="silu_mul") fire at T<=128,
     * step aside for FP8 two-pass prefill at T>=129, and direct qkv packing eliminates cast copies. */
    {
        g_v3.clear();
        for (int l = 0; l < 2; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            g_v3[p + "attn_q.weight"]      = {96, KTQI_CB_CUB, 0, 256, 256};
            g_v3[p + "attn_k.weight"]      = {96, KTQI_CB_CUB, 0, 128, 256};
            g_v3[p + "attn_v.weight"]      = {96, KTQI_CB_CUB, 0, 128, 256};
            g_v3[p + "attn_o.weight"]      = {96, KTQI_CB_CUB, 0, 256, 256};
            g_v3[p + "ffn_gate_up.weight"] = {88, KTQI_CB_CUB, 1, 1024, 256};
            g_v3[p + "ffn_down.weight"]    = {88, KTQI_CB_CUB, 0, 256, 512};
        }
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(2, /*rerank=*/false, /*vision=*/false);
        mb.kv("ktq.act.*", "fp8g128");
        mb.rebuild_ptrs();
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(256, 4096, 4, 0);
        assert(nemotron35_embed_ktq::declare(&b, meta, &ctx) == RAD_OK);
        const auto& m = nemotron35_embed_ktq::g_model[0];
        assert(std::strcmp(m.layers[0].wt_q.act, "fp8g128") == 0);
        assert(m.aq_buf.rows_f16 == KTQI_FP8_MIN_ROWS - 1);
        assert(find_b(b, "q") == nullptr && find_b(b, "k") == nullptr && find_b(b, "v") == nullptr);
        assert(m.layers[0].prep_qkv.op != 0 && m.layers[0].prep_qkv.max_rows == 128);
        assert(m.layers[0].prep_gu.op != 0 && m.layers[0].prep_gu.max_rows == 128);
        assert(m.layers[0].aq_down.op_f16 != 0 && m.layers[0].aq_down.f16_max_rows == 128);
        assert(m.layers[0].op_pack_q == 0 && m.layers[0].op_pack_k == 0);

        for (int T : {64, 200}) {
            std::vector<int32_t> tok((size_t)T, 1), pos((size_t)T), cu = {0, T};
            for (int i = 0; i < T; ++i) pos[(size_t)i] = i;
            RadBatch bt{};
            bt.phase = RAD_PHASE_PREFILL; bt.n_tok = T; bt.n_seq = 1; bt.max_q_len = T;
            bt.token_ids = tok.data(); bt.positions = pos.data(); bt.cu_seqlens = cu.data();
            RadCtx rc{}; rc.b = &b; rc.world = 1; rc.batch = &bt;
            nemotron35_embed_ktq::step(&rc, &bt);
            assert(rc.step_fail.empty() && report_lint(lint_step(b, {&rc})) == 0);
            assert(count_issued(b, &rc, "ktqi_nt_prep") == (T <= 128 ? 4 : 0));
            assert(count_issued(b, &rc, "ktqi_actq") == (T <= 128 ? 2 : 0));
            assert(count_issued(b, &rc, "silu") == (T <= 128 ? 0 : 2));
            assert(count_issued(b, &rc, "ktqi_dense") == 12);
        }
    }
}

void test_rerank_and_pixtral_vision() {
    /* Rerank + Pixtral vision tower enabled. */
    register_ktq_trunk(2, 96);
    MetaBuild mb;
    RadModelMeta* meta = mb.finish(2, /*rerank=*/true, /*vision=*/true);
    stamp_a8g128(mb, 2);
    RadBuilder b{};
    RadBuildCtx ctx = make_ctx(256, 4096, 4, /*max_enc_patches=*/16);
    assert(nemotron35_embed_ktq::declare(&b, meta, &ctx) == RAD_OK);
    const auto& m = nemotron35_embed_ktq::g_model[0];
    assert(m.rerank && m.vision.on);
    assert(count_op(b, "attn_dense") == 3 && count_op(b, "embed_attn") == 0);
    assert(m.head != 0 && m.cast == 0 && m.score != 0 && m.inject != 0);

    /* Verify encoder step passes cleanly (one 4x4 patch grid = 16 patches -> 4 merged tokens). */
    std::vector<uint16_t> pix(16 * 3 * 14 * 14, 0);
    std::vector<int32_t> coord(4 * 16, 0);
    std::vector<int32_t> enc_cu = {0, 16};
    std::vector<int32_t> seg_h = {4}, seg_w = {4};
    RadBatch eb{};
    eb.enc = RAD_MM_IMAGE;
    eb.enc_n_patch = 16;
    eb.enc_n_seg = 1;
    eb.enc_max_seg = 16;
    eb.enc_pixels = pix.data();
    eb.enc_coord = coord.data();
    eb.enc_cu = enc_cu.data();
    eb.enc_seg_h = seg_h.data();
    eb.enc_seg_w = seg_w.data();
    RadCtx ec{}; ec.b = &b; ec.world = 1; ec.batch = &eb;
    nemotron35_embed_ktq::step(&ec, &eb);
    assert(ec.step_fail.empty() && report_lint(lint_step(b, {&ec})) == 0);

    /* Verify multimodal text step with 4 injected image rows passes cleanly. */
    run_text_prefill(b, 32, /*n_mm=*/4);

    /* shape_probe succeeds without declaring encoder. */
    RadBuilder bp{};
    RadBuildCtx cp = make_ctx(256, 4096, 4, 16);
    cp.shape_probe = 1;
    assert(nemotron35_embed_ktq::declare(&bp, meta, &cp) == RAD_OK);
}

void test_guards() {
    register_ktq_trunk(1, 96);
    MetaBuild mb;
    RadModelMeta* meta = mb.finish(1, /*rerank=*/true, /*vision=*/false);

    /* TP > 1 refused. */
    {
        RadBuilder b{};
        RadBuildCtx c = make_ctx();
        c.world_size = 2;
        assert(nemotron35_embed_ktq::declare(&b, meta, &c) == RAD_E_UNSUPPORTED);
    }
    /* Drafting refused. */
    {
        RadBuilder b{};
        RadBuildCtx c = make_ctx();
        c.max_spec = 3;
        assert(nemotron35_embed_ktq::declare(&b, meta, &c) == RAD_E_UNSUPPORTED);
    }
    /* Audio refused. */
    {
        RadBuilder b{};
        RadBuildCtx c = make_ctx();
        c.max_audio_frames = 16;
        assert(nemotron35_embed_ktq::declare(&b, meta, &c) == RAD_E_UNSUPPORTED);
    }
    /* max_ctx > 32768 refused. */
    {
        RadBuilder b{};
        RadBuildCtx c = make_ctx(256, 65536, 4, 0);
        assert(nemotron35_embed_ktq::declare(&b, meta, &c) == RAD_E_INVAL);
    }
    /* Quantized token_embd refused (must be BF16). */
    {
        g_force_tok_ktqi = true;
        RadBuilder b{};
        RadBuildCtx c = make_ctx();
        assert(nemotron35_embed_ktq::declare(&b, meta, &c) == RAD_E_UNSUPPORTED);
        g_force_tok_ktqi = false;
    }
    /* Quantized score.weight refused (must be BF16). */
    {
        g_force_score_ktqi = true;
        RadBuilder b{};
        RadBuildCtx c = make_ctx();
        assert(nemotron35_embed_ktq::declare(&b, meta, &c) == RAD_E_UNSUPPORTED);
        g_force_score_ktqi = false;
    }
    /* Mismatched Q/K/V activation modes refused by ktq_act_same. */
    {
        MetaBuild mb_bad;
        RadModelMeta* meta_bad = mb_bad.finish(1, false, false);
        mb_bad.kv("ktq.act.blk.0.attn_q.weight", "a8g128");
        mb_bad.kv("ktq.act.blk.0.attn_k.weight", "f16");
        mb_bad.kv("ktq.act.blk.0.attn_v.weight", "a8g128");
        mb_bad.rebuild_ptrs();
        RadBuilder b{};
        RadBuildCtx c = make_ctx();
        assert(nemotron35_embed_ktq::declare(&b, meta_bad, &c) != RAD_OK);
    }
}

void test_int8_records() {
    register_ktq_trunk(2, 96);
    g_v3["blk.0.attn_q.weight"].i8 = 1;
    g_v3["blk.0.attn_k.weight"].i8 = 1;
    g_v3["blk.0.attn_v.weight"].i8 = 1;
    g_v3["blk.0.attn_o.weight"].i8 = 1;
    g_v3["blk.0.ffn_down.weight"].i8 = 1;

    MetaBuild mb;
    RadModelMeta* meta = mb.finish(2, /*rerank=*/false, /*vision=*/false);
    RadBuilder b{};
    RadBuildCtx ctx = make_ctx();
    assert(nemotron35_embed_ktq::declare(&b, meta, &ctx) == RAD_OK);

    int n_q = 0, n_gq = 0, n_ktqi = 0;
    for (const auto& op : b.ops) {
        if (op.op == "had_quant_act_i8g") ++n_q;
        if (op.op == "gemm_nt_q") {
            ++n_gq;
            bool is_i8a8h = false;
            for (const auto& p : op.p)
                if (p.key == "dtype" && p.sval == "i8a8h") is_i8a8h = true;
            assert(is_i8a8h);
        }
        if (op.op == rad::ktq::kKtqiDenseOp) ++n_ktqi;
    }
    assert(n_q == 3 && n_gq == 5 && n_ktqi == 7);
    assert(find_b(b, "q") != nullptr && find_b(b, "k") != nullptr && find_b(b, "v") != nullptr);
    assert(count_op(b, "attn_dense") == 2 && count_op(b, "embed_attn") == 0);

    /* Step prefill and lint clean. */
    std::vector<int32_t> toks(16, 1), pos(16);
    for (int i = 0; i < 16; ++i) pos[(size_t)i] = i;
    int32_t cu[2] = { 0, 16 };
    RadBatch batch{};
    batch.phase = RAD_PHASE_PREFILL;
    batch.n_tok = 16;
    batch.n_seq = 1;
    batch.max_q_len = 16;
    batch.token_ids = toks.data();
    batch.positions = pos.data();
    batch.cu_seqlens = cu;
    RadCtx c{};
    c.b = &b;
    c.world = 1;
    c.batch = &batch;
    nemotron35_embed_ktq::step(&c, &batch);
    assert(c.step_fail.empty());
    assert(report_lint(lint_step(b, { &c })) == 0);
    assert(count_issued(b, &c, "attn_dense") == 2);
    assert(count_issued(b, &c, "had_quant_act_i8g") == 3);
    assert(count_issued(b, &c, "gemm_nt_q") == 5);
    assert(count_issued(b, &c, "ktqi_dense") == 7);

    /* Mixed int8 + ktqi inside shared-input Q/K/V group must be refused. */
    g_v3["blk.0.attn_k.weight"].i8 = 0;
    {
        RadBuilder b_bad{};
        assert(nemotron35_embed_ktq::declare(&b_bad, meta, &ctx) == RAD_E_FORMAT);
    }
    g_v3.clear();
}

void test_ffn_chunk_and_options() {
    assert(nemotron35_embed_ktq::option_count() == 1);
    const RadOptionSpec* opt = nemotron35_embed_ktq::option_at(0);
    assert(opt != nullptr && opt->key && std::strcmp(opt->key, "ffn-chunk") == 0);
    assert(opt->type == RAD_OPT_INT && opt->deflt && std::strcmp(opt->deflt, "8192") == 0);
    assert(nemotron35_embed_ktq::option_at(-1) == nullptr);
    assert(nemotron35_embed_ktq::option_at(1) == nullptr);

    /* 1. Default (8192), 0 (whole step), and < 0 refusal (options + KV fallback). */
    register_ktq_trunk(1, 96);
    {
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(1, /*rerank=*/false, /*vision=*/false);
        RadBuildCtx ctx = make_ctx(/*max_tok=*/10000, /*max_ctx=*/16384, 4, 0);

        RadBuilder b_def{};
        assert(nemotron35_embed_ktq::declare(&b_def, meta, &ctx) == RAD_OK);
        assert(nemotron35_embed_ktq::g_model[0].ffn_rows == 8192);
        assert(find_b(b_def, "gate_up")->d.shape[0] == 8192);
        assert(find_b(b_def, "ff")->d.shape[0] == 8192);

        RadParam p_zero = RAD_INT("ffn-chunk", 0);
        meta->options = &p_zero;
        meta->n_options = 1;
        RadBuilder b_zero{};
        assert(nemotron35_embed_ktq::declare(&b_zero, meta, &ctx) == RAD_OK);
        assert(nemotron35_embed_ktq::g_model[0].ffn_rows == 10000);
        assert(find_b(b_zero, "gate_up")->d.shape[0] == 10000);
        assert(find_b(b_zero, "gate_up")->d.shape[1] == 2 * 512);
        assert(find_b(b_zero, "ff")->d.shape[0] == 10000);

        RadParam p_4096 = RAD_INT("ffn-chunk", 4096);
        meta->options = &p_4096;
        meta->n_options = 1;
        RadBuilder b_4096{};
        assert(nemotron35_embed_ktq::declare(&b_4096, meta, &ctx) == RAD_OK);
        assert(nemotron35_embed_ktq::g_model[0].ffn_rows == 4096);
        assert(find_b(b_4096, "gate_up")->d.shape[0] == 4096);
        assert(find_b(b_4096, "gate_up")->d.shape[1] == 2 * 512);
        assert(find_b(b_4096, "ff")->d.shape[0] == 4096);
        assert(find_b(b_4096, "ff")->d.shape[1] == 512);

        RadParam p_bad = RAD_INT("ffn-chunk", -1);
        meta->options = &p_bad;
        meta->n_options = 1;
        RadBuilder b_bad{};
        assert(stderr_of_rc([&] {
                   return nemotron35_embed_ktq::declare(&b_bad, meta, &ctx);
               }) == RAD_E_INVAL);
    }
    {
        MetaBuild mb_kv;
        mb_kv.kv("ffn-chunk", "-2");
        RadModelMeta* meta_kv = mb_kv.finish(1, /*rerank=*/false, /*vision=*/false);
        RadBuilder b_kv{};
        RadBuildCtx ctx = make_ctx();
        assert(stderr_of_rc([&] {
                   return nemotron35_embed_ktq::declare(&b_kv, meta_kv, &ctx);
               }) == RAD_E_INVAL);
    }

    /* 2. ffn-chunk=2 multi-chunk execution at T=5 (chunks 2, 2, 1) with act=f16. */
    {
        register_ktq_trunk(2, 96);
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(2, /*rerank=*/false, /*vision=*/false);
        RadParam p_chunk = RAD_INT("ffn-chunk", 2);
        meta->options = &p_chunk;
        meta->n_options = 1;
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(16, 4096, 4, 0);
        assert(nemotron35_embed_ktq::declare(&b, meta, &ctx) == RAD_OK);
        const auto& m = nemotron35_embed_ktq::g_model[0];
        assert(m.ffn_rows == 2 && m.aq_buf.rows_f16 == 2);
        assert(find_b(b, "gate_up")->d.shape[0] == 2 && find_b(b, "ff")->d.shape[0] == 2);

        std::vector<int32_t> tok(5, 1), pos = {0, 1, 2, 3, 4}, cu = {0, 5};
        RadBatch bt{};
        bt.phase = RAD_PHASE_PREFILL;
        bt.n_tok = 5;
        bt.n_seq = 1;
        bt.max_q_len = 5;
        bt.token_ids = tok.data();
        bt.positions = pos.data();
        bt.cu_seqlens = cu.data();
        RadCtx rc{};
        rc.b = &b;
        rc.world = 1;
        rc.batch = &bt;
        nemotron35_embed_ktq::step(&rc, &bt);
        assert(rc.step_fail.empty() && report_lint(lint_step(b, {&rc})) == 0);
        assert(count_issued(b, &rc, "attn_dense") == 2);
        assert(count_issued(b, &rc, "ktqi_actq") == 6);
        assert(count_issued(b, &rc, "silu") == 0);
        assert(count_issued(b, &rc, "ktqi_dense") == 20);
    }

    /* 3. ffn-chunk=20 across a8g128 int8_verify=1 boundary (T=50 -> chunks 20, 20, 10). */
    {
        register_ktq_trunk(2, 64);
        MetaBuild mb;
        stamp_a8g128(mb, 2);
        RadModelMeta* meta = mb.finish(2, /*rerank=*/false, /*vision=*/false);
        RadParam p_chunk = RAD_INT("ffn-chunk", 20);
        meta->options = &p_chunk;
        meta->n_options = 1;
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(64, 4096, 4, 0);
        assert(nemotron35_embed_ktq::declare(&b, meta, &ctx) == RAD_OK);
        const auto& m = nemotron35_embed_ktq::g_model[0];
        assert(m.ffn_rows == 20 && m.aq_buf.rows_f16 == KTQI_AQ_I8V_MIN_ROWS - 1);

        std::vector<int32_t> tok(50, 1), pos(50), cu = {0, 50};
        for (int i = 0; i < 50; ++i) pos[(size_t)i] = i;
        RadBatch bt{};
        bt.phase = RAD_PHASE_PREFILL;
        bt.n_tok = 50;
        bt.n_seq = 1;
        bt.max_q_len = 50;
        bt.token_ids = tok.data();
        bt.positions = pos.data();
        bt.cu_seqlens = cu.data();
        RadCtx rc{};
        rc.b = &b;
        rc.world = 1;
        rc.batch = &bt;
        nemotron35_embed_ktq::step(&rc, &bt);
        assert(rc.step_fail.empty() && report_lint(lint_step(b, {&rc})) == 0);
        assert(count_issued(b, &rc, "ktqi_actq") == 14);
        assert(count_issued(b, &rc, "ktqi_nt_prep") == 2);
        assert(count_issued(b, &rc, "silu") == 0);
    }

    /* 4. Two-pass i8g128 wt_down caps aq_buf.rows_f16 to KTQI_FP8_MIN_ROWS - 1, and
     *    all-i8a8h FFN sets aq_buf.rows_f16 == 0 while executing chunks cleanly. */
    {
        register_ktq_trunk(1, 96);
        MetaBuild mb;
        mb.kv("ktq.act.*", "i8g128");
        RadModelMeta* meta = mb.finish(1, /*rerank=*/false, /*vision=*/false);
        RadParam p_chunk = RAD_INT("ffn-chunk", 256);
        meta->options = &p_chunk;
        meta->n_options = 1;
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(512, 4096, 4, 0);
        assert(nemotron35_embed_ktq::declare(&b, meta, &ctx) == RAD_OK);
        assert(nemotron35_embed_ktq::g_model[0].aq_buf.rows_f16 == KTQI_FP8_MIN_ROWS - 1);
    }
    {
        register_ktq_trunk(2, 96);
        for (int l = 0; l < 2; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            g_v3[p + "ffn_gate_up.weight"].i8 = 1;
            g_v3[p + "ffn_down.weight"].i8 = 1;
        }
        MetaBuild mb;
        mb.kv("ffn-chunk", "2");
        RadModelMeta* meta = mb.finish(2, /*rerank=*/false, /*vision=*/false);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(16, 4096, 4, 0);
        assert(nemotron35_embed_ktq::declare(&b, meta, &ctx) == RAD_OK);
        const auto& m = nemotron35_embed_ktq::g_model[0];
        assert(m.aq_buf.rows_f16 == 0 && m.aq_buf.buf_f16 == 0);
        assert(find_b(b, "q") == nullptr && find_b(b, "k") == nullptr && find_b(b, "v") == nullptr);

        std::vector<int32_t> tok(5, 1), pos = {0, 1, 2, 3, 4}, cu = {0, 5};
        RadBatch bt{};
        bt.phase = RAD_PHASE_PREFILL;
        bt.n_tok = 5;
        bt.n_seq = 1;
        bt.max_q_len = 5;
        bt.token_ids = tok.data();
        bt.positions = pos.data();
        bt.cu_seqlens = cu.data();
        RadCtx rc{};
        rc.b = &b;
        rc.world = 1;
        rc.batch = &bt;
        nemotron35_embed_ktq::step(&rc, &bt);
        assert(rc.step_fail.empty() && report_lint(lint_step(b, {&rc})) == 0);
        assert(count_issued(b, &rc, "had_quant_act_i8g") == 12);
        assert(count_issued(b, &rc, "gemm_nt_q") == 12);
        assert(count_issued(b, &rc, "ktqi_dense") == 8);
    }

    /* 5. T=5000, ffn-chunk=4096 (chunks 4096 + 904) exercising KtqAq row slicing. */
    {
        register_ktq_trunk(1, 96);
        MetaBuild mb;
        stamp_a8g128(mb, 1);
        RadModelMeta* meta = mb.finish(1, /*rerank=*/false, /*vision=*/false);
        RadParam p_chunk = RAD_INT("ffn-chunk", 4096);
        meta->options = &p_chunk;
        meta->n_options = 1;
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(5000, 8192, 4, 0);
        assert(nemotron35_embed_ktq::declare(&b, meta, &ctx) == RAD_OK);
        const auto& m = nemotron35_embed_ktq::g_model[0];
        assert(m.ffn_rows == 4096);
        assert(find_b(b, "gate_up")->d.shape[0] == 4096 && find_b(b, "ff")->d.shape[0] == 4096);
        assert(m.layers[0].aq_gu.op != 0 && m.layers[0].aq_down.op != 0);

        std::vector<int32_t> tok(5000, 1), pos(5000), cu = {0, 5000};
        for (int i = 0; i < 5000; ++i) pos[(size_t)i] = i;
        RadBatch bt{};
        bt.phase = RAD_PHASE_PREFILL;
        bt.n_tok = 5000;
        bt.n_seq = 1;
        bt.max_q_len = 5000;
        bt.token_ids = tok.data();
        bt.positions = pos.data();
        bt.cu_seqlens = cu.data();
        RadCtx rc{};
        rc.b = &b;
        rc.world = 1;
        rc.batch = &bt;
        nemotron35_embed_ktq::step(&rc, &bt);
        assert(rc.step_fail.empty() && report_lint(lint_step(b, {&rc})) == 0);
        assert(count_issued(b, &rc, "ktqi_actq") == 6);

        const int64_t E = m.g.n_embd;
        const RecIssue* aq0 = find_issued_op(rc, m.layers[0].aq_gu.op, 0);
        const RecIssue* aq1 = find_issued_op(rc, m.layers[0].aq_gu.op, 1);
        assert(aq0 != nullptr && aq1 != nullptr && find_issued_op(rc, m.layers[0].aq_gu.op, 2) == nullptr);
        assert(aq0->n == 4096 && aq0->opd[0].handle == m.h && aq0->opd[0].offset == 0 && aq0->opd[0].rows == 4096);
        assert(aq1->n == 904 && aq1->opd[0].handle == m.h && aq1->opd[0].offset == 4096 * E && aq1->opd[0].rows == 904);

        const RecIssue* gu0 = find_issued_op(rc, m.layers[0].op_gate_up, 0);
        const RecIssue* gu1 = find_issued_op(rc, m.layers[0].op_gate_up, 1);
        assert(gu0 != nullptr && gu1 != nullptr);
        assert(gu0->n == 4096 && gu0->opd[0].offset == 0 && gu0->opd[5].handle == m.gu && gu0->opd[5].offset == 0);
        assert(gu1->n == 904 && gu1->opd[0].offset == 4096 * E && gu1->opd[5].handle == m.gu && gu1->opd[5].offset == 0);

        const RecIssue* dn0 = find_issued_op(rc, m.layers[0].op_down, 0);
        const RecIssue* dn1 = find_issued_op(rc, m.layers[0].op_down, 1);
        assert(dn0 != nullptr && dn1 != nullptr);
        assert(dn0->n == 4096 && dn0->opd[5].handle == m.o && dn0->opd[5].offset == 0 && dn0->opd[5].rows == 4096);
        assert(dn1->n == 904 && dn1->opd[5].handle == m.o && dn1->opd[5].offset == 4096 * E && dn1->opd[5].rows == 904);
    }

    /* 6. T=5000, ffn-chunk=4096 (chunks 4096 + 904) exercising KtqNtPrep row slicing (explicit f16). */
    {
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        register_ktq_trunk(1, 96);
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(1, /*rerank=*/false, /*vision=*/false);
        RadParam p_chunk = RAD_INT("ffn-chunk", 4096);
        meta->options = &p_chunk;
        meta->n_options = 1;
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(5000, 8192, 4, 0);
        assert(nemotron35_embed_ktq::declare(&b, meta, &ctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        const auto& m = nemotron35_embed_ktq::g_model[0];
        assert(m.ffn_rows == 4096);
        assert(m.layers[0].prep_gu.op != 0 && m.layers[0].prep_gu.max_rows == 4096);

        std::vector<int32_t> tok(5000, 1), pos(5000), cu = {0, 5000};
        for (int i = 0; i < 5000; ++i) pos[(size_t)i] = i;
        RadBatch bt{};
        bt.phase = RAD_PHASE_PREFILL;
        bt.n_tok = 5000;
        bt.n_seq = 1;
        bt.max_q_len = 5000;
        bt.token_ids = tok.data();
        bt.positions = pos.data();
        bt.cu_seqlens = cu.data();
        RadCtx rc{};
        rc.b = &b;
        rc.world = 1;
        rc.batch = &bt;
        nemotron35_embed_ktq::step(&rc, &bt);
        assert(rc.step_fail.empty() && report_lint(lint_step(b, {&rc})) == 0);
        assert(count_issued(b, &rc, "ktqi_nt_prep") == 3);

        const int64_t E = m.g.n_embd;
        const RecIssue* pg0 = find_issued_op(rc, m.layers[0].prep_gu.op, 0);
        const RecIssue* pg1 = find_issued_op(rc, m.layers[0].prep_gu.op, 1);
        assert(pg0 != nullptr && pg1 != nullptr && find_issued_op(rc, m.layers[0].prep_gu.op, 2) == nullptr);
        assert(pg0->n == 4096 && pg0->opd[0].handle == m.h && pg0->opd[0].offset == 0 && pg0->opd[0].rows == 4096);
        assert(pg1->n == 904 && pg1->opd[0].handle == m.h && pg1->opd[0].offset == 4096 * E && pg1->opd[0].rows == 904);

        const RecIssue* gu0 = find_issued_op(rc, m.layers[0].op_gate_up, 0);
        const RecIssue* gu1 = find_issued_op(rc, m.layers[0].op_gate_up, 1);
        assert(gu0 != nullptr && gu1 != nullptr);
        assert(gu0->n == 4096 && gu0->opd[6].handle == m.prep_buf.buf && gu0->opd[6].rows == 4096);
        assert(gu1->n == 904 && gu1->opd[6].handle == m.prep_buf.buf && gu1->opd[6].rows == 904);

        const RecIssue* dn0 = find_issued_op(rc, m.layers[0].op_down, 0);
        const RecIssue* dn1 = find_issued_op(rc, m.layers[0].op_down, 1);
        assert(dn0 != nullptr && dn1 != nullptr);
        assert(dn0->n == 4096 && dn0->opd[5].handle == m.o && dn0->opd[5].offset == 0);
        assert(dn1->n == 904 && dn1->opd[5].handle == m.o && dn1->opd[5].offset == 4096 * E);
    }

    /* 7. T=5000, ffn-chunk=4096 (chunks 4096 + 904) exercising KtqI8In row slicing. */
    {
        register_ktq_trunk(1, 96);
        g_v3["blk.0.ffn_gate_up.weight"].i8 = 1;
        g_v3["blk.0.ffn_down.weight"].i8 = 1;
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(1, /*rerank=*/false, /*vision=*/false);
        RadParam p_chunk = RAD_INT("ffn-chunk", 4096);
        meta->options = &p_chunk;
        meta->n_options = 1;
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(5000, 8192, 4, 0);
        assert(nemotron35_embed_ktq::declare(&b, meta, &ctx) == RAD_OK);
        const auto& m = nemotron35_embed_ktq::g_model[0];
        assert(m.ffn_rows == 4096);
        assert(m.layers[0].i8_gu.op_q != 0 && m.layers[0].i8_down.op_q != 0);
        assert(find_b(b, "blk.0.ffn_in.q8")->d.shape[0] == 5000);
        assert(find_b(b, "blk.0.ffn_down_in.q8")->d.shape[0] == 4096);

        std::vector<int32_t> tok(5000, 1), pos(5000), cu = {0, 5000};
        for (int i = 0; i < 5000; ++i) pos[(size_t)i] = i;
        RadBatch bt{};
        bt.phase = RAD_PHASE_PREFILL;
        bt.n_tok = 5000;
        bt.n_seq = 1;
        bt.max_q_len = 5000;
        bt.token_ids = tok.data();
        bt.positions = pos.data();
        bt.cu_seqlens = cu.data();
        RadCtx rc{};
        rc.b = &b;
        rc.world = 1;
        rc.batch = &bt;
        nemotron35_embed_ktq::step(&rc, &bt);
        assert(rc.step_fail.empty() && report_lint(lint_step(b, {&rc})) == 0);
        assert(count_issued(b, &rc, "had_quant_act_i8g") == 4);
        assert(count_issued(b, &rc, "gemm_nt_q") == 4);

        const int64_t E = m.g.n_embd;
        const int64_t wg = m.layers[0].i8_gu.group;
        const RecIssue* iq0 = find_issued_op(rc, m.layers[0].i8_gu.op_q, 0);
        const RecIssue* iq1 = find_issued_op(rc, m.layers[0].i8_gu.op_q, 1);
        assert(iq0 != nullptr && iq1 != nullptr && find_issued_op(rc, m.layers[0].i8_gu.op_q, 2) == nullptr);
        assert(iq0->n == 4096 && iq0->opd[0].offset == 0 && iq0->opd[1].offset == 0 && iq0->opd[2].offset == 0);
        assert(iq1->n == 904 && iq1->opd[0].offset == 4096 * E && iq1->opd[1].offset == 4096 * E &&
               iq1->opd[2].offset == 4096 * (E / wg));

        const RecIssue* gu0 = find_issued_op(rc, m.layers[0].op_gate_up, 0);
        const RecIssue* gu1 = find_issued_op(rc, m.layers[0].op_gate_up, 1);
        assert(gu0 != nullptr && gu1 != nullptr);
        assert(gu0->n == 4096 && gu0->opd[0].offset == 0 && gu0->opd[4].handle == m.gu && gu0->opd[4].offset == 0);
        assert(gu1->n == 904 && gu1->opd[0].offset == 4096 * E && gu1->opd[4].handle == m.gu && gu1->opd[4].offset == 0);

        const RecIssue* dn0 = find_issued_op(rc, m.layers[0].op_down, 0);
        const RecIssue* dn1 = find_issued_op(rc, m.layers[0].op_down, 1);
        assert(dn0 != nullptr && dn1 != nullptr);
        assert(dn0->n == 4096 && dn0->opd[4].handle == m.o && dn0->opd[4].offset == 0 && dn0->opd[4].rows == 4096);
        assert(dn1->n == 904 && dn1->opd[4].handle == m.o && dn1->opd[4].offset == 4096 * E && dn1->opd[4].rows == 904);
    }
    g_v3.clear();
}

void test_v_column_packing() {
    /* 1. All-ktqi layers: no q/k/v buffers allocated; wt_v.is_ktqi writes directly into bcol(qkv, Q + K, K, T). */
    {
        register_ktq_trunk(2, 96);
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(2, /*rerank=*/false, /*vision=*/false);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(64, 4096, 4, 0);
        assert(nemotron35_embed_ktq::declare(&b, meta, &ctx) == RAD_OK);
        const auto& m = nemotron35_embed_ktq::g_model[0];
        assert(find_b(b, "q") == nullptr && find_b(b, "k") == nullptr && find_b(b, "v") == nullptr);
        assert(m.q == 0 && m.k == 0 && m.v == 0);

        std::vector<int32_t> tok(32, 1), pos(32), cu = {0, 32};
        for (int i = 0; i < 32; ++i) pos[(size_t)i] = i;
        RadBatch bt{};
        bt.phase = RAD_PHASE_PREFILL;
        bt.n_tok = 32; bt.n_seq = 1; bt.max_q_len = 32;
        bt.token_ids = tok.data(); bt.positions = pos.data(); bt.cu_seqlens = cu.data();
        RadCtx rc{}; rc.b = &b; rc.world = 1; rc.batch = &bt;
        nemotron35_embed_ktq::step(&rc, &bt);
        assert(rc.step_fail.empty() && report_lint(lint_step(b, {&rc})) == 0);

        const int64_t Q = m.g.q_dim(), K = m.g.kv_dim();
        for (int l = 0; l < 2; ++l) {
            const RecIssue* iv = find_issued_op(rc, m.layers[(size_t)l].op_v);
            assert(iv != nullptr && iv->n == 32 && iv->opd.size() >= 6);
            assert(iv->opd[5].kind == RAD_OPK_BUF && iv->opd[5].handle == m.qkv);
            assert(iv->opd[5].offset == Q + K && iv->opd[5].cols == K && iv->opd[5].rows == 32);

            const RecIssue* ia = find_issued_op(rc, m.layers[(size_t)l].attn);
            assert(ia != nullptr && ia->n == 32 && ia->opd.size() >= 5);
            assert(ia->opd[2].kind == RAD_OPK_BUF && ia->opd[2].handle == m.qkv);
            assert(ia->opd[2].offset == Q + K && ia->opd[2].cols == K && ia->opd[2].rows == 32);
        }
    }

    /* 2. Non-ktqi V on layer 0 (BF16) allocates only v (not q/k); layer 1 ktqi V still packs into bcol(qkv, Q + K, K, T). */
    {
        register_ktq_trunk(2, 96);
        g_v3.erase("blk.0.attn_v.weight");
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(2, /*rerank=*/false, /*vision=*/false);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(64, 4096, 4, 0);
        assert(nemotron35_embed_ktq::declare(&b, meta, &ctx) == RAD_OK);
        const auto& m = nemotron35_embed_ktq::g_model[0];
        assert(find_b(b, "q") == nullptr && find_b(b, "k") == nullptr && find_b(b, "v") != nullptr);
        assert(m.q == 0 && m.k == 0 && m.v != 0);
        assert(!m.layers[0].wt_v.is_ktqi && m.layers[1].wt_v.is_ktqi);

        std::vector<int32_t> tok(32, 1), pos(32), cu = {0, 32};
        for (int i = 0; i < 32; ++i) pos[(size_t)i] = i;
        RadBatch bt{};
        bt.phase = RAD_PHASE_PREFILL;
        bt.n_tok = 32; bt.n_seq = 1; bt.max_q_len = 32;
        bt.token_ids = tok.data(); bt.positions = pos.data(); bt.cu_seqlens = cu.data();
        RadCtx rc{}; rc.b = &b; rc.world = 1; rc.batch = &bt;
        nemotron35_embed_ktq::step(&rc, &bt);
        assert(rc.step_fail.empty() && report_lint(lint_step(b, {&rc})) == 0);

        const int64_t Q = m.g.q_dim(), K = m.g.kv_dim();
        const RecIssue* iv0 = find_issued_op(rc, m.layers[0].op_v);
        assert(iv0 != nullptr && iv0->opd.size() == 3);
        assert(iv0->opd[2].handle == m.v && iv0->opd[2].offset == 0 && iv0->opd[2].cols == 0);
        const RecIssue* ia0 = find_issued_op(rc, m.layers[0].attn);
        assert(ia0 != nullptr && ia0->opd[2].handle == m.v && ia0->opd[2].offset == 0 && ia0->opd[2].cols == 0);

        const RecIssue* iv1 = find_issued_op(rc, m.layers[1].op_v);
        assert(iv1 != nullptr && iv1->opd.size() >= 6);
        assert(iv1->opd[5].handle == m.qkv && iv1->opd[5].offset == Q + K && iv1->opd[5].cols == K);
        const RecIssue* ia1 = find_issued_op(rc, m.layers[1].attn);
        assert(ia1 != nullptr && ia1->opd[2].handle == m.qkv && ia1->opd[2].offset == Q + K && ia1->opd[2].cols == K);
    }

    /* 3. Layer 0 i8 QKV allocates q/k/v and writes layer 0 V to v while layer 1 ktqi V still packs to bcol(qkv, Q + K, K, T). */
    {
        register_ktq_trunk(2, 96);
        g_v3["blk.0.attn_q.weight"].i8 = 1;
        g_v3["blk.0.attn_k.weight"].i8 = 1;
        g_v3["blk.0.attn_v.weight"].i8 = 1;
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(2, /*rerank=*/false, /*vision=*/false);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(64, 4096, 4, 0);
        assert(nemotron35_embed_ktq::declare(&b, meta, &ctx) == RAD_OK);
        const auto& m = nemotron35_embed_ktq::g_model[0];
        assert(find_b(b, "q") != nullptr && find_b(b, "k") != nullptr && find_b(b, "v") != nullptr);

        std::vector<int32_t> tok(16, 1), pos(16), cu = {0, 16};
        for (int i = 0; i < 16; ++i) pos[(size_t)i] = i;
        RadBatch bt{};
        bt.phase = RAD_PHASE_PREFILL;
        bt.n_tok = 16; bt.n_seq = 1; bt.max_q_len = 16;
        bt.token_ids = tok.data(); bt.positions = pos.data(); bt.cu_seqlens = cu.data();
        RadCtx rc{}; rc.b = &b; rc.world = 1; rc.batch = &bt;
        nemotron35_embed_ktq::step(&rc, &bt);
        assert(rc.step_fail.empty() && report_lint(lint_step(b, {&rc})) == 0);

        const int64_t Q = m.g.q_dim(), K = m.g.kv_dim();
        const RecIssue* iv0 = find_issued_op(rc, m.layers[0].op_v);
        assert(iv0 != nullptr && iv0->opd.size() >= 5 && iv0->opd[4].handle == m.v && iv0->opd[4].offset == 0);
        const RecIssue* ia0 = find_issued_op(rc, m.layers[0].attn);
        assert(ia0 != nullptr && ia0->opd[2].handle == m.v);

        const RecIssue* iv1 = find_issued_op(rc, m.layers[1].op_v);
        assert(iv1 != nullptr && iv1->opd.size() >= 6 && iv1->opd[5].handle == m.qkv &&
               iv1->opd[5].offset == Q + K && iv1->opd[5].cols == K);
        const RecIssue* ia1 = find_issued_op(rc, m.layers[1].attn);
        assert(ia1 != nullptr && ia1->opd[2].handle == m.qkv && ia1->opd[2].offset == Q + K && ia1->opd[2].cols == K);
    }
    g_v3.clear();
}

}  /* namespace */

int main() {
    test_embed_ktq_f16_and_a8g128();
    test_rerank_and_pixtral_vision();
    test_guards();
    test_int8_records();
    test_ffn_chunk_and_options();
    test_v_column_packing();
    std::printf("nemotron35_embed_ktq_test: all checks passed\n");
    return 0;
}
