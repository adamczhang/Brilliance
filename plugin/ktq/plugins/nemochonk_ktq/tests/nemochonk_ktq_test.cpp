// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows: the SDSA row-shard tests turn the fused o_q epilogue on; stock fused22 cases
// follow the installed gdp_update schema.
/* nemochonk_ktq_test.cpp: Host unit tests for nemochonk_ktq invariants.
 *   1. NemoChonkMoe::configure_tp width-split (TP2/TP4) vs EP2/EP4 and pass_rows cap.
 *   2. NemoChonkMoe::declare_wire eff.x omission when no BF16 experts are used.
 *   3. GdpQ per-linear g8=128 vs g8=256 support (TP4 gdp_out K=384).
 *   4. Ml5Mtp draft_vocab_parts TP4 local rerank guard and row-sharded eh_proj + all_gather.
 *   5. Mixed-trunk want_x1 and linear_needs_bf16_x guard.
 *   6. Auto-detected fc2 g8=128 col-sharding vs g8=256 replicated fallback. */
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

#include "../nemochonk_ktq.cpp"

namespace {

using namespace rad::arch;
using namespace nemochonk_ktq;

/* Brilliance: the stock gdp_update fused form needs its 22-operand schema; with the 13-operand one GdpQ
 * declares no stock fused22 (rad_block_gdp.h), so the stock-fallback cases expect none. */
constexpr bool kStockF22 = sizeof(kRadSo_gdp_update) / sizeof(kRadSo_gdp_update[0]) == 22;

RadEncoding mk_iq8r(int64_t group) {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_I8, 1, 1);
    if (group == 256) {
        rad_enc_add_plane(&e, "scale", RAD_U8, 1, 256);
        rad_enc_add_plane(&e, "scale.1", RAD_BF16, 1, 0);
    } else {
        rad_enc_add_plane(&e, "scale", RAD_BF16, 1, group);
    }
    return e;
}

RadEncoding mk_bf16() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "plain");
    rad_enc_add_plane(&e, "codes", RAD_BF16, 1, 1);
    return e;
}

RadEncoding mk_u2_head() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_add_plane(&e, "codes", RAD_U2, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F16, 1, 128);
    rad_enc_add_plane(&e, "zero", RAD_U8, 1, 128);
    return e;
}

RadEncoding mk_mxfp4() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_add_plane(&e, "codes", RAD_FP4E2M1, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_E8M0, 1, 32);
    return e;
}

const rad_fake::RecOp* find_op(const RadBuilder& b, const char* name) {
    for (const auto& o : b.ops)
        if (o.op == name) return &o;
    return nullptr;
}

int64_t op_param_i(const rad_fake::RecOp& o, const char* key, int64_t dflt = -999999) {
    for (const auto& p : o.p)
        if (p.key == key) return p.ival;
    return dflt;
}

std::string op_param_s(const rad_fake::RecOp& o, const char* key) {
    for (const auto& p : o.p)
        if (p.key == key) return p.sval;
    return "";
}

const rad_fake::RecWeight* find_weight(const RadBuilder& b, const char* name) {
    for (const auto& w : b.weights)
        if (w.name == name) return &w;
    return nullptr;
}

double op_param_f(const rad_fake::RecOp& o, const char* key, double dflt = -999999.0) {
    for (const auto& p : o.p)
        if (p.key == key) return p.dval;
    return dflt;
}

bool buf_is_concurrent(const RadBuilder& b, rad_buf id) {
    for (rad_buf c : b.concurrent)
        if (c == id) return true;
    return false;
}

void test_configure_tp_and_pass_rows() {
    NemoChonkFfnShape s{};
    s.embd = 3072;
    s.dense_ff = 12288;
    s.experts = 512;
    s.top_k = 10;
    s.latent = 768;
    s.expert_ff = 4096;
    s.shared_ff = 4096;
    s.route_scale = 2.0;
    s.clamp = 16.0;
    s.eps = 1e-5;

    NemoChonkMoe::Config c{};
    /* TP1: whole experts, full width */
    assert(NemoChonkMoe::configure_tp(s, 1, 0, true, &c) == RAD_OK);
    assert(c.n_expert == 512 && c.expert_base == 0 && c.n_ff_exp == 4096);

    /* TP2 width-split: all 512 experts, half width 2048 */
    c = {};
    assert(NemoChonkMoe::configure_tp(s, 2, 1, true, &c) == RAD_OK);
    assert(c.n_expert == 512 && c.expert_base == 0 && c.n_ff_exp == 2048);

    /* TP2 EP2: 256 experts/rank, full width 4096 */
    c = {};
    assert(NemoChonkMoe::configure_tp(s, 2, 1, false, &c) == RAD_OK);
    assert(c.n_expert == 256 && c.expert_base == 256 && c.n_ff_exp == 4096);

    /* TP4 width-split: all 512 experts, quarter width 1024 */
    c = {};
    assert(NemoChonkMoe::configure_tp(s, 4, 3, true, &c) == RAD_OK);
    assert(c.n_expert == 512 && c.expert_base == 0 && c.n_ff_exp == 1024);

    /* pass_rows cap for 1M context @ batch=4096, and RADIANCE_NEMO_MOE_PASS_ROWS=8192 override. */
    Geom g{};
    g.max_tok = 4096;
    c = {};
    assert(NemoChonkMoe::pass_rows(g, c) == 2048);
    g.max_tok = 1024;
    assert(NemoChonkMoe::pass_rows(g, c) == 1024);
    setenv("RADIANCE_NEMO_MOE_PASS_ROWS", "8192", 1);
    {
        int64_t moe_pass_cap = 4096;
        if (const char* env_pr = std::getenv("RADIANCE_NEMO_MOE_PASS_ROWS")) {
            const long long v = std::atoll(env_pr);
            if (v >= 128 && v <= 16384) moe_pass_cap = (int64_t)v;
        }
        g.max_tok = 8192;
        c.rows = g.max_tok > moe_pass_cap ? moe_pass_cap : g.max_tok;
        assert(NemoChonkMoe::pass_rows(g, c) == 8192);
    }
    unsetenv("RADIANCE_NEMO_MOE_PASS_ROWS");

    std::printf("  -> configure_tp (TP1/TP2/TP4 WS & EP) + pass_rows(4096)==2048 / 8192 override OK\n");
}

void test_declare_wire_eff_x_omission() {
    NemoChonkFfnShape s{};
    s.embd = 3072;
    s.dense_ff = 12288;
    s.experts = 512;
    s.top_k = 10;
    s.latent = 768;
    s.expert_ff = 4096;
    s.shared_ff = 4096;
    s.route_scale = 2.0;
    s.clamp = 16.0;
    s.eps = 1e-5;

    Geom g{};
    g.n_embd = 3072;
    g.max_tok = 4096;
    g.max_seqs = 8;
    g.world = 2;
    g.rank = 0;
    g.dtype = "bf16";
    g.act_dtype = RAD_BF16;
    g.i8_group = 256;

    NemoChonkMoe::Config cfg{};
    assert(NemoChonkMoe::configure_tp(s, 2, 0, true, &cfg) == RAD_OK);

    /* Quantized experts (need_eff_x=false): eff.x must be omitted (0) to free ~450 MiB/card. */
    {
        RadBuilder b{};
        Names nm{};
        NemoChonkMoe::Wire w{};
        assert(NemoChonkMoe::declare_wire(&b, nm, g, s, cfg, &w, false, 256) == RAD_OK);
        assert(w.moe.eff.x == 0);
        assert(w.moe.eff.q != 0 && w.moe.eff.s != 0);
    }
    /* BF16 experts (need_eff_x=true): eff.x must be declared. */
    {
        RadBuilder b{};
        Names nm{};
        NemoChonkMoe::Wire w{};
        assert(NemoChonkMoe::declare_wire(&b, nm, g, s, cfg, &w, true, 256) == RAD_OK);
        assert(w.moe.eff.x != 0);
    }
    std::printf("  -> declare_wire eff.x omission OK\n");
}

void test_gdp_per_linear_g8_tp4() {
    RadBuilder b{};
    b.encs = {
        { "blk.0.gdp_in.weight", mk_iq8r(256) },
        { "layers.0.attention.wq.weight", mk_iq8r(256) },
        { "layers.0.attention.wk.weight", mk_iq8r(256) },
        { "layers.0.attention.wv.weight", mk_iq8r(256) },
        { "layers.0.attention.wo_gate.weight", mk_iq8r(256) },
        { "layers.0.attention.w_decay.weight", mk_bf16() },
        { "layers.0.attention.w_beta.weight", mk_bf16() },
        /* TP4 gdp_out has K/rank = 384 (divisible by 128, not 256): g8=128 IQ8R weight. */
        { "blk.0.gdp_out.weight", mk_iq8r(128) },
        { "layers.0.attention.wo.weight", mk_iq8r(128) },
    };

    Geom g{};
    g.n_embd = 3072;
    g.max_tok = 64;
    g.max_seqs = 4;
    g.world = 4;
    g.rank = 0;
    g.dtype = "bf16";
    g.act_dtype = RAD_BF16;
    g.eps = 1e-5;
    g.i8_group = 256;

    GdpQ::Config cfg{};
    cfg.n_head_all = 24;
    cfg.n_head = 6; /* TP4: 6 * 64 = 384 */
    cfg.head_k = 128;
    cfg.head_v = 64;
    cfg.conv_width = 4;
    cfg.householder = 3;
    cfg.norm_eps = 1e-5;

    Names nm{};
    GdpQ::Wire w{};
    w.h.x = decl_b(&b, "act_x", RAD_BF16, { 64, 3072 });
    w.h.q8 = decl_b(&b, "act_q8", RAD_I8, { 64, 3072 });
    w.h.s8 = decl_b(&b, "act_s8", RAD_F32, { 64, 3072 / 256 });
    w.h.g8 = 256;
    w.h.q8_fed = true;
    w.h.q8_rot = true;
    w.out = decl_b(&b, "branch", RAD_BF16, { 64, 3072 });
    RadKVGroupDecl sdecl{};
    sdecl.kind = RAD_KV_LINEAR;
    sdecl.dtype = RAD_F32;
    sdecl.n_head_kv = cfg.n_head;
    sdecl.state_dim[0] = cfg.head_v;
    sdecl.state_dim[1] = cfg.head_k;
    RadKVGroupDecl cdecl{};
    cdecl.kind = RAD_KV_CONV;
    cdecl.dtype = RAD_BF16;
    cdecl.n_head_kv = 1;
    cdecl.head_dim = cfg.conv_dim();
    cdecl.conv_width = cfg.conv_width;
    rad_kvgroup kv_state = rad_decl_kv_group(&b, "gdp_s", &sdecl);
    rad_kvgroup kv_conv = rad_decl_kv_group(&b, "gdp_c", &cdecl);
    assert(GdpQ::buffers(&b, nm, g, cfg, &w, true, 128) == RAD_OK);

    GdpQ gdp{};
    assert(gdp.declare(&b, nm, g, cfg, 0, kv_state, kv_conv, w,
                       GdpQ::Src::from(nm, "layers.0.attention")) == RAD_OK);
    assert(gdp.out.probed_i8 && gdp.out.probed_g8 == 128);
    const auto* post = find_op(b, "gdp_post_had_quant_i8g");
    assert(post != nullptr);
    assert(op_param_i(*post, "group") == 128);
    assert(gdp.op_update_fused22 != 0);
    const auto* f22 = b.op_of(gdp.op_update_fused22);
    assert(f22 != nullptr && f22->op == "nemo_gdp_update_rsplit");
    assert(op_param_f(*f22, "decay_lower_bound", 999.0) == 999.0);
    std::printf("  -> GdpQ TP4 per-linear g8=128 (K/rank=384, nemo_gdp_update_rsplit fused22) OK\n");
}

void test_mtp_tp4_rerank_and_eh_shard() {
    auto run_mtp_case = [&](int world, int rank, int64_t parts, bool expect_rerank, bool expect_eh_sharded) {
        RadBuilder b{};
        RadEncoding id_enc{};
        rad_enc_clear(&id_enc);
        rad_enc_copy_str(id_enc.scheme, "plain");
        rad_enc_add_plane(&id_enc, "codes", RAD_I32, 1, 1);
        b.encs = {
            { "mtp.eh_proj.weight", mk_iq8r(256) },
            { "mtp_linear.weight", mk_iq8r(256) },
            { "mtp.draft_head.weight", mk_u2_head() },
            { "mtp.draft_vocab.ids", id_enc },
        };
        b.shapes["mtp.draft_head.weight"] = { 98304, 3072 };
        b.shapes["mtp.draft_vocab.ids"] = { 98304 };

        Geom g{};
        g.n_embd = 3072;
        g.n_vocab_all = 131072;
        g.n_vocab = 131072 / world;
        g.vocab_off = rank * g.n_vocab;
        g.max_tok = 64;
        g.max_seqs = 8;
        g.max_logit_rows = 32;
        g.max_spec = 3;
        g.world = world;
        g.rank = rank;
        g.dtype = "bf16";
        g.act_dtype = RAD_BF16;
        g.eps = 1e-5;
        g.i8_group = 256;

        Ml5Mtp::Wire w{};
        w.final_hidden = decl_b(&b, "fh", RAD_BF16, { 64, 3072 });
        w.logits = decl_b(&b, "lg", RAD_F32, { 32, g.n_vocab });
        w.branch = decl_b(&b, "br", RAD_BF16, { 64, 3072 });
        w.sout = decl_b(&b, "so", RAD_BF16, { 64, 3072 });
        w.token = decl_w(&b, "tok", RAD_BF16, { g.n_vocab, 3072 }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_layer(0));
        w.head = decl_w(&b, "head", RAD_I8, { g.n_vocab, 3072 }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_layer(0));
        w.lm_ckpt = "output.weight";
        w.head_dtype = RAD_I8;
        w.draft_vocab_parts = parts;
        w.act.x = decl_b(&b, "ax", RAD_BF16, { 64, 3072 });
        w.act.q8 = decl_b(&b, "aq", RAD_I8, { 64, 3072 });
        w.act.s8 = decl_b(&b, "as", RAD_F32, { 64, 12 });
        w.act.g8 = 256;
        w.act.q8_fed = true;
        w.act.q8_rot = true;
        w.route.x = decl_b(&b, "rx", RAD_BF16, { 64, 3072 });
        w.route.q8 = decl_b(&b, "rq", RAD_I8, { 64, 3072 });
        w.route.s8 = decl_b(&b, "rs", RAD_F32, { 64, 12 });
        w.route.g8 = 256;
        w.route.q8_fed = true;
        w.route.q8_rot = true;

        Ml5Mtp mtp{};
        assert(mtp.declare_inputs(&b, g, w, 72) == RAD_OK);
        assert(mtp.eh_sharded == expect_eh_sharded);
        if (expect_eh_sharded) {
            assert(mtp.eh_part != 0);
            assert(mtp.op_eh_ag != 0);
            const auto* ag = b.op_of(mtp.op_eh_ag);
            assert(ag != nullptr && ag->op == "all_gather");
            assert(op_param_i(*ag, "world_size") == world);
            assert(op_param_i(*ag, "row") == 3072 / world);
            assert(mtp.eh_lin.N == 3072 / world && mtp.eh_lin.K == 6144);
            const auto* wt = find_weight(b, "mtp.eh_proj.weight");
            assert(wt != nullptr && wt->d.shard == RAD_SHARD_ROW);
            if (mtp.op_eh_ar_fused)
                assert(op_param_i(*b.op_of(mtp.op_eh_ar_fused), "shard_rank", -99) == -1);
        } else {
            assert(mtp.eh_part == 0 && mtp.op_eh_ag == 0);
            assert(mtp.eh_lin.N == 3072 && mtp.eh_lin.K == 6144);
            const auto* wt = find_weight(b, "mtp.eh_proj.weight");
            assert(wt != nullptr && wt->d.shard == RAD_SHARD_NONE);
        }
        assert(mtp.declare_join(&b) == RAD_OK);
        assert(mtp.declare_head(&b, false) == RAD_OK);
        assert((mtp.dhead.op_drerank != 0) == expect_rerank);
    };

    unsetenv("RADIANCE_NEMO_MTP_SHARD_EH");
    run_mtp_case(2, 0, 2, true, true);   /* default: row-sharded eh_proj + all_gather (bit-exact F32) */
    run_mtp_case(4, 2, 2, false, true);  /* TP4 + parts=2: rerank OFF (partition guard), eh row-sharded */
    run_mtp_case(4, 2, 4, true, true);   /* TP4 + parts=4: rerank ON, eh row-sharded */
    setenv("RADIANCE_NEMO_MTP_SHARD_EH", "0", 1);
    run_mtp_case(2, 1, 2, true, false);  /* explicit opt-out: replicated eh_proj */
    unsetenv("RADIANCE_NEMO_MTP_SHARD_EH");
    std::printf("  -> Ml5Mtp draft_vocab_parts TP4 guard + eh_proj row-shard all_gather OK\n");
}

void test_mixed_trunk_reads_x_guard() {
    RadBuilder b{};
    b.encs = {
        { "w_iq8r.weight", mk_iq8r(256) },
        { "w_bf16.weight", mk_bf16() },
    };
    ActQ act{};
    act.q8_fed = true;
    act.q8_rot = true;
    act.g8 = 256;

    LinearQ l_iq{}, l_bf{};
    l_iq.probed_i8 = true;
    l_iq.probed_g8 = 256;
    l_bf.probed_i8 = false;
    assert(!linear_needs_bf16_x(&b, l_iq, act, "w_iq8r.weight"));
    assert(linear_needs_bf16_x(&b, l_bf, act, "w_bf16.weight"));
    /* Mismatched group (128 vs 256) must also require bf16 x. */
    l_iq.probed_g8 = 128;
    assert(linear_needs_bf16_x(&b, l_iq, act, "w_iq8r.weight"));
    std::printf("  -> linear_needs_bf16_x mixed-trunk guard OK\n");
}

void test_fc2_auto_col_shard() {
    auto run_fc2_case = [&](int64_t fc2_g8, bool expect_sharded) {
        RadBuilder b{};
        const char* pre = "layers.4";
        b.encs = {
            { "blk.4.ffn_latent_in.weight", mk_iq8r(256) },
            { "layers.4.routed_expert_down_proj.weight", mk_iq8r(256) },
            { "blk.4.ffn_latent_out.weight", mk_iq8r(fc2_g8) },
            { "layers.4.routed_expert_up_proj.weight", mk_iq8r(fc2_g8) },
            { "blk.4.ffn_up_shexp.weight", mk_iq8r(256) },
            { "blk.4.ffn_down_shexp.weight", mk_iq8r(256) },
            { "layers.4.shared_experts.w1.weight", mk_iq8r(256) },
            { "layers.4.shared_experts.w2.weight", mk_iq8r(256) },
            { "blk.4.ffn_gate_inp.weight", mk_bf16() },
            { "layers.4.router.weight", mk_bf16() },
            { "blk.4.ffn_up_exps.weight", mk_mxfp4() },
            { "blk.4.ffn_down_exps.weight", mk_mxfp4() },
            { "layers.4.experts.", mk_mxfp4() },
        };

        NemoChonkFfnShape s{};
        s.embd = 3072;
        s.dense_ff = 12288;
        s.experts = 4;
        s.top_k = 2;
        s.latent = 768;
        s.expert_ff = 512;
        s.shared_ff = 4096;
        s.route_scale = 2.0;
        s.clamp = 16.0;
        s.eps = 1e-5;

        Geom g{};
        g.n_embd = 3072;
        g.max_tok = 64;
        g.max_seqs = 4;
        g.world = 2;
        g.rank = 1;
        g.dtype = "bf16";
        g.act_dtype = RAD_BF16;
        g.eps = 1e-5;
        g.i8_group = 256;

        NemoChonkMoe::Config cfg{};
        cfg.combine = false;
        assert(NemoChonkMoe::configure_tp(s, 2, 1, true, &cfg) == RAD_OK);

        Names nm{};
        NemoChonkMoe::Wire w{};
        w.shortcut.x = decl_b(&b, "sc_x", RAD_BF16, { 64, 3072 });
        w.shortcut.q8 = decl_b(&b, "sc_q", RAD_I8, { 64, 3072 });
        w.shortcut.s8 = decl_b(&b, "sc_s", RAD_F32, { 64, 12 });
        w.shortcut.g8 = 256;
        w.shortcut.q8_fed = true;
        w.shortcut.q8_rot = true;
        w.in.x = decl_b(&b, "in_x", RAD_BF16, { 64, 3072 });
        w.in.q8 = decl_b(&b, "in_q", RAD_I8, { 64, 3072 });
        w.in.s8 = decl_b(&b, "in_s", RAD_F32, { 64, 12 });
        w.in.g8 = 256;
        w.in.q8_fed = true;
        w.in.q8_rot = true;
        w.out = decl_b(&b, "out", RAD_BF16, { 64, 3072 });
        assert(NemoChonkMoe::declare_wire(&b, nm, g, s, cfg, &w, false, fc2_g8) == RAD_OK);

        NemoChonkMoe moe{};
        assert(moe.declare(&b, nm, g, 4, s, cfg, w, pre) == RAD_OK);
        assert(moe.fc2_sharded == expect_sharded);
        const auto* wt = find_weight(b, "blk.4.ffn_latent_out.weight");
        assert(wt != nullptr);
        assert(wt->d.shard == (expect_sharded ? RAD_SHARD_COL : RAD_SHARD_NONE));
    };

    run_fc2_case(128, true);
    run_fc2_case(256, false);
    std::printf("  -> NemoChonkMoe auto fc2 col-shard (g8=128 sharded, g8=256 replicated) OK\n");
}

void test_moe_wire6_ln_ar_and_mx_slots() {
    RadBuilder b{};
    const char* pre = "layers.4";
    b.encs = {
        { "blk.4.ffn_latent_in.weight", mk_iq8r(256) },
        { "layers.4.routed_expert_down_proj.weight", mk_iq8r(256) },
        { "blk.4.ffn_latent_out.weight", mk_iq8r(128) },
        { "layers.4.routed_expert_up_proj.weight", mk_iq8r(128) },
        { "blk.4.ffn_up_shexp.weight", mk_iq8r(256) },
        { "blk.4.ffn_down_shexp.weight", mk_iq8r(256) },
        { "layers.4.shared_experts.w1.weight", mk_iq8r(256) },
        { "layers.4.shared_experts.w2.weight", mk_iq8r(256) },
        { "blk.4.ffn_gate_inp.weight", mk_bf16() },
        { "layers.4.router.weight", mk_bf16() },
        { "blk.4.ffn_up_exps.weight", mk_mxfp4() },
        { "blk.4.ffn_down_exps.weight", mk_mxfp4() },
        { "layers.4.experts.", mk_mxfp4() },
    };

    NemoChonkFfnShape s{};
    s.embd = 3072;
    s.dense_ff = 12288;
    s.experts = 64;
    s.top_k = 22;
    s.latent = 768;
    s.expert_ff = 512;
    s.shared_ff = 4096;
    s.route_scale = 2.0;
    s.clamp = 16.0;
    s.eps = 1e-5;

    Geom g{};
    g.n_embd = 3072;
    g.max_tok = 4096;
    g.max_seqs = 8;
    g.world = 2;
    g.rank = 0;
    g.dtype = "bf16";
    g.act_dtype = RAD_BF16;
    g.eps = 1e-5;
    g.i8_group = 256;
    g.wire_exact = false;
    g.wire_min_bytes = 36864;

    NemoChonkMoe::Config cfg{};
    cfg.combine = false;
    cfg.rows = 4096;
    assert(NemoChonkMoe::configure_tp(s, 2, 0, true, &cfg) == RAD_OK);

    Names nm{};
    NemoChonkMoe::Wire w{};
    w.shortcut.x = decl_b(&b, "sc_x", RAD_BF16, { 4096, 3072 });
    w.shortcut.q8 = decl_b(&b, "sc_q", RAD_I8, { 4096, 3072 });
    w.shortcut.s8 = decl_b(&b, "sc_s", RAD_F32, { 4096, 12 });
    w.shortcut.g8 = 256;
    w.shortcut.q8_fed = true;
    w.shortcut.q8_rot = true;
    w.in.x = decl_b(&b, "in_x", RAD_BF16, { 4096, 3072 });
    w.in.q8 = decl_b(&b, "in_q", RAD_I8, { 4096, 3072 });
    w.in.s8 = decl_b(&b, "in_s", RAD_F32, { 4096, 12 });
    w.in.g8 = 256;
    w.in.q8_fed = true;
    w.in.q8_rot = true;
    w.out = decl_b(&b, "out", RAD_BF16, { 4096, 3072 });
    assert(NemoChonkMoe::declare_wire(&b, nm, g, s, cfg, &w, false, 128) == RAD_OK);

    unsetenv("RADIANCE_NEMO_MX_MAX_SLOTS");
    NemoChonkMoe moe{};
    assert(moe.declare(&b, nm, g, 4, s, cfg, w, pre) == RAD_OK);
    /* Direct RAD_OP_OPT(wire=6) resolves for s.latent = 768 on stock libr4d.so. */
    assert(moe.ln_nq.op_arn != 0 && moe.ln_nq.op_arn6 != 0);
    assert(moe.ln_takes_ar(8) && moe.ln_takes_ar(4096));
    assert(moe.moe.mx_decode_max_rows == 32);
    std::printf("  -> NemoChonkMoe ln_nq kArAny (n=768 exact + wire=6) + top_k=22 mx_decode_max_rows==32 OK\n");
}

void test_wide_write_prefill_fusions() {
    WideResid::Config wc{};
    wc.streams = 3;
    wc.max_forget = 0.1;

    auto mk_geom = [](bool wire_exact, int world) {
        Geom g{};
        g.n_embd = 3072;
        g.n_head_all = 16;
        g.head_dim = 256;
        g.max_tok = 4096;
        g.max_seqs = 8;
        g.world = world;
        g.rank = 0;
        g.dtype = "bf16";
        g.act_dtype = RAD_BF16;
        g.eps = 1e-5;
        g.i8_group = 256;
        g.wire_exact = wire_exact;
        return g;
    };

    /* Case A: TP2 exact wire uses stock ar_wres_write_read_had_quant_i8g for M > 64 when (!u2 || red_u2). */
    {
        RadBuilder b{};
        b.undeclared.insert("wres_write_read_norm_had_quant_i8g");
        b.undeclared.insert("wres_write_read2_norm_had_quant_i8g");
        Names nm{};
        Geom g = mk_geom(true, 2);
        rad_buf S = decl_b(&b, "S", RAD_BF16, { 4096, 9216 }, RAD_BUF_PERSIST);
        rad_buf u = decl_b(&b, "u", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        rad_buf u2 = decl_b(&b, "u2", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        ActQ o1{};
        o1.x = decl_b(&b, "o1x", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        o1.q8 = decl_b(&b, "o1q", RAD_I8, { 4096, 3072 }, RAD_BUF_PERSIST);
        o1.s8 = decl_b(&b, "o1s", RAD_F32, { 4096, 12 }, RAD_BUF_PERSIST);
        o1.g8 = 256; o1.q8_fed = true; o1.q8_rot = true;
        WideWrite::NextRead nr{};
        nr.ports = 1;
        nr.r1 = decl_w(&b, "r1", RAD_F32, { 3 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        nr.w1 = decl_w(&b, "w1", RAD_F32, { 3072 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        nr.out1 = o1;
        nr.want_x1 = false;

        WideWrite ww{};
        WideWrite::Src ws{ "w.wl", "w.rl" };
        assert(ww.declare(&b, nm, g, wc, 0, "blk.0.w", ws, u, u2, S, true, &nr, true) == RAD_OK);
        assert(ww.op_ar_write_read != 0 && ww.op_ar_write_read_pf != 0);
        assert(ww.fused_read_rows() == 4096);

        RadCtx ctx{ &b };
        ww.step(&ctx, 1024);
        assert(ctx.issues.size() == 1);
        assert(b.op_of(ctx.issues[0].op)->op == "ar_wres_write_read_had_quant_i8g");
        assert(report_lint(lint_step(b, { &ctx })) == 0);

        /* Unreduced u2 (reduce_u2 == false) must NOT fuse into stock ar_wres_write_read_had_quant_i8g. */
        WideWrite ww_rep{};
        assert(ww_rep.declare(&b, nm, g, wc, 1, "blk.1.w", ws, u, u2, S, true, &nr, false) == RAD_OK);
        assert(ww_rep.op_ar_write_read_pf == 0);
        assert(ww_rep.fused_read_rows() == 64);
    }

    /* Case B: wht6 wire fallback uses local wres_write_read* after all_reduce when wht6 fused op is absent. */
    {
        RadBuilder b{};
        b.undeclared.insert("ar_wres_write_readout_wht6_rmsnorm");
        Names nm{};
        Geom g = mk_geom(false, 2);
        rad_buf S = decl_b(&b, "S", RAD_BF16, { 4096, 9216 }, RAD_BUF_PERSIST);
        rad_buf u = decl_b(&b, "u", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        rad_buf fh = decl_b(&b, "fh", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        WideWrite::NextRead nr{};
        nr.ports = 3;
        nr.r1 = decl_w(&b, "r_out", RAD_F32, { 3 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        nr.w1 = decl_w(&b, "w_out", RAD_F32, { 3072 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        nr.readout_y = fh;

        WideWrite ww{};
        WideWrite::Src ws{ "w.wl", "w.rl" };
        assert(ww.declare(&b, nm, g, wc, 63, "blk.63.w", ws, u, 0, S, true, &nr, false) == RAD_OK);
        assert(ww.op_ar_write_read != 0 && ww.op_ar_write_read_wht6_pf == 0 && ww.op_write_read != 0);
        assert(ww.fused_read_rows() == 4096);

        RadCtx ctx{ &b };
        ww.step(&ctx, 1024);
        assert(ctx.issues.size() == 2);
        assert(b.op_of(ctx.issues[0].op)->op == "all_reduce");
        assert(b.op_of(ctx.issues[1].op)->op == "wres_write_readout_rmsnorm");
        assert(report_lint(lint_step(b, { &ctx })) == 0);
    }

    /* Case C: TP2 wht6 fused prefill ops (1-port, 2-port, readout) skip pre_add_u2, all_reduce,
     * and local wres_write_read*, and respect RADIANCE_NEMO_WHT6_WRES_FUSE=0. */
    for (int ports : { 1, 2, 3 }) {
        unsetenv("RADIANCE_NEMO_WHT6_WRES_FUSE");
        RadBuilder b{};
        Names nm{};
        Geom g = mk_geom(false, 2);
        rad_buf S = decl_b(&b, "S", RAD_BF16, { 4096, 9216 }, RAD_BUF_PERSIST);
        rad_buf u = decl_b(&b, "u", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        rad_buf u2 = decl_b(&b, "u2", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        rad_buf fh = decl_b(&b, "fh", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        ActQ o1{}, o2{};
        o1.x = decl_b(&b, "o1x", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        o1.q8 = decl_b(&b, "o1q", RAD_I8, { 4096, 3072 }, RAD_BUF_PERSIST);
        o1.s8 = decl_b(&b, "o1s", RAD_F32, { 4096, 12 }, RAD_BUF_PERSIST);
        o1.g8 = 256; o1.q8_fed = true; o1.q8_rot = true;
        o2.x = decl_b(&b, "o2x", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        o2.q8 = decl_b(&b, "o2q", RAD_I8, { 4096, 3072 }, RAD_BUF_PERSIST);
        o2.s8 = decl_b(&b, "o2s", RAD_F32, { 4096, 12 }, RAD_BUF_PERSIST);
        o2.g8 = 256; o2.q8_fed = true; o2.q8_rot = true;
        WideWrite::NextRead nr{};
        nr.ports = ports;
        nr.r1 = decl_w(&b, "r1", RAD_F32, { 3 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        nr.w1 = decl_w(&b, "w1", RAD_F32, { 3072 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        if (ports == 3) {
            nr.readout_y = fh;
        } else {
            nr.out1 = o1;
            nr.want_x1 = false;
            if (ports == 2) {
                nr.r2 = decl_w(&b, "r2", RAD_F32, { 3 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
                nr.w2 = decl_w(&b, "w2", RAD_F32, { 3072 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
                nr.out2 = o2;
                nr.want_x2 = false;
            }
        }
        WideWrite ww{};
        WideWrite::Src ws{ "w.wl", "w.rl" };
        assert(ww.declare(&b, nm, g, wc, 0, "blk.0.w", ws, u, ports == 1 ? u2 : (rad_buf)0, S,
                          true, &nr, ports == 1) == RAD_OK);
        assert(ww.op_ar_write_read != 0 && ww.op_ar_write_read_wht6_pf != 0);
        assert(ww.op_pre_add_u2 == 0 && ww.op_ar_fallback == 0 && ww.op_write_read == 0);
        assert(ww.fused_read_rows() == 4096);

        const char* want_pf = (ports == 3) ? "ar_wres_write_readout_wht6_rmsnorm"
                            : (ports == 2) ? "ar_wres_write_read2_wht6_had_quant_i8g"
                                           : "ar_wres_write_read_wht6_had_quant_i8g";
        const char* want_dc = (ports == 3) ? "ar_wres_write_readout_rmsnorm"
                            : (ports == 2) ? "ar_wres_write_read2_norm_had_quant_i8g"
                                           : "ar_wres_write_read_norm_had_quant_i8g";
        {
            RadCtx ctx{ &b };
            ww.step(&ctx, 1024);
            assert(ctx.issues.size() == 1);
            assert(b.op_of(ctx.issues[0].op)->op == want_pf);
            assert(report_lint(lint_step(b, { &ctx })) == 0);
        }
        {
            RadCtx ctx{ &b };
            ww.step(&ctx, 16);
            assert(ctx.issues.size() == 1);
            assert(b.op_of(ctx.issues[0].op)->op == want_dc);
            assert(report_lint(lint_step(b, { &ctx })) == 0);
        }

        setenv("RADIANCE_NEMO_WHT6_WRES_FUSE", "0", 1);
        WideWrite ww_off{};
        assert(ww_off.declare(&b, nm, g, wc, 1, "blk.1.w", ws, u, 0, S, true, &nr, false) == RAD_OK);
        assert(ww_off.op_ar_write_read_wht6_pf == 0 && ww_off.op_ar_fallback != 0);
        unsetenv("RADIANCE_NEMO_WHT6_WRES_FUSE");
    }
    std::printf("  -> WideWrite prefill fusions (exact ARC2 + wht6 1/2/out fused + fallback) + lint_step OK\n");
}

void test_sdsa_mtp_pruning_and_l3_slicing() {
    RadBuilder b{};
    b.encs = {
        { "attn_qkv.weight", mk_iq8r(256) },
        { "wq.weight", mk_iq8r(256) },
        { "wk.weight", mk_iq8r(256) },
        { "wv.weight", mk_iq8r(256) },
        { "attn_idx_wq_b.weight", mk_iq8r(256) },
        { "indexer.wq_b.weight", mk_iq8r(256) },
        { "attn_output.weight", mk_iq8r(256) },
        { "wo.weight", mk_iq8r(256) },
        { "mtp.eh_proj.weight", mk_iq8r(256) },
        { "mtp_linear.weight", mk_iq8r(256) },
        { "mtp.draft_head.weight", mk_u2_head() },
    };
    b.shapes["mtp.draft_head.weight"] = { 131072, 3072 };

    Geom g{};
    g.n_embd = 3072;
    g.n_head_all = 16;
    g.head_dim = 256;
    g.n_vocab_all = 131072;
    g.n_vocab = 65536;
    g.vocab_off = 0;
    g.max_tok = 4096;
    g.max_ctx = 65536;
    g.max_seqs = 8;
    g.max_logit_rows = 32;
    g.max_spec = 3;
    g.world = 2;
    g.attn_world = 2;
    g.rank = 0;
    g.dtype = "bf16";
    g.act_dtype = RAD_BF16;
    g.eps = 1e-5;
    g.i8_group = 256;

    Names nm{ "mtp" };
    ActQ act{}, route{};
    act.x = decl_b(&b, "act_x", RAD_BF16, { 4096, 3072 });
    act.q8 = decl_b(&b, "act_q", RAD_I8, { 4096, 3072 });
    act.s8 = decl_b(&b, "act_s", RAD_F32, { 4096, 12 });
    act.g8 = 256; act.q8_fed = true; act.q8_rot = true;
    route.x = decl_b(&b, "rt_x", RAD_BF16, { 4096, 3072 });
    route.q8 = decl_b(&b, "rt_q", RAD_I8, { 4096, 3072 });
    route.s8 = decl_b(&b, "rt_s", RAD_F32, { 4096, 12 });
    route.g8 = 256; route.q8_fed = true; route.q8_rot = true;
    rad_buf branch = decl_b(&b, "branch", RAD_BF16, { 4096, 3072 });
    rad_buf sout = decl_b(&b, "sout", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
    rad_buf fh = decl_b(&b, "fh", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
    rad_buf logits = decl_b(&b, "logits", RAD_F32, { 32, 65536 }, RAD_BUF_PERSIST);
    rad_weight tok = decl_w(&b, "tok", RAD_BF16, { 65536, 3072 }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    rad_weight head = decl_w(&b, "head", RAD_I8, { 65536, 3072 }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());

    Sdsa::Wire sw{};
    sw.in = act;
    sw.out = branch;
    assert(Sdsa::declare_wire(&b, nm, g, &sw) == RAD_OK);

    Ml5Mtp mtp{};
    Ml5Mtp::Wire mw{};
    mw.final_hidden = fh;
    mw.logits = logits;
    mw.branch = branch;
    mw.sout = sout;
    mw.token = tok;
    mw.head = head;
    mw.lm_ckpt = "output.weight";
    mw.head_dtype = RAD_I8;
    mw.act = act;
    mw.route = route;
    assert(mtp.declare_inputs(&b, g, mw, 72) == RAD_OK);

    Sdsa sdsa{};
    Sdsa::Caches caches{};
    Sdsa::Config sc{};
    sc.fp8_kv = true;
    sc.reduce_out = false;
    sc.prune_history = true;
    assert(sdsa.declare(&b, nm, g, 72, sw, "mtp_layers.0.attention", &caches, sc) == RAD_OK);
    assert(mtp.declare_join(&b, false) == RAD_OK);
    assert(mtp.declare_head(&b, false) == RAD_OK);

    std::vector<int32_t> tok_ids(4096, 1), pos(4096, 0), slots(4096, 0);
    for (int i = 0; i < 4096; ++i) pos[i] = 61440 + i;
    std::vector<int32_t> bt(8 * 4096, 0);
    int32_t cu1[2] = { 0, 4096 };
    int32_t out_id1[1] = { 4095 };
    int32_t seq_ids8[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    int32_t seqused8[8] = { 512, 3000, 1024, 4096, 2500, 3100, 800, 1200 };
    int32_t cu8[9] = { 0, 3, 6, 9, 12, 15, 18, 21, 24 };
    int32_t draft_ids8[8] = { 2, 5, 8, 11, 14, 17, 20, 23 };

    auto mk_kv_batches = [&](int64_t pitch, std::vector<RadKVGroupBatch>& kvb) {
        kvb.assign(2, RadKVGroupBatch{});
        const rad_kvgroup kgs[2] = { caches.core, caches.index };
        for (int idx = 0; idx < 2; ++idx) {
            kvb[idx].group = kgs[idx];
            kvb[idx].slot_mapping = slots.data();
            kvb[idx].block_table = bt.data();
            kvb[idx].block_table_pitch = pitch;
            kvb[idx].seqused = seqused8;
        }
    };

    /* 1) 64K single-sequence prefill chunk: 64 MiB L3 cap slices 4096 rows into 16 x 256-row slices. */
    {
        std::vector<RadKVGroupBatch> kvb;
        mk_kv_batches(4096, kvb); /* 4096 * 16 = 65536 live_cols */
        RadBatch batch{};
        batch.n_tok = 4096;
        batch.n_seq = 1;
        batch.token_ids = tok_ids.data();
        batch.positions = pos.data();
        batch.cu_seqlens = cu1;
        batch.kv = kvb.data();
        batch.n_kv_groups = (int)kvb.size();

        RadCtx c_in{ &b, &batch }, c_sdsa{ &b, &batch };
        batch.draft_pass = -1;
        batch.n_out = 1;
        batch.out_ids = out_id1;
        mtp.step_inputs(&c_in, &batch);
        sdsa.step(&c_sdsa, &batch);
        int score_calls = 0;
        for (const auto& is : c_sdsa.issues) {
            if (b.op_of(is.op)->op == "dsa_token_score") {
                ++score_calls;
                assert(is.n == 256);
            }
        }
        assert(score_calls == 16);
        assert(report_lint(lint_step(b, { &c_in, &c_sdsa })) == 0);
    }

    /* 2) step_kv_only (non-final prefill chunk, n_draft_out == 0): zero mqa_attn_sparse issued. */
    {
        std::vector<RadKVGroupBatch> kvb;
        mk_kv_batches(4096, kvb);
        RadBatch batch{};
        batch.n_tok = 4096;
        batch.n_seq = 1;
        batch.draft_pass = -1;
        batch.n_draft_out = 0;
        batch.token_ids = tok_ids.data();
        batch.positions = pos.data();
        batch.cu_seqlens = cu1;
        batch.kv = kvb.data();
        batch.n_kv_groups = (int)kvb.size();

        RadCtx c{ &b, &batch };
        mtp.step_inputs(&c, &batch);
        sdsa.step_kv_only(&c, &batch);
        for (const auto& is : c.issues)
            assert(b.op_of(is.op)->op != "mqa_attn_sparse");
        assert(report_lint(lint_step(b, { &c })) == 0);
    }

    /* 3) step_history_tail1 + step_join_pruned (final prefill chunk / b=1 verify, sparse > 2048). */
    {
        std::vector<RadKVGroupBatch> kvb;
        mk_kv_batches(4096, kvb);
        RadBatch batch{};
        batch.n_tok = 4096;
        batch.n_seq = 1;
        batch.draft_pass = -1;
        batch.n_out = 1;
        batch.out_ids = out_id1;
        batch.n_draft_out = 1;
        batch.draft_out_ids = out_id1;
        batch.seq_ids = seq_ids8;
        batch.token_ids = tok_ids.data();
        batch.positions = pos.data();
        batch.cu_seqlens = cu1;
        batch.kv = kvb.data();
        batch.n_kv_groups = (int)kvb.size();

        RadCtx c{ &b, &batch };
        mtp.step_inputs(&c, &batch);
        sdsa.step_history_tail1(&c, &batch);
        mtp.step_join_pruned(&c, &batch);
        mtp.step_head(&c, &batch);
        bool saw_attn1 = false;
        for (const auto& is : c.issues) {
            if (b.op_of(is.op)->op == "mqa_attn_sparse") {
                saw_attn1 = true;
                assert(is.n == 1);
            }
        }
        assert(saw_attn1);
        assert(report_lint(lint_step(b, { &c })) == 0);
    }

    /* 4) step_history_pruned + step_join_pruned (c=8 verify T=24 -> S=8, both dense<=2048 and sparse>2048). */
    for (int64_t pitch : { (int64_t)64, (int64_t)256 }) {
        std::vector<RadKVGroupBatch> kvb;
        mk_kv_batches(pitch, kvb);
        RadBatch batch{};
        batch.n_tok = 24;
        batch.n_seq = 8;
        batch.draft_pass = -1;
        batch.n_out = 8;
        batch.out_ids = draft_ids8;
        batch.n_draft_out = 8;
        batch.draft_out_ids = draft_ids8;
        batch.seq_ids = seq_ids8;
        batch.token_ids = tok_ids.data();
        batch.positions = pos.data();
        batch.cu_seqlens = cu8;
        batch.kv = kvb.data();
        batch.n_kv_groups = (int)kvb.size();

        assert(sdsa.can_prune_history(&batch));
        RadCtx c{ &b, &batch };
        mtp.step_inputs(&c, &batch);
        sdsa.step_history_pruned(&c, &batch);
        mtp.step_join_pruned(&c, &batch);
        mtp.step_head(&c, &batch);
        bool saw_attn8 = false, saw_slots8 = false;
        int dense_prep_cnt = 0, kv_store_cnt = 0, idx_store_cnt = 0, dense_slots_cnt = 0;
        for (const auto& is : c.issues) {
            const std::string& on = b.op_of(is.op)->op;
            if (on == "mqa_attn_sparse") {
                saw_attn8 = true;
                assert(is.n == 8);
            }
            if (on == "sdsa_dense_prep") ++dense_prep_cnt;
            if (on == "kv_store_fp8ds") ++kv_store_cnt;
            if (on == "sdsa_idx_k_store_gate") ++idx_store_cnt;
            if (on == "sdsa_dense_slots") {
                ++dense_slots_cnt;
                /* Must pack S=8 contiguous proposal rows from pos_pruned/cu_part (T=24 > S=8). */
                if (is.n == 8) saw_slots8 = true;
            }
        }
        assert(saw_attn8);
        if (pitch == 64) {
            assert(dense_prep_cnt == 1 && kv_store_cnt == 0 && idx_store_cnt == 0 &&
                   dense_slots_cnt == 1 && saw_slots8);
        } else {
            assert(dense_prep_cnt == 0 && kv_store_cnt == 1 && idx_store_cnt == 1);
        }
        assert(report_lint(lint_step(b, { &c })) == 0);
    }

    /* 5) step_history_tail1 dense <= 2048 (T=8, pitch=64): fuses into 1 sdsa_dense_prep launch
     * and feeds row T-1 of slots/length into attention. */
    {
        std::vector<RadKVGroupBatch> kvb;
        mk_kv_batches(64, kvb);
        int32_t cu1_t[2] = { 0, 8 };
        int32_t out_id_t[1] = { 7 };
        RadBatch batch{};
        batch.n_tok = 8;
        batch.n_seq = 1;
        batch.draft_pass = -1;
        batch.n_out = 1;
        batch.out_ids = out_id_t;
        batch.n_draft_out = 1;
        batch.draft_out_ids = out_id_t;
        batch.seq_ids = seq_ids8;
        batch.token_ids = tok_ids.data();
        batch.positions = pos.data();
        batch.cu_seqlens = cu1_t;
        batch.kv = kvb.data();
        batch.n_kv_groups = (int)kvb.size();

        RadCtx c{ &b, &batch };
        mtp.step_inputs(&c, &batch);
        sdsa.step_history_tail1(&c, &batch);
        mtp.step_join_pruned(&c, &batch);
        mtp.step_head(&c, &batch);
        int dense_prep_cnt = 0, kv_store_cnt = 0, idx_store_cnt = 0, dense_slots_cnt = 0;
        bool saw_attn1 = false;
        for (const auto& is : c.issues) {
            const std::string& on = b.op_of(is.op)->op;
            if (on == "sdsa_dense_prep") ++dense_prep_cnt;
            if (on == "kv_store_fp8ds") ++kv_store_cnt;
            if (on == "sdsa_idx_k_store_gate") ++idx_store_cnt;
            if (on == "sdsa_dense_slots") ++dense_slots_cnt;
            if (on == "mqa_attn_sparse") {
                saw_attn1 = true;
                assert(is.n == 1);
                assert(is.opd[2].offset == 7 * Sdsa::kTopk && is.opd[2].rows == 1);
                assert(is.opd[3].offset == 7 && is.opd[3].rows == 1);
            }
        }
        assert(saw_attn1 && dense_prep_cnt == 1 && kv_store_cnt == 0 &&
               idx_store_cnt == 0 && dense_slots_cnt == 0);
        assert(report_lint(lint_step(b, { &c })) == 0);
    }
    std::printf("  -> Sdsa MTP history pruning (kv_only/tail1/pruned + dense_prep) + 64 MiB L3 slicing + lint_step OK\n");
}

void test_allg128_and_pack_ar3840() {
    for (int64_t tg8 : { (int64_t)256, (int64_t)128 }) {
        RadBuilder b{};
        const char* pre = "layers.4";
        b.encs = {
            { "blk.4.ffn_latent_in.weight", mk_iq8r(tg8) },
            { "layers.4.routed_expert_down_proj.weight", mk_iq8r(tg8) },
            { "blk.4.ffn_latent_out.weight", mk_iq8r(128) },
            { "layers.4.routed_expert_up_proj.weight", mk_iq8r(128) },
            { "blk.4.ffn_up_shexp.weight", mk_iq8r(tg8) },
            { "blk.4.ffn_down_shexp.weight", mk_iq8r(tg8) },
            { "layers.4.shared_experts.w1.weight", mk_iq8r(tg8) },
            { "layers.4.shared_experts.w2.weight", mk_iq8r(tg8) },
            { "blk.4.ffn_gate_inp.weight", mk_bf16() },
            { "layers.4.router.weight", mk_bf16() },
            { "blk.4.ffn_up_exps.weight", mk_mxfp4() },
            { "blk.4.ffn_down_exps.weight", mk_mxfp4() },
            { "layers.4.experts.", mk_mxfp4() },
        };

        NemoChonkFfnShape s{};
        s.embd = 3072;
        s.dense_ff = 12288;
        s.experts = 64;
        s.top_k = 22;
        s.latent = 768;
        s.expert_ff = 512;
        s.shared_ff = 4096;
        s.route_scale = 2.0;
        s.clamp = 16.0;
        s.eps = 1e-5;

        Geom g{};
        g.n_embd = 3072;
        g.max_tok = 1024;
        g.max_seqs = 8;
        g.world = 2;
        g.rank = 0;
        g.dtype = "bf16";
        g.act_dtype = RAD_BF16;
        g.eps = 1e-5;
        g.i8_group = tg8;
        g.wire_exact = false;
        g.wire_min_bytes = 36864;

        WideResid::Config wc{};
        wc.streams = 3;
        wc.max_forget = 0.1;

        NemoChonkMoe::Config cfg{};
        cfg.combine = false;
        cfg.rows = 1024;
        assert(NemoChonkMoe::configure_tp(s, 2, 0, true, &cfg) == RAD_OK);

        Names nm{};
        rad_buf S = decl_b(&b, "S", RAD_BF16, { 1024, 9216 }, RAD_BUF_PERSIST);
        rad_buf rd = decl_b(&b, "rd", RAD_BF16, { 1024, 3072 });
        rad_buf y = decl_b(&b, "y", RAD_BF16, { 1024, 3072 }, RAD_BUF_PERSIST);
        ActQ act{}, route{};
        act.x = decl_b(&b, "act_x", RAD_BF16, { 1024, 3072 }, RAD_BUF_PERSIST);
        act.q8 = decl_b(&b, "act_q", RAD_I8, { 1024, 3072 }, RAD_BUF_PERSIST);
        act.s8 = decl_b(&b, "act_s", RAD_F32, { 1024, 3072 / tg8 }, RAD_BUF_PERSIST);
        act.g8 = tg8; act.q8_fed = true; act.q8_rot = true;
        route.x = decl_b(&b, "rt_x", RAD_BF16, { 1024, 3072 }, RAD_BUF_PERSIST);
        route.q8 = decl_b(&b, "rt_q", RAD_I8, { 1024, 3072 }, RAD_BUF_PERSIST);
        route.s8 = decl_b(&b, "rt_s", RAD_F32, { 1024, 3072 / tg8 }, RAD_BUF_PERSIST);
        route.g8 = tg8; route.q8_fed = true; route.q8_rot = true;

        NemoChonkMoe::Wire w{};
        w.shortcut = route;
        w.in = act;
        w.out = y;
        assert(NemoChonkMoe::declare_wire(&b, nm, g, s, cfg, &w, false, 128, tg8) == RAD_OK);

        WideRead ffn_rd{};
        WideRead::Src rsrc{ "layers.4.ffn_connection.reader.read_logit", "layers.4.ffn_norm.weight" };
        assert(ffn_rd.declare_weights(&b, nm, g, wc, 4, "blk.4.ffn_read", rsrc) == RAD_OK);

        NemoChonkMoe moe{};
        moe.shared_own_reduce = false;
        moe.fc2_own_reduce = false;
        assert(moe.declare_pre_ar(&b, nm, g, 4, s, cfg, w, pre) == RAD_OK);

        WideWrite mix_w{};
        WideWrite::NextRead mix_nr{};
        mix_nr.ports = 1;
        mix_nr.r1 = ffn_rd.logit;
        mix_nr.w1 = ffn_rd.gain;
        mix_nr.out1 = act;
        mix_nr.want_x1 = false;
        WideWrite::Src wsrc{ "layers.4.attn.writer.write_logit", "layers.4.attn.writer.discount.retention_logit" };
        assert(mix_w.declare(&b, nm, g, wc, 4, "blk.4.attn_write", wsrc, y, 0, S, true, &mix_nr) == RAD_OK);
        assert(ffn_rd.declare(&b, nm, g, wc, 4, "blk.4.ffn_read", rsrc, S, rd, act, false, true) == RAD_OK);

        NemoChonkMoe::PackAr3840Desc pk{};
        pk.u = y;
        pk.S = S;
        pk.wl = mix_w.wl;
        pk.rl = mix_w.rl;
        pk.r1 = ffn_rd.logit;
        pk.w1 = ffn_rd.gain;
        pk.ffn_out = act;
        pk.streams = wc.streams;
        pk.max_forget = wc.max_forget;
        pk.want_x1 = false;
        assert(moe.declare_post_ar(&b, nm, pre, &pk) == RAD_OK);

        assert(moe.shared.op_up_relu2_i8g != 0);
        if (tg8 == 128) {
            assert(moe.shared.up_relu2_rows == 64);
            assert(moe.op_fc1_qfp8 != 0);
        } else {
            assert(moe.shared.up_relu2_rows == 16);
            assert(moe.op_fc1_qfp8 == 0);
        }
        assert(moe.op_pack_ar3840 != 0);

        /* T = 4 decode/verify: uses packed 3840 collective + gemm_nt_q_relu2_had_i8g (g128 and IQ8R g256). */
        {
            int32_t cu[2] = { 0, 4 };
            RadBatch batch{};
            batch.n_tok = 4;
            batch.n_seq = 1;
            batch.cu_seqlens = cu;
            RadCtx c{ &b, &batch };
            moe.step_pre_ar(&c, &batch);
            assert(moe.takes_pack_ar3840(4));
            moe.step_post_ar(&c, &batch);
            bool saw_pack = false, saw_up_r2 = false;
            for (const auto& is : c.issues) {
                const std::string& on = b.op_of(is.op)->op;
                if (on == "ar_wres_write_read_moe_gather_norm_had_quant_i8g") saw_pack = true;
                if (on == "gemm_nt_q_relu2_had_i8g") saw_up_r2 = true;
            }
            assert(saw_pack);
            assert(saw_up_r2);
            assert(report_lint(lint_step(b, { &c })) == 0);
        }

        /* T = 48 (> mx_decode_max_rows=32, <= 64): on g128 also exercises gemm_nt_q_quant_fp8. */
        {
            int32_t cu[2] = { 0, 48 };
            RadBatch batch{};
            batch.n_tok = 48;
            batch.n_seq = 1;
            batch.cu_seqlens = cu;
            RadCtx c{ &b, &batch };
            moe.step_pre_ar(&c, &batch);
            moe.step_post_ar(&c, &batch);
            bool saw_fc1_fp8 = false;
            for (const auto& is : c.issues)
                if (b.op_of(is.op)->op == "gemm_nt_q_quant_fp8") saw_fc1_fp8 = true;
            assert(saw_fc1_fp8 == (tg8 == 128));
            assert(report_lint(lint_step(b, { &c })) == 0);
        }

        /* T = 1024 prefill: falls back cleanly from packed 3840 to mix_write + wire=6 ln_nq. */
        {
            int32_t cu[2] = { 0, 1024 };
            RadBatch batch{};
            batch.n_tok = 1024;
            batch.n_seq = 1;
            batch.cu_seqlens = cu;
            RadCtx c{ &b, &batch };
            moe.step_pre_ar(&c, &batch);
            assert(!moe.takes_pack_ar3840(1024));
            mix_w.step(&c, 1024);
            if (1024 > mix_w.fused_read_rows()) ffn_rd.step(&c, 1024);
            moe.step_post_ar(&c, &batch);
            bool saw_arn6 = false;
            for (const auto& is : c.issues)
                if (is.op == moe.ln_nq.op_arn6) saw_arn6 = true;
            assert(saw_arn6);
            assert(report_lint(lint_step(b, { &c })) == 0);
        }
    }
    std::printf("  -> allg128 (gemm_nt_q_relu2_had_i8g + gemm_nt_q_quant_fp8) + packed 3840 AR + lint_step OK\n");
}

void test_sdsa_tp2_row_shard() {
#ifdef _WIN32
    /* Brilliance: the fused o_q epilogue is off by default on Windows (rad_block_sdsa.h); this test
     * checks the sharded fused path's declarations, so it turns the epilogue on. */
    setenv("RADIANCE_NEMO_SDSA_FUSED_OQ", "1", 1);
#endif
    for (int rank : { 0, 1 }) {
        RadBuilder b{};
        b.encs = {
            { "attn_qkv.weight", mk_iq8r(128) },
            { "wq.weight", mk_iq8r(128) },
            { "wk.weight", mk_iq8r(128) },
            { "wv.weight", mk_iq8r(128) },
            { "attn_idx_wq_b.weight", mk_iq8r(128) },
            { "indexer.wq_b.weight", mk_iq8r(128) },
            { "attn_output.weight", mk_iq8r(128) },
            { "wo.weight", mk_iq8r(128) },
        };

        Geom g{};
        g.n_embd = 3072;
        g.n_head_all = 16;
        g.head_dim = 256;
        g.max_tok = 4096;
        g.max_ctx = 65536;
        g.max_seqs = 8;
        g.world = 2;
        g.attn_world = 2;
        g.rank = rank;
        g.dtype = "bf16";
        g.act_dtype = RAD_BF16;
        g.eps = 1e-5;
        g.i8_group = 128;

        Names nm{};
        ActQ act{};
        act.x = decl_b(&b, "act_x", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        act.q8 = decl_b(&b, "act_q", RAD_I8, { 4096, 3072 }, RAD_BUF_PERSIST);
        act.s8 = decl_b(&b, "act_s", RAD_F32, { 4096, 24 }, RAD_BUF_PERSIST);
        act.g8 = 128; act.q8_fed = true; act.q8_rot = true;
        rad_buf out = decl_b(&b, "out", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);

        Sdsa::Wire sw{};
        sw.in = act;
        sw.out = out;
        unsetenv("RADIANCE_NEMO_SDSA_ROW_SHARD");
        assert(Sdsa::declare_wire(&b, nm, g, &sw) == RAD_OK);
        assert(sw.q_sh != 0 && sw.o_sh_q8 != 0 && sw.o_sh_s8 != 0);

        Sdsa sdsa{};
        Sdsa::Caches caches{};
        Sdsa::Config sc{};
        sc.fp8_kv = true;
        sc.reduce_out = false;
        assert(sdsa.declare(&b, nm, g, 5, sw, "layers.5.attention", &caches, sc) == RAD_OK);
        assert(sdsa.op_q_exch != 0 && sdsa.op_attn_sh_oq != 0 && sdsa.op_o_exch != 0);

        std::vector<int32_t> pos(4096, 0), slots(4096, 0), bt(4096, 0);
        for (int i = 0; i < 4096; ++i) pos[i] = 8192 + i;
        RadKVGroupBatch kvb[2] = {};
        kvb[0].group = caches.core;  kvb[0].slot_mapping = slots.data(); kvb[0].block_table = bt.data(); kvb[0].block_table_pitch = 1024;
        kvb[1].group = caches.index; kvb[1].slot_mapping = slots.data(); kvb[1].block_table = bt.data(); kvb[1].block_table_pitch = 1024;

        for (int64_t T : { (int64_t)4096, (int64_t)513 }) {
            int32_t cu[2] = { 0, (int32_t)T };
            RadBatch batch{};
            batch.n_tok = T;
            batch.n_seq = 1;
            batch.positions = pos.data();
            batch.cu_seqlens = cu;
            batch.kv = kvb;
            batch.n_kv_groups = 2;

            RadCtx c{ &b, &batch };
            sdsa.step(&c, &batch);
            const int64_t expect_rn = (rank == 0) ? (T / 2) : (T - T / 2);
            const int64_t expect_sh = (T + 1) / 2;
            bool saw_q = false, saw_a = false, saw_o = false;
            for (const auto& is : c.issues) {
                const auto* ro = b.op_of(is.op);
                if (ro->op == "sdsa_tp2_q_exchange") {
                    saw_q = true;
                    assert(is.n == T && is.opd[1].rows == expect_sh);
                }
                if (ro->op == "mqa_attn_sparse") {
                    saw_a = true;
                    assert(is.n == expect_rn);
                    assert(op_param_i(*ro, "heads") == 16);
                }
                if (ro->op == "sdsa_tp2_o_exchange_i8g") {
                    saw_o = true;
                    assert(is.n == T && is.opd[0].rows == expect_sh && is.opd[1].rows == expect_sh);
                }
            }
            assert(saw_q && saw_a && saw_o);
            assert(report_lint(lint_step(b, { &c })) == 0);
        }

        /* With row-sharding disabled, M=128 must use fused mqa_attn_sparse (o_q/o_scale),
         * not unfused nemo_mqa_attn_sparse. */
        if (rank == 0) {
            setenv("RADIANCE_NEMO_SDSA_ROW_SHARD", "0", 1);
            int32_t cu[2] = { 0, 128 };
            RadBatch batch{};
            batch.n_tok = 128;
            batch.n_seq = 1;
            batch.positions = pos.data();
            batch.cu_seqlens = cu;
            batch.kv = kvb;
            batch.n_kv_groups = 2;
            RadCtx c{ &b, &batch };
            sdsa.step(&c, &batch);
            bool saw_pf_oq = false, saw_nemo_pf = false;
            for (const auto& is : c.issues) {
                const auto* ro = b.op_of(is.op);
                if (is.op == sdsa.op_attn_pf_oq && ro->op == "mqa_attn_sparse") saw_pf_oq = true;
                if (ro->op == "nemo_mqa_attn_sparse") saw_nemo_pf = true;
            }
            assert(saw_pf_oq && !saw_nemo_pf);
            assert(report_lint(lint_step(b, { &c })) == 0);
            unsetenv("RADIANCE_NEMO_SDSA_ROW_SHARD");
        }
    }
#ifdef _WIN32
    unsetenv("RADIANCE_NEMO_SDSA_FUSED_OQ");
#endif
    std::printf("  -> Sdsa TP2 query-row sharding (even 4096 + odd 513, rank 0/1) + fused pf o_q + lint_step OK\n");
}

void test_flash422b_declare_tp4_tp8() {
    const std::string pat =
        "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
    std::string sharing;
    for (size_t i = 0; i < pat.size(); ++i) {
        if (i) sharing += ",";
        sharing += (pat[i] == '*') ? "full" : "off";
    }
    std::vector<std::pair<std::string, std::string>> kvs = {
        { "hybrid_layer_pattern", pat },
        { "layer_naming_convention", "megatron" },
        { "ffn_type", "squared_relu" },
        { "squared_relu_tanh_clamp_scale", "16.0" },
        { "tied_embeddings", "0" },
        { "nope", "nope" },
        { "residual.wide_residual.num_residuals", "3" },
        { "residual.wide_residual.wide_embedding", "0" },
        { "residual.wide_residual.retention.max_forget", "0.1" },
        { "gdp.n_qk_heads", "40" },
        { "gdp.n_v_heads", "40" },
        { "gdp.qk_head_dim", "128" },
        { "gdp.v_head_dim", "64" },
        { "gdp.conv_kernel_size", "4" },
        { "gdp.output_gate", "mamba2" },
        { "gdp.decay.activation", "softplus" },
        { "gdp.decay.lower_bound", "-20.0" },
        { "gdp.num_householder", "3" },
        { "dsa.topk", "2048" },
        { "dsa.n_heads", "8" },
        { "dsa.head_dim", "128" },
        { "dsa.rope_head_dim", "0" },
        { "dsa.norm_eps", "1e-6" },
        { "dsa.sharing", sharing },
        { "dsa.ssmax_scaling", "0" },
        { "moe.num_experts", "512" },
        { "moe.num_experts_per_tok", "10" },
        { "moe.routed_scale", "3.16" },
        { "moe.expert_hidden_dim", "7168" },
        { "moe.num_shared_experts", "1" },
        { "moe.expert_latent_dim", "1536" },
        { "moe.expert_latent_rms_norm", "1" },
        { "moe.shortcut_moe_pos1", "1" },
        { "moe.renorm_strategy", "NORMALIZED_SIGMOID" },
        { "moe.use_load_balancing_bias", "1" },
        { "moe.router_bias_space", "logit" },
        { "mtp.n_layers", "1" },
        { "mtp.depth", "3" },
        { "mtp.norm_strategy", "megatron" },
        { "mtp.is_moe", "1" },
        { "mtp.nope", "nope" },
        { "mtp.dsa.topk", "2048" },
        { "mtp.dsa.n_heads", "8" },
        { "mtp.dsa.head_dim", "128" },
        { "mtp.dsa.rope_head_dim", "0" },
        { "mtp.dsa.norm_eps", "1e-6" },
    };
    std::vector<const char*> kk, vv;
    for (const auto& kv : kvs) { kk.push_back(kv.first.c_str()); vv.push_back(kv.second.c_str()); }

    RadModelMeta meta{};
    meta.arch_id = "mistrallarge5";
    meta.n_layers = 92;
    meta.n_embd = 5632;
    meta.n_head = 32;
    meta.n_head_kv = 1;
    meta.head_dim = 256;
    meta.n_ff = 22528;
    meta.n_vocab = 262144;
    meta.n_ctx_train = 1048576;
    meta.rms_eps = 1e-5f;
    meta.rope_theta = 10000.0f;
    meta.rope_scale = 1.0f;
    meta.n_kv = (int)kk.size();
    meta.kv_key = kk.data();
    meta.kv_val = vv.data();

    RadArchProbe pr{};
    assert(nemochonk_ktq::probe(&meta, &pr) == RAD_OK);
    assert(pr.chain_pays == RAD_CHAIN_ALWAYS && pr.kv_fp8_ok == 1 && pr.draft_depth == 3);

    RadEncoding id_enc{};
    rad_enc_clear(&id_enc);
    rad_enc_copy_str(id_enc.scheme, "plain");
    rad_enc_add_plane(&id_enc, "codes", RAD_I32, 1, 1);

    auto run_case = [&](int world, bool tp4_gdp_i8, bool shortlist_mtp, bool wire_exact,
                        int64_t meta_parts) {
        auto lkvs = kvs;
        if (meta_parts > 0) lkvs.push_back({ "mtp.draft_vocab_parts", std::to_string(meta_parts) });
        std::vector<const char*> lkk, lvv;
        for (const auto& kv : lkvs) { lkk.push_back(kv.first.c_str()); lvv.push_back(kv.second.c_str()); }
        RadModelMeta lmeta = meta;
        lmeta.n_kv = (int)lkk.size();
        lmeta.kv_key = lkk.data();
        lmeta.kv_val = lvv.data();

        RadBuilder b{};
        auto add_enc = [&](const std::string& k, RadEncoding e) {
            b.encs.push_back({ k, e });
        };
        add_enc("token_embd.weight", mk_bf16());
        add_enc("mtp.eh_proj.weight", mk_iq8r(256));
        add_enc("mtp_linear.weight", mk_iq8r(256));
        if (shortlist_mtp) {
            add_enc("mtp.draft_head.weight", mk_u2_head());
            add_enc("mtp.draft_vocab.ids", id_enc);
            b.shapes["mtp.draft_head.weight"] = { 131072, 5632 };
            b.shapes["mtp.draft_vocab.ids"] = { 131072 };
        }
        add_enc("ffn_up.weight", mk_iq8r(256));
        add_enc("ffn_down.weight", mk_iq8r(256));
        add_enc("ffn_up_shexp.weight", mk_iq8r(256));
        add_enc("ffn_down_shexp.weight", mk_iq8r(128));
        add_enc("ffn_latent_in.weight", mk_iq8r(256));
        add_enc("ffn_latent_out.weight", mk_iq8r(128));
        add_enc("ffn_gate_inp.weight", mk_bf16());
        add_enc("ffn_up_exps.weight", mk_mxfp4());
        add_enc("ffn_down_exps.weight", mk_mxfp4());
        add_enc("gdp_in.weight", mk_iq8r(256));
        add_enc("gdp_out.weight", tp4_gdp_i8 ? mk_iq8r(128) : mk_bf16());
        add_enc("attn_qkv.weight", mk_iq8r(256));
        add_enc("attn_idx_wq_b.weight", mk_iq8r(256));
        add_enc("attn_output.weight", mk_iq8r(256));
        /* Must come after attn_output.weight because RadBuilder matches b.encs by substring. */
        add_enc("output.weight", mk_iq8r(128));

        RadBuildCtx ctx{};
        ctx.world_size = world;
        ctx.rank = 0;
        ctx.max_tok = 2048;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 8;
        ctx.max_spec = 3;
        ctx.kv_dtype = RAD_F8E4M3;
        ctx.tp_wire_lossy = wire_exact ? 0 : 1;

        unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");
        unsetenv("RADIANCE_NEMO_MTP_SHARD_EH");
        assert(nemochonk_ktq::declare(&b, &lmeta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(m.s.n_gdp == 40 && m.s.n_sdsa == 12 && m.s.n_dense == 4 && m.s.n_moe == 36);
        assert(m.s.idx_heads == 8 && m.s.moe.router_bias_logit);
        assert(m.s.gdp.decay_lower_bound == -20.0);
        assert(m.sff_g8 == 128 && m.have_mtp);
        /* Sequential MTP gates shortcut_moe / sn off. */
        assert(!m.mtp_shortcut_moe && m.mtp.sn == 0);
        assert(m.mtp_moe_wire.shortcut.x == m.act.x);
        assert(find_weight(b, "mtp.blk.92.route_norm.weight") == nullptr);
        /* C3: omitted mtp.draft_vocab_parts defaults to 2 so TP4/TP8 fail closed on shortlists;
         * explicit mtp.draft_vocab_parts >= world enables sharded logit_rerank. */
        const int64_t expect_parts = meta_parts > 0 ? meta_parts : 2;
        assert(m.draft_vocab_parts == expect_parts);
        if (shortlist_mtp) {
            assert(m.mtp.q2 && m.mtp.shortlist_rows == 131072);
            const bool expect_rerank = (expect_parts >= world) && ((expect_parts % world) == 0);
            assert((m.mtp.dhead.op_drerank != 0) == expect_rerank);
        }

        int n_clamp_a = 0, n_nemo_chunk = 0, n_logit_topk = 0, n_logit_scatter = 0, n_logit_fused = 0;
        int n_ln_hq_5632 = 0, n_ar_ln4 = 0, n_stock_ar_lossy = 0, n_ar_wht6_decl = 0, n_ar_ln6_decl = 0;
        for (const auto& o : b.ops) {
            if (o.op == "nemo_gdp_clamp_a") ++n_clamp_a;
            if (o.op == "nemo_gdp_chunk") {
                assert(op_param_f(o, "decay_lower_bound") == -20.0);
                ++n_nemo_chunk;
            }
            if (o.op == "nemo_router_sigmoid_topk") {
                assert(op_param_i(o, "bias_logit") == 1);
                ++n_logit_topk;
            }
            if (o.op == "nemo_router_sigmoid_topk_scatter") {
                assert(op_param_i(o, "bias_logit") == 1);
                ++n_logit_scatter;
            }
            if (o.op == "nemo_router_sigmoid_gemm_topk_scatter") {
                assert(op_param_i(o, "bias_logit") == 1);
                ++n_logit_fused;
            }
            if (o.op == "layernorm_had_quant_i8g" && op_param_i(o, "n") == 5632)
                ++n_ln_hq_5632;
            if (o.op == "ar_rmsnorm_had_quant_i8g" && op_param_i(o, "world_size") == world &&
                op_param_i(o, "wire") == 0 && op_param_i(o, "group") == 128)
                ++n_ar_ln4;
            if (o.op == "all_reduce" && op_param_i(o, "exact") == 0)
                ++n_stock_ar_lossy;
            if ((o.op == "ar_wres_write_read_wht6_had_quant_i8g" ||
                 o.op == "ar_wres_write_read2_wht6_had_quant_i8g" ||
                 o.op == "ar_wres_write_readout_wht6_rmsnorm") &&
                op_param_i(o, "world_size") == world)
                ++n_ar_wht6_decl;
            if (o.op == "ar_rmsnorm_had_quant_i8g" && op_param_i(o, "world_size") == world &&
                op_param_i(o, "wire") == 6)
                ++n_ar_ln6_decl;
        }
        assert(n_clamp_a == 0);
        assert(n_nemo_chunk == 40);
        assert(n_logit_topk == 37);
        assert(n_logit_scatter == 37);
        assert(n_logit_fused == 37);
        assert(n_ln_hq_5632 == 13); /* 12 trunk SDSA + 1 MTP SDSA */
        if ((world == 4 || world == 8) && wire_exact) assert(n_ar_ln4 >= 36);
        /* Stock libr4d all_reduce rejects exact=0 at world_size=8; TP8 --tp-wire wht6 must keep
         * all stock all_reduce fallbacks exact=1 while declaring OOT world_size=8 WHT6 kernels. */
        if (world == 8) assert(n_stock_ar_lossy == 0);
        if (!wire_exact) {
            assert(n_ar_wht6_decl >= 92);
            assert(n_ar_ln6_decl >= 36);
        }

        /* Native bounded-decay prefill (nemo_gdp_chunk, zero clamp_a) and decode fused22
         * (nemo_gdp_update_rsplit on TP4 H=10 gdp_i8 AND BF16-out on TP4 BF16 / TP8 H=5). */
        int n_gdp = 0, n_moe = 0, n_xp_links = 0;
        const MoeQKTQ* last_moe = nullptr;
        for (const auto& lay : m.layers) {
            if (lay.bl.mixer == 'M') {
                ++n_gdp;
                assert(lay.gdp.op_chunk != 0 && b.op_of(lay.gdp.op_chunk)->op == "nemo_gdp_chunk");
                assert(lay.gdp.op_update_fused22 != 0);
                const auto* f22 = b.op_of(lay.gdp.op_update_fused22);
                assert(f22 && f22->op == "nemo_gdp_update_rsplit");
                assert(op_param_f(*f22, "decay_lower_bound") == -20.0);
                assert(std::fabs(op_param_f(*f22, "norm_eps") - 1e-5) < 1e-9);
                if (world == 4 && tp4_gdp_i8) {
                    assert(lay.gdp.out.probed_i8 && lay.gdp.out.probed_g8 == 128);
                    assert(!lay.gdp.f22_bf16_out);
                } else {
                    assert(lay.gdp.f22_bf16_out);
                }
            }
            if (lay.bl.ffn == 'E') {
                ++n_moe;
                assert(lay.moe.shared.sharded);
                assert(lay.moe.shared.n_ff == 7168 / world);
                /* fc2 sharded only when (1536 % (world * 128)) == 0: true on TP4, false on TP8. */
                assert(lay.moe.fc2_sharded == (world == 4));
                assert(lay.moe.moe.xp.n_parts == 4);
                assert(!lay.moe.moe.glm_router.w_bf16);
                assert(lay.moe.moe.xp.sigmoid == 1 && lay.moe.moe.xp.router_f32 == 1);
                assert(lay.moe.moe.xp.score_bias != 0);
                if (lay.moe.moe.xp_next != nullptr) ++n_xp_links;
                last_moe = &lay.moe.moe;
            }
        }
        assert(n_gdp == 40 && n_moe == 36 && n_xp_links == 36);
        assert(last_moe != nullptr && last_moe->xp_next == &m.mtp_moe.moe);
        assert(m.dense_wire.ff.x == 0 && m.moe_wire.sff.x == 0);
        if (world == 8) assert(m.gdp_wire.o.q8 == 0 && m.gdp_wire.o.s8 == 0 && m.gdp_wire.o.q == 0);
        assert(m.mtp_moe.shared.sharded && m.mtp_moe.shared.n_ff == 7168 / world);
        assert(m.mtp_moe.fc2_sharded == (world == 4));
        /* Quantized eh_proj requires local N = (E / world) % 128 == 0 (#1598):
         * Flash-422B (E=5632) shards on TP4 (1408 % 128 == 0) and stays replicated on TP8 (704). */
        if (world == 4) {
            assert(m.mtp.eh_sharded && m.mtp.eh_part != 0 && m.mtp.op_eh_ag != 0);
        } else {
            assert(!m.mtp.eh_sharded && m.mtp.eh_part == 0 && m.mtp.op_eh_ag == 0);
        }

        /* TP8 36K-element one-shot AR crossover: TP8 caps n=5632 fused AR at 6 rows, packed
         * 5632+1536=7168 AR at 5 rows, and latent n=1536 gather AR at 24 rows, falling through
         * to fused WHT6 (wire=wht6) or stock two-shot all_reduce (wire=exact) above the cap.
         * TP4 keeps the full 64-row cap untouched. */
        const int64_t expect_wr_cap   = (world == 8) ? 6  : 64;
        const int64_t expect_pack_cap = (world == 8) ? 5  : 64;
        const int64_t expect_lat_cap  = (world == 8) ? 24 : 64;
        for (const auto& lay : m.layers) {
            if (lay.mix_write.op_ar_write_read)
                assert(lay.mix_write.ar_write_max_rows == expect_wr_cap);
            if (lay.ffn_write.op_ar_write_read)
                assert(lay.ffn_write.ar_write_max_rows == expect_wr_cap);
            if (lay.bl.ffn == 'E') {
                assert(lay.moe.pack_ar3840_max_rows == expect_pack_cap);
                assert(lay.moe.lat_gather_ar_max_rows == expect_lat_cap);
            }
        }

        /* Full-step lint_step check on Flash TP4 & TP8 (decode T=4, batched T=16, prefill T=1024). */
        std::vector<int32_t> tok_ids(1024, 1), pos(1024, 0), slots(1024, 0), bt(8 * 64, 0);
        int32_t cu1[2] = { 0, 4 }, cu_pf[2] = { 0, 1024 }, out1[1] = { 3 }, seq0[1] = { 0 };
        int32_t seqused1[1] = { 64 }, ctx_len1[1] = { 64 }, n_acc1[1] = { 0 }, st_idx[8] = {};
        std::vector<RadKVGroupBatch> kvb;
        const rad_kvgroup kgs[4] = { m.gdp_state, m.gdp_conv, m.sdsa_caches.core, m.sdsa_caches.index };
        for (rad_kvgroup kg : kgs) {
            if (!kg) continue;
            RadKVGroupBatch kb{};
            kb.group = kg;
            kb.slot_mapping = slots.data();
            kb.block_table = bt.data();
            kb.block_table_pitch = 64;
            kb.seqused = seqused1;
            kb.state_index = st_idx;
            kb.state_index_pitch = 4;
            kvb.push_back(kb);
        }
        for (int64_t T : { (int64_t)4, (int64_t)16, (int64_t)1024 }) {
            cu1[1] = (int32_t)T;
            out1[0] = (int32_t)(T - 1);
            seqused1[0] = (int32_t)std::max<int64_t>(64, T);
            ctx_len1[0] = (T == 1024) ? 0 : 64;
            RadBatch batch{};
            batch.n_tok = T;
            batch.n_seq = 1;
            batch.phase = (T == 1024) ? RAD_PHASE_PREFILL : RAD_PHASE_DECODE;
            batch.max_q_len = (int32_t)T;
            batch.draft_pass = 0;
            batch.n_out = 1;
            batch.out_ids = out1;
            batch.n_draft_out = 1;
            batch.draft_out_ids = out1;
            batch.seq_ids = seq0;
            batch.token_ids = tok_ids.data();
            batch.positions = pos.data();
            batch.cu_seqlens = (T == 1024) ? cu_pf : cu1;
            batch.ctx_lens = ctx_len1;
            batch.num_accepted = n_acc1;
            batch.kv = kvb.data();
            batch.n_kv_groups = (int)kvb.size();
            RadCtx sc{ &b, &batch };
            nemochonk_ktq::step(&sc, &batch);
            assert(sc.step_fail.empty());
            if (T == 4) {
                int n_f22_iss = 0, n_f22_bf16 = 0, n_conv_iss = 0;
                for (const auto& is : sc.issues) {
                    const std::string& on = b.op_of(is.op)->op;
                    if (on == "nemo_gdp_update_rsplit" && is.opd.size() == 22) {
                        ++n_f22_iss;
                        if (is.opd[20].kind == RAD_OPK_NONE && is.opd[21].kind == RAD_OPK_NONE)
                            ++n_f22_bf16;
                    }
                    if (on == "ple_conv") ++n_conv_iss;
                }
                assert(n_f22_iss == 40 && n_conv_iss == 0);
                if (world == 4 && tp4_gdp_i8) assert(n_f22_bf16 == 0);
                else                          assert(n_f22_bf16 == 40);
            }
            if (T == 1024) {
                int n_chunk_iss = 0, n_clamp_iss = 0, n_wht6_iss = 0, n_ln6_iss = 0, n_ar_iss = 0;
                for (const auto& is : sc.issues) {
                    const auto* op = b.op_of(is.op);
                    const std::string& on = op->op;
                    if (on == "nemo_gdp_chunk") ++n_chunk_iss;
                    if (on == "nemo_gdp_clamp_a") ++n_clamp_iss;
                    if (on == "ar_wres_write_read_wht6_had_quant_i8g" ||
                        on == "ar_wres_write_read2_wht6_had_quant_i8g" ||
                        on == "ar_wres_write_readout_wht6_rmsnorm")
                        ++n_wht6_iss;
                    if (on == "ar_rmsnorm_had_quant_i8g" && op_param_i(*op, "wire") == 6)
                        ++n_ln6_iss;
                    if (on == "all_reduce") ++n_ar_iss;
                }
                assert(n_chunk_iss == 40 && n_clamp_iss == 0);
                if (!wire_exact && (world == 4 || world == 8)) {
                    assert(n_wht6_iss >= 92);
                    assert(n_ln6_iss == 36);
                    /* Only the vocab-sharded embedding exact all_reduce runs; all 92 trunk and
                     * 36 latent prefill collectives stay on fused OOT WHT6 kernels. */
                    assert(n_ar_iss == 1);
                }
            }
            if (world == 8 && T == 16) {
                int n_oneshot_wres = 0, n_wht6_iss = 0, n_local_wres = 0, n_ar = 0, n_lat_ar = 0;
                for (const auto& is : sc.issues) {
                    const std::string& on = b.op_of(is.op)->op;
                    if (on == "ar_wres_write_read_norm_had_quant_i8g" ||
                        on == "ar_wres_write_read2_norm_had_quant_i8g" ||
                        on == "ar_wres_write_readout_rmsnorm" ||
                        on == "ar_wres_write_read_moe_gather_norm_had_quant_i8g")
                        ++n_oneshot_wres;
                    if (on == "ar_wres_write_read_wht6_had_quant_i8g" ||
                        on == "ar_wres_write_read2_wht6_had_quant_i8g" ||
                        on == "ar_wres_write_readout_wht6_rmsnorm")
                        ++n_wht6_iss;
                    if (on == "wres_write_read_norm_had_quant_i8g" ||
                        on == "wres_write_read2_norm_had_quant_i8g" ||
                        on == "wres_write_readout_rmsnorm")
                        ++n_local_wres;
                    if (on == "all_reduce") ++n_ar;
                    if (on == "ar_moe_gather_rmsnorm_had_quant_i8g") ++n_lat_ar;
                }
                assert(n_oneshot_wres == 0);
                assert(n_lat_ar == 36);
                if (wire_exact) {
                    assert(n_wht6_iss == 0);
                    assert(n_local_wres >= 80);
                    assert(n_ar >= 80);
                } else {
                    /* With pf_lo = 7 on Flash TP8 WHT6, T=16 routes through fused WHT6 collectives. */
                    assert(n_wht6_iss >= 92);
                    assert(n_local_wres == 0);
                    assert(n_ar == 1);
                }
            }
            assert(report_lint(lint_step(b, { &sc })) == 0);
        }
    };

    run_case(4, false, false, false, 0);
    run_case(4, true,  true,  true,  0);
    run_case(4, true,  true,  true,  8);
    run_case(8, false, false, false, 0);
    run_case(8, false, true,  true,  8);
    std::printf("  -> NemoChonk-Flash-422B full declare + lint_step (TP4/TP8, C3 fail-closed/explicit, fc2, ln_nq) OK\n");
}

void test_flash422b_sdsa_mtp_seq_and_l3_multi_seq() {
    for (int world : { 4, 8 }) {
        for (bool fuse_join : { true, false }) {
            RadBuilder b{};
            if (!fuse_join) {
                b.undeclared.insert("mtp_ar_join_norm_had_quant_i8g");
                b.undeclared.insert("mtp_join_norm_had_quant_i8g");
            }
            b.encs = {
                { "attn_qkv.weight", mk_iq8r(256) },
                { "wq.weight", mk_iq8r(256) },
                { "wk.weight", mk_iq8r(256) },
                { "wv.weight", mk_iq8r(256) },
                { "attn_idx_wq_b.weight", mk_iq8r(256) },
                { "indexer.wq_b.weight", mk_iq8r(256) },
                { "attn_output.weight", mk_iq8r(256) },
                { "wo.weight", mk_iq8r(256) },
                { "mtp.eh_proj.weight", mk_iq8r(256) },
                { "mtp_linear.weight", mk_iq8r(256) },
                { "mtp.draft_head.weight", mk_u2_head() },
            };
            b.shapes["mtp.draft_head.weight"] = { 262144, 5632 };

            const int64_t E = 5632, n_heads = 32, idx_heads = 8;
            Geom g{};
            g.n_embd = E;
            g.n_head_all = n_heads;
            g.head_dim = 256;
            g.n_vocab_all = 262144;
            g.n_vocab = 262144 / world;
            g.vocab_off = 0;
            g.max_tok = 4096;
            g.max_ctx = 65536;
            g.max_seqs = 8;
            g.max_logit_rows = 32;
            g.max_spec = 3;
            g.world = world;
            g.attn_world = world;
            g.rank = 0;
            g.dtype = "bf16";
            g.act_dtype = RAD_BF16;
            g.eps = 1e-5;
            g.i8_group = 256;

            Names nm{ "mtp" };
            ActQ act{};
            act.x = decl_b(&b, "act_x", RAD_BF16, { 4096, E });
            act.q8 = decl_b(&b, "act_q", RAD_I8, { 4096, E });
            act.s8 = decl_b(&b, "act_s", RAD_F32, { 4096, E / 256 });
            act.g8 = 256; act.q8_fed = true; act.q8_rot = true;
            rad_buf branch = decl_b(&b, "branch", RAD_BF16, { 4096, E });
            rad_buf sout = decl_b(&b, "sout", RAD_BF16, { 4096, E }, RAD_BUF_PERSIST);
            rad_buf fh = decl_b(&b, "fh", RAD_BF16, { 4096, E }, RAD_BUF_PERSIST);
            rad_buf logits = decl_b(&b, "logits", RAD_F32, { 32, g.n_vocab }, RAD_BUF_PERSIST);
            rad_weight tok = decl_w(&b, "tok", RAD_BF16, { g.n_vocab, E }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
            rad_weight head = decl_w(&b, "head", RAD_I8, { g.n_vocab, E }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());

            Sdsa::Wire sw{};
            sw.in = act;
            sw.out = branch;
            assert(Sdsa::declare_wire(&b, nm, g, &sw, idx_heads) == RAD_OK);

            Ml5Mtp mtp{};
            Ml5Mtp::Wire mw{};
            mw.final_hidden = fh;
            mw.logits = logits;
            mw.branch = branch;
            mw.sout = sout;
            mw.token = tok;
            mw.head = head;
            mw.lm_ckpt = "output.weight";
            mw.head_dtype = RAD_I8;
            mw.act = act;
            mw.shortcut_moe = false;
            assert(mtp.declare_inputs(&b, g, mw, 92) == RAD_OK);
            assert(mtp.sn == 0 && mtp.route_nq.op_norm == 0);

            Sdsa sdsa{};
            Sdsa::Caches caches{};
            Sdsa::Config sc{};
            sc.fp8_kv = true;
            sc.reduce_out = false;
            sc.prune_history = true;
            sc.idx_heads = idx_heads;
            assert(sdsa.declare(&b, nm, g, 92, sw, "mtp_layers.0.attention", &caches, sc) == RAD_OK);
            assert(sdsa.op_qnorm_hq != 0 && sdsa.idx_heads == 8);
            assert(mtp.declare_join(&b, false) == RAD_OK);
            assert(mtp.declare_head(&b, false) == RAD_OK);
            assert((mtp.op_join_ar_fused != 0) == fuse_join);

            std::vector<int32_t> tok_ids(4096, 1), pos(4096, 0), slots(4096, 0), bt(8 * 4096, 0);
            for (int i = 0; i < 4096; ++i) pos[i] = 61440 + i;
            int32_t cu1[2] = { 0, 4096 }, cu2[3] = { 0, 2048, 4096 }, out1[1] = { 4095 };
            int32_t seq_ids8[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
            int32_t seqused8[8] = { 512, 3000, 1024, 4096, 2500, 3100, 800, 1200 };
            int32_t cu8[9] = { 0, 3, 6, 9, 12, 15, 18, 21, 24 };
            int32_t draft_ids8[8] = { 2, 5, 8, 11, 14, 17, 20, 23 };
            RadKVGroupBatch kvb[2] = {};
            const rad_kvgroup kgs[2] = { caches.core, caches.index };
            for (int i = 0; i < 2; ++i) {
                kvb[i].group = kgs[i];
                kvb[i].slot_mapping = slots.data();
                kvb[i].block_table = bt.data();
                kvb[i].block_table_pitch = 4096;
                kvb[i].seqused = seqused8;
            }

            /* Multi-seq (S=2, T=4096, live_cols=65536) L3 slicing must pick matching fill op. */
            {
                RadBatch batch{};
                batch.n_tok = 4096; batch.n_seq = 2; batch.draft_pass = -1;
                batch.n_out = 1; batch.out_ids = out1;
                batch.token_ids = tok_ids.data(); batch.positions = pos.data();
                batch.cu_seqlens = cu2; batch.kv = kvb; batch.n_kv_groups = 2;
                RadCtx c{ &b, &batch };
                mtp.step_inputs(&c, &batch);
                sdsa.step(&c, &batch);
                int score_calls = 0;
                int64_t fill_step = 0;
                for (const auto& is : c.issues) {
                    const auto* ro = b.op_of(is.op);
                    if (ro->op == "fill") fill_step = -(int64_t)op_param_f(*ro, "value");
                    if (ro->op == "dsa_token_score") {
                        ++score_calls;
                        assert(is.n == 256);
                    }
                }
                assert(score_calls == 16 && fill_step == 256);
                assert(report_lint(lint_step(b, { &c })) == 0);
            }

            /* SDSA kv_only, tail1, and pruned with sequential MTP (!shortcut_moe). */
            {
                RadBatch batch{};
                batch.n_tok = 4096; batch.n_seq = 1; batch.draft_pass = -1; batch.n_draft_out = 0;
                batch.token_ids = tok_ids.data(); batch.positions = pos.data();
                batch.cu_seqlens = cu1; batch.kv = kvb; batch.n_kv_groups = 2;
                RadCtx c{ &b, &batch };
                mtp.step_inputs(&c, &batch);
                sdsa.step_kv_only(&c, &batch);
                assert(report_lint(lint_step(b, { &c })) == 0);
            }
            {
                RadBatch batch{};
                batch.n_tok = 4096; batch.n_seq = 1; batch.draft_pass = -1;
                batch.n_out = 1; batch.out_ids = out1;
                batch.n_draft_out = 1; batch.draft_out_ids = out1;
                batch.seq_ids = seq_ids8;
                batch.token_ids = tok_ids.data(); batch.positions = pos.data();
                batch.cu_seqlens = cu1; batch.kv = kvb; batch.n_kv_groups = 2;
                RadCtx c{ &b, &batch };
                mtp.step_inputs(&c, &batch);
                sdsa.step_history_tail1(&c, &batch);
                mtp.step_join_pruned(&c, &batch);
                mtp.step_head(&c, &batch);
                assert(report_lint(lint_step(b, { &c })) == 0);
            }
            {
                kvb[0].block_table_pitch = 256;
                kvb[1].block_table_pitch = 256;
                RadBatch batch{};
                batch.n_tok = 24; batch.n_seq = 8; batch.draft_pass = -1;
                batch.n_out = 8; batch.out_ids = draft_ids8;
                batch.n_draft_out = 8; batch.draft_out_ids = draft_ids8;
                batch.seq_ids = seq_ids8;
                batch.token_ids = tok_ids.data(); batch.positions = pos.data();
                batch.cu_seqlens = cu8; batch.kv = kvb; batch.n_kv_groups = 2;
                assert(sdsa.can_prune_history(&batch));
                RadCtx c{ &b, &batch };
                mtp.step_inputs(&c, &batch);
                sdsa.step_history_pruned(&c, &batch);
                mtp.step_join_pruned(&c, &batch);
                mtp.step_head(&c, &batch);
                assert(report_lint(lint_step(b, { &c })) == 0);
            }
        }
    }
    std::printf("  -> Flash-422B SDSA kv_only/tail1/pruned + sequential MTP + S=2 L3 slicing (TP4/TP8) OK\n");
}

void test_flash422b_sdsa_tpn_row_shard() {
#ifdef _WIN32
    /* Brilliance: as in test_sdsa_tp2_row_shard, the sharded path needs the fused o_q epilogue, off by
     * default on Windows. */
    setenv("RADIANCE_NEMO_SDSA_FUSED_OQ", "1", 1);
#endif
    for (int world : { 4, 8 }) {
        const int64_t E = 5632, n_heads = 32, local_q = (n_heads * 256) / world;
        RadBuilder b{};
        b.encs = {
            { "attn_qkv.weight", mk_iq8r(128) },
            { "wq.weight", mk_iq8r(128) },
            { "wk.weight", mk_iq8r(128) },
            { "wv.weight", mk_iq8r(128) },
            { "attn_idx_wq_b.weight", mk_iq8r(128) },
            { "indexer.wq_b.weight", mk_iq8r(128) },
            { "attn_output.weight", mk_iq8r(128) },
            { "wo.weight", mk_iq8r(128) },
        };
        Geom g{};
        g.n_embd = E; g.n_head_all = n_heads; g.head_dim = 256;
        g.max_tok = 4096; g.max_ctx = 65536; g.max_seqs = 8;
        g.world = world; g.attn_world = world; g.rank = 1;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.eps = 1e-5; g.i8_group = 128;

        Names nm{};
        ActQ act{};
        act.x = decl_b(&b, "act_x", RAD_BF16, { 4096, E }, RAD_BUF_PERSIST);
        act.q8 = decl_b(&b, "act_q", RAD_I8, { 4096, E }, RAD_BUF_PERSIST);
        act.s8 = decl_b(&b, "act_s", RAD_F32, { 4096, E / 128 }, RAD_BUF_PERSIST);
        act.g8 = 128; act.q8_fed = true; act.q8_rot = true;
        rad_buf out = decl_b(&b, "out", RAD_BF16, { 4096, E }, RAD_BUF_PERSIST);

        Sdsa::Wire sw{};
        sw.in = act; sw.out = out;
        unsetenv("RADIANCE_NEMO_SDSA_ROW_SHARD");
        assert(Sdsa::declare_wire(&b, nm, g, &sw, 8) == RAD_OK);
        Sdsa sdsa{};
        Sdsa::Caches caches{};
        Sdsa::Config sc{};
        sc.fp8_kv = true; sc.reduce_out = false; sc.idx_heads = 8;
        assert(sdsa.declare(&b, nm, g, 5, sw, "layers.5.attention", &caches, sc) == RAD_OK);
        assert(sdsa.op_q_exch != 0 && sdsa.op_attn_sh_oq != 0 && sdsa.op_o_exch != 0);
        assert(b.op_of(sdsa.op_q_exch)->op == "sdsa_tp_q_exchange");
        assert(b.op_of(sdsa.op_o_exch)->op == "sdsa_tp_o_exchange_i8g");

        std::vector<int32_t> pos(4096, 0), slots(4096, 0), bt(4096, 0);
        RadKVGroupBatch kvb[2] = {};
        kvb[0].group = caches.core;  kvb[0].slot_mapping = slots.data(); kvb[0].block_table = bt.data(); kvb[0].block_table_pitch = 1024;
        kvb[1].group = caches.index; kvb[1].slot_mapping = slots.data(); kvb[1].block_table = bt.data(); kvb[1].block_table_pitch = 1024;

        /* Even T=1024 shards cleanly; odd T=513 falls back without sdsa_tp_q_exchange. */
        for (int64_t T : { (int64_t)1024, (int64_t)513 }) {
            int32_t cu[2] = { 0, (int32_t)T };
            RadBatch batch{};
            batch.n_tok = T; batch.n_seq = 1;
            batch.positions = pos.data(); batch.cu_seqlens = cu;
            batch.kv = kvb; batch.n_kv_groups = 2;
            RadCtx c{ &b, &batch };
            sdsa.step(&c, &batch);
            bool saw_q = false, saw_o = false;
            for (const auto& is : c.issues) {
                const auto* ro = b.op_of(is.op);
                if (ro->op == "sdsa_tp_q_exchange") {
                    saw_q = true;
                    assert(is.n == T && op_param_i(*ro, "local_q") == local_q);
                }
                if (ro->op == "sdsa_tp_o_exchange_i8g") saw_o = true;
            }
            assert(saw_q == (T == 1024) && saw_o == (T == 1024));
            assert(report_lint(lint_step(b, { &c })) == 0);
        }
    }
#ifdef _WIN32
    unsetenv("RADIANCE_NEMO_SDSA_FUSED_OQ");
#endif
    std::printf("  -> Flash-422B SDSA TP4/TP8 row-sharding (even 1024 sharded, odd 513 fallback) OK\n");
}

void test_flash422b_mxfp4_up_mod4_and_stock_fallbacks() {
    auto mk_moe_wire = [](RadBuilder* b, int64_t D, int64_t rows, int64_t n_exp, int64_t top_k,
                          int64_t n_ff, bool want_eff_x) {
        MoeQKTQ::Wire mw{};
        mw.x = decl_b(b, "mx", RAD_BF16, { rows, D });
        mw.h.x = decl_b(b, "hx", RAD_BF16, { rows, D });
        mw.logits = decl_b(b, "mlog", RAD_F32, { rows, n_exp });
        mw.ids = decl_b(b, "mids", RAD_I32, { rows, top_k });
        mw.ew = decl_b(b, "mew", RAD_F32, { rows, top_k });
        mw.eoff = decl_b(b, "meoff", RAD_I32, { n_exp + 1 });
        mw.ecnt = decl_b(b, "mecnt", RAD_I32, { n_exp });
        mw.sorted = decl_b(b, "msort", RAD_I32, { rows * top_k });
        mw.inv = decl_b(b, "minv", RAD_I32, { rows * top_k });
        mw.egu = decl_b(b, "megu", RAD_BF16, { rows * top_k, n_ff });
        if (want_eff_x) mw.eff.x = decl_b(b, "meffx", RAD_BF16, { rows * top_k, n_ff });
        mw.eff.q = decl_b(b, "meffq", RAD_F8E4M3, { rows * top_k, n_ff });
        mw.eff.s = decl_b(b, "meffs", RAD_F32, { rows * top_k, (n_ff + 31) / 32 });
        mw.eff.group = 32;
        mw.eff.ue8m0 = true;
        mw.edn = decl_b(b, "medn", RAD_BF16, { rows * top_k, D });
        mw.moe = decl_b(b, "mmoe", RAD_BF16, { rows, D });
        return mw;
    };

    /* 1) MXFP4 up allowed up to K=1536 (mx_up_max_rows==8), down decoupled above K=1536. */
    for (int64_t D : { (int64_t)1536, (int64_t)1792 }) {
        RadBuilder b{};
        b.encs = {
            { "blk.0.ffn_gate_inp.weight", mk_bf16() },
            { "blk.0.ffn_up_exps.", mk_mxfp4() },
            { "blk.0.ffn_down_exps.", mk_mxfp4() },
        };
        Geom g{};
        g.n_embd = D; g.max_tok = 64; g.max_seqs = 4; g.world = 1; g.rank = 0;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.eps = 1e-5; g.i8_group = 128;
        MoeQKTQ::Src ms{};
        ms.cfg.n_expert_all = 64; ms.cfg.n_expert = 64; ms.cfg.top_k = 10; ms.cfg.n_ff_exp = 768;
        ms.cfg.rows = 64; ms.cfg.ungated = 1; ms.cfg.sigmoid_router = 1;
        ms.cfg.relu2_limit = 16.0;
        ms.cfg.allow_mxfp4 = 1; ms.cfg.expert_mx = 1;
        ms.router = "blk.0.ffn_gate_inp.weight";
        ms.router_bias = "blk.0.exp_probs_b.bias";
        ms.experts = "layers.0.experts";
        ms.expert_up = "w1";
        ms.expert_down = "w2";
        MoeQKTQ::Wire mw = mk_moe_wire(&b, D, 64, 64, 10, 768, false);
        mw.h.q = decl_b(&b, "hq", RAD_F8E4M3, { 64, D });
        mw.h.s = decl_b(&b, "hs", RAD_F32, { 64, (D + 31) / 32 });
        mw.h.group = 32;
        mw.h.ue8m0 = true;
        MoeQKTQ moe{};
        unsetenv("RADIANCE_NEMO_MX_MAX_SLOTS");
        Names nm_mx{};
        assert(moe.declare(&b, nm_mx, g, 0, mw, ms, false, false) == RAD_OK);
        if (D == 1536) {
            assert(moe.mx_up_max_rows == 8 && moe.mx_down_max_rows == 16);
        } else {
            assert(moe.mx_up_max_rows == 0 && moe.mx_down_max_rows == 16);
        }
    }

    /* 2) Ungated 4-class KTQ experts dispatch moe_ktq_up_mod4 (20 operands) + moe_ktq_down_mod4. */
    {
        RadBuilder b{};
        const int64_t D = 128, F = 256;
        const int64_t wq[4] = { 256, 128, 256, 128 };
        for (int e = 0; e < 4; ++e) {
            RadEncoding eu{}, ed{};
            assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, F, D, &eu) == RAD_OK);
            assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, D, F, &ed) == RAD_OK);
            char nm[64];
            std::snprintf(nm, sizeof nm, "blk.0.ffn_up_exps.%d.weight", e);
            b.encs.push_back({ nm, eu });
            std::snprintf(nm, sizeof nm, "blk.0.ffn_down_exps.%d.weight", e);
            b.encs.push_back({ nm, ed });
        }
        b.encs.push_back({ "blk.0.ffn_gate_inp.weight", mk_bf16() });
        Geom g{};
        g.n_embd = D; g.max_tok = 8; g.max_seqs = 2; g.world = 1; g.rank = 0;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.eps = 1e-5; g.i8_group = 128;
        MoeQKTQ::Src ms{};
        ms.cfg.n_expert_all = 4; ms.cfg.n_expert = 4; ms.cfg.top_k = 2; ms.cfg.n_ff_exp = F;
        ms.cfg.n_ff_exp_full = F;
        ms.cfg.rows = 8; ms.cfg.ungated = 1; ms.cfg.sigmoid_router = 1; ms.cfg.expert_ktqi = 1;
        for (int q = 0; q < 4; ++q) { ms.cfg.ff_lo4[q] = 0; ms.cfg.ff_hi4[q] = wq[q]; }
        ms.router = "blk.0.ffn_gate_inp.weight";
        ms.router_bias = "blk.0.exp_probs_b.bias";
        ms.experts = "layers.0.experts";
        ms.expert_up = "w1";
        ms.expert_down = "w2";
        MoeQKTQ::Wire mw = mk_moe_wire(&b, D, 8, 4, 2, F, false);
        MoeQKTQ moe{};
        Names nm_up4{};
        assert(moe.declare(&b, nm_up4, g, 0, mw, ms, false, false) == RAD_OK);
        assert(moe.ktq_up_mod4);
        const auto* up4 = find_op(b, "moe_ktq_up_mod4");
        const auto* dn4 = find_op(b, "moe_ktq_down_mod4");
        assert(up4 != nullptr && dn4 != nullptr);
        RadBatch batch{};
        batch.n_tok = 4;
        batch.n_seq = 1;
        RadCtx ctx{ &b, &batch };
        moe.step(&ctx, &batch);
        bool saw_up4 = false, saw_dn4 = false;
        for (const auto& is : ctx.issues) {
            const auto* ro = b.op_of(is.op);
            if (ro->op == "moe_ktq_up_mod4") {
                saw_up4 = true;
                assert(is.opd.size() == KTQI_UP4_N_OPD);
            }
            if (ro->op == "moe_ktq_down_mod4") saw_dn4 = true;
        }
        assert(saw_up4 && saw_dn4);
    }

    /* 3) Stock fallbacks: wres_read_had_quant_i8g, wres_read_had_quant_i8g_dual,
     * and gdp_gate_norm_had_quant_i8g when OOT ops are undeclared. */
    {
        RadBuilder b{};
        b.undeclared.insert("wres_read_norm_had_quant_i8g");
        b.undeclared.insert("wres_read2_norm_had_quant_i8g");
        Geom g{};
        g.n_embd = 5632; g.max_tok = 64; g.max_seqs = 4; g.world = 4; g.rank = 0;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.eps = 1e-5; g.i8_group = 128;
        WideResid::Config wc{};
        wc.streams = 3; wc.max_forget = 0.1;
        rad_buf S = decl_b(&b, "S", RAD_BF16, { 64, 5632 * 3 }, RAD_BUF_PERSIST);
        rad_buf rd = decl_b(&b, "rd", RAD_BF16, { 64, 5632 });
        ActQ o1{}, o2{};
        o1.x = decl_b(&b, "o1x", RAD_BF16, { 64, 5632 });
        o1.q8 = decl_b(&b, "o1q", RAD_I8, { 64, 5632 });
        o1.s8 = decl_b(&b, "o1s", RAD_F32, { 64, 5632 / 128 });
        o1.g8 = 128; o1.q8_fed = true; o1.q8_rot = true;
        o2.x = decl_b(&b, "o2x", RAD_BF16, { 64, 5632 });
        o2.q8 = decl_b(&b, "o2q", RAD_I8, { 64, 5632 });
        o2.s8 = decl_b(&b, "o2s", RAD_F32, { 64, 5632 / 128 });
        o2.g8 = 128; o2.q8_fed = true; o2.q8_rot = true;
        Names nm{};
        WideRead r1{}, r2{};
        assert(r1.declare(&b, nm, g, wc, 0, "blk.0.r1", { "r1.l", "r1.g" }, S, rd, o1, false, true) == RAD_OK);
        assert(r2.declare(&b, nm, g, wc, 0, "blk.0.r2", { "r2.l", "r2.g" }, S, rd, o2, false, true) == RAD_OK);
        assert(r1.op_fused_i8 != 0 && b.op_of(r1.op_fused_i8)->op == "wres_read_had_quant_i8g");
        WideRead2 rr{};
        assert(rr.declare(&b, g, wc, S, r1, r2, o1, o2) == RAD_OK);
        assert(rr.op != 0 && b.op_of(rr.op)->op == "wres_read_had_quant_i8g_dual");
    }
    {
        /* Fallback when nemo_gdp_chunk and gdp_post_had_quant_i8g are absent and fused22 is off:
         * falls back to stock gdp_gate_norm_had_quant_i8g + stock gdp_chunk with lower_bound. */
        RadBuilder b{};
        b.undeclared.insert("gdp_post_had_quant_i8g");
        b.undeclared.insert("nemo_gdp_chunk");
        b.encs = {
            { "blk.0.gdp_in.weight", mk_iq8r(256) },
            { "layers.0.attention.wq.weight", mk_iq8r(256) },
            { "layers.0.attention.wk.weight", mk_iq8r(256) },
            { "layers.0.attention.wv.weight", mk_iq8r(256) },
            { "layers.0.attention.wo_gate.weight", mk_iq8r(256) },
            { "layers.0.attention.w_decay.weight", mk_bf16() },
            { "layers.0.attention.w_beta.weight", mk_bf16() },
            { "blk.0.gdp_out.weight", mk_iq8r(128) },
            { "layers.0.attention.wo.weight", mk_iq8r(128) },
        };
        Geom g{};
        g.n_embd = 5632; g.max_tok = 64; g.max_seqs = 4; g.world = 4; g.rank = 0;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.eps = 1e-5; g.i8_group = 256;
        GdpQ::Config cfg{};
        cfg.n_head_all = 40; cfg.n_head = 10; cfg.head_k = 128; cfg.head_v = 64;
        cfg.conv_width = 4; cfg.householder = 3; cfg.norm_eps = 1e-5;
        cfg.decay_lower_bound = -20.0;
        Names nm{};
        GdpQ::Wire w{};
        w.h.x = decl_b(&b, "act_x", RAD_BF16, { 64, 5632 });
        w.h.q8 = decl_b(&b, "act_q8", RAD_I8, { 64, 5632 });
        w.h.s8 = decl_b(&b, "act_s8", RAD_F32, { 64, 5632 / 256 });
        w.h.g8 = 256; w.h.q8_fed = true; w.h.q8_rot = true;
        w.out = decl_b(&b, "branch", RAD_BF16, { 64, 5632 });
        RadKVGroupDecl sdecl{};
        sdecl.kind = RAD_KV_LINEAR; sdecl.dtype = RAD_F32; sdecl.n_head_kv = cfg.n_head;
        sdecl.state_dim[0] = cfg.head_v; sdecl.state_dim[1] = cfg.head_k;
        RadKVGroupDecl cdecl{};
        cdecl.kind = RAD_KV_CONV; cdecl.dtype = RAD_BF16; cdecl.n_head_kv = 1;
        cdecl.head_dim = cfg.conv_dim(); cdecl.conv_width = cfg.conv_width;
        assert(GdpQ::buffers(&b, nm, g, cfg, &w, true, 128) == RAD_OK);
        setenv("RADIANCE_NEMO_GDP_FUSED22", "0", 1);
        GdpQ gdp{};
        assert(gdp.declare(&b, nm, g, cfg, 0, rad_decl_kv_group(&b, "gdp_s", &sdecl),
                           rad_decl_kv_group(&b, "gdp_c", &cdecl), w,
                           GdpQ::Src::from(nm, "layers.0.attention")) == RAD_OK);
        unsetenv("RADIANCE_NEMO_GDP_FUSED22");
        assert(gdp.op_post_i8 != 0 && b.op_of(gdp.op_post_i8)->op == "gdp_gate_norm_had_quant_i8g");
        assert(gdp.op_chunk != 0 && b.op_of(gdp.op_chunk)->op == "gdp_chunk");
        assert(op_param_f(*b.op_of(gdp.op_chunk), "lower_bound") == -20.0);
        assert(gdp.op_update_fused22 == 0);
    }
    {
        /* Stock-only fallback (no libr4d_nemochonk ops): bounded decay passes lower_bound
         * directly to stock gdp_update and gdp_chunk (including fused22 at g=128);
         * unbounded decay omits lower_bound. */
        RadBuilder b{};
        b.undeclared.insert("gdp_post_had_quant_i8g");
        b.undeclared.insert("nemo_gdp_update_rsplit");
        b.undeclared.insert("nemo_gdp_chunk");
        b.encs = {
            { "blk.0.gdp_in.weight", mk_iq8r(256) },
            { "layers.0.attention.wq.weight", mk_iq8r(256) },
            { "layers.0.attention.wk.weight", mk_iq8r(256) },
            { "layers.0.attention.wv.weight", mk_iq8r(256) },
            { "layers.0.attention.wo_gate.weight", mk_iq8r(256) },
            { "layers.0.attention.w_decay.weight", mk_bf16() },
            { "layers.0.attention.w_beta.weight", mk_bf16() },
            { "blk.0.gdp_out.weight", mk_iq8r(128) },
            { "layers.0.attention.wo.weight", mk_iq8r(128) },
        };
        Geom g{};
        g.n_embd = 5632; g.max_tok = 64; g.max_seqs = 4; g.world = 4; g.rank = 0;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.eps = 1e-5; g.i8_group = 256;
        GdpQ::Config cfg{};
        cfg.n_head_all = 40; cfg.n_head = 10; cfg.head_k = 128; cfg.head_v = 64;
        cfg.conv_width = 4; cfg.householder = 3; cfg.norm_eps = 1e-5;
        cfg.decay_lower_bound = -20.0;
        Names nm{};
        GdpQ::Wire w{};
        w.h.x = decl_b(&b, "act_x", RAD_BF16, { 64, 5632 });
        w.h.q8 = decl_b(&b, "act_q8", RAD_I8, { 64, 5632 });
        w.h.s8 = decl_b(&b, "act_s8", RAD_F32, { 64, 5632 / 256 });
        w.h.g8 = 256; w.h.q8_fed = true; w.h.q8_rot = true;
        w.out = decl_b(&b, "branch", RAD_BF16, { 64, 5632 });
        RadKVGroupDecl sdecl{};
        sdecl.kind = RAD_KV_LINEAR; sdecl.dtype = RAD_F32; sdecl.n_head_kv = cfg.n_head;
        sdecl.state_dim[0] = cfg.head_v; sdecl.state_dim[1] = cfg.head_k;
        RadKVGroupDecl cdecl{};
        cdecl.kind = RAD_KV_CONV; cdecl.dtype = RAD_BF16; cdecl.n_head_kv = 1;
        cdecl.head_dim = cfg.conv_dim(); cdecl.conv_width = cfg.conv_width;
        assert(GdpQ::buffers(&b, nm, g, cfg, &w, true, 128) == RAD_OK);
        rad_kvgroup kvs = rad_decl_kv_group(&b, "gdp_s", &sdecl);
        rad_kvgroup kvc = rad_decl_kv_group(&b, "gdp_c", &cdecl);
        GdpQ gdp_bnd{};
        assert(gdp_bnd.declare(&b, nm, g, cfg, 0, kvs, kvc, w,
                               GdpQ::Src::from(nm, "layers.0.attention")) == RAD_OK);
        assert(gdp_bnd.op_post_i8 != 0 && b.op_of(gdp_bnd.op_post_i8)->op == "gdp_gate_norm_had_quant_i8g");
        assert(gdp_bnd.op_chunk != 0 && b.op_of(gdp_bnd.op_chunk)->op == "gdp_chunk");
        assert(op_param_f(*b.op_of(gdp_bnd.op_chunk), "lower_bound") == -20.0);
        assert(gdp_bnd.op_update != 0 && b.op_of(gdp_bnd.op_update)->op == "gdp_update");
        assert(op_param_f(*b.op_of(gdp_bnd.op_update), "lower_bound") == -20.0);
        assert((gdp_bnd.op_update_fused22 != 0) == kStockF22);
        assert(!kStockF22 || b.op_of(gdp_bnd.op_update_fused22)->op == "gdp_update");
        assert(!kStockF22 || op_param_f(*b.op_of(gdp_bnd.op_update_fused22), "lower_bound") == -20.0);

        RadBuilder b2{};
        b2.undeclared = b.undeclared;
        b2.encs = b.encs;
        Names nm2{};
        GdpQ::Wire w2{};
        w2.h.x = decl_b(&b2, "act_x", RAD_BF16, { 64, 5632 });
        w2.h.q8 = decl_b(&b2, "act_q8", RAD_I8, { 64, 5632 });
        w2.h.s8 = decl_b(&b2, "act_s8", RAD_F32, { 64, 5632 / 256 });
        w2.h.g8 = 256; w2.h.q8_fed = true; w2.h.q8_rot = true;
        w2.out = decl_b(&b2, "branch", RAD_BF16, { 64, 5632 });
        cfg.decay_lower_bound = -INFINITY;
        assert(GdpQ::buffers(&b2, nm2, g, cfg, &w2, true, 128) == RAD_OK);
        GdpQ gdp_unb{};
        assert(gdp_unb.declare(&b2, nm2, g, cfg, 0, rad_decl_kv_group(&b2, "gdp_s", &sdecl),
                               rad_decl_kv_group(&b2, "gdp_c", &cdecl), w2,
                               GdpQ::Src::from(nm2, "layers.0.attention")) == RAD_OK);
        assert(gdp_unb.op_post_i8 != 0 && b2.op_of(gdp_unb.op_post_i8)->op == "gdp_gate_norm_had_quant_i8g");
        assert(gdp_unb.op_chunk != 0 && b2.op_of(gdp_unb.op_chunk)->op == "gdp_chunk");
        assert(op_param_f(*b2.op_of(gdp_unb.op_chunk), "lower_bound", 999.0) == 999.0);
        assert(gdp_unb.op_update != 0 && b2.op_of(gdp_unb.op_update)->op == "gdp_update");
        assert(op_param_f(*b2.op_of(gdp_unb.op_update), "lower_bound", 999.0) == 999.0);
        assert((gdp_unb.op_update_fused22 != 0) == kStockF22);
        assert(!kStockF22 || b2.op_of(gdp_unb.op_update_fused22)->op == "gdp_update");
        assert(!kStockF22 ||
               op_param_f(*b2.op_of(gdp_unb.op_update_fused22), "lower_bound", 999.0) == 999.0);
    }
    std::printf("  -> Flash-422B MXFP4 K=1536/down-decouple + moe_ktq_up_mod4 + stock fallbacks OK\n");
}

void test_prefill_overlap_gating() {
    NemoChonkFfnShape s{};
    s.embd = 3072;
    s.dense_ff = 12288;
    s.experts = 64;
    s.top_k = 10;
    s.latent = 768;
    s.expert_ff = 512;
    s.shared_ff = 4096;
    s.route_scale = 2.0;
    s.clamp = 16.0;
    s.eps = 1e-5;

    Geom g{};
    g.n_embd = 3072;
    g.max_tok = 1024;
    g.max_seqs = 8;
    g.world = 2;
    g.rank = 0;
    g.dtype = "bf16";
    g.act_dtype = RAD_BF16;
    g.eps = 1e-5;
    g.i8_group = 128;
    g.wire_exact = false;
    g.wire_min_bytes = 36864;

    NemoChonkMoe::Config cfg{};
    cfg.combine = false;
    cfg.rows = 1024;
    assert(NemoChonkMoe::configure_tp(s, 2, 0, true, &cfg) == RAD_OK);

    /* Explicit opt-out (RADIANCE_NEMO_PREFILL_OVERLAP=0): zero rad_buf_concurrent registrations. */
    setenv("RADIANCE_NEMO_PREFILL_OVERLAP", "0", 1);
    assert(!NemoChonkMoe::want_prefill_overlap());
    {
        RadBuilder b{};
        Names nm{};
        NemoChonkMoe::Wire w{};
        assert(NemoChonkMoe::declare_wire(&b, nm, g, s, cfg, &w, false, 128, 128) == RAD_OK);
        assert(b.concurrent.empty());
    }

    /* Explicit opt-in (=1) and default (unset): both enable prefill overlap. */
    setenv("RADIANCE_NEMO_PREFILL_OVERLAP", "1", 1);
    assert(NemoChonkMoe::want_prefill_overlap());
    unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");
    assert(NemoChonkMoe::want_prefill_overlap());
    {
        RadBuilder b{};
        const char* pre = "layers.4";
        b.encs = {
            { "blk.4.ffn_latent_in.weight", mk_iq8r(128) },
            { "layers.4.routed_expert_down_proj.weight", mk_iq8r(128) },
            { "blk.4.ffn_latent_out.weight", mk_iq8r(128) },
            { "layers.4.routed_expert_up_proj.weight", mk_iq8r(128) },
            { "blk.4.ffn_up_shexp.weight", mk_iq8r(128) },
            { "blk.4.ffn_down_shexp.weight", mk_iq8r(128) },
            { "layers.4.shared_experts.w1.weight", mk_iq8r(128) },
            { "layers.4.shared_experts.w2.weight", mk_iq8r(128) },
            { "blk.4.ffn_gate_inp.weight", mk_bf16() },
            { "layers.4.router.weight", mk_bf16() },
            { "blk.4.ffn_up_exps.weight", mk_mxfp4() },
            { "blk.4.ffn_down_exps.weight", mk_mxfp4() },
            { "layers.4.experts.", mk_mxfp4() },
        };
        WideResid::Config wc{};
        wc.streams = 3;
        wc.max_forget = 0.1;

        Names nm{};
        rad_buf S = decl_b(&b, "S", RAD_BF16, { 1024, 9216 }, RAD_BUF_PERSIST);
        rad_buf rd = decl_b(&b, "rd", RAD_BF16, { 1024, 3072 });
        rad_buf y = decl_b(&b, "y", RAD_BF16, { 1024, 3072 }, RAD_BUF_PERSIST);
        ActQ act{}, route{};
        act.x = decl_b(&b, "act_x", RAD_BF16, { 1024, 3072 }, RAD_BUF_PERSIST);
        act.q8 = decl_b(&b, "act_q", RAD_I8, { 1024, 3072 }, RAD_BUF_PERSIST);
        act.s8 = decl_b(&b, "act_s", RAD_F32, { 1024, 24 }, RAD_BUF_PERSIST);
        act.g8 = 128; act.q8_fed = true; act.q8_rot = true;
        route.x = decl_b(&b, "rt_x", RAD_BF16, { 1024, 3072 }, RAD_BUF_PERSIST);
        route.q8 = decl_b(&b, "rt_q", RAD_I8, { 1024, 3072 }, RAD_BUF_PERSIST);
        route.s8 = decl_b(&b, "rt_s", RAD_F32, { 1024, 24 }, RAD_BUF_PERSIST);
        route.g8 = 128; route.q8_fed = true; route.q8_rot = true;

        NemoChonkMoe::Wire w{};
        w.shortcut = route;
        w.in = act;
        w.out = y;
        assert(NemoChonkMoe::declare_wire(&b, nm, g, s, cfg, &w, false, 128, 128) == RAD_OK);
        assert(!b.concurrent.empty());

        WideRead ffn_rd{};
        WideRead::Src rsrc{ "layers.4.ffn_connection.reader.read_logit", "layers.4.ffn_norm.weight" };
        assert(ffn_rd.declare_weights(&b, nm, g, wc, 4, "blk.4.ffn_read", rsrc) == RAD_OK);

        assert(rad_lane1_window_begin(&b) == RAD_OK);
        NemoChonkMoe moe{};
        moe.shared_own_reduce = false;
        moe.fc2_own_reduce = false;
        assert(moe.declare_pre_ar(&b, nm, g, 4, s, cfg, w, pre) == RAD_OK);

        WideWrite mix_w{};
        WideWrite::NextRead mix_nr{};
        mix_nr.ports = 1;
        mix_nr.r1 = ffn_rd.logit;
        mix_nr.w1 = ffn_rd.gain;
        mix_nr.out1 = act;
        mix_nr.want_x1 = false;
        WideWrite::Src wsrc{ "layers.4.attn.writer.write_logit", "layers.4.attn.writer.discount.retention_logit" };
        assert(mix_w.declare(&b, nm, g, wc, 4, "blk.4.attn_write", wsrc, y, 0, S, true, &mix_nr) == RAD_OK);
        assert(ffn_rd.declare(&b, nm, g, wc, 4, "blk.4.ffn_read", rsrc, S, rd, act, false, true) == RAD_OK);
        assert(moe.declare_post_ar(&b, nm, pre, nullptr) == RAD_OK);
        assert(moe.can_overlap());

        WideWrite ffn_w{};
        WideWrite::Src fwsrc{ "layers.4.ffn.writer.write_logit", "layers.4.ffn.writer.discount.retention_logit" };
        assert(ffn_w.declare(&b, nm, g, wc, 4, "blk.4.ffn_write", fwsrc, w.sout, y, S, true, nullptr, true) == RAD_OK);
        assert(rad_lane1_window_end(&b) == RAD_OK);

        const rad_buf cbufs[] = {
            S, y, rd, act.x, act.q8, act.s8, w.lat.x, w.ln.x, w.ln.q8, w.ln.s8,
        };
        for (rad_buf cb : cbufs)
            if (cb) assert(rad_buf_concurrent(&b, cb) == RAD_OK);

        /* TP4 prefill overlap: op_ar_fallback_ov carries overlap=1 and passes lint_step. */
        {
            RadBuilder b4{};
            Names nm4{};
            Geom g4 = g;
            g4.world = 4;
            g4.wire_exact = true;
            rad_buf S4 = decl_b(&b4, "S4", RAD_BF16, { 1024, 9216 }, RAD_BUF_PERSIST);
            rad_buf y4 = decl_b(&b4, "y4", RAD_BF16, { 1024, 3072 }, RAD_BUF_PERSIST);
            WideWrite ww4{};
            WideWrite::Src ws4{ "layers.4.attn.writer.write_logit", "layers.4.attn.writer.discount.retention_logit" };
            assert(ww4.declare(&b4, nm4, g4, wc, 4, "blk.4.attn_write", ws4, y4, 0, S4, true, nullptr, false, true) == RAD_OK);
            assert(ww4.op_ar_fallback_ov != 0);
            assert(op_param_i(*b4.op_of(ww4.op_ar_fallback_ov), "overlap") == 1);
            (void)buf_is_concurrent;
        }

        int32_t cu[2] = { 0, 1024 };
        RadBatch batch{};
        batch.n_tok = 1024;
        batch.n_seq = 1;
        batch.cu_seqlens = cu;
        RadCtx c{ &b, &batch };
        assert(rad_lane_join(&c, 0, 1) == RAD_OK && rad_lane(&c, 1) == RAD_OK);
        mix_w.step(&c, 1024);
        assert(rad_lane(&c, 0) == RAD_OK);
        moe.step_pre_ar(&c, &batch);
        assert(rad_lane_join(&c, 1, 0) == RAD_OK);
        assert(rad_lane_join(&c, 0, 1) == RAD_OK && rad_lane(&c, 1) == RAD_OK);
        moe.step_routed_ar_norm(&c, 1024);
        assert(rad_lane(&c, 0) == RAD_OK);
        moe.step_shared(&c, 1024);
        assert(rad_lane_join(&c, 1, 0) == RAD_OK);
        moe.step_routed_finish(&c, 1024);
        ffn_w.step(&c, 1024);

        bool saw_lane1_mix = false, saw_lane1_ln = false, saw_lane0_sh = false;
        for (const auto& is : c.issues) {
            const std::string& on = b.op_of(is.op)->op;
            if (is.lane == 1 && (on == "ar_wres_write_read_wht6_had_quant_i8g" ||
                                 on == "wres_write_read_norm_had_quant_i8g"))
                saw_lane1_mix = true;
            if (is.lane == 1 && is.op == moe.ln_nq.op_arn6)
                saw_lane1_ln = true;
            if (is.lane == 0 && on == "gemm_nt_q")
                saw_lane0_sh = true;
        }
        assert(saw_lane1_mix && saw_lane1_ln && saw_lane0_sh);
        assert(c.joins.size() == 4);
        assert(report_lint(lint_step(b, { &c })) == 0);
    }
    unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");
    std::printf("  -> prefill overlap gating (default=1 dual-lane window + lint_step; =0 zero concurrent) OK\n");
}

void test_flash422b_ragged_tp1_tp4_tp8() {
    const std::string pat =
        "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
    std::string sharing;
    for (size_t i = 0; i < pat.size(); ++i) {
        if (i) sharing += ",";
        sharing += (pat[i] == '*') ? "full" : "off";
    }
    std::vector<std::pair<std::string, std::string>> kvs = {
        { "hybrid_layer_pattern", pat },
        { "layer_naming_convention", "megatron" },
        { "ffn_type", "squared_relu" },
        { "squared_relu_tanh_clamp_scale", "16.0" },
        { "tied_embeddings", "0" },
        { "nope", "nope" },
        { "residual.wide_residual.num_residuals", "3" },
        { "residual.wide_residual.wide_embedding", "0" },
        { "residual.wide_residual.retention.max_forget", "0.1" },
        { "gdp.n_qk_heads", "40" },
        { "gdp.n_v_heads", "40" },
        { "gdp.qk_head_dim", "128" },
        { "gdp.v_head_dim", "64" },
        { "gdp.conv_kernel_size", "4" },
        { "gdp.output_gate", "mamba2" },
        { "gdp.decay.activation", "softplus" },
        { "gdp.decay.lower_bound", "-20.0" },
        { "gdp.num_householder", "3" },
        { "dsa.topk", "2048" },
        { "dsa.n_heads", "8" },
        { "dsa.head_dim", "128" },
        { "dsa.rope_head_dim", "0" },
        { "dsa.norm_eps", "1e-6" },
        { "dsa.sharing", sharing },
        { "dsa.ssmax_scaling", "0" },
        { "moe.num_experts", "512" },
        { "moe.num_experts_per_tok", "10" },
        { "moe.routed_scale", "3.16" },
        { "moe.expert_hidden_dim", "7168" },
        { "moe.num_shared_experts", "1" },
        { "moe.expert_latent_dim", "1536" },
        { "moe.expert_latent_rms_norm", "1" },
        { "moe.shortcut_moe_pos1", "1" },
        { "moe.renorm_strategy", "NORMALIZED_SIGMOID" },
        { "moe.use_load_balancing_bias", "1" },
        { "moe.router_bias_space", "logit" },
        { "mtp.n_layers", "1" },
        { "mtp.depth", "3" },
        { "mtp.norm_strategy", "megatron" },
        { "mtp.is_moe", "1" },
        { "mtp.nope", "nope" },
        { "mtp.dsa.topk", "2048" },
        { "mtp.dsa.n_heads", "8" },
        { "mtp.dsa.head_dim", "128" },
        { "mtp.dsa.rope_head_dim", "0" },
        { "mtp.dsa.norm_eps", "1e-6" },
    };
    std::vector<const char*> kk, vv;
    for (const auto& kv : kvs) { kk.push_back(kv.first.c_str()); vv.push_back(kv.second.c_str()); }

    RadModelMeta meta{};
    meta.arch_id = "mistrallarge5";
    meta.n_layers = 92;
    meta.n_embd = 5632;
    meta.n_head = 32;
    meta.n_head_kv = 1;
    meta.head_dim = 256;
    meta.n_ff = 22528;
    meta.n_vocab = 262144;
    meta.n_ctx_train = 1048576;
    meta.rms_eps = 1e-5f;
    meta.rope_theta = 10000.0f;
    meta.rope_scale = 1.0f;
    meta.n_kv = (int)kk.size();
    meta.kv_key = kk.data();
    meta.kv_val = vv.data();

    auto mk_u32 = []() {
        RadEncoding e{};
        rad_enc_clear(&e);
        rad_enc_copy_str(e.scheme, "plain");
        rad_enc_add_plane(&e, "codes", RAD_U32, 1, 1);
        return e;
    };

    const int dead_layers[12] = { 5, 7, 9, 12, 14, 16, 19, 21, 23, 26, 28, 30 };
    const std::pair<int, int> cases[] = { { 1, 0 }, { 4, 0 }, { 4, 2 }, { 8, 7 } };
    for (const auto& tc : cases) {
        const int world = tc.first;
        const int rank = tc.second;
        const int nc = 8 / world;
        const int c0 = rank * nc;

        RadBuilder b{};
        auto add_enc = [&](const std::string& k, RadEncoding e) { b.encs.push_back({ k, e }); };
        for (int l : dead_layers) {
            add_enc("blk." + std::to_string(l) + ".ffn_up_exps.rk.", mk_u32());
            add_enc("blk." + std::to_string(l) + ".ffn_down_exps.rk.", mk_u32());
            for (int c = 0; c < 8; ++c) {
                /* Varying max_W across chunks on L16: 16..18 * 128 = 2048..2304. */
                const int64_t w128 = (l == 16) ? (16 + (c % 3)) : 20;
                b.shapes["blk." + std::to_string(l) + ".ffn_up_exps.rk." + std::to_string(c)] =
                    { 32, w128, 65536 };
                b.shapes["blk." + std::to_string(l) + ".ffn_down_exps.rk." + std::to_string(c)] =
                    { 40, w128, 81920 };
            }
        }
        add_enc("token_embd.weight", mk_bf16());
        add_enc("mtp.eh_proj.weight", mk_iq8r(256));
        add_enc("mtp_linear.weight", mk_iq8r(256));
        add_enc("ffn_up.weight", mk_iq8r(256));
        add_enc("ffn_down.weight", mk_iq8r(256));
        add_enc("ffn_up_shexp.weight", mk_iq8r(256));
        add_enc("ffn_down_shexp.weight", mk_iq8r(128));
        add_enc("ffn_latent_in.weight", mk_iq8r(256));
        add_enc("ffn_latent_out.weight", mk_iq8r(128));
        add_enc("ffn_gate_inp.weight", mk_bf16());
        add_enc("ffn_up_exps.weight", mk_mxfp4());
        add_enc("ffn_down_exps.weight", mk_mxfp4());
        add_enc("gdp_in.weight", mk_iq8r(256));
        add_enc("gdp_out.weight", mk_bf16());
        add_enc("attn_qkv.weight", mk_iq8r(256));
        add_enc("attn_idx_wq_b.weight", mk_iq8r(256));
        add_enc("attn_output.weight", mk_iq8r(256));
        add_enc("output.weight", mk_iq8r(128));

        RadBuildCtx ctx{};
        ctx.world_size = world;
        ctx.rank = rank;
        ctx.max_tok = 2048;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 8;
        ctx.max_spec = 3;
        ctx.kv_dtype = RAD_F8E4M3;

        assert(nemochonk_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[rad_build_slot(&ctx)];

        /* Verify exact 12 ragged layers, 24 non-ragged MXFP4 layers, and zero uncompacted expert
         * weight declarations on any dead layer. */
        int n_rk_layers = 0;
        const nemochonk_ktq::Layer* lay16 = nullptr;
        for (const auto& lay : m.layers) {
            if (lay.bl.ffn != 'E') continue;
            bool is_dead = false;
            for (int dl : dead_layers) if (dl == lay.bl.ffn_at) is_dead = true;
            assert((lay.moe.moe.c.expert_ragged != 0) == is_dead);
            if (is_dead) {
                ++n_rk_layers;
                assert(lay.moe.moe.c.n_expert == 512 / world);
                assert(lay.moe.moe.c.expert_base == rank * (512 / world));
                assert(lay.moe.moe.c.rk_n_chunks == nc);
                assert(lay.moe.moe.c.rk_chunk_base == c0);
                assert((int)lay.moe.moe.w_rk_up.size() == nc);
                assert((int)lay.moe.moe.w_rk_dn.size() == nc);
                assert(!lay.moe.has_lat_q);
                if (lay.bl.ffn_at == 16) lay16 = &lay;
            }
        }
        assert(n_rk_layers == 12 && lay16 != nullptr);
        assert(!m.mtp_moe.moe.c.expert_ragged);

        int n_rk_w = 0;
        for (const auto& rw : b.weights) {
            if (rw.name.find(".rk.") != std::string::npos) {
                assert(rw.d.dtype == RAD_U32 && rw.d.rank == 3);
                assert(rw.d.shard == RAD_SHARD_NONE);
                ++n_rk_w;
            }
            for (int dl : dead_layers) {
                const std::string p_up = "blk." + std::to_string(dl) + ".ffn_up_exps.";
                const std::string p_dn = "blk." + std::to_string(dl) + ".ffn_down_exps.";
                if ((rw.name.rfind(p_up, 0) == 0 || rw.name.rfind(p_dn, 0) == 0) &&
                    rw.name.find(".rk.") == std::string::npos) {
                    assert(false && "dead ragged layer must not declare uncompacted expert weights");
                }
            }
        }
        assert(n_rk_w == 12 * 2 * nc);

        int n_up_rk = 0, n_dn_rk = 0, n_dng_rk = 0;
        for (const auto& o : b.ops) {
            if (o.op == KTQI_OP_MOE_UP_RK) {
                ++n_up_rk;
                assert(op_param_i(o, "K") == 1536);
                assert(op_param_i(o, "n_expert") == 512 / world);
                assert(op_param_i(o, "chunk_exp") == 64);
                assert(op_param_i(o, "h_rot") == 1);
                assert(op_param_s(o, "dtype") == "2");
                assert(op_param_s(o, "codebook") == "mad");
                assert(op_param_s(o, "act") == "relu2");
                assert((int)o.w.size() == 2 * nc);
            }
            if (o.op == KTQI_OP_MOE_DN_RK) {
                ++n_dn_rk;
                assert(op_param_i(o, "N") == 1536);
                assert(op_param_i(o, "n_expert") == 512 / world);
                assert(op_param_i(o, "chunk_exp") == 64);
                assert(op_param_i(o, "h_rot") == 1);
                assert(op_param_s(o, "dtype") == "2.5");
                assert(op_param_s(o, "codebook") == "mad");
                assert((int)o.w.size() == nc);
            }
            if (o.op == "moe_ktq_down_ragged_gather") {
                ++n_dng_rk;
                assert(op_param_i(o, "N") == 1536);
                assert(op_param_i(o, "n_expert") == 512 / world);
                assert(op_param_i(o, "n_chunks") == nc);
                assert(op_param_i(o, "chunk_exp") == 64);
                assert(op_param_i(o, "top_k") == 10);
                assert(op_param_i(o, "m") == 40);
                assert(op_param_i(o, "h_rot") == 1);
                assert(op_param_i(o, "hc_n") == 0);
                assert(op_param_i(o, "gated") == 0);
                assert(op_param_i(o, "chain") == 0);
                assert((int)o.w.size() == nc);
            }
        }
        assert(n_up_rk == 12 && n_dn_rk == 12 && n_dng_rk == 12);

        /* Verify L16 per-rank max_W_layer matches max across owned chunks [c0, c0+nc). */
        int64_t expect_l16_w = 0;
        for (int c = c0; c < c0 + nc; ++c)
            expect_l16_w = std::max<int64_t>(expect_l16_w, (16 + (c % 3)) * 128);
        assert(lay16->moe.moe.rk_max_W_layer == expect_l16_w);
        assert(lay16->moe.moe.op_dn_gather != 0);

        /* Step L16 at decode (T=4), small prefill (T=64), and large prefill (T=128 down-gather). */
        std::vector<int32_t> pos(128, 0), slots(128, 0), bt(8 * 64, 0);
        int32_t seqused1[1] = { 64 }, ctx_len1[1] = { 64 }, n_acc1[1] = { 0 }, st_idx[8] = {};
        std::vector<RadKVGroupBatch> kvb;
        const rad_kvgroup kgs[4] = { m.gdp_state, m.gdp_conv, m.sdsa_caches.core, m.sdsa_caches.index };
        for (rad_kvgroup kg : kgs) {
            if (!kg) continue;
            RadKVGroupBatch kb{};
            kb.group = kg;
            kb.slot_mapping = slots.data();
            kb.block_table = bt.data();
            kb.block_table_pitch = 64;
            kb.seqused = seqused1;
            kb.state_index = st_idx;
            kb.state_index_pitch = 4;
            kvb.push_back(kb);
        }
        for (int64_t T : { (int64_t)4, (int64_t)64, (int64_t)128 }) {
            std::vector<int32_t> tok_ids((size_t)T, 1);
            int32_t cu[2] = { 0, (int32_t)T };
            RadBatch batch{};
            batch.n_tok = T;
            batch.n_seq = 1;
            batch.phase = (T >= 64) ? RAD_PHASE_PREFILL : RAD_PHASE_DECODE;
            batch.max_q_len = (int32_t)T;
            batch.token_ids = tok_ids.data();
            batch.positions = pos.data();
            batch.cu_seqlens = cu;
            batch.ctx_lens = ctx_len1;
            batch.num_accepted = n_acc1;
            batch.kv = kvb.data();
            batch.n_kv_groups = (int)kvb.size();
            RadCtx c{ &b, &batch };
            c.rank = rank;
            c.world = world;
            c.slot_base = 0;
            RAD_ISSUE_N(&c, m.embed, T, praw(batch.token_ids, RAD_I32, T), RAD_W(m.token),
                        brows(m.embd, T));
            m.enter.step(&c, m.embd, m.S, T);
            if (lay16->read2.op) {
                lay16->read2.step(&c, T);
            } else {
                lay16->mix_read.step(&c, T);
                lay16->route_read.step(&c, T);
            }
            if (lay16->bl.mixer == 'M') lay16->gdp.step(&c, &batch);
            else                        lay16->sdsa.step(&c, &batch);
            lay16->moe.step_pre_ar(&c, &batch);
            if (!lay16->moe.takes_pack_ar3840(T)) {
                lay16->mix_write.step(&c, T);
                if (T > lay16->ffn_read_fused_rows) lay16->ffn_read.step(&c, T);
            }
            lay16->moe.step_post_ar(&c, &batch);
            assert(c.step_fail.empty());
            bool saw_up = false, saw_dn = false, saw_dng = false, saw_gather = false;
            for (const auto& is : c.issues) {
                const auto* ro = b.op_of(is.op);
                assert(ro != nullptr);
                if (ro->op == KTQI_OP_MOE_UP_RK) {
                    saw_up = true;
                    assert(is.opd.size() == KTQI_UPRK_N_OPD);
                    for (int ci = 0; ci < nc; ++ci) {
                        assert(is.opd[KTQI_UPRK_UP(ci)].kind == RAD_OPK_WEIGHT);
                        assert(is.opd[KTQI_UPRK_DN(ci)].kind == RAD_OPK_WEIGHT);
                    }
                    for (int ci = nc; ci < 8; ++ci) {
                        assert(is.opd[KTQI_UPRK_UP(ci)].kind == RAD_OPK_NONE);
                        assert(is.opd[KTQI_UPRK_DN(ci)].kind == RAD_OPK_NONE);
                    }
                }
                if (ro->op == KTQI_OP_MOE_DN_RK) {
                    saw_dn = true;
                    assert(is.opd.size() == KTQI_DNRK_N_OPD);
                    for (int ci = 0; ci < nc; ++ci)
                        assert(is.opd[KTQI_DNRK_DN0 + ci].kind == RAD_OPK_WEIGHT);
                    for (int ci = nc; ci < 8; ++ci)
                        assert(is.opd[KTQI_DNRK_DN0 + ci].kind == RAD_OPK_NONE);
                }
                if (ro->op == "moe_ktq_down_ragged_gather") {
                    saw_dng = true;
                    assert(is.opd.size() == 17);
                    assert(is.opd[0].kind == RAD_OPK_BUF && is.opd[1].kind == RAD_OPK_BUF);
                    assert(is.opd[2].kind == RAD_OPK_BUF && is.opd[3].kind == RAD_OPK_BUF);
                    for (int ci = 0; ci < nc; ++ci)
                        assert(is.opd[4 + ci].kind == RAD_OPK_WEIGHT);
                    for (int ci = nc; ci < 8; ++ci)
                        assert(is.opd[4 + ci].kind == RAD_OPK_NONE);
                    assert(is.opd[12].kind == RAD_OPK_NONE && is.opd[13].kind == RAD_OPK_NONE);
                    assert(is.opd[14].kind == RAD_OPK_NONE && is.opd[15].kind == RAD_OPK_BUF);
                    assert(is.opd[16].kind == RAD_OPK_NONE);
                }
                if (ro->op == "moe_gather") saw_gather = true;
            }
            if (T >= 65) {
                assert(saw_up && saw_dng && !saw_dn && !saw_gather);
            } else {
                assert(saw_up && saw_dn && !saw_dng);
            }
            assert(report_lint(lint_step(b, { &c })) == 0);
        }
    }
    std::printf("  -> NemoChonk-Flash-422B Ragged-KTQ-v1 (TP1/TP4/TP8, down-gather + lint_step) OK\n");
}

struct Flash422bMetaFixture {
    std::string pat;
    std::string sharing;
    std::vector<std::pair<std::string, std::string>> kvs;
    std::vector<const char*> kk, vv;
    RadModelMeta meta{};

    Flash422bMetaFixture() {
        pat = "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
        for (size_t i = 0; i < pat.size(); ++i) {
            if (i) sharing += ",";
            sharing += (pat[i] == '*') ? "full" : "off";
        }
        kvs = {
            { "hybrid_layer_pattern", pat },
            { "layer_naming_convention", "megatron" },
            { "ffn_type", "squared_relu" },
            { "squared_relu_tanh_clamp_scale", "16.0" },
            { "tied_embeddings", "0" },
            { "nope", "nope" },
            { "residual.wide_residual.num_residuals", "3" },
            { "residual.wide_residual.wide_embedding", "0" },
            { "residual.wide_residual.retention.max_forget", "0.1" },
            { "gdp.n_qk_heads", "40" },
            { "gdp.n_v_heads", "40" },
            { "gdp.qk_head_dim", "128" },
            { "gdp.v_head_dim", "64" },
            { "gdp.conv_kernel_size", "4" },
            { "gdp.output_gate", "mamba2" },
            { "gdp.decay.activation", "softplus" },
            { "gdp.decay.lower_bound", "-20.0" },
            { "gdp.num_householder", "3" },
            { "dsa.topk", "2048" },
            { "dsa.n_heads", "8" },
            { "dsa.head_dim", "128" },
            { "dsa.rope_head_dim", "0" },
            { "dsa.norm_eps", "1e-6" },
            { "dsa.sharing", sharing },
            { "dsa.ssmax_scaling", "0" },
            { "moe.num_experts", "512" },
            { "moe.num_experts_per_tok", "10" },
            { "moe.routed_scale", "3.16" },
            { "moe.expert_hidden_dim", "7168" },
            { "moe.num_shared_experts", "1" },
            { "moe.expert_latent_dim", "1536" },
            { "moe.expert_latent_rms_norm", "1" },
            { "moe.shortcut_moe_pos1", "1" },
            { "moe.renorm_strategy", "NORMALIZED_SIGMOID" },
            { "moe.use_load_balancing_bias", "1" },
            { "moe.router_bias_space", "logit" },
            { "mtp.n_layers", "1" },
            { "mtp.depth", "3" },
            { "mtp.norm_strategy", "megatron" },
            { "mtp.is_moe", "1" },
            { "mtp.nope", "nope" },
            { "mtp.dsa.topk", "2048" },
            { "mtp.dsa.n_heads", "8" },
            { "mtp.dsa.head_dim", "128" },
            { "mtp.dsa.rope_head_dim", "0" },
            { "mtp.dsa.norm_eps", "1e-6" },
            { "mtp.draft_vocab_parts", "8" },
        };
        for (const auto& kv : kvs) { kk.push_back(kv.first.c_str()); vv.push_back(kv.second.c_str()); }
        meta.arch_id = "mistrallarge5";
        meta.n_layers = 92;
        meta.n_embd = 5632;
        meta.n_head = 32;
        meta.n_head_kv = 1;
        meta.head_dim = 256;
        meta.n_ff = 22528;
        meta.n_vocab = 262144;
        meta.n_ctx_train = 1048576;
        meta.rms_eps = 1e-5f;
        meta.rope_theta = 10000.0f;
        meta.rope_scale = 1.0f;
        meta.n_kv = (int)kk.size();
        meta.kv_key = kk.data();
        meta.kv_val = vv.data();
    }

    static void fill_encs(RadBuilder& b, bool with_u2_mtp = true) {
        auto add = [&](const std::string& k, RadEncoding e) { b.encs.push_back({ k, e }); };
        add("token_embd.weight", mk_bf16());
        add("mtp.eh_proj.weight", mk_iq8r(256));
        add("mtp_linear.weight", mk_iq8r(256));
        if (with_u2_mtp) {
            RadEncoding id_enc{};
            rad_enc_clear(&id_enc);
            rad_enc_copy_str(id_enc.scheme, "plain");
            rad_enc_add_plane(&id_enc, "codes", RAD_I32, 1, 1);
            add("mtp.draft_head.weight", mk_u2_head());
            add("mtp.draft_vocab.ids", id_enc);
            b.shapes["mtp.draft_head.weight"] = { 131072, 5632 };
            b.shapes["mtp.draft_vocab.ids"] = { 131072 };
        }
        add("ffn_up.weight", mk_iq8r(256));
        add("ffn_down.weight", mk_iq8r(256));
        add("ffn_up_shexp.weight", mk_iq8r(256));
        add("ffn_down_shexp.weight", mk_iq8r(128));
        add("ffn_latent_in.weight", mk_iq8r(256));
        add("ffn_latent_out.weight", mk_iq8r(128));
        add("ffn_gate_inp.weight", mk_bf16());
        add("ffn_up_exps.weight", mk_mxfp4());
        add("ffn_down_exps.weight", mk_mxfp4());
        add("gdp_in.weight", mk_iq8r(256));
        add("gdp_out.weight", mk_bf16());
        add("attn_qkv.weight", mk_iq8r(256));
        add("attn_idx_wq_b.weight", mk_iq8r(256));
        add("attn_output.weight", mk_iq8r(256));
        add("output.weight", mk_iq8r(128));
    }
};

/* Exhaustive T-invariance sizing-declare sweep across TP={1,2,4,8},
 * tp_wire={exact,wht6}, MTP={off,on}, overlap={0,1}. Every op count and op name at every index
 * at T in {64,128,256,512,1024,2048} must match T=4096 verbatim, with zero inverted ranges. */
void test_flash422b_t_invariance_sweep() {
    Flash422bMetaFixture fx;
    unsetenv("RADIANCE_NEMO_MTP_SHARD_EH");
    unsetenv("RADIANCE_NEMO_SHARD_SHARED");
    unsetenv("RADIANCE_NEMO_SDSA_L3_MB");

    const int64_t check_ts[] = { 64, 128, 256, 512, 1024, 2048 };
    int configs_checked = 0;
    for (int world : { 1, 2, 4, 8 }) {
        for (bool wire_exact : { true, false }) {
            for (bool mtp_on : { false, true }) {
                for (int ov : { 0, 1 }) {
                    if (ov) unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");
                    else    setenv("RADIANCE_NEMO_PREFILL_OVERLAP", "0", 1);

                    auto run_decl = [&](int64_t T, RadBuilder& b) {
                        Flash422bMetaFixture::fill_encs(b, mtp_on);
                        RadBuildCtx ctx{};
                        ctx.world_size = world;
                        ctx.rank = 0;
                        ctx.max_tok = T;
                        ctx.max_ctx = 65536;
                        ctx.max_seqs = 8;
                        ctx.max_spec = mtp_on ? 3 : 0;
                        ctx.kv_dtype = RAD_F8E4M3;
                        ctx.tp_wire_lossy = wire_exact ? 0 : 1;
                        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
                        for (const auto& o : b.ops) {
                            for (const auto& p : o.p) {
                                if (p.kind == RAD_P_RANGE) assert(p.ival <= p.ihi);
                            }
                        }
                    };

                    RadBuilder b_ref{};
                    run_decl(4096, b_ref);
                    assert(!b_ref.ops.empty());
                    for (int64_t T : check_ts) {
                        RadBuilder b_t{};
                        run_decl(T, b_t);
                        assert(b_t.ops.size() == b_ref.ops.size());
                        for (size_t i = 0; i < b_ref.ops.size(); ++i)
                            assert(b_t.ops[i].op == b_ref.ops[i].op);
                        assert(b_t.concurrent.size() == b_ref.concurrent.size());
                    }
                    ++configs_checked;
                }
            }
        }
    }
    unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");
    assert(configs_checked == 32);
    std::printf("  -> Flash-422B T-invariance sizing-declare sweep (32 configs x 7 T values) OK\n");
}

/* MTP sequential need_ffn_x + chronological liveness + shared.sharded guard regression test. */
void test_finding_b_mtp_seq_ffn_x_and_liveness() {
    Flash422bMetaFixture fx;
    unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");
    unsetenv("RADIANCE_NEMO_MTP_SHARD_EH");
    unsetenv("RADIANCE_NEMO_SHARD_SHARED");

    auto has_buf = [](const std::vector<rad_buf>& v, rad_buf id) {
        for (rad_buf x : v)
            if (x == id) return true;
        return false;
    };

    for (int world : { 4, 1 }) {
        RadBuilder b{};
        Flash422bMetaFixture::fill_encs(b, true);
        RadBuildCtx ctx{};
        ctx.world_size = world;
        ctx.rank = 0;
        ctx.max_tok = 2048;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 8;
        ctx.max_spec = 3;
        ctx.kv_dtype = RAD_F8E4M3;
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(m.have_mtp && !m.mtp_shortcut_moe);
        assert(m.mtp.need_ffn_x);
        assert(m.mtp_moe_wire.shortcut.x == m.act.x);
        assert(m.mtp_moe.moe.w.route == m.act.x);

        const rad_op join_op = (world > 1) ? m.mtp.op_join_ar_fused : m.mtp.op_join_fused;
        assert(join_op != 0);
        const auto* jo = b.op_of(join_op);
        assert(jo != nullptr);
        assert(has_buf(jo->writes, m.act.x));
        /* Chronological liveness: join AR/fused op declared strictly AFTER mtp_sdsa.wo. */
        assert(join_op > m.mtp_sdsa.wo.op);
        /* Issue #672: join_ahead must stay disabled on MTP to avoid the device-1 bit-44 fault. */
        assert(m.mtp.join_ahead.op == 0);

        if (world == 4) {
            assert(m.mtp_sdsa.op_ar == 0);
            assert(m.mtp.op_head_ar_fused != 0);
            assert(m.mtp_moe.shared.op_ar == 0);
            assert(m.mtp_moe.op_fc2_ar == 0);
            assert(m.mtp_moe.op_add == 0);
            /* Chronological liveness: head AR op declared AFTER mtp_moe and BEFORE dhead GEMM. */
            assert(m.mtp.op_head_ar_fused > m.mtp_moe.fc2.op);
            assert(m.mtp.op_head_ar_fused > m.mtp_moe.shared.down.op);
            assert(m.mtp.op_head_ar_fused < m.mtp.dhead.op_dlogits);
        }

        /* Step draft round 2 (L=2): verify join op writes m.act.x (opd[7]) matching router input. */
        int32_t tok_ids[2] = { 10, 20 };
        int32_t pos[2] = { 64, 64 };
        int32_t slots[2] = { 0, 1 };
        int32_t cu[3] = { 0, 1, 2 };
        int32_t seqused[2] = { 65, 65 };
        int32_t bt[2 * 64] = {};
        RadKVGroupBatch kvb[2] = {};
        kvb[0].group = m.sdsa_caches.core;
        kvb[1].group = m.sdsa_caches.index;
        for (int i = 0; i < 2; ++i) {
            kvb[i].slot_mapping = slots;
            kvb[i].block_table = bt;
            kvb[i].block_table_pitch = 64;
            kvb[i].seqused = seqused;
        }
        RadBatch batch{};
        batch.n_tok = 2;
        batch.n_seq = 2;
        batch.draft_pass = 2;
        batch.phase = RAD_PHASE_DECODE;
        batch.max_q_len = 1;
        batch.token_ids = tok_ids;
        batch.positions = pos;
        batch.cu_seqlens = cu;
        batch.ctx_lens = seqused;
        batch.kv = kvb;
        batch.n_kv_groups = 2;
        RadCtx c{ &b, &batch };
        c.rank = 0;
        c.world = world;
        c.slot_base = 0;
        nemochonk_ktq::step(&c, &batch);
        assert(c.step_fail.empty());
        bool saw_join = false;
        int idx_fc2_ahead = -1, idx_lat_ar = -1, idx_fc2 = -1;
        for (int ii = 0; ii < (int)c.issues.size(); ++ii) {
            const auto& is = c.issues[(size_t)ii];
            if (is.op == join_op) {
                saw_join = true;
                assert(is.opd.size() == 8);
                assert(is.opd[7].kind == RAD_OPK_BUF && is.opd[7].handle == m.act.x);
            }
            if (m.mtp_moe.fc2_ahead.op && is.op == m.mtp_moe.fc2_ahead.op && idx_fc2_ahead < 0)
                idx_fc2_ahead = ii;
            if ((is.op == m.mtp_moe.op_lat_gather_ar || is.op == m.mtp_moe.op_lat_ar) && idx_lat_ar < 0)
                idx_lat_ar = ii;
            if (is.op == m.mtp_moe.fc2.op && idx_fc2 < 0)
                idx_fc2 = ii;
        }
        assert(saw_join);
        if (idx_fc2_ahead >= 0 && idx_lat_ar >= 0) assert(idx_fc2_ahead < idx_lat_ar);
        if (idx_fc2_ahead >= 0 && idx_fc2 >= 0) assert(idx_fc2_ahead < idx_fc2);
        assert(report_lint(lint_step(b, { &c })) == 0);
    }

    /* When shared is unsharded (RADIANCE_NEMO_SHARD_SHARED=0), op_head_ar_fused must stay off
     * so replicated w.sout is never summed world_size times. */
    setenv("RADIANCE_NEMO_SHARD_SHARED", "0", 1);
    {
        RadBuilder b{};
        Flash422bMetaFixture::fill_encs(b, true);
        RadBuildCtx ctx{};
        ctx.world_size = 4;
        ctx.rank = 0;
        ctx.max_tok = 1024;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 8;
        ctx.max_spec = 3;
        ctx.kv_dtype = RAD_F8E4M3;
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(!m.mtp_moe.shared.sharded);
        assert(m.mtp.op_head_ar_fused == 0);
        assert(m.mtp_moe.op_add != 0);
    }
    unsetenv("RADIANCE_NEMO_SHARD_SHARED");
    std::printf("  -> MTP sequential need_ffn_x + chronological liveness + shared guard OK\n");
}

/* Router scatter M<=64 regression + TP4 prefill/IQ8R kernel wiring (wht6 overlap=1,
 * TP4 wire=0/6 overlap=0/1, IQ8R gemm_nt_q_relu2_had_i8g group/out_group). */
void test_flash422b_router_scatter_cap_and_tp4_wiring() {
    Flash422bMetaFixture fx;
    setenv("RADIANCE_NEMO_PREFILL_OVERLAP", "1", 1);
    unsetenv("RADIANCE_NEMO_MTP_SHARD_EH");
    unsetenv("RADIANCE_NEMO_SHARD_SHARED");

    RadBuilder b{};
    Flash422bMetaFixture::fill_encs(b, true);
    RadBuildCtx ctx{};
    ctx.world_size = 4;
    ctx.rank = 0;
    ctx.max_tok = 4096;
    ctx.max_ctx = 65536;
    ctx.max_seqs = 8;
    ctx.max_spec = 3;
    ctx.kv_dtype = RAD_F8E4M3;
    ctx.tp_wire_lossy = 1; /* wht6 */
    assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
    const auto& m = *nemochonk_ktq::models[0];

    /* 1. Router scatter M cap: every nemo_router_sigmoid_topk_scatter must have M hi <= 64. */
    int n_scatter = 0;
    for (const auto& o : b.ops) {
        if (o.op == "nemo_router_sigmoid_topk_scatter") {
            ++n_scatter;
            bool found_m = false;
            for (const auto& p : o.p) {
                if (p.key == "M") {
                    assert(p.kind == RAD_P_RANGE && p.ival == 1 && p.ihi >= 1 && p.ihi <= 64);
                    found_m = true;
                }
            }
            assert(found_m);
        }
    }
    assert(n_scatter == 37);

    /* 2. TP4 wht6 + overlap=1 wiring: wht6 overlap=1, TP4 ar_rmsnorm wire=0/6 overlap=0/1,
     * and IQ8R gemm_nt_q_relu2_had_i8g (dense g=256/256, shared g=256/out_group=128). */
    const nemochonk_ktq::Layer* first_dense = nullptr;
    const nemochonk_ktq::Layer* first_moe = nullptr;
    for (const auto& lay : m.layers) {
        if (lay.bl.ffn == '-' && !first_dense) first_dense = &lay;
        if (lay.bl.ffn == 'E' && !first_moe) first_moe = &lay;
    }
    assert(first_dense && first_moe);

    /* Dense IQ8R up+relu2: N=5632, K=5632, group=256 (out_group defaults to group). */
    assert(first_dense->dense.mlp.op_up_relu2_i8g != 0);
    {
        const auto* ro = b.op_of(first_dense->dense.mlp.op_up_relu2_i8g);
        assert(ro && ro->op == "gemm_nt_q_relu2_had_i8g");
        assert(op_param_i(*ro, "N") == 5632 && op_param_i(*ro, "K") == 5632);
        assert(op_param_i(*ro, "group") == 256);
        assert(op_param_i(*ro, "out_group", -1) == -1);
    }

    /* Shared IQ8R up+relu2: N=1792, K=5632, group=256 (stock 7-param schema; runtime infers
     * out_group=128 from ff.s8 shape[1] == N/128 for g=128 shared.down). */
    assert(first_moe->moe.shared.op_up_relu2_i8g != 0);
    {
        const auto* ro = b.op_of(first_moe->moe.shared.op_up_relu2_i8g);
        assert(ro && ro->op == "gemm_nt_q_relu2_had_i8g");
        assert(op_param_i(*ro, "N") == 1792 && op_param_i(*ro, "K") == 5632);
        assert(op_param_i(*ro, "group") == 256);
        assert(op_param_i(*ro, "out_group", -1) == -1);
    }

    /* WHT6 wide-residual overlap=1 on MoE mix_write. */
    assert(first_moe->mix_write.op_ar_write_read_wht6_pf != 0);
    assert(first_moe->mix_write.op_ar_write_read_wht6_ov != 0);
    assert(op_param_i(*b.op_of(first_moe->mix_write.op_ar_write_read_wht6_ov), "overlap") == 1);
    {
        RadCtx c_ov{ &b }, c_no{ &b };
        first_moe->mix_write.step(&c_ov, 1024, true);
        first_moe->mix_write.step(&c_no, 1024, false);
        assert(c_ov.issues.size() == 1 && c_ov.issues[0].op == first_moe->mix_write.op_ar_write_read_wht6_ov);
        assert(c_no.issues.size() == 1 && c_no.issues[0].op == first_moe->mix_write.op_ar_write_read_wht6_pf);
    }

    /* TP4 latent ar_rmsnorm_had_quant_i8g: wire=0 (ov=0/1) AND wire=6 (ov=0/1) for n=1536, group=128. */
    assert(first_moe->moe.op_ln_arn4 != 0 && first_moe->moe.op_ln_arn4_ov != 0);
    assert(first_moe->moe.op_ln_arn6_nrank != 0 && first_moe->moe.op_ln_arn6_nrank_ov != 0);
    assert(op_param_i(*b.op_of(first_moe->moe.op_ln_arn4), "wire") == 0);
    assert(op_param_i(*b.op_of(first_moe->moe.op_ln_arn4), "group") == 128);
    assert(op_param_i(*b.op_of(first_moe->moe.op_ln_arn4_ov), "overlap") == 1);
    assert(op_param_i(*b.op_of(first_moe->moe.op_ln_arn6_nrank), "wire") == 6);
    assert(op_param_i(*b.op_of(first_moe->moe.op_ln_arn6_nrank), "group") == 128);
    assert(op_param_i(*b.op_of(first_moe->moe.op_ln_arn6_nrank_ov), "wire") == 6);
    assert(op_param_i(*b.op_of(first_moe->moe.op_ln_arn6_nrank_ov), "overlap") == 1);
    {
        RadCtx c_ov{ &b }, c_no{ &b };
        first_moe->moe.step_routed_ar_norm(&c_ov, 1024, true);
        first_moe->moe.step_routed_ar_norm(&c_no, 1024, false);
        assert(c_ov.issues.size() == 1 && c_ov.issues[0].op == first_moe->moe.op_ln_arn6_nrank_ov);
        assert(c_no.issues.size() == 1 && c_no.issues[0].op == first_moe->moe.op_ln_arn6_nrank);
    }

    /* Full dual-lane prefill step (T=1024) on TP4 wht6 + overlap=1: verify both overlap=1 ops
     * issue on lane 1 and full-model lint_step passes with zero errors. */
    {
        std::vector<int32_t> tok_ids(1024, 1), pos(1024, 0), slots(1024, 0), bt(8 * 64, 0);
        int32_t cu[2] = { 0, 1024 }, out1[1] = { 1023 }, seqused1[1] = { 1024 };
        int32_t ctx_len1[1] = { 1024 }, n_acc1[1] = { 0 }, st_idx[8] = {};
        std::vector<RadKVGroupBatch> kvb;
        const rad_kvgroup kgs[4] = { m.gdp_state, m.gdp_conv, m.sdsa_caches.core, m.sdsa_caches.index };
        for (rad_kvgroup kg : kgs) {
            if (!kg) continue;
            RadKVGroupBatch kb{};
            kb.group = kg;
            kb.slot_mapping = slots.data();
            kb.block_table = bt.data();
            kb.block_table_pitch = 64;
            kb.seqused = seqused1;
            kb.state_index = st_idx;
            kb.state_index_pitch = 4;
            kvb.push_back(kb);
        }
        RadBatch batch{};
        batch.n_tok = 1024;
        batch.n_seq = 1;
        batch.phase = RAD_PHASE_PREFILL;
        batch.max_q_len = 1024;
        batch.n_out = 1;
        batch.out_ids = out1;
        batch.token_ids = tok_ids.data();
        batch.positions = pos.data();
        batch.cu_seqlens = cu;
        batch.ctx_lens = ctx_len1;
        batch.num_accepted = n_acc1;
        batch.kv = kvb.data();
        batch.n_kv_groups = (int)kvb.size();
        RadCtx c{ &b, &batch };
        c.rank = 0;
        c.world = 4;
        c.slot_base = 0;
        nemochonk_ktq::step(&c, &batch);
        assert(c.step_fail.empty());
        bool saw_wht6_ov = false, saw_ln_arn6_ov = false;
        for (const auto& is : c.issues) {
            const auto* ro = b.op_of(is.op);
            if (!ro) continue;
            if (ro->op == "ar_wres_write_read_wht6_had_quant_i8g" &&
                op_param_i(*ro, "overlap", 0) == 1 && is.lane == 1)
                saw_wht6_ov = true;
            if (ro->op == "ar_rmsnorm_had_quant_i8g" &&
                op_param_i(*ro, "wire", -1) == 6 &&
                op_param_i(*ro, "overlap", 0) == 1 && is.lane == 1)
                saw_ln_arn6_ov = true;
        }
        assert(saw_wht6_ov && saw_ln_arn6_ov);
        assert(report_lint(lint_step(b, { &c })) == 0);
    }

    unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");
    std::printf("  -> Flash-422B router scatter M<=64 + TP4 wiring (wht6 ov, TP4 wire=0/6 ov, IQ8R relu2) OK\n");
}

struct NanoMetaFixture {
    std::string pat;
    std::string sharing;
    std::vector<std::pair<std::string, std::string>> kvs;
    std::vector<const char*> kk, vv;
    RadModelMeta meta{};

    explicit NanoMetaFixture(int64_t draft_vocab_parts = 0) {
        /* Compact Nano-95B schedule covering all 4 block forms (M-, ME, *E, M) and all 3 wide
         * residual ports (1-port, 2-port shortcut MoE, and 3-port final readout). */
        pat = "M-ME*EMEM-M";
        for (size_t i = 0; i < pat.size(); ++i) {
            if (i) sharing += ",";
            sharing += (pat[i] == '*') ? "full" : "off";
        }
        kvs = {
            { "hybrid_layer_pattern", pat },
            { "layer_naming_convention", "megatron" },
            { "ffn_type", "squared_relu" },
            { "squared_relu_tanh_clamp_scale", "16.0" },
            { "tied_embeddings", "0" },
            { "nope", "nope" },
            { "residual.wide_residual.num_residuals", "3" },
            { "residual.wide_residual.wide_embedding", "0" },
            { "residual.wide_residual.retention.max_forget", "0.1" },
            { "gdp.n_qk_heads", "24" },
            { "gdp.n_v_heads", "24" },
            { "gdp.qk_head_dim", "128" },
            { "gdp.v_head_dim", "64" },
            { "gdp.conv_kernel_size", "4" },
            { "gdp.output_gate", "mamba2" },
            { "gdp.decay.activation", "softplus" },
            { "gdp.num_householder", "3" },
            { "dsa.topk", "2048" },
            { "dsa.n_heads", "4" },
            { "dsa.head_dim", "128" },
            { "dsa.rope_head_dim", "0" },
            { "dsa.norm_eps", "1e-6" },
            { "dsa.sharing", sharing },
            { "dsa.ssmax_scaling", "0" },
            { "moe.num_experts", "256" },
            { "moe.num_experts_per_tok", "10" },
            { "moe.routed_scale", "2.0" },
            { "moe.expert_hidden_dim", "4096" },
            { "moe.num_shared_experts", "1" },
            { "moe.expert_latent_dim", "768" },
            { "moe.expert_latent_rms_norm", "1" },
            { "moe.shortcut_moe_pos1", "1" },
            { "moe.renorm_strategy", "NORMALIZED_SIGMOID" },
            { "moe.use_load_balancing_bias", "1" },
            { "moe.router_bias_space", "score" },
            { "mtp.n_layers", "1" },
            { "mtp.depth", "3" },
            { "mtp.norm_strategy", "megatron" },
            { "mtp.is_moe", "1" },
            { "mtp.shortcut_moe", "1" },
            { "mtp.nope", "nope" },
            { "mtp.dsa.topk", "2048" },
            { "mtp.dsa.n_heads", "4" },
            { "mtp.dsa.head_dim", "128" },
            { "mtp.dsa.rope_head_dim", "0" },
            { "mtp.dsa.norm_eps", "1e-6" },
        };
        if (draft_vocab_parts > 0)
            kvs.push_back({ "mtp.draft_vocab_parts", std::to_string(draft_vocab_parts) });
        for (const auto& kv : kvs) { kk.push_back(kv.first.c_str()); vv.push_back(kv.second.c_str()); }
        meta.arch_id = "mistrallarge5";
        meta.n_layers = (int)pat.size();
        meta.n_embd = 3072;
        meta.n_head = 32;
        meta.n_head_kv = 1;
        meta.head_dim = 256;
        meta.n_ff = 12288;
        meta.n_vocab = 131072;
        meta.n_ctx_train = 262144;
        meta.rms_eps = 1e-5f;
        meta.rope_theta = 10000.0f;
        meta.rope_scale = 1.0f;
        meta.n_kv = (int)kk.size();
        meta.kv_key = kk.data();
        meta.kv_val = vv.data();
    }

    static void fill_encs(RadBuilder& b, int64_t g8 = 128, bool with_u2_mtp = true) {
        auto add = [&](const std::string& k, RadEncoding e) { b.encs.push_back({ k, e }); };
        add("token_embd.weight", mk_bf16());
        add("mtp.eh_proj.weight", mk_iq8r(g8));
        add("mtp_linear.weight", mk_iq8r(g8));
        if (with_u2_mtp) {
            RadEncoding id_enc{};
            rad_enc_clear(&id_enc);
            rad_enc_copy_str(id_enc.scheme, "plain");
            rad_enc_add_plane(&id_enc, "codes", RAD_I32, 1, 1);
            add("mtp.draft_head.weight", mk_u2_head());
            add("mtp.draft_vocab.ids", id_enc);
            b.shapes["mtp.draft_head.weight"] = { 98304, 3072 };
            b.shapes["mtp.draft_vocab.ids"] = { 98304 };
        }
        add("ffn_up.weight", mk_iq8r(g8));
        add("ffn_down.weight", mk_iq8r(g8));
        add("ffn_up_shexp.weight", mk_iq8r(g8));
        add("ffn_down_shexp.weight", mk_iq8r(g8));
        add("ffn_latent_in.weight", mk_iq8r(g8));
        add("ffn_latent_out.weight", mk_iq8r(g8));
        add("ffn_gate_inp.weight", mk_bf16());
        add("ffn_up_exps.weight", mk_mxfp4());
        add("ffn_down_exps.weight", mk_mxfp4());
        add("gdp_in.weight", mk_iq8r(g8));
        add("gdp_out.weight", mk_iq8r(128));
        add("attn_qkv.weight", mk_iq8r(g8));
        add("attn_idx_wq_b.weight", mk_iq8r(g8));
        add("attn_output.weight", mk_iq8r(g8));
        /* Must come after attn_output.weight because RadBuilder matches b.encs by substring. */
        add("output.weight", mk_iq8r(128));
    }
};

void test_nano_c3_draft_vocab_parts_guard() {
    auto run_c3 = [](int world, int64_t meta_parts, int64_t expect_parts, bool expect_rerank) {
        NanoMetaFixture fx(meta_parts);
        RadBuilder b{};
        NanoMetaFixture::fill_encs(b, 128, true);
        RadBuildCtx ctx{};
        ctx.world_size = world;
        ctx.rank = 0;
        ctx.max_tok = 512;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 8;
        ctx.max_spec = 3;
        ctx.kv_dtype = RAD_F8E4M3;
        unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(m.have_mtp && m.mtp.q2 && m.mtp.shortlist_rows == 98304);
        assert(m.draft_vocab_parts == expect_parts);
        assert((m.mtp.dhead.op_drerank != 0) == expect_rerank);
    };

    /* (a) Omitted mtp.draft_vocab_parts on TP4 defaults to 2 -> parts_ok == false (safe fallback). */
    run_c3(4, 0, 2, false);
    /* (b) Explicit mtp.draft_vocab_parts=4 on TP4 enables sharded logit_rerank_i8. */
    run_c3(4, 4, 4, true);
    /* (c) Omitted mtp.draft_vocab_parts on TP2 defaults to 2 -> legacy --parts 2 keeps working. */
    run_c3(2, 0, 2, true);
    std::printf("  -> Nano C3 draft_vocab_parts guard (TP4 omitted fail-closed, TP4=4 on, TP2 omitted on) OK\n");
}

void test_nano_gdp_fused22_g128_g256_and_min_seqs_cache() {
    auto setup_nano_gdp = [](RadBuilder& b, int64_t g8, bool undecl_rsplit,
                             GdpQ& gdp, rad_kvgroup& kvs, rad_kvgroup& kvc) {
        if (undecl_rsplit) b.undeclared.insert("nemo_gdp_update_rsplit");
        b.encs = {
            { "blk.0.gdp_in.weight", mk_iq8r(g8) },
            { "layers.0.attention.wq.weight", mk_iq8r(g8) },
            { "layers.0.attention.wk.weight", mk_iq8r(g8) },
            { "layers.0.attention.wv.weight", mk_iq8r(g8) },
            { "layers.0.attention.wo_gate.weight", mk_iq8r(g8) },
            { "layers.0.attention.w_decay.weight", mk_bf16() },
            { "layers.0.attention.w_beta.weight", mk_bf16() },
            { "blk.0.gdp_out.weight", mk_iq8r(g8) },
            { "layers.0.attention.wo.weight", mk_iq8r(g8) },
        };
        Geom g{};
        g.n_embd = 3072; g.max_tok = 64; g.max_seqs = 8; g.world = 2; g.rank = 0;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.eps = 1e-5; g.i8_group = g8;
        GdpQ::Config cfg{};
        cfg.n_head_all = 24; cfg.n_head = 12; /* Nano TP2: zd = 768 (divisible by 128 & 256) */
        cfg.head_k = 128; cfg.head_v = 64; cfg.conv_width = 4; cfg.householder = 3;
        cfg.norm_eps = 1e-5; cfg.decay_lower_bound = -INFINITY;
        Names nm{};
        GdpQ::Wire w{};
        w.h.x = decl_b(&b, "act_x", RAD_BF16, { 64, 3072 });
        w.h.q8 = decl_b(&b, "act_q8", RAD_I8, { 64, 3072 });
        w.h.s8 = decl_b(&b, "act_s8", RAD_F32, { 64, 3072 / g8 });
        w.h.g8 = g8; w.h.q8_fed = true; w.h.q8_rot = true;
        w.out = decl_b(&b, "branch", RAD_BF16, { 64, 3072 });
        RadKVGroupDecl sdecl{};
        sdecl.kind = RAD_KV_LINEAR; sdecl.dtype = RAD_F32; sdecl.n_head_kv = cfg.n_head;
        sdecl.state_dim[0] = cfg.head_v; sdecl.state_dim[1] = cfg.head_k;
        RadKVGroupDecl cdecl{};
        cdecl.kind = RAD_KV_CONV; cdecl.dtype = RAD_BF16; cdecl.n_head_kv = 1;
        cdecl.head_dim = cfg.conv_dim(); cdecl.conv_width = cfg.conv_width;
        kvs = rad_decl_kv_group(&b, "gdp_s", &sdecl);
        kvc = rad_decl_kv_group(&b, "gdp_c", &cdecl);
        assert(GdpQ::buffers(&b, nm, g, cfg, &w, true, g8) == RAD_OK);
        assert(gdp.declare(&b, nm, g, cfg, 0, kvs, kvc, w,
                           GdpQ::Src::from(nm, "layers.0.attention")) == RAD_OK);
    };

    /* 1) Nano !bounded_decay with g8=128 and g8=256 both prefer OOT nemo_gdp_update_rsplit
     *    omitting decay_lower_bound (no group param; kernel infers group from o_scale shape). */
    unsetenv("RADIANCE_NEMO_GDP_FUSED22");
    unsetenv("RADIANCE_NEMO_GDP_FUSED22_MIN_SEQS");
    for (int64_t g8 : { (int64_t)128, (int64_t)256 }) {
        RadBuilder b{};
        GdpQ gdp{};
        rad_kvgroup kvs = 0, kvc = 0;
        setup_nano_gdp(b, g8, false, gdp, kvs, kvc);
        assert(gdp.op_update_fused22 != 0);
        const auto* f22 = b.op_of(gdp.op_update_fused22);
        assert(f22 && f22->op == "nemo_gdp_update_rsplit");
        assert(op_param_f(*f22, "decay_lower_bound", 999.0) == 999.0);
        assert(op_param_i(*f22, "group", -1) == -1);
        assert(gdp.w.o.g8 == g8);
        assert(gdp.f22_min_seqs == 1);
    }

    /* 2) Stock fallback safety: when nemo_gdp_update_rsplit is absent, g8=256 must NOT fall back
     *    to stock gdp_update (which only handles g8=128); g8=128 still falls back cleanly. */
    {
        RadBuilder b256{};
        GdpQ gdp256{};
        rad_kvgroup kvs = 0, kvc = 0;
        setup_nano_gdp(b256, 256, true, gdp256, kvs, kvc);
        assert(gdp256.op_update_fused22 == 0);
    }
    {
        RadBuilder b128{};
        GdpQ gdp128{};
        rad_kvgroup kvs = 0, kvc = 0;
        setup_nano_gdp(b128, 128, true, gdp128, kvs, kvc);
        assert((gdp128.op_update_fused22 != 0) == kStockF22);
        assert(!kStockF22 || b128.op_of(gdp128.op_update_fused22)->op == "gdp_update");
    }

    /* 3) RADIANCE_NEMO_GDP_FUSED22_MIN_SEQS is cached in GdpQ::declare() (no getenv in step()). */
    {
        setenv("RADIANCE_NEMO_GDP_FUSED22_MIN_SEQS", "2", 1);
        RadBuilder b{};
        GdpQ gdp{};
        rad_kvgroup kvs = 0, kvc = 0;
        setup_nano_gdp(b, 256, false, gdp, kvs, kvc);
        unsetenv("RADIANCE_NEMO_GDP_FUSED22_MIN_SEQS");
        assert(gdp.f22_min_seqs == 2);

        int32_t st_idx[8] = {}, ctx_len[2] = { 64, 64 }, n_acc[2] = { 0, 0 };
        RadKVGroupBatch kvb[2]{};
        kvb[0].group = kvs; kvb[0].state_index = st_idx; kvb[0].state_index_pitch = 4;
        kvb[1].group = kvc; kvb[1].state_index = st_idx; kvb[1].state_index_pitch = 1;

        /* D=1 (< cached f22_min_seqs=2): skips fused22 even after env var was unset. */
        int32_t cu1[2] = { 0, 4 };
        RadBatch b1{};
        b1.n_tok = 4; b1.n_seq = 1; b1.phase = RAD_PHASE_DECODE; b1.max_q_len = 4;
        b1.cu_seqlens = cu1; b1.ctx_lens = ctx_len; b1.num_accepted = n_acc;
        b1.kv = kvb; b1.n_kv_groups = 2;
        RadCtx c1{ &b, &b1 };
        gdp.step(&c1, &b1);
        int n_f22_1 = 0, n_conv_1 = 0;
        for (const auto& is : c1.issues) {
            if (is.op == gdp.op_update_fused22) ++n_f22_1;
            if (is.op == gdp.op_conv) ++n_conv_1;
        }
        assert(n_f22_1 == 0 && n_conv_1 == 1);

        /* D=2 (>= cached f22_min_seqs=2): invokes 22-operand nemo_gdp_update_rsplit. */
        int32_t cu2[3] = { 0, 4, 8 };
        RadBatch b2{};
        b2.n_tok = 8; b2.n_seq = 2; b2.phase = RAD_PHASE_DECODE; b2.max_q_len = 4;
        b2.cu_seqlens = cu2; b2.ctx_lens = ctx_len; b2.num_accepted = n_acc;
        b2.kv = kvb; b2.n_kv_groups = 2;
        RadCtx c2{ &b, &b2 };
        gdp.step(&c2, &b2);
        int n_f22_2 = 0, n_conv_2 = 0;
        for (const auto& is : c2.issues) {
            if (is.op == gdp.op_update_fused22 && is.opd.size() == 22) ++n_f22_2;
            if (is.op == gdp.op_conv) ++n_conv_2;
        }
        assert(n_f22_2 == 1 && n_conv_2 == 0);
    }
    std::printf("  -> Nano GDP fused22 (g8=128/256 OOT rsplit, stock guard, cached MIN_SEQS) OK\n");
}

void test_nano_tp4_collectives_and_tp2_wht6_ov() {
    auto step_model = [](RadBuilder& b, const Model& m, int world, int64_t T) {
        std::vector<int32_t> tok_ids((size_t)T, 1), pos((size_t)T, 0), slots((size_t)T, 0);
        std::vector<int32_t> bt(8 * 64, 0);
        int32_t cu[2] = { 0, (int32_t)T }, out1[1] = { (int32_t)(T - 1) }, seq0[1] = { 0 };
        int32_t seqused1[1] = { (int32_t)std::max<int64_t>(64, T) };
        int32_t ctx_len1[1] = { T >= 64 ? 0 : 64 }, n_acc1[1] = { 0 }, st_idx[8] = {};
        std::vector<RadKVGroupBatch> kvb;
        const rad_kvgroup kgs[4] = { m.gdp_state, m.gdp_conv, m.sdsa_caches.core, m.sdsa_caches.index };
        for (rad_kvgroup kg : kgs) {
            if (!kg) continue;
            RadKVGroupBatch kb{};
            kb.group = kg;
            kb.slot_mapping = slots.data();
            kb.block_table = bt.data();
            kb.block_table_pitch = 64;
            kb.seqused = seqused1;
            kb.state_index = st_idx;
            kb.state_index_pitch = 4;
            kvb.push_back(kb);
        }
        RadBatch batch{};
        batch.n_tok = T;
        batch.n_seq = 1;
        batch.phase = (T >= 64) ? RAD_PHASE_PREFILL : RAD_PHASE_DECODE;
        batch.max_q_len = (int32_t)T;
        batch.draft_pass = 0;
        batch.n_out = 1;
        batch.out_ids = out1;
        batch.n_draft_out = 1;
        batch.draft_out_ids = out1;
        batch.seq_ids = seq0;
        batch.token_ids = tok_ids.data();
        batch.positions = pos.data();
        batch.cu_seqlens = cu;
        batch.ctx_lens = ctx_len1;
        batch.num_accepted = n_acc1;
        batch.kv = kvb.data();
        batch.n_kv_groups = (int)kvb.size();
        RadCtx c{ &b, &batch };
        c.rank = 0;
        c.world = world;
        c.slot_base = 0;
        nemochonk_ktq::step(&c, &batch);
        assert(c.step_fail.empty());
        assert(report_lint(lint_step(b, { &c })) == 0);
        return c;
    };

    /* 1) Nano TP4 (n=3072, n_lat=768, world=4) with prefill overlap & explicit parts=4:
     *    verifies all 4-rank fused collectives, dual-lane overlap, lint_step, and T-invariance. */
    setenv("RADIANCE_NEMO_PREFILL_OVERLAP", "1", 1);
    {
        NanoMetaFixture fx(4);
        RadBuilder b{};
        NanoMetaFixture::fill_encs(b, 128, true);
        RadBuildCtx ctx{};
        ctx.world_size = 4;
        ctx.rank = 0;
        ctx.max_tok = 2048;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 8;
        ctx.max_spec = 3;
        ctx.kv_dtype = RAD_F8E4M3;
        ctx.tp_wire_lossy = 1;
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(m.dual_lane);
        assert(m.mtp.dhead.op_drerank != 0);

        int n_wres_ar = 0, n_wres_wht6 = 0, n_wres_wht6_ov = 0, n_pack_3840 = 0;
        int n_lat_gather_ar = 0, n_ln_w0 = 0, n_ln_w0_ov = 0, n_ln_w6 = 0, n_ln_w6_ov = 0;
        int n_mtp_enorm = 0, n_mtp_join = 0, n_mtp_head = 0;
        for (const auto& o : b.ops) {
            if ((o.op == "ar_wres_write_read_norm_had_quant_i8g" ||
                 o.op == "ar_wres_write_read2_norm_had_quant_i8g" ||
                 o.op == "ar_wres_write_readout_rmsnorm") &&
                op_param_i(o, "world_size") == 4 && op_param_i(o, "n") == 3072)
                ++n_wres_ar;
            if ((o.op == "ar_wres_write_read_wht6_had_quant_i8g" ||
                 o.op == "ar_wres_write_read2_wht6_had_quant_i8g" ||
                 o.op == "ar_wres_write_readout_wht6_rmsnorm") &&
                op_param_i(o, "world_size") == 4 && op_param_i(o, "n") == 3072) {
                if (op_param_i(o, "overlap", 0) == 1) ++n_wres_wht6_ov;
                else ++n_wres_wht6;
            }
            if (o.op == "ar_wres_write_read_moe_gather_norm_had_quant_i8g" &&
                op_param_i(o, "world_size") == 4 && op_param_i(o, "n") == 3072 &&
                op_param_i(o, "n_lat") == 768)
                ++n_pack_3840;
            if (o.op == "ar_moe_gather_rmsnorm_had_quant_i8g" &&
                op_param_i(o, "world_size") == 4 && op_param_i(o, "n") == 768)
                ++n_lat_gather_ar;
            if (o.op == "ar_rmsnorm_had_quant_i8g" &&
                op_param_i(o, "world_size") == 4 && op_param_i(o, "n") == 768) {
                const int64_t wire = op_param_i(o, "wire", -1);
                const int64_t ov = op_param_i(o, "overlap", 0);
                if (wire == 0 && ov == 0) ++n_ln_w0;
                if (wire == 0 && ov == 1) ++n_ln_w0_ov;
                if (wire == 6 && ov == 0) ++n_ln_w6;
                if (wire == 6 && ov == 1) ++n_ln_w6_ov;
            }
            if (o.op == "mtp_ar_enorm_hnorm_had_quant_i8g" &&
                op_param_i(o, "world_size") == 4 && op_param_i(o, "n") == 3072)
                ++n_mtp_enorm;
            if (o.op == "mtp_ar_join_dual_norm_had_quant_i8g" &&
                op_param_i(o, "world_size") == 4 && op_param_i(o, "n") == 3072)
                ++n_mtp_join;
            if (o.op == "mtp_ar_add2_rmsnorm_quant_i8" &&
                op_param_i(o, "world_size") == 4 && op_param_i(o, "n") == 3072)
                ++n_mtp_head;
        }
        assert(n_wres_ar >= 11);
        assert(n_wres_wht6 >= 11);
        assert(n_wres_wht6_ov == 3);
        assert(n_pack_3840 == 3);
        assert(n_lat_gather_ar == 4); /* 3 trunk MoE + 1 MTP MoE */
        assert(n_ln_w0 == 4 && n_ln_w0_ov == 4);
        assert(n_ln_w6 == 4 && n_ln_w6_ov == 4);
        assert(n_mtp_enorm == 3 && n_mtp_join == 1 && n_mtp_head == 1);

        /* Step decode (T=4), verify (T=16), and prefill (T=1024) on Nano TP4. */
        RadCtx c4 = step_model(b, m, 4, 4);
        int iss_pack = 0, iss_f22 = 0;
        for (const auto& is : c4.issues) {
            const auto* ro = b.op_of(is.op);
            if (!ro) continue;
            if (ro->op == "ar_wres_write_read_moe_gather_norm_had_quant_i8g") ++iss_pack;
            if (ro->op == "nemo_gdp_update_rsplit" && is.opd.size() == 22) ++iss_f22;
        }
        assert(iss_pack == 3 && iss_f22 == 5);
        (void)step_model(b, m, 4, 16);

        RadCtx c1024 = step_model(b, m, 4, 1024);
        bool saw_wht6_ov = false, saw_ln_w6_ov = false;
        for (const auto& is : c1024.issues) {
            const auto* ro = b.op_of(is.op);
            if (!ro) continue;
            if (ro->op == "ar_wres_write_read_wht6_had_quant_i8g" &&
                op_param_i(*ro, "world_size") == 4 && op_param_i(*ro, "overlap", 0) == 1 &&
                is.lane == 1)
                saw_wht6_ov = true;
            if (ro->op == "ar_rmsnorm_had_quant_i8g" &&
                op_param_i(*ro, "world_size") == 4 && op_param_i(*ro, "n") == 768 &&
                op_param_i(*ro, "wire", -1) == 6 && op_param_i(*ro, "overlap", 0) == 1 &&
                is.lane == 1)
                saw_ln_w6_ov = true;
        }
        assert(saw_wht6_ov && saw_ln_w6_ov);

        /* T-invariance on Nano TP4: declare at max_tok=64 produces the exact same op sequence. */
        RadBuilder b_small{};
        NanoMetaFixture::fill_encs(b_small, 128, true);
        RadBuildCtx ctx_s = ctx;
        ctx_s.max_tok = 64;
        assert(nemochonk_ktq::declare(&b_small, &fx.meta, &ctx_s) == RAD_OK);
        for (const auto& o : b_small.ops)
            for (const auto& p : o.p)
                if (p.kind == RAD_P_RANGE) assert(p.ival <= p.ihi);
        assert(b.ops.size() == b_small.ops.size());
        assert(b.bufs.size() == b_small.bufs.size());
        assert(b.weights.size() == b_small.weights.size());
        assert(b.concurrent.size() == b_small.concurrent.size());
        for (size_t i = 0; i < b.ops.size(); ++i)
            assert(b.ops[i].op == b_small.ops[i].op);
    }

    /* 2) Nano TP2 (n=3072, n_lat=768, world=2) with prefill overlap:
     *    verifies 2-rank WHT6 overlap=1 on both WideWrite and latent AR+norm (op_ln_arn6_ov). */
    {
        NanoMetaFixture fx(0);
        RadBuilder b{};
        NanoMetaFixture::fill_encs(b, 128, true);
        RadBuildCtx ctx{};
        ctx.world_size = 2;
        ctx.rank = 0;
        ctx.max_tok = 2048;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 8;
        ctx.max_spec = 3;
        ctx.kv_dtype = RAD_F8E4M3;
        ctx.tp_wire_lossy = 1;
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(m.dual_lane);
        const Layer* moe_lay = nullptr;
        for (const auto& lay : m.layers)
            if (lay.bl.ffn == 'E') { moe_lay = &lay; break; }
        assert(moe_lay != nullptr);
        assert(moe_lay->mix_write.op_ar_write_read_wht6_ov != 0);
        assert(moe_lay->moe.op_ln_arn6_ov != 0);
        assert(op_param_i(*b.op_of(moe_lay->mix_write.op_ar_write_read_wht6_ov), "overlap") == 1);
        assert(op_param_i(*b.op_of(moe_lay->moe.op_ln_arn6_ov), "wire") == 6);
        assert(op_param_i(*b.op_of(moe_lay->moe.op_ln_arn6_ov), "overlap") == 1);

        RadCtx c1024 = step_model(b, m, 2, 1024);
        bool saw_wht6_ov = false, saw_ln_w6_ov = false;
        for (const auto& is : c1024.issues) {
            const auto* ro = b.op_of(is.op);
            if (!ro) continue;
            if (ro->op == "ar_wres_write_read_wht6_had_quant_i8g" &&
                op_param_i(*ro, "world_size") == 2 && op_param_i(*ro, "overlap", 0) == 1 &&
                is.lane == 1)
                saw_wht6_ov = true;
            if (ro->op == "ar_rmsnorm_had_quant_i8g" &&
                op_param_i(*ro, "world_size") == 2 && op_param_i(*ro, "n") == 768 &&
                op_param_i(*ro, "wire", -1) == 6 && op_param_i(*ro, "overlap", 0) == 1 &&
                is.lane == 1)
                saw_ln_w6_ov = true;
        }
        assert(saw_wht6_ov && saw_ln_w6_ov);
    }
    unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");
    std::printf("  -> Nano TP4 collectives + T-invariance + TP2 WHT6/ln_arn6 overlap=1 OK\n");
}

/* Pre-empt upstream #1453 concurrent-collective deadlock under prefill overlap (no_router_row_split)
 * and verify upstream #1538 >4 GiB b_gram_dne calibration OOM guard + RADIANCE_CALIB_EXPERTS. */
void test_no_router_row_split_and_calib_dne_guard() {
    Flash422bMetaFixture fx;
    unsetenv("RADIANCE_NEMO_MTP_SHARD_EH");
    unsetenv("RADIANCE_NEMO_SHARD_SHARED");

    /* 1. Explicit opt-out (RADIANCE_NEMO_PREFILL_OVERLAP=0) disables dual_lane,
     * leaves no_router_row_split unset, and registers zero concurrent buffers or lane-1 ops. */
    {
        setenv("RADIANCE_NEMO_PREFILL_OVERLAP", "0", 1);
        assert(!NemoChonkMoe::want_prefill_overlap());
        RadBuilder b{};
        Flash422bMetaFixture::fill_encs(b, false);
        RadBuildCtx ctx{};
        ctx.world_size = 4;
        ctx.rank = 0;
        ctx.max_tok = 2048;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 8;
        ctx.max_spec = 0;
        ctx.kv_dtype = RAD_F8E4M3;
        ctx.tp_wire_lossy = 1;
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(!m.dual_lane);
        assert(!m.moe_cfg.no_router_row_split);
        assert(b.concurrent.empty());
        assert(b.lane1_w0 < 0 && b.lane1_w1 < 0);
        for (const auto& o : b.ops) assert(op_param_i(o, "overlap", 0) == 0);
        bool saw_moe = false;
        for (const auto& lay : m.layers) {
            if (lay.bl.ffn != 'E') continue;
            saw_moe = true;
            assert(!lay.moe.cfg.no_router_row_split);
            assert(!lay.moe.moe.c.no_router_row_split);
        }
        assert(saw_moe);
    }

    /* 2. Default (RADIANCE_NEMO_PREFILL_OVERLAP unset) enables dual_lane and no_router_row_split,
     * running T=1024 overlap step without issuing any all_gather inside GlmRouter. */
    {
        unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");
        assert(NemoChonkMoe::want_prefill_overlap());
        RadBuilder b{};
        Flash422bMetaFixture::fill_encs(b, false);
        RadBuildCtx ctx{};
        ctx.world_size = 4;
        ctx.rank = 0;
        ctx.max_tok = 2048;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 8;
        ctx.max_spec = 0;
        ctx.kv_dtype = RAD_F8E4M3;
        ctx.tp_wire_lossy = 1;
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(m.dual_lane);
        assert(m.moe_cfg.no_router_row_split);
        assert(!b.concurrent.empty());
        assert(b.lane1_w0 >= 0 && b.lane1_w1 >= b.lane1_w0);
        bool saw_moe = false;
        for (const auto& lay : m.layers) {
            if (lay.bl.ffn != 'E') continue;
            saw_moe = true;
            assert(lay.moe.cfg.no_router_row_split);
            assert(lay.moe.moe.c.no_router_row_split);
            assert(lay.moe.moe.glm_router.split.min_rows == 0);
        }
        assert(saw_moe);

        std::vector<int32_t> tok_ids(1024, 1), pos(1024, 0), slots(1024, 0), bt(8 * 64, 0);
        int32_t cu[2] = { 0, 1024 }, out1[1] = { 1023 }, seqused1[1] = { 1024 };
        int32_t ctx_len1[1] = { 1024 }, n_acc1[1] = { 0 }, st_idx[8] = {};
        std::vector<RadKVGroupBatch> kvb;
        const rad_kvgroup kgs[4] = { m.gdp_state, m.gdp_conv, m.sdsa_caches.core, m.sdsa_caches.index };
        for (rad_kvgroup kg : kgs) {
            if (!kg) continue;
            RadKVGroupBatch kb{};
            kb.group = kg;
            kb.slot_mapping = slots.data();
            kb.block_table = bt.data();
            kb.block_table_pitch = 64;
            kb.seqused = seqused1;
            kb.state_index = st_idx;
            kb.state_index_pitch = 4;
            kvb.push_back(kb);
        }
        RadBatch batch{};
        batch.n_tok = 1024;
        batch.n_seq = 1;
        batch.phase = RAD_PHASE_PREFILL;
        batch.max_q_len = 1024;
        batch.n_out = 1;
        batch.out_ids = out1;
        batch.token_ids = tok_ids.data();
        batch.positions = pos.data();
        batch.cu_seqlens = cu;
        batch.ctx_lens = ctx_len1;
        batch.num_accepted = n_acc1;
        batch.kv = kvb.data();
        batch.n_kv_groups = (int)kvb.size();
        RadCtx c{ &b, &batch };
        c.rank = 0;
        c.world = 4;
        c.slot_base = 0;
        nemochonk_ktq::step(&c, &batch);
        assert(c.step_fail.empty());
        bool saw_router_proj = false, saw_router_sel = false;
        for (const auto& is : c.issues) {
            const auto* ro = b.op_of(is.op);
            if (!ro) continue;
            assert(ro->op != "all_gather");
            if (ro->op == "gemm_nt_f32" && is.lane == 0) saw_router_proj = true;
            if (ro->op == "nemo_router_sigmoid_topk" && is.lane == 0) saw_router_sel = true;
        }
        assert(saw_router_proj && saw_router_sel);
        assert(report_lint(lint_step(b, { &c })) == 0);
    }
    unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");

    /* 3. MoeQKTQ b_gram_dne >4 GiB calibration OOM guard and RADIANCE_CALIB_EXPERTS override. */
    setenv("RADIANCE_CALIB_DIR", "/tmp/rad_calib_test", 1);
    auto check_calib_dne = [&](int64_t ne, int64_t ff, const char* env_val, bool expect_dne) {
        if (env_val) setenv("RADIANCE_CALIB_EXPERTS", env_val, 1);
        else         unsetenv("RADIANCE_CALIB_EXPERTS");

        RadBuilder b{};
        b.encs.push_back({ "ffn_up_exps", mk_bf16() });
        b.encs.push_back({ "ffn_down_exps", mk_bf16() });
        b.encs.push_back({ "glm_router", mk_bf16() });

        Names nm{};
        Geom g{};
        g.world = 1;
        g.rank = 0;
        g.n_embd = 256;
        g.max_tok = 8;
        g.dtype = "bf16";
        g.act_dtype = RAD_BF16;
        g.w_bf16 = true;
        g.eps = 1e-5;

        MoeQKTQ::Src src{};
        src.router = "layers.0.gate.weight";
        src.router_bias = "layers.0.router_biases";
        src.experts = "layers.0.experts";
        src.expert_up = "w1";
        src.expert_down = "w2";
        src.cfg.n_expert = ne;
        src.cfg.n_expert_all = ne;
        src.cfg.expert_base = 0;
        src.cfg.top_k = 2;
        src.cfg.n_ff_exp = ff;
        src.cfg.n_ff_exp_full = ff;
        src.cfg.rows = 8;
        src.cfg.sigmoid_router = 1;
        src.cfg.norm_topk = 1;
        src.cfg.route_scale = 1.0;
        src.cfg.ungated = 1;
        src.cfg.no_reduce = 1;
        src.cfg.expert_bf16 = 1;
        src.cfg.calib = 1;
        src.cfg.calib_out = "/tmp/rad_calib_test";

        const int64_t slots = src.cfg.rows * src.cfg.top_k;
        MoeQKTQ::Wire w{};
        w.h.x = decl_b(&b, "hx", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
        w.logits = decl_b(&b, "logits", RAD_F32, { g.max_tok, ne });
        w.ids = decl_b(&b, "ids", RAD_I32, { g.max_tok, src.cfg.top_k });
        w.ew = decl_b(&b, "ew", RAD_F32, { g.max_tok, src.cfg.top_k });
        w.eoff = decl_b(&b, "eoff", RAD_I32, { ne + 1 });
        w.ecnt = decl_b(&b, "ecnt", RAD_I32, { ne }, RAD_BUF_PERSIST);
        w.sorted = decl_b(&b, "sorted", RAD_I32, { slots });
        w.egu = decl_b(&b, "egu", RAD_BF16, { slots, ff });
        w.eff.x = decl_b(&b, "eff", RAD_BF16, { slots, ff });
        w.edn = decl_b(&b, "edn", RAD_BF16, { slots, g.n_embd });

        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
        assert(moe.b_gram_gu != 0 && moe.op_gram_gu != 0);
        assert(moe.b_gram_dn != 0 && moe.op_gram_dn != 0);
        if (expect_dne) {
            assert(moe.b_gram_dne != 0 && moe.op_gram_dne != 0);
        } else {
            assert(moe.b_gram_dne == 0 && moe.op_gram_dne == 0);
            int32_t cu[2] = { 0, 8 };
            RadBatch batch{};
            batch.n_tok = 8;
            batch.n_seq = 1;
            batch.phase = RAD_PHASE_PREFILL;
            batch.cu_seqlens = cu;
            RadCtx c{ &b, &batch };
            c.rank = 0;
            c.world = 1;
            moe.step(&c, &batch);
            assert(c.step_fail.empty());
            int gram_cnt = 0;
            for (const auto& is : c.issues) {
                const auto* ro = b.op_of(is.op);
                if (ro && ro->op == "gram_accum") ++gram_cnt;
            }
            assert(gram_cnt == 2);
            assert(report_lint(lint_step(b, { &c })) == 0);
        }
    };

    /* 32 * 7168 * 7168 * 4 = 6.125 GiB > 4 GiB: skipped by default, enabled by =1. */
    check_calib_dne(32, 7168, nullptr, false);
    check_calib_dne(32, 7168, "1", true);
    /* 4 * 256 * 256 * 4 = 1 MiB <= 4 GiB: enabled by default, skipped by =0. */
    check_calib_dne(4, 256, nullptr, true);
    check_calib_dne(4, 256, "0", false);

    unsetenv("RADIANCE_CALIB_EXPERTS");
    unsetenv("RADIANCE_CALIB_DIR");
    std::printf("  -> no_router_row_split (overlap T=1024 zero router all_gather) + b_gram_dne >4 GiB guard OK\n");
}

void test_wide_write_pre_add_u2_prefill_wiring() {
    auto has_buf = [](const std::vector<rad_buf>& v, rad_buf id) {
        for (rad_buf b : v) if (b == id) return true;
        return false;
    };
    WideResid::Config wc{};
    wc.streams = 3;
    wc.max_forget = 0.1;

    auto mk_geom = [](bool wire_exact, int world) {
        Geom g{};
        g.n_embd = 3072;
        g.n_head_all = 16;
        g.head_dim = 256;
        g.max_tok = 512;
        g.max_seqs = 8;
        g.world = world;
        g.rank = 0;
        g.dtype = "bf16";
        g.act_dtype = RAD_BF16;
        g.eps = 1e-5;
        g.i8_group = 256;
        g.wire_exact = wire_exact;
        return g;
    };

    auto mk_nr = [](RadBuilder& b, WideWrite::NextRead& nr) {
        ActQ o1{};
        o1.x  = decl_b(&b, "o1x", RAD_BF16, { 512, 3072 }, RAD_BUF_PERSIST);
        o1.q8 = decl_b(&b, "o1q", RAD_I8,   { 512, 3072 }, RAD_BUF_PERSIST);
        o1.s8 = decl_b(&b, "o1s", RAD_F32,  { 512, 12   }, RAD_BUF_PERSIST);
        o1.g8 = 256; o1.q8_fed = true; o1.q8_rot = true;
        nr = WideWrite::NextRead{};
        nr.ports = 1;
        nr.r1 = decl_w(&b, "r1", RAD_F32, { 3 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        nr.w1 = decl_w(&b, "w1", RAD_F32, { 3072 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        nr.out1 = o1;
        nr.want_x1 = false;
    };

    unsetenv("RADIANCE_NEMO_FUSE_AR_READ");
    unsetenv("RADIANCE_NEMO_WHT6_WRES_FUSE");
    const WideWrite::Src ws{ "w.wl", "w.rl" };

    /* 1a. Enabled (dual partial u2, fuse_ar=true, reduce_u2=true, TP4 exact fallback + op_write_read):
     *     T=1 runs 1-launch fused collective; T=128 runs add(u,u2)->all_reduce(u)->wres_write_read(u,NONE). */
    {
        RadBuilder b{};
        Names nm{};
        const Geom g = mk_geom(true, 4);
        const rad_buf S  = decl_b(&b, "S",  RAD_BF16, { 512, 9216 }, RAD_BUF_PERSIST);
        const rad_buf u  = decl_b(&b, "u",  RAD_BF16, { 512, 3072 }, RAD_BUF_PERSIST);
        const rad_buf u2 = decl_b(&b, "u2", RAD_BF16, { 512, 3072 }, RAD_BUF_PERSIST);
        WideWrite::NextRead nr{};
        mk_nr(b, nr);

        WideWrite ww{};
        assert(ww.declare(&b, nm, g, wc, 0, "blk.0.w", ws, u, u2, S, true, &nr, true) == RAD_OK);
        assert(ww.op_ar_write_read != 0 && ww.ar_write_max_rows == 64);
        assert(ww.op_ar_write_read_pf == 0 && ww.op_ar_write_read_wht6_pf == 0);
        assert(ww.op_ar_fallback != 0 && ww.op_write_read != 0);
        assert(ww.op_pre_add_u2 != 0);

        const auto* padd = b.op_of(ww.op_pre_add_u2);
        assert(padd && padd->op == "add");
        assert(op_param_i(*padd, "n") == 3072 && op_param_s(*padd, "dtype") == "bf16");
        assert(has_buf(padd->reads, u) && has_buf(padd->reads, u2) && has_buf(padd->writes, u));
        assert(!has_buf(b.op_of(ww.op_write_read)->reads, u2));
        assert(!has_buf(b.op_of(ww.op)->reads, u2));

        {
            RadCtx ctx{ &b };
            ww.step(&ctx, 1);
            assert(ctx.issues.size() == 1);
            assert(ctx.issues[0].op == ww.op_ar_write_read && ctx.issues[0].n == 1);
            assert(ctx.issues[0].opd[0].kind == RAD_OPK_BUF && ctx.issues[0].opd[0].handle == u);
            assert(ctx.issues[0].opd[1].kind == RAD_OPK_BUF && ctx.issues[0].opd[1].handle == u2);
            assert(report_lint(lint_step(b, { &ctx })) == 0);
        }
        {
            RadCtx ctx{ &b };
            ww.step(&ctx, 128);
            assert(ctx.issues.size() == 3);
            assert(ctx.issues[0].op == ww.op_pre_add_u2 && ctx.issues[0].n == 128);
            assert(ctx.issues[0].opd[0].handle == u && ctx.issues[0].opd[1].handle == u2 &&
                   ctx.issues[0].opd[2].handle == u);
            assert(ctx.issues[1].op == ww.op_ar_fallback && ctx.issues[1].n == 128 * 3072);
            assert(ctx.issues[1].opd[0].handle == u && ctx.issues[1].opd[1].kind == RAD_OPK_NONE);
            assert(ctx.issues[2].op == ww.op_write_read && ctx.issues[2].n == 128);
            assert(ctx.issues[2].opd[0].handle == u && ctx.issues[2].opd[1].kind == RAD_OPK_NONE);
            assert(report_lint(lint_step(b, { &ctx })) == 0);
        }
    }

    /* 1b. Enabled without NextRead (plain ar_wres_write at T=1 vs add + all_reduce + wres_write at T=128). */
    {
        RadBuilder b{};
        Names nm{};
        const Geom g = mk_geom(true, 2);
        const rad_buf S  = decl_b(&b, "S",  RAD_BF16, { 512, 9216 }, RAD_BUF_PERSIST);
        const rad_buf u  = decl_b(&b, "u",  RAD_BF16, { 512, 3072 }, RAD_BUF_PERSIST);
        const rad_buf u2 = decl_b(&b, "u2", RAD_BF16, { 512, 3072 }, RAD_BUF_PERSIST);

        WideWrite ww{};
        assert(ww.declare(&b, nm, g, wc, 0, "blk.0.w", ws, u, u2, S, true, nullptr, true) == RAD_OK);
        assert(ww.op_ar_write != 0 && ww.op_ar_fallback != 0 && ww.op_pre_add_u2 != 0 &&
               ww.op_write_read == 0);
        assert(!has_buf(b.op_of(ww.op)->reads, u2));

        {
            RadCtx ctx{ &b };
            ww.step(&ctx, 1);
            assert(ctx.issues.size() == 1 && ctx.issues[0].op == ww.op_ar_write);
            assert(ctx.issues[0].opd[1].kind == RAD_OPK_BUF && ctx.issues[0].opd[1].handle == u2);
            assert(report_lint(lint_step(b, { &ctx })) == 0);
        }
        {
            RadCtx ctx{ &b };
            ww.step(&ctx, 128);
            assert(ctx.issues.size() == 3);
            assert(ctx.issues[0].op == ww.op_pre_add_u2);
            assert(ctx.issues[1].op == ww.op_ar_fallback);
            assert(ctx.issues[2].op == ww.op && ctx.issues[2].opd[1].kind == RAD_OPK_NONE);
            assert(report_lint(lint_step(b, { &ctx })) == 0);
        }
    }

    /* 2. Disabled (dual replicated u2: reduce_u2=false): u2 stays after all_reduce on prefill. */
    {
        RadBuilder b{};
        Names nm{};
        const Geom g = mk_geom(true, 4);
        const rad_buf S  = decl_b(&b, "S",  RAD_BF16, { 512, 9216 }, RAD_BUF_PERSIST);
        const rad_buf u  = decl_b(&b, "u",  RAD_BF16, { 512, 3072 }, RAD_BUF_PERSIST);
        const rad_buf u2 = decl_b(&b, "u2", RAD_BF16, { 512, 3072 }, RAD_BUF_PERSIST);
        WideWrite::NextRead nr{};
        mk_nr(b, nr);

        WideWrite ww{};
        assert(ww.declare(&b, nm, g, wc, 0, "blk.0.w", ws, u, u2, S, true, &nr, false) == RAD_OK);
        assert(ww.op_ar_fallback != 0 && ww.op_pre_add_u2 == 0 && ww.op_write_read != 0);
        assert(op_param_i(*b.op_of(ww.op_ar_write_read), "reduce_u2") == 0);
        assert(has_buf(b.op_of(ww.op_write_read)->reads, u2));
        assert(has_buf(b.op_of(ww.op)->reads, u2));

        {
            RadCtx ctx{ &b };
            ww.step(&ctx, 1);
            assert(ctx.issues.size() == 1 && ctx.issues[0].op == ww.op_ar_write_read);
            assert(ctx.issues[0].opd[1].kind == RAD_OPK_BUF && ctx.issues[0].opd[1].handle == u2);
            assert(report_lint(lint_step(b, { &ctx })) == 0);
        }
        {
            RadCtx ctx{ &b };
            ww.step(&ctx, 128);
            assert(ctx.issues.size() == 2);
            assert(ctx.issues[0].op == ww.op_ar_fallback);
            assert(ctx.issues[1].op == ww.op_write_read);
            assert(ctx.issues[1].opd[1].kind == RAD_OPK_BUF && ctx.issues[1].opd[1].handle == u2);
            assert(report_lint(lint_step(b, { &ctx })) == 0);
        }
    }

    /* 3. Disabled (single-input u2 == 0, even when reduce_u2=true). */
    {
        RadBuilder b{};
        Names nm{};
        const Geom g = mk_geom(true, 4);
        const rad_buf S = decl_b(&b, "S", RAD_BF16, { 512, 9216 }, RAD_BUF_PERSIST);
        const rad_buf u = decl_b(&b, "u", RAD_BF16, { 512, 3072 }, RAD_BUF_PERSIST);
        WideWrite::NextRead nr{};
        mk_nr(b, nr);

        WideWrite ww{};
        assert(ww.declare(&b, nm, g, wc, 0, "blk.0.w", ws, u, 0, S, true, &nr, true) == RAD_OK);
        assert(ww.op_ar_fallback != 0 && ww.op_pre_add_u2 == 0 && ww.op_write_read != 0);

        {
            RadCtx ctx{ &b };
            ww.step(&ctx, 1);
            assert(ctx.issues.size() == 1 && ctx.issues[0].op == ww.op_ar_write_read);
            assert(ctx.issues[0].opd[1].kind == RAD_OPK_NONE);
            assert(report_lint(lint_step(b, { &ctx })) == 0);
        }
        {
            RadCtx ctx{ &b };
            ww.step(&ctx, 128);
            assert(ctx.issues.size() == 2);
            assert(ctx.issues[0].op == ww.op_ar_fallback);
            assert(ctx.issues[1].op == ww.op_write_read && ctx.issues[1].opd[1].kind == RAD_OPK_NONE);
            assert(report_lint(lint_step(b, { &ctx })) == 0);
        }
    }

    /* 4. Disabled (TP1 / fuse_ar=false with dual u2): local fused write_read consumes u2 directly. */
    {
        RadBuilder b{};
        Names nm{};
        const Geom g = mk_geom(true, 1);
        const rad_buf S  = decl_b(&b, "S",  RAD_BF16, { 512, 9216 }, RAD_BUF_PERSIST);
        const rad_buf u  = decl_b(&b, "u",  RAD_BF16, { 512, 3072 }, RAD_BUF_PERSIST);
        const rad_buf u2 = decl_b(&b, "u2", RAD_BF16, { 512, 3072 }, RAD_BUF_PERSIST);
        WideWrite::NextRead nr{};
        mk_nr(b, nr);

        WideWrite ww{};
        assert(ww.declare(&b, nm, g, wc, 0, "blk.0.w", ws, u, u2, S, false, &nr, true) == RAD_OK);
        assert(ww.op_ar_fallback == 0 && ww.op_pre_add_u2 == 0 && ww.op_write_read != 0);
        assert(has_buf(b.op_of(ww.op_write_read)->reads, u2));

        for (int64_t T : { (int64_t)1, (int64_t)128 }) {
            RadCtx ctx{ &b };
            ww.step(&ctx, T);
            assert(ctx.issues.size() == 1 && ctx.issues[0].op == ww.op_write_read);
            assert(ctx.issues[0].opd[1].kind == RAD_OPK_BUF && ctx.issues[0].opd[1].handle == u2);
            assert(report_lint(lint_step(b, { &ctx })) == 0);
        }
    }

    /* 5. Disabled (wht6_full covers all rows at TP2 lossy wire): no fallback AR or pre_add_u2. */
    {
        RadBuilder b{};
        Names nm{};
        const Geom g = mk_geom(false, 2);
        const rad_buf S  = decl_b(&b, "S",  RAD_BF16, { 512, 9216 }, RAD_BUF_PERSIST);
        const rad_buf u  = decl_b(&b, "u",  RAD_BF16, { 512, 3072 }, RAD_BUF_PERSIST);
        const rad_buf u2 = decl_b(&b, "u2", RAD_BF16, { 512, 3072 }, RAD_BUF_PERSIST);
        WideWrite::NextRead nr{};
        mk_nr(b, nr);

        WideWrite ww{};
        assert(ww.declare(&b, nm, g, wc, 0, "blk.0.w", ws, u, u2, S, true, &nr, true) == RAD_OK);
        assert(ww.op_ar_write_read != 0 && ww.op_ar_write_read_wht6_pf != 0);
        assert(ww.op_ar_fallback == 0 && ww.op_pre_add_u2 == 0);

        {
            RadCtx ctx{ &b };
            ww.step(&ctx, 1);
            assert(ctx.issues.size() == 1 && ctx.issues[0].op == ww.op_ar_write_read);
            assert(ctx.issues[0].opd[1].handle == u2);
            assert(report_lint(lint_step(b, { &ctx })) == 0);
        }
        {
            RadCtx ctx{ &b };
            ww.step(&ctx, 128);
            assert(ctx.issues.size() == 1 && ctx.issues[0].op == ww.op_ar_write_read_wht6_pf);
            assert(ctx.issues[0].opd[1].handle == u2);
            assert(report_lint(lint_step(b, { &ctx })) == 0);
        }
    }
    std::printf("  -> WideWrite op_pre_add_u2 prefill wiring (on/off, single/dual u2, T=1/128) OK\n");
}

void test_gdp_fused22_declaration_gating() {
    auto has_buf = [](const std::vector<rad_buf>& v, rad_buf id) {
        for (rad_buf b : v) if (b == id) return true;
        return false;
    };
    struct GdpCase {
        int     world        = 2;
        int64_t n_embd       = 3072;
        int64_t n_head_all   = 24;
        int64_t head_k       = 128;
        int64_t head_v       = 64;
        int64_t conv_width   = 4;
        int     max_spec     = 3;
        double  dlb          = -INFINITY;
        bool    in_i8        = true;
        bool    out_i8       = true;
        int64_t g8           = 256;
        std::vector<std::string> undecl;
    };

    auto declare_case = [](const GdpCase& cs, RadBuilder& b, GdpQ& gdp,
                           rad_kvgroup& kvs, rad_kvgroup& kvc) {
        for (const std::string& u : cs.undecl) b.undeclared.insert(u);
        const RadEncoding ein  = cs.in_i8  ? mk_iq8r(cs.g8) : mk_bf16();
        const RadEncoding eout = cs.out_i8 ? mk_iq8r(cs.g8) : mk_bf16();
        b.encs = {
            { "blk.0.gdp_in.weight", ein },
            { "layers.0.attention.wq.weight", ein },
            { "layers.0.attention.wk.weight", ein },
            { "layers.0.attention.wv.weight", ein },
            { "layers.0.attention.wo_gate.weight", ein },
            { "layers.0.attention.w_decay.weight", mk_bf16() },
            { "layers.0.attention.w_beta.weight", mk_bf16() },
            { "blk.0.gdp_out.weight", eout },
            { "layers.0.attention.wo.weight", eout },
        };
        Geom g{};
        g.n_embd = cs.n_embd;
        g.max_tok = 64;
        g.max_seqs = 4;
        g.max_spec = cs.max_spec;
        g.world = cs.world;
        g.rank = 0;
        g.dtype = "bf16";
        g.act_dtype = RAD_BF16;
        g.eps = 1e-5;
        g.i8_group = cs.g8;

        GdpQ::Config cfg{};
        cfg.n_head_all = cs.n_head_all;
        cfg.n_head = cs.n_head_all / cs.world;
        cfg.head_k = cs.head_k;
        cfg.head_v = cs.head_v;
        cfg.conv_width = cs.conv_width;
        cfg.householder = 3;
        cfg.norm_eps = 1e-5;
        cfg.decay_lower_bound = cs.dlb;

        Names nm{};
        GdpQ::Wire w{};
        w.h.x = decl_b(&b, "act_x", RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
        if (cs.in_i8) {
            w.h.q8 = decl_b(&b, "act_q8", RAD_I8,  { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
            w.h.s8 = decl_b(&b, "act_s8", RAD_F32, { g.max_tok, g.n_embd / cs.g8 }, RAD_BUF_PERSIST);
            w.h.g8 = cs.g8;
            w.h.q8_fed = true;
            w.h.q8_rot = true;
        }
        w.out = decl_b(&b, "branch", RAD_BF16, { g.max_tok, g.n_embd });

        RadKVGroupDecl sdecl{};
        sdecl.kind = RAD_KV_LINEAR;
        sdecl.dtype = RAD_F32;
        sdecl.n_head_kv = cfg.n_head;
        sdecl.state_dim[0] = cfg.head_v;
        sdecl.state_dim[1] = cfg.head_k;
        RadKVGroupDecl cdecl{};
        cdecl.kind = RAD_KV_CONV;
        cdecl.dtype = RAD_BF16;
        cdecl.n_head_kv = 1;
        cdecl.head_dim = cfg.conv_dim();
        cdecl.conv_width = cfg.conv_width;
        kvs = rad_decl_kv_group(&b, "gdp_s", &sdecl);
        kvc = rad_decl_kv_group(&b, "gdp_c", &cdecl);
        const bool alloc_o_i8 = cs.out_i8 && ((cfg.z_dim() % cs.g8) == 0);
        assert(GdpQ::buffers(&b, nm, g, cfg, &w, alloc_o_i8, cs.g8) == RAD_OK);
        assert(gdp.declare(&b, nm, g, cfg, 0, kvs, kvc, w,
                           GdpQ::Src::from(nm, "layers.0.attention")) == RAD_OK);
    };

    auto step_gdp = [](RadBuilder& b, const GdpQ& gdp, rad_kvgroup kvs, rad_kvgroup kvc,
                       int32_t T, int phase) {
        int32_t st_idx[8] = {}, ctx_len[1] = { phase == RAD_PHASE_DECODE ? 64 : 0 };
        int32_t n_acc[1] = { 0 }, cu[2] = { 0, T };
        RadKVGroupBatch kvb[2]{};
        kvb[0].group = kvs; kvb[0].state_index = st_idx; kvb[0].state_index_pitch = 4;
        kvb[1].group = kvc; kvb[1].state_index = st_idx; kvb[1].state_index_pitch = 1;
        RadBatch batch{};
        batch.n_tok = T;
        batch.n_seq = 1;
        batch.phase = phase;
        batch.max_q_len = T;
        batch.cu_seqlens = cu;
        batch.ctx_lens = ctx_len;
        batch.num_accepted = n_acc;
        batch.kv = kvb;
        batch.n_kv_groups = 2;
        RadCtx ctx{ &b, &batch };
        gdp.step(&ctx, &batch);
        assert(ctx.step_fail.empty());
        assert(report_lint(lint_step(b, { &ctx })) == 0);
        return ctx;
    };

    unsetenv("RADIANCE_NEMO_GDP_FUSED22");
    unsetenv("RADIANCE_NEMO_GDP_FUSED22_MIN_SEQS");

    /* 1. Positive: Nano TP2 IQ8R g8=256 (unbounded, anchor) -> fused22 declared + step gating at T=4/49/64. */
    {
        RadBuilder b{};
        GdpQ gdp{};
        rad_kvgroup kvs = 0, kvc = 0;
        declare_case(GdpCase{}, b, gdp, kvs, kvc);
        assert(gdp.op_post_i8 != 0 && gdp.op_update_fused22 != 0);
        const auto* f22 = b.op_of(gdp.op_update_fused22);
        assert(f22 && f22->op == "nemo_gdp_update_rsplit" && f22->w.size() == 5);
        assert(op_param_s(*f22, "state_form") == "anchor");
        assert(op_param_f(*f22, "decay_lower_bound", 999.0) == 999.0);
        assert(std::fabs(op_param_f(*f22, "norm_eps") - 1e-5) < 1e-9);
        assert(has_buf(f22->reads, gdp.w.in) && has_buf(f22->reads, gdp.w.h.x));
        assert(has_buf(f22->writes, gdp.w.o.x) && has_buf(f22->writes, gdp.w.o.q8) &&
               has_buf(f22->writes, gdp.w.o.s8));

        /* Decode T=4 (<= 48): invokes 22-operand fused22, skips op_ab / op_conv / op_post_i8. */
        RadCtx c4 = step_gdp(b, gdp, kvs, kvc, 4, RAD_PHASE_DECODE);
        int n_f22 = 0, n_ab = 0, n_conv = 0, n_post = 0;
        for (const auto& is : c4.issues) {
            if (is.op == gdp.op_update_fused22 && is.opd.size() == 22) ++n_f22;
            if (is.op == gdp.op_ab) ++n_ab;
            if (is.op == gdp.op_conv) ++n_conv;
            if (is.op == gdp.op_post_i8) ++n_post;
        }
        assert(n_f22 == 1 && n_ab == 0 && n_conv == 0 && n_post == 0);

        /* Decode T=49 (> 48 cap): skips fused22 and runs unfused ab + conv + update + post_i8. */
        RadCtx c49 = step_gdp(b, gdp, kvs, kvc, 49, RAD_PHASE_DECODE);
        n_f22 = n_ab = n_conv = n_post = 0;
        int n_upd = 0;
        for (const auto& is : c49.issues) {
            if (is.op == gdp.op_update_fused22) ++n_f22;
            if (is.op == gdp.op_ab) ++n_ab;
            if (is.op == gdp.op_conv) ++n_conv;
            if (is.op == gdp.op_update) ++n_upd;
            if (is.op == gdp.op_post_i8) ++n_post;
        }
        assert(n_f22 == 0 && n_ab == 1 && n_conv == 1 && n_upd == 1 && n_post == 1);

        /* Prefill T=64: skips fused22 and runs ab + conv + chunk + post_i8. */
        RadCtx c64 = step_gdp(b, gdp, kvs, kvc, 64, RAD_PHASE_PREFILL);
        n_f22 = n_ab = n_conv = n_post = 0;
        int n_chk = 0;
        for (const auto& is : c64.issues) {
            if (is.op == gdp.op_update_fused22) ++n_f22;
            if (is.op == gdp.op_ab) ++n_ab;
            if (is.op == gdp.op_conv) ++n_conv;
            if (is.op == gdp.op_chunk) ++n_chk;
            if (is.op == gdp.op_post_i8) ++n_post;
        }
        assert(n_f22 == 0 && n_ab == 1 && n_conv == 1 && n_chk == 1 && n_post == 1);
    }

    /* 2. Positive: Flash TP4 IQ8R g8=128 (bounded_decay=-20, max_spec=0 -> per_candidate). */
    {
        GdpCase cs{};
        cs.world = 4; cs.n_embd = 5632; cs.n_head_all = 40;
        cs.max_spec = 0; cs.dlb = -20.0; cs.g8 = 128;
        RadBuilder b{};
        GdpQ gdp{};
        rad_kvgroup kvs = 0, kvc = 0;
        declare_case(cs, b, gdp, kvs, kvc);
        assert(gdp.op_post_i8 != 0 && gdp.op_update_fused22 != 0);
        const auto* f22 = b.op_of(gdp.op_update_fused22);
        assert(f22 && f22->op == "nemo_gdp_update_rsplit" && f22->w.size() == 5);
        assert(op_param_s(*f22, "state_form") == "per_candidate");
        assert(op_param_f(*f22, "decay_lower_bound") == -20.0);
    }

    /* 3a. Positive: BF16 gdp_out with OOT nemo_gdp_update_rsplit uses BF16-out fused decode
     * (RAD_NONE for oq/os) and falls back to unfused gate/norm/gain only on prefill. */
    {
        GdpCase cs{};
        cs.out_i8 = false;
        RadBuilder b{};
        GdpQ gdp{};
        rad_kvgroup kvs = 0, kvc = 0;
        declare_case(cs, b, gdp, kvs, kvc);
        assert(!gdp.out.probed_i8 && gdp.op_post_i8 == 0 && gdp.op_update_fused22 != 0 &&
               gdp.f22_bf16_out);
        assert(gdp.op_gate != 0 && gdp.op_norm != 0 && gdp.op_gain != 0);
        RadCtx c4 = step_gdp(b, gdp, kvs, kvc, 4, RAD_PHASE_DECODE);
        int n_f22 = 0, n_gate = 0, n_upd = 0;
        for (const auto& is : c4.issues) {
            if (is.op == gdp.op_update_fused22) {
                assert(is.opd.size() == 22 && is.opd[20].kind == RAD_OPK_NONE &&
                       is.opd[21].kind == RAD_OPK_NONE);
                ++n_f22;
            }
            if (is.op == gdp.op_gate) ++n_gate;
            if (is.op == gdp.op_update) ++n_upd;
        }
        assert(n_f22 == 1 && n_gate == 0 && n_upd == 0);
        RadCtx c16 = step_gdp(b, gdp, kvs, kvc, 16, RAD_PHASE_PREFILL);
        int n_pf_gate = 0, n_pf_chk = 0;
        for (const auto& is : c16.issues) {
            if (is.op == gdp.op_gate) ++n_pf_gate;
            if (is.op == gdp.op_chunk) ++n_pf_chk;
        }
        assert(n_pf_gate == 1 && n_pf_chk == 1);
    }

    /* 3b. Negative: BF16 gdp_out without OOT nemo_gdp_update_rsplit disables fused22 and runs
     * unfused gate/norm/gain on decode. */
    {
        GdpCase cs{};
        cs.out_i8 = false;
        cs.undecl = { "nemo_gdp_update_rsplit" };
        RadBuilder b{};
        GdpQ gdp{};
        rad_kvgroup kvs = 0, kvc = 0;
        declare_case(cs, b, gdp, kvs, kvc);
        assert(!gdp.out.probed_i8 && gdp.op_post_i8 == 0 && gdp.op_update_fused22 == 0);
        assert(gdp.op_gate != 0 && gdp.op_norm != 0 && gdp.op_gain != 0);
        RadCtx c4 = step_gdp(b, gdp, kvs, kvc, 4, RAD_PHASE_DECODE);
        int n_gate = 0, n_upd = 0;
        for (const auto& is : c4.issues) {
            if (is.op == gdp.op_gate) ++n_gate;
            if (is.op == gdp.op_update) ++n_upd;
        }
        assert(n_gate == 1 && n_upd == 1);
    }

    /* 4. Negative: unsupported head_k=64 (!= 128) keeps op_post_i8 but disables fused22. */
    {
        GdpCase cs{};
        cs.head_k = 64; cs.g8 = 128;
        RadBuilder b{};
        GdpQ gdp{};
        rad_kvgroup kvs = 0, kvc = 0;
        declare_case(cs, b, gdp, kvs, kvc);
        assert(gdp.op_post_i8 != 0 && gdp.op_update_fused22 == 0);
    }

    /* 5. Negative: unsupported head_v=128 (!= 64) disables both op_post_i8 and fused22. */
    {
        GdpCase cs{};
        cs.head_v = 128; cs.g8 = 128;
        RadBuilder b{};
        GdpQ gdp{};
        rad_kvgroup kvs = 0, kvc = 0;
        declare_case(cs, b, gdp, kvs, kvc);
        assert(gdp.op_post_i8 == 0 && gdp.op_update_fused22 == 0);
    }

    /* 6. Negative: unsupported conv_width=3 (!= 4) keeps op_post_i8 but disables fused22. */
    {
        GdpCase cs{};
        cs.conv_width = 3; cs.g8 = 128;
        RadBuilder b{};
        GdpQ gdp{};
        rad_kvgroup kvs = 0, kvc = 0;
        declare_case(cs, b, gdp, kvs, kvc);
        assert(gdp.op_post_i8 != 0 && gdp.op_update_fused22 == 0);
    }

    /* 7. Positive: odd local H=5 (Flash TP8, zd=320, BF16 gdp_out) disables op_post_i8
     * but enables BF16-out fused decode via OOT nemo_gdp_update_rsplit. */
    {
        GdpCase cs{};
        cs.world = 8; cs.n_embd = 5632; cs.n_head_all = 40;
        cs.out_i8 = false; cs.g8 = 128;
        RadBuilder b{};
        GdpQ gdp{};
        rad_kvgroup kvs = 0, kvc = 0;
        declare_case(cs, b, gdp, kvs, kvc);
        assert(gdp.cfg.n_head == 5 && gdp.op_post_i8 == 0 && gdp.op_update_fused22 != 0 &&
               gdp.f22_bf16_out);
        RadCtx c4 = step_gdp(b, gdp, kvs, kvc, 4, RAD_PHASE_DECODE);
        int n_f22 = 0, n_gate = 0;
        for (const auto& is : c4.issues) {
            if (is.op == gdp.op_update_fused22) ++n_f22;
            if (is.op == gdp.op_gate) ++n_gate;
        }
        assert(n_f22 == 1 && n_gate == 0);
    }

    /* 8. Negative & stock fallback: without nemo_gdp_update_rsplit, g8=256 disables fused22,
     * while !bounded_decay + g8=128 falls back to stock gdp_update. */
    {
        GdpCase cs{};
        cs.g8 = 256;
        cs.undecl = { "nemo_gdp_update_rsplit" };
        RadBuilder b{};
        GdpQ gdp{};
        rad_kvgroup kvs = 0, kvc = 0;
        declare_case(cs, b, gdp, kvs, kvc);
        assert(gdp.op_post_i8 != 0 && gdp.op_update_fused22 == 0);
    }
    {
        GdpCase cs{};
        cs.g8 = 128;
        cs.undecl = { "nemo_gdp_update_rsplit" };
        RadBuilder b{};
        GdpQ gdp{};
        rad_kvgroup kvs = 0, kvc = 0;
        declare_case(cs, b, gdp, kvs, kvc);
        assert(gdp.op_post_i8 != 0 && (gdp.op_update_fused22 != 0) == kStockF22);
        const auto* f22 = b.op_of(gdp.op_update_fused22);
        assert(!kStockF22 || (f22 && f22->op == "gdp_update" && f22->w.size() == 5));
    }

    /* 9. Missing post-quant ops with OOT nemo_gdp_update_rsplit: runs BF16-out fused decode
     * followed by standalone q_o quantization (skipping unfused gate/norm/gain on decode). */
    {
        GdpCase cs{};
        cs.g8 = 128;
        cs.undecl = { "gdp_post_had_quant_i8g", "gdp_gate_norm_had_quant_i8g" };
        RadBuilder b{};
        GdpQ gdp{};
        rad_kvgroup kvs = 0, kvc = 0;
        declare_case(cs, b, gdp, kvs, kvc);
        assert(gdp.out.probed_i8 && gdp.op_post_i8 == 0 && gdp.op_update_fused22 != 0 &&
               gdp.f22_bf16_out && gdp.out.op_q != 0);
        assert(gdp.op_gate != 0 && gdp.op_norm != 0 && gdp.op_gain != 0);
        RadCtx c4 = step_gdp(b, gdp, kvs, kvc, 4, RAD_PHASE_DECODE);
        int n_f22 = 0, n_qo = 0, n_gate = 0;
        for (const auto& is : c4.issues) {
            if (is.op == gdp.op_update_fused22) ++n_f22;
            if (is.op == gdp.out.op_q) ++n_qo;
            if (is.op == gdp.op_gate) ++n_gate;
        }
        assert(n_f22 == 1 && n_qo == 1 && n_gate == 0);
    }

    /* 10. Negative: RADIANCE_NEMO_GDP_FUSED22=0 disables fused22 even on a matching shape. */
    {
        setenv("RADIANCE_NEMO_GDP_FUSED22", "0", 1);
        RadBuilder b{};
        GdpQ gdp{};
        rad_kvgroup kvs = 0, kvc = 0;
        declare_case(GdpCase{}, b, gdp, kvs, kvc);
        unsetenv("RADIANCE_NEMO_GDP_FUSED22");
        assert(gdp.op_post_i8 != 0 && gdp.op_update_fused22 == 0);
    }
    std::printf("  -> GdpQ op_update_fused22 declaration gating (positive + all negative gates) OK\n");
}

void test_sdsa_sharded_step5_and_env_guard() {
#ifdef _WIN32
    /* Brilliance: the sharded path needs the fused o_q epilogue, off by default on Windows. */
    setenv("RADIANCE_NEMO_SDSA_FUSED_OQ", "1", 1);
#endif
    auto build_sdsa = [](int world, int rank, int64_t E, int64_t n_heads, int64_t idx_heads,
                         int64_t max_seqs, RadBuilder& b, Sdsa::Wire& sw, Sdsa& sdsa,
                         Sdsa::Caches& caches) {
        b.encs = {
            { "attn_qkv.weight", mk_iq8r(128) },
            { "wq.weight", mk_iq8r(128) },
            { "wk.weight", mk_iq8r(128) },
            { "wv.weight", mk_iq8r(128) },
            { "attn_idx_wq_b.weight", mk_iq8r(128) },
            { "indexer.wq_b.weight", mk_iq8r(128) },
            { "attn_output.weight", mk_iq8r(128) },
            { "wo.weight", mk_iq8r(128) },
        };
        Geom g{};
        g.n_embd = E; g.n_head_all = n_heads; g.head_dim = 256;
        g.max_tok = 4096; g.max_ctx = 65536; g.max_seqs = max_seqs;
        g.world = world; g.attn_world = world; g.rank = rank;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.eps = 1e-5; g.i8_group = 128;

        Names nm{};
        ActQ act{};
        act.x = decl_b(&b, "act_x", RAD_BF16, { 4096, E }, RAD_BUF_PERSIST);
        act.q8 = decl_b(&b, "act_q", RAD_I8, { 4096, E }, RAD_BUF_PERSIST);
        act.s8 = decl_b(&b, "act_s", RAD_F32, { 4096, E / 128 }, RAD_BUF_PERSIST);
        act.g8 = 128; act.q8_fed = true; act.q8_rot = true;
        rad_buf out = decl_b(&b, "out", RAD_BF16, { 4096, E }, RAD_BUF_PERSIST);

        sw = Sdsa::Wire{};
        sw.in = act;
        sw.out = out;
        assert(Sdsa::declare_wire(&b, nm, g, &sw, idx_heads) == RAD_OK);
        Sdsa::Config sc{};
        sc.fp8_kv = true;
        sc.reduce_out = false;
        sc.idx_heads = idx_heads;
        caches = Sdsa::Caches{};
        sdsa = Sdsa{};
        assert(sdsa.declare(&b, nm, g, 5, sw, "layers.5.attention", &caches, sc) == RAD_OK);
        assert(sdsa.op_q_exch != 0 && sdsa.op_attn_sh_oq != 0 && sdsa.op_o_exch != 0);
    };

    unsetenv("RADIANCE_NEMO_SDSA_ROW_SHARD");
    unsetenv("RADIANCE_NEMO_SHARD_DSA");
    unsetenv("RADIANCE_NEMO_SDSA_L3_MB");
    assert(Sdsa::want_shard_dsa());

    std::vector<int32_t> pos(4096, 0), slots_map(4096, 0), bt(8 * 4096, 0);
    for (int i = 0; i < 4096; ++i) pos[i] = 61440 + i;

    /* 1. TP4 (ranks 0..3): S == 1 at 64K (4 x 256 slices instead of 16) and 16K (1 x 256 slice),
     * plus exact S == 2 cu_part rebase verification across all 4 ranks. */
    for (int rank = 0; rank < 4; ++rank) {
        RadBuilder b{};
        Sdsa::Wire sw{};
        Sdsa sdsa{};
        Sdsa::Caches caches{};
        build_sdsa(4, rank, 5632, 32, 8, 8, b, sw, sdsa, caches);

        RadKVGroupBatch kvb[2] = {};
        kvb[0].group = caches.core;  kvb[0].slot_mapping = slots_map.data(); kvb[0].block_table = bt.data();
        kvb[1].group = caches.index; kvb[1].slot_mapping = slots_map.data(); kvb[1].block_table = bt.data();

        /* 1a) T=4096, S=1, 64K live_cols -> 4 slices of 256 covering [rank*1024, (rank+1)*1024). */
        {
            const Sdsa::RowShard rs = sdsa.plan_row_shard(4096, 1);
            assert(rs.active && rs.shard_dsa);
            assert(rs.r0 == (int64_t)rank * 1024 && rs.rn == 1024 && rs.sh_rows == 1024);

            kvb[0].block_table_pitch = 4096;
            kvb[1].block_table_pitch = 4096;
            int32_t cu1[2] = { 0, 4096 };
            RadBatch batch{};
            batch.n_tok = 4096; batch.n_seq = 1;
            batch.positions = pos.data(); batch.cu_seqlens = cu1;
            batch.kv = kvb; batch.n_kv_groups = 2;

            RadCtx c{ &b, &batch };
            sdsa.step(&c, &batch);
            assert(c.step_fail.empty());
            int sc_cnt = 0, sl_cnt = 0, fill_cnt = 0, add_cnt = 0;
            bool saw_sh_attn = false;
            for (const auto& is : c.issues) {
                const auto* ro = b.op_of(is.op);
                if (ro->op == "fill") ++fill_cnt;
                if (ro->op == "add") ++add_cnt;
                if (ro->op == "dsa_token_score") {
                    const int64_t exp_r0 = (int64_t)rank * 1024 + (int64_t)sc_cnt * 256;
                    assert(is.n == 256);
                    assert(is.opd[0].handle == sw.iqq && is.opd[0].offset == exp_r0 * 8 * Sdsa::kIdxDim &&
                           is.opd[0].rows == 256 * 8);
                    assert(is.opd[1].handle == sw.iqs && is.opd[1].offset == exp_r0 * 8 &&
                           is.opd[1].rows == 256 * 8);
                    assert(is.opd[2].handle == sw.gate && is.opd[2].offset == exp_r0 * 8 &&
                           is.opd[2].rows == 256);
                    assert(is.opd[5].kind == RAD_OPK_RAW && is.opd[5].raw == pos.data() + exp_r0 &&
                           is.opd[5].rows == 256);
                    assert(is.opd[6].kind == RAD_OPK_RAW && is.opd[6].raw == cu1 &&
                           is.opd[6].rows == 2);
                    ++sc_cnt;
                }
                if (ro->op == "dsa_token_select") {
                    const int64_t exp_r0 = (int64_t)rank * 1024 + (int64_t)sl_cnt * 256;
                    assert(is.n == 256);
                    assert(is.opd[2].kind == RAD_OPK_RAW && is.opd[2].raw == pos.data() + exp_r0 &&
                           is.opd[2].rows == 256);
                    assert(is.opd[3].kind == RAD_OPK_RAW && is.opd[3].raw == cu1 &&
                           is.opd[3].rows == 2);
                    assert(is.opd[4].handle == sw.slots && is.opd[4].offset == exp_r0 * Sdsa::kTopk &&
                           is.opd[4].rows == 256);
                    assert(is.opd[5].handle == sw.length && is.opd[5].offset == exp_r0 &&
                           is.opd[5].rows == 256);
                    ++sl_cnt;
                }
                if (is.op == sdsa.op_attn_sh_oq) {
                    saw_sh_attn = true;
                    assert(is.n == 1024);
                    assert(is.opd[2].handle == sw.slots &&
                           is.opd[2].offset == (int64_t)rank * 1024 * Sdsa::kTopk &&
                           is.opd[2].rows == 1024);
                    assert(is.opd[3].handle == sw.length &&
                           is.opd[3].offset == (int64_t)rank * 1024 &&
                           is.opd[3].rows == 1024);
                }
            }
            assert(sc_cnt == 4 && sl_cnt == 4 && fill_cnt == 0 && add_cnt == 0 && saw_sh_attn);
            assert(report_lint(lint_step(b, { &c })) == 0);
        }

        /* 1b) T=1024, S=1, 16K live_cols -> single 256-row slice at [rank*256, (rank+1)*256). */
        {
            kvb[0].block_table_pitch = 1024;
            kvb[1].block_table_pitch = 1024;
            int32_t cu1[2] = { 0, 1024 };
            RadBatch batch{};
            batch.n_tok = 1024; batch.n_seq = 1;
            batch.positions = pos.data(); batch.cu_seqlens = cu1;
            batch.kv = kvb; batch.n_kv_groups = 2;

            RadCtx c{ &b, &batch };
            sdsa.step(&c, &batch);
            assert(c.step_fail.empty());
            int sc_cnt = 0, sl_cnt = 0;
            const int64_t exp_r0 = (int64_t)rank * 256;
            for (const auto& is : c.issues) {
                const auto* ro = b.op_of(is.op);
                if (ro->op == "dsa_token_score") {
                    assert(is.n == 256 && is.opd[5].raw == pos.data() + exp_r0);
                    ++sc_cnt;
                }
                if (ro->op == "dsa_token_select") {
                    assert(is.n == 256 && is.opd[4].offset == exp_r0 * Sdsa::kTopk &&
                           is.opd[5].offset == exp_r0);
                    ++sl_cnt;
                }
            }
            assert(sc_cnt == 1 && sl_cnt == 1);
            assert(report_lint(lint_step(b, { &c })) == 0);
        }

        /* 1c) T=4096, S=2, cu={0, 1500, 4096}, 64K live_cols -> exact simulated cu_part rebase. */
        {
            const Sdsa::RowShard rs = sdsa.plan_row_shard(4096, 2);
            assert(rs.active && rs.shard_dsa);
            kvb[0].block_table_pitch = 4096;
            kvb[1].block_table_pitch = 4096;
            int32_t cu2[3] = { 0, 1500, 4096 };
            RadBatch batch{};
            batch.n_tok = 4096; batch.n_seq = 2;
            batch.positions = pos.data(); batch.cu_seqlens = cu2;
            batch.kv = kvb; batch.n_kv_groups = 2;

            RadCtx c{ &b, &batch };
            sdsa.step(&c, &batch);
            assert(c.step_fail.empty());
            int32_t cu_step_sim = 0;
            std::vector<int32_t> cu_part_sim(3, 0);
            bool cu_part_valid = false;
            int sc_cnt = 0, sl_cnt = 0;
            for (const auto& is : c.issues) {
                const auto* ro = b.op_of(is.op);
                if (ro->op == "fill" && is.opd.size() >= 1 && is.opd[0].kind == RAD_OPK_BUF &&
                    is.opd[0].handle == sw.cu_step) {
                    cu_step_sim = (int32_t)op_param_f(*ro, "value");
                } else if (ro->op == "add" && is.opd.size() >= 3 && is.opd[2].kind == RAD_OPK_BUF &&
                           is.opd[2].handle == sw.cu_part) {
                    assert(is.n == 3);
                    const bool from_raw = (is.opd[0].kind == RAD_OPK_RAW);
                    if (from_raw) assert(is.opd[0].raw == cu2);
                    else          assert(is.opd[0].handle == sw.cu_part && cu_part_valid);
                    for (int s = 0; s < 3; ++s)
                        cu_part_sim[s] = (from_raw ? cu2[s] : cu_part_sim[s]) + cu_step_sim;
                    cu_part_valid = true;
                } else if (ro->op == "dsa_token_score") {
                    const int64_t exp_r0 = (int64_t)rank * 1024 + (int64_t)sc_cnt * 256;
                    assert(is.n == 256 && is.opd[5].raw == pos.data() + exp_r0);
                    const bool uses_part = (is.opd[6].kind == RAD_OPK_BUF);
                    if (uses_part) assert(is.opd[6].handle == sw.cu_part && cu_part_valid);
                    else           assert(is.opd[6].kind == RAD_OPK_RAW && is.opd[6].raw == cu2);
                    for (int s = 0; s < 3; ++s) {
                        const int32_t got = uses_part ? cu_part_sim[s] : cu2[s];
                        assert(got == cu2[s] - (int32_t)exp_r0);
                    }
                    ++sc_cnt;
                } else if (ro->op == "dsa_token_select") {
                    const int64_t exp_r0 = (int64_t)rank * 1024 + (int64_t)sl_cnt * 256;
                    assert(is.n == 256 && is.opd[2].raw == pos.data() + exp_r0);
                    const bool uses_part = (is.opd[3].kind == RAD_OPK_BUF);
                    if (uses_part) assert(is.opd[3].handle == sw.cu_part && cu_part_valid);
                    else           assert(is.opd[3].kind == RAD_OPK_RAW && is.opd[3].raw == cu2);
                    for (int s = 0; s < 3; ++s) {
                        const int32_t got = uses_part ? cu_part_sim[s] : cu2[s];
                        assert(got == cu2[s] - (int32_t)exp_r0);
                    }
                    ++sl_cnt;
                }
            }
            assert(sc_cnt == 4 && sl_cnt == 4);
            assert(report_lint(lint_step(b, { &c })) == 0);
        }

        /* 1d) T=1024, S=2, 16K live_cols -> single slice per rank, rank 0 raw cu, rank 1..3 rebased. */
        {
            kvb[0].block_table_pitch = 1024;
            kvb[1].block_table_pitch = 1024;
            int32_t cu2[3] = { 0, 300, 1024 };
            RadBatch batch{};
            batch.n_tok = 1024; batch.n_seq = 2;
            batch.positions = pos.data(); batch.cu_seqlens = cu2;
            batch.kv = kvb; batch.n_kv_groups = 2;

            RadCtx c{ &b, &batch };
            sdsa.step(&c, &batch);
            assert(c.step_fail.empty());
            int32_t cu_step_sim = 0;
            std::vector<int32_t> cu_part_sim(3, 0);
            bool cu_part_valid = false;
            int sc_cnt = 0, fill_cnt = 0;
            for (const auto& is : c.issues) {
                const auto* ro = b.op_of(is.op);
                if (ro->op == "fill" && is.opd.size() >= 1 && is.opd[0].kind == RAD_OPK_BUF &&
                    is.opd[0].handle == sw.cu_step) {
                    cu_step_sim = (int32_t)op_param_f(*ro, "value");
                    ++fill_cnt;
                } else if (ro->op == "add" && is.opd.size() >= 3 && is.opd[2].kind == RAD_OPK_BUF &&
                           is.opd[2].handle == sw.cu_part) {
                    const bool from_raw = (is.opd[0].kind == RAD_OPK_RAW);
                    if (from_raw) assert(is.opd[0].raw == cu2);
                    else          assert(is.opd[0].handle == sw.cu_part && cu_part_valid);
                    for (int s = 0; s < 3; ++s)
                        cu_part_sim[s] = (from_raw ? cu2[s] : cu_part_sim[s]) + cu_step_sim;
                    cu_part_valid = true;
                } else if (ro->op == "dsa_token_score") {
                    const int64_t exp_r0 = (int64_t)rank * 256;
                    const bool uses_part = (is.opd[6].kind == RAD_OPK_BUF);
                    assert(uses_part == (rank > 0));
                    if (uses_part) assert(is.opd[6].handle == sw.cu_part && cu_part_valid);
                    else           assert(is.opd[6].kind == RAD_OPK_RAW && is.opd[6].raw == cu2);
                    for (int s = 0; s < 3; ++s) {
                        const int32_t got = uses_part ? cu_part_sim[s] : cu2[s];
                        assert(got == cu2[s] - (int32_t)exp_r0);
                    }
                    ++sc_cnt;
                }
            }
            assert(sc_cnt == 1 && (fill_cnt == 0) == (rank == 0));
            assert(report_lint(lint_step(b, { &c })) == 0);
        }
    }

    /* 2. Non-divisible / unaligned T and RADIANCE_NEMO_SHARD_DSA=0 fallback on TP4. */
    {
        RadBuilder b{};
        Sdsa::Wire sw{};
        Sdsa sdsa{};
        Sdsa::Caches caches{};
        build_sdsa(4, 1, 5632, 32, 8, 8, b, sw, sdsa, caches);

        RadKVGroupBatch kvb[2] = {};
        kvb[0].group = caches.core;  kvb[0].slot_mapping = slots_map.data(); kvb[0].block_table = bt.data(); kvb[0].block_table_pitch = 4096;
        kvb[1].group = caches.index; kvb[1].slot_mapping = slots_map.data(); kvb[1].block_table = bt.data(); kvb[1].block_table_pitch = 4096;

        /* 2a) T=513 (not divisible by 4): neither Step 5 nor Step 6 shards. */
        {
            const Sdsa::RowShard rs = sdsa.plan_row_shard(513, 1);
            assert(!rs.active && !rs.shard_dsa && rs.r0 == 0 && rs.rn == 513);
            int32_t cu1[2] = { 0, 513 };
            RadBatch batch{};
            batch.n_tok = 513; batch.n_seq = 1;
            batch.positions = pos.data(); batch.cu_seqlens = cu1;
            batch.kv = kvb; batch.n_kv_groups = 2;
            RadCtx c{ &b, &batch };
            sdsa.step(&c, &batch);
            int64_t tot_rows = 0;
            for (const auto& is : c.issues)
                if (b.op_of(is.op)->op == "dsa_token_score") tot_rows += is.n;
            assert(tot_rows == 513 && report_lint(lint_step(b, { &c })) == 0);
        }

        /* 2b) T=516 (divisible by 4, base_stride=129 unaligned to 64):
         * S == 1 shards Step 5 cleanly (129 rows); S == 2 safely falls back to full 516 rows. */
        {
            const Sdsa::RowShard rs1 = sdsa.plan_row_shard(516, 1);
            assert(rs1.active && rs1.shard_dsa && rs1.r0 == 129 && rs1.rn == 129);
            int32_t cu1[2] = { 0, 516 };
            RadBatch b1{};
            b1.n_tok = 516; b1.n_seq = 1; b1.positions = pos.data(); b1.cu_seqlens = cu1;
            b1.kv = kvb; b1.n_kv_groups = 2;
            RadCtx c1{ &b, &b1 };
            sdsa.step(&c1, &b1);
            int64_t tot1 = 0;
            for (const auto& is : c1.issues) {
                if (b.op_of(is.op)->op == "dsa_token_score") {
                    assert(is.opd[5].raw == pos.data() + 129);
                    tot1 += is.n;
                }
            }
            assert(tot1 == 129 && report_lint(lint_step(b, { &c1 })) == 0);

            const Sdsa::RowShard rs2 = sdsa.plan_row_shard(516, 2);
            assert(rs2.active && !rs2.shard_dsa);
            int32_t cu2[3] = { 0, 250, 516 };
            RadBatch b2{};
            b2.n_tok = 516; b2.n_seq = 2; b2.positions = pos.data(); b2.cu_seqlens = cu2;
            b2.kv = kvb; b2.n_kv_groups = 2;
            RadCtx c2{ &b, &b2 };
            sdsa.step(&c2, &b2);
            int64_t tot2 = 0;
            bool saw_sh = false;
            for (const auto& is : c2.issues) {
                if (b.op_of(is.op)->op == "dsa_token_score") tot2 += is.n;
                if (is.op == sdsa.op_attn_sh_oq) saw_sh = true;
            }
            assert(tot2 == 516 && saw_sh && report_lint(lint_step(b, { &c2 })) == 0);
        }

        /* 2c) Below threshold T=256 < 512: unsharded. */
        {
            const Sdsa::RowShard rs = sdsa.plan_row_shard(256, 1);
            assert(!rs.active && !rs.shard_dsa && rs.r0 == 0 && rs.rn == 256);
        }

        /* 2d) RADIANCE_NEMO_SHARD_DSA=0 disables Step 5 sharding while Step 6 still row-shards. */
        {
            setenv("RADIANCE_NEMO_SHARD_DSA", "0", 1);
            assert(!Sdsa::want_shard_dsa());
            const Sdsa::RowShard rs = sdsa.plan_row_shard(4096, 1);
            assert(rs.active && !rs.shard_dsa);
            int32_t cu1[2] = { 0, 4096 };
            RadBatch batch{};
            batch.n_tok = 4096; batch.n_seq = 1;
            batch.positions = pos.data(); batch.cu_seqlens = cu1;
            batch.kv = kvb; batch.n_kv_groups = 2;
            RadCtx c{ &b, &batch };
            sdsa.step(&c, &batch);
            int sc_cnt = 0;
            int64_t tot_rows = 0;
            bool saw_q = false, saw_sh = false, saw_o = false;
            for (const auto& is : c.issues) {
                const auto* ro = b.op_of(is.op);
                if (ro->op == "dsa_token_score") {
                    assert(is.opd[5].raw == pos.data() + tot_rows);
                    tot_rows += is.n;
                    ++sc_cnt;
                }
                if (ro->op == "sdsa_tp_q_exchange") saw_q = true;
                if (is.op == sdsa.op_attn_sh_oq) saw_sh = true;
                if (ro->op == "sdsa_tp_o_exchange_i8g") saw_o = true;
            }
            assert(sc_cnt == 16 && tot_rows == 4096 && saw_q && saw_sh && saw_o);
            assert(report_lint(lint_step(b, { &c })) == 0);
            unsetenv("RADIANCE_NEMO_SHARD_DSA");
            assert(Sdsa::want_shard_dsa());
        }
    }

    /* 3. TP2 odd T=513 (mid=256 aligned) vs odd T=515 (mid=257 unaligned). */
    for (int rank : { 0, 1 }) {
        RadBuilder b{};
        Sdsa::Wire sw{};
        Sdsa sdsa{};
        Sdsa::Caches caches{};
        build_sdsa(2, rank, 3072, 16, 4, 8, b, sw, sdsa, caches);

        const Sdsa::RowShard r513_s1 = sdsa.plan_row_shard(513, 1);
        const Sdsa::RowShard r513_s2 = sdsa.plan_row_shard(513, 2);
        assert(r513_s1.active && r513_s1.shard_dsa && r513_s2.active && r513_s2.shard_dsa);
        assert(r513_s1.r0 == (rank == 0 ? 0 : 256) && r513_s1.rn == (rank == 0 ? 256 : 257));

        const Sdsa::RowShard r515_s1 = sdsa.plan_row_shard(515, 1);
        const Sdsa::RowShard r515_s2 = sdsa.plan_row_shard(515, 2);
        assert(r515_s1.active && r515_s1.shard_dsa);
        assert(r515_s2.active && !r515_s2.shard_dsa);

        RadKVGroupBatch kvb[2] = {};
        kvb[0].group = caches.core;  kvb[0].slot_mapping = slots_map.data(); kvb[0].block_table = bt.data(); kvb[0].block_table_pitch = 1024;
        kvb[1].group = caches.index; kvb[1].slot_mapping = slots_map.data(); kvb[1].block_table = bt.data(); kvb[1].block_table_pitch = 1024;
        int32_t cu2[3] = { 0, 200, 513 };
        RadBatch batch{};
        batch.n_tok = 513; batch.n_seq = 2;
        batch.positions = pos.data(); batch.cu_seqlens = cu2;
        batch.kv = kvb; batch.n_kv_groups = 2;
        RadCtx c{ &b, &batch };
        sdsa.step(&c, &batch);
        int64_t tot_rows = 0;
        for (const auto& is : c.issues)
            if (b.op_of(is.op)->op == "dsa_token_score") tot_rows += is.n;
        assert(tot_rows == (rank == 0 ? 256 : 257));
        assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
    }

    /* 4. declare() op/buffer graph invariance under RADIANCE_NEMO_SHARD_DSA=0 vs 1. */
    {
        RadBuilder b0{}, b1{};
        Sdsa::Wire sw0{}, sw1{};
        Sdsa s0{}, s1{};
        Sdsa::Caches c0{}, c1{};
        setenv("RADIANCE_NEMO_SHARD_DSA", "0", 1);
        build_sdsa(4, 2, 5632, 32, 8, 8, b0, sw0, s0, c0);
        setenv("RADIANCE_NEMO_SHARD_DSA", "1", 1);
        build_sdsa(4, 2, 5632, 32, 8, 8, b1, sw1, s1, c1);
        unsetenv("RADIANCE_NEMO_SHARD_DSA");
        assert(b0.ops.size() == b1.ops.size());
        assert(op_names(b0) == op_names(b1));
        assert(b0.bufs.size() == b1.bufs.size());
    }

#ifdef _WIN32
    unsetenv("RADIANCE_NEMO_SDSA_FUSED_OQ");
#endif
    std::printf("  -> Sdsa TP4/TP2 sharded Step 5 (S==1, S>1 cu_part rebase, odd T, RADIANCE_NEMO_SHARD_DSA=0, declare invariance) OK\n");
}

void test_wave4_v212_arch_features() {
    /* 1. probe() GDP anchor tmax clamp, draft_depth_fixed=0, kv_stream_ok=1. */
    {
        NanoMetaFixture fx(0);
        for (auto& kv : fx.kvs)
            if (kv.first == "mtp.depth") kv.second = "16";
        fx.kk.clear(); fx.vv.clear();
        for (const auto& kv : fx.kvs) { fx.kk.push_back(kv.first.c_str()); fx.vv.push_back(kv.second.c_str()); }
        fx.meta.n_kv = (int)fx.kk.size();
        fx.meta.kv_key = fx.kk.data();
        fx.meta.kv_val = fx.vv.data();

        assert(rad_gdp_anchor_tmax(128, 64, 3) == 14);
        RadArchProbe pr{};
        assert(nemochonk_ktq::probe(&fx.meta, &pr) == RAD_OK);
        assert(pr.draft_depth == 13);
        assert(pr.draft_depth_fixed == 0);
        assert(pr.kv_stream_ok == 1);
    }

    /* 2. mtp_kv_bf16 split core cache + kv_resident streaming + pure KTQ-v1 VRAM omission
     * + ktq_bank xp_next prefetch wiring + #1589 unscoped mtp glm_router + identity gather skip. */
    {
        unsetenv("RADIANCE_NEMO_MTP_SHARD_EH");
        unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");
        NanoMetaFixture fx(2);
        fx.kvs.push_back({ "mtp.dsa.fp8_kv_cache", "0" });
        fx.kk.clear(); fx.vv.clear();
        for (const auto& kv : fx.kvs) { fx.kk.push_back(kv.first.c_str()); fx.vv.push_back(kv.second.c_str()); }
        fx.meta.n_kv = (int)fx.kk.size();
        fx.meta.kv_key = fx.kk.data();
        fx.meta.kv_val = fx.vv.data();

        RadEncoding ktq_up{}, ktq_dn{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, 4096, 768, &ktq_up) == RAD_OK);
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, 768, 4096, &ktq_dn) == RAD_OK);

        RadBuilder b{};
        NanoMetaFixture::fill_encs(b, 128, true);
        for (auto& kv : b.encs) {
            if (kv.first == "ffn_up_exps.weight") {
                kv.first = "ffn_up_exps";
                kv.second = ktq_up;
            }
            if (kv.first == "ffn_down_exps.weight") {
                kv.first = "ffn_down_exps";
                kv.second = ktq_dn;
            }
        }

        RadBuildCtx ctx{};
        ctx.world_size = 2;
        ctx.rank = 0;
        ctx.max_tok = 512;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 4;
        ctx.max_spec = 3;
        ctx.kv_dtype = RAD_F8E4M3;
        ctx.kv_resident_blocks = 2;
        ctx.kv_stream_ok = 1;
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];

        /* mtp_kv_bf16 + kv_stream_layers. */
        assert(m.sdsa_cfg.fp8_kv && !m.mtp_sdsa_cfg.fp8_kv);
        assert(m.mtp_caches.core != 0 && m.mtp_caches.core != m.sdsa_caches.core);
        assert(m.mtp_caches.index == m.sdsa_caches.index);
        assert(m.g.kv_stream_layers == 1);

        /* Pure KTQ-v1 experts + IQ8R dense/shared: dead BF16/MXFP8 buffers dropped. */
        assert(!m.need_dense_ff_x && m.dense_wire.ff.x == 0);
        assert(!m.need_shared_ff_x && m.moe_wire.sff.x == 0);
        assert(!m.need_moe_mx_act && m.moe_wire.lat.q == 0 && m.moe_wire.lat.s == 0);
        assert(m.moe_wire.moe.eff.q == 0 && m.moe_wire.moe.eff.s == 0);

        /* ktq_bank xp_next chain across trunk MoE layers and into MTP MoE. */
        int n_moe = 0, n_xp = 0;
        const MoeQKTQ* last_moe = nullptr;
        for (const auto& lay : m.layers) {
            if (lay.bl.ffn != 'E') continue;
            ++n_moe;
            assert(lay.moe.moe.c.expert_ktqi);
            assert(lay.moe.moe.xp.n_parts == 4);
            assert(!lay.moe.moe.glm_router.w_bf16);
            assert(lay.moe.moe.xp.sigmoid == 1 && lay.moe.moe.xp.router_f32 == 1);
            assert(lay.moe.moe.xp.score_bias != 0);
            if (lay.moe.moe.xp_next != nullptr) ++n_xp;
            last_moe = &lay.moe.moe;
        }
        assert(n_moe == 3 && n_xp == 3);
        assert(last_moe != nullptr && last_moe->xp_next == &m.mtp_moe.moe);

        /* 2c. Issue #481: BF16 sigmoid router sets xp.router_f32 == 0 (while F32 router above sets 1). */
        {
            RadBuilder b_bf16{};
            b_bf16.encs = b.encs;
            b_bf16.encs.push_back({ "glm_router.weight", mk_bf16() });
            assert(nemochonk_ktq::declare(&b_bf16, &fx.meta, &ctx) == RAD_OK);
            const auto& m_bf16 = *nemochonk_ktq::models[0];
            int n_moe_bf16 = 0;
            for (const auto& lay : m_bf16.layers) {
                if (lay.bl.ffn != 'E') continue;
                ++n_moe_bf16;
                assert(lay.moe.moe.glm_router.w_bf16);
                assert(lay.moe.moe.xp.sigmoid == 1 && lay.moe.moe.xp.router_f32 == 0);
            }
            assert(n_moe_bf16 == 3);
        }

        /* #1589 guard: zero double-scoped "mtp.mtp." weight names. */
        for (const auto& rw : b.weights)
            assert(rw.name.find("mtp.mtp.") == std::string::npos);

        /* 2b. Issue #455: -o mtp-kv-fp8=true keeps MTP SDSA on the shared FP8 core KV cache. */
        {
            RadParam opts[] = { RAD_INT("mtp-kv-fp8", 1) };
            fx.meta.options = opts;
            fx.meta.n_options = 1;
            RadBuilder b_fp8{};
            b_fp8.encs = b.encs;
            assert(nemochonk_ktq::declare(&b_fp8, &fx.meta, &ctx) == RAD_OK);
            const auto& m_fp8 = *nemochonk_ktq::models[0];
            assert(m_fp8.sdsa_cfg.fp8_kv && m_fp8.mtp_sdsa_cfg.fp8_kv);
            assert(m_fp8.mtp_caches.core == 0);
            assert(m_fp8.g.kv_stream_layers == m_fp8.s.n_sdsa + 1);
            fx.meta.options = nullptr;
            fx.meta.n_options = 0;
        }
    }
    std::printf("  -> Arch features (tmax clamp, mtp_kv_bf16 + mtp-kv-fp8, KTQ VRAM/xp_next, #1589) OK\n");
}

void test_v2130_parity() {
    /* 1. probe() sets ar_slots_bounded=1 (#1564/#1591/#1592). */
    {
        NanoMetaFixture fx(0);
        RadArchProbe pr{};
        assert(nemochonk_ktq::probe(&fx.meta, &pr) == RAD_OK);
        assert(pr.ar_slots_bounded == 1);
    }

    /* 2. Uneven --expert-split (#1580) disables width-split and validates parity/sum/rank count. */
    {
        NanoMetaFixture fx(2);
        RadBuilder b0{}, b1{};
        NanoMetaFixture::fill_encs(b0, 128, true);
        NanoMetaFixture::fill_encs(b1, 128, true);
        RadBuildCtx ctx{};
        ctx.world_size = 2;
        ctx.rank = 0;
        ctx.max_tok = 256;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 4;
        ctx.max_spec = 0;
        ctx.kv_dtype = RAD_F8E4M3;
        ctx.expert_split = "144,112";
        assert(nemochonk_ktq::declare(&b0, &fx.meta, &ctx) == RAD_OK);
        assert(nemochonk_ktq::models[0]->moe_cfg.n_expert == 144);
        assert(nemochonk_ktq::models[0]->moe_cfg.expert_base == 0);
        assert(nemochonk_ktq::models[0]->moe_cfg.n_ff_exp == 4096);

        ctx.rank = 1;
        assert(nemochonk_ktq::declare(&b1, &fx.meta, &ctx) == RAD_OK);
        assert(nemochonk_ktq::models[1]->moe_cfg.n_expert == 112);
        assert(nemochonk_ktq::models[1]->moe_cfg.expert_base == 144);

        /* Invalid uneven lists (odd count, wrong sum) must be refused cleanly. */
        RadBuilder bbad{};
        NanoMetaFixture::fill_encs(bbad, 128, true);
        ctx.rank = 0;
        ctx.expert_split = "143,113";
        assert(nemochonk_ktq::declare(&bbad, &fx.meta, &ctx) == RAD_E_UNSUPPORTED);
        ctx.expert_split = "128,100";
        assert(nemochonk_ktq::declare(&bbad, &fx.meta, &ctx) == RAD_E_UNSUPPORTED);
    }

    /* 3. Pruned per-layer expert widths (`moe.expert_hidden_dim_per_layer.<L>`, #1598):
     *    heterogeneous local widths create exact-stride .w<ew> wires and omit BF16 eff.x. */
    {
        /* 3a: all widths divisible by world*128 (4*128=512): TP4 width-split succeeds with
         * 3 exact-stride local wires {384, 512, 1024}. */
        NanoMetaFixture fx(2);
        fx.kvs.push_back({ "moe.expert_hidden_dim_per_layer.2", "2048" });
        fx.kvs.push_back({ "moe.expert_hidden_dim_per_layer.4", "1536" });
        fx.kvs.push_back({ "moe.expert_hidden_dim_per_layer.11", "2048" });
        fx.kk.clear(); fx.vv.clear();
        for (const auto& kv : fx.kvs) { fx.kk.push_back(kv.first.c_str()); fx.vv.push_back(kv.second.c_str()); }
        fx.meta.n_kv = (int)fx.kk.size();
        fx.meta.kv_key = fx.kk.data();
        fx.meta.kv_val = fx.vv.data();

        RadBuilder b{};
        NanoMetaFixture::fill_encs(b, 128, true);
        RadBuildCtx ctx{};
        ctx.world_size = 4;
        ctx.rank = 0;
        ctx.max_tok = 256;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 4;
        ctx.max_spec = 3;
        ctx.kv_dtype = RAD_F8E4M3;
        unsetenv("RADIANCE_NEMO_WIDTH_SPLIT");
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(m.s.expert_ff_by_layer.size() == 3);
        assert(m.moe_exp_wires.size() == 3); /* 384, 512, 1024 */
        assert(m.moe_exp_wires.count(384) == 1 && m.moe_exp_wires.count(512) == 1 &&
               m.moe_exp_wires.count(1024) == 1);
        for (const auto& [ew, wire] : m.moe_exp_wires) {
            assert(wire.egu != 0);
            assert(wire.eff.x == 0); /* MXFP4 fused relu2_clamped_quant_fp8 omits BF16 eff.x */
            assert(wire.egu >= 1 && (size_t)wire.egu <= b.bufs.size());
            assert(b.bufs[(size_t)wire.egu - 1].d.shape[1] == ew);
        }
        assert(m.mtp_moe_shape.expert_ff == 2048 && m.mtp_local_eff_w == 512);

        /* 3b: L4=1408 (div by 128, NOT div by 4*128=512): implicit width-split degrades cleanly
         * to EP with 3 exact-stride wires {1408, 2048, 4096}, while explicit -o expert-split=width
         * refuses cleanly with RAD_E_UNSUPPORTED. */
        for (auto& kv : fx.kvs)
            if (kv.first == "moe.expert_hidden_dim_per_layer.4") kv.second = "1408";
        fx.kk.clear(); fx.vv.clear();
        for (const auto& kv : fx.kvs) { fx.kk.push_back(kv.first.c_str()); fx.vv.push_back(kv.second.c_str()); }
        fx.meta.n_kv = (int)fx.kk.size();
        fx.meta.kv_key = fx.kk.data();
        fx.meta.kv_val = fx.vv.data();
        RadBuilder bep{};
        NanoMetaFixture::fill_encs(bep, 128, true);
        assert(nemochonk_ktq::declare(&bep, &fx.meta, &ctx) == RAD_OK);
        const auto& mep = *nemochonk_ktq::models[0];
        assert(mep.moe_exp_wires.size() == 3);
        assert(mep.moe_exp_wires.count(1408) == 1 && mep.moe_exp_wires.count(2048) == 1 &&
               mep.moe_exp_wires.count(4096) == 1);
        assert(mep.mtp_local_eff_w == 2048);

        RadParam wopt[] = { RAD_STR("expert-split", "width") };
        fx.meta.options = wopt;
        fx.meta.n_options = 1;
        RadBuilder bwbad{};
        NanoMetaFixture::fill_encs(bwbad, 128, true);
        assert(nemochonk_ktq::declare(&bwbad, &fx.meta, &ctx) == RAD_E_UNSUPPORTED);
        fx.meta.options = nullptr;
        fx.meta.n_options = 0;

        /* 3c: invalid override targeting a non-MoE sublayer (sublayer 1 is '-') must fail closed. */
        fx.kvs.push_back({ "moe.expert_hidden_dim_per_layer.1", "2048" });
        fx.kk.clear(); fx.vv.clear();
        for (const auto& kv : fx.kvs) { fx.kk.push_back(kv.first.c_str()); fx.vv.push_back(kv.second.c_str()); }
        fx.meta.n_kv = (int)fx.kk.size();
        fx.meta.kv_key = fx.kk.data();
        fx.meta.kv_val = fx.vv.data();
        RadBuilder bbad{};
        NanoMetaFixture::fill_encs(bbad, 128, true);
        assert(nemochonk_ktq::declare(&bbad, &fx.meta, &ctx) == RAD_E_UNSUPPORTED);
    }

    /* 4. Stock v2.13.0 fallbacks without libr4d_nemochonk:
     *    - router_bias_space=logit falls back to stock router_sigmoid_topk* with logit_bias=1 (#1515/#1516)
     *    - wres_read_had_quant_i8g[_dual] accepts group=256 (#1515/#1595)
     *    - TP4 exact-wire ar_wres_write declares prefill op_ar_write_pf for T > 64 (#1564/#1591). */
    {
        NanoMetaFixture fx(0);
        for (auto& kv : fx.kvs)
            if (kv.first == "moe.router_bias_space") kv.second = "logit";
        fx.kk.clear(); fx.vv.clear();
        for (const auto& kv : fx.kvs) { fx.kk.push_back(kv.first.c_str()); fx.vv.push_back(kv.second.c_str()); }
        fx.meta.n_kv = (int)fx.kk.size();
        fx.meta.kv_key = fx.kk.data();
        fx.meta.kv_val = fx.vv.data();

        RadBuilder b{};
        NanoMetaFixture::fill_encs(b, 256, true);
        b.encs.push_back({ "glm_router.weight", mk_bf16() });
        b.undeclared.insert("nemo_router_sigmoid_topk");
        b.undeclared.insert("nemo_router_sigmoid_topk_scatter");
        b.undeclared.insert("nemo_router_sigmoid_gemm_topk_scatter");
        b.undeclared.insert("wres_read_norm_had_quant_i8g");
        b.undeclared.insert("wres_read2_norm_had_quant_i8g");
        b.undeclared.insert("ar_wres_write_read_norm_had_quant_i8g");
        b.undeclared.insert("ar_wres_write_read2_norm_had_quant_i8g");
        b.undeclared.insert("ar_wres_write_readout_rmsnorm");
        b.undeclared.insert("ar_wres_write_read_wht6_had_quant_i8g");
        b.undeclared.insert("ar_wres_write_read2_wht6_had_quant_i8g");
        b.undeclared.insert("ar_wres_write_readout_wht6_rmsnorm");
        b.undeclared.insert("wres_write_read_norm_had_quant_i8g");
        b.undeclared.insert("wres_write_read2_norm_had_quant_i8g");
        b.undeclared.insert("wres_write_readout_rmsnorm");
        /* Simulate stock libr4d 2.13.0 refusing relu2_clamped_had_quant_i8g at group=256. */
        b.refuse.insert("relu2_clamped_had_quant_i8g");

        RadBuildCtx ctx{};
        ctx.world_size = 4;
        ctx.rank = 0;
        ctx.max_tok = 256;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 4;
        ctx.max_spec = 0;
        ctx.kv_dtype = RAD_F8E4M3;
        ctx.tp_wire_lossy = 0;
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m_stock = *nemochonk_ktq::models[0];
        assert(m_stock.need_dense_ff_x && m_stock.dense_wire.ff.x != 0);
        assert(m_stock.need_shared_ff_x && m_stock.moe_wire.sff.x != 0);

        int n_stock_topk = 0, n_stock_scatter = 0, n_stock_gemm = 0;
        int n_wres_256 = 0, n_wres_dual_256 = 0, n_ar_wres_pf = 0;
        int n_relu2_clamped = 0, n_had_quant_256 = 0, n_fused_relu2_resolved = 0;
        for (const auto& o : b.ops) {
            if (o.op == "router_sigmoid_topk" && op_param_i(o, "logit_bias") == 1) ++n_stock_topk;
            if (o.op == "router_sigmoid_topk_scatter" && op_param_i(o, "logit_bias") == 1)
                ++n_stock_scatter;
            if (o.op == "router_sigmoid_gemm_topk_scatter" && op_param_i(o, "logit_bias") == 1)
                ++n_stock_gemm;
            if (o.op == "wres_read_had_quant_i8g" && op_param_i(o, "group") == 256) ++n_wres_256;
            if (o.op == "wres_read_had_quant_i8g_dual" && op_param_i(o, "group") == 256)
                ++n_wres_dual_256;
            if (o.op == "ar_wres_write" && op_param_i(o, "world_size") == 4) {
                for (const auto& p : o.p)
                    if (p.key == "M" && p.ival > 64 && p.ihi == 256) ++n_ar_wres_pf;
            }
            if (o.op == "relu2_clamped") ++n_relu2_clamped;
            if (o.op == "had_quant_act_i8g" && op_param_i(o, "group") == 256) ++n_had_quant_256;
            if (o.op == "relu2_clamped_had_quant_i8g" && o.resolved) ++n_fused_relu2_resolved;
        }
        assert(n_stock_topk == 3);
        assert(n_stock_scatter == 3);
        assert(n_stock_gemm == 3);
        assert(n_wres_256 > 0 && n_wres_dual_256 == 3);
        assert(n_ar_wres_pf > 0);
        assert(n_relu2_clamped > 0 && n_had_quant_256 > 0 && n_fused_relu2_resolved == 0);
    }

    /* 5. Ml5Mtp eh_sharded refuses quantized eh_proj when (E / world) % 128 != 0 (#1598). */
    {
        RadBuilder b{};
        b.encs = {
            { "eh_proj.weight", mk_iq8r(128) },
            { "mtp_linear.weight", mk_iq8r(128) },
            { "output.weight", mk_bf16() },
        };
        Geom g{};
        g.n_embd = 5632; /* 5632 / 8 = 704: 704 % 16 == 0, 704 % 128 == 64 != 0 -> must NOT shard! */
        g.n_vocab_all = 131072;
        g.n_vocab = 131072 / 8;
        g.vocab_off = 0;
        g.max_tok = 64;
        g.max_seqs = 4;
        g.max_logit_rows = 16;
        g.max_spec = 3;
        g.world = 8;
        g.rank = 0;
        g.dtype = "bf16";
        g.act_dtype = RAD_BF16;
        g.eps = 1e-5;
        g.i8_group = 128;
        Ml5Mtp mtp{};
        mtp.scope("mtp");
        Ml5Mtp::Wire mw{};
        mw.final_hidden = decl_b(&b, "fh", RAD_BF16, { 64, 5632 });
        mw.logits = decl_b(&b, "lg", RAD_F32, { 16, g.n_vocab });
        mw.branch = decl_b(&b, "br", RAD_BF16, { 64, 5632 });
        mw.sout = decl_b(&b, "so", RAD_BF16, { 64, 5632 });
        mw.token = decl_w(&b, "tok", RAD_BF16, { g.n_vocab, 5632 }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
        mw.head = decl_w(&b, "hd", RAD_BF16, { g.n_vocab, 5632 }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
        mw.lm_ckpt = "output.weight";
        mw.head_dtype = RAD_BF16;
        mw.act.x = decl_b(&b, "ax", RAD_BF16, { 64, 5632 });
        mw.act.q8 = decl_b(&b, "aq", RAD_I8, { 64, 5632 });
        mw.act.s8 = decl_b(&b, "as", RAD_F32, { 64, 5632 / 128 });
        mw.act.g8 = 128;
        mw.act.q8_fed = true;
        mw.act.q8_rot = true;
        mw.route = mw.act;
        setenv("RADIANCE_NEMO_MTP_SHARD_EH", "1", 1);
        assert(mtp.declare_inputs(&b, g, mw, 92) == RAD_OK);
        unsetenv("RADIANCE_NEMO_MTP_SHARD_EH");
        assert(!mtp.eh_sharded);
    }

    std::printf("  -> v2.13.0 parity (ar_slots_bounded, uneven expert_split, pruned expert_ff, stock logit_bias/wres256/ar4, MTP eh_proj 128-guard) OK\n");
}

RadEncoding mk_trellis_iqr(int64_t run = 128) {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_U4, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_BF16, 1, RAD_SCALE_GROUP);
    const int ti = rad_enc_add_table(&e, "trellis", RAD_I8, 65536, 1);
    e.plane[ti].block[0] = run;
    rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
    return e;
}

const rad_fake::RecBuf* find_buf(const RadBuilder& b, rad_buf h) {
    if (!h || (size_t)h > b.bufs.size()) return nullptr;
    return &b.bufs[(size_t)h - 1];
}

void test_pr1_v2130_parity_s8_head_trellis_vram_dflash2() {
    /* 1. A2/A3: expert_file_tier guard, mtp-draft-head-q2=off, draft-vocab shortlist,
     *    single-rank Pixtral vision, and use_side T > 64 guard. */
    {
        NanoMetaFixture fx(2);
        RadBuilder b{};
        NanoMetaFixture::fill_encs(b, 128, true);
        RadParam opts_ws[] = { RAD_STR("expert-split", "width") };
        fx.meta.options = opts_ws;
        fx.meta.n_options = 1;
        RadBuildCtx ctx{};
        ctx.world_size = 2;
        ctx.rank = 0;
        ctx.max_tok = 512;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 4;
        ctx.max_spec = 0;
        ctx.kv_dtype = RAD_F8E4M3;
        ctx.expert_file_tier = 1;
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_E_UNSUPPORTED);

        /* With mtp-draft-head-q2=off, U2 draft_head is bypassed in favor of lm_head. */
        RadBuilder b_q2off{};
        NanoMetaFixture::fill_encs(b_q2off, 128, true);
        RadParam opts_q2off[] = { RAD_STR("mtp-draft-head-q2", "off") };
        fx.meta.options = opts_q2off;
        fx.meta.n_options = 1;
        ctx.expert_file_tier = 0;
        ctx.max_spec = 3;
        assert(nemochonk_ktq::declare(&b_q2off, &fx.meta, &ctx) == RAD_OK);
        const auto& mq2 = *nemochonk_ktq::models[0];
        assert(mq2.have_mtp && !mq2.mtp.q2 && mq2.mtp.op_head != 0);

        /* External --draft-vocab + --draft-vocab-rows shortlist on TP2 rank 0 and rank 1. */
        const char* vpath = "/tmp/nemochonk_ktq_test_draft_vocab.txt";
        {
            FILE* fp = std::fopen(vpath, "wb");
            assert(fp != nullptr);
            for (int i = 0; i < 128; ++i) std::fprintf(fp, "%d\n", 1000 - i);
            std::fclose(fp);
        }
        for (int r : { 0, 1 }) {
            RadBuilder b_dv{};
            NanoMetaFixture::fill_encs(b_dv, 128, true);
            RadParam opts_dv[] = {
                RAD_STR("draft-vocab", vpath),
                RAD_INT("draft-vocab-rows", 64),
            };
            fx.meta.options = opts_dv;
            fx.meta.n_options = 2;
            RadBuildCtx c_dv{};
            c_dv.world_size = 2;
            c_dv.rank = r;
            c_dv.max_tok = 512;
            c_dv.max_ctx = 65536;
            c_dv.max_seqs = 4;
            c_dv.max_spec = 3;
            c_dv.draft_coupling = 1;
            c_dv.kv_dtype = RAD_F8E4M3;
            assert(nemochonk_ktq::declare(&b_dv, &fx.meta, &c_dv) == RAD_OK);
            const auto& mdv = *nemochonk_ktq::models[r];
            assert(mdv.draft_vocab.size() == 32);
            assert(mdv.mtp.q2 && mdv.mtp.sl_head != 0 && mdv.mtp.sl_ids != 0 &&
                   mdv.mtp.sl_logits != 0);
            const auto* sw = find_weight(b_dv, "mtp.draft_head.weight");
            assert(sw != nullptr && sw->row_order.size() == 32);
            assert(sw->row_order[0] < sw->row_order[31]);
        }
        std::remove(vpath);
        fx.meta.options = nullptr;
        fx.meta.n_options = 0;

        /* Single-rank Pixtral vision: rank 1 skips vision.step() on encoder passes. */
        {
            RadBuilder b_vis{};
            NanoMetaFixture::fill_encs(b_vis, 128, true);
            RadBuildCtx c_v1{};
            c_v1.world_size = 2;
            c_v1.rank = 1;
            c_v1.max_tok = 128;
            c_v1.max_ctx = 4096;
            c_v1.max_seqs = 2;
            c_v1.max_spec = 0;
            c_v1.kv_dtype = RAD_F8E4M3;
            assert(nemochonk_ktq::declare(&b_vis, &fx.meta, &c_v1) == RAD_OK);
            nemochonk_ktq::models[1]->vision.on = true;
            RadBatch enc_b{};
            enc_b.enc = 1;
            enc_b.n_tok = 4;
            RadCtx rc{ &b_vis, &enc_b };
            rc.rank = 1;
            rc.world = 2;
            nemochonk_ktq::step(&rc, &enc_b);
            assert(rc.step_fail.empty() && rc.issues.empty());
        }
    }

    /* 1b. use_side T > 64 guard: MTP T=1 decode must not interleave shared expert via SideOps. */
    {
        unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");
        unsetenv("RADIANCE_NEMO_SIDE_SHARED");
        RadBuilder b{};
        b.encs = {
            { "ffn_latent_in.weight", mk_iq8r(128) },
            { "ffn_latent_out.weight", mk_iq8r(128) },
            { "ffn_up_shexp.weight", mk_iq8r(128) },
            { "ffn_down_shexp.weight", mk_iq8r(128) },
            { "ffn_up_exps.weight", mk_mxfp4() },
            { "ffn_down_exps.weight", mk_mxfp4() },
        };
        Geom g{};
        g.n_embd = 3072; g.max_tok = 256; g.max_ctx = 4096; g.max_seqs = 4;
        g.world = 2; g.rank = 0; g.dtype = "bf16"; g.act_dtype = RAD_BF16;
        g.eps = 1e-5; g.i8_group = 128;
        Names nm{};
        NemoChonkFfnShape s{};
        NemoChonkMoe::Config mc{};
        assert(NemoChonkMoe::configure_tp(s, 2, 0, false, &mc) == RAD_OK);
        mc.rows = 256;
        mc.combine = true;
        NemoChonkMoe::Wire w{};
        w.shortcut.x = decl_b(&b, "sx", RAD_BF16, { 256, 3072 }, RAD_BUF_PERSIST);
        w.shortcut.q8 = decl_b(&b, "sq", RAD_I8, { 256, 3072 }, RAD_BUF_PERSIST);
        w.shortcut.s8 = decl_b(&b, "ss", RAD_F32, { 256, 24 }, RAD_BUF_PERSIST);
        w.shortcut.g8 = 128; w.shortcut.q8_fed = true; w.shortcut.q8_rot = true;
        w.in = w.shortcut;
        w.out = decl_b(&b, "out", RAD_BF16, { 256, 3072 }, RAD_BUF_PERSIST);
        assert(NemoChonkMoe::declare_wire(&b, nm, g, s, mc, &w, false, 128, 128) == RAD_OK);
        NemoChonkMoe moe{};
        assert(moe.declare(&b, nm, g, 72, s, mc, w, "mtp_layers.0") == RAD_OK);

        RadBatch b1{}; b1.n_tok = 1; b1.n_seq = 1;
        RadCtx c1{ &b, &b1 };
        moe.step_rows(&c1, 1);
        size_t idx_fc2 = 0, idx_sh_up = 0;
        for (size_t i = 0; i < c1.issues.size(); ++i) {
            if (c1.issues[i].op == moe.fc2.op) idx_fc2 = i;
            if (c1.issues[i].op == moe.shared.up.op ||
                (moe.shared.op_up_relu2_i8g && c1.issues[i].op == moe.shared.op_up_relu2_i8g))
                idx_sh_up = i;
        }
        assert(idx_fc2 > 0 && idx_sh_up > idx_fc2);
    }

    /* 2. S8-Step3, S8-Decode (M=4 rn=1 fill + M=16 rn=4 len_ag + env opt-out), and Mixed-BF16 wo. */
    {
        unsetenv("RADIANCE_NEMO_SDSA_ROW_SHARD");
        unsetenv("RADIANCE_NEMO_SHARD_DSA");
        unsetenv("RADIANCE_NEMO_SDSA_DECODE_SHARD");
        unsetenv("RADIANCE_NEMO_SDSA_STOCK_PF");
        unsetenv("RADIANCE_NEMO_SDSA_FUSED_OQ");
#ifdef _WIN32
        /* Brilliance: the fused o_q epilogue is off by default on Windows (rad_block_sdsa.h); this
         * block checks the sharded fused path's declarations, so it turns the epilogue on. */
        setenv("RADIANCE_NEMO_SDSA_FUSED_OQ", "1", 1);
#endif

        auto run_sdsa_tp4 = [&](int rank, bool bf16_wo) {
            RadBuilder b{};
            b.encs = {
                { "attn_qkv.weight", mk_iq8r(128) },
                { "wq.weight", mk_iq8r(128) },
                { "wk.weight", mk_iq8r(128) },
                { "wv.weight", mk_iq8r(128) },
                { "attn_idx_wq_b.weight", mk_iq8r(128) },
                { "indexer.wq_b.weight", mk_iq8r(128) },
                { "attn_output.weight", bf16_wo ? mk_bf16() : mk_iq8r(128) },
                { "wo.weight", bf16_wo ? mk_bf16() : mk_iq8r(128) },
            };
            Geom g{};
            g.n_embd = 5632; g.n_head_all = 32; g.head_dim = 256;
            g.max_tok = 4096; g.max_ctx = 65536; g.max_seqs = 8;
            g.world = 4; g.attn_world = 4; g.rank = rank;
            g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.eps = 1e-5; g.i8_group = 128;

            Names nm{};
            ActQ act{};
            act.x  = decl_b(&b, "act_x", RAD_BF16, { 4096, 5632 }, RAD_BUF_PERSIST);
            act.q8 = decl_b(&b, "act_q", RAD_I8,   { 4096, 5632 }, RAD_BUF_PERSIST);
            act.s8 = decl_b(&b, "act_s", RAD_F32,  { 4096, 44 },   RAD_BUF_PERSIST);
            act.g8 = 128; act.q8_fed = true; act.q8_rot = true;
            rad_buf out = decl_b(&b, "out", RAD_BF16, { 4096, 5632 }, RAD_BUF_PERSIST);
            Sdsa::Wire sw{}; sw.in = act; sw.out = out;
            assert(Sdsa::declare_wire(&b, nm, g, &sw, 8) == RAD_OK);
            assert(sw.slots_sh != 0 && sw.len_sh != 0);

            Sdsa sdsa{}; Sdsa::Caches caches{}; Sdsa::Config sc{};
            sc.fp8_kv = true; sc.reduce_out = false; sc.idx_heads = 8;
            assert(sdsa.declare(&b, nm, g, 5, sw, "layers.5.attention", &caches, sc) == RAD_OK);

            std::vector<int32_t> pos(4096, 0), slots_m(4096, 0), bt(8 * 4096, 0);
            for (int i = 0; i < 4096; ++i) pos[i] = 8192 + i;
            RadKVGroupBatch kvb[2] = {};
            kvb[0].group = caches.core;  kvb[0].slot_mapping = slots_m.data();
            kvb[0].block_table = bt.data(); kvb[0].block_table_pitch = 4096;
            kvb[1].group = caches.index; kvb[1].slot_mapping = slots_m.data();
            kvb[1].block_table = bt.data(); kvb[1].block_table_pitch = 4096;

            if (bf16_wo) {
                /* Mixed-BF16 wo: op_attn_pf resolves to 5-operand M>=65 mqa_attn_sparse,
                 * row_sh is disabled, and dead attn_quant is skipped. */
                assert(sdsa.op_attn_pf_oq == 0 && sdsa.op_q_exch == 0 && sdsa.op_attn_pf != 0);
                int32_t cu[2] = { 0, 128 };
                RadBatch batch{}; batch.n_tok = 128; batch.n_seq = 1;
                batch.positions = pos.data(); batch.cu_seqlens = cu;
                batch.kv = kvb; batch.n_kv_groups = 2;
                RadCtx c{ &b, &batch };
                sdsa.step(&c, &batch);
                bool saw_pf = false;
                for (const auto& is : c.issues) {
                    if (is.op == sdsa.op_attn_pf) saw_pf = true;
                    assert(is.op != sdsa.attn_quant.op);
                }
                assert(saw_pf && report_lint(lint_step(b, { &c })) == 0);
                return;
            }

            /* S8-Step3: T=4096 prefill shards op_qnorm_hq, idx_wq_b, and op_iqq to 1024 rows
             * at offset rank*1024 while idx_wkw keeps all 4096 rows. */
            {
                int32_t cu[2] = { 0, 4096 };
                RadBatch batch{}; batch.n_tok = 4096; batch.n_seq = 1;
                batch.positions = pos.data(); batch.cu_seqlens = cu;
                batch.kv = kvb; batch.n_kv_groups = 2;
                RadCtx c{ &b, &batch };
                sdsa.step(&c, &batch);
                const int64_t exp_r0 = (int64_t)rank * 1024;
                bool saw_qn = false, saw_wqb = false, saw_iqq = false, saw_wkw = false;
                for (const auto& is : c.issues) {
                    if (is.op == sdsa.op_qnorm_hq) {
                        saw_qn = true;
                        assert(is.n == 1024 && is.opd[0].offset == exp_r0 * 5632);
                    }
                    if (is.op == sdsa.idx_wq_b.op) {
                        saw_wqb = true;
                        assert(is.n == 1024 && is.opd[0].offset == exp_r0 * 5632);
                    }
                    if (is.op == sdsa.op_iqq) {
                        saw_iqq = true;
                        assert(is.n == 1024 * 8 && is.opd[1].offset == exp_r0 * 8 * Sdsa::kIdxDim);
                    }
                    if (is.op == sdsa.idx_wkw.op) {
                        saw_wkw = true;
                        assert(is.n == 4096);
                    }
                }
                assert(saw_qn && saw_wqb && saw_iqq && saw_wkw);
                assert(report_lint(lint_step(b, { &c })) == 0);
            }

            /* S8-Decode M=4, S=4 (rn=1 -> op_slots_ag + op_len_fill_topk + cu_part sub-rebase). */
            {
                const Sdsa::DecodeShard ds = sdsa.plan_decode_shard(4, 4, false);
                assert(ds.active && !ds.use_len_ag && ds.r0 == rank && ds.rn == 1);
                int32_t cu4[5] = { 0, 1, 2, 3, 4 };
                RadBatch batch{}; batch.n_tok = 4; batch.n_seq = 4;
                batch.positions = pos.data(); batch.cu_seqlens = cu4;
                batch.kv = kvb; batch.n_kv_groups = 2;
                RadCtx c{ &b, &batch };
                sdsa.step(&c, &batch);
                bool saw_sag = false, saw_lfill = false, saw_lag = false;
                int sc_rows = 0;
                for (const auto& is : c.issues) {
                    if (b.op_of(is.op)->op == "dsa_token_score") sc_rows += (int)is.n;
                    if (is.op == sdsa.op_slots_ag) {
                        saw_sag = true;
                        assert(is.n == Sdsa::kTopk && is.opd[0].handle == sw.slots_sh &&
                               is.opd[1].handle == sw.slots);
                    }
                    if (is.op == sdsa.op_len_fill_topk) {
                        saw_lfill = true;
                        assert(is.n == 4 && is.opd[0].handle == sw.length);
                    }
                    if (is.op == sdsa.op_len_ag) saw_lag = true;
                }
                assert(sc_rows == 1 && saw_sag && saw_lfill && !saw_lag);
                assert(report_lint(lint_step(b, { &c })) == 0);
            }

            /* S8-Decode M=16, S=2 (rn=4 -> op_slots_ag + op_len_ag, zero op_len_fill_topk). */
            {
                const Sdsa::DecodeShard ds = sdsa.plan_decode_shard(16, 2, false);
                assert(ds.active && ds.use_len_ag && ds.r0 == (int64_t)rank * 4 && ds.rn == 4);
                int32_t cu2[3] = { 0, 8, 16 };
                RadBatch batch{}; batch.n_tok = 16; batch.n_seq = 2;
                batch.positions = pos.data(); batch.cu_seqlens = cu2;
                batch.kv = kvb; batch.n_kv_groups = 2;
                RadCtx c{ &b, &batch };
                sdsa.step(&c, &batch);
                bool saw_sag = false, saw_lag = false, saw_lfill = false;
                for (const auto& is : c.issues) {
                    if (is.op == sdsa.op_slots_ag) saw_sag = true;
                    if (is.op == sdsa.op_len_ag) saw_lag = true;
                    if (is.op == sdsa.op_len_fill_topk) saw_lfill = true;
                }
                assert(saw_sag && saw_lag && !saw_lfill);
                assert(report_lint(lint_step(b, { &c })) == 0);
            }
        };
        for (int r = 0; r < 4; ++r) run_sdsa_tp4(r, false);
        run_sdsa_tp4(0, true);

        /* Opt-out via RADIANCE_NEMO_SDSA_DECODE_SHARD=0 disables decode sharding cleanly. */
        setenv("RADIANCE_NEMO_SDSA_DECODE_SHARD", "0", 1);
        {
            RadBuilder b{};
            Geom g{};
            g.n_embd = 5632; g.n_head_all = 32; g.head_dim = 256;
            g.max_tok = 512; g.max_ctx = 65536; g.max_seqs = 8;
            g.world = 4; g.attn_world = 4; g.rank = 0;
            g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.eps = 1e-5; g.i8_group = 128;
            Names nm{};
            Sdsa::Wire sw{};
            sw.in.x = decl_b(&b, "ix", RAD_BF16, { 512, 5632 });
            sw.out  = decl_b(&b, "ox", RAD_BF16, { 512, 5632 });
            assert(Sdsa::declare_wire(&b, nm, g, &sw, 8) == RAD_OK);
            assert(sw.slots_sh == 0 && sw.len_sh == 0);
        }
        unsetenv("RADIANCE_NEMO_SDSA_DECODE_SHARD");
        unsetenv("RADIANCE_NEMO_SDSA_FUSED_OQ");
    }

    /* 3. S1-Head (#487 zero-all_gather natural sharded ktqi output.weight + ktqi_rerank). */
    {
        Flash422bMetaFixture fx;
        RadBuilder b{};
        Flash422bMetaFixture::fill_encs(b, true);
        RadEncoding ktq_head{};
        assert(ktqi_encoding_make(64, KTQI_CB_MAD, 0, 262144, 5632, &ktq_head) == RAD_OK);
        for (auto& kv : b.encs)
            if (kv.first == "output.weight") kv.second = ktq_head;
        fx.kvs.push_back({ "mtp.draft_vocab_parts", "8" });
        fx.kk.clear(); fx.vv.clear();
        for (const auto& kv : fx.kvs) { fx.kk.push_back(kv.first.c_str()); fx.vv.push_back(kv.second.c_str()); }
        fx.meta.n_kv = (int)fx.kk.size();
        fx.meta.kv_key = fx.kk.data();
        fx.meta.kv_val = fx.vv.data();

        RadBuildCtx ctx{};
        ctx.world_size = 4;
        ctx.rank = 1;
        ctx.max_tok = 512;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 8;
        ctx.max_spec = 3;
        ctx.kv_dtype = RAD_F8E4M3;
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[1];
        assert(m.wt_head.is_ktqi && !m.wt_head.replicated && !m.head_padded);
        assert(m.head_vocab == 262144 / 4 && m.op_logits_span == 0 && m.op_logits_gather == 0);
        assert(b.op_of(m.head_op)->op == "ktqi_dense" && op_param_i(*b.op_of(m.head_op), "N") == 65536);
        assert(m.mtp.q2 && m.mtp.op_ktqi_rerank != 0 && m.mtp.dhead.op_drerank == 0);
        assert(b.op_of(m.mtp.op_ktqi_rerank)->op == "ktqi_rerank");

        /* S1-VRAM: mtp.hidden sized to max_logit_rows (PERSIST), hidden_prev TRANSIENT. */
        const auto* bh = find_buf(b, m.mtp.hidden);
        const auto* bhp = find_buf(b, m.mtp.hidden_prev);
        const auto* bfh = find_buf(b, m.final_hidden);
        assert(bh != nullptr && bh->d.kind == RAD_BUF_PERSIST &&
               bh->d.shape[0] == m.g.max_logit_rows && bh->d.shape[0] < m.g.max_tok);
        assert(bhp != nullptr && bhp->d.kind == RAD_BUF_TRANSIENT && bhp->d.shape[0] == m.g.max_tok);
        assert(bfh != nullptr && bfh->d.kind == RAD_BUF_PERSIST);

        /* With MTP off, final_hidden drops to TRANSIENT. */
        RadBuilder b_nomtp{};
        b_nomtp.encs = b.encs;
        ctx.max_spec = 0;
        assert(nemochonk_ktq::declare(&b_nomtp, &fx.meta, &ctx) == RAD_OK);
        const auto& m0 = *nemochonk_ktq::models[1];
        const auto* bfh0 = find_buf(b_nomtp, m0.final_hidden);
        assert(bfh0 != nullptr && bfh0->d.kind == RAD_BUF_TRANSIENT);
    }

    /* 4. S1-Trellis: W8hForm::Trellis (tcq_run=128) accepted on aligned matrices, refused on
     *    gdp_out K=640, and disables fc2 column-sharding at k_loc=384. */
    {
        const RadEncoding tr128 = mk_trellis_iqr(128);
        assert(linear_is_trellis(tr128));
        assert(linear_w8h_row_align(tr128) == 128 && linear_w8h_col_align(tr128) == 256);

        /* GdpQ Flash TP4: trellis gdp_in (K=5632, parts {1280,3840,1920,640}) OK,
         * trellis gdp_out (K=640 % 256 != 0) REFUSED, i8 g=128 gdp_out OK. */
        for (bool trellis_out : { true, false }) {
            RadBuilder b{};
            b.encs = {
                { "gdp_in.weight", tr128 },
                { "gdp_out.weight", trellis_out ? tr128 : mk_iq8r(128) },
            };
            Geom g{};
            g.n_embd = 5632; g.max_tok = 128; g.max_ctx = 4096; g.max_seqs = 4;
            g.world = 4; g.rank = 0; g.dtype = "bf16"; g.act_dtype = RAD_BF16;
            g.eps = 1e-5; g.i8_group = 128;
            GdpQ::Config gc{};
            gc.n_head_all = 40; gc.n_head = 10; gc.head_k = 128; gc.head_v = 64;
            gc.householder = 3; gc.conv_width = 4; gc.decay_lower_bound = -20.0;
            Names nm{};
            GdpQ::Wire gw{};
            gw.h.x  = decl_b(&b, "hx", RAD_BF16, { 128, 5632 });
            gw.h.q8 = decl_b(&b, "hq", RAD_I8,   { 128, 5632 });
            gw.h.s8 = decl_b(&b, "hs", RAD_F32,  { 128, 44 });
            gw.h.g8 = 128; gw.h.q8_fed = true; gw.h.q8_rot = true;
            gw.out  = decl_b(&b, "oy", RAD_BF16, { 128, 5632 });
            assert(GdpQ::buffers(&b, nm, g, gc, &gw, true, 128) == RAD_OK);
            RadKVGroupDecl st{}; st.kind = RAD_KV_LINEAR; st.dtype = RAD_F32; st.n_head_kv = 10;
            st.state_dim[0] = 64; st.state_dim[1] = 128;
            RadKVGroupDecl cv{}; cv.kind = RAD_KV_CONV; cv.dtype = RAD_BF16; cv.n_head_kv = 1;
            cv.head_dim = gc.conv_dim(); cv.conv_width = 4;
            rad_kvgroup kst = rad_decl_kv_group(&b, "kst", &st);
            rad_kvgroup kcv = rad_decl_kv_group(&b, "kcv", &cv);
            GdpQ gdp{};
            const int rc = gdp.declare(&b, nm, g, gc, 0, kst, kcv, gw,
                                       GdpQ::Src::from(nm, "layers.0.attention"));
            if (trellis_out) {
                assert(rc == RAD_E_UNSUPPORTED);
            } else {
                assert(rc == RAD_OK && gdp.in.iqr && !gdp.out.iqr);
            }
        }

        /* NemoChonkMoe Flash TP4: trellis fc1/shared OK; trellis fc2 unshards at K=1536 (k_loc=384). */
        {
            RadBuilder b{};
            b.encs = {
                { "ffn_latent_in.weight", tr128 },
                { "ffn_latent_out.weight", tr128 },
                { "ffn_up_shexp.weight", tr128 },
                { "ffn_down_shexp.weight", tr128 },
                { "ffn_up_exps.weight", mk_mxfp4() },
                { "ffn_down_exps.weight", mk_mxfp4() },
            };
            Geom g{};
            g.n_embd = 5632; g.max_tok = 128; g.max_ctx = 4096; g.max_seqs = 4;
            g.world = 4; g.rank = 0; g.dtype = "bf16"; g.act_dtype = RAD_BF16;
            g.eps = 1e-5; g.i8_group = 128;
            NemoChonkFfnShape s{};
            s.embd = 5632; s.dense_ff = 16384; s.experts = 512; s.top_k = 10;
            s.expert_ff = 7168; s.latent = 1536; s.shared_ff = 7168;
            s.router_bias_logit = true;
            NemoChonkMoe::Config mc{};
            assert(NemoChonkMoe::configure_tp(s, 4, 0, false, &mc) == RAD_OK);
            mc.rows = 128;
            Names nm{};
            NemoChonkMoe::Wire w{};
            w.shortcut.x = decl_b(&b, "sx", RAD_BF16, { 128, 5632 });
            w.shortcut.q8 = decl_b(&b, "sq", RAD_I8, { 128, 5632 });
            w.shortcut.s8 = decl_b(&b, "ss", RAD_F32, { 128, 44 });
            w.shortcut.g8 = 128; w.shortcut.q8_fed = true; w.shortcut.q8_rot = true;
            w.in = w.shortcut;
            w.out = decl_b(&b, "out", RAD_BF16, { 128, 5632 });
            /* shared_ff=7168 / 4 = 1792 -> 1792 % 256 == 0 -> sharded trellis shared MLP OK! */
            assert(NemoChonkMoe::declare_wire(&b, nm, g, s, mc, &w, false, 128, 128, true, false,
                                              true, 256) == RAD_OK);
            NemoChonkMoe moe{};
            assert(moe.declare(&b, nm, g, 3, s, mc, w, "layers.3") == RAD_OK);
            assert(moe.fc1.iqr && moe.fc2.iqr && !moe.fc2_sharded && moe.fc2.K == 1536);
            assert(moe.shared.sharded && moe.shared.up.iqr && moe.shared.down.iqr);
        }
    }

    /* 5. DFlash-2 #1566 prep hook: probe() depth and declare() tap copies + ktqi_rerank. */
    {
        NanoMetaFixture fx(2);
        fx.kvs.push_back({ "draft.architectures", "DFlash2DraftModel" });
        fx.kvs.push_back({ "draft.num_hidden_layers", "2" });
        fx.kvs.push_back({ "draft.hidden_size", "3072" });
        fx.kvs.push_back({ "draft.intermediate_size", "6144" });
        fx.kvs.push_back({ "draft.num_attention_heads", "16" });
        fx.kvs.push_back({ "draft.num_key_value_heads", "4" });
        fx.kvs.push_back({ "draft.head_dim", "128" });
        fx.kvs.push_back({ "draft.rms_norm_eps", "1e-5" });
        fx.kvs.push_back({ "draft.rope_theta", "1000000" });
        fx.kvs.push_back({ "draft.is_causal", "0" });
        fx.kvs.push_back({ "draft.use_sliding_window", "1" });
        fx.kvs.push_back({ "draft.sliding_window", "2048" });
        fx.kvs.push_back({ "draft.dflash_config.block_size", "16" });
        fx.kvs.push_back({ "draft.dflash_config.conv_kernel_size", "2" });
        fx.kvs.push_back({ "draft.dflash_config.conv_group_size", "16" });
        fx.kvs.push_back({ "draft.dflash_config.target_layer_ids", "0 2 5" });
        fx.kvs.push_back({ "draft.dflash_config.selector_rank", "256" });
        fx.kvs.push_back({ "draft.dflash_config.selector_top_k", "16" });
        fx.kvs.push_back({ "draft.dflash_config.mask_token_id", "131071" });
        fx.kk.clear(); fx.vv.clear();
        for (const auto& kv : fx.kvs) { fx.kk.push_back(kv.first.c_str()); fx.vv.push_back(kv.second.c_str()); }
        fx.meta.n_kv = (int)fx.kk.size();
        fx.meta.kv_key = fx.kk.data();
        fx.meta.kv_val = fx.vv.data();

        RadArchProbe pr{};
        assert(nemochonk_ktq::probe(&fx.meta, &pr) == RAD_OK);
        assert(pr.draft_depth == 15 && pr.draft_depth_fixed == 1);

        RadBuilder b{};
        b.encs.push_back({ "dflash.fc.weight", mk_iq8r(128) });
        b.encs.push_back({ "dflash.draft_head.weight", mk_u2_head() });
        for (int l = 0; l < 2; ++l) {
            b.encs.push_back({ "dflash.blk." + std::to_string(l) + ".attn_q.weight", mk_iq8r(128) });
            b.encs.push_back({ "dflash.blk." + std::to_string(l) + ".attn_k.weight", mk_iq8r(128) });
            b.encs.push_back({ "dflash.blk." + std::to_string(l) + ".attn_v.weight", mk_iq8r(128) });
            b.encs.push_back({ "dflash.blk." + std::to_string(l) + ".attn_output.weight", mk_iq8r(128) });
            b.encs.push_back({ "dflash.blk." + std::to_string(l) + ".ffn_gate_up.weight", mk_iq8r(128) });
            b.encs.push_back({ "dflash.blk." + std::to_string(l) + ".ffn_down.weight", mk_iq8r(128) });
        }
        NanoMetaFixture::fill_encs(b, 128, false);
        RadEncoding ktq_head{};
        assert(ktqi_encoding_make(64, KTQI_CB_MAD, 0, 131072, 3072, &ktq_head) == RAD_OK);
        for (auto& kv : b.encs)
            if (kv.first == "output.weight") kv.second = ktq_head;

        RadBuildCtx ctx{};
        ctx.world_size = 2;
        ctx.rank = 0;
        ctx.max_tok = 512;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 4;
        ctx.max_spec = 7;
        ctx.kv_dtype = RAD_F8E4M3;
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(m.have_df && !m.have_mtp && m.n_taps == 3);
        assert(m.b_dfsrc != 0 && m.op_tap_copy != 0 && m.op_tap_final_copy != 0);
        assert(m.df.op_rr_ext != 0 && b.op_of(m.df.op_rr_ext)->op == "ktqi_rerank");
        const auto* bfh = find_buf(b, m.final_hidden);
        assert(bfh != nullptr && bfh->d.kind == RAD_BUF_TRANSIENT);
    }

    std::printf("  -> Parity (v2.13.0 parity, S8-Step3/Decode/mixed-wo, ktqi head+rerank, Trellis, VRAM, DFlash2) OK\n");
}

/* One user's step of T rows behind ctx_len tokens, on Nano over two ranks. */
RadCtx run_nano_tp2(RadBuilder& b, int64_t T, int32_t ctx_len) {
    const int64_t pitch = 512;
    std::vector<int32_t> tok((size_t)T, 7), pos((size_t)T), slots((size_t)T), bt((size_t)pitch, 0);
    for (int64_t i = 0; i < T; ++i) { pos[(size_t)i] = ctx_len + (int32_t)i; slots[(size_t)i] = (int32_t)i; }
    int32_t cu[2] = { 0, (int32_t)T }, ctxl[1] = { ctx_len }, seqused[1] = { ctx_len + (int32_t)T };
    int32_t out1[1] = { (int32_t)(T - 1) }, seq0[1] = { 0 }, nacc[1] = { 1 }, sidx[4] = { 0, 1, 2, 3 };
    std::vector<RadKVGroupBatch> kvb;
    for (size_t gi = 0; gi < b.kv_groups.size(); ++gi) {
        RadKVGroupBatch kb{};
        kb.group = (rad_kvgroup)(gi + 1); kb.slot_mapping = slots.data(); kb.block_table = bt.data();
        kb.block_table_pitch = pitch; kb.seqused = seqused; kb.state_index = sidx;
        kb.state_index_pitch = 4; kb.block_size = 16;
        kvb.push_back(kb);
    }
    const bool prefill = T > 64;
    RadBatch batch{};
    batch.n_tok = T; batch.n_seq = 1; batch.phase = prefill ? RAD_PHASE_PREFILL : RAD_PHASE_DECODE;
    batch.max_q_len = (int32_t)T; batch.max_q_len_prefill = prefill ? (int32_t)T : 0;
    batch.n_tok_decode = prefill ? 0 : T; batch.n_seq_decode = prefill ? 0 : 1;
    batch.n_out = 1; batch.out_ids = out1; batch.seq_ids = seq0; batch.token_ids = tok.data();
    batch.positions = pos.data(); batch.cu_seqlens = cu; batch.ctx_lens = ctxl; batch.num_accepted = nacc;
    batch.kv = kvb.data(); batch.n_kv_groups = (int)kvb.size();
    RadCtx c{ &b, &batch };
    c.rank = 0; c.world = 2;
    nemochonk_ktq::step(&c, &batch);
    assert(c.step_fail.empty());
    assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
    return c;
}

/* Two ranks: the routing issued beside the mixer, the weight reads beside the all-reduces and the
 * routing table; each step is linted for buffers two launches share. */
void test_tp2_routing_beside_mixer_and_weight_ahead() {
    setenv("RADIANCE_NEMO_PREFILL_OVERLAP", "1", 1);
    for (const int kind : { 0, 1, 2 }) {   /* 8-bit trunk, the same without weight reads, cub trunk */
        const int off = kind == 1;
        const bool cub = kind == 2;
        NanoMetaFixture fx(2);
        if (cub) {
            fx.kvs.push_back({ "ktq.act.*", "fp8g128" });
            fx.kvs.push_back({ "ktq.act.output.weight", "f16" });
            fx.kk.clear();
            fx.vv.clear();
            for (const auto& kv : fx.kvs) { fx.kk.push_back(kv.first.c_str()); fx.vv.push_back(kv.second.c_str()); }
            fx.meta.n_kv = (int)fx.kk.size();
            fx.meta.kv_key = fx.kk.data();
            fx.meta.kv_val = fx.vv.data();
        }
        RadBuildCtx ctx{};
        ctx.world_size = 2; ctx.max_tok = 4096; ctx.max_ctx = 65536; ctx.max_seqs = 8;
        ctx.kv_dtype = RAD_F8E4M3; ctx.tp_wire_lossy = 1; ctx.weight_prefetch_off = off;
        RadBuilder b{};
        if (cub) {
            auto add = [&](const char* k, int r16, int stacked, int64_t rows, int64_t cols) {
                RadEncoding e{};
                if (r16) assert(ktqi_encoding_make(r16, KTQI_CB_CUB, stacked, rows, cols, &e) == RAD_OK);
                else     e = mk_bf16();
                b.encs.push_back({ k, e });
            };
            for (const char* k : { "token_embd.weight", "ffn_gate_inp.weight", "attn_idx_wkw.weight" }) add(k, 0, 0, 0, 0);
            b.encs.push_back({ "ffn_up_exps.weight", mk_mxfp4() });
            b.encs.push_back({ "ffn_down_exps.weight", mk_mxfp4() });
            add("ffn_up.weight", 80, 0, 12288, 3072);
            add("ffn_down.weight", 72, 0, 3072, 12288);
            add("ffn_up_shexp.weight", 80, 0, 4096, 3072);
            add("ffn_down_shexp.weight", 72, 0, 3072, 4096);
            add("ffn_latent_in.weight", 88, 0, 768, 3072);
            add("ffn_latent_out.weight", 88, 0, 3072, 768);
            add("gdp_in.weight", 80, 1, 18432, 3072);
            add("gdp_out.weight", 80, 1, 3072, 1536);
            add("attn_qkv.weight", 80, 0, 8704, 3072);
            add("attn_idx_wq_b.weight", 72, 0, 512, 3072);
            add("attn_output.weight", 80, 0, 3072, 8192);
            add("output.weight", 96, 0, 131072, 3072);
        } else {
            NanoMetaFixture::fill_encs(b, 128, false);
        }
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(m.route_marked);
        assert(!cub || (m.layers[0].gdp.in.is_ktqi && m.layers[0].next_ahead.op == 0));
        assert(b.route_table != 0 && b.route_table == m.moe_wire.moe.ecnt);
        for (const int64_t T : { (int64_t)4, (int64_t)8, (int64_t)16, (int64_t)33, (int64_t)4096 })
            for (const int32_t ctx_len : { 0, 6000 }) {
                RadCtx c = run_nano_tp2(b, T, ctx_len);
                auto first = [&](rad_op op) {
                    for (size_t i = 0; op && i < c.issues.size(); ++i)
                        if (c.issues[i].op == op) return (int)i;
                    return -1;
                };
                int reads = 0;
                for (const auto& is : c.issues) reads += b.op_of(is.op)->op == "prefetch";
                assert((reads > 0) == (kind == 0 && T <= WeightAhead::kRows));
                int beside_gdp = 0, beside_sdsa = 0;
                for (const auto& l : m.layers) {
                    if (l.bl.ffn != 'E') continue;
                    const int fc1 = first(l.moe.fc1.op) >= 0 ? first(l.moe.fc1.op) : first(l.moe.op_fc1_qfp8);
                    const int out = first(l.bl.mixer == 'M' ? l.gdp.out.op : l.sdsa.wo.op);
                    if (fc1 < 0 || out < 0) continue;
                    (l.bl.mixer == 'M' ? beside_gdp : beside_sdsa) += fc1 < out;
                    if (T > nemochonk_ktq::kRouteAheadDecodeRows && T <= 64) assert(fc1 > out);
                }
                if (T <= nemochonk_ktq::kRouteAheadDecodeRows || T > 64) assert(beside_gdp + beside_sdsa > 0);
                std::printf("  -> TP2 %s trunk T=%d ctx=%d: %d weight reads, routing ahead of %d recurrent and %d attention outputs\n",
                            cub ? "cub" : "8-bit", (int)T, (int)ctx_len, reads, beside_gdp, beside_sdsa);
            }
    }
    unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");
}

void test_r2_sdsa_sparse_prep_and_tbo() {
    /* 1. Optional sdsa_sparse_prep for ctx > 2048 decode/verify (M <= 64) + fallback when absent. */
    auto run_sparse_prep_case = [](int mode) {
        /* mode: 0 = available, 1 = undeclared, 2 = refused by resolver */
        RadBuilder b{};
        if (mode == 1) b.undeclared.insert("sdsa_sparse_prep");
        if (mode == 2) b.refuse.insert("sdsa_sparse_prep");
        b.encs = {
            { "attn_qkv.weight", mk_iq8r(128) },
            { "attn_idx_wq_b.weight", mk_iq8r(128) },
            { "attn_idx_wkw.weight", mk_bf16() },
            { "attn_output.weight", mk_iq8r(128) },
        };
        Geom g{};
        g.n_embd = 3072; g.n_head_all = 32; g.head_dim = 256;
        g.max_tok = 256; g.max_ctx = 65536; g.max_seqs = 8;
        g.world = 1; g.attn_world = 1; g.rank = 0;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.eps = 1e-5; g.i8_group = 128;

        Names nm{};
        Sdsa::Caches caches{};
        Sdsa::Wire sw{};
        sw.in.x  = decl_b(&b, "sp_in_x",  RAD_BF16, { 256, 3072 }, RAD_BUF_PERSIST);
        sw.in.q8 = decl_b(&b, "sp_in_q8", RAD_I8,   { 256, 3072 }, RAD_BUF_PERSIST);
        sw.in.s8 = decl_b(&b, "sp_in_s8", RAD_F32,  { 256, 24 },   RAD_BUF_PERSIST);
        sw.in.g8 = 128; sw.in.q8_fed = true; sw.in.q8_rot = true;
        sw.out   = decl_b(&b, "sp_out",   RAD_BF16, { 256, 3072 }, RAD_BUF_PERSIST);
        assert(Sdsa::declare_wire(&b, nm, g, &sw, 4) == RAD_OK);

        Sdsa::Config sc{};
        sc.fp8_kv = true;
        sc.idx_heads = 4;
        sc.reduce_out = false;
        Sdsa sdsa{};
        assert(sdsa.declare(&b, nm, g, 0, sw, "layers.0.attention", &caches, sc) == RAD_OK);
        if (mode == 0) {
            assert(sdsa.op_sparse_prep != 0);
            const auto* ro = b.op_of(sdsa.op_sparse_prep);
            assert(ro != nullptr && ro->op == "sdsa_sparse_prep");
            assert(op_param_i(*ro, "head_dim") == 256);
            assert(op_param_i(*ro, "idx_n") == 128);
            assert(op_param_i(*ro, "idx_k") == 3072);
            assert(op_param_i(*ro, "heads") == 4);
            assert(op_param_i(*ro, "block_size") == 16);
            assert(op_param_f(*ro, "eps") == 1e-6);
            assert(op_param_s(*ro, "dtype") == "bf16");
        } else {
            assert(sdsa.op_sparse_prep == 0);
        }

        auto run_step = [&](int64_t T, int64_t pitch) {
            std::vector<int32_t> pos((size_t)T), slots((size_t)T), bt((size_t)pitch, 0);
            for (int64_t i = 0; i < T; ++i) { pos[(size_t)i] = (int32_t)(pitch * 16 - T + i); slots[(size_t)i] = (int32_t)i; }
            int32_t cu[2] = { 0, (int32_t)T };
            int32_t seq_used[1] = { (int32_t)(pitch * 16) };
            RadKVGroupBatch kvb[2]{};
            kvb[0].group = caches.core;  kvb[0].slot_mapping = slots.data(); kvb[0].block_table = bt.data();
            kvb[0].block_table_pitch = pitch; kvb[0].seqused = seq_used; kvb[0].block_size = 16;
            kvb[1].group = caches.index; kvb[1].slot_mapping = slots.data(); kvb[1].block_table = bt.data();
            kvb[1].block_table_pitch = pitch; kvb[1].seqused = seq_used; kvb[1].block_size = 16;
            RadBatch batch{};
            batch.n_tok = T; batch.n_seq = 1;
            batch.phase = (T <= 64) ? RAD_PHASE_DECODE : RAD_PHASE_PREFILL;
            batch.positions = pos.data(); batch.cu_seqlens = cu;
            batch.kv = kvb; batch.n_kv_groups = 2;
            RadCtx c{ &b, &batch };
            sdsa.step(&c, &batch);
            assert(c.step_fail.empty());
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
            return c;
        };

        /* ctx > 2048 (pitch=256 -> 4096) at T=4 and T=16: uses sdsa_sparse_prep iff mode == 0. */
        for (int64_t T : { (int64_t)4, (int64_t)16 }) {
            RadCtx c = run_step(T, 256);
            int sp_cnt = 0, dp_cnt = 0, kv_cnt = 0, idx_cnt = 0;
            for (const auto& is : c.issues) {
                const std::string& on = b.op_of(is.op)->op;
                if (on == "sdsa_sparse_prep") {
                    ++sp_cnt;
                    assert(is.n == T && is.opd.size() == 11);
                }
                if (on == "sdsa_dense_prep") ++dp_cnt;
                if (on == "kv_store_fp8ds") ++kv_cnt;
                if (on == "sdsa_idx_k_store_gate") ++idx_cnt;
            }
            if (mode == 0) {
                assert(sp_cnt == 1 && dp_cnt == 0 && kv_cnt == 0 && idx_cnt == 0);
            } else {
                assert(sp_cnt == 0 && dp_cnt == 0 && kv_cnt == 1 && idx_cnt == 1);
            }
        }

        /* T=128 (> 64) at ctx > 2048: always falls back to separate ops even when mode == 0. */
        {
            RadCtx c = run_step(128, 256);
            int sp_cnt = 0, kv_cnt = 0, idx_cnt = 0;
            for (const auto& is : c.issues) {
                const std::string& on = b.op_of(is.op)->op;
                if (on == "sdsa_sparse_prep") ++sp_cnt;
                if (on == "kv_store_fp8ds") ++kv_cnt;
                if (on == "sdsa_idx_k_store_gate") ++idx_cnt;
            }
            assert(sp_cnt == 0 && kv_cnt == 1 && idx_cnt == 1);
        }

        /* ctx <= 2048 (pitch=64 -> 1024) at T=4: dense bypass still takes sdsa_dense_prep. */
        {
            RadCtx c = run_step(4, 64);
            int sp_cnt = 0, dp_cnt = 0;
            for (const auto& is : c.issues) {
                const std::string& on = b.op_of(is.op)->op;
                if (on == "sdsa_sparse_prep") ++sp_cnt;
                if (on == "sdsa_dense_prep") ++dp_cnt;
            }
            assert(sp_cnt == 0 && dp_cnt == 1);
        }
    };
    run_sparse_prep_case(0);
    run_sparse_prep_case(1);
    run_sparse_prep_case(2);

    /* 2. RADIANCE_NEMO_TBO=0 / unset: exact Nano 1M VRAM invariance (zero extra TBO buffers). */
    setenv("RADIANCE_NEMO_PREFILL_OVERLAP", "1", 1);
    {
        NanoMetaFixture fx(4);
        RadBuildCtx ctx{};
        ctx.world_size = 4;
        ctx.rank = 0;
        ctx.max_tok = 4096;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 8;
        ctx.max_spec = 0;
        ctx.kv_dtype = RAD_F8E4M3;
        ctx.tp_wire_lossy = 1;

        unsetenv("RADIANCE_NEMO_TBO");
        RadBuilder bu{};
        NanoMetaFixture::fill_encs(bu, 128, false);
        assert(nemochonk_ktq::declare(&bu, &fx.meta, &ctx) == RAD_OK);
        const auto& mu = *nemochonk_ktq::models[0];
        assert(!mu.tbo_enabled && mu.tbo_cu == 0);
        assert(rad_fake::find_b(bu, "tbo_cu") == nullptr);

        setenv("RADIANCE_NEMO_TBO", "0", 1);
        RadBuilder b0{};
        NanoMetaFixture::fill_encs(b0, 128, false);
        assert(nemochonk_ktq::declare(&b0, &fx.meta, &ctx) == RAD_OK);
        const auto& m0 = *nemochonk_ktq::models[0];
        assert(!m0.tbo_enabled && m0.tbo_cu == 0);
        assert(rad_fake::find_b(b0, "tbo_cu") == nullptr);
        assert(b0.bufs.size() == bu.bufs.size());
        assert(b0.concurrent.size() == bu.concurrent.size());
        assert(rad_fake::graph_hash(b0) == rad_fake::graph_hash(bu));

        /* 3. RADIANCE_NEMO_TBO=1 at T=4096, S=1: lint_step == 0, ALL collectives on lane 1,
         *    GDP piece A strictly before piece B with mix_write(A) on lane 1 between them,
         *    and MoE ffn_write(A) on lane 1 before fc2(B)+shared(B) on lane 0. */
        setenv("RADIANCE_NEMO_TBO", "1", 1);
        RadBuilder b1{};
        NanoMetaFixture::fill_encs(b1, 128, false);
        assert(nemochonk_ktq::declare(&b1, &fx.meta, &ctx) == RAD_OK);
        const auto& m1 = *nemochonk_ktq::models[0];
        assert(m1.tbo_enabled && m1.tbo_cu != 0);
        assert(b1.bufs.size() == b0.bufs.size() + 1);
        const auto* btbo = rad_fake::find_b(b1, "tbo_cu");
        assert(btbo != nullptr && btbo->d.kind == RAD_BUF_PERSIST && btbo->d.shape[0] == 3);

        auto is_collective_op = [](const std::string& on) -> bool {
            return on == "all_reduce" || on == "all_gather" || on == "reduce_scatter" ||
                   on == "all_to_all" || on.rfind("ar_", 0) == 0 ||
                   on.find("alltoall") != std::string::npos ||
                   on.find("_exch") != std::string::npos ||
                   on.find("exchange") != std::string::npos;
        };

        auto run_full = [&](RadBuilder& b, int world, int64_t T, int32_t ctx_len) {
            std::vector<int32_t> tok((size_t)T, 7), pos((size_t)T), slots((size_t)T);
            for (int64_t i = 0; i < T; ++i) {
                pos[(size_t)i] = ctx_len + (int32_t)i;
                slots[(size_t)i] = (int32_t)i;
            }
            const int64_t pitch = 512;
            std::vector<int32_t> bt((size_t)pitch, 0);
            int32_t cu[2] = { 0, (int32_t)T };
            int32_t ctxl[1] = { ctx_len };
            int32_t seqused[1] = { ctx_len + (int32_t)T };
            int32_t out1[1] = { (int32_t)(T - 1) };
            int32_t seq0[1] = { 0 };
            int32_t nacc[1] = { 1 };
            int32_t sidx[4] = { 0, 1, 2, 3 };
            std::vector<RadKVGroupBatch> kvb;
            for (size_t gi = 0; gi < b.kv_groups.size(); ++gi) {
                RadKVGroupBatch kb{};
                kb.group = (rad_kvgroup)(gi + 1);
                kb.slot_mapping = slots.data();
                kb.block_table = bt.data();
                kb.block_table_pitch = pitch;
                kb.seqused = seqused;
                kb.state_index = sidx;
                kb.state_index_pitch = 4;
                kb.block_size = 16;
                kvb.push_back(kb);
            }
            RadBatch batch{};
            batch.n_tok = T;
            batch.n_seq = 1;
            batch.phase = (T >= 64) ? RAD_PHASE_PREFILL : RAD_PHASE_DECODE;
            batch.max_q_len = (int32_t)T;
            batch.max_q_len_prefill = (T >= 64) ? (int32_t)T : 0;
            batch.n_tok_decode = (T >= 64) ? 0 : T;
            batch.n_seq_decode = (T >= 64) ? 0 : 1;
            batch.n_out = 1;
            batch.out_ids = out1;
            batch.seq_ids = seq0;
            batch.token_ids = tok.data();
            batch.positions = pos.data();
            batch.cu_seqlens = cu;
            batch.ctx_lens = ctxl;
            batch.num_accepted = nacc;
            batch.kv = kvb.data();
            batch.n_kv_groups = (int)kvb.size();
            RadCtx c{ &b, &batch };
            c.rank = 0;
            c.world = world;
            c.slot_base = 0;
            nemochonk_ktq::step(&c, &batch);
            assert(c.step_fail.empty());
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
            return c;
        };

        for (int32_t ctx_len : { 0, 4096 }) {
            RadCtx c4k = run_full(b1, 4, 4096, ctx_len);
            int coll_l1 = 0, coll_l0 = 0, emb_ar_l1 = 0;
            int gdp_blk0_a = -1, gdp_blk0_b = -1, mw_blk0_a = -1;
            int moe_fw_a = -1, moe_fc2_b = -1;
            const rad_op gdp0_chunk = m1.layers[0].gdp.op_chunk;
            const rad_op fc2_moe1_op = m1.layers[1].moe.fc2.op;
            const rad_op fc2_moe1_op2 = m1.layers[1].moe.fc2.op2;
            for (size_t ii = 0; ii < c4k.issues.size(); ++ii) {
                const auto& is = c4k.issues[ii];
                const auto* ro = b1.op_of(is.op);
                assert(ro != nullptr);
                if (is_collective_op(ro->op)) {
                    if (is.lane == 1) {
                        ++coll_l1;
                        assert((int32_t)is.op >= b1.lane1_w0 && (int32_t)is.op <= b1.lane1_w1);
                        if (is.op == m1.embed_ar) ++emb_ar_l1;
                    } else {
                        ++coll_l0;
                    }
                }
                if (is.op == gdp0_chunk) {
                    assert(is.lane == 0 && is.n == 2048);
                    if (gdp_blk0_a < 0) {
                        assert(is.opd[0].offset == 0);
                        gdp_blk0_a = (int)ii;
                    } else if (gdp_blk0_b < 0) {
                        assert(is.opd[0].offset > 0);
                        gdp_blk0_b = (int)ii;
                    }
                }
                if (gdp_blk0_a >= 0 && gdp_blk0_b < 0 && is.lane == 1 && is.n == 2048 &&
                    (ro->op.rfind("ar_wres_write", 0) == 0 || ro->op == "all_reduce")) {
                    if (mw_blk0_a < 0) mw_blk0_a = (int)ii;
                }
                if (is.lane == 1 && is.n == 2048 && is.opd.size() > 0 && is.opd[0].offset == 0 &&
                    (is.op == m1.layers[1].ffn_write.op_ar_write_read_wht6_ov ||
                     is.op == m1.layers[1].ffn_write.op_ar_write_read_wht6_pf ||
                     is.op == m1.layers[1].ffn_write.op_ar_write_read_pf ||
                     is.op == m1.layers[1].ffn_write.op_ar_fallback_ov ||
                     is.op == m1.layers[1].ffn_write.op_ar_fallback)) {
                    if (moe_fw_a < 0) moe_fw_a = (int)ii;
                }
                if ((is.op == fc2_moe1_op || (fc2_moe1_op2 && is.op == fc2_moe1_op2)) &&
                    is.n == 2048 && is.opd.size() > 0 && is.opd[0].offset > 0) {
                    assert(is.lane == 0);
                    if (moe_fc2_b < 0) moe_fc2_b = (int)ii;
                }
            }
            assert(coll_l0 == 0 && coll_l1 > 0 && emb_ar_l1 == 1);
            assert(gdp_blk0_a >= 0 && mw_blk0_a > gdp_blk0_a && gdp_blk0_b > mw_blk0_a);
            assert(moe_fw_a >= 0 && moe_fc2_b > moe_fw_a);
        }

        /* Non-TBO fallback at T=1024 and T=4 stays clean under RADIANCE_NEMO_TBO=1. */
        (void)run_full(b1, 4, 1024, 0);
        (void)run_full(b1, 4, 4, 4096);

        /* Flash-422B TP4 at T=4096 under RADIANCE_NEMO_TBO=1 also passes lint_step + lane-1 invariant. */
        {
            Flash422bMetaFixture ffx;
            RadBuilder bf{};
            Flash422bMetaFixture::fill_encs(bf, true);
            assert(nemochonk_ktq::declare(&bf, &ffx.meta, &ctx) == RAD_OK);
            const auto& mf = *nemochonk_ktq::models[0];
            assert(mf.tbo_enabled);
            RadCtx cf = run_full(bf, 4, 4096, 4096);
            int f_coll_l0 = 0, f_coll_l1 = 0;
            for (const auto& is : cf.issues) {
                const auto* ro = bf.op_of(is.op);
                assert(ro != nullptr);
                if (is_collective_op(ro->op)) {
                    if (is.lane == 1) ++f_coll_l1;
                    else ++f_coll_l0;
                }
            }
            assert(f_coll_l0 == 0 && f_coll_l1 > 0);
        }
    }
    unsetenv("RADIANCE_NEMO_TBO");
    unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");
    std::printf("  -> SDSA sparse_prep + fallback, TBO=0 VRAM invariance, TBO=1 2x2048 lane-1 & GDP/MoE order + lint_step OK\n");
}

void test_issue508_cub_fp8g128_trunk_and_mtp_ws4() {
    unsetenv("RADIANCE_NEMO_TBO");
    unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");
    unsetenv("RADIANCE_NEMO_WIDTH_SPLIT");
    unsetenv("RADIANCE_NEMO_MTP_WIDTH_SPLIT");
    unsetenv("RADIANCE_NEMO_SHARD_SHARED");
    unsetenv("RADIANCE_NEMO_MTP_SHARD_EH");
    unsetenv("KTQ_FUSE_NT_PREP");
    unsetenv("RADIANCE_KTQ_FP8_PREFILL");

    auto mk_ktqi_enc = [](int m, int cb, int stacked, int64_t rows, int64_t cols) {
        RadEncoding e{};
        assert(ktqi_encoding_make(m, cb, stacked, rows, cols, &e) == RAD_OK);
        return e;
    };
    auto mk_u32_plain = []() {
        RadEncoding e{};
        rad_enc_clear(&e);
        rad_enc_copy_str(e.scheme, "plain");
        rad_enc_add_plane(&e, "codes", RAD_U32, 1, 1);
        return e;
    };

    auto step_model_once = [](RadBuilder& b, int world, int rank, int64_t T, int64_t S,
                              int draft_pass, int64_t n_draft_out) {
        std::vector<int32_t> tok((size_t)T, 7), pos((size_t)T), slots((size_t)T);
        for (int64_t i = 0; i < T; ++i) {
            pos[(size_t)i] = (int32_t)(64 + i);
            slots[(size_t)i] = (int32_t)i;
        }
        const int64_t pitch = 256;
        std::vector<int32_t> bt((size_t)(S * pitch), 0);
        std::vector<int32_t> cu((size_t)(S + 1), 0);
        std::vector<int32_t> ctxl((size_t)S, 64);
        std::vector<int32_t> seqused((size_t)S, 0);
        std::vector<int32_t> out_ids((size_t)S, 0);
        std::vector<int32_t> seq_ids((size_t)S, 0);
        std::vector<int32_t> nacc((size_t)S, 1);
        std::vector<int32_t> sidx((size_t)(S * 4), 0);
        const int64_t per_s = T / S;
        for (int64_t s = 0; s < S; ++s) {
            cu[(size_t)(s + 1)] = (int32_t)((s == S - 1) ? T : (s + 1) * per_s);
            const int32_t slen = cu[(size_t)(s + 1)] - cu[(size_t)s];
            seqused[(size_t)s] = 64 + slen;
            out_ids[(size_t)s] = cu[(size_t)(s + 1)] - 1;
            seq_ids[(size_t)s] = (int32_t)s;
            sidx[(size_t)(s * 4)] = (int32_t)s;
        }
        std::vector<RadKVGroupBatch> kvb;
        for (size_t gi = 0; gi < b.kv_groups.size(); ++gi) {
            RadKVGroupBatch kb{};
            kb.group = (rad_kvgroup)(gi + 1);
            kb.slot_mapping = slots.data();
            kb.block_table = bt.data();
            kb.block_table_pitch = pitch;
            kb.seqused = seqused.data();
            kb.state_index = sidx.data();
            kb.state_index_pitch = 4;
            kb.block_size = 16;
            kvb.push_back(kb);
        }
        RadBatch batch{};
        batch.n_tok = T;
        batch.n_seq = S;
        batch.draft_pass = draft_pass;
        batch.phase = (draft_pass == 0 && T >= 64) ? RAD_PHASE_PREFILL : RAD_PHASE_DECODE;
        batch.max_q_len = (int32_t)(T / S);
        batch.max_q_len_prefill = (batch.phase == RAD_PHASE_PREFILL) ? (int32_t)T : 0;
        batch.n_tok_decode = (batch.phase == RAD_PHASE_PREFILL) ? 0 : T;
        batch.n_seq_decode = (batch.phase == RAD_PHASE_PREFILL) ? 0 : S;
        batch.n_out = S;
        batch.out_ids = out_ids.data();
        batch.n_draft_out = n_draft_out;
        batch.draft_out_ids = n_draft_out > 0 ? out_ids.data() : nullptr;
        batch.seq_ids = seq_ids.data();
        batch.token_ids = tok.data();
        batch.positions = pos.data();
        batch.cu_seqlens = cu.data();
        batch.ctx_lens = ctxl.data();
        batch.num_accepted = nacc.data();
        batch.kv = kvb.data();
        batch.n_kv_groups = (int)kvb.size();
        RadCtx c{ &b, &batch };
        c.rank = rank;
        c.world = world;
        c.slot_base = 0;
        nemochonk_ktq::step(&c, &batch);
        assert(c.step_fail.empty());
        return c;
    };

    /* 1. Nano-95B & Flash-422B: probe + declare + step (decode T=4 + prefill T=256, lint_step == 0)
     *    with cub + fp8g128 trunk dense projections (including stacked KtqNtPrep on Nano GDP) and
     *    natural row-sharded cub output.weight at TP1, TP2, and TP4. */
    const std::pair<int, int> tp_cases[] = { { 1, 0 }, { 2, 1 }, { 4, 2 } };
    for (int model_kind = 0; model_kind < 2; ++model_kind) {
        const bool is_flash = (model_kind == 1);
        NanoMetaFixture nfx(8);
        Flash422bMetaFixture ffx;
        auto& kvs = is_flash ? ffx.kvs : nfx.kvs;
        auto& kk  = is_flash ? ffx.kk  : nfx.kk;
        auto& vv  = is_flash ? ffx.vv  : nfx.vv;
        RadModelMeta& meta = is_flash ? ffx.meta : nfx.meta;
        kvs.push_back({ "ktq.act.*", "fp8g128" });
        kvs.push_back({ "ktq.act.output.weight", "f16" });
        kk.clear();
        vv.clear();
        for (const auto& kv : kvs) {
            kk.push_back(kv.first.c_str());
            vv.push_back(kv.second.c_str());
        }
        meta.n_kv = (int)kk.size();
        meta.kv_key = kk.data();
        meta.kv_val = vv.data();

        RadArchProbe pr{};
        assert(nemochonk_ktq::probe(&meta, &pr) == RAD_OK);
        assert(pr.chain_pays == RAD_CHAIN_ALWAYS);

        const int64_t E     = is_flash ? 5632   : 3072;
        const int64_t DFF   = is_flash ? 22528  : 12288;
        const int64_t SFF   = is_flash ? 7168   : 4096;
        const int64_t LAT   = is_flash ? 1536   : 768;
        const int64_t GDPIN = is_flash ? 30720  : 18432;
        const int64_t GDPO  = is_flash ? 2560   : 1536;
        const int64_t QKV   = 8192 + 512;
        const int64_t WQB   = is_flash ? 1024   : 512;
        const int64_t VOCAB = is_flash ? 262144 : 131072;
        /* Exercise stacked 2-plane KtqNtPrep on Nano GDP projections alongside standard 1-plane cub. */
        const int gdp_stacked = is_flash ? 0 : 1;

        for (const auto& tc : tp_cases) {
            const int world = tc.first;
            const int rank  = tc.second;

            RadBuilder b{};
            auto add = [&](const std::string& k, RadEncoding e) { b.encs.push_back({ k, e }); };
            add("token_embd.weight", mk_bf16());
            add("ffn_up.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, DFF, E));
            add("ffn_down.weight", mk_ktqi_enc(72, KTQI_CB_CUB, 0, E, DFF));
            add("ffn_up_shexp.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, SFF, E));
            add("ffn_down_shexp.weight", mk_ktqi_enc(72, KTQI_CB_CUB, 0, E, SFF));
            add("ffn_latent_in.weight", mk_ktqi_enc(88, KTQI_CB_CUB, 0, LAT, E));
            add("ffn_latent_out.weight", mk_ktqi_enc(88, KTQI_CB_CUB, 0, E, LAT));
            add("ffn_gate_inp.weight", mk_bf16());
            add("ffn_up_exps.weight", mk_mxfp4());
            add("ffn_down_exps.weight", mk_mxfp4());
            add("gdp_in.weight", mk_ktqi_enc(80, KTQI_CB_CUB, gdp_stacked, GDPIN, E));
            add("gdp_out.weight", mk_ktqi_enc(80, KTQI_CB_CUB, gdp_stacked, E, GDPO));
            add("attn_qkv.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, QKV, E));
            add("attn_idx_wq_b.weight", mk_ktqi_enc(72, KTQI_CB_CUB, 0, WQB, E));
            add("attn_idx_wkw.weight", mk_bf16());
            add("attn_output.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, E, 8192));
            add("output.weight", mk_ktqi_enc(96, KTQI_CB_CUB, 0, VOCAB, E));

            RadBuildCtx ctx{};
            ctx.world_size = world;
            ctx.rank = rank;
            ctx.max_tok = 512;
            ctx.max_ctx = 65536;
            ctx.max_seqs = 4;
            ctx.max_spec = 0;
            ctx.kv_dtype = RAD_F8E4M3;
            assert(nemochonk_ktq::declare(&b, &meta, &ctx) == RAD_OK);
            const auto& m = *nemochonk_ktq::models[rad_build_slot(&ctx)];

            /* Pure cub trunk allocates zero dead int8 activation planes and row-shards cub lm_head. */
            assert(!m.trunk_i8 && m.g.w_bf16);
            assert(m.act.q8 == 0 && m.act.s8 == 0);
            assert(m.wt_head.is_ktqi && m.wt_head.codebook == KTQI_CB_CUB);
            assert(!m.wt_head.replicated && m.head_rows == VOCAB / world);
            assert(std::strcmp(m.wt_head.act, "f16") == 0);
            assert(m.op_logits_gather == 0);

            for (const auto& o : b.ops) {
                assert(o.op != "silu_mul" && "ungated relu2 FFN must never declare silu_mul");
            }

            int n_gdp = 0, n_sdsa = 0, n_dense = 0, n_moe = 0;
            for (const auto& lay : m.layers) {
                if (lay.bl.mixer == 'M') {
                    ++n_gdp;
                    assert(lay.gdp.in.is_ktqi && lay.gdp.out.is_ktqi);
                    assert(lay.gdp.in.ktq_w.codebook == KTQI_CB_CUB);
                    assert(lay.gdp.out.ktq_w.codebook == KTQI_CB_CUB);
                    assert(std::strcmp(lay.gdp.in.ktq_w.act, "fp8g128") == 0);
                    assert(std::strcmp(lay.gdp.out.ktq_w.act, "fp8g128") == 0);
                    assert(lay.gdp.op_post_i8 == 0 && lay.gdp.q_o.op == 0);
                    if (gdp_stacked) {
                        assert(lay.gdp.in.aq.op_f16 != 0 && lay.gdp.out.aq.op_f16 != 0);
                        assert(lay.gdp.in.nt_prep.op == 0 && lay.gdp.out.nt_prep.op == 0);
                    }
                } else {
                    ++n_sdsa;
                    assert(lay.sdsa.qkv.is_ktqi && lay.sdsa.idx_wq_b.is_ktqi &&
                           lay.sdsa.wo.is_ktqi && lay.sdsa.idx_wkw.bf16);
                    assert(lay.sdsa.qin_quant.op == 0 && lay.sdsa.attn_quant.op == 0);
                    assert(lay.sdsa.op_qnorm_hq == 0 && lay.sdsa.op_attn_oq == 0);
                    if (world > 1) {
                        const int64_t lq = 8192 / world;
                        const std::string rec_nm =
                            "blk." + std::to_string(lay.bl.mix) + ".attn_qkv.weight.record";
                        const std::string svh_nm =
                            "blk." + std::to_string(lay.bl.mix) + ".attn_qkv.weight.svh";
                        const auto* wrec = find_weight(b, rec_nm.c_str());
                        const auto* wsvh = find_weight(b, svh_nm.c_str());
                        assert(wrec != nullptr && wsvh != nullptr);
                        assert(wrec->n_part_spans == 3 && wsvh->n_part_spans == 3);
                        assert(wrec->part_lo[0] == (rank * lq) / 16 &&
                               wrec->part_hi[0] == ((rank + 1) * lq) / 16 &&
                               wrec->part_total[0] == 8192 / 16);
                        assert(wrec->part_lo[1] == 0 && wrec->part_hi[1] == 16 &&
                               wrec->part_total[1] == 16);
                        assert(wrec->part_lo[2] == 0 && wrec->part_hi[2] == 16 &&
                               wrec->part_total[2] == 16);
                        assert(wsvh->part_lo[0] == rank * lq &&
                               wsvh->part_hi[0] == (rank + 1) * lq &&
                               wsvh->part_total[0] == 8192);
                    }
                }
                if (lay.bl.ffn == '-') {
                    ++n_dense;
                    assert(lay.dense.mlp.up.is_ktqi && lay.dense.mlp.down.is_ktqi);
                    assert(lay.dense.mlp.op_act_i8 == 0 && lay.dense.mlp.op_up_relu2_i8g == 0);
                    assert(lay.dense.mlp.sharded == (world > 1));
                    const auto* ao = b.op_of(lay.dense.mlp.act.op);
                    assert(ao != nullptr && ao->op == "relu2_clamped");
                } else if (lay.bl.ffn == 'E') {
                    ++n_moe;
                    assert(lay.moe.fc1.is_ktqi && lay.moe.fc2.is_ktqi);
                    assert(!lay.moe.fc2_sharded);
                    assert(lay.moe.op_lat_gather_ar == 0 && lay.moe.op_pack_ar3840 == 0);
                    assert(lay.moe.shared.up.is_ktqi && lay.moe.shared.down.is_ktqi);
                    assert(lay.moe.shared.sharded == (world > 1));
                    const auto* sao = b.op_of(lay.moe.shared.act.op);
                    assert(sao != nullptr && sao->op == "relu2_clamped");
                }
            }
            assert(n_gdp > 0 && n_sdsa > 0 && n_dense > 0 && n_moe > 0);

            /* Step decode (T=4) and FP8-band prefill (T=256 >= 129) and lint every pass. */
            RadCtx c_dec = step_model_once(b, world, rank, 4, 1, 0, 0);
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c_dec })) == 0);
            RadCtx c_pf = step_model_once(b, world, rank, 256, 1, 0, 0);
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c_pf })) == 0);

            int dec_actq = 0, pf_actq = 0, dec_nt_prep = 0, pf_nt_prep = 0;
            int dec_ktqi_dense = 0, pf_ktqi_dense = 0, dec_relu2 = 0;
            for (const auto& is : c_dec.issues) {
                const auto* ro = b.op_of(is.op);
                assert(ro != nullptr);
                if (ro->op == "ktqi_actq") ++dec_actq;
                if (ro->op == "ktqi_nt_prep") ++dec_nt_prep;
                if (ro->op == "ktqi_dense") {
                    ++dec_ktqi_dense;
                    assert(op_param_s(*ro, "codebook") == "cub");
                }
                if (ro->op == "relu2_clamped") ++dec_relu2;
            }
            for (const auto& is : c_pf.issues) {
                const auto* ro = b.op_of(is.op);
                assert(ro != nullptr);
                if (ro->op == "ktqi_actq") ++pf_actq;
                if (ro->op == "ktqi_nt_prep") ++pf_nt_prep;
                if (ro->op == "ktqi_dense") ++pf_ktqi_dense;
            }
            const int want_pf_actq = (world > 1) ? n_sdsa : 0;
            assert(dec_ktqi_dense > 0 && pf_ktqi_dense == dec_ktqi_dense);
            assert(dec_relu2 == n_dense + n_moe);
            assert(dec_actq == dec_ktqi_dense - 1 && pf_actq == want_pf_actq);
            assert(dec_nt_prep == 0 && pf_nt_prep == 0);
            if (gdp_stacked && world == 1) {
                /* With aq_f16_off=true, stacked cub+fp8g128 falls back to ktqi_nt_prep at T=4. */
                rad::ktq::ktq_test_pins().aq_f16_off = true;
                RadBuilder b_np{};
                b_np.encs = b.encs;
                assert(nemochonk_ktq::declare(&b_np, &meta, &ctx) == RAD_OK);
                const auto& m_np = *nemochonk_ktq::models[rad_build_slot(&ctx)];
                for (const auto& lay : m_np.layers) {
                    if (lay.bl.mixer == 'M')
                        assert(lay.gdp.in.nt_prep.op != 0 && lay.gdp.out.nt_prep.op != 0);
                }
                RadCtx c_np_dec = step_model_once(b_np, world, rank, 4, 1, 0, 0);
                RadCtx c_np_pf  = step_model_once(b_np, world, rank, 256, 1, 0, 0);
                assert(rad_fake::report_lint(rad_fake::lint_step(b_np, { &c_np_dec })) == 0);
                assert(rad_fake::report_lint(rad_fake::lint_step(b_np, { &c_np_pf })) == 0);
                int np_dec = 0, np_pf = 0;
                for (const auto& is : c_np_dec.issues)
                    if (b_np.op_of(is.op)->op == "ktqi_nt_prep") ++np_dec;
                for (const auto& is : c_np_pf.issues)
                    if (b_np.op_of(is.op)->op == "ktqi_nt_prep") ++np_pf;
                assert(np_dec == 2 * n_gdp && np_pf == 0);
                rad::ktq::ktq_test_pins().aq_f16_off = false;
            }
        }
    }

    /* 2. Flash-422B MTP blk.92 with ktqi K2.5 WS2/WS4 routed experts alongside cub+fp8g128 trunk
     *    & MTP dense linears, 12 Ragged-KTQ dead trunk MoE layers, 24 MXFP4 live trunk MoE layers,
     *    and 2-bit MTP draft head + ktqi_rerank over natural sharded cub output.weight (TP2 & TP4). */
    const int dead_layers[12] = { 5, 7, 9, 12, 14, 16, 19, 21, 23, 26, 28, 30 };
    for (const auto& tc : { std::pair<int, int>{ 2, 1 }, std::pair<int, int>{ 4, 2 } }) {
        const int world = tc.first;
        const int rank  = tc.second;

        Flash422bMetaFixture ffx;
        ffx.kvs.push_back({ "ktq.act.*", "fp8g128" });
        ffx.kvs.push_back({ "ktq.act.output.weight", "f16" });
        ffx.kk.clear();
        ffx.vv.clear();
        for (const auto& kv : ffx.kvs) {
            ffx.kk.push_back(kv.first.c_str());
            ffx.vv.push_back(kv.second.c_str());
        }
        ffx.meta.n_kv = (int)ffx.kk.size();
        ffx.meta.kv_key = ffx.kk.data();
        ffx.meta.kv_val = ffx.vv.data();

        RadBuilder b{};
        auto add = [&](const std::string& k, RadEncoding e) { b.encs.push_back({ k, e }); };
        for (int dl : dead_layers) {
            add("blk." + std::to_string(dl) + ".ffn_up_exps.rk.", mk_u32_plain());
            add("blk." + std::to_string(dl) + ".ffn_down_exps.rk.", mk_u32_plain());
            for (int c = 0; c < 8; ++c) {
                b.shapes["blk." + std::to_string(dl) + ".ffn_up_exps.rk." + std::to_string(c)] =
                    { 32, 20, 65536 };
                b.shapes["blk." + std::to_string(dl) + ".ffn_down_exps.rk." + std::to_string(c)] =
                    { 40, 20, 81920 };
            }
        }
        /* MTP blk.92 ktqi K2.5 (m=40, mad) routed experts placed before trunk MXFP4 rules. */
        add("mtp.blk.92.ffn_up_exps.", mk_ktqi_enc(40, KTQI_CB_MAD, 0, 7168, 1536));
        add("mtp.blk.92.ffn_down_exps.", mk_ktqi_enc(40, KTQI_CB_MAD, 0, 1536, 7168));
        add("mtp.eh_proj.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, 5632, 11264));
        add("mtp_linear.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, 5632, 11264));
        {
            RadEncoding id_enc{};
            rad_enc_clear(&id_enc);
            rad_enc_copy_str(id_enc.scheme, "plain");
            rad_enc_add_plane(&id_enc, "codes", RAD_I32, 1, 1);
            add("mtp.draft_head.weight", mk_u2_head());
            add("mtp.draft_vocab.ids", id_enc);
            b.shapes["mtp.draft_head.weight"] = { 131072, 5632 };
            b.shapes["mtp.draft_vocab.ids"] = { 131072 };
        }
        add("token_embd.weight", mk_bf16());
        add("ffn_up.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, 22528, 5632));
        add("ffn_down.weight", mk_ktqi_enc(72, KTQI_CB_CUB, 0, 5632, 22528));
        add("ffn_up_shexp.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, 7168, 5632));
        add("ffn_down_shexp.weight", mk_ktqi_enc(72, KTQI_CB_CUB, 0, 5632, 7168));
        add("ffn_latent_in.weight", mk_ktqi_enc(88, KTQI_CB_CUB, 0, 1536, 5632));
        add("ffn_latent_out.weight", mk_ktqi_enc(88, KTQI_CB_CUB, 0, 5632, 1536));
        add("ffn_gate_inp.weight", mk_bf16());
        add("ffn_up_exps.weight", mk_mxfp4());
        add("ffn_down_exps.weight", mk_mxfp4());
        add("gdp_in.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, 30720, 5632));
        add("gdp_out.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, 5632, 2560));
        add("attn_qkv.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, 8704, 5632));
        add("attn_idx_wq_b.weight", mk_ktqi_enc(72, KTQI_CB_CUB, 0, 1024, 5632));
        add("attn_idx_wkw.weight", mk_bf16());
        add("attn_output.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, 5632, 8192));
        add("output.weight", mk_ktqi_enc(96, KTQI_CB_CUB, 0, 262144, 5632));

        RadBuildCtx ctx{};
        ctx.world_size = world;
        ctx.rank = rank;
        ctx.max_tok = 512;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 4;
        ctx.max_spec = 3;
        ctx.kv_dtype = RAD_F8E4M3;
        assert(nemochonk_ktq::declare(&b, &ffx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[rad_build_slot(&ctx)];

        assert(m.have_mtp && !m.mtp_shortcut_moe);
        assert(m.mtp.eh_lin.is_ktqi && m.mtp.eh_sharded);
        assert(m.mtp_sdsa.qkv.is_ktqi && m.mtp_sdsa.idx_wq_b.is_ktqi && m.mtp_sdsa.wo.is_ktqi);
        assert(m.mtp_moe.fc1.is_ktqi && m.mtp_moe.fc2.is_ktqi);
        assert(m.mtp_moe.shared.up.is_ktqi && m.mtp_moe.shared.down.is_ktqi);
        assert(m.mtp.op_ktqi_rerank != 0);

        /* Verify MTP blk.92 ktqi K2.5 width-sharded WS2 (3584) / WS4 (1792) routed experts. */
        assert(m.mtp_moe.moe.c.expert_ktqi == 1);
        assert(!m.mtp_moe.moe.c.expert_mx && !m.mtp_moe.moe.c.expert_ragged);
        assert(m.mtp_moe.moe.c.n_expert == 512 && m.mtp_moe.moe.c.expert_base == 0);
        assert(m.mtp_moe.moe.c.n_ff_exp == 7168 / world);
        const auto* up_op = b.op_of(m.mtp_moe.moe.op_gu);
        const auto* dn_op = b.op_of(m.mtp_moe.moe.op_dn);
        assert(up_op != nullptr && up_op->op == KTQI_OP_MOE_UP);
        assert(op_param_i(*up_op, "N") == 7168 / world && op_param_i(*up_op, "K") == 1536);
        assert(op_param_i(*up_op, "n_expert") == 512);
        assert(op_param_s(*up_op, "dtype") == "2.5" && op_param_s(*up_op, "codebook") == "mad");
        assert(op_param_s(*up_op, "act") == "relu2");
        assert(dn_op != nullptr && dn_op->op == KTQI_OP_MOE_DN);
        assert(op_param_i(*dn_op, "N") == 1536 && op_param_i(*dn_op, "K") == 7168 / world);
        assert(op_param_i(*dn_op, "n_expert") == 512);
        assert(op_param_s(*dn_op, "dtype") == "2.5" && op_param_s(*dn_op, "codebook") == "mad");

        /* Multi-pass full speculative step lint (trunk + history + draft rounds 2 & 3) for S=1 tail1. */
        {
            RadCtx c0 = step_model_once(b, world, rank, 4, 1, 0, 1);
            RadCtx ch = step_model_once(b, world, rank, 4, 1, -1, 1);
            RadCtx d2 = step_model_once(b, world, rank, 1, 1, 2, 1);
            RadCtx d3 = step_model_once(b, world, rank, 1, 1, 3, 1);
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c0, &ch, &d2, &d3 })) == 0);
            bool saw_mtp_up = false, saw_mtp_dn = false, saw_rerank = false;
            for (const auto& is : d2.issues) {
                const auto* ro = b.op_of(is.op);
                assert(ro != nullptr);
                if (is.op == m.mtp_moe.moe.op_gu) saw_mtp_up = true;
                if (is.op == m.mtp_moe.moe.op_dn) saw_mtp_dn = true;
                if (ro->op == KTQI_OP_RERANK) saw_rerank = true;
            }
            assert(saw_mtp_up && saw_mtp_dn && saw_rerank);
        }
        /* Multi-sequence S=2, T=8 pruned history + draft rounds 2 & 3. */
        {
            RadCtx c0 = step_model_once(b, world, rank, 8, 2, 0, 2);
            RadCtx ch = step_model_once(b, world, rank, 8, 2, -1, 2);
            RadCtx d2 = step_model_once(b, world, rank, 2, 2, 2, 2);
            RadCtx d3 = step_model_once(b, world, rank, 2, 2, 3, 2);
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c0, &ch, &d2, &d3 })) == 0);
        }
        /* Cache-only prefill history chunk (n_draft_out == 0) at T=128. */
        {
            RadCtx c0 = step_model_once(b, world, rank, 128, 1, 0, 0);
            RadCtx ch = step_model_once(b, world, rank, 128, 1, -1, 0);
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c0, &ch })) == 0);
        }
    }

    /* 3. Decoupled MTP WS4 when trunk MoE degrades to EP4 due to pruned per-layer trunk width
     *    (L4 = 1408, not divisible by 4*128=512), testing both mad K2.5 WS4 and cub K4.5 WS4
     *    routed experts on MTP blk.11 (4096 -> 1024 per rank). */
    for (int cb_case = 0; cb_case < 2; ++cb_case) {
        const int exp_cb = (cb_case == 0) ? KTQI_CB_MAD : KTQI_CB_CUB;
        const int exp_m  = (cb_case == 0) ? 40 : 72;
        const char* exp_rate = (cb_case == 0) ? "2.5" : "4.5";
        const char* exp_cb_s = (cb_case == 0) ? "mad" : "cub";

        NanoMetaFixture fx(8);
        fx.kvs.push_back({ "moe.expert_hidden_dim_per_layer.4", "1408" });
        fx.kvs.push_back({ "ktq.act.*", "fp8g128" });
        fx.kk.clear();
        fx.vv.clear();
        for (const auto& kv : fx.kvs) {
            fx.kk.push_back(kv.first.c_str());
            fx.vv.push_back(kv.second.c_str());
        }
        fx.meta.n_kv = (int)fx.kk.size();
        fx.meta.kv_key = fx.kk.data();
        fx.meta.kv_val = fx.vv.data();

        RadBuilder b{};
        b.encs.push_back({ "mtp.blk.11.ffn_up_exps.", mk_ktqi_enc(exp_m, exp_cb, 0, 4096, 768) });
        b.encs.push_back({ "mtp.blk.11.ffn_down_exps.", mk_ktqi_enc(exp_m, exp_cb, 0, 768, 4096) });
        NanoMetaFixture::fill_encs(b, 128, true);

        RadBuildCtx ctx{};
        ctx.world_size = 4;
        ctx.rank = 2;
        ctx.max_tok = 256;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 4;
        ctx.max_spec = 3;
        ctx.kv_dtype = RAD_F8E4M3;
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[rad_build_slot(&ctx)];

        /* Trunk uses EP4 (64 local experts), while MTP blk.11 uses ktqi WS4 (256 experts, w=1024). */
        assert(m.moe_cfg.n_expert == 64);
        assert(!m.mtp_same_wire);
        assert(m.mtp_moe.moe.c.expert_ktqi == 1);
        assert(m.mtp_moe.moe.c.n_expert == 256 && m.mtp_moe.moe.c.expert_base == 0);
        assert(m.mtp_moe.moe.c.n_ff_exp == 1024);
        const auto* up_op = b.op_of(m.mtp_moe.moe.op_gu);
        assert(up_op != nullptr && up_op->op == KTQI_OP_MOE_UP);
        assert(op_param_s(*up_op, "dtype") == exp_rate &&
               op_param_s(*up_op, "codebook") == exp_cb_s);

        RadCtx c0 = step_model_once(b, 4, 2, 4, 1, 0, 1);
        RadCtx ch = step_model_once(b, 4, 2, 4, 1, -1, 1);
        RadCtx d2 = step_model_once(b, 4, 2, 1, 1, 2, 1);
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c0, &ch, &d2 })) == 0);
    }

    std::printf("  -> Issue #508 cub+fp8g128 trunk/MTP linears, sharded cub lm_head (TP1/2/4), and MTP blk.92 ktqi K2.5/cub WS2/WS4 + lint_step OK\n");
}

void test_v2130_kvstream_dflash2_repl_parity_and_host_table() {
    auto step_model_once = [](RadBuilder& b, int world, int rank, int64_t T, int64_t S,
                              int draft_pass, int64_t n_draft_out) {
        std::vector<int32_t> tok((size_t)T, 7), pos((size_t)T), slots((size_t)T);
        for (int64_t i = 0; i < T; ++i) {
            pos[(size_t)i] = (int32_t)(64 + i);
            slots[(size_t)i] = (int32_t)i;
        }
        const int64_t pitch = 256;
        std::vector<int32_t> bt((size_t)(S * pitch), 0);
        std::vector<int32_t> cu((size_t)(S + 1), 0);
        std::vector<int32_t> ctxl((size_t)S, 64);
        std::vector<int32_t> seqused((size_t)S, 0);
        std::vector<int32_t> out_ids((size_t)S, 0);
        std::vector<int32_t> seq_ids((size_t)S, 0);
        std::vector<int32_t> nacc((size_t)S, 1);
        std::vector<int32_t> sidx((size_t)(S * 4), 0);
        const int64_t per_s = T / S;
        for (int64_t s = 0; s < S; ++s) {
            cu[(size_t)(s + 1)] = (int32_t)((s == S - 1) ? T : (s + 1) * per_s);
            const int32_t slen = cu[(size_t)(s + 1)] - cu[(size_t)s];
            seqused[(size_t)s] = 64 + slen;
            out_ids[(size_t)s] = cu[(size_t)(s + 1)] - 1;
            seq_ids[(size_t)s] = (int32_t)s;
            sidx[(size_t)(s * 4)] = (int32_t)s;
        }
        std::vector<RadKVGroupBatch> kvb;
        for (size_t gi = 0; gi < b.kv_groups.size(); ++gi) {
            RadKVGroupBatch kb{};
            kb.group = (rad_kvgroup)(gi + 1);
            kb.slot_mapping = slots.data();
            kb.block_table = bt.data();
            kb.block_table_pitch = pitch;
            kb.seqused = seqused.data();
            kb.state_index = sidx.data();
            kb.state_index_pitch = 4;
            kb.block_size = 16;
            kvb.push_back(kb);
        }
        RadBatch batch{};
        batch.n_tok = T;
        batch.n_seq = S;
        batch.draft_pass = draft_pass;
        batch.phase = (draft_pass == 0 && T >= 64) ? RAD_PHASE_PREFILL : RAD_PHASE_DECODE;
        batch.max_q_len = (int32_t)(T / S);
        batch.max_q_len_prefill = (batch.phase == RAD_PHASE_PREFILL) ? (int32_t)T : 0;
        batch.n_tok_decode = (batch.phase == RAD_PHASE_PREFILL) ? 0 : T;
        batch.n_seq_decode = (batch.phase == RAD_PHASE_PREFILL) ? 0 : S;
        batch.n_out = S;
        batch.out_ids = out_ids.data();
        batch.n_draft_out = n_draft_out;
        batch.draft_out_ids = n_draft_out > 0 ? out_ids.data() : nullptr;
        batch.seq_ids = seq_ids.data();
        batch.token_ids = tok.data();
        batch.positions = pos.data();
        batch.cu_seqlens = cu.data();
        batch.ctx_lens = ctxl.data();
        batch.num_accepted = nacc.data();
        batch.kv = kvb.data();
        batch.n_kv_groups = (int)kvb.size();
        RadCtx c{ &b, &batch };
        c.rank = rank;
        c.world = world;
        c.slot_base = 0;
        nemochonk_ktq::step(&c, &batch);
        assert(c.step_fail.empty());
        return c;
    };
    unsetenv("RADIANCE_DF2_REPL");
    unsetenv("RADIANCE_NEMO_TBO");
    unsetenv("RADIANCE_KTQ_EBLOCK_PLACEMENT");

    /* 1. SDSA core KV streaming (v2.13.0 parity: core_bs=1, kv_store_streamed, kv_resolve,
     *    covered-ring skip, staged prefill kv_stage_layer/kv_stage_next, MTP history + can_run_tbo=0). */
    for (uint32_t kv_dt : { (uint32_t)RAD_F8E4M3, (uint32_t)RAD_BF16 }) {
        NanoMetaFixture fx(2);
        RadBuilder b{};
        NanoMetaFixture::fill_encs(b, 128, true);
        RadBuildCtx ctx{};
        ctx.world_size = 2;
        ctx.rank = 0;
        ctx.max_tok = 512;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 4;
        ctx.max_spec = 3;
        ctx.kv_dtype = kv_dt;
        ctx.kv_resident_blocks = 16;
        ctx.kv_stream_ok = 1;
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(m.layers[2].sdsa.core_bs == 1);
        assert(m.layers[2].sdsa.op_kv_store_stream != 0);
        assert(m.layers[2].sdsa.op_resolve != 0);
        assert(m.layers[2].sdsa.op_dense_prep == 0);
        assert(m.layers[2].sdsa.op_sparse_prep == 0);
        assert(op_param_i(*b.op_of(m.layers[2].sdsa.op_kv_store), "block_size") == 1);
        assert(op_param_i(*b.op_of(m.layers[2].sdsa.op_kv_store_stream), "block_size") == 1);
        assert(m.mtp_sdsa.core_bs == 1);
        assert(m.mtp_sdsa.op_kv_store_stream != 0 && m.mtp_sdsa.op_resolve != 0);

        uint8_t dummy_host[4096]{};
        int32_t dummy_res[4096]{}, dummy_sb[64]{}, dummy_ss[128]{}, dummy_ctl[16]{};
        RadKVStream core_st{};
        core_st.host = dummy_host;
        core_st.res = dummy_res;
        core_st.slot_block = dummy_sb;
        core_st.slot_state = dummy_ss;
        core_st.ctl = dummy_ctl;
        core_st.block_bytes = 1024;
        core_st.host_layer_stride = 256 * 1024;
        core_st.slots = 16;
        core_st.host_bytes = 8 * core_st.host_layer_stride;
        core_st.covered = 0;

        auto run_stream = [&](int64_t T, int64_t S, int draft_pass, int64_t n_draft_out,
                              int64_t pitch_ib, bool stage_on, bool covered,
                              bool poison_ib_stream = false) {
            core_st.covered = covered ? 1 : 0;
            std::vector<int32_t> tok((size_t)T, 7), pos((size_t)T), slots((size_t)T);
            for (int64_t i = 0; i < T; ++i) { pos[(size_t)i] = (int32_t)(64 + i); slots[(size_t)i] = (int32_t)i; }
            std::vector<int32_t> bt_ib((size_t)(S * pitch_ib), 0);
            std::vector<int32_t> bt_cb((size_t)(S * pitch_ib * 16), 0);
            std::vector<int32_t> cu((size_t)(S + 1), 0), ctxl((size_t)S, 64), seqused((size_t)S, 0);
            std::vector<int32_t> out_ids((size_t)S, 0), seq_ids((size_t)S, 0), nacc((size_t)S, 1);
            std::vector<int32_t> sidx((size_t)(S * 4), 0);
            const int64_t per_s = T / S;
            for (int64_t s = 0; s < S; ++s) {
                cu[(size_t)(s + 1)] = (int32_t)((s == S - 1) ? T : (s + 1) * per_s);
                const int32_t slen = cu[(size_t)(s + 1)] - cu[(size_t)s];
                seqused[(size_t)s] = 64 + slen;
                out_ids[(size_t)s] = cu[(size_t)(s + 1)] - 1;
                seq_ids[(size_t)s] = (int32_t)s;
                sidx[(size_t)(s * 4)] = (int32_t)s;
            }
            std::vector<RadKVGroupBatch> kvb;
            for (size_t gi = 0; gi < b.kv_groups.size(); ++gi) {
                const rad_kvgroup grp = (rad_kvgroup)(gi + 1);
                const bool is_core = (grp == m.sdsa_caches.core || grp == m.mtp_caches.core);
                const bool is_idx  = (grp == m.sdsa_caches.index);
                RadKVGroupBatch kb{};
                kb.group = grp;
                kb.slot_mapping = slots.data();
                kb.block_table = is_core ? bt_cb.data() : bt_ib.data();
                kb.block_table_pitch = is_core ? (pitch_ib * 16) : pitch_ib;
                kb.seqused = seqused.data();
                kb.state_index = sidx.data();
                kb.state_index_pitch = 4;
                kb.block_size = is_core ? 1 : 16;
                kb.stream = is_core ? &core_st : (poison_ib_stream && is_idx ? &core_st : nullptr);
                kvb.push_back(kb);
            }
            RadBatch batch{};
            batch.n_tok = T; batch.n_seq = S; batch.draft_pass = draft_pass;
            batch.phase = (draft_pass == 0 && T >= 64) ? RAD_PHASE_PREFILL : RAD_PHASE_DECODE;
            batch.max_q_len = (int32_t)(T / S);
            batch.max_q_len_prefill = (batch.phase == RAD_PHASE_PREFILL) ? (int32_t)T : 0;
            batch.n_tok_decode = (batch.phase == RAD_PHASE_PREFILL) ? 0 : T;
            batch.n_seq_decode = (batch.phase == RAD_PHASE_PREFILL) ? 0 : S;
            batch.n_out = S; batch.out_ids = out_ids.data();
            batch.n_draft_out = n_draft_out;
            batch.draft_out_ids = n_draft_out > 0 ? out_ids.data() : nullptr;
            batch.seq_ids = seq_ids.data(); batch.token_ids = tok.data();
            batch.positions = pos.data(); batch.cu_seqlens = cu.data();
            batch.ctx_lens = ctxl.data(); batch.num_accepted = nacc.data();
            batch.kv = kvb.data(); batch.n_kv_groups = (int)kvb.size();
            RadCtx c{ &b, &batch };
            c.rank = 0; c.world = 2; c.stage_on = stage_on;
            nemochonk_ktq::step(&c, &batch);
            if (!poison_ib_stream) assert(c.step_fail.empty());
            return c;
        };

        /* 1a. Non-covered sparse decode + MTP history + draft rounds 2..3 -> lint_step == 0. */
        {
            RadCtx c0 = run_stream(4, 1, 0, 1, 256, false, false);
            RadCtx ch = run_stream(4, 1, -1, 1, 256, false, false);
            RadCtx d2 = run_stream(1, 1, 2, 1, 256, false, false);
            RadCtx d3 = run_stream(1, 1, 3, 1, 256, false, false);
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c0, &ch, &d2, &d3 })) == 0);
            int n_st = 0, n_res = 0, n_kv = 0, n_dp = 0, n_sp = 0;
            for (const auto& is : c0.issues) {
                const std::string& on = b.op_of(is.op)->op;
                if (on == "kv_store_streamed") ++n_st;
                if (on == "kv_resolve") ++n_res;
                if (on == "kv_store" || on == "kv_store_fp8ds") ++n_kv;
                if (on == "sdsa_dense_prep") ++n_dp;
                if (on == "sdsa_sparse_prep") ++n_sp;
            }
            assert(n_st == 1 && n_res == 1 && n_kv == 0 && n_dp == 0 && n_sp == 0);
        }

        /* 1b. Covered decode skips kv_resolve while still writing host mirror via kv_store_streamed. */
        {
            RadCtx cc = run_stream(4, 1, 0, 1, 256, false, true);
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &cc })) == 0);
            int n_st = 0, n_res = 0;
            for (const auto& is : cc.issues) {
                const std::string& on = b.op_of(is.op)->op;
                if (on == "kv_store_streamed") ++n_st;
                if (on == "kv_resolve") ++n_res;
            }
            assert(n_st == 1 && n_res == 0);
        }

        /* 1c. Staged prefill stages before store and hands off after attn with zero kv_resolve. */
        {
            RadCtx cp = run_stream(128, 1, 0, 1, 256, true, false);
            RadCtx ch = run_stream(128, 1, -1, 0, 256, true, false);
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &cp, &ch })) == 0);
            assert(cp.stages.size() == 1 && cp.stages_next.size() == 1);
            int n_st = 0, n_kv = 0, n_res = 0;
            for (const auto& is : cp.issues) {
                const std::string& on = b.op_of(is.op)->op;
                if (on == "kv_store_streamed") ++n_st;
                if (on == "kv_store" || on == "kv_store_fp8ds") ++n_kv;
                if (on == "kv_resolve") ++n_res;
            }
            assert(n_st == 1 && n_kv == 1 && n_res == 0);
        }

        /* 1d. Multi-sequence pruned history with streaming core cache -> lint_step == 0. */
        {
            RadCtx c0 = run_stream(8, 2, 0, 2, 256, false, false);
            RadCtx ch = run_stream(8, 2, -1, 2, 256, false, false);
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c0, &ch })) == 0);
            int ch_res = 0;
            for (const auto& is : ch.issues)
                if (b.op_of(is.op)->op == "kv_resolve") ++ch_res;
            assert(ch_res == 1);
        }

        /* 1e. Streamed indexer cache must still fail closed. */
        {
            RadCtx bad = run_stream(4, 1, 0, 1, 256, false, false, true);
            assert(!bad.step_fail.empty());
        }
    }

    /* 2. TBO must refuse a streamed core KV group (can_run_tbo == false). */
    {
        setenv("RADIANCE_NEMO_TBO", "1", 1);
        NanoMetaFixture fx(2);
        RadBuilder b{};
        NanoMetaFixture::fill_encs(b, 128, true);
        RadBuildCtx ctx{};
        ctx.world_size = 2; ctx.rank = 0; ctx.max_tok = 4096; ctx.max_ctx = 65536;
        ctx.max_seqs = 4; ctx.max_spec = 0; ctx.kv_dtype = RAD_F8E4M3;
        ctx.kv_resident_blocks = 16; ctx.kv_stream_ok = 1;
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(m.tbo_enabled);
        RadKVStream dummy{};
        RadKVGroupBatch kvb[2]{};
        kvb[0].group = m.sdsa_caches.core; kvb[0].stream = &dummy;
        kvb[1].group = m.sdsa_caches.index;
        int32_t pos[4096]{}, cu[2]{ 0, 4096 }, ctxl[1]{ 64 };
        RadBatch batch{};
        batch.n_tok = 4096; batch.n_seq = 1; batch.phase = RAD_PHASE_PREFILL;
        batch.positions = pos; batch.cu_seqlens = cu; batch.ctx_lens = ctxl;
        batch.kv = kvb; batch.n_kv_groups = 2;
        assert(!can_run_tbo(m, &batch));
        unsetenv("RADIANCE_NEMO_TBO");
    }

    /* 3. DFlash2 repl_layers default ON on TP2 and RADIANCE_DF2_REPL=0 opt-out. */
    {
        NanoMetaFixture fx(2);
        fx.kvs.push_back({ "draft.architectures", "DFlash2DraftModel" });
        fx.kvs.push_back({ "draft.num_hidden_layers", "2" });
        fx.kvs.push_back({ "draft.hidden_size", "3072" });
        fx.kvs.push_back({ "draft.intermediate_size", "6144" });
        fx.kvs.push_back({ "draft.num_attention_heads", "16" });
        fx.kvs.push_back({ "draft.num_key_value_heads", "4" });
        fx.kvs.push_back({ "draft.head_dim", "128" });
        fx.kvs.push_back({ "draft.rms_norm_eps", "1e-5" });
        fx.kvs.push_back({ "draft.rope_theta", "1000000" });
        fx.kvs.push_back({ "draft.is_causal", "0" });
        fx.kvs.push_back({ "draft.use_sliding_window", "1" });
        fx.kvs.push_back({ "draft.sliding_window", "2048" });
        fx.kvs.push_back({ "draft.dflash_config.block_size", "16" });
        fx.kvs.push_back({ "draft.dflash_config.conv_kernel_size", "2" });
        fx.kvs.push_back({ "draft.dflash_config.conv_group_size", "16" });
        fx.kvs.push_back({ "draft.dflash_config.target_layer_ids", "0 2 5" });
        fx.kvs.push_back({ "draft.dflash_config.selector_rank", "256" });
        fx.kvs.push_back({ "draft.dflash_config.selector_top_k", "16" });
        fx.kvs.push_back({ "draft.dflash_config.mask_token_id", "131071" });
        fx.kk.clear(); fx.vv.clear();
        for (const auto& kv : fx.kvs) { fx.kk.push_back(kv.first.c_str()); fx.vv.push_back(kv.second.c_str()); }
        fx.meta.n_kv = (int)fx.kk.size();
        fx.meta.kv_key = fx.kk.data();
        fx.meta.kv_val = fx.vv.data();

        auto make_df_builder = []() {
            RadBuilder b{};
            b.encs.push_back({ "dflash.fc.weight", mk_iq8r(128) });
            b.encs.push_back({ "dflash.draft_head.weight", mk_u2_head() });
            for (int l = 0; l < 2; ++l) {
                b.encs.push_back({ "dflash.blk." + std::to_string(l) + ".attn_q.weight", mk_iq8r(128) });
                b.encs.push_back({ "dflash.blk." + std::to_string(l) + ".attn_k.weight", mk_iq8r(128) });
                b.encs.push_back({ "dflash.blk." + std::to_string(l) + ".attn_v.weight", mk_iq8r(128) });
                b.encs.push_back({ "dflash.blk." + std::to_string(l) + ".attn_output.weight", mk_iq8r(128) });
                b.encs.push_back({ "dflash.blk." + std::to_string(l) + ".ffn_gate_up.weight", mk_iq8r(128) });
                b.encs.push_back({ "dflash.blk." + std::to_string(l) + ".ffn_down.weight", mk_iq8r(128) });
            }
            NanoMetaFixture::fill_encs(b, 128, false);
            return b;
        };

        RadBuildCtx ctx{};
        ctx.world_size = 2; ctx.rank = 0; ctx.max_tok = 256;
        ctx.max_ctx = 65536; ctx.max_seqs = 4; ctx.max_spec = 7; ctx.kv_dtype = RAD_F8E4M3;

        unsetenv("RADIANCE_DF2_REPL");
        {
            RadBuilder b = make_df_builder();
            assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
            const auto& m = *nemochonk_ktq::models[0];
            assert(m.have_df && m.df.cfg.repl_layers == 1);
            assert(m.df.op_ar == 0);
            assert(b.kv_groups[(size_t)m.kv_draft - 1].replicated);
        }
        setenv("RADIANCE_DF2_REPL", "0", 1);
        {
            RadBuilder b = make_df_builder();
            assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
            const auto& m = *nemochonk_ktq::models[0];
            assert(m.have_df && m.df.cfg.repl_layers == 0);
            assert(m.df.op_ar != 0);
        }
        unsetenv("RADIANCE_DF2_REPL");
    }

    /* 4. P1 v2.13.0 parity: dsa.n_heads=64, gdp.decay.lower_bound > 0.0, mtp.shortcut_moe,
     *    rad_kv_cache_dtype, and ctx.calib_dir RAD_DRAFT_HISTORY MTP calibration. */
    {
        /* 4a. dsa.n_heads = 64 accepted, OOT idx_heads<=32 fusions skipped cleanly, lint_step == 0. */
        NanoMetaFixture fx(1);
        for (auto& kv : fx.kvs)
            if (kv.first == "dsa.n_heads") kv.second = "64";
        fx.kvs.push_back({ "dsa.fp8_kv_cache", "1" });
        fx.kk.clear(); fx.vv.clear();
        for (const auto& kv : fx.kvs) { fx.kk.push_back(kv.first.c_str()); fx.vv.push_back(kv.second.c_str()); }
        fx.meta.n_kv = (int)fx.kk.size();
        fx.meta.kv_key = fx.kk.data();
        fx.meta.kv_val = fx.vv.data();

        RadBuilder b{};
        NanoMetaFixture::fill_encs(b, 128, false);
        RadBuildCtx ctx{};
        ctx.world_size = 1; ctx.rank = 0; ctx.max_tok = 256;
        ctx.max_ctx = 65536; ctx.max_seqs = 4; ctx.max_spec = 0;
        ctx.kv_dtype = 0; /* defaults via rad_kv_cache_dtype(ctx, RAD_BF16) */
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(m.sdsa_cfg.idx_heads == 64 && !m.sdsa_cfg.fp8_kv);
        assert(m.layers[2].sdsa.op_idx_k_store == 0 && m.layers[2].sdsa.op_sparse_prep == 0);
        {
            RadCtx c0 = step_model_once(b, 1, 0, 4, 1, 0, 0);
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c0 })) == 0);
        }

        RadBuilder bi4{};
        NanoMetaFixture::fill_encs(bi4, 128, false);
        ctx.kv_dtype = RAD_I4R;
        assert(nemochonk_ktq::declare(&bi4, &fx.meta, &ctx) == RAD_E_UNSUPPORTED);
    }
    {
        /* 4b. gdp.decay.lower_bound == 0.0 accepted, > 0.0 refused, invalid mtp.shortcut_moe refused. */
        NanoMetaFixture fx(0);
        fx.kvs.push_back({ "gdp.decay.lower_bound", "0.0" });
        auto refresh_fx = [](NanoMetaFixture& f) {
            f.kk.clear(); f.vv.clear();
            for (const auto& kv : f.kvs) { f.kk.push_back(kv.first.c_str()); f.vv.push_back(kv.second.c_str()); }
            f.meta.n_kv = (int)f.kk.size();
            f.meta.kv_key = f.kk.data();
            f.meta.kv_val = f.vv.data();
        };
        refresh_fx(fx);
        RadBuildCtx ctx{};
        ctx.world_size = 1; ctx.rank = 0; ctx.max_tok = 256;
        ctx.max_ctx = 4096; ctx.max_seqs = 2; ctx.max_spec = 0; ctx.kv_dtype = RAD_BF16;
        {
            RadBuilder b0{};
            NanoMetaFixture::fill_encs(b0, 128, false);
            assert(nemochonk_ktq::declare(&b0, &fx.meta, &ctx) == RAD_OK);
        }
        for (auto& kv : fx.kvs)
            if (kv.first == "gdp.decay.lower_bound") kv.second = "0.1";
        refresh_fx(fx);
        RadBuilder b{};
        NanoMetaFixture::fill_encs(b, 128, false);
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_E_UNSUPPORTED);

        NanoMetaFixture fx_sm(2);
        for (auto& kv : fx_sm.kvs)
            if (kv.first == "mtp.shortcut_moe") kv.second = "maybe";
        refresh_fx(fx_sm);
        RadBuilder bsm{};
        NanoMetaFixture::fill_encs(bsm, 128, true);
        ctx.max_spec = 3;
        assert(nemochonk_ktq::declare(&bsm, &fx_sm.meta, &ctx) == RAD_E_UNSUPPORTED);
    }
    {
        /* 4c. ctx.calib_dir + max_spec=0 enters RAD_DRAFT_HISTORY MTP calibration mode cleanly. */
        NanoMetaFixture fx(2);
        RadBuilder bprobe{};
        NanoMetaFixture::fill_encs(bprobe, 128, true);
        RadBuildCtx ctx{};
        ctx.world_size = 2; ctx.rank = 0; ctx.max_tok = 256;
        ctx.max_ctx = 4096; ctx.max_seqs = 2; ctx.max_spec = 0; ctx.kv_dtype = RAD_F8E4M3;
        ctx.calib_dir = "/tmp/calib_out";
        ctx.calib_tokens = 128;
        ctx.shape_probe = 1;
        assert(nemochonk_ktq::declare(&bprobe, &fx.meta, &ctx) == RAD_E_UNSUPPORTED);

        ctx.shape_probe = 0;
        RadBuilder b{};
        NanoMetaFixture::fill_encs(b, 128, true);
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(m.mtp_calib && m.have_mtp && m.mtp.w.calib);
        assert(b.drafter.kind == RAD_DRAFT_HISTORY && b.drafter.depth == 0);
        assert(m.mtp.op_head == 0 && m.mtp.op_resid_sel == 0 && m.mtp.op_sel_x == 0);
        {
            RadCtx c0 = step_model_once(b, 2, 0, 4, 1, 0, 0);
            RadCtx ch = step_model_once(b, 2, 0, 4, 1, -1, 0);
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c0, &ch })) == 0);
        }
    }

    /* 5. KtqHostTable (ktq_hpack) on token_embd.weight across trunk and MTP (TP2, lint_step == 0). */
    {
        RadEncoding hp{};
        assert(ktq_hpack_encoding_make(131072, 3072, KTQ_HPACK_I8, RAD_BF16, 0, 131072 * 3072, &hp) == RAD_OK);
        NanoMetaFixture fx(2);
        RadBuilder b{};
        b.encs.push_back({ "token_embd.weight", hp });
        NanoMetaFixture::fill_encs(b, 128, true);
        RadBuildCtx ctx{};
        ctx.world_size = 2; ctx.rank = 0; ctx.max_tok = 256;
        ctx.max_ctx = 4096; ctx.max_seqs = 2; ctx.max_spec = 3; ctx.kv_dtype = RAD_F8E4M3;
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(m.tok_host.active() && m.tok_host.is_packed());
        assert(b.op_of(m.embed)->op == "embed_lookup_packed");
        assert(m.embed_copy != 0 && m.embed_ar == 0);
        assert(m.mtp.w.tok_host.active() && b.op_of(m.mtp.op_embed)->op == "embed_lookup_packed");
        assert(m.mtp.op_embed_copy != 0 && m.mtp.op_embed_ar == 0 && m.mtp.op_eh_ar_fused == 0);
        {
            RadCtx c0 = step_model_once(b, 2, 0, 4, 1, 0, 1);
            RadCtx ch = step_model_once(b, 2, 0, 4, 1, -1, 1);
            RadCtx d2 = step_model_once(b, 2, 0, 1, 1, 2, 1);
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c0, &ch, &d2 })) == 0);
        }
    }

    std::printf("  -> v2.13.0 KV streaming, DFlash2 repl_layers, parity guards, MTP calib, and KtqHostTable OK\n");
}


void test_issue561_tp_sdsa_i8g128_and_cub_moe() {
    auto mk_ktqi_enc = [](int m, int cb, int stacked, int64_t rows, int64_t cols) {
        RadEncoding e{};
        assert(ktqi_encoding_make(m, cb, stacked, rows, cols, &e) == RAD_OK);
        return e;
    };
    auto step_model_once = [](RadBuilder& b, int world, int rank, int64_t T, int64_t S,
                              int draft_pass, int64_t n_draft_out) {
        std::vector<int32_t> tok((size_t)T, 7), pos((size_t)T), slots((size_t)T);
        for (int64_t i = 0; i < T; ++i) {
            pos[(size_t)i] = (int32_t)(64 + i);
            slots[(size_t)i] = (int32_t)i;
        }
        const int64_t pitch = 256;
        std::vector<int32_t> bt((size_t)(S * pitch), 0);
        std::vector<int32_t> cu((size_t)(S + 1), 0);
        std::vector<int32_t> ctxl((size_t)S, 64);
        std::vector<int32_t> seqused((size_t)S, 0);
        std::vector<int32_t> out_ids((size_t)S, 0);
        std::vector<int32_t> seq_ids((size_t)S, 0);
        std::vector<int32_t> nacc((size_t)S, 1);
        std::vector<int32_t> sidx((size_t)(S * 4), 0);
        const int64_t per_s = T / S;
        for (int64_t s = 0; s < S; ++s) {
            cu[(size_t)(s + 1)] = (int32_t)((s == S - 1) ? T : (s + 1) * per_s);
            const int32_t slen = cu[(size_t)(s + 1)] - cu[(size_t)s];
            seqused[(size_t)s] = 64 + slen;
            out_ids[(size_t)s] = cu[(size_t)(s + 1)] - 1;
            seq_ids[(size_t)s] = (int32_t)s;
            sidx[(size_t)(s * 4)] = (int32_t)s;
        }
        std::vector<RadKVGroupBatch> kvb;
        for (size_t gi = 0; gi < b.kv_groups.size(); ++gi) {
            RadKVGroupBatch kb{};
            kb.group = (rad_kvgroup)(gi + 1);
            kb.slot_mapping = slots.data();
            kb.block_table = bt.data();
            kb.block_table_pitch = pitch;
            kb.seqused = seqused.data();
            kb.state_index = sidx.data();
            kb.state_index_pitch = 4;
            kb.block_size = 16;
            kvb.push_back(kb);
        }
        RadBatch batch{};
        batch.n_tok = T;
        batch.n_seq = S;
        batch.draft_pass = draft_pass;
        batch.phase = (draft_pass == 0 && T >= 64) ? RAD_PHASE_PREFILL : RAD_PHASE_DECODE;
        batch.max_q_len = (int32_t)(T / S);
        batch.max_q_len_prefill = (batch.phase == RAD_PHASE_PREFILL) ? (int32_t)T : 0;
        batch.n_tok_decode = (batch.phase == RAD_PHASE_PREFILL) ? 0 : T;
        batch.n_seq_decode = (batch.phase == RAD_PHASE_PREFILL) ? 0 : S;
        batch.n_out = S;
        batch.out_ids = out_ids.data();
        batch.n_draft_out = n_draft_out;
        batch.draft_out_ids = n_draft_out > 0 ? out_ids.data() : nullptr;
        batch.seq_ids = seq_ids.data();
        batch.token_ids = tok.data();
        batch.positions = pos.data();
        batch.cu_seqlens = cu.data();
        batch.ctx_lens = ctxl.data();
        batch.num_accepted = nacc.data();
        batch.kv = kvb.data();
        batch.n_kv_groups = (int)kvb.size();
        RadCtx c{ &b, &batch };
        c.rank = rank;
        c.world = world;
        c.slot_base = 0;
        nemochonk_ktq::step(&c, &batch);
        assert(c.step_fail.empty());
        return c;
    };

    for (int world : { 2, 4 }) {
        /* 1. RADIANCE_KTQ_PREFILL=i8g128 env override + cub trunk + cub trunk/MTP MoE at TP2 & TP4 */
        setenv("RADIANCE_KTQ_PREFILL", "i8g128", 1);
        NanoMetaFixture fx(8);
        fx.kvs.push_back({ "ktq.act.output.weight", "f16" });
        fx.kk.clear();
        fx.vv.clear();
        for (const auto& kv : fx.kvs) {
            fx.kk.push_back(kv.first.c_str());
            fx.vv.push_back(kv.second.c_str());
        }
        fx.meta.n_kv = (int)fx.kk.size();
        fx.meta.kv_key = fx.kk.data();
        fx.meta.kv_val = fx.vv.data();

        RadBuilder b{};
        b.encs.push_back({ "token_embd.weight", mk_bf16() });
        b.encs.push_back({ "mtp.eh_proj.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, 3072, 6144) });
        b.encs.push_back({ "mtp_linear.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, 3072, 6144) });
        b.encs.push_back({ "ffn_up.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, 12288, 3072) });
        b.encs.push_back({ "ffn_down.weight", mk_ktqi_enc(72, KTQI_CB_CUB, 0, 3072, 12288) });
        b.encs.push_back({ "ffn_up_shexp.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, 4096, 3072) });
        b.encs.push_back({ "ffn_down_shexp.weight", mk_ktqi_enc(72, KTQI_CB_CUB, 0, 3072, 4096) });
        b.encs.push_back({ "ffn_latent_in.weight", mk_ktqi_enc(88, KTQI_CB_CUB, 0, 768, 3072) });
        b.encs.push_back({ "ffn_latent_out.weight", mk_ktqi_enc(88, KTQI_CB_CUB, 0, 3072, 768) });
        b.encs.push_back({ "ffn_gate_inp.weight", mk_bf16() });
        b.encs.push_back({ "ffn_up_exps.", mk_ktqi_enc(72, KTQI_CB_CUB, 0, 4096, 768) });
        b.encs.push_back({ "ffn_down_exps.", mk_ktqi_enc(72, KTQI_CB_CUB, 0, 768, 4096) });
        b.encs.push_back({ "gdp_in.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, 18432, 3072) });
        b.encs.push_back({ "gdp_out.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, 3072, 1536) });
        b.encs.push_back({ "attn_qkv.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, 8704, 3072) });
        b.encs.push_back({ "attn_idx_wq_b.weight", mk_ktqi_enc(72, KTQI_CB_CUB, 0, 512, 3072) });
        b.encs.push_back({ "attn_idx_wkw.weight", mk_bf16() });
        b.encs.push_back({ "attn_output.weight", mk_ktqi_enc(80, KTQI_CB_CUB, 0, 3072, 8192) });
        b.encs.push_back({ "output.weight", mk_ktqi_enc(96, KTQI_CB_CUB, 0, 131072, 3072) });

        RadBuildCtx ctx{};
        ctx.world_size = world;
        ctx.rank = world - 1;
        ctx.max_tok = 512;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 4;
        ctx.max_spec = 3;
        ctx.kv_dtype = RAD_F8E4M3;
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");

        const auto& m = *nemochonk_ktq::models[rad_build_slot(&ctx)];
        int saw_sdsa = 0, saw_moe = 0;
        for (const auto& lay : m.layers) {
            if (lay.bl.mixer == '*') {
                ++saw_sdsa;
                assert(lay.sdsa.qkv.is_ktqi);
                assert(lay.sdsa.qkv.ktq_w.codebook == KTQI_CB_CUB);
                /* Issue #561: TP>1 uneven-parts cub SDSA attn_qkv must preserve i8g128! */
                assert(std::strcmp(lay.sdsa.qkv.ktq_w.act, "i8g128") == 0);
                assert(std::strcmp(lay.sdsa.idx_wq_b.ktq_w.act, "i8g128") == 0);
                assert(std::strcmp(lay.sdsa.wo.ktq_w.act, "i8g128") == 0);
            }
            if (lay.bl.ffn == 'E') {
                ++saw_moe;
                assert(lay.moe.moe.c.expert_ktqi == 1);
                const auto* up_op = b.op_of(lay.moe.moe.op_gu);
                assert(up_op != nullptr && up_op->op == KTQI_OP_MOE_UP);
                assert(op_param_s(*up_op, "codebook") == "cub" &&
                       op_param_s(*up_op, "dtype") == "4.5");
            }
        }
        assert(saw_sdsa > 0 && saw_moe > 0);
        assert(m.have_mtp && std::strcmp(m.mtp_sdsa.qkv.ktq_w.act, "i8g128") == 0);

        RadCtx c_dec = step_model_once(b, world, world - 1, 4, 1, 0, 0);
        RadCtx c_pf  = step_model_once(b, world, world - 1, 256, 1, 0, 0);
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c_dec })) == 0);
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c_pf })) == 0);

        /* 2. Non-two-pass grid-only a8g128 on cub SDSA attn_qkv still resets cleanly to f16 */
        NanoMetaFixture fx_a8(8);
        fx_a8.kvs.push_back({ "ktq.act.*", "a8g128" });
        fx_a8.kk.clear();
        fx_a8.vv.clear();
        for (const auto& kv : fx_a8.kvs) {
            fx_a8.kk.push_back(kv.first.c_str());
            fx_a8.vv.push_back(kv.second.c_str());
        }
        fx_a8.meta.n_kv = (int)fx_a8.kk.size();
        fx_a8.meta.kv_key = fx_a8.kk.data();
        fx_a8.meta.kv_val = fx_a8.vv.data();
        RadBuilder b_a8{};
        b_a8.encs = b.encs;
        assert(nemochonk_ktq::declare(&b_a8, &fx_a8.meta, &ctx) == RAD_OK);
        const auto& m_a8 = *nemochonk_ktq::models[rad_build_slot(&ctx)];
        for (const auto& lay : m_a8.layers) {
            if (lay.bl.mixer == '*') {
                assert(std::strcmp(lay.sdsa.qkv.ktq_w.act, "f16") == 0);
            }
        }
    }
    std::printf("  -> Issue #561 TP2/TP4 cub SDSA attn_qkv preserves i8g128 + cub trunk/MTP MoE + lint_step OK\n");
}

/* HEPH experts (heph_moe_bank.h) on the MXFP4 experts' activations: rates[e] = 4 K of expert e's up and down. */
struct HephCase {
    RadBuilder   b{};
    NemoChonkMoe moe{};
    int          rc = RAD_OK;
};
std::unique_ptr<HephCase> heph_case(int world, int rank, bool width_split, const std::vector<std::pair<int, int>>& rates, bool library = true) {
    auto hc = std::make_unique<HephCase>();
    RadBuilder& b = hc->b;
    const char* pre = "layers.4";
    if (!library) b.undeclared = { HEPH_OP_UP, HEPH_OP_DOWN };
    b.encs = {
        { "blk.4.ffn_latent_in.weight", mk_iq8r(128) },    { "layers.4.routed_expert_down_proj.weight", mk_iq8r(128) },
        { "blk.4.ffn_latent_out.weight", mk_iq8r(128) },   { "layers.4.routed_expert_up_proj.weight", mk_iq8r(128) },
        { "blk.4.ffn_up_shexp.weight", mk_iq8r(128) },     { "blk.4.ffn_down_shexp.weight", mk_iq8r(128) },
        { "layers.4.shared_experts.w1.weight", mk_iq8r(128) }, { "layers.4.shared_experts.w2.weight", mk_iq8r(128) },
        { "blk.4.ffn_gate_inp.weight", mk_bf16() },        { "layers.4.router.weight", mk_bf16() },
    };
    for (size_t e = 0; e < rates.size(); ++e) {
        RadEncoding u{}, d{};
        assert(heph_encoding_make(rates[e].first, rates[e].first == HEPH_RAW ? 1 : 4, 4096, 768, &u) == RAD_OK && heph_encoding_make(rates[e].second, rates[e].second == HEPH_RAW ? 1 : 2, 768, 4096, &d) == RAD_OK);
        b.encs.push_back({ "blk.4.ffn_up_exps." + std::to_string(e) + ".weight", u });
        b.encs.push_back({ "blk.4.ffn_down_exps." + std::to_string(e) + ".weight", d });
    }
    NemoChonkFfnShape s{};
    s.experts = (int64_t)rates.size();
    s.top_k = 2;
    Geom g{};
    g.n_embd = 3072;
    g.max_tok = 128;
    g.max_seqs = 4;
    g.world = world;
    g.rank = rank;
    g.dtype = "bf16";
    g.act_dtype = RAD_BF16;
    g.eps = 1e-5;
    g.i8_group = 128;
    NemoChonkMoe::Config cfg{};
    cfg.combine = false;
    assert(NemoChonkMoe::configure_tp(s, world, rank, width_split, &cfg) == RAD_OK);
    Names nm{};
    NemoChonkMoe::Wire w{};
    auto pair = [&](ActQ& a, const char* n) {
        a.x = decl_b(&b, nm.f("%s_x", n), RAD_BF16, { 128, 3072 }, RAD_BUF_PERSIST);
        a.q8 = decl_b(&b, nm.f("%s_q", n), RAD_I8, { 128, 3072 }, RAD_BUF_PERSIST);
        a.s8 = decl_b(&b, nm.f("%s_s", n), RAD_F32, { 128, 24 }, RAD_BUF_PERSIST);
        a.g8 = 128;
        a.q8_fed = a.q8_rot = true;
    };
    pair(w.shortcut, "sc");
    pair(w.in, "in");
    w.out = decl_b(&b, "out", RAD_BF16, { 128, 3072 }, RAD_BUF_PERSIST);
    assert(NemoChonkMoe::declare_wire(&b, nm, g, s, cfg, &w, false, 128) == RAD_OK);
    hc->rc = hc->moe.declare(&b, nm, g, 4, s, cfg, w, pre);
    return hc;
}

void test_heph_experts() {
    /* the ops issued by a step of T tokens, and that nothing of the MXFP4 or KTQ arm runs beside them */
    auto issued = [](HephCase& h, int64_t T) {
        int32_t cu[2] = { 0, (int32_t)T };
        RadBatch batch{};
        batch.n_tok = T;
        batch.n_seq = 1;
        batch.cu_seqlens = cu;
        RadCtx c{ &h.b, &batch };
        h.moe.step(&c, &batch);
        std::vector<RecIssue> v;
        for (const RecIssue& i : c.issues) {
            const std::string& n = h.b.op_of(i.op)->op;
            assert(n.rfind("moe_gemm", 0) != 0 && n.rfind("moe_mxfp4", 0) != 0 && n.rfind("moe_ktq", 0) != 0 && n != "relu2_clamped_quant_fp8");
            if (n == HEPH_OP_UP || n == HEPH_OP_DOWN) v.push_back(i);
        }
        assert(report_lint(lint_step(h.b, { &c })) == 0);
        return v;
    };
    /* One rate, two ranks: a width slice of every expert, one launch a projection, one table. */
    for (int rank : { 0, 1 }) {
        auto h = heph_case(2, rank, true, std::vector<std::pair<int, int>>(16, { 13, 14 }));
        assert(h->rc == RAD_OK && h->moe.has_lat_q && h->moe.moe.c.expert_heph && h->moe.moe.heph_bank.launches.size() == 1);
        struct { const char* name; int64_t rows, cols; int shard; } const want[4] = {
            { "blk.4.ffn_up_exps.5.weight.labels", 2048, 768 / 128 * 13, RAD_SHARD_ROW }, { "blk.4.ffn_up_exps.5.weight.exps", 2048, 7, RAD_SHARD_ROW },
            { "blk.4.ffn_down_exps.5.weight.labels", 768, 2048 / 128 * 14, RAD_SHARD_COL }, { "blk.4.ffn_down_exps.5.weight.exps", 768, 17, RAD_SHARD_COL } };
        for (const auto& x : want) {
            const auto* w = find_weight(h->b, x.name);
            assert(w && w->d.shape[0] == x.rows && w->d.shape[1] == x.cols && w->d.shard == x.shard && w->d.access == RAD_ACCESS_CONDITIONAL);
        }
        const auto* up = find_op(h->b, HEPH_OP_UP);
        assert(up && op_param_i(*up, "ring") == 4 && op_param_i(*up, "N") == 2048 && op_param_i(*up, "r4") == 13 && op_param_i(*up, "r4_7") == 13 && up->w.size() == 32);
        const auto* dn = find_op(h->b, HEPH_OP_DOWN);
        assert(dn && op_param_i(*dn, "ring") == 2 && op_param_i(*dn, "K") == 2048 && op_param_i(*dn, "r4") == 14);
        for (int64_t T : { 1, 4, 64, 100 }) {   /* the up op reads bf16 x at decode heights, the pair above */
            const auto v = issued(*h, T);
            assert(v.size() == 2 && (v[0].opd[HEPH_UP_X].kind != RAD_OPK_NONE) == (T <= HEPH_X_ROWS) && (v[0].opd[HEPH_UP_A].kind != RAD_OPK_NONE) == (T > HEPH_X_ROWS));
        }
        assert(find_weight(h->b, "blk.4.glm_router.weight") == nullptr || find_weight(h->b, "blk.4.glm_router.weight")->row_order.empty());
    }
    /* Two rates in turn: the router is read in the experts' new order; runs of 8 fit tables of 2, so it stays one launch. */
    {
        std::vector<std::pair<int, int>> r(16);
        for (int e = 0; e < 16; ++e) r[(size_t)e] = e % 2 ? std::make_pair(9, 8) : std::make_pair(15, 13);
        auto h = heph_case(1, 0, true, r);
        assert(h->rc == RAD_OK && h->moe.moe.heph_bank.launches.size() == 1);
        const auto* up = find_op(h->b, HEPH_OP_UP);
        assert(up && op_param_i(*up, "r4") == 15 && op_param_i(*up, "r4_3") == 15 && op_param_i(*up, "r4_4") == 9 && op_param_i(*up, "r4_7") == 9);
        const auto* dn = find_op(h->b, HEPH_OP_DOWN);
        assert(op_param_i(*dn, "r4_3") == 13 && op_param_i(*dn, "r4_4") == 8);
        const std::vector<int32_t> order = { 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15 };
        int ordered = 0;
        for (const auto& w : h->b.weights)
            if (!w.row_order.empty()) { assert(w.row_order == order && w.d.shape[0] == 16); ++ordered; }
        assert(ordered == 2);   /* the projection and the bias */
        const auto v = issued(*h, 4);
        assert(v.size() == 2 && v[0].opd.size() == HEPH_UP_N && v[1].opd.size() == HEPH_DN_N);
        /* table 4's first expert is the file's expert 1 */
        const auto& first = h->b.weights[(size_t)v[0].opd[HEPH_UP_W0 + 8].handle - 1];
        assert(first.name == "blk.4.ffn_up_exps.1.weight.labels" && first.d.shape[1] == 768 / 128 * 9);
    }
    /* Runs of 9 and 23 fit no equal tables: a launch a run, over its own window of the counts. */
    {
        std::vector<std::pair<int, int>> r(32, { 12, 12 });
        for (int e = 0; e < 32; e += 4) r[(size_t)e] = { 15, 15 };
        r[1] = { 15, 15 };
        auto h = heph_case(1, 0, true, r);
        assert(h->rc == RAD_OK && h->moe.moe.heph_bank.launches.size() == 2);
        const auto v = issued(*h, 4);
        assert(v.size() == 4 && v[0].opd[HEPH_UP_OFFSET].offset == 0 && v[0].opd[HEPH_UP_OFFSET].rows == 10 && v[1].opd[HEPH_UP_OFFSET].offset == 9 &&
               v[1].opd[HEPH_UP_OFFSET].rows == 24);
        assert(v[0].opd[HEPH_UP_W0].rows == 2 && v[0].opd[HEPH_UP_W0 + 2].rows == 1 && v[1].opd[HEPH_UP_W0 + 12].rows == 3 && v[1].opd[HEPH_UP_W0 + 14].rows == 2);
        /* fewer experts of a rate than tables */
        std::vector<std::pair<int, int>> few(32, { 12, 12 });
        few[3] = { 15, 15 };
        assert(heph_case(1, 0, true, few)->rc == RAD_E_UNSUPPORTED);
    }
    /* Raw experts have no ring and sit beside coded ones, on either projection. */
    {
        std::vector<std::pair<int, int>> r(32, { 14, HEPH_RAW });
        for (int e = 0; e < 15; ++e) r[(size_t)e] = { HEPH_RAW, 14 };
        auto h = heph_case(1, 0, true, r);
        assert(h->rc == RAD_OK && h->moe.moe.heph_bank.launches.size() == 2);
        const auto* up = find_op(h->b, HEPH_OP_UP);
        const auto* dn = find_op(h->b, HEPH_OP_DOWN);
        assert(op_param_i(*up, "ring") == 4 && op_param_i(*dn, "ring") == 2 && op_param_i(*up, "r4") != op_param_i(*dn, "r4"));
    }
    /* Four ranks: a quarter of every expert. A rank reads the down exponents of the 2048 columns its own lie in, and the op says which of them those are. */
    for (int rank = 0; rank < 4; ++rank) {
        auto h = heph_case(4, rank, true, std::vector<std::pair<int, int>>(32, { 12, 14 }));
        assert(h->rc == RAD_OK && h->moe.moe.heph_bank.launches.size() == 1);
        const auto* e = find_weight(h->b, "blk.4.ffn_down_exps.5.weight.exps");
        assert(e && e->d.shape[0] == 768 && e->d.shape[1] == 17 && e->d.shard == RAD_SHARD_COL && e->span_set && e->span_lo == rank / 2 * 17 && e->span_hi == e->span_lo + 17);
        const auto* l = find_weight(h->b, "blk.4.ffn_down_exps.5.weight.labels");
        assert(l && l->d.shape[1] == 1024 / 128 * 14 && l->d.shard == RAD_SHARD_COL && !l->span_set);
        const auto* u = find_weight(h->b, "blk.4.ffn_up_exps.5.weight.exps");
        assert(u && u->d.shape[0] == 1024 && u->d.shape[1] == 7 && u->d.shard == RAD_SHARD_ROW && !u->span_set);
        const auto* dn = find_op(h->b, HEPH_OP_DOWN);
        assert(dn && op_param_i(*dn, "K") == 1024 && op_param_i(*dn, "col") == rank % 2 * 1024 && op_param_i(*find_op(h->b, HEPH_OP_UP), "N") == 1024);
        for (int64_t T : { 1, 64, 100 }) assert(issued(*h, T).size() == 2);
    }
    /* Eight ranks would hold 512 columns, which have no kernel; whole experts a rank are fine. */
    assert(heph_case(8, 0, true, std::vector<std::pair<int, int>>(64, { 12, 12 }))->rc == RAD_E_UNSUPPORTED);
    {
        auto h = heph_case(4, 1, false, std::vector<std::pair<int, int>>(32, { 12, 12 }));
        assert(h->rc == RAD_OK && find_weight(h->b, "blk.4.ffn_down_exps.8.weight.labels") && !find_weight(h->b, "blk.4.ffn_down_exps.0.weight.labels"));
        assert(issued(*h, 4).size() == 2);
    }
    /* No loaded library has the ops: refused before anything of the layer's experts is declared. */
    {
        auto h = heph_case(1, 0, true, std::vector<std::pair<int, int>>(16, { 12, 12 }), false);
        assert(h->rc == RAD_E_UNSUPPORTED && !find_op(h->b, HEPH_OP_UP) && !find_weight(h->b, "blk.4.ffn_up_exps.0.weight.labels"));
    }
    /* Flash-422B geometry (latent 1536, expert_hidden_dim 7168): TP1, TP2 WS2 (3584), TP4 WS4 (1792) & EP (7168), TP8 WS8 (896) & EP (7168). */
    for (int world : { 1, 2, 4, 8 }) {
        for (bool ws : { true, false }) {
            if (world == 1 && !ws) continue;
            for (int rank : { 0, world - 1 }) {
                auto hc = std::make_unique<HephCase>();
                RadBuilder& b = hc->b;
                b.encs = {
                    { "blk.5.ffn_latent_in.weight", mk_iq8r(128) },    { "layers.5.routed_expert_down_proj.weight", mk_iq8r(128) },
                    { "blk.5.ffn_latent_out.weight", mk_iq8r(128) },   { "layers.5.routed_expert_up_proj.weight", mk_iq8r(128) },
                    { "blk.5.ffn_up_shexp.weight", mk_iq8r(128) },     { "blk.5.ffn_down_shexp.weight", mk_iq8r(128) },
                    { "layers.5.shared_experts.w1.weight", mk_iq8r(128) }, { "layers.5.shared_experts.w2.weight", mk_iq8r(128) },
                    { "blk.5.ffn_gate_inp.weight", mk_bf16() },        { "layers.5.router.weight", mk_bf16() },
                };
                for (int e = 0; e < 64; ++e) {
                    RadEncoding u{}, d{};
                    assert(heph_encoding_make(11, 4, 7168, 1536, &u) == RAD_OK && heph_encoding_make(9, 2, 1536, 7168, &d) == RAD_OK);
                    b.encs.push_back({ "blk.5.ffn_up_exps." + std::to_string(e) + ".weight", u });
                    b.encs.push_back({ "blk.5.ffn_down_exps." + std::to_string(e) + ".weight", d });
                }
                NemoChonkFfnShape s{};
                s.embd = 5632; s.dense_ff = 22528; s.shared_ff = 7168; s.expert_ff = 7168; s.latent = 1536;
                s.experts = 64; s.top_k = 10;
                Geom g{};
                g.n_embd = 5632; g.max_tok = 128; g.max_seqs = 4; g.world = world; g.rank = rank;
                g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.eps = 1e-5; g.i8_group = 128;
                NemoChonkMoe::Config cfg{};
                cfg.combine = false;
                assert(NemoChonkMoe::configure_tp(s, world, rank, ws, &cfg) == RAD_OK);
                Names nm{};
                NemoChonkMoe::Wire w{};
                auto pair = [&](ActQ& a, const char* n) {
                    a.x = decl_b(&b, nm.f("%s_x", n), RAD_BF16, { 128, 5632 }, RAD_BUF_PERSIST);
                    a.q8 = decl_b(&b, nm.f("%s_q", n), RAD_I8, { 128, 5632 }, RAD_BUF_PERSIST);
                    a.s8 = decl_b(&b, nm.f("%s_s", n), RAD_F32, { 128, 44 }, RAD_BUF_PERSIST);
                    a.g8 = 128; a.q8_fed = a.q8_rot = true;
                };
                pair(w.shortcut, "sc"); pair(w.in, "in");
                w.out = decl_b(&b, "out", RAD_BF16, { 128, 5632 }, RAD_BUF_PERSIST);
                assert(NemoChonkMoe::declare_wire(&b, nm, g, s, cfg, &w, false, 128) == RAD_OK);
                hc->rc = hc->moe.declare(&b, nm, g, 5, s, cfg, w, "layers.5");
                assert(hc->rc == RAD_OK && hc->moe.moe.heph_bank.launches.size() == 1);
                const auto* up = find_op(b, HEPH_OP_UP);
                const auto* dn = find_op(b, HEPH_OP_DOWN);
                const int64_t want_F = ws ? (7168 / world) : 7168;
                assert(up && op_param_i(*up, "K") == 1536 && op_param_i(*up, "N") == want_F);
                assert(dn && op_param_i(*dn, "N") == 1536 && op_param_i(*dn, "K") == want_F);
                if (ws && world > 1) assert(op_param_i(*dn, "col") == rank * want_F);
                for (int64_t T : { (int64_t)1, (int64_t)64, (int64_t)100 }) assert(issued(*hc, T).size() == 2);
            }
        }
    }
    std::printf("  -> HEPH experts: Nano-95B & Flash-422B TP1/TP2/TP4/TP8 slices and EP, mixed rates, router order and missing library OK\n");
}

void test_issue573_ktq_aq_kernel_opts_and_parity() {
    unsetenv("RADIANCE_NEMO_TBO");
    unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");
    unsetenv("RADIANCE_KTQ_PREFILL");
    unsetenv("KTQ_FUSE_NT_PREP");
    unsetenv("KTQ_FUSE_AQ_F16");
    rad::ktq::ktq_test_pins() = rad::ktq::KtqTestPins{};

    auto mk_ktqi_enc = [](int m, int cb, int stacked, int64_t rows, int64_t cols) {
        RadEncoding e{};
        assert(ktqi_encoding_make(m, cb, stacked, rows, cols, &e) == RAD_OK);
        return e;
    };
    auto fill_mad_nano = [&](RadBuilder& b, int stacked) {
        auto add = [&](const char* k, RadEncoding e) { b.encs.push_back({ k, e }); };
        add("token_embd.weight", mk_bf16());
        add("ffn_up.weight", mk_ktqi_enc(48, KTQI_CB_MAD, 0, 12288, 3072));
        add("ffn_down.weight", mk_ktqi_enc(48, KTQI_CB_MAD, 0, 3072, 12288));
        add("ffn_up_shexp.weight", mk_ktqi_enc(48, KTQI_CB_MAD, 0, 4096, 3072));
        add("ffn_down_shexp.weight", mk_ktqi_enc(48, KTQI_CB_MAD, 0, 3072, 4096));
        add("ffn_latent_in.weight", mk_ktqi_enc(48, KTQI_CB_MAD, 0, 768, 3072));
        add("ffn_latent_out.weight", mk_ktqi_enc(48, KTQI_CB_MAD, 0, 3072, 768));
        add("ffn_gate_inp.weight", mk_bf16());
        add("ffn_up_exps.weight", mk_mxfp4());
        add("ffn_down_exps.weight", mk_mxfp4());
        add("gdp_in.weight", mk_ktqi_enc(48, KTQI_CB_MAD, stacked, 18432, 3072));
        add("gdp_out.weight", mk_ktqi_enc(48, KTQI_CB_MAD, stacked, 3072, 1536));
        add("attn_qkv.weight", mk_ktqi_enc(48, KTQI_CB_MAD, 0, 8704, 3072));
        add("attn_idx_wq_b.weight", mk_ktqi_enc(48, KTQI_CB_MAD, 0, 512, 3072));
        add("attn_idx_wkw.weight", mk_bf16());
        add("attn_output.weight", mk_ktqi_enc(48, KTQI_CB_MAD, 0, 3072, 8192));
        add("output.weight", mk_ktqi_enc(64, KTQI_CB_MAD, 0, 131072, 3072));
    };
    auto step_once = [](RadBuilder& b, int world, int rank, int64_t T) {
        std::vector<int32_t> tok((size_t)T, 7), pos((size_t)T), slots((size_t)T);
        for (int64_t i = 0; i < T; ++i) {
            pos[(size_t)i] = (int32_t)(64 + i);
            slots[(size_t)i] = (int32_t)i;
        }
        const int64_t pitch = 256;
        std::vector<int32_t> bt((size_t)pitch, 0);
        int32_t cu[2] = { 0, (int32_t)T };
        int32_t ctxl[1] = { 64 };
        int32_t seqused[1] = { (int32_t)(64 + T) };
        int32_t out_ids[1] = { (int32_t)(T - 1) };
        int32_t seq_ids[1] = { 0 };
        int32_t nacc[1] = { 1 };
        int32_t sidx[4] = { 0, 0, 0, 0 };
        std::vector<RadKVGroupBatch> kvb;
        for (size_t gi = 0; gi < b.kv_groups.size(); ++gi) {
            RadKVGroupBatch kb{};
            kb.group = (rad_kvgroup)(gi + 1);
            kb.slot_mapping = slots.data();
            kb.block_table = bt.data();
            kb.block_table_pitch = pitch;
            kb.seqused = seqused;
            kb.state_index = sidx;
            kb.state_index_pitch = 4;
            kb.block_size = 16;
            kvb.push_back(kb);
        }
        RadBatch batch{};
        batch.n_tok = T;
        batch.n_seq = 1;
        batch.phase = (T >= 64) ? RAD_PHASE_PREFILL : RAD_PHASE_DECODE;
        batch.max_q_len = (int32_t)T;
        batch.max_q_len_prefill = (batch.phase == RAD_PHASE_PREFILL) ? (int32_t)T : 0;
        batch.n_tok_decode = (batch.phase == RAD_PHASE_PREFILL) ? 0 : T;
        batch.n_seq_decode = (batch.phase == RAD_PHASE_PREFILL) ? 0 : 1;
        batch.n_out = 1;
        batch.out_ids = out_ids;
        batch.seq_ids = seq_ids;
        batch.token_ids = tok.data();
        batch.positions = pos.data();
        batch.cu_seqlens = cu;
        batch.ctx_lens = ctxl;
        batch.num_accepted = nacc;
        batch.kv = kvb.data();
        batch.n_kv_groups = (int)kvb.size();
        RadCtx c{ &b, &batch };
        c.rank = rank;
        c.world = world;
        nemochonk_ktq::step(&c, &batch);
        assert(c.step_fail.empty());
        return c;
    };

    /* 1. mad a8g128 NemoLinKTQ trunk activates KtqAq (xb/f16/int8) + wcache=1 + int8-verify
     *    override without changing rad_plugin_option_count() == 5, and passes TP2 RouteAhead lint. */
    setenv("RADIANCE_NEMO_PREFILL_OVERLAP", "1", 1);
    for (int iv_on : { 0, 1 }) {
        NanoMetaFixture fx(1);
        fx.kvs.push_back({ "ktq.act.*", "a8g128" });
        fx.kvs.push_back({ "ktq.act.output.weight", "f16" });
        fx.kk.clear();
        fx.vv.clear();
        for (const auto& kv : fx.kvs) {
            fx.kk.push_back(kv.first.c_str());
            fx.vv.push_back(kv.second.c_str());
        }
        fx.meta.n_kv = (int)fx.kk.size();
        fx.meta.kv_key = fx.kk.data();
        fx.meta.kv_val = fx.vv.data();
        RadParam opts[1] = { RAD_STR("int8-verify", iv_on ? "on" : "off") };
        fx.meta.options = opts;
        fx.meta.n_options = 1;

        RadBuilder b{};
        fill_mad_nano(b, 1);
        RadBuildCtx ctx{};
        ctx.world_size = 2;
        ctx.rank = 0;
        ctx.max_tok = 512;
        ctx.max_ctx = 65536;
        ctx.max_seqs = 4;
        ctx.kv_dtype = RAD_F8E4M3;
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(m.any_ktqi && m.route_marked && m.dual_lane);
        assert(m.aq.buf != 0 && m.aq.buf_xb != 0 && m.aq.buf_f16 != 0);
        assert(m.aq_route.buf != 0 && m.aq_route.buf_xb != 0 && m.aq_route.buf_f16 != 0);
        assert(m.aq.rows_f16 == (int64_t)(KTQI_FP8_MIN_ROWS - 1));
        assert(buf_is_concurrent(b, m.aq.buf) && buf_is_concurrent(b, m.aq.buf_xb) &&
               buf_is_concurrent(b, m.aq.buf_f16));
        assert(buf_is_concurrent(b, m.aq_route.buf) && buf_is_concurrent(b, m.aq_route.buf_xb) &&
               buf_is_concurrent(b, m.aq_route.buf_f16));

        const int64_t expect_min_rows = iv_on ? (int64_t)KTQI_AQ_I8V_MIN_ROWS : (int64_t)KTQI_AQ_MIN_ROWS;
        for (const auto& lay : m.layers) {
            if (lay.bl.mixer == 'M') {
                assert(lay.gdp.in.aq.op != 0 && lay.gdp.in.aq.op_xb != 0 &&
                       lay.gdp.in.aq.op_f16 != 0);
                assert(lay.gdp.in.aq.min_rows == expect_min_rows);
                assert(lay.gdp.in.nt_prep.op == 0 && lay.gdp.out.nt_prep.op == 0);
                const auto* dop = b.op_of(lay.gdp.in.op);
                assert(dop != nullptr && op_param_i(*dop, "wcache") == 1 &&
                       op_param_i(*dop, "int8_verify") == iv_on &&
                       op_param_i(*dop, "aq_planes") == 2);
            } else {
                assert(lay.sdsa.qkv.aq.any() && lay.sdsa.qkv.nt_prep.op == 0);
                assert(lay.sdsa.idx_wq_b.aq.any() && lay.sdsa.wo.aq.any());
            }
            if (lay.bl.ffn == 'E') {
                assert(lay.moe.fc1.aq.any() && lay.moe.fc1.aq.aq == m.aq_route.buf);
                assert(lay.moe.fc2.aq.any() && lay.moe.fc2.aq.aq == m.aq.buf);
                assert(lay.moe.shared.up.aq.any() && lay.moe.shared.down.aq.any());
            }
        }

        for (int64_t T : { (int64_t)1, (int64_t)4, (int64_t)20, (int64_t)256 }) {
            RadCtx c = step_once(b, 2, 0, T);
            assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c })) == 0);
            int n_xb = 0, n_f16 = 0, n_i8 = 0, n_nt = 0;
            for (const auto& is : c.issues) {
                const auto* ro = b.op_of(is.op);
                assert(ro != nullptr);
                if (ro->op == "ktqi_dense") ++n_nt;
                if (ro->op == "ktqi_actq") {
                    const std::string form = op_param_s(*ro, "form");
                    if (form == "xb") ++n_xb;
                    else if (form == "f16") ++n_f16;
                    else ++n_i8;
                }
            }
            const int trunk_nt = n_nt - 1; /* exclude replicated/sharded lm_head */
            assert(trunk_nt > 0);
            if (T == 1) {
                assert(n_xb == trunk_nt && n_f16 == 0 && n_i8 == 0);
            } else if (T == 4) {
                assert(n_xb == 0 && n_f16 == trunk_nt && n_i8 == 0);
            } else if (T == 20) {
                /* TP2 SDSA decode shard runs idx_wq_b at rn=10 < 17, so idx_wq_b uses form="f16". */
                assert(n_xb == 0 && n_f16 == (iv_on ? 1 : trunk_nt) &&
                       n_i8 == (iv_on ? trunk_nt - 1 : 0));
            } else {
                const int want_f16 = iv_on ? 0 : 1; /* TP2 SDSA decode shard runs idx_wq_b at rn=128 < 129 */
                assert(n_xb == 0 && n_f16 == want_f16 && n_i8 == trunk_nt - want_f16);
            }
        }
    }
    unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");

    /* 2. cub i8g128 trunk activates KtqAq (int8 >= ktq_i8_min_rows, f16 below) and T=1
     *    single-plane pre="none" skips redundant ktqi_actq launch. */
    {
        NanoMetaFixture fx(1);
        fx.kvs.push_back({ "ktq.act.*", "i8g128" });
        fx.kvs.push_back({ "ktq.act.output.weight", "f16" });
        fx.kk.clear();
        fx.vv.clear();
        for (const auto& kv : fx.kvs) {
            fx.kk.push_back(kv.first.c_str());
            fx.vv.push_back(kv.second.c_str());
        }
        fx.meta.n_kv = (int)fx.kk.size();
        fx.meta.kv_key = fx.kk.data();
        fx.meta.kv_val = fx.vv.data();

        RadBuilder b{};
        fill_mad_nano(b, 0);
        for (auto& e : b.encs) {
            if (e.first != "output.weight" && ktqi_encoding_is(&e.second)) {
                int m = 0, cb = 0, stk = 0, r16 = 0;
                int64_t er = 0, ec = 0;
                assert(ktqi_encoding_read_r16(&e.second, &m, &cb, &stk, &er, &ec, &r16) == RAD_OK);
                assert(ktqi_encoding_make(80, KTQI_CB_CUB, stk, er, ec, &e.second) == RAD_OK);
            }
        }
        RadBuildCtx ctx{};
        ctx.world_size = 1;
        ctx.rank = 0;
        ctx.max_tok = 256;
        ctx.max_ctx = 4096;
        ctx.max_seqs = 2;
        ctx.kv_dtype = RAD_F8E4M3;
        assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(m.any_ktqi && m.aq.buf != 0 && m.aq.buf_f16 != 0 && m.aq.buf_xb == 0);
        assert(m.layers[0].gdp.in.aq.op != 0 && m.layers[0].gdp.in.aq.op_xb == 0 &&
               m.layers[0].gdp.in.aq.op_f16 != 0);
        assert(m.layers[0].gdp.in.aq.f16_min_rows == 2);
        RadCtx c1   = step_once(b, 1, 0, 1);
        RadCtx c4   = step_once(b, 1, 0, 4);
        RadCtx c256 = step_once(b, 1, 0, 256);
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &c1, &c4, &c256 })) == 0);
        int aq1 = 0, aq4 = 0, aq256 = 0;
        for (const auto& is : c1.issues)   if (b.op_of(is.op)->op == "ktqi_actq") ++aq1;
        for (const auto& is : c4.issues)   if (b.op_of(is.op)->op == "ktqi_actq") ++aq4;
        for (const auto& is : c256.issues) if (b.op_of(is.op)->op == "ktqi_actq") ++aq256;
        assert(aq1 == 0 && aq4 > 0 && aq256 == aq4);
    }

    /* 3. IQ8R + MXFP4 / HEPH invariance: zero KtqAq buffers allocated, zero ktqi_actq ops,
     *    and 100% bit-identical graph hash compared to aq_off=true. */
    {
        NanoMetaFixture fx(2);
        RadBuildCtx ctx{};
        ctx.world_size = 2;
        ctx.rank = 0;
        ctx.max_tok = 256;
        ctx.max_ctx = 4096;
        ctx.max_seqs = 2;
        ctx.kv_dtype = RAD_F8E4M3;

        RadBuilder b_norm{};
        NanoMetaFixture::fill_encs(b_norm, 128, false);
        assert(nemochonk_ktq::declare(&b_norm, &fx.meta, &ctx) == RAD_OK);
        const auto& m_norm = *nemochonk_ktq::models[0];
        assert(!m_norm.any_ktqi);
        assert(m_norm.aq.buf == 0 && m_norm.aq.buf_xb == 0 && m_norm.aq.buf_f16 == 0);
        assert(m_norm.aq_route.buf == 0 && m_norm.aq_route.buf_xb == 0 &&
               m_norm.aq_route.buf_f16 == 0);
        assert(find_op(b_norm, "ktqi_actq") == nullptr);
        assert(find_op(b_norm, "ktqi_nt_prep") == nullptr);

        rad::ktq::ktq_test_pins().aq_off = true;
        RadBuilder b_off{};
        NanoMetaFixture::fill_encs(b_off, 128, false);
        assert(nemochonk_ktq::declare(&b_off, &fx.meta, &ctx) == RAD_OK);
        rad::ktq::ktq_test_pins().aq_off = false;
        assert(b_norm.bufs.size() == b_off.bufs.size());
        assert(rad_fake::graph_hash(b_norm) == rad_fake::graph_hash(b_off));
    }

    /* 4. Single-plane KtqNtPrep avoids redundant single-consumer no-ops while TP2 Pixtral vision
     *    encoder runs on rank 0 only. */
    {
        NanoMetaFixture fx(0);
        fx.kvs.push_back({ "vision_encoder.mm_projector_id", "patch_merge" });
        fx.kvs.push_back({ "vision_encoder.add_pre_mm_projector_layer_norm", "1" });
        fx.kvs.push_back({ "vision_encoder.adapter_bias", "0" });
        fx.kvs.push_back({ "vision_encoder.spatial_merge_size", "2" });
        fx.kvs.push_back({ "vision_encoder.num_channels", "3" });
        fx.kvs.push_back({ "vision_encoder.hidden_size", "128" });
        fx.kvs.push_back({ "vision_encoder.num_attention_heads", "4" });
        fx.kvs.push_back({ "vision_encoder.num_hidden_layers", "1" });
        fx.kvs.push_back({ "vision_encoder.intermediate_size", "256" });
        fx.kvs.push_back({ "vision_encoder.patch_size", "16" });
        fx.kvs.push_back({ "vision_encoder.image_size", "64" });
        fx.kvs.push_back({ "vision_encoder.rope_theta", "10000.0" });
        fx.kk.clear();
        fx.vv.clear();
        for (const auto& kv : fx.kvs) {
            fx.kk.push_back(kv.first.c_str());
            fx.vv.push_back(kv.second.c_str());
        }
        fx.meta.n_kv = (int)fx.kk.size();
        fx.meta.kv_key = fx.kk.data();
        fx.meta.kv_val = fx.vv.data();

        for (int rank : { 0, 1 }) {
            RadBuilder b{};
            NanoMetaFixture::fill_encs(b, 128, false);
            RadBuildCtx ctx{};
            ctx.world_size = 2;
            ctx.rank = rank;
            ctx.max_tok = 64;
            ctx.max_ctx = 4096;
            ctx.max_seqs = 2;
            ctx.kv_dtype = RAD_F8E4M3;
            ctx.max_enc_patches = 16;
            assert(nemochonk_ktq::declare(&b, &fx.meta, &ctx) == RAD_OK);
            const auto& m = *nemochonk_ktq::models[rank];
            assert(m.vision.on);

            std::vector<uint16_t> pixels(16 * 3 * 16 * 16, 0);
            std::vector<int32_t> coords(16 * 4, 0);
            int32_t cu[2] = { 0, 16 };
            int32_t seg_h[1] = { 4 }, seg_w[1] = { 4 };
            RadBatch enc_b{};
            enc_b.enc = RAD_MM_IMAGE;
            enc_b.n_tok = 16;
            enc_b.enc_n_patch = 16;
            enc_b.enc_n_seg = 1;
            enc_b.enc_max_seg = 16;
            enc_b.enc_pixels = pixels.data();
            enc_b.enc_coord = coords.data();
            enc_b.enc_cu = cu;
            enc_b.enc_seg_h = seg_h;
            enc_b.enc_seg_w = seg_w;

            RadCtx rc{ &b, &enc_b };
            rc.rank = rank;
            rc.world = 2;
            nemochonk_ktq::step(&rc, &enc_b);
            assert(rc.step_fail.empty());
            if (rank == 0) {
                assert(!rc.issues.empty());
                assert(rad_fake::report_lint(rad_fake::lint_step(b, { &rc })) == 0);
            } else {
                assert(rc.issues.empty());
            }
        }

        fx.kvs.push_back({ "gdp.decay.lower_bound", "0.25" });
        fx.kk.clear();
        fx.vv.clear();
        for (const auto& kv : fx.kvs) {
            fx.kk.push_back(kv.first.c_str());
            fx.vv.push_back(kv.second.c_str());
        }
        fx.meta.n_kv = (int)fx.kk.size();
        fx.meta.kv_key = fx.kk.data();
        fx.meta.kv_val = fx.vv.data();
        RadBuilder b_bad{};
        NanoMetaFixture::fill_encs(b_bad, 128, false);
        RadBuildCtx ctx_bad{};
        ctx_bad.world_size = 1;
        ctx_bad.max_tok = 64;
        ctx_bad.max_ctx = 4096;
        ctx_bad.max_seqs = 2;
        ctx_bad.kv_dtype = RAD_BF16;
        assert(nemochonk_ktq::declare(&b_bad, &fx.meta, &ctx_bad) == RAD_E_UNSUPPORTED);
    }

    rad::ktq::ktq_test_pins() = rad::ktq::KtqTestPins{};
    std::printf("  -> Issue #573 KtqAq (mad/cub a8g128/i8g128/fp8g128, int8-verify, wcache=1), IQ8R invariance, and TP2 Pixtral parity OK\n");
}

}  // namespace

int main() {
    test_configure_tp_and_pass_rows();
    test_declare_wire_eff_x_omission();
    test_gdp_per_linear_g8_tp4();
    test_mtp_tp4_rerank_and_eh_shard();
    test_mixed_trunk_reads_x_guard();
    test_fc2_auto_col_shard();
    test_moe_wire6_ln_ar_and_mx_slots();
    test_wide_write_prefill_fusions();
    test_sdsa_mtp_pruning_and_l3_slicing();
    test_allg128_and_pack_ar3840();
    test_sdsa_tp2_row_shard();
    test_prefill_overlap_gating();
    test_flash422b_declare_tp4_tp8();
    test_flash422b_sdsa_mtp_seq_and_l3_multi_seq();
    test_flash422b_sdsa_tpn_row_shard();
    test_flash422b_mxfp4_up_mod4_and_stock_fallbacks();
    test_flash422b_ragged_tp1_tp4_tp8();
    test_flash422b_t_invariance_sweep();
    test_finding_b_mtp_seq_ffn_x_and_liveness();
    test_flash422b_router_scatter_cap_and_tp4_wiring();
    test_nano_c3_draft_vocab_parts_guard();
    test_nano_gdp_fused22_g128_g256_and_min_seqs_cache();
    test_nano_tp4_collectives_and_tp2_wht6_ov();
    test_no_router_row_split_and_calib_dne_guard();
    test_wide_write_pre_add_u2_prefill_wiring();
    test_gdp_fused22_declaration_gating();
    test_sdsa_sharded_step5_and_env_guard();
    test_wave4_v212_arch_features();
    test_tp2_routing_beside_mixer_and_weight_ahead();
    test_v2130_parity();
    test_pr1_v2130_parity_s8_head_trellis_vram_dflash2();
    test_r2_sdsa_sparse_prep_and_tbo();
    test_issue508_cub_fp8g128_trunk_and_mtp_ws4();
    test_issue561_tp_sdsa_i8g128_and_cub_moe();
    test_v2130_kvstream_dflash2_repl_parity_and_host_table();
    test_heph_experts();
    test_issue573_ktq_aq_kernel_opts_and_parity();
    std::printf("nemochonk_ktq_test: ALL PASS\n");
    return 0;
}
