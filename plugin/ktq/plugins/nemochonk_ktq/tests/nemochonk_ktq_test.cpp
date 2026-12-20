// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* nemochonk_ktq_test.cpp -- host unit tests for nemochonk_ktq Round 5 invariants:
 *   1. NemoChonkMoe::configure_tp width-split (TP2/TP4) vs EP2/EP4 and pass_rows=2048 cap.
 *   2. NemoChonkMoe::declare_wire eff.x omission when no BF16 experts are used.
 *   3. GdpQ per-linear g8=128 vs g8=256 support (BUG-07: TP4 gdp_out K=384).
 *   4. Ml5Mtp draft_vocab_parts TP4 local rerank guard (BUG-08) and eh_proj col-sharding.
 *   5. Mixed-trunk want_x1 / linear_needs_bf16_x guard (BUG-04).
 *   6. Auto-detected fc2 g8=128 col-sharding vs g8=256 replicated fallback. */
#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include "ktqi_encoding.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../nemochonk_ktq.cpp"

namespace {

using namespace rad::arch;
using namespace nemochonk_ktq;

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

const rad_fake::RecWeight* find_weight(const RadBuilder& b, const char* name) {
    for (const auto& w : b.weights)
        if (w.name == name) return &w;
    return nullptr;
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

    /* pass_rows cap for 1M context @ batch=4096 */
    Geom g{};
    g.max_tok = 4096;
    c = {};
    assert(NemoChonkMoe::pass_rows(g, c) == 2048);
    g.max_tok = 1024;
    assert(NemoChonkMoe::pass_rows(g, c) == 1024);

    std::printf("  -> configure_tp (TP1/TP2/TP4 WS & EP) + pass_rows(4096)==2048 OK\n");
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
    std::printf("  -> GdpQ TP4 per-linear g8=128 (K/rank=384) OK\n");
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
            assert(mtp.eh_lin.a_full_k == 6144);
            assert(mtp.eh_lin.a_col_off == (int64_t)rank * (6144 / world));
            const auto* wt = find_weight(b, "mtp.eh_proj.weight");
            assert(wt != nullptr && wt->d.shard == RAD_SHARD_COL);
        }
        assert(mtp.declare_join(&b) == RAD_OK);
        assert(mtp.declare_head(&b, false) == RAD_OK);
        assert((mtp.dhead.op_drerank != 0) == expect_rerank);
    };

    unsetenv("RADIANCE_NEMO_MTP_SHARD_EH");
    run_mtp_case(2, 0, 2, true, false);  /* default: replicated eh_proj for full F32 accuracy */
    setenv("RADIANCE_NEMO_MTP_SHARD_EH", "1", 1);
    run_mtp_case(2, 1, 2, true, true);   /* TP2 + parts=2 -> rerank ON, eh sharded opt-in */
    run_mtp_case(4, 2, 2, false, true);  /* TP4 + parts=2 -> rerank OFF (BUG-08 safe!), eh sharded */
    run_mtp_case(4, 2, 4, true, true);   /* TP4 + parts=4 -> rerank ON (BUG-08 unlock!), eh sharded */
    unsetenv("RADIANCE_NEMO_MTP_SHARD_EH");
    std::printf("  -> Ml5Mtp draft_vocab_parts TP4 guard + eh_proj opt-in col-shard OK\n");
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
    std::printf("  -> linear_needs_bf16_x mixed-trunk guard (BUG-04) OK\n");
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

}  // namespace

int main() {
    test_configure_tp_and_pass_rows();
    test_declare_wire_eff_x_omission();
    test_gdp_per_linear_g8_tp4();
    test_mtp_tp4_rerank_and_eh_shard();
    test_mixed_trunk_reads_x_guard();
    test_fc2_auto_col_shard();
    std::printf("nemochonk_ktq_test: ALL PASS\n");
    return 0;
}
