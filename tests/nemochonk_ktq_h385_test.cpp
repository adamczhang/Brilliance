/* H385 mixes native MXFP4 and KTQ MAD layers in one serial graph. */
#define RAD_ARCH_NO_EXPORTS 1
#include "nemochonk_fixture.h"
#include "../plugin/ktq/plugins/nemochonk_ktq/nemochonk_ktq.cpp"

TEST(nemochonk_h385_preserves_native_layers_and_clamps_ktq_up) {
    Chonk f;
    f.kv.m.quant = "ktq";
    RadEncoding up{}, down{};
    REQUIRE_EQ(ktqi_encoding_make(60, KTQI_CB_MAD, 0, 4096, 768, &up), RAD_OK);
    REQUIRE_EQ(ktqi_encoding_make(56, KTQI_CB_MAD, 0, 768, 4096, &down), RAD_OK);
    const auto mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    for (int rank : {0, 1}) {
        RadBuilder b;
        b.encs = {{"blk.5.ffn_up_exps", up}, {"blk.5.ffn_down_exps", down},
                  {"ffn_up_exps", mx}, {"ffn_down_exps", mx}, {"", rad_enc_plain(RAD_BF16)}};
        auto ctx = build_ctx(rank, 2);
        REQUIRE_EQ(nemochonk_ktq::declare(&b, f.meta(), &ctx), RAD_OK);
        int clamped = 0, native = 0;
        for (const auto& o : b.ops) {
            if (o.op == KTQI_OP_MOE_UP)
                for (const auto& p : o.p)
                    if (p.key == "limit" && p.dval == 16.0) ++clamped;
            if (o.op == "moe_gemm_q") ++native;
        }
        CHECK_EQ(clamped, 1);
        CHECK(native >= 2);
        auto batch = kit(b, {1, 1}, {8});
        auto passes = run_passes(b, nemochonk_ktq::step, {batch.get()}, rank, 2);
        CHECK_PASSES(b, passes);
        const auto ops = issued_ops(b, *passes[0]);
        CHECK_EQ(count_issued(ops, KTQI_OP_MOE_UP), 1);
        CHECK_EQ(count_issued(ops, "logits_gemm"), 1);
    }
}

namespace {
void nano_encs(RadBuilder& b, bool u2) {
    const auto mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    const auto iq = rad_enc_iq8r();
    auto draft = rad_enc_affine(RAD_U2, RAD_F16, 1, 128);
    rad_enc_add_plane(&draft, "zero", RAD_U8, 1, 128);
    b.encs = {{"ffn_up_exps", mx}, {"ffn_down_exps", mx},
              {"mtp.draft_head.weight", u2 ? draft : rad_enc_plain(RAD_BF16)},
              {"mtp.eh_proj.weight", u2 ? iq : rad_enc_plain(RAD_BF16)},
              {"ffn_up.", iq}, {"ffn_down.", iq}, {"ffn_up_shexp.", iq},
              {"ffn_down_shexp.", iq}, {"gdp_in.", iq}, {"gdp_out.", iq},
              {"ffn_latent_in.", iq}, {"ffn_latent_out.", iq},
              {"attn_qkv.", iq}, {"attn_output.", iq}, {"attn_idx_wq_b.", iq},
              {"output.weight", iq}, {"", rad_enc_plain(RAD_BF16)}};
}
}  // namespace

TEST(nemochonk_ktq_g128_uses_compatible_gdp_schema) {
    Chonk f;
    f.kv.m.quant = "ktq";
    RadBuilder b;
    nano_encs(b, true);
    auto g128 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(g128.transform, "fwht128");
    b.encs.insert(b.encs.begin(), {"gdp_out.", g128});
    auto ctx = build_ctx(0, 2);
    ctx.max_spec = 3;
    REQUIRE_EQ(nemochonk_ktq::declare(&b, f.meta(), &ctx), RAD_OK);
    // The stock gdp_update may be the 13-operand form without norm_eps, so it never gets that
    // parameter. libr4d_nemochonk's own nemo_gdp_update_rsplit schema takes it (optional, with the
    // o_norm/o_q operands), and radiance-ktq r0.7.4 declares its fused o_norm + i8g form there.
    constexpr bool stock_f22 = sizeof(kRadSo_gdp_update) / sizeof(kRadSo_gdp_update[0]) == 22;
    int updates = 0;
    for (const auto& op : b.ops) {
        if (op.op != "gdp_update" && op.op != "nemo_gdp_update_rsplit") continue;
        ++updates;
        if (op.op == "gdp_update" && !stock_f22)
            for (const auto& param : op.p) CHECK(param.key != "norm_eps");
    }
    CHECK(updates > 0);
}

TEST(nemochonk_ktq_serial_heads_merge_before_coupling) {
    Chonk f;
    f.kv.m.quant = "ktq";
    for (int rank : {0, 1}) for (bool u2 : {false, true}) for (bool coupled : {false, true}) {
        RadBuilder b;
        nano_encs(b, u2);
        b.undeclared.insert("ar_wres_write");  // Windows companion omits the peer write.
        if (!u2) b.refuse.insert("add_rmsnorm");
        // r0.7.0's gather + all-reduce + norm fusion is P2P-only: no kernel without peer access,
        // which Windows never has, so the latent all-reduce and its fused norm run instead.
        b.refuse.insert("ar_moe_gather_rmsnorm_had_quant_i8g");
        // Brilliance's libr4d leaves out the stock ar_wres_write_read_had_quant_i8g rows on Windows
        // (libr4d/r4d_rows.cpp), so r0.7.1's TP2 exact prefill fusion resolves to no kernel there.
        b.refuse.insert("ar_wres_write_read_had_quant_i8g");
        auto ctx = build_ctx(rank, 2);
        ctx.max_spec = 2;
        ctx.draft_coupling = coupled;
        REQUIRE_EQ(nemochonk_ktq::declare(&b, f.meta(), &ctx), RAD_OK);
        const auto& m = *nemochonk_ktq::models[rank];
        CHECK_EQ(b.drafter.kind, (int)RAD_DRAFT_SERIAL);
        CHECK_EQ(b.drafter.depth, 2);
        CHECK_EQ(b.drafter.proposal_pitch, (u2 || coupled) ? 8 : 0);
        CHECK_EQ(m.mtp.q2, u2);
        CHECK_EQ(m.mtp.eh_lin.i8, u2);
        CHECK_EQ(m.mtp.op_add_norm != 0, u2);
        CHECK(find_w(b, "mtp.blk.9.glm_router.weight"));
        CHECK(find_w(b, "mtp.blk.9.glm_router.correction"));
        CHECK(find_w(b, "mtp.blk.9.attn_qkv.weight"));
        CHECK(find_w(b, "mtp.blk.9.ffn_up_shexp.weight"));
        for (const auto& w : b.weights) {
            if (w.name.find("mtp.mtp.") != std::string::npos)
                std::fprintf(stderr, "double MTP prefix on %s\n", w.name.c_str());
            CHECK(w.name.find("mtp.mtp.") == std::string::npos);
        }
        CHECK_EQ(find_b(b, "mtp.mtp_couple_state") != nullptr, coupled);
        if (u2) {
            const auto* w = find_w(b, "mtp.draft_head.weight");
            REQUIRE(w);
            CHECK_EQ(w->d.shard, (int)RAD_SHARD_ROW);
            CHECK_EQ(w->d.shape[0], f.kv.m.n_vocab / 2);
        }
        auto ver = kit(b, {3, 3}, {});
        auto hist = history_pass(b, *ver);
        auto r2 = round_pass(b, 2, 2);
        hist->b.seq_ids = hist->sidx.data();
        r2->b.seq_ids = r2->sidx.data();
        const auto v = run_passes(b, nemochonk_ktq::step, {ver.get(), hist.get(), r2.get()}, rank, 2);
        CHECK_PASSES(b, v);
        REQUIRE_EQ(v.size(), (size_t)3);
        // The dual next read is fused: on its own, or (radiance-ktq r0.7.1) into the write, as the
        // TP2 all-reduce + write + read2 for steps of up to 64 rows or the local write + read2.
        CHECK(issue_of(b, *v[0], "wres_read2_norm_had_quant_i8g") ||
              issue_of(b, *v[0], "ar_wres_write_read2_norm_had_quant_i8g") ||
              issue_of(b, *v[0], "wres_write_read2_norm_had_quant_i8g"));
        // radiance-ktq r0.7.4 folds three of these steps into wider kernels, each with a host twin
        // or no collective at all, so Windows resolves them too: the GDP update's fused o_norm +
        // i8g form (nemo_gdp_update_rsplit with norm_eps) replaces gdp_post, the up GEMM's ReLU^2
        // epilogue at group 256 for up to 8 rows replaces the activation quant, and the packed
        // all-reduce + wide-residual write + MoE gather + latent norm replaces the latent
        // ar_rmsnorm.
        const auto* upd = issue_of(b, *v[0], "nemo_gdp_update_rsplit");
        const bool upd_fused = upd && param(b.op_of(upd->op), "norm_eps");
        CHECK(issue_of(b, *v[0], "gdp_post_had_quant_i8g") || upd_fused);
        CHECK(issue_of(b, *v[0], "relu2_clamped_had_quant_i8g") ||
              issue_of(b, *v[0], "gemm_nt_q_relu2_had_i8g"));
        CHECK(!issue_of(b, *v[0], "ar_wres_write"));
        CHECK(issue_of(b, *v[0], "ar_rmsnorm_had_quant_i8g") ||
              issue_of(b, *v[0], "ar_wres_write_read_moe_gather_norm_had_quant_i8g"));
        CHECK(!issue_of(b, *v[0], "ar_moe_gather_rmsnorm_had_quant_i8g"));
        for (int rd : {1, 2}) {
            const auto& pass = *v[rd];
            CHECK_EQ(issue_of(b, pass, "logits_gemm") != nullptr, !u2);
            const auto* prop = issue_of(b, pass, "mtp_couple_propose");
            CHECK_EQ(prop != nullptr, coupled);
            const auto* top = issue_of(b, pass, "row_topk");
            CHECK_EQ(top != nullptr, u2 || coupled);
            if (!top) continue;
            const auto* gather = issue_of(b, pass, "all_gather");
            const auto* merge = issue_of(b, pass, "row_topk_merge");
            REQUIRE(gather && merge);
            CHECK(top < gather && gather < merge);
            CHECK_EQ(gather->n, 2 * 8 * 2);
            if (prop) {
                CHECK(merge < prop);
                CHECK_EQ(pint(b.op_of(prop->op), "round"), rd);
            }
            const auto* rerank = issue_of(b, pass, "logit_rerank");
            const char* env = std::getenv("RADIANCE_MTP_RERANK");
            CHECK_EQ(rerank != nullptr, u2 && (!env || std::strcmp(env, "0") != 0));
            if (rerank) CHECK(top < rerank && rerank < gather);
        }
        hist->b.n_draft_out = 0;
        const auto empty = run_passes(b, nemochonk_ktq::step, {hist.get()}, rank, 2);
        CHECK_PASSES(b, empty);
        CHECK(!issue_of(b, *empty[0], "row_topk"));
        CHECK(!issue_of(b, *empty[0], "logits_gemm"));
    }
}

TEST(nemochonk_ktq_declined_fusions_keep_reductions_and_text_only) {
    Chonk f;
    f.kv.m.quant = "exl3";
    RadBuilder b;
    nano_encs(b, true);
    for (const char* name : {"ar_wres_write", "ar_rmsnorm_had_quant_i8g",
                             "wres_read_norm_had_quant_i8g",
                             "wres_read2_norm_had_quant_i8g", "gdp_post_had_quant_i8g",
                             "relu2_clamped_had_quant_i8g"})
        b.refuse.insert(name);
    b.undeclared.insert("logit_rerank");
    auto ctx = build_ctx(0, 2);
    ctx.max_spec = 2;
    ctx.kv_dtype = RAD_F8E4M3;
    ctx.max_ctx = 1048576;
    REQUIRE_EQ(nemochonk_ktq::declare(&b, f.meta(), &ctx), RAD_OK);
    const auto& m = *nemochonk_ktq::models[0];
    CHECK(m.mtp.q2 && !m.mtp.dhead.op_drerank);
    CHECK(m.layers[0].dense.mlp.sharded);
    CHECK(m.layers[0].mix_write.op_ar_fallback);
    CHECK(m.layers[0].ffn_write.op_ar_fallback);
    CHECK(m.mtp_sdsa.scores_s && m.mtp_sdsa.scores_m && m.mtp_sdsa.scores_l);
    CHECK_EQ(m.mtp_sdsa.score_rows, 64);
    auto batch = kit(b, {}, {80, 80});
    const auto v = run_passes(b, nemochonk_ktq::step, {batch.get()}, 0, 2);
    CHECK_PASSES(b, v);
    const auto ops = issued_ops(b, *v[0]);
    // Short physical table, even with a 1M context: it holds no more than topk slots, so r0.7.0's
    // dense bypass selects them all and the indexer scores nothing.
    CHECK_EQ(count_issued(ops, "dsa_token_score"), 0);
    CHECK(count_issued(ops, "sdsa_dense_slots") > 0);
    CHECK_EQ(count_issued(ops, "kv_store_fp8ds"), 1);
    CHECK(count_issued(ops, "wres_read") > 0);
    CHECK(count_issued(ops, "all_reduce") > 1);
    CHECK_EQ(count_issued(ops, "ar_wres_write"), 0);
    // Widen the physical tables past each boundary. Only the long tier needs
    // multiple slices for these 160 rows (64 + 64 + 32).
    for (int pitch : {1025, 4097}) {
        batch->table.resize(2 * pitch);
        for (auto& kv : batch->kv) {
            kv.block_table = batch->table.data();
            kv.block_table_pitch = pitch;
            kv.max_blocks = pitch;
        }
        const auto wider = run_passes(b, nemochonk_ktq::step, {batch.get()}, 0, 2);
        CHECK_PASSES(b, wider);
        const auto list = issued_ops(b, *wider[0]);
        CHECK_EQ(count_issued(list, "dsa_token_score"), pitch == 1025 ? 1 : 3);
        CHECK_EQ(count_issued(list, "dsa_token_select"), pitch == 1025 ? 1 : 3);
    }
    RadArchProbe probe{};
    REQUIRE_EQ(nemochonk_ktq::probe(f.meta(), &probe), RAD_OK);
    CHECK_EQ(probe.enc_merge, 0);
    // Upstream's probe value; the Windows device backend does not chain launches.
    CHECK_EQ(probe.chain_pays, (int)RAD_CHAIN_ALWAYS);
    batch->b.n_mm_rows = 1;
    const auto bad = run_passes(b, nemochonk_ktq::step, {batch.get()}, 0, 2);
    CHECK_EQ(bad[0]->step_fail, std::string("nemochonk_ktq: this plugin serves text only"));
    CHECK(bad[0]->issues.empty());
}

TEST(nemochonk_ktq_h385_legacy_draft_names) {
    Chonk f;
    f.kv.m.quant = "ktq";
    RadBuilder b;
    nano_encs(b, false);
    // Match the H385 directory. Only eight linears and the router have
    // two prefixes. Keep a single prefix for norms and expert banks.
    b.encs.resize(4);
    b.encs.emplace_back("ffn_down.", rad_enc_plain(RAD_BF16));
    const size_t first_legacy = b.encs.size();
    for (const char* leaf : {"attn_idx_wkw", "attn_idx_wq_b", "attn_output", "attn_qkv",
                             "ffn_down_shexp", "ffn_latent_in", "ffn_latent_out", "ffn_up_shexp",
                             "glm_router"})
        b.encs.emplace_back(std::string("mtp.mtp.blk.9.") + leaf + ".weight", rad_enc_plain(RAD_BF16));
    auto ctx = build_ctx(0, 2);
    ctx.max_spec = 2;
    REQUIRE_EQ(nemochonk_ktq::declare(&b, f.meta(), &ctx), RAD_OK);
    for (size_t i = first_legacy; i < b.encs.size(); ++i) {
        const auto& name = b.encs[i].first;
        if (!find_w(b, name.c_str())) std::fprintf(stderr, "missing legacy weight %s\n", name.c_str());
        CHECK(find_w(b, name.c_str()));
    }
    CHECK(find_w(b, "mtp.mtp.blk.9.glm_router.correction"));
    CHECK(find_w(b, "mtp.blk.9.attn_norm.weight"));
    CHECK(!find_w(b, "mtp.blk.9.glm_router.weight"));
}

TEST(nemochonk_ktq_single_and_four_rank_u2) {
    Chonk f;
    f.kv.m.quant = "ktq";
    for (int world : {1, 4}) {
        const int rank = world - 1;
        RadBuilder b;
        nano_encs(b, true);
        // At TP4 the GDP output has 384 input columns per rank, not whole IQ8R groups.
        if (world == 4)
            b.encs.insert(b.encs.begin(), {"gdp_out.", rad_enc_plain(RAD_BF16)});
        auto ctx = build_ctx(rank, world);
        ctx.max_spec = 2;
        REQUIRE_EQ(nemochonk_ktq::declare(&b, f.meta(), &ctx), RAD_OK);
        auto ver = kit(b, {3}, {});
        auto hist = history_pass(b, *ver);
        const auto v = run_passes(b, nemochonk_ktq::step, {ver.get(), hist.get()}, rank, world);
        CHECK_PASSES(b, v);
        CHECK(issue_of(b, *v[1], "row_topk"));
        CHECK_EQ(issue_of(b, *v[1], "row_topk_merge") != nullptr, world == 4);
        CHECK(!issue_of(b, *v[1], "ar_rmsnorm_had_quant_i8g"));
        CHECK(!issue_of(b, *v[0], "ar_wres_write"));
    }
}

TEST(nemochonk_ktq_rejects_invalid_u2_and_missing_coupling_kernel) {
    Chonk f;
    f.kv.m.quant = "ktq";
    auto ctx = build_ctx();
    ctx.max_spec = 2;
    RadBuilder bad;
    nano_encs(bad, true);
    bad.encs.insert(bad.encs.begin(), {"mtp.draft_head.weight", rad_enc_affine(RAD_U2, RAD_F16, 1, 128)});
    CHECK_EQ(nemochonk_ktq::declare(&bad, f.meta(), &ctx), RAD_E_DTYPE);
    RadBuilder no_couple;
    nano_encs(no_couple, true);
    no_couple.undeclared.insert("mtp_couple_propose");
    ctx.draft_coupling = 1;
    CHECK_EQ(nemochonk_ktq::declare(&no_couple, f.meta(), &ctx), RAD_E_UNSUPPORTED);
}

RAD_TEST_MAIN()
