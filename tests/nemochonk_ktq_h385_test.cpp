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
    // o_norm/o_q operands), and radiance-ktq (since r0.7.4) declares its fused o_norm + i8g form there.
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
        // epilogue at group 256 for up to 16 rows (8 before r0.7.7) replaces the activation quant, and the packed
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
            // r0.7.7 splits eh_proj's rows over the ranks and gathers them ahead of the attention, so the
            // shortlist's gather is the one after its top-k.
            const auto* gather = issue_of(b, pass, "all_gather");
            REQUIRE(gather);
            CHECK(gather < top);
            CHECK_EQ(gather->n % (f.kv.m.n_embd / 2), 0);
            for (const auto& i : pass.issues)
                if (&i > top && b.op_of(i.op)->op == "all_gather") { gather = &i; break; }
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

// A plain int8 trunk: every plain linear quantises its own unrotated input from the BF16 plane, so no
// kernel that writes rotated codes may write that input's codes, and the BF16 planes that r0.7.7 leaves out
// for a rotated trunk stay. Without that the declare is refused or the step reads a plane that was never
// made. Three linears stay rotated, at the plain ones' group of 128: the sparse-attention and latent-norm
// inputs always carry rotated codes, so a plain attn_idx_wq_b, attn_output or ffn_latent_out is refused by
// name (before r0.7.7 too).
TEST(nemochonk_ktq_plain_int8_trunk_keeps_its_bf16_planes) {
    Chonk f;
    f.kv.m.quant = "ktq";
    for (int world : {1, 2}) for (int rank = 0; rank < world; ++rank) {
        RadBuilder b;
        nano_encs(b, true);
        const auto rotated = rad_enc_iq8r();
        const auto plain = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
        auto rotated128 = plain;
        rad_enc_copy_str(rotated128.transform, "fwht128");
        for (auto& e : b.encs) {
            if (e.first == "output.weight" || e.first.rfind("mtp.", 0) == 0 ||
                std::memcmp(&e.second, &rotated, sizeof rotated))
                continue;
            const bool fed = e.first == "attn_idx_wq_b." || e.first == "attn_output." ||
                             e.first == "ffn_latent_out.";
            e.second = fed ? rotated128 : plain;
        }
        auto ctx = build_ctx(rank, world);
        ctx.max_spec = 2;
        REQUIRE_EQ(nemochonk_ktq::declare(&b, f.meta(), &ctx), RAD_OK);
        const auto& m = *nemochonk_ktq::models[rank];
        CHECK(m.trunk_i8);
        CHECK(!m.trunk_rot);
        auto ver = kit(b, {3}, {});
        auto hist = history_pass(b, *ver);
        const auto v = run_passes(b, nemochonk_ktq::step, {ver.get(), hist.get()}, rank, world);
        CHECK_PASSES(b, v);
        const rad_buf plain_codes[] = {m.act.q8, m.route.q8, m.ffn_act.q8, m.gdp_wire.o.q8,
                                       m.dense_wire.ff.q8, m.moe_wire.sff.q8};
        for (rad_buf q8 : plain_codes) CHECK(q8 != 0);
        for (const auto& i : v[0]->issues) {
            if (b.op_of(i.op)->op.find("had_") == std::string::npos) continue;
            for (const auto& o : i.opd)
                for (rad_buf q8 : plain_codes) CHECK(o.kind != RAD_OPK_BUF || o.handle != q8);
        }
        CHECK(issue_of(b, *v[0], "quant_act_i8g"));
    }
}

TEST(nemochonk_ktq_h385_pixtral_encoder_and_draft_history) {
    Chonk f;
    f.kv.m.quant = "ktq";
    // One Pixtral layer at Nano width, grouped after the MTP layer.
    f.kv.set("vision_encoder.hidden_size", "2048")
        .set("vision_encoder.num_hidden_layers", "1")
        .set("vision_encoder.num_attention_heads", "16")
        .set("vision_encoder.intermediate_size", "6144")
        .set("vision_encoder.num_channels", "3")
        .set("vision_encoder.patch_size", "14")
        .set("vision_encoder.image_size", "1540")
        .set("vision_encoder.rope_theta", "10000")
        .set("vision_encoder.mm_projector_id", "patch_merge")
        .set("vision_encoder.add_pre_mm_projector_layer_norm", "1")
        .set("vision_encoder.spatial_merge_size", "2");
    RadArchProbe probe{};
    REQUIRE_EQ(nemochonk_ktq::probe(f.meta(), &probe), RAD_OK);
    CHECK_EQ(probe.enc_merge, 4);
    for (int rank : {0, 1}) {
        RadBuilder b;
        nano_encs(b, true);
        auto ctx = build_ctx(rank, 2);
        ctx.max_spec = 2;
        ctx.max_enc_patches = 16;
        REQUIRE_EQ(nemochonk_ktq::declare(&b, f.meta(), &ctx), RAD_OK);
        const auto& m = *nemochonk_ktq::models[rank];
        REQUIRE(m.vision.on && m.trunk_i8 && m.have_mtp && m.mtp.q2);
        CHECK_EQ(b.encoder.modalities, (uint32_t)RAD_MM_IMAGE);
        CHECK_EQ(b.encoder.patch_dim, 588);
        CHECK_EQ(b.encoder.merge, 4);
        CHECK_EQ(b.encoder.n_embd, f.kv.m.n_embd);
        CHECK_EQ(b.encoder.out, m.vision.out);
        const auto* qkv = find_w(b, "v.blk.0.qkv.weight");
        REQUIRE(qkv);
        CHECK_EQ(qkv->d.group.layer, m.s.n_sub + 1);
        CHECK_EQ(qkv->d.access, RAD_ACCESS_PER_REQUEST);
        CHECK_EQ(qkv->d.shard, RAD_SHARD_NONE);

        // Two rows of four patches become two projected embeddings.
        std::vector<uint16_t> pixels(8 * 588);
        int32_t h = 2, w = 4, cu[] = {0, 8};
        int32_t coord[] = {0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 2, 3, 0, 1, 2, 3,
                           2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4};
        RadBatch enc{};
        enc.enc = RAD_MM_IMAGE;
        enc.enc_n_patch = enc.enc_max_seg = 8;
        enc.enc_n_seg = 1;
        enc.enc_pixels = pixels.data();
        enc.enc_coord = coord;
        enc.enc_cu = cu;
        enc.enc_seg_h = &h;
        enc.enc_seg_w = &w;
        RadCtx ec{};
        ec.b = &b;
        ec.batch = &enc;
        ec.rank = rank;
        ec.world = 2;
        nemochonk_ktq::step(&ec, &enc);
        REQUIRE(ec.step_fail.empty());
        /* Only rank 0 runs the vision tower (m.g.rank == 0 guard in nemochonk_ktq::step). */
        if (rank == 0) {
            CHECK(issue_of(b, ec, "pixtral_rope"));
            CHECK(issue_of(b, ec, "pixtral_merge"));
            CHECK(!issue_of(b, ec, "embed_lookup"));
            REQUIRE(!ec.issues.empty());
            CHECK_EQ(ec.issues.back().op, m.vision.project2);
            CHECK_EQ(ec.issues.back().n, 2);
        } else {
            CHECK(ec.issues.empty());
        }

        auto trunk = kit(b, {}, {8});
        auto history = history_pass(b, *trunk);
        auto round = round_pass(b, 1, 2);
        std::vector<uint16_t> rows(2 * 3072);
        int32_t at[] = {2, 3}, shifted[] = {1, 2};
        trunk->b.mm_rows = at;
        history->b.mm_rows = shifted;
        for (auto* pass : {trunk.get(), history.get()}) {
            pass->b.n_mm_rows = 2;
            pass->b.mm_embd = rows.data();
        }
        const auto v = run_passes(b, nemochonk_ktq::step,
                                  {trunk.get(), history.get(), round.get()}, rank, 2);
        CHECK_PASSES(b, v);
        for (int p : {0, 1}) {
            const auto* scatter = issue_of(b, *v[p], "scatter_rows");
            REQUIRE(scatter && !issue_of(b, *v[p], "scatter_rows", 1));
            REQUIRE(scatter > &v[p]->issues.front() && scatter < &v[p]->issues.back());
            CHECK_EQ(scatter[-1].op, p ? m.mtp.op_embed : m.embed);
            // MTP can fold the embedding reduce into its normalization; the history pass uses the
            // prev-hidden fused collective, and r0.7.12's decode weight prefetch is issued beside it first.
            const auto draft_reduce = (m.mtp.op_eh_ar_fused_prev ? m.mtp.op_eh_ar_fused_prev
                                                                 : m.mtp.op_embed_ar);
            const bool eh_prefetch = p && m.mtp.eh_ahead.op &&
                                     v[p]->batch->phase == RAD_PHASE_DECODE &&
                                     v[p]->batch->n_tok <= rad::arch::WeightAhead::kRows;
            REQUIRE(&v[p]->issues.back() - scatter >= (eh_prefetch ? 2 : 1));
            if (eh_prefetch) CHECK_EQ(scatter[1].op, m.mtp.eh_ahead.op);
            CHECK_EQ(scatter[eh_prefetch ? 2 : 1].op, p ? draft_reduce : m.embed_ar);
            REQUIRE_EQ(scatter->opd.size(), (size_t)3);
            CHECK(scatter->opd[0].raw == rows.data());
            CHECK(scatter->opd[1].raw == (p ? shifted : at));
            CHECK_EQ(scatter->opd[2].handle, p ? m.mtp.embedding : m.embd);
        }
        CHECK(!issue_of(b, *v[2], "scatter_rows"));
        history->b.mm_embd = nullptr;
        auto bad = run_passes(b, nemochonk_ktq::step, {history.get()}, rank, 2);
        CHECK(!bad[0]->step_fail.empty() && bad[0]->issues.empty());
    }
    // A zero patch budget must still allow text without declaring the tower.
    RadBuilder text;
    nano_encs(text, true);
    auto ctx = build_ctx();
    REQUIRE_EQ(nemochonk_ktq::declare(&text, f.meta(), &ctx), RAD_OK);
    CHECK(text.encoder_name.empty() && !find_w(text, "v.patch.weight"));
    RadBuilder recoded;
    nano_encs(recoded, true);
    recoded.encs.insert(recoded.encs.begin(), {"v.patch.weight", rad_enc_iq8r()});
    ctx.max_enc_patches = 16;
    CHECK_EQ(nemochonk_ktq::declare(&recoded, f.meta(), &ctx), RAD_E_UNSUPPORTED);
    f.kv.set("vision_encoder.spatial_merge_size", "3");
    CHECK_EQ(nemochonk_ktq::probe(f.meta(), &probe), RAD_E_UNSUPPORTED);
}

TEST(nemochonk_ktq_declined_fusions_keep_reductions_without_a_tower) {
    Chonk f;
    f.kv.m.quant = "exl3";
    RadBuilder b;
    nano_encs(b, true);
    for (const char* name : {"ar_wres_write", "ar_rmsnorm_had_quant_i8g",
                             "wres_read_norm_had_quant_i8g",
                             "wres_read2_norm_had_quant_i8g", "wres_read_had_quant_i8g",
                             "wres_read_had_quant_i8g_dual", "gdp_post_had_quant_i8g",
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
    // Widen the physical tables past each boundary. Decode sharding scores this rank's 80 rows:
    // the medium tier fits in one slice; the long tier's 64-row score plane needs two (64 + 16).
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
        CHECK_EQ(count_issued(list, "dsa_token_score"), pitch == 1025 ? 1 : 2);
        CHECK_EQ(count_issued(list, "dsa_token_select"), pitch == 1025 ? 1 : 2);
    }
    RadArchProbe probe{};
    REQUIRE_EQ(nemochonk_ktq::probe(f.meta(), &probe), RAD_OK);
    CHECK_EQ(probe.enc_merge, 0);
    // Upstream's probe value; the Windows device backend does not chain launches.
    CHECK_EQ(probe.chain_pays, (int)RAD_CHAIN_ALWAYS);
    CHECK(b.encoder_name.empty());
    int32_t at = 1;
    std::vector<uint16_t> row(3072);
    batch->b.n_mm_rows = 1;
    batch->b.mm_rows = &at;
    batch->b.mm_embd = row.data();
    const auto bad = run_passes(b, nemochonk_ktq::step, {batch.get()}, 0, 2);
    CHECK(bad[0]->step_fail.find("declared vision tower") != std::string::npos);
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
