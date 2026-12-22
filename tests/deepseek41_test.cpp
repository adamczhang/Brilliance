/* deepseek41_test.cpp -- DeepSeek-V4.1's declared caches under --kv-cache-dtype, asserted statically
 * against the recording builder of arch_fakes.h. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include <rad_spechub.h>

#include <cstring>
#include <map>
#include <string>

/* ==================================================================== the plugin under test */

/* The step and the chat format are not exercised here. */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../arch/deepseek41/deepseek41.cpp"
#pragma GCC diagnostic pop

namespace {

/* A small DeepSeek-V4.1 in llama.cpp's GGUF keys: three layers at compress ratios 0, r, r (the kv
 * and index source at layer 1), the 512-wide latent and 128-wide index keys the kernels serve,
 * everything else narrow (an expert whole 128 x 128 scale blocks on each of three ranks). Two
 * output groups, so a third rank is attention-zero. One ratio a model: the recording builder has
 * one block size for every group, and a compressed group's must be its ratio. */
struct Ds41Meta {
    std::vector<std::string> k, v;
    std::vector<const char*> kp, vp;
    RadModelMeta meta{};
    /* `vision_cfg`: the config's vision_config stated, as in a container converted without the
     * tower's weights. `dspark`: by default one stage (blk.3) proposing blocks of 3, fed from layers
     * 1 and 2. `n_layer`: layers at ratios 0, r, r, ... (the decode-switch tests take 4).
     * `engram`: an Engram block at layer 1 (2-grams and 3-grams, two heads each, 32 wide). */
    explicit Ds41Meta(int r, bool vision_cfg = false, bool dspark = false, int n_layer = 3,
                      bool engram = false, int stages = 1, int block = 3) {
        std::string ratios = "0";
        for (int l = 1; l < n_layer; ++l) ratios += "," + std::to_string(r);
        const std::string layers = std::to_string(n_layer);
        const std::pair<const char*, const char*> kv[] = {
            { "deepseek41.block_count", layers.c_str() },
            { "deepseek41.embedding_length", "256" },
            { "deepseek41.attention.head_count", "4" },
            { "deepseek41.attention.key_length", "512" },
            { "deepseek41.rope.dimension_count", "64" },
            { "deepseek41.attention.q_lora_rank", "64" },
            { "deepseek41.attention.output_group_count", "2" },
            { "deepseek41.attention.output_lora_rank", "64" },
            { "deepseek41.attention.sliding_window", "128" },
            { "deepseek41.expert_count", "12" },
            { "deepseek41.expert_used_count", "2" },
            { "deepseek41.expert_feed_forward_length", "384" },
            { "deepseek41.hyper_connection.count", "4" },
            { "deepseek41.hyper_connection.sinkhorn_iterations", "3" },
            { "deepseek41.hyper_connection.epsilon", "1e-6" },
            { "deepseek41.attention.indexer.head_count", "4" },
            { "deepseek41.attention.indexer.key_length", "128" },
            { "deepseek41.attention.indexer.top_k", "64" },
            { "deepseek41.attention.compress_rope_freq_base", "160000" },
            { "deepseek41.attention.compress_ratios", ratios.c_str() },
            { "deepseek41.attention.kv_source_layers", "1" },
            { "deepseek41.attention.indexer.source_layers", "1" },
        };
        for (const auto& e : kv) { k.push_back(e.first); v.push_back(e.second); }
        if (vision_cfg) { k.push_back("vision_config.hidden_size"); v.push_back("1152"); }
        if (dspark) {
            const std::string ns = std::to_string(stages), size = std::to_string(block);
            const std::pair<const char*, const char*> dk[] = {
                { "deepseek41.nextn_predict_layers", ns.c_str() },
                { "deepseek41.dspark.block_size", size.c_str() },
                { "deepseek41.dspark.noise_token_id", "5" },
                { "deepseek41.dspark.target_layers", "1,2" },
                { "deepseek41.dspark.markov_rank", "32" },
            };
            for (const auto& e : dk) { k.push_back(e.first); v.push_back(e.second); }
        }
        if (engram) {
            const std::pair<const char*, const char*> ek[] = {
                { "deepseek41.ple.layers", "1" },
                { "deepseek41.ple.ngram_size", "3" },
                { "deepseek41.ple.heads_per_ngram", "2" },
                { "deepseek41.embedding_length_per_layer_input", "32" },
                { "deepseek41.engram.pad_token_id", "0" },
                { "deepseek41.ple.head_vocab_sizes", "16,16,16,16" },
            };
            for (const auto& e : ek) { k.push_back(e.first); v.push_back(e.second); }
        }
        for (size_t i = 0; i < k.size(); ++i) { kp.push_back(k[i].c_str()); vp.push_back(v[i].c_str()); }
        meta.arch_id = "deepseek41";
        meta.n_layers = n_layer;
        meta.n_embd = 256;
        meta.n_head = 4;
        meta.n_head_kv = 1;
        meta.head_dim = 512;
        meta.n_vocab = 1200;
        meta.n_expert = 12;
        meta.n_expert_used = 2;
        meta.n_expert_shared = 1;
        meta.rms_eps = 1e-6f;
        meta.rope_theta = 10000.0f;
        meta.n_kv = (int)kp.size();
        meta.kv_key = kp.data();
        meta.kv_val = vp.data();
    }
};

/* The routed experts as plain bf16 planes: the bf16 grouped GEMMs on the bf16 activation. */
void ds41_encs(RadBuilder& b) {
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    b.encs = { { "ffn_gate_up_exps", plain }, { "ffn_down_exps", plain } };
}

RadBuildCtx ds41_ctx(int kv_dtype, int rank, int world) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = 64;
    c.max_seqs = 2;
    c.max_ctx = 4096;
    c.max_spec = 0;
    c.kv_dtype = kv_dtype;
    return c;
}

/* Ops of a sizing declare at `R` tokens that differ from the real declare's: another op at the same
 * index, or a fixed parameter that moved (a capacity -- qsa_work's work -- may only be no larger),
 * as the core checks them. Each is printed. */
int ops_differing(const RadBuilder& full, const RadBuilder& small, int64_t R) {
    if (small.ops.size() != full.ops.size()) {
        fprintf(stderr, "    R %lld: %zu ops, real %zu\n", (long long)R, small.ops.size(), full.ops.size());
        return 1;
    }
    int differ = 0;
    for (size_t i = 0; i < full.ops.size(); ++i) {
        if (small.ops[i].op != full.ops[i].op) {
            fprintf(stderr, "    R %lld: op %zu is '%s', real '%s'\n", (long long)R, i, small.ops[i].op.c_str(),
                    full.ops[i].op.c_str());
            ++differ;
            continue;
        }
        if (small.ops[i].p.size() != full.ops[i].p.size()) {
            ++differ;
            continue;
        }
        for (size_t k = 0; k < full.ops[i].p.size(); ++k) {
            const RecParam& a = full.ops[i].p[k];
            const RecParam& b = small.ops[i].p[k];
            if (a.kind == RAD_P_RANGE) continue;
            if (full.ops[i].op == "qsa_work" && a.key == "work" && b.ival <= a.ival) continue;
            if (a.ival != b.ival || a.sval != b.sval || a.dval != b.dval) {
                fprintf(stderr, "    R %lld: op %zu '%s' param '%s': %lld real, %lld small\n", (long long)R, i,
                        full.ops[i].op.c_str(), a.key.c_str(), a.ival, b.ival);
                ++differ;
            }
        }
    }
    return differ;
}

}  // namespace

/* --kv-cache-dtype fp8 narrows the compressed latent and index-key groups alone to block-scaled
 * E4M3 entries: each group is E4M3 at the entry's bytes (544 latent, 144 index keys, over 2r halves
 * of the r slots of a block), every entry_store packs in its group's format and every reader
 * (attn_sparse_sink at ratio > 0, index_score) names it. The window and the compressor's tail keep
 * bf16 and f32, and bf16 (or no dtype) declares the bf16 groups with no format anywhere. The
 * attention-zero rank (rank 2 of 3: two output groups) declares the same groups and stores. */
TEST(ds41_fp8_kv_cache_narrows_the_latent_and_index_groups_only) {
    for (int r : { 1, 2 })
    for (int world : { 1, 3 })
        for (int kv_dtype : { (int)RAD_DT_INVALID, (int)RAD_BF16, (int)RAD_F8E4M3 }) {
            Ds41Meta dm(r);
            const bool narrow = kv_dtype == RAD_F8E4M3;
            const int rank = world - 1;
            RadBuilder b;
            b.kv_block = r;
            ds41_encs(b);
            const RadBuildCtx build = ds41_ctx(kv_dtype, rank, world);
            int rc = RAD_OK;
            const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
            if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
            REQUIRE_EQ(rc, RAD_OK);
            std::map<std::string, const RecKV*> groups;
            for (const auto& g : b.kv_groups) groups[g.name] = &g;
            {
                const std::string cn = "kv_compressed_r" + std::to_string(r);
                const std::string in = "kv_index_r" + std::to_string(r);
                REQUIRE(groups.count(cn) && groups.count(in));
                const RecKV* cg = groups[cn];
                const RecKV* ig = groups[in];
                CHECK_EQ(cg->d.dtype, narrow ? (uint32_t)RAD_F8E4M3 : (uint32_t)RAD_BF16);
                CHECK_EQ(cg->d.head_dim, (narrow ? 544 : 512) / r / 2);
                CHECK_EQ(ig->d.dtype, narrow ? (uint32_t)RAD_F8E4M3 : (uint32_t)RAD_BF16);
                CHECK_EQ(ig->d.head_dim, (narrow ? 144 : 128) / r / 2);
            }
            REQUIRE(groups.count("kv_window"));
            CHECK_EQ(groups["kv_window"]->d.dtype, (uint32_t)RAD_BF16);
            if (r > 1) {           /* the compressor's ring of a ratio above 1 */
                REQUIRE(groups.count("kv_comp_tail_r2"));
                CHECK_EQ(groups["kv_comp_tail_r2"]->d.dtype, (uint32_t)RAD_F32);
            }
            int lat_st = 0, idx_st = 0, attn_c = 0, attn_w = 0, scores = 0, bad = 0;
            for (const auto& o : b.ops) {
                if (o.op == "entry_store") {
                    const long long n = pint(&o, "n");
                    const std::string want = !narrow ? "<absent>" : (n == 512 ? "e4m3_e4m3_16" : "e4m3_ue8m0_32");
                    lat_st += n == 512;
                    idx_st += n == 128;
                    if (pstr(&o, "format") != want) ++bad;
                } else if (o.op == "attn_sparse_sink") {
                    const bool comp = pint(&o, "ratio") > 0;
                    (comp ? attn_c : attn_w) += 1;
                    if (pstr(&o, "latent_format") != (narrow && comp ? "e4m3_e4m3_16" : "<absent>")) ++bad;
                } else if (o.op == "index_score") {
                    ++scores;
                    if (pstr(&o, "key_format") != (narrow ? "e4m3_ue8m0_32" : "<absent>")) ++bad;
                }
            }
            CHECK_EQ(bad, 0);
            CHECK_EQ(lat_st, 1);   /* one store a kv source (layer 1) */
            CHECK_EQ(idx_st, 1);
            if (rank == 0) {       /* an attention rank reads them: 2 compressing layers, 1 window-only,
                                    * the index source's runs of rows scored */
                CHECK_EQ(attn_c, 2);
                CHECK_EQ(attn_w, 1);
                CHECK(scores >= 1);
            }
            bool noted = false;
            for (const auto& n : b.notes) noted |= n.find("KV cache fp8") != std::string::npos;
            CHECK_EQ(noted, narrow);
        }
}

/* Text-only serving (max_enc_patches 0, which the engine sets when the container has no tower's
 * weights) declares no image-span router correction, even when the metadata states a
 * vision_config: such a container carries no exp_probs_b_vl, and its routers read the text bias. */
TEST(ds41_text_only_serving_declares_no_image_span_router_bias) {
    for (bool vision_cfg : { false, true }) {
        Ds41Meta dm(2, vision_cfg);
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 1);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        int text = 0, image = 0;
        for (const auto& w : b.weights) {
            const std::string& n = w.name;
            const auto ends = [&](const char* t) {
                const size_t m = std::strlen(t);
                return n.size() >= m && n.compare(n.size() - m, m, t) == 0;
            };
            text += ends(".glm_router.correction");
            image += ends(".glm_router.correction_vl");
        }
        CHECK(text > 0);
        CHECK_EQ(image, 0);
    }
}

/* Only the routed weights change. The two IQR GEMMs need separate rotated int8 pairs:
 * gate_up reads token rows, down reads the clamped product in sorted top-k rows. */
TEST(ds41_tp2_tp4_routed_activations_follow_the_expert_encoding) {
    RadEncoding tq{};
    rad_enc_clear(&tq);
    rad_enc_copy_str(tq.scheme, "trellis");
    rad_enc_add_plane(&tq, "codes", RAD_U2, 1, 1);
    rad_enc_add_plane(&tq, "scale", RAD_F32, 1, 0);
    const int tt = rad_enc_add_table(&tq, "trellis", RAD_I8, 1 << 16, 1);
    tq.plane[tt].block[0] = 128;
    rad_enc_add_table(&tq, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&tq, "scale.col", RAD_F32, 0, 128);
    rad_enc_copy_str(tq.transform, "fwht128");
    REQUIRE(rad_enc_valid(&tq));

    Ds41Meta dm(2);
    MetaKV mk(dm.meta);
    mk.set("deepseek41.expert_count", "16");   /* even whole experts on every rank */
    mk.m.n_expert = 16;
    mk.set("deepseek41.expert_feed_forward_length", "1024");
    mk.set("deepseek41.attention.output_group_count", "4");
    const int gemms = 2 * (int)mk.m.n_layers;
    for (int world : { 2, 4 })
    for (int rank = 0; rank < world; ++rank)
    for (bool iqr : { false, true }) {
        RadBuilder b;
        b.kv_block = 2;
        const RadEncoding routed = iqr ? tq : rad_enc_plain(RAD_BF16);
        b.encs = { { "ffn_gate_up_exps", routed }, { "ffn_down_exps", routed },
                   { "", rad_enc_plain(RAD_BF16) } };
        const RadBuildCtx build = ds41_ctx(RAD_BF16, rank, world);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, mk.meta(), &build); });
        if (rc != RAD_OK) {
            std::fprintf(stderr, "    TP%d rank %d %s: %s\n", world, rank, iqr ? "IQR" : "bf16", err.c_str());
            CHECK_EQ(rc, RAD_OK);
            continue;
        }
        CHECK_EQ(count_op(b, "moe_gemm"), iqr ? 0 : gemms);
        CHECK_EQ(count_op(b, "moe_gemm_q"), iqr ? gemms : 0);
        CHECK_EQ(count_op(b, "had_quant_act_i8g"), iqr ? gemms : 0);

        auto dec = kit(b, { 1 }, {});
        auto pre = kit(b, {}, { 8 }, 0);
        const auto steps = run_passes(b, deepseek41::step, { dec.get(), pre.get() }, rank, world);
        REQUIRE(steps_ok(steps));
        for (const auto& step : steps) {
            int seen = 0;
            const RecIssue* quant = nullptr;
            for (const auto& issue : step->issues) {
                const RecOp* op = b.op_of(issue.op);
                if (!op) continue;
                if (op->op == "had_quant_act_i8g") quant = &issue;
                if (op->op != "moe_gemm" && op->op != "moe_gemm_q") continue;
                const bool gate = seen++ % 2 == 0;
                CHECK_EQ(op->op, iqr ? "moe_gemm_q" : "moe_gemm");
                CHECK_EQ(pstr(op, "a_order"), gate ? "token" : "sorted");
                CHECK_EQ(pstr(op, "dtype"), iqr ? "i8a8h" : "bf16");
                CHECK_EQ(pint(op, "K"), gate ? 256 : 1024);
                REQUIRE(issue.opd.size() >= 2);
                if (iqr) {
                    REQUIRE(quant && quant->opd.size() >= 3);
                    CHECK_EQ(pint(b.op_of(quant->op), "n"), pint(op, "K"));
                    CHECK_EQ(pint(b.op_of(quant->op), "group"), 128);
                    CHECK_EQ(pint(op, "a_group"), 128);
                }
                for (int j = 0; j < (iqr ? 2 : 1); ++j) {
                    const RadOperand& a = issue.opd[j];
                    REQUIRE(a.kind == RAD_OPK_BUF && a.handle && a.handle <= b.bufs.size());
                    CHECK(in(op->reads, a.handle));
                    const uint32_t dtype = !iqr ? RAD_BF16 : j ? RAD_F32 : RAD_I8;
                    CHECK_EQ(b.bufs[a.handle - 1].d.dtype, dtype);
                    CHECK_EQ(a.rows, gate ? issue.n : issue.n * mk.m.n_expert_used);
                    if (!iqr) continue;
                    const RadOperand& out = quant->opd[j + 1];
                    CHECK(out.kind == RAD_OPK_BUF && in(b.op_of(quant->op)->writes, out.handle));
                    CHECK_EQ(a.handle, out.handle);
                    CHECK_EQ(a.offset, out.offset);
                    CHECK_EQ(a.rows, out.rows);
                }
                quant = nullptr;
            }
            CHECK_EQ(seen, gemms);
        }
    }
}

/* The file stager reads a routed layer's file-tier experts by the layer's routing counts, copied
 * back at its first expert op from the buffer the last route report named. It takes them only from
 * a RAD_BUF_PERSIST buffer, whose address is the same in every pass (Ctx::route_counts_device), and
 * reads every layer whole otherwise: all of a rank's on-disk experts, every decode step. The trunk's
 * counts are declared persistent, at one rank and at three. */
TEST(ds41_routing_counts_are_persistent_so_the_file_stager_reads_only_what_routes) {
    for (int world : { 1, 3 }) {
        Ds41Meta dm(2);
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, world - 1, world);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        int n = 0;
        for (const auto& buf : b.bufs) {
            const std::string& s = buf.name;
            const std::string tail = "expert_counts";
            if (s.size() < tail.size() || s.compare(s.size() - tail.size(), tail.size(), tail) != 0)
                continue;
            CHECK_EQ(buf.d.kind, (int)RAD_BUF_PERSIST);
            ++n;
        }
        CHECK(n >= 1);
    }
}

/* Only bf16 and fp8 caches are served; the probe says fp8 is one. */
TEST(ds41_kv_cache_dtypes_other_than_bf16_and_fp8_are_refused) {
    Ds41Meta dm(2);
    for (int kv_dtype : { (int)RAD_I8, (int)RAD_F16 }) {
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(kv_dtype, 0, 1);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        CHECK_EQ(rc, RAD_E_UNSUPPORTED);
        CHECK(err.find("--kv-cache-dtype") != std::string::npos);
    }
    RadArchProbe pb{};
    REQUIRE_EQ(deepseek41::probe(&dm.meta, &pb), RAD_OK);
    CHECK_EQ(pb.kv_fp8_ok, 1);
}

/* The engine's arena levels declare again at a smaller max_tok (RadBuildCtx::shape_probe): the
 * plugin offers it (probe), a sizing declare leaves the real declare's model in place (the step
 * reads it), names the same buffers with the same widths and no more rows, and keeps the
 * compressor's work rows (comp_stage, comp_page, comp_bpos and the compressed rows the step issues
 * at the real m.work) at their full height. */
TEST(ds41_sizing_declares_keep_the_real_model_and_the_work_rows) {
    {
        Ds41Meta dm(2);
        RadArchProbe pb{};
        REQUIRE_EQ(deepseek41::probe(&dm.meta, &pb), RAD_OK);
        CHECK_EQ(pb.shape_probe_ok, 1);
    }
    for (int world : { 1, 3 }) {
        Ds41Meta dm(2);
        const int rank = world - 1;
        RadBuildCtx c = ds41_ctx(RAD_BF16, rank, world);
        c.max_tok = 512;
        RadBuilder full;
        full.kv_block = 2;
        ds41_encs(full);
        REQUIRE_EQ(deepseek41::declare(&full, &dm.meta, &c), RAD_OK);
        const deepseek41::Model* real = deepseek41::models[rank].get();
        REQUIRE(real != nullptr);
        const int64_t work = real->work;
        CHECK_EQ(work, (int64_t)(512 + 2));
        for (int64_t R : { 64, 256 }) {
            RadBuildCtx q = c;
            q.max_tok = R;
            q.shape_probe = 1;
            RadBuilder small;
            small.kv_block = 2;
            ds41_encs(small);
            REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &q), RAD_OK);
            CHECK(deepseek41::models[rank].get() == real);
            CHECK_EQ(real->work, work);
            CHECK_EQ(real->g.max_tok, (int64_t)512);
            REQUIRE_EQ(small.bufs.size(), full.bufs.size());
            int smaller = 0;
            for (size_t i = 0; i < full.bufs.size(); ++i) {
                const RecBuf& a = full.bufs[i];
                const RecBuf& b = small.bufs[i];
                CHECK_EQ(a.name, b.name);
                CHECK_EQ(a.d.rank, b.d.rank);
                CHECK_EQ(a.d.kind, b.d.kind);
                for (uint32_t d = 1; d < a.d.rank; ++d) CHECK_EQ(b.d.shape[d], a.d.shape[d]);
                if (a.d.rank > 0) {
                    CHECK(b.d.shape[0] <= a.d.shape[0]);
                    smaller += b.d.shape[0] < a.d.shape[0];
                }
                for (const char* w : { "comp_stage", "comp_page", "comp_bpos", "comp_pooled", "comp_latent",
                                       "comp_latent_normed", "index_k", "index_k_normed" })
                    if (a.name.find(w) != std::string::npos && a.name.size() - a.name.find(w) == std::strlen(w))
                        CHECK_EQ(b.d.shape[0], a.d.shape[0]);
            }
            CHECK(smaller > 0);
        }
        /* the step still runs on the real model after the sizing declares */
        auto k = kit(full, { 1, 1 }, { 30 });
        auto passes = run_passes(full, deepseek41::step, { k.get() }, rank, world);
        CHECK(steps_ok(passes));
    }
}

TEST(ds41_split_index_preserves_run_ownership_and_gather_order) {
    for (int world : { 2, 3, 4, 6 }) for (int rank = 0; rank < world; ++rank) {
        Ds41Meta dm(1);
        dm.meta.n_expert = 24;
        for (size_t i = 0; i < dm.k.size(); ++i) {
            if (dm.k[i] == "deepseek41.attention.output_group_count") dm.vp[i] = "4";
            if (dm.k[i] == "deepseek41.expert_count") dm.vp[i] = "24";
            if (dm.k[i] == "deepseek41.attention.indexer.top_k") dm.vp[i] = "512";
        }
        RadBuildCtx c = ds41_ctx(RAD_F8E4M3, rank, world);
        c.max_tok = 8192;
        c.max_ctx = 262144;
        RadBuilder b;
        b.kv_block = 1;
        ds41_encs(b);
        REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
        const auto& m = *deepseek41::models[rank];
        const auto& L = m.layers[1];
        const int aw = (int)m.aw;
        REQUIRE(L.i_join && m.sel_part);
        REQUIRE_EQ(m.irows, 256);
        RadBuildCtx probe = c;
        probe.max_tok = 256;
        probe.shape_probe = 1;
        RadBuilder small;
        small.kv_block = 1;
        ds41_encs(small);
        REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &probe), RAD_OK);
        CHECK_EQ(ops_differing(b, small, 256), 0);
        for (int t : { 1024, 2048, 2049, 4096, 8192 }) {
            auto k = kit(b, {}, { t });
            const auto steps = run_passes(b, deepseek41::step, { k.get() }, rank, world);
            REQUIRE(steps_ok(steps));
            const int passes = (t == 2048 || t == 4096 || t == 8192)
                                   ? (t + aw * 1024 - 1) / (aw * 1024)
                                   : 0;
            const int part = passes ? t / (aw * passes) : 0;
            int joins = 0, scores = 0, selected = 0;
            for (const auto& issue : steps[0]->issues) {
                if (issue.op == L.i_join) {
                    CHECK_EQ(issue.n, part * 512);
                    CHECK_EQ(issue.opd[1].offset, joins * part * aw * 512);
                    CHECK_EQ(issue.opd[1].rows, world * part);
                    if (rank < aw) CHECK_EQ(selected, (joins + 1) * part);
                    ++joins;
                }
                if (passes && rank < aw && issue.op == L.i_topk) {
                    CHECK_EQ(issue.opd.back().handle, m.sel_part);
                    CHECK_EQ(issue.opd.back().offset, (selected % part) * 512);
                    selected += (int)issue.n;
                }
                if (std::find(L.i_runs.begin(), L.i_runs.end(), issue.op) != L.i_runs.end()) {
                    if (passes) {
                        const int p = (joins * aw + rank) * (part / 256) + scores % (part / 256);
                        REQUIRE(p < (int)L.i_runs.size());
                        CHECK_EQ(issue.op, L.i_runs[(size_t)p]);
                    }
                    ++scores;
                }
            }
            CHECK_EQ(joins, passes);
            CHECK_EQ(scores, rank >= aw ? 0 : passes ? t / (256 * aw) : (t + 255) / 256);
        }
    }
}

/* The core compares a sizing declare's ops with the real declare's: the same op at every index, and
 * the same fixed parameters (a capacity -- qsa_work's work -- may only be no larger). At a deep
 * context the indexer scores a step in several runs, one index_score op each; a smaller max_tok must
 * name the same runs. */
TEST(ds41_sizing_declares_name_the_real_graph_at_a_deep_context) {
    Ds41Meta dm(2);
    const int world = 1, rank = 0;
    RadBuildCtx c = ds41_ctx(RAD_BF16, rank, world);
    c.max_tok = 1024;
    c.max_ctx = 524288;   /* 262145 compressed rows: 256-row index runs, four a 1024-token step */
    RadBuilder full;
    full.kv_block = 2;
    ds41_encs(full);
    REQUIRE_EQ(deepseek41::declare(&full, &dm.meta, &c), RAD_OK);
    CHECK(deepseek41::models[rank]->iparts > 1);
    for (int64_t R : { 256, 512 }) {
        RadBuildCtx q = c;
        q.max_tok = R;
        q.shape_probe = 1;
        RadBuilder small;
        small.kv_block = 2;
        ds41_encs(small);
        REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &q), RAD_OK);
        CHECK_EQ(ops_differing(full, small, R), 0);
        REQUIRE_EQ(small.bufs.size(), full.bufs.size());
        for (size_t i = 0; i < full.bufs.size(); ++i) {
            for (uint32_t d = 1; d < full.bufs[i].d.rank; ++d)
                CHECK_EQ(small.bufs[i].d.shape[d], full.bufs[i].d.shape[d]);
            if (full.bufs[i].d.rank > 0) CHECK(small.bufs[i].d.shape[0] <= full.bufs[i].d.shape[0]);
        }
    }
}

/* With 65537 compressed positions the real score plane holds 1023 rows. A
 * smaller step fits in one run, but must still declare the full op list. */
TEST(ds41_score_plane_follows_the_arena_level_up_to_one_run) {
    Ds41Meta dm(2);
    RadBuildCtx c = ds41_ctx(RAD_F8E4M3, 0, 1);
    c.max_tok = 4096;
    c.max_ctx = 131072;
    RadBuilder full;
    full.kv_block = 2;
    ds41_encs(full);
    REQUIRE_EQ(deepseek41::declare(&full, &dm.meta, &c), RAD_OK);
    const auto* real = deepseek41::models[0].get();
    REQUIRE(real && real->iparts > 1 && real->irows > 256);
    const RecBuf* plane = find_b(full, "index_score");
    REQUIRE(plane);
    CHECK_EQ(plane->d.shape[0], real->irows);
    for (int64_t rows : { 256, 1024 }) {
        RadBuildCtx q = c;
        q.max_tok = rows;
        q.shape_probe = 1;
        RadBuilder small;
        small.kv_block = 2;
        ds41_encs(small);
        REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &q), RAD_OK);
        CHECK_EQ(ops_differing(full, small, rows), 0);
        const RecBuf* score = find_b(small, "index_score");
        REQUIRE(score);
        CHECK_EQ(score->d.shape[0], std::min(rows, real->irows));
        CHECK_EQ(score->d.shape[1], plane->d.shape[1]);
        CHECK(deepseek41::models[0].get() == real);
    }
}

/* With the DSpark drafter on, sizing declares are taken too. The query pass's planes (block rows a
 * drafting sequence, Q of them) keep the real height at every level the core asks for (none is
 * below max_seqs * (1 + depth) rows, so none is below Q); the context pass's planes follow the
 * step's rows like the trunk's; and the graph is the real one. */
TEST(ds41_sizing_declares_with_the_drafter_keep_its_query_planes) {
    for (int world : { 1, 3 }) {
        Ds41Meta dm(2, false, true);
        const int rank = world - 1;
        RadBuildCtx c = ds41_ctx(RAD_BF16, rank, world);
        /* Q = 32 x 3 = 96 query rows. The levels are the ones the core asks for here: from
         * max_seqs * (1 + depth) = 128 rows rounded up to a power of two, at least 256, then x4
         * below max_tok (Engine::probe_arena_levels); a level below Q never comes. */
        c.max_tok = 2048;
        c.max_seqs = 32;
        c.max_spec = 3;
        RadBuilder full;
        full.kv_block = 2;
        ds41_encs(full);
        REQUIRE_EQ(deepseek41::declare(&full, &dm.meta, &c), RAD_OK);
        const deepseek41::Model* real = deepseek41::models[rank].get();
        REQUIRE(real != nullptr);
        REQUIRE(real->dsp.on);
        CHECK_EQ(real->dsp.Q, (int64_t)96);
        for (int64_t R : { 256, 1024 }) {
            RadBuildCtx q = c;
            q.max_tok = R;
            q.shape_probe = 1;
            RadBuilder small;
            small.kv_block = 2;
            ds41_encs(small);
            REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &q), RAD_OK);
            CHECK(deepseek41::models[rank].get() == real);
            REQUIRE(deepseek41::probe_model != nullptr);
            CHECK(deepseek41::probe_model->dsp.on);
            CHECK_EQ(deepseek41::probe_model->dsp.Q, real->dsp.Q);
            CHECK_EQ(ops_differing(full, small, R), 0);
            REQUIRE_EQ(small.bufs.size(), full.bufs.size());
            int query = 0, context = 0;
            for (size_t i = 0; i < full.bufs.size(); ++i) {
                const RecBuf& a = full.bufs[i];
                const RecBuf& b = small.bufs[i];
                CHECK_EQ(a.name, b.name);
                for (uint32_t d = 1; d < a.d.rank; ++d) CHECK_EQ(b.d.shape[d], a.d.shape[d]);
                if (a.d.rank == 0 || a.name.find("dspark_") == std::string::npos) continue;
                bool ctx_rows = false;
                for (const char* w : { "dspark_src", "dspark_main", "dspark_main_normed", "dspark_ctx_kv",
                                       "dspark_ctx_kv_normed" })
                    ctx_rows = ctx_rows || (a.name.size() >= std::strlen(w) &&
                                            a.name.compare(a.name.size() - std::strlen(w), std::strlen(w), w) == 0);
                if (ctx_rows) {
                    CHECK_EQ(b.d.shape[0], (int64_t)R);
                    ++context;
                } else {
                    CHECK_EQ(b.d.shape[0], a.d.shape[0]);
                    ++query;
                }
            }
            CHECK(query > 0);
            CHECK(context > 0);
        }
    }
}

/* DSpark's context and query use different row ranges. Expand the device-only chains back to
 * their single ops and compare both passes with the separate-op trace, including every row
 * count. Exercise missing declarations (libref), resolution failures, and partial coverage. */
TEST(ds41_dspark_fuses_only_resolved_chains_and_preserves_all_rows) {
    const char* names[] = { "rmsnorm_rope_roundtrip", "rope_rows_roundtrip", "mhc_collapse_rmsnorm" };
    using Trace = std::vector<std::pair<std::string, int64_t>>;
    for (int world : { 1, 3, 6 }) {
        for (int rank = 0; rank < world; ++rank) {
            Trace stock[2];
            const int stages = world == 6 ? 3 : 1, block = world == 6 ? 5 : 3;
            for (int mask : { 0, 1, 2, 4, 7, 8 }) {
                Ds41Meta dm(2, false, true, 3, false, stages, block);
                RadBuilder b;
                b.kv_block = 2;
                ds41_encs(b);
                for (int i = 0; i < 3; ++i) {
                    if (mask == 8) b.refuse.insert(names[i]);
                    else if (!(mask & (1 << i))) b.undeclared.insert(names[i]);
                }
                auto c = ds41_ctx(RAD_BF16, rank, world);
                c.max_spec = block;
                REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
                const auto& m = *deepseek41::models[rank];
                REQUIRE(m.dsp.on);
                const auto trunk = kit(b, {}, { 12, 8 }, 0);
                const auto context = context_pass(b, *trunk);
                const auto query = query_pass(b, 2, block, block);
                const auto passes = run_passes(b, deepseek41::step, { context.get(), query.get() }, rank, world);
                REQUIRE(steps_ok(passes));
                for (int pass : { 0, 1 }) {
                    Trace expanded;
                    int fused[3]{};
                    for (const auto& issue : passes[pass]->issues) {
                        const RecOp* op = b.op_of(issue.op);
                        REQUIRE(op && op->resolved);
                        const auto emit = [&](const char* name) { expanded.emplace_back(name, issue.n); };
                        if (op->op == names[0] || op->op == names[1]) {
                            const bool key = op->op == names[0];
                            ++fused[key ? 0 : 1];
                            CHECK_EQ(issue.n, pass ? 2 * block : 20);
                            REQUIRE(param(op, "M") != nullptr);
                            CHECK_EQ(param(op, "M")->ihi, pass ? m.dsp.Q : c.max_tok);
                            CHECK_EQ(pint(op, "inverse"), key ? 0 : 1);
                            REQUIRE_EQ(issue.opd.size(), key ? (size_t)5 : (size_t)3);
                            const auto& d = m.dsp;
                            CHECK_EQ(issue.opd[0].handle, !key ? d.o : pass ? d.kv_ : d.ckv);
                            if (key) CHECK_EQ(issue.opd[2].handle, pass ? d.kvn : d.ckvn);
                            CHECK(issue.opd.back().raw == passes[pass]->batch->positions);
                            CHECK_EQ(pint(op, "block"), 32);
                            CHECK(pstr(op, "format") == "fp8_e4m3");
                            CHECK(pstr(op, "scale") == "ue8m0");
                            if (key) emit("rmsnorm");
                            emit("ds41_rope_rows");
                            emit("quant_roundtrip");
                        } else if (op->op == names[2]) {
                            ++fused[2];
                            CHECK_EQ(issue.n, 2 * block);
                            REQUIRE_EQ(issue.opd.size(), (size_t)5);
                            const auto& d = m.dsp;
                            const bool ffn = issue.opd[4].handle == d.act.x;
                            CHECK_EQ(issue.opd[0].handle, ffn ? d.h1 : d.h0);
                            CHECK_EQ(issue.opd[1].handle, ffn ? d.pre_a : d.pre_f);
                            CHECK_EQ(issue.opd[2].handle, d.x);
                            emit("mhc_collapse");
                            emit("rmsnorm");
                        } else {
                            emit(op->op.c_str());
                        }
                    }
                    CHECK_EQ(fused[0], !m.zero && (mask & 1) ? stages : 0);
                    CHECK_EQ(fused[1], pass && !m.zero && (mask & 2) ? stages : 0);
                    /* Brilliance's DSpark folds each collapse that follows a sublayer's mhc_post
                     * into post_collapse_norm (deepseek41.cpp dsp_stage_ops and the final norm),
                     * which stock 2.11 leaves as collapse + rmsnorm. Only the first stage's
                     * attention collapse is left for mhc_collapse_rmsnorm, and none when the
                     * attention is zero; the trace check below still proves the same work. */
                    CHECK_EQ(fused[2], pass && (mask & 4) ? (m.zero ? 0 : 1) : 0);
                    if (mask == 0) stock[pass] = expanded;
                    else CHECK(expanded == stock[pass]);
                }
            }
        }
    }
}

RAD_TEST_MAIN()

/* ==================================================================== opt-in decode switches */
namespace {

/* A declare of the 4-layer model (kv and index source at layer 1) on `rank` of `world`, and a decode
 * and a prefill step over it. */
struct StepRun {
    RadBuilder b;
    int rc = RAD_OK;
    std::unique_ptr<Kit> dec, pre;
    std::vector<std::unique_ptr<RadCtx>> steps;
    StepRun(int rank, int world, bool engram = false) {
        Ds41Meta dm(2, false, false, 4, engram);
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, rank, world);
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        if (rc != RAD_OK) { std::fprintf(stderr, "%s", err.c_str()); return; }
        dec = kit(b, { 1, 1 }, {});
        pre = kit(b, {}, { 8 }, 0);
        steps = run_passes(b, deepseek41::step, { dec.get(), pre.get() }, rank, world);
    }
    uint64_t hash() const { return graph_hash(b) ^ issue_hash(b, steps, { dec.get(), pre.get() }); }
    /* The step lint's findings with every number dropped: the stock step already has some under
     * the recording builder, so a switch is held to adding no new kind. */
    std::set<std::string> lint() const {
        std::set<std::string> out;
        for (std::string f : lint_step(b, view(steps))) {
            f.erase(std::remove_if(f.begin(), f.end(), [](char ch) { return ch >= '0' && ch <= '9'; }), f.end());
            out.insert(f);
        }
        return out;
    }
};
/* Findings in `got` that `stock` does not have, printed; their count. */
size_t new_lint(const std::set<std::string>& got, const std::set<std::string>& stock) {
    size_t n = 0;
    for (const auto& f : got)
        if (!stock.count(f) && ++n <= 12) std::fprintf(stderr, "    new lint: %s\n", f.c_str());
    return n;
}

}  // namespace

/* Two output groups leave the third rank without any attention heads.
 * Neither its trunk nor its block drafter reads rotary positions. */
TEST(ds41_attention_zero_omits_rotary_tables) {
    for (int rank : { 0, 2 }) {
        Ds41Meta dm(2, false, true);
        RadBuildCtx c = ds41_ctx(RAD_BF16, rank, 3);
        c.max_spec = 3;
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
        const bool attention = rank == 0;
        CHECK_EQ(find_b(b, "rope_window") != nullptr, attention);
        CHECK_EQ(find_b(b, "rope_compressed") != nullptr, attention);
        auto trunk = kit(b, {}, { 8 }, 0);
        auto ctx = context_pass(b, *trunk);
        auto query = query_pass(b, 1, 3, 3);
        auto passes = run_passes(b, deepseek41::step, { trunk.get(), ctx.get(), query.get() }, rank, 3);
        REQUIRE(steps_ok(passes));
        REQUIRE_EQ(passes.size(), (size_t)3);
        for (const auto& pass : passes)
            CHECK_EQ(issue_of(b, *pass, "rope_table") != nullptr, attention);
    }
}

/* The fused all-reduce + post + collapse at three ranks, against the separate all-reduce (ar_pcn3
 * cleared): every world but three declares and issues the same program either way, and four ranks
 * fuse either way. On three ranks the fused op is declared on the layers a four-rank declare has it on, on every
 * rank (a collective: the attention-zero rank launches it too); the layer before each hands it its
 * MoE all-reduce on every step inside the fused row cap, so such a step issues one launch a fused
 * layer fewer (two on the attention-zero rank, whose post and collapse it also is), and a wider
 * prefill issues the stock ops. Every layer's attention all-reduce goes the same way into the
 * ffn side's post + collapse + norm, on every rank: one more launch a layer fewer. */
TEST(ds41_ar_pcn3_fuses_at_three_ranks_where_tp4_does) {
    struct Pcn3 {
        explicit Pcn3(bool on) { deepseek41::ar_pcn3 = on; }
        ~Pcn3() { deepseek41::ar_pcn3 = true; }
    };
    const std::string fused = "ar_mhc_post_collapse_rmsnorm", plain = "mhc_post_collapse_rmsnorm";

    /* four ranks: where the fused op is declared, and that the three-rank choice changes nothing there */
    bool tp4[4] = {};
    uint64_t hash4[2] = {};
    for (int on = 0; on < 2; ++on) {
        Pcn3 p(on != 0);
        Ds41Meta dm(2, false, false, 4);
        MetaKV mk(dm.meta);   /* an even count of whole experts a rank */
        mk.set("deepseek41.expert_count", "16");
        mk.m.n_expert = 16;
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 4);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, mk.meta(), &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        hash4[on] = graph_hash(b);
        const auto& m = *deepseek41::models[0];
        for (int l = 0; l < 4; ++l) {
            tp4[l] = m.layers[(size_t)l].ar_pcn_a != 0;
            const int64_t want_rows = (l + 1 < 4 && m.layers[(size_t)(l + 1)].ar_pcn_a) ? 32 : 0;
            CHECK_EQ(m.layers[(size_t)l].moe.ar_out_rows, want_rows);
        }
    }
    CHECK_EQ(hash4[0], hash4[1]);
    CHECK(!tp4[0] && tp4[1] && tp4[2] && tp4[3]);

    for (int world : { 1, 3 }) {
        for (int rank = 0; rank < world; ++rank) {
            uint64_t stock = 0;
            std::vector<std::string> stock_dec, stock_wide;
            int stock_ar = 0;
            {
                Pcn3 p(false);
                StepRun s(rank, world);
                REQUIRE_EQ(s.rc, RAD_OK);
                stock = s.hash();
                stock_dec = issued_ops(s.b, *s.steps[0]);
                stock_ar = count_issued(stock_dec, "all_reduce");
                CHECK_EQ(count_op(s.b, fused), 0);
                auto wide = kit(s.b, {}, { 40 }, 0);
                const auto ws = run_passes(s.b, deepseek41::step, { wide.get() }, rank, world);
                CHECK(steps_ok(ws));
                stock_wide = issued_ops(s.b, *ws[0]);
            }
            StepRun s(rank, world);   /* as declared outside tests: fused at three ranks */
            REQUIRE_EQ(s.rc, RAD_OK);
            CHECK(steps_ok(s.steps));
            if (world != 3) { CHECK_EQ(s.hash(), stock); continue; }
            CHECK(s.hash() != stock);
            const auto& m = *deepseek41::models[rank];
            int n_fused = 0, n_f = 0;
            for (int l = 0; l < 4; ++l) {
                const bool has = m.layers[(size_t)l].ar_pcn_a != 0;
                CHECK_EQ(has, tp4[l]);
                n_fused += has;
                CHECK(m.layers[(size_t)l].ar_pcn_f != 0);
                n_f += m.layers[(size_t)l].ar_pcn_f != 0;
                const bool hands = l + 1 < 4 && tp4[l + 1];
                CHECK_EQ(m.layers[(size_t)l].moe.ar_out, hands);
                CHECK_EQ(m.layers[(size_t)l].moe.ar_out_rows,
                         (int64_t)(hands ? deepseek41::kArPcnMaxRows : 0));
            }
            /* the decode step and the 8-row prefill: inside the cap */
            for (const auto& c : s.steps) {
                const auto got = issued_ops(s.b, *c);
                CHECK_EQ(count_issued(got, fused), n_fused + n_f);
                if (c == s.steps[0]) {
                    CHECK_EQ(count_issued(got, "all_reduce"), stock_ar - n_fused - n_f);
                    /* pcn_a's plain form goes with ar_pcn_a (the attention-zero rank has none:
                     * its post and collapse go), pcn_f's with ar_pcn_f on every rank */
                    CHECK_EQ(count_issued(got, plain),
                             count_issued(stock_dec, plain) - (m.zero ? 0 : n_fused) - n_f);
                    for (const char* gone : { "mhc_post", "mhc_collapse" })
                        CHECK_EQ(count_issued(got, gone),
                                 count_issued(stock_dec, gone) - (m.zero ? n_fused : 0));
                    CHECK_EQ(got.size(),
                             stock_dec.size() - (size_t)(m.zero ? 2 : 1) * n_fused - (size_t)n_f);
                }
            }
            /* 40 rows: past the cap, so the MoE block reduces and the plain op runs, as stock */
            auto wide = kit(s.b, {}, { 40 }, 0);
            const auto ws = run_passes(s.b, deepseek41::step, { wide.get() }, rank, world);
            CHECK(steps_ok(ws));
            CHECK(issued_ops(s.b, *ws[0]) == stock_wide);
        }
    }
}

/* When ar_wide_write_rows exceeds kArPcnMaxRows (e.g. TP4 with max_seqs=8, max_spec=5 -> 48 > 32),
 * steps with T in (32, 48] fall back to the plain post-collapse norm instead of ar_pcn_a, so MoeQ
 * must still issue its own all_reduce rather than deferring to ar_taken() / ar_wide_write_exact().
 * Verified at T=32 (fused), T=40 (in the (32, 48] gap), and T=56 (> 48) on TP4 (exact and lossy)
 * and TP3 (exact). */
TEST(ds41_moe_ar_out_rows_overrides_ar_wide_write_rows) {
    const std::string fused = "ar_mhc_post_collapse_rmsnorm";
    struct Case { int world; int wire_lossy; };
    for (const Case& tc : std::vector<Case>{ { 4, 0 }, { 4, 1 }, { 3, 0 } }) {
        Ds41Meta dm(2, false, false, 4);
        MetaKV mk(dm.meta);
        mk.set("deepseek41.expert_count", "24");   /* divisible by 2*world for both TP3 and TP4 */
        mk.m.n_expert = 24;
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        RadBuildCtx build = ds41_ctx(RAD_BF16, 0, tc.world);
        build.max_tok = 64;
        build.max_seqs = 8;
        build.max_spec = 5;            /* ar_wide_write_rows = 8 * 6 = 48 > kArPcnMaxRows (32) */
        build.tp_wire_lossy = tc.wire_lossy;
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, mk.meta(), &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        const auto& m = *deepseek41::models[0];
        REQUIRE(rad::arch::ar_wide_write_rows(m.g) == 48);
        int n_fused_a = 0, n_fused_f = 0;
        for (int l = 0; l < 4; ++l) {
            n_fused_a += m.layers[(size_t)l].ar_pcn_a != 0;
            n_fused_f += m.layers[(size_t)l].ar_pcn_f != 0;
        }
        REQUIRE_EQ(n_fused_a, 3);      /* layers 1..3 fuse the previous layer's MoE all_reduce */
        for (int T : { 32, 40, 56 }) {
            const bool inside = T <= deepseek41::kArPcnMaxRows;
            for (int l = 0; l < 3; ++l)
                CHECK_EQ(m.layers[(size_t)l].moe.issues_ar(T, T), !inside);
            CHECK(m.layers[3].moe.issues_ar(T, T));   /* last layer has no next ar_pcn_a */
            auto k = kit(b, {}, { T }, 0);
            const auto ws = run_passes(b, deepseek41::step, { k.get() }, 0, tc.world);
            CHECK(steps_ok(ws));
            const auto ops = issued_ops(b, *ws[0]);
            /* Embedding + 4 layers * (attention + MoE) = 9 collectives total: fused or all_reduce. */
            const int want_fused = inside ? (n_fused_a + n_fused_f) : 0;
            CHECK_EQ(count_issued(ops, fused), want_fused);
            CHECK_EQ(count_issued(ops, "all_reduce"), 9 - want_fused);
        }
    }
}

/* Over several ranks a one-token step row-shards each Engram projection (Model::e_cols): a rank
 * keeps the replicated weight and also declares its block of the (hc + 1) * D = 1280 output rows,
 * the blocks tile the width in rank order, and at one token the rank's GEMM writes its block before
 * one all_gather lays the blocks out as engram_kv's row: one op more than the replicated
 * projection (deepseek41::engram_split cleared). Wider steps, decode and prefill, issue the
 * replicated projection's ops, and no new kind of lint finding appears. Three ranks do not split
 * 1280 into whole 16-byte words: blocks of 432 (16s), the last rank's GEMM 416 columns of its
 * block, 16 columns nothing reads at the end of the row. One rank declares and issues the
 * replicated program. */
TEST(ds41_engram_projection_is_row_sharded_at_one_token_steps) {
    struct Split {
        explicit Split(bool on) { deepseek41::engram_split = on; }
        ~Split() { deepseek41::engram_split = true; }
    };
    /* StepRun's steps (two decode rows, an 8-row prefill), then a one-token step. */
    struct Run {
        StepRun s;
        std::unique_ptr<Kit> one;
        uint64_t hash = 0;
        Run(int rank, int world) : s(rank, world, true) {
            if (s.rc != RAD_OK) return;
            hash = s.hash();
            one = kit(s.b, { 1 }, {});
            for (auto& c : run_passes(s.b, deepseek41::step, { one.get() }, rank, world))
                s.steps.push_back(std::move(c));
        }
    };
    const int64_t E = 1280;
    for (int world : { 1, 2, 3 }) {
        int64_t next = 0;
        for (int rank = 0; rank < world; ++rank) {
            uint64_t stock = 0;
            int stock_gath = 0;
            std::set<std::string> stock_lint;
            std::vector<std::vector<std::string>> stock_ops;
            {
                Split off(false);
                Run r(rank, world);
                REQUIRE_EQ(r.s.rc, RAD_OK);
                CHECK(steps_ok(r.s.steps));
                CHECK_EQ(deepseek41::models[rank]->e_cols, (int64_t)0);
                stock = r.hash;
                stock_gath = count_op(r.s.b, "all_gather");
                stock_lint = r.s.lint();
                for (const auto& c : r.s.steps) stock_ops.push_back(issued_ops(r.s.b, *c));
            }
            Run r(rank, world);
            REQUIRE_EQ(r.s.rc, RAD_OK);
            CHECK(steps_ok(r.s.steps));
            const auto& m = *deepseek41::models[rank];
            const RecWeight* full = find_w(r.s.b, "blk.1.engram_kv.weight");
            REQUIRE(full != nullptr);
            CHECK_EQ(full->d.shape[0], E);
            CHECK_EQ(full->d.shard, (int)RAD_SHARD_NONE);
            const RecWeight* w = find_w(r.s.b, "blk.1.engram_kv_rows.weight");
            if (world == 1) {
                CHECK_EQ(m.e_cols, (int64_t)0);
                CHECK(w == nullptr);
                CHECK_EQ(r.hash, stock);
                continue;
            }
            const int64_t cols = world == 3 ? 432 : E / world;
            CHECK_EQ(m.e_cols, cols);
            CHECK_EQ(m.e_n, std::min(cols, E - rank * cols));
            REQUIRE(w != nullptr);
            CHECK(w->d.source && std::string(w->d.source) == "blk.1.engram_kv.weight");
            CHECK(find_map(r.s.b, "blk.1.engram_kv_rows.weight") == nullptr);
            CHECK_EQ(w->d.shard, (int)RAD_SHARD_ROW);
            CHECK_EQ(w->d.shape[0], m.e_n);
            if (w->span_set) {
                CHECK_EQ(w->span_lo, rank * cols);
                CHECK_EQ(w->span_hi, rank * cols + m.e_n);
            }
            CHECK_EQ(rank * cols, next);
            next += m.e_n;
            const RecBuf* kv = find_b(r.s.b, "engram_kv");
            REQUIRE(kv != nullptr);
            CHECK_EQ(kv->d.shape[1], world * cols);
            CHECK_EQ(count_op(r.s.b, "all_gather"), stock_gath + 1);
            REQUIRE_EQ(r.s.steps.size(), stock_ops.size());
            for (size_t i = 0; i < r.s.steps.size(); ++i) {
                const auto got = issued_ops(r.s.b, *r.s.steps[i]);
                const int more = i + 1 == r.s.steps.size() ? 1 : 0;
                CHECK_EQ(count_issued(got, "all_gather"), count_issued(stock_ops[i], "all_gather") + more);
                CHECK_EQ(got.size(), stock_ops[i].size() + (size_t)more);
            }
            CHECK_EQ(new_lint(r.s.lint(), stock_lint), (size_t)0);
        }
        if (world > 1) CHECK_EQ(next, E);
    }
}

/* The step's trims, both on: against the untrimmed program (step_trims 0), every rank of one and
 * of three declares and issues only each trim's own changes. kTrimOnes fills the shared arm's ones
 * plane once a step, so a step issues a fill a layer fewer and one more. kTrimRouteTable declares
 * the routing table, a persistent [layers, experts] i32 buffer the routers write by row, and issues
 * what the untrimmed program does. Neither adds a kind of lint finding, alone or together. */
TEST(ds41_step_trims_are_on_and_each_changes_only_its_own_ops) {
    struct Trims {
        explicit Trims(int t) { deepseek41::step_trims = t; }
        ~Trims() { deepseek41::step_trims = deepseek41::kTrimRouteTable | deepseek41::kTrimOnes; }
    };
    const auto no_fill = [](std::vector<std::string> v) {
        v.erase(std::remove(v.begin(), v.end(), std::string("fill")), v.end());
        return v;
    };
    for (int world : { 1, 3 }) {
        for (int rank = 0; rank < world; ++rank) {
            uint64_t stock = 0;
            size_t stock_routed = 0;
            std::vector<std::string> stock_dec, stock_wide;
            std::set<std::string> stock_lint;
            {
                Trims t(0);
                StepRun s(rank, world);
                REQUIRE_EQ(s.rc, RAD_OK);
                stock = s.hash();
                stock_lint = s.lint();
                stock_dec = issued_ops(s.b, *s.steps[0]);
                stock_routed = s.steps[0]->routed_layers.size();
                CHECK_EQ(stock_routed, (size_t)4);
                CHECK_EQ(s.b.route_table, (rad_buf)0);
                auto wide = kit(s.b, {}, { 40 }, 0);
                const auto ws = run_passes(s.b, deepseek41::step, { wide.get() }, rank, world);
                CHECK(steps_ok(ws));
                stock_wide = issued_ops(s.b, *ws[0]);
            }
            {
                StepRun s(rank, world);   /* as declared outside tests: both trims */
                REQUIRE_EQ(s.rc, RAD_OK);
                CHECK_EQ(deepseek41::models[rank]->trim, deepseek41::kTrimRouteTable | deepseek41::kTrimOnes);
                CHECK(s.hash() != stock);
            }
            for (int bits : { 2, 4, 6 }) {
                Trims t(bits);
                StepRun s(rank, world);
                REQUIRE_EQ(s.rc, RAD_OK);
                CHECK(steps_ok(s.steps));
                CHECK(s.hash() != stock);
                CHECK_EQ(new_lint(s.lint(), stock_lint), (size_t)0);
                const auto& m = *deepseek41::models[rank];
                REQUIRE(m.g.n_ff > 0);   /* every rank of this model holds shared width */
                const auto got = issued_ops(s.b, *s.steps[0]);
                auto wide = kit(s.b, {}, { 40 }, 0);
                const auto ws = run_passes(s.b, deepseek41::step, { wide.get() }, rank, world);
                CHECK(steps_ok(ws));
                const auto got_wide = issued_ops(s.b, *ws[0]);

                /* bit 4: four layers' fills become one */
                const int fewer = (bits & 4) ? 4 - 1 : 0;
                CHECK_EQ((m.shared_one != 0), (bits & 4) != 0);
                CHECK_EQ(count_issued(got, "fill"), count_issued(stock_dec, "fill") - fewer);
                CHECK_EQ(got.size(), stock_dec.size() - (size_t)fewer);
                CHECK_EQ(got_wide.size(), stock_wide.size() - (size_t)fewer);

                /* bit 2: the table, and every layer still reports */
                CHECK_EQ(s.b.route_table != 0, (bits & 2) != 0);
                CHECK_EQ(m.mw.ecnt_pitch, (int64_t)((bits & 2) ? 12 : 0));
                if (bits & 2) {
                    CHECK_EQ(s.b.route_table, m.mw.ecnt);
                    const RadBufDecl& d = s.b.bufs[s.b.route_table - 1].d;
                    CHECK_EQ((int)d.kind, (int)RAD_BUF_PERSIST);
                    CHECK_EQ(d.dtype, (uint32_t)RAD_I32);
                    CHECK_EQ(d.rank, (uint32_t)2);
                    CHECK_EQ(d.shape[0], (int64_t)4);
                    CHECK_EQ(d.shape[1], (int64_t)12);
                }
                CHECK_EQ(s.steps[0]->routed_layers.size(), stock_routed);

                /* the untrimmed program's other ops, in its order */
                CHECK(no_fill(got_wide) == no_fill(stock_wide));
                CHECK(no_fill(got) == no_fill(stock_dec));
            }
        }
    }
}

/* A decode step issues the fused window-key op (kv_f: the window key's norm, rope and round trip)
 * right behind the query's second projection (q_b) on every attention layer, so it runs under
 * that GEMV. Beside the query norm it was ordered ahead of q_b, which waits for every dispatch in
 * flight, and held it up. Checked on every rank of one and of three. */
TEST(ds41_tp4_reduces_each_sum_once) {
    const std::string fused = "ar_mhc_post_collapse_rmsnorm";
    const auto is_coll = [](const std::string& s) { return s == "all_reduce" || s.rfind("ar_", 0) == 0; };
    const auto collectives = [&](const std::vector<std::string>& v) {
        int n = 0;
        for (const auto& s : v) n += is_coll(s);
        return n;
    };
    const auto coll_seq = [&](const std::vector<std::string>& v) {
        std::vector<std::string> o;
        for (const auto& s : v)
            if (is_coll(s)) o.push_back(s);
        return o;
    };
    std::vector<std::vector<std::string>> rank0;   /* rank 0's collectives at each height */
    for (int rank = 0; rank < 4; ++rank) {
        Ds41Meta dm(2, false, false, 4);
        MetaKV mk(dm.meta);   /* an even count of whole experts a rank */
        mk.set("deepseek41.expert_count", "16");
        mk.set("deepseek41.attention.output_group_count", "4");
        mk.m.n_expert = 16;
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, rank, 4);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, mk.meta(), &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        const auto& m = *deepseek41::models[(size_t)rank];
        int n_fused = 0;
        for (int l = 0; l < 4; ++l) n_fused += m.layers[(size_t)l].ar_pcn_a != 0;
        CHECK(n_fused > 0);
        /* past the cap: the stock collectives, none fused */
        auto wide = kit(b, {}, { 40 }, 0);
        const auto ws = run_passes(b, deepseek41::step, { wide.get() }, rank, 4);
        REQUIRE(steps_ok(ws));
        const auto wide_ops = issued_ops(b, *ws[0]);
        CHECK_EQ(count_issued(wide_ops, fused), 0);
        const int want = collectives(wide_ops);
        CHECK(want > 0);
        size_t hi = 0;
        const auto same_as_rank0 = [&](const std::vector<std::string>& ops) {
            const auto seq = coll_seq(ops);
            if (rank == 0) rank0.push_back(seq);
            else if (hi < rank0.size()) CHECK(seq == rank0[hi]);
            ++hi;
        };
        same_as_rank0(wide_ops);
        /* decode at one and two rows, prefill at 3, 4, 5, 8, 18 and 32 */
        struct H { std::vector<int> d, p; };
        for (const H& h : { H{ { 1 }, {} }, H{ { 1, 1 }, {} }, H{ {}, { 3 } }, H{ {}, { 4 } },
                            H{ {}, { 5 } }, H{ {}, { 8 } }, H{ {}, { 18 } }, H{ {}, { 32 } } }) {
            auto k = kit(b, h.d, h.p, 0);
            const auto st = run_passes(b, deepseek41::step, { k.get() }, rank, 4);
            REQUIRE(steps_ok(st));
            const auto got = issued_ops(b, *st[0]);
            const int T = h.d.empty() ? h.p[0] : (int)h.d.size();
            if (count_issued(got, fused) != n_fused || collectives(got) != want)
                std::fprintf(stderr, "    rank %d, %d rows: %d fused of %d, %d collectives, want %d\n",
                             rank, T, count_issued(got, fused), n_fused, collectives(got), want);
            CHECK_EQ(count_issued(got, fused), n_fused);
            CHECK_EQ(collectives(got), want);
            same_as_rank0(got);
        }
    }
    CHECK_EQ(rank0.size(), (size_t)9);
}

TEST(ds41_fused_window_key_op_is_issued_right_behind_q_b_so_it_runs_under_that_gemv) {
    for (int world : { 1, 3 }) {
        int seen = 0;
        for (int rank = 0; rank < world; ++rank) {
            StepRun s(rank, world);
            REQUIRE_EQ(s.rc, RAD_OK);
            const auto& is = s.steps[0]->issues;
            for (const auto& L : deepseek41::models[rank]->layers) {
                if (!L.kv_f) continue;
                for (size_t i = 0; i < is.size(); ++i) {
                    if (is[i].op != L.kv_f) continue;
                    REQUIRE(i > 0);
                    CHECK_EQ(is[i - 1].op, L.q_b);
                    ++seen;
                }
            }
        }
        CHECK(seen > 0);
    }
}

#include <limits>

/* 1214: the first two layers have one rate. Only layer 2 needs relabelling.
 * Check checkpoint names, router rows and the actual table operands together.
 * No dependency on how the plugin stores the order or allocates scratch. */
namespace {
void ds41_mixed_meta(MetaKV& mk, bool wide, bool vl) {
    mk.m.n_expert = 16;
    mk.m.n_head = wide ? 8 : 4;
    mk.set("deepseek41.expert_count", "16");
    mk.set("deepseek41.expert_feed_forward_length", "2304");
    mk.set("deepseek41.attention.head_count", wide ? "8" : "4");
    mk.set("deepseek41.attention.output_group_count", wide ? "8" : "4");
    mk.set("deepseek41.attention.q_lora_rank", "128");
    mk.set("deepseek41.attention.output_lora_rank", wide ? "384" : "128");
    if (!vl) return;
    mk.set("vision_config.hidden_size", "256");
    mk.set("vision_config.num_attention_heads", "4");
    mk.set("vision_config.intermediate_size", "512");
    mk.set("vision_config.num_hidden_layers", "1");
    mk.set("vision_config.patch_size", "14");
    mk.set("vision_config.downsample_ratio", "3");
    mk.set("vision_config.rope_theta", "10000");
}

void ds41_mixed_encs(RadBuilder& b, int ratio, bool profile, bool odd = false, int ff = 2304) {
    auto trellis = [](uint32_t dt, int rows) {
        RadEncoding e{};
        rad_enc_clear(&e);
        rad_enc_copy_str(e.scheme, "trellis");
        rad_enc_add_plane(&e, "codes", dt, 1, 1);
        rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
        const int t = rad_enc_add_table(&e, "trellis", RAD_I8, 1 << (dt == RAD_U2 ? 15 : 16), 1);
        e.plane[t].block[0] = rows;
        rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
        rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
        rad_enc_copy_str(e.transform, "fwht128");
        return e;
    };
    b.kv_block = ratio;
    std::vector<float> heat(16);
    for (int id = 0; id < 16; ++id) {
        heat[id] = float(id + 1);
        const uint32_t gu = (id % 2 || (odd && id == 0)) ? RAD_U3 : RAD_U2;
        const uint32_t dn = id % 4 == 1 ? (uint32_t)RAD_U4 : gu;
        const std::string tail = std::to_string(id) + ".weight";
        b.encs.push_back({"blk.2.ffn_gate_up_exps." + tail, trellis(gu, 2 * ff)});
        b.encs.push_back({"blk.2.ffn_down_exps." + tail, trellis(dn, 256)});
    }
    if (profile) b.expert_profile[2] = heat;
    b.encs.push_back({"ffn_gate_up_exps", trellis(RAD_U2, 2 * ff)});
    b.encs.push_back({"ffn_down_exps", trellis(RAD_U2, 256)});
    RadEncoding h = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(h.transform, "fwht128");
    for (const char* name : {"ffn_gate_up_shexp", "ffn_down_shexp", "engram_kv.weight",
                             "attn_q_a.weight", "attn_q_b.weight", "attn_kv.weight",
                             "attn_compressor_kv.weight", "indexer.attn_k.weight",
                             "attn_output_a.g", "attn_output_b.weight", "dspark.fc.weight"})
        b.encs.push_back({name, h});
}

struct Ds41Deal {
    int world, ratio;
    bool profile, wide;
    const char* split;
    int edge[5];
    std::vector<int32_t> order;
};

/* Even IDs are U2/U2, 1 mod 4 are U3/U4, 3 mod 4 are U3/U3.
 * With heat id+1 their totals are 64,32,40. Missing heat preserves first appearance. */
const Ds41Deal ds41_deals[] = {
    {2, 1, false, false, nullptr, {0,8,16}, {0,2,8,10,1,5,3,7, 4,6,12,14,9,13,11,15}},
    {2, 2, true,  false, nullptr, {0,8,16}, {14,12,6,4,15,11,13,9, 10,8,2,0,7,3,5,1}},
    {4, 2, false, false, nullptr, {0,4,8,12,16}, {0,2,1,5, 4,6,9,13, 8,10,3,7, 12,14,11,15}},
    {4, 2, true,  true,  nullptr, {0,4,8,12,16}, {14,12,15,11, 10,8,7,3, 6,4,13,9, 2,0,5,1}},
    {4, 2, true,  false, "2,4,4,6", {0,2,6,10,16}, {14,12, 10,8,7,3, 6,4,13,9, 2,0,15,11,5,1}},
};

void ds41_mixed_tables(RadBuilder& b, const Ds41Deal& d, int first, int local,
                       const RecIssue& is, int (&places)[2]) {
    const auto* op = b.op_of(is.op);
    /* The two parity tables in each projection are indexed by local label.
     * Validate their entries, including the matching scales, in issue order. */
    REQUIRE(is.opd.size() >= 9);
    const int down = pstr(op, "a_order") == "sorted";
    CHECK_EQ(pstr(op, "a_order"), down ? "sorted" : "token");
    const int layer = places[down] / local, base = places[down] % local;
    const int len = (int)pint(op, "n_expert");
    REQUIRE(layer < 3 && len > 0 && len % 2 == 0 && base + len <= local);
    CHECK_EQ(is.opd[5].offset, base);
    CHECK_EQ(is.opd[5].rows, len + 1);
    CHECK_EQ(is.opd[0].rows, down ? is.n * 2 : is.n);
    CHECK_EQ(pint(op, "K"), down ? 2304 : 256);
    const auto expert = [&](int j) {
        return layer == 2 ? (int)d.order[first + j] : first + j;
    };
    const auto rate = [](int id) { return id % 2 ? id % 4 : 0; };
    int run = 1;
    while (base + run < local &&
           (layer != 2 || rate(expert(base + run)) == rate(expert(base)))) ++run;
    CHECK_EQ(len, run);
    for (int j = 0; j < len; ++j) {
        const int slot = j % 2 ? 6 : 2;
        const auto stem = "blk." + std::to_string(layer) +
            (down ? ".ffn_down_exps." : ".ffn_gate_up_exps.") +
            std::to_string(expert(base + j));
        for (int s = 0; s < 2; ++s) {
            const size_t h = is.opd[slot + s].handle;
            REQUIRE(h && h <= b.weights.size() && (size_t)(j / 2) <= b.weights.size() - h);
            CHECK_EQ(b.weights[h - 1 + j / 2].name, stem + (s ? ".scale" : ".weight"));
        }
    }
    places[down] += len;
}

/* One reduction of each partial, in order. Engram rewrites h0 at layer 1, so
 * layer 0's MoE always reduces separately. The last MoE feeds the final norm. */
void ds41_exact_sums(const RadBuilder& b, const RadCtx& step, bool fuse, bool draft) {
    const auto& m = *deepseek41::models[step.rank];
    const auto& d = m.dsp;
    const auto rows = step.batch->n_tok;
    const rad_buf att = draft ? d.attn_out : m.attn_out;
    const rad_buf moe = draft ? d.act.x : m.act.x;
    const std::vector<rad_buf> inputs = draft ? std::vector<rad_buf>{d.x, att, moe}
        : std::vector<rad_buf>{m.xcol, att, moe, att, moe, att, moe};
    size_t sum = 0;
    int plain = 0;
    for (const auto& is : step.issues) {
        const auto* op = b.op_of(is.op);
        REQUIRE(op);
        if (op->op == "mhc_post_collapse_rmsnorm") ++plain;
        if (op->op != "all_reduce" && op->op.rfind("ar_", 0) != 0) continue;
        REQUIRE(sum < inputs.size() && !is.opd.empty());
        CHECK_EQ(is.opd[0].handle, inputs[sum]);
        CHECK_EQ(pint(op, "world_size"), step.world);
        if (fuse && sum && (draft || sum != 2)) {
            CHECK_EQ(op->op, "ar_mhc_post_collapse_rmsnorm");
            CHECK_EQ(pint(op, "wire"), 0);
            CHECK_EQ(is.n, rows);
            const auto* range = param(op, "M");
            REQUIRE(range);
            CHECK_EQ(range->ihi, draft ? d.Q : 96);
            REQUIRE_EQ(is.opd.size(), (size_t)9);
            CHECK_EQ(is.opd[8].handle, inputs[sum] == att ? moe :
                     draft ? d.fin : sum == 4 ? m.xn : m.final_hidden);
        } else {
            CHECK_EQ(op->op, "all_reduce");
            CHECK_EQ(pint(op, "exact"), 1);
            CHECK_EQ(is.n, rows * 256);
        }
        ++sum;
    }
    CHECK_EQ(sum, inputs.size());
    CHECK_EQ(plain, fuse ? 0 : draft ? 2 : 5);
}

/* Follow each projection back to the latest writer of its per-K codes.
 * A shared pair may span unrelated work between indexer Q-B and Q-B. */
const RecIssue* ds41_producer(const RadBuilder& b, const RadCtx& step, size_t i) {
    const auto codes = step.issues[i].opd[0].handle;
    while (i) {
        const auto& q = step.issues[--i];
        const auto* op = b.op_of(q.op);
        if (op && (op->op == "had_quant_act_i8g" || op->op == "quant_act_i8g") &&
            q.opd.size() == 3 && q.opd[1].handle == codes) return &q;
    }
    return nullptr;
}

/* Each layer needs exactly two quantisations: xn for Q-A / KV (also the
 * ratio-one compressor), qrn for Q-B (also the indexer at layer 1). */
void ds41_projections(const RadBuilder& b, const RadCtx& step, bool multi, bool draft) {
    const auto& m = *deepseek41::models[step.rank];
    const auto& d = m.dsp;
    const auto rows = step.batch->n_tok;
    const auto xn = draft ? d.xn : m.xn, qrn = draft ? d.qrn : m.qrn;
    struct Group {
        rad_buf src;
        std::vector<rad_weight> weights;
        std::vector<rad_buf> dst;
    };
    std::vector<Group> groups;
    for (const auto& l : draft ? d.st : m.layers) {
        Group a{xn, {l.wq_a, l.wkv}, {draft ? d.qr : m.qr, draft ? d.kv_ : m.kv}};
        if (!draft && l.l == 1 && l.r == 1) {
            if (multi) {
                a.weights.push_back(l.comp_w);
                a.dst.push_back(m.pooled);
            } else {
                a.weights.insert(a.weights.begin(), l.comp_w);
                a.dst.insert(a.dst.begin(), m.pooled);
            }
        }
        groups.push_back(a);
        if (!draft && l.l == 1)
            groups.push_back({qrn, {l.iq_w, l.wq_b}, {m.iq, m.q}});
        else
            groups.push_back({qrn, {l.wq_b}, {draft ? d.q : m.q}});
    }
    size_t next = 0, part = 0;
    const RecIssue* producer = nullptr;
    for (size_t i = 0; i < step.issues.size(); ++i) {
        const auto& is = step.issues[i];
        const auto* op = b.op_of(is.op);
        REQUIRE(op);
        if (op->op == "had_quant_act_i8g" || op->op == "quant_act_i8g") {
            if (is.opd.empty() || (is.opd[0].handle != xn && is.opd[0].handle != qrn)) continue;
            REQUIRE(next < groups.size() && !producer);
            CHECK_EQ(is.opd[0].handle, groups[next].src);
            CHECK_EQ(op->op, "had_quant_act_i8g");
            CHECK_EQ(is.n, rows);
            producer = &is;
            continue;
        }
        const bool fused = op->op == "gemm_nt_q_multi";
        if (!fused && op->op != "gemm_nt_q") continue;
        REQUIRE_EQ(is.opd.size(), fused ? (size_t)21 : (size_t)7);
        if (!fused) {
            const auto w = is.opd[2].handle;
            REQUIRE(w && w <= b.weights.size());
            const auto& name = b.weights[w - 1].name;
            if (name.find(".attn_q_") == std::string::npos &&
                name.find(".attn_kv.") == std::string::npos &&
                name.find(".attn_compressor_kv.") == std::string::npos) continue;
        }
        REQUIRE(next < groups.size() && producer && producer->opd.size() == 3);
        const auto& g = groups[next];
        CHECK_EQ(fused, multi && g.weights.size() > 1);
        REQUIRE(ds41_producer(b, step, i) == producer);
        const int k = g.src == xn ? 256 : 128;
        CHECK_EQ(pint(op, "K"), k);
        CHECK_EQ(pint(op, "group"), 128);
        CHECK_EQ(pstr(op, "dtype"), "i8a8h");
        CHECK_EQ(is.n, rows);
        const auto pair = m.dense_i8.find(k);
        REQUIRE(pair != m.dense_i8.end());
        CHECK_EQ(pint(b.op_of(producer->op), "n"), k);
        CHECK_EQ(pint(b.op_of(producer->op), "group"), 128);
        CHECK_EQ(is.opd[0].handle, pair->second.q8);
        CHECK_EQ(is.opd[1].handle, pair->second.s8);
        for (int j = 0; j < 2; ++j) {
            CHECK_EQ(is.opd[j].handle, producer->opd[j + 1].handle);
            CHECK_EQ(is.opd[j].rows, rows);
        }
        const size_t n = fused ? g.weights.size() : 1;
        REQUIRE(part + n <= g.weights.size());
        REQUIRE_EQ(op->w.size(), 2 * n);
        for (size_t j = 0; j < n; ++j) {
            const auto w = g.weights[part + j];
            REQUIRE(w && w <= b.weights.size() && m.wsc.count(w));
            const auto base = fused ? 6 + 2 * j : 2;
            CHECK_EQ(is.opd[base].handle, w);
            CHECK_EQ(is.opd[base + 1].handle, m.wsc.at(w));
            CHECK_EQ(op->w[2 * j], w);
            CHECK_EQ(op->w[2 * j + 1], m.wsc.at(w));
            const auto& y = is.opd[fused ? 16 + j : 4];
            CHECK_EQ(y.handle, g.dst[part + j]);
            CHECK_EQ(y.rows, rows);
            CHECK_EQ(y.cols, 0);
            const auto width = b.weights[w - 1].d.shape[0];
            CHECK_EQ(pint(op, fused ? (j == 0 ? "N0" : j == 1 ? "N1" : "N2") : "N"), width);
            if (fused) CHECK_EQ(pint(op, j == 0 ? "src0" : j == 1 ? "src1" : "src2"), 0);
        }
        if (fused) {
            for (size_t j = 2; j < 6; ++j) CHECK_EQ(is.opd[j].kind, (uint32_t)RAD_OPK_NONE);
            for (size_t j = 6 + 2 * n; j < 16; ++j) CHECK_EQ(is.opd[j].kind, (uint32_t)RAD_OPK_NONE);
            for (size_t j = 16 + n; j < 21; ++j) CHECK_EQ(is.opd[j].kind, (uint32_t)RAD_OPK_NONE);
        }
        part += n;
        if (part == g.weights.size()) {
            ++next;
            part = 0;
            producer = nullptr;
        }
    }
    CHECK_EQ(next, groups.size());
}

void ds41_mixed_pass(RadBuilder& b, const Ds41Deal& d, int rank, const RadCtx& step,
                     bool multi = false, bool fuse = false) {
    ds41_exact_sums(b, step, fuse, false);
    ds41_projections(b, step, multi, false);
    const int first = d.edge[rank], local = d.edge[rank + 1] - first;
    const int groups = (d.wide ? 8 : 4) / d.world;
    const int width = d.wide ? 384 : 128;
    const int out = groups * width;
    const auto& issues = step.issues;
    int comp = 0, keys = 0, engram = 0, groups_a = 0, outputs = 0;
    int places[2] = {};
    uint32_t joined = 0;
    for (size_t i = 0; i < issues.size(); ++i) {
        const auto& is = issues[i];
        const auto* op = b.op_of(is.op);
        REQUIRE(op);
        if (op->op == "gemm_nt_q_multi" && param(op, "N2")) ++comp;
        if (op->op == "moe_gemm_q") {
            ds41_mixed_tables(b, d, first, local, is, places);
        }
        if (op->op == "gemm_nt_f32" && pint(op, "N") == 1024 && pint(op, "K") == 256) {
            CHECK_EQ(d.ratio, 2);
            CHECK_EQ(pstr(op, "w_dtype"), "bf16");
            REQUIRE_EQ(is.opd.size(), (size_t)3);
            ++comp;
        }
        if (op->op != "gemm_nt_q") continue;
        REQUIRE_EQ(is.opd.size(), (size_t)7);
        const auto h = is.opd[2].handle;
        REQUIRE(h && h <= b.weights.size());
        const auto& name = b.weights[h - 1].name;
        if (name.find("_shexp.") != std::string::npos) continue;
        const auto* producer = ds41_producer(b, step, i);
        REQUIRE(producer);
        const auto& q = *producer;
        // Only the shared attention inputs can reuse an earlier quantisation.
        if (name.find(".attn_q_") == std::string::npos && name.find(".attn_kv.") == std::string::npos)
            CHECK(producer == &issues[i - 1]);
        const auto* quant = b.op_of(q.op);
        REQUIRE(quant && quant->op == "had_quant_act_i8g");
        REQUIRE_EQ(q.opd.size(), (size_t)3);
        CHECK_EQ(q.n, is.n);
        const auto scale = is.opd[3].handle;
        REQUIRE(scale && scale <= b.weights.size());
        CHECK_EQ(b.weights[scale - 1].name, name.substr(0, name.rfind(".weight")) + ".scale");
        const int64_t k = pint(op, "K");
        CHECK_EQ(pint(quant, "n"), k);
        CHECK_EQ(pint(quant, "group"), 128);
        CHECK_EQ(pint(op, "group"), 128);
        for (int j = 0; j < 2; ++j) {
            const auto& a = is.opd[j];
            REQUIRE(a.kind == RAD_OPK_BUF && a.handle && a.handle <= b.bufs.size());
            CHECK_EQ(a.handle, q.opd[j + 1].handle);
            CHECK_EQ(a.offset, q.opd[j + 1].offset);
            CHECK_EQ(a.rows, q.opd[j + 1].rows);
            CHECK_EQ(a.cols, q.opd[j + 1].cols);
            CHECK_EQ(a.rows, is.n);
            const auto& buf = b.bufs[a.handle - 1].d;
            CHECK_EQ(a.cols ? a.cols : buf.shape[1], j ? k / 128 : k);
            CHECK(buf.shape[0] >= is.n);
        }
        if (name == "blk.1.attn_compressor_kv.weight") {
            CHECK_EQ(d.ratio, 1);
            ++comp;
        }
        if (name == "blk.1.indexer.attn_k.weight") {
            CHECK_EQ(k, 512);
            ++keys;
        }
        if (name == "blk.1.engram_kv.weight" || name == "blk.1.engram_kv_rows.weight") {
            CHECK_EQ(k, 1024);
            ++engram;
        }
        if (name.find(".attn_output_a.g") != std::string::npos) {
            const int j = groups_a++ % groups;
            CHECK_EQ(k, 512);
            CHECK_EQ(pint(op, "N"), width);
            CHECK_EQ(q.opd[0].offset, j * 512);
            const auto& y = is.opd[4];
            REQUIRE(y.handle && y.handle <= b.bufs.size());
            CHECK_EQ(b.bufs[y.handle - 1].d.shape[1], width);
            CHECK_EQ(y.offset, 0);
            if (groups == 1) {
                joined = y.handle;
            } else {
                REQUIRE(i + 1 < issues.size());
                const auto& cp = issues[i + 1];
                const auto* copy = b.op_of(cp.op);
                REQUIRE(copy && (copy->op == "plane_copy" || copy->op == "cast"));
                REQUIRE_EQ(cp.opd.size(), copy->op == "plane_copy" ? (size_t)3 : (size_t)2);
                CHECK_EQ(cp.n, is.n);
                CHECK_EQ(cp.opd[0].handle, y.handle);
                if (copy->op == "plane_copy") CHECK_EQ(cp.opd[1].handle, y.handle);
                const auto& dst = cp.opd.back();
                CHECK_EQ(dst.cols, width);
                CHECK_EQ(dst.offset, j * width);
                CHECK_EQ(dst.rows, is.n);
                if (!j) joined = dst.handle;
                CHECK_EQ(dst.handle, joined);
                CHECK(dst.handle != y.handle);
            }
        }
        if (name.find(".attn_output_b.weight") != std::string::npos) {
            CHECK_EQ(groups_a, (outputs + 1) * groups);
            CHECK_EQ(k, out);
            CHECK_EQ(q.opd[0].handle, joined);
            ++outputs;
        }
    }
    CHECK_EQ(places[0], 3 * local);
    CHECK_EQ(places[1], 3 * local);
    CHECK_EQ(comp, 1);
    CHECK_EQ(keys, 1);
    CHECK_EQ(engram, 1);
    CHECK_EQ(groups_a, 3 * groups);
    CHECK_EQ(outputs, 3);
    CHECK_EQ(count_issued(issued_ops(b, step), "dflash_couple_propose"), 0);
}

void ds41_mixed_draft(RadBuilder& b, const RadCtx& trunk, const RadCtx& context,
                      const RadCtx& query, bool multi, bool fuse) {
    const auto& d = deepseek41::models[query.rank]->dsp;
    REQUIRE(d.on && d.st.size() == 1 && d.Q == 10);
    CHECK_EQ(b.drafter_name, "dspark");
    CHECK_EQ(b.drafter.kind, (int)RAD_DRAFT_BLOCK);
    CHECK_EQ(b.drafter.depth, 5);
    CHECK_EQ(b.drafter.block, 5);
    CHECK_EQ(b.drafter.proposal_pitch, 5);
    CHECK_EQ(b.drafter.proposal, d.tokens);
    int taps = 0;
    for (const auto& is : trunk.issues) {
        if (is.opd.size() != 2 || is.opd[1].kind != RAD_OPK_BUF || is.opd[1].handle != d.src) continue;
        REQUIRE(b.op_of(is.op));
        CHECK_EQ(b.op_of(is.op)->op, "mhc_contract");
        CHECK_EQ(is.opd[1].offset, taps * 256);
        CHECK_EQ(is.opd[1].cols, 256);
        CHECK_EQ(is.opd[1].rows, 12);
        ++taps;
    }
    CHECK_EQ(taps, 2);
    const auto& stage = d.st[0];
    std::vector<rad_op> seen;
    for (const auto& is : context.issues) {
        REQUIRE(b.op_of(is.op));
        CHECK(b.op_of(is.op)->op != "dflash_couple_propose");
        if (is.op == d.c_fc || is.op == stage.d_kv || is.op == stage.d_kvst) {
            seen.push_back(is.op);
            CHECK_EQ(is.n, 12);
            if (is.op == stage.d_kvst) {
                REQUIRE_EQ(is.opd.size(), (size_t)4);
                CHECK_EQ(is.opd.back().handle, d.kv);
                CHECK_EQ(is.opd.back().offset, 3);
            } else {
                REQUIRE_EQ(is.opd.size(), (size_t)7);
                CHECK_EQ(is.opd[2].handle, is.op == d.c_fc ? d.fc : stage.wkv);
                CHECK_EQ(is.opd[4].handle, is.op == d.c_fc ? d.c : d.ckv);
                CHECK_EQ(b.op_of(is.op)->op, "gemm_nt_q");
                CHECK_EQ(pint(b.op_of(is.op), "K"), is.op == d.c_fc ? 512 : 256);
            }
        }
    }
    CHECK(seen == std::vector<rad_op>({d.c_fc, stage.d_kv, stage.d_kvst}));
    ds41_exact_sums(b, query, fuse, true);
    ds41_projections(b, query, multi, true);
    const auto ops = issued_ops(b, query);
    CHECK_EQ(count_issued(ops, "dflash_couple_propose"), 1);
    CHECK_EQ(count_issued(ops, "dflash_select"), 1);
    CHECK_EQ(count_issued(ops, "dspark_walk_step"), 0);
    int mx = 0, stored = 0;
    for (const auto& is : query.issues) {
        const auto* op = b.op_of(is.op);
        REQUIRE(op);
        if (op->op == "moe_gemm_q") {
            CHECK_EQ(pstr(op, "dtype"), "mxfp4a8");
            CHECK_EQ(pint(op, "a_group"), 32);
            CHECK_EQ(pint(op, "n_expert"), 8 / query.world);
            CHECK_EQ(pint(op, "K"), mx ? 2304 : 256);
            ++mx;
        }
        if (is.op == stage.kv_st) {
            REQUIRE_EQ(is.opd.size(), (size_t)4);
            CHECK_EQ(is.opd[3].handle, d.kv);
            CHECK_EQ(is.n, 10);
            ++stored;
        }
        if (op->op != "dflash_couple_propose") continue;
        CHECK_EQ(is.n, 2);
        CHECK_EQ(pint(op, "steps"), 5);
        CHECK_EQ(pint(op, "anchor_stride"), 5);
        CHECK_EQ(pint(op, "max_rounds"), 5);
        CHECK_EQ(pint(op, "rank"), 32);
        CHECK_EQ(pint(op, "top_k"), 32);
        REQUIRE_EQ(is.opd.size(), (size_t)10);
        CHECK_EQ(is.opd[0].handle, d.cand_);
        CHECK_EQ(is.opd[1].handle, d.unary);
        CHECK_EQ(is.opd[0].rows, 10);
        CHECK_EQ(is.opd[1].rows, 10);
        CHECK_EQ(is.opd[2].kind, (uint32_t)RAD_OPK_NONE);
        CHECK(is.opd[3].raw == query.batch->token_ids);
        CHECK_EQ(is.opd[4].handle, d.mk1);
        CHECK_EQ(is.opd[5].handle, d.mk2);
        CHECK(is.opd[6].raw && is.opd[6].raw == query.batch->seq_ids);
        CHECK_EQ(is.opd[8].handle, d.tokens);
        for (int j : {7, 9}) {
            const auto h = is.opd[j].handle;
            REQUIRE(h && h <= b.bufs.size());
            const auto& plane = b.bufs[h - 1].d;
            CHECK_EQ(plane.kind, (int)RAD_BUF_PERSIST);
            CHECK_EQ(plane.dtype, (uint32_t)RAD_U32);
            CHECK_EQ(plane.rank, j == 7 ? 2u : 3u);
            if (j == 9) CHECK_EQ(plane.shape[0], 5);
            CHECK_EQ(plane.shape[j == 7 ? 0 : 1], 2);
            CHECK_EQ(plane.shape[j == 7 ? 1 : 2], (int64_t)(j == 7 ? RAD_MTP_COUPLE_DRAW_WORDS
                                                                    : RAD_MTP_COUPLE_STATE_WORDS));
        }
    }
    CHECK_EQ(mx, 2);
    CHECK_EQ(stored, 1);
    const auto select = std::find(ops.begin(), ops.end(), "dflash_select");
    REQUIRE(select != ops.end() && select + 1 != ops.end());
    CHECK_EQ(*(select + 1), "dflash_couple_propose");
}

void ds41_mixed_cache(const RadBuilder& b, int ratio, bool fp8, bool draft) {
    std::map<std::string, const RecKV*> kv;
    for (const auto& group : b.kv_groups) kv[group.name] = &group;
    for (bool index : {false, true}) {
        const auto name = (index ? "kv_index_r" : "kv_compressed_r") + std::to_string(ratio);
        REQUIRE(kv.count(name));
        const auto& decl = kv[name]->d;
        CHECK_EQ(decl.dtype, (uint32_t)(fp8 ? RAD_F8E4M3 : RAD_BF16));
        CHECK_EQ(decl.head_dim * ratio * 2, index ? (fp8 ? 144 : 128) : (fp8 ? 544 : 512));
    }
    REQUIRE(kv.count("kv_window"));
    CHECK_EQ(kv["kv_window"]->d.dtype, (uint32_t)RAD_BF16);
    REQUIRE_EQ(kv.count("kv_dspark"), (size_t)draft);
    if (draft) CHECK_EQ(kv["kv_dspark"]->d.dtype, (uint32_t)RAD_BF16);
    if (ratio == 2) {
        REQUIRE(kv.count("kv_comp_tail_r2"));
        CHECK_EQ(kv["kv_comp_tail_r2"]->d.dtype, (uint32_t)RAD_F32);
        CHECK_EQ(kv["kv_comp_tail_r2"]->d.state_dim[0], draft ? 7 : 2);
    }
    const std::string latent = fp8 ? "e4m3_e4m3_16" : "<absent>";
    const std::string key = fp8 ? "e4m3_ue8m0_32" : "<absent>";
    int lat = 0, idx = 0, scores = 0, reads = 0;
    for (const auto& op : b.ops) {
        if (op.op == "entry_store") {
            const bool is_key = pint(&op, "n") == 128;
            ++(is_key ? idx : lat);
            CHECK_EQ(pstr(&op, "format"), is_key ? key : latent);
        } else if (op.op == "attn_sparse_sink" && pint(&op, "ratio") > 0) {
            ++reads;
            CHECK_EQ(pstr(&op, "latent_format"), latent);
        } else if (op.op == "index_score") {
            ++scores;
            CHECK_EQ(pstr(&op, "key_format"), key);
        }
    }
    CHECK_EQ(lat, 1);
    CHECK_EQ(idx, 1);
    CHECK_EQ(reads, 2);
    CHECK(scores > 0);
}
}  // namespace

TEST(ds41_1214_mixed_rates_tp2_tp4) {
    for (const auto& d : ds41_deals) {
        const bool vl = d.world == 2 && d.ratio == 2;
        Ds41Meta dm(d.ratio, false, false, 3, true);
        MetaKV mk(dm.meta);
        ds41_mixed_meta(mk, d.wide, vl);
        mk.set("deepseek41.embedding_length_per_layer_input", "256");
        const int groups = (d.wide ? 8 : 4) / d.world;
        const int width = d.wide ? 384 : 128;
        for (int rank = 0; rank < d.world; ++rank) {
            const int first = d.edge[rank], local = d.edge[rank + 1] - first;
            RadBuilder b, small;
            ds41_mixed_encs(b, d.ratio, d.profile);
            ds41_mixed_encs(small, d.ratio, false);
            auto ctx = ds41_ctx(RAD_BF16, rank, d.world);
            ctx.expert_split = d.split;
            if (vl) ctx.max_enc_patches = 36;
            REQUIRE_EQ(deepseek41::declare(&b, mk.meta(), &ctx), RAD_OK);
            auto sc = ctx;
            sc.shape_probe = 1;
            sc.max_tok = 8;
            REQUIRE_EQ(deepseek41::declare(&small, mk.meta(), &sc), RAD_OK);
            CHECK_EQ(ops_differing(b, small, 8), 0);
            for (auto* graph : {&b, &small}) {
                if (vl) {
                    const auto* patch = find_map(*graph, "v.patch.weight");
                    REQUIRE(patch);
                    REQUIRE_EQ(patch->src.size(), 2u);
                    CHECK(patch->src[0] == "engram.vision_patch_embed_padded");
                    CHECK(patch->src[1].ends_with("vision.patch_embed.proj.weight"));
                }
                for (const char* name : {"blk.0.glm_router.weight", "blk.1.glm_router.weight"}) {
                    const auto* w = find_w(*graph, name);
                    REQUIRE(w);
                    CHECK(w->row_order.empty());
                }
                for (const char* name : {"blk.2.glm_router.weight", "blk.2.glm_router.correction",
                                         "blk.2.glm_router.correction_vl"}) {
                    const auto* w = find_w(*graph, name);
                    if (!vl && std::strstr(name, "_vl")) {
                        CHECK(!w);
                        continue;
                    }
                    REQUIRE(w);
                    CHECK(w->row_order == d.order);
                }
                for (int id = 0; id < 16; ++id) {
                    const auto begin = d.order.begin() + first, end = begin + local;
                    const bool mine = std::find(begin, end, id) != end;
                    for (const char* stem : {"blk.2.ffn_gate_up_exps.", "blk.2.ffn_down_exps."}) {
                        const auto base = stem + std::to_string(id);
                        for (const char* suffix : {".weight", ".scale"})
                            CHECK((find_w(*graph, (base + suffix).c_str()) != nullptr) == mine);
                    }
                }
            }

            CHECK_EQ(count_op(b, "gemm_nt_q_multi"), 0);
            CHECK_EQ(count_op(b, "ar_mhc_post_collapse_rmsnorm"), 0);
            /* Nine shared 256-column blocks, independent of the expert split. */
            const int tp2[] = {0,1280,2304}, tp4[] = {0,768,1280,1792,2304};
            const int* edge = d.world == 2 ? tp2 : tp4;
            auto span = [&](const char* name, int lo, int hi) {
                const auto* w = find_w(b, name);
                REQUIRE(w && w->span_set);
                CHECK_EQ(w->span_lo, lo);
                CHECK_EQ(w->span_hi, hi);
                if (w->d.n_row_parts == 2) {
                    CHECK_EQ(w->d.row_parts[0], hi - lo);
                    CHECK_EQ(w->d.row_parts[1], hi - lo);
                } else {
                    CHECK_EQ(w->d.shape[w->d.shard == RAD_SHARD_COL ? 1 : 0], hi - lo);
                }
            };
            span("blk.2.ffn_gate_up_shexp.weight", edge[rank], edge[rank + 1]);
            span("blk.2.ffn_gate_up_shexp.scale", edge[rank], edge[rank + 1]);
            span("blk.2.ffn_down_shexp.weight", edge[rank], edge[rank + 1]);
            span("blk.2.ffn_down_shexp.scale", edge[rank] / 128, edge[rank + 1] / 128);
            const int out = groups * width;
            span("blk.2.attn_output_b.weight", rank * out, (rank + 1) * out);
            span("blk.2.attn_output_b.scale", rank * out / 128, (rank + 1) * out / 128);
            span("blk.2.attn_q_b.weight", rank * groups * 512, (rank + 1) * groups * 512);
            span("blk.2.attn_q_b.scale", rank * groups * 512, (rank + 1) * groups * 512);

            auto dec = kit(b, {1}, {}, 0);
            auto pre = kit(b, {}, {40}, 0);
            const auto steps = run_passes(b, deepseek41::step, {dec.get(), pre.get()}, rank, d.world);
            REQUIRE(steps_ok(steps));
            REQUIRE_EQ(steps.size(), (size_t)2);
            for (const auto& step : steps) {
                ds41_mixed_pass(b, d, rank, *step);
            }
        }
    }
}

/* Independent triggers for the 1214 fast path, plus the combined serve.
 * The fake can distinguish an absent op from a declared but unresolved row. */
TEST(ds41_1214_fp8_and_five_token_dspark_tp2_tp4) {
    enum Mode { Normal, NoMulti, Refused };
    struct Case { bool fp8, draft; int ratio; Mode mode; };
    for (const auto& deal : ds41_deals) {
        if (!deal.profile || deal.split) continue;  // one profiled deal per world
        for (const Case& c : {Case{true, false, 1, Normal}, Case{false, true, 2, Normal},
                              Case{true, true, 2, Normal}, Case{true, true, 1, NoMulti},
                              Case{true, true, 2, Refused}}) {
            Ds41Deal d = deal;
            d.ratio = c.ratio;
            Ds41Meta dm(d.ratio, false, c.draft, 3, true);
            MetaKV mk(dm.meta);
            ds41_mixed_meta(mk, d.wide, false);
            mk.set("deepseek41.embedding_length_per_layer_input", "256");
            if (c.draft) {
                mk.set("deepseek41.dspark.block_size", "5");
                mk.set("deepseek41.dspark.expert_count", "8");
                mk.set("deepseek41.dspark.expert_used_count", "2");
            }
            for (int rank = 0; rank < d.world; ++rank) {
                RadBuilder b, small;
                for (auto* graph : {&b, &small}) {
                    if (c.draft) {
                        const auto mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
                        graph->encs.push_back({"blk.3.ffn_gate_up_exps", mx});
                        graph->encs.push_back({"blk.3.ffn_down_exps", mx});
                    }
                    ds41_mixed_encs(*graph, d.ratio, graph == &b);
                    if (c.mode == NoMulti) graph->undeclared.insert("gemm_nt_q_multi");
                    if (c.mode == Refused) {
                        graph->refuse.insert("gemm_nt_q_multi");
                        graph->refuse.insert("ar_mhc_post_collapse_rmsnorm");
                    }
                }
                auto ctx = ds41_ctx(c.fp8 ? RAD_F8E4M3 : RAD_BF16, rank, d.world);
                ctx.max_tok = 128;
                ctx.max_spec = c.draft ? 5 : 0;
                ctx.draft_coupling = c.draft;
                REQUIRE_EQ(deepseek41::declare(&b, mk.meta(), &ctx), RAD_OK);
                auto sc = ctx;
                sc.max_tok = 16;
                sc.shape_probe = 1;
                REQUIRE_EQ(deepseek41::declare(&small, mk.meta(), &sc), RAD_OK);
                CHECK_EQ(ops_differing(b, small, 16), 0);
                for (auto* graph : {&b, &small}) {
                    const auto* router = find_w(*graph, "blk.2.glm_router.weight");
                    REQUIRE(router);
                    CHECK(router->row_order == d.order);
                    ds41_mixed_cache(*graph, d.ratio, c.fp8, c.draft);
                    CHECK_EQ(count_op(*graph, "dflash_couple_propose"), c.draft ? 1 : 0);
                    if (c.mode == NoMulti) {
                        CHECK_EQ(count_op(*graph, "gemm_nt_q_multi"), 0);
                        const auto& asked = graph->asked_undeclared;
                        CHECK(std::find(asked.begin(), asked.end(), "gemm_nt_q_multi") == asked.end());
                    } else {
                        CHECK_EQ(count_op(*graph, "gemm_nt_q_multi"), c.draft ? 5 : 4);
                    }
                    if (d.world == 4)
                        CHECK_EQ(count_op(*graph, "ar_mhc_post_collapse_rmsnorm"), c.draft ? 7 : 5);
                }
                const bool multi = c.mode == Normal;
                const bool fuse = d.world == 4 && c.mode != Refused;
                for (int rows : {1, 16, 17, 32, 33, 96, 97}) {
                    auto pass = rows == 1 ? kit(b, {1}, {}) : kit(b, {}, {rows});
                    const auto steps = run_passes(b, deepseek41::step, {pass.get()}, rank, d.world);
                    REQUIRE(steps_ok(steps));
                    const int before = radtest::failures();
                    ds41_mixed_pass(b, d, rank, *steps[0], multi && rows <= 16, fuse && rows <= 96);
                    if (radtest::failures() != before) {
                        std::fprintf(stderr, "    TP%d rank %d rows %d fp8 %d draft %d mode %d\n",
                                     d.world, rank, rows, c.fp8, c.draft, (int)c.mode);
                        return;
                    }
                }
                if (!c.draft) continue;
                auto verify = kit(b, {6, 6}, {});
                auto context = context_pass(b, *verify);
                auto query = query_pass(b, 2, 5, 5);
                query->b.seq_ids = query->sidx.data();
                const auto steps = run_passes(b, deepseek41::step,
                    {verify.get(), context.get(), query.get()}, rank, d.world);
                REQUIRE(steps_ok(steps));
                ds41_mixed_pass(b, d, rank, *steps[0], multi, fuse);
                ds41_mixed_draft(b, *steps[0], *steps[1], *steps[2], multi, fuse);
            }
        }
    }
}

// GGML trunk and native MXFP4 DSpark experts share neither encoding nor activation planes.
TEST(ds41_1214_ggml_trunk_mxfp4_dspark_tp4) {
    Ds41Meta dm(2, false, true, 3, true);
    MetaKV mk(dm.meta);
    ds41_mixed_meta(mk, true, false);
    mk.set("deepseek41.embedding_length_per_layer_input", "256");
    mk.set("deepseek41.dspark.block_size", "5");
    mk.set("deepseek41.dspark.expert_count", "8");
    mk.set("deepseek41.dspark.expert_used_count", "2");
    const auto mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    const auto iq2 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_IQ2_XXS);
    const auto iq3 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_IQ3_XXS);
    for (int rank = 0; rank < 4; ++rank) {
        RadBuilder b;
        b.kv_block = 2;
        for (int l = 0; l < 4; ++l) {
            const auto enc = l == 3 ? mx : l == 2 ? iq3 : iq2;
            for (auto name : {".ffn_gate_up_exps", ".ffn_down_exps"})
                b.encs.push_back({"blk." + std::to_string(l) + name, enc});
        }
        auto ctx = ds41_ctx(RAD_BF16, rank, 4);
        ctx.max_tok = 128;
        ctx.max_spec = 5;
        ctx.draft_coupling = true;
        REQUIRE_EQ(deepseek41::declare(&b, mk.meta(), &ctx), RAD_OK);
        const auto& m = *deepseek41::models[rank];
        CHECK(!m.tp_iqr);
        REQUIRE(m.dsp.on && m.dsp.st.size() == 1);
        auto verify = kit(b, {6, 6}, {});
        auto context = context_pass(b, *verify);
        auto query = query_pass(b, 2, 5, 5);
        query->b.seq_ids = query->sidx.data();
        const auto steps = run_passes(b, deepseek41::step,
            {verify.get(), context.get(), query.get()}, rank, 4);
        REQUIRE(steps_ok(steps));
        CHECK_EQ(count_issued(issued_ops(b, *steps[0]), "moe_gemm_ggml"), 6);
        CHECK_EQ(count_issued(issued_ops(b, *steps[2]), "dflash_couple_propose"), 1);
        int projections = 0;
        bool quantized = false;
        for (const auto& is : steps[2]->issues) {
            const auto* op = b.op_of(is.op);
            REQUIRE(op);
            if (is.op == m.dsp.st[0].quant_f) {
                CHECK_EQ(op->op, "quant_act_fp8");
                CHECK_EQ(projections, 0);
                quantized = true;
            }
            if (op->op != "moe_gemm_q") continue;
            CHECK(quantized);
            CHECK_EQ(pstr(op, "dtype"), "mxfp4a8");
            CHECK_EQ(pint(op, "a_group"), 32);
            const auto& a = projections ? m.dsp.mw.eff : m.dsp.mw.h;
            REQUIRE(is.opd.size() >= 2 && a.q && a.s);
            CHECK_EQ(is.opd[0].handle, a.q);
            CHECK_EQ(is.opd[1].handle, a.s);
            ++projections;
        }
        CHECK_EQ(projections, 2);
    }
    RadBuilder bad;
    bad.kv_block = 2;
    bad.encs = {{"ffn_gate_up_exps", mx}, {"ffn_down_exps", mx}};
    auto ctx = ds41_ctx(RAD_BF16, 0, 4);
    CHECK(deepseek41::declare(&bad, mk.meta(), &ctx) != RAD_OK);
}

/* Same input and K, different transform. A plain KV cannot consume Q-A's
 * rotated bytes even when both projections use the very same scratch. */
TEST(ds41_1214_dedup_does_not_cross_activation_transforms) {
    for (int world : {2, 4}) {
        Ds41Meta dm(2);
        MetaKV mk(dm.meta);
        ds41_mixed_meta(mk, false, false);
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            b.encs.push_back({"blk.0.attn_kv.weight", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128)});
            ds41_mixed_encs(b, 2, true);
            auto ctx = ds41_ctx(RAD_F8E4M3, rank, world);
            REQUIRE_EQ(deepseek41::declare(&b, mk.meta(), &ctx), RAD_OK);
            const auto& m = *deepseek41::models[rank];
            const auto& l = m.layers[0];
            auto dec = kit(b, {1}, {});
            const auto steps = run_passes(b, deepseek41::step, {dec.get()}, rank, world);
            REQUIRE(steps_ok(steps));
            const auto& step = *steps[0];
            int seen = 0;
            for (size_t i = 0; i < step.issues.size(); ++i) {
                const auto& is = step.issues[i];
                if (is.op != l.q_a && is.op != l.kv_g) continue;
                const bool plain = is.op == l.kv_g;
                REQUIRE_EQ(is.opd.size(), (size_t)7);
                CHECK_EQ(pstr(b.op_of(is.op), "dtype"), plain ? "i8a8" : "i8a8h");
                const auto* q = ds41_producer(b, step, i);
                REQUIRE(q);
                CHECK_EQ(b.op_of(q->op)->op, plain ? "quant_act_i8g" : "had_quant_act_i8g");
                CHECK_EQ(q->opd[0].handle, m.xn);
                CHECK_EQ(q->opd[2].handle, is.opd[1].handle);
                CHECK_EQ(seen, plain ? 1 : 0);
                ++seen;
            }
            CHECK_EQ(seen, 2);
            CHECK_EQ(count_issued(issued_ops(b, step), "gemm_nt_q_multi"), 3);
        }
    }
}

TEST(ds41_1214_mixed_rate_refusals) {
    enum Bad { OddRate, Partial, Layer, Nonfinite, Lossy, Spec, Attention,
               Rank, ShortSplit, LongSplit, OddSplit, ZeroSplit, WrongTotal, Shared, Output, WideGroup };
    for (int world : {2, 4}) {
        for (Bad bad : {OddRate, Partial, Layer, Nonfinite, Lossy, Spec, Attention,
                        Rank, ShortSplit, LongSplit, OddSplit, ZeroSplit, WrongTotal, Shared, Output, WideGroup}) {
            Ds41Meta dm(2);
            MetaKV mk(dm.meta);
            ds41_mixed_meta(mk, false, false);
            RadBuilder b;
            auto ctx = ds41_ctx(RAD_BF16, 0, world);
            ds41_mixed_encs(b, 2, true, bad == OddRate, bad == Shared ? 1152 : 2304);
            if (bad == Partial) b.encs[1].second = rad_enc_plain(RAD_BF16);
            if (bad == Layer) {
                b.encs.insert(b.encs.begin(), {"blk.1.ffn_gate_up_exps", rad_enc_plain(RAD_BF16)});
                b.encs.insert(b.encs.begin(), {"blk.1.ffn_down_exps", rad_enc_plain(RAD_BF16)});
            }
            if (bad == Nonfinite) b.expert_profile[2][15] = std::numeric_limits<float>::infinity();
            if (bad == Lossy) ctx.tp_wire_lossy = 1;
            if (bad == Spec) ctx.max_spec = 1;
            if (bad == Attention) mk.set("deepseek41.attention.output_group_count", world == 2 ? "1" : "2");
            if (bad == Rank) ctx.rank = world;
            if (bad == ShortSplit) ctx.expert_split = world == 2 ? "16" : "8,8";
            if (bad == LongSplit) ctx.expert_split = world == 2 ? "4,6,6" : "2,2,2,4,6";
            if (bad == OddSplit) ctx.expert_split = world == 2 ? "7,9" : "3,5,4,4";
            if (bad == ZeroSplit) ctx.expert_split = world == 2 ? "0,16" : "0,4,6,6";
            if (bad == WrongTotal) ctx.expert_split = world == 2 ? "8,6" : "4,4,4,6";
            if (bad == Shared) mk.set("deepseek41.expert_feed_forward_length", "1152");
            if (bad == Output) mk.set("deepseek41.attention.output_lora_rank", "32");
            if (bad == WideGroup) {
                RadEncoding e = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
                rad_enc_add_plane(&e, "scale.1", RAD_BF16, 1, 0);
                rad_enc_copy_str(e.transform, "fwht128");
                b.encs.insert(b.encs.begin(), {"blk.2.attn_q_a.weight", e});
            }
            int rc = RAD_OK;
            stderr_of([&] { rc = deepseek41::declare(&b, mk.meta(), &ctx); });
            if (rc >= 0) std::fprintf(stderr, "    TP%d accepted invalid case %d\n", world, (int)bad);
            CHECK(rc < 0);
        }
    }
    /* Radiance 2.11.0's MoeQ relabels a whole-model sigmoid router (n_group 1) itself, so one rank
     * holding every expert now serves the mixed rates; a slice of the experts still needs the
     * architecture's order (worlds 3 and 8 below). */
    {
        Ds41Meta dm(2);
        MetaKV mk(dm.meta);
        ds41_mixed_meta(mk, false, false);
        auto ctx = ds41_ctx(RAD_BF16, 0, 1);
        RadBuilder b;
        ds41_mixed_encs(b, 2, true);
        CHECK(deepseek41::declare(&b, mk.meta(), &ctx) >= 0);
    }
    for (int world : {3, 8}) {
        Ds41Meta dm(2);
        MetaKV mk(dm.meta);
        ds41_mixed_meta(mk, world == 8, false);
        auto ctx = ds41_ctx(RAD_BF16, 0, world);
        if (world == 3) {
            ctx.expert_split = "4,6,6";
            mk.m.n_head = 3;
            mk.set("deepseek41.attention.head_count", "3");
            mk.set("deepseek41.attention.output_group_count", "3");
        }
        RadBuilder b;
        ds41_mixed_encs(b, 2, true);
        CHECK(deepseek41::declare(&b, mk.meta(), &ctx) < 0);
    }
}

/* Brilliance: Radiance 2.12.0 also added DeepSeek-V4.1 cases for its revised 1214 work (mixed
 * experts, quantised heads, query-quantiser reuse, coupled DSpark, exact TP6, attention-zero
 * ranks at TP4, vision groups). arch/deepseek41 stays Brilliance's until that revision has a TP4
 * proof, so those cases are left out; the GLM router row split
 * below is shared arch/common code and its cases stay. */

namespace {
struct RouteRun {
    RadBuilder b;
    rad::arch::GlmRouter router;
    RadBatch batch{};
    RadCtx ctx;
    int rc;
    RouteRun(int rank, int rows, int world = 4, int experts = 384, int top_k = 6,
             int n_embd = 5120, const char* score = "sqrtsoftplus") {
        using namespace rad::arch;
        Names nm("");
        Geom g{};
        g.world = world;
        g.rank = rank;
        g.wire_exact = 1;
        g.n_embd = n_embd;
        g.max_tok = rows;
        GlmRouter::Config cfg{};
        cfg.score = score;
        cfg.experts = experts;
        cfg.top_k = top_k;
        cfg.rows = rows;
        GlmRouter::Wire w{};
        w.input = decl_b(&b, "input", RAD_BF16, { rows, n_embd });
        w.logits = decl_b(&b, "logits", RAD_F32, { rows, experts });
        w.ids = decl_b(&b, "ids", RAD_I32, { rows, top_k });
        w.weights = decl_b(&b, "weights", RAD_F32, { rows, top_k });
        rc = router.declare(&b, nm, g, 3, "router", cfg, w,
                            { "blk.3.ffn_gate_inp.weight", "blk.3.exp_probs_b.bias" });
        batch.phase = RAD_PHASE_PREFILL;
        batch.n_seq = 1;
        batch.n_tok = rows;
        ctx.b = &b;
        ctx.batch = &batch;
        ctx.world = world;
        ctx.rank = rank;
    }
};
} // namespace

TEST(glm_router_row_split_declares_across_worlds_and_geometries) {
    /* General across rank counts and router geometries: any world >= 2 with 2 * top_k < experts. */
    for (const int world : { 2, 3, 4, 6, 8 }) {
        for (int rows : { 1, 64, 256, 1024, 4096, 8192 }) {
            RouteRun run(world - 1, rows, world, 384, 6, 5120, "sqrtsoftplus");
            REQUIRE_EQ(run.rc, RAD_OK);
            const auto& r = run.router;
            REQUIRE(r.gather_ids && r.gather_weights);
            const int pitch = std::min(rows, (int)rad::arch::GlmRouter::row_pitch(rows, world));
            CHECK_EQ(run.b.bufs[r.row_ids - 1].d.shape[0], (int64_t)pitch * world);
            CHECK_EQ(run.b.bufs[r.row_ids - 1].d.shape[1], (int64_t)6);
            CHECK_EQ(run.b.bufs[r.row_weights - 1].d.shape[0], (int64_t)pitch * world);
            CHECK_EQ(run.b.bufs[r.row_weights - 1].d.shape[1], (int64_t)6);
            for (const auto op : { r.gather_ids, r.gather_weights }) {
                const auto* p = param(run.b.op_of(op), "numel");
                REQUIRE(p);
                CHECK_EQ(p->ihi, (int64_t)pitch * 6);
                const auto* wp = param(run.b.op_of(op), "world_size");
                REQUIRE(wp);
                CHECK_EQ(wp->ival, (int64_t)world);
            }
        }
    }
    /* Non-DeepSeek geometry (sigmoid router, 288 experts, top_k 8, hidden 4096) also declares. */
    {
        RouteRun glm(0, 4096, 4, 288, 8, 4096, nullptr);
        REQUIRE_EQ(glm.rc, RAD_OK);
        CHECK(glm.router.gather_ids && glm.router.gather_weights);
    }
    /* Single rank or tiny expert pool where gathering 2*top_k does not beat logits stays off. */
    CHECK(!RouteRun(0, 8192, 1, 384, 6).router.gather_ids);
    CHECK(!RouteRun(0, 8192, 4, 12, 6).router.gather_ids);
}

TEST(glm_router_row_split_joins_selected_rows_in_rank_order) {
    using rad::arch::GlmRouter;
    for (const int world : { 2, 3, 4, 6, 8 }) {
        for (int n : { 1024, 1025, 1536, 4097, 8192 }) {
            const int64_t pitch = GlmRouter::row_pitch(n, world);
            REQUIRE(pitch % 8 == 0 && pitch * world >= n);
            int64_t next = 0;
            for (int rank = 0; rank < world; ++rank) {
                RouteRun run(rank, 8192, world, 384, 6, 5120, "sqrtsoftplus");
                REQUIRE_EQ(run.rc, RAD_OK);
                run.batch.n_tok = n;
                const auto& r = run.router;
                r.step(&run.ctx, 0, n);
                const auto& issued = run.ctx.issues;
                const int64_t count = std::max<int64_t>(0, std::min(pitch, (int64_t)n - next));
                REQUIRE(count > 0);
                REQUIRE_EQ(issued.size(), count < pitch ? 8u : 6u);
                size_t pos = 0;
                if (count < pitch) {
                    CHECK_EQ(issued[pos].op, r.zero_ids);
                    CHECK_EQ(issued[pos].n, pitch);
                    CHECK_EQ(issued[pos + 1].op, r.zero_weights);
                    CHECK_EQ(issued[pos + 1].n, pitch);
                    pos += 2;
                }
                CHECK_EQ(issued[pos].op, r.op_project);
                CHECK_EQ(issued[pos].opd[0].offset, next * 5120);
                CHECK_EQ(issued[pos].opd[0].rows, count);
                CHECK_EQ(issued[pos + 1].op, r.op_select);
                CHECK_EQ(issued[pos + 1].n, count);
                CHECK_EQ(issued[pos + 2].op, r.gather_ids);
                CHECK_EQ(issued[pos + 2].n, pitch * 6);
                CHECK_EQ(issued[pos + 3].op, r.gather_weights);
                CHECK_EQ(issued[pos + 3].n, pitch * 6);
                CHECK_EQ(issued[pos + 4].op, r.copy_ids);
                CHECK_EQ(issued[pos + 4].n, (int64_t)n);
                CHECK_EQ(issued[pos + 5].op, r.copy_weights);
                CHECK_EQ(issued[pos + 5].n, (int64_t)n);
                next += count;
            }
            CHECK_EQ(next, (int64_t)n);
        }
    }
    /* Below threshold (1023 rows) or non-zero offset falls back to column-split/replicated path. */
    {
        RouteRun run(0, 8192, 4);
        REQUIRE_EQ(run.rc, RAD_OK);
        run.router.step(&run.ctx, 0, 512);
        for (const auto& is : run.ctx.issues) CHECK(is.op != run.router.gather_ids);
    }
    {
        RouteRun run(0, 8192, 4);
        REQUIRE_EQ(run.rc, RAD_OK);
        run.router.step(&run.ctx, 16, 1024, 16);
        for (const auto& is : run.ctx.issues) CHECK(is.op != run.router.gather_ids);
    }
}
