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

/* rank_split: the ranks' runs cover a step's rows once and in order, stay within the runs declared, the
 * gather and index_sel, and score a prompt's rows with the kernel the whole step takes. */
TEST(ds41_rank_split_covers_every_row_once) {
    for (const int64_t aw : { 2, 3, 4, 6 }) for (const int64_t max_tok : { 256, 1024, 4096, 8192 }) {
        deepseek41::Model m;
        m.g.world = (int)aw;
        m.aw = (int)aw;
        m.irows = std::min<int64_t>(max_tok, 256);
        m.iparts = (max_tok + m.irows - 1) / m.irows;
        m.sel_rows = max_tok;
        for (int64_t T = 1; T <= max_tok; ++T) {
            int64_t k = -1, R = -1;
            deepseek41::rank_split(m, T, 1 << 20, &k, &R);
            if (!k) {
                CHECK_EQ(R, 0);
                continue;
            }
            REQUIRE(R >= 1 && R <= m.irows);
            CHECK(T >= 2 && k * R * aw >= T && k * aw <= m.iparts);
            CHECK(k * R <= 1024 && k * R * aw <= m.sel_rows);
            CHECK_EQ(R > deepseek41::kIndexDecodeRows, T > deepseek41::kIndexDecodeRows);
        }
        int64_t k = -1, R = -1;
        deepseek41::rank_split(m, 200, 100, &k, &R);      /* less work than a gather */
        CHECK_EQ(k, 0);
        if (max_tok >= 4096) {
            deepseek41::rank_split(m, 12, 230000, &k, &R);   /* a decode step, long context */
            CHECK_EQ(k, 1);
            CHECK_EQ(R, (12 + aw - 1) / aw);
        }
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
        for (int t : { 700, 1024, 2048, 2049, 4096, 8192 }) {
            auto k = kit(b, {}, { t });
            const auto steps = run_passes(b, deepseek41::step, { k.get() }, rank, world);
            REQUIRE(steps_ok(steps));
            /* One gather of equal runs a rank up to 1024 rows each, the last ranks short; past it
             * whole runs in several gathers; an uneven taller step on every rank. */
            const bool one = t <= aw * 1024, even = !one && (t == 4096 || t == 8192);
            const int k_one = (t + aw * 256 - 1) / (aw * 256);
            const int R = one ? (t + aw * k_one - 1) / (aw * k_one) : 256;
            const int passes = one ? 1 : even ? (t + aw * 1024 - 1) / (aw * 1024) : 0;
            const int part = one ? k_one * R : even ? t / (aw * passes) : 0;
            const int mine = one ? std::max(0, std::min(part, t - rank * part)) : part;
            int joins = 0, scores = 0, selected = 0;
            for (const auto& issue : steps[0]->issues) {
                if (issue.op == L.i_join) {
                    CHECK_EQ(issue.n, part * 512);
                    CHECK_EQ(issue.opd[1].offset, joins * part * aw * 512);
                    CHECK_EQ(issue.opd[1].rows, world * part);
                    if (rank < aw) CHECK_EQ(selected, (joins + 1) * mine);
                    ++joins;
                }
                if (passes && rank < aw && issue.op == L.i_topk) {
                    CHECK_EQ(issue.opd.back().handle, m.sel_part);
                    CHECK_EQ(issue.opd.back().offset, (selected % part) * 512);
                    selected += (int)issue.n;
                }
                if (std::find(L.i_runs.begin(), L.i_runs.end(), issue.op) != L.i_runs.end()) {
                    if (passes) {
                        const int p = (joins * aw + rank) * (part / R) + scores % (part / R);
                        REQUIRE(p < (int)L.i_runs.size());
                        CHECK_EQ(issue.op, L.i_runs[(size_t)p]);
                    }
                    ++scores;
                }
            }
            CHECK_EQ(joins, passes);
            CHECK_EQ(scores, rank >= aw ? 0 : one ? (mine + R - 1) / R
                                            : even ? t / (256 * aw) : (t + 255) / 256);
        }
    }
}

TEST(ds41_mixed_experts_keep_corrections_and_checkpoint_ids_together) {
    struct Env {
        const char* key = "RADIANCE_DS41_EXPERT_RATES";
        bool existed = std::getenv(key) != nullptr;
        std::string old = existed ? std::getenv(key) : "";
        ~Env() { if (existed) setenv(key, old.c_str(), 1); else unsetenv(key); }
    } env;
    /* Automatic detection from checkpoint metadata (env var unset). */
    unsetenv(env.key);
    auto trellis = [](int bits) {
        RadEncoding e{};
        rad_enc_copy_str(e.scheme, "trellis");
        rad_enc_add_plane(&e, "codes", bits == 1 ? RAD_U1 : bits == 2 ? RAD_U2 : RAD_U3, 1, 1);
        rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
        const int t = rad_enc_add_table(&e, "trellis", RAD_I8, 1 << (bits == 3 ? 16 : 15), 1);
        e.plane[t].block[0] = 512;
        rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
        rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
        rad_enc_copy_str(e.transform, "fwht128");
        return e;
    };
    for (int world : { 2, 4, 6 })
    for (bool mx : { false, true }) for (int rank = 0; rank < world; ++rank) {
        Ds41Meta dm(2, false, true);
        dm.meta.n_expert = 72;
        for (size_t i = 0; i < dm.k.size(); ++i) {
            if (dm.k[i] == "deepseek41.expert_count") dm.vp[i] = "72";
            if (dm.k[i] == "deepseek41.expert_feed_forward_length") dm.vp[i] = "2304";
        }
        RadBuildCtx c = ds41_ctx(RAD_F8E4M3, rank, world);
        c.max_spec = 3;
        RadBuilder b;
        b.kv_block = 2;
        if (mx) {
            const auto e = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
            b.encs.emplace_back("blk.3.ffn_gate_up_exps", e);
            b.encs.emplace_back("blk.3.ffn_down_exps", e);
        }
        for (int i = 0; i < 72; ++i)
            b.encs.emplace_back("_exps." + std::to_string(i) + ".weight", trellis(1 + i % 3));
        b.encs.emplace_back("shexp.weight", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128));
        REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
        const auto& m = *deepseek41::models[rank];
        REQUIRE(m.dsp.on);
        for (const auto* layer : { &m.layers[0], &m.dsp.st[0] }) {
            const auto& moe = layer->moe;
            if (mx && layer == &m.dsp.st[0]) {
                CHECK(layer->expert_order.empty());
                CHECK(moe.op_hq != 0);
                CHECK(moe.gq_exp.op_quant != 0);
                CHECK_EQ(moe.gin_g, rad::arch::RAD_MX_GROUP);
                continue;
            }
            REQUIRE_EQ(layer->expert_order.size(), (size_t)72);
            for (rad_weight h : {moe.glm_router.projection, moe.glm_router.correction}) {
                REQUIRE(h && h <= b.weights.size());
                CHECK(b.weights[h - 1].row_order == layer->expert_order);
            }
            REQUIRE_EQ(moe.cohorts.size(), (size_t)3);
            CHECK(moe.op_hq != 0);
            CHECK(moe.gq_exp.op_quant != 0);
            const int per = 72 / world;
            const int per_rate = per / 3;
            for (int i = 0; i < per; ++i) {
                /* Brilliance: two and four ranks take whole pairs in turn (ep_order_build; no
                 * recording here, so checkpoint order), where Radiance hands out runs. */
                const int j = i % per_rate;
                const int id = (layer == &m.dsp.st[0]) ? per * rank + 3 * j + i / per_rate
                    : world == 6 ? 3 * (rank * per_rate + j) + i / per_rate
                                 : 3 * (2 * (j / 2 * world + rank) + j % 2) + i / per_rate;
                CHECK_EQ(moe.gid(i), id);
            }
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
                /* Exercise the mhc_collapse_rmsnorm fallback when mhc_post_collapse_rmsnorm is absent. */
                b.undeclared.insert("mhc_post_collapse_rmsnorm");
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
                    CHECK_EQ(fused[2], pass && (mask & 4) ? (m.zero ? stages : 2 * stages) + 1 : 0);
                    if (mask == 0) stock[pass] = expanded;
                    else CHECK(expanded == stock[pass]);
                }
            }
        }
    }
}

TEST(ds41_quantised_heads_use_gemm_weight_planes_and_return_fp32_logits) {
    Ds41Meta dm(2, false, true, 3, false, 3, 5);
    dm.meta.n_vocab = 129280;
    for (int group : { 128, 256 }) for (int rank = 0; rank < 6; ++rank) {
        auto c = ds41_ctx(RAD_BF16, rank, 6);
        c.max_spec = 5;
        c.max_tok = 1024;
        c.max_out_rows = 128;
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const auto weight = group == 128 ? rad_enc_affine(RAD_I8, RAD_BF16, 1, 128) : rad_enc_iq8r();
        b.encs.emplace_back("output.weight", weight);
        b.encs.emplace_back("dspark.fc.weight", weight);
        REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
        const auto& m = *deepseek41::models[rank];
        const auto& d = m.dsp;
        REQUIRE(d.on && d.head_cast && m.head_cast && m.wsc.count(m.head));
        const auto& scale = b.weights[m.wsc.at(m.head) - 1];
        const auto& codes = b.weights[m.head - 1];
        CHECK_EQ(codes.d.dtype, (uint32_t)RAD_I8);
        CHECK_EQ(scale.d.dtype, (uint32_t)(group == 128 ? RAD_BF16 : RAD_U8));
        CHECK_EQ(scale.d.shape[1], group == 128 ? 2 : 256);
        CHECK_EQ(std::string(scale.d.planes), group == 128 ? "scale" : "scale,scale.1");
        CHECK_EQ(scale.span_lo, codes.span_lo);
        CHECK_EQ(scale.span_hi, codes.span_hi);
        CHECK_EQ(scale.span_lo, m.g.vocab_off);
        CHECK_EQ(scale.span_hi, m.g.vocab_off + m.g.n_vocab);
        CHECK_EQ(m.g.n_vocab, rank == 5 ? 21120 : 21632);
        /* IQ8R (group 256) declares its head at the 64-row slice bound; group 128 keeps the
         * full max_out_rows plane. DSpark's Q is 10 here, inside the slice. */
        CHECK_EQ(b.bufs[m.head_bf16 - 1].d.shape[0], group == 128 ? 128 : 64);
        CHECK_EQ(b.bufs[d.head_bf16 - 1].d.shape[0], d.Q);
        if (group == 256) {
            CHECK_EQ(b.bufs[m.head_q8 - 1].d.shape[0], 64);
            CHECK_EQ(b.bufs[m.head_s8 - 1].d.shape[0], 64);
            const auto* cast = b.op_of(m.head_cast);
            REQUIRE(cast);
            CHECK(in(cast->reads, m.logit_input));
            CHECK(in(cast->reads, m.head_q8));
            CHECK(in(cast->reads, m.head_s8));
        }
        RadBuilder small;
        small.kv_block = 2;
        small.encs = b.encs;
        c.max_tok = 64;
        c.shape_probe = 1;
        REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &c), RAD_OK);
        CHECK_EQ(ops_differing(b, small, 64), 0);
        REQUIRE_EQ(b.bufs.size(), small.bufs.size());
        for (size_t j = 0; j < b.bufs.size(); ++j) {
            CHECK_EQ(b.bufs[j].name, small.bufs[j].name);
            CHECK(b.bufs[j].d.shape[0] >= small.bufs[j].d.shape[0]);
        }
        const auto trunk = kit(b, { 3 }, {});
        const auto context = context_pass(b, *trunk);
        const auto query = query_pass(b, 2, 5, 5);
        const auto steps = run_passes(b, deepseek41::step, { trunk.get(), context.get(), query.get() }, rank, 6);
        REQUIRE(steps_ok(steps));
        for (int p : { 0, 1, 2 }) {
            const auto& issues = steps[p]->issues;
            const rad_op gemm = p == 0 ? m.head_op : p == 1 ? d.c_fc : d.head;
            if (p == 1 && m.zero) { CHECK(issues.empty()); continue; }
            const int64_t rows = p == 2 ? 10 : 3;
            const int64_t k = p == 1 ? 512 : 256;
            const auto w = p == 1 ? d.fc : m.head;
            REQUIRE(m.qops.count(gemm));
            const auto& wire = m.qops.at(gemm);
            const auto* op = b.op_of(gemm);
            REQUIRE(op && op->op == "gemm_nt_q");
            CHECK_EQ(pint(op, "group"), group);
            CHECK_EQ(pint(op, "K"), k);
            CHECK_EQ(pint(op, "N"), p == 1 ? 256 : m.g.n_vocab);
            CHECK_EQ(b.bufs[wire.codes - 1].d.shape[1], k);
            CHECK_EQ(b.bufs[wire.scales - 1].d.shape[1], k / group);
            CHECK(b.bufs[wire.codes - 1].d.shape[0] >= rows);
            size_t i = 0;
            while (i < issues.size() && issues[i].op != gemm) ++i;
            REQUIRE(i > 0 && i < issues.size());
            CHECK_EQ(issues[i - 1].op, wire.op);
            CHECK_EQ(issues[i].n, rows);
            const auto& args = issues[i].opd;
            REQUIRE_EQ(args.size(), 7u);
            CHECK_EQ(args[0].handle, wire.codes);
            CHECK_EQ(args[1].handle, wire.scales);
            CHECK_EQ(args[2].handle, w);
            CHECK_EQ(args[3].handle, m.wsc.at(w));
            CHECK_EQ(args[4].handle, p == 0 ? m.head_bf16 : p == 1 ? d.c : d.head_bf16);
            if (p == 1) continue;
            REQUIRE(i + 1 < issues.size());
            const auto& cast = issues[i + 1];
            CHECK_EQ(cast.op, p == 0 ? m.head_cast : d.head_cast);
            CHECK_EQ(cast.n, rows);
            CHECK_EQ(pstr(b.op_of(cast.op), "to"), "f32");
            REQUIRE_EQ(cast.opd.size(), 2u);
            CHECK_EQ(cast.opd[0].handle, args[4].handle);
            CHECK_EQ(cast.opd[1].handle, p == 0 ? m.logits : d.logits);
        }
    }
}

/* At 16 slots (max_spec 5) one DeepSeek 1214 V2 step asks for 96 trunk logit rows and 80 DSpark
 * query rows; IQ8R's narrow gemm_nt_q kernel caps M at 64. The head declares its quantiser,
 * GEMM and cast at one 64-row slice and issue_head repeats the three ops per slice (64 + 32 and
 * 64 + 16), reusing the scratch planes while rad_op_reads on the cast keeps the input, codes and
 * scales live through the last cast against the logits planes that overlap later slices. */
TEST(ds41_iq8r_sliced_logits_cover_16_slots_within_the_64_row_head_bound) {
    Ds41Meta dm(2, false, true, 3, false, 3, 5);
    dm.meta.n_vocab = 129280;
    MetaKV mk(dm.meta);
    mk.set("deepseek41.expert_count", "16");   /* 4 even whole experts per rank at TP4, trunk + draft */
    mk.m.n_expert = 16;
    for (int rank = 0; rank < 4; ++rank) {
        auto c = ds41_ctx(RAD_BF16, rank, 4);
        c.max_seqs = 16;
        c.max_spec = 5;
        c.max_tok = 96;    /* 16 * (5 + 1) = 96 main rows, 16 * 5 = 80 draft rows */
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const auto iq8r = rad_enc_iq8r();
        b.encs.emplace_back("output.weight", iq8r);
        b.encs.emplace_back("dspark.fc.weight", iq8r);
        REQUIRE_EQ(deepseek41::declare(&b, mk.meta(), &c), RAD_OK);
        const auto& m = *deepseek41::models[rank];
        const auto& d = m.dsp;
        REQUIRE(d.on && m.head_op && d.head && m.head_cast && d.head_cast);
        CHECK_EQ(m.ne_rank, 4);
        CHECK_EQ(d.ne_rank, 4);
        CHECK_EQ(m.g.max_logit_rows, 96);
        CHECK_EQ(d.Q, 80);
        const int64_t D = m.c.n_embd, V = m.g.n_vocab;
        const auto* head = b.op_of(m.head_op);
        const auto* dhead = b.op_of(d.head);
        REQUIRE(head && dhead);
        CHECK_EQ(head->op, "gemm_nt_q");
        CHECK_EQ(dhead->op, "gemm_nt_q");
        CHECK_EQ(pint(head, "N"), V);
        CHECK_EQ(pint(head, "K"), D);
        CHECK_EQ(pint(head, "group"), 256);
        CHECK_EQ(pstr(head, "dtype"), "i8a8h");
        REQUIRE(param(head, "M") && param(dhead, "M"));
        CHECK_EQ(param(head, "M")->ihi, 64);
        CHECK_EQ(param(dhead, "M")->ihi, 64);
        CHECK_EQ(b.bufs[m.head_bf16 - 1].d.shape[0], 64);
        CHECK_EQ(b.bufs[m.head_q8 - 1].d.shape[0], 64);
        CHECK_EQ(b.bufs[m.head_s8 - 1].d.shape[0], 64);
        CHECK_EQ(b.bufs[m.head_q8 - 1].d.shape[1], D);
        CHECK_EQ(b.bufs[m.head_s8 - 1].d.shape[1], D / 256);
        CHECK_EQ(b.bufs[d.head_bf16 - 1].d.shape[0], 64);
        CHECK_EQ(b.bufs[d.head_q8 - 1].d.shape[0], 64);
        CHECK_EQ(b.bufs[d.head_s8 - 1].d.shape[0], 64);
        const auto* mc = b.op_of(m.head_cast);
        const auto* dc = b.op_of(d.head_cast);
        REQUIRE(mc && dc);
        CHECK(in(mc->reads, m.logit_input));
        CHECK(in(mc->reads, m.head_q8));
        CHECK(in(mc->reads, m.head_s8));
        CHECK(in(mc->writes, m.logits));
        CHECK(in(dc->reads, d.rows));
        CHECK(in(dc->reads, d.head_q8));
        CHECK(in(dc->reads, d.head_s8));
        CHECK(in(dc->writes, d.logits));
        const auto trunk = kit(b, std::vector<int>(16, 6), {});
        const auto context = context_pass(b, *trunk);
        const auto query = query_pass(b, 16, 5, 5);
        const auto steps = run_passes(b, deepseek41::step, { trunk.get(), context.get(), query.get() },
                                      rank, 4);
        REQUIRE(steps_ok(steps));
        auto check_slices = [&](const RadCtx& st, rad_op gemm, rad_op cast, rad_buf input,
                                rad_buf output, rad_buf temp, rad_buf q8, rad_buf s8,
                                rad_buf w, int64_t rows) {
            const auto& wire = m.qops.at(gemm);
            REQUIRE(wire.sliced);
            CHECK_EQ(wire.codes, q8);
            CHECK_EQ(wire.scales, s8);
            const auto* qop = b.op_of(wire.op);
            REQUIRE(qop && qop->op == "had_quant_act_i8g");
            CHECK_EQ(pint(qop, "group"), 256);
            CHECK_EQ(pint(qop, "n"), D);
            REQUIRE(param(qop, "M"));
            CHECK_EQ(param(qop, "M")->ihi, 64);
            const auto& issues = st.issues;
            int slices = 0;
            for (size_t i = 0; i < issues.size(); ++i) {
                if (issues[i].op != gemm) continue;
                const int64_t first = (int64_t)slices * 64;
                const int64_t part = std::min<int64_t>(64, rows - first);
                REQUIRE(i >= 1 && i + 1 < issues.size());
                const RecIssue& q = issues[i - 1];
                const RecIssue& g = issues[i];
                const RecIssue& cc = issues[i + 1];
                CHECK_EQ(q.op, wire.op);
                CHECK_EQ(q.n, part);
                CHECK_EQ(g.n, part);
                CHECK_EQ(cc.op, cast);
                CHECK_EQ(cc.n, part);
                REQUIRE_EQ(q.opd.size(), 3u);
                CHECK_EQ(q.opd[0].handle, input);
                CHECK_EQ(q.opd[0].offset, first * D);
                CHECK_EQ(q.opd[0].rows, part);
                CHECK_EQ(q.opd[1].handle, q8);
                CHECK_EQ(q.opd[1].rows, part);
                CHECK_EQ(q.opd[2].handle, s8);
                CHECK_EQ(q.opd[2].rows, part);
                REQUIRE_EQ(g.opd.size(), 7u);
                CHECK_EQ(g.opd[0].handle, q8);
                CHECK_EQ(g.opd[1].handle, s8);
                CHECK_EQ(g.opd[2].handle, w);
                CHECK_EQ(g.opd[3].handle, m.wsc.at(w));
                CHECK_EQ(g.opd[4].handle, temp);
                CHECK_EQ(g.opd[4].rows, part);
                REQUIRE_EQ(cc.opd.size(), 2u);
                CHECK_EQ(cc.opd[0].handle, temp);
                CHECK_EQ(cc.opd[1].handle, output);
                CHECK_EQ(cc.opd[1].offset, first * V);
                CHECK_EQ(cc.opd[1].rows, part);
                for (const RecIssue* is : { &q, &g, &cc })
                    for (const auto& od : is->opd)
                        if (od.kind == RAD_OPK_BUF && od.handle)
                            CHECK(operand_fits(b.bufs[od.handle - 1].d.shape,
                                               b.bufs[od.handle - 1].d.rank, od));
                ++slices;
            }
            CHECK_EQ(slices, (int)((rows + 63) / 64));
        };
        check_slices(*steps[0], m.head_op, m.head_cast, m.logit_input, m.logits,
                     m.head_bf16, m.head_q8, m.head_s8, m.head, 96);
        check_slices(*steps[2], d.head, d.head_cast, d.rows, d.logits,
                     d.head_bf16, d.head_q8, d.head_s8, m.head, 80);
        for (const std::string& f : lint_step(b, view(steps))) {
            bool ours = false;
            for (const char* n : { "head_bf16", "head_q8", "head_s8", "logit_input", "logits" })
                ours |= f.find(n) != std::string::npos;
            CHECK(!ours);
        }
    }
}

TEST(ds41_quantised_grouped_output_writes_dense_tiles_then_copies_with_the_actual_stride) {
    Ds41Meta dm(2, false, true);
    RadBuilder b;
    b.kv_block = 2;
    ds41_encs(b);
    b.encs.emplace_back("attn_output_a.", rad_enc_iq8r());
    auto c = ds41_ctx(RAD_BF16, 0, 1);
    c.max_spec = 3;
    REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
    const auto& m = *deepseek41::models[0];
    REQUIRE_EQ(m.gr, 2);
    REQUIRE(m.oa_group && m.dsp.oa_group);
    const auto trunk = kit(b, { 3 }, {});
    const auto query = query_pass(b, 1, 3, 3);
    auto steps = run_passes(b, deepseek41::step, { trunk.get(), query.get() });
    REQUIRE(steps_ok(steps));
    for (int pass : { 0, 1 }) {
        const auto& ops = steps[pass]->issues;
        const auto& layers = pass ? m.dsp.st : m.layers;
        const auto group = pass ? m.dsp.oa_group : m.oa_group;
        for (const auto& layer : layers) for (size_t j = 0; j < 2; ++j) {
            size_t i = 0;
            while (i < ops.size() && ops[i].op != layer.o_a[j]) ++i;
            REQUIRE(i > 0 && i + 1 < ops.size());
            CHECK_EQ(ops[i - 1].opd[0].offset, (int64_t)j * 1024);
            CHECK_EQ(ops[i - 1].opd[0].cols, 1024);
            CHECK_EQ(ops[i].opd[4].handle, group);
            CHECK_EQ(ops[i].opd[4].cols, 0);
            const auto& copy = ops[i + 1];
            CHECK_EQ(copy.op, layer.o_a_copy[j]);
            CHECK_EQ(copy.opd[0].handle, group);
            CHECK_EQ(copy.opd[1].handle, pass ? m.dsp.oa : m.oa);
            CHECK_EQ(copy.opd[1].offset, (int64_t)j * m.c.o_rank);
            CHECK_EQ(copy.opd[1].cols, m.c.o_rank);
        }
    }
}

TEST(ds41_query_quantiser_reuse_obeys_input_rotation_group_and_intervening_writes) {
    const auto plain = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    auto rot = plain;
    rad_enc_copy_str(rot.transform, "fwht128");
    for (int mode = 0; mode < 6; ++mode) {
        /* Q-A and KV share a 256-wide input. A Q-B of the same width and group
         * overwrites it in DSpark, where KV runs after Q-B. */
        const bool same_width = mode == 1, indexed = mode == 2;
        const bool unrotated = mode == 3, refused = mode == 4, wide = mode == 5;
        Ds41Meta dm(2, false, true, 3, false, 3, 5);
        for (size_t i = 0; i < dm.k.size(); ++i)
            if (dm.k[i] == "deepseek41.attention.q_lora_rank")
                dm.vp[i] = same_width || wide ? "256" : "128";
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        b.encs.emplace_back("attn_q_a.weight", rot);
        b.encs.emplace_back("attn_kv.weight", unrotated ? plain : rot);
        for (int l = 0; l < 6; ++l)
            b.encs.emplace_back("blk." + std::to_string(l) + ".attn_q_b.weight", wide ? rad_enc_iq8r() : rot);
        if (indexed) b.encs.emplace_back("indexer.attn_q_b.weight", rot);
        if (refused) b.refuse.insert("rmsnorm_had_quant_i8g");
        auto c = ds41_ctx(RAD_BF16, 0, 6);
        c.max_spec = 5;
        REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
        const auto& m = *deepseek41::models[0];
        const auto& d = m.dsp;
        const auto trunk = kit(b, { 3 }, {});
        const auto ctx = context_pass(b, *trunk);
        const auto query = query_pass(b, 1, 5, 5);
        const auto steps = run_passes(b, deepseek41::step, { trunk.get(), ctx.get(), query.get() }, 0, 6);
        REQUIRE(steps_ok(steps));
        const auto count = [&](int pass, rad_op op) {
            int n = 0;
            for (const auto& i : steps[pass]->issues) if (i.op == op) ++n;
            return n;
        };
        REQUIRE(m.layers[1].i_score);
        for (int pass : { 0, 2 }) {
            const auto& layers = pass ? d.st : m.layers;
            for (const auto& l : layers) {
                const bool idx = indexed && l.i_score;
                const bool fused = !idx && !refused;
                CHECK_EQ(l.qb_f != 0, fused);
                CHECK_EQ(l.reuse_kv, !unrotated && (!pass || !same_width));
                CHECK_EQ(l.reuse_qb, idx);
                CHECK_EQ(count(pass, l.q_an), fused ? 0 : 1);
                CHECK_EQ(count(pass, m.qops.at(l.kv_g).op), l.reuse_kv ? 0 : 1);
                CHECK_EQ(count(pass, m.qops.at(l.q_b).op), fused || idx ? 0 : 1);
                if (fused) {
                    CHECK_EQ(count(pass, l.qb_f), 1);
                    CHECK_EQ(pint(b.op_of(l.qb_f), "group"), wide ? 256 : 128);
                    for (const auto& issue : steps[pass]->issues) if (issue.op == l.qb_f) {
                        REQUIRE_EQ(issue.opd.size(), 6u);
                        CHECK_EQ(issue.opd[3].handle, m.qops.at(l.q_b).codes);
                        CHECK_EQ(issue.opd[4].handle, m.qops.at(l.q_b).scales);
                        CHECK_EQ(issue.opd[5].handle, pass ? d.qrn : m.qrn);
                    }
                }
            }
        }
        for (size_t i = 0; i < d.st.size(); ++i) {
            CHECK_EQ(count(1, d.st[i].d_kv), 1);
            CHECK_EQ(count(1, m.qops.at(d.st[i].d_kv).op), i == 0 ? 1 : 0);
        }
    }
}

namespace {
struct Ds41Option {
    const char* name;
    bool set = std::getenv(name) != nullptr;
    std::string old = set ? std::getenv(name) : "";
    Ds41Option(const char* key, const char* value) : name(key) { setenv(name, value, 1); }
    ~Ds41Option() { if (set) setenv(name, old.c_str(), 1); else unsetenv(name); }
};
}  /* namespace */

TEST(ds41_dspark_couples_all_predictions_and_preserves_greedy_tokens) {
    Ds41Option cand("RADIANCE_DS41_DSPARK_CAND", "32");
    Ds41Option temp("RADIANCE_DS41_COUPLE_QTEMP", "0.7");
    for (int world : { 1, 6 }) for (int rank = 0; rank < world; ++rank) {
        Ds41Meta dm(2, false, true, 3, false, 3, 5);
        auto c = ds41_ctx(RAD_F8E4M3, rank, world);
        c.max_spec = 5;
        c.draft_coupling = 1;
        c.max_tok = 1024;
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
        const auto& d = deepseek41::models[rank]->dsp;
        REQUIRE(d.propose && d.draws && d.state);
        const auto& draw = b.bufs[d.draws - 1];
        const auto& state = b.bufs[d.state - 1];
        CHECK_EQ(draw.name, "mtp_couple_draws");
        CHECK_EQ(state.name, "mtp_couple_state");
        CHECK_EQ(draw.d.kind, RAD_BUF_PERSIST);
        CHECK_EQ(state.d.kind, RAD_BUF_PERSIST);
        CHECK_EQ(draw.d.dtype, (uint32_t)RAD_U32);
        CHECK_EQ(state.d.dtype, (uint32_t)RAD_U32);
        CHECK_EQ(draw.d.shape[0], c.max_seqs);
        CHECK_EQ(draw.d.shape[1], (int64_t)RAD_MTP_COUPLE_DRAW_WORDS);
        CHECK_EQ(state.d.shape[0], 5);
        CHECK_EQ(state.d.shape[1], c.max_seqs);
        CHECK_EQ(state.d.shape[2], (int64_t)RAD_MTP_COUPLE_STATE_WORDS);
        CHECK_EQ(b.drafter.proposal_pitch, 5);
        const auto* op = b.op_of(d.propose);
        REQUIRE(op && op->op == "dflash_couple_propose");
        CHECK_EQ(pint(op, "steps"), 5);
        CHECK_EQ(pint(op, "anchor_stride"), 5);
        CHECK_EQ(pint(op, "max_rounds"), 5);
        CHECK_EQ(pint(op, "top_k"), 32);
        CHECK_EQ(pint(op, "n_vocab"), dm.meta.n_vocab);
        REQUIRE(param(op, "q_temp"));
        CHECK_EQ(param(op, "q_temp")->dval, 0.7);

        RadBuilder small;
        small.kv_block = 2;
        ds41_encs(small);
        c.max_tok = 64;
        c.shape_probe = 1;
        REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &c), RAD_OK);
        CHECK_EQ(ops_differing(b, small, 64), 0);
        for (int rows : { 1, 2 }) {
            auto query = query_pass(b, rows, 5, 5);
            query->b.seq_ids = query->sidx.data();
            const auto pass = run_passes(b, deepseek41::step, { query.get() }, rank, world);
            REQUIRE(steps_ok(pass));
            const auto& issued = pass[0]->issues;
            REQUIRE(issued.size() >= 2);
            CHECK_EQ(issued[issued.size() - 2].op, d.select);
            const auto& proposal = issued.back();
            CHECK_EQ(proposal.op, d.propose);
            CHECK_EQ(proposal.n, rows);
            REQUIRE_EQ(proposal.opd.size(), 10u);
            const auto& args = proposal.opd;
            CHECK_EQ(args[0].handle, d.cand_);
            CHECK_EQ(args[0].rows, rows * 5);
            CHECK_EQ(args[1].handle, d.unary);
            CHECK_EQ(args[2].handle, 0u);
            CHECK(args[3].raw == query->b.token_ids);
            CHECK_EQ(args[4].handle, d.mk1);
            CHECK_EQ(args[5].handle, d.mk2);
            CHECK(args[6].raw == query->b.seq_ids);
            CHECK_EQ(args[7].handle, d.draws);
            CHECK_EQ(args[7].rows, rows);
            CHECK_EQ(args[8].handle, d.tokens);
            CHECK_EQ(args[8].rows, rows);
            CHECK_EQ(args[9].handle, d.state);
            for (const auto& layer : d.st) {
                REQUIRE(layer.pcn_f && !layer.post_a && !layer.cn_f);
                auto index = [&](rad_op h) {
                    size_t n = 0;
                    while (n < issued.size() && issued[n].op != h) ++n;
                    return n;
                };
                const size_t post = index(layer.pcn_f), mix = index(layer.mix_f);
                REQUIRE(post < mix && mix < index(layer.post_f));
                CHECK_EQ(issued[post].n, 5 * rows);
                CHECK_EQ(issued[mix].n, 5 * rows);
                REQUIRE_EQ(issued[post].opd.size(), 9u);
                CHECK_EQ(issued[post].opd[2].handle, d.post);
                CHECK_EQ(issued[post].opd[3].handle, d.comb);
                CHECK_EQ(issued[post].opd[4].handle, d.h1);
                CHECK_EQ(issued[post].opd[5].handle, d.pre_a);
                CHECK_EQ(issued[post].opd[8].handle, d.act.x);
            }
        }
        auto short_query = query_pass(b, 1, 5, 3);
        short_query->b.seq_ids = short_query->sidx.data();
        const auto bad = run_passes(b, deepseek41::step, { short_query.get() }, rank, world);
        CHECK(!bad[0]->step_fail.empty());
        CHECK(bad[0]->issues.empty());
    }
}

TEST(ds41_dspark_coupling_fails_closed_but_missing_post_fusion_is_optional) {
    Ds41Meta dm(2, false, true);
    auto c = ds41_ctx(RAD_BF16, 0, 3);
    c.max_spec = 3;
    c.draft_coupling = 1;
    for (int mode = 0; mode < 4; ++mode) {
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        if (mode == 0) b.undeclared.insert("dflash_couple_propose");
        if (mode == 1) b.refuse.insert("dflash_couple_propose");
        if (mode == 2) b.refuse.insert("mhc_post_collapse_rmsnorm");
        c.dspark_walk = mode == 3;
        if (mode == 2) {
            REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
            const auto& layer = deepseek41::models[0]->dsp.st.front();
            CHECK(layer.post_a && (layer.cn_f || (layer.col_f && layer.norm_f)) && !layer.pcn_f);
        } else CHECK_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_E_UNSUPPORTED);
    }
    c.dspark_walk = 0;
    for (const auto& p : { std::make_pair("RADIANCE_DS41_COUPLE_QTEMP", "nan"),
                           std::make_pair("RADIANCE_DS41_COUPLE_QTEMP", "0"),
                           std::make_pair("RADIANCE_DS41_DSPARK_CAND", "17"),
                           std::make_pair("RADIANCE_DS41_DSPARK_CAND", "34") }) {
        Ds41Option bad(p.first, p.second);
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        CHECK_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_E_INVAL);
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

TEST(ds41_exact_tp6_fuses_both_reductions_on_every_rank_only_for_short_steps) {
    for (int rank = 0; rank < 6; ++rank) {
        for (bool exact : {false, true}) {
            Ds41Meta dm(2, false, false, 4);
            RadBuilder b;
            b.kv_block = 2;
            ds41_encs(b);
            auto ctx = ds41_ctx(RAD_BF16, rank, 6);
            ctx.tp_wire_lossy = !exact;
            REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &ctx), RAD_OK);
            for (int rows : {1, 32, 33}) {
                auto batch = kit(b, {}, {rows}, 0);
                auto passes = run_passes(b, deepseek41::step, {batch.get()}, rank, 6);
                REQUIRE(steps_ok(passes));
                auto ops = issued_ops(b, *passes[0]);
                CHECK_EQ(count_issued(ops, "ar_mhc_post_collapse_rmsnorm"),
                         exact && rows <= 32 ? 7 : 0);
            }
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

/* Follow each projection back to the latest writer of its per-K codes: a quantiser of its bf16
 * input, or the fused query norm, which writes the codes and the bf16 row together.
 * A shared pair may span unrelated work between indexer Q-B and Q-B. */
const RecIssue* ds41_producer(const RadBuilder& b, const RadCtx& step, size_t i) {
    const auto codes = step.issues[i].opd[0].handle;
    while (i) {
        const auto& q = step.issues[--i];
        const auto* op = b.op_of(q.op);
        if (!op) continue;
        if ((op->op == "had_quant_act_i8g" || op->op == "quant_act_i8g") &&
            q.opd.size() == 3 && q.opd[1].handle == codes) return &q;
        if (op->op == "rmsnorm_had_quant_i8g" && q.opd.size() == 6 && q.opd[3].handle == codes) return &q;
    }
    return nullptr;
}

/* Each layer needs exactly two quantisations: xn for Q-A / KV (also the ratio-one compressor),
 * qrn for Q-B (also the indexer at layer 1). The order of the projections is the program's. */
void ds41_projections(const RadBuilder& b, const RadCtx& step, bool multi, bool draft) {
    const auto& m = *deepseek41::models[step.rank];
    const auto& d = m.dsp;
    const auto rows = step.batch->n_tok;
    const auto xn = draft ? d.xn : m.xn, qr = draft ? d.qr : m.qr, qrn = draft ? d.qrn : m.qrn;
    struct Want { rad_buf src, dst; int group, seen; };
    std::map<rad_weight, Want> want;
    std::vector<size_t> width;                       /* projections that share each group's input */
    for (const auto& l : draft ? d.st : m.layers) {
        const bool indexed = !draft && l.l == 1;
        const int g = (int)width.size();
        want[l.wq_a] = { xn, qr, g, 0 };
        want[l.wkv] = { xn, draft ? d.kv_ : m.kv, g, 0 };
        const bool comp = indexed && l.r == 1;
        if (comp) want[l.comp_w] = { xn, m.pooled, g, 0 };
        width.push_back(comp ? 3 : 2);
        want[l.wq_b] = { qrn, draft ? d.q : m.q, g + 1, 0 };
        if (indexed) want[l.iq_w] = { qrn, m.iq, g + 1, 0 };
        width.push_back(indexed ? 2 : 1);
    }
    std::vector<const RecIssue*> producer(width.size(), nullptr);
    for (size_t i = 0; i < step.issues.size(); ++i) {
        const auto& is = step.issues[i];
        const auto* op = b.op_of(is.op);
        REQUIRE(op);
        const bool fused = op->op == "gemm_nt_q_multi";
        if (!fused && op->op != "gemm_nt_q") continue;
        REQUIRE_EQ(is.opd.size(), fused ? (size_t)21 : (size_t)7);
        const size_t n = op->w.size() / 2;
        REQUIRE(fused ? n > 1 : n == 1);
        if (!want.count(op->w[0])) { CHECK(!fused); continue; }
        const int group = want.at(op->w[0]).group;
        CHECK_EQ(fused, multi && width[group] > 1);
        if (fused) CHECK_EQ(n, width[group]);
        const auto* q = ds41_producer(b, step, i);
        REQUIRE(q);
        if (!producer[group]) producer[group] = q;
        CHECK(producer[group] == q);
        const auto* quant = b.op_of(q->op);
        const bool normed = quant->op == "rmsnorm_had_quant_i8g";
        const bool query = want.at(op->w[0]).src == qrn;
        /* Only a Q-B alone on its row takes the fused norm; the indexer's reads the row first. */
        CHECK_EQ(normed, query && width[group] == 1);
        CHECK_EQ(q->opd[0].handle, normed ? qr : query ? qrn : xn);
        if (normed) CHECK_EQ(q->opd[5].handle, qrn);
        else CHECK_EQ(quant->op, "had_quant_act_i8g");
        CHECK_EQ(q->n, rows);
        CHECK_EQ(is.n, rows);
        const int k = query ? 128 : 256;
        CHECK_EQ(pint(op, "K"), k);
        CHECK_EQ(pint(op, "group"), 128);
        CHECK_EQ(pstr(op, "dtype"), "i8a8h");
        CHECK_EQ(pint(quant, "n"), k);
        CHECK_EQ(pint(quant, "group"), 128);
        const auto pair = m.dense_pairs.find({ k, 128 });
        REQUIRE(pair != m.dense_pairs.end());
        CHECK_EQ(is.opd[0].handle, pair->second.first);
        CHECK_EQ(is.opd[1].handle, pair->second.second);
        for (int j = 0; j < 2; ++j) {
            CHECK_EQ(is.opd[j].handle, q->opd[j + (normed ? 3 : 1)].handle);
            CHECK_EQ(is.opd[j].rows, rows);
        }
        for (size_t j = 0; j < n; ++j) {
            const auto w = op->w[2 * j];
            REQUIRE(want.count(w) && w <= b.weights.size() && m.wsc.count(w));
            auto& p = want.at(w);
            CHECK_EQ(p.group, group);
            ++p.seen;
            const auto base = fused ? 6 + 2 * j : 2;
            CHECK_EQ(is.opd[base].handle, w);
            CHECK_EQ(is.opd[base + 1].handle, m.wsc.at(w));
            CHECK_EQ(op->w[2 * j + 1], m.wsc.at(w));
            const auto& y = is.opd[fused ? 16 + j : 4];
            CHECK_EQ(y.handle, p.dst);
            CHECK_EQ(y.rows, rows);
            CHECK_EQ(y.cols, 0);
            const auto out = b.weights[w - 1].d.shape[0];
            CHECK_EQ(pint(op, fused ? (j == 0 ? "N0" : j == 1 ? "N1" : "N2") : "N"), out);
            if (fused) CHECK_EQ(pint(op, j == 0 ? "src0" : j == 1 ? "src1" : "src2"), 0);
        }
        if (fused) {
            for (size_t j = 2; j < 6; ++j) CHECK_EQ(is.opd[j].kind, (uint32_t)RAD_OPK_NONE);
            for (size_t j = 6 + 2 * n; j < 16; ++j) CHECK_EQ(is.opd[j].kind, (uint32_t)RAD_OPK_NONE);
            for (size_t j = 16 + n; j < 21; ++j) CHECK_EQ(is.opd[j].kind, (uint32_t)RAD_OPK_NONE);
        }
    }
    for (const auto& [w, p] : want) CHECK_EQ(p.seen, 1);
    /* One quantisation a group, and none beside them. */
    int quants = 0;
    for (const auto& is : step.issues) {
        const auto& name = b.op_of(is.op)->op;
        if (is.opd.empty()) continue;
        const auto src = is.opd[0].handle;
        quants += (name == "had_quant_act_i8g" || name == "quant_act_i8g") ? src == xn || src == qrn
                                                                          : name == "rmsnorm_had_quant_i8g";
    }
    CHECK_EQ(quants, (int)width.size());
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
        REQUIRE(quant);
        if (quant->op == "rmsnorm_had_quant_i8g") continue;   /* ds41_projections checks Q-B's */
        REQUIRE(quant->op == "had_quant_act_i8g");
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
            if (is.op == m.dsp.st[0].moe.op_hq) {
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
    /* An MXFP4 trunk was refused while only the drafter had the group-32 pair. Every layer now
     * brings its own, so it is served, and each projection must read that pair. */
    RadBuilder all;
    all.kv_block = 2;
    all.encs = {{"ffn_gate_up_exps", mx}, {"ffn_down_exps", mx}};
    auto ctx = ds41_ctx(RAD_BF16, 0, 4);
    ctx.max_tok = 128;
    REQUIRE_EQ(deepseek41::declare(&all, mk.meta(), &ctx), RAD_OK);
    const auto& m = *deepseek41::models[0];
    auto trunk = kit(all, {6, 6}, {});
    const auto steps = run_passes(all, deepseek41::step, {trunk.get()}, 0, 4);
    REQUIRE(steps_ok(steps));
    int projections = 0;
    for (const auto& is : steps[0]->issues) {
        const auto* op = all.op_of(is.op);
        REQUIRE(op);
        if (op->op != "moe_gemm_q") continue;
        CHECK_EQ(pstr(op, "dtype"), "mxfp4a8");
        CHECK_EQ(pint(op, "a_group"), 32);
        const auto& a = projections % 2 ? m.mw.eff : m.mw.h;
        REQUIRE(is.opd.size() >= 2 && a.q && a.s);
        CHECK_EQ(is.opd[0].handle, a.q);
        CHECK_EQ(is.opd[1].handle, a.s);
        ++projections;
    }
    CHECK_EQ(projections, 6);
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

/* 1214 V2's layers 35 to 39 as stored: 384 experts at four rate pairs (128 U1/U1, 208 U2/U2, 24 U3/U3,
 * 24 U3/U4), scattered over the ids, beside an MXFP4 drafter. V1 never has more than three. */
TEST(ds41_1214_v2_layer_of_four_rate_pairs) {
    auto trellis = [](uint32_t dt, int rows) {
        RadEncoding e{};
        rad_enc_copy_str(e.scheme, "trellis");
        rad_enc_add_plane(&e, "codes", dt, 1, 1);
        rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
        const int t = rad_enc_add_table(&e, "trellis", RAD_I8, 1 << (dt == RAD_U1 || dt == RAD_U2 ? 15 : 16), 1);
        e.plane[t].block[0] = rows;
        rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
        rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
        rad_enc_copy_str(e.transform, "fwht128");
        return e;
    };
    auto pair_of = [](int id) {
        const int at = id * 5 % 384;
        return at < 128 ? 0 : at < 336 ? 1 : at < 360 ? 2 : 3;
    };
    const uint32_t gu[] = { RAD_U1, RAD_U2, RAD_U3, RAD_U3 }, dn[] = { RAD_U1, RAD_U2, RAD_U3, RAD_U4 };
    for (int world : { 2, 4 }) {
        std::vector<int> held(384);
        for (int rank = 0; rank < world; ++rank) {
            Ds41Meta dm(2, false, true);
            dm.meta.n_expert = 384;
            for (size_t i = 0; i < dm.k.size(); ++i) {
                if (dm.k[i] == "deepseek41.expert_count") dm.vp[i] = "384";
                if (dm.k[i] == "deepseek41.expert_feed_forward_length") dm.vp[i] = "2304";
            }
            RadBuildCtx c = ds41_ctx(RAD_F8E4M3, rank, world);
            c.max_spec = 3;
            RadBuilder b;
            b.kv_block = 2;
            const auto mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
            b.encs.emplace_back("blk.3.ffn_gate_up_exps", mx);
            b.encs.emplace_back("blk.3.ffn_down_exps", mx);
            for (int i = 0; i < 384; ++i) {
                const std::string tail = "_exps." + std::to_string(i) + ".weight";
                b.encs.emplace_back("gate_up" + tail, trellis(gu[pair_of(i)], 512));
                b.encs.emplace_back("down" + tail, trellis(dn[pair_of(i)], 1024));
            }
            b.encs.emplace_back("shexp.weight", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128));
            REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
            const auto& moe = deepseek41::models[rank]->layers[0].moe;
            REQUIRE_EQ(moe.cohorts.size(), (size_t)4);
            std::vector<int64_t> lens;
            int64_t next = 0;
            for (const auto& co : moe.cohorts) {
                CHECK_EQ(co.base, next);
                next += co.len;
                lens.push_back(co.len);
                CHECK(co.op[0] != 0 && co.op[1] != 0);
                for (int64_t i = co.base; i < co.base + co.len; ++i) {
                    const int id = (int)moe.gid(i);
                    REQUIRE(id >= 0 && id < 384);
                    ++held[id];
                    CHECK_EQ(pair_of(id), pair_of((int)moe.gid(co.base)));
                }
            }
            CHECK_EQ(next, 384 / world);
            std::sort(lens.begin(), lens.end());
            CHECK(lens == std::vector<int64_t>({ 24 / world, 24 / world, 128 / world, 208 / world }));
        }
        for (int n : held) CHECK_EQ(n, 1);
    }
}

/* Mixed rates outside the configuration the fast program was proven in are served by Radiance's
 * program: the same experts and labels, no multi launch and no four-rank fused reduction. */
TEST(ds41_1214_mixed_rates_outside_the_fast_program_are_served) {
    enum Mode { Layer, Lossy, Spec, Attention, WideGroup, WideHead };
    for (int world : {2, 4}) for (Mode mode : {Layer, Lossy, Spec, Attention, WideGroup, WideHead})
    for (int rank = 0; rank < world; ++rank) {
        /* One rate's four experts over four ranks are odd counts without the paired dealing. */
        if (mode == Layer && world == 4) continue;
        Ds41Meta dm(2);
        MetaKV mk(dm.meta);
        ds41_mixed_meta(mk, false, false);
        RadBuilder b;
        auto ctx = ds41_ctx(RAD_F8E4M3, rank, world);
        ds41_mixed_encs(b, 2, true);
        if (mode == Layer) {   /* bf16 experts beside the IQR layers */
            b.encs.insert(b.encs.begin(), {"blk.1.ffn_gate_up_exps", rad_enc_plain(RAD_BF16)});
            b.encs.insert(b.encs.begin(), {"blk.1.ffn_down_exps", rad_enc_plain(RAD_BF16)});
        }
        if (mode == Lossy) ctx.tp_wire_lossy = 1;
        if (mode == Spec) ctx.max_spec = 1;
        if (mode == Attention) mk.set("deepseek41.attention.output_group_count", world == 2 ? "1" : "2");
        if (mode == WideGroup)
            b.encs.insert(b.encs.begin(), {"blk.2.attn_q_a.weight", rad_enc_iq8r()});
        if (mode == WideHead) {   /* 1214 V2's output head: one scale a 256 columns */
            mk.m.n_vocab = 129280;
            b.encs.insert(b.encs.begin(), {"output.weight", rad_enc_iq8r()});
        }
        int rc = RAD_OK;
        const auto err = stderr_of([&] { rc = deepseek41::declare(&b, mk.meta(), &ctx); });
        if (rc < 0) std::fprintf(stderr, "    TP%d rank %d mode %d: %s\n", world, rank, (int)mode, err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        const auto& m = *deepseek41::models[rank];
        /* A 256-column weight keeps the fast program; only its own layer steps out of the launch. */
        const bool fast = mode == WideGroup || mode == WideHead;
        CHECK_EQ(count_op(b, "gemm_nt_q_multi") > 0, fast);
        if (fast) CHECK_EQ(m.layers[2].qkv_multi != 0, mode == WideHead);
        if (mode == WideHead) {
            REQUIRE(m.wgroup.count(m.head));
            CHECK_EQ(m.wgroup.at(m.head), 256);
        }
        CHECK_EQ(m.ar_pcn4, fast && world == 4);
        if (!fast) CHECK_EQ(count_op(b, "ar_mhc_post_collapse_rmsnorm"), 0);
        REQUIRE_EQ(m.layers[2].expert_order.size(), (size_t)16);
        const auto* router = find_w(b, "blk.2.glm_router.weight");
        REQUIRE(router);
        CHECK(router->row_order == m.layers[2].expert_order);
        auto dec = kit(b, {1}, {});
        auto pre = kit(b, {}, {40});
        CHECK(steps_ok(run_passes(b, deepseek41::step, {dec.get(), pre.get()}, rank, world)));
    }
}

TEST(ds41_1214_mixed_rate_refusals) {
    enum Bad { OddRate, Partial, Nonfinite,
               Rank, ShortSplit, LongSplit, OddSplit, ZeroSplit, WrongTotal, Shared, Output };
    for (int world : {2, 4}) {
        for (Bad bad : {OddRate, Partial, Nonfinite,
                        Rank, ShortSplit, LongSplit, OddSplit, ZeroSplit, WrongTotal, Shared, Output}) {
            Ds41Meta dm(2);
            MetaKV mk(dm.meta);
            ds41_mixed_meta(mk, false, false);
            RadBuilder b;
            auto ctx = ds41_ctx(RAD_BF16, 0, world);
            ds41_mixed_encs(b, 2, true, bad == OddRate, bad == Shared ? 1152 : 2304);
            if (bad == Partial) b.encs[1].second = rad_enc_plain(RAD_BF16);
            if (bad == Nonfinite) b.expert_profile[2][15] = std::numeric_limits<float>::infinity();
            if (bad == Rank) ctx.rank = world;
            if (bad == ShortSplit) ctx.expert_split = world == 2 ? "16" : "8,8";
            if (bad == LongSplit) ctx.expert_split = world == 2 ? "4,6,6" : "2,2,2,4,6";
            if (bad == OddSplit) ctx.expert_split = world == 2 ? "7,9" : "3,5,4,4";
            if (bad == ZeroSplit) ctx.expert_split = world == 2 ? "0,16" : "0,4,6,6";
            if (bad == WrongTotal) ctx.expert_split = world == 2 ? "8,6" : "4,4,4,6";
            if (bad == Shared) mk.set("deepseek41.expert_feed_forward_length", "1152");
            if (bad == Output) mk.set("deepseek41.attention.output_lora_rank", "32");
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

/* At four ranks with fewer output groups than ranks (o_groups = 2, so ranks 2 and 3 are
 * attention-zero), every rank must declare ar_pcn_a and hand the MoE all-reduce to it identically
 * so the collective stays symmetric across all four ranks. */
TEST(ds41_tp4_attention_zero_ranks_declare_fused_ar_pcn_a) {
    Ds41Meta dm(2);
    /* Four ranks require an even count of whole experts per rank (16 / 4 = 4). */
    for (size_t i = 0; i < dm.k.size(); ++i)
        if (dm.k[i] == "deepseek41.expert_count") dm.v[i] = "16";
    dm.vp.clear();
    for (size_t i = 0; i < dm.v.size(); ++i) dm.vp.push_back(dm.v[i].c_str());
    dm.meta.kv_val = dm.vp.data();
    dm.meta.n_expert = 16;
    int ar_pcn_count[4] = {};
    for (int rank = 0; rank < 4; ++rank) {
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, rank, 4);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        const auto& m = *deepseek41::models[rank];
        CHECK_EQ(m.zero, rank >= 2);
        CHECK_EQ(m.layers[0].ar_pcn_a, (rad_op)0);
        CHECK(m.layers[1].ar_pcn_a != 0);
        CHECK(m.layers[2].ar_pcn_a != 0);
        CHECK(m.layers[0].moe.ar_out);
        CHECK(m.layers[1].moe.ar_out);
        for (const auto& o : b.ops)
            if (o.op == "ar_mhc_post_collapse_rmsnorm") ++ar_pcn_count[rank];
    }
    CHECK_EQ(ar_pcn_count[0], 2);
    CHECK_EQ(ar_pcn_count[1], 2);
    CHECK_EQ(ar_pcn_count[2], 2);
    CHECK_EQ(ar_pcn_count[3], 2);
}

/* When DSpark and the vision tower are both present, the vision tower's layer movement groups
 * must start after every language layer and every DSpark draft stage. */
TEST(ds41_vision_groups_follow_dspark_stages) {
    Ds41Meta dm(2, false, /*dspark=*/true, /*n_layer=*/3, /*engram=*/false, /*stages=*/2);
    const std::pair<const char*, const char*> vkv[] = {
        { "vision_config.hidden_size", "1024" },
        { "vision_config.num_attention_heads", "16" },
        { "vision_config.intermediate_size", "2816" },
        { "vision_config.num_hidden_layers", "2" },
        { "vision_config.patch_size", "14" },
        { "vision_config.downsample_ratio", "3" },
        { "vision_config.rope_theta", "10000" },
    };
    for (const auto& e : vkv) { dm.k.push_back(e.first); dm.v.push_back(e.second); }
    dm.kp.clear();
    dm.vp.clear();
    for (size_t i = 0; i < dm.k.size(); ++i) {
        dm.kp.push_back(dm.k[i].c_str());
        dm.vp.push_back(dm.v[i].c_str());
    }
    dm.meta.n_kv = (int)dm.kp.size();
    dm.meta.kv_key = dm.kp.data();
    dm.meta.kv_val = dm.vp.data();

    RadBuilder b;
    b.kv_block = 2;
    ds41_encs(b);
    RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 1);
    build.max_spec = 3;
    build.max_enc_patches = 81;
    int rc = RAD_OK;
    const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
    if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
    REQUIRE_EQ(rc, RAD_OK);

    int vis_blk0_grp = -1;
    int vis_blk1_grp = -1;
    for (const auto& w : b.weights) {
        if (w.name == "v.blk.0.qkv.weight") vis_blk0_grp = w.d.group.layer;
        if (w.name == "v.blk.1.qkv.weight") vis_blk1_grp = w.d.group.layer;
    }
    CHECK_EQ(vis_blk0_grp, 5);
    CHECK_EQ(vis_blk1_grp, 6);
}

/* ==================================================================== GLP control vectors */
namespace {

/* The 4-layer model with a GLP control vector whose alpha is `scales[l]` at layer l (0: not
 * steered), and its decode, 8-row and 40-row prefill and one-token steps, steered or not. `refuse`: an op the
 * fake kernels refuse; `engram`: an Engram block at layer 1; `dspark`: the DSpark drafter declared
 * (declare only, no steps). */
struct CvRun {
    RadBuilder b;
    int rc = RAD_OK;
    std::vector<float> dir, scales;
    RadControlVector cv{};
    std::vector<std::unique_ptr<Kit>> kits;
    std::vector<std::unique_ptr<RadCtx>> steps;
    CvRun(int rank, int world, std::vector<float> sc, bool steer, const char* refuse = nullptr,
          bool engram = false, bool dspark = false)
        : scales(std::move(sc)) {
        Ds41Meta dm(2, false, dspark, 4, engram);
        b.kv_block = 2;
        if (refuse) b.refuse.insert(refuse);
        ds41_encs(b);
        RadBuildCtx build = ds41_ctx(RAD_BF16, rank, world);
        dir.assign(4 * 256, 0.0f);
        cv.dir = dir.data();
        cv.scales = scales.data();
        cv.n_embd = 256;
        cv.n_layers = 4;
        cv.rank = 1;
        if (!scales.empty()) build.cvec = &cv;
        if (dspark) build.max_spec = 3;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        if (rc != RAD_OK) { std::fprintf(stderr, "%s", err.c_str()); return; }
        if (dspark) return;
        kits.push_back(kit(b, { 1, 1 }, {}));
        kits.push_back(kit(b, {}, { 8 }, 0));
        kits.push_back(kit(b, {}, { 40 }, 0));
        kits.push_back(kit(b, { 1 }, {}));
        for (auto& k : kits) k->b.control_vector = steer ? 1 : 0;
        steps = run_passes(b, deepseek41::step, { kits[0].get(), kits[1].get(), kits[2].get(), kits[3].get() },
                           rank, world);
    }
};

}  // namespace

/* GLP's hc_fold_pre_engram site (core/cvec.cpp, read_glp), on one rank and on each of three. A
 * vector that is loaded but not asked for changes no issued op: every step issues the stock
 * program, op for op. A steered step issues one hc_project_mean after each steered layer's post
 * (direction l), one single-stream hc_project on the summed attention output of each layer whose
 * row l + 1 is steered (right behind its all-reduce on three ranks, the fused
 * all-reduce + post given up for it), and a collapse + norm again behind each fold whose fused post
 * collapsed the streams first; nothing else changes, and the step lint finds no new kind of
 * hazard. The last layer steered also redoes the final collapse. Alpha 0 declares no op. With and
 * without an Engram layer (row-sharded and gathered at three ranks), with the step trims on and the
 * three-rank fused all-reduce + post taken where the rows fit it: the defaults, checked here. */
TEST(ds41_glp_vector_folds_after_each_steered_layer_and_projects_the_writer_one_layer_on) {
    CHECK_EQ(deepseek41::step_trims, 6);
    CHECK(deepseek41::ar_pcn3);
    CHECK(deepseek41::engram_split);
    int redo_seen = 0, fin_seen = 0, fused_seen = 0, gath_seen = 0;
    for (bool engram : { false, true })
    for (const std::vector<float>& sc : { std::vector<float>{ 0, 1.5f, 1.5f, 0 },
                                          std::vector<float>{ 0, 1, 1, 1 },
                                          std::vector<float>{ 0, 0, 0, 0 } }) {
        int folds = 0, writers = 0;
        for (int l = 1; l < 4; ++l) folds += sc[(size_t)l] != 0.0f;
        for (int l = 0; l + 1 < 4; ++l) writers += sc[(size_t)l + 1] != 0.0f;
        for (int world : { 1, 3 }) {
            for (int rank = 0; rank < world; ++rank) {
                CvRun stock(rank, world, {}, false, nullptr, engram);
                REQUIRE_EQ(stock.rc, RAD_OK);
                std::set<std::string> stock_lint;
                for (std::string f : lint_step(stock.b, view(stock.steps))) {
                    f.erase(std::remove_if(f.begin(), f.end(), [](char ch) { return ch >= '0' && ch <= '9'; }), f.end());
                    stock_lint.insert(f);
                }
                CvRun off(rank, world, sc, false, nullptr, engram), on(rank, world, sc, true, nullptr, engram);
                REQUIRE_EQ(off.rc, RAD_OK);
                REQUIRE_EQ(on.rc, RAD_OK);
                CHECK(steps_ok(off.steps));
                CHECK(steps_ok(on.steps));
                CHECK_EQ(count_op(on.b, "hc_project_mean"), folds);
                CHECK_EQ(count_op(on.b, "hc_project"), writers);
                if (folds == 0) CHECK_EQ(on.b.ops.size(), stock.b.ops.size());
                const auto& m = *deepseek41::models[rank];
                for (size_t i = 0; i < stock.steps.size(); ++i) {
                    const auto base = issued_ops(stock.b, *stock.steps[i]);
                    fused_seen += count_issued(base, "ar_mhc_post_collapse_rmsnorm") > 0;
                    gath_seen += engram && world == 3 && count_issued(base, "all_gather") > 0;
                    CHECK(issued_ops(off.b, *off.steps[i]) == base);
                    const auto got = issued_ops(on.b, *on.steps[i]);
                    CHECK_EQ(count_issued(got, "hc_project_mean"), folds);
                    CHECK_EQ(count_issued(got, "hc_project"), writers);
                    const bool fused_rows = i != 2;   /* inside kArPcnMaxRows: all but the 40-row step */
                    int ar_f = 0, redo = 0;
                    for (int l = 0; l < 4; ++l) {
                        const auto& L = m.layers[(size_t)l];
                        if (sc[(size_t)l] != 0.0f) {
                            const bool fin = l == 3 && m.pcn_fin;
                            fin_seen += fin;
                            redo += fin || (l + 1 < 4 && m.layers[(size_t)l + 1].cv_cn) ||
                                    (l + 1 < 4 && m.zero && fused_rows && m.layers[(size_t)l + 1].ar_pcn_a);
                        }
                        ar_f += fused_rows && L.ar_pcn_f && l + 1 < 4 && sc[(size_t)l + 1] != 0.0f;
                    }
                    /* the writer's layers trade the fused all-reduce + post for the pair */
                    CHECK_EQ(count_issued(got, "ar_mhc_post_collapse_rmsnorm"),
                             count_issued(base, "ar_mhc_post_collapse_rmsnorm") - ar_f);
                    CHECK_EQ(got.size(), base.size() + (size_t)(folds + writers + redo + ar_f));
                    redo_seen += redo;
                    for (size_t k = 0; world == 3 && k < got.size(); ++k)
                        if (got[k] == "hc_project") CHECK(k > 0 && got[k - 1] == "all_reduce");
                }
                std::set<std::string> got_lint;
                for (std::string f : lint_step(on.b, view(on.steps))) {
                    f.erase(std::remove_if(f.begin(), f.end(), [](char ch) { return ch >= '0' && ch <= '9'; }), f.end());
                    got_lint.insert(f);
                }
                CHECK_EQ(new_lint(got_lint, stock_lint), (size_t)0);
            }
        }
    }
    CHECK(redo_seen > 0);   /* the fused posts are declared here, so the redo paths ran */
    CHECK(fused_seen > 0);  /* the three-rank fused all-reduce + post ran */
    CHECK(gath_seen > 0);   /* the row-sharded Engram projection ran */
    CHECK(fin_seen > 0);
}

/* GLP applies a file in full or not at all (GLP.md, reader rule 8). Where either half -- the fold's
 * hc_project_mean or the companion writer's hc_project -- resolves to no kernel, declare refuses
 * the model rather than serve it with one half steered. */
TEST(ds41_glp_vector_is_refused_where_the_fold_or_the_writer_has_no_kernel) {
    for (const char* op : { "hc_project_mean", "hc_project" })
        for (int world : { 1, 3 })
            for (int rank = 0; rank < world; ++rank) {
                CvRun r(rank, world, { 0, 1, 1, 1 }, true, op);
                CHECK(r.rc < 0);
            }
    CvRun ok(0, 1, { 0, 1, 1, 1 }, true);
    CHECK_OK(ok.rc);
}

/* The fold sits in the trunk only, so a GLP vector is not served beside the DSpark drafter: declare
 * refuses the pair on every rank, and the same deployment declares with the drafter and no vector. */
TEST(ds41_glp_vector_is_refused_beside_the_dspark_drafter) {
    for (int world : { 1, 3 })
        for (int rank = 0; rank < world; ++rank) {
            CvRun both(rank, world, { 0, 1, 1, 1 }, true, nullptr, false, true);
            CHECK_EQ(both.rc, RAD_E_UNSUPPORTED);
            CvRun drafter(rank, world, {}, false, nullptr, false, true);
            CHECK_OK(drafter.rc);
            CHECK(deepseek41::models[(size_t)rank]->dsp.on);
        }
}

/* Text-only DeepSeek-V4.1 checkpoints (no vision_config.*) declare cleanly even when
 * max_enc_patches > 0, and TP deployments with no attention-zero ranks mark all paged n_head_kv=1
 * KV groups replicated while leaving TP worlds with attention-zero ranks non-replicated. */
TEST(ds41_text_only_with_max_enc_patches_and_tp2_replicated_kv_groups) {
    {
        Ds41Meta dm(2, false);
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 1);
        build.max_enc_patches = 81;
        REQUIRE_EQ(stderr_of_rc([&] { return deepseek41::declare(&b, &dm.meta, &build); }), RAD_OK);
        const auto& m = *deepseek41::models[0];
        CHECK(!m.vl);
        CHECK(!m.vis.on);
        for (const auto& w : b.weights)
            CHECK(w.name.find("v.patch") == std::string::npos);
    }

    for (int world : { 2, 3 }) {
        for (int rank = 0; rank < world; ++rank) {
            Ds41Meta dm(2, false, true);
            RadBuilder b;
            b.kv_block = 2;
            ds41_encs(b);
            RadBuildCtx build = ds41_ctx(RAD_BF16, rank, world);
            build.max_spec = 3;
            REQUIRE_EQ(stderr_of_rc([&] { return deepseek41::declare(&b, &dm.meta, &build); }),
                       RAD_OK);
            int n_paged = 0, n_rep = 0;
            for (const auto& k : b.kv_groups) {
                const bool paged = k.d.kind == RAD_KV_FULL || k.d.kind == RAD_KV_WINDOW;
                if (!paged) {
                    CHECK(!k.replicated);
                    continue;
                }
                ++n_paged;
                if (k.replicated) ++n_rep;
            }
            CHECK(n_paged >= 4);
            CHECK_EQ(n_rep, world == 2 ? n_paged : 0);
        }
    }
}

/* Causal encoder-decoder prefill split: shape gate, band geometry, pass_key, and two-pass
 * execution where encoder layers run over all T rows, the cut layer runs its KV/index duty over
 * all T rows then re-enters over the staged trailing band [R0, R0 + ced_tail), and decoder layers
 * run only over ced_tail rows. Also verifies shape_probe op parity and TP3 refusal. */
TEST(ds41_ced_prefill_splits_encoder_and_decoder_passes) {
    /* 4-layer CED checkpoint: kv_source at layer 2 (half depth), ratios 0, 0, 1, 1, Engram at
     * layer 1 (< cut). */
    Ds41Meta dm(1, false, false, 4, true);
    for (size_t i = 0; i < dm.k.size(); ++i) {
        if (dm.k[i] == "deepseek41.attention.compress_ratios") dm.vp[i] = "0,0,1,1";
        if (dm.k[i] == "deepseek41.attention.kv_source_layers") dm.vp[i] = "2";
        if (dm.k[i] == "deepseek41.attention.indexer.source_layers") dm.vp[i] = "2";
    }
    int cut = -1;
    deepseek41::Cfg cfg{};
    REQUIRE_EQ(deepseek41::read_cfg(cfg, &dm.meta), RAD_OK);
    CHECK(deepseek41::ced_shape_gate(cfg, &cut));
    CHECK_EQ(cut, 2);

    /* Reject CED when an Engram layer or compressing layer sits at or past the cut. */
    {
        deepseek41::Cfg bad = cfg;
        bad.ple.push_back(2);
        CHECK(!deepseek41::ced_shape_gate(bad, nullptr));
        bad = cfg;
        bad.ratio[2] = 2;
        CHECK(!deepseek41::ced_shape_gate(bad, nullptr));
    }

    /* Declare at TP1 with max_tok = 640 (window = 128, 2 decoder layers => band_rows = 256,
     * R0c = 384 >= 256 = ced_tail). */
    RadBuilder b;
    b.kv_block = 1;
    ds41_encs(b);
    RadBuildCtx ctx = ds41_ctx(RAD_BF16, 0, 1);
    ctx.max_tok = 640;
    ctx.max_ctx = 4096;
    REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &ctx), RAD_OK);
    const auto& m = *deepseek41::models[0];
    CHECK(m.ced);
    CHECK_EQ(m.ced_cut, 2);
    CHECK(m.ced_h_in != 0 && m.ced_p_in != 0 && m.ced_h_out != 0);
    CHECK(m.ced_cu != 0 && m.ced_used != 0);

    /* Sizing probe must match the real graph's ops identically. */
    {
        RadBuildCtx probe = ctx;
        probe.max_tok = 128;
        probe.shape_probe = 1;
        RadBuilder small;
        small.kv_block = 1;
        ds41_encs(small);
        REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &probe), RAD_OK);
        CHECK_EQ(ops_differing(b, small, 128), 0);
    }

    /* Build a 640-token single-sequence prefill with host seqused_h and sufficient block table. */
    auto k = kit(b, {}, { 640 });
    const int64_t pitch = 64;
    k->table.resize((size_t)pitch, 0);
    for (int64_t i = 0; i < pitch; ++i) k->table[(size_t)i] = (int32_t)i;
    for (auto& g : k->kv) {
        g.block_table = k->table.data();
        g.block_table_pitch = pitch;
        g.max_blocks = pitch;
        g.seqused_h = k->used.data();
    }

    RadCtx dummy{};
    dummy.rank = 0;
    CHECK_EQ(deepseek41::pass_key(&dummy, &k->b, nullptr), 0ULL);

    /* Refusal gates keep pass_key == 1: short prefill, multi-seq, decode, enc, n_out > 1,
     * score_only, control_vector, and missing seqused_h. */
    {
        auto ks = kit(b, {}, { 400 });
        for (auto& g : ks->kv) g.seqused_h = ks->used.data();
        CHECK_EQ(deepseek41::pass_key(&dummy, &ks->b, nullptr), 1ULL);

        auto km = kit(b, {}, { 320, 320 });
        for (auto& g : km->kv) g.seqused_h = km->used.data();
        CHECK_EQ(deepseek41::pass_key(&dummy, &km->b, nullptr), 1ULL);

        auto kd = kit(b, { 1 }, {});
        for (auto& g : kd->kv) g.seqused_h = kd->used.data();
        CHECK_EQ(deepseek41::pass_key(&dummy, &kd->b, nullptr), 1ULL);

        RadBatch b_enc = k->b;
        b_enc.enc = 1;
        CHECK_EQ(deepseek41::pass_key(&dummy, &b_enc, nullptr), 1ULL);

        RadBatch b_out = k->b;
        b_out.n_out = 2;
        CHECK_EQ(deepseek41::pass_key(&dummy, &b_out, nullptr), 1ULL);

        RadBatch b_score = k->b;
        b_score.score_only = 1;
        CHECK_EQ(deepseek41::pass_key(&dummy, &b_score, nullptr), 1ULL);

        RadBatch b_cv = k->b;
        b_cv.control_vector = 1;
        CHECK_EQ(deepseek41::pass_key(&dummy, &b_cv, nullptr), 1ULL);

        auto k_noh = kit(b, {}, { 640 });
        CHECK_EQ(deepseek41::pass_key(&dummy, &k_noh->b, nullptr), 1ULL);
    }

    /* Run the split prefill step and check issued row counts per layer and staging copies. */
    const auto steps = run_passes(b, deepseek41::step, { k.get() }, 0, 1);
    REQUIRE(steps_ok(steps));
    const auto& iss = steps[0]->issues;
    int h_in = 0, p_in = 0, h_out = 0;
    int64_t attn_rows[4] = {}, kvst_full = 0, kvst_band = 0;
    for (const auto& is : iss) {
        if (is.op == m.ced_h_in) { ++h_in; CHECK_EQ(is.n, 256); }
        if (is.op == m.ced_p_in) { ++p_in; CHECK_EQ(is.n, 256); }
        if (is.op == m.ced_h_out) { ++h_out; CHECK_EQ(is.n, 256); }
        for (int l = 0; l < 4; ++l) {
            if (is.op == m.layers[(size_t)l].attn) attn_rows[l] = is.n;
        }
        if (is.op == m.layers[2].kv_st) {
            if (is.n == 640) ++kvst_full;
            if (is.n == 256) ++kvst_band;
        }
    }
    CHECK_EQ(h_in, 1);
    CHECK_EQ(p_in, 1);
    CHECK_EQ(h_out, 1);
    CHECK_EQ(attn_rows[0], 640);
    CHECK_EQ(attn_rows[1], 640);
    CHECK_EQ(attn_rows[2], 256);
    CHECK_EQ(attn_rows[3], 256);
    CHECK_EQ(kvst_full, 1);
    CHECK_EQ(kvst_band, 1);

    /* TP3 has an attention-zero rank (aw = 2 < world = 3), so CED stays disabled on all ranks. */
    for (int rank = 0; rank < 3; ++rank) {
        RadBuilder b3;
        b3.kv_block = 1;
        ds41_encs(b3);
        RadBuildCtx c3 = ds41_ctx(RAD_BF16, rank, 3);
        c3.max_tok = 640;
        REQUIRE_EQ(deepseek41::declare(&b3, &dm.meta, &c3), RAD_OK);
        CHECK(!deepseek41::models[rank]->ced);
    }
}
