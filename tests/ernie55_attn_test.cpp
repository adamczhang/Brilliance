/* ernie55_attn_test.cpp -- static declare/step/schema tests for ErnieHca and ErnieDsa (IQ8R trunk). */
#include "arch_fakes.h"
#include "plugin_loader.h"

#include "../arch/ernie55/rad_block_ernie_dsa.h"
#include "../arch/ernie55/rad_block_ernie_hca.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {
using namespace rad::arch;

void ernie_attn_encs(RadBuilder& b) {
    const auto iq8r = rad_enc_iq8r();
    const auto bf16 = rad_enc_plain(RAD_BF16);
    b.encs = {
        { "attn_kv_a_rope", bf16 },
        { "attn_comp_proj", bf16 },
        { "attn_idx_wk", bf16 },
        { "attn_q_a", iq8r },
        { "attn_q_up", iq8r },
        { "attn_q_b", iq8r },
        { "attn_kv", iq8r },
        { "attn_wo_a", iq8r },
        { "attn_gate", iq8r },
        { "attn_output", iq8r },
        { "attn_idx_wq_b", iq8r },
    };
}

Geom attn_geom(int world = 1, int rank = 0, int64_t max_tok = 256, int64_t max_ctx = 4096) {
    Geom g{};
    g.n_layer = 43;
    g.n_embd = 4096;
    g.head_dim = 512;
    g.n_head = g.n_head_all = 64;
    g.n_head_kv = g.n_head_kv_all = 1;
    g.world = world;
    g.rank = rank;
    g.attn_world = world;
    g.attn_rank = rank;
    g.max_tok = max_tok;
    g.max_seqs = 8;
    g.max_ctx = max_ctx;
    g.max_spec = 0;
    g.eps = 1e-6f;
    g.kv_dtype = "bf16";
    g.wire_exact = 1;
    g.i8_group = RAD_I8_GROUP_WIDE;
    return g;
}

void check_schemas(const RadBuilder& b, const RadCtx& c) {
    const LoadedSchemas& lib = ernie55_schemas();
    if (lib.ops.empty()) return;
    for (const RecOp& r : b.ops) {
        auto it = lib.ops.find(r.op);
        if (lib.r4d) REQUIRE(it != lib.ops.end());
        if (it == lib.ops.end()) continue;
        const int nw = (int)r.w.size();
        if (it->second.n_tab > 0) CHECK(nw - it->second.w_max >= it->second.n_tab);
        else { CHECK(nw >= it->second.w_req); CHECK(nw <= it->second.w_max); }
    }
    for (const RecIssue& is : c.issues) {
        const RecOp* op = b.op_of(is.op);
        REQUIRE(op);
        auto it = lib.ops.find(op->op);
        if (it != lib.ops.end()) {
            CHECK((int)is.opd.size() >= it->second.n_req_operands);
            CHECK((int)is.opd.size() <= it->second.n_operands);
        }
    }
}

struct TestInput {
    ActQ in{};
    rad_op op_fill = 0, op_q = 0;
    void issue(RadCtx* c, int64_t T) const {
        RAD_ISSUE_N(c, op_fill, T, brows(in.x, T));
        RAD_ISSUE_N(c, op_q, T, brows(in.x, T), brows(in.cq(), T), brows(in.cs(), T));
    }
};

TestInput make_in(RadBuilder& b, Names& nm, const Geom& g, int64_t width) {
    TestInput ti{};
    ti.in.x = decl_b(&b, nm.f("in.x"), RAD_BF16, { g.max_tok, width });
    CHECK_EQ(ti.in.declare_trunk(&b, nm, g, "in", width), RAD_OK);
    ti.op_fill = rw(&b,
                    RAD_OP(&b, "fill",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", width),
                                      RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                           RAD_NOWEIGHTS),
                    {}, { ti.in.x });
    ti.op_q = decl_trunk_quant(&b, g.max_tok, width, ti.in);
    return ti;
}

} // namespace

TEST(ernie_hca_declares_yarn_caches_grouped_wo_and_raw_used) {
    RadBuilder b;
    ernie_attn_encs(b);
    Names nm("");
    const Geom g = attn_geom(2, 1, 256, 4096);
    ErnieHca::Config cfg{};
    TestInput ti = make_in(b, nm, g, 4096);
    ErnieHca::Wire w{};
    w.in = ti.in;
    w.out = decl_b(&b, "out", RAD_BF16, { g.max_tok, 4096 });
    REQUIRE_EQ(ErnieHca::declare_wire(&b, nm, g, cfg, &w), RAD_OK);

    ErnieHca hca{};
    ErnieHca::Caches caches{};
    REQUIRE_EQ(hca.declare(&b, nm, g, 0, cfg, w, "model.layers.0.self_attn", &caches), RAD_OK);

    REQUIRE(caches.raw && caches.state && caches.comp);
    const RecKV& kraw = b.kv_groups[caches.raw - 1];
    CHECK_EQ(kraw.d.kind, RAD_KV_WINDOW);
    CHECK_EQ(kraw.d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(kraw.d.n_head_kv, 1);
    CHECK_EQ(kraw.d.head_dim, 256);
    CHECK_EQ(kraw.d.window, 128);
    CHECK(kraw.replicated);
    CHECK_EQ(rad_kv_block_size(&b, caches.raw), 16);

    const RecKV& kst = b.kv_groups[caches.state - 1];
    CHECK_EQ(kst.d.kind, RAD_KV_LINEAR);
    CHECK_EQ(kst.d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(kst.d.state_dim[0], 128);
    CHECK_EQ(kst.d.state_dim[1], 1024);

    const RecKV& kcomp = b.kv_groups[caches.comp - 1];
    CHECK_EQ(kcomp.d.kind, RAD_KV_FULL);
    CHECK_EQ(kcomp.d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(kcomp.d.n_head_kv, 1);
    CHECK_EQ(kcomp.d.head_dim, 2);
    CHECK(kcomp.dense);
    CHECK(kcomp.replicated);
    CHECK_EQ(rad_kv_block_size(&b, caches.comp), 128);

    CHECK_EQ(b.binds.size(), (size_t)3);
    CHECK_EQ(count_op(b, "all_reduce"), 0);
    CHECK_EQ(count_op(b, "all_gather"), 0);

    for (int i = 0; i < 8; ++i) {
        const RecMap* m = find_map(b, "blk.0.attn_wo_a." + std::to_string(i) + ".weight");
        REQUIRE(m);
        CHECK_EQ(m->mode, RAD_MAP_ROWS);
        REQUIRE_EQ(m->src.size(), (size_t)1);
        CHECK_EQ(m->src[0], "model.layers.0.self_attn.linear_o_group_proj");
        CHECK_EQ(m->src_index[0], (int)i * 1024);
    }

    /* o_mix_act holds max_tok rows of 8 * 4096 i8 codes so wo_a quantizes once per step. */
    const RecBuf* omq = find_b(b, "hca.o_mix.q8");
    const RecBuf* oms = find_b(b, "hca.o_mix.s8");
    REQUIRE(omq && oms);
    CHECK_EQ(omq->d.shape[0], 256);
    CHECK_EQ(omq->d.shape[1], 4096 * 8);
    CHECK_EQ(oms->d.shape[1], 16 * 8);

    const RecOp* q_rope = find_op(b, "rope", 0);
    const RecOp* k_rope = find_op(b, "rope", 1);
    const RecOp* o_rope = find_op(b, "rope", 2);
    REQUIRE(q_rope && k_rope && o_rope);
    CHECK_EQ(pint(q_rope, "n_head"), 64);
    CHECK_EQ(pint(q_rope, "rotary_offset"), 448);
    CHECK_EQ(pint(k_rope, "n_head"), 1);
    CHECK_EQ(pint(k_rope, "n_head_kv"), 0);
    CHECK_EQ(pint(o_rope, "inverse"), 1);
    CHECK(pstr(q_rope, "mode") == "gptj");
    CHECK(std::fabs(pflt(q_rope, "yarn_factor") - 16.0) < 1e-9);
    CHECK(std::fabs(pflt(q_rope, "yarn_magnitude") - 1.0) < 1e-9);
    CHECK(std::fabs(pflt(q_rope, "yarn_low") - 15.0) < 1e-9);
    CHECK(std::fabs(pflt(q_rope, "yarn_high") - 25.0) < 1e-9);

    auto k = kit(b, {}, { 135 });
    k->b.ckpt_cut = 64;
    int32_t ck_cu[3] = { 0, 64, 135 };
    k->b.ckpt_cu = ck_cu;
    RadCtx ctx;
    ctx.b = &b;
    ctx.batch = &k->b;
    ti.issue(&ctx, 135);
    hca.step(&ctx, &k->b);
    CHECK(ctx.step_fail.empty());
    CHECK_LINT(b, &ctx);
    check_schemas(b, ctx);

    const auto ops = issued_ops(b, ctx);
    auto pos_of = [&](const std::string& name, int nth = 0) -> int {
        int n = nth;
        for (size_t i = 0; i < ops.size(); ++i)
            if (ops[i] == name && n-- == 0) return (int)i;
        return -1;
    };
    const int iw = pos_of("qsa_work");
    const int ic = pos_of("hca_compress");
    const int it0 = pos_of("qsa_tail_store", 0);
    const int it1 = pos_of("qsa_tail_store", 1);
    const int ia = pos_of("hca_attn");
    CHECK(iw >= 0 && ic > iw && it0 > ic && it1 > it0 && ia > it1);
    REQUIRE_EQ(ctx.snaps.size(), (size_t)1);
    CHECK_EQ(ctx.snaps[0].group, (int)caches.state);
    const RecIssue& attn_issue = ctx.issues[(size_t)ia];
    REQUIRE_EQ(attn_issue.opd.size(), (size_t)10);
    CHECK_EQ(attn_issue.opd[5].kind, RAD_OPK_RAW);
    int n_wo_q = 0, n_gate_hq = 0;
    for (size_t i = (size_t)ia + 1; i < ops.size() && ops[i] != "swiglu_clamped"; ++i) {
        n_wo_q += (ops[i] == "had_quant_act_i8g");
        n_gate_hq += (ops[i] == "gate_had_quant_i8g");
    }
    CHECK_EQ(n_wo_q, 1);
    CHECK_EQ(n_gate_hq, 1);
    CHECK_EQ(count_op(b, "gate_had_quant_i8g"), 1);
    const RecOp* ghq = find_op(b, "gate_had_quant_i8g");
    REQUIRE(ghq != nullptr);
    CHECK_EQ(pint(ghq, "x_groups"), 8);
}

TEST(ernie_hca_supports_ratio_zero_swa_fallback_and_refuses_bad_config) {
    RadBuilder b;
    ernie_attn_encs(b);
    Names nm("");
    const Geom g = attn_geom(1, 0, 64, 512);
    ErnieHca::Config cfg{};
    cfg.ratio = 0;
    cfg.window = 128;
    TestInput ti = make_in(b, nm, g, 4096);
    ErnieHca::Wire w{};
    w.in = ti.in;
    w.out = decl_b(&b, "out", RAD_BF16, { g.max_tok, 4096 });
    REQUIRE_EQ(ErnieHca::declare_wire(&b, nm, g, cfg, &w), RAD_OK);
    ErnieHca hca{};
    ErnieHca::Caches caches{};
    REQUIRE_EQ(hca.declare(&b, nm, g, 0, cfg, w, "model.layers.0.self_attn", &caches), RAD_OK);
    CHECK(caches.raw && !caches.comp && !caches.state);
    const RecOp* attn = find_op(b, "hca_attn");
    REQUIRE(attn != nullptr);
    CHECK_EQ(pint(attn, "ratio"), 0);
    CHECK_EQ(pint(attn, "anchor"), 0);
    CHECK(find_op(b, "hca_compress") == nullptr);

    ErnieHca::Config bad_cfg{};
    bad_cfg.ratio = 64;
    CHECK_EQ(stderr_of_rc([&] { return ErnieHca::declare_wire(&b, nm, g, bad_cfg, &w); }),
             RAD_E_INVAL);
}

TEST(ernie_dsa_declares_caches_split_kva_neox_before_wht_and_chunked_scoring) {
    RadBuilder b;
    ernie_attn_encs(b);
    Names nm("");
    const Geom g = attn_geom(2, 0, 1024, 131072);
    TestInput ti = make_in(b, nm, g, 4096);
    ErnieDsa::Wire w{};
    w.in = ti.in;
    w.out = decl_b(&b, "out", RAD_BF16, { g.max_tok, 4096 });
    REQUIRE_EQ(ErnieDsa::declare_wire(&b, nm, g, &w), RAD_OK);

    const RecBuf* sbuf = find_b(b, "dsa.scores");
    REQUIRE(sbuf);
    CHECK(sbuf->d.shape[0] * sbuf->d.shape[1] * 4LL <= ErnieDsa::score_max_bytes());
    CHECK_EQ(sbuf->d.shape[0], 128);

    ErnieDsa dsa{};
    ErnieDsa::Caches caches{};
    REQUIRE_EQ(dsa.declare(&b, nm, g, 7, w, "model.layers.7.self_attn", &caches), RAD_OK);

    REQUIRE(caches.latent && caches.index);
    const RecKV& klat = b.kv_groups[caches.latent - 1];
    CHECK_EQ(klat.d.kind, RAD_KV_FULL);
    CHECK_EQ(klat.d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(klat.d.n_head_kv, 1);
    CHECK_EQ(klat.d.head_dim, 288);
    CHECK(klat.replicated);
    /* The latent group pages one token at a time (ErnieDsa::kLatentBlock): the selection is
     * token-granular, so a 16-token page would over-fetch on the streamed path. The index group,
     * dense-read and never streamed, keeps 16. */
    CHECK_EQ(rad_kv_block_size(&b, caches.latent), 1);

    const RecKV& kidx = b.kv_groups[caches.index - 1];
    CHECK_EQ(kidx.d.kind, RAD_KV_FULL);
    CHECK_EQ(kidx.d.dtype, (uint32_t)RAD_U8);
    CHECK_EQ(kidx.d.n_head_kv, 1);
    CHECK_EQ(kidx.d.head_dim, 66);
    CHECK(kidx.dense);
    CHECK(kidx.replicated);
    CHECK_EQ(rad_kv_block_size(&b, caches.index), 16);

    CHECK_EQ(count_op(b, "all_reduce"), 0);
    CHECK_EQ(count_op(b, "all_gather"), 2);

    const RecMap* mlat = find_map(b, "blk.7.attn_kv_a_lat.weight");
    const RecMap* mrope = find_map(b, "blk.7.attn_kv_a_rope.weight");
    REQUIRE(mlat && mrope);
    CHECK_EQ(mlat->mode, RAD_MAP_ROWS);
    CHECK_EQ(mrope->mode, RAD_MAP_ROWS);
    CHECK_EQ(mlat->src_index[0], 0);
    CHECK_EQ(mrope->src_index[0], 512);
    const RecWeight* wrope = find_w(b, "blk.7.attn_kv_a_rope.weight");
    REQUIRE(wrope);
    CHECK_EQ(wrope->d.dtype, (uint32_t)RAD_BF16);

    /* Small prompts (<= 2176) take all tokens directly without running indexer scoring. */
    {
        auto kt = kit(b, {}, { 768 });
        RadCtx ct;
        ct.b = &b;
        ct.batch = &kt->b;
        ti.issue(&ct, 768);
        dsa.step(&ct, &kt->b);
        CHECK(ct.step_fail.empty());
        CHECK_LINT(b, &ct);
        int nt_score = 0, nt_select = 0;
        for (const auto& op : issued_ops(b, ct)) {
            nt_score += (op == "dsa_token_score");
            nt_select += (op == "dsa_token_select");
        }
        CHECK_EQ(nt_score, 0);
        CHECK_EQ(nt_select, 6);
    }

    auto k1 = kit(b, {}, { 768 });
    k1->b.max_ctx_len = 2560;
    RadCtx c1;
    c1.b = &b;
    c1.batch = &k1->b;
    ti.issue(&c1, 768);
    dsa.step(&c1, &k1->b);
    CHECK(c1.step_fail.empty());
    CHECK_LINT(b, &c1);
    check_schemas(b, c1);

    const auto ops = issued_ops(b, c1);
    int n_score = 0, n_select = 0, q_rope_idx = -1, q_wht_idx = -1, k_rope_idx = -1, k_wht_idx = -1;
    for (int i = 0; i < (int)ops.size(); ++i) {
        if (ops[i] == "dsa_token_score") {
            ++n_score;
            const auto& opd = c1.issues[(size_t)i].opd;
            CHECK(opd[7].cols <= k1->kv[caches.index - 1].block_table_pitch * 16);
        }
        if (ops[i] == "dsa_token_select") ++n_select;
        if (ops[i] == "rope" && b.ops[c1.issues[(size_t)i].op - 1].p[6].sval == "neox") {
            if (q_rope_idx < 0) q_rope_idx = i;
            else k_rope_idx = i;
        }
        if (ops[i] == "dsa_query") {
            if (q_wht_idx < 0) q_wht_idx = i;
            else k_wht_idx = i;
        }
    }
    CHECK_EQ(n_score, 3);
    CHECK_EQ(n_select, 3);
    int n_cast = 0;
    for (const auto& op : ops) n_cast += (op == "cast");
    CHECK_EQ(n_cast, 0);
    CHECK(q_rope_idx >= 0 && q_wht_idx > q_rope_idx);
    CHECK(k_rope_idx >= 0 && k_wht_idx > k_rope_idx);

    auto k2 = kit(b, {}, { 384, 384 });
    k2->b.max_ctx_len = 2560;
    RadCtx c2;
    c2.b = &b;
    c2.batch = &k2->b;
    ti.issue(&c2, 768);
    const size_t base2 = c2.issues.size();
    dsa.step(&c2, &k2->b);
    CHECK(c2.step_fail.empty());
    CHECK_LINT(b, &c2);
    check_schemas(b, c2);
    const auto ops2 = issued_ops(b, c2);
    int n_score2 = 0, n_select2 = 0, n_fill2 = 0, n_add2 = 0;
    for (size_t i = base2; i < ops2.size(); ++i) {
        n_score2 += (ops2[i] == "dsa_token_score");
        n_select2 += (ops2[i] == "dsa_token_select");
        n_fill2 += (ops2[i] == "fill");
        n_add2 += (ops2[i] == "add");
    }
    CHECK_EQ(n_score2, 6);
    CHECK_EQ(n_select2, 6);
    CHECK_EQ(n_fill2, 1);
    CHECK_EQ(n_add2, 5);

    /* A sizing declare at a smaller max_tok, given the real one, declares the same graph. */
    RadBuilder bs;
    ernie_attn_encs(bs);
    const Geom gs = attn_geom(2, 0, 256, 131072);
    TestInput tis = make_in(bs, nm, gs, 4096);
    ErnieDsa::Wire ws{};
    ws.in = tis.in;
    ws.out = decl_b(&bs, "out", RAD_BF16, { gs.max_tok, 4096 });
    REQUIRE_EQ(ErnieDsa::declare_wire(&bs, nm, gs, &ws, g.max_tok), RAD_OK);
    ErnieDsa dsas{};
    ErnieDsa::Caches cs{};
    REQUIRE_EQ(dsas.declare(&bs, nm, gs, 7, ws, "model.layers.7.self_attn", &cs, false, g.max_tok),
               RAD_OK);
    CHECK(op_names(bs) == op_names(b));
}

static std::vector<bool> haz_sim_unordered_attn(const RadBuilder& b, const RadCtx& c) {
    auto op_sets = [&](size_t idx, std::vector<rad_buf>* rd, std::vector<rad_buf>* wr) {
        const RecIssue& is = c.issues[idx];
        const RecOp* o = b.op_of(is.op);
        if (!o) return;
        for (const RadOperand& od : is.opd) {
            if (od.kind != RAD_OPK_BUF || !od.handle) continue;
            const bool r = std::find(o->reads.begin(), o->reads.end(), od.handle) != o->reads.end();
            const bool w = std::find(o->writes.begin(), o->writes.end(), od.handle) != o->writes.end();
            if (r || !w) rd->push_back(od.handle);
            if (w || !r) wr->push_back(od.handle);
        }
    };
    auto conflict = [](const std::vector<rad_buf>& a, const std::vector<rad_buf>& d) {
        for (rad_buf x : a)
            if (std::find(d.begin(), d.end(), x) != d.end()) return true;
        return false;
    };
    std::vector<bool> unord(c.issues.size(), false);
    std::vector<size_t> infl;
    int run = 0;
    for (size_t i = 0; i < c.issues.size(); ++i) {
        std::vector<rad_buf> rd, wr;
        op_sets(i, &rd, &wr);
        bool ok = i > 0 && run < 6;
        if (ok) {
            for (size_t f : infl) {
                std::vector<rad_buf> frd, fwr;
                op_sets(f, &frd, &fwr);
                if (conflict(rd, fwr) || conflict(wr, frd) || conflict(wr, fwr)) {
                    ok = false;
                    break;
                }
            }
        }
        unord[i] = ok;
        if (ok) {
            infl.push_back(i);
            ++run;
        } else {
            infl.clear();
            infl.push_back(i);
            run = 0;
        }
    }
    return unord;
}

TEST(ernie_hca_interleaves_kv_and_compressor_unordered_and_supports_i8_kv) {
    /* 1. Verify KV-store + compressor buffers are marked concurrent and interleaved behind Query
     * stages (q_nq -> q_up -> q_norm_rope) with unordered AQL dispatch simulation. */
    for (const char* kvd : { "bf16", "i8" }) {
        RadBuilder b;
        ernie_attn_encs(b);
        Names nm("");
        Geom g = attn_geom(1, 0, 64, 4096);
        g.kv_dtype = kvd;
        ErnieHca::Config cfg{};
        cfg.ratio = 128;
        cfg.window = 128;
        TestInput ti = make_in(b, nm, g, 4096);
        ErnieHca::Wire w{};
        w.in = ti.in;
        w.out = decl_b(&b, "out", RAD_BF16, { g.max_tok, 4096 });
        REQUIRE_EQ(ErnieHca::declare_wire(&b, nm, g, cfg, &w), RAD_OK);
        ErnieHca hca{};
        ErnieHca::Caches caches{};
        REQUIRE_EQ(hca.declare(&b, nm, g, 1, cfg, w, "model.layers.1.self_attn", &caches), RAD_OK);

        for (rad_buf cb : { w.kv_tmp, w.k_raw, w.comp_kg, w.stage, w.page, w.bpos, w.nc })
            CHECK(std::find(b.concurrent.begin(), b.concurrent.end(), cb) != b.concurrent.end());

        const RecKV* raw_kv = nullptr;
        const RecKV* comp_kv = nullptr;
        for (const RecKV& kv : b.kv_groups) {
            if (kv.name == "kv_hca_raw") raw_kv = &kv;
            if (kv.name == "kv_hca_comp") comp_kv = &kv;
        }
        REQUIRE(raw_kv && comp_kv);
        CHECK_EQ(raw_kv->d.dtype, std::strcmp(kvd, "i8") == 0 ? (uint32_t)RAD_I8 : (uint32_t)RAD_BF16);
        CHECK_EQ(comp_kv->d.dtype, (uint32_t)RAD_BF16);
        const RecOp* kvs = find_op(b, "kv_store");
        REQUIRE(kvs != nullptr);
        CHECK_EQ(pstr(kvs, "kv_dtype"), std::string(kvd));

        for (int64_t tok : { (int64_t)1, (int64_t)64 }) {
            auto k = tok == 1 ? kit(b, { 1 }, {}) : kit(b, {}, { 64 });
            RadCtx ctx;
            ctx.b = &b;
            ctx.batch = &k->b;
            ti.issue(&ctx, tok);
            const size_t base = ctx.issues.size();
            hca.step(&ctx, &k->b);
            CHECK(ctx.step_fail.empty());
            CHECK_LINT(b, &ctx);
            check_schemas(b, ctx);
            const auto ops = issued_ops(b, ctx);
            const auto unord = haz_sim_unordered_attn(b, ctx);
            int n_unord = 0;
            int idx_work = -1, idx_comp = -1, idx_tail = -1, idx_attn = -1;
            for (size_t i = base; i < ops.size(); ++i) {
                if (unord[i]) ++n_unord;
                if (ops[i] == "qsa_work") idx_work = (int)i;
                if (ops[i] == "hca_compress") idx_comp = (int)i;
                if (ops[i] == "qsa_tail_store") idx_tail = (int)i;
                if (ops[i] == "hca_attn") idx_attn = (int)i;
            }
            CHECK(idx_work >= 0 && idx_comp > idx_work && idx_tail > idx_comp &&
                  idx_attn > idx_tail);
            CHECK(n_unord >= 4);
        }
    }
}

TEST(ernie_hca_and_dsa_skip_dead_x_and_inplace_q_when_requested) {
    {
        RadBuilder b;
        ernie_attn_encs(b);
        Names nm("");
        Geom g = attn_geom(2, 0, 256, 4096);
        g.attn_shard = 1;
        ErnieHca::Config cfg{};
        cfg.ratio = 128;
        cfg.window = 128;
        TestInput ti = make_in(b, nm, g, 4096);
        ErnieHca::Wire w{};
        w.in = ti.in;
        w.out = decl_b(&b, "out", RAD_BF16, { g.max_tok, 4096 });
        REQUIRE_EQ(ErnieHca::declare_wire(&b, nm, g, cfg, &w, "blk.0.hca", true), RAD_OK);
        CHECK_EQ(w.q_raw, w.q);
        CHECK_EQ(w.o_mix, (rad_buf)0);
        CHECK_EQ(w.gated.x, (rad_buf)0);
        ErnieHca hca{};
        ErnieHca::Caches caches{};
        hca.ar_overlap = 1;
        REQUIRE_EQ(hca.declare(&b, nm, g, 0, cfg, w, "model.layers.0.self_attn", &caches), RAD_OK);
        auto k = kit(b, {}, { 32 });
        RadCtx ctx;
        ctx.b = &b;
        ctx.batch = &k->b;
        ti.issue(&ctx, 32);
        hca.step(&ctx, &k->b);
        CHECK(ctx.step_fail.empty());
        CHECK_LINT(b, &ctx);
        check_schemas(b, ctx);
    }
    {
        RadBuilder b;
        ernie_attn_encs(b);
        Names nm("");
        Geom g = attn_geom(2, 0, 256, 4096);
        g.attn_shard = 1;
        TestInput ti = make_in(b, nm, g, 4096);
        ErnieDsa::Wire w{};
        w.in = ti.in;
        w.out = decl_b(&b, "out", RAD_BF16, { g.max_tok, 4096 });
        REQUIRE_EQ(ErnieDsa::declare_wire(&b, nm, g, &w, 256, "blk.7.dsa", true), RAD_OK);
        CHECK_EQ(w.o_mix, (rad_buf)0);
        CHECK_EQ(w.gated.x, (rad_buf)0);
        ErnieDsa dsa{};
        ErnieDsa::Caches caches{};
        dsa.ar_overlap = 1;
        REQUIRE_EQ(dsa.declare(&b, nm, g, 7, w, "model.layers.7.self_attn", &caches), RAD_OK);
        auto k = kit(b, {}, { 32 });
        RadCtx ctx;
        ctx.b = &b;
        ctx.batch = &k->b;
        ti.issue(&ctx, 32);
        dsa.step(&ctx, &k->b);
        CHECK(ctx.step_fail.empty());
        CHECK_LINT(b, &ctx);
        check_schemas(b, ctx);
    }
}

/* Brilliance: the cache rows a step's prompts are held in, from `base` on, as the pool hands them out
 * behind another prompt's kept rows: each prompt in one stretch, or `mixed`, 128 rows of each in turn,
 * as two prompts taken in side by side leave them. */
struct HeldRows {
    int64_t base = 0;
    bool mixed = false;
    int64_t S = 1, len = 0;   /* the step's prompts, and the rows each may hold (stored_prompt) */
    int64_t at(int64_t s, int64_t t) const {
        return base + (mixed ? (t / 128 * S + s) * 128 + t % 128 : s * len + t);
    }
};
/* A piece of each prompt behind `ctx` tokens of its own history, held in `rows`. The latent group
 * pages one token at a time and the index group sixteen, so each has its own table. */
struct StoredPrompt {
    std::unique_ptr<Kit> k;
    std::vector<int32_t> latent, index;
    HeldRows rows;
};
StoredPrompt stored_prompt(RadBuilder& b, const ErnieDsa::Caches& caches,
                           const std::vector<int>& pieces, int64_t ctx, HeldRows rows) {
    StoredPrompt p;
    p.k = kit(b, {}, pieces, (int32_t)ctx);
    rows.S = (int64_t)pieces.size();
    for (int q : pieces) rows.len = std::max<int64_t>(rows.len, (ctx + q + 127) / 128 * 128);
    p.rows = rows;
    auto fill = [&](rad_kvgroup g, std::vector<int32_t>& tab) {
        const int64_t bs = rad_kv_block_size(&b, g), n = rows.len / bs;
        for (int64_t s = 0; s < rows.S; ++s)
            for (int64_t i = 0; i < n; ++i) tab.push_back((int32_t)(rows.at(s, i * bs) / bs));
        RadKVGroupBatch& gb = p.k->kv[g - 1];
        gb.block_table = tab.data();
        gb.block_table_pitch = n;
        gb.max_blocks = n;
    };
    fill(caches.latent, p.latent);
    fill(caches.index, p.index);
    return p;
}

struct DsaRank {
    RadBuilder b;
    Names nm{ "" };
    Geom g{};
    TestInput ti;
    ErnieDsa dsa{};
    ErnieDsa::Caches caches{};
    bool ok = false;
    DsaRank(int world, int rank) : g(attn_geom(world, rank, 1024, 32768)) {
        ernie_attn_encs(b);
        ti = make_in(b, nm, g, 4096);
        ErnieDsa::Wire w{};
        w.in = ti.in;
        w.out = decl_b(&b, "out", RAD_BF16, { g.max_tok, 4096 });
        ok = ErnieDsa::declare_wire(&b, nm, g, &w) == RAD_OK &&
             dsa.declare(&b, nm, g, 7, w, "model.layers.7.self_attn", &caches) == RAD_OK;
    }
    void step(RadCtx* c, const StoredPrompt& p) {
        c->b = &b;
        c->batch = &p.k->b;
        ti.issue(c, p.k->b.n_tok);
        dsa.step(c, &p.k->b);
    }
};

/* The cache rows a step of `pieces` attends to, [T, kMaxSel], put together from every rank's share:
 * each dsa_token_select a rank issues runs through `launch` with the parameters the block declared it
 * with and the block table the block gave it. Scores depend on row and token only. Empty when a step
 * fails or a rank does not do exactly its share of the rows. */
std::vector<int32_t> selected_rows(RadLaunchFn launch, int world, int64_t ctx,
                                   const std::vector<int>& pieces, const HeldRows& rows) {
    constexpr int64_t W = ErnieDsa::kMaxSel;
    int64_t T = 0;
    for (int q : pieces) T += q;
    std::vector<int32_t> out((size_t)(T * W), -2);
    for (int rank = 0; rank < world; ++rank) {
        DsaRank r(world, rank);
        if (!r.ok) return {};
        const StoredPrompt p = stored_prompt(r.b, r.caches, pieces, ctx, rows);
        RadCtx c;
        r.step(&c, p);
        if (!c.step_fail.empty()) return {};
        int64_t done = 0;
        for (const RecIssue& is : c.issues) {
            const RecOp* op = r.b.op_of(is.op);
            if (!op || op->op != "dsa_token_select") continue;
            const RadOperand &sc = is.opd[0], &bt = is.opd[1], &pos = is.opd[2], &cu = is.opd[3];
            const int64_t n = pos.rows, r0 = (const int32_t*)pos.raw - p.k->b.positions;
            if (sc.kind != RAD_OPK_BUF || bt.raw != (const void*)p.latent.data() || r0 < 0 ||
                r0 + n > T)
                return {};
            done += n;
            /* A shared step's sequence bounds are the batch's, counted from the share's first row
             * (dsa_token_score writes them, docs/OPS.md); one card's later chunks shift them alike. */
            std::vector<int32_t> bounds(p.k->cu);
            for (int32_t& x : bounds) x -= cu.kind == RAD_OPK_BUF ? (int32_t)r0 : 0;
            if (cu.kind != RAD_OPK_BUF && (cu.raw != (const void*)p.k->b.cu_seqlens ||
                                           (pieces.size() > 1 && r0 != 0)))
                return {};
            std::vector<float> scores((size_t)(n * sc.cols));
            for (int64_t m = 0; m < n; ++m)
                for (int64_t t = 0; t < sc.cols; ++t)
                    scores[(size_t)(m * sc.cols + t)] =
                        (float)(((r0 + m) * 31 + t * 7919) % 10007) * 0.001f - 5.0f;
            std::vector<int32_t> len((size_t)n);
            auto mat = [](void* d, uint32_t dt, int64_t rows, int64_t cols) {
                RadTensor t{};
                t.data = d;
                t.dtype = dt;
                t.rank = cols > 0 ? 2 : 1;
                t.shape[0] = rows;
                t.stride[0] = cols > 0 ? cols : 1;
                if (cols > 0) { t.shape[1] = cols; t.stride[1] = 1; }
                return t;
            };
            const RadTensor ts[] = {
                mat(scores.data(), RAD_F32, n, sc.cols), mat(bt.raw, RAD_I32, bt.rows, bt.cols),
                mat(pos.raw, RAD_I32, n, 0),             mat(bounds.data(), RAD_I32, (int64_t)bounds.size(), 0),
                mat(out.data() + r0 * W, RAD_I32, n, W), mat(len.data(), RAD_I32, n, 0),
            };
            std::vector<RadParam> ps;
            for (const RecParam& q : op->p) {
                RadParam x{};
                x.key = q.key.c_str();
                x.kind = RAD_P_INT;
                x.ival = q.key == "M" ? n : q.ival;
                ps.push_back(x);
            }
            RadArgs a{};
            a.t = ts;
            a.n_t = 6;
            a.p = ps.data();
            a.n_p = (int)ps.size();
            a.world_size = 1;
            if (launch(&a, nullptr) != RAD_OK) return {};
        }
        if (done * world != T) return {};
    }
    return out;
}

/* Several cards share a long piece's row selection; one card does it whole. Both must name the rows
 * each prompt is held in, wherever those are: alone, behind another prompt's rows, or two prompts in
 * one step whose rows alternate. */
TEST(ernie_dsa_split_selection_names_the_rows_the_prompt_is_held_in) {
    KernelPlugin ref;
    if (!ref.open_named("libref", false))
        ARTIFACT_MISSING("libref.so under $RADIANCE_HOME/kernels");
    const RadKernelInfo* k = ref.find_if([](const RadKernelInfo* r) {
        return r->op && !std::strcmp(r->op, "dsa_token_select") && r->launch;
    });
    REQUIRE(k);
    constexpr int64_t ctx = 2048, W = ErnieDsa::kMaxSel;
    for (const std::vector<int>& pieces : { std::vector<int>{ 1024 }, std::vector<int>{ 600, 424 } }) {
        const int64_t S = (int64_t)pieces.size();
        /* One card, every prompt in one stretch from row 0: a named row says which token it holds. */
        const std::vector<int32_t> first = selected_rows(k->launch, 1, ctx, pieces, HeldRows{});
        REQUIRE_EQ((int64_t)first.size(), 1024 * W);
        CHECK_EQ(std::count(first.begin(), first.end(), -2), 0);
        CHECK(std::count_if(first.begin(), first.end(), [](int32_t x) { return x >= 0; }) > 1024 * 2048);
        for (const bool mixed : { false, true })
            for (int64_t base : { (int64_t)0, (int64_t)2048, (int64_t)4096 })
                for (int world : { 1, 2, 4 }) {
                    if (mixed && S == 1) continue;
                    HeldRows rows{ base, mixed };
                    const std::vector<int32_t> got = selected_rows(k->launch, world, ctx, pieces, rows);
                    REQUIRE_EQ(got.size(), first.size());
                    rows.S = S;
                    rows.len = (ctx + pieces[0] + 127) / 128 * 128;
                    int64_t wrong = 0;
                    for (size_t i = 0; i < got.size(); ++i) {
                        const int64_t s = (int64_t)i / W < pieces[0] ? 0 : 1, t = first[i] - s * rows.len;
                        wrong += got[i] != (first[i] < 0 ? first[i] : (int32_t)rows.at(s, t));
                    }
                    if (wrong)
                        std::fprintf(stderr, "world %d, %lld prompt(s) held from row %lld%s: %lld of %zu "
                                             "selected rows are not the prompt's\n",
                                     world, (long long)S, (long long)base, mixed ? ", alternating" : "",
                                     (long long)wrong, got.size());
                    CHECK_EQ(wrong, 0);
                }
    }
}

/* An op reads a block table at the block size it was declared with, so that size must be the one of
 * the cache group the table belongs to, in the whole and the shared form alike. */
TEST(ernie_dsa_reads_each_block_table_at_its_groups_block_size) {
    for (int world : { 1, 2, 4 })
        for (int rank = 0; rank < world; ++rank) {
            DsaRank r(world, rank);
            REQUIRE(r.ok);
            for (const std::vector<int>& pieces : { std::vector<int>{ 1024 }, std::vector<int>{ 512, 512 },
                                                    std::vector<int>{ 200 } }) {
                const StoredPrompt p = stored_prompt(r.b, r.caches, pieces, 2048, HeldRows{ 2048 });
                RadCtx c;
                r.step(&c, p);
                CHECK(c.step_fail.empty());
                int n_latent = 0, n_index = 0;
                for (const RecIssue& is : c.issues) {
                    const RecOp* op = r.b.op_of(is.op);
                    REQUIRE(op);
                    for (const RadOperand& o : is.opd) {
                        if (o.kind != RAD_OPK_RAW) continue;
                        const bool lat = o.raw == (const void*)p.latent.data();
                        if (!lat && o.raw != (const void*)p.index.data()) continue;
                        (lat ? n_latent : n_index)++;
                        for (const RecParam& q : op->p)
                            if (q.key == "block_size")
                                CHECK_EQ(q.ival, rad_kv_block_size(&r.b, lat ? r.caches.latent
                                                                             : r.caches.index));
                    }
                }
                CHECK(n_latent > 0);
                CHECK(n_index > 0);
            }
        }
}

RAD_TEST_MAIN()
