/* tp4lab_mistrallarge5_test.cpp -- plugin/tp4lab's mistrallarge5 (plugin/nemochonk's graph plus the parts
 * Pearcenator's Flash IQ3R-S container needs) declared and stepped against the recording builder of
 * arch_fakes.h, on NemoChonk Flash's geometry.
 *
 * Two things are held. On an IQ8R Flash layout, which plugin/nemochonk serves, the declared graph and the
 * issue calls of every step are that plugin's exactly: both plugins are compiled here and their
 * fingerprints compared. On the IQ3R-S layout (a rotated int8 trunk at 256 columns a scale with gdp_out
 * and ffn_latent_out at 128, trellis-coded routed experts, an unrotated int8 head) the graph differs from
 * the IQ8R one only in those parts. Every op a case declares is checked against the shared schema table
 * (abi/rad_op_schemas.h): its parameter names and weight count. The IQ3R-S fixture follows the fork's own
 * tests/mistrallarge5_test.cpp at 871d5a10. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include "rad_op_schemas.h"

#include <algorithm>
#include <map>
#include <set>

/* ==================================================================== the plugin under test */
#include "../plugin/tp4lab/arch/mistrallarge5/mistrallarge5.cpp"

/* plugin/nemochonk's, beside it under another name: its architecture file and its latent MoE. The other
 * blocks are one source for both. */
namespace mistrallarge5_stock {
// The shared MTP header included the Pixtral definitions before the namespace rename.
using mistrallarge5::ImageRows;
using mistrallarge5::PixtralNative;
}
#undef RAD_BLOCK_NEMOCHONK_LATENT_MOE_H
#define mistrallarge5             mistrallarge5_stock
#define mistrallarge5_expert_geom mistrallarge5_stock_expert_geom
#define NemoChonkFfnShape         StockNemoChonkFfnShape
#define NemoChonkRelu2Mlp         StockNemoChonkRelu2Mlp
#define NemoChonkDense            StockNemoChonkDense
#define NemoChonkMoe              StockNemoChonkMoe
#include "../plugin/nemochonk/arch/mistrallarge5/mistrallarge5.cpp"
#undef mistrallarge5
#undef mistrallarge5_expert_geom
#undef NemoChonkFfnShape
#undef NemoChonkRelu2Mlp
#undef NemoChonkDense
#undef NemoChonkMoe

namespace {

const char* const k_flash[][2] = {
    { "hybrid_layer_pattern", "M-M*EMEM-" },
    { "layer_naming_convention", "megatron" },
    { "tied_embeddings", "0" },
    { "nope", "nope" },
    { "ffn_type", "squared_relu" },
    { "squared_relu_tanh_clamp_scale", "16" },
    { "unemb_logits_in_fp32", "1" },
    { "ssmax_scaling", "0" },
    { "lerope", "0" },
    { "dsa.topk", "2048" },
    { "dsa.n_heads", "8" },
    { "dsa.head_dim", "128" },
    { "dsa.rope_head_dim", "0" },
    { "dsa.match_nope", "1" },
    { "dsa.ssmax_scaling", "0" },
    { "dsa.norm_eps", "9.9999999999999995e-07" },
    { "dsa.sharing", "off off off full off off off off off" },
    { "dsa.fp8_indexer", "1" },
    { "dsa.fp8_kv_cache", "1" },
    { "moe.expert_parallel", "1" },
    { "moe.route_every_n", "1" },
    { "moe.first_k_dense_replace", "0" },
    { "moe.num_experts", "512" },
    { "moe.num_experts_per_tok", "10" },
    { "moe.num_expert_groups", "1" },
    { "moe.num_expert_groups_per_tok", "1" },
    { "moe.routed_scale", "3.1600000000000001" },
    { "moe.expert_hidden_dim", "7168" },
    { "moe.num_shared_experts", "1" },
    { "moe.expert_latent_dim", "1536" },
    { "moe.expert_latent_rms_norm", "1" },
    { "moe.shortcut_moe_pos1", "1" },
    { "moe.experts_fake_quant", "mxfp4" },
    { "moe.renorm_strategy", "NORMALIZED_SIGMOID" },
    { "moe.use_load_balancing_bias", "1" },
    { "moe.router_bias_space", "logit" },
    { "gdp.n_qk_heads", "40" },
    { "gdp.n_v_heads", "40" },
    { "gdp.qk_head_dim", "128" },
    { "gdp.v_head_dim", "64" },
    { "gdp.conv_kernel_size", "4" },
    { "gdp.output_gate", "mamba2" },
    { "gdp.decay.activation", "softplus" },
    { "gdp.decay.lower_bound", "-20.0" },
    { "gdp.num_householder", "3" },
    { "residual.wide_residual.num_residuals", "3" },
    { "residual.wide_residual.wide_embedding", "0" },
    { "residual.wide_residual.write_init_scale", "0.01" },
    { "residual.wide_residual.retention.init", "0.999" },
    { "residual.wide_residual.retention.max_forget", "0.10000000000000001" },
    { "mtp.n_layers", "1" },
    { "mtp.depth", "3" },
    { "mtp.shortcut_moe", "0" },
    { "mtp.dsa.n_heads", "8" },
};

/* A nine-sublayer cut at Flash's widths, holding every block kind (`M-M*EMEM-`). */
struct Flash {
    MetaKV kv;
    Flash() : kv(base()) {
        for (const auto& p : k_flash) kv.set(p[0], p[1]);
    }
    static RadModelMeta base() {
        RadModelMeta m{};
        m.arch_id     = "mistrallarge5";
        m.name        = "test-nemochonk-flash-c9";
        m.quant       = "w8a8_fwht128";
        m.n_layers    = 9;
        m.n_embd      = 5632;
        m.n_head      = 32;
        m.n_head_kv   = 1;
        m.head_dim    = 256;
        m.n_ff        = 22528;
        m.n_vocab     = 262144;
        m.n_ctx_train = 1048576;
        m.rms_eps     = 1e-5f;
        m.rope_theta  = 10000.0f;
        m.rope_scale  = 1.0f;
        return m;
    }
    const RadModelMeta* meta() { return kv.meta(); }
};

/* The IQR-V4 trellis the IQ3R-S recipe writes (tcq=16 tcq_code=mad, f32 row scale, fwht128). */
RadEncoding trellis(uint32_t codes) {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_add_plane(&e, "codes", codes, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
    const int tp = rad_enc_add_table(&e, "trellis", RAD_I8, 1 << 16, 1);
    e.plane[tp].block[0] = 128;
    rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}

/* data/recipes/nemochonk-flash-iq3r-s.recipe's encodings by name (first match wins, so attn_output
 * comes before output.weight and the expert rules before "mtp."). */
void iq3r_s_encs(RadBuilder& b, uint32_t expert_codes) {
    RadEncoding iq8r = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
    rad_enc_add_plane(&iq8r, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(iq8r.transform, "fwht128");
    RadEncoding i8_128 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(i8_128.transform, "fwht128");
    const RadEncoding exps = trellis(expert_codes);
    b.encs = {
        { "ffn_gate_up_exps", exps },
        { "ffn_down_exps", exps },
        { "attn_idx_wkw", rad_enc_plain(RAD_BF16) },
        { "gdp_out", i8_128 },
        { "ffn_latent_out", i8_128 },
        { "gdp_in", iq8r },
        { "attn_qkv", iq8r },
        { "attn_output", iq8r },
        { "attn_idx_wq_b", iq8r },
        { "ffn_up", iq8r },
        { "ffn_down", iq8r },
        { "ffn_latent_in", iq8r },
        { "ffn_up_shexp", iq8r },
        { "ffn_down_shexp", iq8r },
        { "output.weight", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128) },
        { "", rad_enc_plain(RAD_BF16) },
    };
}

/* The Flash IQ8R container's encodings, as plugin/nemochonk serves it: gdp_out, ffn_latent_out and the
 * head bf16, the experts OCP MXFP4. */
void iq8r_flash_encs(RadBuilder& b) {
    const RadEncoding exps = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    const RadEncoding iq8r = rad_enc_iq8r();
    b.encs = {
        { "ffn_gate_up_exps", exps }, { "ffn_down_exps", exps },
        { "ffn_up_shexp", iq8r }, { "ffn_down_shexp", iq8r },
        { "ffn_latent_in", iq8r },
        { "ffn_up.", iq8r }, { "ffn_down.", iq8r },
        { "gdp_in.", iq8r },
        { "attn_qkv.", iq8r }, { "attn_output.", iq8r }, { "attn_idx_wq_b.", iq8r },
        { "", rad_enc_plain(RAD_BF16) },
    };
}

/* graph_hash without the order the name maps were made in: tp4lab probes two linears and one expert
 * ahead of their blocks, which makes the same maps earlier. */
uint64_t graph_hash_maps_sorted(RadBuilder b) {
    std::sort(b.maps.begin(), b.maps.end(),
              [](const RecMap& x, const RecMap& y) { return x.declared < y.declared; });
    return graph_hash(b);
}

/* The ops the shared schema table names: the Windows engine has no other op. */
const std::set<std::string>& schema_vocab() {
    static std::set<std::string> v;
    if (v.empty())
        for (const RadOpSchema& s : kRadOpSchemas) v.insert(s.op);
    return v;
}

/* Every declared op against its shared schema: a known op, its parameter names in the schema, and no
 * more weights than the schema's weight operands. Returns the number of findings, each printed. */
size_t schema_findings(const RadBuilder& b) {
    std::map<std::string, const RadOpSchema*> by;
    for (const RadOpSchema& s : kRadOpSchemas) by[s.op] = &s;
    size_t n = 0;
    for (const RecOp& o : b.ops) {
        const auto it = by.find(o.op);
        if (it == by.end()) {
            fprintf(stderr, "    schema: %s has no shared schema\n", o.op.c_str());
            ++n;
            continue;
        }
        const RadOpSchema& s = *it->second;
        for (const RecParam& p : o.p) {
            bool known = false;
            for (int i = 0; i < s.n_params && !known; ++i) known = p.key == s.params[i].key;
            if (!known) {
                fprintf(stderr, "    schema: %s has no parameter '%s'\n", o.op.c_str(), p.key.c_str());
                ++n;
            }
        }
        /* A RAD_OPD_WTAB operand is a table (one weight per expert), so only an op without one
         * has an upper bound on its weight count. */
        int wgt = 0;
        bool table = false;
        for (int i = 0; i < s.n_operands; ++i) {
            wgt += s.operands[i].role == RAD_OPD_WEIGHT;
            table = table || s.operands[i].role == RAD_OPD_WTAB;
        }
        if (!table && (int)o.w.size() > wgt) {
            fprintf(stderr, "    schema: %s takes %d weights, declared with %zu\n", o.op.c_str(), wgt,
                    o.w.size());
            ++n;
        }
    }
    return n;
}

int count_ops(const RadBuilder& b, const char* op) {
    int n = 0;
    for (const RecOp& o : b.ops) n += o.op == op && o.resolved;
    return n;
}
const RecParam* param(const RecOp& o, const char* key) {
    for (const RecParam& p : o.p)
        if (p.key == key) return &p;
    return nullptr;
}

}  // namespace

/* plugin/nemochonk serves the Flash IQ8R container, so on that layout this plugin must be the same program:
 * the same ops, parameters, weights, operands and buffers in the same order, and the same issue calls
 * with the same operands over a wide prefill, a mixed step, a decode step and a draft round. */
TEST(tp4lab_is_the_stock_graph_on_an_iq8r_container) {
    for (int spec : { 0, 3 })
        for (int world : { 1, 2, 4 })
            for (int rank = 0; rank < world; ++rank) {
                Flash f;
                RadBuildCtx ctx = build_ctx(rank, world);
                ctx.max_spec = spec;
                ctx.max_tok = 4096;   /* pinned_steps' widest step */
                RadBuilder a, b;
                iq8r_flash_encs(a);
                iq8r_flash_encs(b);
                a.vocab = b.vocab = &schema_vocab();
                REQUIRE_EQ(mistrallarge5::declare(&a, f.meta(), &ctx), RAD_OK);
                REQUIRE_EQ(mistrallarge5_stock::declare(&b, f.meta(), &ctx), RAD_OK);
                CHECK(a.ops.size() > 100);
                CHECK_EQ(a.ops.size(), b.ops.size());
                CHECK_EQ(a.maps.size(), b.maps.size());
                CHECK_EQ(graph_hash_maps_sorted(a), graph_hash_maps_sorted(b));
                CHECK_EQ(pinned_steps(a, mistrallarge5::step, rank, world),
                         pinned_steps(b, mistrallarge5_stock::step, rank, world));
            }
}

/* On the IQ3R-S layout the graph is the IQ8R one with the container's own parts in place: the experts'
 * GEMMs and their int8 activations (at MXFP8 the clamp is also declared fused with the first GEMM and with
 * its quantiser, at int8 only with its quantiser), gdp_out and ffn_latent_out as int8 GEMMs, and one
 * quantiser more a GDP layer (gdp_out's input). Every other op is the same, in the same order. */
TEST(tp4lab_iq3r_s_differs_from_iq8r_only_in_its_own_parts) {
    static const std::set<std::string> own = {
        "moe_gemm_q", "moe_gemm_iqr", "quant_act_fp8", "had_quant_act_i8g", "gemm_nt", "gemm_nt_q",
        "relu2_clamped", "relu2_clamped_had_quant_i8g", "relu2_clamped_quant_fp8", "moe_gemm_q_relu2_fp8",
    };
    for (int rank = 0; rank < 4; ++rank) {
        Flash f;
        const RadBuildCtx ctx = build_ctx(rank, 4);
        RadBuilder a, b;
        iq3r_s_encs(a, RAD_U3);
        iq8r_flash_encs(b);
        a.vocab = b.vocab = &schema_vocab();
        REQUIRE_EQ(mistrallarge5::declare(&a, f.meta(), &ctx), RAD_OK);
        REQUIRE_EQ(mistrallarge5_stock::declare(&b, f.meta(), &ctx), RAD_OK);
        std::vector<std::string> x, z;
        for (const RecOp& o : a.ops) if (!own.count(o.op)) x.push_back(o.op);
        for (const RecOp& o : b.ops) if (!own.count(o.op)) z.push_back(o.op);
        CHECK(!x.empty());
        CHECK(x == z);
        for (size_t i = 0; i < std::min(x.size(), z.size()); ++i)
            if (x[i] != z[i]) {
                fprintf(stderr, "    op %zu: %s, stock %s\n", i, x[i].c_str(), z[i].c_str());
                break;
            }
        size_t gdp = 0, moe = 0;
        for (const auto& l : mistrallarge5::models[rank]->layers) {
            gdp += l.bl.mixer == 'M';
            moe += l.bl.ffn == 'E';
        }
        CHECK_EQ(a.ops.size() + moe, b.ops.size() + gdp);
    }
}

/* Flash's 92-sublayer schedule reads as 52 blocks, and the cut declares on one, two and four ranks with the
 * sequential MTP head, in Brilliance's forms; a trunk step, the history pass and a draft round step clean. */
TEST(tp4lab_reads_flash_schedule_and_declares_windows_forms) {
    static constexpr const char* kFlash92 =
        "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
    Flash f;
    f.kv.m.n_layers = 92;
    f.kv.set("hybrid_layer_pattern", kFlash92);
    std::string sh;
    for (const char* p = kFlash92; *p; ++p)
        sh += std::string(sh.empty() ? "" : " ") + (*p == '*' ? "full" : "off");
    f.kv.set("dsa.sharing", sh.c_str());
    mistrallarge5::Shape s;
    REQUIRE_EQ(mistrallarge5::read_shape(f.meta(), s), RAD_OK);
    CHECK_EQ(s.n_sub, (int64_t)92);
    CHECK_EQ(s.blocks.size(), (size_t)52);
    CHECK_EQ(s.n_gdp, 40);
    CHECK_EQ(s.n_sdsa, 12);
    CHECK_EQ(s.n_moe, 36);
    CHECK_EQ(s.dsa_heads, (int64_t)8);
    CHECK(s.moe.router_bias_logit);
    CHECK_NEAR(s.gdp.decay_lower_bound, -20.0, 1e-12);

    for (int world : { 1, 2, 4 })
        for (int rank = 0; rank < world; ++rank) {
            Flash c;
            RadBuilder b;
            iq3r_s_encs(b, RAD_U3);
            b.vocab = &schema_vocab();
            RadBuildCtx ctx = build_ctx(rank, world);
            ctx.max_spec = 3;
            REQUIRE_EQ(mistrallarge5::declare(&b, c.meta(), &ctx), RAD_OK);
            CHECK_EQ(schema_findings(b), (size_t)0);
            CHECK_EQ(count_ops(b, "router_scored_topk"), 0);
            CHECK(count_ops(b, "router_sigmoid_topk") + count_ops(b, "router_sigmoid_topk_scatter") >= 3);
            for (const RecOp& o : b.ops) {
                if (o.op == "router_sigmoid_topk") {
                    const RecParam* bs = param(o, "bias_space");
                    REQUIRE(bs != nullptr);
                    CHECK_EQ(bs->sval, std::string("logit"));
                }
                if (o.op == "gdp_update" || o.op == "gdp_chunk") {
                    const RecParam* lb = param(o, "decay_lower_bound");
                    REQUIRE(lb != nullptr);
                    CHECK_NEAR(lb->dval, -20.0, 1e-12);
                    CHECK(param(o, "lower_bound") == nullptr);
                    CHECK(param(o, "norm_eps") == nullptr);
                    CHECK_EQ(o.w.size(), (size_t)2);   /* A_log and dt_bias: the unfused form */
                }
            }
            auto ver = kit(b, {}, std::vector<int>(2, 4), 40);
            auto his = history_pass(b, *ver);
            auto r2  = round_pass(b, 2, 2);
            auto v   = run_passes(b, mistrallarge5::step, { ver.get(), his.get(), r2.get() }, rank,
                                  world);
            CHECK_PASSES(b, v);
        }
}

/* The IQ3R-S layout: the per-linear groups (gdp_out and ffn_latent_out at 128 beside the 256-column
 * trunk and shared down), the trellis experts through MoeQ's IQR path, and the int8 head, on one, two and
 * four ranks for the u3 and u4 bands, without drafting (the shipped profile's) and with the MTP head
 * declared. A decode step and a prefill chunk step clean. */
TEST(tp4lab_serves_the_iq3r_s_layout) {
    struct Case { uint32_t codes; int spec, world; };
    std::vector<Case> cases;
    for (int spec : { 0, 2 })
        for (int world : { 1, 2, 4 }) cases.push_back({ (uint32_t)RAD_U3, spec, world });
    cases.push_back({ (uint32_t)RAD_U4, 0, 4 });   /* the keystone bands */
    for (const Case& cs : cases)
                for (int rank = 0; rank < cs.world; ++rank) {
                    const uint32_t codes = cs.codes;
                    const int spec = cs.spec, world = cs.world;
                    Flash f;
                    RadBuilder b;
                    iq3r_s_encs(b, codes);
                    b.vocab = &schema_vocab();
                    RadBuildCtx ctx = build_ctx(rank, world);
                    ctx.max_spec = spec;
                    REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
                    CHECK_EQ(schema_findings(b), (size_t)0);
                    const auto& m = *mistrallarge5::models[rank];
                    CHECK(m.trunk_i8);
                    CHECK_EQ(m.trunk_g8, (int64_t)256);
                    CHECK_EQ(m.gdp_o_g8, (int64_t)128);
                    CHECK_EQ(m.moe_cfg.ln_g8, (int64_t)128);
                    CHECK(m.moe_cfg.expert_a8);
                    CHECK(m.moe_probed.cfg.expert_iqr);
                    CHECK_EQ(m.have_mtp, spec > 0);
                    /* nano_r4d's mqa_attn_sparse row never writes the optional o_q/o_scale, so the
                     * attention writes only its bf16 output and wo's input is quantised by its own
                     * op (the 2026-12-20 IQ3R-S load answered off-topic text with the fusion). */
                    int attn = 0;
                    for (const RecOp& o : b.ops)
                        if (o.op == "mqa_attn_sparse") {
                            ++attn;
                            CHECK_EQ(o.writes.size(), (size_t)1);
                        }
                    CHECK(attn >= 1);
                    CHECK(count_ops(b, "had_quant_act_i8g") >= attn);
                    auto dec = kit(b, { 1 }, {});
                    auto pre = kit(b, {}, { 8 });
                    auto vd = run_passes(b, mistrallarge5::step, { dec.get() }, rank, world);
                    CHECK_PASSES(b, vd);
                    auto vp = run_passes(b, mistrallarge5::step, { pre.get() }, rank, world);
                    CHECK_PASSES(b, vp);
                }
}

/* What Windows does not serve is refused by name, as plugin/nemochonk does: an FP8 KV cache. The probe
 * reports ordinary launches and no encoder merge. Experts that read the other activation form than the
 * first MoE layer's are refused too, since every layer shares one wire. */
TEST(tp4lab_refuses_what_windows_does_not_serve) {
    {
        Flash f;
        RadBuilder b;
        iq3r_s_encs(b, RAD_U3);
        RadBuildCtx ctx = build_ctx(0, 4);
        ctx.kv_dtype = RAD_F8E4M3;
        CHECK_EQ(stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); }),
                 (int)RAD_E_UNSUPPORTED);
    }
    {
        Flash f;
        RadBuilder b;
        iq3r_s_encs(b, RAD_U3);
        const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
        b.encs.insert(b.encs.begin(), { "blk.7.ffn_down_exps", mx });
        b.encs.insert(b.encs.begin(), { "blk.7.ffn_gate_up_exps", mx });
        b.encs.insert(b.encs.begin(), { "blk.5.ffn_down_exps", mx });
        b.encs.insert(b.encs.begin(), { "blk.5.ffn_gate_up_exps", mx });
        const RadBuildCtx ctx = build_ctx(0, 4);
        CHECK_EQ(stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); }),
                 (int)RAD_E_DTYPE);
    }
    {
        Flash f;
        RadArchProbe pr{};
        REQUIRE_EQ(mistrallarge5::probe(f.meta(), &pr), RAD_OK);
        CHECK_EQ(pr.chain_pays, (int)RAD_CHAIN_NONE);
        CHECK_EQ(pr.kv_fp8_ok, 0);
        CHECK_EQ(pr.enc_merge, 0);
        CHECK_EQ(pr.shape_probe_ok, 1);
    }
}

RAD_TEST_MAIN()
