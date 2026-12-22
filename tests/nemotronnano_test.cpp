/* nemotronnano_test.cpp -- freqmodn's Cascade 3 plugin (plugin/nemotronnano) on the layout of
 * nmcasc-iq4r-v4.rad: a bf16 trunk and shared expert, and routed experts in the four-bit trellis. */
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "cascade3_fixture.h"
#include "../plugin/nemotronnano/arch/nemotronnano/nemotronnano.cpp"

#include <algorithm>
#include <string>

namespace {

MetaKV nano_meta(const char* kinds = k_cascade_order) {
    return cascade_meta(kinds, "nemotronnano");
}

bool noted(const RadBuilder& b, const char* text) {
    return std::any_of(b.notes.begin(), b.notes.end(),
                       [&](const auto& n) { return n.find(text) != std::string::npos; });
}

void nano_encs(RadBuilder& b) {
    RadEncoding u4{};
    rad_enc_clear(&u4);
    rad_enc_copy_str(u4.scheme, "trellis");
    rad_enc_add_plane(&u4, "codes", RAD_U4, 1, 1);
    rad_enc_add_plane(&u4, "scale", RAD_F32, 1, 0);
    const int t = rad_enc_add_table(&u4, "trellis", RAD_I8, 1 << 16, 1);
    u4.plane[t].block[0] = 128;
    rad_enc_add_table(&u4, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&u4, "scale.col", RAD_F32, 0, 128);
    rad_enc_copy_str(u4.transform, "fwht128");
    const RadEncoding bf = rad_enc_plain(RAD_BF16);
    b.encs = { { "ssm_dt", bf }, { "ssm_in_z", bf }, { "ssm_in_xbc", bf }, { "ssm_out", bf },
               { "attn_qkv", bf }, { "attn_output", bf }, { "shexp", bf }, { "_exps", u4 } };
}

}  // namespace

/* The released layout on one card: 23 Mamba-2, 23 routed and 6 attention blocks, two grouped GEMMs a
 * routed block over 128 four-bit experts of 1920, and every other linear bf16. */
TEST(nemotronnano_declares_its_released_layout_on_one_card) {
    MetaKV kv = nano_meta();
    RadBuilder b;
    nano_encs(b);
    const RadBuildCtx ctx = build_ctx(0, 1);
    REQUIRE_EQ(nemotronnano::declare(&b, kv.meta(), &ctx), RAD_OK);
    CHECK(noted(b, "TP1, 52 blocks: 23 Mamba-2, 23 direct MoE, 6 NoPE attention"));
    int up = 0, down = 0, quant = 0, ssd = 0;
    for (const RecOp& o : b.ops) {
        if (o.op.rfind("moe_gemm", 0) == 0) {
            CHECK_EQ(o.op, std::string("moe_gemm_q"));
            CHECK_EQ(pint(&o, "n_expert"), 128);
            CHECK_EQ(pint(&o, "top_k"), 6);
            const RecWeight& w0 = b.weights[(size_t)o.w[0] - 1];
            CHECK_EQ(w0.d.dtype, (uint32_t)RAD_U4);
            const bool first = pstr(&o, "a_order") == "token";
            CHECK_EQ(pint(&o, "N"), first ? 1920 : 2688);
            CHECK_EQ(pint(&o, "K"), first ? 2688 : 1920);
            (first ? up : down) += 1;
        }
        quant += o.op == "gemm_nt_q";
        ssd += o.op == "ssd_update";
    }
    CHECK_EQ(up, 23);
    CHECK_EQ(down, 23);
    CHECK_EQ(quant, 0);
    CHECK_EQ(ssd, 46);   /* the prefill and the verify form */
}

/* The experts are padded through MoeQ::Config::pad_ff, the one field both Cascade 3 plugins set. */
TEST(nemotronnano_pads_only_its_experts) {
    MetaKV kv = nano_meta("MEM*E");
    RadBuilder b;
    nano_encs(b);
    const RadBuildCtx ctx = build_ctx(0, 1);
    REQUIRE_EQ(nemotronnano::declare(&b, kv.meta(), &ctx), RAD_OK);
    int pads = 0, up = 0, down = 0;
    for (const RecMap& m : b.maps) {
        const bool is_up = m.declared.find("ffn_gate_up_exps.") != std::string::npos;
        const bool is_down = m.declared.find("ffn_down_exps.") != std::string::npos;
        pads += m.mode == RAD_MAP_PAD;
        if (!is_up && !is_down) continue;
        CHECK_EQ(m.mode, (int)RAD_MAP_PAD);
        CHECK_EQ(m.concat_dim, is_up ? 0 : 1);
        REQUIRE(!m.src_rows.empty());
        CHECK_EQ(m.src_rows[0], (int64_t)1920);
        (is_up ? up : down) += 1;
    }
    CHECK(up >= 256);
    CHECK(down >= 256);
    CHECK_EQ(pads, up + down);
}

TEST(nemotronnano_steps_lint_clean_on_one_card) {
    MetaKV kv = nano_meta("MEM*E");
    RadBuilder b;
    nano_encs(b);
    const RadBuildCtx ctx = build_ctx(0, 1);
    REQUIRE_EQ(nemotronnano::declare(&b, kv.meta(), &ctx), RAD_OK);
    auto pre = kit(b, {}, { 32, 8 });
    auto mix = kit(b, { 1, 1 }, { 8 });
    auto dec = kit(b, { 1, 1, 1, 1 }, {});
    for (const Kit* k : { pre.get(), mix.get(), dec.get() }) {
        auto v = run_passes(b, nemotronnano::step, { k }, 0, 1);
        CHECK_PASSES(b, v);
    }
}

/* Fifteen 128-column blocks do not split over two ranks, and a dense MLP block is another model. */
TEST(nemotronnano_refuses_two_ranks_and_dense_blocks) {
    const auto rc = [](const char* kinds, int world) {
        MetaKV kv = nano_meta(kinds);
        RadBuilder b;
        nano_encs(b);
        const RadBuildCtx ctx = build_ctx(0, world);
        return nemotronnano::declare(&b, kv.meta(), &ctx);
    };
    CHECK_EQ(rc("MEM*E", 1), (int)RAD_OK);
    CHECK_EQ(rc("MEM*E", 2), (int)RAD_E_UNSUPPORTED);
    CHECK_EQ(rc("MEM*-", 1), (int)RAD_E_UNSUPPORTED);
}

RAD_TEST_MAIN()
