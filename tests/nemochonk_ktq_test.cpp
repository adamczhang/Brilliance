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

RAD_TEST_MAIN()
