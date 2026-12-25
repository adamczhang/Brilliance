/* Exercise the actual GGUF prefill planner and lane failure paths without a device. */
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "../plugin/gguf-on-radiance/plugins/qwen4exp_gguf/qwen4exp_gguf.cpp"

TEST(gguf_pipeline_respects_interior_snapshots) {
    qwen4exp_gguf::Model m{};
    m.pipe_on = true;
    m.op_embed_ar = 2;
    m.piece_rows = 64;
    RadBatch batch{};
    batch.n_tok = 128;
    REQUIRE(qwen4exp_gguf::pipelined(m, &batch));
    for (int cut : {1, 64, 79, 127}) {
        batch.ckpt_cut = cut;
        CHECK(!qwen4exp_gguf::pipelined(m, &batch));
    }
    batch.ckpt_cut = batch.n_tok;
    CHECK(qwen4exp_gguf::pipelined(m, &batch));
}

TEST(gguf_lane_failure_stops_before_the_first_reduction) {
    qwen4exp_gguf::Model m{};
    m.piece_rows = 64;
    m.op_embed = 1;
    m.op_embed_ar = 2;
    m.pipe_noted = true;
    RadBatch batch{};
    batch.n_tok = 128;
    for (bool select : {true, false}) {
        RadCtx c{};
        c.batch = &batch;
        c.fail_lane_select = select;
        c.fail_lane_join = !select;
        CHECK(!qwen4exp_gguf::step_pipelined(&c, &batch, m, nullptr));
        CHECK(c.step_fail.find("could not order") != std::string::npos);
        REQUIRE_EQ(c.issues.size(), 1u);
        CHECK_EQ(c.issues.front().op, m.op_embed);
        qwen4exp_gguf::Layer layer{};
        qwen4exp_gguf::MixAr mix{&c, &layer};
        qwen4exp_gguf::mix_ar_piece(&mix, 0, 64);
        REQUIRE(mix.failed);
        c.fail_lane_select = c.fail_lane_join = false;
        qwen4exp_gguf::mix_ar_piece(&mix, 64, 64);
        CHECK_EQ(c.issues.size(), 1u);
    }
}

RAD_TEST_MAIN()
