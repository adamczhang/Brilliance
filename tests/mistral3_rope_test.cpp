/* The Mistral 3 rotary without weights (arch/mistral3/mistral3_rope.h): the YaRN range, inverse
 * frequencies and magnitude that the plugin hands the `rope` op, against the values transformers'
 * modeling_rope_utils.py and llama.cpp compute (artifacts report "Mistral Medium on R9700 GPUs",
 * pitfalls 1, 2 and 9). The frequency is abi/rad_yarn.h's, which every rope kernel uses. */
#include "rad_test.h"
#include "../arch/mistral3/mistral3_rope.h"

#include <cmath>
#include <string>
#include <vector>

namespace {

struct Meta {
    std::vector<std::string> k, v;
    std::vector<const char*> kp, vp;
    RadModelMeta m{};
    void add(const char* key, const char* val) { k.emplace_back(key); v.emplace_back(val); }
    const RadModelMeta* get() {
        kp.clear(); vp.clear();
        for (size_t i = 0; i < k.size(); ++i) { kp.push_back(k[i].c_str()); vp.push_back(v[i].c_str()); }
        m = RadModelMeta{};
        m.n_kv = (int)kp.size(); m.kv_key = kp.data(); m.kv_val = vp.data();
        return &m;
    }
};

/* transformers' inverse frequency of pair i under the resolved coefficients. */
double inv_freq(const rad::arch::Geom& g, int i) {
    const float base = (float)std::pow((double)g.theta, -2.0 * i / (double)g.head_dim);
    return (double)g.yarn.frequency(base, i);
}

bool rel(double got, double want, double tol) {
    return std::fabs(got - want) <= tol * std::fabs(want);
}

void hf_ministral(Meta& mt, const char* theta) {
    const char* p = "text_config.rope_parameters.";
    auto add = [&](const char* key, const char* val) { mt.add((std::string(p) + key).c_str(), val); };
    add("rope_type", "yarn"); add("type", "yarn"); add("factor", "16.0");
    add("original_max_position_embeddings", "16384"); add("beta_fast", "32.0");
    add("beta_slow", "1.0"); add("mscale", "1.0"); add("mscale_all_dim", "1.0");
    add("llama_4_scaling_beta", "0.1"); add("rope_theta", theta);
}

}  // namespace

/* Medium 3.5 as its fixed config.json states it (mscale 1, mscale_all_dim 0) and as the GGUF
 * import writes it (rope_scaling.* with llama.cpp's attention factor): the same coefficients. */
TEST(mistral3_medium_rope_matches_transformers_and_llama_cpp) {
    for (int src = 0; src < 2; ++src) {
        Meta mt;
        if (src == 0) {
            const char* p = "text_config.rope_parameters.";
            auto add = [&](const char* key, const char* val) { mt.add((std::string(p) + key).c_str(), val); };
            add("rope_type", "yarn"); add("factor", "64.0");
            add("original_max_position_embeddings", "4096"); add("beta_fast", "4.0");
            add("beta_slow", "1.0"); add("mscale", "1.0"); add("mscale_all_dim", "0.0");
            add("llama_4_scaling_beta", "0.0"); add("rope_theta", "1000000.0");
        } else {
            mt.add("rope_scaling.type", "yarn"); mt.add("rope_scaling.factor", "64");
            mt.add("rope_scaling.original_max_position_embeddings", "4096");
            mt.add("rope_scaling.beta_fast", "4"); mt.add("rope_scaling.beta_slow", "1");
            mt.add("rope_scaling.attention_factor", "1.4158883083359672");
            mt.add("mistral3.attention.temperature_scale", "0");
        }
        rad::arch::Geom g{}; g.theta = 1e6f; g.head_dim = 128;
        mistral3::Rope r{};
        CHECK_OK(mistral3::read_rope(g, mt.get(), src == 1, "", &r));
        CHECK_EQ(g.yarn.factor, 64.0f);
        CHECK_EQ(g.yarn.low, 23.0f);
        CHECK_EQ(g.yarn.high, 31.0f);
        CHECK_NEAR(g.yarn.magnitude, 1.4158883, 1e-6);
        CHECK_NEAR((double)g.yarn.magnitude * g.yarn.magnitude, 2.0047397, 1e-6);
        CHECK(rel(inv_freq(g, 0), 1.0, 1e-6));
        CHECK(rel(inv_freq(g, 1), 0.80584219, 1e-6));
        CHECK(rel(inv_freq(g, 23), 6.9783058e-03, 1e-5));
        CHECK(rel(inv_freq(g, 27), 1.4943536e-03, 1e-5));
        CHECK(rel(inv_freq(g, 31), 1.9389653e-05, 1e-5));
        CHECK(rel(inv_freq(g, 63), 1.9389653e-08, 1e-5));
        CHECK_EQ(r.beta4, 0.0);
    }
}

/* The pre-c4be198 config (mscale_all_dim 1) and a pre-fix GGUF (yarn_log_multiplier 1) give
 * magnitude 1: the engine tells the two files apart. */
TEST(mistral3_prefix_config_has_unit_magnitude) {
    CHECK_NEAR(mistral3::hf_attention_factor(64, 1.0, 0.0), 1.4158883, 1e-6);
    CHECK_NEAR(mistral3::hf_attention_factor(64, 1.0, 1.0), 1.0, 1e-12);
    CHECK_NEAR(mistral3::get_mscale(64, 1) / mistral3::get_mscale(64, 0), 1.4158883, 1e-6);
    CHECK_NEAR(mistral3::get_mscale(64, 1) / mistral3::get_mscale(64, 1), 1.0, 1e-12);
    Meta mt;
    hf_ministral(mt, "1000000.0");
    rad::arch::Geom g{}; g.theta = 1e6f; g.head_dim = 128;
    mistral3::Rope r{};
    CHECK_OK(mistral3::read_rope(g, mt.get(), false, "medium_prefix", &r));
    CHECK_EQ(g.yarn.low, 23.0f); CHECK_EQ(g.yarn.high, 31.0f);
    CHECK_NEAR(g.yarn.magnitude, 1.0, 1e-7);
    CHECK_EQ(r.beta4, 0.0);
    CHECK_OK(mistral3::read_rope(g, mt.get(), false, "medium", &r));
    CHECK_NEAR(g.yarn.magnitude, 1.4158883, 1e-6);
    CHECK(mistral3::read_rope(g, mt.get(), false, "bogus", &r) < 0);
}

/* Ministral 3 3B/8B (theta 1e6) and 14B (theta 1e9): YaRN factor 16 over 16384, magnitude 1, and
 * Llama 4's temperature at beta 0.1. */
TEST(mistral3_ministral_rope_and_llama4_scale) {
    {
        Meta mt;
        hf_ministral(mt, "1000000.0");
        rad::arch::Geom g{}; g.theta = 1e6f; g.head_dim = 128;
        mistral3::Rope r{};
        CHECK_OK(mistral3::read_rope(g, mt.get(), false, "", &r));
        CHECK_EQ(g.yarn.low, 20.0f); CHECK_EQ(g.yarn.high, 37.0f);
        CHECK_NEAR(g.yarn.magnitude, 1.0, 1e-7);
        CHECK(rel(inv_freq(g, 37), 2.1238802e-05, 1e-5));
        CHECK_NEAR(r.beta4, 0.1, 1e-12); CHECK_EQ(r.orig4, (int64_t)16384);
        CHECK_NEAR(mistral3::llama4_scale(r.beta4, r.orig4, 16383), 1.0, 1e-12);
        CHECK_NEAR(mistral3::llama4_scale(r.beta4, r.orig4, 16384), 1.0693147, 1e-7);
        CHECK_NEAR(mistral3::llama4_scale(r.beta4, r.orig4, 262143), 1.2772589, 1e-7);
    }
    {
        Meta mt;
        hf_ministral(mt, "1000000000.0");
        rad::arch::Geom g{}; g.theta = 1e9f; g.head_dim = 128;
        mistral3::Rope r{};
        CHECK_OK(mistral3::read_rope(g, mt.get(), false, "", &r));
        CHECK_EQ(g.yarn.low, 13.0f); CHECK_EQ(g.yarn.high, 25.0f);
        CHECK(rel(inv_freq(g, 1), 0.72339416, 1e-6));
    }
}

RAD_TEST_MAIN()
