/* Brilliance: the mistral3 plugin's pictures, host side. The Pixtral processor (core/mm/processor.cpp)
 * takes the causal Mistral 3 decoders as well as Nemotron 3.5's embedder: Ministral 3 from its own
 * config, and Mistral Medium 3.5's GGUF container from the metadata its mmproj sidecar adds
 * (tools/rad_sidecar_mmproj.cpp: model_type and vision_config, no text_config). A picture is rows
 * of [IMG] (10), [IMG_BREAK] (12) after each row but the last, [IMG_END] (13) after it. */
#include "rad_test.h"
#include "rad_types.h"
#include "rad_builder.h"
#include "mm/processor.h"

#include <string>
#include <vector>

namespace {

struct Meta {
    std::vector<std::string> k, v;
    std::vector<const char*> kp, vp;
    RadModelMeta m{};
    Meta& set(const char* key, const char* val) {
        for (size_t i = 0; i < k.size(); ++i)
            if (k[i] == key) { v[i] = val; return *this; }
        k.emplace_back(key);
        v.emplace_back(val);
        return *this;
    }
    Meta& drop(const char* key) {
        for (size_t i = 0; i < k.size(); ++i)
            if (k[i] == key) { k.erase(k.begin() + i); v.erase(v.begin() + i); break; }
        return *this;
    }
    const RadModelMeta* get() {
        kp.clear(); vp.clear();
        for (size_t i = 0; i < k.size(); ++i) { kp.push_back(k[i].c_str()); vp.push_back(v[i].c_str()); }
        m = RadModelMeta{};
        m.arch_id = "mistral3";
        m.n_kv = (int)kp.size(); m.kv_key = kp.data(); m.kv_val = vp.data();
        return &m;
    }
};

/* What the mmproj sidecar adds for Medium 3.5 (no text_config, no is_causal). */
Meta medium() {
    Meta mt;
    mt.set("model_type", "mistral3")
        .set("image_token_index", "10")
        .set("spatial_merge_size", "2")
        .set("vision_config.model_type", "pixtral")
        .set("vision_config.patch_size", "14")
        .set("vision_config.image_size", "1540")
        .set("processor.image_token", "[IMG]")
        .set("processor.image_break_token", "[IMG_BREAK]")
        .set("processor.image_end_token", "[IMG_END]")
        .set("processor.image_processor.do_convert_rgb", "1")
        .set("processor.image_processor.do_normalize", "1")
        .set("processor.image_processor.do_rescale", "1")
        .set("processor.image_processor.do_resize", "1")
        .set("processor.image_processor.resample", "3")
        .set("processor.image_processor.rescale_factor", "0.0039215686274509803")
        .set("processor.image_processor.size.longest_edge", "1540")
        .set("processor.image_processor.image_mean", "0.48145466 0.4578275 0.40821073")
        .set("processor.image_processor.image_std", "0.26862954 0.26130258 0.27577711");
    return mt;
}

/* Ministral 3 3B's own config: a ministral3 text_config, causal (is_causal absent). */
Meta ministral() {
    Meta mt = medium();
    mt.set("text_config.model_type", "ministral3").set("architectures", "Mistral3ForConditionalGeneration");
    return mt;
}

int token_id(const std::string& s) {
    return s == "[IMG]" ? 10 : s == "[IMG_BREAK]" ? 12 : s == "[IMG_END]" ? 13 : -1;
}

}  // namespace

TEST(mistral3_vision_processor_takes_the_causal_decoders) {
    for (int which = 0; which < 2; ++which) {
        Meta mt = which ? medium() : ministral();
        rad::mm::VisionConfig cfg;
        std::string why;
        CHECK_EQ(cfg.from_meta(*mt.get(), &why), RAD_OK);
        CHECK(cfg.family == rad::mm::Family::Pixtral);
        CHECK_EQ(cfg.pixtral_longest_edge, 1540);
        CHECK_EQ(cfg.tok_image, 10);
    }
    /* Another text model under a pixtral tower is not this processor's. */
    Meta other = ministral();
    other.set("text_config.model_type", "llama");
    rad::mm::VisionConfig cfg;
    std::string why;
    (void)cfg.from_meta(*other.get(), &why);
    CHECK(cfg.family != rad::mm::Family::Pixtral);
    /* A longest edge the merged grid does not tile is refused. */
    Meta bad = medium();
    bad.set("processor.image_processor.size.longest_edge", "1500");
    rad::mm::VisionConfig c2;
    CHECK(c2.from_meta(*bad.get(), &why) < 0);
}

TEST(mistral3_vision_picture_rows_breaks_and_end) {
    Meta mt = medium();
    rad::mm::VisionConfig cfg;
    std::string why;
    REQUIRE(cfg.from_meta(*mt.get(), &why) == RAD_OK);
    cfg.max_patches = 16384;
    rad::mm::Processor p;
    REQUIRE(p.init(cfg, {}, token_id) == RAD_OK);
    /* 84 x 56 px (w x h): 6 x 4 patches, 3 x 2 merged rows. */
    rad::mm::Frame f;
    f.w = 84;
    f.h = 56;
    f.rgb.assign((size_t)f.w * f.h * 3, 128);
    std::shared_ptr<rad::mm::Item> it;
    REQUIRE(p.image_from(f, &it, &why) == RAD_OK);
    CHECK_EQ(it->grid_h, 4);
    CHECK_EQ(it->grid_w, 6);
    CHECK_EQ(it->n_patch, 24);
    const std::vector<int32_t> want = { 10, 10, 10, 12, 10, 10, 10, 13 };
    CHECK(it->expand == want);
    CHECK_EQ((int)it->row_tokens.size(), 6);
    /* 3080 x 1540 px: the longest edge capped at 1540 (HF's) by a ratio of exactly 2, 1540 x 770,
     * then whole 28 px cells: 1540 x 784, 110 x 56 patches, 55 x 28 merged rows (1540 rows, 27
     * breaks, 1 end). */
    rad::mm::Frame big;
    big.w = 3080;
    big.h = 1540;
    big.rgb.assign((size_t)big.w * big.h * 3, 200);
    REQUIRE(p.image_from(big, &it, &why) == RAD_OK);
    CHECK_EQ(it->grid_w, 110);
    CHECK_EQ(it->grid_h, 56);
    CHECK_EQ((int)it->row_tokens.size(), 1540);
    CHECK_EQ((int)it->expand.size(), 1540 + 28);
}

RAD_TEST_MAIN()
