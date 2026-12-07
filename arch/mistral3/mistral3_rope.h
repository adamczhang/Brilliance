/* mistral3_rope.h -- the rotary of the Mistral 3 decoders (Ministral 3, Mistral Medium 3.5), read
 * into Geom::yarn the way transformers and llama.cpp compute it. Pure: tests/mistral3_rope_test.cpp
 * checks it against the reference spot values without weights.
 *
 * Two sources, one result:
 *
 *   config.json (transformers 5, `text_config.rope_parameters`): YaRN with `mscale` and
 *     `mscale_all_dim`. transformers takes get_mscale(f, mscale) / get_mscale(f, mscale_all_dim)
 *     when BOTH are truthy, else get_mscale(f) = 1 + 0.1 ln f, unless `attention_factor` is
 *     given. The shared reader (yarn_from) refuses mscale keys by design, so this file rewrites
 *     them into `attention_factor` on a private view of the metadata, as nemotron35_embed does.
 *     Ministral 3 (mscale 1, mscale_all_dim 1) gets 1.0; Medium 3.5 after commit c4be198
 *     (mscale_all_dim 0) gets 1.4158883; before it (mscale_all_dim 1), 1.0.
 *
 *   GGUF (`mistral3.rope.scaling.*`, rewritten by the core's reader as `rope_scaling.*`): the
 *     core writes `attention_factor = get_mscale(f, 1) / get_mscale(f, m)` from
 *     `yarn_log_multiplier` m (core/format/checkpoint.cpp), which is llama.cpp's
 *     get_yarn_attn_factor: 1.4158883 for m = 0 (the fixed file), 1.0 for m = 1.
 *
 * The magnitude multiplies cos and sin (the `rope` op's yarn_magnitude), so every QK logit is
 * scaled by its square, as in both references.
 *
 * Llama 4's attention temperature: query row p is multiplied after the rotary by
 * 1 + beta ln(1 + floor(p / original)) (transformers' llama_4_scaling_beta over
 * original_max_position_embeddings; GGUF's `mistral3.attention.temperature_scale` over the YaRN
 * original context). Beta 0 skips it (Medium 3.5); Ministral 3 uses 0.1 over 16384.
 *
 * RADIANCE_MISTRAL3_ROPE_TEST (validation only, refused unless set explicitly): `medium` or
 * `medium_prefix` replaces a config.json checkpoint's rotary with Medium 3.5's (factor 64, original
 * 4096, beta 4/1, llama-4 beta 0; mscale_all_dim 0 or 1), so the small Ministral weights exercise
 * Medium's path against transformers run with the same override (artifacts' golden_3b.py). */
#pragma once

#include <arch/rad_arch.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace mistral3 {

using rad::arch::Geom;

struct Rope {
    double  beta4 = 0.0;      /* llama-4 temperature beta; 0 = off */
    int64_t orig4 = 0;        /* its divisor */
    const char* test = "";   /* RADIANCE_MISTRAL3_ROPE_TEST in effect, "" when none */
};

/* get_mscale(scale, m) as transformers and llama.cpp define it. */
inline double get_mscale(double scale, double m) {
    return scale <= 1.0 ? 1.0 : 0.1 * m * std::log(scale) + 1.0;
}

/* transformers' attention factor for YaRN with mscale keys (num = mscale, den = mscale_all_dim;
 * NaN = absent). */
inline double hf_attention_factor(double factor, double num, double den) {
    const bool n = std::isfinite(num) && num != 0.0, d = std::isfinite(den) && den != 0.0;
    return n && d ? get_mscale(factor, num) / get_mscale(factor, den) : get_mscale(factor, 1.0);
}

/* Reads the rotary of a Mistral 3 checkpoint into g.yarn / g.rope_scale and the llama-4 scale
 * into `out`. `gguf`: the metadata came from a GGUF (rope_scaling.* keys). `test`: the validation
 * override, "" for none. */
inline int read_rope(Geom& g, const RadModelMeta* meta, bool gguf, const char* test, Rope* out) {
    *out = Rope{};
    if (gguf) {
        /* The core's reader has already put llama.cpp's attention factor in
         * rope_scaling.attention_factor (or left the default 1 + 0.1 ln f, which is m = 0). */
        if (test && *test) return RAD_E_UNSUPPORTED;
        RAD_ARCH_TRY(rad::arch::yarn_from(g, meta, "", g.head_dim));
        const double t = rad_meta_getf(meta, "mistral3.attention.temperature_scale", 0.0);
        if (!std::isfinite(t) || t < 0) return RAD_E_INVAL;
        if (t > 0) {
            out->beta4 = t;
            out->orig4 = rad_meta_geti(meta, "rope_scaling.original_max_position_embeddings", 0);
            if (out->orig4 <= 0) return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    static const char* const pre = "text_config.rope_parameters.";
    std::vector<std::string> keys, vals;
    for (int i = 0; i < meta->n_kv; ++i) {
        keys.emplace_back(meta->kv_key[i]);
        vals.emplace_back(meta->kv_val[i]);
    }
    auto find = [&](const std::string& k) -> int {
        for (size_t i = 0; i < keys.size(); ++i)
            if (keys[i] == k) return (int)i;
        return -1;
    };
    auto set = [&](const char* k, const std::string& v) {
        const std::string key = std::string(pre) + k;
        const int i = find(key);
        if (i >= 0) vals[(size_t)i] = v;
        else { keys.push_back(key); vals.push_back(v); }
    };
    auto get = [&](const char* k, double fallback) {
        const int i = find(std::string(pre) + k);
        if (i < 0) return fallback;
        char* end = nullptr;
        const double v = std::strtod(vals[(size_t)i].c_str(), &end);
        return end == vals[(size_t)i].c_str() ? (double)NAN : v;
    };

    if (test && *test) {
        const bool prefix = !std::strcmp(test, "medium_prefix");
        if (!prefix && std::strcmp(test, "medium")) return RAD_E_INVAL;
        set("rope_type", "yarn");
        set("type", "yarn");
        set("factor", "64");
        set("original_max_position_embeddings", "4096");
        set("beta_fast", "4");
        set("beta_slow", "1");
        set("mscale", "1");
        set("mscale_all_dim", prefix ? "1" : "0");
        set("llama_4_scaling_beta", "0");
        out->test = prefix ? "medium_prefix" : "medium";
    }

    const int ti = find(std::string(pre) + "rope_type") >= 0 ? find(std::string(pre) + "rope_type")
                                                               : find(std::string(pre) + "type");
    const bool yarn = ti >= 0 && vals[(size_t)ti] == "yarn";
    if (yarn && find(std::string(pre) + "attention_factor") < 0) {
        const double factor = get("factor", 0.0);
        const double af = hf_attention_factor(factor, get("mscale", NAN), get("mscale_all_dim", NAN));
        if (!std::isfinite(af) || af <= 0) return RAD_E_INVAL;
        char text[48];
        std::snprintf(text, sizeof text, "%.17g", af);
        set("attention_factor", text);
    }
    /* The view the shared reader takes: the same keys without the mscale pair. */
    std::vector<const char*> vk, vv;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (keys[i] == std::string(pre) + "mscale" || keys[i] == std::string(pre) + "mscale_all_dim")
            continue;
        vk.push_back(keys[i].c_str());
        vv.push_back(vals[i].c_str());
    }
    RadModelMeta view = *meta;
    view.n_kv = (int)vk.size();
    view.kv_key = vk.data();
    view.kv_val = vv.data();
    RAD_ARCH_TRY(rad::arch::yarn_from(g, &view, "", g.head_dim));

    const double beta = get("llama_4_scaling_beta", 0.0);
    if (!std::isfinite(beta) || beta < 0) return RAD_E_INVAL;
    if (beta > 0) {
        out->beta4 = beta;
        out->orig4 = (int64_t)get("original_max_position_embeddings", 0.0);
        if (out->orig4 <= 0) return RAD_E_INVAL;
    }
    return RAD_OK;
}

/* The llama-4 query multiplier at position p (for tests and notes). */
inline double llama4_scale(double beta, int64_t orig, int64_t p) {
    return beta > 0 && orig > 0 ? 1.0 + beta * std::log(1.0 + std::floor((double)p / (double)orig))
                                : 1.0;
}

}  // namespace mistral3
