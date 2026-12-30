// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* nemotron35_embed_ktq_claim_test.cpp -- verify ABI 53 claim exports for nemotron35_embed_ktq.so. */
#include <rad_abi.h>
#include <rad_builder.h>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace {

int FAILS = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++FAILS;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

struct MetaPack {
    RadModelMeta m{};
    std::vector<std::string> keys, vals;
    std::vector<const char*> kp, vp;

    void kv(const std::string& k, const std::string& v) {
        keys.push_back(k);
        vals.push_back(v);
    }

    const RadModelMeta* build() {
        kp.clear();
        vp.clear();
        for (size_t i = 0; i < keys.size(); ++i) {
            kp.push_back(keys[i].c_str());
            vp.push_back(vals[i].c_str());
        }
        m.n_kv = (int)keys.size();
        m.kv_key = kp.data();
        m.kv_val = vp.data();
        return &m;
    }
};

void check_probe(void* h) {
    using ProbeFn = int (*)(const RadModelMeta*, RadArchProbe*);
    const auto probe_fn = reinterpret_cast<ProbeFn>(dlsym(h, "rad_arch_probe"));
    check(probe_fn != nullptr, "rad_arch_probe");
    if (!probe_fn) return;

    MetaPack text_meta;
    text_meta.m.arch_id = "mistral3";
    text_meta.m.quant = "ktq";
    text_meta.build();

    RadArchProbe p_null{};
    check(probe_fn(nullptr, &p_null) == RAD_E_INVAL, "rad_arch_probe(nullptr, out) == RAD_E_INVAL");
    check(probe_fn(&text_meta.m, nullptr) == RAD_E_INVAL, "rad_arch_probe(meta, nullptr) == RAD_E_INVAL");

    RadArchProbe p_text{};
    check(probe_fn(&text_meta.m, &p_text) == RAD_OK && p_text.shape_probe_ok == 0 &&
          p_text.chain_pays == RAD_CHAIN_ALWAYS && p_text.enc_merge == 0,
          "rad_arch_probe text-only fields");

    MetaPack vis_meta;
    vis_meta.m.arch_id = "mistral3";
    vis_meta.m.quant = "ktq";
    vis_meta.kv("vision_config.model_type", "pixtral");
    vis_meta.kv("spatial_merge_size", "2");
    vis_meta.build();

    RadArchProbe p_vis{};
    check(probe_fn(&vis_meta.m, &p_vis) == RAD_OK && p_vis.shape_probe_ok == 0 &&
          p_vis.chain_pays == RAD_CHAIN_ALWAYS && p_vis.enc_merge == 4,
          "rad_arch_probe Pixtral vision fields");

    MetaPack bad_merge;
    bad_merge.m.arch_id = "mistral3";
    bad_merge.m.quant = "ktq";
    bad_merge.kv("vision_config.model_type", "pixtral");
    bad_merge.kv("spatial_merge_size", "4");
    bad_merge.build();

    RadArchProbe p_bad{};
    check(probe_fn(&bad_merge.m, &p_bad) == RAD_E_UNSUPPORTED,
          "rad_arch_probe rejects unsupported spatial_merge_size");
}

void claims(const std::string& so) {
    void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "%s: %s\n", so.c_str(), dlerror());
        std::exit(2);
    }
    const auto ver_fn = reinterpret_cast<uint32_t (*)()>(dlsym(h, "rad_plugin_abi_version"));
    const auto claims_fn = reinterpret_cast<const RadArchClaim* (*)(int*)>(dlsym(h, "rad_arch_claims"));
    const auto mi_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_arch_multi_instance"));
    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == RAD_ABI_VERSION");
    check(claims_fn != nullptr, "rad_arch_claims");
    if (claims_fn) {
        int n = 0;
        const RadArchClaim* cl = claims_fn(&n);
        check(cl != nullptr && n == 2, "rad_arch_claims count == 2 (ktq + legacy exl3)");
        if (cl && n == 2) {
            check(cl[0].arch_id && std::string(cl[0].arch_id) == "mistral3" &&
                  cl[0].quant && std::string(cl[0].quant) == "ktq" &&
                  (cl[0].flags & RAD_ARCH_CLAIM_NO_IMPORTS) != 0,
                  "claim[0] == (mistral3, ktq, NO_IMPORTS)");
            check(cl[1].arch_id && std::string(cl[1].arch_id) == "mistral3" &&
                  cl[1].quant && std::string(cl[1].quant) == "exl3" &&
                  (cl[1].flags & RAD_ARCH_CLAIM_NO_IMPORTS) != 0,
                  "claim[1] == (mistral3, exl3, NO_IMPORTS)");
        }
    }
    check(mi_fn != nullptr && mi_fn() == 1, "rad_arch_multi_instance == 1");
    check(dlsym(h, "rad_plugin_info") != nullptr, "rad_plugin_info");
    check(dlsym(h, "rad_arch_declare") != nullptr, "rad_arch_declare");
    check(dlsym(h, "rad_arch_step") != nullptr, "rad_arch_step");
    const auto opt_cnt_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_plugin_option_count"));
    const auto opt_at_fn = reinterpret_cast<const RadOptionSpec* (*)(int)>(
        dlsym(h, "rad_plugin_option_at"));
    check(opt_cnt_fn != nullptr && opt_at_fn != nullptr, "rad_plugin_option_{count,at} present");
    if (opt_cnt_fn && opt_at_fn) {
        check(opt_cnt_fn() == 1, "rad_plugin_option_count == 1");
        const RadOptionSpec* o0 = opt_at_fn(0);
        check(o0 != nullptr && o0->key && std::string(o0->key) == "ffn-chunk" &&
              o0->type == RAD_OPT_INT && o0->deflt && std::string(o0->deflt) == "8192",
              "option 0 == (ffn-chunk, RAD_OPT_INT, 8192)");
        check(opt_at_fn(-1) == nullptr && opt_at_fn(1) == nullptr,
              "rad_plugin_option_at out-of-range == nullptr");
    }
    check_probe(h);
    dlclose(h);
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s nemotron35_embed_ktq.so\n", argv[0]);
        return 2;
    }
    claims(argv[1]);
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
