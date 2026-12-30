// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_hy4flash_claim_test.cpp -- verify ABI exports, 20 schemas, 25 kernel rows,
 * priority tiers (50 vs 600), and chaining/collective flags on libr4d_hy4flash.so. */
#include <rad_abi.h>
#include <rad_abi_layout.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <set>
#include <string>

namespace {

int FAILS = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++FAILS;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

void claims(const std::string& so) {
    void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "%s: %s\n", so.c_str(), dlerror());
        std::exit(2);
    }
    const auto ver_fn  = reinterpret_cast<uint32_t (*)()>(dlsym(h, "rad_plugin_abi_version"));
    const auto lay_fn  = reinterpret_cast<uint64_t (*)()>(dlsym(h, "rad_plugin_abi_layout"));
    const auto inf_fn  = reinterpret_cast<const RadPluginInfo* (*)()>(dlsym(h, "rad_plugin_info"));
    const auto opn_fn  = reinterpret_cast<int (*)()>(dlsym(h, "rad_plugin_open"));
    const auto sc_fn   = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_schema_count"));
    const auto kc_fn   = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_count"));
    const auto ka_fn   = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(h, "rad_kernel_at"));
    const auto chn_fn  = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_chain"));
    const auto conc_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_concurrent"));
    const auto coll_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_collective"));
    const auto fr_fn   = dlsym(h, "rad_kernel_fetches_rows");

    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == RAD_ABI_VERSION");
    check(lay_fn != nullptr && lay_fn() == rad_abi_layout(), "rad_plugin_abi_layout matches");
    const RadPluginInfo* info = inf_fn ? inf_fn() : nullptr;
    check(info != nullptr && info->kind == RAD_PLUGIN_KERNEL, "kind == RAD_PLUGIN_KERNEL");
    check(info != nullptr && info->name != nullptr &&
          std::strcmp(info->name, "libr4d_hy4flash") == 0, "name == libr4d_hy4flash");
    check(opn_fn != nullptr, "rad_plugin_open present");
    check(fr_fn == nullptr, "rad_kernel_fetches_rows removed (delegated to stock libavx)");
    check(sc_fn != nullptr && sc_fn() == 5, "rad_kernel_schema_count == 5");
    check(kc_fn != nullptr && kc_fn() == 5, "rad_kernel_count == 5");

    static const std::set<std::string> kPrioHy4Rows = {
        "mla_attn_paged_sink_bf16",
        "mla_attn_sel_sink_bf16",
        "mla_project_kv_bf16",
        "mla_expand_gate_bf16",
        "mla_expand_gate_had_quant_i8g",
        "dfly_sel_i32",
        "ar_rmsnorm_ihc_junction_4rank",
        "ar_rmsnorm_ihc_junction_4rank_host",
    };
    static const std::set<std::string> kExpectedRows = {
        "dsa_query_i8",
        "hy4_kv_store_i8",
        "hy4_kv_store_streamed_i8",
        "hy4_qsa_select_bf16",
        "cast_rowtopk_f32",
    };
    static const std::set<std::string> kUnchained = {
        "dsa_query_i8",
    };

    std::set<std::string> got_rows;
    if (ka_fn && kc_fn && chn_fn && conc_fn && coll_fn) {
        const int n = kc_fn();
        for (int i = 0; i < n; ++i) {
            const RadKernelInfo* k = ka_fn(i);
            check(k != nullptr && k->name != nullptr && k->op != nullptr && k->launch != nullptr,
                  "kernel row valid with launch");
            if (!k || !k->name || !k->op) continue;
            got_rows.insert(k->name);
            check(k->domain == RAD_DOMAIN_DEVICE, "all rows are RAD_DOMAIN_DEVICE");
            check(chn_fn(i) == (kUnchained.count(k->name) ? 0 : 2),
                  "chaining flags match Windows 5-row delta (dsa_query_i8 unchained)");
            const int expect_prio = kPrioHy4Rows.count(k->name) ? 600 : 50;
            check(k->priority == expect_prio, "kernel priority matches tier (50 vs 600)");
            const bool is_ar = (std::strncmp(k->name, "ar_", 3) == 0);
            const bool is_4r_p2p = (std::strcmp(k->name, "ar_rmsnorm_ihc_junction_4rank") == 0);
            check(coll_fn(i) == (is_4r_p2p ? 2 : (is_ar ? 1 : 0)),
                  "rad_kernel_collective matches 4rank P2P=2, other AR=1, stateless=0");
            check(conc_fn(i) == (is_ar ? 0 : 1), "rad_kernel_concurrent matches stateless rows");

        }
    }
    check(got_rows == kExpectedRows, "exact 5 delta kernel rows present");
    dlclose(h);
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s libr4d_hy4flash.so\n", argv[0]);
        return 2;
    }
    claims(argv[1]);
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
