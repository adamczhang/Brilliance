// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LoadLibraryA, no KFD sysfs, serialized init rows, 29 schemas).
/* libr4d_nemochonk_claim_test.cpp -- verify ABI 52 kernel plugin exports and KFD topology check. */
#include <rad_abi.h>
#include <rad_abi_layout.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#ifdef _WIN32
/* Brilliance: the Windows loader in place of dlfcn. */
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define RTLD_NOW 0
#define RTLD_LOCAL 0
static void* dlopen(const char* p, int) { return (void*)LoadLibraryA(p); }
static void* dlsym(void* h, const char* s) { return (void*)GetProcAddress((HMODULE)h, s); }
static int dlclose(void* h) { return FreeLibrary((HMODULE)h) ? 0 : 1; }
static const char* dlerror(void) { return "LoadLibraryA failed"; }
#else
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

int g_fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

const RadConstraint* find_constraint(const RadKernelInfo* k, const char* key) {
    if (!k || !k->constraints) return nullptr;
    for (int i = 0; i < k->n_constraints; ++i) {
        if (k->constraints[i].key && std::strcmp(k->constraints[i].key, key) == 0)
            return &k->constraints[i];
    }
    return nullptr;
}

bool ends_with(const char* s, const char* suffix) {
    if (!s || !suffix) return false;
    const size_t ns = std::strlen(s), nf = std::strlen(suffix);
    return ns >= nf && std::strcmp(s + ns - nf, suffix) == 0;
}

#ifndef _WIN32
void write_props(const std::string& dir, const char* node, const char* text) {
    const std::string nd = dir + "/" + node;
    mkdir(nd.c_str(), 0700);
    const std::string fp = nd + "/properties";
    FILE* f = std::fopen(fp.c_str(), "w");
    if (f) {
        std::fputs(text, f);
        std::fclose(f);
    }
}

void cleanup_dir(const std::string& dir, const char* node) {
    std::string fp = dir + "/" + node + "/properties";
    std::string nd = dir + "/" + node;
    unlink(fp.c_str());
    rmdir(nd.c_str());
    rmdir(dir.c_str());
}
#endif

void test_claims(const std::string& so) {
    void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "%s: %s\n", so.c_str(), dlerror());
        std::exit(2);
    }
    const auto ver_fn  = reinterpret_cast<uint32_t (*)()>(dlsym(h, "rad_plugin_abi_version"));
    const auto lay_fn  = reinterpret_cast<uint64_t (*)()>(dlsym(h, "rad_plugin_abi_layout"));
    const auto inf_fn  = reinterpret_cast<const RadPluginInfo* (*)()>(dlsym(h, "rad_plugin_info"));
    const auto opn_fn  = reinterpret_cast<int (*)()>(dlsym(h, "rad_plugin_open"));
    const auto kfd_fn  = reinterpret_cast<int (*)(const char*)>(dlsym(h, "r4d_nemochonk_check_kfd_topology"));
    const auto sc_fn   = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_schema_count"));
    const auto sa_fn   = reinterpret_cast<const RadOpSchema* (*)(int)>(dlsym(h, "rad_kernel_schema_at"));
    const auto kc_fn   = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_count"));
    const auto ka_fn   = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(h, "rad_kernel_at"));
    const auto chn_fn  = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_chain"));
    const auto conc_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_concurrent"));
    const auto coll_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_collective"));

    check(ver_fn && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == RAD_ABI_VERSION");
    check(lay_fn && lay_fn() == rad_abi_layout(), "rad_plugin_abi_layout matches");
    const RadPluginInfo* info = inf_fn ? inf_fn() : nullptr;
    check(info && info->kind == RAD_PLUGIN_KERNEL, "kind == RAD_PLUGIN_KERNEL");
    check(info && info->name && std::strcmp(info->name, "libr4d_nemochonk") == 0,
          "name == libr4d_nemochonk");
    check(opn_fn != nullptr, "rad_plugin_open present");
    /* Brilliance: 29, upstream's 28 plus mtp_couple_propose, which upstream's libr4d declares. */
    check(sc_fn && sc_fn() == 29, "rad_kernel_schema_count == 29");
    check(kc_fn && kc_fn() == 65, "rad_kernel_count == 65 (50 base + 15 host twins)");

    if (sc_fn && sa_fn) {
        for (int i = 0; i < sc_fn(); ++i) {
            const RadOpSchema* s = sa_fn(i);
            check(s && s->op && s->n_params > 0 && s->n_operands > 0, "schema valid");
        }
        check(sa_fn(-1) == nullptr && sa_fn(sc_fn()) == nullptr, "schema out-of-range nullptr");
    }

    if (kc_fn && ka_fn && chn_fn && conc_fn && coll_fn) {
        std::map<std::string, const RadKernelInfo*> p2p_ar;
        std::map<std::string, const RadKernelInfo*> host_ar;
        int n_coll = 0;
        int n_chained = 0;
        for (int i = 0; i < kc_fn(); ++i) {
            const RadKernelInfo* k = ka_fn(i);
            check(k && k->name && k->op && k->launch && k->shape, "kernel info complete");
            const int expect_chain = (i >= 4) ? 2 : 0;
            check(chn_fn(i) == expect_chain, "rad_kernel_chain contract matches");
            if (chn_fn(i) == 2) ++n_chained;
            const bool is_base_coll = (i == 13 || (i >= 18 && i <= 23) || (i >= 35 && i <= 42));
            const bool is_twin_coll = (i >= 50 && i < 65);
            const int expect_coll = (is_base_coll || is_twin_coll) ? 1 : 0;
            check(coll_fn(i) == expect_coll, "rad_kernel_collective contract matches");
            /* Brilliance: every row with an init (the collectives and the router) is serialized. */
            check(conc_fn(i) == ((expect_coll || (k && k->init)) ? 0 : 1),
                  "rad_kernel_concurrent contract matches");
            const RadConstraint* p2p = find_constraint(k, RAD_FACT_P2P);
            if (expect_coll) {
                ++n_coll;
                check(k && k->init != nullptr && k->fini != nullptr, "AR init/fini present");
                check(p2p != nullptr && p2p->op == RAD_C_EQ, "AR RAD_FACT_P2P constraint present");
                const bool is_host = ends_with(k->name, "_host");
                check(is_host == is_twin_coll, "AR _host suffix matches twin range");
                if (p2p) check(p2p->ival == (is_host ? 0 : 1), "AR RAD_FACT_P2P value matches");
                if (is_host) host_ar[k->name] = k;
                else         p2p_ar[k->name] = k;
            } else {
                check(p2p == nullptr, "non-AR kernel omits RAD_FACT_P2P");
            }
        }
        check(n_chained == 61, "61 chained kernels");
        check(n_coll == 30, "30 collective kernels (15 P2P + 15 host twins)");
        check(p2p_ar.size() == 15 && host_ar.size() == 15, "15 P2P and 15 host twins");
        for (const auto& kv : p2p_ar) {
            const std::string hname = kv.first + "_host";
            const auto it = host_ar.find(hname);
            check(it != host_ar.end(), "matching _host twin exists");
            if (it == host_ar.end()) continue;
            const RadKernelInfo* pk = kv.second;
            const RadKernelInfo* hk = it->second;
            check(std::strcmp(pk->op, hk->op) == 0, "twin op matches");
            check(pk->launch == hk->launch, "twin launch matches");
            check(pk->fini == hk->fini, "twin fini matches");
            check(pk->init != hk->init, "twin init differs from P2P init");
        }
        check(ka_fn(-1) == nullptr && ka_fn(kc_fn()) == nullptr, "kernel out-of-range nullptr");
    }

#ifdef _WIN32
    /* Brilliance: Windows has no KFD sysfs; the check allows the load whatever root it is given. */
    check(kfd_fn != nullptr, "KFD check present");
    if (kfd_fn) {
        check(kfd_fn("") == RAD_OK, "empty root allows the load");
        check(kfd_fn("no-such-kfd-topology") == RAD_OK, "Windows allows the load");
    }
#else
    if (kfd_fn) {
        char tmpl1[] = "/tmp/r4d_nemo_kfd_ok_XXXXXX";
        char* d1 = mkdtemp(tmpl1);
        check(d1 != nullptr, "mkdtemp ok");
        if (d1) {
            write_props(d1, "1", "gfx_target_version 120001\n");
            check(kfd_fn(d1) == RAD_OK, "gfx1201 topology accepted");
            cleanup_dir(d1, "1");
        }
        char tmpl2[] = "/tmp/r4d_nemo_kfd_no_XXXXXX";
        char* d2 = mkdtemp(tmpl2);
        check(d2 != nullptr, "mkdtemp no");
        if (d2) {
            write_props(d2, "1", "gfx_target_version 110000\n");
            check(kfd_fn(d2) == RAD_E_UNSUPPORTED, "gfx1100 topology refused");
            cleanup_dir(d2, "1");
        }
    }
#endif

    dlclose(h);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s /path/to/libr4d_nemochonk.so\n", argv[0]);
        return 2;
    }
    test_claims(argv[1]);
    if (g_fails) {
        std::fprintf(stderr, "libr4d_nemochonk_claim_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("libr4d_nemochonk_claim_test: PASS (29 schemas, 65 kernels [50+15 host], ABI %u)\n",
                RAD_ABI_VERSION);
    return 0;
}
