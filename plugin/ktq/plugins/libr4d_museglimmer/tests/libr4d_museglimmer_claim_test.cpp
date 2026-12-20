// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_museglimmer_claim_test.cpp -- host ABI, schema, chain, collective, shape, and KFD
 * topology checks for libr4d_museglimmer.so (no GPU required). */
#undef NDEBUG

#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif
#ifdef _WIN32
/* Brilliance: the Windows loader in place of dlfcn (as libr4d_nemochonk's Windows tests use). */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define RTLD_NOW 0
#define RTLD_LOCAL 0
static void* dlopen(const char* p, int) { return (void*)LoadLibraryA(p); }
static void* dlsym(void* h, const char* s) { return (void*)GetProcAddress((HMODULE)h, s); }
static int dlclose(void* h) { return FreeLibrary((HMODULE)h) ? 0 : 1; }
static const char* dlerror(void) { return "LoadLibraryA failed"; }
#else
#include <dlfcn.h>
#endif

namespace {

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

template <typename Fn>
Fn load_sym(void* dl, const char* name) {
    void* p = dlsym(dl, name);
    assert(p != nullptr);
    return reinterpret_cast<Fn>(p);
}

#ifndef _WIN32
void write_prop(const std::string& dir, const char* content) {
    assert(mkdir(dir.c_str(), 0755) == 0);
    std::string p = dir + "/properties";
    FILE* f = std::fopen(p.c_str(), "w");
    assert(f != nullptr);
    std::fputs(content, f);
    std::fclose(f);
}

void test_kfd_topology(int (*check_fn)(const char*)) {
    char tmpl[] = "/tmp/muse_kfd_XXXXXX";
    char* base = mkdtemp(tmpl);
    assert(base != nullptr);
    std::string root(base);

    /* Empty topology (host-only machine): allow load. */
    assert(check_fn(root.c_str()) == RAD_OK);

    /* Non-gfx12 GPU node only: refuse. */
    std::string n0 = root + "/0";
    write_prop(n0, "cpu_cores_count 0\ngfx_target_version 110000\n");
    assert(check_fn(root.c_str()) == RAD_E_UNSUPPORTED);

    /* Adding a gfx12 node: allow load. */
    std::string n1 = root + "/1";
    write_prop(n1, "cpu_cores_count 0\ngfx_target_version 120100\n");
    assert(check_fn(root.c_str()) == RAD_OK);

    /* Cleanup temp files. */
    std::remove((n0 + "/properties").c_str());
    std::remove((n1 + "/properties").c_str());
    rmdir(n0.c_str());
    rmdir(n1.c_str());
    rmdir(root.c_str());
}

#else
/* Brilliance: Windows has no KFD sysfs; the check allows the load whatever root it is given. */
void test_kfd_topology(int (*check_fn)(const char*)) {
    assert(check_fn("") == RAD_OK);
    assert(check_fn("no-such-kfd-topology") == RAD_OK);
}
#endif

}  /* namespace */

int main(int argc, char** argv) {
    assert(argc >= 2);
    void* dl = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", argv[1], dlerror());
        return 1;
    }

    auto abi_ver    = load_sym<uint32_t (*)(void)>(dl, "rad_plugin_abi_version");
    auto info_fn    = load_sym<const RadPluginInfo* (*)(void)>(dl, "rad_plugin_info");
    auto sc_count   = load_sym<int (*)(void)>(dl, "rad_kernel_schema_count");
    auto sc_at      = load_sym<const RadOpSchema* (*)(int)>(dl, "rad_kernel_schema_at");
    auto k_count    = load_sym<int (*)(void)>(dl, "rad_kernel_count");
    auto k_at       = load_sym<const RadKernelInfo* (*)(int)>(dl, "rad_kernel_at");
    auto k_chain    = load_sym<int (*)(int)>(dl, "rad_kernel_chain");
    auto k_conc     = load_sym<int (*)(int)>(dl, "rad_kernel_concurrent");
    auto k_coll     = load_sym<int (*)(int)>(dl, "rad_kernel_collective");
    auto check_kfd  = load_sym<int (*)(const char*)>(dl, "r4d_museglimmer_check_kfd_topology");

    assert(abi_ver() == RAD_ABI_VERSION);
    const RadPluginInfo* pi = info_fn();
    assert(pi != nullptr);
    assert(pi->kind == RAD_PLUGIN_KERNEL);
    assert(std::strcmp(pi->name, "libr4d_museglimmer") == 0);

    const int ns = sc_count();
    const int nk = k_count();
    assert(ns == 6);
    assert(nk == 8);  /* 6 base + 2 _host twins */

    int n_coll = 0;
    std::map<std::string, const RadKernelInfo*> p2p_ar;
    std::map<std::string, const RadKernelInfo*> host_ar;
    for (int i = 0; i < ns; ++i) {
        const RadOpSchema* s = sc_at(i);
        assert(s != nullptr && s->op != nullptr && s->n_params > 0 && s->n_operands > 0);
    }
    for (int i = 0; i < nk; ++i) {
        const RadKernelInfo* k = k_at(i);
        assert(k != nullptr && k->name != nullptr && k->op != nullptr);
        assert(k->launch != nullptr && k->opd_shape != nullptr);
        assert(k_chain(i) == 2);
        const RadConstraint* p2p = find_constraint(k, RAD_FACT_P2P);
        const int coll = k_coll(i);
        if (coll) {
            ++n_coll;
            assert(k->init != nullptr && k->fini != nullptr);
            assert(k_conc(i) == 0);
            assert(p2p != nullptr && p2p->op == RAD_C_EQ);
            const bool is_host = ends_with(k->name, "_host");
            assert(p2p->ival == (is_host ? 0 : 1));
            if (is_host) host_ar[k->name] = k;
            else         p2p_ar[k->name] = k;
        } else {
            assert(k_conc(i) == 1);
            assert(p2p == nullptr);
        }
    }
    assert(n_coll == 4);
    assert(p2p_ar.size() == 2 && host_ar.size() == 2);
    for (const auto& kv : p2p_ar) {
        const auto it = host_ar.find(kv.first + "_host");
        assert(it != host_ar.end());
        const RadKernelInfo* pk = kv.second;
        const RadKernelInfo* hk = it->second;
        assert(std::strcmp(pk->op, hk->op) == 0);
        assert(pk->launch == hk->launch);
        assert(pk->fini == hk->fini);
        assert(pk->init != hk->init);
    }
    assert(k_at(-1) == nullptr && k_at(nk) == nullptr);

    /* Spot-check shape hooks. */
    {
        const RadKernelInfo* k = k_at(0);
        RadParam p[] = {
            RAD_INT("M", 16), RAD_INT("head_dim", 128), RAD_INT("n_head", 32),
            RAD_INT("n_head_kv", 2), RAD_INT("block_size", 16),
            RAD_F64("eps", 1e-5), RAD_F64("q_mult", 3.87),
            RAD_INT("rotary_dim", 128), RAD_STR("kv_dtype", "i8"),
        };
        RadOpdDesc d{};
        assert(k->opd_shape(p, 9, 0, &d) == RAD_OK && d.dtype == RAD_BF16 && d.shape[1] == 4096);
        assert(k->opd_shape(p, 9, 1, &d) == RAD_OK && d.dtype == RAD_BF16 && d.shape[1] == 256);
        assert(k->opd_shape(p, 9, 3, &d) == RAD_OK && d.dtype == RAD_I32 && d.shape[0] == 16);
        assert(k->opd_shape(p, 9, 5, &d) == RAD_OK && d.dtype == RAD_I8 && d.shape[3] == 260);
        /* NoPE layer: positions operand returns RAD_E_UNSUPPORTED (optional absent). */
        p[7] = RAD_INT("rotary_dim", 0);
        assert(k->opd_shape(p, 9, 3, &d) == RAD_E_UNSUPPORTED);
    }
    {
        const RadKernelInfo* k = k_at(5);
        RadParam p[] = {
            RAD_INT("world_size", 2), RAD_INT("M", 16), RAD_INT("n", 6656),
            RAD_F64("post_eps", 1e-8), RAD_F64("pre_eps", 1e-5), RAD_F64("wadd", 1.0),
            RAD_STR("dtype", "bf16"),
        };
        RadOpdDesc d{};
        assert(k->opd_shape(p, 7, 0, &d) == RAD_OK && d.shape[0] == 16 && d.shape[1] == 6656);
        assert(k->opd_shape(p, 7, 2, &d) == RAD_OK && d.rank == 1 && d.shape[0] == 6656);
        assert(k->opd_shape(p, 7, 4, &d) == RAD_OK && d.shape[0] == 16 && d.shape[1] == 6656);
    }

    test_kfd_topology(check_kfd);
    dlclose(dl);
    std::printf("PASS libr4d_museglimmer_claim_test (6 schemas, 8 chained kernels [6+2 host], 4 collectives)\n");
    return 0;
}
