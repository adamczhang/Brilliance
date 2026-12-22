// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LoadLibrary in place of dlopen).
/* libr4d_bailing_claim_test.cpp -- verify ABI 52 kernel plugin exports for libr4d_bailing.so via dlopen. */
#include <rad_abi.h>
#include <rad_abi_layout.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
/* Brilliance: the Windows loader in place of dlfcn (as libr4d_museglimmer's Windows tests use). */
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
#endif
#include <string>

namespace {

int g_fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

void claims(const std::string& so) {
    void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "%s: %s\n", so.c_str(), dlerror());
        std::exit(2);
    }
    const auto ver_fn = reinterpret_cast<uint32_t (*)()>(dlsym(h, "rad_plugin_abi_version"));
    const auto lay_fn = reinterpret_cast<uint64_t (*)()>(dlsym(h, "rad_plugin_abi_layout"));
    const auto inf_fn = reinterpret_cast<const RadPluginInfo* (*)()>(dlsym(h, "rad_plugin_info"));
    const auto opn_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_plugin_open"));
    const auto sc_fn  = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_schema_count"));
    const auto sa_fn  = reinterpret_cast<const RadOpSchema* (*)(int)>(dlsym(h, "rad_kernel_schema_at"));
    const auto kc_fn  = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_count"));
    const auto ka_fn  = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(h, "rad_kernel_at"));
    const auto con_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_concurrent"));
    const auto chn_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_chain"));
    const auto col_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_collective"));

    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == RAD_ABI_VERSION");
    check(lay_fn != nullptr && lay_fn() == rad_abi_layout(), "rad_plugin_abi_layout matches host");

    const RadPluginInfo* info = inf_fn ? inf_fn() : nullptr;
    check(info != nullptr && info->kind == RAD_PLUGIN_KERNEL, "rad_plugin_info kind == RAD_PLUGIN_KERNEL");
    check(info != nullptr && info->name != nullptr &&
              std::strcmp(info->name, "libr4d_bailing") == 0,
          "rad_plugin_info name == libr4d_bailing");
    check(opn_fn != nullptr, "rad_plugin_open present");
    if (opn_fn) {
        const int rc = opn_fn();
        check(rc == RAD_OK || rc == RAD_E_UNSUPPORTED,
              "rad_plugin_open returns RAD_OK or RAD_E_UNSUPPORTED");
    }

    check(sc_fn != nullptr && sc_fn() == 2, "rad_kernel_schema_count == 2");
    check(sa_fn != nullptr && sa_fn(0) != nullptr && sa_fn(1) != nullptr && sa_fn(2) == nullptr,
          "rad_kernel_schema_at bounds");

    check(kc_fn != nullptr && kc_fn() == 2, "rad_kernel_count == 2");
    if (ka_fn && kc_fn && kc_fn() == 2) {
        const RadKernelInfo* k0 = ka_fn(0);
        check(k0 != nullptr && k0->name != nullptr &&
                  std::strcmp(k0->name, "router_sigmoid_group_topk_scatter_f32") == 0 &&
                  std::strcmp(k0->op, "router_sigmoid_group_topk_scatter") == 0 &&
                  k0->priority == 200 && k0->launch != nullptr && k0->opd_shape != nullptr,
              "kernel 0 router_sigmoid_group_topk_scatter_f32 row valid");
        const RadKernelInfo* k1 = ka_fn(1);
        check(k1 != nullptr && k1->name != nullptr &&
                  std::strcmp(k1->name, "bailing_router_sigmoid_gemm_group_topk_scatter_bf16") == 0 &&
                  std::strcmp(k1->op, "bailing_router_sigmoid_gemm_group_topk_scatter") == 0 &&
                  k1->priority == 200 && k1->init != nullptr && k1->fini != nullptr &&
                  k1->launch != nullptr && k1->opd_shape != nullptr,
              "kernel 1 bailing_router_sigmoid_gemm_group_topk_scatter_bf16 row valid");
    }

    check(con_fn != nullptr && con_fn(0) == 1 && con_fn(1) == 1 && con_fn(2) == 0,
          "rad_kernel_concurrent == 1");
    check(chn_fn != nullptr && chn_fn(0) == 2 && chn_fn(1) == 2 && chn_fn(2) == 0,
          "rad_kernel_chain == 2");
    check(col_fn != nullptr && col_fn(0) == 0 && col_fn(1) == 0,
          "rad_kernel_collective == 0");
    dlclose(h);
}

} /* namespace */

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s libr4d_bailing.so\n", argv[0]);
        return 2;
    }
    claims(argv[1]);
    if (g_fails) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fails);
        return 1;
    }
    return 0;
}
