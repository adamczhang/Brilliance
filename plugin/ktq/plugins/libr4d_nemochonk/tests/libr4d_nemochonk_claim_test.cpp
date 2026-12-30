// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 C_Tamas
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_nemochonk_claim_test.cpp: Verify ABI 53 kernel plugin exports and KFD topology check. */
// Modified for Brilliance on Windows (LoadLibraryA, no KFD sysfs, serialized init rows,
// the IQ8R child spawned rather than forked).
#include <rad_abi.h>
#include <rad_abi_layout.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#ifdef _WIN32
/* Brilliance: the Windows loader in place of dlfcn. */
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <spawn.h>
#include <sys/wait.h>
#define RTLD_NOW 0
#define RTLD_LOCAL 0
static void* dlopen(const char* p, int) { return (void*)LoadLibraryA(p); }
static void* dlsym(void* h, const char* s) { return (void*)GetProcAddress((HMODULE)h, s); }
static int dlclose(void* h) { return FreeLibrary((HMODULE)h) ? 0 : 1; }
static const char* dlerror(void) { return "LoadLibraryA failed"; }
#else
#include <dlfcn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#include <vector>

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

bool is_unchained_prefill_name(const char* name) {
    if (!name) return false;
    if (std::strncmp(name, "nemo_ar_wres_write_read", 23) == 0 &&
        std::strstr(name, "_wht6_") != nullptr) {
        if (std::strstr(name, "_nrank_") != nullptr) {
            return ends_with(name, "_ov") || ends_with(name, "_ov_host");
        }
        return true;
    }
    return std::strcmp(name, "nemo_gemm_nt_f32_bf16_wmma") == 0 ||
           std::strncmp(name, "nemo_gemm_i8a8_prefill_", 23) == 0 ||
           std::strncmp(name, "nemo_mqa_attn_sparse_", 21) == 0 ||
           std::strcmp(name, "nemo_gdp_chunk_k128_c64_bf16") == 0 ||
           std::strcmp(name, "nemo_dsa_token_score_fp8_h4_fast") == 0 ||
           std::strcmp(name, "nemo_dsa_token_score_fp8_h8_fast") == 0;
}

bool in_word_set(const char* set, const char* v) {
    if (!set || !v) return false;
    const size_t n = std::strlen(v);
    const char* p = set;
    while (*p) {
        const char* e = std::strchr(p, ' ');
        const size_t l = e ? (size_t)(e - p) : std::strlen(p);
        if (l == n && std::strncmp(p, v, n) == 0) return true;
        p += l + (e ? 1 : 0);
    }
    return false;
}

bool kernel_matches(const RadKernelInfo* k, const char* op,
                    const std::vector<RadParam>& params, int p2p) {
    if (!k || !k->op || std::strcmp(k->op, op) != 0) return false;
    for (int i = 0; i < k->n_constraints; ++i) {
        const RadConstraint& c = k->constraints[i];
        if (!c.key) continue;
        if (std::strcmp(c.key, RAD_FACT_P2P) == 0) {
            if (c.op != RAD_C_EQ || p2p != c.ival) return false;
            continue;
        }
        const RadParam* found = nullptr;
        for (const RadParam& pr : params) {
            if (pr.key && std::strcmp(pr.key, c.key) == 0) {
                found = &pr;
                break;
            }
        }
        if (!found) return false;
        if (c.op == RAD_C_IN) {
            if (found->kind != RAD_P_STR || !in_word_set(c.sval, found->sval)) return false;
        } else {
            if (found->kind != RAD_P_INT) return false;
            const long long v = found->ival;
            if (c.op == RAD_C_EQ  && !(v == c.ival)) return false;
            if (c.op == RAD_C_LE  && !(v <= c.ival)) return false;
            if (c.op == RAD_C_GE  && !(v >= c.ival)) return false;
            if (c.op == RAD_C_DIV && !(c.ival != 0 && (v % c.ival) == 0)) return false;
        }
    }
    return true;
}

int select_kernel_idx(int nk, const RadKernelInfo* (*ka)(int), const char* op,
                      const std::vector<RadParam>& params, int p2p) {
    int best = -1;
    for (int i = 0; i < nk; ++i) {
        const RadKernelInfo* k = ka(i);
        if (!kernel_matches(k, op, params, p2p)) continue;
        if (best < 0 || k->priority > ka(best)->priority) best = i;
    }
    return best;
}

void unset_toggle_envs() {
    unsetenv("RADIANCE_NEMO_I8KPAR2_IQ8R");
    unsetenv("RADIANCE_NEMO_I8KPAR2");
    unsetenv("RADIANCE_NEMO_I8KPAR2_EXT");
    unsetenv("RADIANCE_NEMO_I8PREFILL");
    unsetenv("RADIANCE_NEMO_KPAR2_KW");
    unsetenv("RADIANCE_NEMO_RELU2_I8G");
    unsetenv("RADIANCE_NEMO_MQA_PAIR_OQ");
    unsetenv("RADIANCE_NEMO_MQA_H32_BQ1");
    unsetenv("RADIANCE_NEMO_DSA_SCORE_FAST");
}

/* The IQ8R=1 claims, checked in a fresh process so static active_kernels() sees IQ8R=1 cleanly;
 * returns the child's exit code. */
int iq8r_child(const std::string& so) {
    unset_toggle_envs();
    setenv("RADIANCE_NEMO_I8KPAR2_IQ8R", "1", 1);
    void* h2 = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h2) return 10;
    const auto kc2 = reinterpret_cast<int (*)()>(dlsym(h2, "rad_kernel_count"));
    const auto ka2 = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(h2, "rad_kernel_at"));
    const auto ch2 = reinterpret_cast<int (*)(int)>(dlsym(h2, "rad_kernel_chain"));
    if (!kc2 || !ka2 || !ch2 || kc2() != 284) return 11;
    const int nk2 = kc2();
    const int i768 = select_kernel_idx(
        nk2, ka2, "gemm_nt_q",
        { RAD_INT("M", 16), RAD_INT("N", 768), RAD_INT("K", 3072),
          RAD_INT("group", 256), RAD_STR("dtype", "i8a8h") }, 1);
    const int i512 = select_kernel_idx(
        nk2, ka2, "gemm_nt_q",
        { RAD_INT("M", 16), RAD_INT("N", 512), RAD_INT("K", 3072),
          RAD_INT("group", 256), RAD_STR("dtype", "i8a8h") }, 1);
    const int i5632 = select_kernel_idx(
        nk2, ka2, "gemm_nt_q",
        { RAD_INT("M", 4), RAD_INT("N", 5632), RAD_INT("K", 5632),
          RAD_INT("group", 256), RAD_STR("dtype", "i8a8h") }, 1);
    const int i1536 = select_kernel_idx(
        nk2, ka2, "gemm_nt_q",
        { RAD_INT("M", 4), RAD_INT("N", 1536), RAD_INT("K", 5632),
          RAD_INT("group", 256), RAD_STR("dtype", "i8a8h") }, 1);
    if (i768 < 0 || std::strcmp(ka2(i768)->name, "nemo_gemm_i8a8_kpar2_iq8r_n768") != 0 ||
        ch2(i768) != 2)
        return 12;
    if (i512 < 0 || std::strcmp(ka2(i512)->name, "nemo_gemm_i8a8_kpar2_iq8r_n512") != 0 ||
        ch2(i512) != 2)
        return 13;
    if (i5632 < 0 || std::strcmp(ka2(i5632)->name, "nemo_gemm_i8a8_kpar2_iq8r_p2") != 0 ||
        ch2(i5632) != 2)
        return 14;
    if (i1536 < 0 || std::strcmp(ka2(i1536)->name, "nemo_gemm_i8a8_kpar2_iq8r_n1536") != 0 ||
        ch2(i1536) != 2)
        return 15;
    dlclose(h2);
    return 0;
}

#ifdef _WIN32
/* The IQ8R=0 opt-out claims, checked in a fresh spawned process (275 kernels, no iq8r decode
 * claims); returns the child's exit code. */
int iq8r_off_child(const std::string& so) {
    unset_toggle_envs();
    setenv("RADIANCE_NEMO_I8KPAR2_IQ8R", "0", 1);
    void* h2 = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h2) return 10;
    const auto kc2 = reinterpret_cast<int (*)()>(dlsym(h2, "rad_kernel_count"));
    const auto ka2 = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(h2, "rad_kernel_at"));
    const auto ch2 = reinterpret_cast<int (*)(int)>(dlsym(h2, "rad_kernel_chain"));
    if (!kc2 || !ka2 || !ch2 || kc2() != 275) return 11;
    const int nk2 = kc2();
    const int i768 = select_kernel_idx(
        nk2, ka2, "gemm_nt_q",
        { RAD_INT("M", 16), RAD_INT("N", 768), RAD_INT("K", 3072),
          RAD_INT("group", 256), RAD_STR("dtype", "i8a8h") }, 1);
    const int i5632 = select_kernel_idx(
        nk2, ka2, "gemm_nt_q",
        { RAD_INT("M", 4), RAD_INT("N", 5632), RAD_INT("K", 5632),
          RAD_INT("group", 256), RAD_STR("dtype", "i8a8h") }, 1);
    if (i768 >= 0 && std::strncmp(ka2(i768)->name, "nemo_gemm_i8a8_kpar2_iq8r_", 26) == 0)
        return 12;
    if (i5632 >= 0 && std::strncmp(ka2(i5632)->name, "nemo_gemm_i8a8_kpar2_iq8r_", 26) == 0)
        return 13;
    dlclose(h2);
    return 0;
}

char g_self[MAX_PATH] = {};  /* this program, from GetModuleFileNameA */
#endif

void test_claims_iq8r_off(const std::string& so) {
    /* Run in a fresh child BEFORE parent dlopen so static active_kernels() sees IQ8R=0 cleanly. */
    std::fflush(stdout);
    std::fflush(stderr);
#ifdef _WIN32
    /* Brilliance: no fork on Windows. The child is a fresh copy of this program, started through
     * the compat posix_spawn with the inherited environment and told by --iq8r-off-child to run
     * iq8r_off_child() and exit with its code. */
    pid_t pid = -1;
    const char* cargv[] = { g_self, so.c_str(), "--iq8r-off-child", nullptr };
    const int rc = posix_spawn(&pid, g_self, nullptr, nullptr, (char* const*)cargv, nullptr);
    check(rc == 0 && pid > 0, "spawn for IQ8R=0 opt-out claim check");
    if (rc == 0 && pid > 0) {
#else
    const pid_t pid = fork();
    check(pid >= 0, "fork for IQ8R=0 opt-out claim check");
    if (pid == 0) {
        unset_toggle_envs();
        setenv("RADIANCE_NEMO_I8KPAR2_IQ8R", "0", 1);
        void* h2 = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h2) _exit(10);
        const auto kc2 = reinterpret_cast<int (*)()>(dlsym(h2, "rad_kernel_count"));
        const auto ka2 = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(h2, "rad_kernel_at"));
        const auto ch2 = reinterpret_cast<int (*)(int)>(dlsym(h2, "rad_kernel_chain"));
        if (!kc2 || !ka2 || !ch2 || kc2() != 275) _exit(11);
        const int nk2 = kc2();
        const int i768 = select_kernel_idx(
            nk2, ka2, "gemm_nt_q",
            { RAD_INT("M", 16), RAD_INT("N", 768), RAD_INT("K", 3072),
              RAD_INT("group", 256), RAD_STR("dtype", "i8a8h") }, 1);
        const int i5632 = select_kernel_idx(
            nk2, ka2, "gemm_nt_q",
            { RAD_INT("M", 4), RAD_INT("N", 5632), RAD_INT("K", 5632),
              RAD_INT("group", 256), RAD_STR("dtype", "i8a8h") }, 1);
        if (i768 >= 0 && std::strncmp(ka2(i768)->name, "nemo_gemm_i8a8_kpar2_iq8r_", 26) == 0)
            _exit(12);
        if (i5632 >= 0 && std::strncmp(ka2(i5632)->name, "nemo_gemm_i8a8_kpar2_iq8r_", 26) == 0)
            _exit(13);
        dlclose(h2);
        _exit(0);
    } else if (pid > 0) {
#endif
        int st = 0;
        waitpid(pid, &st, 0);
        check(WIFEXITED(st) && WEXITSTATUS(st) == 0,
              "IQ8R=0 opt-out child check (275 kernels, no iq8r decode claims)");
    }
}

void test_claims_iq8r(const std::string& so) {
    /* Run in a fresh child BEFORE parent dlopen so static active_kernels() sees IQ8R=1 cleanly. */
    std::fflush(stdout);
    std::fflush(stderr);
#ifdef _WIN32
    /* Brilliance: no fork on Windows. The child is a fresh copy of this program, started through
     * the compat posix_spawn with the inherited environment and told by --iq8r-child to run
     * iq8r_child() and exit with its code. */
    pid_t pid = -1;
    const char* cargv[] = { g_self, so.c_str(), "--iq8r-child", nullptr };
    const int rc = posix_spawn(&pid, g_self, nullptr, nullptr, (char* const*)cargv, nullptr);
    check(rc == 0 && pid > 0, "spawn for IQ8R=1 claim check");
    if (rc == 0 && pid > 0) {
#else
    const pid_t pid = fork();
    check(pid >= 0, "fork for IQ8R=1 claim check");
    if (pid == 0) _exit(iq8r_child(so));
    if (pid > 0) {
#endif
        int st = 0;
        waitpid(pid, &st, 0);
        check(WIFEXITED(st) && WEXITSTATUS(st) == 0,
              "IQ8R=1 child check (284 kernels, iq8r decode claims)");
    }
}

void test_claims(const std::string& so) {
    test_claims_iq8r_off(so);
    test_claims_iq8r(so);
    unset_toggle_envs();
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
    check(sc_fn && sc_fn() == 48, "rad_kernel_schema_count == 48");
    check(kc_fn && kc_fn() == 284, "rad_kernel_count == 284 (193 base + 91 host twins)");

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
        int n_coll_early = 0;
        int n_coll_ov = 0;
        int n_chained = 0;
        int n_unchained = 0;
        const int nk = kc_fn();
        for (int i = 0; i < nk; ++i) {
            const RadKernelInfo* k = ka_fn(i);
            check(k && k->name && k->op && k->launch && k->shape, "kernel info complete");
            const bool unchained = k && is_unchained_prefill_name(k->name);
            const int expect_chain = unchained ? 0 : 2;
            check(chn_fn(i) == expect_chain, "rad_kernel_chain contract matches");
            if (chn_fn(i) == 2) ++n_chained;
            else ++n_unchained;
            const bool is_host = k && ends_with(k->name, "_host");
            const int expect_coll = coll_fn(i);
            check(expect_coll == 0 || expect_coll == 1 || expect_coll == 2,
                  "rad_kernel_collective is 0, 1, or 2");
            const RadConstraint* ov = find_constraint(k, "overlap");
            const bool is_ov = ov && ov->op == RAD_C_EQ && ov->ival == 1;
            /* Brilliance: a collective is concurrent only in its overlap=1 form (upstream); any
             * other row with an init (the router, GDP and dense-prep scratch) is serialized. */
            const int expect_conc = expect_coll ? (is_ov ? 1 : 0) : ((k && k->init) ? 0 : 1);
            check(conc_fn(i) == expect_conc, "rad_kernel_concurrent contract matches");
            const RadConstraint* p2p = find_constraint(k, RAD_FACT_P2P);
            if (expect_coll) {
                ++n_coll;
                if (expect_coll == 2) ++n_coll_early;
                if (is_ov) ++n_coll_ov;
                check(k && k->init != nullptr && k->fini != nullptr, "AR init/fini present");
                check(p2p != nullptr && p2p->op == RAD_C_EQ, "AR RAD_FACT_P2P constraint present");
                if (p2p) check(p2p->ival == (is_host ? 0 : 1), "AR RAD_FACT_P2P value matches");
                if (is_host) host_ar[k->name] = k;
                else         p2p_ar[k->name] = k;
            } else {
                check(!is_host, "non-AR kernel omits _host suffix");
                check(p2p == nullptr, "non-AR kernel omits RAD_FACT_P2P");
            }
        }
        check(n_chained == 230, "230 chained kernels (includes default-ON IQ8R, non-ov N-rank WHT6, sdsa_sparse_prep)");
        check(n_unchained == 54, "54 unchained prefill/overlap kernels");
        check(n_coll == 182, "182 collective kernels (91 P2P + 91 host twins)");
        check(n_coll_early == 132, "132 early-releasing collective kernels (rad_kernel_collective == 2)");
        check(n_coll_ov == 42, "42 overlap=1 concurrent collective kernels (21 P2P + 21 host)");
        check(p2p_ar.size() == 91 && host_ar.size() == 91, "91 P2P and 91 host twins");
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
        check(ka_fn(-1) == nullptr && ka_fn(nk) == nullptr, "kernel out-of-range nullptr");

        /* Explicit NemoChonk claim assertions (selection, flags, and opd_shape). */
        auto assert_claim = [&](const char* op, const std::vector<RadParam>& params, int p2p,
                                const char* expect_name, int expect_coll, int expect_conc,
                                int expect_chain) {
            const int idx = select_kernel_idx(nk, ka_fn, op, params, p2p);
            const RadKernelInfo* k = (idx >= 0) ? ka_fn(idx) : nullptr;
            const bool name_ok = k && k->name && std::strcmp(k->name, expect_name) == 0;
            if (!name_ok) {
                std::fprintf(stderr, "  claim mismatch op=%s p2p=%d: got=%s expect=%s\n",
                             op, p2p, (k && k->name) ? k->name : "(none)", expect_name);
            }
            check(name_ok, "claim name matches");
            if (idx >= 0 && k) {
                check(coll_fn(idx) == expect_coll, "claim collective flag matches");
                check(conc_fn(idx) == expect_conc, "claim concurrent flag matches");
                check(chn_fn(idx) == expect_chain, "claim chain flag matches");
                if (k->opd_shape) {
                    RadOpdDesc d{};
                    check(k->opd_shape(params.data(), (int)params.size(), 0, &d) == RAD_OK,
                          "claim opd_shape(0) == RAD_OK");
                }
            }
        };

        /* 1. Nano TP4 collectives (world_size=4, n=3072, n_lat=768, pack=3840, wire 0/6, ov 0/1). */
        for (int p2p : {1, 0}) {
            const std::string sfx = p2p ? "" : "_host";
            assert_claim("ar_wres_write_read_norm_had_quant_i8g",
                         { RAD_INT("world_size", 4), RAD_INT("M", 4), RAD_INT("n", 3072),
                           RAD_INT("streams", 3), RAD_INT("group", 256), RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_wres_write_read_nrank_n3072_i8g256" + sfx).c_str(), 2, 0, 2);
            assert_claim("ar_wres_write_read_norm_had_quant_i8g",
                         { RAD_INT("world_size", 4), RAD_INT("M", 4), RAD_INT("n", 3072),
                           RAD_INT("streams", 3), RAD_INT("group", 128), RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_wres_write_read_nrank_n3072_i8g128" + sfx).c_str(), 2, 0, 2);
            assert_claim("ar_wres_write_read2_norm_had_quant_i8g",
                         { RAD_INT("world_size", 4), RAD_INT("M", 4), RAD_INT("n", 3072),
                           RAD_INT("streams", 3), RAD_INT("group", 256), RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_wres_write_read2_nrank_n3072_i8g256" + sfx).c_str(), 2, 0, 2);
            assert_claim("ar_wres_write_readout_rmsnorm",
                         { RAD_INT("world_size", 4), RAD_INT("M", 4), RAD_INT("n", 3072),
                           RAD_INT("streams", 3), RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_wres_write_readout_nrank_n3072_rmsnorm" + sfx).c_str(), 2, 0, 2);
            assert_claim("ar_wres_write_read_moe_gather_norm_had_quant_i8g",
                         { RAD_INT("world_size", 4), RAD_INT("M", 4), RAD_INT("n", 3072),
                           RAD_INT("n_lat", 768), RAD_INT("top_k", 10), RAD_INT("streams", 3),
                           RAD_INT("group", 256), RAD_INT("lat_group", 128), RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_wres_write_read_moe_gather_nrank_n3072_i8g" + sfx).c_str(), 2, 0, 2);
            assert_claim("ar_moe_gather_rmsnorm_had_quant_i8g",
                         { RAD_INT("world_size", 4), RAD_INT("M", 4), RAD_INT("n", 768),
                           RAD_INT("top_k", 10), RAD_INT("group", 128), RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_moe_gather_rmsnorm_nrank_n768_i8g128" + sfx).c_str(), 2, 0, 2);
            assert_claim("ar_rmsnorm_had_quant_i8g",
                         { RAD_INT("world_size", 4), RAD_INT("M", 4), RAD_INT("n", 768),
                           RAD_INT("group", 128), RAD_INT("wire", 0), RAD_INT("overlap", 0),
                           RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_rmsnorm_had_quant_i8g_nrank_n768" + sfx).c_str(), 2, 0, 2);
            assert_claim("ar_rmsnorm_had_quant_i8g",
                         { RAD_INT("world_size", 4), RAD_INT("M", 16), RAD_INT("n", 768),
                           RAD_INT("group", 256), RAD_INT("wire", 0), RAD_INT("overlap", 1),
                           RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_rmsnorm_had_quant_i8g_nrank_n768_ov" + sfx).c_str(), 2, 1, 2);
            assert_claim("ar_rmsnorm_had_quant_i8g",
                         { RAD_INT("world_size", 4), RAD_INT("M", 4), RAD_INT("n", 768),
                           RAD_INT("group", 128), RAD_INT("wire", 6), RAD_INT("overlap", 0),
                           RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_rmsnorm_had_quant_i8g_wht6_nrank_n768" + sfx).c_str(), 2, 0, 2);
            assert_claim("ar_rmsnorm_had_quant_i8g",
                         { RAD_INT("world_size", 4), RAD_INT("M", 16), RAD_INT("n", 768),
                           RAD_INT("group", 256), RAD_INT("wire", 6), RAD_INT("overlap", 1),
                           RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_rmsnorm_had_quant_i8g_wht6_nrank_n768_ov" + sfx).c_str(), 2, 1, 2);
            assert_claim("ar_wres_write_read_wht6_had_quant_i8g",
                         { RAD_INT("world_size", 4), RAD_INT("M", 256), RAD_INT("n", 3072),
                           RAD_INT("streams", 3), RAD_INT("group", 256), RAD_INT("overlap", 0),
                           RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_wres_write_read_wht6_nrank_n3072_i8g256" + sfx).c_str(), 2, 0, 2);
            assert_claim("ar_wres_write_read_wht6_had_quant_i8g",
                         { RAD_INT("world_size", 4), RAD_INT("M", 256), RAD_INT("n", 3072),
                           RAD_INT("streams", 3), RAD_INT("group", 256), RAD_INT("overlap", 1),
                           RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_wres_write_read_wht6_nrank_n3072_i8g256_ov" + sfx).c_str(), 2, 1, 0);
            assert_claim("ar_wres_write_read2_wht6_had_quant_i8g",
                         { RAD_INT("world_size", 4), RAD_INT("M", 1), RAD_INT("n", 3072),
                           RAD_INT("streams", 3), RAD_INT("group", 128), RAD_INT("overlap", 1),
                           RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_wres_write_read2_wht6_nrank_n3072_i8g128_ov" + sfx).c_str(), 2, 1, 0);
            assert_claim("ar_wres_write_readout_wht6_rmsnorm",
                         { RAD_INT("world_size", 4), RAD_INT("M", 256), RAD_INT("n", 3072),
                           RAD_INT("streams", 3), RAD_INT("overlap", 1), RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_wres_write_readout_wht6_nrank_n3072_rmsnorm_ov" + sfx).c_str(), 2, 1, 0);
            assert_claim("mtp_ar_enorm_hnorm_had_quant_i8g",
                         { RAD_INT("world_size", 4), RAD_INT("M", 4), RAD_INT("n", 3072),
                           RAD_INT("group", 256), RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_mtp_ar_enorm_hnorm_nrank_n3072_i8g256" + sfx).c_str(), 1, 0, 2);
            assert_claim("mtp_ar_join_norm_had_quant_i8g",
                         { RAD_INT("world_size", 4), RAD_INT("M", 4), RAD_INT("n", 3072),
                           RAD_INT("group", 128), RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_mtp_ar_join_norm_nrank_n3072_i8g128" + sfx).c_str(), 1, 0, 2);
            assert_claim("mtp_ar_join_dual_norm_had_quant_i8g",
                         { RAD_INT("world_size", 4), RAD_INT("M", 4), RAD_INT("n", 3072),
                           RAD_INT("group", 256), RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_mtp_ar_join_dual_norm_nrank_n3072_i8g256" + sfx).c_str(), 1, 0, 2);
            assert_claim("mtp_ar_join_dual_norm_had_quant_i8g",
                         { RAD_INT("world_size", 4), RAD_INT("M", 4), RAD_INT("n", 5632),
                           RAD_INT("group", 128), RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_mtp_ar_join_dual_norm_nrank_n5632_i8g128" + sfx).c_str(), 1, 0, 2);
            assert_claim("mtp_ar_add2_rmsnorm_quant_i8",
                         { RAD_INT("world_size", 4), RAD_INT("M", 4), RAD_INT("n", 3072),
                           RAD_INT("group", 128), RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_mtp_ar_add2_rmsnorm_nrank_n3072_quant_i8" + sfx).c_str(), 1, 0, 2);

            /* 2. Nano TP2 overlap=1 WHT6 (n=3072) & ar_rmsnorm_had_quant_i8g (n=768). */
            assert_claim("ar_wres_write_read_wht6_had_quant_i8g",
                         { RAD_INT("world_size", 2), RAD_INT("M", 1), RAD_INT("n", 3072),
                           RAD_INT("streams", 3), RAD_INT("group", 256), RAD_INT("overlap", 1),
                           RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_wres_write_read_wht6_i8g256_ov" + sfx).c_str(), 2, 1, 0);
            assert_claim("ar_wres_write_read_wht6_had_quant_i8g",
                         { RAD_INT("world_size", 2), RAD_INT("M", 1024), RAD_INT("n", 3072),
                           RAD_INT("streams", 3), RAD_INT("group", 128), RAD_INT("overlap", 1),
                           RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_wres_write_read_wht6_i8g128_ov" + sfx).c_str(), 2, 1, 0);
            assert_claim("ar_wres_write_read_wht6_had_quant_i8g",
                         { RAD_INT("world_size", 2), RAD_INT("M", 1024), RAD_INT("n", 3072),
                           RAD_INT("streams", 3), RAD_INT("group", 256), RAD_INT("overlap", 0),
                           RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_wres_write_read_wht6_i8g256" + sfx).c_str(), 2, 0, 0);
            assert_claim("ar_wres_write_read2_wht6_had_quant_i8g",
                         { RAD_INT("world_size", 2), RAD_INT("M", 256), RAD_INT("n", 3072),
                           RAD_INT("streams", 3), RAD_INT("group", 256), RAD_INT("overlap", 1),
                           RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_wres_write_read2_wht6_i8g256_ov" + sfx).c_str(), 2, 1, 0);
            assert_claim("ar_wres_write_readout_wht6_rmsnorm",
                         { RAD_INT("world_size", 2), RAD_INT("M", 256), RAD_INT("n", 3072),
                           RAD_INT("streams", 3), RAD_INT("overlap", 1), RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_wres_write_readout_wht6_rmsnorm_ov" + sfx).c_str(), 2, 1, 0);
            assert_claim("ar_moe_gather_rmsnorm_had_quant_i8g",
                         { RAD_INT("world_size", 2), RAD_INT("M", 4), RAD_INT("n", 768),
                           RAD_INT("top_k", 10), RAD_INT("group", 256), RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_moe_gather_rmsnorm_i8g256" + sfx).c_str(), 2, 0, 2);
            assert_claim("ar_rmsnorm_had_quant_i8g",
                         { RAD_INT("world_size", 2), RAD_INT("M", 4), RAD_INT("n", 768),
                           RAD_INT("group", 128), RAD_INT("wire", 0), RAD_INT("overlap", 0),
                           RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_rmsnorm_had_quant_i8g_2rank_n768" + sfx).c_str(), 2, 0, 2);
            assert_claim("ar_rmsnorm_had_quant_i8g",
                         { RAD_INT("world_size", 2), RAD_INT("M", 16), RAD_INT("n", 768),
                           RAD_INT("group", 256), RAD_INT("wire", 0), RAD_INT("overlap", 1),
                           RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_rmsnorm_had_quant_i8g_2rank_n768_ov" + sfx).c_str(), 2, 1, 2);
            assert_claim("ar_rmsnorm_had_quant_i8g",
                         { RAD_INT("world_size", 2), RAD_INT("M", 4), RAD_INT("n", 768),
                           RAD_INT("group", 128), RAD_INT("wire", 6), RAD_INT("overlap", 0),
                           RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_rmsnorm_had_quant_i8g_wht6_2rank_n768" + sfx).c_str(), 2, 0, 2);
            assert_claim("ar_rmsnorm_had_quant_i8g",
                         { RAD_INT("world_size", 2), RAD_INT("M", 16), RAD_INT("n", 768),
                           RAD_INT("group", 256), RAD_INT("wire", 6), RAD_INT("overlap", 1),
                           RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_rmsnorm_had_quant_i8g_wht6_2rank_n768_ov" + sfx).c_str(), 2, 1, 2);
        }

        /* 3. kpar2 default-ON IQ8R (g=256), ext (g=128), and Nano TP4/TP1 relu2_had_i8g. */
        assert_claim("gemm_nt_q",
                     { RAD_INT("M", 16), RAD_INT("N", 768), RAD_INT("K", 3072),
                       RAD_INT("group", 256), RAD_STR("dtype", "i8a8h") },
                     1, "nemo_gemm_i8a8_kpar2_iq8r_n768", 0, 1, 2);
        assert_claim("gemm_nt_q",
                     { RAD_INT("M", 16), RAD_INT("N", 512), RAD_INT("K", 3072),
                       RAD_INT("group", 256), RAD_STR("dtype", "i8a8h") },
                     1, "nemo_gemm_i8a8_kpar2_iq8r_n512", 0, 1, 2);
        assert_claim("gemm_nt_q",
                     { RAD_INT("M", 4), RAD_INT("N", 5632), RAD_INT("K", 5632),
                       RAD_INT("group", 256), RAD_STR("dtype", "i8a8h") },
                     1, "nemo_gemm_i8a8_kpar2_iq8r_p2", 0, 1, 2);
        assert_claim("gemm_nt_q",
                     { RAD_INT("M", 4), RAD_INT("N", 1536), RAD_INT("K", 5632),
                       RAD_INT("group", 256), RAD_STR("dtype", "i8a8h") },
                     1, "nemo_gemm_i8a8_kpar2_iq8r_n1536", 0, 1, 2);
        assert_claim("gemm_nt_q",
                     { RAD_INT("M", 4), RAD_INT("N", 1792), RAD_INT("K", 5632),
                       RAD_INT("group", 256), RAD_STR("dtype", "i8a8h") },
                     1, "nemo_gemm_i8a8_kpar2_iq8r_n1792", 0, 1, 2);
        assert_claim("gemm_nt_q",
                     { RAD_INT("M", 16), RAD_INT("N", 768), RAD_INT("K", 3072),
                       RAD_INT("group", 128), RAD_STR("dtype", "i8a8h") },
                     1, "nemo_gemm_i8a8_kpar2_ext_n768", 0, 1, 2);
        assert_claim("gemm_nt_q",
                     { RAD_INT("M", 16), RAD_INT("N", 512), RAD_INT("K", 3072),
                       RAD_INT("group", 128), RAD_STR("dtype", "i8a8h") },
                     1, "nemo_gemm_i8a8_kpar2_ext_n512", 0, 1, 2);
        assert_claim("gemm_nt_q",
                     { RAD_INT("M", 16), RAD_INT("N", 3072), RAD_INT("K", 3072),
                       RAD_INT("group", 128), RAD_STR("dtype", "i8a8h") },
                     1, "nemo_gemm_i8a8_kpar2_ext_p1", 0, 1, 2);
        /* Brilliance: these relu2 rows and nemo_gdp_update_rsplit below have an init, so they are
         * serialized (concurrent 0; upstream expects 1). */
        for (int grp : {128, 256}) {
            assert_claim("gemm_nt_q_relu2_had_i8g",
                         { RAD_INT("M", 16), RAD_INT("N", 1024), RAD_INT("K", 3072),
                           RAD_INT("group", grp), RAD_STR("dtype", "i8a8h") },
                         1, "nemo_gemm_i8a8_relu2_had_i8g_n1024", 0, 0, 2);
            assert_claim("gemm_nt_q_relu2_had_i8g",
                         { RAD_INT("M", 16), RAD_INT("N", 3072), RAD_INT("K", 3072),
                           RAD_INT("group", grp), RAD_STR("dtype", "i8a8h") },
                         1, "nemo_gemm_i8a8_relu2_had_i8g_n3072", 0, 0, 2);
            assert_claim("gemm_nt_q_relu2_had_i8g",
                         { RAD_INT("M", 16), RAD_INT("N", 4096), RAD_INT("K", 3072),
                           RAD_INT("group", grp), RAD_STR("dtype", "i8a8h") },
                         1, "nemo_gemm_i8a8_relu2_had_i8g_n4096", 0, 0, 2);
            assert_claim("gemm_nt_q_relu2_had_i8g",
                         { RAD_INT("M", 16), RAD_INT("N", 12288), RAD_INT("K", 3072),
                           RAD_INT("group", grp), RAD_STR("dtype", "i8a8h") },
                         1, "nemo_gemm_i8a8_relu2_had_i8g_n12288", 0, 0, 2);
        }

        /* 4. nemo_gdp_update_rsplit claims Nano TP2 (heads=12), Nano TP4 (heads=6), and Flash TP8 (heads=5, BF16-out). */
        for (int heads : {12, 6, 5}) {
            std::vector<RadParam> gdp_p = {
                RAD_INT("M", 4), RAD_INT("heads", heads), RAD_INT("head_k", 128),
                RAD_INT("head_v", 64), RAD_INT("householder", 3),
                RAD_STR("mode", "verify"), RAD_STR("state_form", "anchor"),
                RAD_STR("dtype", "bf16"),
            };
            assert_claim("nemo_gdp_update_rsplit", gdp_p, 1, "nemo_gdp_update_rsplit_k128", 0, 0, 2);
            const int idx = select_kernel_idx(nk, ka_fn, "nemo_gdp_update_rsplit", gdp_p, 1);
            if (idx >= 0 && ka_fn(idx)->opd_shape) {
                std::vector<RadParam> gdp_f = gdp_p;
                gdp_f.push_back(RAD_F64("norm_eps", 1e-5));
                RadOpdDesc d12{}, d20{}, d21{};
                check(ka_fn(idx)->opd_shape(gdp_f.data(), (int)gdp_f.size(), 12, &d12) == RAD_OK &&
                      d12.shape[0] == 4 && d12.shape[1] == heads * 64,
                      "gdp_update_rsplit opd_shape(12) bf16 out");
                if (heads == 5) {
                    /* Odd H=5 (zd=320, not divisible by 128): BF16-out only, oq/os absent. */
                    check(ka_fn(idx)->opd_shape(gdp_f.data(), (int)gdp_f.size(), 20, &d20) == RAD_OK &&
                          (d20.flags & RAD_OPD_F_ABSENT) != 0,
                          "gdp_update_rsplit H=5 opd_shape(20) absent");
                    check(ka_fn(idx)->opd_shape(gdp_f.data(), (int)gdp_f.size(), 21, &d21) == RAD_OK &&
                          (d21.flags & RAD_OPD_F_ABSENT) != 0,
                          "gdp_update_rsplit H=5 opd_shape(21) absent");
                } else {
                    check(ka_fn(idx)->opd_shape(gdp_f.data(), (int)gdp_f.size(), 21, &d21) == RAD_OK &&
                          d21.shape[0] == 4 && d21.shape[1] == (heads * 64) / 128,
                          "gdp_update_rsplit opd_shape(21) default g=128");
                    if (heads == 12) {
                        std::vector<RadParam> gdp_256 = gdp_f;
                        gdp_256.push_back(RAD_INT("group", 256));
                        RadOpdDesc d21_256{};
                        check(ka_fn(idx)->opd_shape(gdp_256.data(), (int)gdp_256.size(), 21, &d21_256) == RAD_OK &&
                              d21_256.shape[0] == 4 && d21_256.shape[1] == (heads * 64) / 256,
                              "gdp_update_rsplit opd_shape(21) g=256");
                    }
                }
            }
        }

        /* 5. Flash-422B n=5632 WHT6 N-rank small-M (M=7, 16) + TP8 wire=0 latent AR claims. */
        for (int p2p : {1, 0}) {
            const std::string sfx = p2p ? "" : "_host";
            for (int ws : {4, 8}) {
                for (int m : {7, 16}) {
                    assert_claim("ar_wres_write_read_wht6_had_quant_i8g",
                                 { RAD_INT("world_size", ws), RAD_INT("M", m), RAD_INT("n", 5632),
                                   RAD_INT("streams", 3), RAD_INT("group", 256), RAD_INT("overlap", 0),
                                   RAD_STR("dtype", "bf16") },
                                 p2p, ("nemo_ar_wres_write_read_wht6_nrank_i8g256" + sfx).c_str(), 2, 0, 2);
                    assert_claim("ar_wres_write_read_wht6_had_quant_i8g",
                                 { RAD_INT("world_size", ws), RAD_INT("M", m), RAD_INT("n", 5632),
                                   RAD_INT("streams", 3), RAD_INT("group", 128), RAD_INT("overlap", 1),
                                   RAD_STR("dtype", "bf16") },
                                 p2p, ("nemo_ar_wres_write_read_wht6_nrank_i8g128_ov" + sfx).c_str(), 2, 1, 0);
                    assert_claim("ar_wres_write_read2_wht6_had_quant_i8g",
                                 { RAD_INT("world_size", ws), RAD_INT("M", m), RAD_INT("n", 5632),
                                   RAD_INT("streams", 3), RAD_INT("group", 256), RAD_INT("overlap", 0),
                                   RAD_STR("dtype", "bf16") },
                                 p2p, ("nemo_ar_wres_write_read2_wht6_nrank_i8g256" + sfx).c_str(), 2, 0, 2);
                    assert_claim("ar_wres_write_readout_wht6_rmsnorm",
                                 { RAD_INT("world_size", ws), RAD_INT("M", m), RAD_INT("n", 5632),
                                   RAD_INT("streams", 3), RAD_INT("overlap", 1), RAD_STR("dtype", "bf16") },
                                 p2p, ("nemo_ar_wres_write_readout_wht6_nrank_rmsnorm_ov" + sfx).c_str(), 2, 1, 0);
                }
            }
            assert_claim("ar_rmsnorm_had_quant_i8g",
                         { RAD_INT("world_size", 8), RAD_INT("M", 16), RAD_INT("n", 1536),
                           RAD_INT("group", 128), RAD_INT("wire", 0), RAD_INT("overlap", 0),
                           RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_rmsnorm_had_quant_i8g128_4rank_n1536" + sfx).c_str(), 2, 0, 2);
            assert_claim("ar_rmsnorm_had_quant_i8g",
                         { RAD_INT("world_size", 8), RAD_INT("M", 16), RAD_INT("n", 1536),
                           RAD_INT("group", 128), RAD_INT("wire", 0), RAD_INT("overlap", 1),
                           RAD_STR("dtype", "bf16") },
                         p2p, ("nemo_ar_rmsnorm_had_quant_i8g128_4rank_n1536_ov" + sfx).c_str(), 2, 1, 2);
        }

        /* 6. Flash-422B H=32 sparse MQA prefill claims (BQ=1 default / BQ=2 fallback). */
        const std::vector<RadParam> mqa32_p = {
            RAD_INT("M", 1024), RAD_INT("heads", 32), RAD_INT("head_dim", 256),
            RAD_INT("block_size", 16), RAD_STR("dtype", "bf16"), RAD_STR("kv_dtype", "fp8_ds"),
        };
        assert_claim("mqa_attn_sparse", mqa32_p, 1,
                     "nemo_mqa_attn_sparse_stock_h32_bq2_h256_fp8ds", 0, 1, 0);
        assert_claim("nemo_mqa_attn_sparse", mqa32_p, 1,
                     "nemo_mqa_attn_sparse_h32_bq2_h256_fp8ds", 0, 1, 0);

        /* 7. Additional parity claims: sdsa_sparse_prep (Nano & Flash) + MXFP4 down K=1024/K=4096. */
        for (int idx_k : {3072, 5632}) {
            const int heads = (idx_k == 5632) ? 8 : 4;
            const std::vector<RadParam> sp_p = {
                RAD_INT("M", 4), RAD_INT("head_dim", 256), RAD_INT("idx_n", 128),
                RAD_INT("idx_k", idx_k), RAD_INT("heads", heads), RAD_INT("block_size", 16),
                RAD_STR("dtype", "bf16"),
            };
            assert_claim("sdsa_sparse_prep", sp_p, 1, "nemo_sdsa_sparse_prep", 0, 0, 2);
            const int idx = select_kernel_idx(nk, ka_fn, "sdsa_sparse_prep", sp_p, 1);
            if (idx >= 0 && ka_fn(idx)->opd_shape) {
                RadOpdDesc d4{}, d9{}, d10{};
                check(ka_fn(idx)->opd_shape(sp_p.data(), (int)sp_p.size(), 4, &d4) == RAD_OK &&
                      d4.shape[0] == 128 + heads && d4.shape[1] == idx_k,
                      "sdsa_sparse_prep opd_shape(4) wkw");
                check(ka_fn(idx)->opd_shape(sp_p.data(), (int)sp_p.size(), 9, &d9) == RAD_OK &&
                      d9.shape[0] == 4 && d9.shape[1] == 128 + heads,
                      "sdsa_sparse_prep opd_shape(9) kw_tmp");
                check(ka_fn(idx)->opd_shape(sp_p.data(), (int)sp_p.size(), 10, &d10) == RAD_OK &&
                      d10.shape[0] == 4 && d10.shape[1] == heads,
                      "sdsa_sparse_prep opd_shape(10) gate");
            }
        }
        for (int K : {1024, 4096}) {
            assert_claim("moe_mxfp4_down_decode",
                         { RAD_INT("M", 4), RAD_INT("N", 768), RAD_INT("K", K),
                           RAD_INT("n_expert", 256), RAD_INT("top_k", 10),
                           RAD_STR("dtype", "mxfp4a8") },
                         1, "nemo_moe_mxfp4_down_decode", 0, 1, 2);
        }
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
#ifdef _WIN32
    if (argc >= 3 && std::strcmp(argv[2], "--iq8r-child") == 0) return iq8r_child(argv[1]);
    if (argc >= 3 && std::strcmp(argv[2], "--iq8r-off-child") == 0) return iq8r_off_child(argv[1]);
    GetModuleFileNameA(nullptr, g_self, MAX_PATH);
#endif
    test_claims(argv[1]);
    if (g_fails) {
        std::fprintf(stderr, "libr4d_nemochonk_claim_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("libr4d_nemochonk_claim_test: PASS (48 schemas, 284 kernels [193+91 host], 275 IQ8R=0, ABI %u)\n",
                RAD_ABI_VERSION);
    return 0;
}
