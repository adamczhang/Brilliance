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

const RadConstraint* find_constraint_op(const RadKernelInfo* k, const char* key, int op) {
    if (!k || !k->constraints) return nullptr;
    for (int i = 0; i < k->n_constraints; ++i) {
        if (k->constraints[i].key && std::strcmp(k->constraints[i].key, key) == 0 &&
            k->constraints[i].op == op)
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
    assert(ns == 18);
    assert(nk == 55);  /* 49 base + 6 _host twins */

    int n_coll = 0;
    int n_attn_scratch = 0;
    std::map<std::string, const RadKernelInfo*> by_name;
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
        by_name[k->name] = k;
        if (k->scratch) {
            assert(k->scratch(nullptr) > 0);
            ++n_attn_scratch;
        }
        const RadConstraint* p2p = find_constraint(k, RAD_FACT_P2P);
        const int coll = k_coll(i);
        if (coll) {
            ++n_coll;
            assert(coll == 2);  /* ABI 53 early DMA link-gate release via r4d_ar_link_landed */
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
    assert(n_coll == 12);
    assert(n_attn_scratch == 34);  /* 4 gate + 4 gate_rot + 4 gate_tree + 4 gate_tree_rot + 4 qrow_tree + 4 gqa16/16w + 4 gqa8/8w + 6 bidir (gqa16/8/4) */
    assert(p2p_ar.size() == 6 && host_ar.size() == 6);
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
        const RadKernelInfo* k = by_name["muse_rope_table_h128"];
        assert(k != nullptr);
        RadParam p[] = { RAD_INT("M", 16), RAD_INT("head_dim", 128) };
        RadOpdDesc d{};
        assert(k->opd_shape(p, 2, 0, &d) == RAD_OK && d.dtype == RAD_I32 && d.shape[0] == 16);
        assert(k->opd_shape(p, 2, 1, &d) == RAD_OK && d.dtype == RAD_F32 &&
               d.shape[0] == 16 && d.shape[1] == 128);
    }
    {
        const RadKernelInfo* k = by_name["muse_qk_norm_rope_kv_h128"];
        assert(k != nullptr);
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
        assert(k->opd_shape(p, 9, 6, &d) == RAD_OK && d.dtype == RAD_F32 &&
               d.shape[0] == 16 && d.shape[1] == 128);
        /* NoPE layer: positions & cos_sin return RAD_E_UNSUPPORTED (optional absent). */
        p[7] = RAD_INT("rotary_dim", 0);
        assert(k->opd_shape(p, 9, 3, &d) == RAD_E_UNSUPPORTED);
        assert(k->opd_shape(p, 9, 6, &d) == RAD_E_UNSUPPORTED);
    }
    {
        const RadKernelInfo* k = by_name["muse_attn_paged_gate_tree_h128_gqa16_i8"];
        assert(k != nullptr);
        RadParam p[] = {
            RAD_INT("q_len", 17), RAD_INT("head_dim", 128), RAD_INT("gqa", 16),
            RAD_INT("block_size", 16), RAD_INT("causal", 1), RAD_INT("window", 512),
            RAD_INT("n_head", 32), RAD_INT("max_seqs", 1), RAD_INT("max_ctx", 1024),
            RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", "i8"),
        };
        RadOpdDesc d{};
        assert(k->opd_shape(p, 11, 0, &d) == RAD_OK && d.dtype == RAD_BF16 && d.shape[1] == 4096);
        assert(k->opd_shape(p, 11, 1, &d) == RAD_OK && d.dtype == RAD_I8 && d.shape[3] == 260);
        assert(k->opd_shape(p, 11, 7, &d) == RAD_OK && d.dtype == RAD_BF16 && d.shape[1] == 4096);
        assert(k->opd_shape(p, 11, 8, &d) == RAD_OK && d.dtype == RAD_BF16 && d.shape[1] == 4096);
        assert(k->opd_shape(p, 11, 9, &d) == RAD_OK && d.dtype == RAD_I32 && d.shape[0] == 17);
    }
    {
        /* Dropped gqa4w scalar rows: stock libr4d chained WMMA attn_decode_h128_gqa4 serves gqa=4. */
        assert(by_name.count("muse_attn_paged_h128_gqa4w_bf16") == 0);
        assert(by_name.count("muse_attn_paged_h128_gqa4w_i8") == 0);
    }
    {
        /* Split gqa=16 and gqa=8 stock attn_paged rows: window == 0 constrains q_len in [17, 32]
         * so stock libr4d serves both chained decode (q_len <= 16) and TILE=48 full-attention
         * prefill (q_len >= 33), while window >= 1 SWA prefill stays on libr4d_museglimmer. */
        static_assert(R4D_PRIO_MUSE_ATTN_GQA16_FULL == 65, "gqa16 full must yield to stock chained 70");
        static_assert(R4D_PRIO_MUSE_ATTN_GQA8 == 65, "gqa8 full must yield to stock chained 70");
        for (const char* nm : { "muse_attn_paged_h128_gqa16_bf16", "muse_attn_paged_h128_gqa16_i8" }) {
            const RadKernelInfo* k = by_name[nm];
            assert(k != nullptr && std::strcmp(k->op, "attn_paged") == 0 &&
                   k->priority == R4D_PRIO_MUSE_ATTN_GQA16_FULL && k->priority < 70);
            const RadConstraint* cq_lo = find_constraint_op(k, "q_len", RAD_C_GE);
            const RadConstraint* cq_hi = find_constraint_op(k, "q_len", RAD_C_LE);
            assert(cq_lo != nullptr && cq_lo->ival == 17);
            assert(cq_hi != nullptr && cq_hi->ival == 32);
            const RadConstraint* cw = find_constraint(k, "window");
            assert(cw != nullptr && cw->op == RAD_C_EQ && cw->ival == 0);
        }
        for (const char* nm : { "muse_attn_paged_h128_gqa16w_bf16", "muse_attn_paged_h128_gqa16w_i8" }) {
            const RadKernelInfo* k = by_name[nm];
            assert(k != nullptr && std::strcmp(k->op, "attn_paged") == 0 &&
                   k->priority == R4D_PRIO_MUSE_ATTN && k->priority > 70);
            assert(find_constraint_op(k, "q_len", RAD_C_LE) == nullptr);
            const RadConstraint* cw = find_constraint(k, "window");
            assert(cw != nullptr && cw->op == RAD_C_GE && cw->ival == 1);
        }
        for (const char* nm : { "muse_attn_paged_h128_gqa8_bf16", "muse_attn_paged_h128_gqa8_i8" }) {
            const RadKernelInfo* k = by_name[nm];
            assert(k != nullptr && std::strcmp(k->op, "attn_paged") == 0 &&
                   k->priority == R4D_PRIO_MUSE_ATTN_GQA8 && k->priority < 70);
            const RadConstraint* cq_lo = find_constraint_op(k, "q_len", RAD_C_GE);
            const RadConstraint* cq_hi = find_constraint_op(k, "q_len", RAD_C_LE);
            assert(cq_lo != nullptr && cq_lo->ival == 17);
            assert(cq_hi != nullptr && cq_hi->ival == 32);
            const RadConstraint* cw = find_constraint(k, "window");
            assert(cw != nullptr && cw->op == RAD_C_EQ && cw->ival == 0);
        }
        for (const char* nm : { "muse_attn_paged_h128_gqa8w_bf16", "muse_attn_paged_h128_gqa8w_i8" }) {
            const RadKernelInfo* k = by_name[nm];
            assert(k != nullptr && std::strcmp(k->op, "attn_paged") == 0 &&
                   k->priority == R4D_PRIO_MUSE_ATTN && k->priority > 70);
            assert(find_constraint_op(k, "q_len", RAD_C_LE) == nullptr);
            const RadConstraint* cw = find_constraint(k, "window");
            assert(cw != nullptr && cw->op == RAD_C_GE && cw->ival == 1);
        }
        for (const char* nm : { "muse_attn_paged_h128_gqa16_bidir_bf16", "muse_attn_paged_h128_gqa16_bidir_i8",
                                "muse_attn_paged_h128_gqa8_bidir_bf16",  "muse_attn_paged_h128_gqa8_bidir_i8",
                                "muse_attn_paged_h128_gqa4_bidir_bf16",  "muse_attn_paged_h128_gqa4_bidir_i8" }) {
            const RadKernelInfo* k = by_name[nm];
            assert(k != nullptr && std::strcmp(k->op, "attn_paged") == 0);
            const RadConstraint* cc = find_constraint(k, "causal");
            assert(cc != nullptr && cc->op == RAD_C_EQ && cc->ival == 0);
            const RadConstraint* cw = find_constraint(k, "window");
            assert(cw != nullptr && cw->op == RAD_C_GE && cw->ival == 0);
        }
        const RadKernelInfo* k_full = by_name["muse_attn_paged_h128_gqa16_i8"];
        RadParam p_full[] = {
            RAD_INT("q_len", 17), RAD_INT("head_dim", 128), RAD_INT("gqa", 16),
            RAD_INT("block_size", 16), RAD_INT("causal", 1), RAD_INT("window", 0),
            RAD_INT("n_head", 32), RAD_INT("max_seqs", 1), RAD_INT("max_ctx", 4096),
            RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", "i8"),
        };
        RadOpdDesc d{};
        assert(k_full->opd_shape(p_full, 11, 0, &d) == RAD_OK && d.dtype == RAD_BF16 && d.shape[1] == 4096);
        assert(k_full->opd_shape(p_full, 11, 1, &d) == RAD_OK && d.dtype == RAD_I8 && d.shape[3] == 260);
        assert(k_full->opd_shape(p_full, 11, 7, &d) == RAD_OK && d.dtype == RAD_BF16 && d.shape[1] == 4096);

        const RadKernelInfo* k_win = by_name["muse_attn_paged_h128_gqa16w_bf16"];
        RadParam p_win[] = {
            RAD_INT("q_len", 16), RAD_INT("head_dim", 128), RAD_INT("gqa", 16),
            RAD_INT("block_size", 16), RAD_INT("causal", 1), RAD_INT("window", 2048),
            RAD_INT("n_head", 32), RAD_INT("max_seqs", 1), RAD_INT("max_ctx", 4096),
            RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", "bf16"),
        };
        assert(k_win->opd_shape(p_win, 11, 0, &d) == RAD_OK && d.dtype == RAD_BF16 && d.shape[1] == 4096);
        assert(k_win->opd_shape(p_win, 11, 1, &d) == RAD_OK && d.dtype == RAD_BF16 && d.shape[3] == 256);
        assert(k_win->opd_shape(p_win, 11, 7, &d) == RAD_OK && d.dtype == RAD_BF16 && d.shape[1] == 4096);
    }
    {
        const RadKernelInfo* k = by_name["muse_logit_softcap_f32"];
        assert(k != nullptr && std::strcmp(k->op, "logit_softcap") == 0 &&
               k->priority == R4D_PRIO_MUSEGLIMMER);
        RadParam p[] = { RAD_INT("M", 16), RAD_INT("n", 202048),
                         RAD_F64("cap", 20.0), RAD_STR("dtype", "f32") };
        RadOpdDesc d{};
        assert(k->opd_shape(p, 4, 0, &d) == RAD_OK && d.dtype == RAD_F32 &&
               d.shape[0] == 16 && d.shape[1] == 202048);
        assert(k->opd_shape(p, 4, 1, &d) == RAD_OK && d.dtype == RAD_F32 &&
               d.shape[0] == 16 && d.shape[1] == 202048);
    }
    {
        const RadKernelInfo* k = by_name["muse_logits_gemm_softcap_bf16"];
        assert(k != nullptr && std::strcmp(k->op, "muse_logits_gemm_softcap") == 0 &&
               k->priority == R4D_PRIO_MUSEGLIMMER);
        RadParam p[] = { RAD_INT("M", 16), RAD_INT("n_vocab", 101024), RAD_INT("n_embd", 6656),
                         RAD_F64("cap", 20.0), RAD_STR("dtype", "bf16") };
        RadOpdDesc d{};
        assert(k->opd_shape(p, 5, 0, &d) == RAD_OK && d.dtype == RAD_BF16 &&
               d.shape[0] == 16 && d.shape[1] == 6656);
        assert(k->opd_shape(p, 5, 1, &d) == RAD_OK && d.dtype == RAD_BF16 &&
               d.shape[0] == 101024 && d.shape[1] == 6656);
        assert(k->opd_shape(p, 5, 2, &d) == RAD_OK && d.dtype == RAD_F32 &&
               d.shape[0] == 16 && d.shape[1] == 101024);
    }
    {
        const RadKernelInfo* k = by_name["muse_logit_rerank_bf16"];
        assert(k != nullptr && std::strcmp(k->op, "logit_rerank") == 0 &&
               k->priority == R4D_PRIO_MUSEGLIMMER && k->layout != nullptr);
        RadParam p[] = { RAD_INT("M", 15), RAD_INT("R", 32), RAD_INT("n_vocab", 50512),
                         RAD_INT("n_embd", 6656), RAD_STR("dtype", "bf16") };
        RadOpdDesc d{};
        assert(k->opd_shape(p, 5, 0, &d) == RAD_OK && d.dtype == RAD_BF16 && d.shape[0] == 15 && d.shape[1] == 6656);
        assert(k->opd_shape(p, 5, 1, &d) == RAD_OK && d.dtype == RAD_BF16 && d.shape[0] == 50512 && d.shape[1] == 6656);
        assert(k->opd_shape(p, 5, 2, &d) == RAD_OK && d.dtype == RAD_I32 && d.shape[0] == 15 && d.shape[1] == 32);
        assert(k->opd_shape(p, 5, 3, &d) == RAD_OK && d.dtype == RAD_I32 && d.shape[0] == 15 && d.shape[1] == 32);
        assert(k->opd_shape(p, 5, 4, &d) == RAD_OK && d.dtype == RAD_F32 && d.shape[0] == 15 && d.shape[1] == 32);
        assert(k->opd_shape(p, 5, 5, &d) == RAD_OK && d.dtype == RAD_F32 && d.rank == 3 && d.shape[2] == 2);
        /* Layout hook accepts plain single-plane BF16 (as stored) and rejects i8 / multi-plane heads. */
        RadEncoding e_bf16{};
        std::strcpy(e_bf16.scheme, "plain");
        e_bf16.n_planes = 1;
        e_bf16.plane[0].dtype = RAD_BF16;
        RadEncoding e_i8{};
        std::strcpy(e_i8.scheme, "affine");
        e_i8.n_planes = 2;
        e_i8.plane[0].dtype = RAD_I8;
        e_i8.plane[1].dtype = RAD_BF16;
        int sel = 0;
        RadTensor pl{};
        RadLayout L{};
        assert(k->layout(p, 5, 1, &e_bf16, &sel, &pl, 1, &L) == RAD_E_UNSUPPORTED);
        assert(k->layout(p, 5, 1, &e_i8, &sel, &pl, 1, &L) == RAD_E_DTYPE);
        assert(k->layout(p, 5, 1, &e_bf16, &sel, &pl, 2, &L) == RAD_E_DTYPE);
    }
    {
        for (const char* nm : { "muse_ar_sandwich_norm_2rank_bf16", "muse_ar_sandwich_norm_4rank_bf16",
                                "muse_ar_sandwich_norm_4rank_bf16_host" }) {
            const RadKernelInfo* k = by_name[nm];
            assert(k != nullptr);
            const RadConstraint* cm = find_constraint(k, "M");
            assert(cm != nullptr && cm->op == RAD_C_GE && cm->ival == 1);
            const int ws = std::strstr(nm, "4rank") ? 4 : 2;
            const RadConstraint* cw = find_constraint(k, "world_size");
            assert(cw != nullptr && cw->op == RAD_C_EQ && cw->ival == ws);
            RadParam p[] = {
                RAD_INT("world_size", ws), RAD_INT("M", 128), RAD_INT("n", 6656),
                RAD_F64("post_eps", 1e-8), RAD_F64("pre_eps", 1e-5), RAD_F64("wadd", 1.0),
                RAD_STR("dtype", "bf16"),
            };
            RadOpdDesc d{};
            assert(k->opd_shape(p, 7, 0, &d) == RAD_OK && d.shape[0] == 128 && d.shape[1] == 6656);
            assert(k->opd_shape(p, 7, 2, &d) == RAD_OK && d.rank == 1 && d.shape[0] == 6656);
            assert(k->opd_shape(p, 7, 4, &d) == RAD_OK && d.shape[0] == 128 && d.shape[1] == 6656);
        }
        for (const char* nm : { "muse_ar_sandwich_norm_rot_2rank_bf16",
                                "muse_ar_sandwich_norm_rot_4rank_bf16",
                                "muse_ar_sandwich_norm_rot_4rank_bf16_host" }) {
            const RadKernelInfo* k = by_name[nm];
            assert(k != nullptr && k->layout != nullptr && k->relayout != nullptr &&
                   k->unrelayout != nullptr);
            const int ws = std::strstr(nm, "4rank") ? 4 : 2;
            const RadConstraint* cw = find_constraint(k, "world_size");
            assert(cw != nullptr && cw->op == RAD_C_EQ && cw->ival == ws);
            bool has_n_ge_128 = false, has_n_div_128 = false;
            for (int ci = 0; ci < k->n_constraints; ++ci) {
                const RadConstraint& c = k->constraints[ci];
                if (c.key && std::strcmp(c.key, "n") == 0) {
                    if (c.op == RAD_C_GE && c.ival == 128) has_n_ge_128 = true;
                    if (c.op == RAD_C_DIV && c.ival == 128) has_n_div_128 = true;
                }
            }
            assert(has_n_ge_128 && has_n_div_128);
            RadParam p[] = {
                RAD_INT("world_size", ws), RAD_INT("M", 16), RAD_INT("n", 6656),
                RAD_INT("planes", 4), RAD_F64("post_eps", 1e-8), RAD_F64("pre_eps", 1e-5),
                RAD_F64("wadd", 1.0), RAD_STR("dtype", "bf16"),
            };
            RadOpdDesc d{};
            assert(k->opd_shape(p, 8, 4, &d) == RAD_OK && d.dtype == RAD_F16 &&
                   d.rank == 2 && d.shape[0] == 1 && d.shape[1] == 6656);
            assert(k->opd_shape(p, 8, 8, &d) == RAD_OK && d.dtype == RAD_F16 &&
                   d.rank == 2 && d.shape[0] == 16 && d.shape[1] == 4 * 6656);
            assert(k->opd_shape(p, 8, 9, &d) == RAD_OK && d.dtype == RAD_BF16 &&
                   d.rank == 2 && d.shape[0] == 16 && d.shape[1] == 6656);
            /* Verify ktqi.f16.vec layout reconciliation on s0..s3 and pass-through on w_post/w_pre. */
            RadEncoding ef16{};
            std::strcpy(ef16.scheme, "ktqi");
            ef16.n_planes = 1;
            std::strcpy(ef16.plane[0].role, "suh");
            ef16.plane[0].dtype = RAD_F16;
            int sel = 0;
            RadTensor pl{};
            pl.dtype = RAD_F16;
            pl.rank = 2;
            pl.shape[0] = 1;
            pl.shape[1] = 6656;
            pl.stride[0] = 6656;
            pl.stride[1] = 1;
            RadLayout L{};
            assert(k->layout(p, 8, 2, &ef16, &sel, &pl, 1, &L) == RAD_E_UNSUPPORTED);
            assert(k->layout(p, 8, 4, &ef16, &sel, &pl, 1, &L) == RAD_OK &&
                   std::strcmp(L.tag, "ktqi.f16.vec") == 0 && L.align == 256 &&
                   L.bytes == 6656 * 2);
            /* relayout / unrelayout roundtrip preserves exact f16 bytes. */
            uint16_t src[6656], mid[6656] = {}, dst[6656] = {};
            for (int i = 0; i < 6656; ++i) src[i] = (uint16_t)(0x3c00u + (i & 0x3fu));
            RadTensor pt{};
            pt.data = src; pt.dtype = RAD_F16; pt.rank = 2;
            pt.shape[0] = 1; pt.shape[1] = 6656; pt.stride[0] = 6656; pt.stride[1] = 1;
            RadTensor dt = pt;
            dt.data = dst;
            assert(k->relayout(p, 8, 4, &ef16, &sel, &pt, 1, mid, sizeof mid) == RAD_OK);
            assert(std::memcmp(src, mid, sizeof src) == 0);
            assert(k->unrelayout(p, 8, 4, &ef16, &sel, mid, sizeof mid, &dt, 1) == RAD_OK);
            assert(std::memcmp(src, dst, sizeof src) == 0);
        }
        {
            const RadKernelInfo* k = by_name["muse_sandwich_norm_rot_bf16"];
            assert(k != nullptr && std::strcmp(k->op, "muse_sandwich_norm_rot") == 0 &&
                   k->layout != nullptr && k->relayout != nullptr && k->unrelayout != nullptr);
            RadParam p[] = {
                RAD_INT("M", 256), RAD_INT("n", 6656), RAD_INT("planes", 4),
                RAD_F64("post_eps", 1e-8), RAD_F64("pre_eps", 1e-5), RAD_F64("wadd", 1.0),
                RAD_STR("dtype", "bf16"),
            };
            RadOpdDesc d{};
            assert(k->opd_shape(p, 7, 0, &d) == RAD_OK && d.dtype == RAD_BF16 && d.shape[0] == 256 && d.shape[1] == 6656);
            assert(k->opd_shape(p, 7, 4, &d) == RAD_OK && d.dtype == RAD_F16 && d.shape[0] == 1 && d.shape[1] == 6656);
            assert(k->opd_shape(p, 7, 8, &d) == RAD_OK && d.dtype == RAD_F16 && d.shape[0] == 256 && d.shape[1] == 4 * 6656);
            assert(k->opd_shape(p, 7, 9, &d) == RAD_OK && d.dtype == RAD_BF16 && d.shape[0] == 256 && d.shape[1] == 6656);
            RadEncoding ef16{};
            std::strcpy(ef16.scheme, "ktqi");
            ef16.n_planes = 1;
            std::strcpy(ef16.plane[0].role, "suh");
            ef16.plane[0].dtype = RAD_F16;
            int sel = 0;
            RadTensor pl{};
            pl.dtype = RAD_F16; pl.rank = 2; pl.shape[0] = 1; pl.shape[1] = 6656;
            pl.stride[0] = 6656; pl.stride[1] = 1;
            RadLayout L{};
            assert(k->layout(p, 7, 4, &ef16, &sel, &pl, 1, &L) == RAD_OK &&
                   std::strcmp(L.tag, "ktqi.f16.vec") == 0 && L.bytes == 6656 * 2);
        }
        {
            const RadKernelInfo* k = by_name["muse_attn_paged_gate_rot_h128_gqa16_i8"];
            assert(k != nullptr && k->layout != nullptr && k->relayout != nullptr &&
                   k->unrelayout != nullptr);
            RadParam p[] = {
                RAD_INT("q_len", 16), RAD_INT("head_dim", 128), RAD_INT("gqa", 16),
                RAD_INT("block_size", 16), RAD_INT("causal", 1), RAD_INT("window", 0),
                RAD_INT("n_head", 32), RAD_INT("max_seqs", 1), RAD_INT("max_ctx", 1024),
                RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", "i8"),
            };
            RadOpdDesc d{};
            assert(k->opd_shape(p, 11, 8, &d) == RAD_OK && d.dtype == RAD_F16 && d.shape[1] == 4096);
            assert(k->opd_shape(p, 11, 9, &d) == RAD_OK && d.dtype == RAD_F16 &&
                   d.rank == 2 && d.shape[0] == 1 && d.shape[1] == 4096);
            RadEncoding ef16{};
            std::strcpy(ef16.scheme, "ktqi");
            ef16.n_planes = 1;
            std::strcpy(ef16.plane[0].role, "suh");
            ef16.plane[0].dtype = RAD_F16;
            int sel = 0;
            RadTensor pl{};
            pl.dtype = RAD_F16; pl.rank = 2;
            pl.shape[0] = 1; pl.shape[1] = 4096; pl.stride[0] = 4096; pl.stride[1] = 1;
            RadLayout L{};
            assert(k->layout(p, 11, 9, &ef16, &sel, &pl, 1, &L) == RAD_OK &&
                   std::strcmp(L.tag, "ktqi.f16.vec") == 0 && L.align == 256 &&
                   L.bytes == 4096 * 2);
        }
        {
            const RadKernelInfo* k = by_name["muse_attn_paged_gate_tree_rot_h128_gqa8_bf16"];
            assert(k != nullptr && k->layout != nullptr);
            RadParam p[] = {
                RAD_INT("q_len", 17), RAD_INT("head_dim", 128), RAD_INT("gqa", 8),
                RAD_INT("block_size", 16), RAD_INT("causal", 1), RAD_INT("window", 512),
                RAD_INT("n_head", 8), RAD_INT("max_seqs", 1), RAD_INT("max_ctx", 1024),
                RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", "bf16"),
            };
            RadOpdDesc d{};
            assert(k->opd_shape(p, 11, 8, &d) == RAD_OK && d.dtype == RAD_F16 && d.shape[1] == 1024);
            assert(k->opd_shape(p, 11, 9, &d) == RAD_OK && d.dtype == RAD_I32 && d.shape[0] == 17);
            assert(k->opd_shape(p, 11, 10, &d) == RAD_OK && d.dtype == RAD_F16 &&
                   d.rank == 2 && d.shape[0] == 1 && d.shape[1] == 1024);
        }
    }

    test_kfd_topology(check_kfd);
    dlclose(dl);
    std::printf("PASS libr4d_museglimmer_claim_test (18 schemas, 55 chained kernels [49+6 host], 12 collectives [abi=2])\n");
    return 0;
}
