// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_hy4flash_host_test.cpp -- host unit tests for libr4d_hy4flash delta schemas,
 * kernel rows, zero stock v2.11.0 overlap, chaining/collective/concurrency flags,
 * KFD topology parsing, and tuned config helpers (builds without ROCm). */
#include "r4d_plugin.h"
#include "rad_abi_layout.h"
#include "rad_test.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
#endif
#include <unistd.h>

extern "C" {
uint32_t             rad_plugin_abi_version(void);
uint64_t             rad_plugin_abi_layout(void);
const RadPluginInfo* rad_plugin_info(void);
int                  rad_kernel_schema_count(void);
const RadOpSchema*   rad_kernel_schema_at(int);
int                  rad_kernel_count(void);
const RadKernelInfo* rad_kernel_at(int);
int                  rad_kernel_concurrent(int);
int                  rad_kernel_chain(int);
int                  rad_kernel_collective(int);

/* Device launch / init stubs so r4d_rows.cpp links in HIP=OFF host-only builds. */
int     r4d_rad_dsa_score(const RadArgs*, RadStream)                   { return RAD_E_UNSUPPORTED; }
int     r4d_rad_dsa_query_i8(const RadArgs*, RadStream)                { return RAD_E_UNSUPPORTED; }
int     r4d_rad_kv_store_i8(const RadArgs*, RadStream)                 { return RAD_E_UNSUPPORTED; }
int     r4d_rad_kv_store_streamed(const RadArgs*, RadStream)           { return RAD_E_UNSUPPORTED; }
int     r4d_rad_qsa_select(const RadArgs*, RadStream)                  { return RAD_E_UNSUPPORTED; }
int     r4d_rad_mla_row_norm_rope_store(const RadArgs*, RadStream)     { return RAD_E_UNSUPPORTED; }
int     r4d_rad_moe_gather_inv_i8g(const RadArgs*, RadStream)          { return RAD_E_UNSUPPORTED; }
int     r4d_rad_cast_rowtopk(const RadArgs*, RadStream)                { return RAD_E_UNSUPPORTED; }
int64_t r4d_rad_rowtopk_scratch(const RadArgs*)                        { return 0; }
int     r4d_rad_dequant_fp8(const RadArgs*, RadStream)                 { return RAD_E_UNSUPPORTED; }
int     r4d_rad_quant_act_fp8_grp(const RadArgs*, RadStream)           { return RAD_E_UNSUPPORTED; }
int     r4d_rad_had_quant_act_fp8(const RadArgs*, RadStream)           { return RAD_E_UNSUPPORTED; }
int     r4d_rad_ar_ln_init(const RadParam*, int, int, int, void**)     { return RAD_E_UNSUPPORTED; }
int     r4d_rad_ar_ln_host_init(const RadParam*, int, int, int, void**){ return RAD_E_UNSUPPORTED; }
void    r4d_rad_ar_fini(void*)                                         {}
int     r4d_rad_ar_rmsnorm_ihc_junction(const RadArgs*, RadStream)     { return RAD_E_UNSUPPORTED; }
}

namespace {

const RadConstraint* find_constraint(const RadKernelInfo* k, const char* key) {
    if (!k) return nullptr;
    for (int i = 0; i < k->n_constraints; ++i) {
        if (k->constraints[i].key && std::strcmp(k->constraints[i].key, key) == 0)
            return &k->constraints[i];
    }
    return nullptr;
}

}  /* namespace */

TEST(exports_match_abi_and_plugin_info) {
    CHECK_EQ(rad_plugin_abi_version(), (uint32_t)RAD_ABI_VERSION);
    CHECK_EQ(rad_plugin_abi_layout(), rad_abi_layout());
    const RadPluginInfo* info = rad_plugin_info();
    REQUIRE(info != nullptr);
    CHECK_EQ(info->kind, (uint32_t)RAD_PLUGIN_KERNEL);
    CHECK(std::strcmp(info->name, "libr4d_hy4flash") == 0);
    // This schema probe compiles the rows without the HIP plugin target.
    CHECK(std::strcmp(info->build_target, "host") == 0);
}

TEST(exact_delta_schema_and_row_set) {
    static const std::set<std::string> kExpectedSchemas = {
        "dsa_query_i8",
        "hy4_kv_store",
        "hy4_kv_store_streamed",
        "hy4_qsa_select",
        "cast_row_topk",
    };

    CHECK_EQ(rad_kernel_schema_count(), (int)kExpectedSchemas.size());
    std::set<std::string> got_schemas;
    for (int i = 0; i < rad_kernel_schema_count(); ++i) {
        const RadOpSchema* s = rad_kernel_schema_at(i);
        REQUIRE(s != nullptr && s->op != nullptr);
        got_schemas.insert(s->op);
    }
    CHECK(got_schemas == kExpectedSchemas);

    static const std::set<std::string> kExpectedRows = {
        "dsa_query_i8",
        "hy4_kv_store_i8",
        "hy4_kv_store_streamed_i8",
        "hy4_qsa_select_bf16",
        "cast_rowtopk_f32",
    };

    CHECK_EQ(rad_kernel_count(), (int)kExpectedRows.size());
    std::set<std::string> got_rows;
    for (int i = 0; i < rad_kernel_count(); ++i) {
        const RadKernelInfo* k = rad_kernel_at(i);
        REQUIRE(k != nullptr && k->name != nullptr && k->op != nullptr);
        CHECK_EQ(k->domain, RAD_DOMAIN_DEVICE);
        CHECK(k->launch != nullptr);
        CHECK(kExpectedSchemas.count(k->op) == 1);
        got_rows.insert(k->name);
    }
    CHECK(got_rows == kExpectedRows);
}

TEST(zero_stock_band_overlap) {
    /* Verify removed stock Radiance ops are completely absent. */
    static const char* const kForbiddenOps[] = {
        "embed_lookup", "embed_lookup_q", "gather_rows", "scatter_rows", "cast",
        "rmsnorm", "rmsnorm_rows", "rmsnorm_p", "layernorm", "add_rmsnorm",
        "grid_embed", "grid_embed_aa", "grid_embed_cpe", "grid_embed_sf",
        "gemm_nt_bias", "add", "mul", "mul_weight", "fill", "sigmoid",
        "logit_softcap", "scale", "silu_mul", "gelu_mul", "rope", "rope_rows",
        "kv_store", "kv_store_streamed", "logits_gemm", "logit_rerank",
        "mla_attn_paged_sink", "mla_attn_sel_sink", "attn_kv_sink",
        "ihc_pre", "ihc_post", "rmsnorm_ihc_junction", "gate_mul",
        "mla_project_kv", "mla_expand_gate", "mla_expand_gate_had_quant_i8g",
        "mla_kv_split", "dfly_sel", "engram_ids", "engram_ids_multi",
        "engram_norm", "engram_gate", "engram_gate_ihc_attn",
        "row_topk", "row_topk_merge", "quant_act_i8g", "had_quant_act_i8g",
        "qsa_select", "idx_pool_gated", "idx_pool_gated_fp8", "idx_pool_gated_i8",
        "qsa_work_pool_tail", "idx_score", "quant_cols_fp8",
    };
    for (int i = 0; i < rad_kernel_count(); ++i) {
        const RadKernelInfo* k = rad_kernel_at(i);
        for (const char* fop : kForbiddenOps) {
            CHECK(std::strcmp(k->op, fop) != 0);
        }

    }
}

TEST(chaining_collective_and_concurrency_flags) {
    static const std::set<std::string> kUnchained = {
        "dsa_query_i8",
    };
    int n_chained = 0;
    int n_coll = 0;
    for (int i = 0; i < rad_kernel_count(); ++i) {
        const RadKernelInfo* k = rad_kernel_at(i);
        const bool expect_chain = (kUnchained.count(k->name) == 0);
        CHECK_EQ(rad_kernel_chain(i), expect_chain ? 2 : 0);
        if (expect_chain) ++n_chained;

        const bool is_ar = (std::strncmp(k->name, "ar_", 3) == 0);
        CHECK_EQ(rad_kernel_collective(i), is_ar ? 1 : 0);
        CHECK_EQ(rad_kernel_concurrent(i), is_ar ? 0 : 1);
        if (is_ar) {
            ++n_coll;
            CHECK(k->init != nullptr && k->fini != nullptr);
            const RadConstraint* p2p = find_constraint(k, RAD_FACT_P2P);
            REQUIRE(p2p != nullptr && p2p->op == RAD_C_EQ);
            const bool is_host = (std::strstr(k->name, "_host") != nullptr);
            CHECK_EQ(p2p->ival, is_host ? 0 : 1);
        }
    }
    CHECK_EQ(n_chained, 4);
    CHECK_EQ(n_coll, 0);
}

TEST(tuned_cfg_defaults_and_overrides) {
    R4dTopkCfg tk{};
    r4d_cfg_topk(nullptr, &tk);
    CHECK_EQ(tk.rc, 0);
    CHECK_EQ(tk.nch, 0);
    CHECK_EQ(tk.pt1, 8);
}

TEST(kfd_topology_parse_tolerates_non_numeric_lines) {
    char tmpl[] = "r4d_hy4_kfd_XXXXXX";
    char* root = mkdtemp(tmpl);
    REQUIRE(root != nullptr);

    const std::string node0 = std::string(root) + "/0";
#ifdef _WIN32
    REQUIRE(_mkdir(node0.c_str()) == 0);
#else
    REQUIRE(mkdir(node0.c_str(), 0700) == 0);
#endif
    const std::string props = node0 + "/properties";
    FILE* f = std::fopen(props.c_str(), "w");
    REQUIRE(f != nullptr);
    std::fprintf(f, "cpu_cores_count 16\nmarketing_name Radeon Pro\ngfx_target_version 120001\n");
    std::fclose(f);
    CHECK_EQ(r4d_check_kfd_topology(root), RAD_OK);

    f = std::fopen(props.c_str(), "w");
    REQUIRE(f != nullptr);
    std::fprintf(f, "marketing_name OldCard\ngfx_target_version 110000\n");
    std::fclose(f);
    CHECK_EQ(r4d_check_kfd_topology(root), RAD_E_UNSUPPORTED);

    std::remove(props.c_str());
    rmdir(node0.c_str());
    rmdir(root);
}

RAD_TEST_MAIN()
