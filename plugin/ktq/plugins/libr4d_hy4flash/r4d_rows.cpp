// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Pearcenator and the RadianceTP4-Lab contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
/* Windows ABI 53. Register the five Hy4 operations missing from libr4d.
 * Stock handles the checked reduction and the separate iHC junction. */

#include "r4d_plugin.h"
#include "rad_abi_layout.h"

#include <dirent.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define ROW(a)   (a), (int)(sizeof(a) / sizeof((a)[0]))
#define NELEM(a) ((int)(sizeof(a) / sizeof((a)[0])))

#define P_INT(k)   { (k), RAD_P_INT, RAD_REQUIRED }
#define P_INTO(k)  { (k), RAD_P_INT, RAD_OPTIONAL }
#define P_STR(k)   { (k), RAD_P_STR, RAD_REQUIRED }
#define P_STRO(k)  { (k), RAD_P_STR, RAD_OPTIONAL }
#define P_F64(k)   { (k), RAD_P_F64, RAD_REQUIRED }
#define P_F64O(k)  { (k), RAD_P_F64, RAD_OPTIONAL }

#define C_EQ(k, v)  { (k), RAD_C_EQ,  (long long)(v), nullptr }
#define C_LE(k, v)  { (k), RAD_C_LE,  (long long)(v), nullptr }
#define C_GE(k, v)  { (k), RAD_C_GE,  (long long)(v), nullptr }
#define C_DIV(k, v) { (k), RAD_C_DIV, (long long)(v), nullptr }
#define C_IN(k, s)  { (k), RAD_C_IN,  0, (s) }
#define C_P2P       C_EQ(RAD_FACT_P2P, 1)

#define SCHEMA(op, p, o, doc) { (op), ROW(p), ROW(o), (doc) }
#define NOTUNE                nullptr, 0, nullptr

/* ==================================================================================== schemas */
/* Every stock op schema below matches Radiance v2.13.0 abi/rad_op_schemas.h verbatim (0 disagree). */

static const RadParamSpec pMnDtype[] = {
    P_INT("M"), P_INT("n"), P_STR("dtype"),
};

static const RadOperandSpec oQuantActFp8[] = {
    { "x",     RAD_OPD_IN,  0 },
    { "q",     RAD_OPD_OUT, 0 },
    { "scale", RAD_OPD_OUT, 0 },
};

static const RadParamSpec pRowTopk[] = {
    P_INT("M"), P_INT("N"), P_INT("R"), P_INTO("vocab_off"), P_STR("dtype"),
};
static const RadOperandSpec oRowTopk[] = {
    { "x",     RAD_OPD_IN,  0 },
    { "idx",   RAD_OPD_OUT, 0 },
    { "val",   RAD_OPD_OUT, 0 },
    { "pairs", RAD_OPD_OUT, 1 },
};

static const RadParamSpec pHy4KvStore[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head_kv"), P_INT("block_size"),
    P_STR("kv_dtype"), P_F64O("k_scale"), P_F64O("v_scale"), P_INTO("rope_dim"),
};
static const RadOperandSpec oKvStore[] = {
    { "k",            RAD_OPD_IN,    0 },
    { "v",            RAD_OPD_IN,    0 },
    { "slot_mapping", RAD_OPD_IN,    0 },
    { "kv_cache",     RAD_OPD_INOUT, 0 },
};
static const RadOperandSpec oKvStoreStreamed[] = {
    { "k",            RAD_OPD_IN,    0 },
    { "v",            RAD_OPD_IN,    0 },
    { "slot_mapping", RAD_OPD_IN,    0 },
    { "kv_cache",     RAD_OPD_INOUT, 0 },
    { "res",          RAD_OPD_INOUT, 0 },
    { "host",         RAD_OPD_INOUT, 0 },
    { "slot_block",   RAD_OPD_INOUT, 1 },
};

static const RadParamSpec pHy4QsaSelect[] = {
    P_INT("M"), P_INT("blocks"), P_INT("topk"), P_INT("ratio"), P_INT("seqs"),
    P_INTO("signed"), P_INTO("own"),
};
static const RadOperandSpec oQsaSelect[] = {
    { "score",   RAD_OPD_IN,  0 },
    { "bt",      RAD_OPD_IN,  0 },
    { "nc",      RAD_OPD_IN,  0 },
    { "pos",     RAD_OPD_IN,  0 },
    { "cu",      RAD_OPD_IN,  0 },
    { "sel",     RAD_OPD_OUT, 0 },
    { "nsel",    RAD_OPD_OUT, 0 },
    { "seqused", RAD_OPD_OUT, 0 },
};

static const RadOpSchema kSchemas[] = {
    SCHEMA("dsa_query_i8", pMnDtype, oQuantActFp8,
           "dsa_query in INT8 form: normalized Hadamard in f32, symmetric int8 codes at an f32 scale max(amax, 1e-4) / 127 per query head row."),
    SCHEMA("hy4_kv_store", pHy4KvStore, oKvStore,
           "Hy4-flash int8 latent KV store with rope_dim."),
    SCHEMA("kv_store_streamed", pHy4KvStore, oKvStoreStreamed,
           "Streamed KV store with optional rope_dim and slot_block claim."),
    SCHEMA("hy4_qsa_select", pHy4QsaSelect, oQsaSelect,
           "Hy4-flash sparse indexer page select with optional own-block append."),
    SCHEMA("cast_row_topk", pRowTopk, oRowTopk,
           "row_topk over an f32 plane rounded to bf16 on read without materializing a bf16 buffer."),

};

/* ================================================================================ constraints */

static const RadConstraint cDsaQuery[] = {
    C_GE("M", 1), C_LE("M", 2147483644), C_EQ("n", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cKvStoreI8[] = {
    C_GE("block_size", 1), C_DIV("head_dim", 4), C_LE("head_dim", 1024), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cKvStoreStreamedI8[] = {
    C_GE("block_size", 1), C_DIV("head_dim", 4), C_LE("head_dim", 1024), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cQsaSelect[] = {
    C_GE("blocks", 1), C_GE("topk", 1), C_GE("ratio", 1),
};
static const RadConstraint cCastRowTopK[] = {
    C_DIV("N", 8), C_GE("M", 1), C_GE("R", 1), C_LE("R", 32), C_IN("dtype", "f32"),
};
static const int64_t kTopkNch[] = { 0, 1024, 2048, 4096 };
static const int64_t kTopkPt1[] = { 2, 4, 8, 16 };
static const RadTunable tTopk[] = {
    { "nch", kTopkNch, NELEM(kTopkNch), 0, "requested chunk width in columns; 0 = derive from R and N" },
    { "pt1", kTopkPt1, NELEM(kTopkPt1), 8, "stage-1 partial depth in waves" },
};

static const int64_t kMlaKvMb[]    = { 0, 1, 2, 4, 8 };
static const int64_t kMlaKvStage[] = { 0, 1 };
static const RadTunable tMlaKv[] = {
    { "mb",    kMlaKvMb,    NELEM(kMlaKvMb),    0, "16-token tiles per kv_b fragment; 0 = by M" },
    { "stage", kMlaKvStage, NELEM(kMlaKvStage), 0, "expand at four token tiles: 0 = LDS staged, 1 = direct" },
};

static const int64_t kMlaSinkHg[] = { 0, 1, 2, 4 };
static const int64_t kMlaSinkKb[] = { 1, 2 };
static const RadTunable tMlaSink[] = {
    { "hg", kMlaSinkHg, NELEM(kMlaSinkHg), 0, "sixteen-head groups per workgroup; 0 = auto" },
    { "kb", kMlaSinkKb, NELEM(kMlaSinkKb), 1, "key buffers in LDS: 1 = <32 KiB 2 WG/CU default, 2 = double-buffered" },
};

/* ================================================================================= kernel table */

static const RadKernelInfo kKernels[] = {
    { "dsa_query_i8", "dsa_query_i8", "attn",
      "normalized index queries as int8 in wave-local registers",
      "n=128; flattened heads and pitched rows",
      "bf16 input, int8 codes and f32 scale amax / 127",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cDsaQuery), NOTUNE,
      nullptr, nullptr, r4d_rad_dsa_query_i8, nullptr, nullptr, nullptr,
      r4d_shape_dsa_query_i8 },
    { "hy4_kv_store_i8", "hy4_kv_store", "attn",
      "Hy4-flash int8 latent KV store with rope_dim",
      "kv_dtype i8, head_dim multiple of 4, <= 1024",
      "bf16 k / v, int8 rotated latent cache, i32 slot mapping",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cKvStoreI8), NOTUNE,
      nullptr, nullptr, r4d_rad_kv_store_i8, nullptr, nullptr, nullptr,
      r4d_shape_kv_store },
    { "hy4_kv_store_streamed_i8", "kv_store_streamed", "attn",
      "Hy4-flash streamed int8 latent KV store with rope_dim",
      "kv_dtype i8, head_dim multiple of 4, <= 1024",
      "bf16 k / v, int8 mirror and ring, i32 slot mapping, residency map, and optional slot_block",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cKvStoreStreamedI8), NOTUNE,
      nullptr, nullptr, r4d_rad_kv_store_streamed, nullptr, nullptr, nullptr,
      r4d_shape_kv_store_streamed },
    { "hy4_qsa_select_bf16", "hy4_qsa_select", "attn",
      "Hy4-flash sparse indexer page select with own-block append",
      "blocks > 0, topk > 0, ratio > 0, seqs > 0",
      "f32 scores, i32 block table, n_ctx, pos, cu -> i32 sel, nsel, seqused",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cQsaSelect), NOTUNE,
      nullptr, nullptr, r4d_rad_qsa_select, nullptr, nullptr, nullptr,
      r4d_shape_qsa_select },
    { "cast_rowtopk_f32", "cast_row_topk", "select",
      "row_topk over an f32 matrix rounded to bf16 on read in one or two launches",
      "any M, N multiple of 8, R 1..32; one launch at R <= 16, two above",
      "f32 in, bf16-rounded f32 values + i32 columns out",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cCastRowTopK), ROW(tTopk), nullptr,
      nullptr, nullptr, r4d_rad_cast_rowtopk, r4d_rad_rowtopk_scratch, nullptr, nullptr,
      r4d_shape_row_topk },

};

/* =================================================================================== exports */

#ifndef KTQ_BUILD_TARGET
#define KTQ_BUILD_TARGET "host"  // schema probe
#endif
static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr4d_hy4flash",
    "0.6.0",
    "Hy4 KTQ INT8 index queries and KV stores, QSA selection and cast_row_topk",
    KTQ_BUILD_TARGET,
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }

/* Stay loaded when no KFD GPU node exists (host tools and build checks) or when at least one
 * gfx12 GPU node is present; refuse only when KFD lists GPUs and none is gfx12. */
extern "C" int r4d_check_kfd_topology(const char* root) {
    if (!root || !*root) return RAD_OK;
    DIR* d = opendir(root);
    if (!d) return RAD_OK;
    bool card = false, gfx12 = false;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        const std::string path = std::string(root) + "/" + e->d_name + "/properties";
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        char line[256];
        while (std::fgets(line, sizeof line, f) != nullptr) {
            char key[64];
            unsigned long long v = 0;
            if (std::sscanf(line, "%63s %llu", key, &v) != 2) continue;
            if (std::strcmp(key, "gfx_target_version") != 0 || v == 0) continue;
            card = true;
            if (v >= 120000ull && v < 130000ull) gfx12 = true;
        }
        std::fclose(f);
    }
    closedir(d);
    return card && !gfx12 ? RAD_E_UNSUPPORTED : RAD_OK;
}

extern "C" int rad_plugin_open(void) {
    return r4d_check_kfd_topology("/sys/class/kfd/kfd/topology/nodes");
}

extern "C" int rad_kernel_schema_count(void) {
    return (int)(sizeof(kSchemas) / sizeof(kSchemas[0]));
}
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    if (i < 0 || i >= rad_kernel_schema_count()) return nullptr;
    return &kSchemas[i];
}

extern "C" int rad_kernel_count(void) { return NELEM(kKernels); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return i >= 0 && i < rad_kernel_count() ? &kKernels[i] : nullptr;
}
extern "C" int rad_kernel_concurrent(int i) { return rad_kernel_at(i) != nullptr; }
extern "C" int rad_kernel_chain(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    return k && std::strcmp(k->name, "dsa_query_i8") != 0 ? 2 : 0;
}
extern "C" int rad_kernel_collective(int) { return 0; }

/* ========================================================================= tuned config access */

static int64_t tune_i(const RadArgs* a, const RadTunable* tab, int n, const char* key) {
    long long v = 0;
    if (rad_args_geti(a, key, &v)) return (int64_t)v;
    for (int i = 0; i < n; ++i)
        if (!std::strcmp(tab[i].key, key)) return tab[i].deflt;
    return 0;
}
#define TUNE(a, tab, key) ((int)tune_i((a), (tab), NELEM(tab), (key)))

extern "C" void r4d_cfg_topk(const RadArgs* a, R4dTopkCfg* out) {
    out->rc  = 0;
    out->nch = TUNE(a, tTopk, "nch");
    out->pt1 = TUNE(a, tTopk, "pt1");
}

/* Dispatch log globals referenced by common/r4d/r4d_emit.h. */
const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_cap = 0;
int          r4d_dispatch_n   = 0;
