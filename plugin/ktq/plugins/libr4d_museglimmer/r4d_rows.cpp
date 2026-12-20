// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_rows.cpp -- op schemas, kernel rows, and ABI 51 exports for libr4d_museglimmer.
 *
 * Pure host C++ (no <hip/hip_runtime.h>), so host claim tests and schema checks build without ROCm.
 * Exports 6 chained RDNA 4 (gfx1201) ops accelerating Meta Muse Glimmer 1.0 / 1.5:
 *   - muse_qk_norm_rope_kv:  weightless Q/K RMSNorm (q_mult=3.87) + optional NeoX RoPE + KV store
 *   - muse_sigmoid_mul:      fused sigmoid(gate) * attn_out (BF16)
 *   - muse_post_norm_add:    fused post-norm(1e-8) + residual add
 *   - muse_sandwich_norm:    fused post-norm(1e-8) + residual add + next pre-norm(1e-5)
 *   - muse_ar_post_norm_add: TP2 collective AR (exact/wht6) + post-norm(1e-8) + residual add
 *   - muse_ar_sandwich_norm: TP2 collective AR (exact/wht6) + post-norm(1e-8) + add + pre-norm(1e-5)
 */

#include "r4d_plugin.h"
#include "rad_abi_layout.h"

#ifndef _WIN32
#include <dirent.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define ROW(a) (a), (int)(sizeof(a) / sizeof((a)[0]))
#define SCHEMA(op, p, o, doc) { (op), ROW(p), ROW(o), (doc) }
#define NOTUNE nullptr, 0, nullptr

#define P_INT(k)  { (k), RAD_P_INT, RAD_REQUIRED, 0 }
#define P_INTO(k) { (k), RAD_P_INT, RAD_OPTIONAL, 0 }
#define P_F64(k)  { (k), RAD_P_F64, RAD_REQUIRED, 0 }
#define P_F64O(k) { (k), RAD_P_F64, RAD_OPTIONAL, 0 }
#define P_STR(k)  { (k), RAD_P_STR, RAD_REQUIRED, 0 }

#define C_GE(k, v) { (k), RAD_C_GE, (long long)(v), nullptr }
#define C_LE(k, v) { (k), RAD_C_LE, (long long)(v), nullptr }
#define C_EQ(k, v) { (k), RAD_C_EQ, (long long)(v), nullptr }
#define C_IN(k, s) { (k), RAD_C_IN, 0, (s) }
#define C_P2P      C_EQ(RAD_FACT_P2P, 1)

/* ==================================================================================== schemas */

static const RadParamSpec pMuseQkNormRopeKv[] = {
    P_INT("M"),
    P_INT("head_dim"),
    P_INT("n_head"),
    P_INT("n_head_kv"),
    P_INT("block_size"),
    P_F64("eps"),
    P_F64("q_mult"),
    P_INT("rotary_dim"),
    P_STR("kv_dtype"),
    P_F64O("theta"),
    P_F64O("scale"),
    P_F64O("yarn_factor"),
    P_F64O("yarn_low"),
    P_F64O("yarn_high"),
    P_F64O("yarn_magnitude"),
    P_F64O("k_scale"),
    P_F64O("v_scale"),
};
static const RadOperandSpec oMuseQkNormRopeKv[] = {
    { "q",            RAD_OPD_INOUT, 0 },
    { "k",            RAD_OPD_INOUT, 0 },
    { "v",            RAD_OPD_IN,    0 },
    { "positions",    RAD_OPD_IN,    1 },
    { "slot_mapping", RAD_OPD_IN,    0 },
    { "kv_cache",     RAD_OPD_INOUT, 0 },
};

static const RadParamSpec pMuseSigmoidMul[] = {
    P_INT("M"),
    P_INT("n"),
    P_STR("dtype"),
};
static const RadOperandSpec oMuseSigmoidMul[] = {
    { "a", RAD_OPD_IN,  0 },
    { "g", RAD_OPD_IN,  0 },
    { "y", RAD_OPD_OUT, 0 },
};

static const RadParamSpec pMusePostNormAdd[] = {
    P_INT("M"),
    P_INT("n"),
    P_F64("eps"),
    P_F64("wadd"),
    P_STR("dtype"),
};
static const RadOperandSpec oMusePostNormAdd[] = {
    { "x",      RAD_OPD_INOUT,  0 },
    { "branch", RAD_OPD_IN,     0 },
    { "w_post", RAD_OPD_WEIGHT, 0 },
};

static const RadParamSpec pMuseSandwichNorm[] = {
    P_INT("M"),
    P_INT("n"),
    P_F64("post_eps"),
    P_F64("pre_eps"),
    P_F64("wadd"),
    P_STR("dtype"),
};
static const RadOperandSpec oMuseSandwichNorm[] = {
    { "x",      RAD_OPD_INOUT,  0 },
    { "branch", RAD_OPD_IN,     0 },
    { "w_post", RAD_OPD_WEIGHT, 0 },
    { "w_pre",  RAD_OPD_WEIGHT, 0 },
    { "h_out",  RAD_OPD_OUT,    0 },
};

static const RadParamSpec pMuseArPostNormAdd[] = {
    P_INT("world_size"),
    P_INT("M"),
    P_INT("n"),
    P_F64("post_eps"),
    P_F64("wadd"),
    P_STR("dtype"),
    P_INTO("exact"),
    P_INTO("min_bytes"),
};
static const RadOperandSpec oMuseArPostNormAdd[] = {
    { "x",      RAD_OPD_INOUT,  0 },
    { "branch", RAD_OPD_IN,     0 },
    { "w_post", RAD_OPD_WEIGHT, 0 },
};

static const RadParamSpec pMuseArSandwichNorm[] = {
    P_INT("world_size"),
    P_INT("M"),
    P_INT("n"),
    P_F64("post_eps"),
    P_F64("pre_eps"),
    P_F64("wadd"),
    P_STR("dtype"),
    P_INTO("exact"),
    P_INTO("min_bytes"),
};
static const RadOperandSpec oMuseArSandwichNorm[] = {
    { "x",      RAD_OPD_INOUT,  0 },
    { "branch", RAD_OPD_IN,     0 },
    { "w_post", RAD_OPD_WEIGHT, 0 },
    { "w_pre",  RAD_OPD_WEIGHT, 0 },
    { "h_out",  RAD_OPD_OUT,    0 },
};

static const RadOpSchema kSchemas[] = {
    SCHEMA("muse_qk_norm_rope_kv", pMuseQkNormRopeKv, oMuseQkNormRopeKv,
           "Fused weightless Q/K RMSNorm (q_mult=3.87) + optional NeoX RoPE (with YaRN) + paged "
           "KV cache store (bf16, i8, or f8e4m3) in one chained launch for Muse Glimmer."),
    SCHEMA("muse_sigmoid_mul", pMuseSigmoidMul, oMuseSigmoidMul,
           "Chained vectorized y = bf16(a * bf16(sigmoid(g))) for Muse Glimmer gated attention."),
    SCHEMA("muse_post_norm_add", pMusePostNormAdd, oMusePostNormAdd,
           "Chained centered post-RMSNorm + residual add x = bf16(x + bf16(rmsnorm(branch)))."),
    SCHEMA("muse_sandwich_norm", pMuseSandwichNorm, oMuseSandwichNorm,
           "Chained Gemma-2 sandwich junction: post-RMSNorm(post_eps) + residual add + "
           "next pre-RMSNorm(pre_eps) in one launch (h_out may alias branch)."),
    SCHEMA("muse_ar_post_norm_add", pMuseArPostNormAdd, oMuseArPostNormAdd,
           "Chained TP2 collective all-reduce (exact BF16 or WHT6 wire) fused with centered "
           "post-RMSNorm(post_eps) + residual add into x."),
    SCHEMA("muse_ar_sandwich_norm", pMuseArSandwichNorm, oMuseArSandwichNorm,
           "Chained TP2 collective all-reduce (exact BF16 or WHT6 wire) fused with centered "
           "post-RMSNorm(post_eps) + residual add + next pre-RMSNorm(pre_eps) in one launch."),
};

/* ==================================================================================== kernels */

static const RadConstraint cMuseQkNormRopeKv[] = {
    C_GE("M", 1),
    C_EQ("head_dim", 128),
    C_GE("n_head", 1),
    C_GE("n_head_kv", 1),
    C_GE("block_size", 1),
    C_IN("kv_dtype", "bf16,i8,f8e4m3"),
};

static const RadConstraint cMuseSigmoidMul[] = {
    C_GE("M", 1),
    C_GE("n", 1),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cMusePostNormAdd[] = {
    C_GE("M", 1),
    C_GE("n", 1),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cMuseSandwichNorm[] = {
    C_GE("M", 1),
    C_GE("n", 1),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cMuseArPostNormAdd[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 1),
    C_LE("M", 64),
    C_GE("n", 64),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cMuseArSandwichNorm[] = {
    C_EQ("world_size", 2),
    C_P2P,
    C_GE("M", 1),
    C_LE("M", 64),
    C_GE("n", 64),
    C_IN("dtype", "bf16"),
};

static const RadKernelInfo kKernels[] = {
    /* 0 */
    { "muse_qk_norm_rope_kv_h128", "muse_qk_norm_rope_kv", "attn",
      "Chained weightless Q/K RMSNorm + optional NeoX RoPE + paged KV store (head_dim=128)",
      "head_dim=128, bf16 Q/K/V, bf16/i8/f8e4m3 KV cache, rotary_dim 0 or 128",
      "Bit-exact to rmsnorm(q, mult) + rmsnorm(k) + rope(neox) + kv_store",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseQkNormRopeKv), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_qk_norm_rope_kv, nullptr, nullptr, nullptr,
      r4d_shape_muse_qk_norm_rope_kv, nullptr, nullptr, 0 },
    /* 1 */
    { "muse_sigmoid_mul_bf16", "muse_sigmoid_mul", "elem",
      "Chained vectorized sigmoid(gate) * attn_out (BF16)",
      "M >= 1, n >= 1, bf16",
      "Bit-exact to sigmoid + mul; replaces 2 launches at T=2..16 verify",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseSigmoidMul), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_sigmoid_mul, nullptr, nullptr, nullptr,
      r4d_shape_muse_sigmoid_mul, nullptr, nullptr, 0 },
    /* 2 */
    { "muse_post_norm_add_bf16", "muse_post_norm_add", "norm",
      "Chained centered post-RMSNorm + residual add (BF16)",
      "M >= 1, n >= 1, bf16 x/branch, f32/bf16 gain",
      "Bit-exact 256-lane fold to rmsnorm(post_eps, wadd=1) + add",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMusePostNormAdd), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_post_norm_add, nullptr, nullptr, nullptr,
      r4d_shape_muse_post_norm_add, nullptr, nullptr, 0 },
    /* 3 */
    { "muse_sandwich_norm_bf16", "muse_sandwich_norm", "norm",
      "Chained Gemma-2 sandwich norm: post-norm + add + next pre-norm (BF16)",
      "M >= 1, n >= 1, bf16 x/branch/h_out, f32/bf16 gains",
      "Bit-exact 256-lane fold; replaces 3 launches at T=2..16 verify with zero dynamic LDS",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseSandwichNorm), NOTUNE,
      nullptr, nullptr, r4d_rad_muse_sandwich_norm, nullptr, nullptr, nullptr,
      r4d_shape_muse_sandwich_norm, nullptr, nullptr, 0 },
    /* 4 */
    { "muse_ar_post_norm_add_2rank_bf16", "muse_ar_post_norm_add", "ar",
      "Chained TP2 collective AR (exact/wht6) + centered post-RMSNorm + residual add",
      "world_size=2, M 1..64, n >= 64 (n % 64 == 0), bf16",
      "Eliminates unchained AR chain break and fuses post-norm + residual add",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseArPostNormAdd), NOTUNE,
      r4d_rad_muse_ar_init, r4d_rad_muse_ar_fini,
      r4d_rad_muse_ar_post_norm_add, nullptr, nullptr, nullptr,
      r4d_shape_muse_ar_post_norm_add, nullptr, nullptr, 0 },
    /* 5 */
    { "muse_ar_sandwich_norm_2rank_bf16", "muse_ar_sandwich_norm", "ar",
      "Chained TP2 collective AR (exact/wht6) + post-RMSNorm + add + next pre-RMSNorm",
      "world_size=2, M 1..64, n >= 64 (n % 64 == 0), bf16",
      "Replaces 4 launches (AR + post + add + pre) with 1 chained collective launch at T=2..16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_MUSEGLIMMER,
      ROW(cMuseArSandwichNorm), NOTUNE,
      r4d_rad_muse_ar_init, r4d_rad_muse_ar_fini,
      r4d_rad_muse_ar_sandwich_norm, nullptr, nullptr, nullptr,
      r4d_shape_muse_ar_sandwich_norm, nullptr, nullptr, 0 },
};

/* ==================================================================================== exports */

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr4d_museglimmer",
    "0.1.0",
    "RDNA4 (gfx1201) OOT delta kernel library for Meta Muse Glimmer 1.0 / 1.5",
    "gfx1201",
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }

extern "C" int r4d_museglimmer_check_kfd_topology(const char* root) {
    if (!root || !*root) return RAD_OK;
#ifdef _WIN32
    /* Brilliance: Windows has no KFD sysfs topology; the loader's gfx12 target check stands. */
    return RAD_OK;
#else
    DIR* d = opendir(root);
    if (!d) return RAD_OK;
    int card = 0;
    int gfx12 = 0;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        char path[512];
        const int n = std::snprintf(path, sizeof path, "%s/%s/properties", root, e->d_name);
        if (n <= 0 || (size_t)n >= sizeof path) continue;
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        char line[512];
        while (std::fgets(line, sizeof line, f) != nullptr) {
            char key[64];
            unsigned long long v = 0;
            if (std::sscanf(line, "%63s %llu", key, &v) != 2) continue;
            if (std::strcmp(key, "gfx_target_version") != 0 || v == 0) continue;
            card = 1;
            if (v >= 120000ull && v < 130000ull) gfx12 = 1;
        }
        std::fclose(f);
    }
    closedir(d);
    if (card && !gfx12) {
        std::fprintf(stderr,
                     "libr4d_museglimmer: requires AMD RDNA4 (gfx12xx); refusing to load\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
#endif
}

extern "C" int rad_plugin_open(void) {
    return r4d_museglimmer_check_kfd_topology("/sys/class/kfd/kfd/topology/nodes");
}

extern "C" int rad_kernel_schema_count(void) {
    return (int)(sizeof(kSchemas) / sizeof(kSchemas[0]));
}

extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    if (i < 0 || i >= rad_kernel_schema_count()) return nullptr;
    return &kSchemas[i];
}

/* ================================================================================= host twins */

namespace {

struct HostTwin {
    RadKernelInfo              info;
    std::string                name, computes, shape;
    std::vector<RadConstraint> c;
};

RadInitFn host_init_for(RadInitFn f) {
    if (f == r4d_rad_muse_ar_init) return r4d_rad_muse_ar_host_init;
    return nullptr;
}

std::string replaced(std::string s, const char* from, const char* to) {
    const size_t at = s.find(from);
    if (at != std::string::npos) s.replace(at, std::strlen(from), to);
    return s;
}

const std::vector<HostTwin>& host_twins() {
    static const std::vector<HostTwin> v = [] {
        std::vector<HostTwin> t;
        for (const RadKernelInfo& k : kKernels) {
            const RadInitFn init = host_init_for(k.init);
            if (!init) continue;
            HostTwin h;
            h.c.assign(k.constraints, k.constraints + k.n_constraints);
            int p2p = 0;
            for (RadConstraint& c : h.c) {
                if (!std::strcmp(c.key, RAD_FACT_P2P) && c.op == RAD_C_EQ && c.ival == 1) {
                    c.ival = 0;
                    ++p2p;
                }
            }
            if (p2p != 1) continue;
            h.info = k;
            h.info.init = init;
            h.name = std::string(k.name) + "_host";
            h.computes = k.computes;
            if (h.computes.find("TP2 collective AR") != std::string::npos)
                h.computes = replaced(h.computes, "TP2 collective AR", "TP2 host-mailbox AR");
            else
                h.computes += ", exchanged through a pinned host-memory mailbox";
            h.shape = std::string(k.shape) + ", no peer access needed";
            t.push_back(std::move(h));
        }
        for (HostTwin& h : t) {
            h.info.name          = h.name.c_str();
            h.info.computes      = h.computes.c_str();
            h.info.shape         = h.shape.c_str();
            h.info.constraints   = h.c.data();
            h.info.n_constraints = (int)h.c.size();
        }
        return t;
    }();
    return v;
}

bool is_collective_kernel(const RadKernelInfo* k) {
    return k && (k->init == r4d_rad_muse_ar_init || k->init == r4d_rad_muse_ar_host_init);
}

}  /* namespace */

extern "C" int rad_kernel_count(void) {
    return (int)(sizeof(kKernels) / sizeof(kKernels[0])) + (int)host_twins().size();
}

extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    if (i < 0 || i >= rad_kernel_count()) return nullptr;
    const int n = (int)(sizeof(kKernels) / sizeof(kKernels[0]));
    if (i < n) return &kKernels[(size_t)i];
    return &host_twins()[(size_t)(i - n)].info;
}

extern "C" int rad_kernel_concurrent(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    return is_collective_kernel(k) ? 0 : 1;
}

extern "C" int rad_kernel_chain(int i) {
    return (i >= 0 && i < rad_kernel_count()) ? 2 : 0;
}

extern "C" int rad_kernel_collective(int i) {
    return is_collective_kernel(rad_kernel_at(i)) ? 1 : 0;
}
