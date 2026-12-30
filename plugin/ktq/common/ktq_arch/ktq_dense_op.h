// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance arch/common (v2.9.0), modified for KTQ.
#ifndef KTQ_DENSE_OP_H
#define KTQ_DENSE_OP_H

#include "ktqi_encoding.h"
#include "ktq_act.h"
#include "ktqi_abi.h"   /* AQ: ktqi_actq's operands, KTQI_AQ_* */
#include "ktqi_rerank.h"
#include "ktq_kernel_opts.h"   /* the model's kernel options (int8_verify) */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <climits>
#include <algorithm>
#include <initializer_list>
#include <rad_abi.h>
#include <rad_builder.h>
#include <arch/rad_linear.h>   /* the stock rotated-int8 (i8a8h) weight forms and views */
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace rad::ktq {

/* The dense op for KTQ weights (include/ktqi_encoding.h: any rate in 1/8 steps, mad), served by the
 * ktqi kernel library (include/ktqi_abi.h). */
constexpr const char* kKtqiDenseOp = KTQI_OP_NT;
#ifndef KTQI_OP_PREP
#define KTQI_OP_PREP "ktqi_nt_prep"
#endif
constexpr const char* kKtqiNtPrepOp = KTQI_OP_PREP;

/* Context tag printed in stderr diagnostics; set per declare via KtqActScope. */
inline const char*& ktq_log_tag() { static thread_local const char* tag = "ktq"; return tag; }

/* Holds declared weight handles for a KTQ linear projection. */
struct KtqDenseWeight {
    rad_weight w_codes = 0;   /* ktqi: the record plane */
    rad_weight w_suh = 0;
    rad_weight w_svh = 0;
    rad_weight w_suh1 = 0;    /* optional, present when stacked */

    /* BF16 fallback if unquantized */
    rad_weight w_bf16 = 0;

    bool is_ktq = false;      /* a ktqi (or legacy exl3i) trellis weight with suh / svh, served by the dense op */
    bool is_ktqi = false;     /* the op is ktqi_dense (== is_ktq: ktqi is the only trellis scheme served) */
    int  r16 = 0;             /* ktqi: the rows are stored in R16 order (the head) */
    bool replicated = false;  /* ktqi, R16 at world > 1: an R16 head's rows are permuted in stored form, so a rank's
                               * vocab slice is not a slice of the record; the weight serves whole on every rank
                               * (the engine's whole-vocab logits layout, read from rank 0) */
    char rate[16] = "";       /* ktqi: the rate's canonical text */
    int bits = 4;
    int codebook = KTQI_CB_MAD;
    const char* cb_name = "mad";
    char act[KTQ_ACT_STR] = "f16";   /* the activation mode (ktq_act.h), from the container's metadata */
    int64_t codes_bytes = 0;         /* exact byte size of pf_weight() on this rank (for prefetch clamping) */

    /* A stock rotated-int8 / IQR trellis weight (ktq_i8_encoding: radiance's i8a8h form, int8 codes with a bf16 scale
     * a (row, 128 of K) under fwht128, IQ8R's u8 scale a (row, 256) under a bf16 one a row, or W8hForm::Trellis
     * u5/u6/u7 MAD trellis under fwht128), read by stock gemm_nt_q (i8a8h) over the rotated int8 activation pair its
     * shared-input group's KtqI8In writes once from the group's bf16 input. */
    bool is_i8 = false;
    rad_weight w_i8 = 0, w_i8_scale = 0;   /* the codes view and the scale view (rad_linear.h decl_w8h_views) */
    int64_t i8_group = 0;                  /* the scale group along K, which the activation pair shares */
    int64_t i8_w_rb = 0;                   /* trellis tcq_rb row-block scale stride (0 when per-row / non-rb) */
    int64_t rows = 0;                      /* logical rows declared on this rank (or whole replicated head rows) */
    int64_t span_lo = 0;                   /* row-span start in container rows when spanned RAD_SHARD_ROW (else 0) */
    rad_buf i8_q8 = 0, i8_s8 = 0;          /* the activation pair, set by the group's KtqI8In::declare */
    const char* name = nullptr;            /* the logical weight's name, for refusals */

    /* The primary weight handle read from memory during decode, for prefetch_beside. */
    rad_weight pf_weight() const { return is_ktq ? w_codes : is_i8 ? w_i8 : w_bf16; }

    /* Clamped prefetch byte count for pf_weight(): KTQI_DT_TILES has rad_dtype_bits() == 0 so
     * libr4d's prefetch cannot self-clamp past the end of the weight buffer. */
    int64_t pf_bytes(int64_t max_bytes) const {
        return codes_bytes > 0 && codes_bytes < max_bytes ? codes_bytes : max_bytes;
    }
};

/* A codebook on the int8 grid (mad): only grid codebooks take a8g128 / producer-quantized int8 rows. */
inline bool ktq_grid_cb(int cb) { return cb == KTQI_CB_MAD; }
inline bool ktq_f16_or_fp8_cb(int cb) { return cb == KTQI_CB_MAD || cb == KTQI_CB_CUB; }
inline bool ktq_act_is_fp8_str(const char* act) { return act && std::strncmp(act, "fp8", 3) == 0; }
inline bool ktq_act_is_i8_str(const char* act) { return act && std::strncmp(act, "i8", 2) == 0; }
inline bool ktq_act_is_twopass_prefill_str(const char* act) {
    return ktq_act_is_fp8_str(act) || ktq_act_is_i8_str(act);
}

/* The container metadata the weights' activation modes are read from (ktq_act.h keys), set for the length of one
 * declare by KtqActScope: the block helpers declare weights without the model metadata in hand. */
inline const RadModelMeta*& ktq_act_meta() { static thread_local const RadModelMeta* m = nullptr; return m; }
struct KtqActScope {
    const RadModelMeta* prev_meta = nullptr;
    const char* prev_tag = nullptr;
    explicit KtqActScope(const RadModelMeta* m, const char* tag = "ktq")
        : prev_meta(ktq_act_meta()), prev_tag(ktq_log_tag()) {
        ktq_act_meta() = m;
        ktq_log_tag() = tag ? tag : "ktq";
    }
    ~KtqActScope() {
        ktq_act_meta() = prev_meta;
        ktq_log_tag() = prev_tag;
    }
    KtqActScope(const KtqActScope&) = delete;
    KtqActScope& operator=(const KtqActScope&) = delete;
};

inline bool ktq_is_head_or_score_weight(const char* name) {
    if (!name) return false;
    auto ends_with = [](const char* s, const char* suf) -> bool {
        const size_t n = std::strlen(s), m = std::strlen(suf);
        return n >= m && std::memcmp(s + (n - m), suf, m) == 0 &&
               (n == m || s[n - m - 1] == '.');
    };
    return ends_with(name, "output.weight") ||
           ends_with(name, "lm_head.weight") ||
           ends_with(name, "draft_head.weight") ||
           ends_with(name, "rerank_head.weight") ||
           ends_with(name, "score.weight");
}

/* Refuse a ktqi-encoded weight where a plugin requires plain BF16/F32 (for example token_embd or ssm_dt). */
inline int ktq_check_not_ktqi(RadBuilder* b, const char* name, const char* tag = nullptr,
                              const char* reason = "BF16/F32") {
    RadEncoding enc{};
    if (b && name && rad_weight_encoding(b, name, &enc, nullptr, nullptr) == RAD_OK &&
        ktqi_encoding_is(&enc)) {
        std::fprintf(stderr, "radiance: %s: '%s' must remain %s, not ktqi\n",
                     (tag && *tag) ? tag : ktq_log_tag(), name,
                     (reason && *reason) ? reason : "BF16/F32");
        return RAD_E_DTYPE;
    }
    return RAD_OK;
}

inline bool ktq_is_ffn_weight(const char* name) {
    if (!name) return false;
    return std::strstr(name, "ffn_gate") != nullptr || std::strstr(name, "ffn_up") != nullptr ||
           std::strstr(name, "ffn_down") != nullptr;
}

inline int ktq_apply_prefill_env(const char* name, char* out) {
    const char* pre_env_name = "RADIANCE_KTQ_PREFILL";
    const char* pre_env = std::getenv("RADIANCE_KTQ_PREFILL");
    if (!pre_env || pre_env[0] == '\0') {
        pre_env_name = "RADIANCE_KTQ_FP8_PREFILL";
        pre_env = std::getenv("RADIANCE_KTQ_FP8_PREFILL");
    }
    if (!pre_env || pre_env[0] == '\0') {
        /* Default (unset): keep container mode (f16 stays exact f16; explicit RADIANCE_KTQ_PREFILL=i8g128 opts in). */
        return RAD_OK;
    }
    if (std::strcmp(pre_env, "0") != 0 &&
        std::strcmp(pre_env, "off") != 0 && std::strcmp(pre_env, "f16") != 0) {
        char mode_buf[32];
        bool ffn_only = false;
        const char* colon = std::strchr(pre_env, ':');
        if (colon) {
            if (std::strcmp(colon, ":ffn") != 0 || (size_t)(colon - pre_env) >= sizeof mode_buf) {
                std::fprintf(stderr,
                             "radiance: %s: %s='%s': expected i8t, i8g<N>, fp8t, or fp8g<N> (optional :ffn, or off)\n",
                             ktq_log_tag(), pre_env_name, pre_env);
                return RAD_E_FORMAT;
            }
            const size_t n = (size_t)(colon - pre_env);
            std::memcpy(mode_buf, pre_env, n);
            mode_buf[n] = '\0';
            ffn_only = true;
        } else {
            if (std::strlen(pre_env) >= sizeof mode_buf) {
                std::fprintf(stderr,
                             "radiance: %s: %s='%s': expected i8t, i8g<N>, fp8t, or fp8g<N> (optional :ffn, or off)\n",
                             ktq_log_tag(), pre_env_name, pre_env);
                return RAD_E_FORMAT;
            }
            std::strcpy(mode_buf, pre_env);
        }
        KtqAct a_env{};
        if (ktq_act_parse(mode_buf, &a_env) != 0 ||
            (a_env.kind != KTQ_ACT_FP8T && a_env.kind != KTQ_ACT_FP8G &&
             a_env.kind != KTQ_ACT_I8T && a_env.kind != KTQ_ACT_I8G)) {
            std::fprintf(stderr,
                         "radiance: %s: %s='%s': expected i8t, i8g<N>, fp8t, or fp8g<N> (optional :ffn, or off)\n",
                         ktq_log_tag(), pre_env_name, pre_env);
            return RAD_E_FORMAT;
        }
        if (std::strcmp(out, "f16") == 0 && !ktq_is_head_or_score_weight(name) &&
            (!ffn_only || ktq_is_ffn_weight(name))) {
            ktq_act_str(&a_env, out);
        }
    }
    return RAD_OK;
}

/* The mode of weight `name`: its key's value ("ktq.act.<name>", or legacy "exl3.act.<name>" until r0.9.0, issue #71),
 * "f16" when absent. When RADIANCE_KTQ_PREFILL (or compatibility alias RADIANCE_KTQ_FP8_PREFILL) is set to i8t, i8g<N>,
 * fp8t, or fp8g<N>, non-head weights whose container mode is "f16" upgrade to two-pass RDNA 4 INT8/FP8 prefill at
 * M >= 129 while keeping exact f16 at M <= 128. RAD_E_FORMAT for any value ktq_act.h does not parse. */
inline int ktq_act_of(const char* name, char* out) {
    char key[320];
    KtqAct a{};
    std::snprintf(out, KTQ_ACT_STR, "f16");
    const RadModelMeta* m = ktq_act_meta();
    if (m && ktq_act_key(name, key, sizeof key) == 0) {
        const char* v = rad_meta_gets(m, key, nullptr);
        bool from_legacy = false;
        if (!v) {
            char legacy_key[320];
            if (ktq_act_legacy_key(name, legacy_key, sizeof legacy_key) == 0) {
                v = rad_meta_gets(m, legacy_key, nullptr);
                if (v) {
                    std::snprintf(key, sizeof key, "%s", legacy_key);
                    from_legacy = true;
                }
            }
        }
        if (!v) {
            v = rad_meta_gets(m, "ktq.act.*", nullptr);
            if (v) std::snprintf(key, sizeof key, "ktq.act.*");
        }
        if (!v) {
            v = rad_meta_gets(m, "exl3.act.*", nullptr);
            if (v) {
                std::snprintf(key, sizeof key, "exl3.act.*");
                from_legacy = true;
            }
        }
        if (from_legacy) {
            static int warned_legacy_act = 0;
            if (__atomic_exchange_n(&warned_legacy_act, 1, __ATOMIC_RELAXED) == 0) {
                std::fprintf(stderr,
                             "radiance: %s: note: reading legacy 'exl3.act.*' activation metadata "
                             "(compatibility alias; will be removed in r0.9.0)\n",
                             ktq_log_tag());
            }
        }
        if (v) {
            if (ktq_act_parse(v, &a) != 0) {
                std::fprintf(stderr,
                             "radiance: %s: '%s' = '%s': not an activation mode (f16, a8t, a8g<N>, fp8t, fp8g<N>, i8t, i8g<N>)\n",
                             ktq_log_tag(), key, v);
                return RAD_E_FORMAT;
            }
            ktq_act_str(&a, out);
        }
    }
    return ktq_apply_prefill_env(name, out);
}

/* Single-plane shared-suh metadata check: returns 1/0 for explicit true/false on `key`, -1 if absent. */
inline int ktq_shared_suh_tri(const char* key) {
    const RadModelMeta* m = ktq_act_meta();
    if (!m || !key || !*key) return -1;
    const char* v = rad_meta_gets(m, key, nullptr);
    if (!v || !*v) return -1;
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "on") == 0)
        return 1;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0)
        return 0;
    return -1;
}

/* Single-plane shared-suh metadata check: returns true when the container explicitly declares
 * identical suh sign vectors for `site` (e.g. "ktq.shared_suh.blk.0.attn_qkv" or global
 * "ktq.shared_suh" / "ktq.shared_suh.*" set to "1" / "true" / "on"). */
inline bool ktq_shared_suh_of(const char* site) {
    if (site && *site) {
        char key[320];
        if (std::snprintf(key, sizeof key, "ktq.shared_suh.%s", site) < (int)sizeof key) {
            const int r = ktq_shared_suh_tri(key);
            if (r >= 0) return r == 1;
        }
    }
    const int r1 = ktq_shared_suh_tri("ktq.shared_suh");
    if (r1 >= 0) return r1 == 1;
    return ktq_shared_suh_tri("ktq.shared_suh.*") == 1;
}

/* Automatic fleet-wide shared-suh resolution for a multi-consumer group `ws` (no stacked w_suh1).
 * Precedence: per-weight ktq.shared_suh.<w->name> -> canonical site key (blk.<L>.attn_qkv or
 * blk.<L>.ffn_gate_up) -> global ktq.shared_suh / ktq.shared_suh.*. */
inline bool ktq_shared_suh_group(std::initializer_list<const KtqDenseWeight*> ws) {
    if (ws.size() < 2) return false;
    bool all_explicit_on = true;
    const char* first_name = nullptr;
    for (const KtqDenseWeight* w : ws) {
        if (!w || w->w_suh1) return false;
        if (!first_name && w->name && w->name[0]) first_name = w->name;
        if (w->name && w->name[0]) {
            char key[320];
            if (std::snprintf(key, sizeof key, "ktq.shared_suh.%s", w->name) < (int)sizeof key) {
                const int r = ktq_shared_suh_tri(key);
                if (r == 0) return false;
                if (r != 1) all_explicit_on = false;
            } else {
                all_explicit_on = false;
            }
        } else {
            all_explicit_on = false;
        }
    }
    if (all_explicit_on) return true;
    if (first_name) {
        const char* qdot = std::strstr(first_name, ".attn_q");
        if (qdot) {
            char key[320];
            const size_t pfx = (size_t)(qdot - first_name);
            if (pfx + 32 < sizeof key) {
                std::snprintf(key, sizeof key, "ktq.shared_suh.%.*s.attn_qkv", (int)pfx, first_name);
                const int r = ktq_shared_suh_tri(key);
                if (r >= 0) return r == 1;
            }
        }
        const char* fdot = std::strstr(first_name, ".ffn_gate");
        if (fdot) {
            char key[320];
            const size_t pfx = (size_t)(fdot - first_name);
            if (pfx + 32 < sizeof key) {
                std::snprintf(key, sizeof key, "ktq.shared_suh.%.*s.ffn_gate_up", (int)pfx, first_name);
                const int r = ktq_shared_suh_tri(key);
                if (r >= 0) return r == 1;
            }
        }
    }
    const int g1 = ktq_shared_suh_tri("ktq.shared_suh");
    if (g1 >= 0) return g1 == 1;
    return ktq_shared_suh_tri("ktq.shared_suh.*") == 1;
}

/* Declared names outlive the declare that made them (rad_arch.h Names); the helpers here have no Names in hand. The engine's
 * arena probe declares at several step sizes on parallel threads, so the pool is locked, and node-based: a stored string never
 * moves, and a name asked again (every re-declare) is the same string. */
inline const char* ktq_name(const std::string& s) {
    static std::mutex mu;
    static std::unordered_set<std::string> pool;
    std::lock_guard<std::mutex> lock(mu);
    return pool.insert(s).first->c_str();
}

/* A container entry stored as one of radiance's rotated-int8 / IQR trellis forms, served per tensor beside the ktqi
 * weights: plain int8 codes under fwht128 with a bf16 scale a (row, 128 of K) (libquant `codes=i8 group=128 scale=bf16
 * transform=fwht128`), IQ8R (the same at a u8 scale a (row, 256) under a bf16 one a row), or W8hForm::Trellis
 * (codes=u5/u6/u7 tcq=16 tcq_code=mad under fwht128, row-f32 scale/scale.col or group=128 bf16/dyn=1). The remaining
 * narrower i8a8h forms (signed, zero point, table, grid) are not taken. */
inline bool ktq_i8_encoding(const RadEncoding& e) {
    const rad::arch::W8hForm f = rad::arch::linear_w8h_form(e);
    return f == rad::arch::W8hForm::I8 || f == rad::arch::W8hForm::Trellis;
}

inline int64_t ktq_i8_lcm(int64_t a, int64_t b) {
    if (a <= 0) return b;
    if (b <= 0) return a;
    int64_t x = a, y = b;
    while (y != 0) {
        const int64_t r = x % y;
        x = y;
        y = r;
    }
    const int64_t q = a / x;
    return b > INT64_MAX / q ? a : q * b;
}

/* Minimum per-rank row alignment for a ktq_i8_encoding weight: 16 for plain i8/IQ8R, or
 * lcm(16, trellis.block[0]) for W8hForm::Trellis (whole trellis runs along N, typically 256). */
inline int64_t ktq_i8_row_align(const RadEncoding& e) {
    int64_t align = 16;
    if (rad::arch::linear_w8h_form(e) == rad::arch::W8hForm::Trellis) {
        const RadEncPlane* tp = rad_enc_plane(&e, "trellis");
        if (tp && tp->block[0] > 0) align = ktq_i8_lcm(align, tp->block[0]);
    }
    return align;
}

/* Minimum per-rank column alignment for a ktq_i8_encoding weight: linear_w8h_group(e) (128 plain i8,
 * 256 IQ8R), widened to lcm(group, 256) for W8hForm::Trellis (libr4d gemm_nt_q IQR kFK = 256). */
inline int64_t ktq_i8_col_align(const RadEncoding& e) {
    const rad::arch::W8hForm form = rad::arch::linear_w8h_form(e);
    int64_t align = rad::arch::linear_w8h_group(e);
    if (form == rad::arch::W8hForm::Trellis) align = ktq_i8_lcm(align, 256);
    return align;
}

/* A shared-input group (attention q / k / v, GDN qkv / z; gate_up is one weight) runs one activation mode: the
 * mix writes one mode for the group, and a container whose metadata gives its members different
 * modes is refused here, by name, instead of serving a mode mix no search priced. */
inline int ktq_act_same(const char* group, int layer, std::initializer_list<const KtqDenseWeight*> ws) {
    /* a group with an int8 member reads stock's int8 pair, whatever the metadata's mode: KtqI8In checks it whole */
    for (const KtqDenseWeight* w : ws) if (w->is_i8) return RAD_OK;
    const KtqDenseWeight* first = nullptr;
    const KtqDenseWeight* first_nongrid = nullptr;
    for (const KtqDenseWeight* w : ws) {
        /* Plain BF16 fallback weights have no ktqi activation mode. */
        if (!w->is_ktqi) continue;
        /* Non-grid codebooks (cub) on plain f16 or two-pass i8/fp8 prefill have no a8* grid mode;
         * allow them beside a8g128 mad siblings while requiring cub siblings to match each other. */
        if (w->is_ktqi && !ktq_grid_cb(w->codebook) &&
            (std::strcmp(w->act, "f16") == 0 || ktq_act_is_twopass_prefill_str(w->act))) {
            if (!first_nongrid) { first_nongrid = w; continue; }
            if (std::strcmp(first_nongrid->act, w->act) != 0) {
                std::fprintf(stderr, "radiance: %s: blk.%d %s: one activation mode a shared-input group, got '%s' and '%s'\n",
                             ktq_log_tag(), layer, group, first_nongrid->act, w->act);
                return RAD_E_FORMAT;
            }
            continue;
        }
        if (!first) { first = w; continue; }
        if (std::strcmp(first->act, w->act) != 0) {
            std::fprintf(stderr, "radiance: %s: blk.%d %s: one activation mode a shared-input group, got '%s' and '%s'\n",
                         ktq_log_tag(), layer, group, first->act, w->act);
            return RAD_E_FORMAT;
        }
    }
    return RAD_OK;
}

/* Helper to declare weight planes for ktqi (record / suh / svh; accepts legacy exl3i containers until r0.9.0) or
 * fallback to BF16. `world` is the serve's tensor parallelism: a sharded ktqi weight's planes are this rank's slice
 * of the container's (record rows /16, svh rows, suh K along the weight's shard; the core cuts a single-plane
 * declaration in the plane's own elements at load), so `rows` / `cols` are the rank's extents and the container's are
 * `rows * world` / `cols * world` down the sharded dimension. When `span_total > 0`, the rank reads [span_lo, span_hi)
 * of `span_total` rows (RAD_SHARD_ROW, leaving `w_suh` unspanned) or columns (RAD_SHARD_COL, slicing `w_codes` and
 * `w_suh`/`w_suh1` and leaving `w_svh` unspanned). An R16 weight (the head's row order) cannot be cut that way: at
 * world > 1 it serves whole on every rank (out->replicated) with the container's extents. */
inline int decl_ktq_weight_span(RadBuilder* b, const char* name, int64_t rows, int64_t cols,
                                int shard, RadWeightGroup grp, int n_parts, const int64_t* parts,
                                KtqDenseWeight* out, int world = 1,
                                int64_t span_lo = 0, int64_t span_hi = 0, int64_t span_total = 0) {
    if (!b || !name || !out || rows <= 0 || cols <= 0 || world < 1 || span_total < 0 ||
        n_parts < 0 || n_parts > RAD_MAX_ROW_PARTS || (n_parts > 0 && !parts))
        return RAD_E_INVAL;
    if (n_parts > 0 && span_total > INT64_MAX / n_parts)
        return RAD_E_INVAL;
    const bool spanned = span_total > 0;
    if (!spanned && shard == RAD_SHARD_ROW && rows > INT64_MAX / world)
        return RAD_E_INVAL;
    if (!spanned && shard == RAD_SHARD_COL && cols > INT64_MAX / world)
        return RAD_E_INVAL;
    if (spanned) {
        if (world == 1) return RAD_E_INVAL;
        if (shard != RAD_SHARD_ROW && shard != RAD_SHARD_COL) return RAD_E_INVAL;
        if (shard == RAD_SHARD_COL && n_parts > 0) return RAD_E_INVAL;
        if (span_lo < 0 || span_lo >= span_hi || span_hi > span_total) return RAD_E_INVAL;
        const int64_t span_w = span_hi - span_lo;
        if (shard == RAD_SHARD_ROW && n_parts > 0) {
            int64_t sum = 0;
            for (int i = 0; i < n_parts; ++i) {
                if (parts[i] != span_w || sum > INT64_MAX - parts[i]) return RAD_E_INVAL;
                sum += parts[i];
            }
            if (sum != rows) return RAD_E_INVAL;
        } else if (span_w != (shard == RAD_SHARD_ROW ? rows : cols)) {
            return RAD_E_INVAL;
        }
    }
    *out = KtqDenseWeight{};

    RadEncoding enc{};
    int64_t logical_shape[RAD_MAX_RANK] = {0};
    uint32_t rank = 0;
    int stacked = 0;

    auto apply_row_span = [&](rad_weight hw, int64_t div) -> int {
        if (n_parts >= 2) {
            int64_t lo[RAD_MAX_ROW_PARTS], hi[RAD_MAX_ROW_PARTS], tot[RAD_MAX_ROW_PARTS];
            for (int i = 0; i < n_parts; ++i) {
                lo[i]  = span_lo / div;
                hi[i]  = span_hi / div;
                tot[i] = span_total / div;
            }
            return rad_weight_shard_span_parts(b, hw, lo, hi, tot, n_parts) == RAD_OK
                       ? RAD_OK : RAD_E_SHAPE;
        }
        return rad_weight_shard_span(b, hw, span_lo / div, span_hi / div) == RAD_OK
                   ? RAD_OK : RAD_E_SHAPE;
    };

    /* The encoding is the container entry's: at convert time the recipe decides it, at load time
     * it is the entry itself. Querying the checkpoint's source name would answer bf16 (the
     * checkpoint's own) and fall every weight back to a gemm_nt. */
    int status = rad_weight_encoding(b, name, &enc, logical_shape, &rank);
    if (status == RAD_OK && ktq_i8_encoding(enc)) {
        /* A stock rotated-int8 / IQR trellis entry: the views LinearQ declares for it (codes, and the scale plane named
         * `<base>.scale`), split as the ktqi record would be along the same shard, rows in 16s (or whole trellis runs
         * for W8hForm::Trellis) and K in whole scale groups (256 for IQ8R and W8hForm::Trellis). The op and its
         * activation pair come from decl_ktq_proj and the group's KtqI8In. */
        const rad::arch::W8hForm form = rad::arch::linear_w8h_form(enc);
        const int64_t wg = rad::arch::linear_w8h_group(enc);
        const int64_t row_align = ktq_i8_row_align(enc);
        const int64_t col_align = ktq_i8_col_align(enc);
        const int64_t erw = (spanned && shard == RAD_SHARD_ROW)
                                ? (n_parts > 0 ? span_total * n_parts : span_total)
                                : ((shard == RAD_SHARD_ROW) ? rows * world : rows);
        const int64_t ecw = (spanned && shard == RAD_SHARD_COL)
                                ? span_total : ((shard == RAD_SHARD_COL) ? cols * world : cols);
        if (rank != 2 || logical_shape[0] != erw || logical_shape[1] != ecw) {
            std::fprintf(stderr, "radiance: %s: '%s' is an int8 weight [%lld, %lld] declared as [%lld, %lld] at %d rank(s)\n",
                         ktq_log_tag(), name, (long long)logical_shape[0], (long long)logical_shape[1],
                         (long long)rows, (long long)cols, world);
            return RAD_E_SHAPE;
        }
        bool parts_ok = true;
        for (int i = 0; i < n_parts; ++i)
            if (parts[i] % row_align != 0) parts_ok = false;
        if (rows % row_align || cols % col_align || !parts_ok ||
            (spanned && shard == RAD_SHARD_ROW && (span_lo % row_align || span_hi % row_align)) ||
            (spanned && shard == RAD_SHARD_COL && (span_lo % col_align || span_hi % col_align))) {
            std::fprintf(stderr, "radiance: %s: '%s' is an i8a8h weight of [%lld, %lld] on this rank: it takes rows in "
                                 "%lld-row blocks and K in whole %lld-column blocks\n", ktq_log_tag(), name,
                         (long long)rows, (long long)cols, (long long)row_align, (long long)col_align);
            return RAD_E_SHAPE;
        }
        rad::arch::RowParts rp;
        for (int i = 0; i < n_parts; ++i) rp.w[i] = rp.s[i] = parts[i];
        rp.n = n_parts;
        std::string base(name);
        if (base.size() > 7 && base.compare(base.size() - 7, 7, ".weight") == 0) base.resize(base.size() - 7);
        const char* sn = ktq_name(base + ".scale");
        bool two = false;
        int64_t w_rb = 0;
        RAD_ARCH_TRY(rad::arch::decl_w8h_views(b, name, sn, enc, rows, cols, wg, false, RAD_ACCESS_PER_TOKEN, shard, grp,
                                               rp, &out->w_i8, &out->w_i8_scale, &two, &w_rb));
        if (spanned && world > 1) {
            const bool col = shard == RAD_SHARD_COL;
            if (!col) {
                RAD_ARCH_TRY(apply_row_span(out->w_i8, 1));
                RAD_ARCH_TRY(apply_row_span(out->w_i8_scale, 1));
            } else {
                if (rad_weight_shard_span(b, out->w_i8, span_lo, span_hi) != RAD_OK) return RAD_E_SHAPE;
                /* a one-level scale plane is [N, K / group]: a column span is cut in groups (LinearQ::declare) */
                const bool by_group = col && !two;
                if (rad_weight_shard_span(b, out->w_i8_scale, by_group ? span_lo / wg : span_lo,
                                          by_group ? span_hi / wg : span_hi) != RAD_OK)
                    return RAD_E_SHAPE;
            }
        }
        out->is_i8 = true;
        out->i8_group = wg;
        out->i8_w_rb = w_rb;
        out->rows = rows;
        out->name = ktq_name(name);
        const int bpw = (enc.n_planes > 0 && rad_dtype_bits(enc.plane[0].dtype) > 0)
                            ? (int)rad_dtype_bits(enc.plane[0].dtype) : 8;
        out->bits = bpw;
        if (form == rad::arch::W8hForm::Trellis)
            std::snprintf(out->rate, sizeof out->rate, "u%d", bpw);
        else
            std::snprintf(out->rate, sizeof out->rate, "i8");
        if (ktq_act_of(name, out->act) != RAD_OK) return RAD_E_FORMAT;
        out->codes_bytes = (rows * cols * (int64_t)bpw + 7) / 8;
    } else if (status == RAD_OK && ktqi_encoding_is(&enc)) {
        int m = 0, cb = 0, r16 = 0;
        int64_t er = 0, ec = 0;
        if (ktqi_encoding_read_r16(&enc, &m, &cb, &stacked, &er, &ec, &r16) != RAD_OK) {
            std::fprintf(stderr, "radiance: %s: '%s' is a ktqi weight with an encoding ktqi does not serve "
                                 "(mad K0.125..8 or cub K4.5..8): refused at load\n", ktq_log_tag(), name);
            return RAD_E_FORMAT;
        }
        if (r16 && spanned) {
            std::fprintf(stderr, "radiance: %s: '%s' is an R16 weight and does not take a row span\n",
                         ktq_log_tag(), name);
            return RAD_E_UNSUPPORTED;
        }
        out->r16 = r16;
        const int64_t erw = (spanned && shard == RAD_SHARD_ROW)
                                ? (n_parts > 0 ? span_total * n_parts : span_total)
                                : ((shard == RAD_SHARD_ROW) ? rows * world : rows);
        const int64_t ecw = (spanned && shard == RAD_SHARD_COL)
                                ? span_total : ((shard == RAD_SHARD_COL) ? cols * world : cols);
        if (er != erw || ec != ecw) {
            std::fprintf(stderr, "radiance: %s: '%s' is a ktqi weight [%lld, %lld] declared as [%lld, %lld] "
                                 "at %d rank(s): the record splits by row (and the scales follow it) only along the "
                                 "shard, and an R16 weight serves whole\n", ktq_log_tag(), name, (long long)er,
                         (long long)ec, (long long)rows, (long long)cols, world);
            return RAD_E_SHAPE;
        }
        if (r16 && world > 1) {   /* the R16 head: its stored rows are not the vocab's, so a rank's slice is not one */
            rows = er;
            cols = ec;
            shard = RAD_SHARD_NONE;
            out->replicated = true;
        }
        out->is_ktq = true;
        out->is_ktqi = true;
        out->rows = rows;
        out->span_lo = (spanned && shard == RAD_SHARD_ROW) ? span_lo : 0;
        ktqi_rate_str(m, out->rate);
        out->bits = m;   /* ktqi: 16 K */
        out->codebook = cb;
        out->cb_name = ktqi_codebook_name(cb);
        if (ktq_act_of(name, out->act) != RAD_OK) return RAD_E_FORMAT;
        if (!ktq_grid_cb(cb) && (r16 || !ktq_act_is_twopass_prefill_str(out->act))) {
            /* Non-grid codebooks (cub) have no int8 grid: clamp integer a8* (and R16 heads) to f16,
             * then honor RADIANCE_KTQ_PREFILL on non-head non-R16 body weights. */
            std::snprintf(out->act, sizeof out->act, "f16");
            if (!r16 && ktq_apply_prefill_env(name, out->act) != RAD_OK) return RAD_E_FORMAT;
        }

        /* ktqi_dense takes K and N in whole 128-feature blocks (the rank's extents at tp > 1) */
        if ((rows % 128 != 0) || (cols % 128 != 0)) {
            std::fprintf(stderr, "radiance: %s: '%s' is a ktqi weight of [%lld, %lld] on this rank: "
                                 "ktqi_dense takes rows and columns in multiples of 128\n", ktq_log_tag(), name,
                         (long long)rows, (long long)cols);
            return RAD_E_SHAPE;
        }
        if (spanned && shard == RAD_SHARD_ROW &&
            ((span_lo % 128 != 0) || (span_hi % 128 != 0) || (span_total % 128 != 0))) {
            std::fprintf(stderr, "radiance: %s: '%s' span [%lld, %lld) / %lld must align to 128-row blocks\n",
                         ktq_log_tag(), name, (long long)span_lo, (long long)span_hi, (long long)span_total);
            return RAD_E_SHAPE;
        }
        if (spanned && shard == RAD_SHARD_COL &&
            ((span_lo % 128 != 0) || ((span_hi - span_lo) % 128 != 0))) {
            std::fprintf(stderr, "radiance: %s: '%s' column span [%lld, %lld) must align to 128-col blocks\n",
                         ktq_log_tag(), name, (long long)span_lo, (long long)span_hi);
            return RAD_E_SHAPE;
        }

        auto fmt_plane = [&](char* dst, size_t cap, const char* suf) -> bool {
            const int n = std::snprintf(dst, cap, "%s.%s", name, suf);
            return n > 0 && (size_t)n < cap;
        };

        /* The record table: one row a 16 weight rows, (cols / 16) m / 2 words. `source` names the logical
         * weight these planes are a view OF -- the builder answers the weight's encoding from it (looking up
         * the 'name.record' view itself would find nothing and hand the hook a plain single-plane encoding it
         * cannot read); the encoding is the container entry's. */
        RadWeightDecl dc{};
        dc.source = name;
        dc.planes = "record";
        dc.dtype = RAD_U32;
        dc.rank = 2;
        dc.shape[0] = rows / 16;
        dc.shape[1] = ktqi_row_words(cols, m);
        dc.access = RAD_ACCESS_PER_TOKEN;
        dc.shard = shard;
        dc.group = grp;
        if (n_parts > 0 && parts) {
            dc.n_row_parts = n_parts;
            for (int i = 0; i < n_parts; ++i) {
                if (parts[i] % 128) return RAD_E_SHAPE;
                dc.row_parts[i] = parts[i] / 16;
            }
        }
        char wname[256];
        if (!fmt_plane(wname, sizeof wname, "record")) return RAD_E_INVAL;
        out->w_codes = rad_decl_weight(b, wname, &dc);
        out->codes_bytes = (rows / 16) * ktqi_row_words(cols, m) * 4;

        /* 2. suh [1, K] */
        RadWeightDecl dsuh{};
        dsuh.source = name;
        dsuh.planes = "suh";
        dsuh.dtype = RAD_F16;
        dsuh.rank = 2;
        dsuh.shape[0] = 1;
        dsuh.shape[1] = cols;
        dsuh.access = RAD_ACCESS_PER_TOKEN;
        /* suh runs along K: a column-sharded weight's rank owns its K slice of it, a row-sharded one reads it whole */
        dsuh.shard = shard == RAD_SHARD_COL ? RAD_SHARD_COL : RAD_SHARD_NONE;
        dsuh.group = grp;
        if (!fmt_plane(wname, sizeof wname, "suh")) return RAD_E_INVAL;
        out->w_suh = rad_decl_weight(b, wname, &dsuh);

        /* 3. svh [N, 1] */
        RadWeightDecl dsvh{};
        dsvh.source = name;
        dsvh.planes = "svh";
        dsvh.dtype = RAD_F16;
        dsvh.rank = 2;
        dsvh.shape[0] = rows;
        dsvh.shape[1] = 1;
        dsvh.access = RAD_ACCESS_PER_TOKEN;
        /* svh runs along N: split with the rows, whole when the weight is split by columns */
        dsvh.shard = shard == RAD_SHARD_ROW ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        dsvh.group = grp;
        if (n_parts > 0 && parts && dsvh.shard == RAD_SHARD_ROW) {   /* svh's rows follow the codes' parts */
            dsvh.n_row_parts = n_parts;
            for (int i = 0; i < n_parts; ++i) dsvh.row_parts[i] = parts[i];
        }
        if (!fmt_plane(wname, sizeof wname, "svh")) return RAD_E_INVAL;
        out->w_svh = rad_decl_weight(b, wname, &dsvh);

        /* 4. optional suh1 [1, K] if stacked (omitted when container declares shared_suh for this weight) */
        const bool use_suh1 = stacked && !ktq_shared_suh_of(name);
        if (use_suh1) {
            RadWeightDecl dsuh1{};
            dsuh1.source = name;
            dsuh1.planes = "suh.1";
            dsuh1.dtype = RAD_F16;
            dsuh1.rank = 2;
            dsuh1.shape[0] = 1;
            dsuh1.shape[1] = cols;
            dsuh1.access = RAD_ACCESS_PER_TOKEN;
            dsuh1.shard = shard == RAD_SHARD_COL ? RAD_SHARD_COL : RAD_SHARD_NONE;
            dsuh1.group = grp;
            if (!fmt_plane(wname, sizeof wname, "suh1")) return RAD_E_INVAL;
            out->w_suh1 = rad_decl_weight(b, wname, &dsuh1);
        }

        if (!out->w_codes || !out->w_suh || !out->w_svh || (use_suh1 && !out->w_suh1))
            return RAD_E_INVAL;

        if (spanned && world > 1) {
            if (shard == RAD_SHARD_ROW) {
                RAD_ARCH_TRY(apply_row_span(out->w_codes, 16));
                RAD_ARCH_TRY(apply_row_span(out->w_svh, 1));
            } else {
                if (rad_weight_shard_span(b, out->w_codes, ktqi_row_words(span_lo, m),
                                          ktqi_row_words(span_hi, m)) != RAD_OK)
                    return RAD_E_SHAPE;
                if (rad_weight_shard_span(b, out->w_suh, span_lo, span_hi) != RAD_OK) return RAD_E_SHAPE;
                if (out->w_suh1 &&
                    rad_weight_shard_span(b, out->w_suh1, span_lo, span_hi) != RAD_OK)
                    return RAD_E_SHAPE;
            }
        }
        out->name = ktq_name(name);
    } else {
        out->is_ktq = false;
        if (n_parts > 0 && parts) {
            out->w_bf16 = rad::arch::decl_w_n(b, name, RAD_BF16, {rows, cols},
                                              RAD_ACCESS_PER_TOKEN, shard, grp, 0, parts, n_parts);
        } else {
            out->w_bf16 = rad::arch::decl_w(b, name, RAD_BF16, {rows, cols},
                                            RAD_ACCESS_PER_TOKEN, shard, grp);
        }
        if (!out->w_bf16) return RAD_E_INVAL;
        out->rows = rows;
        out->codes_bytes = rows * cols * 2;
        if (spanned && world > 1) {
            if (shard == RAD_SHARD_ROW && n_parts >= 2) {
                RAD_ARCH_TRY(apply_row_span(out->w_bf16, 1));
            } else if (rad_weight_shard_span(b, out->w_bf16, span_lo, span_hi) != RAD_OK) {
                return RAD_E_SHAPE;
            }
        }
    }
    return RAD_OK;
}

inline int decl_ktq_weight(RadBuilder* b, const char* name, int64_t rows, int64_t cols,
                           int shard, RadWeightGroup grp, int n_parts, const int64_t* parts,
                           KtqDenseWeight* out, int world = 1) {
    return decl_ktq_weight_span(b, name, rows, cols, shard, grp, n_parts, parts, out, world, 0, 0, 0);
}

/* ---- AQ (ktqi_abi.h version 3): the producer writes its consumers' int8 planes.
 * At a prefill step of KTQI_AQ_MIN_ROWS rows or more (the A8 path's threshold, KTQI_A8_MIN_ROWS in ktqi) a producer
 * whose consumers are all ktqi A8 weights (a8g128, mad: ktq_aq_weight) runs as ktqi_actq with its stage folded in
 * (pre rmsnorm / silu_mul / mul: the same bf16 values, ktqi_abi.h), writing each consumer's plane to the shared row
 * buffer `aq`; the consumers read their planes there instead of quantising the bf16 output themselves. Below the
 * threshold (decode) the producer and the consumers are issued as before -- except at KTQI_AQ_XB_ISSUE_ROWS (1) row
 * when every consumer is mad (version 4): the site's xb op writes the GEMV's rows (form xb) to its own small buffer.
 * The test pins aq_off and aq_xb_off (KtqTestPins) leave AQ out, or the decode band's alone. */

struct KtqTestPins {
    bool aq_off = false;      /* no AQ site: each consumer quantises the bf16 output itself */
    bool aq_xb_off = false;   /* no decode-band AQ site (form xb): each mad GEMV quantises its rows */
    bool nt_prep_off = false; /* no multi-suh ktqi_nt_prep site */
    bool rerank_off = false;  /* no ktqi_rerank: the drafter keeps the coarse head's scores */
    int  fuse_off = 0;        /* KTQ_FUSE_* bits (ktq_fuse.h): those step fusions are not declared */
    bool aq_f16_off = false;  /* no form="f16" AQ site (M=2..min_rows-1) */
};
inline KtqTestPins& ktq_test_pins() {
    static KtqTestPins p;
    return p;
}

#ifndef KTQI_FP8_MIN_ROWS
#define KTQI_FP8_MIN_ROWS 129
#endif

inline int64_t ktq_twopass_min_rows(const char* act) {
    KtqAct a{};
    if (act && ktq_act_parse(act, &a) == 0 && (a.kind == KTQ_ACT_I8T || a.kind == KTQ_ACT_I8G))
        return ktq_i8_min_rows();
    return KTQI_FP8_MIN_ROWS;
}
inline bool ktq_aq_i8g128_weight(const KtqDenseWeight& w) {
    return w.is_ktqi && !w.r16 && ktq_f16_or_fp8_cb(w.codebook) && std::strcmp(w.act, "i8g128") == 0;
}
inline bool ktq_aq_weight(const KtqDenseWeight& w) {
    /* R16 weights (lm_head) do not accept aq past T > 8 (nt.c); never attach KtqAq to them.
     * Both mad a8g128 and mad/cub i8g128 consume ktqi_actq's per-128 signed int8 planes + f32 scales. */
    return (w.is_ktqi && !w.r16 && ktq_grid_cb(w.codebook) && std::strcmp(w.act, "a8g128") == 0) ||
           ktq_aq_i8g128_weight(w);
}
inline bool ktq_aq_f16_weight(const KtqDenseWeight& w) {
    /* MAD and CUB weights on f16 (at all T >= 1) or i8g/fp8g (at T < KTQI_FP8_MIN_ROWS) accept form="f16" aq_f16. */
    return w.is_ktqi && !w.r16 && ktq_f16_or_fp8_cb(w.codebook) &&
           (std::strcmp(w.act, "f16") == 0 || ktq_act_is_twopass_prefill_str(w.act));
}
inline bool ktq_aq_enabled() { return !ktq_test_pins().aq_off; }
/* The decode band's AQ (form xb, mad consumers). */
inline bool ktq_aq_xb_enabled() { return !ktq_test_pins().aq_xb_off; }
/* The f16 band's AQ (form f16, M=2..min_rows-1: 2..8 with int8_verify=1, 2..128 with int8_verify=0). */
inline bool ktq_aq_f16_enabled() {
    if (ktq_test_pins().aq_f16_off) return false;
    const char* e = std::getenv("KTQ_FUSE_AQ_F16");
    return !(e && e[0] == '0' && e[1] == '\0');
}
/* ktqi's A8 threshold (ktqi_abi.h); with the model's int8_verify option (ktq_kernel_opts.h) ktqi reads the int8 form
 * from KTQI_AQ_I8V_MIN_ROWS rows, so the sites issue from there -- the same option decl_ktq_proj gives every consumer */
inline int64_t ktq_aq_min_rows() {
    return ktq_kernel_opts().int8_verify ? KTQI_AQ_I8V_MIN_ROWS : KTQI_AQ_MIN_ROWS;
}
inline int64_t ktq_aq_f16_max_rows() { return ktq_aq_min_rows() - 1; }

/* The row buffer every site shares (u8 [max_tok, width]), declared by the first site that turns on: a container AQ
 * serves nowhere (f16 weights) carries none. The decode band's (ktqi_abi.h version 4, form xb: the mad GEMV's
 * rows, at most KTQI_AQ_XB_MAX_ROWS) is its own small buffer, [rows_xb, width_xb], declared likewise.
 * Optional form="f16" buffer (RAD_F16 [rows_f16, width_f16], rows_f16 <= ktq_aq_f16_max_rows()) holds pre-rotated
 * f16 planes for M=2..16 (int8_verify=1) or M=2..128 (int8_verify=0) without bloating prefill T=4096 buffers. */
struct KtqAqBuf {
    const char* name = nullptr;
    int64_t     rows = 0, width = 0;
    rad_buf     buf = 0;
    const char* name_xb = nullptr;
    int64_t     rows_xb = 0, width_xb = 0;
    rad_buf     buf_xb = 0;
    const char* name_f16 = nullptr;
    int64_t     rows_f16 = 0, width_f16 = 0;
    rad_buf     buf_f16 = 0;
    bool        allow_f16_weights = false;   /* opt-in: serve act="f16" MAD weights via form="f16" (caller uses site.any()) */
    rad_buf get(RadBuilder* b) {
        if (!buf && name && rows > 0 && width > 0) buf = rad::arch::decl_b(b, name, RAD_U8, { rows, width });
        return buf;
    }
    rad_buf get_xb(RadBuilder* b) {
        if (!buf_xb && name_xb && rows_xb > 0 && width_xb > 0) buf_xb = rad::arch::decl_b(b, name_xb, RAD_U8, { rows_xb, width_xb });
        return buf_xb;
    }
    rad_buf get_f16(RadBuilder* b) {
        if (!buf_f16 && name_f16 && rows_f16 > 0 && width_f16 > 0)
            buf_f16 = rad::arch::decl_b(b, name_f16, RAD_F16, { rows_f16, width_f16 });
        return buf_f16;
    }
};

/* One producer site: ktqi_actq over x [T, K] (x2: mul's second factor; g: rmsnorm's gain; h: where the stage's bf16
 * value also goes, for a reader that is not a consumer) for consumers `ws` (a stacked weight takes two planes). */
struct KtqAq {
    rad_op  op = 0;   /* 0: AQ does not serve this site */
    rad_op  op_xb = 0;   /* the decode band's (form xb), when every consumer is mad: 0 off */
    rad_op  op_f16 = 0;  /* form="f16" for M in [2..min_rows-1]: 2..16 (int8_verify=1) or 2..128 (!int8_verify) */
    rad_op  op_res = 0, op_xb_res = 0, op_f16_res = 0;   /* version 5 (declare_res): residual add x += res */
    rad_op  op_sw = 0, op_xb_sw = 0, op_f16_sw = 0;      /* version 10 (declare_sandwich): post_norm + x + [scale] + rmsnorm */
    rad_buf aq = 0, aq_xb = 0, aq_f16 = 0, x = 0, x2 = 0, h = 0, res = 0;
    rad_buf sw_x = 0, sw_res = 0;
    rad_weight g = 0, sw_g = 0, sw_post = 0, sw_scl = 0;
    rad_weight s[KTQI_AQ_MAX_PLANES] = {};
    int     planes = 0;
    int64_t min_rows = 0;
    int64_t f16_min_rows = 0;
    int64_t f16_max_rows = 0;
    int64_t max_tok = 0, K = 0, x_width = 0;   /* declare's, for declare_res / issue_rows */
    double  eps = 0, wadd = 0;
    bool    all_mad = false;
    bool    shared_suh = false;

    bool any() const { return op != 0 || op_f16 != 0; }

    /* The plane consumer i's weight starts at (its aq_plane). */
    static int plane_of(std::initializer_list<const KtqDenseWeight*> ws, const KtqDenseWeight* w,
                        bool shared = false) {
        if (shared) {
            for (const KtqDenseWeight* v : ws) if (v == w) return 0;
            return -1;
        }
        int p = 0;
        for (const KtqDenseWeight* v : ws) {
            if (v == w) return p;
            p += v->w_suh1 ? 2 : 1;
        }
        return -1;
    }

    /* Declares the site when every consumer is an AQ weight and the planes fit; else leaves op 0 (the caller declares
     * its consumers without aq). */
    int declare(RadBuilder* b, int64_t max_tok, int64_t K, const char* pre, double eps, double wadd, uint32_t act_dtype,
                std::initializer_list<const KtqDenseWeight*> ws, KtqAqBuf* ab, rad_buf x_buf, rad_buf x2_buf,
                rad_weight gain, rad_buf h_buf, bool allow_xb = true, double limit = 0.0, bool reserve_xb = false,
                bool shared_suh_in = false) {
        *this = KtqAq{};
        if (!b || !pre || !x_buf || max_tok <= 0 || K <= 0) return RAD_E_INVAL;
        const bool norm = std::strcmp(pre, "rmsnorm") == 0;
        const bool clamped = std::strcmp(pre, "swiglu_clamped") == 0;
        if (norm && !gain) return RAD_E_INVAL;
        if (clamped && (!std::isfinite(limit) || !(limit > 0.0))) return RAD_E_INVAL;
        if (!ktq_aq_enabled() || !ab || act_dtype != RAD_BF16 || K % 128) return RAD_OK;
        if (!rad_op_declared(b, KTQI_OP_ACTQ)) return RAD_OK;   /* a ktqi from before version 3 */
        int n = 0;
        bool all_a8 = true;
        bool all_a8g128 = true;
        bool all_i8g128 = true;
        bool all_f16 = true;
        bool any_suh1 = false;
        const bool eff_shared_suh = shared_suh_in || ktq_shared_suh_group(ws);
        for (const KtqDenseWeight* w : ws) {
            if (!w) return RAD_OK;
            all_a8 = all_a8 && ktq_aq_weight(*w);
            all_a8g128 = all_a8g128 && (w->is_ktqi && !w->r16 && ktq_grid_cb(w->codebook) &&
                                         std::strcmp(w->act, "a8g128") == 0);
            all_i8g128 = all_i8g128 && ktq_aq_i8g128_weight(*w);
            all_f16 = all_f16 && ktq_aq_f16_weight(*w);
            if (!all_a8 && !all_f16) return RAD_OK;
            if (w->w_suh1) any_suh1 = true;
            if (eff_shared_suh && !any_suh1) {
                if (n == 0) s[n++] = w->w_suh;
            } else {
                if (n + (w->w_suh1 ? 2 : 1) > KTQI_AQ_MAX_PLANES) return RAD_OK;
                s[n++] = w->w_suh;
                if (w->w_suh1) s[n++] = w->w_suh1;
            }
        }
        if (n == 0) return RAD_OK;
        shared_suh = eff_shared_suh && !any_suh1;
        for (int i = n; i < KTQI_AQ_MAX_PLANES; ++i) s[i] = s[0];   /* weights fill their slots in order: s0 stands in */
        std::vector<rad_weight> wts(s, s + KTQI_AQ_MAX_PLANES);
        if (norm) wts.push_back(gain);
        const bool pair_x = std::strcmp(pre, "silu_mul") == 0 || std::strcmp(pre, "gelu_mul") == 0 || clamped;

        /* Opt-in f16-only site: all consumers are MAD/CUB act="f16" or non-AQ twopass ("fp8*"/"i8t") weights;
         * declare only form="f16" over [1..hi]. */
        if (!all_a8) {
            if (!ab->allow_f16_weights || !ktq_aq_f16_enabled() || !ab->name_f16) return RAD_OK;
            int64_t hi = std::min<int64_t>(max_tok, ab->rows_f16);
            for (const KtqDenseWeight* w : ws) {
                if (w && ktq_act_is_twopass_prefill_str(w->act))
                    hi = std::min<int64_t>(hi, ktq_twopass_min_rows(w->act) - 1);
            }
            if (hi < 1) return RAD_OK;
            if (ab->width_f16 < ktqi_aq_f16_row_elems(K, n) || (ab->width_f16 % 8) != 0)
                return RAD_E_INVAL;
            RadParam pf[7] = { RAD_RANGE("M", 1, hi), RAD_INT("K", K), RAD_INT("planes", n), RAD_STR("pre", pre),
                               RAD_STR("form", "f16") };
            int npf = 5;
            if (norm) { pf[npf++] = RAD_F64("eps", eps); pf[npf++] = RAD_F64("wadd", wadd); }
            else if (clamped) { pf[npf++] = RAD_F64("limit", limit); }
            rad_op of = rad_decl_op(b, KTQI_OP_ACTQ, pf, npf, wts.data(), (int)wts.size());
            if (!of || !rad_op_resolved(b, of)) return RAD_OK;
            const rad_buf f16_buf = ab->get_f16(b);
            if (!f16_buf) return RAD_E_INVAL;
            if (x2_buf && h_buf) rad::arch::rw(b, of, { x_buf, x2_buf }, { f16_buf, h_buf });
            else if (x2_buf)     rad::arch::rw(b, of, { x_buf, x2_buf }, { f16_buf });
            else if (h_buf)      rad::arch::rw(b, of, { x_buf }, { f16_buf, h_buf });
            else                 rad::arch::rw(b, of, { x_buf }, { f16_buf });
            op_f16 = of; aq_f16 = f16_buf; x = x_buf; x2 = x2_buf; h = h_buf; g = norm ? gain : 0; planes = n;
            min_rows = max_tok + 1;
            f16_min_rows = 1;
            f16_max_rows = hi;
            this->max_tok = max_tok; this->K = K; this->x_width = pair_x ? 2 * K : K;
            this->eps = eps; this->wadd = wadd;
            all_mad = true;
            return RAD_OK;
        }

        if (ab->rows < max_tok || ab->width < ktqi_aq_row_bytes(K, n)) return RAD_E_INVAL;
        RadParam p[6] = { RAD_RANGE("M", 1, max_tok), RAD_INT("K", K), RAD_INT("planes", n), RAD_STR("pre", pre) };
        int np = 4;
        if (norm) { p[np++] = RAD_F64("eps", eps); p[np++] = RAD_F64("wadd", wadd); }
        else if (clamped) { p[np++] = RAD_F64("limit", limit); }
        rad_op o = rad_decl_op(b, KTQI_OP_ACTQ, p, np, wts.data(), (int)wts.size());
        if (!o || !rad_op_resolved(b, o)) return RAD_OK;   /* no kernel: the site stays off */
        const rad_buf aq_buf = ab->get(b);
        if (!aq_buf) return RAD_E_INVAL;
        if (x2_buf && h_buf) rad::arch::rw(b, o, { x_buf, x2_buf }, { aq_buf, h_buf });
        else if (x2_buf)     rad::arch::rw(b, o, { x_buf, x2_buf }, { aq_buf });
        else if (h_buf)      rad::arch::rw(b, o, { x_buf }, { aq_buf, h_buf });
        else                 rad::arch::rw(b, o, { x_buf }, { aq_buf });
        op = o; aq = aq_buf; x = x_buf; x2 = x2_buf; h = h_buf; g = norm ? gain : 0; planes = n;
        /* Keep T <= 17 (single-stream DFlash2 16-node verify tree) in form="f16" on mad i8g128 and
         * start 1-pass int8_verify at T >= 18; keep cub i8g128 in lossless form="f16" through T <= 128
         * (issue #700: cub takes per-128-K scaled INT8 from ktq_i8_min_rows()). */
        bool all_mad_cb = true;
        for (const KtqDenseWeight* w : ws) all_mad_cb = all_mad_cb && w->codebook == KTQI_CB_MAD;
        const int64_t i8_min = (ktq_kernel_opts().int8_verify && all_mad_cb)
                                   ? (int64_t)(KTQI_AQ_I8V_MIN_ROWS + 1)
                                   : ktq_i8_min_rows();
        min_rows = all_a8g128 ? ktq_aq_min_rows()
                 : all_i8g128 ? i8_min
                              : std::max<int64_t>(ktq_aq_min_rows(), i8_min);
        this->max_tok = max_tok; this->K = K; this->x_width = pair_x ? 2 * K : K;
        this->eps = eps; this->wadd = wadd;
        /* version 4: the decode band's rows in the mad GEMV's form, when every consumer is mad a8g128 */
        all_mad = all_a8g128;
        for (const KtqDenseWeight* w : ws) all_mad = all_mad && w->codebook == KTQI_CB_MAD;
        if (allow_xb && all_mad && ktq_aq_xb_enabled()) {
            const int64_t mx = std::min<int64_t>(max_tok, KTQI_AQ_XB_ISSUE_ROWS);
            RadParam px[7] = { RAD_RANGE("M", 1, mx), RAD_INT("K", K), RAD_INT("planes", n), RAD_STR("pre", pre),
                               RAD_STR("form", "xb") };
            int npx = 5;
            if (norm) { px[npx++] = RAD_F64("eps", eps); px[npx++] = RAD_F64("wadd", wadd); }
            else if (clamped) { px[npx++] = RAD_F64("limit", limit); }
            rad_op ox = rad_decl_op(b, KTQI_OP_ACTQ, px, npx, wts.data(), (int)wts.size());
            if (ox && rad_op_resolved(b, ox) && ab->name_xb) {
                if (ab->rows_xb < mx || ab->width_xb < ktqi_aq_xb_row_bytes(K, n)) return RAD_E_INVAL;
                const rad_buf xb_buf = ab->get_xb(b);
                if (!xb_buf) return RAD_E_INVAL;
                if (x2_buf && h_buf) rad::arch::rw(b, ox, { x_buf, x2_buf }, { xb_buf, h_buf });
                else if (x2_buf)     rad::arch::rw(b, ox, { x_buf, x2_buf }, { xb_buf });
                else if (h_buf)      rad::arch::rw(b, ox, { x_buf }, { xb_buf, h_buf });
                else                 rad::arch::rw(b, ox, { x_buf }, { xb_buf });
                op_xb = ox; aq_xb = xb_buf;
            }
        } else if (reserve_xb && all_mad && ktq_aq_xb_enabled() && ab->name_xb) {
            const int64_t mx = std::min<int64_t>(max_tok, KTQI_AQ_XB_ISSUE_ROWS);
            if (ab->rows_xb >= mx && ab->width_xb >= ktqi_aq_xb_row_bytes(K, n)) {
                aq_xb = ab->get_xb(b);
                if (!aq_xb) return RAD_E_INVAL;
            }
        }
        /* form="f16": fused pre + rotation to [planes][K] f16 below min_rows (from M=2 on mad a8g128 and
         * single-plane pre="none" sites, or from M=1 on i8g128 fused/multi-plane sites), when ab->name_f16 is set. */
        const bool trivial_m1 = (std::strcmp(pre, "none") == 0 && n == 1);
        const int64_t f16_lo = (all_mad || op_xb != 0 || trivial_m1)
                                   ? (int64_t)(KTQI_AQ_XB_ISSUE_ROWS + 1) : 1;
        if (all_a8 && ktq_aq_f16_enabled() && ab->name_f16 && min_rows > f16_lo) {
            const int64_t lo = f16_lo;
            const int64_t hi = std::min<int64_t>(std::min<int64_t>(max_tok, min_rows - 1), ab->rows_f16);
            if (hi >= lo) {
                RadParam pf[7] = { RAD_RANGE("M", lo, hi), RAD_INT("K", K), RAD_INT("planes", n), RAD_STR("pre", pre),
                                   RAD_STR("form", "f16") };
                int npf = 5;
                if (norm) { pf[npf++] = RAD_F64("eps", eps); pf[npf++] = RAD_F64("wadd", wadd); }
                else if (clamped) { pf[npf++] = RAD_F64("limit", limit); }
                rad_op of = rad_decl_op(b, KTQI_OP_ACTQ, pf, npf, wts.data(), (int)wts.size());
                if (of && rad_op_resolved(b, of)) {
                    if (ab->width_f16 < ktqi_aq_f16_row_elems(K, n) || (ab->width_f16 % 8) != 0)
                        return RAD_E_INVAL;
                    const rad_buf f16_buf = ab->get_f16(b);
                    if (!f16_buf) return RAD_E_INVAL;
                    if (x2_buf && h_buf) rad::arch::rw(b, of, { x_buf, x2_buf }, { f16_buf, h_buf });
                    else if (x2_buf)     rad::arch::rw(b, of, { x_buf, x2_buf }, { f16_buf });
                    else if (h_buf)      rad::arch::rw(b, of, { x_buf }, { f16_buf, h_buf });
                    else                 rad::arch::rw(b, of, { x_buf }, { f16_buf });
                    op_f16 = of;
                    aq_f16 = f16_buf;
                    f16_min_rows = lo;
                    f16_max_rows = hi;
                }
            }
        }
        return RAD_OK;
    }

    /* Version 5, an rmsnorm site that is on: its forms (int8, xb, and f16 where declared) with the residual add
     * folded in -- x = bf16(x + res) written back to x, the norm of that (libr4d's add_rmsnorm; ktqi_abi.h res / xo).
     * `res_buf` is the block output the previous block left unadded (ktq_fuse.h addnorm); h may be it. A form ktqi
     * does not serve stays 0 (the add is then issued alone before the site). */
    void declare_res(RadBuilder* b, rad_buf res_buf) {
        if (!any() || !g || !res_buf) return;
        std::vector<rad_weight> wts(s, s + KTQI_AQ_MAX_PLANES);
        wts.push_back(g);
        if (op) {
            for (int xb = 0; xb < 2; ++xb) {
                if (xb && !op_xb) continue;
                const int64_t mx = xb ? std::min<int64_t>(max_tok, KTQI_AQ_XB_ISSUE_ROWS) : max_tok;
                RadParam p[] = { RAD_RANGE("M", 1, mx), RAD_INT("K", K), RAD_INT("planes", planes), RAD_STR("pre", "rmsnorm"),
                                 RAD_F64("eps", eps), RAD_F64("wadd", wadd), RAD_INT("res", 1), RAD_STR("form", "xb") };
                const rad_op o = rad_decl_op(b, KTQI_OP_ACTQ, p, xb ? 8 : 7, wts.data(), (int)wts.size());
                if (!o || !rad_op_resolved(b, o)) continue;
                const rad_buf out = xb ? aq_xb : aq;
                if (h) rad::arch::rw(b, o, { x, res_buf }, { out, h, x });
                else   rad::arch::rw(b, o, { x, res_buf }, { out, x });
                (xb ? op_xb_res : op_res) = o;
            }
        }
        if (op_f16 && aq_f16 && f16_min_rows > 0 && f16_max_rows >= f16_min_rows) {
            RadParam pf[] = { RAD_RANGE("M", f16_min_rows, f16_max_rows), RAD_INT("K", K),
                              RAD_INT("planes", planes), RAD_STR("pre", "rmsnorm"), RAD_F64("eps", eps),
                              RAD_F64("wadd", wadd), RAD_INT("res", 1), RAD_STR("form", "f16") };
            const rad_op of = rad_decl_op(b, KTQI_OP_ACTQ, pf, 8, wts.data(), (int)wts.size());
            if (of && rad_op_resolved(b, of)) {
                if (h) rad::arch::rw(b, of, { x, res_buf }, { aq_f16, h, x });
                else   rad::arch::rw(b, of, { x, res_buf }, { aq_f16, x });
                op_f16_res = of;
            }
        }
        if (op_res || op_xb_res || op_f16_res) res = res_buf;
    }

    /* Version 10: fold the Gemma 4 / Muse Glimmer sandwich-norm junction directly into ktqi_actq:
     *   x_res = bf16((x_res + rmsnorm(branch; w_post)) * [w_scalar])
     *   out   = actq(rmsnorm(x_res; gain))
     * Removes dead junction.q8/s8 writes, b_h round-trips, and libgeneric chain breaks at TP1
     * and non-AR-fused TP2/TP4 steps (prefill, int8_verify, and overlap slices). */
    void declare_sandwich(RadBuilder* b, KtqAqBuf* ab, rad_buf x_res_buf, rad_buf branch_buf,
                          rad_weight gain, rad_weight w_post, rad_weight w_scalar,
                          double eps_in, double wadd_in, bool allow_xb = true,
                          double post_eps_in = 0.0) {
        if (!any() || !b || !ab || !x_res_buf || !branch_buf || !gain || !w_post) return;
        std::vector<rad_weight> wts(s, s + KTQI_AQ_MAX_PLANES);
        wts.push_back(gain);
        wts.push_back(w_post);
        if (w_scalar) wts.push_back(w_scalar);
        const int has_scl = w_scalar ? 1 : 0;
        const bool custom_post_eps = post_eps_in > 0.0 && post_eps_in != eps_in;
        if (op) {
            for (int xb = 0; xb < 2; ++xb) {
                if (xb && (!allow_xb || !all_mad || !ktq_aq_xb_enabled() || !ab->name_xb)) continue;
                const int64_t mx = xb ? std::min<int64_t>(max_tok, KTQI_AQ_XB_ISSUE_ROWS) : max_tok;
                if (xb && (ab->rows_xb < mx || ab->width_xb < ktqi_aq_xb_row_bytes(K, planes))) continue;
                RadParam p[11] = { RAD_RANGE("M", 1, mx), RAD_INT("K", K), RAD_INT("planes", planes),
                                   RAD_STR("pre", "rmsnorm"), RAD_F64("eps", eps_in), RAD_F64("wadd", wadd_in),
                                   RAD_INT("res", 1), RAD_INT("post", 1), RAD_INT("scale", has_scl) };
                int np = 9;
                if (custom_post_eps) p[np++] = RAD_F64("post_eps", post_eps_in);
                if (xb) p[np++] = RAD_STR("form", "xb");
                const rad_op o = rad_decl_op(b, KTQI_OP_ACTQ, p, np, wts.data(), (int)wts.size());
                if (!o || !rad_op_resolved(b, o)) continue;
                rad_buf out = aq;
                if (xb) {
                    if (!aq_xb) aq_xb = ab->get_xb(b);
                    if (!aq_xb) continue;
                    out = aq_xb;
                }
                if (h) rad::arch::rw(b, o, { x_res_buf, branch_buf }, { out, h, x_res_buf });
                else   rad::arch::rw(b, o, { x_res_buf, branch_buf }, { out, x_res_buf });
                (xb ? op_xb_sw : op_sw) = o;
            }
        }
        const int64_t sw_f16_lo = (allow_xb && all_mad && ktq_aq_xb_enabled() && ab->name_xb)
                                      ? (int64_t)(KTQI_AQ_XB_ISSUE_ROWS + 1) : 1;
        if (ktq_aq_f16_enabled() && ab->name_f16 &&
            (op ? (min_rows > sw_f16_lo) : (op_f16 != 0))) {
            const int64_t lo = op ? (f16_min_rows > 0 ? f16_min_rows : sw_f16_lo)
                                  : (f16_min_rows > 0 ? f16_min_rows : 1);
            const int64_t hi = op ? std::min<int64_t>(std::min<int64_t>(max_tok, min_rows - 1), ab->rows_f16)
                                  : (f16_max_rows > 0 ? f16_max_rows : std::min<int64_t>(max_tok, ab->rows_f16));
            if (hi >= lo && ab->rows_f16 >= hi && ab->width_f16 >= ktqi_aq_f16_row_elems(K, planes) &&
                (ab->width_f16 % 8) == 0) {
                RadParam pf[11] = { RAD_RANGE("M", lo, hi), RAD_INT("K", K), RAD_INT("planes", planes),
                                    RAD_STR("pre", "rmsnorm"), RAD_F64("eps", eps_in), RAD_F64("wadd", wadd_in),
                                    RAD_INT("res", 1), RAD_INT("post", 1), RAD_INT("scale", has_scl) };
                int npf = 9;
                if (custom_post_eps) pf[npf++] = RAD_F64("post_eps", post_eps_in);
                pf[npf++] = RAD_STR("form", "f16");
                const rad_op of = rad_decl_op(b, KTQI_OP_ACTQ, pf, npf, wts.data(), (int)wts.size());
                if (of && rad_op_resolved(b, of)) {
                    if (!aq_f16) aq_f16 = ab->get_f16(b);
                    if (aq_f16) {
                        if (h) rad::arch::rw(b, of, { x_res_buf, branch_buf }, { aq_f16, h, x_res_buf });
                        else   rad::arch::rw(b, of, { x_res_buf, branch_buf }, { aq_f16, x_res_buf });
                        op_f16_sw = of;
                        if (f16_min_rows == 0 || lo < f16_min_rows) f16_min_rows = lo;
                        if (f16_max_rows < hi) f16_max_rows = hi;
                    }
                }
            }
        }
        if (op_sw || op_xb_sw || op_f16_sw) {
            sw_x = x_res_buf;
            sw_res = branch_buf;
            sw_g = gain;
            sw_post = w_post;
            sw_scl = w_scalar;
        }
    }

    bool sandwich_at(int64_t T) const {
        if (T <= 0) return false;
        if (T < min_rows) {
            if (op_xb_sw != 0 && T <= KTQI_AQ_XB_ISSUE_ROWS) return true;
            return op_f16_sw != 0 && f16_min_rows > 0 && T >= f16_min_rows && T <= f16_max_rows;
        }
        return op_sw != 0;
    }
    bool sandwich_rows_at(int64_t n) const {
        if (op_sw != 0 && n >= min_rows) return true;
        return !op && op_f16_sw != 0 && f16_min_rows > 0 && n >= f16_min_rows && n <= f16_max_rows;
    }

    const KtqAq* issue_sandwich(RadCtx* c, int64_t T) const {
        using rad::arch::brows;
        if (T <= 0) return nullptr;
        const bool xb = op_xb_sw != 0 && T < min_rows && T <= KTQI_AQ_XB_ISSUE_ROWS;
        const bool f16 = !xb && op_f16_sw != 0 && T < min_rows && f16_min_rows > 0 &&
                         T >= f16_min_rows && T <= f16_max_rows;
        if (!xb && !f16 && (!op_sw || T < min_rows)) return nullptr;
        const rad_op o = xb ? op_xb_sw : f16 ? op_f16_sw : op_sw;
        const rad_buf out = xb ? aq_xb : f16 ? aq_f16 : aq;
        if (sw_scl)
            RAD_ISSUE_N(c, o, T, brows(sw_x, T),
                        RAD_W(s[0]), RAD_W(s[1]), RAD_W(s[2]), RAD_W(s[3]), RAD_W(s[4]), RAD_W(s[5]),
                        brows(out, T), RAD_NONE, RAD_W(sw_g), h ? brows(h, T) : RAD_NONE,
                        brows(sw_res, T), brows(sw_x, T), RAD_W(sw_post), RAD_W(sw_scl));
        else
            RAD_ISSUE_N(c, o, T, brows(sw_x, T),
                        RAD_W(s[0]), RAD_W(s[1]), RAD_W(s[2]), RAD_W(s[3]), RAD_W(s[4]), RAD_W(s[5]),
                        brows(out, T), RAD_NONE, RAD_W(sw_g), h ? brows(h, T) : RAD_NONE,
                        brows(sw_res, T), brows(sw_x, T), RAD_W(sw_post));
        return this;
    }

    const KtqAq* issue_sandwich_rows(RadCtx* c, int64_t r0, int64_t n) const {
        using rad::arch::brows;
        using rad::arch::brow_slice;
        const bool f16 = !op && op_f16_sw != 0 && f16_min_rows > 0 && n >= f16_min_rows && n <= f16_max_rows;
        if (!f16 && (!op_sw || n < min_rows)) return nullptr;
        const rad_op o = f16 ? op_f16_sw : op_sw;
        const rad_buf out = f16 ? aq_f16 : aq;
        if (sw_scl)
            RAD_ISSUE_N(c, o, n, brow_slice(sw_x, r0, n, K),
                        RAD_W(s[0]), RAD_W(s[1]), RAD_W(s[2]), RAD_W(s[3]), RAD_W(s[4]), RAD_W(s[5]),
                        brows(out, n), RAD_NONE, RAD_W(sw_g), h ? brow_slice(h, r0, n, K) : RAD_NONE,
                        brow_slice(sw_res, r0, n, K), brow_slice(sw_x, r0, n, K),
                        RAD_W(sw_post), RAD_W(sw_scl));
        else
            RAD_ISSUE_N(c, o, n, brow_slice(sw_x, r0, n, K),
                        RAD_W(s[0]), RAD_W(s[1]), RAD_W(s[2]), RAD_W(s[3]), RAD_W(s[4]), RAD_W(s[5]),
                        brows(out, n), RAD_NONE, RAD_W(sw_g), h ? brow_slice(h, r0, n, K) : RAD_NONE,
                        brow_slice(sw_res, r0, n, K), brow_slice(sw_x, r0, n, K), RAD_W(sw_post));
        return this;
    }

    /* This step's rows take the decode band's form (the xb site): below the A8 threshold, at most
     * KTQI_AQ_XB_ISSUE_ROWS rows (batch-1 decode: where every mad consumer takes the GEMV). */
    bool xb_at(int64_t T) const { return op_xb && T > 0 && T < min_rows && T <= KTQI_AQ_XB_ISSUE_ROWS; }
    /* Whether the consumer reads aq_xb (either regular op_xb or sandwich op_xb_sw). */
    bool xb_buf_at(int64_t T) const {
        return aq_xb != 0 && T > 0 && T < min_rows && T <= KTQI_AQ_XB_ISSUE_ROWS && (op_xb || op_xb_sw);
    }
    /* This step's rows take the form="f16" site (M in [f16_min_rows..f16_max_rows]). */
    bool f16_at(int64_t T) const {
        return op_f16 != 0 && f16_min_rows > 0 && T >= f16_min_rows && T < min_rows && T <= f16_max_rows;
    }
    /* Whether the consumer reads aq_f16 (either regular op_f16 or sandwich op_f16_sw). */
    bool f16_buf_at(int64_t T) const {
        return aq_f16 != 0 && f16_min_rows > 0 && T >= f16_min_rows && T < min_rows && T <= f16_max_rows &&
               (op_f16 || op_f16_sw);
    }
    rad_buf buf_at(int64_t T) const {
        if (xb_buf_at(T)) return aq_xb;
        if (f16_buf_at(T)) return aq_f16;
        return aq;
    }
    /* This step's rows are the site's (issue() returns it): xb, f16, or int8. A caller that would
     * fold the producer's stage into another op (ktq_fuse.h) asks here first. */
    bool takes(int64_t T) const { return T > 0 && (xb_at(T) || f16_at(T) || (op && T >= min_rows)); }
    /* ... and the form it takes has the residual add (declare_res) */
    bool res_at(int64_t T) const {
        if (T <= 0) return false;
        if (xb_at(T)) return op_xb_res != 0;
        if (f16_at(T)) return op_f16_res != 0;
        return op_res != 0 && op != 0 && T >= min_rows;
    }

    /* Issues the fused producer when this step takes it (xb, f16, or int8) and returns the site for the
     * consumers' issue_ktq_proj; null: the caller issues the producer and the consumers as without AQ. `add`: with
     * the residual add folded in (the caller has checked res_at). */
    const KtqAq* issue(RadCtx* c, int64_t T, bool add = false) const {
        using rad::arch::brows;
        if (T <= 0) return nullptr;
        const bool xb = xb_at(T);
        const bool f16 = !xb && f16_at(T);
        if (!xb && !f16 && (!op || T < min_rows)) return nullptr;
        const rad_op o = xb ? (add ? op_xb_res : op_xb)
                       : f16 ? (add ? op_f16_res : op_f16)
                             : (add ? op_res : op);
        if (!o || (add && !res)) return nullptr;
        const rad_buf out = xb ? aq_xb : f16 ? aq_f16 : aq;
        if (add)
            RAD_ISSUE_N(c, o, T, brows(x, T),
                        RAD_W(s[0]), RAD_W(s[1]), RAD_W(s[2]), RAD_W(s[3]), RAD_W(s[4]), RAD_W(s[5]),
                        brows(out, T), RAD_NONE, RAD_W(g), h ? brows(h, T) : RAD_NONE, brows(res, T), brows(x, T));
        else
            RAD_ISSUE_N(c, o, T, brows(x, T),
                        RAD_W(s[0]), RAD_W(s[1]), RAD_W(s[2]), RAD_W(s[3]), RAD_W(s[4]), RAD_W(s[5]),
                        brows(out, T), x2 ? brows(x2, T) : RAD_NONE, g ? RAD_W(g) : RAD_NONE,
                        h ? brows(h, T) : RAD_NONE);
        return this;
    }

    /* Issues the fused producer over rows [r0, r0 + n) of x into rows [0, n) of aq or aq_f16 (for prefill
     * overlap slices executed sequentially on lane 0; never in the xb decode band). */
    const KtqAq* issue_rows(RadCtx* c, int64_t r0, int64_t n) const {
        using rad::arch::brows;
        using rad::arch::brow_slice;
        if (n <= 0) return nullptr;
        const bool f16 = f16_at(n);
        if (!f16 && (!op || n < min_rows)) return nullptr;
        const rad_op o = f16 ? op_f16 : op;
        const rad_buf out = f16 ? aq_f16 : aq;
        RAD_ISSUE_N(c, o, n, brow_slice(x, r0, n, x_width),
                    RAD_W(s[0]), RAD_W(s[1]), RAD_W(s[2]), RAD_W(s[3]), RAD_W(s[4]), RAD_W(s[5]),
                    brows(out, n), x2 ? brow_slice(x2, r0, n, K) : RAD_NONE,
                    g ? RAD_W(g) : RAD_NONE, h ? brow_slice(h, r0, n, K) : RAD_NONE);
        return this;
    }
};

/* The shared row buffer's width: the widest site's row (ktqi_aq_row_bytes), in 16-byte steps. */
inline int64_t ktq_aq_row_width(std::initializer_list<std::pair<int64_t, int>> sites) {
    int64_t w = 0;
    for (const auto& s : sites) w = std::max<int64_t>(w, ktqi_aq_row_bytes(s.first, s.second));
    return (w + 15) / 16 * 16;
}
/* The decode band's (form xb): the widest site's ktqi_aq_xb_row_bytes (256-byte steps already). */
inline int64_t ktq_aq_xb_row_width(std::initializer_list<std::pair<int64_t, int>> sites) {
    int64_t w = 0;
    for (const auto& s : sites) w = std::max<int64_t>(w, ktqi_aq_xb_row_bytes(s.first, s.second));
    return w;
}
/* The f16 band's (form f16): widest site's [planes * K] f16 elements, in 128-element steps. */
inline int64_t ktq_aq_f16_row_width(std::initializer_list<std::pair<int64_t, int>> sites) {
    int64_t w = 0;
    for (const auto& s : sites) w = std::max<int64_t>(w, ktqi_aq_f16_row_elems(s.first, s.second));
    return (w + 127) / 128 * 128;
}

/* ---- Multi-suh single-read f16 rotation (ktqi_nt_prep): reads a shared activation x [T, K] once
 * and writes up to 6 rotated f16 planes [T, planes * K] for ktqi_dense consumers (both act=f16 at
 * any T >= 1 and act=a8* in their f16 band below ktq_aq_min_rows()). Zero .rad format changes.
 * KTQ_FUSE_NT_PREP=0 disables; KTQ_FUSE_NT_PREP_MIN_T (default 1) sets minimum T to fuse. */

inline bool ktq_nt_prep_weight(const KtqDenseWeight& w) {
    return w.is_ktqi && !w.r16 && ktq_f16_or_fp8_cb(w.codebook);
}
inline bool ktq_nt_prep_enabled() {
    if (ktq_test_pins().nt_prep_off) return false;
    const char* v = std::getenv("KTQ_FUSE_NT_PREP");
    return !(v && v[0] == '0' && v[1] == '\0');
}
inline int64_t ktq_nt_prep_min_t() {
    const char* s = std::getenv("KTQ_FUSE_NT_PREP_MIN_T");
    if (!s || !*s) return 1;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < 1 || v > 4096) return 1;
    return (int64_t)v;
}

struct KtqNtPrepBuf {
    const char* name = nullptr;
    int64_t     rows = 0, width = 0;   /* max rows capacity; width in f16 elements, multiple of 128 */
    rad_buf     buf = 0;
    int64_t     alloc_rows = 0;
    rad_buf get(RadBuilder* b, int64_t want_rows = 0) {
        if (!buf && name && rows > 0 && width > 0) {
            const int64_t r = (want_rows > 0 && want_rows < rows) ? want_rows : rows;
            buf = rad::arch::decl_b(b, name, RAD_F16, { r, width });
            if (buf) alloc_rows = r;
        }
        return buf;
    }
};

inline int64_t ktq_nt_prep_row_width(std::initializer_list<std::pair<int64_t, int>> sites) {
    int64_t w = 0;
    for (const auto& s : sites) w = std::max<int64_t>(w, s.first * (int64_t)s.second);
    return (w + 127) / 128 * 128;
}

struct KtqNtPrep {
    rad_op     op = 0;         /* primary op (pre="none" or fused pre-stage) */
    rad_op     op_res = 0;     /* pre="rmsnorm" + res=1 (x += res -> xo=x) */
    rad_op     op_sw = 0;      /* pre="rmsnorm" + res=1 + post=1 [+ scale=1] (sandwich norm) */
    rad_op     op_plain = 0;   /* optional pre="none" over plain_x (external norm already wrote h) */
    rad_buf    buf = 0, x = 0, x2 = 0, h = 0, res = 0;
    rad_buf    sw_x = 0, sw_res = 0, sw_h = 0, plain_x = 0;
    rad_weight g = 0, sw_g = 0, sw_post = 0, sw_scl = 0;
    rad_weight s[KTQI_AQ_MAX_PLANES] = {};
    const KtqDenseWeight* members[KTQI_AQ_MAX_PLANES] = {};
    int        n_members = 0;
    int        planes = 0;
    int        pre_kind = KTQI_AQ_PRE_NONE;
    int64_t    min_rows = 1;
    int64_t    max_rows = 0;
    int64_t    K = 0;
    int64_t    x_width = 0;
    double     eps = 0.0, wadd = 0.0, limit = 0.0;
    bool       sel_f16 = false;
    bool       has_non_prep = false;

    static int plane_of(std::initializer_list<const KtqDenseWeight*> ws, const KtqDenseWeight* w) {
        return KtqAq::plane_of(ws, w);
    }

    bool serves(const KtqDenseWeight* w) const {
        if (!op || !w) return false;
        if (n_members == 0) return true;
        for (int i = 0; i < n_members; ++i)
            if (members[i] == w) return true;
        return false;
    }

    int plane_of(const KtqDenseWeight* w) const {
        if (!w || n_members == 0) return -1;
        if (shared_suh) return serves(w) ? 0 : -1;
        int p = 0;
        for (int i = 0; i < n_members; ++i) {
            if (members[i] == w) return p;
            p += members[i]->w_suh1 ? 2 : 1;
        }
        return -1;
    }

    bool shared_suh = false;

    int declare(RadBuilder* b, int64_t max_tok, int64_t K_in, uint32_t act_dtype,
                std::initializer_list<const KtqDenseWeight*> ws, KtqNtPrepBuf* pb, rad_buf x_buf,
                const KtqAq* aq_site = nullptr,
                const char* pre_in = "none", double eps_in = 0.0, double wadd_in = 0.0,
                rad_buf x2_buf = 0, rad_weight g_wt = 0, rad_buf h_buf = 0,
                bool allow_single = false, double limit_in = 0.0, bool shared_suh_in = false) {
        *this = KtqNtPrep{};
        if (!b || !x_buf || max_tok <= 0 || K_in <= 0) return RAD_E_INVAL;
        const char* pre_str = pre_in ? pre_in : "none";
        const int pk = ktqi_aq_pre_parse(pre_str);
        if (pk < 0) return RAD_E_INVAL;
        const bool is_norm = (pk == KTQI_AQ_PRE_RMSNORM);
        const bool is_clamped = (pk == KTQI_AQ_PRE_SWIGLU_CLAMPED);
        const bool is_x2 = (pk == KTQI_AQ_PRE_MUL || pk == KTQI_AQ_PRE_SIGMOID_MUL);
        const bool is_pair = (pk == KTQI_AQ_PRE_SILU_MUL || pk == KTQI_AQ_PRE_GELU_MUL || is_clamped);
        if (is_norm && !g_wt) return RAD_E_INVAL;
        if (is_x2 && !x2_buf) return RAD_E_INVAL;
        if (is_clamped && (!std::isfinite(limit_in) || !(limit_in > 0.0))) return RAD_E_INVAL;
        if (!ktq_nt_prep_enabled() || !pb || (act_dtype != RAD_BF16 && act_dtype != RAD_F16) ||
            (K_in % 128) != 0)
            return RAD_OK;
        if (pk != KTQI_AQ_PRE_NONE && act_dtype != RAD_BF16) return RAD_OK;
        if (!rad_op_declared(b, kKtqiNtPrepOp)) return RAD_OK;

        const KtqDenseWeight* f16_ws[KTQI_AQ_MAX_PLANES] = {};
        const KtqDenseWeight* a8_ws[KTQI_AQ_MAX_PLANES] = {};
        int nf16 = 0, na8 = 0, f16_planes = 0, a8_planes = 0;
        bool any_other = false;
        bool any_a8g128 = false;
        bool any_twopass = false;
        int64_t twopass_lim = KTQI_FP8_MIN_ROWS;
        for (const KtqDenseWeight* w : ws) {
            if (!w) continue;
            if (!ktq_nt_prep_weight(*w)) {
                any_other = true;
                continue;
            }
            const int wp = w->w_suh1 ? 2 : 1;
            if (std::strcmp(w->act, "f16") == 0 || ktq_act_is_twopass_prefill_str(w->act)) {
                if (nf16 < KTQI_AQ_MAX_PLANES) f16_ws[nf16++] = w;
                f16_planes += wp;
                if (ktq_act_is_twopass_prefill_str(w->act)) {
                    const int64_t lim = ktq_twopass_min_rows(w->act);
                    if (!any_twopass || lim < twopass_lim) twopass_lim = lim;
                    any_twopass = true;
                }
            } else {
                if (na8 < KTQI_AQ_MAX_PLANES) a8_ws[na8++] = w;
                a8_planes += wp;
                if (std::strcmp(w->act, "a8g128") == 0) any_a8g128 = true;
            }
        }

        const int min_p = (allow_single && pk != KTQI_AQ_PRE_NONE) ? 1 : 2;
        const KtqDenseWeight* sel_ws[KTQI_AQ_MAX_PLANES] = {};
        int n_sel = 0;
        int n = 0;
        bool use_f16_only = false;
        bool non_prep = false;
        int64_t hi = max_tok;
        int64_t lo = ktq_nt_prep_min_t();

        const bool eff_shared_suh = shared_suh_in || ktq_shared_suh_group(ws);
        if (f16_planes >= min_p && f16_planes <= KTQI_AQ_MAX_PLANES) {
            use_f16_only = true;
            non_prep = (na8 > 0) || any_other;
            if (any_twopass) hi = std::min<int64_t>(hi, twopass_lim - 1);
            if (aq_site && aq_site->op) hi = std::min<int64_t>(hi, aq_site->min_rows - 1);
            bool any_suh1 = false;
            for (int i = 0; i < nf16; ++i) {
                sel_ws[n_sel++] = f16_ws[i];
                if (f16_ws[i]->w_suh1) any_suh1 = true;
            }
            if (eff_shared_suh && !any_suh1 && nf16 > 0) {
                s[n++] = f16_ws[0]->w_suh;
                shared_suh = true;
            } else {
                for (int i = 0; i < nf16; ++i) {
                    s[n++] = f16_ws[i]->w_suh;
                    if (f16_ws[i]->w_suh1) s[n++] = f16_ws[i]->w_suh1;
                }
            }
            if (aq_site && aq_site->op_f16) {
                if (aq_site->f16_min_rows <= lo && aq_site->f16_max_rows >= hi) return RAD_OK;
                if (aq_site->f16_min_rows <= lo)
                    lo = std::max<int64_t>(lo, aq_site->f16_max_rows + 1);
            }
        } else if (na8 > 0 && !any_other && (f16_planes + a8_planes) >= 2 &&
                   (f16_planes + a8_planes) <= KTQI_AQ_MAX_PLANES) {
            if (!ktq_aq_enabled() || !ktq_aq_f16_enabled() || !rad_op_declared(b, KTQI_OP_ACTQ)) return RAD_OK;
            bool any_suh1 = false;
            for (const KtqDenseWeight* w : ws) {
                if (!w) continue;
                sel_ws[n_sel++] = w;
                if (w->w_suh1) any_suh1 = true;
            }
            if (eff_shared_suh && !any_suh1 && n_sel > 0) {
                s[n++] = sel_ws[0]->w_suh;
                shared_suh = true;
            } else {
                for (int i = 0; i < n_sel; ++i) {
                    s[n++] = sel_ws[i]->w_suh;
                    if (sel_ws[i]->w_suh1) s[n++] = sel_ws[i]->w_suh1;
                }
            }
            if (aq_site && aq_site->op_f16) return RAD_OK;
            const int64_t a8_lim = (aq_site && aq_site->op)
                ? aq_site->min_rows
                : (any_a8g128 ? ktq_aq_min_rows() : (int64_t)KTQI_AQ_MIN_ROWS);
            hi = std::min<int64_t>(hi, a8_lim - 1);
            /* Leave T=1 to mad_gemv / aq_xb on a8g128 weights (byte-sum GEMV beats f16 nt_pass at T=1). */
            if (any_a8g128 && lo < KTQI_AQ_XB_ISSUE_ROWS + 1) lo = KTQI_AQ_XB_ISSUE_ROWS + 1;
        } else {
            return RAD_OK;
        }

        if (pb->buf && pb->alloc_rows > 0 && hi > pb->alloc_rows) hi = pb->alloc_rows;
        if (hi < lo) return RAD_OK;
        if (pb->rows < hi || pb->width < (int64_t)n * K_in || (pb->width % 8) != 0) return RAD_E_INVAL;

        RadParam p[7] = { RAD_RANGE("M", lo, hi), RAD_INT("K", K_in), RAD_INT("planes", n) };
        int np = 3;
        if (pk != KTQI_AQ_PRE_NONE) {
            p[np++] = RAD_STR("pre", pre_str);
            if (is_norm) {
                p[np++] = RAD_F64("eps", eps_in);
                p[np++] = RAD_F64("wadd", wadd_in);
            } else if (is_clamped) {
                p[np++] = RAD_F64("limit", limit_in);
            }
        }

        rad_op o = 0;
        if (pk != KTQI_AQ_PRE_NONE) {
            rad_weight wpad[KTQI_AQ_MAX_PLANES + 1];
            for (int i = 0; i < KTQI_AQ_MAX_PLANES; ++i) wpad[i] = i < n ? s[i] : s[0];
            if (is_norm) wpad[KTQI_AQ_MAX_PLANES] = g_wt;
            o = rad_decl_op(b, kKtqiNtPrepOp, p, np, wpad,
                            is_norm ? KTQI_AQ_MAX_PLANES + 1 : KTQI_AQ_MAX_PLANES);
        } else {
            o = rad_decl_op(b, kKtqiNtPrepOp, p, np, s, n);
        }
        if (!o || !rad_op_resolved(b, o)) return RAD_OK;
        const rad_buf out_buf = pb->get(b, hi);
        if (!out_buf) return RAD_E_INVAL;
        const rad_buf emit_h = (pk != KTQI_AQ_PRE_NONE) ? h_buf : 0;
        if (x2_buf && emit_h)      rad::arch::rw(b, o, { x_buf, x2_buf }, { out_buf, emit_h });
        else if (x2_buf)           rad::arch::rw(b, o, { x_buf, x2_buf }, { out_buf });
        else if (emit_h)           rad::arch::rw(b, o, { x_buf }, { out_buf, emit_h });
        else                       rad::arch::rw(b, o, { x_buf }, { out_buf });

        op = o;
        buf = out_buf;
        x = x_buf;
        x2 = x2_buf;
        g = is_norm ? g_wt : 0;
        h = emit_h;
        n_members = n_sel;
        for (int i = 0; i < n_sel; ++i) members[i] = sel_ws[i];
        planes = n;
        pre_kind = pk;
        min_rows = lo;
        max_rows = hi;
        K = K_in;
        x_width = is_pair ? 2 * K_in : K_in;
        eps = eps_in;
        wadd = wadd_in;
        limit = limit_in;
        sel_f16 = use_f16_only;
        has_non_prep = non_prep;
        return RAD_OK;
    }

    void declare_res(RadBuilder* b, rad_buf res_buf) {
        if (!op || !b || !res_buf || pre_kind != KTQI_AQ_PRE_RMSNORM || !g) return;
        rad_weight wts[KTQI_AQ_MAX_PLANES + 1];
        for (int i = 0; i < KTQI_AQ_MAX_PLANES; ++i) wts[i] = i < planes ? s[i] : s[0];
        wts[KTQI_AQ_MAX_PLANES] = g;
        RadParam p[7] = {
            RAD_RANGE("M", min_rows, max_rows), RAD_INT("K", K), RAD_INT("planes", planes),
            RAD_STR("pre", "rmsnorm"), RAD_F64("eps", eps), RAD_F64("wadd", wadd), RAD_INT("res", 1)
        };
        const rad_op o = rad_decl_op(b, kKtqiNtPrepOp, p, 7, wts, KTQI_AQ_MAX_PLANES + 1);
        if (!o || !rad_op_resolved(b, o)) return;
        if (h) rad::arch::rw(b, o, { x, res_buf }, { buf, h, x });
        else   rad::arch::rw(b, o, { x, res_buf }, { buf, x });
        op_res = o;
        res = res_buf;
    }

    void declare_sandwich(RadBuilder* b, KtqNtPrepBuf* pb, rad_buf x_res_buf, rad_buf branch_buf,
                          rad_weight gain, rad_weight w_post, rad_weight w_scalar,
                          double eps_in, double wadd_in, double post_eps_in = 0.0,
                          rad_buf h_buf = 0) {
        if (!op || !b || !pb || !x_res_buf || !branch_buf || !gain || !w_post || !buf)
            return;
        rad_weight wts[KTQI_AQ_MAX_PLANES + 3];
        for (int i = 0; i < KTQI_AQ_MAX_PLANES; ++i) wts[i] = i < planes ? s[i] : s[0];
        int nw = KTQI_AQ_MAX_PLANES;
        wts[nw++] = gain;
        wts[nw++] = w_post;
        if (w_scalar) wts[nw++] = w_scalar;
        const int has_scl = w_scalar ? 1 : 0;
        const bool custom_post_eps = post_eps_in > 0.0 && post_eps_in != eps_in;
        RadParam p[10] = {
            RAD_RANGE("M", min_rows, max_rows), RAD_INT("K", K), RAD_INT("planes", planes),
            RAD_STR("pre", "rmsnorm"), RAD_F64("eps", eps_in), RAD_F64("wadd", wadd_in),
            RAD_INT("res", 1), RAD_INT("post", 1), RAD_INT("scale", has_scl)
        };
        int np = 9;
        if (custom_post_eps) p[np++] = RAD_F64("post_eps", post_eps_in);
        const rad_op o = rad_decl_op(b, kKtqiNtPrepOp, p, np, wts, nw);
        if (!o || !rad_op_resolved(b, o)) return;
        if (h_buf) rad::arch::rw(b, o, { x_res_buf, branch_buf }, { buf, h_buf, x_res_buf });
        else       rad::arch::rw(b, o, { x_res_buf, branch_buf }, { buf, x_res_buf });
        op_sw = o;
        sw_x = x_res_buf;
        sw_res = branch_buf;
        sw_h = h_buf;
        sw_g = gain;
        sw_post = w_post;
        sw_scl = w_scalar;
    }

    void declare_plain(RadBuilder* b, rad_buf h_in_buf) {
        if (!op || !b || !buf || !h_in_buf) return;
        if (pre_kind == KTQI_AQ_PRE_NONE && x == h_in_buf) {
            op_plain = op;
            plain_x = h_in_buf;
            return;
        }
        RadParam p[3] = { RAD_RANGE("M", min_rows, max_rows), RAD_INT("K", K), RAD_INT("planes", planes) };
        const rad_op o = rad_decl_op(b, kKtqiNtPrepOp, p, 3, s, planes);
        if (!o || !rad_op_resolved(b, o)) return;
        rad::arch::rw(b, o, { h_in_buf }, { buf });
        op_plain = o;
        plain_x = h_in_buf;
    }

    bool takes(int64_t T) const { return op != 0 && T >= min_rows && T <= max_rows; }
    bool res_at(int64_t T) const { return op_res != 0 && res != 0 && takes(T); }
    bool sandwich_at(int64_t T) const { return op_sw != 0 && takes(T); }
    bool plain_at(int64_t T) const { return op_plain != 0 && takes(T); }

    rad_weight sw(int i) const { return i < planes ? s[i] : s[0]; }

    const KtqNtPrep* issue(RadCtx* c, int64_t T, bool add = false) const {
        using rad::arch::brows;
        if (!takes(T)) return nullptr;
        if (add) {
            if (!op_res || !res) return nullptr;
            RAD_ISSUE_N(c, op_res, T, brows(x, T),
                        RAD_W(sw(0)), RAD_W(sw(1)), RAD_W(sw(2)),
                        RAD_W(sw(3)), RAD_W(sw(4)), RAD_W(sw(5)),
                        brows(buf, T), RAD_NONE, RAD_W(g), h ? brows(h, T) : RAD_NONE,
                        brows(res, T), brows(x, T));
            return this;
        }
        if (pre_kind != KTQI_AQ_PRE_NONE) {
            RAD_ISSUE_N(c, op, T, brows(x, T),
                        RAD_W(sw(0)), RAD_W(sw(1)), RAD_W(sw(2)),
                        RAD_W(sw(3)), RAD_W(sw(4)), RAD_W(sw(5)),
                        brows(buf, T), x2 ? brows(x2, T) : RAD_NONE,
                        g ? RAD_W(g) : RAD_NONE, h ? brows(h, T) : RAD_NONE);
            return this;
        }
        RAD_ISSUE_N(c, op, T, brows(x, T),
                    planes > 0 ? RAD_W(s[0]) : RAD_NONE,
                    planes > 1 ? RAD_W(s[1]) : RAD_NONE,
                    planes > 2 ? RAD_W(s[2]) : RAD_NONE,
                    planes > 3 ? RAD_W(s[3]) : RAD_NONE,
                    planes > 4 ? RAD_W(s[4]) : RAD_NONE,
                    planes > 5 ? RAD_W(s[5]) : RAD_NONE,
                    brows(buf, T));
        return this;
    }

    const KtqNtPrep* issue_plain(RadCtx* c, int64_t T) const {
        using rad::arch::brows;
        if (!plain_at(T)) return nullptr;
        RAD_ISSUE_N(c, op_plain, T, brows(plain_x, T),
                    planes > 0 ? RAD_W(s[0]) : RAD_NONE,
                    planes > 1 ? RAD_W(s[1]) : RAD_NONE,
                    planes > 2 ? RAD_W(s[2]) : RAD_NONE,
                    planes > 3 ? RAD_W(s[3]) : RAD_NONE,
                    planes > 4 ? RAD_W(s[4]) : RAD_NONE,
                    planes > 5 ? RAD_W(s[5]) : RAD_NONE,
                    brows(buf, T));
        return this;
    }

    const KtqNtPrep* issue_sandwich(RadCtx* c, int64_t T) const {
        using rad::arch::brows;
        if (!sandwich_at(T)) return nullptr;
        if (sw_scl)
            RAD_ISSUE_N(c, op_sw, T, brows(sw_x, T),
                        RAD_W(sw(0)), RAD_W(sw(1)), RAD_W(sw(2)),
                        RAD_W(sw(3)), RAD_W(sw(4)), RAD_W(sw(5)),
                        brows(buf, T), RAD_NONE, RAD_W(sw_g), sw_h ? brows(sw_h, T) : RAD_NONE,
                        brows(sw_res, T), brows(sw_x, T), RAD_W(sw_post), RAD_W(sw_scl));
        else
            RAD_ISSUE_N(c, op_sw, T, brows(sw_x, T),
                        RAD_W(sw(0)), RAD_W(sw(1)), RAD_W(sw(2)),
                        RAD_W(sw(3)), RAD_W(sw(4)), RAD_W(sw(5)),
                        brows(buf, T), RAD_NONE, RAD_W(sw_g), sw_h ? brows(sw_h, T) : RAD_NONE,
                        brows(sw_res, T), brows(sw_x, T), RAD_W(sw_post));
        return this;
    }

    const KtqNtPrep* issue_rows(RadCtx* c, int64_t r0, int64_t n) const {
        using rad::arch::brows;
        using rad::arch::brow_slice;
        if (!takes(n)) return nullptr;
        if (pre_kind != KTQI_AQ_PRE_NONE) {
            RAD_ISSUE_N(c, op, n, brow_slice(x, r0, n, x_width),
                        RAD_W(sw(0)), RAD_W(sw(1)), RAD_W(sw(2)),
                        RAD_W(sw(3)), RAD_W(sw(4)), RAD_W(sw(5)),
                        brows(buf, n), x2 ? brow_slice(x2, r0, n, K) : RAD_NONE,
                        g ? RAD_W(g) : RAD_NONE, h ? brow_slice(h, r0, n, K) : RAD_NONE);
            return this;
        }
        RAD_ISSUE_N(c, op, n, brow_slice(x, r0, n, K),
                    planes > 0 ? RAD_W(s[0]) : RAD_NONE,
                    planes > 1 ? RAD_W(s[1]) : RAD_NONE,
                    planes > 2 ? RAD_W(s[2]) : RAD_NONE,
                    planes > 3 ? RAD_W(s[3]) : RAD_NONE,
                    planes > 4 ? RAD_W(s[4]) : RAD_NONE,
                    planes > 5 ? RAD_W(s[5]) : RAD_NONE,
                    brows(buf, n));
        return this;
    }

    const KtqNtPrep* issue_sandwich_rows(RadCtx* c, int64_t r0, int64_t n) const {
        using rad::arch::brows;
        using rad::arch::brow_slice;
        if (!sandwich_at(n)) return nullptr;
        if (sw_scl)
            RAD_ISSUE_N(c, op_sw, n, brow_slice(sw_x, r0, n, K),
                        RAD_W(sw(0)), RAD_W(sw(1)), RAD_W(sw(2)),
                        RAD_W(sw(3)), RAD_W(sw(4)), RAD_W(sw(5)),
                        brows(buf, n), RAD_NONE, RAD_W(sw_g),
                        sw_h ? brow_slice(sw_h, r0, n, K) : RAD_NONE,
                        brow_slice(sw_res, r0, n, K), brow_slice(sw_x, r0, n, K),
                        RAD_W(sw_post), RAD_W(sw_scl));
        else
            RAD_ISSUE_N(c, op_sw, n, brow_slice(sw_x, r0, n, K),
                        RAD_W(sw(0)), RAD_W(sw(1)), RAD_W(sw(2)),
                        RAD_W(sw(3)), RAD_W(sw(4)), RAD_W(sw(5)),
                        brows(buf, n), RAD_NONE, RAD_W(sw_g),
                        sw_h ? brow_slice(sw_h, r0, n, K) : RAD_NONE,
                        brow_slice(sw_res, r0, n, K), brow_slice(sw_x, r0, n, K),
                        RAD_W(sw_post));
        return this;
    }

    const KtqNtPrep* issue_plain_rows(RadCtx* c, int64_t r0, int64_t n) const {
        using rad::arch::brows;
        using rad::arch::brow_slice;
        if (!plain_at(n)) return nullptr;
        RAD_ISSUE_N(c, op_plain, n, brow_slice(plain_x, r0, n, K),
                    planes > 0 ? RAD_W(s[0]) : RAD_NONE,
                    planes > 1 ? RAD_W(s[1]) : RAD_NONE,
                    planes > 2 ? RAD_W(s[2]) : RAD_NONE,
                    planes > 3 ? RAD_W(s[3]) : RAD_NONE,
                    planes > 4 ? RAD_W(s[4]) : RAD_NONE,
                    planes > 5 ? RAD_W(s[5]) : RAD_NONE,
                    brows(buf, n));
        return this;
    }
};

/* The int8 activation pair of a shared-input group with stock rotated-int8 weights (KtqDenseWeight::is_i8): one
 * had_quant_act_i8g over the group's bf16 input `x` (the 128-wide Hadamard, then int8 with an f32 scale a (row, group)),
 * written once for all int8 members, as stock LinearQ reads a fed pair (rad_linear.h ActQ::q8_fed / q8_rot). Plain bf16
 * siblings may share the group and read `x` directly, while mixing int8 with ktqi members in one group is refused by
 * name and all int8 members must share one scale group. Its producer writes the bf16 input as for a bf16 weight (the
 * group's KtqAq site is off: its consumers are not ktqi A8 weights). */
struct KtqI8In {
    rad_op  op_q = 0;   /* 0: the group has no int8 member */
    rad_buf x = 0, q8 = 0, s8 = 0;
    int64_t K = 0, group = 0;

    bool active() const { return op_q != 0; }

    /* `site` names the pair's buffers (`<site>.q8`, `<site>.s8`); x_buf [max_tok, K] bf16, the members' input.
     * `allow_ktqi` permits mixing i8a8h and ktqi siblings in architectures that materialize `x_buf` alongside KtqAq
     * and issue KtqI8In unconditionally. */
    int declare(RadBuilder* b, const char* site, int64_t max_tok, int64_t K_in, rad_buf x_buf,
                std::initializer_list<KtqDenseWeight*> ws, bool allow_ktqi = false) {
        *this = KtqI8In{};
        const KtqDenseWeight* i8w = nullptr;
        const KtqDenseWeight* ktqw = nullptr;
        for (const KtqDenseWeight* w : ws) {
            if (!w) continue;
            if (w->is_i8) i8w = w;
            else if (w->is_ktq || w->is_ktqi) ktqw = w;
        }
        if (!i8w) return RAD_OK;
        if (ktqw && !allow_ktqi) {
            std::fprintf(stderr, "radiance: %s: %s: a shared-input group is int8 as a whole or not at all: '%s' is int8 "
                                 "and a sibling is a ktqi weight\n", ktq_log_tag(), site, i8w->name);
            return RAD_E_FORMAT;
        }
        const int64_t wg = i8w->i8_group;
        for (const KtqDenseWeight* w : ws) {
            if (!w || !w->is_i8) continue;
            if (w->i8_group != wg) {
                std::fprintf(stderr, "radiance: %s: %s: the group's int8 weights keep one scale a %lld and a %lld of K; "
                                     "they read one activation pair\n", ktq_log_tag(), site, (long long)wg,
                             (long long)w->i8_group);
                return RAD_E_FORMAT;
            }
        }
        if (!b || !site || !x_buf || max_tok <= 0 || K_in <= 0 || K_in % wg) return RAD_E_INVAL;
        q8 = rad::arch::decl_b(b, ktq_name(std::string(site) + ".q8"), RAD_I8, { max_tok, K_in });
        s8 = rad::arch::decl_b(b, ktq_name(std::string(site) + ".s8"), RAD_F32, { max_tok, K_in / wg });
        if (!q8 || !s8) return RAD_E_INVAL;
        const rad_op o = rad::arch::decl_quant_act(b, "had_quant_act_i8g", max_tok, K_in, (int)wg, x_buf, q8, s8);
        if (!o || !rad_op_resolved(b, o)) {
            std::fprintf(stderr, "radiance: %s: %s: int8 weights need had_quant_act_i8g (libr4d), which no loaded kernel "
                                 "library serves\n", ktq_log_tag(), site);
            return RAD_E_UNSUPPORTED;
        }
        op_q = o; x = x_buf; K = K_in; group = wg;
        for (KtqDenseWeight* w : ws) {
            if (w && w->is_i8) { w->i8_q8 = q8; w->i8_s8 = s8; }
        }
        return RAD_OK;
    }

    /* The pair for rows [0, T) of x, after the producer wrote them and before the members read them. */
    void issue(RadCtx* c, int64_t T) const {
        using rad::arch::brow_slice;
        if (op_q && T > 0)
            RAD_ISSUE_N(c, op_q, T, brow_slice(x, 0, T, K), brow_slice(q8, 0, T, K), brow_slice(s8, 0, T, K / group));
    }
    /* ... for rows [r0, r0 + n), into the same rows of the pair (issue_ktq_proj_rows reads them there) */
    void issue_rows(RadCtx* c, int64_t r0, int64_t n) const {
        using rad::arch::brow_slice;
        if (op_q && n > 0)
            RAD_ISSUE_N(c, op_q, n, brow_slice(x, r0, n, K), brow_slice(q8, r0, n, K),
                        brow_slice(s8, r0, n, K / group));
    }
};

/* Declare gemm_nt_q at i8a8h for a KtqDenseWeight (plain i8, IQ8R, or W8hForm::Trellis including tcq_rb). */
inline rad_op decl_ktq_i8_gemm(RadBuilder* b, int64_t max_tok, int64_t N, int64_t K,
                               const KtqDenseWeight& wt, rad_buf q8, rad_buf s8, rad_buf out_act) {
    if (wt.i8_w_rb > 0) {
        return rad::arch::rw(b, RAD_OP(b, "gemm_nt_q",
                                       RAD_PARAMS(RAD_RANGE("M", 1, max_tok), RAD_INT("N", N),
                                                  RAD_INT("K", K), RAD_INT("group", (int)wt.i8_group),
                                                  RAD_STR("dtype", "i8a8h"), RAD_INT("w_rb", wt.i8_w_rb)),
                                       RAD_WEIGHTS(wt.w_i8, wt.w_i8_scale)),
                             { q8, s8 }, { out_act });
    }
    return rad::arch::decl_gemm_q(b, max_tok, N, K, (int)wt.i8_group, "i8a8h",
                                  wt.w_i8, wt.w_i8_scale, { q8, s8 }, out_act);
}

/* Helper to declare projection op: ktqi_dense (if ktqi), gemm_nt_q at i8a8h (a stock rotated-int8 or IQR trellis weight,
 * over its group's KtqI8In pair) or gemm_nt (if BF16). site (KtqAq) and/or prep (KtqNtPrep): the op reads its
 * producer-prepared planes from aq_plane (ktqi_abi.h; RAD_U8 for KtqAq, RAD_F16 for KtqNtPrep). */
inline rad_op decl_ktq_proj(RadBuilder* b, int64_t max_tok, int64_t N, int64_t K,
                            const char* default_dtype, const KtqDenseWeight& wt,
                            rad_buf in_act, rad_buf out_act,
                            const KtqAq* site = nullptr, int aq_plane = 0,
                            const KtqNtPrep* prep = nullptr, double softcap = 0.0) {
    /* softcap (ktqi_abi.h v11): only a ktqi head with an f32 out can fuse it; omitted / 0 keeps the old schema. */
    if (wt.is_i8) {
        if (!wt.i8_q8 || !wt.i8_s8) {
            std::fprintf(stderr, "radiance: %s: '%s' is an int8 weight in a place that serves only ktqi or bf16 weights "
                                 "(no int8 activation pair is declared for it)\n", ktq_log_tag(), wt.name);
            return 0;
        }
        (void)in_act;
        return decl_ktq_i8_gemm(b, max_tok, N, K, wt, wt.i8_q8, wt.i8_s8, out_act);
    }
    if (wt.is_ktq) {
        std::vector<rad_weight> wts = { wt.w_codes, wt.w_suh, wt.w_svh };
        if (wt.w_suh1) wts.push_back(wt.w_suh1);

        const bool aq      = wt.is_ktqi && site && site->any();
        const bool prep_on = wt.is_ktqi && prep && prep->serves(&wt);
        if (aq && prep_on && site->planes != prep->planes) return 0;
        const bool shared_plane = (aq && site->shared_suh) || (prep_on && prep->shared_suh);
        const int p_idx = shared_plane ? 0
                        : ((!aq && prep_on && prep->n_members > 0) ? prep->plane_of(&wt) : aq_plane);
        const int n_planes = aq ? site->planes : (prep_on ? prep->planes : 0);
        if (n_planes > 0 && (p_idx < 0 || p_idx + (wt.w_suh1 ? 1 : 0) >= n_planes)) return 0;
        const int iv = (aq && site->op != 0 && site->min_rows > KTQI_AQ_I8V_MIN_ROWS + 1)
                           ? 0
                           : ktq_kernel_opts().int8_verify;
        RadParam params[] = {
            RAD_RANGE("M", 1, max_tok),
            RAD_INT("N", N),
            RAD_INT("K", K),
            RAD_STR("rate", wt.rate),
            RAD_STR("codebook", wt.cb_name),
            RAD_STR("act", wt.act),         /* ktqi_abi.h: every declaration, f16 included */
            RAD_INT("int8_verify", iv),     /* version 8: the model's kernel options */
            RAD_INT("wcache", 1),
            RAD_INT("aq_plane", p_idx),
            RAD_INT("aq_planes", n_planes),
            RAD_F64("softcap", softcap)
        };
        /* with softcap the trailing aq_* params are always present (planes 0 is a no-op), so count 11 */
        rad_op op = rad_decl_op(b, kKtqiDenseOp, params, softcap > 0.0 ? 11 : (n_planes > 0 ? 10 : 8),
                                wts.data(), (int)wts.size());
        if (!op) return 0;
        /* with aq/prep the rows `a` names are the site's input (KtqAq::x / KtqNtPrep::x): read for its row count only */
        rad_buf reads[8];
        int nr = 0;
        reads[nr++] = in_act;
        if (aq) {
            if (site->aq) reads[nr++] = site->aq;
            if (site->aq_xb) reads[nr++] = site->aq_xb;
            if (site->aq_f16) reads[nr++] = site->aq_f16;
            reads[nr++] = site->x;
        }
        if (prep_on) {
            reads[nr++] = prep->buf;
            if (prep->x != in_act && (!aq || prep->x != site->x)) reads[nr++] = prep->x;
        }
        rad_op_reads(b, op, reads, nr);
        rad_op_writes(b, op, &out_act, 1);
        return op;
    } else {
        RadParam params[] = {
            RAD_RANGE("M", 1, max_tok),
            RAD_INT("N", N),
            RAD_INT("K", K),
            RAD_STR("dtype", default_dtype)
        };
        rad_op op = rad_decl_op(b, "gemm_nt", params, 4, &wt.w_bf16, 1);
        if (!op) return 0;
        return rad::arch::rw(b, op, { in_act }, { out_act });
    }
}

/* A row span of a ktqi weight (ktqi_abi.h version 9): output rows [row0, row0 + N) of the weight's rec_rows, the planes
 * the whole weight's (the replicated R16 head split over the ranks); no AQ. Issued as issue_ktq_proj issues the whole. */
inline rad_op decl_ktq_proj_span(RadBuilder* b, int64_t max_tok, int64_t N, int64_t K, const KtqDenseWeight& wt,
                                 int64_t row0, int64_t rec_rows, rad_buf in_act, rad_buf out_act,
                                 double softcap = 0.0, int wcache = 1) {
    if (!wt.is_ktqi) return 0;   /* int8 and bf16 weights have no row span op */
    std::vector<rad_weight> wts = { wt.w_codes, wt.w_suh, wt.w_svh };
    if (wt.w_suh1) wts.push_back(wt.w_suh1);
    RadParam params[] = {
        RAD_RANGE("M", 1, max_tok),
        RAD_INT("N", N),
        RAD_INT("K", K),
        RAD_STR("rate", wt.rate),
        RAD_STR("codebook", wt.cb_name),
        RAD_STR("act", wt.act),
        RAD_INT("int8_verify", ktq_kernel_opts().int8_verify),
        RAD_INT("row0", row0),
        RAD_INT("rec_rows", rec_rows),
        RAD_INT("wcache", wcache),
        RAD_F64("softcap", softcap)
    };
    rad_op op = rad_decl_op(b, kKtqiDenseOp, params, softcap > 0.0 ? 11 : 10, wts.data(), (int)wts.size());
    if (!op) return 0;
    return rad::arch::rw(b, op, { in_act }, { out_act });
}

/* Helper to issue projection at step time. aq: the site quantised this step's rows (KtqAq::issue returned non-null);
 * prep: ktqi_nt_prep pre-rotated this step's f16 planes (KtqNtPrep::issue returned non-null); both null: in_act. */
inline void issue_ktq_proj(RadCtx* c, rad_op op, int64_t T,
                           const KtqDenseWeight& wt, rad_buf in_act, rad_buf out_act,
                           const KtqAq* aq = nullptr, const KtqNtPrep* prep = nullptr) {
    /* RAD_ISSUE_N: the band is T's (the logits run at n_out rows, not the step's n_tok) */
    if (wt.is_i8) {   /* the group's KtqI8In wrote the pair's rows [0, T); operands as LinearQ::step issues them */
        RAD_ISSUE_N(c, op, T, rad::arch::brows(wt.i8_q8, T), rad::arch::brows(wt.i8_s8, T),
                    RAD_W(wt.w_i8), RAD_W(wt.w_i8_scale), rad::arch::brows(out_act, T), RAD_NONE, RAD_NONE);
        return;
    }
    if (wt.is_ktq && aq) {
        RAD_ISSUE_N(c, op, T, rad::arch::brows(aq->x, T),
                  RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh), wt.w_suh1 ? RAD_W(wt.w_suh1) : RAD_NONE,
                  rad::arch::brows(out_act, T), rad::arch::brows(aq->buf_at(T), T));
    } else if (wt.is_ktq && prep && prep->serves(&wt)) {
        RAD_ISSUE_N(c, op, T, rad::arch::brows(prep->x, T),
                  RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh), wt.w_suh1 ? RAD_W(wt.w_suh1) : RAD_NONE,
                  rad::arch::brows(out_act, T), rad::arch::brows(prep->buf, T));
    } else if (wt.is_ktq) {
        if (wt.w_suh1) {
            RAD_ISSUE_N(c, op, T, rad::arch::brows(in_act, T),
                      RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh), RAD_W(wt.w_suh1),
                      rad::arch::brows(out_act, T));
        } else {
            RAD_ISSUE_N(c, op, T, rad::arch::brows(in_act, T),
                      RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh), RAD_NONE,
                      rad::arch::brows(out_act, T));
        }
    } else {
        RAD_ISSUE_N(c, op, T, rad::arch::brows(in_act, T), RAD_W(wt.w_bf16), rad::arch::brows(out_act, T));
    }
}

/* Issue a ktqi projection directly into a 2D column subview (e.g. bcol(qkv, off, N, T)) without
 * an extra pack/cast copy. Caller ensures wt.is_ktqi and 16-byte alignment of column offset/stride. */
inline void issue_ktq_proj_out_opd(RadCtx* c, rad_op op, int64_t T,
                                   const KtqDenseWeight& wt, rad_buf in_act, const RadOperand& out_opd,
                                   const KtqAq* aq = nullptr, const KtqNtPrep* prep = nullptr) {
    if (wt.is_ktq && aq) {
        RAD_ISSUE_N(c, op, T, rad::arch::brows(aq->x, T),
                    RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh),
                    wt.w_suh1 ? RAD_W(wt.w_suh1) : RAD_NONE,
                    out_opd, rad::arch::brows(aq->buf_at(T), T));
    } else if (wt.is_ktq && prep && prep->serves(&wt)) {
        RAD_ISSUE_N(c, op, T, rad::arch::brows(prep->x, T),
                    RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh),
                    wt.w_suh1 ? RAD_W(wt.w_suh1) : RAD_NONE,
                    out_opd, rad::arch::brows(prep->buf, T));
    } else if (wt.w_suh1) {
        RAD_ISSUE_N(c, op, T, rad::arch::brows(in_act, T),
                    RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh), RAD_W(wt.w_suh1), out_opd);
    } else {
        RAD_ISSUE_N(c, op, T, rad::arch::brows(in_act, T),
                    RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh), RAD_NONE, out_opd);
    }
}

/* Helper to issue projection over a row slice [r0, r0 + rows) for multi-pass blocks.
 * When out_r0 >= 0, writes into [out_r0, out_r0 + rows) of out_act instead of [r0, r0 + rows). */
inline void issue_ktq_proj_rows(RadCtx* c, rad_op op, int64_t rows, int64_t r0,
                                const KtqDenseWeight& wt, rad_buf in_act, int64_t in_w,
                                rad_buf out_act, int64_t out_w, const KtqAq* aq = nullptr,
                                int64_t out_r0 = -1, const KtqNtPrep* prep = nullptr) {
    using rad::arch::brow_slice;
    const int64_t yr0 = out_r0 >= 0 ? out_r0 : r0;
    if (wt.is_i8) {   /* the group's KtqI8In wrote the pair's rows [r0, r0 + rows) (issue_rows) */
        RAD_ISSUE_N(c, op, rows, brow_slice(wt.i8_q8, r0, rows, in_w),
                    brow_slice(wt.i8_s8, r0, rows, in_w / wt.i8_group), RAD_W(wt.w_i8), RAD_W(wt.w_i8_scale),
                    brow_slice(out_act, yr0, rows, out_w), RAD_NONE, RAD_NONE);
        return;
    }
    if (wt.is_ktq && aq) {
        const int64_t aw = aq->x_width > 0 ? aq->x_width : in_w;
        RAD_ISSUE_N(c, op, rows, brow_slice(aq->x, r0, rows, aw),
                    RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh),
                    wt.w_suh1 ? RAD_W(wt.w_suh1) : RAD_NONE,
                    brow_slice(out_act, yr0, rows, out_w),
                    rad::arch::brows(aq->buf_at(rows), rows));
    } else if (wt.is_ktq && prep && prep->serves(&wt)) {
        const int64_t pw = prep->x_width > 0 ? prep->x_width : in_w;
        RAD_ISSUE_N(c, op, rows, brow_slice(prep->x, r0, rows, pw),
                    RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh),
                    wt.w_suh1 ? RAD_W(wt.w_suh1) : RAD_NONE,
                    brow_slice(out_act, yr0, rows, out_w),
                    rad::arch::brows(prep->buf, rows));
    } else if (wt.is_ktq) {
        if (wt.w_suh1) {
            RAD_ISSUE_N(c, op, rows, brow_slice(in_act, r0, rows, in_w),
                        RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh), RAD_W(wt.w_suh1),
                        brow_slice(out_act, yr0, rows, out_w));
        } else {
            RAD_ISSUE_N(c, op, rows, brow_slice(in_act, r0, rows, in_w),
                        RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh), RAD_NONE,
                        brow_slice(out_act, yr0, rows, out_w));
        }
    } else {
        RAD_ISSUE_N(c, op, rows, brow_slice(in_act, r0, rows, in_w),
                    RAD_W(wt.w_bf16), brow_slice(out_act, yr0, rows, out_w));
    }
}

/* Declare ktqi_rerank against a KTQ trunk head (natural or replicated R16) for DFlash2 candidate
 * rescoring. Returns the resolved op handle (0 if not applicable or unresolved) and fills
 * rr_w[0..2] with {w_codes, w_suh, w_svh}. */
inline rad_op decl_ktqi_rerank(RadBuilder* b, const KtqDenseWeight& head, const rad::arch::Geom& g,
                               int64_t sr, int64_t rerank_r, bool dh_shard, rad_weight rr_w[3]) {
    if (!head.is_ktqi || (head.codebook != KTQI_CB_MAD && head.codebook != KTQI_CB_CUB) ||
        (!dh_shard && g.world > 1) || !rad_op_declared(b, KTQI_OP_RERANK))
        return 0;
    if (ktq_test_pins().rerank_off) return 0;
    const rad_weight hw[3] = { head.w_codes, head.w_suh, head.w_svh };
    const int64_t N = head.rows > 0 ? head.rows : (head.replicated ? g.n_vocab_all : g.n_vocab);
    const int64_t voff = head.replicated ? 0
                       : (head.span_lo > 0 ? head.span_lo
                                           : (head.rows >= g.n_vocab_all ? 0 : g.vocab_off));
    const int64_t own_off = dh_shard ? g.vocab_off : 0;
    const int64_t own_n   = dh_shard ? g.n_vocab   : g.n_vocab_all;
    RadParam rp[9] = {
        RAD_RANGE("M", 1, sr),
        RAD_INT("R", rerank_r),
        RAD_INT("N", N),
        RAD_INT("K", g.n_embd),
        RAD_STR("rate", head.rate),
        RAD_STR("codebook", head.cb_name),
    };
    int np = 6;
    if (dh_shard || voff != 0) rp[np++] = RAD_INT("vocab_off", voff);
    if (own_off != voff || own_n != N) {
        rp[np++] = RAD_INT("own_off", own_off);
        rp[np++] = RAD_INT("own_n", own_n);
    }
    const rad_op o = rad_decl_op(b, KTQI_OP_RERANK, rp, np, hw, 3);
    if (!o || !rad_op_resolved(b, o)) return 0;
    if (rr_w) {
        for (int i = 0; i < 3; ++i) rr_w[i] = hw[i];
    }
    return o;
}

} /* namespace rad::ktq */

#endif /* KTQ_DENSE_OP_H */
