// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 hazyumps
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance#1394 (mistrallarge5), modified for KTQ-v1 + MXFP4 + libr4d_nemochonk.
/* nemochonk_ktq.cpp: Mistral Large 5 (NemoChonk-Nano-95B and Flash-422B) KTQ architecture plugin.
 *
 * Schedule:
 *   `hybrid_layer_pattern` has one character per sublayer (72 on Nano-95B, 92 on Flash-422B):
 *   `M` (GDP linear attention), `*` (sparse attention, SDSA), `-` (dense FFN), and `E` (shortcut MoE).
 *   Each block pairs one mixer with the immediately following FFN symbol, if present (40 blocks on
 *   Nano-95B: 4 M-, 8 M, 8 *E, 20 ME; 52 blocks on Flash-422B). Mixer tensors use the mixer sublayer
 *   index, dense FFN tensors use the `-` index, and shortcut MoE tensors use their mixer's index.
 *
 * Wide residual:
 *   Three streams live in one [T, 3 * n_embd] buffer (rad_block_wide_resid.h; n_embd = 3072 on
 *   Nano-95B, 5632 on Flash-422B). The embedding enters every stream. Each block runs:
 *     M / *   x = norm(read(S)) -> mixer -> write(S)
 *     M-      then x = norm(read(S)) -> dense FFN -> write(S)
 *     ME / *E x_mix = norm(read(S)), x_route = norm(shortcut_read(S)) from block input;
 *             mixer -> write(S); x_ffn = norm(read(S));
 *             U = routed(x_route) + shared(x_ffn) -> write(S)
 *   The final readout, model norm, and untied head (BF16/FP8/int8/ktqi) emit F32 logits.
 *
 * Blocks and towers:
 *   - GDP linear attention: rad_block_gdp.h (GdpQ) with anchor-form speculative decode support.
 *   - Sparse attention: rad_block_sdsa.h (Sdsa) with BF16 or FP8 core KV cache.
 *   - Shortcut latent MoE and dense FFN: rad_block_latent_moe_ktq.h (NemoChonkMoe, NemoChonkDense).
 *   - Speculation: DFlash-2 external drafter (rad_block_dflash2_ktq.h) or serial/coupled MTP draft
 *     head (rad_block_ml5_mtp.h, Ml5Mtp) at layer index n_sub.
 *   - Pixtral BF16 vision tower: rad_block_vision.h (PixtralNative, ImageRows).
 *
 * Metadata contract:
 *   Reads standard HF fields from RadModelMeta plus flattened params.json keys
 *   (`hybrid_layer_pattern`, `gdp.*`, `dsa.*`, `moe.*`, `residual.wide_residual.*`, `ffn_type`,
 *   `squared_relu_tanh_clamp_scale`, `tied_embeddings`, `softmax_tanh_gating`, `mtp.*`,
 *   `vision_encoder.*`). Refuses unsupported variant keys explicitly in read_shape(). */
#include <arch/rad_linear.h>

#include "ktq_dense_op.h"
#include "ktq_host_table.h"
#include "rad_block_dflash2_ktq.h"
#include "rad_block_wide_resid.h"
#include "rad_block_gdp.h"
#include "rad_block_sdsa.h"
#include "rad_block_latent_moe_ktq.h"
#include "chat.h"
#include "rad_block_vision.h"
#include "rad_block_ml5_mtp.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace nemochonk_ktq {
using namespace rad::arch;
using rad::ktq::Dflash2;
using rad::ktq::Dflash2MetaOpts;
using rad::ktq::KtqActScope;
using rad::ktq::KtqDenseWeight;
using rad::ktq::decl_ktq_proj;
using rad::ktq::decl_ktq_proj_span;
using rad::ktq::decl_ktq_weight;
using rad::ktq::decl_ktq_weight_span;
using rad::ktq::decl_ktqi_rerank;
using rad::ktq::declare_dflash2_from_meta;
using rad::ktq::issue_ktq_proj;
using mistrallarge5::ImageRows;
using mistrallarge5::PixtralNative;
inline const RadChatFormat* chat_format(const RadModelMeta* m) { return mistrallarge5::chat_format(m); }

/* The release's MTP depth (params.json mtp.n_layers = 1): its one layer, mtp_layers.0, owns weight
 * group and layer index n_sub; anything grouped after the trunk starts past it. */
constexpr int kMtpLayers = 1;

/* One block of the schedule: its mixer, its FFN, and the sublayer indices the checkpoint uses. */
struct Block {
    char mixer = 'M';   /* 'M' GDP, '*' SDSA */
    char ffn = 0;       /* 0 none, '-' dense, 'E' shortcut MoE */
    int  mix = 0;       /* the mixer's sublayer index: its tensors, its KV binding */
    int  ffn_at = -1;   /* the sublayer whose index names the FFN's tensors */
};

/* The released geometry this graph is written for; a checkpoint that differs is refused by name. */
struct Shape {
    int64_t n_embd = 0, n_sub = 0, ff_dense = 0;
    double  clamp = 0.0;
    std::string pattern;
    std::vector<Block> blocks;
    WideResid::Config wr{};
    GdpQ::Config      gdp{};          /* the checkpoint's heads (n_head = n_head_all); a rank splits */
    NemoChonkFfnShape moe{};          /* base routed and shared geometry (dense_ff = the `-` width) */
    /* Optional per-layer routed expert width overrides (`moe.expert_hidden_dim_per_layer.<L>`),
     * keyed by sublayer index (or n_sub for the MTP layer). shared_ff stays at base moe.shared_ff. */
    std::unordered_map<int64_t, int64_t> expert_ff_by_layer;
    int64_t moe_ff_at(int l) const {
        auto it = expert_ff_by_layer.find(l);
        return it != expert_ff_by_layer.end() ? it->second : moe.expert_ff;
    }
    NemoChonkFfnShape moe_shape_for(int l) const {
        NemoChonkFfnShape ls = moe;
        ls.expert_ff = moe_ff_at(l);
        return ls;
    }
    int64_t idx_heads = 4;            /* dsa.n_heads (4 on Nano, 8 on Flash) */
    int n_gdp = 0, n_sdsa = 0, n_dense = 0, n_moe = 0;
    int n_mtp = 0;                    /* mtp.n_layers: 1 when the checkpoint carries the head */
    bool fp8_kv = false;              /* dsa.fp8_kv_cache != 0 */
    bool mtp_kv_bf16 = false;         /* mtp.dsa.fp8_kv_cache == 0 (BF16 core KV for MTP) */
};

static const char* gets(const RadModelMeta* m, const char* k) { return rad_meta_gets(m, k, ""); }
static bool has(const RadModelMeta* m, const char* k) { return rad_meta_gets(m, k, nullptr); }
static bool is(const RadModelMeta* m, const char* k, const char* v) {
    return !std::strcmp(gets(m, k), v);
}
/* Check whether metadata carries any flattened dotted child under `k.`. */
static bool has_child(const RadModelMeta* m, const char* k) {
    const size_t n = std::strlen(k);
    for (int i = 0; i < m->n_kv; ++i) {
        const char* key = m->kv_key[i];
        if (key && !std::strncmp(key, k, n) && key[n] == '.') return true;
    }
    return false;
}
/* A flag or optional setting that must be off: absent (JSON null), empty, 0 or false, and not an
 * object with any child set (an object-valued setting such as yarn is on whatever it holds). */
static bool off(const RadModelMeta* m, const char* k) {
    if (has_child(m, k)) return false;
    const char* v = rad_meta_gets(m, k, nullptr);
    return !v || !*v || !std::strcmp(v, "0") || !std::strcmp(v, "false") ||
           !std::strcmp(v, "False") || !std::strcmp(v, "None") || !std::strcmp(v, "null");
}

/* The pattern into blocks (vLLM's layer_pattern.py:19-52): a mixer opens a block, an FFN symbol
 * attaches to the mixer right before it. */
static bool parse_pattern(const std::string& p, std::vector<Block>& out) {
    out.clear();
    for (size_t i = 0; i < p.size(); ++i) {
        const char c = p[i];
        if (c == 'M' || c == '*') {
            Block bl;
            bl.mixer = c;
            bl.mix = (int)i;
            out.push_back(bl);
        } else if (c == '-' || c == 'E') {
            if (out.empty() || out.back().ffn || out.back().mix != (int)i - 1) return false;
            out.back().ffn = c;
            /* The MoE's tensors are stored under the mixer's index (moe.shortcut_moe_pos1). */
            out.back().ffn_at = c == 'E' ? out.back().mix : (int)i;
        } else {
            return false;
        }
    }
    return !out.empty();
}

static int read_shape(const RadModelMeta* meta, Shape& s) {
    s.n_embd = meta->n_embd;
    s.pattern = gets(meta, "hybrid_layer_pattern");
    s.n_sub = (int64_t)s.pattern.size();
    const bool pattern_ok = parse_pattern(s.pattern, s.blocks);
    for (const Block& bl : s.blocks) {
        s.n_gdp += bl.mixer == 'M';
        s.n_sdsa += bl.mixer == '*';
        s.n_dense += bl.ffn == '-';
        s.n_moe += bl.ffn == 'E';
    }
    s.ff_dense = meta->n_ff;
    s.clamp = rad_meta_getf(meta, "squared_relu_tanh_clamp_scale", 0.0);

    s.n_mtp = (int)rad_meta_geti(meta, "mtp.n_layers", 0);
    s.fp8_kv = rad_meta_geti(meta, "dsa.fp8_kv_cache", 0) != 0;
    s.mtp_kv_bf16 = has(meta, "mtp.dsa.fp8_kv_cache") &&
                    rad_meta_geti(meta, "mtp.dsa.fp8_kv_cache", 0) == 0;
    s.wr.streams = rad_meta_geti(meta, "residual.wide_residual.num_residuals", 0);
    s.wr.max_forget = rad_meta_getf(meta, "residual.wide_residual.retention.max_forget", -1.0);

    s.gdp.n_head_all = rad_meta_geti(meta, "gdp.n_qk_heads", 0);
    s.gdp.n_head = s.gdp.n_head_all;
    s.gdp.head_k = rad_meta_geti(meta, "gdp.qk_head_dim", 0);
    s.gdp.head_v = rad_meta_geti(meta, "gdp.v_head_dim", 0);
    s.gdp.conv_width = rad_meta_geti(meta, "gdp.conv_kernel_size", 0);
    s.gdp.householder = rad_meta_geti(meta, "gdp.num_householder", 0);
    s.gdp.norm_eps = meta->rms_eps;

    s.moe.embd = s.n_embd;
    s.moe.dense_ff = s.ff_dense;
    s.moe.experts = rad_meta_geti(meta, "moe.num_experts", 0);
    s.moe.top_k = rad_meta_geti(meta, "moe.num_experts_per_tok", 0);
    s.moe.latent = rad_meta_geti(meta, "moe.expert_latent_dim", 0);
    s.moe.expert_ff = rad_meta_geti(meta, "moe.expert_hidden_dim", 0);
    s.moe.shared_ff = s.moe.expert_ff * rad_meta_geti(meta, "moe.num_shared_experts", 0);
    s.moe.route_scale = rad_meta_getf(meta, "moe.routed_scale", 0.0);
    s.moe.clamp = s.clamp;
    s.moe.eps = meta->rms_eps;

    /* Optional per-layer routed expert widths (`moe.expert_hidden_dim_per_layer.<L>`). Uniform
     * containers omit these keys and inherit `moe.expert_hidden_dim` on every layer. */
    {
        static const char* const kPfx = "moe.expert_hidden_dim_per_layer.";
        const size_t pn = std::strlen(kPfx);
        for (int i = 0; i < meta->n_kv; ++i) {
            const char* key = meta->kv_key[i];
            if (!key || std::strncmp(key, kPfx, pn) != 0) continue;
            const char* sfx = key + pn;
            char* ke = nullptr;
            const long long lay = std::strtoll(sfx, &ke, 10);
            if (!*sfx || !ke || *ke || lay < 0) {
                fprintf(stderr, "radiance: mistrallarge5: invalid per-layer expert width key '%s'\n",
                        key);
                return RAD_E_UNSUPPORTED;
            }
            const char* vs = rad_meta_gets(meta, key, "");
            char* ve = nullptr;
            const long long w = std::strtoll(vs, &ve, 10);
            if (!*vs || !ve || *ve || w <= 0 || w % 128 != 0) {
                fprintf(stderr, "radiance: mistrallarge5: %s is '%s'; expected a positive "
                                "multiple of 128\n", key, vs);
                return RAD_E_UNSUPPORTED;
            }
            bool valid_lay = (s.n_mtp > 0 && lay == s.n_sub);
            for (const Block& bl : s.blocks)
                if (bl.ffn == 'E' && bl.ffn_at == lay) valid_lay = true;
            if (!valid_lay) {
                fprintf(stderr, "radiance: mistrallarge5: %s targets sublayer %lld, which is not "
                                "a MoE layer\n", key, lay);
                return RAD_E_UNSUPPORTED;
            }
            s.expert_ff_by_layer[lay] = (int64_t)w;
        }
    }

    /* dsa.sharing: one entry per sublayer, `full` at every `*` sublayer (each SDSA layer owns
     * its own indexer) and `off` elsewhere; an absent key means the same. */
    bool sharing_ok = true;
    {
        int64_t i = 0;
        for_each_token(gets(meta, "dsa.sharing"), [&](const char* t, size_t n) {
            const bool star = i < s.n_sub && s.pattern[(size_t)i] == '*';
            sharing_ok = sharing_ok && token_is(t, n, star ? "full" : "off");
            ++i;
            return true;
        });
        sharing_ok = sharing_ok && (i == 0 || i == s.n_sub);
    }
    /* Variant keys: Nano uses null decay lower bound and score-space router bias; Flash uses
     * finite negative decay lower bound (-20.0) and logit-space router bias. */
    s.gdp.decay_lower_bound = -INFINITY;
    if (s.n_gdp && has(meta, "gdp.decay.lower_bound")) {
        const double lb = rad_meta_getf(meta, "gdp.decay.lower_bound", 1.0);
        if (!std::isfinite(lb) || lb > 0.0) {
            fprintf(stderr, "radiance: mistrallarge5: gdp.decay.lower_bound is %s; expected null "
                            "or a finite non-positive number\n",
                    gets(meta, "gdp.decay.lower_bound"));
            return RAD_E_UNSUPPORTED;
        }
        s.gdp.decay_lower_bound = lb;
    }
    s.moe.router_bias_logit = false;
    if (s.n_moe && has(meta, "moe.router_bias_space")) {
        if (is(meta, "moe.router_bias_space", "logit")) {
            s.moe.router_bias_logit = true;
        } else if (!is(meta, "moe.router_bias_space", "score")) {
            fprintf(stderr, "radiance: mistrallarge5: moe.router_bias_space is %s; expected score "
                            "or logit\n",
                    gets(meta, "moe.router_bias_space"));
            return RAD_E_UNSUPPORTED;
        }
    }
    const bool any_sdsa = s.n_sdsa > 0, any_moe = s.n_moe > 0;
    s.idx_heads = any_sdsa ? rad_meta_geti(meta, "dsa.n_heads", 0) : 4;
    const struct {
        const char* what;
        bool ok;
    } need[] = {
        { "a hybrid_layer_pattern of M, *, - and E, each - or E right after a mixer",
          pattern_ok },
        { "num_hidden_layers equal to the pattern's sublayer count",
          pattern_ok && meta->n_layers == s.n_sub },
        { "megatron layer naming", !has(meta, "layer_naming_convention") ||
                                       is(meta, "layer_naming_convention", "megatron") },
        { "a wide residual of 1 to 8 streams with max_forget in [0, 1]",
          WideResid::config_ok(s.wr) },
        { "replicated embeddings into the streams (wide_embedding false)",
          off(meta, "residual.wide_residual.wide_embedding") },
        { "no residual discount", off(meta, "residual.residual_discount") },
        { "a residual stream in the activation dtype (residual_in_fp32 false)",
          off(meta, "residual_in_fp32") },
        { "untied embeddings", off(meta, "tied_embeddings") && off(meta, "tie_word_embeddings") },
        { "no logit soft-cap (softmax_tanh_gating null)", off(meta, "softmax_tanh_gating") },
        { "no llama-4 attention scaling, YaRN, ssmax scaling or KV sharing",
          off(meta, "llama_4_scaling") && off(meta, "yarn") && off(meta, "ssmax_scaling") &&
              off(meta, "kv_sharing") && off(meta, "lerope") },
        { "no q LoRA (the SDSA core is plain MQA)", off(meta, "q_lora_rank") },
        { "squared_relu FFNs with a positive tanh clamp scale",
          is(meta, "ffn_type", "squared_relu") && s.clamp > 0 && std::isfinite(s.clamp) },
        { "a dense FFN width (intermediate_size) of whole 128-column blocks",
          s.n_dense == 0 || (s.ff_dense > 0 && s.ff_dense % RAD_SCALE_GROUP == 0) },
        { "GDP heads: qk and v head counts, dims, a conv width and Householder steps",
          s.n_gdp == 0 || (s.gdp.n_head_all > 0 &&
                           rad_meta_geti(meta, "gdp.n_v_heads", 0) == s.gdp.n_head_all &&
                           s.gdp.head_k > 0 && s.gdp.head_v > 0 && s.gdp.conv_width > 1 &&
                           s.gdp.householder >= 1) },
        { "a mamba2 output gate and softplus decay",
          s.n_gdp == 0 || (is(meta, "gdp.output_gate", "mamba2") &&
                           is(meta, "gdp.decay.activation", "softplus")) },
        { "NoPE sparse attention (dsa.rope_head_dim 0, nope)",
          !any_sdsa || (rad_meta_geti(meta, "dsa.rope_head_dim", -1) == 0 &&
                        (!has(meta, "nope") || is(meta, "nope", "nope"))) },
        { "an indexer of 1..64 heads x 128 with a top-2048 selection and a 1e-6 norm eps",
          !any_sdsa || (s.idx_heads >= 1 && s.idx_heads <= 64 &&
                        rad_meta_geti(meta, "dsa.head_dim", 0) == Sdsa::kIdxDim &&
                        rad_meta_geti(meta, "dsa.topk", 0) == Sdsa::kTopk &&
                        rad_meta_getf(meta, "dsa.norm_eps", 0.0) == Sdsa::kIdxEps &&
                        off(meta, "dsa.ssmax_scaling")) },
        { "dsa.sharing full exactly at the sparse-attention sublayers", sharing_ok },
        { "NORMALIZED_SIGMOID routing with a score- or logit-space load-balancing bias",
          !any_moe || (is(meta, "moe.renorm_strategy", "NORMALIZED_SIGMOID") &&
                       (is(meta, "moe.router_bias_space", "score") ||
                        is(meta, "moe.router_bias_space", "logit")) &&
                       !off(meta, "moe.use_load_balancing_bias")) },
        { "ungrouped routing every layer", !any_moe ||
              (rad_meta_geti(meta, "moe.num_expert_groups", 1) == 1 &&
               rad_meta_geti(meta, "moe.num_expert_groups_per_tok", 1) == 1 &&
               rad_meta_geti(meta, "moe.route_every_n", 1) == 1) },
        { "routed experts (at most 512) with a top-k, a latent with its RMSNorm, one shared "
          "expert and a positive routed scale",
          !any_moe || (s.moe.experts > 0 && s.moe.experts <= 512 && s.moe.top_k > 0 &&
                       s.moe.top_k <= s.moe.experts && s.moe.latent > 0 &&
                       !off(meta, "moe.expert_latent_rms_norm") && s.moe.expert_ff > 0 &&
                       rad_meta_geti(meta, "moe.num_shared_experts", 0) == 1 &&
                       s.moe.route_scale > 0) },
        { "the shortcut MoE in position 1 (moe.shortcut_moe_pos1)",
          !any_moe || !off(meta, "moe.shortcut_moe_pos1") },
    };
    for (const auto& n : need)
        if (!n.ok) {
            fprintf(stderr, "radiance: mistrallarge5: this plugin serves %s, and the checkpoint "
                            "differs\n", n.what);
            return RAD_E_UNSUPPORTED;
        }
    return RAD_OK;
}

/* Check that the checkpoint's MTP config matches the supported single-layer sequential head. */
static int check_mtp(const RadModelMeta* m, int64_t idx_heads) {
    auto str_is = [&](const char* k, const char* v) { return !has(m, k) || is(m, k, v); };
    auto int_is = [&](const char* k, int64_t v) { return !has(m, k) || rad_meta_geti(m, k, v) == v; };
    auto on = [&](const char* k) { return !has(m, k) || !off(m, k); };
    auto bool_ok = [&](const char* k) {
        return !has(m, k) || off(m, k) || is(m, k, "1") || is(m, k, "true") || is(m, k, "True");
    };
    const struct {
        const char* what;
        bool ok;
    } need[] = {
        { "one MTP layer (mtp.n_layers 1)", rad_meta_geti(m, "mtp.n_layers", 0) == 1 },
        { "megatron input norms (mtp.norm_strategy)", str_is("mtp.norm_strategy", "megatron") },
        { "an MoE layer (mtp.is_moe, optional mtp.shortcut_moe)",
          on("mtp.is_moe") && bool_ok("mtp.shortcut_moe") },
        { "NoPE attention (mtp.nope)", str_is("mtp.nope", "nope") &&
                                           int_is("mtp.dsa.rope_head_dim", 0) },
        { "an indexer matching the trunk's dsa.n_heads x 128, top-2048, norm eps 1e-6, unshared",
          int_is("mtp.dsa.n_heads", idx_heads) && int_is("mtp.dsa.head_dim", Sdsa::kIdxDim) &&
              int_is("mtp.dsa.topk", Sdsa::kTopk) &&
              (!has(m, "mtp.dsa.norm_eps") ||
               rad_meta_getf(m, "mtp.dsa.norm_eps", 0.0) == Sdsa::kIdxEps) &&
              !has(m, "mtp.dsa.sharing") && !has_child(m, "mtp.dsa.sharing") &&
              off(m, "mtp.dsa.ssmax_scaling") },
        { "a sequential MTP head (no mtp.dspark, no ragged attention)",
          off(m, "mtp.dspark") && off(m, "mtp.ragged_attention") },
    };
    for (const auto& n : need)
        if (!n.ok) {
            fprintf(stderr, "radiance: mistrallarge5: the MTP head served is %s, and the "
                            "checkpoint's differs\n", n.what);
            return RAD_E_UNSUPPORTED;
        }
    return RAD_OK;
}

/* Asymmetric Ping-Pong TBO (2x2048) for TP prefill is opt-in via RADIANCE_NEMO_TBO=1 so default
 * runs allocate zero extra VRAM (protecting Nano True-1M) while allowing controlled A/B on TP4/TP8. */
static bool want_tbo() {
    const char* e = std::getenv("RADIANCE_NEMO_TBO");
    return e && e[0] == '1' && !e[1];
}

/* One all-reduce of [rows, n_embd] in place, or 0 at one rank. */
static rad_op reduce(RadBuilder* b, const Geom& g, rad_buf x, bool exact = false) {
    if (g.world <= 1) return 0;
    return rw(b, RAD_OP(b, "all_reduce",
                        RAD_PARAMS(RAD_INT("world_size", g.world),
                                   RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                   RAD_STR("dtype", g.dtype),
                                   RAD_INT("exact", exact ? 1 : WideResid::stock_ar_exact(g)),
                                   RAD_INT("min_bytes", g.wire_min_bytes)),
                        RAD_NOWEIGHTS),
              { x }, { x });
}

/* A block's declared pieces, in issue order. */
struct Layer {
    Block          bl{};
    WideRead       mix_read{}, route_read{}, ffn_read{};
    WideRead2      read2{};
    WideWrite      mix_write{}, ffn_write{};
    int64_t        mix_read_fused_rows = 0, ffn_read_fused_rows = 0;
    GdpQ           gdp{};
    Sdsa           sdsa{};
    NemoChonkDense    dense{};
    NemoChonkMoe      moe{};
    NemoChonkFfnShape moe_shape{};
    NemoChonkMoe::Config moe_cfg{};
    MoeQKTQ::Src      moe_probed{};
    bool              moe_is_probed = false;
    int64_t           local_eff_w = 0;
    WeightAhead       next_ahead{};   /* the next block's first GEMM, beside this block's last all-reduce */
};

struct Model {
    struct ExpertWire {
        rad_buf egu = 0;
        ActQ    eff{};
    };
    Names nm{};
    Geom  g{};
    Shape s{};
    std::vector<Layer> layers;
    /* This rank's GDP geometry (whole heads), and the per-model state and conv groups. */
    GdpQ::Config gdp_cfg{};
    rad_kvgroup  gdp_state = 0, gdp_conv = 0;
    GdpQ::Wire   gdp_wire{};
    Sdsa::Wire   sdsa_wire{};
    Sdsa::Caches sdsa_caches{}, mtp_caches{};
    Sdsa::Config sdsa_cfg{}, mtp_sdsa_cfg{};
    NemoChonkDense::Wire dense_wire{};
    NemoChonkMoe::Config moe_cfg{}, mtp_moe_cfg{};
    NemoChonkMoe::Wire   moe_wire{}, mtp_moe_wire{};
    NemoChonkFfnShape    moe_shape{}, mtp_moe_shape{};
    std::map<int64_t, ExpertWire> moe_exp_wires; /* keyed by local expert width (exact stride) */
    int64_t              mtp_local_eff_w = 0;
    bool                 mtp_same_wire = false;
    bool                 want_mtp_ws = false;
    bool                 can_mtp_ws = false;
    int64_t              mtp_sff_align = RAD_SCALE_GROUP;
    bool                 any_ktqi = false;
    rad::ktq::KtqAqBuf   aq{};
    rad::ktq::KtqAqBuf   aq_route{};
    rad::ktq::KtqNtPrepBuf nt_prep_buf{};
    rad::ktq::KtqNtPrepBuf nt_prep_route_buf{};
    /* An int8 trunk (i8 codes, a scale per 128 or IQ8R's 256 of K), from the first dense FFN's w2;
     * a bf16 trunk sets Geom::w_bf16 instead. */
    bool    trunk_i8 = false, trunk_rot = false;
    bool    gdp_out_i8 = false;
    int64_t trunk_g8 = RAD_SCALE_GROUP;
    int64_t ffn_in_g8 = RAD_SCALE_GROUP;
    int64_t dff_g8 = RAD_SCALE_GROUP;
    int64_t sff_g8 = RAD_SCALE_GROUP;
    int64_t dff_align = RAD_SCALE_GROUP;
    int64_t sff_align = RAD_SCALE_GROUP;
    int64_t gdp_out_g8 = RAD_SCALE_GROUP;
    int64_t fc2_g8 = RAD_SCALE_GROUP;
    int64_t draft_vocab_parts = 2;
    std::vector<int32_t> draft_vocab;
    int64_t readout_fused_rows = 0;
    bool    need_moe_eff_x = true;
    bool    need_moe_mx_act = true;
    bool    need_dense_ff_x = true;
    bool    need_shared_ff_x = true;
    bool    dual_lane = false;
    bool    route_marked = false;   /* the routing's buffers share no bytes with a mixer's */
    bool    tbo_enabled = false;
    rad_buf tbo_cu = 0;
    int32_t* tbo_cu_h = nullptr;
    bool    tbo_cu_tried = false;
    Model() = default;
    ~Model() {
        if (tbo_cu_h) rad_dev_free(tbo_cu_h, RAD_MEM_HOST_PINNED);
    }
    rad_buf embd = 0, embd_host = 0, S = 0, rd = 0, y = 0, final_hidden = 0, logit_input = 0, logits = 0;
    rad_buf logits_pad = 0, logits_span = 0;
    ActQ    act{}, ffn_act{}, route{};
    rad_weight token = 0, head = 0;
    rad::ktq::KtqHostTable tok_host{};
    KtqDenseWeight wt_head{};
    int64_t head_rows = 0, head_vocab = 0, head_col_off = 0, head_span_rows = 0;
    bool    head_padded = false;
    rad_op  embed = 0, embed_copy = 0, embed_zero = 0, embed_ar = 0, gather = 0, head_op = 0;
    rad_op  op_logits_span = 0, op_logits_gather = 0, op_logits_slice = 0;
    /* The vision tower and the scatter of its rows into the embedding (0 when not declared). */
    PixtralNative vision{};
    ImageRows     inject{};
    WideEnter   enter{};
    WideReadout readout{};
    /* Optional calibration range (ctx->calib_dir / RADIANCE_CALIB_DIR) for MTP RAD_DRAFT_HISTORY. */
    const char* calib_out_dir = nullptr;
    int64_t     calib_tokens = 0, calib_layer_lo = 0, calib_layer_hi = 0;
    bool        mtp_calib = false;
    /* The draft head and its layer (index n_sub), declared only when the deployment speculates. */
    bool         want_mtp = false, have_mtp = false, mtp_shortcut_moe = false;
    Ml5Mtp       mtp{};
    Sdsa         mtp_sdsa{};
    NemoChonkMoe mtp_moe{};
    MoeQKTQ::Src mtp_moe_probed{};
    bool         mtp_moe_is_probed = false;
    /* Optional DFlash-2 block-diffusion drafter (preferred over MTP when draft.architectures
     * names DFlash2). */
    bool          want_df = false, have_df = false;
    Dflash2       df{};
    Dflash2::Wire dfw{};
    rad_kvgroup   kv_draft = 0;
    enum { MAX_TAPS = 8 };
    int     n_taps = 0;
    int     tap_block[MAX_TAPS] = {};
    rad_buf b_dfsrc = 0;
    rad_op  op_tap_copy = 0, op_tap_final_copy = 0;
};

static bool dflash2_named(const RadModelMeta* meta) {
    const char* da = rad_meta_gets(meta, "draft.architectures", "");
    return da && std::strstr(da, "DFlash2") != nullptr;
}

static bool dflash2_taps_valid(const RadModelMeta* meta, int64_t n_blocks, int* out, int max_taps,
                               int* n_out) {
    const char* ids = rad_meta_gets(meta, "draft.dflash_config.target_layer_ids", nullptr);
    if (!ids || !*ids) return false;
    int named = 0;
    for_each_token(ids, [&](const char*, size_t) {
        ++named;
        return true;
    });
    if (named <= 0 || named > max_taps) return false;
    const int kept = parse_layer_ids(ids, n_blocks, out, max_taps);
    if (kept != named) return false;
    if (n_out) *n_out = kept;
    return true;
}

static int declare_dflash2_taps(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    const auto& g = m.g;
    const auto& s = m.s;
    const char* ids = rad_meta_gets(meta, "draft.dflash_config.target_layer_ids", nullptr);
    if (!dflash2_taps_valid(meta, (int64_t)s.blocks.size(), m.tap_block, Model::MAX_TAPS, &m.n_taps)) {
        fprintf(stderr, "radiance: nemochonk_ktq: DFlash2 target_layer_ids '%s' must name 1..%d "
                        "valid blocks in 0..%zu\n",
                ids ? ids : "", Model::MAX_TAPS, s.blocks.size() - 1);
        return RAD_E_INVAL;
    }
    m.b_dfsrc = decl_b(b, m.nm.f("dflash_src"), RAD_BF16, { g.max_tok, (int64_t)m.n_taps * g.n_embd });
    if (!m.b_dfsrc) return RAD_E_INVAL;
    auto decl_copy = [&](rad_buf src) {
        return rw(b, RAD_OP(b, "pool_rows",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                       RAD_INT("k", 1), RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { src }, { m.b_dfsrc });
    };
    m.op_tap_copy = decl_copy(m.act.x);
    m.op_tap_final_copy = decl_copy(m.final_hidden);
    if (!m.op_tap_copy || !m.op_tap_final_copy) return RAD_E_INVAL;
    return RAD_OK;
}

static int declare_dflash2(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx,
                           Model& m) {
    const auto& g = m.g;
    const auto& s = m.s;
    const int base_layer = (int)s.n_sub + kMtpLayers +
                           (int)rad_meta_geti(meta, "vision_encoder.num_hidden_layers", 0);
    const char* re = std::getenv("RADIANCE_DF2_REPL");
    const bool repl_layers = (g.world > 1) && !(re && re[0] == '0' && !re[1]);
    if (!repl_layers) {
        Dflash2MetaOpts o{};
        o.tag            = "NemoChonk-DFlash2";
        o.log_prefix     = "radiance: nemochonk_ktq";
        o.ck_head        = m.wt_head.is_ktqi ? "output.weight" : nullptr;
        o.base_layer     = base_layer;
        o.n_taps         = m.n_taps;
        o.src_buf        = m.b_dfsrc;
        o.tok_embd       = m.token;
        o.head_w         = 0;
        o.kv_repl_ok     = true;
        o.probe_i8       = true;
        o.allow_mixed_kv = true;
        o.on_wire = [](RadBuilder* wb, const Geom& dg, int64_t, int64_t sr, Dflash2& df,
                       Dflash2::Wire&, void* p) -> int {
            auto* mm = static_cast<Model*>(p);
            df.emb_host = mm->tok_host;
            if (mm->wt_head.is_ktqi) {
                const bool dh_shard = Dflash2::head_sharded(dg);
                const rad_op ro = decl_ktqi_rerank(wb, mm->wt_head, mm->g, sr,
                                                   Dflash2::kRerankR, dh_shard, df.rr_w);
                if (ro) {
                    df.op_rr_ext = ro;
                    df.top_w = Dflash2::kRerankR;
                }
            } else {
                df.w_thead = mm->head;
            }
            return RAD_OK;
        };
        o.on_wire_ctx = &m;
        RAD_ARCH_TRY(declare_dflash2_from_meta(b, m.nm, meta, ctx, g, o, &m.df, &m.dfw,
                                               &m.kv_draft));
        if (m.df.op_rr_ext) {
            const bool dh_shard = m.dfw.dpair != 0;
            const rad_buf rd[2] = { m.dfw.sel_h, m.dfw.cand };
            const rad_buf wr[3] = { m.dfw.cand, m.dfw.unary, m.dfw.dpair };
            rad_op_reads(b, m.df.op_rr_ext, rd, 2);
            rad_op_writes(b, m.df.op_rr_ext, wr, dh_shard ? 3 : 2);
        }
        m.have_df = true;
        return RAD_OK;
    }

    Geom dg{};
    RAD_ARCH_TRY(drafter_geom(dg, g, meta, "NemoChonk-DFlash2", true, true));

    Dflash2::Config dc{};
    dc.n_taps      = m.n_taps;
    dc.block       = ctx->max_spec + 1;
    dc.taps        = rad_meta_geti(meta, "draft.dflash_config.conv_kernel_size", 2);
    dc.group       = rad_meta_geti(meta, "draft.dflash_config.conv_group_size", 16);
    dc.sel_rank    = rad_meta_geti(meta, "draft.dflash_config.selector_rank", 0);
    dc.sel_topk    = rad_meta_geti(meta, "draft.dflash_config.selector_top_k", 0);
    dc.repl_layers = true;
    if (dc.sel_rank <= 0 || dc.sel_topk <= 0) {
        fprintf(stderr, "radiance: nemochonk_ktq: the DFlash2 drafter states no selector geometry "
                        "(rank %lld, top_k %lld)\n",
                (long long)dc.sel_rank, (long long)dc.sel_topk);
        return RAD_E_INVAL;
    }

    uint32_t slide_mask = 0;
    {
        const char* lt = rad_meta_gets(meta, "draft.layer_types", nullptr);
        std::vector<int> sliding;
        if (lt && *lt)
            RAD_ARCH_TRY(parse_layer_kinds("NemoChonk-DFlash2", lt, { "sliding_attention" },
                                           "full_attention", &sliding));
        const bool any_full = std::find(sliding.begin(), sliding.end(), 0) != sliding.end();
        const bool any_slide = std::find(sliding.begin(), sliding.end(), 1) != sliding.end();
        if (any_full && any_slide && (int64_t)sliding.size() != dg.n_layer) {
            fprintf(stderr, "radiance: nemochonk_ktq: the DFlash2 drafter layer_types length (%zu) "
                            "!= num_hidden_layers (%lld)\n",
                    sliding.size(), (long long)dg.n_layer);
            return RAD_E_INVAL;
        }
        if (any_full && any_slide) {
            for (int64_t l = 0; l < dg.n_layer; ++l) {
                if (sliding[(size_t)l] == 0) dc.full_mask |= (1u << l);
                else slide_mask |= (1u << l);
            }
        }
        dc.causal = rad_meta_geti(meta, "draft.is_causal", 0) ? 1 : 0;
        if (any_slide || rad_meta_geti(meta, "draft.use_sliding_window", 0) ||
            rad_meta_geti(meta, "draft.dflash_config.use_swa", 0))
            dc.window = rad_meta_geti(meta, "draft.dflash_config.swa_window_size",
                                      rad_meta_geti(meta, "draft.sliding_window", 0));
        if (any_full && !any_slide) dc.window = 0;
        if (any_slide && dc.window <= 0) {
            fprintf(stderr, "radiance: nemochonk_ktq: DFlash2 drafter has sliding layers with "
                            "window %lld\n", (long long)dc.window);
            return RAD_E_INVAL;
        }
        const char* nr = rad_meta_gets(meta, "draft.no_rope_layers", nullptr);
        if (nr && *nr) {
            bool bad = false;
            for_each_token(nr, [&](const char* tok, size_t len) {
                char buf[32];
                if (len == 0 || len >= sizeof buf) {
                    bad = true;
                    return false;
                }
                std::memcpy(buf, tok, len);
                buf[len] = 0;
                char* end = nullptr;
                const int64_t idx = std::strtol(buf, &end, 10);
                if (end == buf || *end != 0 || idx < 0 || idx >= dg.n_layer || idx >= 32) {
                    bad = true;
                    return false;
                }
                dc.no_rope_mask |= (1u << idx);
                return true;
            });
            if (bad) return RAD_E_INVAL;
        }
    }

    const long long trained = rad_meta_geti(meta, "draft.dflash_config.block_size", 0);
    if (dc.block < 2 || (dc.block & (dc.block - 1))) {
        fprintf(stderr, "radiance: nemochonk_ktq: DFlash2's convolution masks the block position "
                        "with block_size - 1, so the query block has to be a power of two (%d "
                        "draft tokens -> %lld, trained at %lld)\n",
                ctx->max_spec, (long long)dc.block, trained);
        return RAD_E_UNSUPPORTED;
    }
    if (trained > 0 && trained != dc.block)
        rad_note(b, "DFlash2 was trained at block_size %lld (%lld draft tokens) and runs at %lld; "
                    "it accepts less away from its trained block length",
                 trained, trained - 1, (long long)dc.block);

    const double escale = rad_meta_getf(meta, "draft.dflash_config.input_embedding_scale", 1.0);
    const double omul   = rad_meta_getf(meta, "draft.dflash_config.output_multiplier", 1.0);
    const double scap   = rad_meta_getf(meta, "draft.dflash_config.final_logit_softcapping", 0.0);
    if (escale != 1.0 || omul != 1.0 || scap != 0.0) {
        fprintf(stderr, "radiance: nemochonk_ktq: this DFlash2 checkpoint scales its input "
                        "embedding by %g and its draft logits by %g, and soft-caps them at %g, "
                        "which is not enabled here\n",
                escale, omul, scap);
        return RAD_E_UNSUPPORTED;
    }

    if (dc.full_mask) {
        RAD_ARCH_TRY(drafter_kv_group(b, m.nm, ctx, dg, dc.window, base_layer, &m.kv_draft,
                                      slide_mask, "kv_draft"));
        RAD_ARCH_TRY(drafter_kv_group(b, m.nm, ctx, dg, 0, base_layer, &m.df.kv_full,
                                      dc.full_mask, "kv_draft_full"));
        RAD_ARCH_TRY(rad_kv_group_replicated(b, m.kv_draft));
        RAD_ARCH_TRY(rad_kv_group_replicated(b, m.df.kv_full));
    } else {
        RAD_ARCH_TRY(drafter_kv_group(b, m.nm, ctx, dg, dc.window, base_layer, &m.kv_draft));
        RAD_ARCH_TRY(rad_kv_group_replicated(b, m.kv_draft));
    }

    const int64_t qd  = dg.n_head * dg.head_dim;
    const int64_t kvd = dg.n_head_kv * dg.head_dim;
    int64_t qr = dg.max_seqs * dc.block;
    if (qr > dg.max_tok) qr = dg.max_tok;
    const int64_t sr   = dg.max_seqs * dc.steps();
    const int64_t spad = ((sr + 15) / 16) * 16;

    Dflash2::Wire& dw = m.dfw;
    dw.src     = m.b_dfsrc;
    dw.c       = decl_b(b, m.nm.f("df_c"),       dg.act_dtype, { dg.max_tok, dg.n_embd });
    dw.ck      = decl_b(b, m.nm.f("df_ck"),      dg.act_dtype, { dg.max_tok, kvd });
    dw.cv      = decl_b(b, m.nm.f("df_cv"),      dg.act_dtype, { dg.max_tok, kvd });
    dw.x       = decl_b(b, m.nm.f("df_x"),       dg.act_dtype, { qr, dg.n_embd });
    dw.h       = decl_b(b, m.nm.f("df_h"),       dg.act_dtype, { qr, dg.n_embd });
    dw.h2      = decl_b(b, m.nm.f("df_h2"),      dg.act_dtype, { qr, dg.n_embd });
    dw.coef    = decl_b(b, m.nm.f("df_coef"),    dg.act_dtype, { qr, dc.coef_dim(dg.n_embd) });
    dw.q       = decl_b(b, m.nm.f("df_q"),       dg.act_dtype, { qr, qd });
    dw.k       = decl_b(b, m.nm.f("df_k"),       dg.act_dtype, { qr, kvd });
    dw.v       = decl_b(b, m.nm.f("df_v"),       dg.act_dtype, { qr, kvd });
    dw.attn    = decl_b(b, m.nm.f("df_attn"),    dg.act_dtype, { qr, qd });
    RAD_ARCH_TRY(Dflash2::probe_i8(b, m.nm, "draft", &dc.act_i8, &dc.act_g8));
    dc.fc_mapped = true;
    const uint32_t dqt = dc.act_i8 ? RAD_I8 : RAD_F8E4M3;
    const int64_t  dqg = dc.act_i8 ? dc.act_g8 : (int64_t)RAD_SCALE_GROUP;
    dw.gate_up = decl_b(b, m.nm.f("df_gate_up"), dg.act_dtype, { qr, 2 * dg.n_ff });
    dw.ffn     = decl_b(b, m.nm.f("df_ffn"),     dg.act_dtype, { qr, dg.n_ff });
    if (dc.act_i8 && ((dc.n_taps * dg.n_embd) % dqg || dg.n_embd % dqg || qd % dqg ||
                      dg.n_ff % dqg)) {
        fprintf(stderr, "radiance: nemochonk_ktq: a rotated int8 drafter takes widths in whole "
                        "%lld-column scale groups; this one is n_embd %lld, q %lld, n_ff %lld\n",
                (long long)dqg, (long long)dg.n_embd, (long long)qd, (long long)dg.n_ff);
        return RAD_E_INVAL;
    }
    rad::ktq::dflash_decl_act_pair(b, m.nm, "df_srcq", "df_srcs", dqt, dqg, dg.max_tok,
                                   dc.n_taps * dg.n_embd, &dw.srcq, &dw.srcs);
    rad::ktq::dflash_decl_act_pair(b, m.nm, "df_cq",   "df_cs",   dqt, dqg, dg.max_tok, dg.n_embd,
                                   &dw.cq,   &dw.cs);
    rad::ktq::dflash_decl_act_pair(b, m.nm, "df_h2q",  "df_h2s",  dqt, dqg, qr, dg.n_embd,
                                   &dw.h2q, &dw.h2s);
    rad::ktq::dflash_decl_act_pair(b, m.nm, "df_atq",  "df_ats",  dqt, dqg, qr, qd,
                                   &dw.atq, &dw.ats);
    rad::ktq::dflash_decl_act_pair(b, m.nm, "df_ffq",  "df_ffs",  dqt, dqg, qr, dg.n_ff,
                                   &dw.ffq, &dw.ffs);
    dw.sel_h   = decl_b(b, m.nm.f("df_selh"), dg.act_dtype, { sr, dg.n_embd });
    dw.hp      = decl_b(b, m.nm.f("df_hp"),   dg.act_dtype, { sr, dc.sel_rank });
    dw.dq      = decl_b(b, m.nm.f("df_dq"),   RAD_I8,  { sr, dg.n_embd });
    dw.ds      = decl_b(b, m.nm.f("df_ds"),   RAD_F32, { sr, 1 });
    dw.dsum    = decl_b(b, m.nm.f("df_dsum"), RAD_F32, { dg.n_embd / 128, spad });

    m.df.emb_host = m.tok_host;
    const bool dh_shard = Dflash2::head_sharded(dg);
    if (m.wt_head.is_ktqi) {
        const rad_op ro = decl_ktqi_rerank(b, m.wt_head, m.g, sr, Dflash2::kRerankR,
                                           dh_shard, m.df.rr_w);
        if (ro) {
            m.df.op_rr_ext = ro;
            m.df.top_w = Dflash2::kRerankR;
        }
    } else {
        m.df.w_thead = m.head;
    }
    dw.dlog = decl_b(b, m.nm.f("df_dlog"), m.df.w_thead ? RAD_F32 : dg.act_dtype,
                     { sr, Dflash2::head_rows(dg) });
    const int64_t tw = (m.df.w_lm || m.df.op_rr_ext) ? m.df.top_w : dc.sel_topk;
    dw.cand  = decl_b(b, m.nm.f("df_cand"),  RAD_I32, { sr, tw });
    dw.unary = decl_b(b, m.nm.f("df_unary"), RAD_F32, { sr, tw });
    if (dh_shard) {
        dw.dpair = decl_b(b, m.nm.f("df_dpair"), RAD_F32, { sr, tw, 2 });
        dw.dgath = decl_b(b, m.nm.f("df_dgath"), RAD_F32, { sr, (int64_t)dg.world * tw, 2 });
    }
    dw.tokens = decl_b(b, m.nm.f("dflash_tokens"), RAD_I32, { dg.max_seqs, dc.steps() });
    if (!dw.c || !dw.ck || !dw.cv || !dw.x || !dw.h || !dw.h2 || !dw.coef || !dw.q || !dw.k ||
        !dw.v || !dw.attn || !dw.gate_up || !dw.ffn || !dw.srcq || !dw.srcs || !dw.cq || !dw.cs ||
        !dw.h2q || !dw.h2s || !dw.atq || !dw.ats || !dw.ffq || !dw.ffs || !dw.sel_h || !dw.hp ||
        !dw.dq || !dw.ds || !dw.dsum || !dw.dlog || !dw.cand || !dw.unary || !dw.tokens ||
        (dh_shard && (!dw.dpair || !dw.dgath)))
        return RAD_E_INVAL;

    RAD_ARCH_TRY(m.df.declare(b, m.nm, dg, dc, base_layer, m.kv_draft, m.token, "draft",
                              m.wt_head.is_ktqi ? m.nm.ckpt("output.weight") : nullptr, m.dfw));
    if (m.df.op_rr_ext) {
        const rad_buf rd[2] = { dw.sel_h, dw.cand };
        const rad_buf wr[3] = { dw.cand, dw.unary, dw.dpair };
        rad_op_reads(b, m.df.op_rr_ext, rd, 2);
        rad_op_writes(b, m.df.op_rr_ext, wr, dh_shard ? 3 : 2);
    }
    RAD_ARCH_TRY(rad::ktq::dflash_decl_drafter(
        b, "dflash2", ctx->max_spec, dc.block, dw.tokens, dc.steps(),
        dc.full_mask ? 0 : dc.window,
        (int32_t)rad_meta_geti(meta, "draft.dflash_config.mask_token_id", -1),
        "radiance: nemochonk_ktq"));
    rad_note(b, "DFlash2 drafter: %lld layers (replicated) at absolute %d..%d, %lld heads / "
                "%lld kv x %lld, ffn %lld, %s attention with a %lld-token window, %d trunk tap(s); "
                "one forward proposes %lld tokens through the candidate selector",
             (long long)dg.n_layer, base_layer, base_layer + (int)dg.n_layer - 1,
             (long long)dg.n_head, (long long)dg.n_head_kv, (long long)dg.head_dim,
             (long long)dg.n_ff, dc.causal ? "causal" : "non-causal", (long long)dc.window,
             m.n_taps, (long long)dc.steps());
    m.have_df = true;
    return RAD_OK;
}
static std::unique_ptr<Model> models[MAX_SLOTS];
static thread_local std::unique_ptr<Model> probe_model;

static bool linear_needs_bf16_x(RadBuilder* b, const LinearQ& lin, const ActQ& act,
                                const char* wn) {
    if (!act.q8_fed || !act.q8_rot || !lin.probed_i8 || lin.probed_g8 != act.g8)
        return true;
    RadEncoding e{};
    if (!weight_enc(b, wn, &e)) return true;
    return !(linear_is_w8h(e) || linear_is_wnh(e));
}

/* Probe the trunk format from the dense FFN, GDP, SDSA, and MoE projections (plain BF16,
 * rotated int8 / IQ8R / IQR trellis, or ktqi mad / cub), tracking per-linear scale groups and
 * alignment requirements. */
static int probe_trunk(RadBuilder* b, Model& m) {
    bool any_i8 = false;
    bool any_ktqi = false;
    int64_t first_i8_g8 = RAD_SCALE_GROUP;
    auto note_i8 = [&](const NemoLinKTQ& lin) {
        if (lin.is_ktqi) any_ktqi = true;
        if (lin.probed_i8) {
            if (!any_i8) first_i8_g8 = lin.probed_g8;
            any_i8 = true;
        }
    };

    NemoLinKTQ* first_dense_up = nullptr;
    NemoLinKTQ* first_dense_dn = nullptr;
    const char* first_dense_up_base = nullptr;
    const char* first_dense_dn_base = nullptr;
    for (Layer& lay : m.layers) {
        if (lay.bl.ffn != '-') continue;
        const int j = lay.bl.ffn_at;
        const char* dn = m.nm.f("blk.%d.ffn_down", j);
        RAD_ARCH_TRY(lay.dense.mlp.down.probe(b, m.nm, m.g, dn,
                                              { m.nm.ckpt("layers.%d.ffn.ffn.w2.weight", j) }));
        RadEncoding e{};
        const bool known = weight_enc(b, m.nm.f("%s.weight", dn), &e);
        const bool plain = known && rad_enc_is(&e, "plain") && e.n_planes == 1 &&
                           e.plane[0].dtype == RAD_BF16;
        m.trunk_rot = known && (linear_is_w8h(e) || linear_is_wnh(e));
        if (!plain && !lay.dense.mlp.down.is_ktqi && !lay.dense.mlp.down.probed_i8) {
            fprintf(stderr, "radiance: mistrallarge5: the trunk linears are served as plain bf16 "
                            "(the release as stored), int8 (IQ8R), trellis (IQR), or ktqi "
                            "(mad/cub); '%s' is none\n",
                    m.nm.ckpt("layers.%d.ffn.ffn.w2.weight", j));
            return RAD_E_UNSUPPORTED;
        }
        note_i8(lay.dense.mlp.down);
        first_dense_dn = &lay.dense.mlp.down;
        first_dense_dn_base = dn;
        break;
    }

    /* Probe first GDP layer's input and output projections so mixer act (trunk_g8) and gdp_o
     * (gdp_out_i8 / gdp_out_g8) match on mixed g256-mixer / g128-FFN, BF16, or ktqi containers. */
    NemoLinKTQ* first_gdp_in = nullptr;
    NemoLinKTQ* first_gdp_out = nullptr;
    for (Layer& lay : m.layers) {
        if (lay.bl.mixer != 'M') continue;
        const int i = lay.bl.mix;
        const char* pre = m.nm.ckpt("layers.%d.attention", i);
        RAD_ARCH_TRY(lay.gdp.in.probe(b, m.nm, m.g, m.nm.f("blk.%d.gdp_in", i),
                                      { m.nm.ckpt("%s.wq.weight", pre),
                                        m.nm.ckpt("%s.wk.weight", pre),
                                        m.nm.ckpt("%s.wv.weight", pre),
                                        m.nm.ckpt("%s.wo_gate.weight", pre) }));
        note_i8(lay.gdp.in);
        RAD_ARCH_TRY(lay.gdp.out.probe(b, m.nm, m.g, m.nm.f("blk.%d.gdp_out", i),
                                       { m.nm.ckpt("%s.wo.weight", pre) }));
        note_i8(lay.gdp.out);
        first_gdp_in = &lay.gdp.in;
        first_gdp_out = &lay.gdp.out;
        break;
    }

    for (Layer& lay : m.layers) {
        if (lay.bl.ffn != '-') continue;
        const int j = lay.bl.ffn_at;
        const char* up_base = m.nm.f("blk.%d.ffn_up", j);
        RAD_ARCH_TRY(lay.dense.mlp.up.probe(b, m.nm, m.g, up_base,
                                            { m.nm.ckpt("layers.%d.ffn.ffn.w1.weight", j) }));
        note_i8(lay.dense.mlp.up);
        first_dense_up = &lay.dense.mlp.up;
        first_dense_up_base = up_base;
        break;
    }

    /* Probe first SDSA layer via local scratch descriptors so lay.sdsa.{idx_wq_b,wo}.reads_x
     * stays false (preserving layernorm_had_quant_i8g and o_exchange_i8g fusions). */
    NemoLinKTQ sdsa_qkv_p{};
    NemoLinKTQ* first_sdsa_qkv = nullptr;
    for (Layer& lay : m.layers) {
        if (lay.bl.mixer != '*') continue;
        const int i = lay.bl.mix;
        const char* pre = m.nm.ckpt("layers.%d.attention", i);
        RAD_ARCH_TRY(sdsa_qkv_p.probe(b, m.nm, m.g, m.nm.f("blk.%d.attn_qkv", i),
                                      { m.nm.ckpt("%s.wq.weight", pre),
                                        m.nm.ckpt("%s.wk.weight", pre),
                                        m.nm.ckpt("%s.wv.weight", pre) }));
        lay.sdsa.qkv.mapped = true;
        note_i8(sdsa_qkv_p);
        first_sdsa_qkv = &sdsa_qkv_p;
        NemoLinKTQ sdsa_wqb_p{}, sdsa_wo_p{};
        RAD_ARCH_TRY(sdsa_wqb_p.probe(b, m.nm, m.g, m.nm.f("blk.%d.attn_idx_wq_b", i),
                                      { m.nm.ckpt("%s.indexer.wq_b.weight", pre) }));
        lay.sdsa.idx_wq_b.mapped = true;
        note_i8(sdsa_wqb_p);
        RAD_ARCH_TRY(sdsa_wo_p.probe(b, m.nm, m.g, m.nm.f("blk.%d.attn_output", i),
                                     { m.nm.ckpt("%s.wo.weight", pre) }));
        lay.sdsa.wo.mapped = true;
        note_i8(sdsa_wo_p);
        break;
    }

    /* Probe first MoE layer's fc1, fc2, and shared expert w1/w2 so per-linear groups (128 or 256)
     * and trellis/ktqi alignment match. */
    NemoLinKTQ* first_moe_fc2 = nullptr;
    NemoLinKTQ* first_moe_su = nullptr;
    NemoLinKTQ* first_moe_sd = nullptr;
    const char* first_moe_su_base = nullptr;
    const char* first_moe_sd_base = nullptr;
    for (Layer& lay : m.layers) {
        if (lay.bl.ffn != 'E') continue;
        const int j = lay.bl.ffn_at;
        RAD_ARCH_TRY(lay.moe.fc1.probe(b, m.nm, m.g, m.nm.f("blk.%d.ffn_latent_in", j),
                                       { m.nm.ckpt("layers.%d.routed_expert_down_proj.weight", j) }));
        note_i8(lay.moe.fc1);
        RAD_ARCH_TRY(lay.moe.fc2.probe(b, m.nm, m.g, m.nm.f("blk.%d.ffn_latent_out", j),
                                       { m.nm.ckpt("layers.%d.routed_expert_up_proj.weight", j) }));
        note_i8(lay.moe.fc2);
        first_moe_fc2 = &lay.moe.fc2;
        const char* su_base = m.nm.f("blk.%d.ffn_up_shexp", j);
        const char* sd_base = m.nm.f("blk.%d.ffn_down_shexp", j);
        RAD_ARCH_TRY(lay.moe.shared.up.probe(
            b, m.nm, m.g, su_base,
            { m.nm.ckpt("layers.%d.shared_experts.w1.weight", j) }));
        note_i8(lay.moe.shared.up);
        RAD_ARCH_TRY(lay.moe.shared.down.probe(
            b, m.nm, m.g, sd_base,
            { m.nm.ckpt("layers.%d.shared_experts.w2.weight", j) }));
        note_i8(lay.moe.shared.down);
        first_moe_su = &lay.moe.shared.up;
        first_moe_sd = &lay.moe.shared.down;
        first_moe_su_base = su_base;
        first_moe_sd_base = sd_base;
        break;
    }

    m.any_ktqi = m.any_ktqi || any_ktqi;
    m.trunk_i8 = any_i8;
    m.g.w_bf16 = !any_i8;
    if (any_i8) {
        m.trunk_g8 = (first_dense_dn && first_dense_dn->probed_i8) ? first_dense_dn->probed_g8
                                                                   : first_i8_g8;
        m.dff_g8 = m.trunk_g8;
        m.ffn_in_g8 = m.trunk_g8;
        m.sff_g8 = m.trunk_g8;
        m.dff_align = m.trunk_g8;
        m.sff_align = m.trunk_g8;
        if (first_gdp_in && first_gdp_in->probed_i8) m.trunk_g8 = first_gdp_in->probed_g8;
        else if (first_sdsa_qkv && first_sdsa_qkv->probed_i8) m.trunk_g8 = first_sdsa_qkv->probed_g8;
        m.gdp_out_i8 = first_gdp_out ? first_gdp_out->probed_i8 : false;
        m.gdp_out_g8 = (first_gdp_out && first_gdp_out->probed_i8) ? first_gdp_out->probed_g8
                                                                   : m.trunk_g8;
        if (first_dense_up && first_dense_up->probed_i8) m.ffn_in_g8 = first_dense_up->probed_g8;
        m.fc2_g8 = (first_moe_fc2 && first_moe_fc2->probed_i8) ? first_moe_fc2->probed_g8
                                                               : m.trunk_g8;
        if (first_moe_su && first_moe_su->probed_i8) m.ffn_in_g8 = first_moe_su->probed_g8;
        if (first_moe_sd && first_moe_sd->probed_i8) {
            m.sff_g8 = first_moe_sd->probed_g8;
            m.sff_align = m.sff_g8;
        }
    } else {
        m.trunk_g8 = RAD_SCALE_GROUP;
        m.ffn_in_g8 = RAD_SCALE_GROUP;
        m.dff_g8 = 0;
        m.sff_g8 = 0;
        m.fc2_g8 = 0;
        m.gdp_out_i8 = false;
        m.gdp_out_g8 = 0;
        m.dff_align = RAD_SCALE_GROUP;
        m.sff_align = RAD_SCALE_GROUP;
    }

    if (first_dense_up_base) {
        RadEncoding up_enc{};
        if (weight_enc(b, m.nm.f("%s.weight", first_dense_up_base), &up_enc) &&
            linear_is_trellis(up_enc)) {
            const int64_t ra = linear_w8h_row_align(up_enc);
            if (ra > m.dff_align) m.dff_align = ra;
        }
    }
    if (first_dense_dn_base) {
        RadEncoding dn_enc{};
        if (weight_enc(b, m.nm.f("%s.weight", first_dense_dn_base), &dn_enc) &&
            linear_is_trellis(dn_enc)) {
            const int64_t ca = linear_w8h_col_align(dn_enc);
            if (ca > m.dff_align) m.dff_align = ca;
        }
    }
    if ((first_dense_up && first_dense_up->is_ktqi) ||
        (first_dense_dn && first_dense_dn->is_ktqi)) {
        if (m.dff_align < 128) m.dff_align = 128;
    }
    if (first_moe_su_base) {
        RadEncoding su_enc{};
        if (weight_enc(b, m.nm.f("%s.weight", first_moe_su_base), &su_enc) &&
            linear_is_trellis(su_enc)) {
            const int64_t ra = linear_w8h_row_align(su_enc);
            if (ra > m.sff_align) m.sff_align = ra;
        }
    }
    if (first_moe_sd_base) {
        RadEncoding sd_enc{};
        if (weight_enc(b, m.nm.f("%s.weight", first_moe_sd_base), &sd_enc) &&
            linear_is_trellis(sd_enc)) {
            const int64_t ca = linear_w8h_col_align(sd_enc);
            if (ca > m.sff_align) m.sff_align = ca;
        }
    }
    if ((first_moe_su && first_moe_su->is_ktqi) ||
        (first_moe_sd && first_moe_sd->is_ktqi)) {
        if (m.sff_align < 128) m.sff_align = 128;
    }
    m.mtp_sff_align = m.sff_align;
    return RAD_OK;
}

/* Fallback scan for mixed containers where layer 0 is BF16/IQ8R while later layers or MTP carry
 * non-head ktqi trunk linears. */
static bool has_any_ktqi_linear(RadBuilder* b, const Model& m) {
    auto is_ktqi_name = [&](const char* name) {
        RadEncoding e{};
        return name && weight_enc(b, name, &e) && ktqi_encoding_is(&e);
    };
    Names& nm = const_cast<Names&>(m.nm);
    for (const Layer& lay : m.layers) {
        const Block& bl = lay.bl;
        if (bl.mixer == 'M') {
            const int i = bl.mix;
            for (const char* wname : {
                     nm.f("blk.%d.gdp_in.weight", i),
                     nm.f("blk.%d.gdp_out.weight", i),
                     nm.ckpt("layers.%d.attention.wq.weight", i),
                     nm.ckpt("layers.%d.attention.wk.weight", i),
                     nm.ckpt("layers.%d.attention.wv.weight", i),
                     nm.ckpt("layers.%d.attention.wo_gate.weight", i),
                     nm.ckpt("layers.%d.attention.wo.weight", i),
                 }) {
                if (is_ktqi_name(wname)) return true;
            }
        } else {
            const int i = bl.mix;
            for (const char* wname : {
                     nm.f("blk.%d.attn_qkv.weight", i),
                     nm.f("blk.%d.attn_idx_wq_b.weight", i),
                     nm.f("blk.%d.attn_output.weight", i),
                     nm.ckpt("layers.%d.attention.wq.weight", i),
                     nm.ckpt("layers.%d.attention.indexer.wq_b.weight", i),
                     nm.ckpt("layers.%d.attention.wo.weight", i),
                 }) {
                if (is_ktqi_name(wname)) return true;
            }
        }
        if (bl.ffn == '-') {
            const int j = bl.ffn_at;
            for (const char* wname : {
                     nm.f("blk.%d.ffn_up.weight", j),
                     nm.f("blk.%d.ffn_down.weight", j),
                     nm.ckpt("layers.%d.ffn.ffn.w1.weight", j),
                     nm.ckpt("layers.%d.ffn.ffn.w2.weight", j),
                 }) {
                if (is_ktqi_name(wname)) return true;
            }
        } else if (bl.ffn == 'E') {
            const int j = bl.ffn_at;
            for (const char* wname : {
                     nm.f("blk.%d.ffn_latent_in.weight", j),
                     nm.f("blk.%d.ffn_latent_out.weight", j),
                     nm.f("blk.%d.ffn_up_shexp.weight", j),
                     nm.f("blk.%d.ffn_down_shexp.weight", j),
                     nm.ckpt("layers.%d.routed_expert_down_proj.weight", j),
                     nm.ckpt("layers.%d.routed_expert_up_proj.weight", j),
                     nm.ckpt("layers.%d.shared_experts.w1.weight", j),
                     nm.ckpt("layers.%d.shared_experts.w2.weight", j),
                 }) {
                if (is_ktqi_name(wname)) return true;
            }
        }
    }
    if (m.want_mtp) {
        const int ml = (int)m.s.n_sub;
        Names& mnm = const_cast<Names&>(m.mtp.nm);
        for (const char* wname : {
                 mnm.f("eh_proj.weight"),
                 mnm.ckpt("mtp_linear.weight"),
                 mnm.f("blk.%d.attn_qkv.weight", ml),
                 mnm.f("blk.%d.attn_idx_wq_b.weight", ml),
                 mnm.f("blk.%d.attn_output.weight", ml),
                 mnm.f("blk.%d.ffn_latent_in.weight", ml),
                 mnm.f("blk.%d.ffn_latent_out.weight", ml),
                 mnm.f("blk.%d.ffn_up_shexp.weight", ml),
                 mnm.f("blk.%d.ffn_down_shexp.weight", ml),
                 mnm.ckpt("%s.attention.wq.weight", Ml5Mtp::kPre),
                 mnm.ckpt("%s.attention.indexer.wq_b.weight", Ml5Mtp::kPre),
                 mnm.ckpt("%s.attention.wo.weight", Ml5Mtp::kPre),
                 mnm.ckpt("%s.routed_expert_down_proj.weight", Ml5Mtp::kPre),
                 mnm.ckpt("%s.routed_expert_up_proj.weight", Ml5Mtp::kPre),
                 mnm.ckpt("%s.shared_experts.w1.weight", Ml5Mtp::kPre),
                 mnm.ckpt("%s.shared_experts.w2.weight", Ml5Mtp::kPre),
             }) {
            if (is_ktqi_name(wname)) return true;
        }
    }
    return false;
}

/* Probe dense down projections so dead BF16 dense.ff planes are omitted when every dense layer
 * fuses relu2_clamped_had_quant_i8g into an int8 down projection. */
static int probe_dense_ff_x(RadBuilder* b, Model& m) {
    const int64_t fg8 = m.dff_g8 > 0 ? m.dff_g8 : m.g.i8_group;
    const bool has_relu2_i8 = !m.g.w_bf16 && NemoChonkRelu2Mlp::can_fuse_act_i8(b, fg8);
    const int64_t dff = NemoChonkRelu2Mlp::local_width(m.g, m.moe_shape.dense_ff, true, m.dff_align);
    bool all_fused = has_relu2_i8 && (fg8 == 128 || fg8 == 256) && (dff % fg8) == 0;
    for (Layer& lay : m.layers) {
        if (lay.bl.ffn != '-') continue;
        const int j = lay.bl.ffn_at;
        if (!lay.dense.mlp.down.mapped) {
            RAD_ARCH_TRY(lay.dense.mlp.down.probe(
                b, m.nm, m.g, m.nm.f("blk.%d.ffn_down", j),
                { m.nm.ckpt("layers.%d.ffn.ffn.w2.weight", j) }));
        }
        /* Brilliance: a plain int8 projection quantises its input from the BF16 plane. */
        if (!lay.dense.mlp.down.probed_i8 || lay.dense.mlp.down.probed_g8 != fg8 ||
            !ml5_rotated(b, m.nm, m.nm.f("blk.%d.ffn_down", j)))
            all_fused = false;
    }
    m.need_dense_ff_x = !all_fused;
    return RAD_OK;
}

/* Probe all MoE layers (and MTP MoE) before allocating shared scratch so dead BF16 eff.x,
 * MXFP8 lat/eff.{q,s}, and BF16 shared_ff planes can be omitted cleanly. */
static int probe_moe_experts(RadBuilder* b, Model& m, const char* expert_split) {
    const bool has_mx_act = rad_op_declared(b, "relu2_clamped_quant_fp8");
    const int64_t sfg8 = m.sff_g8 > 0 ? m.sff_g8 : m.g.i8_group;
    const bool has_relu2_i8 = !m.g.w_bf16 && NemoChonkRelu2Mlp::can_fuse_act_i8(b, sfg8);
    const int64_t sff = NemoChonkRelu2Mlp::local_width(
        m.g, m.moe_shape.shared_ff, NemoChonkRelu2Mlp::want_shard_shared(), m.sff_align);
    bool any_bf16 = false;
    bool any_mx = false;
    bool all_sff_fused = has_relu2_i8 && (sfg8 == 128 || sfg8 == 256) && (sff % sfg8) == 0;
    for (Layer& lay : m.layers) {
        if (lay.bl.ffn != 'E') continue;
        const int j = lay.bl.ffn_at;
        RAD_ARCH_TRY(NemoChonkMoe::probe(b, m.nm, m.g, j, lay.moe_shape, lay.moe_cfg,
                                         m.nm.ckpt("layers.%d", j), &lay.moe_probed));
        lay.moe_is_probed = true;
        lay.local_eff_w = lay.moe_probed.cfg.n_ff_exp > 0
                              ? lay.moe_probed.cfg.n_ff_exp
                              : NemoChonkMoe::local_expert_ff(lay.moe_shape, lay.moe_cfg);
        if (lay.moe_probed.cfg.expert_bf16) any_bf16 = true;
        if (lay.moe_probed.cfg.expert_mx || lay.moe_probed.cfg.expert_heph) any_mx = true;
        if (!lay.moe.shared.down.mapped) {
            RAD_ARCH_TRY(lay.moe.shared.down.probe(
                b, m.nm, m.g, m.nm.f("blk.%d.ffn_down_shexp", j),
                { m.nm.ckpt("layers.%d.shared_experts.w2.weight", j) }));
        }
        if (!lay.moe.shared.down.probed_i8 || lay.moe.shared.down.probed_g8 != sfg8 ||
            !ml5_rotated(b, m.nm, m.nm.f("blk.%d.ffn_down_shexp", j)))
            all_sff_fused = false;
    }
    if (m.want_mtp) {
        const int l = (int)m.s.n_sub;
        RAD_ARCH_TRY(NemoChonkMoe::probe(b, m.mtp.nm, m.g, l, m.mtp_moe_shape, m.mtp_moe_cfg,
                                         Ml5Mtp::kPre, &m.mtp_moe_probed));
        m.mtp_moe_is_probed = true;
        if (m.mtp_moe_probed.cfg.expert_ktqi && m.want_mtp_ws && m.can_mtp_ws &&
            m.mtp_moe_cfg.n_expert != m.mtp_moe_shape.experts) {
            RAD_ARCH_TRY(NemoChonkMoe::configure_tp(
                m.mtp_moe_shape, m.g.world, m.g.rank, /*width_split=*/true, &m.mtp_moe_cfg,
                expert_split));
            m.mtp_moe_probed.cfg.n_expert    = m.mtp_moe_cfg.n_expert;
            m.mtp_moe_probed.cfg.expert_base = m.mtp_moe_cfg.expert_base;
            m.mtp_moe_probed.cfg.n_ff_exp    = m.mtp_moe_cfg.n_ff_exp;
        }
        m.mtp_local_eff_w = m.mtp_moe_probed.cfg.n_ff_exp > 0
                                ? m.mtp_moe_probed.cfg.n_ff_exp
                                : NemoChonkMoe::local_expert_ff(m.mtp_moe_shape, m.mtp_moe_cfg);
        if (m.mtp_moe_probed.cfg.expert_bf16) any_bf16 = true;
        if (m.mtp_moe_probed.cfg.expert_mx || m.mtp_moe_probed.cfg.expert_heph) any_mx = true;
        char sh_up_buf[64], sh_dn_buf[64];
        std::snprintf(sh_up_buf, sizeof sh_up_buf, "blk.%d.ffn_up_shexp", l);
        std::snprintf(sh_dn_buf, sizeof sh_dn_buf, "blk.%d.ffn_down_shexp", l);
        const char* sh_up_stem = NemoChonkMoe::resolve_stem(b, m.mtp.nm, sh_up_buf);
        const char* sh_dn_stem = NemoChonkMoe::resolve_stem(b, m.mtp.nm, sh_dn_buf);
        if (!m.mtp_moe.shared.up.mapped) {
            RAD_ARCH_TRY(m.mtp_moe.shared.up.probe(
                b, m.mtp.nm, m.g, sh_up_stem,
                { m.mtp.nm.ckpt("%s.shared_experts.w1.weight", Ml5Mtp::kPre) }));
        }
        if (!m.mtp_moe.shared.down.mapped) {
            RAD_ARCH_TRY(m.mtp_moe.shared.down.probe(
                b, m.mtp.nm, m.g, sh_dn_stem,
                { m.mtp.nm.ckpt("%s.shared_experts.w2.weight", Ml5Mtp::kPre) }));
        }
        m.mtp_sff_align = m.mtp_moe.shared.down.probed_i8 ? m.mtp_moe.shared.down.probed_g8
                                                          : (int64_t)RAD_SCALE_GROUP;
        RadEncoding msu_enc{}, msd_enc{};
        if (weight_enc(b, m.mtp.nm.f("%s.weight", sh_up_stem), &msu_enc) &&
            linear_is_trellis(msu_enc)) {
            const int64_t ra = linear_w8h_row_align(msu_enc);
            if (ra > m.mtp_sff_align) m.mtp_sff_align = ra;
        }
        if (weight_enc(b, m.mtp.nm.f("%s.weight", sh_dn_stem), &msd_enc) &&
            linear_is_trellis(msd_enc)) {
            const int64_t ca = linear_w8h_col_align(msd_enc);
            if (ca > m.mtp_sff_align) m.mtp_sff_align = ca;
        }
        if (!m.mtp_moe.shared.down.probed_i8 || m.mtp_moe.shared.down.probed_g8 != sfg8)
            all_sff_fused = false;
    }
    if (any_mx && expert_split && *expert_split && m.g.world > 1) {
        const std::string why = rad_expert_split_kernel_refusal(
            m.s.moe.experts, m.g.world, m.s.moe.top_k, 2, expert_split,
            kRadExpertLimitsGroupedGemm);
        if (!why.empty()) {
            fprintf(stderr, "radiance: mistrallarge5: %s\n", why.c_str());
            return RAD_E_UNSUPPORTED;
        }
    }
    m.need_moe_eff_x = any_bf16 || (any_mx && !has_mx_act);
    m.need_moe_mx_act = any_mx;
    m.need_shared_ff_x = !all_sff_fused;
    return RAD_OK;
}

/* The two per-model state groups of the GDP mixers: the recurrent state (f32, whole heads a rank,
 * [head_v, head_k] per head) and the causal conv window (bf16, this rank's conv channels). */
static int declare_gdp_groups(RadBuilder* b, Model& m) {
    RadKVGroupDecl st{};
    st.kind = RAD_KV_LINEAR;
    st.dtype = RAD_F32;
    st.n_head_kv = m.gdp_cfg.n_head;
    st.state_dim[0] = m.gdp_cfg.head_v;
    st.state_dim[1] = m.gdp_cfg.head_k;
    m.gdp_state = rad_decl_kv_group(b, m.nm.f("kv_gdp_state"), &st);
    RadKVGroupDecl cv{};
    cv.kind = RAD_KV_CONV;
    cv.dtype = RAD_BF16;
    cv.n_head_kv = 1;
    cv.head_dim = m.gdp_cfg.conv_dim();
    cv.conv_width = m.gdp_cfg.conv_width;
    m.gdp_conv = rad_decl_kv_group(b, m.nm.f("kv_gdp_conv"), &cv);
    return m.gdp_state && m.gdp_conv ? RAD_OK : RAD_E_INVAL;
}

static int buffers(RadBuilder* b, Model& m) {
    auto& g = m.g;
    auto& s = m.s;
    auto& nm = m.nm;
    const int64_t T = g.max_tok, E = g.n_embd;
    auto bf = [&](const char* n, std::initializer_list<int64_t> shape) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, shape);
    };
    m.embd = bf("embed", { T, E });
    m.S = bf("wres", { T, s.wr.streams * E });
    m.rd = bf("wres_read", { T, E });
    m.y = bf("branch", { T, E });
    m.act.x = bf("normed", { T, E });
    /* Brilliance: a plain int8 trunk reads unrotated codes, which each linear writes for itself. */
    auto norm_codes = [&](ActQ& a, const char* name) {
        if (m.trunk_i8 && !m.trunk_rot)
            return a.declare_qs(b, nm, g, name, E, 0, true, true, m.trunk_g8);
        return a.declare_pair(b, nm, g, name, E, 0, m.trunk_i8, m.trunk_g8,
                              "rmsnorm_had_quant_i8g");
    };
    RAD_ARCH_TRY(norm_codes(m.act, "normed"));
    m.ffn_act = m.act;
    if (m.trunk_i8 && m.ffn_in_g8 > 0 && m.ffn_in_g8 != m.trunk_g8 && (E % m.ffn_in_g8 == 0)) {
        m.ffn_act.s8 = decl_b(b, nm.f("ffn_normed_s8"), RAD_F32, { T, E / m.ffn_in_g8 });
        if (!m.ffn_act.s8) return RAD_E_INVAL;
        m.ffn_act.g8 = m.ffn_in_g8;
    }
    const bool need_moe = s.n_moe || m.want_mtp, need_sdsa = s.n_sdsa || m.want_mtp;
    if (need_moe) {
        m.route.x = bf("route_normed", { T, E });
        RAD_ARCH_TRY(norm_codes(m.route, "route_normed"));
    }
    m.final_hidden = decl_b(b, nm.f("final_hidden"), RAD_BF16, { T, E },
                            m.want_mtp ? RAD_BUF_PERSIST : RAD_BUF_TRANSIENT);
    m.logit_input = bf("logit_input", { g.max_logit_rows, E });
    const int64_t hv = m.head_vocab > 0 ? m.head_vocab : g.n_vocab;
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, hv });
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));
    if (!m.embd || !m.S || !m.rd || !m.y || !m.act.x || !m.final_hidden || !m.logit_input ||
        !m.logits || (need_moe && !m.route.x))
        return RAD_E_INVAL;

    /* The blocks' scratch, shared by every layer of a kind (each declare binds the layer's own
     * weights). The mixers and the FFNs read the normed input (act) and write the branch (y). */
    {
        const int64_t dff_loc =
            s.n_dense ? NemoChonkRelu2Mlp::local_width(g, m.moe_shape.dense_ff, true, m.dff_align)
                      : 0;
        const int64_t sff_loc =
            need_moe ? NemoChonkRelu2Mlp::local_width(
                           g, m.moe_shape.shared_ff, NemoChonkRelu2Mlp::want_shard_shared(),
                           m.sff_align)
                     : 0;
        const int64_t mtp_sff_loc =
            m.want_mtp ? NemoChonkRelu2Mlp::local_width(
                             g, m.mtp_moe_shape.shared_ff, NemoChonkRelu2Mlp::want_shard_shared(),
                             m.mtp_sff_align)
                       : 0;
        const int64_t max_k = std::max<int64_t>({
            m.want_mtp ? 2 * E : E,
            dff_loc,
            sff_loc,
            mtp_sff_loc,
            need_moe ? m.moe_shape.latent : 0,
            m.want_mtp ? m.mtp_moe_shape.latent : 0,
            s.n_gdp ? m.gdp_cfg.z_dim() : 0,
            need_sdsa ? ((g.n_head_all * Sdsa::kHeadDim) / g.world) : 0,
        });
        m.nt_prep_buf.name = nm.f("ktq.nt_prep");
        m.nt_prep_buf.rows = T;
        m.nt_prep_buf.width = ((2 * max_k + 127) / 128) * 128;
        m.nt_prep_route_buf.name = nm.f("ktq.nt_prep_route");
        m.nt_prep_route_buf.rows = T;
        m.nt_prep_route_buf.width = ((2 * E + 127) / 128) * 128;
        if (m.any_ktqi) {
            const int64_t f16_cap = std::max<int64_t>(
                rad::ktq::ktq_aq_f16_max_rows(),
                std::max<int64_t>((int64_t)(KTQI_FP8_MIN_ROWS - 1),
                                  rad::ktq::ktq_twopass_min_rows("i8g128") - 1));
            m.aq.name = nm.f("ktq.aq");
            m.aq.rows = T;
            m.aq.width = rad::ktq::ktq_aq_row_width({ { max_k, 2 } });
            m.aq.name_xb = nm.f("ktq.aq_xb");
            m.aq.rows_xb = std::min<int64_t>(T, KTQI_AQ_XB_ISSUE_ROWS);
            m.aq.width_xb = rad::ktq::ktq_aq_xb_row_width({ { max_k, 2 } });
            m.aq.name_f16 = nm.f("ktq.aq_f16");
            m.aq.rows_f16 = std::min<int64_t>(T, f16_cap);
            m.aq.width_f16 = rad::ktq::ktq_aq_f16_row_width({ { max_k, 2 } });
            m.aq.allow_f16_weights = true;

            m.aq_route.name = nm.f("ktq.aq_route");
            m.aq_route.rows = T;
            m.aq_route.width = rad::ktq::ktq_aq_row_width({ { E, 2 } });
            m.aq_route.name_xb = nm.f("ktq.aq_route_xb");
            m.aq_route.rows_xb = std::min<int64_t>(T, KTQI_AQ_XB_ISSUE_ROWS);
            m.aq_route.width_xb = rad::ktq::ktq_aq_xb_row_width({ { E, 2 } });
            m.aq_route.name_f16 = nm.f("ktq.aq_route_f16");
            m.aq_route.rows_f16 = std::min<int64_t>(T, f16_cap);
            m.aq_route.width_f16 = rad::ktq::ktq_aq_f16_row_width({ { E, 2 } });
            m.aq_route.allow_f16_weights = true;
        }
    }
    if (s.n_gdp) {
        m.gdp_wire.h = m.act;
        m.gdp_wire.out = m.y;
        m.gdp_wire.aq = m.any_ktqi ? &m.aq : nullptr;
        m.gdp_wire.nt_prep = &m.nt_prep_buf;
        const bool gdp_o_i8 = m.gdp_out_i8 && m.gdp_out_g8 > 0 &&
                              (m.gdp_cfg.z_dim() % m.gdp_out_g8) == 0;
        RAD_ARCH_TRY(GdpQ::buffers(b, nm, g, m.gdp_cfg, &m.gdp_wire, gdp_o_i8, m.gdp_out_g8));
    }
    if (need_sdsa) {
        m.sdsa_wire.in = m.act;
        m.sdsa_wire.out = m.y;
        m.sdsa_wire.aq = m.any_ktqi ? &m.aq : nullptr;
        m.sdsa_wire.nt_prep = &m.nt_prep_buf;
        RAD_ARCH_TRY(Sdsa::declare_wire(b, nm, g, &m.sdsa_wire, s.idx_heads));
    }
    if (s.n_dense) {
        m.dense_wire.in = m.ffn_act;
        m.dense_wire.out = m.y;
        m.dense_wire.aq = m.any_ktqi ? &m.aq : nullptr;
        m.dense_wire.nt_prep = &m.nt_prep_buf;
        RAD_ARCH_TRY(NemoChonkDense::declare_wire(b, nm, g, m.moe_shape, &m.dense_wire, m.dff_g8,
                                                  m.need_dense_ff_x, m.dff_align));
    }
    if (need_moe) {
        const int64_t trunk_sff = NemoChonkRelu2Mlp::local_width(
            g, m.moe_shape.shared_ff, NemoChonkRelu2Mlp::want_shard_shared(), m.sff_align);
        const int64_t mtp_sff = NemoChonkRelu2Mlp::local_width(
            g, m.mtp_moe_shape.shared_ff, NemoChonkRelu2Mlp::want_shard_shared(), m.mtp_sff_align);
        const int64_t mtp_ne =
            (m.mtp_moe_is_probed && m.mtp_moe_probed.cfg.n_expert > 0)
                ? m.mtp_moe_probed.cfg.n_expert
                : NemoChonkMoe::local_experts(m.mtp_moe_shape, m.mtp_moe_cfg);
        /* The model's routing table, a row a sublayer and one for the draft layer: every router
         * writes its own row, so a report is no copy launch between the experts and their
         * all-reduce (rad_route_table). Where a rank holds every expert (or a slice of each): its
         * counts are then the model's. */
        if (NemoChonkMoe::local_experts(m.moe_shape, m.moe_cfg) == s.moe.experts &&
            (!m.want_mtp || (m.mtp_moe_shape.experts == s.moe.experts && mtp_ne == s.moe.experts))) {
            const rad_buf rt = decl_b(b, nm.f("mistrallarge5_moe.route_table"), RAD_I32,
                                      { s.n_sub + kMtpLayers, s.moe.experts }, RAD_BUF_PERSIST);
            if (!rt) return RAD_E_INVAL;
            RAD_ARCH_TRY(rad_route_table(b, rt));
            m.moe_wire.moe.ecnt = m.mtp_moe_wire.moe.ecnt = rt;
            m.moe_wire.moe.ecnt_pitch = m.mtp_moe_wire.moe.ecnt_pitch = s.moe.experts;
        }
        m.mtp_same_wire =
            m.want_mtp && s.n_moe > 0 && m.ffn_in_g8 == m.trunk_g8 &&
            trunk_sff == mtp_sff &&
            NemoChonkMoe::local_experts(m.moe_shape, m.moe_cfg) == mtp_ne;
        if (s.n_moe) {
            m.moe_wire.shortcut = m.route;
            m.moe_wire.in = m.ffn_act;
            m.moe_wire.out = m.y;
            m.moe_wire.aq = m.any_ktqi ? &m.aq : nullptr;
            m.moe_wire.aq_route = m.any_ktqi ? &m.aq_route : nullptr;
            m.moe_wire.nt_prep = &m.nt_prep_buf;
            m.moe_wire.nt_prep_route = &m.nt_prep_route_buf;
            RAD_ARCH_TRY(NemoChonkMoe::declare_wire(b, nm, g, m.moe_shape, m.moe_cfg, &m.moe_wire,
                                                    m.need_moe_eff_x, m.fc2_g8, m.sff_g8,
                                                    m.need_moe_mx_act, m.need_shared_ff_x,
                                                    /*with_expert_wire=*/false, m.sff_align));
            /* One egu/eff scratch pair per unique local expert width so `brows()` keeps the exact
             * trailing row stride for every layer (Radiance's arena aliases them automatically). */
            std::set<int64_t> uniq_eff_w;
            for (const Layer& lay : m.layers)
                if (lay.bl.ffn == 'E') uniq_eff_w.insert(lay.local_eff_w);
            if (m.mtp_same_wire) uniq_eff_w.insert(m.mtp_local_eff_w);
            if (uniq_eff_w.empty())
                uniq_eff_w.insert(NemoChonkMoe::local_expert_ff(m.moe_shape, m.moe_cfg));
            const bool multi_w = uniq_eff_w.size() > 1;
            m.moe_exp_wires.clear();
            for (int64_t ew : uniq_eff_w) {
                char tag[32] = {};
                if (multi_w) std::snprintf(tag, sizeof tag, ".w%lld", (long long)ew);
                MoeQKTQ::Wire tmp = m.moe_wire.moe;
                RAD_ARCH_TRY(NemoChonkMoe::declare_expert_wire(
                    b, nm, g, m.moe_shape, m.moe_cfg, ew, multi_w ? tag : nullptr, &tmp,
                    m.need_moe_eff_x, m.need_moe_mx_act));
                m.moe_exp_wires[ew] = Model::ExpertWire{ tmp.egu, tmp.eff };
            }
            const auto& first = m.moe_exp_wires.begin()->second;
            m.moe_wire.moe.egu = first.egu;
            m.moe_wire.moe.eff = first.eff;
        }
        if (m.want_mtp) {
            if (m.mtp_same_wire) {
                m.mtp_moe_wire = m.moe_wire;
                m.mtp_moe_wire.aq = m.any_ktqi ? &m.aq : nullptr;
                m.mtp_moe_wire.aq_route = m.any_ktqi ? &m.aq : nullptr;
                m.mtp_moe_wire.nt_prep = &m.nt_prep_buf;
                m.mtp_moe_wire.nt_prep_route = &m.nt_prep_buf;
                const auto ewit = m.moe_exp_wires.find(m.mtp_local_eff_w);
                if (ewit == m.moe_exp_wires.end()) return RAD_E_INVAL;
                m.mtp_moe_wire.moe.egu = ewit->second.egu;
                m.mtp_moe_wire.moe.eff = ewit->second.eff;
                if (!m.mtp_shortcut_moe) m.mtp_moe_wire.shortcut = m.act;
            } else {
                m.mtp_moe_wire.shortcut = m.mtp_shortcut_moe ? m.route : m.act;
                m.mtp_moe_wire.in = m.act;
                m.mtp_moe_wire.out = m.y;
                m.mtp_moe_wire.aq = m.any_ktqi ? &m.aq : nullptr;
                m.mtp_moe_wire.aq_route = m.any_ktqi ? &m.aq : nullptr;
                m.mtp_moe_wire.nt_prep = &m.nt_prep_buf;
                m.mtp_moe_wire.nt_prep_route = &m.nt_prep_buf;
                RAD_ARCH_TRY(NemoChonkMoe::declare_wire(b, m.mtp.nm, g, m.mtp_moe_shape,
                                                        m.mtp_moe_cfg, &m.mtp_moe_wire,
                                                        m.need_moe_eff_x, m.fc2_g8, m.sff_g8,
                                                        m.need_moe_mx_act, m.need_shared_ff_x,
                                                        /*with_expert_wire=*/true,
                                                        m.mtp_sff_align));
            }
        }
    }
    return RAD_OK;
}

/* Build checkpoint names for a wide-residual read port and its RMSNorm gain. */
static WideRead::Src read_src(Names& nm, int i, const char* conn, const char* norm) {
    WideRead::Src r;
    r.logit = nm.ckpt("layers.%d.%s.reader.read_logit", i, conn);
    r.gain = nm.ckpt("layers.%d.%s.weight", i, norm);
    return r;
}
static WideWrite::Src write_src(Names& nm, int i, const char* conn) {
    WideWrite::Src w;
    w.write_logit = nm.ckpt("layers.%d.%s.writer.write_logit", i, conn);
    w.retention_logit = nm.ckpt("layers.%d.%s.writer.discount.retention_logit", i, conn);
    return w;
}

/* Load this rank's slice of the --draft-vocab shortlist file (unique in-range token ids,
 * sorted ascending, equal height per rank). Empty when --draft-vocab is unset. */
static int read_draft_vocab(const RadModelMeta* meta, const Geom& g, int rank, int world,
                            std::vector<int32_t>* out) {
    out->clear();
    const char* path = rad_param_gets(meta->options, meta->n_options, "draft-vocab", "");
    if (!path || !*path) return RAD_OK;
    const int64_t want = rad_param_geti(meta->options, meta->n_options, "draft-vocab-rows", 49152);
    std::ifstream f(path);
    if (!f) {
        fprintf(stderr, "radiance: nemochonk_ktq: draft-vocab '%s' cannot be read\n", path);
        return RAD_E_INVAL;
    }
    std::vector<int32_t> ranked;
    std::vector<uint8_t> seen((size_t)g.n_vocab_all, 0);
    for (long long id; (int64_t)ranked.size() < want && f >> id;) {
        if (id >= 0 && id < g.n_vocab_all && !seen[(size_t)id]) {
            seen[(size_t)id] = 1;
            ranked.push_back((int32_t)id);
        }
    }
    const size_t n = ranked.size() / (size_t)world * (size_t)world;
    if (n < (size_t)world) {
        fprintf(stderr, "radiance: nemochonk_ktq: draft-vocab '%s' holds fewer than %d usable ids\n",
                path, world);
        return RAD_E_INVAL;
    }
    for (size_t i = (size_t)rank; i < n; i += (size_t)world) out->push_back(ranked[i]);
    std::sort(out->begin(), out->end());
    return RAD_OK;
}

/* The MTP head (rad_block_ml5_mtp.h) around its SDSA and shortcut-MoE layer at index n_sub: the
 * same blocks as the trunk's, over the same scratch, binding the same core and index cache groups
 * at its own layer, its weights under `mtp_layers.0` and its declared names under the `mtp` scope.
 * Declared after the trunk's head, in the order draft_pass issues it. */
static int declare_mtp(RadBuilder* b, Model& m, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    auto& g = m.g;
    const int l = (int)m.s.n_sub;
    Ml5Mtp::Wire w;
    w.images = m.vision.on;
    w.calib = m.mtp_calib;
    w.coupled = !m.mtp_calib && ctx->draft_coupling != 0;
    w.shortcut_moe = m.mtp_shortcut_moe;
    w.draft_vocab_parts = m.draft_vocab_parts;
    w.q2_opt = rad_param_gets(meta->options, meta->n_options, "mtp-draft-head-q2", "on");
    if (w.coupled && !m.draft_vocab.empty()) {
        RadEncoding de{};
        const char* own = m.nm.f("mtp.output.weight");
        w.head_src = weight_enc(b, own, &de) ? own : m.nm.f("output.weight");
        w.vocab = m.draft_vocab;
    }
    w.final_hidden = m.final_hidden;
    w.logits = m.logits;
    w.branch = m.y;
    w.sout = m.mtp_moe_wire.sout;
    w.token = m.token;
    w.tok_host = m.tok_host;
    w.head = m.head;
    w.ktq_head = m.wt_head.is_ktqi ? &m.wt_head : nullptr;
    w.lm_ckpt = m.nm.ckpt("output.weight");
    w.head_dtype = m.wt_head.is_ktqi ? RAD_BF16
                                     : weight_codes_dtype(b, m.nm.f("output.weight"), RAD_BF16);
    w.act = m.act;
    w.route = m.mtp_shortcut_moe ? m.route : m.act;
    w.aq = m.any_ktqi ? &m.aq : nullptr;
    w.nt_prep = &m.nt_prep_buf;
    m.mtp.ahead_off = ctx->weight_prefetch_off;
    RAD_ARCH_TRY(m.mtp.declare_inputs(b, g, w, l));
    /* A cache group holds one row format: when the MTP head keeps BF16 beside an FP8 trunk,
     * give it its own core group while sharing the FP8 indexer cache group. */
    Sdsa::Caches* hc = &m.sdsa_caches;
    if (m.mtp_sdsa_cfg.fp8_kv != m.sdsa_cfg.fp8_kv) {
        m.mtp_caches = Sdsa::Caches{};
        m.mtp_caches.index = m.sdsa_caches.index;
        hc = &m.mtp_caches;
    }
    Sdsa::Config sc = m.mtp_sdsa_cfg;
    sc.reduce_out = (g.world > 1);
    sc.prune_history = !m.mtp_calib && g.max_seqs > 1;
    RAD_ARCH_TRY(m.mtp_sdsa.declare(b, m.mtp.nm, g, l, m.sdsa_wire,
                                    m.mtp.nm.ckpt("%s.attention", Ml5Mtp::kPre), hc, sc));
    char sh_buf[64], fc1_buf[64];
    std::snprintf(sh_buf, sizeof sh_buf, "blk.%d.ffn_up_shexp", l);
    std::snprintf(fc1_buf, sizeof fc1_buf, "blk.%d.ffn_latent_in", l);
    const char* sh_base = NemoChonkMoe::resolve_stem(b, m.mtp.nm, sh_buf);
    RAD_ARCH_TRY(m.mtp_moe.shared.up.probe(
        b, m.mtp.nm, g, sh_base, { m.mtp.nm.ckpt("%s.shared_experts.w1.weight", Ml5Mtp::kPre) }));
    const char* fc1_base = NemoChonkMoe::resolve_stem(b, m.mtp.nm, fc1_buf);
    RAD_ARCH_TRY(m.mtp_moe.fc1.probe(
        b, m.mtp.nm, g, fc1_base,
        { m.mtp.nm.ckpt("%s.routed_expert_down_proj.weight", Ml5Mtp::kPre) }));
    const bool need_mtp_ffn_x =
        !m.mtp_shortcut_moe || !m.trunk_i8 ||
        linear_needs_bf16_x(b, m.mtp_moe.shared.up, m.act, m.mtp.nm.f("%s.weight", sh_base)) ||
        linear_needs_bf16_x(b, m.mtp_moe.fc1, m.act, m.mtp.nm.f("%s.weight", fc1_base));
    RAD_ARCH_TRY(m.mtp.declare_join(b, need_mtp_ffn_x));
    if (m.mtp.op_join_ar_fused) m.mtp_sdsa.op_ar = 0;

    /* Declare MTP MoE before op_head_ar_fused so shared.sharded and fc2_sharded are known exactly
     * and every op stays in chronological liveness order. When mtp_ar_add2_rmsnorm_quant_i8
     * resolves, suppress MTP MoE's standalone reductions and add so step_head fuses them. */
    NemoChonkMoe::Config mc = m.mtp_moe_cfg;
    mc.combine = true;
    m.mtp_moe.shared_own_reduce = true;
    m.mtp_moe.fc2_own_reduce = true;
    RAD_ARCH_TRY(m.mtp_moe.declare(b, m.mtp.nm, g, l, m.mtp_moe_shape, mc, m.mtp_moe_wire,
                                   Ml5Mtp::kPre,
                                   m.mtp_moe_is_probed ? &m.mtp_moe_probed : nullptr));
    /* Do not issue join_ahead (mtp.blk.72.ffn_latent_in.weight, 2.25 MiB) via r4dchain_prefetch:
     * it overlaps mqa_sparse_h256_kernel + attn_output + mtp_ar_join on lane 0 and triggers the
     * deterministic device-1 bit-44 GPU memory fault tracked in Issue #672. */
    m.mtp.join_ahead.declare(b, g, m.mtp_moe.fc1, /*off=*/true);
    m.mtp_moe.fc2_ahead.declare(b, g, m.mtp_moe.fc2, m.mtp.ahead_off);
    const bool can_fuse_head_ar = (g.world > 1) && m.mtp_moe.shared.sharded;
    RAD_ARCH_TRY(m.mtp.declare_head(b, m.mtp_moe.fc2_sharded, can_fuse_head_ar));
    if (m.mtp.op_head_ar_fused) {
        m.mtp_moe.shared.op_ar = 0;
        m.mtp_moe.op_fc2_ar = 0;
        m.mtp_moe.op_add = 0;
    }
    m.have_mtp = true;
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    const int bslot = ctx ? rad_build_slot(ctx) : -1;
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        (!ctx->shape_probe && (bslot < 0 || bslot >= MAX_SLOTS)))
        return RAD_E_INVAL;
    KtqActScope act_scope(meta, "nemochonk_ktq");
    const int world = ctx->world_size ? ctx->world_size : 1;
    auto& slot = ctx->shape_probe ? probe_model : models[bslot];
    slot = std::make_unique<Model>();
    auto& m = *slot;
    auto& g = m.g;
    auto& s = m.s;
    m.nm = Names(ctx->scope);
    auto& nm = m.nm;
    RAD_ARCH_TRY(read_shape(meta, s));
    const rad::ktq::KtqKernelOpts kopts = rad::ktq::ktq_kernel_opts_build(
        b, meta, "nemochonk_ktq", !ctx->shape_probe && ctx->rank == 0);
    rad::ktq::KtqKernelOptsScope kopts_scope(&kopts);
    if (world != 1 && world != 2 && world != 4 && world != 8) {
        fprintf(stderr, "radiance: mistrallarge5: --tp %d; the head splits are built for 1, 2, 4 "
                        "or 8 ranks\n", world);
        return RAD_E_UNSUPPORTED;
    }
    if (s.n_gdp && s.gdp.n_head_all % world) {
        fprintf(stderr, "radiance: mistrallarge5: %lld GDP heads do not split over %d ranks\n",
                (long long)s.gdp.n_head_all, world);
        return RAD_E_UNSUPPORTED;
    }
    const char* cdir = (ctx->calib_dir && *ctx->calib_dir) ? ctx->calib_dir : calib_dir();
    if (ctx->shape_probe && cdir) return RAD_E_UNSUPPORTED;
    m.calib_out_dir = cdir;
    m.calib_tokens = ctx->calib_tokens > 0 ? ctx->calib_tokens : 0;
    m.calib_layer_lo = ctx->calib_layer_hi > 0 ? ctx->calib_layer_lo : 0;
    m.calib_layer_hi = ctx->calib_layer_hi > 0 ? ctx->calib_layer_hi
                                               : (s.n_sub + (s.n_mtp > 0 ? 1 : 0));
    const bool want_mtp_calib = cdir && ctx->max_spec == 0 && ctx->calib_tokens > 0 &&
                                s.n_mtp > 0 && s.n_sub >= m.calib_layer_lo &&
                                s.n_sub < m.calib_layer_hi;
    m.mtp_calib = want_mtp_calib;
    if (rad_ctx_draft_head(ctx) != 0 && dflash2_named(meta)) {
        m.want_df = true;
        m.want_mtp = want_mtp_calib;
    } else {
        m.want_mtp = rad_ctx_draft_head(ctx) != 0 || want_mtp_calib;
    }
    m.mtp_shortcut_moe = m.want_mtp && has(meta, "mtp.shortcut_moe") && !off(meta, "mtp.shortcut_moe");
    /* Default omitted mtp.draft_vocab_parts to 2 so TP1/TP2 keep working on legacy --parts 2
     * shortlists while TP4/TP8 fail closed (parts_ok == false) unless .rad metadata explicitly
     * records a compatible part count (mtp.draft_vocab_parts >= world). */
    m.draft_vocab_parts = rad_meta_geti(meta, "mtp.draft_vocab_parts", 2);
    if (m.want_mtp) {
        if (s.n_mtp == 0) {
            fprintf(stderr, "radiance: mistrallarge5: --num-speculative-tokens %d and the checkpoint "
                            "carries no MTP head (mtp.n_layers); serve with 0\n", ctx->max_spec);
            return RAD_E_UNSUPPORTED;
        }
        RAD_ARCH_TRY(check_mtp(meta, s.idx_heads));
    }
    RAD_ARCH_TRY(geom_from(g, meta, ctx, "bf16", RAD_BF16));
    if (m.want_mtp && !m.mtp_calib)
        RAD_ARCH_TRY(read_draft_vocab(meta, g, ctx->rank, world, &m.draft_vocab));
    /* geom_from checked the SDSA core's heads (n_head / world, the one KV head replicated). */

    const uint32_t kv_dt = rad_kv_cache_dtype(ctx, RAD_BF16);
    if (kv_dt != RAD_BF16 && kv_dt != RAD_F8E4M3) {
        fprintf(stderr, "radiance: nemochonk_ktq: --kv-cache-dtype %s; the sparse-MQA cache holds "
                        "bf16 or fp8\n",
                rad_dtype_name(kv_dt));
        return RAD_E_UNSUPPORTED;
    }
    g.kv_dtype = kv_dt == RAD_F8E4M3 ? "fp8_e4m3" : "bf16";
    m.gdp_cfg = s.gdp;
    m.gdp_cfg.n_head = s.gdp.n_head_all / world;
    m.moe_shape = s.moe;
    m.sdsa_cfg.fp8_kv = Sdsa::fp8_kv_default(g);
    m.sdsa_cfg.idx_heads = s.idx_heads;
    m.mtp_sdsa_cfg = m.sdsa_cfg;
    m.mtp_sdsa_cfg.idx_heads = rad_meta_geti(meta, "mtp.dsa.n_heads", s.idx_heads);
    const bool force_mtp_kv_fp8 =
        rad_param_geti(meta->options, meta->n_options, "mtp-kv-fp8", 0) != 0;
    if (s.mtp_kv_bf16 && !force_mtp_kv_fp8) m.mtp_sdsa_cfg.fp8_kv = false;
    if (g.kv_resident > 0) {
        if (m.want_mtp && m.sdsa_cfg.fp8_kv && !m.mtp_sdsa_cfg.fp8_kv)
            g.kv_stream_layers = 1;
        else
            g.kv_stream_layers = s.n_sdsa +
                                 (m.want_mtp && m.mtp_sdsa_cfg.fp8_kv == m.sdsa_cfg.fp8_kv ? 1 : 0);
    }
    if (s.fp8_kv && !m.sdsa_cfg.fp8_kv && ctx->rank == 0 && !ctx->shape_probe)
        fprintf(stderr, "radiance: nemochonk_ktq: checkpoint specifies dsa.fp8_kv_cache=1; "
                        "serving with --kv-cache-dtype bf16 (pass --kv-cache-dtype fp8 for the "
                        "528-byte native cache)\n");
    m.layers.resize(s.blocks.size());
    for (size_t k = 0; k < s.blocks.size(); ++k) m.layers[k].bl = s.blocks[k];
    if (s.n_moe || m.want_mtp) {
        const char* exp_split_opt =
            rad_param_gets(meta->options, meta->n_options, "expert-split", nullptr);
        const bool opt_width = exp_split_opt && !std::strcmp(exp_split_opt, "width");
        const bool opt_experts = exp_split_opt && !std::strcmp(exp_split_opt, "experts");
        const bool has_uneven = ctx->expert_split && *ctx->expert_split;
        const bool want_ws = !has_uneven && (opt_width || (!opt_experts && NemoChonkMoe::want_width_split()));
        const char* env_mtp_ws = std::getenv("RADIANCE_NEMO_MTP_WIDTH_SPLIT");
        const bool explicit_mtp_ws = env_mtp_ws && *env_mtp_ws && !(env_mtp_ws[0] == '0' && !env_mtp_ws[1]);
        const bool want_mtp_ws =
            !has_uneven && (opt_width || (!opt_experts && NemoChonkMoe::want_mtp_width_split()));
        const bool ws_base = world > 1 && !has_uneven && !ctx->expert_file_tier &&
                             (s.moe.experts % 2) == 0;
        bool can_trunk_ws = ws_base;
        bool can_mtp_ws = ws_base;
        int64_t bad_width = 0;
        int bad_layer = -1;
        if (ws_base) {
            for (const Layer& lay : m.layers) {
                if (lay.bl.ffn != 'E') continue;
                const int64_t lw = s.moe_ff_at(lay.bl.ffn_at);
                if (lw % ((int64_t)world * 128) != 0 ||
                    rad::ktq::HephMoeBank::refuses_slice(b, m.nm, lay.bl.ffn_at, lw / world)) {
                    can_trunk_ws = false;
                    bad_width = lw;
                    bad_layer = lay.bl.ffn_at;
                    break;
                }
            }
            if (m.want_mtp) {
                const int ml = (int)s.n_sub;
                const int64_t mw = s.moe_ff_at(ml);
                if (mw % ((int64_t)world * 128) != 0 ||
                    rad::ktq::HephMoeBank::refuses_slice(b, m.nm, ml, mw / world)) {
                    can_mtp_ws = false;
                    if (bad_layer < 0) {
                        bad_width = mw;
                        bad_layer = ml;
                    }
                }
            }
        }
        const bool can_ws = can_trunk_ws && (!m.want_mtp || !want_mtp_ws || can_mtp_ws);
        if (opt_width && !can_ws && world > 1) {
            fprintf(stderr, "radiance: mistrallarge5: -o expert-split=width cannot split %lld-wide "
                            "experts (layer %d) across %d ranks under this configuration\n",
                    (long long)(bad_layer >= 0 ? bad_width : s.moe.expert_ff), bad_layer, world);
            return RAD_E_UNSUPPORTED;
        }
        m.want_mtp_ws = want_mtp_ws;
        m.can_mtp_ws = can_mtp_ws;
        const bool use_ws = want_ws && can_ws;
        const bool use_mtp_ws = want_mtp_ws && (explicit_mtp_ws ? can_mtp_ws : can_ws);
        RAD_ARCH_TRY(NemoChonkMoe::configure_tp(s.moe, world, ctx->rank, use_ws, &m.moe_cfg,
                                                ctx->expert_split));
        m.mtp_moe_shape = s.moe_shape_for((int)s.n_sub);
        RAD_ARCH_TRY(NemoChonkMoe::configure_tp(m.mtp_moe_shape, world, ctx->rank, use_mtp_ws,
                                                &m.mtp_moe_cfg, ctx->expert_split));
        if (world > 1 && has_uneven && m.moe_cfg.n_expert * world != s.moe.experts)
            rad_note(b, "routed experts split unevenly (expert-split): rank %d holds %lld of %lld "
                        "a layer, from %lld", ctx->rank, (long long)m.moe_cfg.n_expert,
                     (long long)s.moe.experts, (long long)m.moe_cfg.expert_base);
    }
    /* Cap MoE pass rows at 4096 by default (RADIANCE_NEMO_MOE_PASS_ROWS accepts 128..16384,
     * including 8192 when max_tok >= 8192) to balance expert reads against KV arena headroom. */
    int64_t moe_pass_cap = 4096;
    if (const char* env_pr = std::getenv("RADIANCE_NEMO_MOE_PASS_ROWS")) {
        const long long v = std::atoll(env_pr);
        if (v >= 128 && v <= 16384) moe_pass_cap = (int64_t)v;
    }
    m.moe_cfg.rows = g.max_tok > moe_pass_cap ? moe_pass_cap : g.max_tok;
    m.mtp_moe_cfg.rows = m.moe_cfg.rows;
    /* The routed and shared updates are summed in the wide write, not in the MoE. */
    m.moe_cfg.combine = false;
    m.mtp_moe_cfg.combine = false;
    /* Keep GlmRouter collective-free whenever dual-lane prefill overlap can run on lane 1. */
    m.moe_cfg.no_router_row_split =
        (g.world > 1 && s.n_moe > 0 && NemoChonkMoe::want_prefill_overlap());
    const bool use_layer_ws = (m.moe_cfg.n_ff_exp > 0 && m.moe_cfg.n_ff_exp < s.moe.expert_ff);
    for (Layer& lay : m.layers) {
        if (lay.bl.ffn != 'E') continue;
        lay.moe_shape = s.moe_shape_for(lay.bl.ffn_at);
        lay.moe_cfg = m.moe_cfg;
        lay.moe_cfg.n_ff_exp = use_layer_ws ? (lay.moe_shape.expert_ff / world)
                                            : lay.moe_shape.expert_ff;
        lay.local_eff_w = NemoChonkMoe::local_expert_ff(lay.moe_shape, lay.moe_cfg);
    }
    m.mtp_local_eff_w = NemoChonkMoe::local_expert_ff(m.mtp_moe_shape, m.mtp_moe_cfg);
    RAD_ARCH_TRY(probe_trunk(b, m));
    /* A container converted before the head was declared (or with --max-spec 0) has none of its
     * tensors. Only a serve reads a container (rad-convert reads the checkpoint, which has them),
     * so this is a speculative serve: refused by name rather than left to the missing weight.
     * Asked through mtp_linear's name map, which the head's declare reuses. */
    if (m.want_mtp) {
        m.mtp.scope(ctx->scope);
        RAD_ARCH_TRY(m.mtp.map_eh(b));
        RadEncoding e{};
        if (!weight_enc(b, m.mtp.nm.f("eh_proj.weight"), &e)) {
            fprintf(stderr, "radiance: mistrallarge5: --num-speculative-tokens %d and the container "
                            "has no MTP head (mtp_linear, mtp_layers.0.*: converted with --max-spec "
                            "0, or before the head was declared); serve with 0\n", ctx->max_spec);
            return RAD_E_UNSUPPORTED;
        }
        if (ktqi_encoding_is(&e)) m.any_ktqi = true;
        if (!m.trunk_i8) {
            /* If the trunk is pure ktqi/bf16 while MTP layer n_sub keeps rotated-int8 linears,
             * enable the shared int8 activation planes so MTP SDSA/MoE linears resolve cleanly. */
            const int ml = (int)s.n_sub;
            const char* mpre = m.mtp.nm.ckpt("%s.attention", Ml5Mtp::kPre);
            char mbuf[64];
            bool mtp_i8 = false;
            int64_t mtp_g8 = RAD_SCALE_GROUP;
            auto note_mtp_i8 = [&](const NemoLinKTQ& lin) {
                if (lin.is_ktqi) m.any_ktqi = true;
                if (lin.probed_i8) {
                    if (!mtp_i8) mtp_g8 = lin.probed_g8;
                    mtp_i8 = true;
                }
            };
            NemoLinKTQ mtp_qkv_p{}, mtp_wqb_p{}, mtp_wo_p{};
            std::snprintf(mbuf, sizeof mbuf, "blk.%d.attn_qkv", ml);
            RAD_ARCH_TRY(mtp_qkv_p.probe(
                b, m.mtp.nm, g, Sdsa::resolve_stem(b, m.mtp.nm, mbuf),
                { m.mtp.nm.ckpt("%s.wq.weight", mpre), m.mtp.nm.ckpt("%s.wk.weight", mpre),
                  m.mtp.nm.ckpt("%s.wv.weight", mpre) }));
            m.mtp_sdsa.qkv.mapped = true;
            note_mtp_i8(mtp_qkv_p);
            std::snprintf(mbuf, sizeof mbuf, "blk.%d.attn_idx_wq_b", ml);
            RAD_ARCH_TRY(mtp_wqb_p.probe(
                b, m.mtp.nm, g, Sdsa::resolve_stem(b, m.mtp.nm, mbuf),
                { m.mtp.nm.ckpt("%s.indexer.wq_b.weight", mpre) }));
            m.mtp_sdsa.idx_wq_b.mapped = true;
            note_mtp_i8(mtp_wqb_p);
            std::snprintf(mbuf, sizeof mbuf, "blk.%d.attn_output", ml);
            RAD_ARCH_TRY(mtp_wo_p.probe(
                b, m.mtp.nm, g, Sdsa::resolve_stem(b, m.mtp.nm, mbuf),
                { m.mtp.nm.ckpt("%s.wo.weight", mpre) }));
            m.mtp_sdsa.wo.mapped = true;
            note_mtp_i8(mtp_wo_p);
            std::snprintf(mbuf, sizeof mbuf, "blk.%d.ffn_latent_in", ml);
            RAD_ARCH_TRY(m.mtp_moe.fc1.probe(
                b, m.mtp.nm, g, NemoChonkMoe::resolve_stem(b, m.mtp.nm, mbuf),
                { m.mtp.nm.ckpt("%s.routed_expert_down_proj.weight", Ml5Mtp::kPre) }));
            note_mtp_i8(m.mtp_moe.fc1);
            std::snprintf(mbuf, sizeof mbuf, "blk.%d.ffn_latent_out", ml);
            RAD_ARCH_TRY(m.mtp_moe.fc2.probe(
                b, m.mtp.nm, g, NemoChonkMoe::resolve_stem(b, m.mtp.nm, mbuf),
                { m.mtp.nm.ckpt("%s.routed_expert_up_proj.weight", Ml5Mtp::kPre) }));
            note_mtp_i8(m.mtp_moe.fc2);
            std::snprintf(mbuf, sizeof mbuf, "blk.%d.ffn_up_shexp", ml);
            RAD_ARCH_TRY(m.mtp_moe.shared.up.probe(
                b, m.mtp.nm, g, NemoChonkMoe::resolve_stem(b, m.mtp.nm, mbuf),
                { m.mtp.nm.ckpt("%s.shared_experts.w1.weight", Ml5Mtp::kPre) }));
            note_mtp_i8(m.mtp_moe.shared.up);
            std::snprintf(mbuf, sizeof mbuf, "blk.%d.ffn_down_shexp", ml);
            RAD_ARCH_TRY(m.mtp_moe.shared.down.probe(
                b, m.mtp.nm, g, NemoChonkMoe::resolve_stem(b, m.mtp.nm, mbuf),
                { m.mtp.nm.ckpt("%s.shared_experts.w2.weight", Ml5Mtp::kPre) }));
            note_mtp_i8(m.mtp_moe.shared.down);
            if (mtp_i8) {
                m.trunk_i8 = true;
                g.w_bf16 = false;
                m.trunk_g8 = mtp_qkv_p.probed_i8 ? mtp_qkv_p.probed_g8 : mtp_g8;
                m.ffn_in_g8 = m.mtp_moe.shared.up.probed_i8 ? m.mtp_moe.shared.up.probed_g8
                                                            : m.trunk_g8;
                m.sff_g8 = m.mtp_moe.shared.down.probed_i8 ? m.mtp_moe.shared.down.probed_g8
                                                           : m.trunk_g8;
                m.fc2_g8 = m.mtp_moe.fc2.probed_i8 ? m.mtp_moe.fc2.probed_g8 : m.trunk_g8;
            }
        }
    }
    /* The int8 trunk's activations are quantised per the trunk's scale group (declare_trunk). */
    g.i8_group = m.trunk_i8 ? m.trunk_g8 : 0;
    if (m.trunk_i8 && s.n_dense && s.ff_dense % m.trunk_g8) {
        fprintf(stderr, "radiance: mistrallarge5: the int8 trunk keeps a scale per %lld columns, "
                        "which does not divide the %lld-wide dense FFN\n",
                (long long)m.trunk_g8, (long long)s.ff_dense);
        return RAD_E_UNSUPPORTED;
    }
    if (s.n_dense) RAD_ARCH_TRY(probe_dense_ff_x(b, m));
    if (s.n_moe || m.want_mtp) RAD_ARCH_TRY(probe_moe_experts(b, m, ctx->expert_split));
    if (!m.any_ktqi) m.any_ktqi = has_any_ktqi_linear(b, m);

    /* Register token embedding (vocab-split BF16 or unsharded KtqHostTable) and untied head.
     * Supports plain BF16 / int8 / FP8 heads as well as natural row-sharded ktqi heads
     * (zero all_gather when vocab / world is divisible by 128) and replicated R16 ktqi heads. */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("tok_embeddings.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("output.weight")));
    {
        RadEncoding te{};
        const bool known = weight_enc(b, nm.f("token_embd.weight"), &te);
        if (known && rad::ktq::KtqHostTable::probe(te, g.n_vocab_all, g.n_embd, &m.tok_host)) {
            RAD_ARCH_TRY(m.tok_host.declare_weights(
                b, nm, nm.f("token_embd.weight"), "token_embd", g.n_vocab_all, g.n_embd, te));
            m.token = m.tok_host.w0;
        } else {
            m.token = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, { g.n_vocab, g.n_embd },
                             RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
        }
    }
    bool head_is_ktqi = false;
    bool head_r16 = false;
    int64_t head_enc_rows = g.n_vocab_all;
    {
        RadEncoding he{};
        int64_t hshape[RAD_MAX_RANK] = {};
        uint32_t hrank = 0;
        if (rad_weight_encoding(b, nm.f("output.weight"), &he, hshape, &hrank) == RAD_OK &&
            ktqi_encoding_is(&he)) {
            head_is_ktqi = true;
            int hm = 0, hcb = 0, hstk = 0, hr16 = 0;
            int64_t her = 0, hec = 0;
            if (ktqi_encoding_read_r16(&he, &hm, &hcb, &hstk, &her, &hec, &hr16) == RAD_OK && her > 0) {
                head_enc_rows = her;
                head_r16 = (hr16 != 0);
            } else if (hrank == 2 && hshape[0] > 0) {
                head_enc_rows = hshape[0];
            }
        }
    }
    m.head_padded = head_enc_rows > g.n_vocab_all;
    if (m.head_padded &&
        (!head_is_ktqi || (head_enc_rows % 128) != 0 || (head_enc_rows - g.n_vocab_all) >= 512)) {
        fprintf(stderr, "radiance: nemochonk_ktq: padded output.weight rows %lld for vocab=%lld "
                        "requires a 128-aligned ktqi head (< +512)\n",
                (long long)head_enc_rows, (long long)g.n_vocab_all);
        return RAD_E_SHAPE;
    }
    bool head_sharded_pad = false;
    if (head_is_ktqi) {
        if (m.head_padded) {
            const int64_t span_lo = (g.vocab_off / 128) * 128;
            const int64_t span_hi = ((g.vocab_off + g.n_vocab + 127) / 128) * 128;
            const int64_t span_n  = span_hi - span_lo;
            if (!head_r16 && g.world > 1 && span_hi <= head_enc_rows && span_n > 0) {
                RAD_ARCH_TRY(decl_ktq_weight_span(b, nm.f("output.weight"), span_n, g.n_embd,
                                                  RAD_SHARD_ROW, grp_model(), 0, nullptr,
                                                  &m.wt_head, g.world, span_lo, span_hi,
                                                  head_enc_rows));
                m.head_rows = span_n;
                m.head_col_off = g.vocab_off - span_lo;
                head_sharded_pad = true;
            } else {
                RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("output.weight"), head_enc_rows, g.n_embd,
                                             RAD_SHARD_NONE, grp_model(), 0, nullptr,
                                             &m.wt_head, g.world));
                if (g.world > 1) m.wt_head.replicated = true;
                m.head_rows = head_enc_rows;
                m.head_col_off = 0;
            }
        } else {
            RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("output.weight"), g.n_vocab, g.n_embd,
                                         RAD_SHARD_ROW, grp_model(), 0, nullptr,
                                         &m.wt_head, g.world));
            m.head_rows = m.wt_head.replicated ? g.n_vocab_all : g.n_vocab;
            m.head_col_off = 0;
        }
    } else {
        m.head = decl_w(b, nm.f("output.weight"),
                        weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                        { g.n_vocab, g.n_embd }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
        m.head_rows = g.n_vocab;
        m.head_col_off = 0;
    }
    m.head_vocab = ((m.head_padded && !head_sharded_pad) || m.wt_head.replicated)
                       ? g.n_vocab_all : g.n_vocab;
    if (!m.token || (!head_is_ktqi && !m.head)) return RAD_E_INVAL;

    RAD_ARCH_TRY(buffers(b, m));
    if (s.n_gdp) RAD_ARCH_TRY(declare_gdp_groups(b, m));
    const bool lane1_win = g.world > 1 && s.n_moe > 0 && NemoChonkMoe::want_prefill_overlap();
    const bool tbo_want = lane1_win && want_tbo() && g.max_tok >= 4096;
    if (tbo_want) {
        m.tbo_cu = decl_b(b, nm.f("tbo_cu"), RAD_I32, { 3 }, RAD_BUF_PERSIST);
        if (!m.tbo_cu) return RAD_E_INVAL;
    }

    if (m.tok_host.active()) {
        m.embd_host = decl_b(b, nm.f("embd_host"), RAD_BF16, { g.max_tok, g.n_embd },
                             RAD_BUF_TRANSIENT, RAD_DOMAIN_HOST);
        if (!m.embd_host) return RAD_E_INVAL;
        m.embed = m.tok_host.declare_op(b, g.max_tok, g.dtype, 1.0, 0, m.embd_host);
        m.embed_copy = cast_op(b, g.max_tok, g.n_embd, g.dtype, g.dtype, m.embd_host, m.embd);
        if (!m.embed || !m.embed_copy) return RAD_E_INVAL;
    } else {
        m.embed = rw(b,
                     RAD_OP(b, "embed_lookup",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                                       RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                       RAD_INT("vocab_offset", g.vocab_off)),
                            RAD_WEIGHTS(m.token)),
                     {}, { m.embd });
    }
    /* Images: the tower's rows replace their [IMG] placeholders' embeddings before the exact
     * reduce (rank 0 carries them, the others zeros, as nemotronh's MediaRows). Its weight groups
     * follow the sublayers' and the MTP layer's: layer group n_sub belongs to the MTP head
     * (mtp_layers.0, declared at layer index n_sub), so the tower starts at n_sub + 1 whether or
     * not the deployment speculates, as hyv4flash puts its ViT after the draft layers. */
    RAD_ARCH_TRY(m.vision.declare(b, meta, ctx, nm, g.n_embd, (int)s.n_sub + kMtpLayers));
    if (m.vision.on) RAD_ARCH_TRY(m.inject.declare(b, g.max_tok, g.n_embd, m.embd));
    if (tbo_want) RAD_ARCH_TRY(rad_lane1_window_begin(b));
    if (g.world > 1 && (!m.tok_host.active() || m.vision.on)) {
        if (m.tok_host.active() && g.rank > 0) {
            m.embed_zero = rw(b, RAD_OP(b, "fill",
                                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                   RAD_INT("n", g.n_embd),
                                                   RAD_STR("dtype", g.dtype), RAD_F64("value", 0.0)),
                                        RAD_NOWEIGHTS),
                              {}, { m.embd });
            if (!m.embed_zero) return RAD_E_INVAL;
        }
        m.embed_ar = reduce(b, g, m.embd, true);
    }
    if (!m.embed || (g.world > 1 && (!m.tok_host.active() || m.vision.on) && !m.embed_ar))
        return RAD_E_INVAL;
    RAD_ARCH_TRY(m.enter.declare(b, g, s.wr, m.embd, m.S));
    if (m.want_df) RAD_ARCH_TRY(declare_dflash2_taps(b, meta, m));

    /* Pre-declare all wide-residual read weights so each block's WideWrite can fuse the
     * immediately following block's 1- or 2-port read/RMSNorm/FWHT128/i8g on TP2 decode/verify. */
    for (Layer& lay : m.layers) {
        const Block& bl = lay.bl;
        const int i = bl.mix;
        RAD_ARCH_TRY(lay.mix_read.declare_weights(b, nm, g, s.wr, i, nm.f("blk.%d.attn_read", i),
                                                  read_src(nm, i, "attention_connection",
                                                           "attention_norm")));
        if (bl.ffn == 'E') {
            WideRead::Src rs;
            rs.logit = nm.ckpt("layers.%d.shortcut_moe_reader.read_logit", i);
            rs.gain = nm.ckpt("layers.%d.shortcut_moe_pre_norm.weight", i);
            RAD_ARCH_TRY(lay.route_read.declare_weights(b, nm, g, s.wr, i,
                                                        nm.f("blk.%d.route_read", i), rs));
        }
        if (bl.ffn) {
            const int j = bl.ffn_at;
            RAD_ARCH_TRY(lay.ffn_read.declare_weights(b, nm, g, s.wr, j,
                                                      nm.f("blk.%d.ffn_read", j),
                                                      read_src(nm, j, "ffn_connection",
                                                               "ffn_norm")));
        }
    }

    /* Pre-declare final WideReadout weights so the last block's WideWrite can fuse it on TP2. */
    RAD_ARCH_TRY(m.readout.declare_weights(b, nm, g, s.wr,
                                           nm.ckpt("wide_residual_readout.read_logit"),
                                           nm.ckpt("norm.weight")));
    m.readout_fused_rows = 0;

    /* The blocks, each declared in the order step() issues it (the buffer plan reads liveness
     * from declaration order). */
    const bool can_read2 = (m.trunk_i8 &&
                            (m.trunk_g8 == 128 || m.trunk_g8 == 256) &&
                            m.act.q8_fed && m.act.q8_rot && m.route.q8_fed && m.route.q8_rot &&
                            ((WideResid::n_ok(g.n_embd) &&
                              rad_op_declared(b, "wres_read2_norm_had_quant_i8g")) ||
                             ((g.n_embd % m.trunk_g8) == 0 &&
                              rad_op_declared(b, "wres_read_had_quant_i8g_dual"))));
    const bool can_ar_write =
        (WideResid::world_ok(world) &&
         (rad_op_declared(b, "ar_wres_write") ||
          rad_op_declared(b, "ar_wres_write_read_norm_had_quant_i8g") ||
          rad_op_declared(b, "ar_wres_write_read_wht6_had_quant_i8g")));
    if (lane1_win && !tbo_want) RAD_ARCH_TRY(rad_lane1_window_begin(b));
    bool l1_uses_rd = false, l1_uses_ffn_x = false, l1_uses_ffn_q8 = false;
    bool l1_uses_ln_x = false, l1_uses_ln_q8 = false, l1_uses_ln_fp8 = false;
    bool any_gdp_moe_ov = false, l1_uses_route_q8 = false, l1_uses_lat_fp8 = false;
    bool l1_uses_route_inv = false;
    auto make_next_block_read = [&](const Layer& nxt) -> WideWrite::NextRead {
        WideWrite::NextRead nr{};
        if (nxt.bl.ffn == 'E') {
            nr.ports = 2;
            nr.r1 = nxt.mix_read.logit;   nr.w1 = nxt.mix_read.gain;   nr.out1 = m.act;   nr.want_x1 = true;
            nr.r2 = nxt.route_read.logit; nr.w2 = nxt.route_read.gain; nr.out2 = m.route; nr.want_x2 = true;
        } else {
            nr.ports = 1;
            nr.r1 = nxt.mix_read.logit;   nr.w1 = nxt.mix_read.gain;   nr.out1 = m.act;   nr.want_x1 = true;
        }
        return nr;
    };
    for (size_t k = 0; k < m.layers.size(); ++k) {
        Layer& lay = m.layers[k];
        const Block& bl = lay.bl;
        const int i = bl.mix;
        const bool try_read2 = (bl.ffn == 'E' && can_read2);
        RAD_ARCH_TRY(lay.mix_read.declare_weights(b, nm, g, s.wr, i, nm.f("blk.%d.attn_read", i),
                                                  read_src(nm, i, "attention_connection",
                                                           "attention_norm")));
        bool read2_ok = false;
        if (bl.ffn == 'E') {
            WideRead::Src rs;
            rs.logit = nm.ckpt("layers.%d.shortcut_moe_reader.read_logit", i);
            rs.gain = nm.ckpt("layers.%d.shortcut_moe_pre_norm.weight", i);
            RAD_ARCH_TRY(lay.route_read.declare_weights(b, nm, g, s.wr, i,
                                                        nm.f("blk.%d.route_read", i), rs));
            if (try_read2) {
                RAD_ARCH_TRY(lay.read2.declare(b, g, s.wr, m.S, lay.mix_read, lay.route_read,
                                               m.act, m.route));
                read2_ok = lay.read2.op != 0;
            }
        }
        RAD_ARCH_TRY(lay.mix_read.declare(b, nm, g, s.wr, i, nm.f("blk.%d.attn_read", i),
                                          read_src(nm, i, "attention_connection",
                                                   "attention_norm"),
                                          m.S, m.rd, m.act, true, !read2_ok));
        if (bl.ffn == 'E') {
            WideRead::Src rs;
            rs.logit = nm.ckpt("layers.%d.shortcut_moe_reader.read_logit", i);
            rs.gain = nm.ckpt("layers.%d.shortcut_moe_pre_norm.weight", i);
            RAD_ARCH_TRY(lay.route_read.declare(b, nm, g, s.wr, i, nm.f("blk.%d.route_read", i),
                                                rs, m.S, m.rd, m.route, true, !read2_ok));
        }
        const char* pre = nm.ckpt("layers.%d.attention", i);
        if (bl.mixer == 'M') {
            lay.gdp.own_reduce = !can_ar_write;
            RAD_ARCH_TRY(lay.gdp.declare(b, nm, g, m.gdp_cfg, i, m.gdp_state, m.gdp_conv,
                                         m.gdp_wire, GdpQ::Src::from(nm, pre)));
        } else {
            Sdsa::Config sc = m.sdsa_cfg;
            sc.reduce_out = !can_ar_write;
            RAD_ARCH_TRY(lay.sdsa.declare(b, nm, g, i, m.sdsa_wire, pre, &m.sdsa_caches, sc));
        }
        bool need_ffn_x = !m.trunk_i8;
        if (bl.ffn) {
            const int j = bl.ffn_at;
            if (bl.ffn == '-') {
                const char* base = nm.f("blk.%d.ffn_up", j);
                if (!lay.dense.mlp.up.mapped) {
                    RAD_ARCH_TRY(lay.dense.mlp.up.probe(
                        b, nm, g, base, { nm.ckpt("layers.%d.ffn.ffn.w1.weight", j) }));
                }
                need_ffn_x = linear_needs_bf16_x(b, lay.dense.mlp.up, m.ffn_act,
                                                 nm.f("%s.weight", base));
            } else {
                const char* base = nm.f("blk.%d.ffn_up_shexp", j);
                if (!lay.moe.shared.up.mapped) {
                    RAD_ARCH_TRY(lay.moe.shared.up.probe(
                        b, nm, g, base, { nm.ckpt("layers.%d.shared_experts.w1.weight", j) }));
                }
                need_ffn_x = linear_needs_bf16_x(b, lay.moe.shared.up, m.ffn_act,
                                                 nm.f("%s.weight", base));
                const bool sh_will_shard =
                    NemoChonkRelu2Mlp::want_shard_shared() &&
                    NemoChonkRelu2Mlp::can_shard_tp(g, m.moe_shape.shared_ff, m.sff_align);
                lay.moe.shared_own_reduce = !can_ar_write;
                lay.moe.fc2_own_reduce = !(can_ar_write && sh_will_shard);
                NemoChonkMoe::Wire mw = m.moe_wire;
                const auto ewit = m.moe_exp_wires.find(lay.local_eff_w);
                if (ewit == m.moe_exp_wires.end()) return RAD_E_INVAL;
                mw.moe.egu = ewit->second.egu;
                mw.moe.eff = ewit->second.eff;
                RAD_ARCH_TRY(lay.moe.declare_pre_ar(
                    b, nm, g, j, lay.moe_shape, lay.moe_cfg, mw,
                    nm.ckpt("layers.%d", j),
                    lay.moe_is_probed ? &lay.moe_probed : nullptr));
            }
        }
        WideWrite::NextRead mix_nr{};
        const WideWrite::NextRead* mix_nr_p = nullptr;
        if (m.trunk_i8) {
            if (bl.ffn) {
                mix_nr.ports = 1;
                mix_nr.r1 = lay.ffn_read.logit; mix_nr.w1 = lay.ffn_read.gain;
                mix_nr.out1 = m.ffn_act; mix_nr.want_x1 = need_ffn_x;
                mix_nr_p = &mix_nr;
            } else if (k + 1 < m.layers.size()) {
                mix_nr = make_next_block_read(m.layers[k + 1]);
                mix_nr_p = &mix_nr;
            } else {
                mix_nr.ports = 3;
                mix_nr.r1 = m.readout.logit; mix_nr.w1 = m.readout.gain;
                mix_nr.readout_y = m.final_hidden;
                mix_nr_p = &mix_nr;
            }
        } else if (!bl.ffn && k + 1 == m.layers.size()) {
            mix_nr.ports = 3;
            mix_nr.r1 = m.readout.logit; mix_nr.w1 = m.readout.gain;
            mix_nr.readout_y = m.final_hidden;
            mix_nr_p = &mix_nr;
        }
        RAD_ARCH_TRY(lay.mix_write.declare(b, nm, g, s.wr, i, nm.f("blk.%d.attn_write", i),
                                           write_src(nm, i, "attention_connection"), m.y, 0,
                                           m.S, can_ar_write, mix_nr_p, false,
                                           lane1_win && (bl.ffn == 'E' || tbo_want)));
        if (lay.mix_write.fused_read_rows() > 0) {
            if (bl.ffn) lay.ffn_read_fused_rows = lay.mix_write.fused_read_rows();
            else if (k + 1 < m.layers.size())
                m.layers[k + 1].mix_read_fused_rows = lay.mix_write.fused_read_rows();
            else
                m.readout_fused_rows = lay.mix_write.fused_read_rows();
        }
        if (!bl.ffn) continue;
        const int j = bl.ffn_at;
        RAD_ARCH_TRY(lay.ffn_read.declare(b, nm, g, s.wr, j, nm.f("blk.%d.ffn_read", j),
                                          read_src(nm, j, "ffn_connection", "ffn_norm"), m.S,
                                          m.rd, m.ffn_act, need_ffn_x, true));
        rad_buf u1 = m.y, u2 = 0;
        bool ffn_fuse_ar = false;
        bool ffn_reduce_u2 = false;
        if (bl.ffn == '-') {
            lay.dense.mlp.own_reduce = !can_ar_write;
            RAD_ARCH_TRY(lay.dense.declare(b, nm, g, j, m.moe_shape, m.dense_wire,
                                           nm.ckpt("layers.%d", j)));
            ffn_fuse_ar = can_ar_write && lay.dense.mlp.sharded;
        } else {
            NemoChonkMoe::PackAr3840Desc pk{};
            const NemoChonkMoe::PackAr3840Desc* pk_p = nullptr;
            if (can_ar_write && m.trunk_i8 && lay.mix_write.wl && lay.mix_write.rl &&
                lay.ffn_read.logit && lay.ffn_read.gain) {
                pk.u = m.y;
                pk.S = m.S;
                pk.wl = lay.mix_write.wl;
                pk.rl = lay.mix_write.rl;
                pk.r1 = lay.ffn_read.logit;
                pk.w1 = lay.ffn_read.gain;
                pk.ffn_out = m.ffn_act;
                pk.streams = s.wr.streams;
                pk.max_forget = s.wr.max_forget;
                pk.want_x1 = need_ffn_x;
                pk_p = &pk;
            }
            RAD_ARCH_TRY(lay.moe.declare_post_ar(b, nm, nm.ckpt("layers.%d", j), pk_p));
            if (lane1_win && lay.moe.can_overlap()) {
                m.dual_lane = true;
                if (bl.mixer == 'M') {
                    any_gdp_moe_ov = true;
                    if (lay.moe.fc1.i8) l1_uses_route_q8 = true;
                    if (lay.moe.has_lat_q) l1_uses_lat_fp8 = true;
                    if (lay.moe.moe.scatter_inv) l1_uses_route_inv = true;
                }
                if (!lay.mix_write.all_rows_fused_read()) {
                    if (!lay.ffn_read.op_fused_i8) l1_uses_rd = true;
                }
                if (need_ffn_x || !lay.mix_write.all_rows_fused_read()) {
                    if (need_ffn_x || !lay.ffn_read.op_fused_i8) l1_uses_ffn_x = true;
                }
                if (m.ffn_act.q8) l1_uses_ffn_q8 = true;
                if (m.moe_wire.ln.x) l1_uses_ln_x = true;
                if (m.moe_wire.ln.q8) l1_uses_ln_q8 = true;
                if (!m.trunk_i8 && m.moe_wire.ln.q) l1_uses_ln_fp8 = true;
            }
            if (can_ar_write && lay.moe.shared.sharded) {
                u1 = m.moe_wire.sout;   /* partial shared output (reduced by ar_wres_write) */
                u2 = m.y;               /* routed output (added after reduce, or before if fc2 sharded) */
                ffn_fuse_ar = true;
                ffn_reduce_u2 = lay.moe.fc2_sharded;
            } else {
                u1 = m.y;
                u2 = m.moe_wire.sout;
            }
        }
        {
            const NemoLinKTQ& ffn_up = (bl.ffn == '-') ? lay.dense.mlp.up : lay.moe.shared.up;
            const bool ffn_reads_x = ffn_up.is_ktqi || ffn_up.bf16 || ffn_up.ggml != nullptr ||
                                     ffn_up.row_i8 || ffn_up.w4 ||
                                     (ffn_up.i8 && ffn_up.op_q != 0);
            if (ffn_reads_x && !need_ffn_x) {
                fprintf(stderr, "radiance: nemochonk_ktq: layer %d FFN up consumer reads bf16 x "
                                "while ffn_read suppressed want_x\n", j);
                return RAD_E_DTYPE;
            }
        }
        WideWrite::NextRead ffn_nr{};
        const WideWrite::NextRead* ffn_nr_p = nullptr;
        if (m.trunk_i8 && k + 1 < m.layers.size()) {
            ffn_nr = make_next_block_read(m.layers[k + 1]);
            ffn_nr_p = &ffn_nr;
        } else if (k + 1 == m.layers.size()) {
            ffn_nr.ports = 3;
            ffn_nr.r1 = m.readout.logit; ffn_nr.w1 = m.readout.gain;
            ffn_nr.readout_y = m.final_hidden;
            ffn_nr_p = &ffn_nr;
        }
        RAD_ARCH_TRY(lay.ffn_write.declare(b, nm, g, s.wr, j, nm.f("blk.%d.ffn_write", j),
                                           write_src(nm, j, "ffn_connection"), u1, u2, m.S,
                                           ffn_fuse_ar, ffn_nr_p, ffn_reduce_u2, tbo_want));
        if (lay.ffn_write.fused_read_rows() > 0) {
            if (k + 1 < m.layers.size())
                m.layers[k + 1].mix_read_fused_rows = lay.ffn_write.fused_read_rows();
            else
                m.readout_fused_rows = lay.ffn_write.fused_read_rows();
        }
    }
    if (lane1_win && !tbo_want) RAD_ARCH_TRY(rad_lane1_window_end(b));
    for (size_t k = 0; k + 1 < m.layers.size(); ++k) {
        const Layer& nx = m.layers[k + 1];
        m.layers[k].next_ahead.declare(b, g, nx.bl.mixer == 'M' ? nx.gdp.in : nx.sdsa.qkv,
                                       ctx->weight_prefetch_off);
    }
    m.tbo_enabled = tbo_want && m.dual_lane && m.tbo_cu != 0;
    if (m.tbo_enabled) {
        for (size_t k = 0; k < m.layers.size(); ++k) {
            const Layer& lay = m.layers[k];
            if (lay.bl.ffn && !lay.mix_write.all_rows_fused_read() && !lay.ffn_read.op_fused_i8)
                l1_uses_rd = true;
            if (k + 1 < m.layers.size()) {
                const WideWrite& bw = lay.bl.ffn ? lay.ffn_write : lay.mix_write;
                const Layer& nxt = m.layers[k + 1];
                if (!bw.all_rows_fused_read() && !nxt.read2.op &&
                    (!nxt.mix_read.op_fused_i8 || (nxt.bl.ffn == 'E' && !nxt.route_read.op_fused_i8)))
                    l1_uses_rd = true;
            }
        }
    }
    m.route_marked = m.dual_lane && any_gdp_moe_ov;
    if (m.dual_lane) {
        /* Mark only buffers genuinely touched concurrently by lane 1 (Overlap #0 GDP route-ahead,
         * Overlap #1 mix_write/ffn_read, Overlap #2 lat AR/norm, plus opt-in TBO) to trim VRAM. */
        rad_buf cbufs[64];
        size_t ncb = 0;
        if (any_gdp_moe_ov) {
            /* Overlap #0: only what fc1 and the router actually read and write on GDP+MoE blocks. */
            const MoeQKTQ::Wire& mw = m.moe_wire.moe;
            for (const rad_buf rb : { m.route.x,
                                      l1_uses_route_q8 ? m.route.q8 : (rad_buf)0,
                                      l1_uses_route_q8 ? m.route.s8 : (rad_buf)0,
                                      l1_uses_lat_fp8 ? m.moe_wire.lat.q : (rad_buf)0,
                                      l1_uses_lat_fp8 ? m.moe_wire.lat.s : (rad_buf)0,
                                      m.nt_prep_route_buf.buf,
                                      m.aq_route.buf, m.aq_route.buf_xb, m.aq_route.buf_f16,
                                      mw.logits, mw.ids, mw.ew, mw.eoff, mw.sorted,
                                      l1_uses_route_inv ? mw.inv : (rad_buf)0 })
                if (rb) cbufs[ncb++] = rb;
        }
        if (m.nt_prep_buf.buf) cbufs[ncb++] = m.nt_prep_buf.buf;
        if (m.aq.buf)          cbufs[ncb++] = m.aq.buf;
        if (m.aq.buf_xb)       cbufs[ncb++] = m.aq.buf_xb;
        if (m.aq.buf_f16)      cbufs[ncb++] = m.aq.buf_f16;
        cbufs[ncb++] = m.S;
        cbufs[ncb++] = m.y;
        if (l1_uses_rd && m.rd) cbufs[ncb++] = m.rd;
        if (l1_uses_ffn_x && m.ffn_act.x) cbufs[ncb++] = m.ffn_act.x;
        if (l1_uses_ffn_q8 && m.ffn_act.q8) cbufs[ncb++] = m.ffn_act.q8;
        if (l1_uses_ffn_q8 && m.ffn_act.s8) cbufs[ncb++] = m.ffn_act.s8;
        cbufs[ncb++] = m.moe_wire.lat.x;
        if (l1_uses_ln_x && m.moe_wire.ln.x) cbufs[ncb++] = m.moe_wire.ln.x;
        if (l1_uses_ln_q8 && m.moe_wire.ln.q8) cbufs[ncb++] = m.moe_wire.ln.q8;
        if (l1_uses_ln_q8 && m.moe_wire.ln.s8) cbufs[ncb++] = m.moe_wire.ln.s8;
        if (l1_uses_ln_fp8 && m.moe_wire.ln.q) cbufs[ncb++] = m.moe_wire.ln.q;
        if (l1_uses_ln_fp8 && m.moe_wire.ln.s) cbufs[ncb++] = m.moe_wire.ln.s;
        if (m.tbo_enabled) {
            /* TBO overlaps write(A)+read(A) on lane 1 beside compute(B) on lane 0: keep the
             * block-boundary wires and transient final_hidden non-aliasable across the window. */
            for (const rad_buf rb : { m.act.x, m.act.q8, m.act.s8,
                                      m.route.x, m.route.q8, m.route.s8,
                                      m.aq_route.buf, m.aq_route.buf_xb, m.aq_route.buf_f16,
                                      m.ffn_act.x, m.ffn_act.q8, m.ffn_act.s8,
                                      (!m.want_mtp) ? m.final_hidden : (rad_buf)0 })
                if (rb) cbufs[ncb++] = rb;
        }
        for (size_t ci = 0; ci < ncb; ++ci) {
            const rad_buf cb = cbufs[ci];
            if (!cb) continue;
            bool dup = false;
            for (size_t cj = 0; cj < ci; ++cj)
                if (cbufs[cj] == cb) { dup = true; break; }
            if (!dup) RAD_ARCH_TRY(rad_buf_concurrent(b, cb));
        }
    }

    /* Final readout port, model norm, and untied head emitting F32 logits from BF16 inputs. */
    RAD_ARCH_TRY(m.readout.declare(b, nm, g, s.wr, nm.ckpt("wide_residual_readout.read_logit"),
                                   nm.ckpt("norm.weight"), m.S, m.rd, m.final_hidden));
    m.gather = rw(b,
                  RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd),
                                    RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                  { m.final_hidden }, { m.logit_input });
    if (m.wt_head.is_ktqi) {
        rad_buf logits_dst = m.logits;
        const int64_t logits_n = m.head_padded ? m.head_rows : m.head_vocab;
        if (m.head_padded) {
            m.logits_pad = decl_b(b, nm.f("logits_pad"), RAD_F32, { g.max_logit_rows, m.head_rows });
            if (!m.logits_pad) return RAD_E_INVAL;
            logits_dst = m.logits_pad;
        }
        m.head_op = decl_ktq_proj(b, g.max_logit_rows, logits_n, g.n_embd, g.dtype,
                                  m.wt_head, m.logit_input, logits_dst);
        if (m.wt_head.replicated && m.wt_head.r16 && g.world > 1) {
            const int64_t V = m.head_padded ? m.head_rows : g.n_vocab_all;
            const int64_t span_n = V / g.world;
            if (V % (128 * g.world) == 0 && (span_n / 8) % 4 == 0) {
                const int64_t span_rows = std::min<int64_t>(g.max_logit_rows, KTQI_SPAN_MAX_ROWS);
                rad_buf bspan = decl_b(b, nm.f("logits_span"), RAD_F32, { span_rows, span_n });
                const rad_op os = bspan
                    ? decl_ktq_proj_span(b, span_rows, span_n, g.n_embd, m.wt_head,
                                         (int64_t)g.rank * span_n, V, m.logit_input, bspan)
                    : 0;
                if (os && rad_op_resolved(b, os)) {
                    const rad_op og = rw(b, RAD_OP(b, "all_gather",
                                                   RAD_PARAMS(RAD_INT("world_size", g.world),
                                                              RAD_RANGE("numel", span_n,
                                                                        span_rows * span_n),
                                                              RAD_STR("dtype", "f32"),
                                                              RAD_INT("row", span_n / 8)),
                                                   RAD_NOWEIGHTS),
                                         { bspan }, { logits_dst });
                    if (og && rad_op_resolved(b, og)) {
                        m.logits_span    = bspan;
                        m.op_logits_span = os;
                        m.op_logits_gather = og;
                        m.head_span_rows = span_rows;
                    }
                }
            }
        }
        if (m.logits_pad) {
            m.op_logits_slice = cast_op(b, g.max_logit_rows, m.head_vocab, "f32", "f32",
                                        m.logits_pad, m.logits);
            if (!m.op_logits_slice) return RAD_E_INVAL;
        }
    } else {
        m.head_op = rw(b,
                       RAD_OP(b, "logits_gemm",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                         RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", g.n_embd),
                                         RAD_STR("dtype", "bf16")),
                              RAD_WEIGHTS(m.head)),
                       { m.logit_input }, { m.logits });
    }
    if (!m.gather || !m.head_op) return RAD_E_INVAL;
    if (tbo_want) RAD_ARCH_TRY(rad_lane1_window_end(b));
    if (m.want_df) RAD_ARCH_TRY(declare_dflash2(b, meta, ctx, m));
    else if (m.want_mtp) RAD_ARCH_TRY(declare_mtp(b, m, meta, ctx));

    /* Chain next-layer expert prefetch across routed trunk layers and into MTP MoE (active only
     * when experts live in a pinned host pool; no-op when all experts sit in VRAM). */
    {
        MoeQKTQ* prev = nullptr;
        for (Layer& lay : m.layers) {
            if (lay.bl.ffn != 'E') continue;
            if (prev) prev->xp_next = &lay.moe.moe;
            prev = &lay.moe.moe;
        }
        if (prev && m.have_mtp && m.mtp_moe.moe.xp.n_parts > 0)
            prev->xp_next = &m.mtp_moe.moe;
    }
    char mtp_tag[64] = "";
    if (m.have_mtp && m.mtp.q2) {
        if (m.mtp.sl_head)
            std::snprintf(mtp_tag, sizeof mtp_tag, " (vocab-short%lld)",
                          (long long)m.mtp.w.vocab.size() * (long long)world);
        else if (m.mtp.shortlist_rows > 0)
            std::snprintf(mtp_tag, sizeof mtp_tag, " (u2-short%lld%s)",
                          (long long)m.mtp.shortlist_rows,
                          (m.mtp.dhead.op_drerank || m.mtp.op_ktqi_rerank) ? "+rerank" : "");
        else
            std::snprintf(mtp_tag, sizeof mtp_tag, " (u2%s)",
                          (m.mtp.dhead.op_drerank || m.mtp.op_ktqi_rerank) ? "+rerank" : "");
    }
    rad_note(b,
             "NemoChonk (nemochonk_ktq): TP%d, dim=%lld, %zu blocks over %lld sublayers: %d GDP (lb=%g), %d "
             "SDSA (idx_h=%lld), %d dense FFN, %d shortcut MoE (bias=%s, pass_rows=%lld, %s ff=%lld, "
             "pruned=%zu, exp_wires=%zu, prefill_overlap=%s, tbo=%s); %lld-stream wide residual; "
             "%s trunk (sff_g8=%lld, head=%s); drafter %s%s%s; Pixtral %s",
             world, (long long)s.n_embd, s.blocks.size(), (long long)s.n_sub, s.n_gdp,
             s.gdp.decay_lower_bound, s.n_sdsa, (long long)s.idx_heads, s.n_dense, s.n_moe,
             s.moe.router_bias_logit ? "logit" : "score",
             (long long)NemoChonkMoe::pass_rows(g, m.moe_cfg),
             NemoChonkMoe::local_expert_ff(s.moe, m.moe_cfg) < s.moe.expert_ff ? "width-split" : "ep",
             (long long)NemoChonkMoe::local_expert_ff(s.moe, m.moe_cfg),
             s.expert_ff_by_layer.size(), m.moe_exp_wires.size(),
             m.dual_lane ? "on" : "off", m.tbo_enabled ? "on" : "off",
             (long long)s.wr.streams, g.w_bf16 ? "bf16" : "int8", (long long)m.sff_g8,
             m.wt_head.is_ktqi ? (m.wt_head.replicated ? "ktqi-repl" : "ktqi-sharded") : "stock",
             m.have_df ? "DFlash2" : (m.have_mtp ? "MTP" : "disabled"),
             m.have_mtp ? (m.mtp_shortcut_moe ? " [shortcut MoE]" : " [sequential MoE]") : "",
             mtp_tag, m.vision.on ? "on" : "off");
    return RAD_OK;
}

/* One draft pass (RadBatch::draft_pass): a history pass (< 0) over every row of the trunk step,
 * its MoE and head at the proposal rows, or round r > 1 at one row a sequence. */
static void draft_pass(RadCtx* c, Model& m, const RadBatch* batch) {
    if (m.have_df) {
        if (batch->draft_pass < 0) m.df.context(c, batch);
        else m.df.step(c, batch);
        return;
    }
    if (!m.have_mtp || batch->draft_pass == 1) {
        rad_step_fail(c, "mistrallarge5: no MTP draft head is declared, or a draft round 1 pass "
                         "(the history pass carries round 1)");
        return;
    }
    if (!m.mtp.images.ok(batch, batch->n_tok)) {
        rad_step_fail(c, "mistrallarge5: image rows need a declared vision tower and row data");
        return;
    }
    m.mtp.step_inputs(c, batch);
    if (!m.mtp.w.calib && batch->draft_pass < 0) {
        if (batch->n_draft_out <= 0) {
            m.mtp_sdsa.step_kv_only(c, batch);
            return;
        }
        if (batch->n_draft_out == 1 && batch->n_seq == 1 && batch->n_tok > 1) {
            m.mtp_sdsa.step_history_tail1(c, batch);
            m.mtp.step_join_pruned(c, batch);
        } else if (m.mtp_sdsa.can_prune_history(batch)) {
            m.mtp_sdsa.step_history_pruned(c, batch);
            m.mtp.step_join_pruned(c, batch);
        } else {
            m.mtp_sdsa.step(c, batch);
            m.mtp.step_join(c, batch);
        }
    } else {
        m.mtp_sdsa.step(c, batch);
        m.mtp.step_join(c, batch);
    }
    m.mtp_moe.step_rows(c, Ml5Mtp::head_rows(batch, m.mtp.w.calib));
    if (!m.mtp.w.calib) m.mtp.step_head(c, batch);
}

/* A decode step of up to so many rows issues a layer's routing beside the mixer. Measured on
 * Nano, two ranks: one user (4 rows) 1.2 % a step shorter; at eight (17 to 24 rows) .4 % longer,
 * the update then moves enough state that the two weight readers beside it slow it. */
constexpr int64_t kRouteAheadDecodeRows = 8;

/* Issues a layer's routing beside the mixer: beside the recurrence (GdpQ::step's `beside`), on
 * lane 1 in a prefill and on the same lane in a decode step; on lane 0 beside the sparse
 * attention's output exchange (Sdsa::step's); `routed` says it did. */
struct RouteAhead {
    const Layer* l;
    const RadBatch* batch;
    bool routed;
    bool input_done = false;
    static void issue(RadCtx* c, void* arg) {
        auto* self = static_cast<RouteAhead*>(arg);
        if (self->batch->n_tok <= 64) {
            self->l->moe.step_route(c, self->batch);
            self->routed = true;
            return;
        }
        if (rad_lane_join(c, 0, 1) == RAD_OK && rad_lane(c, 1) == RAD_OK) {
            self->l->moe.step_route(c, self->batch);
            self->routed = true;
        }
        rad_lane(c, 0);
    }
    /* Sdsa::step's `mid` in a decode step: part 0 the routed arm's input matrix, part 1 the router. */
    static void issue_part(RadCtx* c, void* arg, int part) {
        auto* self = static_cast<RouteAhead*>(arg);
        if (part == 1 && !self->input_done) self->l->moe.step_route_part(c, self->batch, 0);
        self->l->moe.step_route_part(c, self->batch, part);
        (part == 0 ? self->input_done : self->routed) = true;
    }
    static void issue_here(RadCtx* c, void* arg) {
        auto* self = static_cast<RouteAhead*>(arg);
        self->l->moe.step_route(c, self->batch);
        self->routed = true;
    }
};

/* Constant device cu_seqlens = { 0, 2048, 4096 } for 2x2048 TBO GDP pieces; uploaded lazily once
 * per step into m.tbo_cu (RAD_BUF_PERSIST, 12 bytes). */
static const int32_t* tbo_bounds(RadCtx* c, Model& m) {
    if (!m.tbo_cu) return nullptr;
    if (!m.tbo_cu_h && !m.tbo_cu_tried) {
        m.tbo_cu_tried = true;
        m.tbo_cu_h = (int32_t*)rad_dev_alloc(3 * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED);
        if (m.tbo_cu_h) {
            m.tbo_cu_h[0] = 0;
            m.tbo_cu_h[1] = 2048;
            m.tbo_cu_h[2] = 4096;
        }
    }
    if (!m.tbo_cu_h) return nullptr;
    void* dst = rad_buf_ptr(c, m.tbo_cu);
    if (!dst) return nullptr;
    rad_memcpy_async(dst, m.tbo_cu_h, 3 * (int64_t)sizeof(int32_t), rad_stream(c));
    return (const int32_t*)dst;
}

static bool can_run_tbo(const Model& m, const RadBatch* batch) {
    if (!m.tbo_enabled || !batch || m.g.world <= 1) return false;
    if (m.sdsa_caches.core) {
        const RadKVGroupBatch* cb = kv_batch(batch, m.sdsa_caches.core);
        if (cb && cb->stream) return false;
    }
    /* Constraint 4: T = 4096 split into 2x2048 keeps both sizes inside the (1024, 4096] band. */
    if (batch->n_tok != 4096 || batch->n_seq != 1) return false;
    if (batch->phase != RAD_PHASE_PREFILL || batch->n_tok_decode != 0) return false;
    if (batch->ckpt_cut > 0 && batch->ckpt_cut < batch->n_tok) return false;
    if (!batch->positions || !batch->cu_seqlens || !batch->ctx_lens) return false;
    if (m.moe_cfg.rows > 0 && m.moe_cfg.rows < 2048) return false;
    for (const Layer& l : m.layers) {
        if (l.bl.ffn != 'E') continue;
        if (!l.moe.can_overlap() || l.moe.takes_pack_ar3840(2048)) return false;
        if (l.moe.moe.c.rows < 2048 || l.moe.moe.c.calib ||
            (l.moe.lat_tap_on && !l.moe.lat_tap_done))
            return false;
    }
    return true;
}

/* Asymmetric Ping-Pong TBO (2x2048) for TP prefill:
 * - Lane 1 runs ALL collectives exclusively (Constraint 1): embed_ar, mix_write, lat_ar/ln_nq,
 *   ffn_write, SDSA exchanges, and any fallback AR/gather.
 * - Lane 0 runs ALL compute exclusively: mixers (GDP piece A strictly before piece B so recurrent
 *   and conv states advance in sequence order), MoE routed/shared/fc2, and dense FFN. */
static void step_tbo(RadCtx* c, const RadBatch* batch, Model& m, const int32_t* cu_piece) {
    const int64_t T = 4096, H = 2048, E = m.g.n_embd;
    auto wait_l1 = [&]() { rad_lane_join(c, 1, 0); };
    auto issue_block_read = [&](const Layer& l, int64_t r0, int64_t rn) {
        if (l.read2.op) {
            l.read2.step_slice(c, T, r0, rn);
        } else {
            l.mix_read.step_slice(c, T, r0, rn);
            if (l.bl.ffn == 'E') l.route_read.step_slice(c, T, r0, rn);
        }
    };
    auto issue_mixer = [&](const Layer& l, int64_t r0, bool warm_init) {
        if (l.bl.mixer == 'M') l.gdp.step_piece(c, batch, r0, H, cu_piece, warm_init, true);
        else                   l.sdsa.step_slice(c, batch, r0, H, true);
    };
    auto launch_l1 = [&](auto&& fn) -> bool {
        if (rad_lane_join(c, 0, 1) == RAD_OK && rad_lane(c, 1) == RAD_OK) {
            fn(true);
            rad_lane(c, 0);
            return true;
        }
        rad_lane(c, 0);
        fn(false);
        return false;
    };

    if (m.tok_host.active()) {
        const bool mm_active = m.vision.on && m.inject.op && batch->n_mm_rows > 0;
        if (m.embed_zero && mm_active) {
            RAD_ISSUE_N(c, m.embed_zero, T, brows(m.embd, T));
        } else {
            m.tok_host.issue(c, m.embed, T, praw(batch->token_ids, RAD_I32, T),
                             brows(m.embd_host, T));
            RAD_ISSUE_N(c, m.embed_copy, T, brows(m.embd_host, T), brows(m.embd, T));
        }
        if (mm_active) {
            m.inject.step(c, batch, T, E);
            if (m.embed_ar) {
                const bool on_l1 = launch_l1([&](bool) {
                    RAD_ISSUE_N(c, m.embed_ar, T * E, brows(m.embd, T), RAD_NONE);
                });
                if (on_l1) wait_l1();
            }
        }
    } else {
        RAD_ISSUE_N(c, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token),
                    brows(m.embd, T));
        m.inject.step(c, batch, T, E);
        if (m.embed_ar) {
            const bool on_l1 = launch_l1([&](bool) {
                RAD_ISSUE_N(c, m.embed_ar, T * E, brows(m.embd, T), RAD_NONE);
            });
            if (on_l1) wait_l1();
        }
    }
    m.enter.step(c, m.embd, m.S, T);
    if (!m.layers.empty()) issue_block_read(m.layers[0], 0, T);

    bool prev_b_on_l1 = false;
    auto drain_prev_b = [&]() {
        if (prev_b_on_l1) {
            wait_l1();
            prev_b_on_l1 = false;
        }
    };

    for (size_t bi = 0; bi < m.layers.size(); ++bi) {
        const Layer& l = m.layers[bi];
        const bool has_next = (bi + 1 < m.layers.size());
        if (m.have_df && bi > 0) {
            for (int ti = 0; ti < m.n_taps; ++ti) {
                if (m.tap_block[ti] == (int)(bi - 1)) {
                    drain_prev_b();
                    RAD_ISSUE_N(c, m.op_tap_copy, T, brows(m.act.x, T),
                                bcol(m.b_dfsrc, (int64_t)ti * E, E, T));
                }
            }
        }
        auto finish_block_write = [&](const WideWrite& ww, rad_op extra_ar, int64_t r0, bool ov) {
            if (extra_ar) RAD_ISSUE_N(c, extra_ar, H * E, brow_slice(m.y, r0, H, E), RAD_NONE);
            ww.step_slice(c, T, r0, H, ov);
            if (has_next && H > m.layers[bi + 1].mix_read_fused_rows)
                issue_block_read(m.layers[bi + 1], r0, H);
        };

        /* Piece A mixer runs on lane 0 while previous block's piece B write finishes on lane 1. */
        issue_mixer(l, 0, false);
        drain_prev_b();

        if (!l.bl.ffn) {
            const bool a_l1 = launch_l1([&](bool ov) { finish_block_write(l.mix_write, 0, 0, ov); });
            issue_mixer(l, H, true);
            if (a_l1) wait_l1();
            prev_b_on_l1 = launch_l1([&](bool ov) { finish_block_write(l.mix_write, 0, H, ov); });
            continue;
        }

        auto do_mix_write = [&](int64_t r0, bool ov) {
            l.mix_write.step_slice(c, T, r0, H, ov);
            if (H > l.ffn_read_fused_rows) l.ffn_read.step_slice(c, T, r0, H);
        };
        const bool mw_a_l1 = launch_l1([&](bool ov) { do_mix_write(0, ov); });
        issue_mixer(l, H, true);
        if (mw_a_l1) wait_l1();

        if (l.bl.ffn == '-') {
            const bool mw_b_l1 = launch_l1([&](bool ov) { do_mix_write(H, ov); });
            l.dense.step_slice(c, T, 0, H, true);
            if (mw_b_l1) wait_l1();
            const bool fw_a_l1 = launch_l1([&](bool ov) {
                finish_block_write(l.ffn_write, l.dense.mlp.op_ar, 0, ov);
            });
            l.dense.step_slice(c, T, H, H, true);
            if (fw_a_l1) wait_l1();
            prev_b_on_l1 = launch_l1([&](bool ov) {
                finish_block_write(l.ffn_write, l.dense.mlp.op_ar, H, ov);
            });
            continue;
        }

        /* Shortcut MoE ('E'): overlap mix_write(B) with routed(A), lat_ar(A) with routed(B),
         * lat_ar(B) with fc2(A)+shared(A), ffn_write(A) with fc2(B)+shared(B), and ffn_write(B)
         * with the next block's mixer(A). */
        const bool mw_b_l1 = launch_l1([&](bool ov) { do_mix_write(H, ov); });
        l.moe.step_pre_ar_slice(c, batch, 0, H, false);
        if (mw_b_l1) wait_l1();

        const bool la_a_l1 = launch_l1([&](bool ov) {
            l.moe.step_routed_ar_norm_slice(c, T, 0, H, ov);
        });
        l.moe.step_pre_ar_slice(c, batch, H, H, true);
        if (la_a_l1) wait_l1();

        const bool la_b_l1 = launch_l1([&](bool ov) {
            l.moe.step_routed_ar_norm_slice(c, T, H, H, ov);
        });
        l.moe.step_routed_finish_slice(c, T, 0, H, true);
        l.moe.step_shared_slice(c, T, 0, H);
        if (la_b_l1) wait_l1();

        const bool fw_a_l1 = launch_l1([&](bool ov) {
            finish_block_write(l.ffn_write, l.moe.op_fc2_ar, 0, ov);
        });
        l.moe.step_routed_finish_slice(c, T, H, H, true);
        l.moe.step_shared_slice(c, T, H, H);
        if (fw_a_l1) wait_l1();

        prev_b_on_l1 = launch_l1([&](bool ov) {
            finish_block_write(l.ffn_write, l.moe.op_fc2_ar, H, ov);
        });
    }

    drain_prev_b();
    if (H > m.readout_fused_rows) m.readout.step(c, T);
    if (m.have_df) {
        for (int ti = 0; ti < m.n_taps; ++ti) {
            if (m.tap_block[ti] == (int)(m.layers.size() - 1))
                RAD_ISSUE_N(c, m.op_tap_final_copy, T, brows(m.final_hidden, T),
                            bcol(m.b_dfsrc, (int64_t)ti * E, E, T));
        }
    }
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.gather, batch->n_out, brows(m.final_hidden, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.logit_input, batch->n_out));
        if (m.wt_head.is_ktqi) {
            const rad_buf logits_dst = m.logits_pad ? m.logits_pad : m.logits;
            if (m.op_logits_span && batch->n_out <= m.head_span_rows) {
                const int64_t span_v = (m.logits_pad ? m.head_rows : m.g.n_vocab_all) / m.g.world;
                issue_ktq_proj(c, m.op_logits_span, batch->n_out, m.wt_head, m.logit_input,
                               m.logits_span);
                const bool lg_l1 = launch_l1([&](bool) {
                    RAD_ISSUE_N(c, m.op_logits_gather, batch->n_out * span_v,
                                brows(m.logits_span, batch->n_out),
                                brows(logits_dst, batch->n_out));
                });
                if (lg_l1) wait_l1();
            } else {
                issue_ktq_proj(c, m.head_op, batch->n_out, m.wt_head, m.logit_input, logits_dst);
            }
            if (m.op_logits_slice) {
                RAD_ISSUE_N(c, m.op_logits_slice, batch->n_out,
                            bcol(m.logits_pad, m.head_col_off, m.head_vocab, batch->n_out),
                            brows(m.logits, batch->n_out));
            }
        } else {
            RAD_ISSUE_N(c, m.head_op, batch->n_out, brows(m.logit_input, batch->n_out),
                        RAD_W(m.head), brows(m.logits, batch->n_out));
        }
    }
}

static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = *models[rad_slot(c)];
    const int64_t T = batch->n_tok, E = m.g.n_embd;
    if (batch->enc) {
        if (!m.vision.on) {
            rad_step_fail(c, "mistrallarge5: an encoder pass, and no vision tower is declared");
            return;
        }
        if (m.g.rank == 0) m.vision.step(c, batch);
        return;
    }
    if (m.have_mtp) m.mtp.upload_vocab(c);
    if (batch->draft_pass) {
        draft_pass(c, m, batch);
        return;
    }
    if (!m.inject.ok(batch, T)) {
        rad_step_fail(c, "mistrallarge5: image rows need a declared vision tower and row data");
        return;
    }
    if (can_run_tbo(m, batch)) {
        if (const int32_t* cu_piece = tbo_bounds(c, m)) {
            step_tbo(c, batch, m, cu_piece);
            return;
        }
    }
    if (m.tok_host.active()) {
        const bool mm_active = m.vision.on && m.inject.op && batch->n_mm_rows > 0;
        if (m.embed_zero && mm_active) {
            RAD_ISSUE_N(c, m.embed_zero, T, brows(m.embd, T));
        } else {
            m.tok_host.issue(c, m.embed, T, praw(batch->token_ids, RAD_I32, T),
                             brows(m.embd_host, T));
            RAD_ISSUE_N(c, m.embed_copy, T, brows(m.embd_host, T), brows(m.embd, T));
        }
        if (mm_active) {
            m.inject.step(c, batch, T, E);
            if (m.embed_ar) RAD_ISSUE_N(c, m.embed_ar, T * E, brows(m.embd, T), RAD_NONE);
        }
    } else {
        RAD_ISSUE_N(c, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token),
                    brows(m.embd, T));
        m.inject.step(c, batch, T, E);
        if (m.embed_ar) RAD_ISSUE_N(c, m.embed_ar, T * E, brows(m.embd, T), RAD_NONE);
    }
    m.enter.step(c, m.embd, m.S, T);
    for (size_t bi = 0; bi < m.layers.size(); ++bi) {
        const Layer& l = m.layers[bi];
        /* Both reads of a shortcut block read the block input before the mixer writes S.
         * Skip them when the preceding WideWrite fused them into its TP2 collective. */
        if (T > l.mix_read_fused_rows) {
            if (l.read2.op) {
                l.read2.step(c, T);
            } else {
                l.mix_read.step(c, T);
                if (l.bl.ffn == 'E') l.route_read.step(c, T);
            }
        }
        if (m.have_df && bi > 0) {
            for (int ti = 0; ti < m.n_taps; ++ti) {
                if (m.tap_block[ti] == (int)(bi - 1))
                    RAD_ISSUE_N(c, m.op_tap_copy, T, brows(m.act.x, T),
                                bcol(m.b_dfsrc, (int64_t)ti * E, E, T));
            }
        }
        /* Overlap #0: the routed arm's fc1 + router, which read the block input alone, beside the
         * mixer: a prefill's on lane 1 beside gdp_chunk or on lane 0 beside the sparse attention's
         * exchange, a small decode step's on lane 0 between the mixer's launches. */
        RouteAhead ra{ &l, batch, false };
        const bool route_ahead = m.route_marked && l.bl.ffn == 'E' && l.moe.can_route_ahead(T) &&
                                 (T <= kRouteAheadDecodeRows ||
                                  (T > 64 && l.moe.can_overlap() && !l.moe.takes_pack_ar3840(T)));
        if (l.bl.mixer == 'M')
            l.gdp.step(c, batch, route_ahead ? &RouteAhead::issue : nullptr, &ra);
        else
            l.sdsa.step(c, batch, route_ahead && T > 64 ? &RouteAhead::issue_here : nullptr, &ra,
                        route_ahead && T <= kRouteAheadDecodeRows ? &RouteAhead::issue_part : nullptr);
        if (ra.routed && T > 64 && l.bl.mixer == 'M') rad_lane_join(c, 1, 0);
        if (l.bl.ffn == 'E') {
            if (m.dual_lane && T > 64 && l.moe.can_overlap() && !l.moe.takes_pack_ar3840(T)) {
                /* Dual-lane prefill overlap (T > 64 only; decode stays 100% single-lane):
                 * Overlap #1: mixer wide-residual write (+ read) on lane 1 beside routed compute
                 * (fc1 + router + routed experts over m.route) on lane 0.
                 * Overlap #2: latent AR + norm on lane 1 beside shared expert on lane 0. */
                if (rad_lane_join(c, 0, 1) == RAD_OK && rad_lane(c, 1) == RAD_OK) {
                    l.mix_write.step(c, T, true);
                    if (T > l.ffn_read_fused_rows) l.ffn_read.step(c, T);
                    rad_lane(c, 0);
                    l.moe.step_pre_ar(c, batch, ra.routed);
                    rad_lane_join(c, 1, 0);
                } else {
                    rad_lane(c, 0);
                    l.moe.step_pre_ar(c, batch, ra.routed);
                    l.mix_write.step(c, T, false);
                    if (T > l.ffn_read_fused_rows) l.ffn_read.step(c, T);
                }
                if (rad_lane_join(c, 0, 1) == RAD_OK && rad_lane(c, 1) == RAD_OK) {
                    l.moe.step_routed_ar_norm(c, T, true);
                    rad_lane(c, 0);
                    l.moe.step_shared(c, T);
                    rad_lane_join(c, 1, 0);
                } else {
                    rad_lane(c, 0);
                    l.moe.step_routed_ar_norm(c, T, false);
                    l.moe.step_shared(c, T);
                }
                l.moe.step_routed_finish(c, T);
                l.ffn_write.step(c, T);
                continue;
            }
            l.moe.step_pre_ar(c, batch, ra.routed);
            if (!l.moe.takes_pack_ar3840(T)) {
                l.mix_write.step(c, T);
                if (T > l.ffn_read_fused_rows) l.ffn_read.step(c, T);
            }
            l.moe.step_post_ar(c, batch);
            l.next_ahead.step(c, T);
            l.ffn_write.step(c, T);
            continue;
        }
        if (!l.bl.ffn) l.next_ahead.step(c, T);
        l.mix_write.step(c, T);
        if (!l.bl.ffn) continue;
        if (T > l.ffn_read_fused_rows) l.ffn_read.step(c, T);
        l.dense.step(c, batch);
        l.next_ahead.step(c, T);
        l.ffn_write.step(c, T);
    }
    if (T > m.readout_fused_rows) m.readout.step(c, T);
    if (m.have_df) {
        for (int ti = 0; ti < m.n_taps; ++ti) {
            if (m.tap_block[ti] == (int)(m.layers.size() - 1))
                RAD_ISSUE_N(c, m.op_tap_final_copy, T, brows(m.final_hidden, T),
                            bcol(m.b_dfsrc, (int64_t)ti * E, E, T));
        }
    }
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.gather, batch->n_out, brows(m.final_hidden, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.logit_input, batch->n_out));
        if (m.wt_head.is_ktqi) {
            const rad_buf logits_dst = m.logits_pad ? m.logits_pad : m.logits;
            if (m.op_logits_span && batch->n_out <= m.head_span_rows) {
                const int64_t span_v = (m.logits_pad ? m.head_rows : m.g.n_vocab_all) / m.g.world;
                issue_ktq_proj(c, m.op_logits_span, batch->n_out, m.wt_head, m.logit_input,
                               m.logits_span);
                RAD_ISSUE_N(c, m.op_logits_gather, batch->n_out * span_v,
                            brows(m.logits_span, batch->n_out), brows(logits_dst, batch->n_out));
            } else {
                issue_ktq_proj(c, m.head_op, batch->n_out, m.wt_head, m.logit_input, logits_dst);
            }
            if (m.op_logits_slice) {
                RAD_ISSUE_N(c, m.op_logits_slice, batch->n_out,
                            bcol(m.logits_pad, m.head_col_off, m.head_vocab, batch->n_out),
                            brows(m.logits, batch->n_out));
            }
        } else {
            RAD_ISSUE_N(c, m.head_op, batch->n_out, brows(m.logit_input, batch->n_out),
                        RAD_W(m.head), brows(m.logits, batch->n_out));
        }
    }
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    /* Every declare uses the same graph at any max_tok. The vision tower merges 2x2 patches, so
     * an encoder pass bound is whole merged rows. Chaining stays on with or without the MTP head,
     * and FP8 KV is wired into SDSA via kv_dtype. */
    out->shape_probe_ok = 1;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    out->kv_fp8_ok = 1;
    out->kv_stream_ok = 1;
    out->ar_slots_bounded = 1;
    if (dflash2_named(meta)) {
        Shape s{};
        int taps[Model::MAX_TAPS] = {};
        if (read_shape(meta, s) != RAD_OK ||
            dflash2_taps_valid(meta, (int64_t)s.blocks.size(), taps, Model::MAX_TAPS, nullptr)) {
            out->draft_depth = (int)rad_meta_geti(meta, "draft.dflash_config.block_size", 16) - 1;
            out->draft_depth_fixed = 1;
        }
    } else if (rad_meta_geti(meta, "mtp.n_layers", 0) == 1) {
        const int64_t hk = rad_meta_geti(meta, "gdp.qk_head_dim", 128);
        const int64_t hv = rad_meta_geti(meta, "gdp.v_head_dim", 64);
        const int64_t hh = rad_meta_geti(meta, "gdp.num_householder", 3);
        const int64_t tmax = (hk > 0 && hv > 0 && hh > 0) ? rad_gdp_anchor_tmax(hk, hv, hh) : 8;
        out->draft_depth = (int)std::min<int64_t>(
            rad_meta_geti(meta, "mtp.depth", 3), std::max<int64_t>(1, tmax - 1));
        out->draft_depth_fixed = 0;
    }
    if (PixtralNative::present(meta)) {
        if (rad_meta_geti(meta, "vision_encoder.spatial_merge_size", 0) != 2)
            return RAD_E_UNSUPPORTED;
        out->enc_merge = 4;
    }
    return RAD_OK;
}
}  // namespace nemochonk_ktq

#ifndef RAD_ARCH_NO_EXPORTS
static const char* const kNemoExpertSplit[] = { "auto", "experts", "width" };
static const char* const kNemoMtpDraftHeadQ2[] = { "auto", "on", "off" };
static const RadOptionSpec kNemoOptions[] = {
    { "expert-split", RAD_OPT_ENUM, "auto", kNemoExpertSplit, 3,
      "TP expert sharding: auto uses RADIANCE_NEMO_WIDTH_SPLIT (default experts), "
      "experts keeps whole experts per rank, width slices every expert across ranks" },
    { "mtp-kv-fp8", RAD_OPT_BOOL, "false", nullptr, 0,
      "share the trunk FP8 SDSA core KV cache with the MTP head even when mtp.dsa.fp8_kv_cache=0 "
      "(trades potential MTP acceptance for extra FP8 KV capacity, zero output quality impact)" },
    { "mtp-draft-head-q2", RAD_OPT_ENUM, "on", kNemoMtpDraftHeadQ2, 3,
      "2-bit MTP draft head: on uses it when present, auto skips it when unreranked "
      "(world > 1 without vocab sharding), off always uses lm_head" },
    { "draft-vocab", RAD_OPT_STRING, "", nullptr, 0,
      "file of token ids, most frequent first: the MTP head drafts over its first "
      "draft-vocab-rows (coupled drafting; output distribution unchanged)" },
    { "draft-vocab-rows", RAD_OPT_INT, "49152", nullptr, 0,
      "how many of draft-vocab's ids the MTP head drafts over, split evenly across ranks" },
};
extern "C" int rad_plugin_option_count(void) {
    return (int)(sizeof kNemoOptions / sizeof kNemoOptions[0]);
}
extern "C" const RadOptionSpec* rad_plugin_option_at(int i) {
    const int n = (int)(sizeof kNemoOptions / sizeof kNemoOptions[0]);
    return (i >= 0 && i < n) ? &kNemoOptions[i] : nullptr;
}
RAD_ARCH_PROBE(nemochonk_ktq)
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
/* The reply grammar: [THINK] reasoning and [TOOL_CALLS] calls (chat.h). */
RAD_ARCH_CHAT_FORMAT(nemochonk_ktq)
/* Claim KTQ (and legacy container tag) for NemoChonk (`mistrallarge5` arch_id). */
RAD_ARCH_PLUGIN_CLAIMS_NAMED(
    nemochonk_ktq,
    "nemochonk_ktq",
    "0.1.0",
    "NemoChonk (Mistral Large 5 KTQ): GDP linear attention, DSA sparse MQA, "
    "shortcut latent KTQ MoE, 3-stream wide residual, Pixtral vision",
    { "mistrallarge5", "ktq",  RAD_ARCH_CLAIM_NO_IMPORTS, 0 },
    { "mistrallarge5", "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0 })
#endif
