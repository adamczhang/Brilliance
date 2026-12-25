// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 hazyumps
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance#1394 (mistrallarge5), modified for KTQ-v1 + MXFP4 + libr4d_nemochonk.
/* nemochonk_ktq.cpp: Mistral Large 5 (NemoChonk-Nano-95B-A7B-Preview) KTQ architecture plugin.
 *
 * Schedule:
 *   `hybrid_layer_pattern` has one character per sublayer (72 total): `M` (GDP linear attention),
 *   `*` (sparse attention, SDSA), `-` (dense FFN), and `E` (shortcut MoE). Each block pairs one
 *   mixer with the immediately following FFN symbol, if present (40 blocks: 4 M-, 8 M, 8 *E,
 *   20 ME). Mixer tensors use the mixer sublayer index, dense FFN tensors use the `-` index, and
 *   shortcut MoE tensors use their mixer's index.
 *
 * Wide residual:
 *   Three streams live in one [T, 3 * 3072] buffer (rad_block_wide_resid.h). The embedding enters
 *   every stream. Each block runs:
 *     M / *   x = norm(read(S)) -> mixer -> write(S)
 *     M-      then x = norm(read(S)) -> dense FFN -> write(S)
 *     ME / *E x_mix = norm(read(S)), x_route = norm(shortcut_read(S)) from block input;
 *             mixer -> write(S); x_ffn = norm(read(S));
 *             U = routed(x_route) + shared(x_ffn) -> write(S)
 *   The final readout, model norm, and untied head emit F32 logits from BF16 operands.
 *
 * Blocks and towers:
 *   - GDP linear attention: rad_block_gdp.h (GdpQ) with anchor-form speculative decode support.
 *   - Sparse attention: rad_block_sdsa.h (Sdsa) with BF16 or FP8 core KV cache.
 *   - Shortcut latent MoE and dense FFN: rad_block_latent_moe_ktq.h (NemoChonkMoe, NemoChonkDense).
 *   - Serial and coupled MTP draft head: rad_block_ml5_mtp.h (Ml5Mtp) at layer index n_sub (72).
 *   - Pixtral BF16 vision tower: rad_block_vision.h (PixtralNative, ImageRows).
 *
 * Metadata contract:
 *   Reads standard HF fields from RadModelMeta plus flattened params.json keys
 *   (`hybrid_layer_pattern`, `gdp.*`, `dsa.*`, `moe.*`, `residual.wide_residual.*`, `ffn_type`,
 *   `squared_relu_tanh_clamp_scale`, `tied_embeddings`, `softmax_tanh_gating`, `mtp.*`,
 *   `vision_encoder.*`). Refuses unsupported variant keys explicitly in read_shape(). */
#include <arch/rad_linear.h>

#include "rad_block_wide_resid.h"
#include "rad_block_gdp.h"
#include "rad_block_sdsa.h"
#include "rad_block_latent_moe_ktq.h"
#include "chat.h"
#include "rad_block_vision.h"
#include "rad_block_ml5_mtp.h"

#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace nemochonk_ktq {
using namespace rad::arch;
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
        if (!std::isfinite(lb) || lb >= 0.0) {
            fprintf(stderr, "radiance: mistrallarge5: gdp.decay.lower_bound is %s; expected null "
                            "or a finite negative number\n",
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
        { "an indexer of 1..32 heads x 128 with a top-2048 selection and a 1e-6 norm eps",
          !any_sdsa || (s.idx_heads >= 1 && s.idx_heads <= 32 &&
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
    const struct {
        const char* what;
        bool ok;
    } need[] = {
        { "one MTP layer (mtp.n_layers 1)", rad_meta_geti(m, "mtp.n_layers", 0) == 1 },
        { "megatron input norms (mtp.norm_strategy)", str_is("mtp.norm_strategy", "megatron") },
        { "an MoE layer (mtp.is_moe; shortcut or sequential)",
          on("mtp.is_moe") },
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
    /* An int8 trunk (i8 codes, a scale per 128 or IQ8R's 256 of K), from the first dense FFN's w2;
     * a bf16 trunk sets Geom::w_bf16 instead. */
    bool    trunk_i8 = false, trunk_rot = false;
    bool    gdp_out_i8 = false;
    int64_t trunk_g8 = RAD_SCALE_GROUP;
    int64_t ffn_in_g8 = RAD_SCALE_GROUP;
    int64_t dff_g8 = RAD_SCALE_GROUP;
    int64_t sff_g8 = RAD_SCALE_GROUP;
    int64_t gdp_out_g8 = RAD_SCALE_GROUP;
    int64_t fc2_g8 = RAD_SCALE_GROUP;
    int64_t draft_vocab_parts = 2;
    int64_t readout_fused_rows = 0;
    bool    need_moe_eff_x = true;
    bool    need_moe_mx_act = true;
    bool    need_dense_ff_x = true;
    bool    need_shared_ff_x = true;
    bool    dual_lane = false;
    rad_buf embd = 0, S = 0, rd = 0, y = 0, final_hidden = 0, logit_input = 0, logits = 0;
    ActQ    act{}, ffn_act{}, route{};
    rad_weight token = 0, head = 0;
    rad_op  embed = 0, embed_ar = 0, gather = 0, head_op = 0;
    /* The vision tower and the scatter of its rows into the embedding (0 when not declared). */
    PixtralNative vision{};
    ImageRows     inject{};
    WideEnter   enter{};
    WideReadout readout{};
    /* The draft head and its layer (index n_sub), declared only when the deployment speculates. */
    bool         want_mtp = false, have_mtp = false, mtp_shortcut_moe = false;
    Ml5Mtp       mtp{};
    Sdsa         mtp_sdsa{};
    NemoChonkMoe mtp_moe{};
    MoeQKTQ::Src mtp_moe_probed{};
    bool         mtp_moe_is_probed = false;
};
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

/* Probe the trunk format from the first dense FFN w2 (plain BF16 or rotated int8),
 * then probe the first GDP output and MoE fc2 projections for per-linear scale groups. */
static int probe_trunk(RadBuilder* b, Model& m) {
    bool found_dense = false;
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
        m.trunk_i8 = lay.dense.mlp.down.probed_i8;
        m.trunk_rot = known && (linear_is_w8h(e) || linear_is_wnh(e));
        m.trunk_g8 = lay.dense.mlp.down.probed_g8;
        m.g.w_bf16 = plain;
        if (!plain && !m.trunk_i8) {
            fprintf(stderr, "radiance: mistrallarge5: the trunk linears are served as plain bf16 "
                            "(the release as stored) or int8 (the IQ8R recipe); '%s' is neither\n",
                    m.nm.ckpt("layers.%d.ffn.ffn.w2.weight", j));
            return RAD_E_UNSUPPORTED;
        }
        found_dense = true;
        break;
    }
    if (!found_dense) {
        /* No dense FFN: the trunk's form is the mixers' business. */
        m.g.w_bf16 = true;
    }
    m.dff_g8 = m.trunk_g8;
    m.ffn_in_g8 = m.trunk_g8;
    m.sff_g8 = m.trunk_g8;
    /* Probe first GDP layer's input and output projections so mixer act (trunk_g8) and gdp_o
     * (gdp_out_i8 / gdp_out_g8) match even on mixed g256-mixer / g128-FFN or BF16-gdp_out containers. */
    m.gdp_out_i8 = m.trunk_i8;
    m.gdp_out_g8 = m.trunk_g8;
    for (Layer& lay : m.layers) {
        if (lay.bl.mixer != 'M') continue;
        const int i = lay.bl.mix;
        const char* pre = m.nm.ckpt("layers.%d.attention", i);
        RAD_ARCH_TRY(lay.gdp.in.probe(b, m.nm, m.g, m.nm.f("blk.%d.gdp_in", i),
                                      { m.nm.ckpt("%s.wq.weight", pre),
                                        m.nm.ckpt("%s.wk.weight", pre),
                                        m.nm.ckpt("%s.wv.weight", pre),
                                        m.nm.ckpt("%s.wo_gate.weight", pre) }));
        if (lay.gdp.in.probed_i8) m.trunk_g8 = lay.gdp.in.probed_g8;
        RAD_ARCH_TRY(lay.gdp.out.probe(b, m.nm, m.g, m.nm.f("blk.%d.gdp_out", i),
                                       { m.nm.ckpt("%s.wo.weight", pre) }));
        m.gdp_out_i8 = lay.gdp.out.probed_i8;
        if (lay.gdp.out.probed_i8) m.gdp_out_g8 = lay.gdp.out.probed_g8;
        break;
    }
    for (Layer& lay : m.layers) {
        if (lay.bl.ffn != '-') continue;
        const int j = lay.bl.ffn_at;
        RAD_ARCH_TRY(lay.dense.mlp.up.probe(b, m.nm, m.g, m.nm.f("blk.%d.ffn_up", j),
                                            { m.nm.ckpt("layers.%d.ffn.ffn.w1.weight", j) }));
        if (lay.dense.mlp.up.probed_i8) m.ffn_in_g8 = lay.dense.mlp.up.probed_g8;
        break;
    }
    /* Probe first MoE layer's fc2 and shared expert w1/w2 so per-linear groups (128 or 256) match. */
    m.fc2_g8 = m.trunk_g8;
    for (Layer& lay : m.layers) {
        if (lay.bl.ffn != 'E') continue;
        const int j = lay.bl.ffn_at;
        RAD_ARCH_TRY(lay.moe.fc2.probe(b, m.nm, m.g, m.nm.f("blk.%d.ffn_latent_out", j),
                                       { m.nm.ckpt("layers.%d.routed_expert_up_proj.weight", j) }));
        if (lay.moe.fc2.probed_i8) m.fc2_g8 = lay.moe.fc2.probed_g8;
        RAD_ARCH_TRY(lay.moe.shared.up.probe(
            b, m.nm, m.g, m.nm.f("blk.%d.ffn_up_shexp", j),
            { m.nm.ckpt("layers.%d.shared_experts.w1.weight", j) }));
        if (lay.moe.shared.up.probed_i8) m.ffn_in_g8 = lay.moe.shared.up.probed_g8;
        RAD_ARCH_TRY(lay.moe.shared.down.probe(
            b, m.nm, m.g, m.nm.f("blk.%d.ffn_down_shexp", j),
            { m.nm.ckpt("layers.%d.shared_experts.w2.weight", j) }));
        if (lay.moe.shared.down.probed_i8) m.sff_g8 = lay.moe.shared.down.probed_g8;
        break;
    }
    return RAD_OK;
}

/* Probe dense down projections so dead BF16 dense.ff planes are omitted when every dense layer
 * fuses relu2_clamped_had_quant_i8g into an int8 down projection. */
static int probe_dense_ff_x(RadBuilder* b, Model& m) {
    const int64_t fg8 = m.dff_g8 > 0 ? m.dff_g8 : m.g.i8_group;
    const bool has_relu2_i8 = !m.g.w_bf16 && NemoChonkRelu2Mlp::can_fuse_act_i8(b, fg8);
    const int64_t dff = NemoChonkRelu2Mlp::local_width(m.g, m.moe_shape.dense_ff, true, m.dff_g8);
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
        m.g, m.moe_shape.shared_ff, NemoChonkRelu2Mlp::want_shard_shared(), m.sff_g8);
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
        m.mtp_local_eff_w = m.mtp_moe_probed.cfg.n_ff_exp > 0
                                ? m.mtp_moe_probed.cfg.n_ff_exp
                                : NemoChonkMoe::local_expert_ff(m.mtp_moe_shape, m.mtp_moe_cfg);
        if (m.mtp_moe_probed.cfg.expert_bf16) any_bf16 = true;
        if (m.mtp_moe_probed.cfg.expert_mx || m.mtp_moe_probed.cfg.expert_heph) any_mx = true;
        char sh_dn_buf[64];
        std::snprintf(sh_dn_buf, sizeof sh_dn_buf, "blk.%d.ffn_down_shexp", l);
        const char* sh_dn = NemoChonkMoe::resolve_stem(b, m.mtp.nm, sh_dn_buf);
        if (!m.mtp_moe.shared.down.mapped) {
            RAD_ARCH_TRY(m.mtp_moe.shared.down.probe(
                b, m.mtp.nm, m.g, sh_dn,
                { m.mtp.nm.ckpt("%s.shared_experts.w2.weight", Ml5Mtp::kPre) }));
        }
        if (!m.mtp_moe.shared.down.probed_i8 || m.mtp_moe.shared.down.probed_g8 != sfg8 ||
            !ml5_rotated(b, m.mtp.nm, sh_dn))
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
    m.final_hidden = decl_b(b, nm.f("final_hidden"), RAD_BF16, { T, E }, RAD_BUF_PERSIST);
    m.logit_input = bf("logit_input", { g.max_logit_rows, E });
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, g.n_vocab });
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));
    if (!m.embd || !m.S || !m.rd || !m.y || !m.act.x || !m.final_hidden || !m.logit_input ||
        !m.logits || (need_moe && !m.route.x))
        return RAD_E_INVAL;

    /* The blocks' scratch, shared by every layer of a kind (each declare binds the layer's own
     * weights). The mixers and the FFNs read the normed input (act) and write the branch (y). */
    if (s.n_gdp) {
        m.gdp_wire.h = m.act;
        m.gdp_wire.out = m.y;
        const bool gdp_o_i8 = m.gdp_out_i8 && m.gdp_out_g8 > 0 &&
                              (m.gdp_cfg.z_dim() % m.gdp_out_g8) == 0;
        RAD_ARCH_TRY(GdpQ::buffers(b, nm, g, m.gdp_cfg, &m.gdp_wire, gdp_o_i8, m.gdp_out_g8));
    }
    if (need_sdsa) {
        m.sdsa_wire.in = m.act;
        m.sdsa_wire.out = m.y;
        RAD_ARCH_TRY(Sdsa::declare_wire(b, nm, g, &m.sdsa_wire, s.idx_heads));
    }
    if (s.n_dense) {
        m.dense_wire.in = m.ffn_act;
        m.dense_wire.out = m.y;
        RAD_ARCH_TRY(NemoChonkDense::declare_wire(b, nm, g, m.moe_shape, &m.dense_wire, m.dff_g8,
                                                  m.need_dense_ff_x));
    }
    if (need_moe) {
        m.mtp_same_wire =
            m.want_mtp && s.n_moe > 0 && m.ffn_in_g8 == m.trunk_g8 &&
            NemoChonkMoe::local_experts(m.moe_shape, m.moe_cfg) ==
                NemoChonkMoe::local_experts(m.mtp_moe_shape, m.mtp_moe_cfg);
        if (s.n_moe) {
            m.moe_wire.shortcut = m.route;
            m.moe_wire.in = m.ffn_act;
            m.moe_wire.out = m.y;
            RAD_ARCH_TRY(NemoChonkMoe::declare_wire(b, nm, g, m.moe_shape, m.moe_cfg, &m.moe_wire,
                                                    m.need_moe_eff_x, m.fc2_g8, m.sff_g8,
                                                    m.need_moe_mx_act, m.need_shared_ff_x,
                                                    /*with_expert_wire=*/false));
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
                const auto ewit = m.moe_exp_wires.find(m.mtp_local_eff_w);
                if (ewit == m.moe_exp_wires.end()) return RAD_E_INVAL;
                m.mtp_moe_wire.moe.egu = ewit->second.egu;
                m.mtp_moe_wire.moe.eff = ewit->second.eff;
                if (!m.mtp_shortcut_moe) m.mtp_moe_wire.shortcut = m.act;
            } else {
                m.mtp_moe_wire.shortcut = m.mtp_shortcut_moe ? m.route : m.act;
                m.mtp_moe_wire.in = m.act;
                m.mtp_moe_wire.out = m.y;
                RAD_ARCH_TRY(NemoChonkMoe::declare_wire(b, m.mtp.nm, g, m.mtp_moe_shape,
                                                        m.mtp_moe_cfg, &m.mtp_moe_wire,
                                                        m.need_moe_eff_x, m.fc2_g8, m.sff_g8,
                                                        m.need_moe_mx_act, m.need_shared_ff_x));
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

/* The MTP head (rad_block_ml5_mtp.h) around its SDSA and shortcut-MoE layer at index n_sub: the
 * same blocks as the trunk's, over the same scratch, binding the same core and index cache groups
 * at its own layer, its weights under `mtp_layers.0` and its declared names under the `mtp` scope.
 * Declared after the trunk's head, in the order draft_pass issues it. */
static int declare_mtp(RadBuilder* b, Model& m, const RadBuildCtx* ctx) {
    auto& g = m.g;
    const int l = (int)m.s.n_sub;
    Ml5Mtp::Wire w;
    w.images = m.vision.on;
    w.coupled = ctx->draft_coupling != 0;
    w.shortcut_moe = m.mtp_shortcut_moe;
    w.draft_vocab_parts = m.draft_vocab_parts;
    w.final_hidden = m.final_hidden;
    w.logits = m.logits;
    w.branch = m.y;
    w.sout = m.mtp_moe_wire.sout;
    w.token = m.token;
    w.head = m.head;
    w.lm_ckpt = m.nm.ckpt("output.weight");
    w.head_dtype = weight_codes_dtype(b, m.nm.f("output.weight"), RAD_BF16);
    w.act = m.act;
    w.route = m.mtp_shortcut_moe ? m.route : m.act;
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
    sc.prune_history = g.max_seqs > 1;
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
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    const int world = ctx->world_size ? ctx->world_size : 1;
    auto& slot = ctx->shape_probe ? probe_model : models[rad_build_slot(ctx)];
    slot = std::make_unique<Model>();
    auto& m = *slot;
    auto& g = m.g;
    auto& s = m.s;
    m.nm = Names(ctx->scope);
    auto& nm = m.nm;
    RAD_ARCH_TRY(read_shape(meta, s));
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
    m.want_mtp = rad_ctx_draft_head(ctx) != 0;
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
    /* geom_from checked the SDSA core's heads (n_head / world, the one KV head replicated). */

    if (ctx->kv_dtype && ctx->kv_dtype != RAD_BF16 && ctx->kv_dtype != RAD_F8E4M3) {
        fprintf(stderr, "radiance: nemochonk_ktq: --kv-cache-dtype %s; the sparse-MQA cache holds "
                        "bf16 or fp8\n",
                rad_dtype_name(ctx->kv_dtype));
        return RAD_E_UNSUPPORTED;
    }
    m.gdp_cfg = s.gdp;
    m.gdp_cfg.n_head = s.gdp.n_head_all / world;
    m.moe_shape = s.moe;
    m.sdsa_cfg.fp8_kv = (ctx->kv_dtype == RAD_F8E4M3) || Sdsa::fp8_kv_default(g);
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
    m.layers.resize(s.blocks.size());
    for (size_t k = 0; k < s.blocks.size(); ++k) m.layers[k].bl = s.blocks[k];
    if (s.n_moe || m.want_mtp) {
        const char* exp_split_opt =
            rad_param_gets(meta->options, meta->n_options, "expert-split", nullptr);
        const bool opt_width = exp_split_opt && !std::strcmp(exp_split_opt, "width");
        const bool opt_experts = exp_split_opt && !std::strcmp(exp_split_opt, "experts");
        const bool has_uneven = ctx->expert_split && *ctx->expert_split;
        const bool want_ws = !has_uneven && (opt_width || (!opt_experts && NemoChonkMoe::want_width_split()));
        const bool want_mtp_ws =
            !has_uneven && (opt_width || (!opt_experts && NemoChonkMoe::want_mtp_width_split()));
        bool can_ws = world > 1 && !has_uneven && (s.moe.experts % 2) == 0;
        int64_t bad_width = 0;
        int bad_layer = -1;
        if (can_ws) {
            for (const Layer& lay : m.layers) {
                if (lay.bl.ffn != 'E') continue;
                const int64_t lw = s.moe_ff_at(lay.bl.ffn_at);
                if (lw % ((int64_t)world * 128) != 0) {
                    can_ws = false;
                    bad_width = lw;
                    bad_layer = lay.bl.ffn_at;
                    break;
                }
            }
            if (can_ws && m.want_mtp && want_mtp_ws) {
                const int ml = (int)s.n_sub;
                const int64_t mw = s.moe_ff_at(ml);
                if (mw % ((int64_t)world * 128) != 0) {
                    can_ws = false;
                    bad_width = mw;
                    bad_layer = ml;
                }
            }
        }
        if (opt_width && !can_ws && world > 1) {
            fprintf(stderr, "radiance: mistrallarge5: -o expert-split=width cannot split %lld-wide "
                            "experts (layer %d) across %d ranks under this configuration\n",
                    (long long)(bad_layer >= 0 ? bad_width : s.moe.expert_ff), bad_layer, world);
            return RAD_E_UNSUPPORTED;
        }
        const bool use_ws = want_ws && can_ws;
        const bool use_mtp_ws = want_mtp_ws && can_ws;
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
    /* The routed and shared updates are summed in the wide write (sec.4.5), not in the MoE. */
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
    RAD_ARCH_TRY(buffers(b, m));
    if (s.n_gdp) RAD_ARCH_TRY(declare_gdp_groups(b, m));

    /* Register token embedding (vocab-split with exact reduce) and untied output head. */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("tok_embeddings.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("output.weight")));
    m.token = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, { g.n_vocab, g.n_embd },
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.head = decl_w(b, nm.f("output.weight"),
                    weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                    { g.n_vocab, g.n_embd }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    if (!m.token || !m.head) return RAD_E_INVAL;
    m.embed = rw(b,
                 RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                   RAD_INT("vocab_offset", g.vocab_off)),
                        RAD_WEIGHTS(m.token)),
                 {}, { m.embd });
    /* Images: the tower's rows replace their [IMG] placeholders' embeddings before the exact
     * reduce (rank 0 carries them, the others zeros, as nemotronh's MediaRows). Its weight groups
     * follow the sublayers' and the MTP layer's: layer group n_sub belongs to the MTP head
     * (mtp_layers.0, declared at layer index n_sub), so the tower starts at n_sub + 1 whether or
     * not the deployment speculates, as hyv4flash puts its ViT after the draft layers. */
    RAD_ARCH_TRY(m.vision.declare(b, meta, ctx, nm, g.n_embd, (int)s.n_sub + kMtpLayers));
    if (m.vision.on) RAD_ARCH_TRY(m.inject.declare(b, g.max_tok, g.n_embd, m.embd));
    m.embed_ar = reduce(b, g, m.embd, true);
    if (!m.embed || (g.world > 1 && !m.embed_ar)) return RAD_E_INVAL;
    RAD_ARCH_TRY(m.enter.declare(b, g, s.wr, m.embd, m.S));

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
    const bool lane1_win = g.world > 1 && s.n_moe > 0 && NemoChonkMoe::want_prefill_overlap();
    if (lane1_win) RAD_ARCH_TRY(rad_lane1_window_begin(b));
    bool l1_uses_rd = false, l1_uses_ffn_x = false, l1_uses_ffn_q8 = false;
    bool l1_uses_ln_x = false, l1_uses_ln_q8 = false, l1_uses_ln_fp8 = false;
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
                    NemoChonkRelu2Mlp::can_shard_tp(g, m.moe_shape.shared_ff, m.sff_g8);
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
                                           lane1_win && bl.ffn == 'E'));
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
            const LinearQ& ffn_up = (bl.ffn == '-') ? lay.dense.mlp.up : lay.moe.shared.up;
            const bool ffn_reads_x = ffn_up.bf16 || ffn_up.ggml != nullptr || ffn_up.row_i8 ||
                                     ffn_up.w4 || (ffn_up.i8 && ffn_up.op_q != 0);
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
                                           ffn_fuse_ar, ffn_nr_p, ffn_reduce_u2));
        if (lay.ffn_write.fused_read_rows() > 0) {
            if (k + 1 < m.layers.size())
                m.layers[k + 1].mix_read_fused_rows = lay.ffn_write.fused_read_rows();
            else
                m.readout_fused_rows = lay.ffn_write.fused_read_rows();
        }
    }
    if (lane1_win) RAD_ARCH_TRY(rad_lane1_window_end(b));
    if (m.dual_lane) {
        /* Mark only buffers genuinely touched concurrently by lane 1 (mix_write/ffn_read in
         * Overlap #1 and lat AR/norm in Overlap #2) to trim prefill-overlap decode tax. */
        rad_buf cbufs[32];
        size_t ncb = 0;
        if (s.n_gdp) {
            /* Overlap #0: what fc1 and the router read and write. */
            const MoeQKTQ::Wire& mw = m.moe_wire.moe;
            for (const rad_buf rb : { m.route.x, m.route.q8, m.route.s8, m.moe_wire.lat.q,
                                      m.moe_wire.lat.s, mw.logits, mw.ids, mw.ew, mw.eoff,
                                      mw.sorted, mw.inv })
                if (rb) cbufs[ncb++] = rb;
        }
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
        for (size_t ci = 0; ci < ncb; ++ci) {
            const rad_buf cb = cbufs[ci];
            if (!cb) continue;
            bool dup = false;
            for (size_t cj = 0; cj < ci; ++cj)
                if (cbufs[cj] == cb) { dup = true; break; }
            if (!dup) RAD_ARCH_TRY(rad_buf_concurrent(b, cb));
        }
    }

    /* Chain next-layer expert prefetch across routed trunk layers (active only when experts
     * live in a pinned host pool; no-op when all experts sit in VRAM). */
    {
        MoeQKTQ* prev = nullptr;
        for (Layer& lay : m.layers) {
            if (lay.bl.ffn != 'E') continue;
            if (prev) prev->xp_next = &lay.moe.moe;
            prev = &lay.moe.moe;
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
    m.head_op = rw(b,
                   RAD_OP(b, "logits_gemm",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                     RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", g.n_embd),
                                     RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(m.head)),
                   { m.logit_input }, { m.logits });
    if (!m.gather || !m.head_op) return RAD_E_INVAL;
    if (m.want_mtp) RAD_ARCH_TRY(declare_mtp(b, m, ctx));
    char mtp_tag[64] = "";
    if (m.have_mtp && m.mtp.q2) {
        if (m.mtp.shortlist_rows > 0)
            std::snprintf(mtp_tag, sizeof mtp_tag, " (u2-short%lld%s)",
                          (long long)m.mtp.shortlist_rows,
                          m.mtp.dhead.op_drerank ? "+rerank" : "");
        else
            std::snprintf(mtp_tag, sizeof mtp_tag, " (u2%s)",
                          m.mtp.dhead.op_drerank ? "+rerank" : "");
    }
    rad_note(b,
             "NemoChonk (nemochonk_ktq): TP%d, dim=%lld, %zu blocks over %lld sublayers: %d GDP (lb=%g), %d "
             "SDSA (idx_h=%lld), %d dense FFN, %d shortcut MoE (bias=%s, pass_rows=%lld, %s ff=%lld, "
             "pruned=%zu, exp_wires=%zu, prefill_overlap=%s); %lld-stream wide residual; "
             "%s trunk (sff_g8=%lld); MTP %s%s%s; Pixtral %s",
             world, (long long)s.n_embd, s.blocks.size(), (long long)s.n_sub, s.n_gdp,
             s.gdp.decay_lower_bound, s.n_sdsa, (long long)s.idx_heads, s.n_dense, s.n_moe,
             s.moe.router_bias_logit ? "logit" : "score",
             (long long)NemoChonkMoe::pass_rows(g, m.moe_cfg),
             NemoChonkMoe::local_expert_ff(s.moe, m.moe_cfg) < s.moe.expert_ff ? "width-split" : "ep",
             (long long)NemoChonkMoe::local_expert_ff(s.moe, m.moe_cfg),
             s.expert_ff_by_layer.size(), m.moe_exp_wires.size(),
             m.dual_lane ? "on" : "off",
             (long long)s.wr.streams, g.w_bf16 ? "bf16" : "int8", (long long)m.sff_g8,
             m.have_mtp ? "enabled" : "disabled",
             m.have_mtp ? (m.mtp_shortcut_moe ? " [shortcut MoE]" : " [sequential MoE]") : "",
             mtp_tag, m.vision.on ? "on" : "off");
    return RAD_OK;
}

/* One draft pass (RadBatch::draft_pass): a history pass (< 0) over every row of the trunk step,
 * its MoE and head at the proposal rows, or round r > 1 at one row a sequence. */
static void draft_pass(RadCtx* c, Model& m, const RadBatch* batch) {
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
    if (batch->draft_pass < 0) {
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
    m.mtp_moe.step_rows(c, Ml5Mtp::head_rows(batch));
    m.mtp.step_head(c, batch);
}

/* Issues a layer's routing on lane 1 (GdpQ::step's `beside`); `routed` says it did. */
struct RouteAhead {
    const Layer* l;
    const RadBatch* batch;
    bool routed;
    static void issue(RadCtx* c, void* arg) {
        auto* self = static_cast<RouteAhead*>(arg);
        if (rad_lane_join(c, 0, 1) == RAD_OK && rad_lane(c, 1) == RAD_OK) {
            self->l->moe.step_route(c, self->batch);
            self->routed = true;
        }
        rad_lane(c, 0);
    }
};

static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = *models[rad_slot(c)];
    const int64_t T = batch->n_tok, E = m.g.n_embd;
    if (batch->enc) {
        if (!m.vision.on) {
            rad_step_fail(c, "mistrallarge5: an encoder pass, and no vision tower is declared");
            return;
        }
        m.vision.step(c, batch);
        return;
    }
    if (batch->draft_pass) {
        draft_pass(c, m, batch);
        return;
    }
    if (!m.inject.ok(batch, T)) {
        rad_step_fail(c, "mistrallarge5: image rows need a declared vision tower and row data");
        return;
    }
    RAD_ISSUE_N(c, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token),
                brows(m.embd, T));
    m.inject.step(c, batch, T, E);
    if (m.embed_ar) RAD_ISSUE_N(c, m.embed_ar, T * E, brows(m.embd, T), RAD_NONE);
    m.enter.step(c, m.embd, m.S, T);
    for (const Layer& l : m.layers) {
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
        /* Overlap #0 (dual-lane prefill, GDP mixer): the routed arm's fc1 + router on lane 1 beside
         * the mixer's gdp_chunk. Both read the block input; the scan fills a fraction of the card. */
        RouteAhead ra{ &l, batch, false };
        const bool route_ahead = m.dual_lane && l.bl.ffn == 'E' && T > 64 && l.moe.can_overlap() &&
                                 !l.moe.takes_pack_ar3840(T) && l.moe.can_route_ahead(T);
        if (l.bl.mixer == 'M') l.gdp.step(c, batch, route_ahead ? &RouteAhead::issue : nullptr, &ra);
        else                   l.sdsa.step(c, batch);
        if (ra.routed) rad_lane_join(c, 1, 0);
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
            l.moe.step_pre_ar(c, batch);
            if (!l.moe.takes_pack_ar3840(T)) {
                l.mix_write.step(c, T);
                if (T > l.ffn_read_fused_rows) l.ffn_read.step(c, T);
            }
            l.moe.step_post_ar(c, batch);
            l.ffn_write.step(c, T);
            continue;
        }
        l.mix_write.step(c, T);
        if (!l.bl.ffn) continue;
        if (T > l.ffn_read_fused_rows) l.ffn_read.step(c, T);
        l.dense.step(c, batch);
        l.ffn_write.step(c, T);
    }
    if (T > m.readout_fused_rows) m.readout.step(c, T);
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.gather, batch->n_out, brows(m.final_hidden, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.logit_input, batch->n_out));
        RAD_ISSUE_N(c, m.head_op, batch->n_out, brows(m.logit_input, batch->n_out), RAD_W(m.head),
                    brows(m.logits, batch->n_out));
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
    if (rad_meta_geti(meta, "mtp.n_layers", 0) == 1) {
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
static const RadOptionSpec kNemoExpertSplitOpt = {
    "expert-split", RAD_OPT_ENUM, "auto", kNemoExpertSplit, 3,
    "TP expert sharding: auto uses RADIANCE_NEMO_WIDTH_SPLIT (default experts), "
    "experts keeps whole experts per rank, width slices every expert across ranks"
};
static const RadOptionSpec kNemoMtpKvFp8Opt = {
    "mtp-kv-fp8", RAD_OPT_BOOL, "false", nullptr, 0,
    "share the trunk FP8 SDSA core KV cache with the MTP head even when mtp.dsa.fp8_kv_cache=0 "
    "(trades potential MTP acceptance for extra FP8 KV capacity, zero output quality impact)"
};
extern "C" int rad_plugin_option_count(void) {
    return 2;
}
extern "C" const RadOptionSpec* rad_plugin_option_at(int i) {
    if (i == 0) return &kNemoExpertSplitOpt;
    if (i == 1) return &kNemoMtpKvFp8Opt;
    return nullptr;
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
