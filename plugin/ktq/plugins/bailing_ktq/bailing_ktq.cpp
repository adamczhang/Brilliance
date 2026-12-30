// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance arch/bailing_hybrid and kernels/libr4d (v2.9.0), modified for KTQ.
/* bailing_ktq.cpp -- Ling-3.0 / LingSante (bailing_hybrid) KTQ architecture plugin.
 *
 * Implements Plugin ABI 53 for ("bailinghybrid", "ktq") and legacy ("bailinghybrid", "exl3"):
 *   - 42-layer hybrid trunk: 35 Kimi Delta Attention (KDA) layers and 7 dense MLA layers
 *     (groups of 6 by default). Layers 0..dense_layers-1 run dense SwiGLU MLP (MlpKTQ).
 *     Routed layers dense_layers..n_layer-1 run MoeQKTQ (KTQ routed experts with GlmRouter
 *     group-limited sigmoid routing and BF16, KTQ, or rotated int8 shared expert, width-sharded
 *     when ff_exp divides 128 * world and expert-parallel otherwise).
 *   - KDA supports 3-way attn_qkvfg (5 * W, single suh), 2-way stacked attn_fg (2 * W,
 *     suh + suh.1) plus attn_qkv, and unfused attn_qkv / attn_forget / attn_gate (all sharing
 *     the AQ site), feeding KdaStateKtq zero-copy via bcol column views, plus BF16 b_proj.
 *   - MLA runs one KTQ q_proj (or q_a_proj + q_b_proj when q_lora > 0) into {T, heads, 192},
 *     feeding mla_project zero-copy via bcol for nope and strided cast into contiguous q_rope,
 *     with KTQ dense (o_proj) and BF16 kv_a_proj_with_mqa / kv_b_proj / g_proj. Stock
 *     absorbed MLA declares unconditionally; dual-view decompressed prefill ops declare and
 *     wire when a loaded kernel library provides and resolves them.
 *   - Serial MTP draft head (BailingMtpKtq) at layer n_layer when num_nextn_predict_layers == 1.
 *   - Vision tower (LingSante-3.1-air-VL / Ling-3.2-air): BailingVisionTower serves the BF16
 *     qwen3_moe_vit blocks plus linear_proj.{0,2} when vision_config.disable_merger_proj is true
 *     (or stock VisionTower when disable_merger_proj is false and out_hidden_size == hidden_size),
 *     and falls back cleanly to text-only serving when vision weights are absent.
 *     MLA RoPE uses 1-D gptj positions (exact for text; Bailing 3-D video_rope uses contiguous
 *     mrope_section [8, 12, 12] with interleaved gptj pairs, whereas stock v2.13.0 imrope_gptj
 *     interleaves sections and requires s0 >= s1, s2).
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include <arch/rad_arch.h>
#include <arch/rad_block_hc.h>
#include <arch/rad_block_vit.h>
#include "ktq_dense_op.h"
#include "ktq_fuse.h"
#include "rad_block_mlp_ktq.h"
#include "rad_block_moe_q_ktq.h"
#include "rad_block_bailing_mtp_ktq.h"
#include "rad_block_bailing_vit.h"
#include "rad_abi_layout.h"

namespace bailing_ktq {

using namespace rad::arch;
using namespace rad::ktq;

constexpr int64_t kPrefetchBytes       = (int64_t)12 << 20;
constexpr int64_t kPrefetchStepRows    = 32;
constexpr int64_t kKdaOutPrefetchBytes = (int64_t)8 << 20;
constexpr int64_t kKdaOutPrefetchSeqs  = 4;

struct Shape {
    int64_t n_embd = 0, n_layer = 0, heads = 0, head_dim = 0, nope = 0, rope = 0, v_dim = 0,
            latent = 0, experts = 0, top_k = 0, groups = 0, topk_groups = 0, ff_exp = 0,
            ff_shared = 0, ff_dense = 0, dense_layers = 0, group_size = 0, conv = 0, q_lora = 0;
    double lower = -5, route_scale = 1;
    std::vector<double> lim_exp, lim_shared;
};

static int64_t cfg(const RadModelMeta* m, const char* key, int64_t fallback) {
    return meta_text_geti(m, key, fallback);
}

static std::vector<double> cfg_list(const RadModelMeta* m, const char* key) {
    std::vector<double> v;
    for_each_token(meta_text_gets(m, key, ""), [&](const char* t, size_t) {
        v.push_back(std::strtod(t, nullptr));
        return true;
    });
    return v;
}

static double limit_at(const std::vector<double>& v, int64_t l) {
    return l < (int64_t)v.size() && v[(size_t)l] > 0 ? v[(size_t)l] : 0;
}

static bool is_mla(const Shape& s, int64_t l) {
    return (l + 1) % s.group_size == 0 || l >= s.n_layer / s.group_size * s.group_size;
}

static void slice_of(int64_t blocks, int world, int rank, int first, int64_t* lo, int64_t* hi) {
    const int p = ((rank - first) % world + world) % world;
    const int64_t base = blocks / world, extra = blocks % world;
    *lo = p * base + std::min<int64_t>(p, extra);
    *hi = *lo + base + (p < extra ? 1 : 0);
}

static int read_shape(const RadModelMeta* meta, Shape& s) {
    s.n_embd       = meta->n_embd;
    s.n_layer      = meta->n_layers;
    s.heads        = cfg(meta, "num_attention_heads", 0);
    s.head_dim     = cfg(meta, "head_dim", 0);
    s.nope         = cfg(meta, "qk_nope_head_dim", 0);
    s.rope         = cfg(meta, "qk_rope_head_dim", 0);
    s.v_dim        = cfg(meta, "v_head_dim", 0);
    s.latent       = cfg(meta, "kv_lora_rank", 0);
    s.experts      = cfg(meta, "num_experts", 0);
    s.top_k        = cfg(meta, "num_experts_per_tok", 0);
    s.groups       = cfg(meta, "n_group", 1);
    s.topk_groups  = cfg(meta, "topk_group", s.groups);
    s.ff_exp       = cfg(meta, "moe_intermediate_size", 0);
    /* LingSante-3.1-air-VL omits num_shared_experts and rope_interleave from text_config; both
     * default to 1 / true in BailingMoeV3Config. Explicit 0 / false is still refused below. */
    const int64_t sh_inter = cfg(meta, "moe_shared_expert_intermediate_size", 0);
    const int64_t n_shared = cfg(meta, "num_shared_experts", sh_inter > 0 ? 1 : 0);
    s.ff_shared    = sh_inter * n_shared;
    s.ff_dense     = cfg(meta, "intermediate_size", 0);
    s.dense_layers = cfg(meta, "first_k_dense_replace", 0);
    s.group_size   = cfg(meta, "layer_group_size", 0);
    s.conv         = cfg(meta, "short_conv_kernel_size", 0);
    s.q_lora       = cfg(meta, "q_lora_rank", 0);
    s.lower        = meta_text_getf(meta, "kda_lower_bound", 0.0);
    s.route_scale  = meta_text_getf(meta, "routed_scaling_factor", 0.0);
    s.lim_exp      = cfg_list(meta, "expert_swiglu_limit_list");
    s.lim_shared   = cfg_list(meta, "share_expert_swiglu_limit_list");
    const struct {
        const char* what;
        bool ok;
    } need[] = {
        { "a positive layer count and head count", s.n_layer > 0 && s.heads > 0 },
        { "head_dim 128 (KDA)", s.head_dim == 128 },
        { "valid dense layer count and intermediate_size",
          s.dense_layers >= 0 && s.dense_layers <= s.n_layer &&
          (s.dense_layers == 0 || s.ff_dense > 0) },
        { "qk_nope_head_dim == v_head_dim (mla_project's head)", s.nope > 0 && s.nope == s.v_dim },
        { "an even qk_rope_head_dim", s.rope > 0 && !(s.rope & 1) },
        { "an even kv_lora_rank + qk_rope_head_dim", s.latent > 0 && !((s.latent + s.rope) & 1) },
        { "q_lora_rank null, or 256 for the tiny family's query LoRA",
          s.q_lora == 0 || s.q_lora == 256 },
        { "no_kda_lora", meta_text_getb(meta, "no_kda_lora", false) },
        { "kda_safe_gate", meta_text_getb(meta, "kda_safe_gate", true) },
        { "a negative kda_lower_bound", s.lower < 0 && std::isfinite(s.lower) },
        { "rope_interleave", meta_text_getb(meta, "rope_interleave", true) },
        { "head-wise gated attention",
          !std::strcmp(meta_text_gets(meta, "gated_attention_proj_granularity_type", ""),
                       "head_wise") },
        { "sigmoid scoring",
          !std::strcmp(meta_text_gets(meta, "score_function",
                                      meta_text_gets(meta, "scoring_func", "")),
                       "sigmoid") },
        { "one shared expert with positive width", n_shared == 1 && sh_inter > 0 },
        { "a layer group", s.group_size > 1 },
        { "a 4-tap short convolution", s.conv == 4 },
        { "experts, top-k and groups",
          s.experts > 0 && s.top_k > 0 && s.groups >= 1 && s.experts % s.groups == 0 &&
          s.topk_groups >= 1 && s.topk_groups <= s.groups },
        { "a positive routed_scaling_factor", s.route_scale > 0 },
        { "no rope scaling", !meta_text_gets(meta, "rope_scaling.type", nullptr) &&
                             !meta_text_gets(meta, "rope_scaling.rope_type", nullptr) },
    };
    for (const auto& n : need)
        if (!n.ok) {
            fprintf(stderr, "radiance: bailing_ktq: this plugin serves %s, and the checkpoint "
                            "differs\n", n.what);
            return RAD_E_UNSUPPORTED;
        }
    return RAD_OK;
}

static int check_not_ktqi(RadBuilder* b, const char* name) {
    RadEncoding enc{};
    if (rad_weight_encoding(b, name, &enc, nullptr, nullptr) == RAD_OK &&
        ktqi_encoding_is(&enc)) {
        fprintf(stderr, "radiance: bailing_ktq: '%s' must remain BF16/F32 (unaligned or MLA "
                        "state projection), not KTQ\n", name);
        return RAD_E_DTYPE;
    }
    return RAD_OK;
}

/* ============================== KDA block (KTQ) ============================== */

/* KDA recurrent core over already-projected inputs, vendored from SDK KdaState so fused
 * qkvfg [T, 5*W] and fg [T, 2*W] buffers feed ple_conv, kda_update, and gdn_gated_rmsnorm
 * zero-copy via bcol when col != 0 or stride != width, and brows otherwise. */
struct KdaStateKtq {
    struct Config {
        int64_t heads = 16, dim = 128, width = 4;
        double lower = -5;
        uint32_t state_dtype = RAD_F32;
    };
    struct Src {
        const char *q_conv = nullptr, *k_conv = nullptr, *v_conv = nullptr, *alog = nullptr,
                   *bias = nullptr, *norm = nullptr;
    };
    struct Wire {
        rad_buf qkv = 0, conv = 0, a = 0, beta = 0, gate = 0, out = 0;
        int64_t qkv_col = 0, qkv_stride = 0;
        int64_t a_col = 0, a_stride = 0;
        int64_t gate_col = 0, gate_stride = 0;
    };

    Geom g{};
    Config c{};
    Wire w{};
    int layer = 0;
    rad_kvgroup state = 0, history = 0;
    rad_weight taps = 0, alog = 0, bias = 0, norm = 0;
    rad_op op_conv = 0, op_verify = 0, op_prefill = 0, op_norm = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup st, rad_kvgroup cv,
                const Config& cfg, const Wire& wire, const Src& src) {
        g = geom;
        c = cfg;
        w = wire;
        layer = l;
        state = st;
        history = cv;
        if (!b || !st || !cv || c.heads < 1 || c.dim != 128 || c.width != 4 || g.max_spec > 31 ||
            !std::isfinite(c.lower) || c.lower >= 0 || !w.qkv || !w.conv || !w.a || !w.beta ||
            !w.gate || !w.out || w.qkv == w.conv || w.qkv_col < 0 || w.a_col < 0 ||
            w.gate_col < 0 || !src.q_conv || !src.k_conv || !src.v_conv || !src.alog ||
            !src.bias || !src.norm)
            return RAD_E_INVAL;
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, st));
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, cv));
        const int64_t width = c.heads * c.dim;
        const char *tn = nm.f("blk.%d.ssm_conv.weight", l), *an = nm.f("blk.%d.ssm_a", l),
                   *bn = nm.f("blk.%d.ssm_dt_bias", l), *nn = nm.f("blk.%d.ssm_norm.weight", l);
        RAD_ARCH_TRY(map_concat(b, tn, { src.q_conv, src.k_conv, src.v_conv }));
        RAD_ARCH_TRY(map_copy(b, an, src.alog));
        RAD_ARCH_TRY(map_copy(b, bn, src.bias));
        RAD_ARCH_TRY(map_copy(b, nn, src.norm));
        taps = decl_w(b, tn, RAD_BF16, { 3 * width, c.width }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                      grp_layer(l), 0, { width, width, width });
        alog =
            decl_w(b, an, RAD_F32, { c.heads }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp_layer(l));
        bias = decl_w(b, bn, RAD_F32, { width }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp_layer(l));
        norm =
            decl_w(b, nn, RAD_F32, { c.dim }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        if (!taps || !alog || !bias || !norm) return RAD_E_INVAL;
        op_conv = rw(b,
                     RAD_OP(b, "ple_conv",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", 3 * width),
                                       RAD_INT("width", c.width), RAD_INT("dilation", 1),
                                       RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(taps)),
                     { w.qkv }, { w.conv });
        for (int verify = 0; verify < 2; ++verify) {
            const RadParam ps[] = {
                RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", c.heads),
                RAD_INT("head_k", c.dim), RAD_INT("head_v", c.dim),
                RAD_F64("lower_bound", c.lower),
                RAD_F64("scale", 1.0 / std::sqrt((double)c.dim)),
                RAD_F64("l2_eps", 1e-6), RAD_STR("mode", verify ? "verify" : "prefill"),
                RAD_STR("dtype", "bf16"),
                RAD_STR("state_form", g.max_spec > 0 ? "anchor" : "per_candidate"),
                RAD_INT("state_fp16", 1),
            };
            const rad_weight ws[] = { alog, bias };
            const int np = c.state_dtype == RAD_F16 ? 11 : 10;
            const rad_op op = rw(b, rad_decl_op(b, "kda_update", ps, np, ws, 2),
                                 { w.conv, w.a, w.beta }, { w.out });
            if (verify)
                op_verify = op;
            else
                op_prefill = op;
        }
        op_norm = rw(b,
                     RAD_OP(b, "gdn_gated_rmsnorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("channels", c.dim),
                                       RAD_F64("eps", g.eps), RAD_STR("act", "sigmoid")),
                            RAD_WEIGHTS(norm)),
                     { w.out, w.gate }, { w.out });
        return op_conv && op_verify && op_prefill && op_norm ? RAD_OK : RAD_E_INVAL;
    }

    void step(RadCtx* ctx, const RadBatch* batch) const {
        const auto *st = kv_batch(batch, state), *cv = kv_batch(batch, history);
        if (!st || !cv || !st->state_index || !cv->state_index) {
            rad_step_fail(ctx, "KDA requires recurrent and convolution state indices");
            return;
        }
        const int64_t T = batch->n_tok, S = batch->n_seq, width = c.heads * c.dim;
        const int64_t pitch = st->state_index_pitch > 0 ? st->state_index_pitch : 1;
        auto view = [](rad_buf buf, int64_t col, int64_t w, int64_t stride, int64_t rows) {
            return (col == 0 && (stride <= 0 || stride == w)) ? brows(buf, rows)
                                                               : bcol(buf, col, w, rows);
        };
        int64_t D = 0, DT = 0;
        batch_split(batch, &D, &DT);
        for (int verify = 1; verify >= 0; --verify) {
            const int64_t seq0 = verify ? 0 : D, seqs = verify ? D : S - D, rows = verify ? DT : T;
            if (!seqs) continue;
            const int64_t ck = batch->ckpt_cut;
            if (!verify && D == 0 && seqs == 1 && ck > 0 && ck < T && batch->ckpt_cu) {
                for (int64_t p = 0; p < 2; ++p) {
                    const int64_t n = p == 0 ? ck : T - ck;
                    const RadOperand cu = praw(batch->ckpt_cu + p, RAD_I32, 2);
                    const RadOperand init =
                        praw(p == 0 ? batch->ctx_lens : batch->positions + ck, RAD_I32, 1);
                    RAD_ISSUE_N(ctx, op_conv, n,
                                view(w.qkv, w.qkv_col, 3 * width, w.qkv_stride, T), RAD_W(taps),
                                kv_cache(history, layer), cu, RAD_NONE,
                                praw(cv->state_index, RAD_I32, 1), init, RAD_NONE,
                                brows(w.conv, T));
                    RAD_ISSUE_N(ctx, op_prefill, n, bcol(w.conv, 0, width, T),
                                bcol(w.conv, width, width, T), bcol(w.conv, 2 * width, width, T),
                                view(w.a, w.a_col, width, w.a_stride, T), brows(w.beta, T),
                                RAD_W(alog), RAD_W(bias), kv_cache(state, layer),
                                praw2(st->state_index, RAD_I32, 1, pitch), cu, RAD_NONE,
                                init, brows(w.out, T));
                    if (p == 0) {
                        rad_ckpt_snap(ctx, state, layer);
                        rad_ckpt_snap(ctx, history, layer);
                    }
                }
                continue;
            }
            const RadOperand cu = praw(batch->cu_seqlens + seq0, RAD_I32, seqs + 1);
            const RadOperand init = praw(batch->ctx_lens + seq0, RAD_I32, seqs);
            const RadOperand accepted =
                verify ? praw(batch->num_accepted, RAD_I32, seqs) : RAD_NONE;
            RAD_ISSUE_N(ctx, op_conv, rows,
                        view(w.qkv, w.qkv_col, 3 * width, w.qkv_stride, rows), RAD_W(taps),
                        kv_cache(history, layer), cu, RAD_NONE,
                        praw(cv->state_index + seq0, RAD_I32, seqs), init, accepted,
                        brows(w.conv, rows));
            RAD_ISSUE_N(ctx, verify ? op_verify : op_prefill, rows, bcol(w.conv, 0, width, rows),
                        bcol(w.conv, width, width, rows), bcol(w.conv, 2 * width, width, rows),
                        view(w.a, w.a_col, width, w.a_stride, rows), brows(w.beta, rows),
                        RAD_W(alog), RAD_W(bias), kv_cache(state, layer),
                        praw2(st->state_index + seq0 * pitch, RAD_I32, seqs, pitch), cu, accepted,
                        init, brows(w.out, rows));
        }
        RAD_ISSUE_N(ctx, op_norm, T, brows(w.out, T),
                    view(w.gate, w.gate_col, width, w.gate_stride, T), RAD_W(norm),
                    brows(w.out, T));
    }
};

struct LingKdaKtq {
    enum class Mode { Unfused, Fg, QkvFg };

    struct Wire {
        rad_buf x = 0;      /* [max_tok, n_embd] */
        rad_buf h = 0;      /* [max_tok, n_embd] normed input, then o_proj output */
        rad_buf qkvfg = 0;  /* [max_tok, 5 * width] when Mode::QkvFg */
        rad_buf fg = 0;     /* [max_tok, 2 * width] when Mode::Fg */
        KdaStateKtq::Wire core{};
        KtqAqBuf* aq = nullptr;
        KtqNtPrepBuf* nt_prep = nullptr;
    };

    Geom g{};
    Shape s{};
    Wire w{};
    int64_t width = 0;
    Mode mode = Mode::Unfused;
    bool qkvfg_mapped = false, fg_mapped = false;
    KdaStateKtq core{};
    rad_weight w_norm = 0, w_beta = 0;
    KtqDenseWeight wt_qkvfg{}, wt_qkv{}, wt_fg{}, wt_forget{}, wt_gate{}, wt_output{};
    KtqAq aq_in{};
    KtqNtPrep prep_in{};
    KtqI8In i8_in{}, i8_out{};
    rad_op op_norm = 0, op_addnorm = 0, op_arn = 0, op_arn_embed = 0, op_add = 0, op_ar = 0,
           op_pf = 0, op_pf_out = 0;
    rad_weight pf_w = 0;
    int64_t pf_out_rows = 0, pf_out_seqs = 0;
    rad_op op_qkvfg = 0, op_qkv = 0, op_fg = 0, op_forget = 0, op_gate = 0, op_beta = 0,
           op_output = 0;
    bool ar_out = false;

    bool arn_at(int64_t T) const {
        return op_arn && ar_wire_is_exact(g, T) &&
               !(aq_in.xb_at(T) || (aq_in.op && T >= aq_in.min_rows));
    }
    bool arn_embed_at(int64_t T) const {
        return op_arn_embed && ar_wire_is_exact(g, T) &&
               !(aq_in.xb_at(T) || (aq_in.op && T >= aq_in.min_rows));
    }

    bool is_ktq_in() const {
        return mode == Mode::QkvFg ? wt_qkvfg.is_ktq : wt_qkv.is_ktq;
    }
    rad_weight pf_weight() const {
        return mode == Mode::QkvFg ? wt_qkvfg.pf_weight() : wt_qkv.pf_weight();
    }
    int64_t pf_bytes(int64_t max_bytes) const {
        return mode == Mode::QkvFg ? wt_qkvfg.pf_bytes(max_bytes) : wt_qkv.pf_bytes(max_bytes);
    }

    int64_t pf_out_bytes() const {
        if (g.n_embd <= 0 || width <= 0) return 0;
        const int64_t raw = wt_output.is_ktq
            ? (g.n_embd / 16) * ktqi_row_words(width, wt_output.bits) * 4
            : g.n_embd * width * 2;
        return std::min<int64_t>(kKdaOutPrefetchBytes, raw);
    }

    int declare(RadBuilder* b, Names& nm, const Geom& geom, const Shape& sh, int l,
                const Wire& wire, const char* layer_pre, const char* attn_pre,
                rad_kvgroup state, rad_kvgroup history, bool want_arn = false,
                bool want_arn_embed = false, uint32_t state_dtype = RAD_F32) {
        g = geom;
        s = sh;
        w = wire;
        const int64_t heads = s.heads / g.world;
        width = heads * s.head_dim;
        const auto grp = grp_layer(l);

        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l),
                              nm.ckpt("%s.input_layernorm.weight", layer_pre)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_beta.weight", l),
                              nm.ckpt("%s.b_proj.weight", attn_pre)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_output.weight", l),
                              nm.ckpt("%s.o_proj.weight", attn_pre)));

        w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_F32, { g.n_embd },
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        if (!w_norm) return RAD_E_INVAL;

        if (mode == Mode::QkvFg) {
            if (!qkvfg_mapped) {
                RAD_ARCH_TRY(map_concat(b, nm.f("blk.%d.attn_qkvfg.weight", l),
                                        { nm.ckpt("%s.q_proj.weight", attn_pre),
                                          nm.ckpt("%s.k_proj.weight", attn_pre),
                                          nm.ckpt("%s.v_proj.weight", attn_pre),
                                          nm.ckpt("%s.f_proj.weight", attn_pre),
                                          nm.ckpt("%s.g_proj.weight", attn_pre) }));
                qkvfg_mapped = true;
            }
            const int64_t qkvfg_parts[5] = { width, width, width, width, width };
            RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_qkvfg.weight", l), 5 * width,
                                          g.n_embd, RAD_SHARD_ROW, grp, 5, qkvfg_parts, &wt_qkvfg,
                                          g.world));
            if (wt_qkvfg.w_suh1) return RAD_E_FORMAT;
            RAD_ARCH_TRY(ktq_act_same("kda qkvfg", l, { &wt_qkvfg }));
            w.core.qkv = w.core.a = w.core.gate = w.qkvfg;
            w.core.qkv_col = 0;
            w.core.qkv_stride = 5 * width;
            w.core.a_col = 3 * width;
            w.core.a_stride = 5 * width;
            w.core.gate_col = 4 * width;
            w.core.gate_stride = 5 * width;
        } else if (mode == Mode::Fg) {
            RAD_ARCH_TRY(map_concat(b, nm.f("blk.%d.attn_qkv.weight", l),
                                    { nm.ckpt("%s.q_proj.weight", attn_pre),
                                      nm.ckpt("%s.k_proj.weight", attn_pre),
                                      nm.ckpt("%s.v_proj.weight", attn_pre) }));
            if (!fg_mapped) {
                RAD_ARCH_TRY(map_concat(b, nm.f("blk.%d.attn_fg.weight", l),
                                        { nm.ckpt("%s.f_proj.weight", attn_pre),
                                          nm.ckpt("%s.g_proj.weight", attn_pre) }));
                fg_mapped = true;
            }
            const int64_t qkv_parts[3] = { width, width, width };
            const int64_t fg_parts[2] = { width, width };
            RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_qkv.weight", l), 3 * width,
                                          g.n_embd, RAD_SHARD_ROW, grp, 3, qkv_parts, &wt_qkv,
                                          g.world));
            if (wt_qkv.w_suh1) return RAD_E_FORMAT;
            RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_fg.weight", l), 2 * width, g.n_embd,
                                          RAD_SHARD_ROW, grp, 2, fg_parts, &wt_fg, g.world));
            RAD_ARCH_TRY(ktq_act_same("kda qkv / fg", l, { &wt_qkv, &wt_fg }));
            w.core.qkv_col = 0;
            w.core.qkv_stride = 3 * width;
            w.core.a = w.core.gate = w.fg;
            w.core.a_col = 0;
            w.core.a_stride = 2 * width;
            w.core.gate_col = width;
            w.core.gate_stride = 2 * width;
        } else {
            RAD_ARCH_TRY(map_concat(b, nm.f("blk.%d.attn_qkv.weight", l),
                                    { nm.ckpt("%s.q_proj.weight", attn_pre),
                                      nm.ckpt("%s.k_proj.weight", attn_pre),
                                      nm.ckpt("%s.v_proj.weight", attn_pre) }));
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_forget.weight", l),
                                  nm.ckpt("%s.f_proj.weight", attn_pre)));
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_gate.weight", l),
                                  nm.ckpt("%s.g_proj.weight", attn_pre)));
            /* Fused q|k|v trellis sharded in three equal parts so each rank owns [Q_r | K_r | V_r]. */
            const int64_t qkv_parts[3] = { width, width, width };
            RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_qkv.weight", l), 3 * width,
                                          g.n_embd, RAD_SHARD_ROW, grp, 3, qkv_parts, &wt_qkv,
                                          g.world));
            RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_forget.weight", l), width, g.n_embd,
                                          RAD_SHARD_ROW, grp, 0, nullptr, &wt_forget, g.world));
            RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_gate.weight", l), width, g.n_embd,
                                          RAD_SHARD_ROW, grp, 0, nullptr, &wt_gate, g.world));
            if (wt_qkv.w_suh1 || wt_forget.w_suh1 || wt_gate.w_suh1) return RAD_E_FORMAT;
            RAD_ARCH_TRY(ktq_act_same("kda qkv / f / g", l, { &wt_qkv, &wt_forget, &wt_gate }));
            w.core.qkv_col = 0;
            w.core.qkv_stride = 3 * width;
            w.core.a_col = 0;
            w.core.a_stride = width;
            w.core.gate_col = 0;
            w.core.gate_stride = width;
        }
        RAD_ARCH_TRY(check_not_ktqi(b, nm.f("blk.%d.attn_beta.weight", l)));
        w_beta = decl_w(b, nm.f("blk.%d.attn_beta.weight", l), RAD_BF16, { heads, g.n_embd },
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
        if (!w_beta) return RAD_E_INVAL;

        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_output.weight", l), g.n_embd, width,
                                      RAD_SHARD_COL, grp, 0, nullptr, &wt_output, g.world));

        op_norm = rw(b,
                     RAD_OP(b, "rmsnorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                       RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_WEIGHTS(w_norm)),
                     { w.x }, { w.h });
        op_addnorm = decl_addnorm(b, g, g.wadd, w_norm, w.x, w.h);

        /* Declare TP2 exact-wire ar_rmsnorm alongside AQ/NtPrep so step() keeps exact-wire
         * ar_rmsnorm precedence over form="f16" at M = 2..16. */
        if (want_arn) op_arn = decl_ar_rmsnorm(b, g, w_norm, w.h, w.x, w.h);
        if (want_arn_embed) op_arn_embed = decl_ar_rmsnorm(b, g, w_norm, w.x, 0, w.h);
        const bool keep_exact_arn = (op_arn != 0 || op_arn_embed != 0) && g.world == 2 && g.wire_exact;
        const char* saved_f16 = w.aq ? w.aq->name_f16 : nullptr;
        const bool saved_f16w = w.aq ? w.aq->allow_f16_weights : false;
        if (keep_exact_arn && w.aq) w.aq->name_f16 = nullptr;

        /* Pack KDA input projections into one AQ/NtPrep site and also write w.h for BF16 b_proj. */
        if (mode == Mode::QkvFg) {
            if (!keep_exact_arn && w.aq && ktq_act_is_twopass_prefill_str(wt_qkvfg.act))
                w.aq->allow_f16_weights = true;
            RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd,
                                       g.act_dtype, { &wt_qkvfg }, w.aq, w.x, 0, w_norm, w.h));
        } else if (mode == Mode::Fg) {
            RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd,
                                       g.act_dtype, { &wt_qkv, &wt_fg }, w.aq, w.x, 0, w_norm,
                                       w.h));
        } else {
            RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd,
                                       g.act_dtype, { &wt_qkv, &wt_forget, &wt_gate }, w.aq, w.x,
                                       0, w_norm, w.h));
        }
        if (w.aq) {
            w.aq->name_f16 = saved_f16;
            w.aq->allow_f16_weights = saved_f16w;
        }
        if (ktq_fuse_on(KTQ_FUSE_ADDNORM)) aq_in.declare_res(b, w.h);

        if (mode == Mode::QkvFg) {
            RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.kda_in", l), g.max_tok, g.n_embd, w.h,
                                       { &wt_qkvfg }));
            op_qkvfg = decl_ktq_proj(b, g.max_tok, 5 * width, g.n_embd, g.dtype, wt_qkvfg, w.h,
                                      w.qkvfg, &aq_in, 0);
        } else if (mode == Mode::Fg) {
            if (w.nt_prep) {
                RAD_ARCH_TRY(prep_in.declare(b, g.max_tok, g.n_embd, g.act_dtype,
                                             { &wt_qkv, &wt_fg }, w.nt_prep, w.x,
                                             aq_in.op ? &aq_in : nullptr, "rmsnorm", g.eps, g.wadd,
                                             0, w_norm, w.h));
                if (ktq_fuse_on(KTQ_FUSE_ADDNORM)) prep_in.declare_res(b, w.h);
                prep_in.declare_plain(b, w.h);
            }
            const KtqNtPrep* prepi = prep_in.op ? &prep_in : nullptr;
            RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.kda_in", l), g.max_tok, g.n_embd, w.h,
                                       { &wt_qkv, &wt_fg }));
            op_qkv = decl_ktq_proj(b, g.max_tok, 3 * width, g.n_embd, g.dtype, wt_qkv, w.h,
                                    w.core.qkv, &aq_in,
                                    KtqAq::plane_of({ &wt_qkv, &wt_fg }, &wt_qkv), prepi);
            op_fg = decl_ktq_proj(b, g.max_tok, 2 * width, g.n_embd, g.dtype, wt_fg, w.h, w.fg,
                                   &aq_in, KtqAq::plane_of({ &wt_qkv, &wt_fg }, &wt_fg), prepi);
        } else {
            if (w.nt_prep) {
                RAD_ARCH_TRY(prep_in.declare(b, g.max_tok, g.n_embd, g.act_dtype,
                                             { &wt_qkv, &wt_forget, &wt_gate }, w.nt_prep, w.x,
                                             aq_in.op ? &aq_in : nullptr, "rmsnorm", g.eps, g.wadd,
                                             0, w_norm, w.h));
                if (ktq_fuse_on(KTQ_FUSE_ADDNORM)) prep_in.declare_res(b, w.h);
                prep_in.declare_plain(b, w.h);
            }
            const KtqNtPrep* prepi = prep_in.op ? &prep_in : nullptr;
            RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.kda_in", l), g.max_tok, g.n_embd, w.h,
                                       { &wt_qkv, &wt_forget, &wt_gate }));
            op_qkv = decl_ktq_proj(b, g.max_tok, 3 * width, g.n_embd, g.dtype, wt_qkv, w.h,
                                    w.core.qkv, &aq_in,
                                    KtqAq::plane_of({ &wt_qkv, &wt_forget, &wt_gate }, &wt_qkv),
                                    prepi);
            op_forget = decl_ktq_proj(b, g.max_tok, width, g.n_embd, g.dtype, wt_forget, w.h,
                                       w.core.a, &aq_in,
                                       KtqAq::plane_of({ &wt_qkv, &wt_forget, &wt_gate },
                                                        &wt_forget),
                                       prepi);
            op_gate = decl_ktq_proj(b, g.max_tok, width, g.n_embd, g.dtype, wt_gate, w.h,
                                     w.core.gate, &aq_in,
                                     KtqAq::plane_of({ &wt_qkv, &wt_forget, &wt_gate }, &wt_gate),
                                     prepi);
        }
        op_beta = rw(b,
                     RAD_OP(b, "gemm_nt",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", heads),
                                       RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                            RAD_WEIGHTS(w_beta)),
                     { w.h }, { w.core.beta });

        KdaStateKtq::Config kc;
        kc.heads = heads;
        kc.dim = s.head_dim;
        kc.width = s.conv;
        kc.lower = s.lower;
        kc.state_dtype = state_dtype;
        KdaStateKtq::Src ks{ nm.ckpt("%s.q_conv1d.weight", attn_pre),
                              nm.ckpt("%s.k_conv1d.weight", attn_pre),
                              nm.ckpt("%s.v_conv1d.weight", attn_pre),
                              nm.ckpt("%s.A_log", attn_pre),
                              nm.ckpt("%s.dt_bias", attn_pre),
                              nm.ckpt("%s.o_norm.weight", attn_pre) };
        RAD_ARCH_TRY(core.declare(b, nm, g, l, state, history, kc, w.core, ks));

        RAD_ARCH_TRY(i8_out.declare(b, nm.f("blk.%d.kda_out_in", l), g.max_tok, width, w.core.out,
                                    { &wt_output }));
        op_output = decl_ktq_proj(b, g.max_tok, g.n_embd, width, g.dtype, wt_output, w.core.out,
                                   w.h);
        if (g.world > 1) op_ar = decl_all_reduce(b, g, w.h);
        op_add = rw(b,
                    RAD_OP(b, "add",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                      RAD_STR("dtype", g.dtype)),
                           RAD_NOWEIGHTS),
                    { w.x, w.h }, { w.x });

        const bool kda_ops_ok = mode == Mode::QkvFg
                                    ? (op_qkvfg != 0)
                                    : mode == Mode::Fg ? (op_qkv != 0 && op_fg != 0)
                                                       : (op_qkv != 0 && op_forget != 0 && op_gate != 0);
        if (!op_norm || !kda_ops_ok || !op_beta || !op_output || !op_add ||
            (g.world > 1 && !op_ar))
            return RAD_E_INVAL;
        return RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch, bool pend = false, bool defer = false,
              bool pend_ar = false, bool skip_ar = false, bool embed_ar = false) const {
        const int64_t T = batch->n_tok;
        const KtqAq* aqi = nullptr;
        const KtqNtPrep* prepi = nullptr;
        if (embed_ar) {
            RAD_ISSUE_N(c, op_arn_embed, T, brows(w.x, T), RAD_NONE, RAD_W(w_norm), brows(w.h, T));
            prepi = prep_in.issue_plain(c, T);
        } else if (pend && pend_ar && arn_at(T)) {
            RAD_ISSUE_N(c, op_arn, T, brows(w.h, T), brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
            prepi = prep_in.issue_plain(c, T);
        } else {
            aqi = issue_in_norm_prep(c, T, pend, op_add, op_addnorm, op_norm, aq_in, prep_in,
                                     w.x, w.h, w_norm, &prepi);
        }
        i8_in.issue(c, T);
        if (mode == Mode::QkvFg) {
            issue_ktq_proj(c, op_qkvfg, T, wt_qkvfg, w.h, w.qkvfg, aqi);
        } else if (mode == Mode::Fg) {
            issue_ktq_proj(c, op_qkv, T, wt_qkv, w.h, w.core.qkv, aqi, prepi);
            issue_ktq_proj(c, op_fg, T, wt_fg, w.h, w.fg, aqi, prepi);
        } else {
            issue_ktq_proj(c, op_qkv, T, wt_qkv, w.h, w.core.qkv, aqi, prepi);
            issue_ktq_proj(c, op_forget, T, wt_forget, w.h, w.core.a, aqi, prepi);
            issue_ktq_proj(c, op_gate, T, wt_gate, w.h, w.core.gate, aqi, prepi);
        }
        RAD_ISSUE_N(c, op_beta, T, brows(w.h, T), RAD_W(w_beta), brows(w.core.beta, T));
        if (op_pf_out && T <= pf_out_rows) {
            int64_t D = 0, DT = 0;
            batch_split(batch, &D, &DT);
            const int64_t P = batch->n_seq - D;
            if (D > 0 && D <= pf_out_seqs && P == 0)
                prefetch_beside(c, op_pf_out, wt_output.pf_weight(), 1);
        }
        core.step(c, batch);
        i8_out.issue(c, T);
        issue_ktq_proj(c, op_output, T, wt_output, w.core.out, w.h);
        const bool ar_folded = skip_ar || (ar_out && ar_wire_is_exact(g, T));
        if (!ar_folded) {
            const int64_t pf_h =
                (batch->phase == RAD_PHASE_DECODE && batch->n_tok <= kPrefetchStepRows)
                    ? 1
                    : INT64_MAX;
            prefetch_beside(c, op_pf, pf_w, pf_h);
        }
        if (op_ar && !ar_folded) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
        if (!defer && !ar_folded) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h, T), brows(w.x, T));
    }
};

/* ============================== MLA block (KTQ) ============================== */

struct LingMlaKtq {
    struct Wire {
        rad_buf x = 0;        /* [max_tok, n_embd] */
        rad_buf h = 0;        /* [max_tok, n_embd] normed input, then dense output */
        rad_buf qa = 0;       /* [max_tok, q_lora] */
        rad_buf q_full = 0;   /* [max_tok, heads, nope + rope] */
        rad_buf q_rope = 0;   /* [max_tok, heads * rope] */
        rad_buf q_nope = 0;   /* [max_tok, heads * nope] (decompressed prefill only) */
        rad_buf row = 0;      /* [max_tok, latent + rope] */
        rad_buf q_lat = 0;    /* [max_tok, heads * latent] */
        rad_buf gate = 0;     /* [max_tok, heads] */
        rad_buf attn = 0;     /* [max_tok, heads * latent] */
        rad_buf value = 0;    /* [max_tok, heads * v_dim] */
        KtqAqBuf* aq = nullptr;
        /* Decompressed prefill scratch (allocated per layer only when ops resolve). */
        rad_buf q_padded = 0, scratch = 0, mla_pages = 0, mla_pages_wide = 0, mla_run = 0,
                mla_blk = 0, mla_extent = 0;
        rad_buf mla_out = 0;  /* [max_tok, heads, 256] combine output before gate+slice */
    };

    static constexpr int64_t kBlock = 16;
    static constexpr int64_t kScratchRows = 8192;
    static constexpr int64_t kScratchRowsWide = 4096;
    static constexpr int64_t kMaxPrefillSeq = 4;
    static constexpr int64_t kMaxPrefillSeqWide = 8;

    Geom g{};
    Shape s{};
    Wire w{};
    int layer = 0;
    int64_t heads = 0, qw = 0, cw = 0, block = 0, slots = 0, scratch_rows = 0;
    int64_t slots_wide = 0, scratch_rows_wide = 0;
    rad_kvgroup kv = 0;
    bool prefill_decomp = false, prefill_decomp_wide = false;

    rad_weight w_norm = 0, qa_gain = 0, kv_gain = 0, w_kv_a = 0, kv_b = 0, w_g_proj = 0;
    KtqDenseWeight wt_q_a{}, wt_q{}, wt_output{};
    KtqAq aq_in{}, aq_qb{};
    KtqI8In i8_in{}, i8_qb{}, i8_out{};
    rad_op op_norm = 0, op_addnorm = 0, op_arn = 0, op_add = 0, op_ar = 0, op_pf = 0;
    rad_weight pf_w = 0;
    rad_op op_q_a = 0, op_qa_norm = 0, op_q = 0, op_q_rope_copy = 0, op_q_nope_copy = 0;
    rad_op op_kv_a = 0, op_g_proj = 0, op_kv_norm = 0, op_q_rope = 0, op_k_rope = 0, op_store = 0;
    rad_op op_absorb = 0, op_attn = 0, op_expand = 0, op_output = 0;
    rad_op op_q_pack = 0, op_expand_rows = 0, op_attn_partial_causal = 0,
           op_attn_partial_noncausal = 0, op_expand_paged = 0, op_partial_merge = 0,
           op_combine = 0, op_gate_slice = 0;
    rad_op op_expand_rows_wide = 0, op_attn_partial_causal_wide = 0,
           op_attn_partial_noncausal_wide = 0, op_expand_paged_wide = 0;
    mutable std::vector<int32_t> block_args;        /* persistent [offset, rows] pairs (8192 view) */
    mutable std::vector<int32_t> block_args_wide;   /* persistent [offset, rows] pairs (4096 view) */
    bool ar_out = false;

    bool arn_at(int64_t T) const {
        return op_arn && ar_wire_is_exact(g, T) &&
               !(aq_in.xb_at(T) || (aq_in.op && T >= aq_in.min_rows));
    }

    bool is_ktq_in() const {
        return s.q_lora ? wt_q_a.is_ktq : wt_q.is_ktq;
    }
    rad_weight pf_weight() const {
        return s.q_lora ? wt_q_a.pf_weight() : wt_q.pf_weight();
    }
    int64_t pf_bytes(int64_t max_bytes) const {
        return s.q_lora ? wt_q_a.pf_bytes(max_bytes) : wt_q.pf_bytes(max_bytes);
    }

    int declare(RadBuilder* b, Names& nm, const Geom& geom, const Shape& shape, int l,
                const Wire& wire, const char* layer_pre, const char* attn_pre, rad_kvgroup group,
                bool want_arn = false) {
        g = geom;
        s = shape;
        w = wire;
        layer = l;
        kv = group;
        heads = s.heads / g.world;
        qw = s.rope + s.nope;
        cw = s.latent + s.rope;
        const auto grp = grp_layer(l);
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, kv));

        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l),
                              nm.ckpt("%s.input_layernorm.weight", layer_pre)));
        w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_F32, { g.n_embd },
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        if (!w_norm) return RAD_E_INVAL;

        if (s.q_lora) {
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q_a.weight", l),
                                  nm.ckpt("%s.q_a_proj.weight", attn_pre)));
            RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_q_a.weight", l), s.q_lora, g.n_embd,
                                          RAD_SHARD_NONE, grp, 0, nullptr, &wt_q_a, g.world));
            const char* an = nm.f("blk.%d.attn_q_a_norm.weight", l);
            RAD_ARCH_TRY(map_copy(b, an, nm.ckpt("%s.q_a_layernorm.weight", attn_pre)));
            qa_gain = decl_w(b, an, RAD_F32, { s.q_lora }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
            if (!qa_gain) return RAD_E_INVAL;
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q_b.weight", l),
                                  nm.ckpt("%s.q_b_proj.weight", attn_pre)));
            RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_q_b.weight", l), heads * qw, s.q_lora,
                                          RAD_SHARD_ROW, grp, 0, nullptr, &wt_q, g.world));
        } else {
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q.weight", l),
                                  nm.ckpt("%s.q_proj.weight", attn_pre)));
            RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_q.weight", l), heads * qw, g.n_embd,
                                          RAD_SHARD_ROW, grp, 0, nullptr, &wt_q, g.world));
        }

        const char* kvan = nm.f("blk.%d.attn_kv_a.weight", l);
        RAD_ARCH_TRY(map_copy(b, kvan, nm.ckpt("%s.kv_a_proj_with_mqa.weight", attn_pre)));
        RAD_ARCH_TRY(check_not_ktqi(b, kvan));
        w_kv_a = decl_w(b, kvan, RAD_BF16, { cw, g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);

        const char* kn = nm.f("blk.%d.attn_kv_a_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, kn, nm.ckpt("%s.kv_a_layernorm.weight", attn_pre)));
        kv_gain = decl_w(b, kn, RAD_F32, { s.latent }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);

        const char* bn = nm.f("blk.%d.attn_kv_b.weight", l);
        RAD_ARCH_TRY(map_copy(b, bn, nm.ckpt("%s.kv_b_proj.weight", attn_pre)));
        RAD_ARCH_TRY(check_not_ktqi(b, bn));
        kv_b = decl_w(b, bn, RAD_BF16, { heads * (s.nope + s.v_dim), s.latent },
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);

        const char* gn = nm.f("blk.%d.attn_head_gate.weight", l);
        RAD_ARCH_TRY(map_copy(b, gn, nm.ckpt("%s.g_proj.weight", attn_pre)));
        RAD_ARCH_TRY(check_not_ktqi(b, gn));
        w_g_proj = decl_w(b, gn, RAD_BF16, { heads, g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                          grp);

        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_output.weight", l),
                              nm.ckpt("%s.dense.weight", attn_pre)));
        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_output.weight", l), g.n_embd,
                                      heads * s.v_dim, RAD_SHARD_COL, grp, 0, nullptr, &wt_output,
                                      g.world));
        if (!w_kv_a || !kv_gain || !kv_b || !w_g_proj) return RAD_E_INVAL;

        op_norm = rw(b,
                     RAD_OP(b, "rmsnorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                       RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_WEIGHTS(w_norm)),
                     { w.x }, { w.h });
        op_addnorm = decl_addnorm(b, g, g.wadd, w_norm, w.x, w.h);

        const KtqDenseWeight& wt_in = s.q_lora ? wt_q_a : wt_q;
        if (want_arn) op_arn = decl_ar_rmsnorm(b, g, w_norm, w.h, w.x, w.h);
        const bool keep_exact_arn = op_arn != 0 && g.world == 2 && g.wire_exact;
        const char* saved_f16 = w.aq ? w.aq->name_f16 : nullptr;
        const bool saved_f16w = w.aq ? w.aq->allow_f16_weights : false;
        if (keep_exact_arn && w.aq) w.aq->name_f16 = nullptr;
        else if (!keep_exact_arn && w.aq && ktq_act_is_twopass_prefill_str(wt_in.act))
            w.aq->allow_f16_weights = true;
        RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd, g.act_dtype,
                                   { &wt_in }, w.aq, w.x, 0, w_norm, w.h));
        if (w.aq) {
            w.aq->name_f16 = saved_f16;
            w.aq->allow_f16_weights = saved_f16w;
        }
        if (ktq_fuse_on(KTQ_FUSE_ADDNORM)) aq_in.declare_res(b, w.h);

        if (s.q_lora) {
            RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.mla_in", l), g.max_tok, g.n_embd, w.h,
                                       { &wt_q_a }));
            op_q_a = decl_ktq_proj(b, g.max_tok, s.q_lora, g.n_embd, g.dtype, wt_q_a, w.h, w.qa,
                                    &aq_in, 0);
            op_qa_norm = rw(b,
                            RAD_OP(b, "rmsnorm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", s.q_lora),
                                              RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                              RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(qa_gain)),
                            { w.qa }, { w.qa });
            if (w.aq) {
                const bool prev_qb_f16w = w.aq->allow_f16_weights;
                w.aq->allow_f16_weights = true;
                const int rc_qb = aq_qb.declare(b, g.max_tok, s.q_lora, "rmsnorm", g.eps, g.wadd,
                                                g.act_dtype, { &wt_q }, w.aq, w.qa, 0, qa_gain, 0);
                w.aq->allow_f16_weights = prev_qb_f16w;
                RAD_ARCH_TRY(rc_qb);
            } else {
                RAD_ARCH_TRY(aq_qb.declare(b, g.max_tok, s.q_lora, "rmsnorm", g.eps, g.wadd,
                                           g.act_dtype, { &wt_q }, w.aq, w.qa, 0, qa_gain, 0));
            }
            RAD_ARCH_TRY(i8_qb.declare(b, nm.f("blk.%d.mla_qb_in", l), g.max_tok, s.q_lora, w.qa,
                                       { &wt_q }));
            op_q = decl_ktq_proj(b, g.max_tok, heads * qw, s.q_lora, g.dtype, wt_q, w.qa,
                                  w.q_full, &aq_qb, 0);
            if (!op_q_a || !op_qa_norm) return RAD_E_INVAL;
        } else {
            RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.mla_in", l), g.max_tok, g.n_embd, w.h,
                                       { &wt_q }));
            op_q = decl_ktq_proj(b, g.max_tok, heads * qw, g.n_embd, g.dtype, wt_q, w.h,
                                  w.q_full, &aq_in, 0);
        }

        op_q_rope_copy = rw(b,
                            RAD_OP(b, "cast",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * heads),
                                              RAD_INT("n", s.rope), RAD_STR("from", g.dtype),
                                              RAD_STR("to", g.dtype)),
                                   RAD_NOWEIGHTS),
                            { w.q_full }, { w.q_rope });
        op_kv_a = rw(b,
                     RAD_OP(b, "gemm_nt",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", cw),
                                       RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                            RAD_WEIGHTS(w_kv_a)),
                     { w.h }, { w.row });
        op_g_proj = rw(b,
                       RAD_OP(b, "gemm_nt",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", heads),
                                         RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                              RAD_WEIGHTS(w_g_proj)),
                       { w.h }, { w.gate });
        op_kv_norm = rw(b,
                        RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", s.latent),
                                          RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(kv_gain)),
                        { w.row }, { w.row });
        op_q_rope = rw(b, decl_rope(b, g, g.max_tok, s.rope, heads, 0, s.rope, "gptj"),
                       { w.q_rope }, { w.q_rope });
        op_k_rope = rw(b, decl_rope(b, g, g.max_tok, s.rope, 1, 0, s.rope, "gptj"),
                       { w.row }, { w.row });
        op_store = rw(b,
                      RAD_OP(b, "kv_store",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", cw / 2),
                                        RAD_INT("n_head_kv", 1), RAD_INT("block_size", kBlock),
                                        RAD_STR("kv_dtype", "bf16")),
                             RAD_NOWEIGHTS),
                      { w.row }, {});

        /* Stock absorbed MLA declared unconditionally. */
        op_absorb = rw(b,
                       RAD_OP(b, "mla_project",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", heads),
                                         RAD_INT("head_dim", s.nope), RAD_INT("latent_dim", s.latent),
                                         RAD_STR("mode", "absorb"), RAD_STR("dtype", g.dtype)),
                              RAD_WEIGHTS(kv_b)),
                       { w.q_full }, { w.q_lat });
        op_attn = rw(b,
                     RAD_OP(b, "mla_attn_paged",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", heads),
                                       RAD_INT("latent_dim", s.latent), RAD_INT("rope_dim", s.rope),
                                       RAD_INT("block_size", kBlock),
                                       RAD_F64("scale", 1.0 / std::sqrt((double)qw)),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_NOWEIGHTS),
                     { w.q_lat, w.q_rope, w.gate }, { w.attn });
        op_expand = rw(b,
                       RAD_OP(b, "mla_project",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", heads),
                                         RAD_INT("head_dim", s.v_dim), RAD_INT("latent_dim", s.latent),
                                         RAD_STR("mode", "expand"), RAD_STR("dtype", g.dtype)),
                              RAD_WEIGHTS(kv_b)),
                       { w.attn }, { w.value });

        block = rad_kv_block_size(b, kv);
        if (block != kBlock) {
            fprintf(stderr, "radiance: bailing_ktq: the latent cache's block is %lld tokens and "
                            "its ops are declared at %lld\n", (long long)block, (long long)kBlock);
            return RAD_E_INVAL;
        }

        /* Decompressed prefill ops: declared only when all 7 prefill ops and kernel limits match.
         * Over the same bounded 32768-row scratch buffer (536 MiB/rank on TP2, 268 MiB on TP4,
         * zero extra VRAM), declare both an 8192 x min(max_seqs, 4) view (taken at runtime when
         * S <= 4 so single-seq 32K prefill keeps full 8192-row blocks) and, when max_seqs > 4, a
         * 4096 x min(max_seqs, 8) view (taken at runtime when 5 <= S <= 8). */
        prefill_decomp = false;
        prefill_decomp_wide = false;
        scratch_rows = 0;
        scratch_rows_wide = 0;
        slots = 0;
        slots_wide = 0;
        const bool can_decomp =
            !std::strcmp(g.dtype, "bf16") && heads >= 1 && heads <= 64 && s.latent == 512 &&
            s.rope == 64 && s.nope == 128 && s.v_dim == 128 && block == kBlock &&
            g.max_seqs > 0 && g.max_tok > 0 &&
            rad_op_declared(b, "mla_q_pack") && rad_op_declared(b, "mla_expand_rows") &&
            rad_op_declared(b, "attn_partial") && rad_op_declared(b, "mla_expand_paged") &&
            rad_op_declared(b, "attn_partial_merge") && rad_op_declared(b, "attn_combine") &&
            rad_op_declared(b, "mla_gate_slice");
        if (can_decomp) {
            scratch_rows = kScratchRows;
            slots = std::min<int64_t>(g.max_seqs, kMaxPrefillSeq);
            const int64_t pages_slot = scratch_rows / kBlock;
            const int64_t decomp_tok = std::min<int64_t>(g.max_tok, scratch_rows);
            const int64_t worst_off =
                g.max_ctx > 0 ? ((g.max_ctx + scratch_rows - 1) / scratch_rows - 1) * scratch_rows : 0;
            const bool want_wide = g.max_seqs > kMaxPrefillSeq;
            const int64_t wide_rows = kScratchRowsWide;
            const int64_t wide_slots = std::min<int64_t>(g.max_seqs, kMaxPrefillSeqWide);
            const int64_t wide_pages_slot = wide_rows / kBlock;
            const int64_t worst_off_wide =
                g.max_ctx > 0 ? ((g.max_ctx + wide_rows - 1) / wide_rows - 1) * wide_rows : 0;

            /* Probe the chain in issue order; declare scratch buffers and liveness only if every
             * op resolves cleanly. The q chain is declared before the expand ops so buffer
             * liveness keeps mla_row disjoint from mla_q_nope and mla_q_padded, and any wide-slot
             * ops sit alongside their primary counterparts ahead of partial_merge / combine. */
            auto resolved = [&](rad_op h) { return h && rad_op_resolved(b, h); };
            op_q_nope_copy = RAD_OP(b, "cast",
                                    RAD_PARAMS(RAD_RANGE("M", 1, decomp_tok * heads),
                                               RAD_INT("n", s.nope), RAD_STR("from", g.dtype),
                                               RAD_STR("to", g.dtype)),
                                    RAD_NOWEIGHTS);
            if (resolved(op_q_nope_copy))
                op_q_pack = RAD_OP(b, "mla_q_pack",
                                   RAD_PARAMS(RAD_RANGE("M", 1, decomp_tok),
                                              RAD_INT("heads", heads),
                                              RAD_STR("dtype", "bf16")),
                                   RAD_NOWEIGHTS);
            if (resolved(op_q_pack)) {
                op_expand_rows = RAD_OP(b, "mla_expand_rows",
                                        RAD_PARAMS(RAD_RANGE("M", 1, scratch_rows),
                                                   RAD_INT("heads", heads),
                                                   RAD_INT("latent_dim", s.latent),
                                                   RAD_INT("rope_dim", s.rope),
                                                   RAD_INT("block_size", kBlock),
                                                   RAD_INT("n_seq", slots), RAD_INT("slots", slots),
                                                   RAD_STR("dtype", "bf16")),
                                        RAD_WEIGHTS(kv_b));
                if (want_wide && resolved(op_expand_rows))
                    op_expand_rows_wide = RAD_OP(b, "mla_expand_rows",
                                                 RAD_PARAMS(RAD_RANGE("M", 1, wide_rows),
                                                            RAD_INT("heads", heads),
                                                            RAD_INT("latent_dim", s.latent),
                                                            RAD_INT("rope_dim", s.rope),
                                                            RAD_INT("block_size", kBlock),
                                                            RAD_INT("n_seq", wide_slots),
                                                            RAD_INT("slots", wide_slots),
                                                            RAD_STR("dtype", "bf16")),
                                                 RAD_WEIGHTS(kv_b));
            }
            if (resolved(op_expand_rows)) {
                op_attn_partial_causal = RAD_OP(b, "attn_partial",
                                                RAD_PARAMS(RAD_RANGE("M", 1, scratch_rows),
                                                           RAD_INT("heads", heads),
                                                           RAD_INT("head_dim", 256),
                                                           RAD_INT("block_size", kBlock),
                                                           RAD_INT("n_seq", slots),
                                                           RAD_INT("causal", 1),
                                                           RAD_F64("scale", 1.0 / std::sqrt((double)qw)),
                                                           RAD_STR("dtype", "bf16")),
                                                RAD_NOWEIGHTS);
                if (want_wide && resolved(op_expand_rows_wide) && resolved(op_attn_partial_causal))
                    op_attn_partial_causal_wide = RAD_OP(b, "attn_partial",
                                                         RAD_PARAMS(RAD_RANGE("M", 1, wide_rows),
                                                                    RAD_INT("heads", heads),
                                                                    RAD_INT("head_dim", 256),
                                                                    RAD_INT("block_size", kBlock),
                                                                    RAD_INT("n_seq", wide_slots),
                                                                    RAD_INT("causal", 1),
                                                                    RAD_F64("scale", 1.0 / std::sqrt((double)qw)),
                                                                    RAD_STR("dtype", "bf16")),
                                                         RAD_NOWEIGHTS);
            }
            if (resolved(op_attn_partial_causal)) {
                op_expand_paged = RAD_OP(b, "mla_expand_paged",
                                         RAD_PARAMS(RAD_RANGE("M", 1, scratch_rows),
                                                    RAD_INT("heads", heads),
                                                    RAD_INT("latent_dim", s.latent),
                                                    RAD_INT("rope_dim", s.rope),
                                                    RAD_INT("block_size", kBlock),
                                                    RAD_INT("offset", worst_off),
                                                    RAD_INT("n_seq", slots),
                                                    RAD_INT("slots", slots),
                                                    RAD_STR("dtype", "bf16")),
                                         RAD_WEIGHTS(kv_b));
                if (want_wide && resolved(op_attn_partial_causal_wide) && resolved(op_expand_paged))
                    op_expand_paged_wide = RAD_OP(b, "mla_expand_paged",
                                                  RAD_PARAMS(RAD_RANGE("M", 1, wide_rows),
                                                             RAD_INT("heads", heads),
                                                             RAD_INT("latent_dim", s.latent),
                                                             RAD_INT("rope_dim", s.rope),
                                                             RAD_INT("block_size", kBlock),
                                                             RAD_INT("offset", worst_off_wide),
                                                             RAD_INT("n_seq", wide_slots),
                                                             RAD_INT("slots", wide_slots),
                                                             RAD_STR("dtype", "bf16")),
                                                  RAD_WEIGHTS(kv_b));
            }
            if (resolved(op_expand_paged)) {
                op_attn_partial_noncausal = RAD_OP(b, "attn_partial",
                                                   RAD_PARAMS(RAD_RANGE("M", 1, scratch_rows),
                                                              RAD_INT("heads", heads),
                                                              RAD_INT("head_dim", 256),
                                                              RAD_INT("block_size", kBlock),
                                                              RAD_INT("n_seq", slots),
                                                              RAD_INT("causal", 0),
                                                              RAD_F64("scale", 1.0 / std::sqrt((double)qw)),
                                                              RAD_STR("dtype", "bf16")),
                                                   RAD_NOWEIGHTS);
                if (want_wide && resolved(op_expand_paged_wide) && resolved(op_attn_partial_noncausal))
                    op_attn_partial_noncausal_wide = RAD_OP(b, "attn_partial",
                                                            RAD_PARAMS(RAD_RANGE("M", 1, wide_rows),
                                                                       RAD_INT("heads", heads),
                                                                       RAD_INT("head_dim", 256),
                                                                       RAD_INT("block_size", kBlock),
                                                                       RAD_INT("n_seq", wide_slots),
                                                                       RAD_INT("causal", 0),
                                                                       RAD_F64("scale", 1.0 / std::sqrt((double)qw)),
                                                                       RAD_STR("dtype", "bf16")),
                                                            RAD_NOWEIGHTS);
                if (resolved(op_attn_partial_noncausal))
                    op_partial_merge = RAD_OP(b, "attn_partial_merge",
                                              RAD_PARAMS(RAD_RANGE("M", 1, scratch_rows),
                                                         RAD_INT("heads", heads),
                                                         RAD_INT("head_dim", 256),
                                                         RAD_STR("dtype", "f32")),
                                              RAD_NOWEIGHTS);
                if (resolved(op_partial_merge))
                    op_combine = RAD_OP(b, "attn_combine",
                                        RAD_PARAMS(RAD_RANGE("M", 1, scratch_rows),
                                                   RAD_INT("heads", heads),
                                                   RAD_INT("head_dim", 256),
                                                   RAD_STR("dtype", "bf16")),
                                        RAD_NOWEIGHTS);
                if (resolved(op_combine))
                    op_gate_slice = RAD_OP(b, "mla_gate_slice",
                                           RAD_PARAMS(RAD_RANGE("M", 1, scratch_rows),
                                                      RAD_INT("heads", heads),
                                                      RAD_INT("in_dim", 256),
                                                      RAD_STR("dtype", "bf16")),
                                           RAD_NOWEIGHTS);
            }
            prefill_decomp =
                resolved(op_expand_rows) && resolved(op_expand_paged) &&
                resolved(op_q_nope_copy) && resolved(op_q_pack) &&
                resolved(op_attn_partial_causal) && resolved(op_attn_partial_noncausal) &&
                resolved(op_partial_merge) && resolved(op_combine) && resolved(op_gate_slice);
            prefill_decomp_wide = prefill_decomp && want_wide &&
                resolved(op_expand_rows_wide) && resolved(op_attn_partial_causal_wide) &&
                resolved(op_expand_paged_wide) && resolved(op_attn_partial_noncausal_wide);
            if (!prefill_decomp_wide) {
                op_expand_rows_wide = op_attn_partial_causal_wide =
                    op_expand_paged_wide = op_attn_partial_noncausal_wide = 0;
            }
            if (prefill_decomp) {
                if (prefill_decomp_wide) {
                    scratch_rows_wide = wide_rows;
                    slots_wide = wide_slots;
                }
                const int64_t scratch_pages = std::max<int64_t>(
                    slots * pages_slot, prefill_decomp_wide ? slots_wide * wide_pages_slot : 0);
                const int64_t ext_slots = std::max<int64_t>(slots, slots_wide);
                w.q_nope = decl_b(b, nm.f("blk.%d.mla_q_nope", l), RAD_BF16,
                                  { decomp_tok, heads * s.nope });
                w.q_padded = decl_b(b, nm.f("blk.%d.mla_q_padded", l), RAD_BF16,
                                    { decomp_tok, heads, 256 });
                w.scratch = decl_b(b, nm.f("blk.%d.mla_scratch", l), RAD_BF16,
                                   { scratch_pages, heads, kBlock, 512 });
                w.mla_pages = decl_b(b, nm.f("blk.%d.mla_pages", l), RAD_I32,
                                     { slots, slots * pages_slot });
                if (prefill_decomp_wide)
                    w.mla_pages_wide = decl_b(b, nm.f("blk.%d.mla_pages_wide", l), RAD_I32,
                                              { slots_wide, slots_wide * wide_pages_slot });
                w.mla_run = decl_b(b, nm.f("blk.%d.mla_run", l), RAD_F32,
                                   { decomp_tok, heads, 258 });
                w.mla_blk = decl_b(b, nm.f("blk.%d.mla_blk", l), RAD_F32,
                                   { decomp_tok, heads, 258 });
                w.mla_extent = decl_b(b, nm.f("blk.%d.mla_extent", l), RAD_I32, { ext_slots });
                w.mla_out = decl_b(b, nm.f("blk.%d.mla_out", l), RAD_BF16,
                                   { decomp_tok, heads, 256 });
                if (!w.q_nope || !w.q_padded || !w.scratch || !w.mla_pages ||
                    (prefill_decomp_wide && !w.mla_pages_wide) || !w.mla_run ||
                    !w.mla_blk || !w.mla_extent || !w.mla_out)
                    return RAD_E_INVAL;
                if (!rw(b, op_q_nope_copy, { w.q_full }, { w.q_nope }) ||
                    !rw(b, op_q_pack, { w.q_nope, w.q_rope }, { w.q_padded }) ||
                    !rw(b, op_expand_rows, { w.row }, { w.scratch, w.mla_pages }) ||
                    (prefill_decomp_wide &&
                     !rw(b, op_expand_rows_wide, { w.row }, { w.scratch, w.mla_pages_wide })) ||
                    !rw(b, op_attn_partial_causal, { w.q_padded, w.scratch, w.mla_pages },
                        { w.mla_run }) ||
                    (prefill_decomp_wide &&
                     !rw(b, op_attn_partial_causal_wide,
                         { w.q_padded, w.scratch, w.mla_pages_wide }, { w.mla_run })) ||
                    !rw(b, op_expand_paged, {}, { w.scratch, w.mla_extent }) ||
                    (prefill_decomp_wide &&
                     !rw(b, op_expand_paged_wide, {}, { w.scratch, w.mla_extent })) ||
                    !rw(b, op_attn_partial_noncausal,
                        { w.q_padded, w.scratch, w.mla_pages, w.mla_extent }, { w.mla_blk }) ||
                    (prefill_decomp_wide &&
                     !rw(b, op_attn_partial_noncausal_wide,
                         { w.q_padded, w.scratch, w.mla_pages_wide, w.mla_extent }, { w.mla_blk })) ||
                    !rw(b, op_partial_merge, { w.mla_run, w.mla_blk }, { w.mla_run }) ||
                    !rw(b, op_combine, { w.mla_run }, { w.mla_out }) ||
                    !rw(b, op_gate_slice, { w.mla_out, w.gate }, { w.value }))
                    return RAD_E_INVAL;
                const int64_t max_blks = std::max<int64_t>(1, (g.max_ctx + scratch_rows - 1) / scratch_rows);
                block_args.assign((size_t)(2 * max_blks), 0);
                for (int64_t i = 0; i < max_blks; ++i)
                    block_args[(size_t)(2 * i)] = (int32_t)(i * scratch_rows);
                if (prefill_decomp_wide) {
                    const int64_t max_blks_w =
                        std::max<int64_t>(1, (g.max_ctx + scratch_rows_wide - 1) / scratch_rows_wide);
                    block_args_wide.assign((size_t)(2 * max_blks_w), 0);
                    for (int64_t i = 0; i < max_blks_w; ++i)
                        block_args_wide[(size_t)(2 * i)] = (int32_t)(i * scratch_rows_wide);
                }
            } else {
                op_q_nope_copy = op_q_pack = op_expand_rows = op_attn_partial_causal =
                    op_attn_partial_noncausal = op_expand_paged = op_partial_merge =
                    op_combine = op_gate_slice = 0;
                slots = 0;
                scratch_rows = 0;
            }
        }

        RAD_ARCH_TRY(i8_out.declare(b, nm.f("blk.%d.mla_out_in", l), g.max_tok, heads * s.v_dim,
                                    w.value, { &wt_output }));
        op_output = decl_ktq_proj(b, g.max_tok, g.n_embd, heads * s.v_dim, g.dtype, wt_output,
                                   w.value, w.h);
        if (g.world > 1) op_ar = decl_all_reduce(b, g, w.h);
        op_add = rw(b,
                    RAD_OP(b, "add",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                      RAD_STR("dtype", g.dtype)),
                           RAD_NOWEIGHTS),
                    { w.x, w.h }, { w.x });

        if (!op_norm || !op_q || !op_q_rope_copy || !op_kv_a || !op_g_proj || !op_kv_norm ||
            !op_q_rope || !op_k_rope || !op_store || !op_absorb || !op_attn || !op_expand ||
            !op_output || !op_add || (g.world > 1 && !op_ar))
            return RAD_E_INVAL;
        return RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch, bool pend = false, bool defer = false,
              bool pend_ar = false, bool skip_ar = false, bool kv_only = false) const {
        const auto* kb = kv_batch(batch, kv);
        if (!kb || !kb->slot_mapping || !kb->block_table || !kb->seqused) {
            rad_step_fail(c, "bailing_ktq MLA requires the latent cache's slot mapping, block "
                             "table and sequence lengths");
            return;
        }
        const int64_t T = batch->n_tok, S = batch->n_seq;
        const RadOperand pos = praw(batch->positions, RAD_I32, T);
        if (kv_only) {
            /* Intermediate MTP history chunks (draft_pass < 0 && n_draft_out <= 0) return
             * immediately after d.attn.step(); only the latent KV cache write survives. */
            RAD_ISSUE_N(c, op_norm, T, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
            RAD_ISSUE_N(c, op_kv_a, T, brows(w.h, T), RAD_W(w_kv_a), brows(w.row, T));
            RAD_ISSUE_N(c, op_kv_norm, T, bcol(w.row, 0, s.latent, T), RAD_W(kv_gain),
                        bcol(w.row, 0, s.latent, T));
            RAD_ISSUE_N(c, op_k_rope, T, bcol(w.row, s.latent, s.rope, T), pos);
            RAD_ISSUE_N(c, op_store, T, bcol(w.row, 0, cw / 2, T), bcol(w.row, cw / 2, cw / 2, T),
                        praw(kb->slot_mapping, RAD_I32, T), kv_cache(kv, layer));
            return;
        }
        const KtqAq* aqi = nullptr;
        if (pend && pend_ar && arn_at(T)) {
            RAD_ISSUE_N(c, op_arn, T, brows(w.h, T), brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
        } else {
            aqi = issue_in_norm(c, T, pend, op_add, op_addnorm, op_norm, aq_in, w.x, w.h, w_norm);
        }
        i8_in.issue(c, T);
        if (s.q_lora) {
            issue_ktq_proj(c, op_q_a, T, wt_q_a, w.h, w.qa, aqi);
            const KtqAq* aqb = aq_qb.issue(c, T);
            if (!aqb) RAD_ISSUE_N(c, op_qa_norm, T, brows(w.qa, T), RAD_W(qa_gain), brows(w.qa, T));
            i8_qb.issue(c, T);
            issue_ktq_proj(c, op_q, T, wt_q, w.qa, w.q_full, aqb);
        } else {
            issue_ktq_proj(c, op_q, T, wt_q, w.h, w.q_full, aqi);
        }
        RAD_ISSUE_N(c, op_q_rope_copy, T * heads, bcol(w.q_full, s.nope, s.rope, T),
                    brows(w.q_rope, T));
        RAD_ISSUE_N(c, op_kv_a, T, brows(w.h, T), RAD_W(w_kv_a), brows(w.row, T));
        RAD_ISSUE_N(c, op_g_proj, T, brows(w.h, T), RAD_W(w_g_proj), brows(w.gate, T));
        RAD_ISSUE_N(c, op_kv_norm, T, bcol(w.row, 0, s.latent, T), RAD_W(kv_gain),
                    bcol(w.row, 0, s.latent, T));
        RAD_ISSUE_N(c, op_q_rope, T, brows(w.q_rope, T), pos);
        RAD_ISSUE_N(c, op_k_rope, T, bcol(w.row, s.latent, s.rope, T), pos);
        RAD_ISSUE_N(c, op_store, T, bcol(w.row, 0, cw / 2, T), bcol(w.row, cw / 2, cw / 2, T),
                    praw(kb->slot_mapping, RAD_I32, T), kv_cache(kv, layer));
        const int64_t cap = kb->block_table_pitch > 0 ? (int64_t)kb->block_table_pitch * block : 0;
        const int64_t hist = batch->max_ctx_len > 0 ? (int64_t)batch->max_ctx_len : 0;
        const bool can_run_decomp =
            prefill_decomp && batch->phase != RAD_PHASE_DECODE &&
            batch->n_spec == 0 && !batch->spec_parent && batch->q_lens && T >= 64 &&
            (batch->max_ctx_len <= 0 || (batch->ctx_lens && kb->block_table_pitch > 0 && hist <= cap));
        const bool use_wide = can_run_decomp && S > slots && prefill_decomp_wide && S <= slots_wide;
        const int64_t eff_rows = use_wide ? scratch_rows_wide : scratch_rows;
        const int64_t eff_slots = use_wide ? slots_wide : slots;
        auto& eff_bargs = use_wide ? block_args_wide : block_args;
        const int64_t max_hist = (int64_t)(eff_bargs.size() / 2) * eff_rows;
        if (can_run_decomp && eff_rows > 0 && S <= eff_slots && T <= eff_rows && hist <= max_hist) {
            const int64_t P = eff_slots * (eff_rows / kBlock);
            const rad_buf pages_buf = use_wide ? w.mla_pages_wide : w.mla_pages;
            const rad_op exp_rows_op = use_wide ? op_expand_rows_wide : op_expand_rows;
            const rad_op ap_causal_op =
                use_wide ? op_attn_partial_causal_wide : op_attn_partial_causal;
            const rad_op exp_paged_op = use_wide ? op_expand_paged_wide : op_expand_paged;
            const rad_op ap_nc_op =
                use_wide ? op_attn_partial_noncausal_wide : op_attn_partial_noncausal;
            RAD_ISSUE_N(c, op_q_nope_copy, T * heads, bcol(w.q_full, 0, s.nope, T),
                        brows(w.q_nope, T));
            RAD_ISSUE_N(c, op_q_pack, T, brows(w.q_nope, T), brows(w.q_rope, T),
                        brows(w.q_padded, T));
            RAD_ISSUE_N(c, exp_rows_op, T, bcol(w.row, 0, s.latent + s.rope, T), RAD_W(kv_b),
                        praw(batch->cu_seqlens, RAD_I32, S + 1), brows(w.scratch, P),
                        brows(pages_buf, S));
            RAD_ISSUE_N(c, ap_causal_op, T, brows(w.q_padded, T), brows(w.scratch, P),
                        brows(pages_buf, S), praw(batch->q_lens, RAD_I32, S),
                        praw(batch->cu_seqlens, RAD_I32, S + 1), brows(w.mla_run, T));
            const int64_t nblocks = (hist + eff_rows - 1) / eff_rows;
            for (int64_t blk = nblocks - 1; blk >= 0; --blk) {
                const int32_t block_off = eff_bargs[(size_t)(2 * blk)];
                const int64_t rows = std::min<int64_t>(eff_rows, hist - block_off);
                eff_bargs[(size_t)(2 * blk + 1)] = (int32_t)rows;
                RAD_ISSUE_N(c, exp_paged_op, rows, kv_cache(kv, layer),
                            praw2(kb->block_table, RAD_I32, S, kb->block_table_pitch),
                            praw(batch->ctx_lens, RAD_I32, S), RAD_W(kv_b),
                            brows(w.scratch, P), praw(&eff_bargs[(size_t)(2 * blk)], RAD_I32, 2),
                            brows(w.mla_extent, S));
                RAD_ISSUE_N(c, ap_nc_op, T, brows(w.q_padded, T),
                            brows(w.scratch, P), brows(pages_buf, S), brows(w.mla_extent, S),
                            praw(batch->cu_seqlens, RAD_I32, S + 1), brows(w.mla_blk, T));
                RAD_ISSUE_N(c, op_partial_merge, T, brows(w.mla_run, T), brows(w.mla_blk, T));
            }
            RAD_ISSUE_N(c, op_combine, T, brows(w.mla_run, T), brows(w.mla_out, T));
            RAD_ISSUE_N(c, op_gate_slice, T, brows(w.mla_out, T), brows(w.gate, T),
                        brows(w.value, T));
        } else {
            RAD_ISSUE_N(c, op_absorb, T, bcol(w.q_full, 0, s.nope, T), RAD_W(kv_b),
                        brows(w.q_lat, T));
            RAD_ISSUE_N(c, op_attn, T, brows(w.q_lat, T), brows(w.q_rope, T), kv_cache(kv, layer),
                        praw2(kb->block_table, RAD_I32, S, kb->block_table_pitch),
                        praw(kb->seqused, RAD_I32, S), praw(batch->cu_seqlens, RAD_I32, S + 1),
                        brows(w.gate, T), brows(w.attn, T));
            RAD_ISSUE_N(c, op_expand, T, brows(w.attn, T), RAD_W(kv_b), brows(w.value, T));
        }
        i8_out.issue(c, T);
        issue_ktq_proj(c, op_output, T, wt_output, w.value, w.h);
        const bool ar_folded = skip_ar || (ar_out && ar_wire_is_exact(g, T));
        if (!ar_folded) {
            const int64_t pf_h =
                (batch->phase == RAD_PHASE_DECODE && batch->n_tok <= kPrefetchStepRows)
                    ? 1
                    : INT64_MAX;
            prefetch_beside(c, op_pf, pf_w, pf_h);
        }
        if (op_ar && !ar_folded) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
        if (!defer && !ar_folded) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h, T), brows(w.x, T));
    }
};

/* ============================== Model & layers ============================== */

struct MoeNorm {
    rad_weight w = 0;
    KtqAq aq_in{};
    rad_op op_norm = 0, op_addnorm = 0, op_arn = 0, op_add = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& g, int l, const char* pre,
                rad_buf x, rad_buf h, bool need_add = true) {
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l),
                              nm.ckpt("%s.post_attention_layernorm.weight", pre)));
        w = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l), RAD_F32, { g.n_embd },
                   RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        op_norm = rw(b,
                     RAD_OP(b, "rmsnorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                       RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_WEIGHTS(w)),
                     { x }, { h });
        op_addnorm = decl_addnorm(b, g, g.wadd, w, x, h);
        op_arn = decl_ar_rmsnorm(b, g, w, h, x, h);
        if (need_add) {
            op_add = rw(b,
                        RAD_OP(b, "add",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_NOWEIGHTS),
                        { x, h }, { x });
        }
        if (!w || !op_norm || (need_add && !op_add)) return RAD_E_INVAL;
        return RAD_OK;
    }
};

struct Layer {
    bool mla = false, dense = false;
    LingKdaKtq kda{};
    LingMlaKtq attn{};
    MlpKTQ mlp{};
    MoeNorm moe_norm{};
    MoeQKTQ moe{};
    HcProject proj{};
    rad_op op_sh_gu_aq = 0;
    rad_op op_pf_next = 0;
    rad_weight pf_next_w = 0;
};

struct Model {
    Names nm{};
    Geom g{};
    Shape s{};
    std::vector<Layer> layers;
    rad_kvgroup latent = 0, state = 0, conv = 0;
    rad_buf b_x = 0, b_proj_on = 0, b_h = 0, b_final_hidden = 0, b_hout = 0, b_logits = 0,
            b_logits_span = 0;
    /* KDA scratch */
    rad_buf b_kda_qkvfg = 0, b_kda_qkv = 0, b_kda_fg = 0, b_kda_conv = 0, b_kda_a = 0,
            b_kda_beta = 0, b_kda_gate = 0, b_kda_out = 0;
    /* MLA scratch */
    rad_buf b_mla_qa = 0, b_mla_qfull = 0, b_mla_qrope = 0, b_mla_row = 0, b_mla_qlat = 0,
            b_mla_gate = 0, b_mla_attn = 0, b_mla_val = 0;
    /* Dense MLP scratch */
    rad_buf b_mlp_gu = 0, b_mlp_ffn = 0;
    /* MoE scratch */
    rad_buf b_rlogits = 0, b_eids = 0, b_ew = 0, b_sorted = 0, b_inv = 0, b_eoff = 0, b_ecnt = 0,
            b_egu = 0, b_eff = 0, b_edn = 0;
    rad_buf b_sgu = 0, b_sff = 0, b_sout = 0, b_sgate = 0;
    rad_op op_shared_one = 0;
    KtqAqBuf aq{};
    KtqNtPrepBuf nt_prep{};

    /* Vision tower (LingSante-3.1-air-VL) */
    bool media = false;
    BailingVisionTower vit{};
    MediaRows mrows{};

    /* Vocabulary edges */
    rad_weight w_tok = 0, w_tok_scale = 0, w_tok_table = 0, w_out_norm = 0;
    int tok_bits = 0;
    rad_weight w_tok_suh = 0, w_tok_svh = 0;
    int tok_m = 0, tok_cb = 0, tok_r16 = 0;
    KtqDenseWeight wt_head{};
    rad_op op_embed = 0, op_embed_ar = 0, op_final_norm = 0, op_final_add = 0,
           op_final_addnorm = 0, op_final_arn = 0, op_gather = 0, op_logits = 0,
           op_logits_span = 0, op_logits_gather = 0;
    int64_t head_span_rows = 0;
    bool defer_add = false;
    bool embed_ar_fused = false;

    /* Drafter */
    bool have_mtp = false;
    BailingMtpKtq mtp{};
    Layer draft{};
};

static Model g_model[MAX_SLOTS];

static int declare_moe_shared_aq(RadBuilder* b, Model& m, Layer& lay, rad_buf x_buf) {
    if (!lay.moe.wt_sh_gu.is_ktq) return RAD_OK;
    const auto& g = m.g;
    const bool keep_exact_arn = lay.moe_norm.op_arn != 0 && g.world == 2 && g.wire_exact;
    const char* saved_f16 = m.aq.name_f16;
    if (keep_exact_arn) m.aq.name_f16 = nullptr;
    const int rc_aq = lay.moe_norm.aq_in.declare(
        b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd, g.act_dtype,
        { &lay.moe.wt_sh_gu }, &m.aq, x_buf, 0, lay.moe_norm.w, m.b_h);
    m.aq.name_f16 = saved_f16;
    RAD_ARCH_TRY(rc_aq);
    if (m.defer_add) lay.moe_norm.aq_in.declare_res(b, m.b_h);
    if (!lay.moe_norm.aq_in.op) return RAD_OK;
    if (lay.moe_norm.aq_in.aq) RAD_ARCH_TRY(rad_buf_concurrent(b, lay.moe_norm.aq_in.aq));
    if (lay.moe_norm.aq_in.aq_xb) RAD_ARCH_TRY(rad_buf_concurrent(b, lay.moe_norm.aq_in.aq_xb));
    if (lay.moe_norm.aq_in.aq_f16) RAD_ARCH_TRY(rad_buf_concurrent(b, lay.moe_norm.aq_in.aq_f16));
    lay.op_sh_gu_aq = decl_ktq_proj(b, g.max_tok, 2 * lay.moe.c.n_ff_shared, g.n_embd,
                                     g.dtype, lay.moe.wt_sh_gu, m.b_h, m.b_sgu,
                                     &lay.moe_norm.aq_in, 0);
    if (!lay.op_sh_gu_aq) return RAD_E_INVAL;
    /* Keep lay.moe.gfold true so op_dn_gather and op_gather continue folding m.b_sout and
     * m.b_sgate, while BailingSharedSide drives the shared arm with op_sh_gu_aq. */
    lay.moe.has_shared = false;
    return RAD_OK;
}

struct BailingSharedSide {
    RadCtx* c = nullptr;
    const Model* m = nullptr;
    const Layer* l = nullptr;
    const KtqAq* aqi = nullptr;
    const KtqAq* aqd = nullptr;
    int64_t rows = 0;
    int next = 0;

    void run_stage(int k) {
        const auto& moe = l->moe;
        if (k == 0) {
            issue_ktq_proj(c, l->op_sh_gu_aq, rows, moe.wt_sh_gu, m->b_h, m->b_sgu, aqi);
        } else if (k == 1) {
            aqd = (moe.sh_dn_ktq && moe.aq_sh_dn.op) ? moe.aq_sh_dn.issue(c, rows) : nullptr;
            if (!aqd) moe.gq_sh.step(c, m->b_sgu, rows, 0, rows);
        } else if (k == 2) {
            if (moe.sh_dn_ktq) {
                moe.i8_sh_dn.issue_rows(c, 0, rows);
                issue_ktq_proj_rows(c, moe.op_sh_dn, rows, 0, moe.wt_sh_dn, m->b_sff,
                                    moe.c.n_ff_shared, m->b_sout, m->g.n_embd, aqd);
            } else {
                moe.sh_down.step(c, moe.w.sff, m->b_sout, rows, 0, rows);
            }
        }
    }

    void upto(int stage) {
        while (next <= stage && next < 3) run_stage(next++);
        if (next == 2 && l->moe.use_dn_gather(rows) && l->moe.gfold) run_stage(next++);
    }

    static void thunk(void* u, int stage) { static_cast<BailingSharedSide*>(u)->upto(stage); }
    void flush() { upto(2); }
};

static void run_shared_multi_pass(RadCtx* c, const Model& m, const Layer& l, int64_t T,
                                  const KtqAq* aqi) {
    const auto& moe = l.moe;
    issue_ktq_proj(c, l.op_sh_gu_aq, T, moe.wt_sh_gu, m.b_h, m.b_sgu, aqi);
    for (int64_t r0 = 0; r0 < T; r0 += moe.c.rows) {
        const int64_t n = std::min<int64_t>(moe.c.rows, T - r0);
        const KtqAq* aqd = nullptr;
        if (moe.sh_dn_ktq && moe.aq_sh_dn.op)
            aqd = (r0 == 0) ? moe.aq_sh_dn.issue(c, n) : moe.aq_sh_dn.issue_rows(c, r0, n);
        if (!aqd) moe.gq_sh.step(c, m.b_sgu, T, r0, n);
        if (moe.sh_dn_ktq) {
            moe.i8_sh_dn.issue_rows(c, r0, n);
            issue_ktq_proj_rows(c, moe.op_sh_dn, n, r0, moe.wt_sh_dn, m.b_sff,
                                moe.c.n_ff_shared, m.b_sout, m.g.n_embd, aqd);
        } else {
            moe.sh_down.step(c, moe.w.sff, m.b_sout, T, r0, n);
        }
    }
}

static const char* const kOptAutoOnOffVals[] = { "auto", "on", "off" };

static const RadOptionSpec kOptions[] = {
    { "int8-verify", RAD_OPT_ENUM, "auto", kOptAutoOnOffVals, 3,
      "int8 verify activations (auto follows ktq_kernel_opts default, on forces 1, off forces 0)" },
};

inline int option_count() {
    return (int)(sizeof(kOptions) / sizeof(kOptions[0]));
}

inline const RadOptionSpec* option_at(int i) {
    const int n = option_count();
    return (i >= 0 && i < n) ? &kOptions[i] : nullptr;
}

static int parse_int8_verify_opt(const RadModelMeta* meta, int deflt_val) {
    const char* opt = rad_param_gets(meta->options, meta->n_options, "int8-verify", "auto");
    if (!opt || !opt[0] || std::strcmp(opt, "auto") == 0) return deflt_val;
    if (std::strcmp(opt, "on") == 0) return 1;
    if (std::strcmp(opt, "off") == 0) return 0;
    return -1;
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    *out = RadArchProbe{};
    if (cfg(meta, "num_nextn_predict_layers", 0) == 1) out->draft_depth = BailingMtpKtq::kDepth;
    if (BailingVisionTower::present(meta)) {
        const int64_t k = rad_meta_geti(meta, "vision_config.spatial_merge_size", 0);
        if (k > 0) out->enc_merge = k * k;
    }
    out->shape_probe_ok = 1;
    out->control_vector_ok = 1;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    out->ckpt_snap_ok = 1;
    out->state_f16_ok = 1;
    out->ar_slots_bounded = 1;
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS)
        return RAD_E_INVAL;
    if (meta->quant && std::strcmp(meta->quant, "exl3") == 0) {
        rad_note(b, "deprecated legacy quant='exl3' container claim; migrate to quant='ktq' (exl3 compat removed in r0.9.0)");
    }
    const int slot = rad_build_slot(ctx);
    if (!ctx->shape_probe && (slot < 0 || slot >= MAX_SLOTS))
        return RAD_E_INVAL;
    const int world = ctx->world_size ? ctx->world_size : 1;
    static thread_local Model probe_model;
    Model& m = ctx->shape_probe ? probe_model : g_model[slot];
    m = Model{};
    struct ProbeReset {
        Model* pm;
        ~ProbeReset() { if (pm) *pm = Model{}; }
    } probe_reset{ ctx->shape_probe ? &probe_model : nullptr };
    KtqActScope act_scope(meta, "bailing_ktq");
    KtqKernelOpts kopts =
        ktq_kernel_opts_build(b, "bailing_ktq", !ctx->shape_probe && ctx->rank == 0);
    const int iv_opt = parse_int8_verify_opt(meta, kopts.int8_verify);
    if (iv_opt < 0) {
        std::fprintf(stderr, "radiance: bailing_ktq: invalid plugin-options int8-verify value "
                             "(expected auto, on, or off)\n");
        return RAD_E_INVAL;
    }
    kopts.int8_verify = iv_opt;
    KtqKernelOptsScope kopts_scope(&kopts);
    m.nm = Names(ctx->scope);
    auto& g = m.g;
    auto& s = m.s;
    auto& nm = m.nm;
    RAD_ARCH_TRY(read_shape(meta, s));

    if (world != 1 && world != 2 && world != 4) {
        fprintf(stderr, "radiance: bailing_ktq: --tp %d; the head and expert splits are built "
                        "for 1, 2 or 4 ranks\n", world);
        return RAD_E_UNSUPPORTED;
    }
    const char* const cal_dir = (ctx->calib_dir && ctx->calib_dir[0])
                                    ? ctx->calib_dir
                                    : calib_dir();
    const bool whole_env = experts_whole_env();
    const bool shard_w = world > 1 && !cal_dir &&
                         s.ff_exp % (world * RAD_SCALE_GROUP) == 0 && !whole_env;
    const bool exp_ok = shard_w
        ? (s.experts >= 2 && s.experts % 2 == 0)
        : (s.experts % world == 0 && (s.experts / world) >= 2 && (s.experts / world) % 2 == 0);
    if (s.heads % world || !exp_ok || s.ff_exp % RAD_SCALE_GROUP ||
        s.ff_shared % RAD_SCALE_GROUP ||
        (s.ff_dense > 0 && s.ff_dense % (world * RAD_SCALE_GROUP))) {
        fprintf(stderr, "radiance: bailing_ktq: %lld heads, %lld experts (ff=%lld, shared=%lld), "
                        "and %lld dense ff do not split cleanly over %d ranks in 128-column blocks\n",
                (long long)s.heads, (long long)s.experts, (long long)s.ff_exp,
                (long long)s.ff_shared, (long long)s.ff_dense, world);
        return RAD_E_UNSUPPORTED;
    }
    if (ctx->max_spec > 31) {
        fprintf(stderr, "radiance: bailing_ktq: the KDA verify pass takes at most 32 rows a "
                        "sequence, so --num-speculative-tokens is at most 31\n");
        return RAD_E_UNSUPPORTED;
    }
    if (ctx->kv_dtype && ctx->kv_dtype != RAD_BF16) {
        fprintf(stderr, "radiance: bailing_ktq: the latent and KDA caches are bf16; run with "
                        "--kv-cache-dtype bf16\n");
        return RAD_E_UNSUPPORTED;
    }
    if (ctx->state_dtype && ctx->state_dtype != RAD_F32 && ctx->state_dtype != RAD_F16) {
        fprintf(stderr, "radiance: bailing_ktq: KDA recurrent state supports f32 or f16; run with "
                        "--state-cache-dtype f32 or f16\n");
        return RAD_E_UNSUPPORTED;
    }
    const uint32_t state_dtype = ctx->state_dtype == RAD_F16 ? RAD_F16 : RAD_F32;
    RAD_ARCH_TRY(geom_from(g, meta, ctx, "bf16", RAD_BF16));
    /* bailing_ktq passes 1-D batch->positions to gptj RoPE; prevent rope_parameters.mrope_section
     * from overriding decl_rope(..., "gptj") with NeoX mrope/imrope. */
    g.rope_mc = false;
    g.head_dim = s.head_dim;
    if (g.n_embd % RAD_SCALE_GROUP != 0) {
        fprintf(stderr, "radiance: bailing_ktq: hidden_size %lld is not a multiple of 128\n",
                (long long)g.n_embd);
        return RAD_E_SHAPE;
    }
    g.n_ff_all = s.ff_dense;
    g.n_ff = s.ff_dense / world;

    /* ---- Routed MoE geometry: width-sharded when ff_exp divides 128 * world, else EP + shared slice. */
    MoeQKTQ::Config mc;
    mc.n_expert = shard_w ? s.experts : (s.experts / world);
    mc.n_expert_all = s.experts;
    mc.expert_base = shard_w ? 0 : ((int64_t)g.rank * mc.n_expert);
    mc.top_k = s.top_k;
    mc.n_ff_exp = shard_w ? (s.ff_exp / world) : s.ff_exp;
    mc.sigmoid_router = 1;
    mc.router_fuse = 1;
    mc.route_scale = s.route_scale;
    mc.norm_topk = meta_text_getb(meta, "norm_topk_prob", true);
    mc.n_group = s.groups;
    mc.topk_group = s.topk_groups;
    mc.shared_ungated = 1;
    mc.shared_one_external = s.ff_shared > 0 ? 1 : 0;
    /* Post-SiLU swiglu_step applies to the BF16 shared expert; KTQI MoE ABI v5 routed experts
     * implement pre-SiLU swiglu_clamped (silu(min(gate, limit))) on clamped layers (e.g. 35..41,
     * limit=4.0; identical for gate <= 4.0 and <= 1.8% diff on clipped tail elements). */
    mc.swiglu_step = 1;
    const int64_t moe_rows = ctx->span_pass_step > 0 ? g.max_tok : 2048;
    mc.rows = g.max_tok < moe_rows ? g.max_tok : moe_rows;
    mc.probed_expert = mc.expert_base;
    if (cal_dir) {
        mc.calib = 1;
        mc.calib_out = cal_dir;
        if (ctx->calib_tokens > 0) mc.calib_rows_target = ctx->calib_tokens;
    }

    mc.n_ff_shared_all = s.ff_shared;
    const int64_t sb = s.ff_shared / RAD_SCALE_GROUP;
    if (sb % world == 0) {
        mc.n_ff_shared = s.ff_shared / world;
    } else {
        int64_t lo = 0, hi = 0;
        slice_of(sb, world, g.rank, 0, &lo, &hi);
        mc.shared_lo = lo * RAD_SCALE_GROUP;
        mc.shared_hi = hi * RAD_SCALE_GROUP;
        mc.n_ff_shared = mc.shared_hi - mc.shared_lo;
    }

    const int64_t nextn = cfg(meta, "num_nextn_predict_layers", 0);
    if (nextn > 1) {
        fprintf(stderr, "radiance: bailing_ktq: num_nextn_predict_layers %lld; only 1 MTP layer "
                        "is supported\n", (long long)nextn);
        return RAD_E_UNSUPPORTED;
    }
    const bool mtp = rad_ctx_draft_head(ctx) && nextn == 1;

    /* Probe routed experts at the first routed layer (or MTP layer). */
    int probe_l = -1;
    for (int64_t l = 0; l < s.n_layer; ++l) {
        if (l >= s.dense_layers) {
            probe_l = (int)l;
            break;
        }
    }
    if (probe_l < 0 && mtp) probe_l = (int)s.n_layer;
    if (probe_l >= 0) {
        MoeQKTQ::Src ps{};
        RAD_ARCH_TRY(moe_qktq_expert_sources(b, nm, "format",
                                              nm.ckpt("model.layers.%d.mlp.experts", probe_l), &ps));
        RAD_ARCH_TRY(MoeQKTQ::probe(b, nm, probe_l, ps, &mc));
        if (mc.expert_bf16) {
            if (!mc.calib) {
                fprintf(stderr, "radiance: bailing_ktq: the experts are stored plain bf16; convert "
                                "with the ktqquant rule for the ktqi form\n");
                return RAD_E_UNSUPPORTED;
            }
        } else if (mc.expert_ktqi == 0) {
            fprintf(stderr, "radiance: bailing_ktq: the experts are stored in a form this build "
                            "does not read; it serves KTQ ktqi records\n");
            return RAD_E_UNSUPPORTED;
        }
    }

    /* ---- Activation buffers */
    const int64_t T = g.max_tok, E = g.n_embd, H = s.heads / world, W = H * s.head_dim;
    auto bf = [&](const char* n, std::initializer_list<int64_t> shape) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, shape);
    };
    m.b_x = bf("x", { T, E });
    m.b_proj_on = HcProject::declare_mask(b, nm.f("projection_on"), g, ctx->cvec);
    m.b_h = bf("h", { T, E });
    if (mtp)
        m.b_final_hidden = decl_b(b, nm.f("final_hidden"), RAD_BF16, { T, E }, RAD_BUF_PERSIST);
    if (!m.b_x || !m.b_h || (mtp && !m.b_final_hidden)) return RAD_E_INVAL;

    /* Vision tower (LingSante-3.1-air-VL): declares qwen3_moe_vit + linear_proj when
     * disable_merger_proj is true (or standard VisionTower when out_hidden_size == E) if the
     * container carries the BF16 vision weights. */
    if (BailingVisionTower::present(meta) && ctx->max_enc_patches > 0) {
        RAD_ARCH_TRY(m.vit.declare(b, meta, ctx, nm, E, (int)s.n_layer + 64,
                                   /*gate_weights*/ true));
        m.media = m.vit.on;
    }
    if (m.media) RAD_ARCH_TRY(m.mrows.declare(b, T, E, m.b_x));

    /* Pre-probe per-layer KDA fusion mode. */
    m.layers.resize((size_t)s.n_layer);
    bool need_qkvfg = false, need_qkv = false, need_fg = false, need_unfused_fg = false;
    bool has_owned_kda = false, has_owned_mla = false, has_owned_dense = false, has_owned_moe = false;
    for (int64_t l = 0; l < s.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        lay.mla = is_mla(s, l);
        lay.dense = l < s.dense_layers;
        if (lay.dense) has_owned_dense = true;
        else           has_owned_moe = true;
        if (lay.mla) {
            has_owned_mla = true;
            continue;
        }
        has_owned_kda = true;
        const char* pre = nm.ckpt("model.layers.%d", (int)l);
        const char* ap = nm.ckpt("%s.attention", pre);
        const char* qkvfg_n = nm.f("blk.%d.attn_qkvfg.weight", (int)l);
        RAD_ARCH_TRY(map_concat(b, qkvfg_n,
                                { nm.ckpt("%s.q_proj.weight", ap),
                                  nm.ckpt("%s.k_proj.weight", ap),
                                  nm.ckpt("%s.v_proj.weight", ap),
                                  nm.ckpt("%s.f_proj.weight", ap),
                                  nm.ckpt("%s.g_proj.weight", ap) }));
        lay.kda.qkvfg_mapped = true;
        RadEncoding enc{};
        if (weight_enc(b, qkvfg_n, &enc) && (ktqi_encoding_is(&enc) || ktq_i8_encoding(enc))) {
            lay.kda.mode = LingKdaKtq::Mode::QkvFg;
            need_qkvfg = true;
            continue;
        }
        const char* fg_n = nm.f("blk.%d.attn_fg.weight", (int)l);
        RAD_ARCH_TRY(map_concat(b, fg_n,
                                { nm.ckpt("%s.f_proj.weight", ap),
                                  nm.ckpt("%s.g_proj.weight", ap) }));
        lay.kda.fg_mapped = true;
        if (weight_enc(b, fg_n, &enc) && (ktqi_encoding_is(&enc) || ktq_i8_encoding(enc))) {
            lay.kda.mode = LingKdaKtq::Mode::Fg;
            need_qkv = true;
            need_fg = true;
        } else {
            lay.kda.mode = LingKdaKtq::Mode::Unfused;
            need_qkv = true;
            need_unfused_fg = true;
        }
    }

    const bool need_mla = has_owned_mla || mtp;
    const bool need_moe = has_owned_moe || mtp;

    if (has_owned_kda) {
        if (need_qkvfg)      m.b_kda_qkvfg = bf("kda_qkvfg",     { T, 5 * W });
        if (need_qkv)        m.b_kda_qkv   = bf("kda_qkv",       { T, 3 * W });
        if (need_fg)         m.b_kda_fg    = bf("kda_fg",        { T, 2 * W });
        m.b_kda_conv = bf("kda_convolved", { T, 3 * W });
        if (need_unfused_fg) m.b_kda_a     = bf("kda_forget",    { T, W });
        m.b_kda_beta = bf("kda_beta",      { T, H });
        if (need_unfused_fg) m.b_kda_gate  = bf("kda_gate",      { T, W });
        m.b_kda_out  = bf("kda_out",       { T, W });
    }

    if (need_mla) {
        if (s.q_lora) m.b_mla_qa = bf("mla_q_a", { T, s.q_lora });
        m.b_mla_qfull = decl_b(b, nm.f("mla_q_full"), RAD_BF16, { T, H, s.nope + s.rope });
        m.b_mla_qrope = bf("mla_q_rope",      { T, H * s.rope });
        m.b_mla_row   = bf("mla_row",         { T, s.latent + s.rope });
        m.b_mla_qlat  = bf("mla_q_latent",    { T, H * s.latent });
        m.b_mla_gate  = bf("mla_gate",        { T, H });
        m.b_mla_attn  = bf("mla_attn_latent", { T, H * s.latent });
        m.b_mla_val   = bf("mla_value",       { T, H * s.v_dim });
    }

    if (has_owned_dense) {
        m.b_mlp_gu  = bf("dense_gate_up", { T, 2 * g.n_ff });
        m.b_mlp_ffn = bf("dense_ff",      { T, g.n_ff });
    }

    if (need_moe) {
        const int64_t K = mc.rows * mc.top_k;
        m.b_rlogits = decl_b(b, nm.f("router_logits"),  RAD_F32,  { T, mc.n_expert_all });
        m.b_eids    = decl_b(b, nm.f("expert_ids"),     RAD_I32,  { T, mc.top_k });
        m.b_ew      = decl_b(b, nm.f("expert_weights"), RAD_F32,  { T, mc.top_k });
        m.b_sorted  = decl_b(b, nm.f("expert_sorted"),  RAD_I32,  { K });
        if (rad_op_declared(b, "moe_scatter_inv") && rad_op_declared(b, "moe_gather_inv"))
            m.b_inv = decl_b(b, nm.f("expert_inverse"), RAD_I32,  { K });
        m.b_eoff    = decl_b(b, nm.f("expert_offsets"), RAD_I32,  { mc.n_expert + 1 });
        m.b_ecnt    = decl_b(b, nm.f("expert_counts"),  RAD_I32,  { mc.n_expert }, RAD_BUF_PERSIST);
        if (mc.expert_bf16) {
            m.b_egu = bf("expert_gate_up", { K, 2 * mc.n_ff_exp });
            m.b_eff = bf("expert_ff",      { K, mc.n_ff_exp });
        }
        m.b_edn     = decl_b(b, nm.f("expert_down"),    RAD_BF16, { K, E });
        if (mc.n_ff_shared > 0) {
            m.b_sgu   = bf("shared_gate_up", { T, 2 * mc.n_ff_shared });
            m.b_sff   = bf("shared_ff",      { T, mc.n_ff_shared });
            m.b_sout  = bf("shared_out",     { T, E });
            m.b_sgate = bf("shared_one",     { T, 1 });
            if (mc.shared_one_external) {
                m.op_shared_one = rw(b, RAD_OP(b, "fill",
                                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", 1),
                                                          RAD_STR("dtype", g.dtype),
                                                          RAD_F64("value", 1.0)),
                                               RAD_NOWEIGHTS),
                                     {}, { m.b_sgate });
                if (!m.op_shared_one) return RAD_E_INVAL;
            }
        }
    }

    const int64_t sh_k = mc.n_ff_shared > 0 ? mc.n_ff_shared : E;
    m.aq.name     = nm.f("aq");
    m.aq.rows     = T;
    m.aq.width    = ktq_aq_row_width({ { E, 3 }, { g.n_ff > 0 ? g.n_ff : E, 1 }, { sh_k, 1 } });
    m.aq.name_xb  = nm.f("aq_xb");
    m.aq.rows_xb  = std::min<int64_t>(T, KTQI_AQ_XB_ISSUE_ROWS);
    m.aq.width_xb = ktq_aq_xb_row_width({ { E, 3 }, { g.n_ff > 0 ? g.n_ff : E, 1 }, { sh_k, 1 } });
#ifdef KTQI_AQ_HAS_FORM_F16
    m.aq.name_f16  = nm.f("aq_f16");
    m.aq.rows_f16  = std::min<int64_t>(T, ktq_aq_f16_max_rows());
    m.aq.width_f16 = ktq_aq_f16_row_width({ { E, 3 }, { g.n_ff > 0 ? g.n_ff : E, 1 }, { sh_k, 1 } });
#endif
    m.nt_prep.name  = nm.f("nt_prep");
    m.nt_prep.rows  = T;
    m.nt_prep.width = ktq_nt_prep_row_width({ { E, 3 }, { g.n_ff > 0 ? g.n_ff : E, 1 }, { sh_k, 1 } });

    m.b_hout = bf("logit_input", { g.max_logit_rows, E });
    if ((has_owned_kda && ((need_qkvfg && !m.b_kda_qkvfg) || (need_qkv && !m.b_kda_qkv) ||
         (need_fg && !m.b_kda_fg) || !m.b_kda_conv ||
         (need_unfused_fg && (!m.b_kda_a || !m.b_kda_gate)) || !m.b_kda_beta || !m.b_kda_out)) ||
        (need_mla && ((s.q_lora && !m.b_mla_qa) || !m.b_mla_qfull || !m.b_mla_qrope || !m.b_mla_row ||
         !m.b_mla_qlat || !m.b_mla_gate || !m.b_mla_attn || !m.b_mla_val)) ||
        (has_owned_dense && (!m.b_mlp_gu || !m.b_mlp_ffn)) ||
        (need_moe && (!m.b_rlogits || !m.b_eids || !m.b_ew || !m.b_sorted || !m.b_eoff || !m.b_ecnt ||
         (mc.expert_bf16 && (!m.b_egu || !m.b_eff)) || !m.b_edn ||
         (mc.n_ff_shared > 0 && (!m.b_sgu || !m.b_sff || !m.b_sout || !m.b_sgate)))) ||
        !m.b_hout)
        return RAD_E_INVAL;

    /* ---- KV groups (only for owned attention classes) */
    {
        if (need_mla) {
            RadKVGroupDecl d{};
            d.kind = RAD_KV_FULL;
            d.dtype = RAD_BF16;
            d.n_head_kv = 1;
            d.head_dim = (s.latent + s.rope) / 2;
            m.latent = rad_decl_kv_group(b, nm.f("kv_latent"), &d);
            if (!m.latent) return RAD_E_INVAL;
        }
        if (has_owned_kda) {
            RadKVGroupDecl d{};
            d.kind = RAD_KV_LINEAR;
            d.dtype = state_dtype;
            d.n_head_kv = H;
            d.state_dim[0] = d.state_dim[1] = s.head_dim;
            m.state = rad_decl_kv_group(b, nm.f("kv_kda"), &d);
            d = {};
            d.kind = RAD_KV_CONV;
            d.dtype = RAD_BF16;
            d.n_head_kv = 1;
            d.head_dim = 3 * W;
            d.conv_width = s.conv;
            m.conv = rad_decl_kv_group(b, nm.f("kv_kda_conv"), &d);
            if (!m.state || !m.conv) return RAD_E_INVAL;
        }
    }

    /* ---- Vocabulary edges */
    {
        RAD_ARCH_TRY(map_copy_alt(b, nm.f("token_embd.weight"), nm.ckpt("model.word_embeddings.weight"),
                                  nm.ckpt("token_embd.weight")));
        RadEncoding te{};
        if (weight_enc(b, nm.f("token_embd.weight"), &te) && rad_enc_is(&te, "affine") &&
            rad_enc_find(&te, "table") >= 0 && rad_enc_fwht(&te) == 128) {
            const int ic = rad_enc_find(&te, "codes");
            m.tok_bits = ic >= 0 ? (int)rad_dtype_bits(te.plane[ic].dtype) : 0;
            if (m.tok_bits < 1 || m.tok_bits > 8) return RAD_E_DTYPE;
        } else if (weight_enc(b, nm.f("token_embd.weight"), &te) && ktqi_encoding_is(&te)) {
            int st = 0;
            int64_t er = 0, ec = 0;
            if (ktqi_encoding_read_r16(&te, &m.tok_m, &m.tok_cb, &st, &er, &ec, &m.tok_r16) != RAD_OK ||
                st || g.n_vocab_all % 16 != 0 || er != g.n_vocab_all || ec != E) {
                fprintf(stderr, "radiance: bailing_ktq: token_embd is ktqi but not [%lld, %lld]\n",
                        (long long)g.n_vocab_all, (long long)E);
                return RAD_E_FORMAT;
            }
        }
        if (m.media && world > 1 && (m.tok_bits || m.tok_m)) {
            fprintf(stderr, "radiance: bailing_ktq: vision on TP%d requires BF16 token_embd so the "
                            "embedding all_reduce broadcasts encoder rows across ranks\n", world);
            return RAD_E_UNSUPPORTED;
        }
        if (m.tok_bits) {
            const char* src = nm.f("token_embd.weight");
            char cdt[4];
            std::snprintf(cdt, sizeof cdt, "u%d", m.tok_bits);
            m.w_tok = decl_view(b, nm.f("token_embd.codes"), src, "codes", rad_dtype_parse(cdt),
                                { g.n_vocab_all, E }, RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
            m.w_tok_scale = decl_view(b, nm.f("token_embd.scale"), src, "scale", RAD_BF16,
                                      { g.n_vocab_all, E / 128 }, RAD_ACCESS_VOCAB, RAD_SHARD_NONE,
                                      grp_model());
            m.w_tok_table = decl_view(b, nm.f("token_embd.table"), src, "table", RAD_F32,
                                      { 1, (int64_t)1 << m.tok_bits }, RAD_ACCESS_PER_TOKEN,
                                      RAD_SHARD_NONE, grp_model());
        } else if (m.tok_m) {
            const char* src = nm.f("token_embd.weight");
            m.w_tok = decl_view(b, nm.f("token_embd.record"), src, "record", RAD_U32,
                                { g.n_vocab_all / 16, ktqi_row_words(E, m.tok_m) }, RAD_ACCESS_VOCAB,
                                RAD_SHARD_NONE, grp_model());
            m.w_tok_suh = decl_view(b, nm.f("token_embd.suh"), src, "suh", RAD_F16, { 1, E },
                                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
            m.w_tok_svh = decl_view(b, nm.f("token_embd.svh"), src, "svh", RAD_F16, { g.n_vocab_all, 1 },
                                    RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
        } else {
            m.w_tok = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, { g.n_vocab, E },
                             RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
        }
        if (!m.w_tok || (m.tok_bits && (!m.w_tok_scale || !m.w_tok_table)) ||
            (m.tok_m && (!m.w_tok_suh || !m.w_tok_svh)))
            return RAD_E_INVAL;
    }

    int64_t head_vocab = g.n_vocab;
    {
        RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("lm_head.weight"),
                                  nm.ckpt("output.weight")));
        RAD_ARCH_TRY(map_copy_alt(b, nm.f("output_norm.weight"), nm.ckpt("model.norm.weight"),
                                  nm.ckpt("output_norm.weight")));
        m.w_out_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, { E }, RAD_ACCESS_PER_TOKEN,
                              RAD_SHARD_NONE, grp_model());
        if (!m.w_out_norm) return RAD_E_INVAL;
        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("output.weight"), g.n_vocab, E, RAD_SHARD_ROW,
                                      grp_model(), 0, nullptr, &m.wt_head, world));
        if (m.wt_head.is_i8) {
            fprintf(stderr, "radiance: bailing_ktq: output.weight is an int8 weight; only trunk "
                            "linears take int8 records (the head writes f32 logits)\n");
            return RAD_E_FORMAT;
        }
        head_vocab = m.wt_head.replicated ? g.n_vocab_all : g.n_vocab;
    }
    m.b_logits = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, head_vocab });
    if (!m.b_logits) return RAD_E_INVAL;
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    {
        if (m.tok_bits) {
            const rad_weight wt[3] = { m.w_tok, m.w_tok_scale, m.w_tok_table };
            m.op_embed = rw(b,
                            RAD_OP(b, "embed_tq",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                              RAD_INT("n_vocab", g.n_vocab_all),
                                              RAD_INT("bits", m.tok_bits)),
                                   wt, 3),
                            {}, { m.b_x });
        } else if (m.tok_m) {
            const rad_weight wt[3] = { m.w_tok, m.w_tok_suh, m.w_tok_svh };
            m.op_embed = rw(b,
                            RAD_OP(b, "embed_ktqi",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                              RAD_INT("n_vocab", g.n_vocab_all), RAD_INT("m", m.tok_m),
                                              RAD_STR("codebook", ktqi_codebook_name(m.tok_cb)),
                                              RAD_INT("r16", m.tok_r16)),
                                   wt, 3),
                            {}, { m.b_x });
        } else {
            m.op_embed = rw(b,
                            RAD_OP(b, "embed_lookup",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                              RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                              RAD_INT("vocab_offset", g.vocab_off)),
                                   RAD_WEIGHTS(m.w_tok)),
                            {}, { m.b_x });
        }
        if (world > 1 && !m.tok_bits && !m.tok_m)
            m.op_embed_ar = decl_all_reduce_exact(b, g, m.b_x);
    }

    /* Compute residual-add deferral before the layer loop so unsteered MoE layers defer their
     * residual add into the next layer's norm (or final norm) across TP1, TP2, and TP4.
     * Steered layers close their residual in place before HcProject runs. */
    m.defer_add = ktq_fuse_on(KTQ_FUSE_ADDNORM) && rad_op_declared(b, "add_rmsnorm");
    const rad_buf b_row_gates = HcProject::declare_row_gates(b, nm.f("cvec_row_gates"), g, ctx->cvec);
    auto is_steered = [&](int l) -> bool {
        return m.b_proj_on && l < g.n_layer && HcProject::layer_active(ctx->cvec, l);
    };

    /* ---- Layer wires & declarations */
    LingKdaKtq::Wire kw{};
    kw.x = m.b_x; kw.h = m.b_h;
    kw.qkvfg = m.b_kda_qkvfg; kw.fg = m.b_kda_fg;
    kw.core.qkv = m.b_kda_qkv; kw.core.conv = m.b_kda_conv;
    kw.core.a = m.b_kda_a; kw.core.beta = m.b_kda_beta;
    kw.core.gate = m.b_kda_gate; kw.core.out = m.b_kda_out;
    kw.aq = &m.aq;
    kw.nt_prep = &m.nt_prep;

    LingMlaKtq::Wire aw{};
    aw.x = m.b_x; aw.h = m.b_h;
    aw.qa = m.b_mla_qa; aw.q_full = m.b_mla_qfull; aw.q_rope = m.b_mla_qrope;
    aw.row = m.b_mla_row; aw.q_lat = m.b_mla_qlat; aw.gate = m.b_mla_gate;
    aw.attn = m.b_mla_attn; aw.value = m.b_mla_val; aw.aq = &m.aq;

    MlpKTQ::Wire dw{};
    dw.x = m.b_x; dw.h = m.b_h; dw.gate_up = m.b_mlp_gu; dw.ffn = m.b_mlp_ffn;
    dw.aq = &m.aq; dw.nt_prep = &m.nt_prep;

    MoeQKTQ::Wire mow{};
    mow.x = m.b_x; mow.h.x = m.b_h;
    mow.logits = m.b_rlogits; mow.ids = m.b_eids; mow.ew = m.b_ew;
    mow.sorted = m.b_sorted; mow.inv = m.b_inv;
    mow.eoff = m.b_eoff; mow.ecnt = m.b_ecnt;
    mow.egu = m.b_egu; mow.eff.x = m.b_eff; mow.edn = m.b_edn;
    mow.sgu = m.b_sgu; mow.sff.x = m.b_sff; mow.sout = m.b_sout; mow.sgate = m.b_sgate;
    mow.aq = &m.aq; mow.nt_prep = &m.nt_prep;

    auto calib_layer_active = [&](int64_t l) -> bool {
        if (!mc.calib) return false;
        if (ctx->calib_dir && ctx->calib_dir[0]) {
            return ctx->calib_layer_hi <= ctx->calib_layer_lo ||
                   (l >= ctx->calib_layer_lo && l < ctx->calib_layer_hi);
        }
        return calib_layer_on((int)l);
    };

    /* Reserve full token capacity in the shared nt_prep pool before the layer loop if any
     * f16 dense/shared/KDA weight needs it above M=16, so an earlier a8g128 layer cannot
     * shrink the pool to 16 rows and clip later f16 layers. */
    if (ktq_nt_prep_enabled() && rad_op_declared(b, kKtqiNtPrepOp) && T > 16) {
        auto is_f16_ktqi = [&](const char* name, const char* ckpt_name) -> int {
            RadEncoding e{};
            const char* qname = weight_enc(b, name, &e) ? name
                              : (ckpt_name && weight_enc(b, ckpt_name, &e) ? ckpt_name : nullptr);
            if (!qname || !ktqi_encoding_is(&e)) return 0;
            int mb = 0, cb = 0, st = 0, r16 = 0;
            int64_t er = 0, ec = 0;
            if (ktqi_encoding_read_r16(&e, &mb, &cb, &st, &er, &ec, &r16) != RAD_OK || r16)
                return 0;
            char act[KTQ_ACT_STR] = "";
            if (ktq_act_of(name, act) != RAD_OK) return 0;
            if (!ktq_grid_cb(cb) && !ktq_act_is_twopass_prefill_str(act))
                std::snprintf(act, sizeof act, "f16");
            return std::strcmp(act, "f16") == 0 ? (st ? 2 : 1) : 0;
        };
        bool need_full_nt_prep = false;
        for (int64_t l = 0; l < s.n_layer && !need_full_nt_prep; ++l) {
            const Layer& lay = m.layers[(size_t)l];
            const char* pre = nm.ckpt("model.layers.%d", (int)l);
            const char* ap = nm.ckpt("%s.attention", pre);
            if (!lay.mla && lay.kda.mode != LingKdaKtq::Mode::QkvFg) {
                int kda_p = is_f16_ktqi(nm.f("blk.%d.attn_qkv.weight", (int)l),
                                        nm.ckpt("%s.query_key_value.weight", ap));
                if (lay.kda.mode == LingKdaKtq::Mode::Fg) {
                    kda_p += is_f16_ktqi(nm.f("blk.%d.attn_fg.weight", (int)l), nullptr);
                } else {
                    kda_p += is_f16_ktqi(nm.f("blk.%d.attn_forget.weight", (int)l),
                                         nm.ckpt("%s.f_proj.weight", ap));
                    kda_p += is_f16_ktqi(nm.f("blk.%d.attn_gate.weight", (int)l),
                                         nm.ckpt("%s.g_proj.weight", ap));
                }
                if (kda_p >= 2) need_full_nt_prep = true;
            }
            if (lay.dense) {
                if (is_f16_ktqi(nm.f("blk.%d.ffn_gate_up.weight", (int)l), nullptr) >= 2 ||
                    is_f16_ktqi(nm.f("blk.%d.ffn_down.weight", (int)l),
                                nm.ckpt("%s.mlp.down_proj.weight", pre)) >= 1)
                    need_full_nt_prep = true;
            } else if (mc.n_ff_shared > 0) {
                if (is_f16_ktqi(nm.f("blk.%d.ffn_gate_up_shexp.weight", (int)l), nullptr) >= 2)
                    need_full_nt_prep = true;
            }
        }
        if (need_full_nt_prep) m.nt_prep.get(b, T);
    }

    for (int64_t l = 0; l < s.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        const bool prev_ok = l > 0 && !is_steered((int)(l - 1));
        const bool want_arn = m.defer_add && prev_ok;
        const bool want_arn_embed = l == 0 && m.op_embed_ar != 0;
        const char* pre = nm.ckpt("model.layers.%d", (int)l);
        const char* ap = nm.ckpt("%s.attention", pre);
        if (lay.mla) {
            RAD_ARCH_TRY(lay.attn.declare(b, nm, g, s, (int)l, aw, pre, ap, m.latent, want_arn));
        } else {
            RAD_ARCH_TRY(lay.kda.declare(b, nm, g, s, (int)l, kw, pre, ap, m.state, m.conv,
                                         want_arn, want_arn_embed, state_dtype));
        }
        if (lay.dense) {
            MlpKTQ::Src ds{ nm.ckpt("%s.post_attention_layernorm.weight", pre),
                             nm.ckpt("%s.mlp.gate_proj.weight", pre),
                             nm.ckpt("%s.mlp.up_proj.weight", pre),
                             nm.ckpt("%s.mlp.down_proj.weight", pre) };
            RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, (int)l, dw, ds, /*want_arn*/ m.defer_add));
        } else {
            RAD_ARCH_TRY(lay.moe_norm.declare(b, nm, g, (int)l, pre, m.b_x, m.b_h));
            if (m.defer_add && lay.moe_norm.op_arn) {
                if (lay.mla) lay.attn.ar_out = true;
                else         lay.kda.ar_out = true;
            }

            MoeQKTQ::Src ms{};
            ms.cfg = mc;
            ms.cfg.calib = calib_layer_active(l) ? 1 : 0;
            ms.cfg.swiglu_limit = limit_at(s.lim_exp, (int)l);
            ms.cfg.shared_swiglu_limit = limit_at(s.lim_shared, (int)l);
            ms.router = nm.ckpt("%s.mlp.gate.weight", pre);
            ms.router_bias = nm.ckpt("%s.mlp.gate.expert_bias", pre);
            RAD_ARCH_TRY(moe_qktq_expert_sources(b, nm, "layer",
                                                  nm.ckpt("%s.mlp.experts", pre), &ms));
            ms.shared = nm.ckpt("%s.mlp.shared_experts", pre);
            if (world >= 2) {
                /* Overlap the shared down projection in front of the routed KTQ down GEMM on
                 * verify and batched-decode steps (T = 2..32), matching qwen4exp_fp8. */
                lay.moe.sh_down_first_lo = 2;
                lay.moe.sh_down_first_hi = 32;
            }
            const bool defer_here = m.defer_add && !is_steered((int)l);
            RAD_ARCH_TRY(lay.moe.declare(b, nm, g, (int)l, mow, ms, /*fold*/ false,
                                         /*add_out*/ !defer_here));
            lay.moe.declare_ktqi_down_gather(b);
            RAD_ARCH_TRY(declare_moe_shared_aq(b, m, lay, m.b_x));
        }
        RAD_ARCH_TRY(lay.proj.declare(b, nm.f("blk.%d.proj", (int)l), g, (int)l, ctx->cvec,
                                      m.b_proj_on, m.b_x, 1, 0, b_row_gates));
    }
    if (m.latent) RAD_ARCH_TRY(rad_kv_group_replicated(b, m.latent));

    /* Wire TP2 ar_rmsnorm handoffs only where the consumer's op resolved cleanly. */
    if (s.n_layer > 0 && !m.layers[0].mla && m.layers[0].kda.op_arn_embed)
        m.embed_ar_fused = true;
    for (int64_t l = 0; l + 1 < s.n_layer; ++l) {
        if (m.layers[(size_t)l].dense || is_steered((int)l)) continue;
        const Layer& nx = m.layers[(size_t)(l + 1)];
        const rad_op nx_arn = nx.mla ? nx.attn.op_arn : nx.kda.op_arn;
        const KtqAq& nx_aq  = nx.mla ? nx.attn.aq_in  : nx.kda.aq_in;
        if (nx_arn) {
            m.layers[(size_t)l].moe.ar_out = true;
            m.layers[(size_t)l].moe.ar_out_take = kArOutExact;
            if (nx_aq.op) {
                /* Fold AR into next block's ar_rmsnorm only for rows where !nx_aq.takes(T). */
                m.layers[(size_t)l].moe.ar_out_max_rows = nx_aq.min_rows > 1 ? nx_aq.min_rows - 1 : 0;
                if (nx_aq.op_xb)
                    m.layers[(size_t)l].moe.ar_out_min_rows = KTQI_AQ_XB_ISSUE_ROWS + 1;
                if (m.layers[(size_t)l].moe.ar_out_max_rows == 0 ||
                    (m.layers[(size_t)l].moe.ar_out_min_rows > 0 &&
                     m.layers[(size_t)l].moe.ar_out_min_rows > m.layers[(size_t)l].moe.ar_out_max_rows)) {
                    m.layers[(size_t)l].moe.ar_out = false;
                }
            }
        }
    }

    /* ---- Final norm, gather, logits */
    const rad_buf final_target = mtp ? m.b_final_hidden : m.b_h;
    {
        m.op_final_norm = rw(b,
                             RAD_OP(b, "rmsnorm",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                               RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                               RAD_STR("dtype", g.dtype)),
                                    RAD_WEIGHTS(m.w_out_norm)),
                             { m.b_x }, { final_target });
        m.op_final_addnorm = decl_addnorm_to(b, g, g.wadd, m.w_out_norm, m.b_x, m.b_h, final_target);
        if (m.defer_add && s.n_layer > 0 && !is_steered((int)(s.n_layer - 1))) {
            m.op_final_arn = decl_ar_rmsnorm(b, g, m.w_out_norm, m.b_h, m.b_x, final_target);
            if (m.op_final_arn && !m.layers[(size_t)(s.n_layer - 1)].dense) {
                m.layers[(size_t)(s.n_layer - 1)].moe.ar_out = true;
                m.layers[(size_t)(s.n_layer - 1)].moe.ar_out_take = kArOutExact;
            }
        }
    }
    if (!ctx->weight_prefetch_off && rad_op_declared(b, "prefetch")) {
        for (int64_t l = 0; l < s.n_layer; ++l) {
            Layer& lay = m.layers[(size_t)l];
            if (!lay.mla && !lay.kda.wt_output.is_ktq) {
                const int64_t pf_bytes = lay.kda.pf_out_bytes();
                if (pf_bytes > 0) {
                    lay.kda.op_pf_out = decl_prefetch(b, lay.kda.wt_output.pf_weight(), pf_bytes);
                    lay.kda.pf_out_rows = kPrefetchStepRows;
                    lay.kda.pf_out_seqs = kKdaOutPrefetchSeqs;
                }
            }
            if (world <= 1) continue;
            const bool attn_folded = lay.dense
                ? (m.defer_add && lay.mlp.op_arn && !lay.mlp.aq_in.op && g.wire_exact)
                : ((lay.mla ? lay.attn.ar_out : lay.kda.ar_out) && g.wire_exact);
            const bool ffn_is_ktq = lay.dense ? lay.mlp.wt_gate_up.is_ktq : lay.moe.sh_gu_ktq;
            if (!attn_folded && !ffn_is_ktq) {
                const rad_weight ffn_w = lay.dense
                    ? lay.mlp.wt_gate_up.pf_weight()
                    : lay.moe.sh_gate_up.w;
                const int64_t ffn_bytes = lay.dense
                    ? lay.mlp.wt_gate_up.pf_bytes(kPrefetchBytes)
                    : std::min<int64_t>(kPrefetchBytes, 2 * mc.n_ff_shared * E * 2);
                if (lay.mla) {
                    lay.attn.pf_w = ffn_w;
                    lay.attn.op_pf = decl_prefetch(b, lay.attn.pf_w, ffn_bytes);
                } else {
                    lay.kda.pf_w = ffn_w;
                    lay.kda.op_pf = decl_prefetch(b, lay.kda.pf_w, ffn_bytes);
                }
            }
            bool ffn_folded = false;
            if (lay.dense) {
                if (m.defer_add && !is_steered((int)l) && g.wire_exact) {
                    if (l + 1 < s.n_layer) {
                        const Layer& nx = m.layers[(size_t)(l + 1)];
                        const rad_op nx_arn = nx.mla ? nx.attn.op_arn : nx.kda.op_arn;
                        const KtqAq& nx_aq  = nx.mla ? nx.attn.aq_in  : nx.kda.aq_in;
                        ffn_folded = nx_arn && !nx_aq.op;
                    } else {
                        ffn_folded = m.op_final_arn != 0;
                    }
                }
            } else {
                ffn_folded = lay.moe.ar_out && lay.moe.ar_out_min_rows == 0 &&
                             lay.moe.ar_out_max_rows == 0 && g.wire_exact;
            }
            if (!ffn_folded) {
                if (l + 1 < s.n_layer) {
                    const Layer& nx = m.layers[(size_t)(l + 1)];
                    const bool nx_ktq = nx.mla ? nx.attn.is_ktq_in() : nx.kda.is_ktq_in();
                    if (!nx_ktq) {
                        lay.pf_next_w = nx.mla ? nx.attn.pf_weight() : nx.kda.pf_weight();
                        const int64_t nx_bytes = nx.mla ? nx.attn.pf_bytes(kPrefetchBytes)
                                                        : nx.kda.pf_bytes(kPrefetchBytes);
                        lay.op_pf_next = decl_prefetch(b, lay.pf_next_w, nx_bytes);
                    }
                } else if (!m.wt_head.is_ktq) {
                    lay.pf_next_w = m.wt_head.pf_weight();
                    const int64_t nx_bytes = m.wt_head.pf_bytes(kPrefetchBytes);
                    lay.op_pf_next = decl_prefetch(b, lay.pf_next_w, nx_bytes);
                }
            }
        }
    }
    {
        if (m.defer_add)
            m.op_final_add = rw(b,
                                RAD_OP(b, "add",
                                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                                  RAD_STR("dtype", g.dtype)),
                                       RAD_NOWEIGHTS),
                                { m.b_x, m.b_h }, { m.b_x });

        m.op_gather = rw(b,
                         RAD_OP(b, "gather_rows",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", E),
                                           RAD_STR("dtype", g.dtype)),
                                RAD_NOWEIGHTS),
                         { final_target }, { m.b_hout });
        if (m.wt_head.is_ktq) {
            m.op_logits = decl_ktq_proj(b, g.max_logit_rows, head_vocab, E, g.dtype, m.wt_head,
                                         m.b_hout, m.b_logits);
        } else {
            m.op_logits = rw(b,
                             RAD_OP(b, "logits_gemm",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                               RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", E),
                                               RAD_STR("dtype", g.dtype)),
                                    RAD_WEIGHTS(m.wt_head.w_bf16)),
                             { m.b_hout }, { m.b_logits });
        }
        if (m.wt_head.is_ktqi && m.wt_head.replicated && m.wt_head.r16 && world > 1 &&
            rad_op_declared(b, "all_gather")) {
            const int64_t V = head_vocab, Vr = V / world;
            if (V % (128 * world) == 0 && (Vr / 8) % 4 == 0) {
                const int64_t rows = std::min<int64_t>(g.max_logit_rows, KTQI_SPAN_MAX_ROWS);
                m.b_logits_span = decl_b(b, nm.f("logits_span"), RAD_F32, { rows, Vr });
                if (!m.b_logits_span) return RAD_E_INVAL;
                m.op_logits_span = decl_ktq_proj_span(b, rows, Vr, E, m.wt_head, g.rank * Vr, V,
                                                      m.b_hout, m.b_logits_span);
                m.op_logits_gather = rw(b, RAD_OP(b, "all_gather",
                                                  RAD_PARAMS(RAD_INT("world_size", world),
                                                             RAD_RANGE("numel", Vr, rows * Vr),
                                                             RAD_STR("dtype", "f32"),
                                                             RAD_INT("row", Vr / 8)),
                                                  RAD_NOWEIGHTS),
                                        { m.b_logits_span }, { m.b_logits });
                if (m.op_logits_span && m.op_logits_gather &&
                    rad_op_resolved(b, m.op_logits_span) &&
                    rad_op_resolved(b, m.op_logits_gather))
                    m.head_span_rows = rows;
                else
                    m.op_logits_span = m.op_logits_gather = 0;
            }
        }
    }
    if (!m.op_embed || (world > 1 && !m.tok_bits && !m.tok_m && !m.op_embed_ar) ||
        !m.op_final_norm || !m.op_gather || !m.op_logits || (m.defer_add && !m.op_final_add))
        return RAD_E_INVAL;

    /* ---- Serial MTP draft head (layer n_layer) */
    if (mtp) {
        if (m.tok_bits) {
            fprintf(stderr, "radiance: bailing_ktq: MTP requires BF16 or ktqi token_embd, "
                            "not embed_tq\n");
            return RAD_E_UNSUPPORTED;
        }
        const int l = (int)s.n_layer;
        auto& mt = m.mtp;
        mt.width = E;
        mt.prefix = nm.ckpt("model.layers.%d", l);
        mt.layer = l;
        mt.norm_src = "final_layernorm.weight";
        BailingMtpKtq::Wire tw{};
        tw.final_hidden = m.b_final_hidden;
        tw.logits = m.b_logits;
        tw.logits_span = m.b_logits_span;
        tw.token = m.w_tok;
        tw.tok_suh = m.w_tok_suh;
        tw.tok_svh = m.w_tok_svh;
        tw.tok_m = m.tok_m;
        tw.tok_cb = m.tok_cb;
        tw.tok_r16 = m.tok_r16;
        tw.head = &m.wt_head;
        tw.head_vocab = head_vocab;
        tw.coupled = ctx->draft_coupling != 0;
        RAD_ARCH_TRY(mt.declare_inputs(b, nm, g, tw, m.media));

        Layer& d = m.draft;
        d.mla = true;
        auto daw = aw;
        daw.x = mt.x;
        RAD_ARCH_TRY(d.attn.declare(b, nm, g, s, l, daw, mt.prefix,
                                    nm.ckpt("%s.attention", mt.prefix), m.latent));
        RAD_ARCH_TRY(mt.declare_join(b, m.b_h));

        RAD_ARCH_TRY(d.moe_norm.declare(b, nm, g, l, mt.prefix, mt.x, m.b_h, /*need_add=*/false));

        auto dmow = mow;
        dmow.x = mt.x;
        MoeQKTQ::Src dms{};
        dms.cfg = mc;
        dms.cfg.calib = calib_layer_active(l) ? 1 : 0;
        dms.cfg.swiglu_limit = limit_at(s.lim_exp, l);
        dms.cfg.shared_swiglu_limit = limit_at(s.lim_shared, l);
        dms.router = nm.ckpt("%s.mlp.gate.weight", mt.prefix);
        dms.router_bias = nm.ckpt("%s.mlp.gate.expert_bias", mt.prefix);
        RAD_ARCH_TRY(moe_qktq_expert_sources(b, nm, "mtp",
                                              nm.ckpt("%s.mlp.experts", mt.prefix), &dms));
        dms.shared = nm.ckpt("%s.mlp.shared_experts", mt.prefix);
        if (world >= 2) {
            d.moe.sh_down_first_lo = 2;
            d.moe.sh_down_first_hi = 32;
        }
        RAD_ARCH_TRY(d.moe.declare(b, nm, g, l, dmow, dms, /*fold*/ false,
                                   /*add_out*/ !m.defer_add));
        d.moe.declare_ktqi_down_gather(b);
        RAD_ARCH_TRY(declare_moe_shared_aq(b, m, d, mt.x));
        RAD_ARCH_TRY(mt.declare_head(b, nm, m.defer_add ? m.b_h : 0));
        if (mt.op_arn) {
            d.moe.ar_out = true;
            d.moe.ar_out_take = kArOutExact;
        }
        m.have_mtp = true;
    }

    int n_arn_trunk = (m.embed_ar_fused ? 1 : 0) + (m.op_final_arn ? 1 : 0);
    int n_arn_mtp = m.have_mtp ? ((m.draft.moe_norm.op_arn ? 1 : 0) + (m.mtp.op_arn ? 1 : 0)) : 0;
    int64_t n_mla = 0, n_kda = 0, mla_slots = 0;
    int64_t n_kda_qkvfg = 0, n_kda_fg = 0, n_kda_unfused = 0;
    for (int64_t l = 0; l < s.n_layer; ++l) {
        const Layer& lay = m.layers[(size_t)l];
        if (lay.mla) {
            ++n_mla;
        } else {
            ++n_kda;
            if (lay.kda.mode == LingKdaKtq::Mode::QkvFg) ++n_kda_qkvfg;
            else if (lay.kda.mode == LingKdaKtq::Mode::Fg) ++n_kda_fg;
            else ++n_kda_unfused;
        }
        if ((lay.mla ? lay.attn.op_arn : lay.kda.op_arn) != 0) ++n_arn_trunk;
        if ((lay.dense ? lay.mlp.op_arn : lay.moe_norm.op_arn) != 0) ++n_arn_trunk;
        if (lay.mla && lay.attn.prefill_decomp)
            mla_slots = std::max(lay.attn.slots, lay.attn.slots_wide);
    }
    char exp_note[64];
    if (shard_w)
        std::snprintf(exp_note, sizeof exp_note, "width-sharded ff=%lld/rank",
                      (long long)mc.n_ff_exp);
    else
        std::snprintf(exp_note, sizeof exp_note, "EP %lld/rank", (long long)mc.n_expert);
    rad_note(b, "Ling-3.0 / LingSante (bailing_ktq): TP%d, %lld layers (%lld KDA + %lld MLA), "
                "kda_fusion %lld/%lld/%lld (qkvfg/fg/unfused), "
                "%lld experts top-%lld (%s), ar_rmsnorm %d+%d, scatter_inv %s, "
                "mla_decomp %s (slots=%lld), MTP %s, vision %s",
             world, (long long)s.n_layer, (long long)n_kda, (long long)n_mla,
             (long long)n_kda_qkvfg, (long long)n_kda_fg, (long long)n_kda_unfused,
             (long long)s.experts, (long long)s.top_k, exp_note,
             n_arn_trunk, n_arn_mtp, m.b_inv ? "on" : "off",
             mla_slots > 0 ? "on" : "off", (long long)mla_slots,
             m.have_mtp ? "enabled" : "not declared",
             !m.media ? "text-only" : m.vit.use_linear_proj ? "linear_proj" : "standard");
    return RAD_OK;
}

static void draft_pass(RadCtx* c, const Model& m, const RadBatch* batch) {
    if (!m.have_mtp || batch->draft_pass == 1) {
        rad_step_fail(c, "bailing_ktq MTP pass is not declared or has invalid round 1");
        return;
    }
    const int64_t T = batch->n_tok;
    m.mtp.step_inputs(c, batch);
    const Layer& d = m.draft;
    const bool round_ar_fused =
        batch->draft_pass > 0 && d.moe_norm.op_arn && ar_wire_is_exact(m.g, T);
    const bool round_add_fused =
        batch->draft_pass > 0 && !round_ar_fused && m.defer_add && d.moe_norm.op_addnorm;
    const bool kv_only = batch->draft_pass < 0 && batch->n_draft_out <= 0;
    d.attn.step(c, batch, /*pend*/ false, /*defer*/ true, /*pend_ar*/ false,
                /*skip_ar*/ round_ar_fused, kv_only);
    if (kv_only) return;
    const int64_t L = BailingMtpKtq::head_rows(batch);
    if (m.op_shared_one) RAD_ISSUE_N(c, m.op_shared_one, L, brows(m.b_sgate, L));
    const KtqAq* aqi = nullptr;
    if (round_ar_fused) {
        RAD_ISSUE_N(c, d.moe_norm.op_arn, L, brows(m.b_h, L), brows(m.mtp.x, L),
                    RAD_W(d.moe_norm.w), brows(m.b_h, L));
    } else if (batch->draft_pass > 0 && m.defer_add && d.moe_norm.aq_in.res_at(L)) {
        aqi = d.moe_norm.aq_in.issue(c, L, /*add=*/true);
    } else if (round_add_fused) {
        RAD_ISSUE_N(c, d.moe_norm.op_addnorm, L, brows(m.mtp.x, L), brows(m.b_h, L),
                    RAD_W(d.moe_norm.w), brows(m.b_h, L));
    } else {
        m.mtp.step_join(c, batch, m.b_h);
        aqi = d.moe_norm.aq_in.issue(c, L, /*add=*/false);
        if (!aqi) {
            RAD_ISSUE_N(c, d.moe_norm.op_norm, L, brows(m.mtp.x, L), RAD_W(d.moe_norm.w),
                        brows(m.b_h, L));
        }
    }
    if (!d.op_sh_gu_aq) {
        d.moe.step_rows(c, L);
    } else if (L <= d.moe.c.rows) {
        BailingSharedSide sd{ c, &m, &d, aqi, nullptr, L, 0 };
        const SideOps so{ &BailingSharedSide::thunk, &sd };
        d.moe.step_rows(c, L, nullptr, nullptr, nullptr, &so);
        sd.flush();
    } else {
        run_shared_multi_pass(c, m, d, L, aqi);
        d.moe.step_rows(c, L);
    }
    m.mtp.step_head(c, batch, m.b_h, m.defer_add);
}

static void step(RadCtx* c, const RadBatch* batch) {
    if (!c || !batch) return;
    const int rank = rad_rank(c);
    const int slot = rad_slot(c);
    if (rank < 0 || rank >= MAX_RANKS || slot < 0 || slot >= MAX_SLOTS) {
        rad_step_fail(c, "bailing_ktq: rank or slot out of range");
        return;
    }
    const Model& m = g_model[slot];
    if (!m.op_embed || !m.op_final_norm) {
        rad_step_fail(c, "bailing_ktq: slot is not declared");
        return;
    }
    const int64_t T = batch->n_tok, E = m.g.n_embd;

    if (batch->enc) {
        if (!m.media) {
            rad_step_fail(c, "bailing_ktq: vision encoder pass requested, but no compatible "
                             "vision tower is declared");
            return;
        }
        m.vit.step(c, batch);
        return;
    }
    if (batch->draft_pass) {
        draft_pass(c, m, batch);
        return;
    }

    if (m.op_shared_one) RAD_ISSUE_N(c, m.op_shared_one, T, brows(m.b_sgate, T));

    if (m.tok_bits)
        RAD_ISSUE_N(c, m.op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok),
                    RAD_W(m.w_tok_scale), RAD_W(m.w_tok_table), brows(m.b_x, T));
    else if (m.tok_m)
        RAD_ISSUE_N(c, m.op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok),
                    RAD_W(m.w_tok_suh), RAD_W(m.w_tok_svh), brows(m.b_x, T));
    else
        RAD_ISSUE_N(c, m.op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok),
                    brows(m.b_x, T));
    m.mrows.step(c, batch, m.b_x, T);
    const bool embed_ar_taken =
        m.embed_ar_fused && !m.layers.empty() && !m.layers[0].mla && m.layers[0].kda.arn_embed_at(T);
    if (m.op_embed_ar && !embed_ar_taken)
        RAD_ISSUE_N(c, m.op_embed_ar, T * E, brows(m.b_x, T), RAD_NONE);

    const int64_t pf_h =
        (batch->phase == RAD_PHASE_DECODE && batch->n_tok <= kPrefetchStepRows) ? 1 : INT64_MAX;
    bool pend = false;
    bool pend_ar = false;
    for (size_t i = 0; i < m.layers.size(); ++i) {
        const Layer& l = m.layers[i];
        const bool l0_embed_ar = (i == 0) && embed_ar_taken;
        const bool defer_here = m.defer_add && !l.proj.steered();
        const bool skip_attn_ar = l.dense
            ? (m.defer_add && l.mlp.arn_at(T))
            : (m.defer_add && l.moe_norm.op_arn && ar_wire_is_exact(m.g, T));
        if (l.mla) l.attn.step(c, batch, pend, m.defer_add, pend_ar, skip_attn_ar);
        else       l.kda.step(c, batch, pend, m.defer_add, pend_ar, skip_attn_ar, l0_embed_ar);
        if (l.dense) {
            bool ar_next = false;
            if (defer_here) {
                if (i + 1 < m.layers.size()) {
                    const Layer& nx = m.layers[i + 1];
                    ar_next = nx.mla ? nx.attn.arn_at(T) : nx.kda.arn_at(T);
                } else {
                    ar_next = m.op_final_arn && ar_wire_is_exact(m.g, T);
                }
            }
            const MlpKTQ::Beside pf{ l.op_pf_next, l.pf_next_w, pf_h };
            l.mlp.step(c, batch, m.defer_add, defer_here, ar_next ? nullptr : &pf,
                       skip_attn_ar, ar_next);
            l.proj.step(c, batch, 0, T);
            pend = defer_here;
            pend_ar = ar_next;
        } else {
            const KtqAq* aqi = nullptr;
            if (skip_attn_ar) {
                RAD_ISSUE_N(c, l.moe_norm.op_arn, T, brows(m.b_h, T), brows(m.b_x, T),
                            RAD_W(l.moe_norm.w), brows(m.b_h, T));
            } else {
                aqi = issue_in_norm(c, T, m.defer_add, l.moe_norm.op_add, l.moe_norm.op_addnorm,
                                    l.moe_norm.op_norm, l.moe_norm.aq_in, m.b_x, m.b_h,
                                    l.moe_norm.w);
            }
            const MoeQKTQ::Beside pf{ nullptr, nullptr, l.op_pf_next, l.pf_next_w, pf_h };
            if (!l.op_sh_gu_aq) {
                l.moe.step(c, batch, pf);
            } else if (T <= l.moe.c.rows) {
                BailingSharedSide sd{ c, &m, &l, aqi, nullptr, T, 0 };
                const SideOps so{ &BailingSharedSide::thunk, &sd };
                l.moe.step(c, batch, pf, &so);
                sd.flush();
            } else {
                run_shared_multi_pass(c, m, l, T, aqi);
                l.moe.step(c, batch, pf);
            }
            l.proj.step(c, batch, 0, T);
            pend = defer_here;
            pend_ar = defer_here && l.moe.ar_folded(T, T);
        }
    }

    const rad_buf final_target = m.have_mtp ? m.b_final_hidden : m.b_h;
    if (pend && pend_ar && m.op_final_arn && ar_wire_is_exact(m.g, T)) {
        RAD_ISSUE_N(c, m.op_final_arn, T, brows(m.b_h, T), brows(m.b_x, T), RAD_W(m.w_out_norm),
                    brows(final_target, T));
    } else if (pend && m.op_final_addnorm) {
        RAD_ISSUE(c, m.op_final_addnorm, brows(m.b_x, T), brows(m.b_h, T), RAD_W(m.w_out_norm),
                  brows(final_target, T));
    } else {
        if (pend)
            RAD_ISSUE(c, m.op_final_add, brows(m.b_x, T), brows(m.b_h, T), brows(m.b_x, T));
        RAD_ISSUE(c, m.op_final_norm, brows(m.b_x, T), RAD_W(m.w_out_norm), brows(final_target, T));
    }

    if (batch->n_out > 0) {
        const int64_t n_out = batch->n_out;
        RAD_ISSUE_N(c, m.op_gather, n_out, brows(final_target, T),
                    praw(batch->out_ids, RAD_I32, n_out), brows(m.b_hout, n_out));
        if (m.op_logits_span && n_out <= m.head_span_rows) {
            const int64_t Vr = m.g.n_vocab_all / m.g.world;
            issue_ktq_proj(c, m.op_logits_span, n_out, m.wt_head, m.b_hout, m.b_logits_span);
            RAD_ISSUE_N(c, m.op_logits_gather, n_out * Vr, brows(m.b_logits_span, n_out),
                        brows(m.b_logits, n_out));
        } else {
            issue_ktq_proj(c, m.op_logits, n_out, m.wt_head, m.b_hout, m.b_logits);
        }
    }
}

}  /* namespace bailing_ktq */

#ifndef RAD_ARCH_NO_EXPORTS
extern "C" int rad_plugin_option_count(void) {
    return bailing_ktq::option_count();
}
extern "C" const RadOptionSpec* rad_plugin_option_at(int i) {
    return bailing_ktq::option_at(i);
}
RAD_ARCH_PLUGIN_CLAIMS_NAMED(
    bailing_ktq,
    "bailing_ktq",
    "0.2.0",
    "Ling-3.0 / LingSante (bailing_hybrid): KDA, dense MLA, KTQ MoE",
    {"bailinghybrid", "ktq",  RAD_ARCH_CLAIM_NO_IMPORTS, 0},
    {"bailinghybrid", "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0})
RAD_ARCH_PROBE(bailing_ktq)
RAD_ARCH_MULTI_INSTANCE()
#endif
