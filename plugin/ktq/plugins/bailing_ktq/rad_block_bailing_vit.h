// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance arch/bailing_hybrid and kernels/libr4d (v2.9.0), modified for KTQ.
/* rad_block_bailing_vit.h -- LingSante-3.1-air-VL vision tower (`qwen3_moe_vit` + `linear_proj`).
 *
 * When `vision_config.disable_merger_proj` is true (LingSante-3.1-air-VL), the checkpoint omits
 * `model.visual.merger.linear_fc1/fc2` and projects the post-LayerNorm 2x2-merged patches
 * ([R, merge^2 * width], 4608 wide) into the language model width (`n_embd`, 2560 wide) through
 * a two-layer MLP at `linear_proj.{0,2}.{weight,bias}` with exact GELU between them:
 *
 *   h   = LayerNorm(x) viewed [R, merge^2 * width]
 *   out = linear_proj.2(gelu(linear_proj.0(h)))
 *
 * When `vision_config.disable_merger_proj` is false, this wrapper delegates to stock
 * `rad::arch::VisionTower` when `vision_config.out_hidden_size == model_embd`.
 *
 * Weights are replicated in BF16 (RAD_ACCESS_PER_REQUEST) on every rank, matching VisionTower.
 */
#ifndef RAD_BLOCK_BAILING_VIT_H
#define RAD_BLOCK_BAILING_VIT_H

#include <arch/rad_arch.h>
#include <arch/rad_block_vit.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace bailing_ktq {

using namespace rad::arch;

struct BailingVisionTower {
    bool on = false;
    bool use_linear_proj = false;
    VisionTower std_vit{};

    /* Geometry for the disable_merger_proj + linear_proj path. */
    int64_t depth = 0, width = 0, heads = 0, ff = 0, patch = 0, temporal = 0, chans = 0;
    int64_t merge = 0, side = 0, n_embd = 0, head_dim = 0, patch_dim = 0, P = 0;
    float   eps = 1e-6f, theta = 10000.0f;

    struct Layer {
        rad_weight n1w = 0, n1b = 0, n2w = 0, n2b = 0;
        rad_weight qkv_w = 0, qkv_b = 0, out_w = 0, out_b = 0;
        rad_weight up_w = 0, up_b = 0, down_w = 0, down_b = 0;
        rad_op ln1 = 0, qkv = 0, rope = 0, attn = 0, proj = 0, ln2 = 0, up = 0, down = 0;
    };
    std::vector<Layer> L;
    rad_weight w_patch = 0, b_patch = 0, w_pos = 0;
    rad_weight mn_w = 0, mn_b = 0, p0_w = 0, p0_b = 0, p2_w = 0, p2_b = 0;
    rad_op op_patch = 0, op_pos = 0, op_mln = 0, op_p0 = 0, op_p2 = 0;
    rad_buf b_x = 0, b_h = 0, b_qkv = 0, b_att = 0, b_ff = 0, b_mh = 0, b_mf = 0, b_out = 0;
    char sec[48] = {};

    static bool present(const RadModelMeta* m) {
        return VisionTower::present(m);
    }

    int declare(RadBuilder* b, const RadModelMeta* m, const RadBuildCtx* ctx, Names& nm,
                int64_t model_embd, int first_group, bool gate_weights = true,
                const char* prefix = "model.visual", const char* proj_prefix = "linear_proj") {
        on = false;
        use_linear_proj = false;
        if (!present(m) || ctx->max_enc_patches <= 0) return RAD_OK;

        const bool disable_merger = rad_meta_geti(m, "vision_config.disable_merger_proj", 0) != 0;
        if (!disable_merger) {
            const int64_t vit_out = rad_meta_geti(m, "vision_config.out_hidden_size", 0);
            if (vit_out > 0 && vit_out != model_embd) {
                rad_note(b, "bailing_ktq: vision_config.out_hidden_size (%lld) != hidden_size "
                            "(%lld) without disable_merger_proj; serving text only",
                         (long long)vit_out, (long long)model_embd);
                return RAD_OK;
            }
            RAD_ARCH_TRY(std_vit.declare(b, m, ctx, nm, model_embd, first_group, false,
                                         gate_weights, prefix, false));
            on = std_vit.on;
            return RAD_OK;
        }

        /* Gate on both the vision stem and the linear_proj adapter: a text-only container converted
         * without v.* rows declines vision cleanly rather than failing to load. */
        if (gate_weights) {
            if (map_copy(b, nm.f("v.patch.weight"), nm.ckpt("%s.patch_embed.proj.weight", prefix)) < 0 ||
                map_copy(b, nm.f("v.linear_proj.0.weight"), nm.ckpt("%s.0.weight", proj_prefix)) < 0)
                return RAD_E_INVAL;
            RadEncoding enc_patch{}, enc_proj{};
            if (rad_weight_encoding(b, nm.f("v.patch.weight"), &enc_patch, nullptr, nullptr) != RAD_OK ||
                rad_weight_encoding(b, nm.f("v.linear_proj.0.weight"), &enc_proj, nullptr, nullptr) != RAD_OK) {
                rad_note(b, "bailing_ktq: vision_config names a tower whose weights this container "
                            "does not ship; declaring text-only");
                return RAD_OK;
            }
        }

        depth    = rad_meta_geti(m, "vision_config.depth", 0);
        width    = rad_meta_geti(m, "vision_config.hidden_size", 0);
        heads    = rad_meta_geti(m, "vision_config.num_heads", 0);
        ff       = rad_meta_geti(m, "vision_config.intermediate_size", 0);
        patch    = rad_meta_geti(m, "vision_config.patch_size", 0);
        temporal = rad_meta_geti(m, "vision_config.temporal_patch_size", 0);
        chans    = rad_meta_geti(m, "vision_config.in_channels", 3);
        merge    = rad_meta_geti(m, "vision_config.spatial_merge_size", 0);
        n_embd   = model_embd;
        const int64_t npos = rad_meta_geti(m, "vision_config.num_position_embeddings", 0);
        theta    = (float)rad_meta_getf(m, "vision_config.rope_parameters.rope_theta",
                                        rad_meta_getf(m, "vision_config.rope_theta", 10000.0));
        side = npos > 0 ? (int64_t)std::llround(std::sqrt((double)npos)) : 0;
        if (depth <= 0 || width <= 0 || heads <= 0 || ff <= 0 || patch <= 0 || temporal <= 0 ||
            merge <= 0 || n_embd <= 0 || side <= 0 || side * side != npos || width % heads) {
            std::fprintf(stderr, "radiance: bailing_ktq: incomplete or inconsistent vision_config "
                                 "(depth %lld, hidden %lld, heads %lld, ff %lld, patch %lld, "
                                 "merge %lld, positions %lld)\n",
                         (long long)depth, (long long)width, (long long)heads, (long long)ff,
                         (long long)patch, (long long)merge, (long long)npos);
            return RAD_E_INVAL;
        }
        const char* ds = rad_meta_gets(m, "vision_config.deepstack_visual_indexes", "");
        for (const char* q = ds; q && *q; ++q) {
            if (*q >= '0' && *q <= '9') {
                std::fprintf(stderr, "radiance: bailing_ktq: vision tower declares deepstack "
                                     "taps (%s), which this plugin does not serve\n", ds);
                return RAD_E_UNSUPPORTED;
            }
        }

        const char* act = rad_meta_gets(m, "vision_config.hidden_act", "gelu_pytorch_tanh");
        if (std::strcmp(act, "gelu_pytorch_tanh") && std::strcmp(act, "gelu")) {
            std::fprintf(stderr, "radiance: bailing_ktq: vision_config.hidden_act '%s' is not "
                                 "served\n", act);
            return RAD_E_UNSUPPORTED;
        }
        const char* mlp_act = std::strcmp(act, "gelu") ? "gelu_tanh" : "gelu";
        head_dim  = width / heads;
        patch_dim = chans * temporal * patch * patch;
        if (head_dim % 4) return RAD_E_SHAPE;
        std::snprintf(sec, sizeof sec, "%lld %lld",
                      (long long)(head_dim / 4), (long long)(head_dim / 4));

        const int64_t mm = merge * merge;
        P = ctx->max_enc_patches;
        const int64_t max_seg = P;
        if (ctx->shape_probe) {
            const int64_t r = std::min<int64_t>(P, ctx->max_tok);
            P = std::max<int64_t>(mm, r / mm * mm);
        }
        if (P % mm) return RAD_E_SHAPE;
        const int64_t R = P / mm;
        const int ACC = RAD_ACCESS_PER_REQUEST;

        auto bw = [&](const char* dn, const char* src, uint32_t dt,
                      std::initializer_list<int64_t> shp, RadWeightGroup g) -> rad_weight {
            if (map_copy(b, dn, src) < 0) return 0;
            return decl_w(b, dn, dt, shp, ACC, RAD_SHARD_NONE, g);
        };
        w_patch = gate_weights
            ? decl_w(b, nm.f("v.patch.weight"), RAD_BF16, { width, patch_dim }, ACC,
                     RAD_SHARD_NONE, grp_model())
            : bw(nm.f("v.patch.weight"), nm.ckpt("%s.patch_embed.proj.weight", prefix),
                 RAD_BF16, { width, patch_dim }, grp_model());
        b_patch = bw(nm.f("v.patch.bias"), nm.ckpt("%s.patch_embed.proj.bias", prefix),
                     RAD_BF16, { width }, grp_model());
        w_pos   = bw(nm.f("v.pos.weight"), nm.ckpt("%s.pos_embed.weight", prefix),
                     RAD_BF16, { npos, width }, grp_model());

        L.assign((size_t)depth, Layer{});
        for (int64_t i = 0; i < depth; ++i) {
            Layer& l = L[(size_t)i];
            const RadWeightGroup g = grp_layer(first_group + (int)i);
            const int li = (int)i;
            l.n1w    = bw(nm.f("v.blk.%d.norm1.weight", li), nm.ckpt("%s.blocks.%d.norm1.weight", prefix, li), RAD_BF16, { width }, g);
            l.n1b    = bw(nm.f("v.blk.%d.norm1.bias", li),   nm.ckpt("%s.blocks.%d.norm1.bias", prefix, li),   RAD_BF16, { width }, g);
            l.qkv_w  = bw(nm.f("v.blk.%d.qkv.weight", li),   nm.ckpt("%s.blocks.%d.attn.qkv.weight", prefix, li), RAD_BF16, { 3 * width, width }, g);
            l.qkv_b  = bw(nm.f("v.blk.%d.qkv.bias", li),     nm.ckpt("%s.blocks.%d.attn.qkv.bias", prefix, li),   RAD_BF16, { 3 * width }, g);
            l.out_w  = bw(nm.f("v.blk.%d.proj.weight", li),  nm.ckpt("%s.blocks.%d.attn.proj.weight", prefix, li), RAD_BF16, { width, width }, g);
            l.out_b  = bw(nm.f("v.blk.%d.proj.bias", li),    nm.ckpt("%s.blocks.%d.attn.proj.bias", prefix, li),   RAD_BF16, { width }, g);
            l.n2w    = bw(nm.f("v.blk.%d.norm2.weight", li), nm.ckpt("%s.blocks.%d.norm2.weight", prefix, li), RAD_BF16, { width }, g);
            l.n2b    = bw(nm.f("v.blk.%d.norm2.bias", li),   nm.ckpt("%s.blocks.%d.norm2.bias", prefix, li),   RAD_BF16, { width }, g);
            l.up_w   = bw(nm.f("v.blk.%d.fc1.weight", li),   nm.ckpt("%s.blocks.%d.mlp.linear_fc1.weight", prefix, li), RAD_BF16, { ff, width }, g);
            l.up_b   = bw(nm.f("v.blk.%d.fc1.bias", li),     nm.ckpt("%s.blocks.%d.mlp.linear_fc1.bias", prefix, li),   RAD_BF16, { ff }, g);
            l.down_w = bw(nm.f("v.blk.%d.fc2.weight", li),   nm.ckpt("%s.blocks.%d.mlp.linear_fc2.weight", prefix, li), RAD_BF16, { width, ff }, g);
            l.down_b = bw(nm.f("v.blk.%d.fc2.bias", li),     nm.ckpt("%s.blocks.%d.mlp.linear_fc2.bias", prefix, li),   RAD_BF16, { width }, g);
            if (!l.n1w || !l.n1b || !l.qkv_w || !l.qkv_b || !l.out_w || !l.out_b ||
                !l.n2w || !l.n2b || !l.up_w || !l.up_b || !l.down_w || !l.down_b)
                return RAD_E_INVAL;
        }

        mn_w = bw(nm.f("v.merger.norm.weight"), nm.ckpt("%s.merger.norm.weight", prefix), RAD_BF16, { width }, grp_model());
        mn_b = bw(nm.f("v.merger.norm.bias"),   nm.ckpt("%s.merger.norm.bias", prefix),   RAD_BF16, { width }, grp_model());
        p0_w = gate_weights
            ? decl_w(b, nm.f("v.linear_proj.0.weight"), RAD_BF16, { n_embd, mm * width }, ACC,
                     RAD_SHARD_NONE, grp_model())
            : bw(nm.f("v.linear_proj.0.weight"), nm.ckpt("%s.0.weight", proj_prefix),
                 RAD_BF16, { n_embd, mm * width }, grp_model());
        p0_b = bw(nm.f("v.linear_proj.0.bias"),   nm.ckpt("%s.0.bias", proj_prefix),   RAD_BF16, { n_embd }, grp_model());
        p2_w = bw(nm.f("v.linear_proj.2.weight"), nm.ckpt("%s.2.weight", proj_prefix), RAD_BF16, { n_embd, n_embd }, grp_model());
        p2_b = bw(nm.f("v.linear_proj.2.bias"),   nm.ckpt("%s.2.bias", proj_prefix),   RAD_BF16, { n_embd }, grp_model());
        if (!w_patch || !b_patch || !w_pos || !mn_w || !mn_b || !p0_w || !p0_b || !p2_w || !p2_b)
            return RAD_E_INVAL;

        b_x   = decl_b(b, nm.f("v.x"),   RAD_BF16, { P, width });
        b_h   = decl_b(b, nm.f("v.h"),   RAD_BF16, { P, width });
        b_qkv = decl_b(b, nm.f("v.qkv"), RAD_BF16, { P, 3 * width });
        b_att = decl_b(b, nm.f("v.att"), RAD_BF16, { P, width });
        b_ff  = decl_b(b, nm.f("v.ff"),  RAD_BF16, { P, ff });
        b_mh  = decl_b(b, nm.f("v.mh"),  RAD_BF16, { R, mm * width });
        b_mf  = decl_b(b, nm.f("v.mf"),  RAD_BF16, { R, n_embd });
        b_out = decl_b(b, nm.f("v.out"), RAD_BF16, { R, n_embd });
        if (!b_x || !b_h || !b_qkv || !b_att || !b_ff || !b_mh || !b_mf || !b_out) return RAD_E_INVAL;

        auto gemm = [&](int64_t rows, int64_t N, int64_t K, const char* a, rad_weight w,
                        rad_weight bias) -> rad_op {
            return RAD_OP(b, "gemm_nt_bias",
                          RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                                     RAD_STR("dtype", "bf16"), RAD_STR("act", a)),
                          RAD_WEIGHTS(w, bias));
        };
        auto lnorm = [&](int64_t rows, rad_weight w, rad_weight bias) -> rad_op {
            return RAD_OP(b, "layernorm",
                          RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", width),
                                     RAD_F64("eps", eps), RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(w, bias));
        };

        op_patch = rw(b, gemm(P, width, patch_dim, "none", w_patch, b_patch), {}, { b_x });
        op_pos = rw(b, RAD_OP(b, "grid_embed",
                              RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", width),
                                         RAD_INT("side", side), RAD_STR("dtype", "bf16")),
                              RAD_WEIGHTS(w_pos)),
                    { b_x }, { b_x });
        for (Layer& l : L) {
            l.ln1  = rw(b, lnorm(P, l.n1w, l.n1b), { b_x }, { b_h });
            l.qkv  = rw(b, gemm(P, 3 * width, width, "none", l.qkv_w, l.qkv_b), { b_h }, { b_qkv });
            l.rope = rw(b, RAD_OP(b, "rope",
                                  RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("head_dim", head_dim),
                                             RAD_INT("n_head", heads), RAD_INT("n_head_kv", heads),
                                             RAD_F64("theta", theta), RAD_F64("scale", 1.0),
                                             RAD_STR("mode", "axial"),
                                             RAD_INT("rotary_dim", head_dim),
                                             RAD_STR("sections", sec)),
                                  RAD_NOWEIGHTS),
                        { b_qkv }, { b_qkv });
            l.attn = rw(b, RAD_OP(b, "attn_dense",
                                  RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("head_dim", head_dim),
                                             RAD_INT("gqa", 1), RAD_INT("causal", 0),
                                             RAD_STR("dtype", "bf16"),
                                             RAD_F64("scale", 1.0 / std::sqrt((double)head_dim)),
                                             RAD_INT("max_seqlen", max_seg)),
                                  RAD_NOWEIGHTS),
                        { b_qkv }, { b_att });
            l.proj = rw(b, gemm(P, width, width, "none", l.out_w, l.out_b), { b_att, b_x }, { b_x });
            l.ln2  = rw(b, lnorm(P, l.n2w, l.n2b), { b_x }, { b_h });
            l.up   = rw(b, gemm(P, ff, width, mlp_act, l.up_w, l.up_b), { b_h }, { b_ff });
            l.down = rw(b, gemm(P, width, ff, "none", l.down_w, l.down_b), { b_ff, b_x }, { b_x });
            if (!l.ln1 || !l.qkv || !l.rope || !l.attn || !l.proj || !l.ln2 || !l.up || !l.down)
                return RAD_E_INVAL;
        }
        op_mln = rw(b, lnorm(P, mn_w, mn_b), { b_x }, { b_mh });
        op_p0  = rw(b, gemm(R, n_embd, mm * width, "gelu", p0_w, p0_b), { b_mh }, { b_mf });
        op_p2  = rw(b, gemm(R, n_embd, n_embd, "none", p2_w, p2_b), { b_mf }, { b_out });
        if (!op_patch || !op_pos || !op_mln || !op_p0 || !op_p2) return RAD_E_INVAL;

        if (!ctx->shape_probe) {
            RadEncoderDecl e{};
            e.name        = "vision";
            e.modalities  = RAD_MM_IMAGE | RAD_MM_VIDEO;
            e.patch_dim   = patch_dim;
            e.merge       = mm;
            e.max_patches = P;
            e.n_embd      = n_embd;
            e.out         = b_out;
            RAD_ARCH_TRY(rad_declare_encoder(b, &e));
            rad_note(b, "vision tower (linear_proj): %lld blocks of %lld (%lld heads x %lld), "
                        "ff %lld, patch %lld x %lld x %lld, merge %lld; %lld patches -> %lld rows "
                        "of %lld -> %lld",
                     (long long)depth, (long long)width, (long long)heads, (long long)head_dim,
                     (long long)ff, (long long)temporal, (long long)patch, (long long)patch,
                     (long long)merge, (long long)P, (long long)R, (long long)(mm * width),
                     (long long)n_embd);
        }
        use_linear_proj = true;
        on = true;
        return RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch) const {
        if (!on) {
            rad_step_fail(c, "bailing_ktq: vision encoder pass requested, but no vision tower is "
                             "declared");
            return;
        }
        if (!use_linear_proj) {
            std_vit.step(c, batch);
            return;
        }
        const int64_t Pn = batch->enc_n_patch, S = batch->enc_n_seg;
        const int64_t mm = merge * merge, Rn = Pn / mm;
        if (!(batch->enc & (RAD_MM_IMAGE | RAD_MM_VIDEO)) ||
            Pn <= 0 || Pn > P || Pn % mm || S <= 0 ||
            !batch->enc_pixels || !batch->enc_coord || !batch->enc_cu) {
            rad_step_fail(c, "bailing_ktq: encoder pass exceeds declared patches, is not whole "
                             "merged rows, or lacks staged encoder inputs");
            return;
        }
        const RadOperand pix = praw2(batch->enc_pixels, RAD_BF16, Pn, patch_dim);
        const RadOperand rc  = praw2(batch->enc_coord, RAD_I32, 2, Pn);
        const RadOperand crd = praw2(batch->enc_coord, RAD_I32, 4, Pn);
        const RadOperand cu  = praw(batch->enc_cu, RAD_I32, S + 1);

        RAD_ISSUE_N(c, op_patch, Pn, pix, RAD_W(w_patch), RAD_W(b_patch), RAD_NONE, brows(b_x, Pn));
        RAD_ISSUE_N(c, op_pos, Pn, brows(b_x, Pn), RAD_W(w_pos), crd);
        for (const Layer& l : L) {
            RAD_ISSUE_N(c, l.ln1, Pn, brows(b_x, Pn), RAD_W(l.n1w), RAD_W(l.n1b), brows(b_h, Pn));
            RAD_ISSUE_N(c, l.qkv, Pn, brows(b_h, Pn), RAD_W(l.qkv_w), RAD_W(l.qkv_b), RAD_NONE,
                        brows(b_qkv, Pn));
            RAD_ISSUE_N(c, l.rope, Pn, brows(b_qkv, Pn), rc);
            RAD_ISSUE_N(c, l.attn, Pn,
                        bcol(b_qkv, 0, width, Pn), bcol(b_qkv, width, width, Pn),
                        bcol(b_qkv, 2 * width, width, Pn), cu, brows(b_att, Pn));
            RAD_ISSUE_N(c, l.proj, Pn, brows(b_att, Pn), RAD_W(l.out_w), RAD_W(l.out_b),
                        brows(b_x, Pn), brows(b_x, Pn));
            RAD_ISSUE_N(c, l.ln2, Pn, brows(b_x, Pn), RAD_W(l.n2w), RAD_W(l.n2b), brows(b_h, Pn));
            RAD_ISSUE_N(c, l.up, Pn, brows(b_h, Pn), RAD_W(l.up_w), RAD_W(l.up_b), RAD_NONE,
                        brows(b_ff, Pn));
            RAD_ISSUE_N(c, l.down, Pn, brows(b_ff, Pn), RAD_W(l.down_w), RAD_W(l.down_b),
                        brows(b_x, Pn), brows(b_x, Pn));
        }
        RAD_ISSUE_N(c, op_mln, Pn, brows(b_x, Pn), RAD_W(mn_w), RAD_W(mn_b), brows(b_mh, Rn));
        RAD_ISSUE_N(c, op_p0, Rn, brows(b_mh, Rn), RAD_W(p0_w), RAD_W(p0_b), RAD_NONE,
                    brows(b_mf, Rn));
        RAD_ISSUE_N(c, op_p2, Rn, brows(b_mf, Rn), RAD_W(p2_w), RAD_W(p2_b), RAD_NONE,
                    brows(b_out, Rn));
    }
};

}  /* namespace bailing_ktq */

#endif /* RAD_BLOCK_BAILING_VIT_H */
