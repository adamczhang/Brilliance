// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* museglimmer_ktq_test.cpp -- host graph and step tests for museglimmer_ktq (ABI 53):
 *   - KTQ trunk declarations and steps (8 layers, [sliding RoPE x3, full NoPE], gated attention,
 *     four Gemma-2 centered norms, weightless embed and Q/K norms, final norm + softcap)
 *   - TP2 even sharding and TP4 KV-head replication (2 KV heads over 4 ranks via shard spans)
 *   - KtqAq producer-fused activation quantization (a8g128) and mixed rotated-i8 / BF16 linears
 *   - Optional libr4d_museglimmer fusions, tree verify, FV-A3, and TP2 prefill pipelining
 *   - Hybrid vocabulary edges (embed_ktqi, embed_tq, KtqHostTable i8, ktqi R16 lm_head + span)
 *   - Complete BF16 vision tower with Muse Glimmer 1.5 video_compression_ratio=4 (stock ops)
 *   - Official DFlash-2 drafter (BF16 head and ktqi head + ktqi_rerank) and DFlash-1 fallback
 *   - Multi-instance slot isolation and named refusals */

#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include "ktqi_encoding.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

struct TestWeight {
    std::string name;
    int         m = 48;
    int         cb = KTQI_CB_MAD;
    int         stacked = 0;
    int64_t     rows = 0, cols = 0;
    int         r16 = 0;
    int         i8 = 0;
    bool        has_enc = false;
    RadEncoding enc{};
};

static std::vector<TestWeight> g_weights;

/* Brilliance: the fakes have no rad_same_bf16_matrix (upstream leaves its weak reference null here). */
static bool g_same_head = false;
extern "C" int rad_same_bf16_matrix(RadBuilder*, const char* lhs, const char* rhs, int64_t rows, int64_t cols) {
    return g_same_head && !std::strcmp(lhs, "output.weight") && !std::strcmp(rhs, "dflash.draft_head.weight") &&
           rows == 2048 && cols == 512;
}
static int g_tok_form = 0; /* 0=bf16, >0=embed_tq bits, -m=embed_ktqi rate, -999=host_table i8 */
static int64_t g_tok_rows = 2048, g_tok_cols = 512;

static int make_tok_enc(int form, int64_t rows, int64_t cols, RadEncoding* out) {
    if (form == -999) {
        rad_enc_clear(out);
        rad_enc_copy_str(out->scheme, "affine");
        rad_enc_add_plane(out, "codes", RAD_I8, 1, 1);
        rad_enc_add_plane(out, "scale", RAD_BF16, 1, 128);
        return RAD_OK;
    }
    if (form < 0) return ktqi_encoding_make(-form, KTQI_CB_MAD, 0, rows, cols, out);
    char dt[16];
    std::snprintf(dt, sizeof dt, "u%d", form);
    rad_enc_clear(out);
    rad_enc_copy_str(out->scheme, "affine");
    rad_enc_copy_str(out->transform, "fwht128");
    rad_enc_add_plane(out, "codes", rad_dtype_parse(dt), 1, 1);
    rad_enc_add_plane(out, "scale", RAD_BF16, 1, 128);
    rad_enc_add_table(out, "table", RAD_F32, 1, (int64_t)1 << form);
    return RAD_OK;
}

static int test_weight_encoding(RadBuilder* b, const char* source, RadEncoding* out,
                                int64_t* shape, uint32_t* rank) {
    if (source && g_tok_form != 0 && !std::strcmp(source, "token_embd.weight")) {
        if (shape) { shape[0] = g_tok_rows; shape[1] = g_tok_cols; }
        if (rank) *rank = 2;
        return make_tok_enc(g_tok_form, g_tok_rows, g_tok_cols, out);
    }
    for (const auto& w : g_weights) {
        if (source && w.name == source) {
            if (shape) { shape[0] = w.rows; shape[1] = w.cols; }
            if (rank) *rank = 2;
            if (w.has_enc) {
                *out = w.enc;
                return RAD_OK;
            }
            if (w.i8 == 1) {
                rad_enc_clear(out);
                rad_enc_copy_str(out->scheme, "affine");
                rad_enc_copy_str(out->transform, "fwht128");
                rad_enc_add_plane(out, "codes", RAD_I8, 1, 1);
                rad_enc_add_plane(out, "scale", RAD_BF16, 1, 128);
                return RAD_OK;
            }
            if (w.i8 == 2) {
                rad_enc_clear(out);
                rad_enc_copy_str(out->scheme, "affine");
                rad_enc_copy_str(out->transform, "fwht128");
                rad_enc_add_plane(out, "codes", RAD_I8, 1, 1);
                rad_enc_add_plane(out, "scale", RAD_U8, 1, 256);
                rad_enc_add_plane(out, "scale.1", RAD_BF16, 1, 0);
                return RAD_OK;
            }
            if (w.i8 == 3) {
                rad_enc_clear(out);
                rad_enc_copy_str(out->scheme, "trellis");
                rad_enc_copy_str(out->transform, "fwht128");
                rad_enc_add_plane(out, "codes", RAD_U5, 1, 1);
                const int tp = rad_enc_add_table(out, "trellis", RAD_I8, 256, 1);
                out->plane[tp].block[0] = 1;
                out->plane[tp].block[1] = 1;
                rad_enc_add_table(out, "trellis.mad", RAD_U32, 1, 4);
                rad_enc_add_plane(out, "scale", RAD_F32, 1, 0);
                rad_enc_add_plane(out, "scale.col", RAD_F32, 0, 128);
                return RAD_OK;
            }
            return w.r16 ? ktqi_encoding_make_r16(w.m, w.cb, w.stacked, w.rows, w.cols, out)
                         : ktqi_encoding_make(w.m, w.cb, w.stacked, w.rows, w.cols, out);
        }
    }
    return rad_weight_encoding(b, source, out, shape, rank);
}

#define rad_weight_encoding test_weight_encoding
#include "../museglimmer_ktq.cpp"
#undef rad_weight_encoding

namespace {

constexpr int64_t kLayers = 8;
constexpr int64_t kEmbd   = 512;
constexpr int64_t kHeads  = 8;
constexpr int64_t kKvAll  = 2;
constexpr int64_t kHd     = 128;
constexpr int64_t kFf     = 1024;
constexpr int64_t kVocab  = 2048;

MetaKV muse_meta() {
    RadModelMeta m{};
    m.arch_id    = "museglimmer";
    m.name       = "test-museglimmer-ktq";
    m.quant      = "ktq";
    m.n_layers   = kLayers;
    m.n_embd     = kEmbd;
    m.n_head     = kHeads;
    m.n_head_kv  = kKvAll;
    m.head_dim   = kHd;
    m.n_ff       = kFf;
    m.n_vocab    = kVocab;
    m.rms_eps    = 1e-5f;
    m.rope_theta = 500000.0f;
    MetaKV k(m);
    for (const char* pre : { "", "text_config." }) {
        k.set((std::string(pre) + "sliding_window").c_str(), "2048")
         .set((std::string(pre) + "qk_scale_factor").c_str(), "3.87")
         .set((std::string(pre) + "post_norm_eps").c_str(), "1e-8")
         .set((std::string(pre) + "output_multiplier").c_str(), "0.19611613513818404")
         .set((std::string(pre) + "final_logit_softcapping").c_str(), "20")
         .set((std::string(pre) + "rope_parameters.rope_theta").c_str(), "500000")
         .set((std::string(pre) + "rope_parameters.rope_type").c_str(), "default")
         .set((std::string(pre) + "layer_types").c_str(),
              "sliding_attention sliding_attention sliding_attention full_attention "
              "sliding_attention sliding_attention sliding_attention full_attention")
         .set((std::string(pre) + "layer_rope_theta").c_str(),
              "500000 500000 500000 0 500000 500000 500000 0");
    }
    return k;
}

MetaKV with_vision(MetaKV k, int vcr = 1) {
    k.set("vision_config.model_type", "muse_glimmer_vision")
     .set("vision_config.num_hidden_layers", "4")
     .set("vision_config.hidden_size", "96")
     .set("vision_config.num_attention_heads", "8")
     .set("vision_config.intermediate_size", "256")
     .set("vision_config.patch_size", "14")
     .set("vision_config.patch_temporal", "2")
     .set("vision_config.merge_size", "2")
     .set("vision_config.pos_emb_height", "4")
     .set("vision_config.pos_emb_width", "4")
     .set("vision_config.layer_norm_eps", "1e-05")
     .set("vision_config.hidden_act", "gelu")
     .set("vision_config.rope_parameters.rope_type", "axial")
     .set("vision_config.rope_parameters.rope_theta", "10000")
     .set("vision_config.layer_types",
          "window_attention window_attention window_attention full_attention")
     .set("vision_config.use_ij_pos_encoding", "true")
     .set("projector_hidden_size", "128")
     .set("projector_hidden_act", "gelu")
     .set("out_hidden_size", "384");
    if (vcr != 1)
        k.set("vision_config.video_compression_ratio", std::to_string(vcr).c_str());
    return k;
}

MetaKV with_dflash2(MetaKV k) {
    k.set("draft.architectures", "DFlash2DraftModel")
     .set("draft.num_hidden_layers", "2")
     .set("draft.hidden_size", std::to_string(kEmbd).c_str())
     .set("draft.intermediate_size", "512")
     .set("draft.num_attention_heads", std::to_string(kHeads).c_str())
     .set("draft.num_key_value_heads", std::to_string(kKvAll).c_str())
     .set("draft.head_dim", std::to_string(kHd).c_str())
     .set("draft.rms_norm_eps", "1e-5")
     .set("draft.rope_theta", "500000")
     .set("draft.is_causal", "0")
     .set("draft.use_sliding_window", "1")
     .set("draft.sliding_window", "2048")
     .set("draft.dflash_config.block_size", "16")
     .set("draft.dflash_config.mask_token_id", "1")
     .set("draft.dflash_config.conv_kernel_size", "2")
     .set("draft.dflash_config.conv_group_size", "16")
     .set("draft.dflash_config.selector_rank", "64")
     .set("draft.dflash_config.selector_top_k", "16")
     .set("draft.target_layer_ids", "1 5");
    return k;
}

void add_dflash2_i8_weights(int i8_kind = 1, int64_t df_ff = 512, int64_t heads = kHeads) {
    const int64_t qd = heads * kHd;
    const int64_t kvd = kKvAll * kHd;
    g_weights.push_back({ "dflash.fc.weight", 0, 0, 0, kEmbd, 2 * kEmbd, 0, i8_kind });
    for (int l = 0; l < 2; ++l) {
        auto add = [&](const char* suf, int stacked, int64_t r, int64_t c) {
            g_weights.push_back({ "dflash.blk." + std::to_string(l) + "." + suf + ".weight",
                                  0, 0, stacked, r, c, 0, i8_kind });
        };
        add("attn_q",      0, qd,        kEmbd);
        add("attn_k",      0, kvd,       kEmbd);
        add("attn_v",      0, kvd,       kEmbd);
        add("attn_output", 0, kEmbd,     qd);
        add("ffn_gate_up", 1, 2 * df_ff, kEmbd);
        add("ffn_down",    0, kEmbd,     df_ff);
    }
}

void fill_ktq_trunk(int m = 64) {
    g_weights.clear();
    g_tok_form = 0;
    const int64_t qd = kHeads * kHd;
    const int64_t kvd = kKvAll * kHd;
    for (int l = 0; l < kLayers; ++l) {
        auto add = [&](const char* suf, int stacked, int64_t r, int64_t c) {
            g_weights.push_back({ "blk." + std::to_string(l) + "." + suf + ".weight",
                                  m, KTQI_CB_MAD, stacked, r, c, 0, 0 });
        };
        add("attn_q",      0, qd,     kEmbd);
        add("attn_gate",   0, qd,     kEmbd);
        add("attn_k",      0, kvd,    kEmbd);
        add("attn_v",      0, kvd,    kEmbd);
        add("attn_output", 0, kEmbd,  qd);
        add("ffn_gate_up", 1, 2*kFf,  kEmbd);
        add("ffn_down",    0, kEmbd,  kFf);
    }
}

/* GQA16 trunk fixture shared by the tier-1 opt path test and the issue #64 KV dtype test. */
void fill_gqa16_trunk(int m_rate = 48) {
    g_weights.clear();
    for (int l = 0; l < kLayers; ++l) {
        char buf[64];
        auto add = [&](const char* fmt, int64_t r, int64_t c, int stk) {
            std::snprintf(buf, sizeof buf, fmt, l);
            g_weights.push_back({ buf, m_rate, KTQI_CB_MAD, stk, r, c, 0, 0 });
        };
        add("blk.%d.attn_q.weight",      32 * kHd, kEmbd, 0);
        add("blk.%d.attn_gate.weight",   32 * kHd, kEmbd, 0);
        add("blk.%d.attn_k.weight",      kKvAll * kHd, kEmbd, 0);
        add("blk.%d.attn_v.weight",      kKvAll * kHd, kEmbd, 0);
        add("blk.%d.attn_output.weight", kEmbd, 32 * kHd, 0);
        add("blk.%d.ffn_gate_up.weight", 2 * kFf, kEmbd, 1);
        add("blk.%d.ffn_down.weight",    kEmbd, kFf, 0);
    }
}

std::string param_s(const RecOp& op, const char* key) {
    for (const auto& p : op.p)
        if (p.key == key) return p.sval;
    return "";
}

long long param_i(const RecOp& op, const char* key, long long dflt = -1) {
    for (const auto& p : op.p)
        if (p.key == key) return p.ival;
    return dflt;
}

double param_d(const RecOp& op, const char* key, double dflt = -1.0) {
    for (const auto& p : op.p)
        if (p.key == key) return p.dval;
    return dflt;
}

int count_issued(const RadBuilder& b, const RadCtx& c, const char* op_name) {
    int n = 0;
    for (const auto& is : c.issues) {
        const RecOp* ro = b.op_of(is.op);
        if (ro && ro->op == op_name) ++n;
    }
    return n;
}

void test_ktq_trunk_declares_and_steps() {
    std::printf("[TEST] KTQ trunk declares 56 ktqi_dense ops, 2 KV groups, gated attn, double norms...\n");
    fill_ktq_trunk(64);
    MetaKV mk = muse_meta();
    const RadModelMeta* meta = mk.meta();
    RadBuilder b;
    RadBuildCtx ctx = build_ctx(0, 1);
    assert(museglimmer_ktq::declare(&b, meta, &ctx) == RAD_OK);

    assert(count_op(b, "ktqi_dense") == 56);
    assert(count_op(b, "gemm_nt") == 0);
    assert(count_op(b, "sigmoid") == 8);
    assert(count_op(b, "mul") == 8);
    assert(count_op(b, "silu_mul") == 8);
    assert(count_op(b, "rope") == 12);  /* 6 sliding layers * (Q + K), 2 full NoPE layers */
    assert(count_op(b, "logits_gemm") == 1);
    assert(count_op(b, "logit_softcap") == 1);
    assert(b.kv_groups.size() == 2);
    assert(b.kv_groups[0].d.kind == RAD_KV_WINDOW && b.kv_groups[0].d.window == 2048);
    assert(b.kv_groups[1].d.kind == RAD_KV_FULL);
    assert(b.binds.size() == 8);
    for (int l = 0; l < 8; ++l)
        assert(b.binds[(size_t)l].second == (rad_kvgroup)((l % 4 == 3) ? 2 : 1));

    /* Check QK norm mult=3.87 and final norm mult=output_multiplier, wadd=0. */
    int qn_mult = 0, centered_pre = 0, centered_post = 0, final_plain = 0;
    for (const auto& op : b.ops) {
        if (op.op != "rmsnorm") continue;
        const double mult = param_d(op, "mult", -1.0);
        const double wadd = param_d(op, "wadd", -1.0);
        const double eps  = param_d(op, "eps", -1.0);
        if (std::fabs(mult - 3.87) < 1e-4) ++qn_mult;
        if (std::fabs(wadd - 1.0) < 1e-6 && std::fabs(eps - 1e-5) < 1e-9) ++centered_pre;
        if (std::fabs(wadd - 1.0) < 1e-6 && std::fabs(eps - 1e-8) < 1e-11) ++centered_post;
        if (std::fabs(wadd - 0.0) < 1e-6 && std::fabs(mult - 0.19611613513818404) < 1e-5) ++final_plain;
    }
    assert(qn_mult == 8);
    assert(centered_pre == 16);
    assert(centered_post == 16);
    assert(final_plain == 1);

    /* Run a trunk step and validate liveness/lint (act="f16" uses KtqAq form="f16" -> 0 ktqi_nt_prep). */
    auto pk = kit(b, { 4 }, {});
    auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 1);
    assert(passes.size() == 1);
    assert(passes[0]->step_fail.empty());
    assert(report_lint(lint_step(b, view(passes))) == 0);
    assert(count_issued(b, *passes[0], "ktqi_dense") == 56);
    assert(count_issued(b, *passes[0], "ktqi_nt_prep") == 0);
    assert(count_issued(b, *passes[0], "muse_sandwich_norm_rot") == 2 * kLayers - 1);
    assert(count_issued(b, *passes[0], "ktqi_actq") == 2 * kLayers + 1);  /* L0 attn + L*o + L*down */
    assert(count_issued(b, *passes[0], "muse_logits_gemm_softcap") == 1);
    assert(count_issued(b, *passes[0], "logits_gemm") == 0);
    assert(count_issued(b, *passes[0], "logit_softcap") == 0);
    std::printf("  -> OK\n");
}

void test_tp2_and_tp4_kv_replication() {
    std::printf("[TEST] TP2 even split and TP4 KV-head replication (2 KV heads across 4 ranks)...\n");
    fill_ktq_trunk(48);
    MetaKV mk = muse_meta();
    const RadModelMeta* meta = mk.meta();

    for (int world : { 2, 4 }) {
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(rank, world);
            assert(museglimmer_ktq::declare(&b, meta, &ctx) == RAD_OK);
            assert(count_op(b, "ktqi_dense") == 56);
            assert(count_op(b, "all_reduce") == 17);  /* 1 embed + 8 attn + 8 ffn */

            int spanned_kv = 0;
            for (const auto& w : b.weights) {
                if (w.name.find(".attn_k.weight.record") != std::string::npos ||
                    w.name.find(".attn_v.weight.record") != std::string::npos) {
                    if (world == 4) {
                        const int64_t want_lo = ((rank / 2) * kHd) / 16;
                        const int64_t want_hi = want_lo + kHd / 16;
                        assert(w.span_set && w.span_lo == want_lo && w.span_hi == want_hi);
                        ++spanned_kv;
                    } else {
                        assert(!w.span_set);
                    }
                }
            }
            if (world == 4) assert(spanned_kv == 16);  /* 8 layers * (k + v) */
        }
    }
    std::printf("  -> OK\n");
}

void test_aq_and_mixed_i8_bf16() {
    std::printf("[TEST] KtqAq producer fusion (sigmoid_mul + sandwich post_eps=1e-8) and mixed i8/BF16...\n");
    fill_ktq_trunk(64);
    MetaKV mk = muse_meta();
    mk.set("ktq.act.*", "a8g128");
    RadBuilder b;
    /* Keep libr4d_museglimmer ops absent here to test pure ktqi + stock path. */
    b.undeclared.insert("muse_rope_table");
    b.undeclared.insert("muse_qk_norm_rope_kv");
    b.undeclared.insert("muse_attn_paged_gate");
    b.undeclared.insert("muse_attn_paged_gate_tree");
    b.undeclared.insert("muse_sigmoid_mul");
    b.undeclared.insert("muse_post_norm_add");
    b.undeclared.insert("muse_sandwich_norm");
    b.undeclared.insert("muse_ar_post_norm_add");
    b.undeclared.insert("muse_ar_sandwich_norm");
    b.undeclared.insert("muse_logits_gemm_softcap");
    RadBuildCtx ctx = build_ctx(0, 1);
    ctx.max_spec = 15;
    assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
    assert(count_op(b, "ktqi_actq") >= 40);

    int n_sigmul = 0, n_sw_post_eps = 0;
    for (const auto& op : b.ops) {
        if (op.op != "ktqi_actq") continue;
        if (param_s(op, "pre") == "sigmoid_mul") ++n_sigmul;
        if (param_i(op, "post", 0) == 1 && std::fabs(param_d(op, "post_eps", 0.0) - 1e-8) < 1e-11)
            ++n_sw_post_eps;
    }
    assert(n_sigmul >= 8);
    assert(n_sw_post_eps >= 15);  /* 8 attn->ffn + 7 ffn->next */

    /* Step at T=1 (xb sandwich + sigmoid_mul), T=16 (form="f16" sandwich + sigmoid_mul), and T=200 (prefill A8). */
    for (int T : { 1, 16, 200 }) {
        auto pk = (T == 200) ? kit(b, {}, { 200 }) : kit(b, { T }, {});
        auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 1);
        assert(passes.size() == 1 && passes[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(passes))) == 0);
        /* All 8 sigmoid+mul and 15 inter-block sandwiches fold into ktqi_actq across T=1, 16, and 200. */
        assert(count_issued(b, *passes[0], "ktqi_nt_prep") == 0);
        assert(count_issued(b, *passes[0], "sigmoid") == 0);
        assert(count_issued(b, *passes[0], "mul") == 0);
        assert(count_issued(b, *passes[0], "add") == 1);  /* only final layer close */
        /* Without libr4d_museglimmer, tail falls back cleanly to stock logits_gemm + logit_softcap. */
        assert(count_issued(b, *passes[0], "logits_gemm") == 1);
        assert(count_issued(b, *passes[0], "logit_softcap") == 1);
    }

    /* Mixed container: layer 0 attn_q..v rotated i8, layer 1 BF16, rest KTQ. */
    fill_ktq_trunk(48);
    for (auto& w : g_weights) {
        if (w.name.rfind("blk.0.attn_", 0) == 0 && w.name.find("output") == std::string::npos)
            w.i8 = 1;
    }
    g_weights.erase(
        std::remove_if(g_weights.begin(), g_weights.end(),
                       [](const TestWeight& w) { return w.name.rfind("blk.1.", 0) == 0; }),
        g_weights.end());
    RadBuilder b2;
    MetaKV mk2 = muse_meta();
    assert(museglimmer_ktq::declare(&b2, mk2.meta(), &ctx) == RAD_OK);
    assert(count_op(b2, "gemm_nt") == 7);
    assert(count_op(b2, "gemm_nt_q") == 4);
    assert(count_op(b2, "ktqi_dense") == 45);
    std::printf("  -> OK\n");
}

void test_libr4d_museglimmer_fusions_tp1_tp2() {
    std::printf("[TEST] Optional libr4d_museglimmer fusions on TP1, TP2 & TP4 (T=1, 16, 32, 128, 200) + taps...\n");
    fill_ktq_trunk(64);
    add_dflash2_i8_weights();
    MetaKV mk = with_dflash2(muse_meta());
    mk.set("ktq.act.*", "a8g128");

    for (int world : { 1, 2, 4 }) {
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, world);
        ctx.max_spec = 15;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        assert(count_op(b, "muse_rope_table") == 1);
        assert(count_op(b, "muse_qk_norm_rope_kv") == kLayers);
        assert(count_op(b, "muse_sigmoid_mul") == kLayers);
        assert(count_op(b, "muse_sandwich_norm") == 2 * kLayers - 1);
        /* Every libr4d_museglimmer fusion op must be declared optional to avoid startup holes. */
        for (const auto& op : b.ops) {
            if (op.op.rfind("muse_", 0) == 0) assert(op.optional);
        }
        if (world == 2 || world == 4) {
            assert(count_op(b, "muse_ar_post_norm_add") == 2 * kLayers);
            assert(count_op(b, "muse_ar_sandwich_norm") == 2 * kLayers - 1);
            assert(count_op(b, "muse_ar_sandwich_norm_rot") == 2 * kLayers - 1);
        } else {
            assert(count_op(b, "muse_ar_post_norm_add") == 0);
            assert(count_op(b, "muse_ar_sandwich_norm") == 0);
            assert(count_op(b, "muse_ar_sandwich_norm_rot") == 0);
        }

        for (int T : { 1, 16, 32, 128, 200 }) {
            auto pk = (T == 200) ? kit(b, {}, { 200 })
                    : (T == 128) ? kit(b, { 16, 16, 16, 16, 16, 16, 16, 16 }, {})
                    : (T == 32)  ? kit(b, { 16, 16 }, {})
                                 : kit(b, { T }, {});
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
            assert(count_issued(b, *passes[0], "muse_rope_table") == 1);
            assert(count_issued(b, *passes[0], "muse_qk_norm_rope_kv") == kLayers);
            assert(count_issued(b, *passes[0], "kv_store") == 0);
            assert(count_issued(b, *passes[0], "rope") == 0);
            if (T == 16) {
                /* DFlash-2 verify T=16 (form="f16" band): zero unfused sigmoid/mul/add;
                 * TP1 folds into ktqi_actq(form="f16"), TP2/TP4 fold AR+sandwich+rot! */
                assert(count_issued(b, *passes[0], "sigmoid") == 0);
                assert(count_issued(b, *passes[0], "mul") == 0);
                assert(count_issued(b, *passes[0], "add") == 0);
                if (world == 1) {
                    assert(count_issued(b, *passes[0], "muse_sandwich_norm_rot") == 2 * kLayers - 1);
                    assert(count_issued(b, *passes[0], "ktqi_actq") == 2 * kLayers + 1);
                    assert(count_issued(b, *passes[0], "muse_post_norm_add") == 1);
                } else {
                    assert(count_issued(b, *passes[0], "muse_ar_sandwich_norm_rot") == 2 * kLayers - 1);
                    assert(count_issued(b, *passes[0], "muse_ar_post_norm_add") == 1);
                    /* Only the embed all_reduce remains un-fused on TP2/TP4 T=16. */
                    assert(count_issued(b, *passes[0], "all_reduce") == 1);
                }
            } else if ((world == 2 || world == 4) && (T == 1 || T == 32 || T == 128)) {
                /* TP2/TP4 T=1, 32, or 128 (KtqAq active): all 16 trunk ARs use muse_ar_post_norm_add. */
                assert(count_issued(b, *passes[0], "muse_ar_post_norm_add") == 2 * kLayers);
                assert(count_issued(b, *passes[0], "all_reduce") == 1);  /* embed only */
            } else if ((world == 2 || world == 4) && T == 200) {
                /* T=200 > kMuseArMaxM (128): layers 0..L-2 fall back to stock all_reduce;
                 * last layer FV-A3 narrows to R=n_out=1 <= 128 and still uses muse_ar_post_norm_add. */
                assert(count_issued(b, *passes[0], "muse_ar_post_norm_add") == 2);
                assert(count_issued(b, *passes[0], "muse_ar_sandwich_norm") == 0);
                assert(count_issued(b, *passes[0], "all_reduce") == 1 + 2 * (kLayers - 1));
            }
        }
    }
    std::printf("  -> OK\n");
}

void test_hybrid_vocab_edges() {
    std::printf("[TEST] Hybrid token_embd (embed_ktqi / embed_tq / KtqHostTable) and ktqi R16 head...\n");
    MetaKV mk = muse_meta();
    for (int form : { -48, 4, -999 }) {
        fill_ktq_trunk(48);
        g_tok_form = form;
        g_tok_rows = kVocab;
        g_tok_cols = kEmbd;
        g_weights.push_back({ "output.weight", 64, KTQI_CB_MAD, 0, kVocab, kEmbd, 1, 0 });
        for (int rank : { 0, 1 }) {
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(rank, 2);
            assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
            if (form == -48) assert(count_op(b, "embed_ktqi") == 1);
            if (form == 4)   assert(count_op(b, "embed_tq") == 1);
            if (form == -999) assert(count_op(b, "embed_lookup_planes") == 1);
            /* R16 head at TP2 declares whole ktqi_dense + span ktqi_dense + all_gather (row=Vr/8). */
            assert(count_op(b, "logits_gemm") == 0);
            assert(count_op(b, "ktqi_dense") == 58);
            assert(count_op(b, "all_gather") == 1);
            for (const auto& op : b.ops) {
                if (op.op == "all_gather")
                    assert(param_i(op, "row", -1) == (kVocab / 2) / 8);
            }
        }
    }
    g_tok_form = 0;
    std::printf("  -> OK\n");
}

void test_vision_1_5_video_compression() {
    std::printf("[TEST] Vision tower with Muse Glimmer 1.5 video_compression_ratio=4 (stock ops)...\n");
    fill_ktq_trunk(48);
    MetaKV mk = with_vision(muse_meta(), 4);
    RadBuildCtx ctx = build_ctx(0, 1);
    ctx.max_enc_patches = 64;

    RadBuilder b;
    assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
    assert(b.encoder.merge == 4);
    /* Zero-new-op compressed video: 2 pixtral_merge ops + 1 pool_cols(k=4) op. */
    assert(count_op(b, "pixtral_merge") == 2);
    assert(count_op(b, "pool_cols") == 1);
    assert(count_op(b, "pixtral_pool_merge") == 0);

    std::vector<uint16_t> pix(16 * 3 * 2 * 14 * 14, 0);
    std::vector<int32_t> crd(4 * 16, 0);
    std::vector<int32_t> cu = { 0, 16 };
    std::vector<int32_t> sh = { 4 }, sw = { 4 };

    /* 1. Still image pass: single pixtral_merge, no pool_cols. */
    RadBatch b_img{};
    b_img.enc = RAD_MM_IMAGE;
    b_img.enc_n_patch = 16;
    b_img.enc_n_seg = 1;
    b_img.enc_pixels = pix.data();
    b_img.enc_coord = crd.data();
    b_img.enc_cu = cu.data();
    b_img.enc_seg_h = sh.data();
    b_img.enc_seg_w = sw.data();
    RadCtx c_img{};
    c_img.b = &b;
    c_img.batch = &b_img;
    museglimmer_ktq::step(&c_img, &b_img);
    assert(c_img.step_fail.empty());
    assert(count_issued(b, c_img, "pixtral_merge") == 1);
    assert(count_issued(b, c_img, "pool_cols") == 0);

    /* 2. Compressed video pass: pixtral_merge -> pool_cols -> stage v.vcrd -> pixtral_merge. */
    RadBatch b_vid = b_img;
    b_vid.enc = RAD_MM_VIDEO;
    RadCtx c_vid{};
    c_vid.b = &b;
    c_vid.batch = &b_vid;
    museglimmer_ktq::step(&c_vid, &b_vid);
    assert(c_vid.step_fail.empty());
    assert(count_issued(b, c_vid, "pixtral_merge") == 2);
    assert(count_issued(b, c_vid, "pool_cols") == 1);

    /* 3. Legacy combined-mask compatibility: older runtimes pass encoder.modalities
     * (RAD_MM_IMAGE | RAD_MM_VIDEO) on image passes; fall back to 2x2 image merge. */
    RadBatch b_v210 = b_img;
    b_v210.enc = RAD_MM_IMAGE | RAD_MM_VIDEO;
    RadCtx c_v210{};
    c_v210.b = &b;
    c_v210.batch = &b_v210;
    museglimmer_ktq::step(&c_v210, &b_v210);
    assert(c_v210.step_fail.empty());
    assert(count_issued(b, c_v210, "pixtral_merge") == 1);
    assert(count_issued(b, c_v210, "pool_cols") == 0);

    /* 4. Segment grid not divisible by merge * pool_factor rejected upfront with 0 ops issued. */
    std::vector<int32_t> bad_sh = { 2 }, bad_sw = { 8 };
    RadBatch b_bad = b_vid;
    b_bad.enc_seg_h = bad_sh.data();
    b_bad.enc_seg_w = bad_sw.data();
    RadCtx c_bad{};
    c_bad.b = &b;
    c_bad.batch = &b_bad;
    museglimmer_ktq::step(&c_bad, &b_bad);
    assert(!c_bad.step_fail.empty());
    assert(c_bad.issues.empty());
    std::printf("  -> OK\n");
}

void test_dflash2_drafter() {
    std::printf("[TEST] Official DFlash-2 drafter (BF16 / i8 head logit_rerank and ktqi_rerank)...\n");
    MetaKV mk = with_dflash2(muse_meta());

    /* 1. BF16 lm_head: o.rerank_bf16 = true enables logit_rerank (R=32) at TP1, TP2, and TP4. */
    for (int world : { 1, 2, 4 }) {
        fill_ktq_trunk(48);
        add_dflash2_i8_weights();
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, world);
        ctx.max_spec = 15;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        assert(b.drafter.kind == RAD_DRAFT_BLOCK);
        assert(b.drafter.depth == 15);
        assert(count_op(b, "logit_rerank") == 1);
        assert(count_op(b, "ktqi_rerank") == 0);
        for (const auto& op : b.ops) {
            if (op.op == "logit_rerank")
                assert(param_i(op, "R", -1) == 32);
        }
    }

    /* 2. i8 lm_head: declares logit_rerank (R=32) at TP1, TP2, and TP4. */
    for (int world : { 1, 2, 4 }) {
        fill_ktq_trunk(48);
        add_dflash2_i8_weights();
        g_weights.push_back({ "output.weight", 0, 0, 0, kVocab, kEmbd, 0, 1 });
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, world);
        ctx.max_spec = 15;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        assert(b.drafter.kind == RAD_DRAFT_BLOCK);
        assert(count_op(b, "logit_rerank") == 1);
        assert(count_op(b, "ktqi_rerank") == 0);
    }

    /* 3. ktqi lm_head: activates ktqi_rerank (and not stock logit_rerank) on DFlash2. */
    {
        fill_ktq_trunk(48);
        add_dflash2_i8_weights();
        g_weights.push_back({ "output.weight", 64, KTQI_CB_MAD, 0, kVocab, kEmbd, 1, 0 });
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 15;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        assert(b.drafter.kind == RAD_DRAFT_BLOCK);
        assert(count_op(b, "ktqi_rerank") == 1);
        assert(count_op(b, "logit_rerank") == 0);
    }
    std::printf("  -> OK\n");
}

void test_mixed_bf16_kv_attention_group() {
    std::printf("[TEST] Mixed BF16 k_proj/v_proj + KTQ q_proj/gate_proj (f16 prep_attn & a8g128 aq_attn)...\n");

    auto fill_mixed_bf16_kv_trunk = [&](int m_rate) {
        g_weights.clear();
        for (int l = 0; l < kLayers; ++l) {
            char buf[64];
            auto add = [&](const char* fmt, int64_t r, int64_t c, int stk) {
                std::snprintf(buf, sizeof buf, fmt, l);
                g_weights.push_back({ buf, m_rate, KTQI_CB_MAD, stk, r, c, 0, 0 });
            };
            add("blk.%d.attn_q.weight",      32 * kHd, kEmbd, 0);
            add("blk.%d.attn_gate.weight",   32 * kHd, kEmbd, 0);
            /* blk.%d.attn_k.weight and blk.%d.attn_v.weight intentionally omitted -> BF16 fallback. */
            add("blk.%d.attn_output.weight", kEmbd, 32 * kHd, 0);
            add("blk.%d.ffn_gate_up.weight", 2 * kFf, kEmbd, 1);
            add("blk.%d.ffn_down.weight",    kEmbd, kFf, 0);
        }
    };

    /* 1. Explicit f16 activation mode (RADIANCE_KTQ_PREFILL=off): KtqAq form="f16" activates for decode/verify
     * M <= 128 (2 planes: q + gate, emitting m.b_h for BF16 k/v), while ktqi_nt_prep covers prefill M > 128. */
    for (int world : { 1, 2, 4 }) {
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        fill_mixed_bf16_kv_trunk(48);
        add_dflash2_i8_weights();
        MetaKV mk = with_dflash2(muse_meta());
        mk.m.n_head = 32;
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, world);
        ctx.max_tok = 1024;
        ctx.max_spec = 15;
        ctx.tp_wire_lossy = 0;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        assert(count_op(b, "ktqi_nt_prep") == 6 * kLayers - 2);
        assert(count_op(b, "ktqi_actq") > 0);
        assert(count_op(b, "gemm_nt") >= 2 * kLayers);  /* trunk k/v + DFlash-2 conv/selector */
        assert(count_op(b, "ktqi_dense") == 5 * kLayers);
        if (world > 1) assert(count_op(b, "muse_ar_sandwich_norm_rot") == 2 * kLayers - 1);

        for (int T : { 1, 16, 128, 1024 }) {
            auto pk = (T >= 128) ? kit(b, {}, { T }) : kit(b, { T }, {});
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
            if (T < 1024 || world == 1)
                assert(count_issued(b, *passes[0], "gemm_nt") == 2 * kLayers);
            else
                assert(count_issued(b, *passes[0], "gemm_nt") >= 2 * kLayers);
            if (world > 1 && T <= 128)
                assert(count_issued(b, *passes[0], "muse_ar_sandwich_norm_rot") == 2 * kLayers - 1);
            if (T <= 32)
                assert(count_issued(b, *passes[0], "muse_attn_paged_gate_rot") == kLayers);
        }
        /* FV-A3 mid-chunk prefill (n_out == 0): last layer runs BF16 k_proj/v_proj cleanly. */
        {
            auto pk = kit(b, {}, { 128 });
            pk->b.n_out = 0;
            pk->b.out_ids = nullptr;
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
        }
    }

    /* 2. a8g128 activation mode with BF16 k_proj/v_proj: ktq_act_same accepts mixed group,
     * aq_attn emits m.b_h alongside m.aq (and covers T=2..16 via form="f16", so ktqi_nt_prep==0),
     * and all steps lint with 0 errors. */
    for (int world : { 1, 4 }) {
        fill_mixed_bf16_kv_trunk(48);
        add_dflash2_i8_weights();
        MetaKV mk = with_dflash2(muse_meta());
        mk.m.n_head = 32;
        mk.set("ktq.act.*", "a8g128");
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, world);
        ctx.max_tok = 1024;
        ctx.max_spec = 15;
        ctx.tp_wire_lossy = 0;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        assert(count_op(b, "ktqi_actq") > 0);
        assert(count_op(b, "ktqi_nt_prep") == 0);
        assert(count_op(b, "gemm_nt") >= 2 * kLayers);

        for (int T : { 1, 16, 128, 200, 1024 }) {
            auto pk = (T >= 128) ? kit(b, {}, { T }) : kit(b, { T }, {});
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
            if (T < 1024 || world == 1)
                assert(count_issued(b, *passes[0], "gemm_nt") == 2 * kLayers);
            else
                assert(count_issued(b, *passes[0], "gemm_nt") >= 2 * kLayers);
        }
        /* FV-A3 mid-chunk prefill (n_out == 0) at T=200 (aq_attn active -> populates m.b_h for BF16 k/v). */
        {
            auto pk = kit(b, {}, { 200 });
            pk->b.n_out = 0;
            pk->b.out_ids = nullptr;
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
        }
    }

    /* 3. Mixed f16 (q_proj/gate_proj) + a8g128 (k_proj/v_proj) attention group: aq_attn stays off,
     * 2-plane fused prep_attn covers q_proj+gate_proj across all T and emits normalized m.b_h for a8g128 k/v. */
    for (int world : { 1, 4 }) {
        fill_mixed_bf16_kv_trunk(48);
        for (int l = 0; l < kLayers; ++l) {
            char b0[64], b1[64];
            std::snprintf(b0, sizeof b0, "blk.%d.attn_k.weight", l);
            std::snprintf(b1, sizeof b1, "blk.%d.attn_v.weight", l);
            g_weights.push_back({ b0, 48, KTQI_CB_MAD, 0, 2 * kHd, kEmbd, 0, 0 });
            g_weights.push_back({ b1, 48, KTQI_CB_MAD, 0, 2 * kHd, kEmbd, 0, 0 });
        }
        add_dflash2_i8_weights();
        MetaKV mk = with_dflash2(muse_meta());
        mk.m.n_head = 32;
        for (int l = 0; l < kLayers; ++l) {
            mk.set(("ktq.act.blk." + std::to_string(l) + ".attn_k.weight").c_str(), "a8g128");
            mk.set(("ktq.act.blk." + std::to_string(l) + ".attn_v.weight").c_str(), "a8g128");
        }
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, world);
        ctx.max_tok = 1024;
        ctx.max_spec = 15;
        ctx.tp_wire_lossy = 0;
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        assert(count_op(b, "ktqi_nt_prep") == 6 * kLayers - 2);
        for (int l = 0; l < kLayers; ++l) {
            const auto& lay = museglimmer_ktq::g_model[0].layers[(size_t)l];
            assert(lay.prep_attn.op != 0 && lay.prep_attn.planes == 2 && lay.prep_attn.has_non_prep);
            assert(lay.prep_attn.h == museglimmer_ktq::g_model[0].b_h);
        }
        for (int T : { 1, 16, 128, 200 }) {
            auto pk = (T >= 128) ? kit(b, {}, { T }) : kit(b, { T }, {});
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
        }
    }
    std::printf("  -> OK\n");
}

void test_multi_instance_and_refusals() {
    std::printf("[TEST] Multi-instance slots and named refusals...\n");
    fill_ktq_trunk(48);
    MetaKV mk = muse_meta();
    RadBuilder b0, b1;
    RadBuildCtx c0 = build_ctx(0, 1);
    RadBuildCtx c1 = build_ctx(0, 1);
    c1.slot_base = 2;
    assert(museglimmer_ktq::declare(&b0, mk.meta(), &c0) == RAD_OK);
    assert(museglimmer_ktq::declare(&b1, mk.meta(), &c1) == RAD_OK);

    /* Refusal: MoE checkpoint. */
    {
        MetaKV bad = muse_meta();
        bad.m.n_expert = 8;
        RadBuilder b;
        assert(museglimmer_ktq::declare(&b, bad.meta(), &c0) == RAD_E_UNSUPPORTED);
    }
    /* Refusal: mrope_section. */
    {
        MetaKV bad = muse_meta();
        bad.set("rope_parameters.mrope_section", "16 24 24");
        RadBuilder b;
        assert(museglimmer_ktq::declare(&b, bad.meta(), &c0) == RAD_E_UNSUPPORTED);
    }
    /* Refusal: bad layer_types schedule. */
    {
        MetaKV bad = muse_meta();
        bad.set("layer_types",
                "full_attention sliding_attention sliding_attention full_attention "
                "sliding_attention sliding_attention sliding_attention full_attention");
        bad.set("text_config.layer_types",
                "full_attention sliding_attention sliding_attention full_attention "
                "sliding_attention sliding_attention sliding_attention full_attention");
        RadBuilder b;
        assert(museglimmer_ktq::declare(&b, bad.meta(), &c0) == RAD_E_UNSUPPORTED);
    }
    /* Refusal: non-square video_compression_ratio=3 (RAD_E_INVAL) and unsupported square 9. */
    {
        MetaKV bad = with_vision(muse_meta(), 3);
        RadBuilder b;
        RadBuildCtx cv = build_ctx(0, 1);
        cv.max_enc_patches = 64;
        assert(museglimmer_ktq::declare(&b, bad.meta(), &cv) == RAD_E_INVAL);
    }
    {
        MetaKV bad = with_vision(muse_meta(), 9);
        RadBuilder b;
        RadBuildCtx cv = build_ctx(0, 1);
        cv.max_enc_patches = 64;
        assert(museglimmer_ktq::declare(&b, bad.meta(), &cv) == RAD_E_UNSUPPORTED);
    }
    std::printf("  -> OK\n");
}

void test_optimize_to_death_paths() {
    std::printf("[TEST] Tier-1 opt paths: attn_gate (gqa=16/8), --draft-tree, FV-A3, TP2 pipe, IQ8R fc shard...\n");

    /* 1. Muse Glimmer GQA=16 (TP1/TP2) and GQA=8 (TP4) with DFlash-2 --draft-tree. */
    MetaKV mk16 = with_dflash2(muse_meta());
    mk16.m.n_head = 32;  /* gqa=16 on TP1/TP2, gqa=8 on TP4 */
    mk16.set("ktq.act.*", "a8g128");

    for (int world : { 1, 2, 4 }) {
        fill_gqa16_trunk(48);
        add_dflash2_i8_weights();
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, world);
        ctx.max_spec = 16;   /* 16-node DFlash-2 tree uses 17 verify rows. */
        ctx.draft_tree = 1;
        assert(museglimmer_ktq::declare(&b, mk16.meta(), &ctx) == RAD_OK);
        assert(count_op(b, "muse_rope_table") == 1);
        assert(count_op(b, "muse_attn_paged_gate") == kLayers);
        assert(count_op(b, "muse_attn_paged_gate_rot") == kLayers);
        assert(count_op(b, "muse_attn_paged_gate_tree") == kLayers);
        assert(count_op(b, "muse_attn_paged_gate_tree_rot") == kLayers);
        assert(count_op(b, "attn_paged_qrow_tree") == kLayers);
        assert(b.drafter_parents != 0);

        /* Verify IQ8R dflash.fc row-sharding at TP2/TP4. */
        int fc_sharded = 0;
        for (const auto& w : b.weights) {
            if (w.name == "dflash.fc.weight") {
                if (world > 1) {
                    assert(w.d.shard == RAD_SHARD_ROW && w.d.shape[0] == kEmbd / world);
                    ++fc_sharded;
                } else {
                    assert(w.d.shard == RAD_SHARD_NONE && w.d.shape[0] == kEmbd);
                }
            }
        }
        if (world > 1) assert(fc_sharded == 1);

        /* Non-tree verify T=16 (form="f16" band): uses fused muse_attn_paged_gate_rot directly -> aq_f16. */
        {
            auto pk = kit(b, { 16 }, {});
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
            assert(count_issued(b, *passes[0], "muse_attn_paged_gate_rot") == kLayers);
            assert(count_issued(b, *passes[0], "muse_attn_paged_gate") == 0);
            assert(count_issued(b, *passes[0], "attn_paged") == 0);
            assert(count_issued(b, *passes[0], "muse_sigmoid_mul") == 0);
            assert(count_issued(b, *passes[0], "sigmoid") == 0);
            assert(count_issued(b, *passes[0], "mul") == 0);
        }

        /* Pure 15-node tree verify (16 rows, form="f16" band): uses fused muse_attn_paged_gate_tree_rot. */
        {
            auto pk = kit(b, { 16 }, {});
            std::vector<int32_t> sp(16, -1);
            for (int i = 1; i < 16; ++i) sp[i] = i - 1;
            pk->b.spec_parent = sp.data();
            pk->b.n_seq_decode = 1;
            pk->b.n_tok_decode = 16;
            pk->b.max_q_len_decode = 16;
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
            assert(count_issued(b, *passes[0], "muse_attn_paged_gate_tree_rot") == kLayers);
            assert(count_issued(b, *passes[0], "muse_attn_paged_gate_tree") == 0);
            assert(count_issued(b, *passes[0], "attn_paged_qrow_tree") == 0);
            assert(count_issued(b, *passes[0], "attn_paged") == 0);
            assert(count_issued(b, *passes[0], "muse_sigmoid_mul") == 0);
        }

        /* Pure 16-node tree verify (17 rows) under a8g128: aq_o takes T=17, so non-gated
         * attn_paged_qrow_tree runs and aq_o folds sigmoid_mul (never double-gating). */
        {
            auto pk = kit(b, { 17 }, {});
            std::vector<int32_t> sp(17, -1);
            for (int i = 1; i < 17; ++i) sp[i] = i - 1;
            pk->b.spec_parent = sp.data();
            pk->b.n_seq_decode = 1;
            pk->b.n_tok_decode = 17;
            pk->b.max_q_len_decode = 17;
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
            assert(count_issued(b, *passes[0], "attn_paged_qrow_tree") == kLayers);
            assert(count_issued(b, *passes[0], "muse_attn_paged_gate_tree") == 0);
            assert(count_issued(b, *passes[0], "attn_paged") == 0);
            assert(count_issued(b, *passes[0], "muse_sigmoid_mul") == 0);
        }

        /* Mixed decode tree + prefill chunk: ordinary attn_paged + attn_paged_qrow_tree. */
        {
            auto pk = kit(b, { 17 }, { 48 });
            std::vector<int32_t> sp(17, -1);
            for (int i = 1; i < 17; ++i) sp[i] = i - 1;
            pk->b.spec_parent = sp.data();
            pk->b.n_seq_decode = 1;
            pk->b.n_tok_decode = 17;
            pk->b.max_q_len_decode = 17;
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
            assert(count_issued(b, *passes[0], "attn_paged") == kLayers);
            assert(count_issued(b, *passes[0], "attn_paged_qrow_tree") == kLayers);
        }
    }

    /* 1b. Shipped f16 activation mode + 16-node tree (17 rows): muse_attn_paged_gate_tree_rot fires. */
    {
        fill_gqa16_trunk(48);
        add_dflash2_i8_weights();
        MetaKV mk_f16 = with_dflash2(muse_meta());
        mk_f16.m.n_head = 32;
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 2);
        ctx.max_spec = 16;
        ctx.draft_tree = 1;
        assert(museglimmer_ktq::declare(&b, mk_f16.meta(), &ctx) == RAD_OK);
        auto pk = kit(b, { 17 }, {});
        std::vector<int32_t> sp(17, -1);
        for (int i = 1; i < 17; ++i) sp[i] = i - 1;
        pk->b.spec_parent = sp.data();
        pk->b.n_seq_decode = 1;
        pk->b.n_tok_decode = 17;
        pk->b.max_q_len_decode = 17;
        auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 2);
        assert(passes.size() == 1 && passes[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(passes))) == 0);
        assert(count_issued(b, *passes[0], "muse_attn_paged_gate_tree_rot") == kLayers);
        assert(count_issued(b, *passes[0], "muse_attn_paged_gate_tree") == 0);
        assert(count_issued(b, *passes[0], "muse_sigmoid_mul") == 0);
    }

    /* 2. FV-A3 last-layer prefill elision (mid-chunk n_out=0 and final-chunk n_out=1). */
    {
        fill_gqa16_trunk(48);
        MetaKV mk = muse_meta();
        mk.m.n_head = 32;
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);

        /* Mid-chunk prefill (n_out == 0): last layer skips Q/Gate/Attn/O/FFN. */
        auto pk_mid = kit(b, {}, { 128 });
        pk_mid->b.n_out = 0;
        pk_mid->b.out_ids = nullptr;
        auto p_mid = run_passes(b, museglimmer_ktq::step, { pk_mid.get() }, 0, 1);
        assert(p_mid.size() == 1 && p_mid[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(p_mid))) == 0);
        assert(count_issued(b, *p_mid[0], "ktqi_dense") == 7 * kLayers - 5);
        assert(count_issued(b, *p_mid[0], "muse_attn_paged_gate") +
               count_issued(b, *p_mid[0], "attn_paged") == kLayers - 1);
        assert(count_issued(b, *p_mid[0], "kv_store") == 1);  /* last layer KV-only */

        /* Final-chunk prefill (n_out == 1 < T): gathers 1 row before last-layer O/FFN, skips op_gather. */
        auto pk_fin = kit(b, {}, { 128 });
        auto p_fin = run_passes(b, museglimmer_ktq::step, { pk_fin.get() }, 0, 1);
        assert(p_fin.size() == 1 && p_fin[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(p_fin))) == 0);
        assert(count_issued(b, *p_fin[0], "gather_rows") == 3);  /* fv_gx + fv_ga + fv_gg (no op_gather) */
        assert(count_issued(b, *p_fin[0], "muse_logits_gemm_softcap") == 1);
        assert(count_issued(b, *p_fin[0], "logits_gemm") == 0);
        assert(count_issued(b, *p_fin[0], "logit_softcap") == 0);
    }

    /* 2b. Tail fusion guards: M > 64 fallback, RADIANCE_MUSE_FUSE_LOGITS_CAP=0, i8 head, and probe tree_pays. */
    {
        fill_gqa16_trunk(48);
        MetaKV mk = with_dflash2(muse_meta());
        mk.m.n_head = 32;
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_out_rows = 80;
        if (ctx.max_tok < 80) ctx.max_tok = 80;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        assert(count_op(b, "muse_logits_gemm_softcap") == 1);
        /* M = 16 <= 64: fused muse_logits_gemm_softcap fires. */
        auto pk16 = kit(b, { 16 }, {});
        auto p16 = run_passes(b, museglimmer_ktq::step, { pk16.get() }, 0, 1);
        assert(p16.size() == 1 && p16[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(p16))) == 0);
        assert(count_issued(b, *p16[0], "muse_logits_gemm_softcap") == 1);
        assert(count_issued(b, *p16[0], "logit_softcap") == 0);
        /* M = 70 > 64: falls back cleanly to stock logits_gemm + logit_softcap. */
        auto pk70 = kit(b, { 70 }, {});
        auto p70 = run_passes(b, museglimmer_ktq::step, { pk70.get() }, 0, 1);
        assert(p70.size() == 1 && p70[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(p70))) == 0);
        assert(count_issued(b, *p70[0], "muse_logits_gemm_softcap") == 0);
        assert(count_issued(b, *p70[0], "logits_gemm") == 1);
        assert(count_issued(b, *p70[0], "logit_softcap") == 1);

        /* RADIANCE_MUSE_FUSE_LOGITS_CAP=0 disables fused BF16 tail declaration cleanly. */
        setenv("RADIANCE_MUSE_FUSE_LOGITS_CAP", "0", 1);
        RadBuilder bnofuse;
        assert(museglimmer_ktq::declare(&bnofuse, mk.meta(), &ctx) == RAD_OK);
        assert(count_op(bnofuse, "muse_logits_gemm_softcap") == 0);
        assert(count_op(bnofuse, "logits_gemm") == 1);
        assert(count_op(bnofuse, "logit_softcap") == 1);
        unsetenv("RADIANCE_MUSE_FUSE_LOGITS_CAP");

        /* i8 lm_head must NOT declare BF16 muse_logits_gemm_softcap. */
        g_weights.push_back({ "output.weight", 0, 0, 0, kVocab, kEmbd, 0, 1 });
        RadBuilder bi8;
        assert(museglimmer_ktq::declare(&bi8, mk.meta(), &ctx) == RAD_OK);
        assert(count_op(bi8, "muse_logits_gemm_softcap") == 0);
        assert(count_op(bi8, "logits_gemm") == 1);
        assert(count_op(bi8, "logit_softcap") == 1);

        /* probe() tree_pays respects RADIANCE_MUSE_DRAFT_TREE (default 0, toggleable to 1). */
        unsetenv("RADIANCE_MUSE_DRAFT_TREE");
        RadArchProbe pb0{};
        assert(museglimmer_ktq::probe(mk.meta(), &pb0) == RAD_OK && pb0.tree_pays == 0);
        setenv("RADIANCE_MUSE_DRAFT_TREE", "1", 1);
        RadArchProbe pb1{};
        assert(museglimmer_ktq::probe(mk.meta(), &pb1) == RAD_OK && pb1.tree_pays == 1);
        unsetenv("RADIANCE_MUSE_DRAFT_TREE");
    }

    /* 3. 2-Lane TP2 prefill pipelining: default ON on exact wire, opt-out via RADIANCE_MUSE_PREFILL_PIPE=0. */
    {
        fill_gqa16_trunk(48);
        add_dflash2_i8_weights();
        MetaKV mk = with_dflash2(muse_meta());
        mk.m.n_head = 32;
        mk.set("ktq.act.*", "a8g128");
        RadBuildCtx ctx = build_ctx(0, 2);
        ctx.max_tok = 1024;
        ctx.max_spec = 15;
        ctx.tp_wire_lossy = 0;

        /* Explicit opt-out RADIANCE_MUSE_PREFILL_PIPE=0: overlap is OFF, b_h is not concurrent. */
        setenv("RADIANCE_MUSE_PREFILL_PIPE", "0", 1);
        {
            RadBuilder boff;
            assert(museglimmer_ktq::declare(&boff, mk.meta(), &ctx) == RAD_OK);
            assert(boff.concurrent.empty());
            auto pk_off = kit(boff, {}, { 1024 });
            auto p_off = run_passes(boff, museglimmer_ktq::step, { pk_off.get() }, 0, 2);
            assert(p_off.size() == 1 && p_off[0]->step_fail.empty());
            assert(report_lint(lint_step(boff, view(p_off))) == 0);
            assert(count_issued(boff, *p_off[0], "all_reduce") == 1 + 2 * (kLayers - 1));
        }

        /* Default (unset): 2-lane overlap ON with and without FV-A3. */
        unsetenv("RADIANCE_MUSE_PREFILL_PIPE");
        RadBuilder b;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        assert(!b.concurrent.empty());

        /* T=1024 final-chunk prefill (n_out=1): overlaps layers 0..6 on 2 lanes and FV-A3 on layer 7. */
        auto pk_fin = kit(b, {}, { 1024 });
        auto p_fin = run_passes(b, museglimmer_ktq::step, { pk_fin.get() }, 0, 2);
        assert(p_fin.size() == 1 && p_fin[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(p_fin))) == 0);
        assert(count_issued(b, *p_fin[0], "all_reduce") >= 1 + 4 * (kLayers - 1));

        /* T=1024 mid-chunk prefill (n_out=0): overlaps layers 0..6 and KV-only layer 7. */
        auto pk_mid = kit(b, {}, { 1024 });
        pk_mid->b.n_out = 0;
        pk_mid->b.out_ids = nullptr;
        auto p_mid = run_passes(b, museglimmer_ktq::step, { pk_mid.get() }, 0, 2);
        assert(p_mid.size() == 1 && p_mid[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(p_mid))) == 0);
        assert(count_issued(b, *p_mid[0], "ktqi_nt_prep") == 0);  /* A8 prefill uses ktqi_actq */
        assert(count_issued(b, *p_mid[0], "kv_len_trim") == 2);   /* 1-seq slice_attn trims win + full */
        int n_ov_ar = 0;
        for (const auto& is : p_mid[0]->issues) {
            const RecOp* o = b.op_of(is.op);
            if (o && o->op == "all_reduce" && param_i(*o, "overlap", 0) == 1) ++n_ov_ar;
        }
        assert(n_ov_ar == 4 * (kLayers - 1));

        /* Lossy wire (tp_wire_lossy = 1, wht6) disables 2-lane overlap by default; explicit
         * RADIANCE_MUSE_PREFILL_PIPE=1 still opts in. */
        {
            RadBuildCtx ctx_w = ctx;
            ctx_w.tp_wire_lossy = 1;
            RadBuilder bw;
            assert(museglimmer_ktq::declare(&bw, mk.meta(), &ctx_w) == RAD_OK);
            assert(bw.concurrent.empty());
            auto pk_w = kit(bw, {}, { 1024 });
            auto p_w = run_passes(bw, museglimmer_ktq::step, { pk_w.get() }, 0, 2);
            assert(p_w.size() == 1 && p_w[0]->step_fail.empty());
            assert(report_lint(lint_step(bw, view(p_w))) == 0);

            setenv("RADIANCE_MUSE_PREFILL_PIPE", "1", 1);
            RadBuilder bw_on;
            assert(museglimmer_ktq::declare(&bw_on, mk.meta(), &ctx_w) == RAD_OK);
            assert(!bw_on.concurrent.empty());
            auto pk_won = kit(bw_on, {}, { 1024 });
            auto p_won = run_passes(bw_on, museglimmer_ktq::step, { pk_won.get() }, 0, 2);
            assert(p_won.size() == 1 && p_won[0]->step_fail.empty());
            assert(report_lint(lint_step(bw_on, view(p_won))) == 0);
        }
        unsetenv("RADIANCE_MUSE_PREFILL_PIPE");
    }

    /* 4. Multi-suh ktqi_nt_prep fallback on f16 trunk when RADIANCE_KTQ_PREFILL=off and KTQ_FUSE_AQ_F16=0. */
    {
        fill_gqa16_trunk(48);
        MetaKV mk = muse_meta();
        mk.m.n_head = 32;
        RadBuildCtx ctx = build_ctx(0, 2);
        ctx.max_tok = 1024;
        ctx.max_spec = 15;
        ctx.tp_wire_lossy = 0;

        /* Explicit f16 prefill opt-out: KtqAq form="f16" serves M <= 128 while ktqi_nt_prep covers prefill M > 128. */
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        {
            RadBuilder bdef;
            assert(museglimmer_ktq::declare(&bdef, mk.meta(), &ctx) == RAD_OK);
            assert(count_op(bdef, "ktqi_nt_prep") == 6 * kLayers - 2);
            assert(count_op(bdef, "ktqi_actq") >= 4 * kLayers);
        }

        /* With KTQ_FUSE_AQ_F16=0 + RADIANCE_MUSE_PREFILL_PIPE=1: ktqi_nt_prep covers overlapped slices. */
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        setenv("KTQ_FUSE_AQ_F16", "0", 1);
        setenv("RADIANCE_MUSE_PREFILL_PIPE", "1", 1);
        RadBuilder b;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        assert(count_op(b, "ktqi_nt_prep") == 6 * kLayers - 2);

        /* T=1024 mid-chunk prefill on f16: 2 slices x (prep_attn + prep_ffn) per overlapped layer (0..6),
         * plus 1 whole prep_attn on FV-A3 layer 7 (k/v only). */
        auto pk_mid = kit(b, {}, { 1024 });
        pk_mid->b.n_out = 0;
        pk_mid->b.out_ids = nullptr;
        auto p_mid = run_passes(b, museglimmer_ktq::step, { pk_mid.get() }, 0, 2);
        assert(p_mid.size() == 1 && p_mid[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(p_mid))) == 0);
        assert(count_issued(b, *p_mid[0], "ktqi_nt_prep") == 4 * (kLayers - 1) + 1);

        /* KTQ_FUSE_NT_PREP=0 disables ktqi_nt_prep declaration cleanly. */
        setenv("KTQ_FUSE_NT_PREP", "0", 1);
        RadBuilder boff;
        assert(museglimmer_ktq::declare(&boff, mk.meta(), &ctx) == RAD_OK);
        assert(count_op(boff, "ktqi_nt_prep") == 0);
        unsetenv("KTQ_FUSE_NT_PREP");
        unsetenv("RADIANCE_MUSE_PREFILL_PIPE");
        unsetenv("KTQ_FUSE_AQ_F16");
        unsetenv("RADIANCE_KTQ_PREFILL");
    }

    std::printf("  -> OK\n");
}

void test_vcr_boundaries_and_probe_clamp() {
    std::printf("[TEST] #1433 VCR overflow-free boundaries, processor fallback, probe clamp, shape_probe...\n");
    /* Direct helper boundary checks (including non-squares near 2^32 and INT64_MAX). */
    assert(museglimmer_ktq::muse_vcr_pool_factor(-4) == 0);
    assert(museglimmer_ktq::muse_vcr_pool_factor(0) == 0);
    assert(museglimmer_ktq::muse_vcr_pool_factor(1) == 1);
    assert(museglimmer_ktq::muse_vcr_pool_factor(2) == 0);
    assert(museglimmer_ktq::muse_vcr_pool_factor(4) == 2);
    assert(museglimmer_ktq::muse_vcr_pool_factor(9) == 3);
    assert(museglimmer_ktq::muse_vcr_pool_factor(4294967300LL) == 0);
    assert(museglimmer_ktq::muse_vcr_pool_factor(9223372036854775807LL) == 0);

    fill_ktq_trunk(48);
    RadBuildCtx cv = build_ctx(0, 1);
    cv.max_enc_patches = 64;

    /* Explicit vision_config.video_compression_ratio="0" must be rejected (never fall back to
     * processor.video_processor.video_compression_ratio or 1). */
    {
        MetaKV bad = with_vision(muse_meta(), 1);
        bad.set("vision_config.video_compression_ratio", "0")
           .set("processor.video_processor.video_compression_ratio", "4");
        RadBuilder b;
        assert(museglimmer_ktq::declare(&b, bad.meta(), &cv) == RAD_E_INVAL);
    }
    struct VcrCase { const char* val; int want_rc; };
    const VcrCase bad_cases[] = {
        { "0",                   RAD_E_INVAL },
        { "2",                   RAD_E_INVAL },
        { "9",                   RAD_E_UNSUPPORTED },
        { "4294967300",          RAD_E_INVAL },
        { "9223372036854775807", RAD_E_INVAL },
    };
    for (const VcrCase& tc : bad_cases) {
        MetaKV bad = with_vision(muse_meta(), 1);
        bad.set("vision_config.video_compression_ratio", tc.val);
        RadBuilder b;
        assert(museglimmer_ktq::declare(&b, bad.meta(), &cv) == tc.want_rc);
    }

    /* Fallback to processor.video_processor.video_compression_ratio = 4 when vision_config omits it. */
    {
        MetaKV fb = with_vision(muse_meta(), 1);
        fb.drop("vision_config.video_compression_ratio")
          .set("processor.video_processor.video_compression_ratio", "4");
        RadArchProbe pr{};
        assert(museglimmer_ktq::probe(fb.meta(), &pr) == RAD_OK && pr.enc_merge == 16);
        RadBuilder b;
        assert(museglimmer_ktq::declare(&b, fb.meta(), &cv) == RAD_OK);
        assert(count_op(b, "pool_cols") == 1 && count_op(b, "pixtral_merge") == 2);
    }

    /* probe() enc_merge clamp: vcr=4 -> 16; all other values (including huge squares) -> 4. */
    struct ProbeCase { const char* val; int64_t want_merge; };
    const ProbeCase pcases[] = {
        { "1",                   4 },
        { "4",                  16 },
        { "9",                   4 },
        { "10000",               4 },
        { "0",                   4 },
        { "9223372036854775807", 4 },
    };
    for (const ProbeCase& pc : pcases) {
        MetaKV mk = with_vision(muse_meta(), 1);
        mk.set("vision_config.video_compression_ratio", pc.val);
        RadArchProbe pr{};
        assert(museglimmer_ktq::probe(mk.meta(), &pr) == RAD_OK);
        assert(pr.enc_merge == pc.want_merge);
    }

    /* shape_probe with max_tok=4 < 16 on vcr=4 must clamp P up to vmm=16 and succeed. */
    {
        MetaKV mk = with_vision(muse_meta(), 4);
        RadBuildCtx csp = build_ctx(0, 1);
        csp.shape_probe = 1;
        csp.max_tok = 4;
        csp.max_enc_patches = 64;
        RadBuilder b;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &csp) == RAD_OK);
        assert(count_op(b, "pool_cols") == 1);
    }
    std::printf("  -> OK\n");
}

void test_tp4_uneven_ffn_and_rowf_two_scale() {
    std::printf("[TEST] #1445 TP4 uneven IQ8R FFN split (DFlash-2 + hybrid trunk) & rowf two_scale...\n");

    /* 1. DFlash-2 TP4 uneven IQ8R (group=256, draft.intermediate_size=19968 -> 5120/5120/4864/4864). */
    {
        const int64_t df_ff = 19968;
        const int64_t want_lo[4] = { 0, 5120, 10240, 15104 };
        const int64_t want_hi[4] = { 5120, 10240, 15104, 19968 };
        MetaKV mk = with_dflash2(muse_meta());
        mk.m.n_head = 32;
        mk.set("draft.intermediate_size", "19968")
          .set("draft.num_attention_heads", "32");
        for (int rank = 0; rank < 4; ++rank) {
            fill_ktq_trunk(48);
            /* Resize trunk q/gate/o to match n_head=32. */
            for (auto& w : g_weights) {
                if (w.name.find(".attn_q.") != std::string::npos ||
                    w.name.find(".attn_gate.") != std::string::npos)
                    w.rows = 32 * kHd;
                if (w.name.find(".attn_output.") != std::string::npos)
                    w.cols = 32 * kHd;
            }
            add_dflash2_i8_weights(2, df_ff, 32);
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(rank, 4);
            ctx.max_spec = 15;
            assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
            const int64_t want_w = want_hi[rank] - want_lo[rank];
            const RecBuf* bgu = find_b(b, "df_gate_up");
            const RecBuf* bff = find_b(b, "df_ffn");
            assert(bgu && bgu->d.shape[1] == 2 * want_w);
            assert(bff && bff->d.shape[1] == want_w);
            const RecWeight* wgu  = find_w(b, "dflash.blk.0.ffn_gate_up.weight");
            const RecWeight* wgus = find_w(b, "dflash.blk.0.ffn_gate_up.scale");
            const RecWeight* wdn  = find_w(b, "dflash.blk.0.ffn_down.weight");
            const RecWeight* wdns = find_w(b, "dflash.blk.0.ffn_down.scale");
            assert(wgu  && wgu->span_set  && wgu->span_lo  == want_lo[rank] && wgu->span_hi  == want_hi[rank]);
            assert(wgus && wgus->span_set && wgus->span_lo == want_lo[rank] && wgus->span_hi == want_hi[rank]);
            assert(wdn  && wdn->span_set  && wdn->span_lo  == want_lo[rank] && wdn->span_hi  == want_hi[rank]);
            assert(wdns && wdns->span_set && wdns->span_lo == want_lo[rank] && wdns->span_hi == want_hi[rank]);
        }
    }

    /* 2. DFlash-2 TP4 uneven linear_w8h_rowf (trellis scale,scale.col, group=128, IQR kFK=256,
     * draft.intermediate_size=1280 -> 512/256/256/256): two_scale must be true so scale view uses
     * element span, not span/128. */
    {
        const int64_t df_ff = 1280;
        const int64_t want_lo[4] = { 0, 512, 768, 1024 };
        const int64_t want_hi[4] = { 512, 768, 1024, 1280 };
        MetaKV mk = with_dflash2(muse_meta());
        mk.set("draft.intermediate_size", "1280");
        for (int rank = 0; rank < 4; ++rank) {
            fill_ktq_trunk(48);
            add_dflash2_i8_weights(3, df_ff, kHeads);
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(rank, 4);
            ctx.max_spec = 15;
            assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
            const RecWeight* wdn  = find_w(b, "dflash.blk.0.ffn_down.weight");
            const RecWeight* wdns = find_w(b, "dflash.blk.0.ffn_down.scale");
            assert(wdn  && wdn->span_set  && wdn->span_lo  == want_lo[rank] && wdn->span_hi  == want_hi[rank]);
            assert(wdns && wdns->d.planes && std::strcmp(wdns->d.planes, "scale,scale.col") == 0);
            assert(wdns->span_set && wdns->span_lo == want_lo[rank] && wdns->span_hi == want_hi[rank]);
        }
    }

    /* 3. Trunk hybrid KTQ + IQ8R + BF16 TP4 uneven FFN split (n_ff_all=19968 -> 5120/5120/4864/4864). */
    {
        const int64_t trunk_ff = 19968;
        const int64_t want_lo[4] = { 0, 5120, 10240, 15104 };
        const int64_t want_hi[4] = { 5120, 10240, 15104, 19968 };
        MetaKV mk = muse_meta();
        mk.m.n_ff = trunk_ff;
        mk.m.n_head = 32;

        for (int rank = 0; rank < 4; ++rank) {
            g_weights.clear();
            const int64_t qd = 32 * kHd, kvd = kKvAll * kHd;
            for (int l = 0; l < kLayers; ++l) {
                auto add = [&](const char* suf, int stacked, int64_t r, int64_t c, int i8k) {
                    g_weights.push_back({ "blk." + std::to_string(l) + "." + suf + ".weight",
                                          48, KTQI_CB_MAD, stacked, r, c, 0, i8k });
                };
                add("attn_q",      0, qd,          kEmbd, 0);
                add("attn_gate",   0, qd,          kEmbd, 0);
                add("attn_k",      0, kvd,         kEmbd, 0);
                add("attn_v",      0, kvd,         kEmbd, 0);
                add("attn_output", 0, kEmbd,       qd,    0);
                if (l == 0) {
                    /* Layer 0 MLP: IQ8R (group=256). */
                    add("ffn_gate_up", 1, 2 * trunk_ff, kEmbd,    2);
                    add("ffn_down",    0, kEmbd,        trunk_ff, 2);
                } else if (l == 1) {
                    /* Layer 1 MLP: plain BF16 fallback (omitted from g_weights). */
                } else {
                    /* Layers 2..7 MLP: KTQ trellis. */
                    add("ffn_gate_up", 1, 2 * trunk_ff, kEmbd,    0);
                    add("ffn_down",    0, kEmbd,        trunk_ff, 0);
                }
            }
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(rank, 4);
            ctx.max_spec = 15;
            assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);

            const int64_t want_w = want_hi[rank] - want_lo[rank];
            const RecBuf* bgu = find_b(b, "gate_up");
            const RecBuf* bff = find_b(b, "ffn");
            assert(bgu && bgu->d.shape[1] == 2 * want_w);
            assert(bff && bff->d.shape[1] == want_w);

            /* Verify each blk.%d.ffn_down.weight is mapped ONCE (critical for rad-convert). */
            for (int l = 0; l < kLayers; ++l) {
                const std::string dn = "blk." + std::to_string(l) + ".ffn_down.weight";
                int n_map = 0;
                for (const auto& mp : b.maps)
                    if (mp.declared == dn) ++n_map;
                assert(n_map == 1);
            }

            /* Layer 0 (IQ8R): row-part span on gate_up + element span on down & down.scale. */
            const RecWeight* w0gu  = find_w(b, "blk.0.ffn_gate_up.weight");
            const RecWeight* w0gus = find_w(b, "blk.0.ffn_gate_up.scale");
            const RecWeight* w0dn  = find_w(b, "blk.0.ffn_down.weight");
            const RecWeight* w0dns = find_w(b, "blk.0.ffn_down.scale");
            assert(w0gu  && w0gu->n_part_spans == 2 && w0gu->part_lo[0] == want_lo[rank] &&
                   w0gu->part_hi[0] == want_hi[rank] && w0gu->part_total[0] == trunk_ff &&
                   w0gu->part_lo[1] == want_lo[rank] && w0gu->part_hi[1] == want_hi[rank]);
            assert(w0gus && w0gus->n_part_spans == 2 && w0gus->part_lo[0] == want_lo[rank] &&
                   w0gus->part_hi[0] == want_hi[rank]);
            assert(w0dn  && w0dn->span_set  && w0dn->span_lo  == want_lo[rank] && w0dn->span_hi  == want_hi[rank]);
            assert(w0dns && w0dns->span_set && w0dns->span_lo == want_lo[rank] && w0dns->span_hi == want_hi[rank]);

            /* Layer 1 (BF16): row-part span on gate_up + col span on down. */
            const RecWeight* w1gu = find_w(b, "blk.1.ffn_gate_up.weight");
            const RecWeight* w1dn = find_w(b, "blk.1.ffn_down.weight");
            assert(w1gu && w1gu->n_part_spans == 2 && w1gu->part_lo[0] == want_lo[rank] &&
                   w1gu->part_hi[0] == want_hi[rank]);
            assert(w1dn && w1dn->span_set && w1dn->span_lo == want_lo[rank] && w1dn->span_hi == want_hi[rank]);

            /* Layer 2 (KTQ): 16-row record part spans + svh part spans + suh col span. */
            const RecWeight* w2rec = find_w(b, "blk.2.ffn_gate_up.weight.record");
            const RecWeight* w2svh = find_w(b, "blk.2.ffn_gate_up.weight.svh");
            const RecWeight* w2suh = find_w(b, "blk.2.ffn_down.weight.suh");
            assert(w2rec && w2rec->n_part_spans == 2 && w2rec->part_lo[0] == want_lo[rank] / 16 &&
                   w2rec->part_hi[0] == want_hi[rank] / 16);
            assert(w2svh && w2svh->n_part_spans == 2 && w2svh->part_lo[0] == want_lo[rank] &&
                   w2svh->part_hi[0] == want_hi[rank]);
            assert(w2suh && w2suh->span_set && w2suh->span_lo == want_lo[rank] && w2suh->span_hi == want_hi[rank]);

            if (rank == 0 || rank == 2) {
                for (int T : { 1, 16, 128 }) {
                    auto pk = (T >= 128) ? kit(b, {}, { T }) : kit(b, { T }, {});
                    auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, rank, 4);
                    assert(passes.size() == 1 && passes[0]->step_fail.empty());
                    assert(report_lint(lint_step(b, view(passes))) == 0);
                }
            }
        }

        /* Pure KTQ trunk with n_ff=19968 on TP4 (4992 % 128 == 0): stays on even decl_ktq_weight. */
        g_weights.clear();
        const int64_t qd = 32 * kHd, kvd = kKvAll * kHd;
        for (int l = 0; l < kLayers; ++l) {
            auto add = [&](const char* suf, int stacked, int64_t r, int64_t c) {
                g_weights.push_back({ "blk." + std::to_string(l) + "." + suf + ".weight",
                                      48, KTQI_CB_MAD, stacked, r, c, 0, 0 });
            };
            add("attn_q",      0, qd,           kEmbd);
            add("attn_gate",   0, qd,           kEmbd);
            add("attn_k",      0, kvd,          kEmbd);
            add("attn_v",      0, kvd,          kEmbd);
            add("attn_output", 0, kEmbd,        qd);
            add("ffn_gate_up", 1, 2 * trunk_ff, kEmbd);
            add("ffn_down",    0, kEmbd,        trunk_ff);
        }
        RadBuilder beven;
        RadBuildCtx ceven = build_ctx(0, 4);
        assert(museglimmer_ktq::declare(&beven, mk.meta(), &ceven) == RAD_OK);
        const RecWeight* we_suh = find_w(beven, "blk.0.ffn_down.weight.suh");
        const RecWeight* we_rec = find_w(beven, "blk.0.ffn_gate_up.weight.record");
        assert(we_suh && !we_suh->span_set);
        assert(we_rec && we_rec->n_part_spans == 0);
    }
    std::printf("  -> OK\n");
}

void test_mixed_iq8r_bf16_attn_and_act_mul_fallback() {
    std::printf("[TEST] #1545 mixed IQ8R+BF16 attention groups & #1517 stock act_mul middle fallback...\n");

    auto build_mixed_attn_trunk = [&](bool bf16_kv, bool bf16_q, int i8k) {
        g_weights.clear();
        const int64_t qd = 32 * kHd, kvd = kKvAll * kHd;
        for (int l = 0; l < kLayers; ++l) {
            const bool mix_layer = (l == 0 || l == kLayers - 1);
            auto add = [&](const char* suf, int stacked, int64_t r, int64_t c, int k) {
                g_weights.push_back({ "blk." + std::to_string(l) + "." + suf + ".weight",
                                      48, KTQI_CB_MAD, stacked, r, c, 0, k });
            };
            if (mix_layer) {
                if (!bf16_q)  add("attn_q",    0, qd,  kEmbd, i8k);
                add("attn_gate",               0, qd,  kEmbd, i8k);
                if (!bf16_kv) add("attn_k",    0, kvd, kEmbd, i8k);
                if (!bf16_kv) add("attn_v",    0, kvd, kEmbd, i8k);
            } else {
                add("attn_q",    0, qd,  kEmbd, 0);
                add("attn_gate", 0, qd,  kEmbd, 0);
                add("attn_k",    0, kvd, kEmbd, 0);
                add("attn_v",    0, kvd, kEmbd, 0);
            }
            add("attn_output", 0, kEmbd,  qd,    0);
            add("ffn_gate_up", 1, 2*kFf,  kEmbd, 0);
            add("ffn_down",    0, kEmbd,  kFf,   0);
        }
    };

    /* 1. BF16 k/v + IQ8R (group=256) q/gate across TP1, TP2 (overlap + FV-A3), and TP4. */
    for (int world : { 1, 2, 4 }) {
        build_mixed_attn_trunk(/*bf16_kv=*/true, /*bf16_q=*/false, /*i8k=*/2);
        MetaKV mk = muse_meta();
        mk.m.n_head = 32;
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, world);
        ctx.max_tok = 1024;
        ctx.max_spec = 15;
        ctx.tp_wire_lossy = 0;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        assert(count_op(b, "had_quant_act_i8g") == 2);
        assert(count_op(b, "gemm_nt_q") == 4);  /* 2 mixed layers * (q + gate) */
        assert(count_op(b, "gemm_nt") == 4);    /* 2 mixed layers * (k + v) */
        for (const auto& op : b.ops) {
            if (op.op == "had_quant_act_i8g") assert(param_i(op, "group", -1) == 256);
        }
        for (int T : { 1, 16, 200, 1024 }) {
            auto pk = (T >= 200) ? kit(b, {}, { T }) : kit(b, { T }, {});
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
        }
        /* FV-A3 mid-chunk prefill (n_out == 0) at T=200 and T=1024 (TP overlap). */
        for (int T : { 200, 1024 }) {
            auto pk = kit(b, {}, { T });
            pk->b.n_out = 0;
            pk->b.out_ids = nullptr;
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
        }
    }

    /* 2. BF16 q + IQ8R (group=256) gate/k/v across TP1 and TP2 (overlap + FV-A3). */
    for (int world : { 1, 2 }) {
        build_mixed_attn_trunk(/*bf16_kv=*/false, /*bf16_q=*/true, /*i8k=*/2);
        MetaKV mk = muse_meta();
        mk.m.n_head = 32;
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, world);
        ctx.max_tok = 1024;
        ctx.max_spec = 15;
        ctx.tp_wire_lossy = 0;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        assert(count_op(b, "had_quant_act_i8g") == 2);
        assert(count_op(b, "gemm_nt_q") == 6);  /* 2 mixed layers * (gate + k + v) */
        assert(count_op(b, "gemm_nt") == 2);    /* 2 mixed layers * q */
        for (int T : { 1, 16, 200, 1024 }) {
            auto pk = (T >= 200) ? kit(b, {}, { T }) : kit(b, { T }, {});
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
        }
        auto pk0 = kit(b, {}, { 1024 });
        pk0->b.n_out = 0;
        pk0->b.out_ids = nullptr;
        auto passes0 = run_passes(b, museglimmer_ktq::step, { pk0.get() }, 0, world);
        assert(passes0.size() == 1 && passes0[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(passes0))) == 0);
    }

    /* 3. IQ8R + KTQ in same attention group is supported (#495);
     * mismatched i8 group sizes (128 vs 256) or mismatched ktqi act modes -> RAD_E_FORMAT. */
    {
        fill_ktq_trunk(48);
        for (auto& w : g_weights) {
            if (w.name == "blk.0.attn_q.weight") w.i8 = 2;
        }
        MetaKV mk = muse_meta();
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        for (int T : { 1, 8, 64 }) {
            auto pk = (T >= 32) ? kit(b, {}, { T }) : kit(b, { T }, {});
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 1);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
        }
    }
    {
        fill_ktq_trunk(48);
        for (auto& w : g_weights) {
            if (w.name == "blk.0.attn_gate.weight") w.i8 = 2;
        }
        MetaKV mk = muse_meta();
        mk.set("ktq.act.*", "a8g128");
        mk.set("ktq.act.blk.0.attn_q.weight", "f16");  /* f16 vs k/v a8g128 */
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_E_FORMAT);
    }
    {
        build_mixed_attn_trunk(/*bf16_kv=*/true, /*bf16_q=*/false, /*i8k=*/2);
        for (auto& w : g_weights) {
            if (w.name == "blk.0.attn_q.weight") w.i8 = 1;  /* group 128 vs gate group 256 */
        }
        MetaKV mk = muse_meta();
        mk.m.n_head = 32;
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_E_FORMAT);
    }

    /* 4. #1517 Stock act_mul (act="sigmoid") middle fallback when libr4d_museglimmer and ktqi_actq are absent. */
    {
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        setenv("KTQ_FUSE_AQ_F16", "0", 1);
        setenv("RADIANCE_MUSE_PREFILL_PIPE", "1", 1);
        fill_ktq_trunk(48);
        MetaKV mk = muse_meta();
        RadBuilder b;
        b.undeclared.insert("muse_sigmoid_mul");
        b.undeclared.insert("muse_attn_paged_gate");
        RadBuildCtx ctx = build_ctx(0, 2);
        ctx.max_tok = 1024;
        ctx.max_spec = 15;
        ctx.tp_wire_lossy = 0;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        assert(count_op(b, "muse_sigmoid_mul") == 0);
        assert(count_op(b, "act_mul") == kLayers);

        const rad_buf h_gate = (rad_buf)(find_b(b, "attn_gate") - b.bufs.data() + 1);
        const rad_buf h_attn = (rad_buf)(find_b(b, "attn_out")  - b.bufs.data() + 1);
        for (const auto& op : b.ops) {
            if (op.op != "act_mul") continue;
            assert(op.optional);
            assert(param_s(op, "act") == "sigmoid");
            assert(param_s(op, "dtype") == "bf16");
            assert(param_i(op, "n", -1) == (kHeads / 2) * kHd);
            assert(op.reads.size() == 2 && op.reads[0] == h_gate && op.reads[1] == h_attn);
            assert(op.writes.size() == 1 && op.writes[0] == h_attn);
        }

        /* T=16 (step path) and T=1024 (trunk_overlap path): act_mul runs with (gate, attn -> attn). */
        for (int T : { 16, 1024 }) {
            auto pk = (T >= 1024) ? kit(b, {}, { T }) : kit(b, { T }, {});
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 2);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
            const int n_am = count_issued(b, *passes[0], "act_mul");
            assert(n_am == (T == 16 ? kLayers : 2 * (kLayers - 1) + 1));
            assert(count_issued(b, *passes[0], "muse_sigmoid_mul") == 0);
            assert(count_issued(b, *passes[0], "sigmoid") == 0);
            assert(count_issued(b, *passes[0], "mul") == 0);
            for (const auto& is : passes[0]->issues) {
                const RecOp* ro = b.op_of(is.op);
                if (!ro || ro->op != "act_mul") continue;
                assert(is.opd.size() == 3);
                assert(is.opd[0].kind == RAD_OPK_BUF && is.opd[0].handle == h_gate);
                assert(is.opd[1].kind == RAD_OPK_BUF && is.opd[1].handle == h_attn);
                assert(is.opd[2].kind == RAD_OPK_BUF && is.opd[2].handle == h_attn);
            }
        }

        /* Both muse_sigmoid_mul and act_mul absent -> falls back cleanly to sigmoid + mul. */
        RadBuilder b_sep;
        b_sep.undeclared.insert("muse_sigmoid_mul");
        b_sep.undeclared.insert("muse_attn_paged_gate");
        b_sep.undeclared.insert("act_mul");
        RadBuildCtx c1 = build_ctx(0, 1);
        c1.max_spec = 15;
        assert(museglimmer_ktq::declare(&b_sep, mk.meta(), &c1) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        assert(count_op(b_sep, "muse_sigmoid_mul") == 0);
        assert(count_op(b_sep, "act_mul") == 0);
        auto pk16 = kit(b_sep, { 16 }, {});
        auto p16 = run_passes(b_sep, museglimmer_ktq::step, { pk16.get() }, 0, 1);
        assert(p16.size() == 1 && p16[0]->step_fail.empty());
        assert(report_lint(lint_step(b_sep, view(p16))) == 0);
        assert(count_issued(b_sep, *p16[0], "act_mul") == 0);
        assert(count_issued(b_sep, *p16[0], "sigmoid") == kLayers);
        assert(count_issued(b_sep, *p16[0], "mul") == kLayers);
        unsetenv("RADIANCE_MUSE_PREFILL_PIPE");
        unsetenv("KTQ_FUSE_AQ_F16");
    }

    std::printf("  -> OK\n");
}

RadEncoding make_u4_tcq_enc(int64_t tcq_rows = 256, bool rowf = true) {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_U4, 1, 1);
    const int tp = rad_enc_add_table(&e, "trellis", RAD_I8, 65536, 1);
    e.plane[tp].block[0] = tcq_rows;
    e.plane[tp].block[1] = 1;
    rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
    if (rowf) {
        rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
        rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
    } else {
        rad_enc_add_plane(&e, "scale", RAD_BF16, 1, 128);
    }
    return e;
}

RadEncoding make_iqr_table_head_enc(uint32_t codes_dt, int64_t entries, const char* tr = "") {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    if (tr && *tr) rad_enc_copy_str(e.transform, tr);
    rad_enc_add_plane(&e, "codes", codes_dt, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_BF16, 1, 128);
    rad_enc_add_table(&e, "table", RAD_I8, 1, entries);
    return e;
}

void test_dflash2_u4_tcq_tp4_and_iqr_rerank() {
    std::printf("[TEST] DFlash-2 u4 TCQ TP2/TP4 w_fc + uneven FFN (256) and IQR table logit_rerank...\n");

    /* 0. Direct helper alignment checks. */
    {
        const RadEncoding tcq256 = make_u4_tcq_enc(256, true);
        const RadEncoding tcq128 = make_u4_tcq_enc(128, true);
        const RadEncoding tcq512 = make_u4_tcq_enc(512, true);
        assert(rad::ktq::dflash_w8h_row_align(tcq256) == 256);
        assert(rad::ktq::dflash_w8h_row_align(tcq128) == 128);
        assert(rad::ktq::dflash_w8h_row_align(tcq512) == 512);
        assert(rad::ktq::dflash_w8h_col_align(tcq256) == 256);
        assert(rad::ktq::dflash_w8h_col_align(tcq128) == 256);
    }

    /* 1. Muse Glimmer 1.5 geometry (n_embd=6656, n_ff=19968, draft n_head=32 / kv=8) with u4 TCQ:
     *    - TP2 (share=3328): w_fc stays RAD_SHARD_ROW, FFN stays even 9984/rank.
     *    - TP4 (share=1664): tcq_rows=256 falls back to RAD_SHARD_NONE on w_fc and splits FFN
     *      unevenly at 256-column alignment (5120/5120/4864/4864).
     *    - TP4 (tcq_rows=128): w_fc still row-shards (1664 % 128 == 0), while FFN still splits
     *      at 256-column alignment because w_dn requires K % 256 == 0. */
    {
        const int64_t kE15 = 6656, kH15 = 32, kKv15 = 2, kDfKv15 = 8, kFf15 = 19968;
        MetaKV mk15 = with_dflash2(muse_meta());
        mk15.m.n_embd = kE15;
        mk15.m.n_head = kH15;
        mk15.m.n_head_kv = kKv15;
        mk15.m.n_ff = kFf15;
        mk15.set("draft.hidden_size", "6656")
            .set("draft.intermediate_size", "19968")
            .set("draft.num_attention_heads", "32")
            .set("draft.num_key_value_heads", "8");

        auto fill_muse15_u4_tcq = [&](const RadEncoding& fc_enc, const RadEncoding& l0_enc,
                                      const RadEncoding& l1_enc) {
            g_weights.clear();
            g_tok_form = 0;
            const int64_t qd = kH15 * kHd, kvd = kKv15 * kHd;
            for (int l = 0; l < kLayers; ++l) {
                auto add_t = [&](const char* suf, int stacked, int64_t r, int64_t c) {
                    g_weights.push_back({ "blk." + std::to_string(l) + "." + suf + ".weight",
                                          48, KTQI_CB_MAD, stacked, r, c, 0, 0 });
                };
                add_t("attn_q",      0, qd,        kE15);
                add_t("attn_gate",   0, qd,        kE15);
                add_t("attn_k",      0, kvd,       kE15);
                add_t("attn_v",      0, kvd,       kE15);
                add_t("attn_output", 0, kE15,      qd);
                add_t("ffn_gate_up", 1, 2 * kFf15, kE15);
                add_t("ffn_down",    0, kE15,      kFf15);
            }
            auto add_df = [&](const std::string& name, int stacked, int64_t r, int64_t c,
                              const RadEncoding& enc) {
                TestWeight tw{};
                tw.name = name;
                tw.stacked = stacked;
                tw.rows = r;
                tw.cols = c;
                tw.has_enc = true;
                tw.enc = enc;
                g_weights.push_back(tw);
            };
            const int64_t df_kvd = kDfKv15 * kHd;
            add_df("dflash.fc.weight", 0, kE15, 2 * kE15, fc_enc);
            for (int l = 0; l < 2; ++l) {
                const RadEncoding& le = (l == 0) ? l0_enc : l1_enc;
                const std::string pfx = "dflash.blk." + std::to_string(l) + ".";
                add_df(pfx + "attn_q.weight",      0, qd,        kE15,  le);
                add_df(pfx + "attn_k.weight",      0, df_kvd,    kE15,  le);
                add_df(pfx + "attn_v.weight",      0, df_kvd,    kE15,  le);
                add_df(pfx + "attn_output.weight", 0, kE15,      qd,    le);
                add_df(pfx + "ffn_gate_up.weight", 1, 2 * kFf15, kE15,  le);
                add_df(pfx + "ffn_down.weight",    0, kE15,      kFf15, le);
            }
        };

        auto check_single_dflash_ff_maps = [&](const RadBuilder& b) {
            for (int l = 0; l < 2; ++l) {
                for (const char* suf : { "ffn_gate_up", "ffn_down" }) {
                    const std::string dn = "dflash.blk." + std::to_string(l) + "." + suf + ".weight";
                    int n_map = 0;
                    for (const auto& mp : b.maps)
                        if (mp.declared == dn) ++n_map;
                    assert(n_map == 1);
                }
            }
        };

        const RadEncoding tcq256 = make_u4_tcq_enc(256, true);
        const RadEncoding tcq128 = make_u4_tcq_enc(128, true);
        const RadEncoding tcq256_bf16s = make_u4_tcq_enc(256, false);

        /* 1a. TP2 (share=3328): w_fc stays row-sharded, FFN stays even (9984/rank). */
        for (int rank = 0; rank < 2; ++rank) {
            fill_muse15_u4_tcq(tcq256, tcq256, tcq256);
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(rank, 2);
            ctx.max_spec = 15;
            assert(museglimmer_ktq::declare(&b, mk15.meta(), &ctx) == RAD_OK);
            check_single_dflash_ff_maps(b);
            const RecWeight* wfc = find_w(b, "dflash.fc.weight");
            assert(wfc && wfc->d.shard == RAD_SHARD_ROW && wfc->d.shape[0] == 3328);
            assert(find_b(b, "df_cpart") != nullptr);
            const RecBuf* bgu = find_b(b, "df_gate_up");
            const RecBuf* bff = find_b(b, "df_ffn");
            assert(bgu && bgu->d.shape[1] == 2 * 9984);
            assert(bff && bff->d.shape[1] == 9984);
            const RecWeight* wgu = find_w(b, "dflash.blk.0.ffn_gate_up.weight");
            const RecWeight* wdn = find_w(b, "dflash.blk.0.ffn_down.weight");
            assert(wgu && !wgu->span_set && wdn && !wdn->span_set);
            if (rank == 0) {
                auto ver = kit(b, { 16 }, {});
                auto cx  = context_pass(b, *ver);
                auto qp  = query_pass(b, 1, 16, 15);
                auto passes = run_passes(b, museglimmer_ktq::step,
                                         { ver.get(), cx.get(), qp.get() }, rank, 2);
                assert(steps_ok(passes));
                assert(report_lint(lint_step(b, view(passes))) == 0);
                assert(count_issued(b, *passes[1], "all_gather") == 1);
                assert(count_issued(b, *passes[2], "gemm_nt_q_gated") == 2);
            }
        }

        /* 1b. TP4 (share=1664, tcq_rows=256): w_fc falls back to RAD_SHARD_NONE; FFN splits
         * unevenly at 256-column alignment (5120/5120/4864/4864). */
        const int64_t want_lo[4] = { 0, 5120, 10240, 15104 };
        const int64_t want_hi[4] = { 5120, 10240, 15104, 19968 };
        for (int rank = 0; rank < 4; ++rank) {
            fill_muse15_u4_tcq(tcq256, tcq256, tcq256);
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(rank, 4);
            ctx.max_spec = 15;
            assert(museglimmer_ktq::declare(&b, mk15.meta(), &ctx) == RAD_OK);
            check_single_dflash_ff_maps(b);
            const RecWeight* wfc = find_w(b, "dflash.fc.weight");
            assert(wfc && wfc->d.shard == RAD_SHARD_NONE && wfc->d.shape[0] == kE15);
            assert(find_b(b, "df_cpart") == nullptr);
            const int64_t want_w = want_hi[rank] - want_lo[rank];
            const RecBuf* bgu  = find_b(b, "df_gate_up");
            const RecBuf* bff  = find_b(b, "df_ffn");
            const RecBuf* bffq = find_b(b, "df_ffq");
            const RecBuf* bffs = find_b(b, "df_ffs");
            assert(bgu  && bgu->d.shape[1]  == 2 * want_w);
            assert(bff  && bff->d.shape[1]  == want_w);
            assert(bffq && bffq->d.shape[1] == want_w);
            assert(bffs && bffs->d.shape[1] == want_w / 128);
            for (int l = 0; l < 2; ++l) {
                const std::string pfx = "dflash.blk." + std::to_string(l) + ".";
                const RecWeight* wgu  = find_w(b, (pfx + "ffn_gate_up.weight").c_str());
                const RecWeight* wgus = find_w(b, (pfx + "ffn_gate_up.scale").c_str());
                const RecWeight* wdn  = find_w(b, (pfx + "ffn_down.weight").c_str());
                const RecWeight* wdns = find_w(b, (pfx + "ffn_down.scale").c_str());
                assert(wgu  && wgu->span_set  && wgu->span_lo  == want_lo[rank] && wgu->span_hi  == want_hi[rank]);
                assert(wgus && wgus->span_set && wgus->span_lo == want_lo[rank] && wgus->span_hi == want_hi[rank]);
                assert(wdn  && wdn->span_set  && wdn->span_lo  == want_lo[rank] && wdn->span_hi  == want_hi[rank]);
                assert(wdns && wdns->span_set && wdns->span_lo == want_lo[rank] && wdns->span_hi == want_hi[rank]);
            }
            if (rank == 0 || rank == 2) {
                auto ver = kit(b, { 16 }, {});
                auto cx  = context_pass(b, *ver);
                auto qp  = query_pass(b, 1, 16, 15);
                auto passes = run_passes(b, museglimmer_ktq::step,
                                         { ver.get(), cx.get(), qp.get() }, rank, 4);
                assert(steps_ok(passes));
                assert(report_lint(lint_step(b, view(passes))) == 0);
                assert(count_issued(b, *passes[1], "all_gather") == 0);
                assert(count_issued(b, *passes[2], "gemm_nt_q_gated") == 2);
            }
        }

        /* 1c. TP4 with tcq_rows=128: w_fc row-shards cleanly (1664 % 128 == 0), while FFN still
         * uses 256-column alignment for w_dn (kFK=256). */
        {
            fill_muse15_u4_tcq(tcq128, tcq128, tcq128);
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(0, 4);
            ctx.max_spec = 15;
            assert(museglimmer_ktq::declare(&b, mk15.meta(), &ctx) == RAD_OK);
            check_single_dflash_ff_maps(b);
            const RecWeight* wfc = find_w(b, "dflash.fc.weight");
            assert(wfc && wfc->d.shard == RAD_SHARD_ROW && wfc->d.shape[0] == 1664);
            assert(find_b(b, "df_cpart") != nullptr);
            const RecWeight* wdn = find_w(b, "dflash.blk.0.ffn_down.weight");
            assert(wdn && wdn->span_set && wdn->span_lo == 0 && wdn->span_hi == 5120);
        }

        /* 1d. TP4 u4 TCQ with group=128 BF16 scale (!rowf): w_dn.scale uses group span (/128). */
        {
            fill_muse15_u4_tcq(tcq256_bf16s, tcq256_bf16s, tcq256_bf16s);
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(2, 4);
            ctx.max_spec = 15;
            assert(museglimmer_ktq::declare(&b, mk15.meta(), &ctx) == RAD_OK);
            const RecWeight* wdn  = find_w(b, "dflash.blk.0.ffn_down.weight");
            const RecWeight* wdns = find_w(b, "dflash.blk.0.ffn_down.scale");
            assert(wdn  && wdn->span_set  && wdn->span_lo  == 10240 && wdn->span_hi  == 15104);
            assert(wdns && wdns->span_set && wdns->span_lo == 10240 / 128 &&
                   wdns->span_hi == 15104 / 128);
        }

        /* 1e. Mixed DFlash-2 on TP4: plain rotated i8 (g128) on fc + layer 0, u4 TCQ on layer 1.
         * w_fc stays row-sharded (1664) and layer 1 triggers 256-aligned uneven FFN split. */
        {
            RadEncoding plain_i8{};
            rad_enc_clear(&plain_i8);
            rad_enc_copy_str(plain_i8.scheme, "affine");
            rad_enc_copy_str(plain_i8.transform, "fwht128");
            rad_enc_add_plane(&plain_i8, "codes", RAD_I8, 1, 1);
            rad_enc_add_plane(&plain_i8, "scale", RAD_BF16, 1, 128);
            fill_muse15_u4_tcq(plain_i8, plain_i8, tcq256);
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(0, 4);
            ctx.max_spec = 15;
            assert(museglimmer_ktq::declare(&b, mk15.meta(), &ctx) == RAD_OK);
            check_single_dflash_ff_maps(b);
            const RecWeight* wfc = find_w(b, "dflash.fc.weight");
            assert(wfc && wfc->d.shard == RAD_SHARD_ROW && wfc->d.shape[0] == 1664);
            const RecWeight* wdn1 = find_w(b, "dflash.blk.1.ffn_down.weight");
            assert(wdn1 && wdn1->span_set && wdn1->span_lo == 0 && wdn1->span_hi == 5120);
        }
    }

    /* 2. logit_rerank gating for unrotated affine u2..u6 IQR scalar-table output.weight. */
    {
        MetaKV mk = with_dflash2(muse_meta());
        struct IqrHeadCase { uint32_t dt; int bits; };
        const IqrHeadCase ok_cases[] = {
            { RAD_U2, 2 },
            { RAD_U3, 3 },
            { RAD_U4, 4 },
            { RAD_U5, 5 },
            { RAD_U6, 6 },
        };
        for (const IqrHeadCase& tc : ok_cases) {
            const RadEncoding he = make_iqr_table_head_enc(tc.dt, (int64_t)1 << tc.bits);
            assert(rad::ktq::dflash_head_is_iqr_table(he));
            for (int world : { 1, 2, 4 }) {
                fill_ktq_trunk(48);
                add_dflash2_i8_weights();
                TestWeight hw{};
                hw.name = "output.weight";
                hw.rows = kVocab;
                hw.cols = kEmbd;
                hw.has_enc = true;
                hw.enc = he;
                g_weights.push_back(hw);

                RadBuilder b;
                RadBuildCtx ctx = build_ctx(0, world);
                ctx.max_spec = 15;
                assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
                assert(count_op(b, "logits_gemm") == 1);
                assert(count_op(b, "muse_logits_gemm_softcap") == 0);
                assert(count_op(b, "logit_softcap") == 1);
                assert(count_op(b, "logit_rerank") == 1);
                assert(count_op(b, "ktqi_rerank") == 0);
                for (const auto& op : b.ops) {
                    if (op.op == "logit_rerank") assert(param_i(op, "R", -1) == 32);
                }
                const RecBuf* bcand = find_b(b, "df_cand");
                const RecBuf* bunary = find_b(b, "df_unary");
                assert(bcand && bcand->d.shape[1] == 32);
                assert(bunary && bunary->d.shape[1] == 32);

                if (tc.dt == RAD_U4 && (world == 1 || world == 2)) {
                    auto ver = kit(b, { 16 }, {});
                    auto cx  = context_pass(b, *ver);
                    auto qp  = query_pass(b, 1, 16, 15);
                    auto passes = run_passes(b, museglimmer_ktq::step,
                                             { ver.get(), cx.get(), qp.get() }, 0, world);
                    assert(steps_ok(passes));
                    assert(report_lint(lint_step(b, view(passes))) == 0);
                    assert(count_issued(b, *passes[2], "logit_rerank") == 1);
                }
            }
        }

        /* Invalid heads for logit_rerank_iqr must keep logit_rerank disabled (df_cand width 16). */
        std::vector<RadEncoding> bad_heads;
        bad_heads.push_back(make_iqr_table_head_enc(RAD_U4, 16, "fwht128"));   /* rotated */
        bad_heads.push_back(make_u4_tcq_enc(256, true));                       /* trellis */
        bad_heads.push_back(make_iqr_table_head_enc(RAD_U7, 128));             /* > u6 */
        bad_heads.push_back(make_iqr_table_head_enc(RAD_U1, 2));               /* < u2 */
        bad_heads.push_back(make_iqr_table_head_enc(RAD_U2, 5));               /* entries > 2^B */
        bad_heads.push_back(make_iqr_table_head_enc(RAD_U2, 1));               /* entries < 2 */
        {   /* affine u4 with zero plane instead of table */
            RadEncoding e{};
            rad_enc_clear(&e);
            rad_enc_copy_str(e.scheme, "affine");
            rad_enc_add_plane(&e, "codes", RAD_U4, 1, 1);
            rad_enc_add_plane(&e, "scale", RAD_BF16, 1, 128);
            rad_enc_add_plane(&e, "zero", RAD_U8, 1, 128);
            bad_heads.push_back(e);
        }
        {   /* affine u4 with F32 table (embed_tq), not I8 */
            RadEncoding e{};
            rad_enc_clear(&e);
            rad_enc_copy_str(e.scheme, "affine");
            rad_enc_add_plane(&e, "codes", RAD_U4, 1, 1);
            rad_enc_add_plane(&e, "scale", RAD_BF16, 1, 128);
            rad_enc_add_table(&e, "table", RAD_F32, 1, 16);
            bad_heads.push_back(e);
        }
        {   /* affine u4 scalar table with wrong scale group (256 != 128) */
            RadEncoding e{};
            rad_enc_clear(&e);
            rad_enc_copy_str(e.scheme, "affine");
            rad_enc_add_plane(&e, "codes", RAD_U4, 1, 1);
            rad_enc_add_plane(&e, "scale", RAD_BF16, 1, 256);
            rad_enc_add_table(&e, "table", RAD_I8, 1, 16);
            bad_heads.push_back(e);
        }
        {   /* affine u4 vector grid (codes.block[1] = 4, grid table) */
            RadEncoding e{};
            rad_enc_clear(&e);
            rad_enc_copy_str(e.scheme, "affine");
            rad_enc_add_plane(&e, "codes", RAD_U4, 1, 4);
            rad_enc_add_plane(&e, "scale", RAD_BF16, 1, 128);
            rad_enc_add_table(&e, "grid", RAD_I8, 16, 4);
            bad_heads.push_back(e);
        }
        for (const RadEncoding& bad : bad_heads) {
            assert(!rad::ktq::dflash_head_is_iqr_table(bad));
            fill_ktq_trunk(48);
            add_dflash2_i8_weights();
            TestWeight hw{};
            hw.name = "output.weight";
            hw.rows = kVocab;
            hw.cols = kEmbd;
            hw.has_enc = true;
            hw.enc = bad;
            g_weights.push_back(hw);

            RadBuilder b;
            RadBuildCtx ctx = build_ctx(0, 1);
            ctx.max_spec = 15;
            assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
            assert(count_op(b, "logit_rerank") == 0);
            assert(count_op(b, "ktqi_rerank") == 0);
            const RecBuf* bcand = find_b(b, "df_cand");
            assert(bcand && bcand->d.shape[1] == 16);
        }
    }

    std::printf("  -> OK\n");
}

void test_r080_glimmer_tuning_fusions_and_parity() {
    std::printf("[TEST] r0.8.0 tuning: f16 KtqAq, gate_rot/ar_sw_rot kill-switches, vision RAM groups, DFlash2 v2.12 parity...\n");

    auto fill_gqa16_f16 = [&](int m_rate) {
        g_weights.clear();
        g_tok_form = 0;
        const int64_t qd = 32 * kHd, kvd = kKvAll * kHd;
        for (int l = 0; l < kLayers; ++l) {
            auto add = [&](const char* suf, int stacked, int64_t r, int64_t c) {
                g_weights.push_back({ "blk." + std::to_string(l) + "." + suf + ".weight",
                                      m_rate, KTQI_CB_MAD, stacked, r, c, 0, 0 });
            };
            add("attn_q",      0, qd,     kEmbd);
            add("attn_gate",   0, qd,     kEmbd);
            add("attn_k",      0, kvd,    kEmbd);
            add("attn_v",      0, kvd,    kEmbd);
            add("attn_output", 0, kEmbd,  qd);
            add("ffn_gate_up", 1, 2*kFf,  kEmbd);
            add("ffn_down",    0, kEmbd,  kFf);
        }
    };

    /* 1. Critical aq_o guard + A/B env kill-switches on explicit act="f16" trunk (TP1 & TP2). */
    {
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        MetaKV mk = with_dflash2(muse_meta());
        mk.m.n_head = 32;
        RadBuildCtx ctx2 = build_ctx(0, 2);
        ctx2.max_tok = 512;
        ctx2.max_spec = 15;

        /* 1a. Default (all fusions ON): decode T=16 (<= 128) uses muse_attn_paged_gate_rot + muse_ar_sandwich_norm_rot;
         * prefill T=256 (> 128) exits aq_f16 to keep compact 2*K scratch stride (muse_sandwich_norm + ktqi_nt_prep). */
        fill_gqa16_f16(48);
        add_dflash2_i8_weights(1, 512, 32);
        RadBuilder bon;
        assert(museglimmer_ktq::declare(&bon, mk.meta(), &ctx2) == RAD_OK);
        {
            auto pk16 = kit(bon, { 16 }, {});
            auto p16 = run_passes(bon, museglimmer_ktq::step, { pk16.get() }, 0, 2);
            assert(p16.size() == 1 && p16[0]->step_fail.empty());
            assert(report_lint(lint_step(bon, view(p16))) == 0);
            assert(count_issued(bon, *p16[0], "muse_attn_paged_gate_rot") == kLayers);
            assert(count_issued(bon, *p16[0], "muse_attn_paged_gate") == 0);
            assert(count_issued(bon, *p16[0], "muse_ar_sandwich_norm_rot") == 2 * kLayers - 1);
            assert(count_issued(bon, *p16[0], "muse_ar_post_norm_add") == 1);
            assert(count_issued(bon, *p16[0], "ktqi_actq") == 1 + kLayers);  /* L0 attn + L*down */
            assert(count_issued(bon, *p16[0], "muse_sigmoid_mul") == 0);
            assert(count_issued(bon, *p16[0], "silu_mul") == 0);
            assert(count_issued(bon, *p16[0], "ktqi_nt_prep") == 0);
        }
        {
            auto pk256 = kit(bon, {}, { 256 });
            auto p256 = run_passes(bon, museglimmer_ktq::step, { pk256.get() }, 0, 2);
            assert(p256.size() == 1 && p256[0]->step_fail.empty());
            assert(report_lint(lint_step(bon, view(p256))) == 0);
            assert(count_issued(bon, *p256[0], "muse_attn_paged_gate") == kLayers - 1);
            assert(count_issued(bon, *p256[0], "attn_paged") == 1);  /* last-layer fv_last_rows gathers 1 row before gating */
            assert(count_issued(bon, *p256[0], "muse_attn_paged_gate_rot") == 0);
            /* Prefill T=256 > 128 stays out of wide 4*E aq_f16: compact scratch + muse_sandwich_norm + ktqi_nt_prep.
             * Only the last-layer fv_last_rows (R=1) takes aq_o(f16) + muse_ar_sandwich_norm_rot + aq_down(f16). */
            assert(count_issued(bon, *p256[0], "muse_ar_sandwich_norm_rot") == 1);
            assert(count_issued(bon, *p256[0], "muse_sandwich_norm_rot") == 0);
            assert(count_issued(bon, *p256[0], "muse_sandwich_norm") == 0);
            assert(count_issued(bon, *p256[0], "ktqi_nt_prep") == 2 * kLayers - 1);
            assert(count_issued(bon, *p256[0], "muse_sigmoid_mul") == 0);
            assert(count_issued(bon, *p256[0], "silu_mul") == kLayers - 1);
            assert(count_issued(bon, *p256[0], "ktqi_actq") == 2);  /* last-layer R=1 o + down */
        }
        /* 1a-TP1: world=1 decode T=16 uses muse_sandwich_norm_rot across all 2*L - 1 sandwich junctions! */
        {
            RadBuildCtx ctx1 = build_ctx(0, 1);
            ctx1.max_tok = 512;
            ctx1.max_spec = 15;
            RadBuilder b1;
            assert(museglimmer_ktq::declare(&b1, mk.meta(), &ctx1) == RAD_OK);
            auto pk16 = kit(b1, { 16 }, {});
            auto p16 = run_passes(b1, museglimmer_ktq::step, { pk16.get() }, 0, 1);
            assert(p16.size() == 1 && p16[0]->step_fail.empty());
            assert(report_lint(lint_step(b1, view(p16))) == 0);
            assert(count_issued(b1, *p16[0], "muse_attn_paged_gate_rot") == kLayers);
            assert(count_issued(b1, *p16[0], "muse_sandwich_norm_rot") == 2 * kLayers - 1);
            assert(count_issued(b1, *p16[0], "muse_post_norm_add") == 1);
            assert(count_issued(b1, *p16[0], "ktqi_actq") == 1 + kLayers);  /* L0 attn + L*down */
        }

        /* 1b. RADIANCE_MUSE_ATTN_GATE_ROT=0: MUST keep muse_attn_paged_gate active at q_len <= 32
         * (aq_o form="f16" never disables gated attention fusion!), while prefill still uses aq_o. */
        setenv("RADIANCE_MUSE_ATTN_GATE_ROT", "0", 1);
        RadBuilder b_nogr;
        assert(museglimmer_ktq::declare(&b_nogr, mk.meta(), &ctx2) == RAD_OK);
        assert(count_op(b_nogr, "muse_attn_paged_gate_rot") == 0);
        assert(count_op(b_nogr, "muse_attn_paged_gate") == kLayers);
        {
            auto pk16 = kit(b_nogr, { 16 }, {});
            auto p16 = run_passes(b_nogr, museglimmer_ktq::step, { pk16.get() }, 0, 2);
            assert(p16.size() == 1 && p16[0]->step_fail.empty());
            assert(report_lint(lint_step(b_nogr, view(p16))) == 0);
            assert(count_issued(b_nogr, *p16[0], "muse_attn_paged_gate") == kLayers);
            assert(count_issued(b_nogr, *p16[0], "attn_paged") == 0);
            assert(count_issued(b_nogr, *p16[0], "muse_sigmoid_mul") == 0);
        }
        unsetenv("RADIANCE_MUSE_ATTN_GATE_ROT");

        /* 1c. RADIANCE_MUSE_AR_SANDWICH_ROT=0: falls back to muse_ar_post_norm_add + ktqi_actq(f16). */
        setenv("RADIANCE_MUSE_AR_SANDWICH_ROT", "0", 1);
        RadBuilder b_noar;
        assert(museglimmer_ktq::declare(&b_noar, mk.meta(), &ctx2) == RAD_OK);
        assert(count_op(b_noar, "muse_ar_sandwich_norm_rot") == 0);
        assert(count_op(b_noar, "muse_sandwich_norm_rot") == 0);
        {
            auto pk16 = kit(b_noar, { 16 }, {});
            auto p16 = run_passes(b_noar, museglimmer_ktq::step, { pk16.get() }, 0, 2);
            assert(p16.size() == 1 && p16[0]->step_fail.empty());
            assert(report_lint(lint_step(b_noar, view(p16))) == 0);
            assert(count_issued(b_noar, *p16[0], "muse_ar_sandwich_norm_rot") == 0);
            assert(count_issued(b_noar, *p16[0], "muse_ar_post_norm_add") == 2 * kLayers);
            assert(count_issued(b_noar, *p16[0], "ktqi_actq") == 3 * kLayers);  /* attn + ffn + down */
        }
        unsetenv("RADIANCE_MUSE_AR_SANDWICH_ROT");
        unsetenv("RADIANCE_KTQ_PREFILL");
    }

    /* 2. Vision adapter/projection RAM placement & zero group collision with DFlash-2 + probe ar_slots_bounded. */
    {
        fill_gqa16_f16(48);
        add_dflash2_i8_weights(1, 512, 32);
        MetaKV mk = with_vision(with_dflash2(muse_meta()), 4);
        mk.m.n_head = 32;
        RadArchProbe pr{};
        assert(museglimmer_ktq::probe(mk.meta(), &pr) == RAD_OK && pr.ar_slots_bounded == 1);

        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 15;
        ctx.max_enc_patches = 64;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);

        /* DFlash-2 layers live at [kLayers, kLayers + 2); vision layers & adapter/proj live at >= kLayers + 2. */
        const int min_vis_layer = (int)kLayers + 2;
        for (const char* vn : { "v.blk.0.proj.weight", "v.mlp.fc1.weight",
                                "v.mlp.fc2.weight", "v.proj.weight" }) {
            const RecWeight* w = find_w(b, vn);
            assert(w != nullptr);
            assert(w->d.group.layer >= min_vis_layer && w->d.group.expert == -1);
        }
        const RecWeight* df0 = find_w(b, "dflash.blk.0.attn_q.weight");
        assert(df0 != nullptr && df0->d.group.layer == (int)kLayers &&
               df0->d.group.expert == -1);
    }

    /* 3. DFlash-2 v2.12.0 parity in rad_block_dflash2_ktq.h:
     *    - conv_group_size=256 resolves dflash_conv_add_rmsnorm (while capping had_quant_i8g at <=128)
     *    - on_wire setting w_thead declares df_dlog as RAD_F32
     *    - allow_mixed_kv + layer_types + no_rope_layers declares split KV + op_cstore_full/op_store_full
     *    - rad_lora_source_targeted suppresses gemm_nt_q_multi */
    {
        /* 3a. conv_group_size=256 + LoRA guard on gemm_nt_q_multi. */
        fill_gqa16_f16(48);
        add_dflash2_i8_weights(1, 512, 32);
        MetaKV mk = with_dflash2(muse_meta());
        mk.m.n_head = 32;
        mk.set("draft.dflash_config.conv_group_size", "256");
        RadBuilder b;
        assert(rad_lora_root(&b, "draft.", "") == RAD_OK);
        b.lora_targets.insert("k_proj");
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 15;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        assert(count_op(b, "dflash_conv_add_rmsnorm") > 0);
        assert(count_op(b, "dflash_conv_had_quant_i8g") == 0);
        assert(count_op(b, "gemm_nt_q_multi") == 0);  /* k_proj targeted by LoRA */

        /* 3b. Direct declare_dflash2_from_meta: w_thead -> RAD_F32 df_dlog, allow_mixed_kv -> split KV. */
        RadBuilder bm;
        MetaKV mm = with_dflash2(muse_meta());
        mm.set("draft.layer_types", "sliding_attention full_attention")
          .set("draft.no_rope_layers", "1");
        rad::arch::Geom tg{};
        RadBuildCtx mctx = build_ctx(0, 1);
        mctx.max_spec = 15;
        assert(rad::arch::geom_from(tg, mm.meta(), &mctx, "bf16", RAD_BF16) == RAD_OK);
        rad::arch::Names nm("");
        rad_buf src_b = rad::arch::decl_b(&bm, "taps_src", RAD_BF16, { tg.max_tok, 2 * tg.n_embd });
        rad_weight tok_w = rad::arch::decl_w(&bm, "token_embd.weight", RAD_BF16, { tg.n_vocab, tg.n_embd },
                                             RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, rad::arch::grp_model());
        rad_weight head_w = rad::arch::decl_w(&bm, "output.weight", RAD_BF16, { tg.n_vocab, tg.n_embd },
                                              RAD_ACCESS_VOCAB, RAD_SHARD_NONE, rad::arch::grp_model());
        add_dflash2_i8_weights(1, 512, kHeads);
        rad::ktq::Dflash2 df{};
        rad::ktq::Dflash2::Wire dw{};
        rad_kvgroup kvd = 0;
        rad::ktq::Dflash2MetaOpts o{};
        o.base_layer = (int)kLayers;
        o.n_taps = 2;
        o.src_buf = src_b;
        o.tok_embd = tok_w;
        o.allow_mixed_kv = true;
        o.on_wire_ctx = &head_w;
        o.on_wire = [](RadBuilder*, const rad::arch::Geom&, int64_t, int64_t,
                       rad::ktq::Dflash2& d, rad::ktq::Dflash2::Wire&, void* u) -> int {
            d.w_thead = *static_cast<rad_weight*>(u);
            return RAD_OK;
        };
        assert(rad::ktq::declare_dflash2_from_meta(&bm, nm, mm.meta(), &mctx, tg, o, &df, &dw, &kvd) == RAD_OK);
        const RecBuf* bdlog = find_b(bm, "df_dlog");
        assert(bdlog != nullptr && bdlog->d.dtype == RAD_F32);
        assert(df.kv_full != 0 && df.op_cstore_full != 0 && df.op_store_full != 0);
        assert(bm.drafter.window == 0);
        assert(df.cfg.full_mask == 0x2u && df.cfg.no_rope_mask == 0x2u);
    }

    std::printf("  -> OK\n");
}

void test_hybrid_w8h_trellis_tp1_tp2_tp4() {
    std::printf("[TEST] Hybrid ktqi + W8hForm::Trellis (u5/u6/u7, rowf, group=128, tcq_rb) + BF16/IQ8R on TP1/TP2/TP4...\n");
    auto make_tcq = [](uint32_t dt, int64_t tcq_rows, bool rowf, int64_t w_rb = 1) {
        RadEncoding e{};
        rad_enc_clear(&e);
        rad_enc_copy_str(e.scheme, "trellis");
        rad_enc_copy_str(e.transform, "fwht128");
        rad_enc_add_plane(&e, "codes", dt, 1, 1);
        const int tp = rad_enc_add_table(&e, "trellis", RAD_I8, 65536, 1);
        e.plane[tp].block[0] = tcq_rows;
        e.plane[tp].block[1] = w_rb;
        rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
        if (rowf) {
            rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
            rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
        } else {
            rad_enc_add_plane(&e, "scale", RAD_BF16, 1, 128);
        }
        return e;
    };

    const RadEncoding u6_rowf   = make_tcq(RAD_U6, 256, true);
    const RadEncoding u7_g128   = make_tcq(RAD_U7, 256, false);
    const RadEncoding u5_rb8    = make_tcq(RAD_U5, 256, false, 8);
    assert(rad::ktq::ktq_i8_encoding(u6_rowf));
    assert(rad::ktq::ktq_i8_encoding(u7_g128));
    assert(rad::ktq::ktq_i8_encoding(u5_rb8));
    assert(rad::ktq::ktq_i8_row_align(u6_rowf) == 256);
    assert(rad::ktq::ktq_i8_col_align(u6_rowf) == 256);
    assert(rad::ktq::ktq_i8_col_align(u7_g128) == 256);

    /* 1. TP1 & TP2 hybrid mix:
     *    - Layer 0: attn_q/gate = u6 rowf trellis, attn_k/v = BF16, attn_output = u7 g128 trellis,
     *               ffn_gate_up = u6 rowf trellis, ffn_down = u5 tcq_rb=8 trellis.
     *    - Layer 1: attn = ktqi, attn_output = ktqi, ffn_gate_up = IQ8R, ffn_down = u6 rowf trellis.
     *    - Rest: ktqi + DFlash-2 + vision metadata intact. */
    for (int world : { 1, 2 }) {
        fill_ktq_trunk(64);
        add_dflash2_i8_weights();
        /* Remove layer 0 attn_k/attn_v from g_weights so they stay plain BF16. */
        g_weights.erase(
            std::remove_if(g_weights.begin(), g_weights.end(),
                           [](const TestWeight& w) {
                               return w.name == "blk.0.attn_k.weight" || w.name == "blk.0.attn_v.weight";
                           }),
            g_weights.end());
        for (auto& w : g_weights) {
            if (w.name == "blk.0.attn_q.weight" || w.name == "blk.0.attn_gate.weight" ||
                w.name == "blk.0.ffn_gate_up.weight" || w.name == "blk.1.ffn_down.weight") {
                w.has_enc = true;
                w.enc = u6_rowf;
            } else if (w.name == "blk.0.attn_output.weight") {
                w.has_enc = true;
                w.enc = u7_g128;
            } else if (w.name == "blk.0.ffn_down.weight") {
                w.has_enc = true;
                w.enc = u5_rb8;
            } else if (w.name == "blk.1.ffn_gate_up.weight") {
                w.i8 = 2;  /* IQ8R */
            }
        }
        MetaKV mk = with_dflash2(muse_meta());
        mk.set("ktq.act.*", "a8g128");
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, world);
        ctx.max_spec = 15;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);

        /* Verify trellis views, scale views, exact codes_bytes, and w_rb=8 param on blk.0.ffn_down. */
        const RecWeight* wq0 = find_w(b, "blk.0.attn_q.weight");
        const RecWeight* sq0 = find_w(b, "blk.0.attn_q.scale");
        const RecWeight* wo0 = find_w(b, "blk.0.attn_output.weight");
        const RecWeight* so0 = find_w(b, "blk.0.attn_output.scale");
        const RecWeight* dn0 = find_w(b, "blk.0.ffn_down.weight");
        auto planes_eq = [](const RecWeight* w, const char* want) {
            return w && w->d.planes && std::strcmp(w->d.planes, want) == 0;
        };
        assert(planes_eq(wq0, "codes,trellis,trellis.mad") && wq0->d.dtype == RAD_U6);
        assert(planes_eq(sq0, "scale,scale.col") && sq0->d.dtype == RAD_F32);
        assert(planes_eq(wo0, "codes,trellis,trellis.mad") && wo0->d.dtype == RAD_U7);
        assert(planes_eq(so0, "scale") && so0->d.dtype == RAD_BF16);
        assert(planes_eq(dn0, "codes,trellis,trellis.mad") && dn0->d.dtype == RAD_U5);

        bool saw_w_rb8 = false;
        int n_trunk_gemm_q = 0;
        for (const auto& op : b.ops) {
            if (op.op != "gemm_nt_q" || param_s(op, "dtype") != "i8a8h") continue;
            if (param_i(op, "w_rb", 0) == 8) saw_w_rb8 = true;
            if (!op.w.empty() && op.w[0] >= 1 && (size_t)op.w[0] <= b.weights.size()) {
                const std::string& wn = b.weights[(size_t)op.w[0] - 1].name;
                if (wn == "blk.0.attn_q.weight" || wn == "blk.0.attn_output.weight" ||
                    wn == "blk.0.ffn_down.weight")
                    ++n_trunk_gemm_q;
            }
        }
        assert(saw_w_rb8);
        assert(n_trunk_gemm_q == 3);

        /* Exact packed codes_bytes on rank 0: u6 [q_dim, kEmbd] * 6 / 8. */
        const auto& m0 = museglimmer_ktq::g_model[0];
        const int64_t q_dim_r = (kHeads * kHd) / world;
        assert(m0.layers[0].wq.bits == 6);
        assert(m0.layers[0].wq.codes_bytes == (q_dim_r * kEmbd * 6 + 7) / 8);
        assert(m0.layers[0].wo.bits == 7);
        assert(m0.layers[0].wdown.bits == 5 && m0.layers[0].wdown.i8_w_rb == 8);

        /* Step + lint at decode (T=1), verify (T=16), and prefill (T=200). */
        for (int T : { 1, 16, 200 }) {
            auto pk = (T == 200) ? kit(b, {}, { 200 }) : kit(b, { T }, {});
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(steps_ok(passes));
            assert(report_lint(lint_step(b, view(passes))) == 0);
        }
    }

    /* 2. TP4 uneven FFN split (Muse Glimmer 1.5 n_ff=19968 -> 5120/5120/4864/4864) when FFN uses
     *    W8hForm::Trellis (tcq_rows=256, kFK=256) so every rank's N and K align to 256. */
    {
        const int64_t kE15 = 6656, kH15 = 48, kKv15 = 4, kFf15 = 19968;
        MetaKV mk15 = muse_meta();
        mk15.m.n_embd = kE15;
        mk15.m.n_head = kH15;
        mk15.m.n_head_kv = kKv15;
        mk15.m.n_ff = kFf15;
        g_weights.clear();
        for (int l = 0; l < kLayers; ++l) {
            auto push_ktq = [&](const char* suf, int64_t r, int64_t c) {
                g_weights.push_back({ "blk." + std::to_string(l) + "." + suf, 64, KTQI_CB_MAD, 0, r, c });
            };
            push_ktq("attn_q.weight",      kH15 * kHd,  kE15);
            push_ktq("attn_gate.weight",   kH15 * kHd,  kE15);
            push_ktq("attn_k.weight",      kKv15 * kHd, kE15);
            push_ktq("attn_v.weight",      kKv15 * kHd, kE15);
            push_ktq("attn_output.weight", kE15,        kH15 * kHd);
            TestWeight wgu{ "blk." + std::to_string(l) + ".ffn_gate_up.weight", 0, 0, 0, 2 * kFf15, kE15 };
            wgu.has_enc = true;
            wgu.enc = u6_rowf;
            TestWeight wdn{ "blk." + std::to_string(l) + ".ffn_down.weight", 0, 0, 0, kE15, kFf15 };
            wdn.has_enc = true;
            wdn.enc = (l % 2 == 0) ? u6_rowf : u7_g128;
            g_weights.push_back(wgu);
            g_weights.push_back(wdn);
        }
        const int64_t exp_ff[4] = { 5120, 5120, 4864, 4864 };
        for (int rank = 0; rank < 4; ++rank) {
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(rank, 4);
            assert(museglimmer_ktq::declare(&b, mk15.meta(), &ctx) == RAD_OK);
            assert(museglimmer_ktq::g_model[rank].g.n_ff == exp_ff[rank]);
        }
    }

    /* 3. Mixing W8hForm::Trellis with ktqi inside one shared-input group (attn_q vs attn_gate) -> supported (#495). */
    {
        fill_ktq_trunk(64);
        for (auto& w : g_weights) {
            if (w.name == "blk.0.attn_q.weight") {
                w.has_enc = true;
                w.enc = u6_rowf;
            }
        }
        RadBuilder b;
        MetaKV mk = muse_meta();
        RadBuildCtx ctx = build_ctx(0, 1);
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        for (int T : { 1, 8, 64 }) {
            auto pk = (T >= 32) ? kit(b, {}, { T }) : kit(b, { T }, {});
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 1);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
        }
    }

    std::printf("  -> OK\n");
}

void test_padded_ktqi_lm_head_and_rerank() {
    std::printf("[TEST] Padded ktqi output.weight (202048 -> 202112 & 202240) + RAD_MAP_PAD + ktqi_rerank...\n");
    constexpr int64_t kUnpaddedV = 202048;
    constexpr int64_t kPad128V   = 202112;
    constexpr int64_t kPad256V   = 202240;

    /* 1. TP1 & TP2 with 202048 vocab and 202112 R16 K7 ktqi head (+ DFlash-2 ktqi_rerank).
     *    First run checks convert-time RAD_MAP_PAD via ktq.head_pad=1; second run checks
     *    automatic serve-time detection without any ktq.head_pad metadata. */
    for (int world : { 1, 2 }) {
        for (int with_meta_pad : { 1, 0 }) {
            fill_ktq_trunk(64);
            add_dflash2_i8_weights();
            g_weights.push_back({ "output.weight", 112, KTQI_CB_MAD, 0, kPad128V, kEmbd, 1 });
            MetaKV mk = with_dflash2(muse_meta());
            mk.m.n_vocab = kUnpaddedV;
            if (with_meta_pad) mk.set("ktq.head_pad", "1");
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(0, world);
            ctx.max_spec = 15;
            assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);

            /* Verify RAD_MAP_PAD emitted when ktq.head_pad=1, and RAD_MAP_COPY otherwise. */
            bool saw_head_map = false;
            for (const auto& nm : b.maps) {
                if (nm.declared != "output.weight") continue;
                saw_head_map = true;
                if (with_meta_pad) {
                    assert(nm.mode == RAD_MAP_PAD && nm.concat_dim == 0 &&
                           !nm.src_rows.empty() && nm.src_rows[0] == kPad128V);
                } else {
                    assert(nm.mode == RAD_MAP_COPY);
                }
            }
            assert(saw_head_map);

            /* Exposed logits buffer has exact unpadded vocab width (202048); logits_pad has 202112. */
            const RecBuf* blog = find_b(b, "logits");
            const RecBuf* bpad = find_b(b, "logits_pad");
            assert(blog && blog->d.shape[1] == kUnpaddedV);
            assert(bpad && bpad->d.shape[1] == kPad128V);
            assert(b.logits >= 1 && (size_t)b.logits <= b.bufs.size() &&
                   b.bufs[(size_t)b.logits - 1].name == "logits");

            /* Verify ktqi_dense head runs at N=202112 with fused softcap (v11: no separate
             * logit_softcap op; the cast_f32_f32 slice still copies [0, 202048) from logits_pad),
             * and DFlash-2 ktqi_rerank receives N=202112 (vocab_off=0). */
            bool saw_head_ktqi = false, saw_slice = false, saw_cap = false, saw_rerank = false;
            for (const auto& op : b.ops) {
                if (op.op == "ktqi_dense" && param_i(op, "N", 0) == kPad128V) {
                    saw_head_ktqi = true;
                    assert(std::fabs(param_d(op, "softcap", 0.0) - 20.0) < 1e-9);
                }
                if (op.op == "cast" && param_s(op, "from") == "f32" && param_s(op, "to") == "f32" &&
                    param_i(op, "n", 0) == kUnpaddedV)
                    saw_slice = true;
                if (op.op == "logit_softcap" && param_i(op, "n", 0) == kUnpaddedV) saw_cap = true;
                if (op.op == "ktqi_rerank" && param_i(op, "N", 0) == kPad128V &&
                    param_i(op, "vocab_off", 0) == 0)
                    saw_rerank = true;
            }
            assert(saw_head_ktqi && saw_slice && !saw_cap && saw_rerank);
            assert(!museglimmer_ktq::g_model[0].cap_from_pad);
            assert(museglimmer_ktq::g_model[0].head_softcap_fused);
            assert(museglimmer_ktq::g_model[0].op_logits_slice != 0);

            /* 202112 is odd in 128-row blocks, so TP2 R16 uses whole-head ktqi_dense + fused softcap. */
            assert(museglimmer_ktq::g_model[0].op_logits_span == 0);

            auto pk = kit(b, { 1 }, {});
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(steps_ok(passes));
            assert(report_lint(lint_step(b, view(passes))) == 0);
            assert(count_issued(b, *passes[0], "logit_softcap") == 0);
        }
    }

    /* 2. TP2 with 202240 R16 head (256-aligned): activates op_logits_span + all_gather into
     *    logits_pad, then fuses [0, 202048) slice directly into chained logit_softcap. */
    {
        fill_ktq_trunk(64);
        g_weights.push_back({ "output.weight", 112, KTQI_CB_MAD, 0, kPad256V, kEmbd, 1 });
        MetaKV mk = muse_meta();
        mk.m.n_vocab = kUnpaddedV;
        mk.set("ktq.head_pad_rows", "202240");
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 2);
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        assert(museglimmer_ktq::g_model[0].op_logits_span != 0);
        assert(museglimmer_ktq::g_model[0].op_logits_gather != 0);
        assert(museglimmer_ktq::g_model[0].head_softcap_fused);
        assert(!museglimmer_ktq::g_model[0].cap_from_pad);
        assert(museglimmer_ktq::g_model[0].op_logits_slice != 0);
        auto pk = kit(b, { 1 }, {});
        auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 2);
        assert(steps_ok(passes));
        assert(report_lint(lint_step(b, view(passes))) == 0);
        assert(count_issued(b, *passes[0], "all_gather") == 1);
        assert(count_issued(b, *passes[0], "logit_softcap") == 0);
    }

    /* 2b. Zero-all_gather sharded rows=natural padded ktqi head on TP2 (202048 -> 202112 & 202240)
     *     and TP4 (202048 -> 202112): each rank loads only its 128-aligned span covering
     *     [vocab_off, vocab_off + n_vocab), writes sharded logits with fused slice+softcap and
     *     sharded DFlash-2 ktqi_rerank (exact span_lo vocab_off), and emits zero all_gather at
     *     every batch size (T=1, 16, 64). */
    for (int64_t pad_v : { kPad128V, kPad256V }) {
        const int64_t exp_lo[2]  = { 0, 100992 };
        const int64_t exp_n[2]   = { 101120, 101120 };
        const int64_t exp_off[2] = { 0, 32 };
        for (int rank = 0; rank < 2; ++rank) {
            fill_ktq_trunk(64);
            add_dflash2_i8_weights();
            g_weights.push_back({ "output.weight", 104, KTQI_CB_MAD, 0, pad_v, kEmbd, 0 });  /* r16=0 */
            MetaKV mk = with_dflash2(muse_meta());
            mk.m.n_vocab = kUnpaddedV;
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(rank, 2);
            ctx.max_spec = 15;
            assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);

            const auto& mr = museglimmer_ktq::g_model[rank];
            assert(!mr.wt_head.replicated);
            assert(mr.head_rows == exp_n[rank]);
            assert(mr.head_vocab == kUnpaddedV / 2);
            assert(mr.head_col_off == exp_off[rank]);
            assert(mr.wt_head.span_lo == exp_lo[rank]);
            assert(mr.op_logits_span == 0 && mr.op_logits_gather == 0);
            assert(mr.head_softcap_fused && !mr.cap_from_pad && mr.op_logits_slice != 0);

            const RecBuf* blog = find_b(b, "logits");
            const RecBuf* bpad = find_b(b, "logits_pad");
            assert(blog && blog->d.shape[1] == kUnpaddedV / 2);
            assert(bpad && bpad->d.shape[1] == exp_n[rank]);

            const RecWeight* wrec = find_w(b, "output.weight.record");
            const RecWeight* wsvh = find_w(b, "output.weight.svh");
            assert(wrec && wrec->span_set && wrec->span_lo == exp_lo[rank] / 16 &&
                   wrec->span_hi == (exp_lo[rank] + exp_n[rank]) / 16);
            assert(wsvh && wsvh->span_set && wsvh->span_lo == exp_lo[rank] &&
                   wsvh->span_hi == exp_lo[rank] + exp_n[rank]);

            bool saw_rr = false;
            for (const auto& op : b.ops) {
                if (op.op == "ktqi_rerank" && param_i(op, "N", 0) == exp_n[rank] &&
                    param_i(op, "vocab_off", -1) == exp_lo[rank] &&
                    param_i(op, "own_off", -1) == (int64_t)rank * (kUnpaddedV / 2) &&
                    param_i(op, "own_n", 0) == kUnpaddedV / 2)
                    saw_rr = true;
            }
            assert(saw_rr);

            for (int T : { 1, 16, 64 }) {
                auto pk = kit(b, { T }, {});
                auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, rank, 2);
                assert(steps_ok(passes));
                assert(report_lint(lint_step(b, view(passes))) == 0);
                assert(count_issued(b, *passes[0], "all_gather") == 0);
                assert(count_issued(b, *passes[0], "logit_softcap") == 0);
            }
        }
    }
    {
        /* TP4 natural padded head (202048 -> 202112): ranks own 50512 each. */
        const int64_t exp_lo[4]  = { 0, 50432, 100992, 151424 };
        const int64_t exp_n[4]   = { 50560, 50688, 50560, 50688 };
        const int64_t exp_off[4] = { 0, 80, 32, 112 };
        for (int rank = 0; rank < 4; ++rank) {
            fill_ktq_trunk(64);
            g_weights.push_back({ "output.weight", 104, KTQI_CB_MAD, 0, kPad128V, kEmbd, 0 });
            MetaKV mk = muse_meta();
            mk.m.n_vocab = kUnpaddedV;
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(rank, 4);
            assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
            const auto& mr = museglimmer_ktq::g_model[rank];
            assert(!mr.wt_head.replicated);
            assert(mr.head_rows == exp_n[rank] && mr.head_vocab == kUnpaddedV / 4 &&
                   mr.head_col_off == exp_off[rank] && mr.wt_head.span_lo == exp_lo[rank]);
        }
    }
    {
        /* Softcap=0 fallback on padded head keeps cast_f32_f32 slice active. */
        fill_ktq_trunk(64);
        g_weights.push_back({ "output.weight", 104, KTQI_CB_MAD, 0, kPad128V, kEmbd, 0 });
        MetaKV mk = muse_meta();
        mk.m.n_vocab = kUnpaddedV;
        mk.set("text_config.final_logit_softcapping", "0");
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(1, 2);
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        assert(!museglimmer_ktq::g_model[1].cap_from_pad);
        assert(museglimmer_ktq::g_model[1].op_logits_slice != 0);
        auto pk = kit(b, { 1 }, {});
        auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 1, 2);
        assert(steps_ok(passes));
        assert(report_lint(lint_step(b, view(passes))) == 0);
        assert(count_issued(b, *passes[0], "cast") >= 1);
        assert(count_issued(b, *passes[0], "logit_softcap") == 0);
    }

    /* 3. Invalid pad sizes and padded non-ktqi head are refused with RAD_E_SHAPE. */
    {
        fill_ktq_trunk(64);
        MetaKV mk = muse_meta();
        mk.m.n_vocab = kUnpaddedV;
        mk.set("ktq.head_pad_rows", "202100");  /* not a multiple of 128 */
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_E_SHAPE);
    }
    {
        fill_ktq_trunk(64);
        MetaKV mk = muse_meta();
        mk.m.n_vocab = kUnpaddedV;
        mk.set("ktq.head_pad_rows", "202624");  /* +576 >= 512 */
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_E_SHAPE);
    }
    {
        fill_ktq_trunk(64);
        /* Padded non-ktqi (plain i8) output.weight must be refused. */
        g_weights.push_back({ "output.weight", 0, 0, 0, kPad128V, kEmbd, 0, 1 });
        MetaKV mk = muse_meta();
        mk.m.n_vocab = kUnpaddedV;
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_E_SHAPE);
    }

    std::printf("  -> OK\n");
}

void test_mixed_ktqi_i8_attention_group() {
    std::printf("[TEST] Mixed ktqi (attn_q/k/v) + i8a8h (attn_gate) in one attention input group (#495)...\n");

    auto fill_mixed_ktqi_i8_attn = [&](int m_rate) {
        g_weights.clear();
        for (int l = 0; l < kLayers; ++l) {
            char buf[64];
            auto add_ktqi = [&](const char* fmt, int64_t r, int64_t c, int stk) {
                std::snprintf(buf, sizeof buf, fmt, l);
                g_weights.push_back({ buf, m_rate, KTQI_CB_MAD, stk, r, c, 0, 0 });
            };
            auto add_i8 = [&](const char* fmt, int64_t r, int64_t c) {
                std::snprintf(buf, sizeof buf, fmt, l);
                g_weights.push_back({ buf, 0, 0, 0, r, c, 0, 1 });
            };
            add_ktqi("blk.%d.attn_q.weight",      32 * kHd, kEmbd, 0);
            add_i8  ("blk.%d.attn_gate.weight",   32 * kHd, kEmbd);
            add_ktqi("blk.%d.attn_k.weight",      2 * kHd,  kEmbd, 0);
            add_i8  ("blk.%d.attn_v.weight",      2 * kHd,  kEmbd);
            add_ktqi("blk.%d.attn_output.weight", kEmbd, 32 * kHd, 0);
            add_ktqi("blk.%d.ffn_gate_up.weight", 2 * kFf, kEmbd, 1);
            add_ktqi("blk.%d.ffn_down.weight",    kEmbd, kFf, 0);
        }
    };

    for (int a8_mode : { 0, 1 }) {
        for (int world : { 1, 2 }) {
            fill_mixed_ktqi_i8_attn(64);
            MetaKV mk = muse_meta();
            mk.m.n_head = 32;
            if (a8_mode) mk.set("ktq.act.*", "a8g128");
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(0, world);
            ctx.max_tok = 1024;
            ctx.tp_wire_lossy = 0;
            assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
            for (int l = 0; l < kLayers; ++l)
                assert(museglimmer_ktq::g_model[0].layers[(size_t)l].attn_has_bf16);

            /* Exact had_quant_act_i8g count: attn_gate/attn_v are i8a8h while attn_q/k,
             * attn_output and FFN weights are ktqi, so only i8_attn declares that op.
             * Whole-token steps issue it once per layer.  Two-lane prefill overlap issues it
             * once per slice (run_attn_in -> issue_rows) for each trunk layer, leaving the
             * FV tail layer to the single main-loop issue path. */
            auto want_i8_attn_q = [&](const Kit& pk, int64_t T) -> int64_t {
                const auto& mm = museglimmer_ktq::g_model[0];
                const bool use_overlap = mm.overlap && !pk.b.spec_parent && T >= 512;
                const bool fv = (mm.fv_kv_only && pk.b.n_out == 0 && T > 0) ||
                                (mm.fv_on && pk.b.n_out > 0 && pk.b.n_out < T &&
                                 pk.b.n_out <= mm.g.max_logit_rows && pk.b.out_ids != nullptr &&
                                 !pk.b.spec_parent);
                return use_overlap ? 2 * (kLayers - (fv ? 1 : 0)) + (fv ? 1 : 0) : kLayers;
            };

            for (int T : { 1, 8, 64, 1024 }) {
                auto pk = (T >= 32) ? kit(b, {}, { T }) : kit(b, { T }, {});
                auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
                assert(passes.size() == 1 && passes[0]->step_fail.empty());
                assert(report_lint(lint_step(b, view(passes))) == 0);
                assert(count_issued(b, *passes[0], "had_quant_act_i8g") == want_i8_attn_q(*pk, T));
            }
            /* FV-A3 mid-chunk prefill (n_out == 0) with i8a8h attn_v on last layer. */
            {
                auto pk = kit(b, {}, { 128 });
                pk->b.n_out = 0;
                pk->b.out_ids = nullptr;
                auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
                assert(passes.size() == 1 && passes[0]->step_fail.empty());
                assert(report_lint(lint_step(b, view(passes))) == 0);
                assert(count_issued(b, *passes[0], "had_quant_act_i8g") == want_i8_attn_q(*pk, 128));
            }
        }
    }
    std::printf("  -> OK\n");
}

void test_hybrid_cub_and_mad_a8g128() {
    std::printf("[TEST] hybrid mad (a8g128) + cub (f16) container, cub output.weight, and rerank disable...\n");

    auto find_w = [](const std::string& name) -> TestWeight& {
        for (auto& w : g_weights)
            if (w.name == name) return w;
        assert(false && "weight not found");
        return g_weights[0];
    };

    /* 1. Hybrid trunk (layer 0 mixed mad+cub at K4.5/K5.0/K5.25, layers 1..7 mad) + cub R16 head + DFlash2, with ktq.act.*=a8g128. */
    {
        fill_ktq_trunk(48);
        find_w("blk.0.attn_k.weight").cb = KTQI_CB_CUB;
        find_w("blk.0.attn_k.weight").m  = 72;   /* K4.500 (RateFrac MODE 0) */
        find_w("blk.0.attn_v.weight").cb = KTQI_CB_CUB;
        find_w("blk.0.attn_v.weight").m  = 80;   /* K5.000 (RateInt<5>) */
        find_w("blk.0.ffn_down.weight").cb = KTQI_CB_CUB;
        find_w("blk.0.ffn_down.weight").m  = 84; /* K5.250 (RateFrac MODE 0) */
        g_weights.push_back({ "output.weight", 120, KTQI_CB_CUB, 0, kVocab, kEmbd, 1, 0 });
        add_dflash2_i8_weights(1);

        MetaKV mk = with_dflash2(muse_meta());
        mk.set("ktq.act.*", "a8g128");
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 15;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);

        const auto& mm = museglimmer_ktq::g_model[0];
        const auto& l0 = mm.layers[0];
        const auto& l1 = mm.layers[1];
        assert(std::strcmp(l0.wq.act, "a8g128") == 0);
        assert(std::strcmp(l0.wk.act, "f16") == 0 && l0.wk.codebook == KTQI_CB_CUB);
        assert(std::strcmp(l0.wv.act, "f16") == 0 && l0.wv.codebook == KTQI_CB_CUB);
        assert(std::strcmp(l0.wdown.act, "f16") == 0 && l0.wdown.codebook == KTQI_CB_CUB);
        assert(std::strcmp(mm.wt_head.act, "f16") == 0 && mm.wt_head.codebook == KTQI_CB_CUB);
        assert(l0.aq_attn.op == 0 && l0.aq_attn.op_f16 == 0 && l0.aq_down.op == 0 && l0.aq_down.op_f16 != 0);
        assert(l1.aq_attn.op != 0 && l1.aq_down.op != 0);
        assert(mm.df2.op_rr_ext != 0);
        const RecOp* rr = b.op_of(mm.df2.op_rr_ext);
        assert(rr && rr->op == "ktqi_rerank" && param_s(*rr, "codebook") == "cub");

        bool saw_cub_f16 = false, saw_cub_head_f16 = false, saw_mad_a8 = false;
        for (const auto& op : b.ops) {
            if (op.op != "ktqi_dense") continue;
            if (param_s(op, "codebook") == "cub") {
                const std::string wn = b.weights[op.w[0] - 1].name;
                if (wn == "output.weight.record") {
                    assert(param_s(op, "act") == "f16");
                    saw_cub_head_f16 = true;
                } else {
                    assert(param_s(op, "act") == "f16");
                    saw_cub_f16 = true;
                }
            } else if (param_s(op, "codebook") == "mad") {
                assert(param_s(op, "act") == "a8g128");
                saw_mad_a8 = true;
            }
        }
        assert(saw_cub_f16 && saw_cub_head_f16 && saw_mad_a8);

        for (int T : { 1, 16, 128 }) {
            auto pk = (T == 128) ? kit(b, {}, { T }) : kit(b, { T }, {});
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 1);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
        }
    }

    /* 2. Natural 128-row padded cub output.weight on TP2 (rerank active) and TP4 keeps PR #487 sharding. */
    {
        const int64_t kUnpaddedV = 202048;
        const int64_t kPad128V   = 202112;
        {
            fill_ktq_trunk(48);
            g_weights.push_back({ "output.weight", 104, KTQI_CB_CUB, 0, kPad128V, kEmbd, 0, 0 });
            add_dflash2_i8_weights(1);
            MetaKV mk = with_dflash2(muse_meta());
            mk.m.n_vocab = kUnpaddedV;
            mk.set("ktq.act.*", "a8g128");
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(1, 2);
            ctx.max_spec = 15;
            assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
            const auto& mr = museglimmer_ktq::g_model[1];
            assert(!mr.wt_head.replicated && mr.wt_head.codebook == KTQI_CB_CUB);
            assert(std::strcmp(mr.wt_head.act, "f16") == 0);
            assert(mr.wt_head.span_lo == 100992 && mr.head_rows == 101120 && mr.head_col_off == 32);
            assert(mr.df2.op_rr_ext != 0);
            const RecOp* rr = b.op_of(mr.df2.op_rr_ext);
            assert(rr && rr->op == "ktqi_rerank" && param_s(*rr, "codebook") == "cub" &&
                   param_i(*rr, "N", 0) == 101120 && param_i(*rr, "vocab_off", -1) == 100992);
        }
        {
            fill_ktq_trunk(48);
            g_weights.push_back({ "output.weight", 104, KTQI_CB_CUB, 0, kPad128V, kEmbd, 0, 0 });
            add_dflash2_i8_weights(1);
            MetaKV mk = with_dflash2(muse_meta());
            mk.m.n_vocab = kUnpaddedV;
            mk.set("ktq.act.*", "a8g128");
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(1, 4);
            assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
            const auto& mr = museglimmer_ktq::g_model[1];
            assert(!mr.wt_head.replicated && mr.wt_head.codebook == KTQI_CB_CUB);
            assert(std::strcmp(mr.wt_head.act, "f16") == 0);
            assert(mr.wt_head.span_lo == 50432 && mr.head_rows == 50688 && mr.head_col_off == 80);
            assert(mr.df2.op_rr_ext == 0);
        }
    }

    /* 3. cub below K4.5 (m=70) is refused cleanly at load. */
    {
        fill_ktq_trunk(48);
        RadEncoding bad_cub{};
        /* Build a syntactically valid mad K4.375 encoding then rewrite transform to cub/h128/k4.375. */
        assert(ktqi_encoding_make(70, KTQI_CB_MAD, 0, kVocab, kEmbd, &bad_cub) == RAD_OK);
        rad_enc_copy_str(bad_cub.transform, "cub/h128/k4.375");
        TestWeight tw{};
        tw.name = "output.weight"; tw.rows = kVocab; tw.cols = kEmbd; tw.has_enc = true; tw.enc = bad_cub;
        g_weights.push_back(tw);
        MetaKV mk = muse_meta();
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_E_FORMAT);
    }

    std::printf("  -> OK\n");
}

void test_shape_probe_preserves_live_slot() {
    std::printf("[TEST] probe reports shape_probe_ok=1 and shape_probe declare leaves live slot untouched...\n");
    fill_ktq_trunk(48);
    MetaKV mk_live = muse_meta();
    RadArchProbe pr{};
    assert(museglimmer_ktq::probe(mk_live.meta(), &pr) == RAD_OK);
    assert(pr.shape_probe_ok == 1);

    RadBuilder b_live;
    RadBuildCtx c_live = build_ctx(0, 1);
    c_live.max_tok = 512;
    assert(museglimmer_ktq::declare(&b_live, mk_live.meta(), &c_live) == RAD_OK);

    const auto& live = museglimmer_ktq::g_model[0];
    const int64_t live_max_tok  = live.g.max_tok;
    const rad_buf live_bx       = live.b_x;
    const size_t  live_nlayers  = live.layers.size();
    const rad_op  live_l0_q     = live.layers[0].op_q;
    const bool    live_media    = live.media;
    const bool    live_have_df2 = live.have_df2;
    assert(live_max_tok == 512 && !live_media && !live_have_df2);

    /* Run shape_probe=1 on the same slot_base=0 with vision + DFlash2 and smaller max_tok=64. */
    add_dflash2_i8_weights(1);
    MetaKV mk_probe = with_dflash2(with_vision(muse_meta(), 4));
    assert(museglimmer_ktq::probe(mk_probe.meta(), &pr) == RAD_OK);
    assert(pr.shape_probe_ok == 1);
    RadBuilder b_probe;
    RadBuildCtx c_probe = build_ctx(0, 1);
    c_probe.shape_probe     = 1;
    c_probe.max_tok         = 64;
    c_probe.max_spec        = 15;
    c_probe.max_enc_patches = 64;
    assert(museglimmer_ktq::declare(&b_probe, mk_probe.meta(), &c_probe) == RAD_OK);

    assert(live.g.max_tok == live_max_tok);
    assert(live.b_x == live_bx);
    assert(live.layers.size() == live_nlayers);
    assert(live.layers[0].op_q == live_l0_q);
    assert(live.media == live_media);
    assert(live.have_df2 == live_have_df2);

    auto pk = kit(b_live, { 4 }, {});
    auto passes = run_passes(b_live, museglimmer_ktq::step, { pk.get() }, 0, 1);
    assert(passes.size() == 1 && passes[0]->step_fail.empty());
    assert(report_lint(lint_step(b_live, view(passes))) == 0);
    std::printf("  -> OK\n");
}

void test_qkv_norm_rope_kv_store_fallback() {
    std::printf("[TEST] Stock chained qkv_norm_rope_kv_store middle fallback when muse_qk_norm_rope_kv is absent...\n");
    /* 1. muse_qk_norm_rope_kv undeclared -> declares & issues qkv_norm_rope_kv_store (bf16 & i8 KV),
     * including TP2 prefill overlap (T=1024) and slice_attn. */
    for (int kv_dt : { (int)RAD_BF16, (int)RAD_I8 }) {
        fill_ktq_trunk(48);
        MetaKV mk = muse_meta();
        for (int world : { 1, 2 }) {
            RadBuilder b;
            b.undeclared.insert("muse_qk_norm_rope_kv");
            b.undeclared.insert("muse_rope_table");
            RadBuildCtx ctx = build_ctx(0, world);
            ctx.max_tok = 1024;
            ctx.max_spec = 15;
            ctx.kv_dtype = kv_dt;
            ctx.tp_wire_lossy = 0;
            assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
            assert(count_op(b, "muse_qk_norm_rope_kv") == 0);
            assert(count_op(b, "qkv_norm_rope_kv_store") == kLayers);

            int n_rot_layers = 0, n_nope_layers = 0;
            for (const auto& op : b.ops) {
                if (op.op != "qkv_norm_rope_kv_store") continue;
                assert(op.optional);
                assert(param_i(op, "v_norm", -1) == 0);
                assert(std::fabs(param_d(op, "q_mult", -1.0) - 3.87) < 1e-4);
                assert(param_s(op, "mode") == "neox");
                assert(param_s(op, "dtype") == "bf16");
                assert(param_s(op, "kv_dtype") == (kv_dt == RAD_I8 ? "i8" : "bf16"));
                const long long rdim = param_i(op, "rotary_dim", -1);
                if (rdim == kHd) ++n_rot_layers;
                else if (rdim == 0) ++n_nope_layers;
                else assert(false && "unexpected rotary_dim");
            }
            assert(n_rot_layers == 6 && n_nope_layers == 2);

            for (int T : { 1, 16, 1024 }) {
                if (world == 1 && T == 1024) continue;
                auto pk = (T >= 1024) ? kit(b, {}, { T }) : kit(b, { T }, {});
                auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
                assert(passes.size() == 1 && passes[0]->step_fail.empty());
                assert(report_lint(lint_step(b, view(passes))) == 0);
                const int want_qkv = (world == 2 && T == 1024) ? 2 * (kLayers - 1) + 1 : kLayers;
                assert(count_issued(b, *passes[0], "qkv_norm_rope_kv_store") == want_qkv);
                assert(count_issued(b, *passes[0], "muse_qk_norm_rope_kv") == 0);
                assert(count_issued(b, *passes[0], "rope") == 0);
                assert(count_issued(b, *passes[0], "kv_store") == 0);
            }
        }
    }

    /* 2. RADIANCE_MUSE_FUSE_QK_KV=0 disables muse_qk_norm_rope_kv and activates qkv_norm_rope_kv_store. */
    {
        setenv("RADIANCE_MUSE_FUSE_QK_KV", "0", 1);
        fill_ktq_trunk(48);
        MetaKV mk = muse_meta();
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 15;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        unsetenv("RADIANCE_MUSE_FUSE_QK_KV");
        assert(count_op(b, "muse_qk_norm_rope_kv") == 0);
        assert(count_op(b, "qkv_norm_rope_kv_store") == kLayers);
        auto pk = kit(b, { 16 }, {});
        auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 1);
        assert(passes.size() == 1 && passes[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(passes))) == 0);
        assert(count_issued(b, *passes[0], "qkv_norm_rope_kv_store") == kLayers);
        assert(count_issued(b, *passes[0], "rope") == 0);
        assert(count_issued(b, *passes[0], "kv_store") == 0);
    }

    /* 3. Both muse_qk_norm_rope_kv and qkv_norm_rope_kv_store refused -> falls back to 5 separate ops. */
    {
        fill_ktq_trunk(48);
        MetaKV mk = muse_meta();
        RadBuilder b;
        b.undeclared.insert("muse_qk_norm_rope_kv");
        b.undeclared.insert("muse_rope_table");
        b.refuse.insert("qkv_norm_rope_kv_store");
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 15;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        for (const auto& lay : museglimmer_ktq::g_model[0].layers)
            assert(lay.op_qkv_store == 0);
        auto pk = kit(b, { 16 }, {});
        auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 1);
        assert(passes.size() == 1 && passes[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(passes))) == 0);
        assert(count_issued(b, *passes[0], "qkv_norm_rope_kv_store") == 0);
        assert(count_issued(b, *passes[0], "rope") == 12);
        assert(count_issued(b, *passes[0], "kv_store") == kLayers);
    }

    /* 4. Pure cub trunk (attn_output.weight = cub) enables muse_attn_paged_gate_rot and tree_rot. */
    {
        g_weights.clear();
        for (int l = 0; l < kLayers; ++l) {
            char buf[64];
            auto add = [&](const char* fmt, int64_t r, int64_t c, int stk) {
                std::snprintf(buf, sizeof buf, fmt, l);
                g_weights.push_back({ buf, 88, KTQI_CB_CUB, stk, r, c, 0, 0 });
            };
            add("blk.%d.attn_q.weight",      32 * kHd, kEmbd, 0);
            add("blk.%d.attn_gate.weight",   32 * kHd, kEmbd, 0);
            add("blk.%d.attn_k.weight",      kKvAll * kHd, kEmbd, 0);
            add("blk.%d.attn_v.weight",      kKvAll * kHd, kEmbd, 0);
            add("blk.%d.attn_output.weight", kEmbd, 32 * kHd, 0);
            add("blk.%d.ffn_gate_up.weight", 2 * kFf, kEmbd, 1);
            add("blk.%d.ffn_down.weight",    kEmbd, kFf, 0);
        }
        add_dflash2_i8_weights();
        MetaKV mk = with_dflash2(muse_meta());
        mk.m.n_head = 32;  /* gqa=16 on TP2 */
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 2);
        ctx.max_spec = 16;
        ctx.draft_tree = 1;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        for (const auto& lay : museglimmer_ktq::g_model[0].layers) {
            assert(lay.wo.codebook == KTQI_CB_CUB);
            assert(lay.op_attn_gate_rot != 0);
            assert(lay.op_attn_gate_tree_rot != 0);
        }
        auto pk = kit(b, { 16 }, {});
        auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 2);
        assert(passes.size() == 1 && passes[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(passes))) == 0);
        assert(count_issued(b, *passes[0], "muse_attn_paged_gate_rot") == kLayers);
    }
    std::printf("  -> OK\n");
}

void test_tp4_sizing_declare_op_sequence() {
    /* CT701 TP4 regression: the real declare (max_tok=8192) vs sizing declares
     * (shape_probe, 256/1024/4096) must emit the IDENTICAL op-name sequence --
     * Radiance's Builder refuses a sizing declare whose op at an index differs.
     * Before the fix the 256-row sizing declare dropped the 2*layers lane
     * overlap=1 all_reduce ops (+ 2 kv_len_trim), so the final gather_rows /
     * rmsnorm slid into the real declare's all_reduce slot (op 2685). */
    std::printf("[TEST] TP4 sizing declare emits identical op sequence at 256/1024/4096 vs 8192...\n");
    unsetenv("RADIANCE_MUSE_PREFILL_PIPE");
    fill_ktq_trunk(48);
    MetaKV mk = muse_meta();
    const RadModelMeta* meta = mk.meta();
    RadBuilder real;
    RadBuildCtx ctx = build_ctx(0, 4);
    ctx.max_tok = 8192;
    assert(museglimmer_ktq::declare(&real, meta, &ctx) == RAD_OK);
    std::vector<std::string> want;
    for (const auto& op : real.ops) want.push_back(op.op);
    assert(!want.empty());
    int n_lane = 0;
    for (const auto& op : real.ops)
        if (op.op == "all_reduce" && param_i(op, "overlap", 0) == 1) ++n_lane;
    assert(n_lane == 2 * kLayers);  /* lane ARs declared at the real max_tok */
    for (int64_t probe_tok : { 256LL, 1024LL, 4096LL }) {
        RadBuilder probe;
        RadBuildCtx pc = build_ctx(0, 4);
        pc.max_tok = probe_tok;
        pc.shape_probe = 1;
        assert(museglimmer_ktq::declare(&probe, meta, &pc) == RAD_OK);
        assert(probe.ops.size() == want.size());
        for (size_t i = 0; i < want.size(); ++i) assert(probe.ops[i].op == want[i]);
        int pn = 0;
        for (const auto& op : probe.ops)
            if (op.op == "all_reduce" && param_i(op, "overlap", 0) == 1) ++pn;
        assert(pn == n_lane);
    }
    std::printf("  -> OK\n");
}

void test_dflash2_shares_an_identical_head() {
    std::printf("[TEST] DFlash-2 shares an identical BF16 target head...\n");
    for (int world : { 1, 2 }) for (bool same : { false, true }) for (bool softcap : { false, true }) {
        const bool share = same && !softcap && world == 1;
        fill_ktq_trunk(48);
        add_dflash2_i8_weights();
        MetaKV mk = with_dflash2(muse_meta());
        if (softcap) mk.set("draft.dflash_config.final_logit_softcapping", "20");
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, world);
        ctx.max_spec = 15;
        g_same_head = same;
        const int rc = museglimmer_ktq::declare(&b, mk.meta(), &ctx);
        g_same_head = false;
        assert(rc == RAD_OK);
        assert((find_w(b, "dflash.draft_head.weight") == nullptr) == share);
        const RecBuf* dlog = find_b(b, "df_dlog");
        assert(dlog != nullptr && dlog->d.dtype == (uint32_t)(share ? RAD_F32 : RAD_BF16));
    }
    std::printf("  -> OK\n");
}

/* Issue #64: opt-in BF16 sliding-window KV with i8 full-context and DFlash2 KV.
 * Default must leave every KV dtype untouched; explicit true must require --kv-cache-dtype i8
 * and give every per-layer KV op (plain store, fused QK/rope KV, paged attention, gate/tree)
 * the dtype of its bound group while leaving draft ops i8. */
void test_swa_kv_bf16_option() {
    // Windows keeps the existing boolean at index zero alongside the KTQ enum.
    using museglimmer_ktq::option_count;
    using museglimmer_ktq::option_at;
    assert(option_count() == 2 && !option_at(-1) && !option_at(2));
    const auto* swa = option_at(0);
    const auto* verify = option_at(1);
    assert(swa && !std::strcmp(swa->key, "swa-kv-bf16") && swa->type == RAD_OPT_BOOL);
    assert(!std::strcmp(swa->deflt, "false"));
    assert(verify && !std::strcmp(verify->key, "int8-verify") && verify->type == RAD_OPT_ENUM);
    assert(!std::strcmp(verify->deflt, "auto") && verify->n_values == 3);

    std::printf("[TEST] Issue #64: opt-in swa-kv-bf16 (BF16 sliding / i8 full + DFlash2 KV)...\n");
    auto setup = []() {
        fill_gqa16_trunk(48);
        add_dflash2_i8_weights();
    };
    auto tree_meta = []() {
        MetaKV m = with_dflash2(muse_meta());
        m.set("ktq.act.*", "a8g128");
        m.m.n_head = 32;
        return m;
    };
    auto tree_ctx = []() {
        RadBuildCtx c = build_ctx(0, 1);
        c.max_spec = 16;   /* 16-node DFlash-2 tree uses 17 verify rows. */
        c.draft_tree = 1;
        return c;
    };
    RadParam swa_on[]  = { RAD_INT("swa-kv-bf16", 1) };
    RadParam swa_off[] = { RAD_INT("swa-kv-bf16", 0) };

    auto check_kv_dtypes = [&](const RadBuilder& b, const char* win_dt,
                               const char* full_dt, const char* draft_dt) {
        /* Groups: [kv_sliding, kv_full, kv_draft, kv_draft_full]. */
        assert(b.kv_groups.size() >= 3);
        assert(std::string(rad_dtype_name(b.kv_groups[0].d.dtype)) == win_dt);
        assert(std::string(rad_dtype_name(b.kv_groups[1].d.dtype)) == full_dt);
        for (size_t g = 2; g < b.kv_groups.size(); ++g)
            assert(std::string(rad_dtype_name(b.kv_groups[g].d.dtype)) == draft_dt);
        std::vector<int> layer_group(kLayers, 0);
        for (const auto& bind : b.binds)
            if (bind.first >= 0 && bind.first < kLayers && bind.second >= 1 && bind.second <= 2)
                layer_group[(size_t)bind.first] = bind.second;
        const size_t draft_begin = b.kv_groups[2].decl_op;
        int n_win = 0, n_full = 0, n_draft = 0, n_trunk_store = 0, n_qkrk = 0;
        int cur_store_layer = -1;
        for (size_t i = 0; i < b.ops.size(); ++i) {
            const RecOp& op = b.ops[i];
            const std::string dt = param_s(op, "kv_dtype");
            if (dt.empty()) continue;
            if (i >= draft_begin) {
                assert(dt == draft_dt);
                ++n_draft;
                continue;
            }
            /* Trunk layers declare both kv_store and (when fused) muse_qk_norm_rope_kv once
             * each per layer, adjacent in order; only one is issued. Classify by bound group
             * or window param, not by dtype string equality, so uniform defaults work too. */
            std::string want;
            rad_kvgroup g = 0;
            if (op.op == "kv_store" || op.op == "muse_qk_norm_rope_kv") {
                if (op.op == "kv_store") cur_store_layer = n_trunk_store++;
                else                     ++n_qkrk;
                assert(cur_store_layer >= 0 && cur_store_layer < kLayers);
                g = layer_group[(size_t)cur_store_layer];
                assert(g >= 1 && g <= 2);
                want = rad_dtype_name(b.kv_groups[(size_t)(g - 1)].d.dtype);
            } else {
                const long long window = param_i(op, "window", -1);
                assert(window == 2048 || window == 0);
                g = window == 2048 ? 1 : 2;
                want = window == 2048 ? win_dt : full_dt;
            }
            assert(dt == want);
            if (g == 1) ++n_win; else ++n_full;
        }
        /* Store declarations cover all 8 trunk layers; drafter stores are excluded above. */
        assert(n_trunk_store == kLayers);
        assert(n_qkrk == kLayers);
        assert(n_win > 0 && n_full > 0 && n_draft > 0);
    };

    /* 1. Default: no option, default bf16 KV -> every group and op stays bf16. */
    {
        setup();
        MetaKV mk = tree_meta();
        RadBuildCtx ctx = tree_ctx();
        RadBuilder b;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        check_kv_dtypes(b, "bf16", "bf16", "bf16");
    }

    /* 2. Default i8 KV, option omitted or explicitly false -> every group and op stays i8. */
    for (int with_off = 0; with_off < 2; ++with_off) {
        setup();
        MetaKV mk = tree_meta();
        if (with_off) { mk.m.options = swa_off; mk.m.n_options = 1; }
        RadBuildCtx ctx = tree_ctx();
        ctx.kv_dtype = RAD_I8;
        RadBuilder b;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        check_kv_dtypes(b, "i8", "i8", "i8");
    }

    /* 3. Opt-in with i8: bf16 sliding, i8 full and i8 draft across every per-layer path,
     *    including tree and fused gate ops, with a clean step + lint. */
    {
        setup();
        MetaKV mk = tree_meta();
        mk.m.options = swa_on;
        mk.m.n_options = 1;
        RadBuildCtx ctx = tree_ctx();
        ctx.kv_dtype = RAD_I8;
        RadBuilder b;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        check_kv_dtypes(b, "bf16", "i8", "i8");
        assert(count_op(b, "attn_paged_qrow_tree") == kLayers);
        assert(count_op(b, "muse_attn_paged_gate_tree") == kLayers);
        assert(count_op(b, "muse_attn_paged_gate_tree_rot") == kLayers);
        assert(count_op(b, "muse_attn_paged_gate_rot") == kLayers);
        assert(count_op(b, "muse_attn_paged_gate") == kLayers);
        /* 16 rows -> fused gate tree_rot; 17 rows under a8g128 -> plain attn_paged_qrow_tree. */
        for (int rows : { 16, 17 }) {
            std::vector<int32_t> sp(rows, -1);
            for (int i = 1; i < rows; ++i) sp[i] = i - 1;
            auto pk = kit(b, { rows }, {});
            pk->b.spec_parent = sp.data();
            pk->b.n_seq_decode = 1;
            pk->b.n_tok_decode = rows;
            pk->b.max_q_len_decode = rows;
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() });
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
            const char* want = rows == 16 ? "muse_attn_paged_gate_tree_rot" : "attn_paged_qrow_tree";
            const char* alt  = rows == 16 ? "attn_paged_qrow_tree" : "muse_attn_paged_gate_tree_rot";
            assert(count_issued(b, *passes[0], want) == kLayers);
            assert(count_issued(b, *passes[0], alt) == 0);
            assert(count_issued(b, *passes[0], "muse_sigmoid_mul") == 0);
        }
    }

    /* 4. Opt-in is rejected unless --kv-cache-dtype i8 is explicit, with a clear diagnostic. */
    const int bad_kv[] = { RAD_DT_INVALID, RAD_BF16, RAD_F8E4M3, RAD_I4R, RAD_I6R };
    for (int kv : bad_kv) {
        setup();
        MetaKV mk = tree_meta();
        mk.m.options = swa_on;
        mk.m.n_options = 1;
        RadBuildCtx ctx = tree_ctx();
        ctx.kv_dtype = kv;
        RadBuilder b;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_E_UNSUPPORTED);
        assert(b.kv_groups.empty() && b.ops.empty());
    }
    /* Option false never changes non-i8 behavior. */
    for (int kv : { (int)RAD_BF16, (int)RAD_F8E4M3 }) {
        setup();
        MetaKV mk = tree_meta();
        mk.m.options = swa_off;
        mk.m.n_options = 1;
        RadBuildCtx ctx = tree_ctx();
        ctx.kv_dtype = kv;
        RadBuilder b;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        const char* dt = rad_dtype_name((uint32_t)kv);
        /* A rotated or fp8 trunk keeps the DFlash2 draft cache at i8. */
        const char* draft_dt = kv == RAD_F8E4M3 ? "i8" : dt;
        check_kv_dtypes(b, dt, dt, draft_dt);
    }
    std::printf("  -> OK\n");
}

void test_fleet_shared_suh_auto_collapse() {
    std::printf("[TEST] Fleet-wide ktq.shared_suh auto-collapses multi-consumer aq/prep to 1 plane...\n");
    fill_ktq_trunk(48);
    /* 1. Global ktq.shared_suh=1 with per-layer override blk.1.attn_qkv=0. */
    {
        MetaKV mk = muse_meta();
        mk.set("ktq.act.*", "a8g128");
        mk.set("ktq.shared_suh", "1");
        mk.set("ktq.shared_suh.blk.1.attn_qkv", "0");
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_tok = 512;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        const auto& gm = museglimmer_ktq::g_model[0];
        assert(gm.layers[0].aq_attn.any() && gm.layers[0].aq_attn.shared_suh && gm.layers[0].aq_attn.planes == 1);
        assert(gm.layers[1].aq_attn.any() && !gm.layers[1].aq_attn.shared_suh && gm.layers[1].aq_attn.planes == 4);
        /* Verify all 4 layer-0 attention consumers read aq_plane=0 of aq_planes=1. */
        for (rad_op op_id : { gm.layers[0].op_q, gm.layers[0].op_gate, gm.layers[0].op_k, gm.layers[0].op_v }) {
            const RecOp& op = b.ops[(size_t)(op_id - 1)];
            assert(param_i(op, "aq_planes", -1) == 1);
            assert(param_i(op, "aq_plane", -1) == 0);
        }
        auto pk = kit(b, {}, { 192 });
        auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 1);
        assert(passes.size() == 1 && passes[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(passes))) == 0);
    }
    std::printf("  -> OK\n");
}

}  /* namespace */

int main() {
    std::printf("museglimmer_ktq_test (ABI %u):\n", RAD_ABI_VERSION);
    test_ktq_trunk_declares_and_steps();
    test_tp2_and_tp4_kv_replication();
    test_aq_and_mixed_i8_bf16();
    test_libr4d_museglimmer_fusions_tp1_tp2();
    test_hybrid_vocab_edges();
    test_vision_1_5_video_compression();
    test_dflash2_drafter();
    test_mixed_bf16_kv_attention_group();
    test_multi_instance_and_refusals();
    test_optimize_to_death_paths();
    test_vcr_boundaries_and_probe_clamp();
    test_tp4_uneven_ffn_and_rowf_two_scale();
    test_mixed_iq8r_bf16_attn_and_act_mul_fallback();
    test_dflash2_u4_tcq_tp4_and_iqr_rerank();
    test_r080_glimmer_tuning_fusions_and_parity();
    test_hybrid_w8h_trellis_tp1_tp2_tp4();
    test_padded_ktqi_lm_head_and_rerank();
    test_mixed_ktqi_i8_attention_group();
    test_hybrid_cub_and_mad_a8g128();
    test_shape_probe_preserves_live_slot();
    test_qkv_norm_rope_kv_store_fallback();
    test_tp4_sizing_declare_op_sequence();
    test_dflash2_shares_an_identical_head();
    test_swa_kv_bf16_option();
    test_fleet_shared_suh_auto_collapse();
    std::printf("ALL museglimmer_ktq_test CHECKS PASSED\n");
    return 0;
}
