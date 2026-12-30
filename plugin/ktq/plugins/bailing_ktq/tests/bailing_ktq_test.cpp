// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* bailing_ktq_test.cpp -- host unit test for bailing_ktq (Ling-3.0 / LingSante KTQ). */
#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include "ktqi_encoding.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

struct V3Weight {
    const char* name;
    int m, cb, stacked;
    int64_t rows, cols;
    int r16 = 0;
    int i8 = 0;
};

static const V3Weight* V3_WEIGHTS = nullptr;
static int N_V3 = 0;
static int EXPERTS_PLAIN = 0;
static int HAS_VIT_WEIGHTS = 0;
static int HAS_LINEAR_PROJ_WEIGHTS = 0;
static int FORCE_BETA_KTQI = 0;
static int FORCE_TOK_KTQI = 0;
static int FORCE_TOK_TQ = 0;
static int FORCE_ROUTER_BF16 = 0;

static int test_weight_encoding(RadBuilder* b, const char* source, RadEncoding* out,
                                int64_t* shape, uint32_t* rank) {
    for (int i = 0; source && i < N_V3; ++i) {
        if (!std::strcmp(source, V3_WEIGHTS[i].name)) {
            if (shape) {
                shape[0] = V3_WEIGHTS[i].rows;
                shape[1] = V3_WEIGHTS[i].cols;
            }
            if (rank) *rank = 2;
            if (V3_WEIGHTS[i].i8) {
                rad_enc_clear(out);
                rad_enc_copy_str(out->scheme, "affine");
                rad_enc_copy_str(out->transform, "fwht128");
                rad_enc_add_plane(out, "codes", RAD_I8, 1, 1);
                rad_enc_add_plane(out, "scale", RAD_BF16, 1, 128);
                return RAD_OK;
            }
            return V3_WEIGHTS[i].r16
                ? ktqi_encoding_make_r16(V3_WEIGHTS[i].m, V3_WEIGHTS[i].cb,
                                          V3_WEIGHTS[i].stacked, V3_WEIGHTS[i].rows,
                                          V3_WEIGHTS[i].cols, out)
                : ktqi_encoding_make(V3_WEIGHTS[i].m, V3_WEIGHTS[i].cb,
                                      V3_WEIGHTS[i].stacked, V3_WEIGHTS[i].rows,
                                      V3_WEIGHTS[i].cols, out);
        }
    }
    if (source && std::strstr(source, "v.patch.weight")) {
        if (!HAS_VIT_WEIGHTS) return RAD_E_NOTFOUND;
        *out = rad_enc_plain(RAD_BF16);
        if (shape) { shape[0] = 1152; shape[1] = 1536; }
        if (rank) *rank = 2;
        return RAD_OK;
    }
    if (source && std::strstr(source, "v.linear_proj.0.weight")) {
        if (!HAS_LINEAR_PROJ_WEIGHTS) return RAD_E_NOTFOUND;
        *out = rad_enc_plain(RAD_BF16);
        if (shape) { shape[0] = 2560; shape[1] = 4608; }
        if (rank) *rank = 2;
        return RAD_OK;
    }
    if (source && FORCE_TOK_KTQI && std::strstr(source, "token_embd.weight")) {
        ktqi_encoding_make(64, KTQI_CB_MAD, 0, 157184, 2560, out);
        if (shape) { shape[0] = 157184; shape[1] = 2560; }
        if (rank) *rank = 2;
        return RAD_OK;
    }
    if (source && FORCE_TOK_TQ && std::strstr(source, "token_embd.weight")) {
        *out = RadEncoding{};
        std::snprintf(out->scheme, sizeof out->scheme, "affine");
        std::snprintf(out->transform, sizeof out->transform, "fwht128");
        out->n_planes = 3;
        std::snprintf(out->plane[0].role, sizeof out->plane[0].role, "codes");
        out->plane[0].dtype = RAD_U4;
        std::snprintf(out->plane[1].role, sizeof out->plane[1].role, "scale");
        out->plane[1].dtype = RAD_BF16;
        std::snprintf(out->plane[2].role, sizeof out->plane[2].role, "table");
        out->plane[2].dtype = RAD_F32;
        if (shape) { shape[0] = 157184; shape[1] = 2560; }
        if (rank) *rank = 2;
        return RAD_OK;
    }
    if (source && FORCE_BETA_KTQI && std::strstr(source, ".attn_beta.")) {
        ktqi_encoding_make(64, KTQI_CB_MAD, 0, 32, 2560, out);
        if (shape) { shape[0] = 32; shape[1] = 2560; }
        if (rank) *rank = 2;
        return RAD_OK;
    }
    if (source && (std::strstr(source, "probe.") || std::strstr(source, ".ffn_gate_up_exps."))) {
        if (EXPERTS_PLAIN) {
            *out = rad_enc_plain(RAD_BF16);
        } else {
            ktqi_encoding_make(64, KTQI_CB_MAD, 1, 2 * 768, 2560, out);
        }
        if (shape) { shape[0] = 2 * 768; shape[1] = 2560; }
        if (rank) *rank = 2;
        return RAD_OK;
    }
    if (source && std::strstr(source, ".ffn_down_exps.")) {
        if (EXPERTS_PLAIN) {
            *out = rad_enc_plain(RAD_BF16);
        } else {
            ktqi_encoding_make(64, KTQI_CB_MAD, 0, 2560, 768, out);
        }
        if (shape) { shape[0] = 2560; shape[1] = 768; }
        if (rank) *rank = 2;
        return RAD_OK;
    }
    if (source && FORCE_ROUTER_BF16 && std::strstr(source, ".glm_router.weight")) {
        *out = rad_enc_plain(RAD_BF16);
        return RAD_OK;
    }
    if (source && (std::strstr(source, ".ffn_gate_up_shexp.") ||
                   std::strstr(source, ".ffn_down_shexp.") ||
                   std::strstr(source, ".attn_beta.") ||
                   std::strstr(source, ".attn_kv_a.") ||
                   std::strstr(source, ".attn_kv_b.") ||
                   std::strstr(source, ".attn_head_gate.") ||
                   std::strstr(source, "mtp.eh_proj."))) {
        *out = rad_enc_plain(RAD_BF16);
        return RAD_OK;
    }
    return rad_weight_encoding(b, source, out, shape, rank);
}

#define rad_weight_encoding test_weight_encoding
#include "../bailing_ktq.cpp"
#undef rad_weight_encoding

namespace {

struct MetaBuild {
    std::vector<std::string> keys, vals;
    std::vector<const char*> kp, vp;
    RadModelMeta m{};

    void kv(const std::string& k, const std::string& v) {
        keys.push_back(k);
        vals.push_back(v);
    }

    RadModelMeta* finish(int64_t n_layers = 42, bool mtp = true, bool vl = false,
                         int64_t vit_out = 4096, bool disable_merger_proj = true,
                         bool omit_vl_defaults = false,
                         const char* force_rope_interleave = nullptr,
                         const char* force_num_shared = nullptr) {
        keys.clear();
        vals.clear();
        m = RadModelMeta{};
        m.arch_id = "bailinghybrid";
        m.name = vl ? "LingSante-3.1-air-VL" : "Ling-3.0-flash-Sante";
        m.quant = "ktq";
        m.n_layers = n_layers;
        m.n_embd = 2560;
        m.n_head = 32;
        m.n_head_kv = 32;
        m.head_dim = 128;
        m.n_ff = 6144;
        m.n_vocab = 157184;
        m.n_ctx_train = 131072;
        m.n_expert = 512;
        m.n_expert_used = 8;
        m.n_expert_shared = 1;
        m.rms_eps = 1e-6f;
        m.rope_theta = 6000000.0f;
        m.rope_scale = 1.0f;

        const char* p = vl ? "text_config." : "";
        kv(std::string(p) + "num_attention_heads", "32");
        kv(std::string(p) + "head_dim", "128");
        kv(std::string(p) + "qk_nope_head_dim", "128");
        kv(std::string(p) + "qk_rope_head_dim", "64");
        kv(std::string(p) + "v_head_dim", "128");
        kv(std::string(p) + "kv_lora_rank", "512");
        kv(std::string(p) + "num_experts", "512");
        kv(std::string(p) + "num_experts_per_tok", "8");
        kv(std::string(p) + "n_group", "8");
        kv(std::string(p) + "topk_group", "4");
        kv(std::string(p) + "moe_intermediate_size", "768");
        kv(std::string(p) + "moe_shared_expert_intermediate_size", "768");
        if (force_num_shared)
            kv(std::string(p) + "num_shared_experts", force_num_shared);
        else if (!omit_vl_defaults)
            kv(std::string(p) + "num_shared_experts", "1");
        kv(std::string(p) + "intermediate_size", "6144");
        kv(std::string(p) + "first_k_dense_replace", "2");
        kv(std::string(p) + "layer_group_size", "6");
        kv(std::string(p) + "short_conv_kernel_size", "4");
        kv(std::string(p) + "q_lora_rank", "0");
        kv(std::string(p) + "no_kda_lora", "1");
        kv(std::string(p) + "kda_safe_gate", "1");
        kv(std::string(p) + "kda_lower_bound", "-5");
        if (force_rope_interleave)
            kv(std::string(p) + "rope_interleave", force_rope_interleave);
        else if (!omit_vl_defaults)
            kv(std::string(p) + "rope_interleave", "1");
        kv(std::string(p) + "gated_attention_proj_granularity_type", "head_wise");
        kv(std::string(p) + "score_function", "sigmoid");
        kv(std::string(p) + "routed_scaling_factor", "2.5");
        kv(std::string(p) + "norm_topk_prob", "1");
        if (mtp) kv(std::string(p) + "num_nextn_predict_layers", "1");

        std::string exp_lim, sh_lim;
        for (int64_t l = 0; l < n_layers; ++l) {
            if (l) { exp_lim += " "; sh_lim += " "; }
            exp_lim += (l >= 35 ? "4" : "0");
            sh_lim  += (l >= 40 ? "7" : l >= 34 ? "5" : "0");
        }
        kv(std::string(p) + "expert_swiglu_limit_list", exp_lim);
        kv(std::string(p) + "share_expert_swiglu_limit_list", sh_lim);

        if (vl) {
            kv("model_type", "bailing_moe_v3_vl");
            kv("vision_config.model_type", "qwen3_moe_vit");
            kv("vision_config.depth", "27");
            kv("vision_config.hidden_size", "1152");
            kv("vision_config.intermediate_size", "4304");
            kv("vision_config.num_heads", "16");
            kv("vision_config.patch_size", "16");
            kv("vision_config.temporal_patch_size", "2");
            kv("vision_config.in_channels", "3");
            kv("vision_config.spatial_merge_size", "2");
            kv("vision_config.num_position_embeddings", "2304");
            kv("vision_config.out_hidden_size", std::to_string(vit_out));
            if (disable_merger_proj)
                kv("vision_config.disable_merger_proj", "1");
        }

        kp.clear();
        vp.clear();
        for (size_t i = 0; i < keys.size(); ++i) {
            kp.push_back(keys[i].c_str());
            vp.push_back(vals[i].c_str());
        }
        m.n_kv = (int)keys.size();
        m.kv_key = kp.data();
        m.kv_val = vp.data();
        return &m;
    }
};

RadBuildCtx make_ctx(int rank = 0, int world = 1, int64_t max_tok = 128, int max_spec = 0,
                     int64_t enc_patches = 0) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = max_tok;
    c.max_seqs = 1;
    c.max_ctx = 8192;
    c.max_spec = max_spec;
    c.max_enc_patches = enc_patches;
    return c;
}

static std::vector<std::string> V3_ALL_NAMES;
static std::vector<V3Weight> V3_ALL;

void reg_ling_ktqi(int64_t n_layers = 42, bool mtp = true, bool with_head = true) {
    V3_ALL.clear();
    V3_ALL_NAMES.clear();
    V3_ALL_NAMES.reserve(256);
    V3_ALL.reserve(256);
    const int64_t E = 2560, W = 4096, QW = 6144, FF = 6144, V = 157184;
    auto add = [&](const char* fmt, int l, int64_t rows, int64_t cols, int stacked, int r16 = 0) {
        char nm[96];
        std::snprintf(nm, sizeof nm, fmt, l);
        V3_ALL_NAMES.push_back(nm);
        V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 64, KTQI_CB_MAD, stacked, rows, cols, r16 });
    };
    for (int l = 0; l < (int)n_layers; ++l) {
        if ((l + 1) % 6 == 0) {
            add("blk.%d.attn_q.weight",      l, QW, E, 0);
            add("blk.%d.attn_output.weight", l, E, W, 0);
        } else {
            add("blk.%d.attn_qkv.weight",    l, 3 * W, E, 0);
            add("blk.%d.attn_forget.weight", l, W, E, 0);
            add("blk.%d.attn_gate.weight",   l, W, E, 0);
            add("blk.%d.attn_output.weight", l, E, W, 0);
        }
        if (l < 2) {
            add("blk.%d.ffn_gate_up.weight", l, 2 * FF, E, 1);
            add("blk.%d.ffn_down.weight",    l, E, FF, 0);
        }
    }
    if (mtp) {
        const int l = (int)n_layers;
        V3_ALL_NAMES.push_back("mtp.eh_proj.weight");
        V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 64, KTQI_CB_MAD, 0, E, 2 * E, 0 });
        add("blk.%d.attn_q.weight",      l, QW, E, 0);
        add("blk.%d.attn_output.weight", l, E, W, 0);
    }
    if (with_head) {
        V3_ALL_NAMES.push_back("output.weight");
        V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 96, KTQI_CB_MAD, 0, V, E, 1 });
    }
    V3_WEIGHTS = V3_ALL.data();
    N_V3 = (int)V3_ALL.size();
}

void undeclare_decomp(RadBuilder& b) {
    for (const char* op : { "mla_q_pack", "mla_expand_rows", "attn_partial",
                            "mla_expand_paged", "attn_partial_merge", "attn_combine",
                            "mla_gate_slice" })
        b.undeclared.insert(op);
}

struct EncKit {
    std::vector<uint16_t> pix;
    std::vector<int32_t> coord, cu;
    RadBatch b{};
};

std::unique_ptr<EncKit> make_enc_pass(int32_t mod, int64_t n, int64_t patch_dim) {
    auto k = std::make_unique<EncKit>();
    k->pix.assign((size_t)(n * patch_dim), 0);
    k->coord.assign((size_t)(4 * n), 1);
    k->cu = { 0, (int32_t)n };
    k->b.enc = mod;
    k->b.enc_n_patch = n;
    k->b.enc_pixels = k->pix.data();
    k->b.enc_coord = k->coord.data();
    k->b.enc_n_seg = 1;
    k->b.enc_cu = k->cu.data();
    k->b.enc_max_seg = (int32_t)n;
    return k;
}

struct EnvGuard {
    const char* name;
    bool had = false;
    std::string saved;
    explicit EnvGuard(const char* n) : name(n) {
        if (const char* v = std::getenv(name)) {
            had = true;
            saved = v;
        }
    }
    ~EnvGuard() {
        if (had) setenv(name, saved.c_str(), 1);
        else unsetenv(name);
    }
};

void test_flash_probe_and_tp() {
    EnvGuard whole_guard("RADIANCE_EXPERTS_WHOLE");
    unsetenv("RADIANCE_EXPERTS_WHOLE");

    MetaBuild mb;
    RadModelMeta* m = mb.finish(42, true, false);
    RadArchProbe p{};
    assert(bailing_ktq::probe(m, &p) == RAD_OK);
    assert(p.draft_depth == 3);
    assert(p.enc_merge == 0);
    assert(p.shape_probe_ok == 1);

    reg_ling_ktqi(42, true, true);
    for (int world : { 1, 2, 4 }) {
        const bool want_shard = (world == 2);
        const long long want_ne = want_shard ? 512LL : (512LL / world);
        const long long want_ff = want_shard ? (768LL / world) : 768LL;
        const std::vector<int> ranks = world > 1 ? std::vector<int>{ 0, world - 1 }
                                                 : std::vector<int>{ 0 };
        for (int rank : ranks) {
            const long long want_base = want_shard ? 0LL : ((long long)rank * want_ne);
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(rank, world, 128, 3);
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
            assert(b.asked_undeclared.empty());
            assert(b.drafter_name == "mtp");
            assert(b.drafter.kind == RAD_DRAFT_SERIAL);

            int ktq_dense_cnt = 0, moe_gu_cnt = 0, moe_dn_cnt = 0, clamp_cnt = 0;
            int moe_sc_cnt = 0;
            for (const auto& op : b.ops) {
                if (op.op == "ktqi_dense") {
                    ++ktq_dense_cnt;
                    long long N = 0, K = 0;
                    for (const auto& pr : op.p) {
                        if (pr.key == "N") N = pr.ival;
                        if (pr.key == "K") K = pr.ival;
                    }
                    assert(N > 0 && N % 128 == 0);
                    assert(K > 0 && K % 128 == 0);
                } else if (op.op == "moe_ktq_gate_up") {
                    ++moe_gu_cnt;
                    long long ne = 0, N = 0, K = 0;
                    for (const auto& pr : op.p) {
                        if (pr.key == "n_expert") ne = pr.ival;
                        if (pr.key == "N") N = pr.ival;
                        if (pr.key == "K") K = pr.ival;
                        if (pr.key == "limit" && pr.dval == 4.0) ++clamp_cnt;
                    }
                    assert(ne == want_ne);
                    assert(N == 2 * want_ff && K == 2560);
                } else if (op.op == "moe_ktq_down") {
                    ++moe_dn_cnt;
                    long long ne = 0, N = 0, K = 0;
                    for (const auto& pr : op.p) {
                        if (pr.key == "n_expert") ne = pr.ival;
                        if (pr.key == "N") N = pr.ival;
                        if (pr.key == "K") K = pr.ival;
                    }
                    assert(ne == want_ne);
                    assert(N == 2560 && K == want_ff);
                } else if (op.op == "moe_scatter_inv") {
                    ++moe_sc_cnt;
                    long long ne = 0, eb = -1;
                    for (const auto& pr : op.p) {
                        if (pr.key == "n_expert") ne = pr.ival;
                        if (pr.key == "expert_base") eb = pr.ival;
                    }
                    assert(ne == want_ne && eb == want_base);
                }
            }
            /* 35 KDA * 4 (qkv, f, g, output) + 7 MLA * 2 (q, output) + 2 dense MLP * 2 +
             * 1 MTP * 3 (eh_proj, q, output) + 2 heads (trunk, MTP) = 163 (+2 R16 head spans at TP>1). */
            assert(ktq_dense_cnt == (world == 1 ? 163 : 165));
            /* 40 trunk MoE layers + 1 MTP MoE layer = 41 */
            assert(moe_gu_cnt == 41 && moe_dn_cnt == 41 && moe_sc_cnt == 41);
            /* Layers 35..41 carry SwiGLU limit 4.0 */
            assert(clamp_cnt == 7);

            const char* want_note = want_shard
                ? "width-sharded ff=384/rank"
                : (world == 1 ? "EP 512/rank" : "EP 128/rank");
            assert(!b.notes.empty() && b.notes.back().find(want_note) != std::string::npos);

            /* Fused KDA qkv must be declared with 3 equal row parts for TP sharding, and
             * routed MoE experts must match width-sharded vs EP declarations. */
            char gu_rec_nm[96], gu_suh_nm[96], gu_svh_nm[96];
            char dn_rec_nm[96], dn_suh_nm[96], dn_svh_nm[96];
            std::snprintf(gu_rec_nm, sizeof gu_rec_nm, "blk.2.ffn_gate_up_exps.%lld.weight.record",
                          want_base);
            std::snprintf(gu_suh_nm, sizeof gu_suh_nm, "blk.2.ffn_gate_up_exps.%lld.weight.suh",
                          want_base);
            std::snprintf(gu_svh_nm, sizeof gu_svh_nm, "blk.2.ffn_gate_up_exps.%lld.weight.svh",
                          want_base);
            std::snprintf(dn_rec_nm, sizeof dn_rec_nm, "blk.2.ffn_down_exps.%lld.weight.record",
                          want_base);
            std::snprintf(dn_suh_nm, sizeof dn_suh_nm, "blk.2.ffn_down_exps.%lld.weight.suh",
                          want_base);
            std::snprintf(dn_svh_nm, sizeof dn_svh_nm, "blk.2.ffn_down_exps.%lld.weight.svh",
                          want_base);
            bool found_qkv = false;
            bool found_gu_rec = false, found_gu_suh = false, found_gu_svh = false;
            bool found_dn_rec = false, found_dn_suh = false, found_dn_svh = false;
            for (const auto& w : b.weights) {
                if (w.name == "blk.0.attn_qkv.weight.record") {
                    found_qkv = true;
                    assert(w.d.shard == RAD_SHARD_ROW);
                    assert(w.d.n_row_parts == 3);
                } else if (w.name == gu_rec_nm) {
                    found_gu_rec = true;
                    assert(w.d.shard == (want_shard ? RAD_SHARD_ROW : RAD_SHARD_NONE));
                    assert(w.d.n_row_parts == (want_shard ? 2 : 0));
                    if (want_shard) {
                        assert(w.d.row_parts[0] == want_ff / 16 &&
                               w.d.row_parts[1] == want_ff / 16);
                    }
                } else if (w.name == gu_suh_nm) {
                    found_gu_suh = true;
                    assert(w.d.shard == RAD_SHARD_NONE);
                } else if (w.name == gu_svh_nm) {
                    found_gu_svh = true;
                    assert(w.d.shard == (want_shard ? RAD_SHARD_ROW : RAD_SHARD_NONE));
                    assert(w.d.n_row_parts == (want_shard ? 2 : 0));
                    if (want_shard) {
                        assert(w.d.row_parts[0] == want_ff && w.d.row_parts[1] == want_ff);
                    }
                } else if (w.name == dn_rec_nm) {
                    found_dn_rec = true;
                    assert(w.d.shard == (want_shard ? RAD_SHARD_COL : RAD_SHARD_NONE));
                    assert(w.d.n_row_parts == 0);
                    assert(w.d.shape[1] == ktqi_row_words(want_ff, 64));
                } else if (w.name == dn_suh_nm) {
                    found_dn_suh = true;
                    assert(w.d.shard == (want_shard ? RAD_SHARD_COL : RAD_SHARD_NONE));
                    assert(w.d.shape[1] == want_ff);
                } else if (w.name == dn_svh_nm) {
                    found_dn_svh = true;
                    assert(w.d.shard == RAD_SHARD_NONE);
                }
            }
            assert(found_qkv && found_gu_rec && found_gu_suh && found_gu_svh &&
                   found_dn_rec && found_dn_suh && found_dn_svh);

            auto dc = rad_fake::kit(b, { 1 }, {});
            auto mx = rad_fake::kit(b, { 1, 1 }, { 16 }, 32);
            auto his = rad_fake::history_pass(b, *mx);
            auto r2 = rad_fake::round_pass(b, 3, 2);
            auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                          { dc.get(), mx.get(), his.get(), r2.get() },
                                          rank, world);
            CHECK_PASSES(b, v);
        }
    }

    /* RADIANCE_EXPERTS_WHOLE=1 forces EP fallback at TP2 even though ff=768 divides 2 * 128. */
    setenv("RADIANCE_EXPERTS_WHOLE", "1", 1);
    for (int rank : { 0, 1 }) {
        const long long want_base = (long long)rank * 256LL;
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(rank, 2, 128, 3);
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);

        int moe_gu_cnt = 0, moe_dn_cnt = 0, moe_sc_cnt = 0;
        for (const auto& op : b.ops) {
            if (op.op == "moe_ktq_gate_up") {
                ++moe_gu_cnt;
                long long ne = 0, N = 0;
                for (const auto& pr : op.p) {
                    if (pr.key == "n_expert") ne = pr.ival;
                    if (pr.key == "N") N = pr.ival;
                }
                assert(ne == 256 && N == 2 * 768);
            } else if (op.op == "moe_ktq_down") {
                ++moe_dn_cnt;
                long long ne = 0, K = 0;
                for (const auto& pr : op.p) {
                    if (pr.key == "n_expert") ne = pr.ival;
                    if (pr.key == "K") K = pr.ival;
                }
                assert(ne == 256 && K == 768);
            } else if (op.op == "moe_scatter_inv") {
                ++moe_sc_cnt;
                long long ne = 0, eb = -1;
                for (const auto& pr : op.p) {
                    if (pr.key == "n_expert") ne = pr.ival;
                    if (pr.key == "expert_base") eb = pr.ival;
                }
                assert(ne == 256 && eb == want_base);
            }
        }
        assert(moe_gu_cnt == 41 && moe_dn_cnt == 41 && moe_sc_cnt == 41);
        assert(!b.notes.empty() && b.notes.back().find("EP 256/rank") != std::string::npos);

        char gu_rec_nm[96], dn_rec_nm[96];
        std::snprintf(gu_rec_nm, sizeof gu_rec_nm, "blk.2.ffn_gate_up_exps.%lld.weight.record",
                      want_base);
        std::snprintf(dn_rec_nm, sizeof dn_rec_nm, "blk.2.ffn_down_exps.%lld.weight.record",
                      want_base);
        bool found_gu = false, found_dn = false;
        for (const auto& w : b.weights) {
            if (w.name == gu_rec_nm) {
                found_gu = true;
                assert(w.d.shard == RAD_SHARD_NONE && w.d.n_row_parts == 0);
            } else if (w.name == dn_rec_nm) {
                found_dn = true;
                assert(w.d.shard == RAD_SHARD_NONE && w.d.shape[1] == ktqi_row_words(768, 64));
            }
        }
        assert(found_gu && found_dn);

        auto dc = rad_fake::kit(b, { 1 }, {});
        auto mx = rad_fake::kit(b, { 1, 1 }, { 16 }, 32);
        auto his = rad_fake::history_pass(b, *mx);
        auto r2 = rad_fake::round_pass(b, 3, 2);
        auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                      { dc.get(), mx.get(), his.get(), r2.get() }, rank, 2);
        CHECK_PASSES(b, v);
    }
}

void test_mtp_history_gather_covers_the_prompt() {
    MetaBuild meta;
    reg_ling_ktqi(42, true, true);
    for (int rank : {0, 1}) {
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(rank, 2, 128, 3);
        ctx.max_seqs = 4;
        ctx.max_out_rows = 16;
        assert(bailing_ktq::declare(&b, meta.finish(), &ctx) == RAD_OK);

        auto prefill = rad_fake::kit(b, {}, {41});
        auto history = rad_fake::history_pass(b, *prefill);
        assert(history->b.n_out == 41 && history->b.n_draft_out == 1);
        auto passes = rad_fake::run_passes(b, bailing_ktq::step, {prefill.get(), history.get()}, rank, 2);
        CHECK_PASSES(b, passes);
        int full_gathers = 0;
        for (const auto& issue : passes[1]->issues) {
            const auto* op = b.op_of(issue.op);
            if (!op || op->op != "gather_rows" || issue.n != history->b.n_out) continue;
            const auto* rows = rad_fake::param(op, "M");
            assert(rows && rows->ival <= issue.n && rows->ihi == ctx.max_tok);
            ++full_gathers;
        }
        assert(full_gathers == 1);
    }
}

void test_decomp_prefill_conditional() {
    MetaBuild mb;
    RadModelMeta* m = mb.finish(42, false, false);
    reg_ling_ktqi(42, false, true);

    /* Baseline kernels without decompressed MLA ops: declare zero decomp ops or scratch buffers,
     * and run T >= 64 prefill through absorbed mla_attn_paged. */
    {
        RadBuilder b_stock{};
        undeclare_decomp(b_stock);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        assert(bailing_ktq::declare(&b_stock, m, &ctx) == RAD_OK);
        assert(b_stock.asked_undeclared.empty());
        for (const auto& op : b_stock.ops)
            assert(op.op != "mla_q_pack" && op.op != "mla_expand_paged" &&
                   op.op != "attn_partial");
        for (const auto& buf : b_stock.bufs)
            assert(buf.name.find("mla_scratch") == std::string::npos);
        auto pf_stock = rad_fake::kit(b_stock, {}, { 64 }, 64);
        auto v_stock = rad_fake::run_passes(b_stock, bailing_ktq::step,
                                            { pf_stock.get() }, 0, 1);
        CHECK_PASSES(b_stock, v_stock);
        int n_absorbed = 0;
        for (const auto& is : v_stock[0]->issues)
            if (const auto* o = b_stock.op_of(is.op); o && o->op == "mla_attn_paged")
                ++n_absorbed;
        assert(n_absorbed == 7);
    }

    /* Partial kernel refusal: falls back cleanly without allocating decomp scratch buffers. */
    {
        RadBuilder b_part{};
        b_part.refuse.insert("attn_partial");
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        assert(bailing_ktq::declare(&b_part, m, &ctx) == RAD_OK);
        for (const auto& buf : b_part.bufs)
            assert(buf.name.find("mla_scratch") == std::string::npos);
        auto pf_part = rad_fake::kit(b_part, {}, { 64 }, 64);
        auto v_part = rad_fake::run_passes(b_part, bailing_ktq::step,
                                           { pf_part.get() }, 0, 1);
        CHECK_PASSES(b_part, v_part);
    }

    /* Above kScratchRows (e.g. max_tok = 16384): decomp ops STILL declare with clamped heights so
     * shape_probe at a smaller max_tok produces the exact same op graph (required by Builder),
     * while steps with T <= 8192 use decomp and T > 8192 fall back to absorbed MLA.
     * Above kMaxPrefillSeq (e.g. max_seqs = 16): adapts to 4096 x 8 slots (same VRAM budget),
     * so batches of 1..8 sequences take decomp while batches of >8 sequences fall back to
     * absorbed MLA. */
    {
        RadBuilder b_big{}, b_probe{};
        RadBuildCtx ctx_big = make_ctx(0, 2, 16384, 0);
        ctx_big.max_seqs = 4;
        RadBuildCtx ctx_probe = make_ctx(0, 2, 32, 0);
        ctx_probe.max_seqs = 4;
        ctx_probe.shape_probe = 1;
        assert(bailing_ktq::declare(&b_big, m, &ctx_big) == RAD_OK);
        assert(bailing_ktq::declare(&b_probe, m, &ctx_probe) == RAD_OK);
        assert(b_big.ops.size() == b_probe.ops.size());
        for (size_t i = 0; i < b_big.ops.size(); ++i)
            assert(b_big.ops[i].op == b_probe.ops[i].op);
        /* final_hidden must NOT be declared when MTP is disabled. */
        for (const auto& buf : b_big.bufs)
            assert(buf.name != "final_hidden");
        auto pf_ok = rad_fake::kit(b_big, {}, { 64 }, 64);
        auto pf_over = rad_fake::kit(b_big, {}, { 8193 }, 64);
        auto v_big = rad_fake::run_passes(b_big, bailing_ktq::step,
                                          { pf_ok.get(), pf_over.get() }, 0, 2);
        CHECK_PASSES(b_big, v_big);
        auto cnt = [&](const auto& pass, const char* name) {
            int n = 0;
            for (const auto& is : pass->issues)
                if (const auto* o = b_big.op_of(is.op); o && o->op == name) ++n;
            return n;
        };
        assert(cnt(v_big[0], "mla_q_pack") == 7 && cnt(v_big[0], "mla_attn_paged") == 0);
        assert(cnt(v_big[1], "mla_q_pack") == 0 && cnt(v_big[1], "mla_attn_paged") == 7);
    }
    for (int world : { 2, 4 }) {
        RadBuilder b_cap{};
        RadBuildCtx ctx = make_ctx(0, world, 128, 0);
        ctx.max_seqs = 16;
        assert(bailing_ktq::declare(&b_cap, m, &ctx) == RAD_OK);
        auto pf8 = rad_fake::kit(b_cap, {}, { 8, 8, 8, 8, 8, 8, 8, 8 }, 64);
        auto pf9 = rad_fake::kit(b_cap, {}, { 8, 8, 8, 8, 8, 8, 8, 8, 8 }, 64);
        auto v_cap = rad_fake::run_passes(b_cap, bailing_ktq::step,
                                          { pf8.get(), pf9.get() }, 0, world);
        CHECK_PASSES(b_cap, v_cap);
        auto cnt = [&](const auto& pass, const char* name) {
            int n = 0;
            for (const auto& is : pass->issues)
                if (const auto* o = b_cap.op_of(is.op); o && o->op == name) ++n;
            return n;
        };
        assert(cnt(v_cap[0], "mla_q_pack") == 7 && cnt(v_cap[0], "mla_attn_paged") == 0);
        assert(cnt(v_cap[1], "mla_q_pack") == 0 && cnt(v_cap[1], "mla_attn_paged") == 7);
    }

    /* Full decompressed prefill ops resolved: prefill and non-speculative mixed batches with
     * T >= 64 use decomp, while decode/verify passes (even T >= 64) stay on absorbed
     * mla_attn_paged. Declared contracts carry scale = 1/sqrt(192) and in_dim = 256. */
    RadBuilder b{};
    RadBuildCtx ctx = make_ctx(0, 1, 128, 31);
    ctx.max_seqs = 4;
    assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
    int q_pack_cnt = 0, ap_cnt = 0, gs_cnt = 0;
    const double want_scale = 1.0 / std::sqrt(192.0);
    for (const auto& op : b.ops) {
        if (op.op == "mla_q_pack") ++q_pack_cnt;
        if (op.op == "attn_partial") {
            ++ap_cnt;
            bool found_scale = false;
            for (const auto& pr : op.p)
                if (pr.key == "scale") {
                    assert(std::fabs(pr.dval - want_scale) < 1e-12);
                    found_scale = true;
                }
            assert(found_scale);
        }
        if (op.op == "mla_gate_slice") {
            ++gs_cnt;
            bool found_in = false;
            for (const auto& pr : op.p)
                if (pr.key == "in_dim") {
                    assert(pr.ival == 256LL);
                    found_in = true;
                }
            assert(found_in);
        }
    }
    assert(q_pack_cnt == 7 && ap_cnt == 14 && gs_cnt == 7);
    auto pf = rad_fake::kit(b, {}, { 64 }, 64);
    auto dc32 = rad_fake::kit(b, { 32 }, {}, 64);
    auto dc64 = rad_fake::kit(b, { 16, 16, 16, 16 }, {}, 64);
    auto mx65 = rad_fake::kit(b, { 1 }, { 64 }, 64);
    auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                  { pf.get(), dc32.get(), dc64.get(), mx65.get() }, 0, 1);
    CHECK_PASSES(b, v);
    auto count_op = [&](const auto& pass, const char* name) {
        int n = 0;
        for (const auto& is : pass->issues)
            if (const auto* o = b.op_of(is.op); o && o->op == name) ++n;
        return n;
    };
    assert(count_op(v[0], "mla_q_pack") == 7 && count_op(v[0], "mla_attn_paged") == 0);
    assert(count_op(v[1], "mla_q_pack") == 0 && count_op(v[1], "mla_attn_paged") == 7);
    assert(count_op(v[2], "mla_q_pack") == 0 && count_op(v[2], "mla_attn_paged") == 7);
    assert(count_op(v[3], "mla_q_pack") == 7 && count_op(v[3], "mla_attn_paged") == 0);

    /* The history walk passes a 2-element [offset, rows] host i32 pair to mla_expand_paged
     * (7 operands) and merges partials in-place with 2 operands. Also verify multi-block history
     * (> kScratchRows = 8192) on TP2. */
    auto pf_hist = rad_fake::kit(b, {}, { 64 }, 128);
    auto v_hist = rad_fake::run_passes(b, bailing_ktq::step, { pf_hist.get() }, 0, 1);
    CHECK_PASSES(b, v_hist);
    int n_expand_paged = 0, n_partial_nc = 0, n_partial_merge = 0;
    for (const auto& is : v_hist[0]->issues) {
        const auto* o = b.op_of(is.op);
        if (!o) continue;
        if (o->op == "mla_expand_paged") {
            ++n_expand_paged;
            assert(is.opd.size() == 7);
            assert(is.opd[5].kind == (uint8_t)RAD_OPK_RAW);
            assert(is.opd[5].dtype == (uint32_t)RAD_I32);
            assert(is.opd[5].rows == 2LL && is.opd[5].cols == 0LL);
        } else if (o->op == "attn_partial") {
            for (const auto& pr : o->p)
                if (pr.key == "causal" && pr.ival == 0) ++n_partial_nc;
        } else if (o->op == "attn_partial_merge") {
            assert(is.opd.size() == 2);
            ++n_partial_merge;
        }
    }
    assert(n_expand_paged == 7 && n_partial_nc == 7 && n_partial_merge == 7);

    {
        RadBuilder b_tp2{};
        RadBuildCtx ctx2 = make_ctx(0, 2, 128, 0);
        ctx2.max_ctx = 16384;
        ctx2.max_seqs = 8;
        assert(bailing_ktq::declare(&b_tp2, m, &ctx2) == RAD_OK);
        auto pf_2blk = rad_fake::kit(b_tp2, {}, { 64 }, 9000);
        /* Expand block_table_pitch past 9000 / 16 = 563 blocks so cap does not truncate hist. */
        pf_2blk->table.resize(600, 0);
        for (int i = 0; i < 600; ++i) pf_2blk->table[(size_t)i] = i;
        for (auto& gb : pf_2blk->kv) {
            gb.block_table = pf_2blk->table.data();
            gb.block_table_pitch = 600;
            gb.max_blocks = 600;
        }
        auto pf_5seq = rad_fake::kit(b_tp2, {}, { 16, 16, 16, 16, 16 }, 9000);
        pf_5seq->table.resize(5 * 600, 0);
        for (int i = 0; i < 5 * 600; ++i) pf_5seq->table[(size_t)i] = i % 600;
        for (auto& gb : pf_5seq->kv) {
            gb.block_table = pf_5seq->table.data();
            gb.block_table_pitch = 600;
            gb.max_blocks = 600;
        }
        auto v_2blk = rad_fake::run_passes(b_tp2, bailing_ktq::step,
                                           { pf_2blk.get(), pf_5seq.get() }, 0, 2);
        CHECK_PASSES(b_tp2, v_2blk);
        int ep1 = 0, pm1 = 0, ep5 = 0, pm5 = 0;
        for (const auto& is : v_2blk[0]->issues) {
            const auto* o = b_tp2.op_of(is.op);
            if (!o) continue;
            if (o->op == "mla_expand_paged") ++ep1;
            if (o->op == "attn_partial_merge") ++pm1;
        }
        for (const auto& is : v_2blk[1]->issues) {
            const auto* o = b_tp2.op_of(is.op);
            if (!o) continue;
            if (o->op == "mla_expand_paged") ++ep5;
            if (o->op == "attn_partial_merge") ++pm5;
        }
        /* Dual-view scratch at max_seqs=8: S=1 uses 8192-row blocks (2 * 7 = 14),
         * while S=5 uses 4096-row blocks (3 * 7 = 21) over the same 32768-row scratch. */
        assert(ep1 == 14 && pm1 == 14);
        assert(ep5 == 21 && pm5 == 21);
    }
}

void test_vl_handling() {
    /* Realistic LingSante-3.1-air-VL metadata: omits num_shared_experts and rope_interleave,
     * sets disable_merger_proj = 1 with unused out_hidden_size = 4096, and omits MTP. */
    MetaBuild mb;
    RadModelMeta* m_air = mb.finish(42, false, true, 4096, /*disable_merger_proj=*/true,
                                    /*omit_vl_defaults=*/true);
    RadArchProbe p{};
    assert(bailing_ktq::probe(m_air, &p) == RAD_OK);
    assert(p.draft_depth == 0);
    assert(p.enc_merge == 4);

    reg_ling_ktqi(42, false, true);

    /* 1. Full Air VL vision tower (model.visual.* + linear_proj.{0,2}.*) on TP1, TP2, and TP4. */
    HAS_VIT_WEIGHTS = 1;
    HAS_LINEAR_PROJ_WEIGHTS = 1;
    for (int world : { 1, 2, 4 }) {
        const std::vector<int> ranks = world > 1 ? std::vector<int>{ 0, world - 1 }
                                                 : std::vector<int>{ 0 };
        for (int rank : ranks) {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(rank, world, 128, 0, 256);
            assert(bailing_ktq::declare(&b, m_air, &ctx) == RAD_OK);
            assert(b.encoder_name == "vision");
            assert(b.encoder.modalities == (RAD_MM_IMAGE | RAD_MM_VIDEO));
            assert(b.encoder.patch_dim == 1536);
            assert(b.encoder.merge == 4);
            assert(b.encoder.max_patches == 256);
            assert(b.encoder.n_embd == 2560);
            assert(bailing_ktq::g_model[rank].media);
            assert(bailing_ktq::g_model[rank].vit.use_linear_proj);

            /* Verify linear_proj.{0,2} weights are declared and merger.fc1/fc2 are not. */
            bool has_lp0 = false, has_lp2 = false, has_mfc1 = false;
            for (const auto& w : b.weights) {
                if (w.name == "v.linear_proj.0.weight") {
                    has_lp0 = true;
                    assert(w.d.shape[0] == 2560 && w.d.shape[1] == 4608);
                }
                if (w.name == "v.linear_proj.2.weight") {
                    has_lp2 = true;
                    assert(w.d.shape[0] == 2560 && w.d.shape[1] == 2560);
                }
                if (w.name == "v.merger.fc1.weight") has_mfc1 = true;
            }
            assert(has_lp0 && has_lp2 && !has_mfc1);

            /* Every declared name must be mapped once (real Builder refuses duplicate maps). */
            {
                std::map<std::string, int> nmap;
                for (const auto& mp : b.maps) ++nmap[mp.declared];
                for (const auto& [k, n] : nmap) {
                    if (n != 1) std::fprintf(stderr, "duplicate map '%s' (%d)\n", k.c_str(), n);
                    assert(n == 1);
                }
                assert(nmap.count("v.patch.weight") == 1);
                assert(nmap.count("v.linear_proj.0.weight") == 1);
                assert(nmap.count("v.linear_proj.2.weight") == 1);
            }

            /* Run and lint a real vision encoder pass (64 patches -> 16 merged rows of 2560). */
            auto enc = make_enc_pass(RAD_MM_IMAGE, 64, 1536);
            std::vector<std::unique_ptr<RadCtx>> ve;
            ve.push_back(std::make_unique<RadCtx>());
            ve[0]->b = &b;
            ve[0]->batch = &enc->b;
            ve[0]->rank = rank;
            ve[0]->world = world;
            bailing_ktq::step(ve[0].get(), &enc->b);
            assert(rad_fake::steps_ok(ve) && !ve[0]->issues.empty() &&
                   rad_fake::report_lint(rad_fake::lint_step(b, rad_fake::view(ve))) == 0);
            int n_p0 = 0, n_p2 = 0;
            for (const auto& is : ve[0]->issues) {
                const auto* o = b.op_of(is.op);
                if (!o || o->op != "gemm_nt_bias") continue;
                long long N = 0, K = 0;
                std::string act;
                for (const auto& pr : o->p) {
                    if (pr.key == "N") N = pr.ival;
                    if (pr.key == "K") K = pr.ival;
                    if (pr.key == "act") act = pr.sval;
                }
                if (N == 2560 && K == 4608 && act == "gelu") ++n_p0;
                if (N == 2560 && K == 2560 && act == "none") ++n_p2;
            }
            assert(n_p0 == 1 && n_p2 == 1);

            /* Run a multimodal prefill pass with 16 scattered vision rows; verify scatter_rows
             * runs before the TP embedding reduction (fused ar_rmsnorm on TP2 exact wire, or
             * standalone all_reduce on TP4 / lossy wire). */
            auto pf = rad_fake::kit(b, {}, { 32 }, 32);
            std::vector<uint16_t> mm_embd((size_t)(16 * 2560), 0);
            std::vector<int32_t> mm_rows(16);
            for (int i = 0; i < 16; ++i) mm_rows[(size_t)i] = 4 + i;
            pf->b.n_mm_rows = 16;
            pf->b.mm_embd = mm_embd.data();
            pf->b.mm_rows = mm_rows.data();
            auto v = rad_fake::run_passes(b, bailing_ktq::step, { pf.get() }, rank, world);
            CHECK_PASSES(b, v);
            int idx_scatter = -1, idx_embed_ar = -1;
            for (size_t i = 0; i < v[0]->issues.size(); ++i) {
                const auto* o = b.op_of(v[0]->issues[i].op);
                if (!o) continue;
                if (o->op == "scatter_rows" && idx_scatter < 0) idx_scatter = (int)i;
                if ((o->op == "all_reduce" || o->op == "ar_rmsnorm") && idx_embed_ar < 0)
                    idx_embed_ar = (int)i;
            }
            assert(idx_scatter >= 0);
            if (world > 1) assert(idx_embed_ar > idx_scatter);
        }
    }

    /* 2. Text-only Air VL container (missing linear_proj.0.weight): falls back cleanly to
     * text-only serving and fails batch->enc with an explicit diagnostic. */
    HAS_VIT_WEIGHTS = 1;
    HAS_LINEAR_PROJ_WEIGHTS = 0;
    {
        RadBuilder b_txt{};
        undeclare_decomp(b_txt);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0, 256);
        assert(bailing_ktq::declare(&b_txt, m_air, &ctx) == RAD_OK);
        assert(b_txt.encoder_name.empty());
        RadCtx c{};
        c.b = &b_txt;
        RadBatch enc{};
        enc.enc = 1;
        enc.n_tok = 4;
        bailing_ktq::step(&c, &enc);
        assert(!c.step_fail.empty());
    }

    /* 3. Non-disable_merger_proj: mismatched out_hidden_size=4096 falls back to text-only,
     * while matching out_hidden_size=2560 declares stock VisionTower cleanly. */
    HAS_VIT_WEIGHTS = 1;
    HAS_LINEAR_PROJ_WEIGHTS = 0;
    {
        MetaBuild mb_mis;
        RadModelMeta* m_mis = mb_mis.finish(42, false, true, 4096, /*disable_merger_proj=*/false);
        RadBuilder b_mis{};
        undeclare_decomp(b_mis);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0, 256);
        assert(bailing_ktq::declare(&b_mis, m_mis, &ctx) == RAD_OK);
        assert(b_mis.encoder_name.empty());

        MetaBuild mb_std;
        RadModelMeta* m_std = mb_std.finish(42, false, true, 2560, /*disable_merger_proj=*/false);
        RadBuilder b_std{};
        undeclare_decomp(b_std);
        assert(bailing_ktq::declare(&b_std, m_std, &ctx) == RAD_OK);
        assert(b_std.encoder_name == "vision");
        assert(!bailing_ktq::g_model[0].vit.use_linear_proj);
        assert(!bailing_ktq::g_model[0].vit.std_vit.L.empty());
    }
    HAS_VIT_WEIGHTS = 0;
    HAS_LINEAR_PROJ_WEIGHTS = 0;
}

void test_tp2_prime_and_tp4_optimizations() {
    MetaBuild mb;
    RadModelMeta* m = mb.finish(42, true, false);
    reg_ling_ktqi(42, true, true);

    auto count_issued = [](const RadBuilder& b, const RadCtx* c, const char* name) {
        int n = 0;
        for (const auto& is : c->issues)
            if (const auto* o = b.op_of(is.op); o && o->op == name) ++n;
        return n;
    };

    /* Check sh_down ordering relative to moe_ktq_down in the first MoE layer (layer 2):
     * returns true if the shared down gemm_nt (N == 2560, K == sh_k) precedes moe_ktq_down. */
    auto sh_down_before_moe_down = [](const RadBuilder& b, const RadCtx* c, int64_t sh_k) {
        int idx_sh = -1, idx_dn = -1;
        for (size_t i = 0; i < c->issues.size(); ++i) {
            const auto* o = b.op_of(c->issues[i].op);
            if (!o) continue;
            if (o->op == "gemm_nt" && idx_sh < 0) {
                long long N = 0, K = 0;
                for (const auto& pr : o->p) {
                    if (pr.key == "N") N = pr.ival;
                    if (pr.key == "K") K = pr.ival;
                }
                if (N == 2560 && K == sh_k) idx_sh = (int)i;
            } else if (o->op == "moe_ktq_down" && idx_dn < 0) {
                idx_dn = (int)i;
            }
            if (idx_sh >= 0 && idx_dn >= 0) break;
        }
        assert(idx_sh >= 0 && idx_dn >= 0);
        return idx_sh < idx_dn;
    };

    /* 1. TP2 prime (exact wire): 85 fused ar_rmsnorm + 0 standalone all_reduce = 85 collectives
     * (including L0..L1 dense MlpKTQ), zero standalone add, moe_scatter_inv/moe_gather_inv,
     * sh_down_first on T=2..32, all all_reduce numel bounds start at 2560 (not 4096), and fused
     * MTP draft rounds. */
    {
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 2, 256, 3);
        ctx.max_seqs = 4;
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
        assert(!b.notes.empty() && b.notes.back().find("ar_rmsnorm 85+2") != std::string::npos);
        assert(bailing_ktq::g_model[0].layers[0].mlp.op_arn != 0);
        assert(bailing_ktq::g_model[0].layers[1].mlp.op_arn != 0);
        assert(bailing_ktq::g_model[0].layers[1].kda.op_arn != 0);
        assert(bailing_ktq::g_model[0].layers[2].kda.op_arn != 0);

        for (const auto& op : b.ops) {
            if (op.op != "all_reduce") continue;
            bool found_numel = false;
            for (const auto& pr : op.p) {
                if (pr.key == "numel") {
                    assert(pr.ival == 2560LL && pr.ihi == 256LL * 2560LL);
                    found_numel = true;
                }
            }
            assert(found_numel);
        }

        auto dc1 = rad_fake::kit(b, { 1 }, {});
        auto ver4 = rad_fake::kit(b, { 4 }, {});
        auto his = rad_fake::history_pass(b, *ver4);
        auto r2 = rad_fake::round_pass(b, 3, 2);
        auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                      { dc1.get(), ver4.get(), his.get(), r2.get() }, 0, 2);
        CHECK_PASSES(b, v);

        for (int idx : { 0, 1 }) {
            assert(count_issued(b, v[(size_t)idx].get(), "ar_rmsnorm") == 85);
            assert(count_issued(b, v[(size_t)idx].get(), "all_reduce") == 0);
            assert(count_issued(b, v[(size_t)idx].get(), "add") == 0);
            assert(count_issued(b, v[(size_t)idx].get(), "add_rmsnorm") == 0);
            assert(count_issued(b, v[(size_t)idx].get(), "bailing_router_sigmoid_gemm_group_topk_scatter") == 40);
            assert(count_issued(b, v[(size_t)idx].get(), "router_sigmoid_group_topk_scatter") == 0);
            assert(count_issued(b, v[(size_t)idx].get(), "gemm_nt_f32") == 0);
            assert(count_issued(b, v[(size_t)idx].get(), "moe_scatter_inv") == 0);
            assert(count_issued(b, v[(size_t)idx].get(), "moe_gather_inv") == 40);
            assert(count_issued(b, v[(size_t)idx].get(), "moe_scatter") == 0);
            assert(count_issued(b, v[(size_t)idx].get(), "moe_gather") == 0);
        }
        assert(!sh_down_before_moe_down(b, v[0].get(), 384));
        assert(sh_down_before_moe_down(b, v[1].get(), 384));

        /* MTP draft round 2 on TP2 exact wire: 2 ar_rmsnorm + 1 embed all_reduce, 0 add, 1 cast
         * (MLA q_rope_copy only; no output copy). */
        assert(count_issued(b, v[3].get(), "ar_rmsnorm") == 2);
        assert(count_issued(b, v[3].get(), "all_reduce") == 1);
        assert(count_issued(b, v[3].get(), "add") == 0);
        assert(count_issued(b, v[3].get(), "cast") == 1);
        assert(count_issued(b, v[3].get(), "bailing_router_sigmoid_gemm_group_topk_scatter") == 1);
        assert(count_issued(b, v[3].get(), "router_sigmoid_group_topk_scatter") == 0);
        assert(count_issued(b, v[3].get(), "gemm_nt_f32") == 0);
        assert(count_issued(b, v[3].get(), "moe_scatter_inv") == 0);
        assert(count_issued(b, v[3].get(), "moe_gather_inv") == 1);

        /* shape_probe on TP2 must not clobber serving g_model[0]. */
        RadBuilder b_probe{};
        undeclare_decomp(b_probe);
        RadBuildCtx pctx = make_ctx(0, 2, 32, 3);
        pctx.shape_probe = 1;
        assert(bailing_ktq::declare(&b_probe, m, &pctx) == RAD_OK);
        assert(bailing_ktq::g_model[0].g.max_tok == 256);
    }

    /* 2. TP2 lossy wire exact crossover (min_bytes = 128 KiB -> 25.6 rows): T=25 (125 KiB) takes
     * ar_rmsnorm, T=26 (130 KiB) switches cleanly to 85 standalone all_reduce + 84 add_rmsnorm,
     * and T=256 splits all 40 F32 MoE routers with all_gather. */
    {
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 2, 256, 0);
        ctx.tp_wire_lossy = 1;
        ctx.tp_wire_min_bytes = 128 * 1024;
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");

        auto pf25 = rad_fake::kit(b, {}, { 25 }, 25);
        auto pf26 = rad_fake::kit(b, {}, { 26 }, 26);
        auto pf256 = rad_fake::kit(b, {}, { 256 }, 256);
        auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                      { pf25.get(), pf26.get(), pf256.get() }, 0, 2);
        CHECK_PASSES(b, v);

        assert(count_issued(b, v[0].get(), "ar_rmsnorm") == 85);
        assert(count_issued(b, v[0].get(), "all_reduce") == 0);

        assert(count_issued(b, v[1].get(), "ar_rmsnorm") == 0);
        assert(count_issued(b, v[1].get(), "all_reduce") == 85);
        assert(count_issued(b, v[1].get(), "add") == 0);
        assert(count_issued(b, v[1].get(), "add_rmsnorm") == 48);
        assert(count_issued(b, v[1].get(), "ktqi_nt_prep") == 39);

        assert(count_issued(b, v[2].get(), "ar_rmsnorm") == 0);
        assert(count_issued(b, v[2].get(), "all_reduce") == 85);
        assert(count_issued(b, v[2].get(), "all_gather") == 41);   /* 40 MoE routers + 1 R16 logits */
    }

    /* 2b. Multi-pass MoE (T = 4096 > mc.rows = 2048) on TP2 exact and lossy wire: exact wire
     * still folds all 85 ar_rmsnorm over full T=4096 (0 per-pass MoE all_reduce); lossy wire
     * issues 2 per-pass all_reduce per MoE layer (80 + 45 = 125) and 84 add_rmsnorm. */
    for (int lossy : { 0, 1 }) {
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 2, 4096, 0);
        ctx.tp_wire_lossy = lossy;
        ctx.tp_wire_min_bytes = 128 * 1024;
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        auto pf4k = rad_fake::kit(b, {}, { 4096 }, 64);
        auto v = rad_fake::run_passes(b, bailing_ktq::step, { pf4k.get() }, 0, 2);
        CHECK_PASSES(b, v);
        if (!lossy) {
            assert(count_issued(b, v[0].get(), "ar_rmsnorm") == 85);
            assert(count_issued(b, v[0].get(), "all_reduce") == 0);
        } else {
            assert(count_issued(b, v[0].get(), "ar_rmsnorm") == 0);
            /* 1 embed + 42 attn + 2 dense MLP + 40 MoE * 2 passes = 125 */
            assert(count_issued(b, v[0].get(), "all_reduce") == 125);
            assert(count_issued(b, v[0].get(), "add") == 0);
            assert(count_issued(b, v[0].get(), "add_rmsnorm") == 48);
            assert(count_issued(b, v[0].get(), "ktqi_nt_prep") == 39);
        }
    }

    /* 2c. KTQ_FUSE_ADDNORM disabled via test pin: disables both ar_rmsnorm and add_rmsnorm
     * cleanly, issuing 85 all_reduce and 84 standalone add ops with zero dropped adds. */
    {
        rad::ktq::ktq_test_pins().fuse_off = rad::ktq::KTQ_FUSE_ADDNORM;
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 2, 128, 3);
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
        auto dc1 = rad_fake::kit(b, { 1 }, {});
        auto his0 = rad_fake::history_pass(b, *dc1);
        his0->b.n_draft_out = 0;   /* draft_pass < 0 with n_draft_out == 0 early exit */
        auto r2 = rad_fake::round_pass(b, 3, 2);
        auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                      { dc1.get(), his0.get(), r2.get() }, 0, 2);
        rad::ktq::ktq_test_pins().fuse_off = 0;
        CHECK_PASSES(b, v);
        assert(count_issued(b, v[0].get(), "ar_rmsnorm") == 0);
        assert(count_issued(b, v[0].get(), "add_rmsnorm") == 0);
        assert(count_issued(b, v[0].get(), "all_reduce") == 85);
        assert(count_issued(b, v[0].get(), "add") == 84);
        assert(count_issued(b, v[1].get(), "moe_ktq_gate_up") == 0);
        assert(count_issued(b, v[2].get(), "ar_rmsnorm") == 0);
        assert(count_issued(b, v[2].get(), "all_reduce") == 3);
    }

    /* 2d. Ling-3.0-tiny MLA query LoRA path (q_lora_rank = 256) on TP2. */
    {
        MetaBuild mb_q;
        RadModelMeta* m_q = mb_q.finish(6, false, false);
        for (size_t i = 0; i < mb_q.keys.size(); ++i)
            if (mb_q.keys[i] == "q_lora_rank") mb_q.vals[i] = "256";
        mb_q.vp.clear();
        for (size_t i = 0; i < mb_q.vals.size(); ++i) mb_q.vp.push_back(mb_q.vals[i].c_str());
        m_q->kv_val = mb_q.vp.data();
        reg_ling_ktqi(6, false, true);
        V3_ALL.push_back({ "blk.5.attn_q_a.weight", 64, KTQI_CB_MAD, 0, 256, 2560, 0 });
        V3_ALL.push_back({ "blk.5.attn_q_b.weight", 64, KTQI_CB_MAD, 0, 6144, 256, 0 });
        V3_WEIGHTS = V3_ALL.data();
        N_V3 = (int)V3_ALL.size();
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 2, 128, 0);
        assert(bailing_ktq::declare(&b, m_q, &ctx) == RAD_OK);
        auto dc1 = rad_fake::kit(b, { 1 }, {});
        auto v = rad_fake::run_passes(b, bailing_ktq::step, { dc1.get() }, 0, 2);
        CHECK_PASSES(b, v);
        reg_ling_ktqi(42, true, true);
    }

    /* 3. TP2 non-P2P fallback (ar_rmsnorm refused, explicit f16): falls back to 85 standalone all_reduce +
     * 84 add_rmsnorm with zero ar_rmsnorm and zero dropped collectives. */
    {
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        RadBuilder b{};
        undeclare_decomp(b);
        b.refuse.insert("ar_rmsnorm");
        RadBuildCtx ctx = make_ctx(0, 2, 128, 3);
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");

        auto dc1 = rad_fake::kit(b, { 1 }, {});
        auto r2 = rad_fake::round_pass(b, 3, 2);
        auto v = rad_fake::run_passes(b, bailing_ktq::step, { dc1.get(), r2.get() }, 0, 2);
        CHECK_PASSES(b, v);
        assert(count_issued(b, v[0].get(), "ar_rmsnorm") == 0);
        assert(count_issued(b, v[0].get(), "all_reduce") == 85);
        assert(count_issued(b, v[0].get(), "add") == 0);
        assert(count_issued(b, v[0].get(), "add_rmsnorm") == 48);
        assert(count_issued(b, v[0].get(), "ktqi_nt_prep") == 39);
        assert(count_issued(b, v[1].get(), "ar_rmsnorm") == 0);
        assert(count_issued(b, v[1].get(), "all_reduce") == 3);
    }

    /* 4. TP2 with a8g128 AQ active on trunk attention weights: at T=1 (form=xb), L0..L1 dense
     * MLP (f16), MoeNorm, and final_norm fuse via ar_rmsnorm (43 ops) while AQ-fed KDA/MLA
     * inputs keep standalone all_reduce (42 ops, 43 + 42 == 85) and 42 ktqi_actq; at T=4
     * (!aq_in.takes(4)), all 85 collectives fuse via ar_rmsnorm with 0 standalone all_reduce. */
    {
        MetaBuild mb_aq;
        RadModelMeta* m_aq = mb_aq.finish(42, false, false);
        for (int l = 0; l < 42; ++l) {
            char k[128];
            if ((l + 1) % 6 == 0) {
                std::snprintf(k, sizeof k, "ktq.act.blk.%d.attn_q.weight", l);
                mb_aq.kv(k, "a8g128");
            } else {
                for (const char* sfx : { "attn_qkv", "attn_forget", "attn_gate" }) {
                    std::snprintf(k, sizeof k, "ktq.act.blk.%d.%s.weight", l, sfx);
                    mb_aq.kv(k, "a8g128");
                }
            }
        }
        mb_aq.kp.clear();
        mb_aq.vp.clear();
        for (size_t i = 0; i < mb_aq.keys.size(); ++i) {
            mb_aq.kp.push_back(mb_aq.keys[i].c_str());
            mb_aq.vp.push_back(mb_aq.vals[i].c_str());
        }
        m_aq->n_kv = (int)mb_aq.keys.size();
        m_aq->kv_key = mb_aq.kp.data();
        m_aq->kv_val = mb_aq.vp.data();

        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 2, 128, 0);
        assert(bailing_ktq::declare(&b, m_aq, &ctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");

        auto dc1 = rad_fake::kit(b, { 1 }, {});
        auto pf4 = rad_fake::kit(b, {}, { 4 });
        auto v = rad_fake::run_passes(b, bailing_ktq::step, { dc1.get(), pf4.get() }, 0, 2);
        CHECK_PASSES(b, v);
        assert(count_issued(b, v[0].get(), "ar_rmsnorm") == 43);
        assert(count_issued(b, v[0].get(), "all_reduce") == 42);
        assert(count_issued(b, v[0].get(), "ktqi_actq") == 42);
        assert(count_issued(b, v[1].get(), "ar_rmsnorm") == 85);
        assert(count_issued(b, v[1].get(), "all_reduce") == 0);
        assert(count_issued(b, v[1].get(), "ktqi_actq") == 0);
    }

    /* 5. TP4 secondary (ranks 0 and 3): 0 ar_rmsnorm, 85 all_reduce with numel.lo == 2560,
     * 84 add_rmsnorm, 40 moe_scatter_inv/moe_gather_inv, uneven shared_ff slice 256 / 128,
     * sh_down_first on verify, and 39296 vocab/rank. */
    for (int rank : { 0, 3 }) {
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(rank, 4, 128, 3);
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");

        const int64_t want_sh = rank == 0 ? 256 : 128;
        bool found_sh = false, found_tok = false;
        for (const auto& w : b.weights) {
            if (w.name == "blk.2.ffn_down_shexp.weight") {
                found_sh = true;
                assert(w.d.shape[0] == 2560 && w.d.shape[1] == want_sh);
            }
            if (w.name == "token_embd.weight") {
                found_tok = true;
                assert(w.d.shape[0] == 39296 && w.d.shape[1] == 2560);
            }
        }
        assert(found_sh && found_tok);

        auto dc1 = rad_fake::kit(b, { 1 }, {});
        auto ver4 = rad_fake::kit(b, { 4 }, {});
        auto r2 = rad_fake::round_pass(b, 3, 2);
        auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                      { dc1.get(), ver4.get(), r2.get() }, rank, 4);
        CHECK_PASSES(b, v);
        assert(count_issued(b, v[0].get(), "ar_rmsnorm") == 0);
        assert(count_issued(b, v[0].get(), "all_reduce") == 85);
        assert(count_issued(b, v[0].get(), "add") == 0);
        assert(count_issued(b, v[0].get(), "add_rmsnorm") == 48);
        assert(count_issued(b, v[0].get(), "ktqi_nt_prep") == 39);
        assert(count_issued(b, v[0].get(), "bailing_router_sigmoid_gemm_group_topk_scatter") == 40);
        assert(count_issued(b, v[0].get(), "router_sigmoid_group_topk_scatter") == 0);
        assert(count_issued(b, v[0].get(), "gemm_nt_f32") == 0);
        assert(count_issued(b, v[0].get(), "moe_scatter_inv") == 0);
        assert(count_issued(b, v[0].get(), "moe_gather_inv") == 40);
        assert(!sh_down_before_moe_down(b, v[0].get(), want_sh));
        assert(sh_down_before_moe_down(b, v[1].get(), want_sh));
        assert(count_issued(b, v[2].get(), "all_reduce") == 3);
        assert(count_issued(b, v[2].get(), "add") == 0);
    }

    /* 6. TP1 shared_one_external: fills b_sgate once per step instead of 40 times. */
    {
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 3);
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        auto dc1 = rad_fake::kit(b, { 1 }, {});
        auto r2 = rad_fake::round_pass(b, 3, 2);
        auto v = rad_fake::run_passes(b, bailing_ktq::step, { dc1.get(), r2.get() }, 0, 1);
        CHECK_PASSES(b, v);
        assert(count_issued(b, v[0].get(), "fill") == 1);
        assert(count_issued(b, v[0].get(), "add") == 0);
        assert(count_issued(b, v[0].get(), "add_rmsnorm") == 48);
        assert(count_issued(b, v[0].get(), "ktqi_nt_prep") == 39);
        assert(count_issued(b, v[0].get(), "bailing_router_sigmoid_gemm_group_topk_scatter") == 40);
        assert(count_issued(b, v[0].get(), "router_sigmoid_group_topk_scatter") == 0);
        assert(count_issued(b, v[0].get(), "gemm_nt_f32") == 0);
        assert(count_issued(b, v[0].get(), "moe_scatter_inv") == 0);
        assert(count_issued(b, v[0].get(), "moe_gather_inv") == 40);
        assert(count_issued(b, v[1].get(), "fill") == 1);
        assert(count_issued(b, v[1].get(), "add") == 0);
    }
}

void test_refusals() {
    MetaBuild mb;
    RadModelMeta* m = mb.finish(42, false, false);
    reg_ling_ktqi(42, false, true);

    /* Plain BF16 experts must be refused. */
    EXPERTS_PLAIN = 1;
    {
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_E_UNSUPPORTED);
    }
    EXPERTS_PLAIN = 0;

    /* KTQI on 32-row attn_beta must be refused. */
    FORCE_BETA_KTQI = 1;
    {
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_E_DTYPE);
    }
    FORCE_BETA_KTQI = 0;

    /* Explicit rope_interleave=0 and explicit num_shared_experts=0 must still be refused. */
    {
        MetaBuild mb_ri;
        RadModelMeta* m_ri = mb_ri.finish(42, false, false, 4096, true, false, "0", nullptr);
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        assert(bailing_ktq::declare(&b, m_ri, &ctx) == RAD_E_UNSUPPORTED);
    }
    {
        MetaBuild mb_sh;
        RadModelMeta* m_sh = mb_sh.finish(42, false, false, 4096, true, false, nullptr, "0");
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        assert(bailing_ktq::declare(&b, m_sh, &ctx) == RAD_E_UNSUPPORTED);
    }

    /* Non-empty deepstack_visual_indexes on disable_merger_proj Air VL must be refused. */
    HAS_VIT_WEIGHTS = 1;
    HAS_LINEAR_PROJ_WEIGHTS = 1;
    {
        MetaBuild mb_ds;
        RadModelMeta* m_ds = mb_ds.finish(42, false, true, 4096, true, true);
        mb_ds.kv("vision_config.deepstack_visual_indexes", "8 16 24");
        mb_ds.kp.push_back(mb_ds.keys.back().c_str());
        mb_ds.vp.push_back(mb_ds.vals.back().c_str());
        m_ds->n_kv = (int)mb_ds.keys.size();
        m_ds->kv_key = mb_ds.kp.data();
        m_ds->kv_val = mb_ds.vp.data();
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0, 256);
        assert(bailing_ktq::declare(&b, m_ds, &ctx) == RAD_E_UNSUPPORTED);
    }

    /* Replicated KTQI token_embd with vision on TP>1 must be refused (no embedding all_reduce). */
    HAS_VIT_WEIGHTS = 1;
    HAS_LINEAR_PROJ_WEIGHTS = 1;
    FORCE_TOK_KTQI = 1;
    {
        MetaBuild mb_vl;
        RadModelMeta* m_vl = mb_vl.finish(42, false, true, 4096, true, true);
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 2, 128, 0, 256);
        assert(bailing_ktq::declare(&b, m_vl, &ctx) == RAD_E_UNSUPPORTED);
    }
    HAS_VIT_WEIGHTS = 0;
    HAS_LINEAR_PROJ_WEIGHTS = 0;
    FORCE_TOK_KTQI = 0;

    /* Non-empty ctx->scope must prefix MTP buffers and weights alongside trunk names. */
    {
        MetaBuild mb_sc;
        RadModelMeta* m_sc = mb_sc.finish(42, true);
        RadBuilder bs{};
        undeclare_decomp(bs);
        RadBuildCtx cs = make_ctx(0, 1, 128, 3);
        cs.shape_probe = 1;
        cs.scope = "s1";
        assert(bailing_ktq::declare(&bs, m_sc, &cs) == RAD_OK);
        bool has_scoped_mtp_x = false, has_scoped_eh = false;
        for (const auto& bf : bs.bufs) if (bf.name == "s1.mtp.x") has_scoped_mtp_x = true;
        for (const auto& wt : bs.weights) if (wt.name == "s1.mtp.eh_proj.weight") has_scoped_eh = true;
        assert(has_scoped_mtp_x && has_scoped_eh);
    }
}

void test_shared_experts_ktq_and_fallback() {
    MetaBuild mb;
    RadModelMeta* m = mb.finish(42, true, false);

    auto add_shexp_ktq = [&](bool gu_ktq, bool dn_ktq) {
        reg_ling_ktqi(42, true, true);
        for (int l = 2; l <= 42; ++l) {
            char nm[96];
            if (gu_ktq) {
                std::snprintf(nm, sizeof nm, "blk.%d.ffn_gate_up_shexp.weight", l);
                V3_ALL_NAMES.push_back(nm);
                V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 96, KTQI_CB_MAD, 1, 1536, 2560, 0 });
            }
            if (dn_ktq) {
                std::snprintf(nm, sizeof nm, "blk.%d.ffn_down_shexp.weight", l);
                V3_ALL_NAMES.push_back(nm);
                V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 96, KTQI_CB_MAD, 0, 2560, 768, 0 });
            }
        }
        V3_WEIGHTS = V3_ALL.data();
        N_V3 = (int)V3_ALL.size();
    };

    auto count_issued = [](const RadBuilder& b, const RadCtx* c, const char* name) {
        int n = 0;
        for (const auto& is : c->issues)
            if (const auto* o = b.op_of(is.op); o && o->op == name) ++n;
        return n;
    };

    auto sh_down_before_moe_down = [](const RadBuilder& b, const RadCtx* c, int64_t sh_k,
                                      const char* op_name) {
        int idx_sh = -1, idx_dn = -1;
        for (size_t i = 0; i < c->issues.size(); ++i) {
            const auto* o = b.op_of(c->issues[i].op);
            if (!o) continue;
            if (o->op == op_name && idx_sh < 0) {
                long long N = 0, K = 0;
                for (const auto& pr : o->p) {
                    if (pr.key == "N") N = pr.ival;
                    if (pr.key == "K") K = pr.ival;
                }
                if (N == 2560 && K == sh_k) idx_sh = (int)i;
            } else if (o->op == "moe_ktq_down" && idx_dn < 0) {
                idx_dn = (int)i;
            }
            if (idx_sh >= 0 && idx_dn >= 0) break;
        }
        assert(idx_sh >= 0 && idx_dn >= 0);
        return idx_sh < idx_dn;
    };

    /* 1. Both ffn_gate_up_shexp and ffn_down_shexp in KTQ across TP1, TP2, and TP4 uneven 256/128,
     * including T=4096 > mc.rows=2048 multi-pass row slicing. */
    add_shexp_ktq(true, true);
    for (int world : { 1, 2, 4 }) {
        const std::vector<int> ranks = world > 1 ? std::vector<int>{ 0, world - 1 }
                                                 : std::vector<int>{ 0 };
        for (int rank : ranks) {
            setenv("RADIANCE_KTQ_PREFILL", "off", 1);
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(rank, world, 4096, 3);
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
            unsetenv("RADIANCE_KTQ_PREFILL");

            int ktq_dense_cnt = 0;
            for (const auto& op : b.ops)
                if (op.op == "ktqi_dense") ++ktq_dense_cnt;
            assert(ktq_dense_cnt == (world == 1 ? 245 : 247));   /* 163 + 41 * 2 (+2 R16 head spans at TP>1) */

            const RecWeight *gu2 = nullptr, *dn2 = nullptr, *gu42 = nullptr, *dn42 = nullptr;
            for (const auto& w : b.weights) {
                if (w.name == "blk.2.ffn_gate_up_shexp.weight.record") gu2 = &w;
                if (w.name == "blk.2.ffn_down_shexp.weight.record") dn2 = &w;
                if (w.name == "blk.42.ffn_gate_up_shexp.weight.record") gu42 = &w;
                if (w.name == "blk.42.ffn_down_shexp.weight.record") dn42 = &w;
            }
            assert(gu2 && dn2 && gu42 && dn42);
            assert(gu2->d.shard == RAD_SHARD_ROW && gu2->d.n_row_parts == 2);
            assert(dn2->d.shard == RAD_SHARD_COL);
            if (world == 4) {
                const int64_t lo_r = rank == 0 ? 0 : 40;
                const int64_t hi_r = rank == 0 ? 16 : 48;
                const int64_t lo_c = rank == 0 ? 0 : 640;
                const int64_t hi_c = rank == 0 ? 256 : 768;
                assert(gu2->n_part_spans == 2);
                assert(gu2->part_lo[0] == lo_r && gu2->part_hi[0] == hi_r && gu2->part_total[0] == 48);
                assert(gu2->part_lo[1] == lo_r && gu2->part_hi[1] == hi_r && gu2->part_total[1] == 48);
                assert(dn2->span_set && dn2->span_lo == ktqi_row_words(lo_c, 96) &&
                       dn2->span_hi == ktqi_row_words(hi_c, 96));
            } else {
                assert(gu2->n_part_spans == 0 && !dn2->span_set);
            }

            auto dc1 = rad_fake::kit(b, { 1 }, {});
            auto ver4 = rad_fake::kit(b, { 4 }, {});
            auto pf4k = rad_fake::kit(b, {}, { 4096 }, 64);
            auto his = rad_fake::history_pass(b, *ver4);
            auto r2 = rad_fake::round_pass(b, 3, 2);
            auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                          { dc1.get(), ver4.get(), pf4k.get(), his.get(), r2.get() },
                                          rank, world);
            CHECK_PASSES(b, v);

            const int64_t want_sh = world == 4 ? (rank == 0 ? 256 : 128) : (768 / world);
            if (world >= 2) {
                assert(!sh_down_before_moe_down(b, v[0].get(), want_sh, "ktqi_dense"));
                assert(sh_down_before_moe_down(b, v[1].get(), want_sh, "ktqi_dense"));
            } else {
                assert(count_issued(b, v[0].get(), "fill") == 1);
            }
            /* Multi-pass T=4096 (> mc.rows=2048): trunk attention (154) + 2 dense MLP (4) +
             * 40 MoE layers * 2 passes * 2 shared ops (160) + logits head (1) = 319 ktqi_dense. */
            assert(count_issued(b, v[2].get(), "ktqi_dense") == 319);
        }
    }

    /* 2. Mixed: ffn_gate_up_shexp KTQ + ffn_down_shexp BF16 on TP4 (ranks 0 and 3). */
    add_shexp_ktq(true, false);
    for (int rank : { 0, 3 }) {
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(rank, 4, 128, 3);
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");

        int ktq_dense_cnt = 0;
        for (const auto& op : b.ops)
            if (op.op == "ktqi_dense") ++ktq_dense_cnt;
        assert(ktq_dense_cnt == 206);   /* 163 + 41 + 2 R16 head spans */

        auto dc1 = rad_fake::kit(b, { 1 }, {});
        auto ver4 = rad_fake::kit(b, { 4 }, {});
        auto r2 = rad_fake::round_pass(b, 3, 2);
        auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                      { dc1.get(), ver4.get(), r2.get() }, rank, 4);
        CHECK_PASSES(b, v);
        const int64_t want_sh = rank == 0 ? 256 : 128;
        assert(!sh_down_before_moe_down(b, v[0].get(), want_sh, "gemm_nt"));
        assert(sh_down_before_moe_down(b, v[1].get(), want_sh, "gemm_nt"));
    }

    /* 3. Mixed: ffn_gate_up_shexp BF16 + ffn_down_shexp KTQ on TP4 (rank 0). */
    add_shexp_ktq(false, true);
    {
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 4, 128, 3);
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);

        int ktq_dense_cnt = 0;
        for (const auto& op : b.ops)
            if (op.op == "ktqi_dense") ++ktq_dense_cnt;
        assert(ktq_dense_cnt == 206);   /* 163 + 41 + 2 R16 head spans */

        auto dc1 = rad_fake::kit(b, { 1 }, {});
        auto ver4 = rad_fake::kit(b, { 4 }, {});
        auto v = rad_fake::run_passes(b, bailing_ktq::step, { dc1.get(), ver4.get() }, 0, 4);
        CHECK_PASSES(b, v);
        assert(!sh_down_before_moe_down(b, v[0].get(), 256, "ktqi_dense"));
        assert(sh_down_before_moe_down(b, v[1].get(), 256, "ktqi_dense"));
    }
}

void test_kda_projection_fusion() {
    MetaBuild mb;
    RadModelMeta* m = mb.finish(42, true, false);

    enum KdaRegMode { KDA_UNFUSED = 0, KDA_FG = 1, KDA_QKVFG = 2, KDA_MIXED = 3 };
    auto reg_kda_mode = [&](KdaRegMode km) {
        V3_ALL.clear();
        V3_ALL_NAMES.clear();
        V3_ALL_NAMES.reserve(320);
        V3_ALL.reserve(320);
        const int64_t E = 2560, W = 4096, QW = 6144, FF = 6144, V = 157184;
        auto add = [&](const char* fmt, int l, int64_t rows, int64_t cols, int stacked, int r16 = 0) {
            char nm[96];
            std::snprintf(nm, sizeof nm, fmt, l);
            V3_ALL_NAMES.push_back(nm);
            V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 64, KTQI_CB_MAD, stacked, rows, cols, r16 });
        };
        for (int l = 0; l < 42; ++l) {
            if ((l + 1) % 6 == 0) {
                add("blk.%d.attn_q.weight", l, QW, E, 0);
                add("blk.%d.attn_output.weight", l, E, W, 0);
            } else {
                KdaRegMode lm = km;
                if (km == KDA_MIXED) lm = l == 0 ? KDA_QKVFG : l == 1 ? KDA_FG : KDA_UNFUSED;
                if (lm == KDA_QKVFG) {
                    add("blk.%d.attn_qkvfg.weight", l, 5 * W, E, 0);
                } else if (lm == KDA_FG) {
                    add("blk.%d.attn_qkv.weight", l, 3 * W, E, 0);
                    add("blk.%d.attn_fg.weight", l, 2 * W, E, 1);
                } else {
                    add("blk.%d.attn_qkv.weight", l, 3 * W, E, 0);
                    add("blk.%d.attn_forget.weight", l, W, E, 0);
                    add("blk.%d.attn_gate.weight", l, W, E, 0);
                }
                add("blk.%d.attn_output.weight", l, E, W, 0);
            }
            if (l < 2) {
                add("blk.%d.ffn_gate_up.weight", l, 2 * FF, E, 1);
                add("blk.%d.ffn_down.weight", l, E, FF, 0);
            }
        }
        V3_ALL_NAMES.push_back("mtp.eh_proj.weight");
        V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 64, KTQI_CB_MAD, 0, E, 2 * E, 0 });
        add("blk.%d.attn_q.weight", 42, QW, E, 0);
        add("blk.%d.attn_output.weight", 42, E, W, 0);
        V3_ALL_NAMES.push_back("output.weight");
        V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 96, KTQI_CB_MAD, 0, V, E, 1 });
        V3_WEIGHTS = V3_ALL.data();
        N_V3 = (int)V3_ALL.size();
    };

    auto check_unique_maps = [](const RadBuilder& b) {
        std::map<std::string, int> nmap;
        for (const auto& mp : b.maps) ++nmap[mp.declared];
        for (const auto& [k, n] : nmap) {
            if (n != 1) std::fprintf(stderr, "duplicate map '%s' (%d)\n", k.c_str(), n);
            assert(n == 1);
        }
    };

    auto find_buf = [](const RadBuilder& b, const char* name) -> rad_buf {
        for (size_t i = 0; i < b.bufs.size(); ++i)
            if (b.bufs[i].name == name) return (rad_buf)(i + 1);
        return 0;
    };

    auto count_issued = [](const RadBuilder& b, const RadCtx* c, const char* name) {
        int n = 0;
        for (const auto& is : c->issues)
            if (const auto* o = b.op_of(is.op); o && o->op == name) ++n;
        return n;
    };

    /* 1. 3-way attn_qkvfg across TP1, TP2, TP4 */
    reg_kda_mode(KDA_QKVFG);
    for (int world : { 1, 2, 4 }) {
        const int64_t W = 4096 / world;
        const std::vector<int> ranks = world > 1 ? std::vector<int>{ 0, world - 1 }
                                                 : std::vector<int>{ 0 };
        for (int rank : ranks) {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(rank, world, 128, 3);
            setenv("RADIANCE_KTQ_PREFILL", "off", 1);
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
            unsetenv("RADIANCE_KTQ_PREFILL");
            check_unique_maps(b);

            int ktq_dense_cnt = 0;
            for (const auto& op : b.ops)
                if (op.op == "ktqi_dense") ++ktq_dense_cnt;
            assert(ktq_dense_cnt == (world == 1 ? 93 : 95));

            bool found_qkvfg_rec = false;
            for (const auto& w : b.weights) {
                if (w.name == "blk.0.attn_qkvfg.weight.record") {
                    found_qkvfg_rec = true;
                    assert(w.d.shard == RAD_SHARD_ROW);
                    assert(w.d.n_row_parts == 5);
                    for (int i = 0; i < 5; ++i) assert(w.d.row_parts[i] == W / 16);
                }
            }
            assert(found_qkvfg_rec);

            const rad_buf b_qkvfg = find_buf(b, "kda_qkvfg");
            assert(b_qkvfg != 0);
            assert(b.bufs[b_qkvfg - 1].d.shape[1] == 5 * W);
            assert(find_buf(b, "kda_qkv") == 0);
            assert(find_buf(b, "kda_fg") == 0);
            assert(find_buf(b, "kda_forget") == 0);
            assert(find_buf(b, "kda_gate") == 0);

            assert(!b.notes.empty() && b.notes.back().find("kda_fusion 35/0/0") != std::string::npos);

            auto dc1 = rad_fake::kit(b, { 1 }, {});
            auto ver4 = rad_fake::kit(b, { 4 }, {});
            auto pf = rad_fake::kit(b, {}, { 16 }, 32);
            auto his = rad_fake::history_pass(b, *ver4);
            auto r2 = rad_fake::round_pass(b, 3, 2);
            auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                          { dc1.get(), ver4.get(), pf.get(), his.get(), r2.get() },
                                          rank, world);
            CHECK_PASSES(b, v);

            int conv_ok = 0, upd_ok = 0, norm_ok = 0;
            for (const auto& is : v[0]->issues) {
                const auto* o = b.op_of(is.op);
                if (!o) continue;
                if (o->op == "ple_conv") {
                    assert(is.opd[0].handle == b_qkvfg && is.opd[0].offset == 0 &&
                           is.opd[0].cols == 3 * W);
                    ++conv_ok;
                } else if (o->op == "kda_update") {
                    assert(is.opd[3].handle == b_qkvfg && is.opd[3].offset == 3 * W &&
                           is.opd[3].cols == W);
                    ++upd_ok;
                } else if (o->op == "gdn_gated_rmsnorm") {
                    assert(is.opd[1].handle == b_qkvfg && is.opd[1].offset == 4 * W &&
                           is.opd[1].cols == W);
                    ++norm_ok;
                }
            }
            assert(conv_ok == 35 && upd_ok == 35 && norm_ok == 35);
        }
    }

    /* 1b. 3-way attn_qkvfg with a8g128 AQ active on TP2 (1 plane on KDA sites, 42 actq ops, rest f16) */
    {
        struct OffPrefill {
            OffPrefill() { setenv("RADIANCE_KTQ_PREFILL", "off", 1); }
            ~OffPrefill() { unsetenv("RADIANCE_KTQ_PREFILL"); }
        } off_pf;
        MetaBuild mb_aq;
        RadModelMeta* m_aq = mb_aq.finish(42, false, false);
        for (int l = 0; l < 42; ++l) {
            char k[128];
            if ((l + 1) % 6 == 0) {
                std::snprintf(k, sizeof k, "ktq.act.blk.%d.attn_q.weight", l);
                mb_aq.kv(k, "a8g128");
            } else {
                std::snprintf(k, sizeof k, "ktq.act.blk.%d.attn_qkvfg.weight", l);
                mb_aq.kv(k, "a8g128");
            }
        }
        mb_aq.kp.clear();
        mb_aq.vp.clear();
        for (size_t i = 0; i < mb_aq.keys.size(); ++i) {
            mb_aq.kp.push_back(mb_aq.keys[i].c_str());
            mb_aq.vp.push_back(mb_aq.vals[i].c_str());
        }
        m_aq->n_kv = (int)mb_aq.keys.size();
        m_aq->kv_key = mb_aq.kp.data();
        m_aq->kv_val = mb_aq.vp.data();

        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 2, 512, 0);
        assert(bailing_ktq::declare(&b, m_aq, &ctx) == RAD_OK);

        int actq_p1 = 0;
        for (const auto& op : b.ops) {
            if (op.op != "ktqi_actq") continue;
            bool is_xb = false, has_res = false;
            long long planes = 0, K = 0;
            for (const auto& pr : op.p) {
                if (pr.key == "form" && pr.sval == "xb") is_xb = true;
                if (pr.key == "res") has_res = true;
                if (pr.key == "planes") planes = pr.ival;
                if (pr.key == "K") K = pr.ival;
            }
            if (!is_xb && !has_res && K == 2560 && planes == 1) ++actq_p1;
        }
        assert(actq_p1 == 42);

        auto dc1 = rad_fake::kit(b, { 1 }, {});
        auto pf512 = rad_fake::kit(b, {}, { 512 }, 512);
        auto v = rad_fake::run_passes(b, bailing_ktq::step, { dc1.get(), pf512.get() }, 0, 2);
        CHECK_PASSES(b, v);
        assert(count_issued(b, v[0].get(), "ktqi_actq") == 42);
        assert(count_issued(b, v[1].get(), "ktqi_actq") == 42);
    }

    /* 2. 2-way attn_fg across TP1, TP2, TP4 */
    reg_kda_mode(KDA_FG);
    for (int world : { 1, 2, 4 }) {
        const int64_t W = 4096 / world;
        const std::vector<int> ranks = world > 1 ? std::vector<int>{ 0, world - 1 }
                                                 : std::vector<int>{ 0 };
        for (int rank : ranks) {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(rank, world, 128, 3);
            setenv("RADIANCE_KTQ_PREFILL", "off", 1);
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
            unsetenv("RADIANCE_KTQ_PREFILL");
            check_unique_maps(b);

            int ktq_dense_cnt = 0;
            for (const auto& op : b.ops)
                if (op.op == "ktqi_dense") ++ktq_dense_cnt;
            assert(ktq_dense_cnt == (world == 1 ? 128 : 130));

            bool found_fg_rec = false, found_fg_suh1 = false;
            for (const auto& w : b.weights) {
                if (w.name == "blk.0.attn_fg.weight.record") {
                    found_fg_rec = true;
                    assert(w.d.shard == RAD_SHARD_ROW);
                    assert(w.d.n_row_parts == 2);
                    assert(w.d.row_parts[0] == W / 16 && w.d.row_parts[1] == W / 16);
                }
                if (w.name == "blk.0.attn_fg.weight.suh1") found_fg_suh1 = true;
            }
            assert(found_fg_rec && found_fg_suh1);

            const rad_buf b_qkv = find_buf(b, "kda_qkv");
            const rad_buf b_fg  = find_buf(b, "kda_fg");
            assert(b_qkv != 0 && b_fg != 0);
            assert(b.bufs[b_fg - 1].d.shape[1] == 2 * W);
            assert(find_buf(b, "kda_qkvfg") == 0);
            assert(find_buf(b, "kda_forget") == 0);
            assert(find_buf(b, "kda_gate") == 0);
            assert(!b.notes.empty() && b.notes.back().find("kda_fusion 0/35/0") != std::string::npos);

            auto dc1 = rad_fake::kit(b, { 1 }, {});
            auto ver4 = rad_fake::kit(b, { 4 }, {});
            auto pf = rad_fake::kit(b, {}, { 16 }, 32);
            auto his = rad_fake::history_pass(b, *ver4);
            auto r2 = rad_fake::round_pass(b, 3, 2);
            auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                          { dc1.get(), ver4.get(), pf.get(), his.get(), r2.get() },
                                          rank, world);
            CHECK_PASSES(b, v);

            int conv_ok = 0, upd_ok = 0, norm_ok = 0;
            for (const auto& is : v[0]->issues) {
                const auto* o = b.op_of(is.op);
                if (!o) continue;
                if (o->op == "ple_conv") {
                    assert(is.opd[0].handle == b_qkv && is.opd[0].offset == 0 &&
                           is.opd[0].cols == 0);
                    ++conv_ok;
                } else if (o->op == "kda_update") {
                    assert(is.opd[3].handle == b_fg && is.opd[3].offset == 0 &&
                           is.opd[3].cols == W);
                    ++upd_ok;
                } else if (o->op == "gdn_gated_rmsnorm") {
                    assert(is.opd[1].handle == b_fg && is.opd[1].offset == W &&
                           is.opd[1].cols == W);
                    ++norm_ok;
                }
            }
            assert(conv_ok == 35 && upd_ok == 35 && norm_ok == 35);
        }
    }

    /* 2b. 2-way attn_fg with a8g128 AQ active on TP2 (3 planes on KDA sites: qkv at 0, fg at 1..2, rest f16) */
    {
        struct OffPrefill {
            OffPrefill() { setenv("RADIANCE_KTQ_PREFILL", "off", 1); }
            ~OffPrefill() { unsetenv("RADIANCE_KTQ_PREFILL"); }
        } off_pf;
        MetaBuild mb_aq;
        RadModelMeta* m_aq = mb_aq.finish(42, false, false);
        for (int l = 0; l < 42; ++l) {
            char k[128];
            if ((l + 1) % 6 == 0) {
                std::snprintf(k, sizeof k, "ktq.act.blk.%d.attn_q.weight", l);
                mb_aq.kv(k, "a8g128");
            } else {
                for (const char* sfx : { "attn_qkv", "attn_fg" }) {
                    std::snprintf(k, sizeof k, "ktq.act.blk.%d.%s.weight", l, sfx);
                    mb_aq.kv(k, "a8g128");
                }
            }
        }
        mb_aq.kp.clear();
        mb_aq.vp.clear();
        for (size_t i = 0; i < mb_aq.keys.size(); ++i) {
            mb_aq.kp.push_back(mb_aq.keys[i].c_str());
            mb_aq.vp.push_back(mb_aq.vals[i].c_str());
        }
        m_aq->n_kv = (int)mb_aq.keys.size();
        m_aq->kv_key = mb_aq.kp.data();
        m_aq->kv_val = mb_aq.vp.data();

        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 2, 512, 0);
        assert(bailing_ktq::declare(&b, m_aq, &ctx) == RAD_OK);

        int actq_p3 = 0, proj_fg_aq = 0;
        for (const auto& op : b.ops) {
            if (op.op == "ktqi_actq") {
                bool is_xb = false, has_res = false;
                long long planes = 0;
                for (const auto& pr : op.p) {
                    if (pr.key == "form" && pr.sval == "xb") is_xb = true;
                    if (pr.key == "res") has_res = true;
                    if (pr.key == "planes") planes = pr.ival;
                }
                if (!is_xb && !has_res && planes == 3) ++actq_p3;
            } else if (op.op == "ktqi_dense") {
                long long N = 0, plane = -1, planes = 0;
                for (const auto& pr : op.p) {
                    if (pr.key == "N") N = pr.ival;
                    if (pr.key == "aq_plane") plane = pr.ival;
                    if (pr.key == "aq_planes") planes = pr.ival;
                }
                if (N == 4096 && plane == 1 && planes == 3) ++proj_fg_aq;
            }
        }
        assert(actq_p3 == 35 && proj_fg_aq == 35);

        auto dc1 = rad_fake::kit(b, { 1 }, {});
        auto pf512 = rad_fake::kit(b, {}, { 512 }, 512);
        auto v = rad_fake::run_passes(b, bailing_ktq::step, { dc1.get(), pf512.get() }, 0, 2);
        CHECK_PASSES(b, v);
        assert(count_issued(b, v[0].get(), "ktqi_actq") == 42);
        assert(count_issued(b, v[1].get(), "ktqi_actq") == 42);
    }

    /* 3. Mixed container (L0 qkvfg, L1 fg, L2.. unfused) + unfused fallback */
    reg_kda_mode(KDA_MIXED);
    {
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 2, 128, 3);
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
        check_unique_maps(b);
        assert(find_buf(b, "kda_qkvfg") != 0);
        assert(find_buf(b, "kda_qkv") != 0);
        assert(find_buf(b, "kda_fg") != 0);
        assert(find_buf(b, "kda_forget") != 0);
        assert(find_buf(b, "kda_gate") != 0);
        assert(!b.notes.empty() && b.notes.back().find("kda_fusion 1/1/33") != std::string::npos);

        int ktq_dense_cnt = 0;
        for (const auto& op : b.ops)
            if (op.op == "ktqi_dense") ++ktq_dense_cnt;
        assert(ktq_dense_cnt == 162);

        auto dc1 = rad_fake::kit(b, { 1 }, {});
        auto ver4 = rad_fake::kit(b, { 4 }, {});
        auto pf = rad_fake::kit(b, {}, { 16 }, 32);
        auto his = rad_fake::history_pass(b, *ver4);
        auto r2 = rad_fake::round_pass(b, 3, 2);
        auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                      { dc1.get(), ver4.get(), pf.get(), his.get(), r2.get() },
                                      0, 2);
        CHECK_PASSES(b, v);
    }

    reg_kda_mode(KDA_UNFUSED);
    {
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 2, 128, 3);
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
        check_unique_maps(b);
        assert(find_buf(b, "kda_qkvfg") == 0);
        assert(find_buf(b, "kda_fg") == 0);
        assert(find_buf(b, "kda_qkv") != 0);
        assert(find_buf(b, "kda_forget") != 0);
        assert(find_buf(b, "kda_gate") != 0);
        assert(!b.notes.empty() && b.notes.back().find("kda_fusion 0/0/35") != std::string::npos);
        auto dc1 = rad_fake::kit(b, { 1 }, {});
        auto v = rad_fake::run_passes(b, bailing_ktq::step, { dc1.get() }, 0, 2);
        CHECK_PASSES(b, v);
    }
}

void test_control_vector() {
    struct OffPrefill {
        OffPrefill() { setenv("RADIANCE_KTQ_PREFILL", "off", 1); }
        ~OffPrefill() { unsetenv("RADIANCE_KTQ_PREFILL"); }
    } off_pf;
    EXPERTS_PLAIN = 0;
    HAS_VIT_WEIGHTS = 0;
    HAS_LINEAR_PROJ_WEIGHTS = 0;
    FORCE_BETA_KTQI = 0;
    FORCE_TOK_KTQI = 0;
    FORCE_TOK_TQ = 0;
    reg_ling_ktqi(42, true, true);
    MetaBuild mb;
    RadModelMeta* m = mb.finish(42, true, false);

    RadArchProbe pr{};
    assert(bailing_ktq::probe(m, &pr) == RAD_OK);
    assert(pr.control_vector_ok == 1);

    std::vector<float> dirs((size_t)(m->n_layers * m->n_embd), 0.125f);
    std::vector<float> scales((size_t)m->n_layers, 0.0f);
    scales[0] = 0.5f;   /* HcProject skips layer <= 0 */
    scales[1] = 1.0f;   /* dense layer */
    scales[5] = -0.25f; /* MLA + MoE layer */

    RadControlVector cv{};
    cv.dir = dirs.data();
    cv.scales = scales.data();
    cv.n_layers = m->n_layers;
    cv.n_embd = m->n_embd;

    auto count_issued = [](const RadBuilder& b, const RadCtx* c, const char* name) {
        int n = 0;
        for (const auto& is : c->issues)
            if (const auto* o = b.op_of(is.op); o && o->op == name) ++n;
        return n;
    };

    for (int world : { 1, 2, 4 }) {
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, world, 128, 3);
        ctx.cvec = &cv;
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
        bool has_proj_on = false;
        for (const auto& buf : b.bufs)
            if (buf.name == "projection_on") has_proj_on = true;
        assert(has_proj_on);
        assert(bailing_ktq::g_model[0].defer_add);

        int n_decl = 0;
        for (const auto& op : b.ops)
            if (op.op == "hc_project") ++n_decl;
        assert(n_decl == 2);

        auto dc_on = rad_fake::kit(b, { 1 }, {});
        dc_on->b.control_vector = 1;
        auto dc_off = rad_fake::kit(b, { 1 }, {});
        dc_off->b.control_vector = 0;
        auto pf_both = rad_fake::kit(b, {}, { 16 }, 32);
        pf_both->b.control_vector = 3;
        auto his = rad_fake::history_pass(b, *dc_on);
        auto r2 = rad_fake::round_pass(b, 1, 2);

        auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                      { dc_on.get(), dc_off.get(), pf_both.get(),
                                        his.get(), r2.get() }, 0, world);
        CHECK_PASSES(b, v);
        assert(count_issued(b, v[0].get(), "hc_project") == 2);
        assert(count_issued(b, v[1].get(), "hc_project") == 0);
        assert(count_issued(b, v[2].get(), "hc_project") == 4);
        /* Unsteered layers preserve defer_add / add_rmsnorm / TP2 ar_rmsnorm; only steered layers
         * (1: dense, 5: MoE) close their residual in place before hc_project. */
        assert(count_issued(b, v[0].get(), "add") == 2);
        if (world == 2) {
            assert(count_issued(b, v[0].get(), "ar_rmsnorm") == 83);
            assert(count_issued(b, v[0].get(), "all_reduce") == 2);
        } else {
            assert(count_issued(b, v[0].get(), "add_rmsnorm") == 48);
            assert(count_issued(b, v[0].get(), "ktqi_nt_prep") == 39);
        }
        assert(count_issued(b, v[4].get(), "all_reduce") == (world == 4 ? 3 : world == 2 ? 1 : 0));
    }

    /* Last layer steered (scales[41] != 0): must not wire op_final_arn or defer final residual. */
    scales[41] = 0.5f;
    {
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 2, 128, 3);
        ctx.cvec = &cv;
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
        assert(bailing_ktq::g_model[0].op_final_arn == 0);
        assert(!bailing_ktq::g_model[0].layers.back().moe.ar_out);
        auto dc = rad_fake::kit(b, { 1 }, {});
        dc->b.control_vector = 1;
        auto his = rad_fake::history_pass(b, *dc);
        auto r2 = rad_fake::round_pass(b, 1, 2);
        auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                      { dc.get(), his.get(), r2.get() }, 0, 2);
        CHECK_PASSES(b, v);
        assert(count_issued(b, v[0].get(), "hc_project") == 3);
        assert(count_issued(b, v[0].get(), "ar_rmsnorm") == 82);
        assert(count_issued(b, v[0].get(), "all_reduce") == 3);
        assert(count_issued(b, v[0].get(), "add") == 3);
    }
}

void test_prefetch_beside() {
    EXPERTS_PLAIN = 0;
    HAS_VIT_WEIGHTS = 0;
    HAS_LINEAR_PROJ_WEIGHTS = 0;
    FORCE_BETA_KTQI = 0;
    FORCE_TOK_KTQI = 0;
    reg_ling_ktqi(42, false, true);
    MetaBuild mb;
    RadModelMeta* m = mb.finish(42, false, false);

    auto count_issued = [](const RadBuilder& b, const RadCtx* c, const char* name) {
        int n = 0;
        for (const auto& is : c->issues)
            if (const auto* o = b.op_of(is.op); o && o->op == name) ++n;
        return n;
    };

    /* 1. KTQ .record weights stream with KTQR4D_NT=1 nontemporal loads, so TP1 and TP2 exact wire
     * declare 0 MALL-polluting .record prefetches; weight_prefetch_off = 1 and
     * undeclared("prefetch") also declare 0 prefetch ops cleanly. */
    {
        RadBuilder b1{};
        undeclare_decomp(b1);
        RadBuildCtx c1 = make_ctx(0, 1, 128, 0);
        assert(bailing_ktq::declare(&b1, m, &c1) == RAD_OK);
        assert(rad_fake::count_op(b1, "prefetch") == 0);

        RadBuilder boff{};
        undeclare_decomp(boff);
        RadBuildCtx coff = make_ctx(0, 2, 128, 0);
        coff.weight_prefetch_off = 1;
        assert(bailing_ktq::declare(&boff, m, &coff) == RAD_OK);
        assert(rad_fake::count_op(boff, "prefetch") == 0);

        RadBuilder bund{};
        undeclare_decomp(bund);
        bund.undeclared.insert("prefetch");
        RadBuildCtx cund = make_ctx(0, 2, 128, 0);
        assert(bailing_ktq::declare(&bund, m, &cund) == RAD_OK);
        assert(rad_fake::count_op(bund, "prefetch") == 0);
        assert(bund.asked_undeclared.empty());
    }

    /* 2. Mixed BF16 KDA wt_output container: TP2 exact wire fuses all 85 collectives into
     * ar_rmsnorm (0 pre-AR prefetches) while BF16 KDA op_pf_out prefetches overlap wt_output
     * before ple_conv + kda_update (decode T <= 32, D <= 4; lane 1 unchained vs lane 0 chained). */
    {
        V3_WEIGHTS = nullptr;
        N_V3 = 0;
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 2, 128, 0);
        ctx.max_seqs = 33;
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
        assert(rad_fake::count_op(b, "prefetch") == 35);

        auto dc1 = rad_fake::kit(b, { 1 }, {});
        auto dc4 = rad_fake::kit(b, { 4 }, {});
        auto dc33 = rad_fake::kit(b, { 33 }, {});
        auto pf64 = rad_fake::kit(b, {}, { 64 });
        auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                      { dc1.get(), dc4.get(), dc33.get(), pf64.get() }, 0, 2);
        CHECK_PASSES(b, v);
        assert(count_issued(b, v[0].get(), "prefetch") == 35);
        assert(count_issued(b, v[1].get(), "prefetch") == 35);
        assert(count_issued(b, v[2].get(), "prefetch") == 0);
        assert(count_issued(b, v[3].get(), "prefetch") == 0);
        for (size_t i = 0; i < v[0]->issues.size(); ++i) {
            const auto* o = b.op_of(v[0]->issues[i].op);
            if (!o || o->op != "prefetch") continue;
            assert(i + 1 < v[0]->issues.size());
            const auto* nx = b.op_of(v[0]->issues[i + 1].op);
            assert(nx && nx->op == "ple_conv");
        }
        int lane1_pf = 0;
        for (const auto& is : v[0]->issues) {
            const auto* o = b.op_of(is.op);
            if (o && o->op == "prefetch" && is.lane == 1) ++lane1_pf;
        }
        assert(lane1_pf == 35 && !v[0]->joins.empty());

        ChainOn ch(1);
        auto v_ch = rad_fake::run_passes(b, bailing_ktq::step, { dc4.get() }, 0, 2);
        CHECK_PASSES(b, v_ch);
        assert(count_issued(b, v_ch[0].get(), "prefetch") == 35);
        int lane0_pf = 0;
        for (const auto& is : v_ch[0]->issues) {
            const auto* o = b.op_of(is.op);
            if (o && o->op == "prefetch" && is.lane == 0) ++lane0_pf;
        }
        assert(lane0_pf == 35 && v_ch[0]->joins.empty());
        reg_ling_ktqi(42, false, true);
    }

    /* 3. TP2 non-P2P / lossy-wire fallback with KTQ trunk + BF16 shared experts: prefetches ONLY
     * the 40 BF16 ffn_gate_up_shexp.weight tensors ahead of all_reduce and skips all KTQ .record
     * weights; an all-KTQ container (including KTQ shared experts) declares 0 prefetches. */
    {
        RadBuilder b_ref{};
        undeclare_decomp(b_ref);
        b_ref.refuse.insert("ar_rmsnorm");
        RadBuildCtx ctx = make_ctx(0, 2, 128, 0);
        ctx.max_seqs = 4;
        assert(bailing_ktq::declare(&b_ref, m, &ctx) == RAD_OK);
        auto dc4 = rad_fake::kit(b_ref, { 4 }, {});
        auto v = rad_fake::run_passes(b_ref, bailing_ktq::step, { dc4.get() }, 0, 2);
        CHECK_PASSES(b_ref, v);
        assert(count_issued(b_ref, v[0].get(), "prefetch") == 40);
        for (size_t i = 0; i < v[0]->issues.size(); ++i) {
            const auto* o = b_ref.op_of(v[0]->issues[i].op);
            if (!o || o->op != "prefetch") continue;
            assert(i + 1 < v[0]->issues.size());
            const auto* nx = b_ref.op_of(v[0]->issues[i + 1].op);
            assert(nx && nx->op == "all_reduce");
            assert(!v[0]->issues[i].opd.empty());
            const auto h = v[0]->issues[i].opd[0].handle;
            assert(h > 0 && h <= b_ref.weights.size());
            assert(b_ref.weights[h - 1].name.find(".record") == std::string::npos);
        }

        auto has_pf_weight = [&](const std::string& wname) {
            for (const auto& is : v[0]->issues) {
                const auto* o = b_ref.op_of(is.op);
                if (!o || o->op != "prefetch" || is.opd.empty()) continue;
                const auto h = is.opd[0].handle;
                if (h > 0 && h <= b_ref.weights.size() && b_ref.weights[h - 1].name == wname)
                    return true;
            }
            return false;
        };
        assert(!has_pf_weight("blk.0.attn_output.weight.record"));
        assert(!has_pf_weight("blk.0.ffn_gate_up.weight.record"));
        assert(!has_pf_weight("blk.1.attn_qkv.weight.record"));
        assert(has_pf_weight("blk.2.ffn_gate_up_shexp.weight"));
        assert(has_pf_weight("blk.5.ffn_gate_up_shexp.weight"));
        assert(!has_pf_weight("blk.5.attn_q.weight.record"));
        assert(!has_pf_weight("output.weight.record"));
    }
    {
        RadBuilder b_lossy{};
        undeclare_decomp(b_lossy);
        RadBuildCtx ctx = make_ctx(0, 2, 128, 0);
        ctx.max_seqs = 32;
        ctx.tp_wire_lossy = 1;
        ctx.tp_wire_min_bytes = 128 * 1024;
        assert(bailing_ktq::declare(&b_lossy, m, &ctx) == RAD_OK);
        auto dc25 = rad_fake::kit(b_lossy, { 25 }, {});
        auto dc26 = rad_fake::kit(b_lossy, { 26 }, {});
        auto v = rad_fake::run_passes(b_lossy, bailing_ktq::step, { dc25.get(), dc26.get() }, 0, 2);
        CHECK_PASSES(b_lossy, v);
        assert(count_issued(b_lossy, v[0].get(), "prefetch") == 0);
        assert(count_issued(b_lossy, v[1].get(), "prefetch") == 40);
    }
    {
        /* TP4 all-KTQ (including KTQ shared expert gate_up): 0 prefetches declared or issued. */
        MetaBuild mb_q;
        RadModelMeta* m_q = mb_q.finish(6, false, false);
        for (size_t i = 0; i < mb_q.keys.size(); ++i)
            if (mb_q.keys[i] == "q_lora_rank") mb_q.vals[i] = "256";
        mb_q.vp.clear();
        for (size_t i = 0; i < mb_q.vals.size(); ++i) mb_q.vp.push_back(mb_q.vals[i].c_str());
        m_q->kv_val = mb_q.vp.data();

        V3_ALL.clear();
        V3_ALL_NAMES.clear();
        V3_ALL_NAMES.reserve(64);
        V3_ALL.reserve(64);
        const int64_t E = 2560, W = 4096, QW = 6144, FF = 6144, V = 157184;
        auto add = [&](const char* fmt, int l, int64_t rows, int64_t cols, int stacked, int r16 = 0) {
            char nm[96];
            std::snprintf(nm, sizeof nm, fmt, l);
            V3_ALL_NAMES.push_back(nm);
            V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 64, KTQI_CB_MAD, stacked, rows, cols, r16 });
        };
        for (int l = 0; l < 6; ++l) {
            if (l == 5) {
                add("blk.%d.attn_q_a.weight", l, 256, E, 0);
                add("blk.%d.attn_q_b.weight", l, QW, 256, 0);
                add("blk.%d.attn_output.weight", l, E, W, 0);
            } else {
                add("blk.%d.attn_qkvfg.weight", l, 5 * W, E, 0);
                add("blk.%d.attn_output.weight", l, E, W, 0);
            }
            if (l < 2) {
                add("blk.%d.ffn_gate_up.weight", l, 2 * FF, E, 1);
                add("blk.%d.ffn_down.weight", l, E, FF, 0);
            } else {
                add("blk.%d.ffn_gate_up_shexp.weight", l, 1536, E, 1);
            }
        }
        V3_ALL_NAMES.push_back("output.weight");
        V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 96, KTQI_CB_MAD, 0, V, E, 1 });
        V3_WEIGHTS = V3_ALL.data();
        N_V3 = (int)V3_ALL.size();

        RadBuilder b4{};
        undeclare_decomp(b4);
        RadBuildCtx ctx4 = make_ctx(0, 4, 128, 0);
        ctx4.max_seqs = 4;
        assert(bailing_ktq::declare(&b4, m_q, &ctx4) == RAD_OK);
        assert(rad_fake::count_op(b4, "prefetch") == 0);
        auto dc4 = rad_fake::kit(b4, { 4 }, {});
        auto v4 = rad_fake::run_passes(b4, bailing_ktq::step, { dc4.get() }, 0, 4);
        CHECK_PASSES(b4, v4);
        assert(count_issued(b4, v4[0].get(), "prefetch") == 0);
        reg_ling_ktqi(42, true, true);
    }
}

void test_draft_coupling() {
    EXPERTS_PLAIN = 0;
    HAS_VIT_WEIGHTS = 0;
    HAS_LINEAR_PROJ_WEIGHTS = 0;
    FORCE_BETA_KTQI = 0;
    FORCE_TOK_KTQI = 0;
    MetaBuild mb;
    RadModelMeta* m = mb.finish(42, true, false);
    reg_ling_ktqi(42, true, true);

    auto count_issued = [](const RadBuilder& b, const RadCtx* c, const char* name) {
        int n = 0;
        for (const auto& is : c->issues)
            if (const auto* o = b.op_of(is.op); o && o->op == name) ++n;
        return n;
    };

    /* 1. Uncoupled baseline: proposal == 0, proposal_pitch == 1, no couple buffers/ops. */
    {
        RadBuilder bu{};
        undeclare_decomp(bu);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 3);
        ctx.max_seqs = 2;
        assert(bailing_ktq::declare(&bu, m, &ctx) == RAD_OK);
        assert(bu.drafter_name == "mtp");
        assert(bu.drafter.proposal == 0);
        assert(bu.drafter.proposal_pitch == 1);
        assert(rad_fake::find_b(bu, "mtp_couple_draws") == nullptr);
        assert(rad_fake::find_b(bu, "mtp_couple_state") == nullptr);
        assert(rad_fake::count_op(bu, "mtp_couple_propose") == 0);
    }

    /* 2. TP1 coupled MTP (depth 3): draws, state, row_topk f32 R=8, mtp_couple_propose rounds 1..3,
     * hidden liveness, history+rounds passes, and n_draft_out == 0 early exit. */
    {
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 3);
        ctx.max_seqs = 2;
        ctx.draft_coupling = 1;
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
        assert(b.asked_undeclared.empty());
        assert(b.drafter_name == "mtp");
        assert(b.drafter.kind == RAD_DRAFT_SERIAL);
        assert(b.drafter.depth == 3);
        assert(b.drafter.proposal_pitch == 8);

        const RecBuf* bdidx = rad_fake::find_b(b, "mtp.didx");
        const RecBuf* bdval = rad_fake::find_b(b, "mtp.dval");
        const RecBuf* bdraws = rad_fake::find_b(b, "mtp_couple_draws");
        const RecBuf* bstate = rad_fake::find_b(b, "mtp_couple_state");
        const RecBuf* bhidden = rad_fake::find_b(b, "mtp.hidden");
        assert(bdidx && bdidx->d.dtype == RAD_I32 && bdidx->d.shape[0] == 2 && bdidx->d.shape[1] == 8);
        assert(bdval && bdval->d.dtype == RAD_F32 && bdval->d.shape[0] == 2 && bdval->d.shape[1] == 8);
        assert(bdraws && bdraws->d.dtype == RAD_U32 && bdraws->d.kind == RAD_BUF_PERSIST &&
               bdraws->d.shape[0] == 2 && bdraws->d.shape[1] == RAD_MTP_COUPLE_DRAW_WORDS);
        assert(bstate && bstate->d.dtype == RAD_U32 && bstate->d.kind == RAD_BUF_PERSIST &&
               bstate->d.shape[0] == 3 && bstate->d.shape[1] == 2 &&
               bstate->d.shape[2] == RAD_MTP_COUPLE_STATE_WORDS);
        assert(b.drafter.proposal != 0 && b.bufs[b.drafter.proposal - 1].name == "mtp.didx");
        assert(rad_fake::find_b(b, "mtp.dpairs") == nullptr);
        assert(rad_fake::find_b(b, "mtp.dgath") == nullptr);

        const RecOp* topk = rad_fake::find_op(b, "row_topk");
        assert(topk && rad_fake::pint(topk, "N") == 157184 && rad_fake::pint(topk, "R") == 8 &&
               rad_fake::pstr(topk, "dtype") == "f32" && rad_fake::param(topk, "vocab_off") == nullptr);
        assert(rad_fake::count_op(b, "row_topk_merge") == 0);
        assert(rad_fake::count_op(b, "mtp_couple_propose") == 3);
        for (int rd = 1; rd <= 3; ++rd) {
            const RecOp* cp = rad_fake::find_op(b, "mtp_couple_propose", rd - 1);
            assert(cp && rad_fake::pint(cp, "round") == rd &&
                   rad_fake::pint(cp, "max_rounds") == 3 &&
                   rad_fake::pint(cp, "n_vocab") == 157184);
        }
        const RecOp* cp_last = rad_fake::find_op(b, "mtp_couple_propose", 2);
        rad_buf h_hidden = (rad_buf)(bhidden - b.bufs.data() + 1);
        assert(rad_fake::in(cp_last->reads, h_hidden));

        int32_t sids[2] = { 0, 1 };
        auto dc = rad_fake::kit(b, { 1, 1 }, {});
        dc->b.seq_ids = sids;
        auto his = rad_fake::history_pass(b, *dc);
        his->b.seq_ids = sids;
        auto his0 = rad_fake::history_pass(b, *dc);
        his0->b.seq_ids = sids;
        his0->b.n_draft_out = 0;
        auto r2 = rad_fake::round_pass(b, 2, 2);
        r2->b.seq_ids = sids;
        auto r3 = rad_fake::round_pass(b, 2, 3);
        r3->b.seq_ids = sids;
        auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                      { dc.get(), his.get(), his0.get(), r2.get(), r3.get() },
                                      0, 1);
        CHECK_PASSES(b, v);
        assert(count_issued(b, v[1].get(), "row_topk") == 1);
        assert(count_issued(b, v[1].get(), "mtp_couple_propose") == 1);
        assert(count_issued(b, v[2].get(), "row_topk") == 0);
        assert(count_issued(b, v[2].get(), "mtp_couple_propose") == 0);
        assert(count_issued(b, v[3].get(), "row_topk") == 1);
        assert(count_issued(b, v[3].get(), "mtp_couple_propose") == 1);
        assert(count_issued(b, v[4].get(), "row_topk") == 1);
        assert(count_issued(b, v[4].get(), "mtp_couple_propose") == 1);
        const auto* c_his = rad_fake::issue_of(b, *v[1], "mtp_couple_propose");
        const auto* c_r2  = rad_fake::issue_of(b, *v[3], "mtp_couple_propose");
        const auto* c_r3  = rad_fake::issue_of(b, *v[4], "mtp_couple_propose");
        assert(rad_fake::pint(b.op_of(c_his->op), "round") == 1);
        assert(rad_fake::pint(b.op_of(c_r2->op), "round") == 2);
        assert(rad_fake::pint(b.op_of(c_r3->op), "round") == 3);

        /* draft_pass bounds guard: round 4 (> max_spec), round 1, and direct step_head round 0. */
        auto r4 = rad_fake::round_pass(b, 2, 4);
        auto v_bad4 = rad_fake::run_passes(b, bailing_ktq::step, { r4.get() }, 0, 1);
        assert(!v_bad4[0]->step_fail.empty());
        auto r1 = rad_fake::round_pass(b, 2, 1);
        auto v_bad1 = rad_fake::run_passes(b, bailing_ktq::step, { r1.get() }, 0, 1);
        assert(!v_bad1[0]->step_fail.empty());

        RadCtx c0{};
        c0.b = &b;
        c0.batch = &dc->b; /* draft_pass == 0 */
        bailing_ktq::g_model[0].mtp.step_head(&c0, &dc->b, bailing_ktq::g_model[0].b_h, true);
        assert(!c0.step_fail.empty());
    }

    /* 3. TP2 replicated R16 head: no dpairs/dgath/row_topk_merge, runs cleanly on both ranks. */
    {
        for (int rank : { 0, 1 }) {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(rank, 2, 128, 3);
            ctx.max_seqs = 2;
            ctx.draft_coupling = 1;
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
            assert(rad_fake::find_b(b, "mtp.dpairs") == nullptr);
            assert(rad_fake::count_op(b, "row_topk_merge") == 0);
            const RecOp* topk = rad_fake::find_op(b, "row_topk");
            assert(topk && rad_fake::pint(topk, "N") == 157184 &&
                   rad_fake::param(topk, "vocab_off") == nullptr);

            int32_t sids[2] = { 0, 1 };
            auto dc = rad_fake::kit(b, { 1, 1 }, {});
            dc->b.seq_ids = sids;
            auto his = rad_fake::history_pass(b, *dc);
            his->b.seq_ids = sids;
            auto r2 = rad_fake::round_pass(b, 2, 2);
            r2->b.seq_ids = sids;
            auto r3 = rad_fake::round_pass(b, 2, 3);
            r3->b.seq_ids = sids;
            auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                          { dc.get(), his.get(), r2.get(), r3.get() }, rank, 2);
            CHECK_PASSES(b, v);
            assert(count_issued(b, v[1].get(), "mtp_couple_propose") == 1);
            assert(count_issued(b, v[2].get(), "mtp_couple_propose") == 1);
            assert(count_issued(b, v[3].get(), "mtp_couple_propose") == 1);
        }
    }

    /* 4. TP2 vocab-sharded head (both KTQ r16=0 and BF16 lm_head): row_topk with vocab_off,
     * dpairs, dgath, all_gather, row_topk_merge, mtp_couple_propose. */
    for (int bf16_head : { 0, 1 }) {
        reg_ling_ktqi(42, true, !bf16_head);
        if (!bf16_head) {
            V3_ALL.back().r16 = 0;
        }
        for (int rank : { 0, 1 }) {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(rank, 2, 128, 3);
            ctx.max_seqs = 2;
            ctx.draft_coupling = 1;
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);

            const RecBuf* bdp = rad_fake::find_b(b, "mtp.dpairs");
            const RecBuf* bdg = rad_fake::find_b(b, "mtp.dgath");
            assert(bdp && bdp->d.dtype == RAD_F32 && bdp->d.shape[0] == 2 &&
                   bdp->d.shape[1] == 8 && bdp->d.shape[2] == 2);
            assert(bdg && bdg->d.dtype == RAD_F32 && bdg->d.shape[0] == 2 &&
                   bdg->d.shape[1] == 16 && bdg->d.shape[2] == 2);

            const RecOp* topk = rad_fake::find_op(b, "row_topk");
            assert(topk && rad_fake::pint(topk, "N") == 78592 &&
                   rad_fake::pint(topk, "R") == 8 &&
                   rad_fake::pint(topk, "vocab_off") == (long long)rank * 78592 &&
                   rad_fake::pstr(topk, "dtype") == "f32");
            const RecOp* merge = rad_fake::find_op(b, "row_topk_merge");
            assert(merge && rad_fake::pint(merge, "R") == 8 &&
                   rad_fake::pint(merge, "world_size") == 2 &&
                   rad_fake::pstr(merge, "dtype") == "f32");
            const RecOp* dgather = b.op_of(bailing_ktq::g_model[rank].mtp.op_dgather);
            assert(dgather && dgather->op == "all_gather");
            const RecParam* dg_num = rad_fake::param(dgather, "numel");
            assert(dg_num && dg_num->kind == RAD_P_RANGE &&
                   dg_num->ival == 16 && dg_num->ihi == 32);

            int32_t sids[2] = { 0, 1 };
            auto dc = rad_fake::kit(b, { 1, 1 }, {});
            dc->b.seq_ids = sids;
            auto his = rad_fake::history_pass(b, *dc);
            his->b.seq_ids = sids;
            auto r2 = rad_fake::round_pass(b, 2, 2);
            r2->b.seq_ids = sids;
            auto r3 = rad_fake::round_pass(b, 2, 3);
            r3->b.seq_ids = sids;
            /* Also test L = 1 < max_seqs (2): all_gather numel must match L * kCoupleR * 2 = 16. */
            auto dc1 = rad_fake::kit(b, { 1 }, {});
            dc1->b.seq_ids = sids;
            auto his1 = rad_fake::history_pass(b, *dc1);
            his1->b.seq_ids = sids;
            auto r2_1 = rad_fake::round_pass(b, 1, 2);
            r2_1->b.seq_ids = sids;
            auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                          { dc.get(), his.get(), r2.get(), r3.get(),
                                            dc1.get(), his1.get(), r2_1.get() }, rank, 2);
            CHECK_PASSES(b, v);
            for (int pi : { 1, 2, 3 }) {
                assert(count_issued(b, v[(size_t)pi].get(), "row_topk") == 1);
                assert(count_issued(b, v[(size_t)pi].get(), "row_topk_merge") == 1);
                assert(count_issued(b, v[(size_t)pi].get(), "mtp_couple_propose") == 1);
                /* 40 MoE router all_gather only when T >= 128; decode/draft has only MTP all_gather. */
                assert(count_issued(b, v[(size_t)pi].get(), "all_gather") == 1);
                const auto* ag = rad_fake::issue_of(b, *v[(size_t)pi], "all_gather");
                assert(ag && ag->n == 32 && ag->opd.size() == 2 && ag->opd[0].rows == 2);
            }
            for (int pi : { 5, 6 }) {
                assert(count_issued(b, v[(size_t)pi].get(), "all_gather") == 1);
                const auto* ag = rad_fake::issue_of(b, *v[(size_t)pi], "all_gather");
                assert(ag && ag->n == 16 && ag->opd.size() == 2 && ag->opd[0].rows == 1);
            }
        }
    }

    /* 5. Refusals: max_spec > RAD_MTP_COUPLE_MAX_ROUNDS, missing ops. */
    {
        reg_ling_ktqi(42, true, true);
        V3_ALL.back().r16 = 0;

        RadBuilder b_max{};
        undeclare_decomp(b_max);
        RadBuildCtx c_max = make_ctx(0, 1, 128, RAD_MTP_COUPLE_MAX_ROUNDS + 1);
        c_max.draft_coupling = 1;
        assert(rad_fake::stderr_of_rc([&] {
            return bailing_ktq::declare(&b_max, m, &c_max);
        }) == RAD_E_UNSUPPORTED);

        for (const char* missing : { "mtp_couple_propose", "row_topk" }) {
            RadBuilder bm{};
            undeclare_decomp(bm);
            bm.undeclared.insert(missing);
            RadBuildCtx cm = make_ctx(0, 1, 128, 3);
            cm.draft_coupling = 1;
            assert(rad_fake::stderr_of_rc([&] {
                return bailing_ktq::declare(&bm, m, &cm);
            }) == RAD_E_UNSUPPORTED);
        }

        {
            RadBuilder bm{};
            undeclare_decomp(bm);
            bm.undeclared.insert("row_topk_merge");
            RadBuildCtx cm = make_ctx(0, 2, 128, 3);
            cm.draft_coupling = 1;
            assert(rad_fake::stderr_of_rc([&] {
                return bailing_ktq::declare(&bm, m, &cm);
            }) == RAD_E_UNSUPPORTED);
        }
        {
            /* When all_gather is undeclared on TP2, declare fails in GlmRouter; verify
             * BailingMtpKtq::declare_head directly refuses missing all_gather with
             * RAD_E_UNSUPPORTED as well. */
            RadBuilder bm{};
            undeclare_decomp(bm);
            RadBuildCtx cm = make_ctx(0, 2, 128, 3);
            assert(bailing_ktq::declare(&bm, m, &cm) == RAD_OK);
            bm.undeclared.insert("all_gather");
            auto mtp = bailing_ktq::g_model[0].mtp;
            mtp.w.coupled = true;
            rad::arch::Names nm("test");
            assert(rad_fake::stderr_of_rc([&] {
                return mtp.declare_head(&bm, nm, bailing_ktq::g_model[0].b_h);
            }) == RAD_E_UNSUPPORTED);
        }
    }
    reg_ling_ktqi(42, true, true);
}

void test_m5_hardening_and_ling32() {
    EXPERTS_PLAIN = 0;
    HAS_VIT_WEIGHTS = 0;
    HAS_LINEAR_PROJ_WEIGHTS = 0;
    FORCE_BETA_KTQI = 0;
    FORCE_TOK_KTQI = 0;
    FORCE_TOK_TQ = 0;

    auto count_issued = [](const RadBuilder& b, const RadCtx* c, const char* name) {
        int n = 0;
        for (const auto& is : c->issues)
            if (const auto* o = b.op_of(is.op); o && o->op == name) ++n;
        return n;
    };

    /* 1. Negative / out-of-range slot refusal (shape_probe still succeeds). */
    {
        MetaBuild mb;
        RadModelMeta* m = mb.finish(42, false, false);
        reg_ling_ktqi(42, false, true);
        for (int bad_slot : { -1, -4, (int)rad::arch::MAX_SLOTS }) {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
            ctx.slot_base = bad_slot;
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_E_INVAL);
        }
        RadBuilder bp{};
        undeclare_decomp(bp);
        RadBuildCtx pctx = make_ctx(0, 1, 128, 0);
        pctx.slot_base = -1;
        pctx.shape_probe = 1;
        assert(bailing_ktq::declare(&bp, m, &pctx) == RAD_OK);
    }

    /* 2. VL + MTP combined (Ling-3.2-air geometry) across TP1, TP2, TP4. */
    HAS_VIT_WEIGHTS = 1;
    HAS_LINEAR_PROJ_WEIGHTS = 1;
    reg_ling_ktqi(42, true, true);
    {
        MetaBuild mb;
        RadModelMeta* m = mb.finish(42, true, true, 4096, /*disable_merger_proj=*/true,
                                    /*omit_vl_defaults=*/true);
        RadArchProbe pr{};
        assert(bailing_ktq::probe(m, &pr) == RAD_OK);
        assert(pr.draft_depth == 3 && pr.enc_merge == 4);

        for (int world : { 1, 2, 4 }) {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(0, world, 128, 3, 256);
            ctx.max_seqs = 2;
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
            assert(b.encoder_name == "vision");
            assert(b.drafter_name == "mtp");

            auto enc_img = make_enc_pass(RAD_MM_IMAGE, 64, 1536);
            auto enc_vid = make_enc_pass(RAD_MM_VIDEO, 64, 1536);
            auto enc_aud = make_enc_pass(RAD_MM_AUDIO, 64, 1536);
            std::vector<std::unique_ptr<RadCtx>> ve;
            for (auto* ek : { enc_img.get(), enc_vid.get() }) {
                auto c = std::make_unique<RadCtx>();
                c->b = &b;
                c->batch = &ek->b;
                c->world = world;
                bailing_ktq::step(c.get(), &ek->b);
                ve.push_back(std::move(c));
            }
            assert(rad_fake::steps_ok(ve) &&
                   rad_fake::report_lint(rad_fake::lint_step(b, rad_fake::view(ve))) == 0);

            RadCtx c_aud{};
            c_aud.b = &b;
            c_aud.batch = &enc_aud->b;
            bailing_ktq::step(&c_aud, &enc_aud->b);
            assert(!c_aud.step_fail.empty());

            auto pf = rad_fake::kit(b, {}, { 32 }, 32);
            std::vector<uint16_t> mm_embd((size_t)(16 * 2560), 0);
            std::vector<int32_t> mm_rows(16);
            for (int i = 0; i < 16; ++i) mm_rows[(size_t)i] = 4 + i;
            pf->b.n_mm_rows = 16;
            pf->b.mm_embd = mm_embd.data();
            pf->b.mm_rows = mm_rows.data();
            auto his = rad_fake::history_pass(b, *pf);
            his->b.n_mm_rows = 16;
            his->b.mm_embd = mm_embd.data();
            his->b.mm_rows = mm_rows.data();
            auto r2 = rad_fake::round_pass(b, 1, 2);
            auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                          { pf.get(), his.get(), r2.get() }, 0, world);
            CHECK_PASSES(b, v);
            /* Both trunk and MTP history scatter_rows must execute cleanly. */
            assert(count_issued(b, v[0].get(), "scatter_rows") == 1);
            assert(count_issued(b, v[1].get(), "scatter_rows") == 1);
        }
    }
    HAS_VIT_WEIGHTS = 0;
    HAS_LINEAR_PROJ_WEIGHTS = 0;

    /* 3. BF16 trunk + KTQ experts (with MTP, TP1/TP2, and max_out_rows > max_tok). */
    {
        V3_WEIGHTS = nullptr;
        N_V3 = 0;
        MetaBuild mb;
        RadModelMeta* m = mb.finish(42, true, false);
        for (int world : { 1, 2 }) {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(0, world, 64, 3);
            ctx.max_out_rows = 256;
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
            assert(rad_fake::count_op(b, "ktqi_dense") == 0);
            assert(rad_fake::count_op(b, "moe_ktq_gate_up") == 41);
            assert(rad_fake::count_op(b, "moe_ktq_down") == 41);
            assert(rad_fake::count_op(b, "logits_gemm") == 2);
            auto dc = rad_fake::kit(b, { 1 }, {});
            auto his = rad_fake::history_pass(b, *dc);
            auto r2 = rad_fake::round_pass(b, 1, 2);
            auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                          { dc.get(), his.get(), r2.get() }, 0, world);
            CHECK_PASSES(b, v);
        }
    }

    /* 4. max_out_rows > max_tok (KL mode) without MTP, with MTP, and with coupled MTP. */
    reg_ling_ktqi(42, true, true);
    {
        MetaBuild mb;
        RadModelMeta* m_no = mb.finish(42, false, false);
        RadBuilder b_no{};
        undeclare_decomp(b_no);
        RadBuildCtx c_no = make_ctx(0, 1, 64, 0);
        c_no.max_out_rows = 256;
        assert(bailing_ktq::declare(&b_no, m_no, &c_no) == RAD_OK);
        auto pf = rad_fake::kit(b_no, {}, { 64 }, 64);
        auto v_no = rad_fake::run_passes(b_no, bailing_ktq::step, { pf.get() }, 0, 1);
        CHECK_PASSES(b_no, v_no);

        MetaBuild mb_mtp;
        RadModelMeta* m_mtp = mb_mtp.finish(42, true, false);
        for (int coupled : { 0, 1 }) {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(0, 2, 64, 3);
            ctx.max_out_rows = 256;
            ctx.max_seqs = 2;
            ctx.draft_coupling = coupled;
            assert(bailing_ktq::declare(&b, m_mtp, &ctx) == RAD_OK);
            const auto& mtp = bailing_ktq::g_model[0].mtp;
            for (rad_op h : { mtp.op_prev, mtp.op_select, mtp.op_back, mtp.op_head }) {
                const RecOp* o = b.op_of(h);
                assert(o != nullptr);
                const RecParam* mp = rad_fake::param(o, "M");
                assert(mp && mp->ihi == 64);
            }
            int32_t sids[2] = { 0, 1 };
            auto dc = rad_fake::kit(b, { 1, 1 }, {});
            dc->b.seq_ids = sids;
            auto his = rad_fake::history_pass(b, *dc);
            his->b.seq_ids = sids;
            auto r2 = rad_fake::round_pass(b, 2, 2);
            r2->b.seq_ids = sids;
            auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                          { dc.get(), his.get(), r2.get() }, 0, 2);
            CHECK_PASSES(b, v);
        }
        /* Serving geometry (max_tok > max_logit_rows): mtp.op_prev must cover max_tok so
         * prefill history passes with n_out > max_logit_rows stay within its declared M band. */
        {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(0, 2, 256, 3);
            ctx.max_seqs = 2; /* max_logit_rows = 2 * (3 + 1) = 8 < max_tok = 256 */
            assert(bailing_ktq::declare(&b, m_mtp, &ctx) == RAD_OK);
            const auto& mtp = bailing_ktq::g_model[0].mtp;
            const RecOp* op_p = b.op_of(mtp.op_prev);
            assert(op_p != nullptr);
            const RecParam* mp_p = rad_fake::param(op_p, "M");
            assert(mp_p && mp_p->ihi == 256);
            for (rad_op h : { mtp.op_select, mtp.op_back, mtp.op_head }) {
                const RecOp* o = b.op_of(h);
                assert(o != nullptr);
                const RecParam* mp = rad_fake::param(o, "M");
                assert(mp && mp->ihi == 8);
            }
        }
    }

    /* 5. embed_tq: vision TP>1 refusal, MTP refusal, text-only pass, and BailingMtpKtq media guard. */
    {
        FORCE_TOK_TQ = 1;
        HAS_VIT_WEIGHTS = 1;
        HAS_LINEAR_PROJ_WEIGHTS = 1;
        MetaBuild mb_vl;
        RadModelMeta* m_vl = mb_vl.finish(42, false, true, 4096, true, true);
        RadBuilder b_vl{};
        undeclare_decomp(b_vl);
        RadBuildCtx c_vl = make_ctx(0, 2, 128, 0, 256);
        assert(rad_fake::stderr_of_rc([&] {
            return bailing_ktq::declare(&b_vl, m_vl, &c_vl);
        }) == RAD_E_UNSUPPORTED);
        HAS_VIT_WEIGHTS = 0;
        HAS_LINEAR_PROJ_WEIGHTS = 0;

        MetaBuild mb_mtp;
        RadModelMeta* m_mtp = mb_mtp.finish(42, true, false);
        RadBuilder b_mtp{};
        undeclare_decomp(b_mtp);
        RadBuildCtx c_mtp = make_ctx(0, 1, 128, 3);
        assert(rad_fake::stderr_of_rc([&] {
            return bailing_ktq::declare(&b_mtp, m_mtp, &c_mtp);
        }) == RAD_E_UNSUPPORTED);

        MetaBuild mb_txt;
        RadModelMeta* m_txt = mb_txt.finish(42, false, false);
        for (int world : { 1, 2 }) {
            RadBuilder b_txt{};
            undeclare_decomp(b_txt);
            RadBuildCtx c_txt = make_ctx(0, world, 128, 0);
            assert(bailing_ktq::declare(&b_txt, m_txt, &c_txt) == RAD_OK);
            auto dc = rad_fake::kit(b_txt, { 1 }, {});
            auto v = rad_fake::run_passes(b_txt, bailing_ktq::step, { dc.get() }, 0, world);
            CHECK_PASSES(b_txt, v);
            assert(count_issued(b_txt, v[0].get(), "embed_tq") == 1);
        }
        FORCE_TOK_TQ = 0;

        /* Direct BailingMtpKtq::declare_inputs defense-in-depth refusal. */
        RadBuilder bm{};
        undeclare_decomp(bm);
        RadBuildCtx cm = make_ctx(0, 2, 128, 3);
        assert(bailing_ktq::declare(&bm, m_mtp, &cm) == RAD_OK);
        bailing_ktq::BailingMtpKtq mtp = bailing_ktq::g_model[0].mtp;
        mtp.w.tok_m = 64;
        rad::arch::Names nm("test");
        assert(mtp.declare_inputs(&bm, nm, mtp.g, mtp.w, /*media=*/true) == RAD_E_UNSUPPORTED);
    }

    /* 6. Stacked KDA refusal in Mode::Fg and Mode::Unfused, plus Mode::Unfused with a8g128 AQ. */
    {
        MetaBuild mb;
        RadModelMeta* m = mb.finish(42, false, false);
        auto set_kda_stacked = [&](bool fg_mode, const char* bad_stem) {
            reg_ling_ktqi(42, false, true);
            for (auto& w : V3_ALL) {
                if (std::strstr(w.name, "blk.0.") && std::strstr(w.name, bad_stem))
                    w.stacked = 1;
            }
            if (fg_mode) {
                V3_ALL_NAMES.push_back("blk.0.attn_fg.weight");
                V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 64, KTQI_CB_MAD, 1, 2 * 4096,
                                   2560, 0 });
            }
            V3_WEIGHTS = V3_ALL.data();
            N_V3 = (int)V3_ALL.size();
        };

        set_kda_stacked(true, "attn_qkv.weight");
        {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_E_FORMAT);
        }
        for (const char* bad : { "attn_qkv.weight", "attn_forget.weight", "attn_gate.weight" }) {
            set_kda_stacked(false, bad);
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_E_FORMAT);
        }

        /* Mode::Unfused with a8g128 AQ: 3 planes at KDA (0, 1, 2) via KtqAq::plane_of. */
        reg_ling_ktqi(42, false, true);
        MetaBuild mb_aq;
        RadModelMeta* m_aq = mb_aq.finish(42, false, false);
        for (int l = 0; l < 42; ++l) {
            char k[128];
            if ((l + 1) % 6 == 0) {
                std::snprintf(k, sizeof k, "ktq.act.blk.%d.attn_q.weight", l);
                mb_aq.kv(k, "a8g128");
            } else {
                for (const char* sfx : { "attn_qkv", "attn_forget", "attn_gate" }) {
                    std::snprintf(k, sizeof k, "ktq.act.blk.%d.%s.weight", l, sfx);
                    mb_aq.kv(k, "a8g128");
                }
            }
        }
        mb_aq.kp.clear();
        mb_aq.vp.clear();
        for (size_t i = 0; i < mb_aq.keys.size(); ++i) {
            mb_aq.kp.push_back(mb_aq.keys[i].c_str());
            mb_aq.vp.push_back(mb_aq.vals[i].c_str());
        }
        m_aq->n_kv = (int)mb_aq.keys.size();
        m_aq->kv_key = mb_aq.kp.data();
        m_aq->kv_val = mb_aq.vp.data();
        {
            setenv("RADIANCE_KTQ_PREFILL", "off", 1);
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(0, 2, 512, 0);
            assert(bailing_ktq::declare(&b, m_aq, &ctx) == RAD_OK);
            unsetenv("RADIANCE_KTQ_PREFILL");
            auto pf = rad_fake::kit(b, {}, { 512 }, 512);
            auto v = rad_fake::run_passes(b, bailing_ktq::step, { pf.get() }, 0, 2);
            CHECK_PASSES(b, v);
            assert(count_issued(b, v[0].get(), "ktqi_actq") == 42);
        }
    }

    /* 7. Decompressed MLA prefill fallback when hist > max_hist, and coupled step_head guards. */
    {
        MetaBuild mb;
        RadModelMeta* m = mb.finish(42, true, false);
        reg_ling_ktqi(42, true, true);

        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 3);
        ctx.max_ctx = 8192;
        ctx.max_seqs = 2;
        ctx.draft_coupling = 1;
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);

        auto pf_over = rad_fake::kit(b, {}, { 64 }, 9000);
        pf_over->table.resize(600, 0);
        for (int i = 0; i < 600; ++i) pf_over->table[(size_t)i] = i;
        for (auto& gb : pf_over->kv) {
            gb.block_table = pf_over->table.data();
            gb.block_table_pitch = 600;
            gb.max_blocks = 600;
        }
        auto v_over = rad_fake::run_passes(b, bailing_ktq::step, { pf_over.get() }, 0, 1);
        CHECK_PASSES(b, v_over);
        assert(count_issued(b, v_over[0].get(), "mla_q_pack") == 0);
        assert(count_issued(b, v_over[0].get(), "mla_attn_paged") == 7);

        /* step_head rejects nullptr seq_ids and L > max_seqs when coupled. */
        auto r2 = rad_fake::round_pass(b, 2, 2);
        r2->b.seq_ids = nullptr;
        auto v_null = rad_fake::run_passes(b, bailing_ktq::step, { r2.get() }, 0, 1);
        assert(!v_null[0]->step_fail.empty());

        int32_t sids[4] = { 0, 1, 2, 3 };
        auto r2_big = rad_fake::round_pass(b, 3, 2);
        r2_big->b.seq_ids = sids;
        auto v_big = rad_fake::run_passes(b, bailing_ktq::step, { r2_big.get() }, 0, 1);
        assert(!v_big[0]->step_fail.empty());
    }
    reg_ling_ktqi(42, true, true);
}

void test_prefill_hardening() {
    EXPERTS_PLAIN = 0;
    HAS_VIT_WEIGHTS = 0;
    HAS_LINEAR_PROJ_WEIGHTS = 0;
    FORCE_BETA_KTQI = 0;
    FORCE_TOK_KTQI = 0;
    FORCE_TOK_TQ = 0;

    auto count_issued = [](const RadBuilder& b, const RadCtx* c, const char* name) {
        int n = 0;
        for (const auto& is : c->issues)
            if (const auto* o = b.op_of(is.op); o && o->op == name) ++n;
        return n;
    };

    /* (a)+(b)+(d) TP2 with a8g128 on all trunk dense projections (attention + L0..L1 dense MLP):
     * verify int8_verify == 1 on every ktqi_dense op, L0..L1 dense ar_rmsnorm wiring, bounded
     * MoeQKTQ ar_out_min_rows / ar_out_max_rows, and zero missing/double all_reduce across
     * T = 1, 4, 16, 17, 32, 64, 512 (both ranks, plus aq_xb_off pin). */
    {
        reg_ling_ktqi(42, false, true);
        MetaBuild mb;
        RadModelMeta* m = mb.finish(42, false, false);
        for (int l = 0; l < 42; ++l) {
            char k[128];
            if ((l + 1) % 6 == 0) {
                std::snprintf(k, sizeof k, "ktq.act.blk.%d.attn_q.weight", l);
                mb.kv(k, "a8g128");
            } else {
                for (const char* sfx : { "attn_qkv", "attn_forget", "attn_gate" }) {
                    std::snprintf(k, sizeof k, "ktq.act.blk.%d.%s.weight", l, sfx);
                    mb.kv(k, "a8g128");
                }
            }
            std::snprintf(k, sizeof k, "ktq.act.blk.%d.attn_output.weight", l);
            mb.kv(k, "a8g128");
            if (l < 2) {
                std::snprintf(k, sizeof k, "ktq.act.blk.%d.ffn_gate_up.weight", l);
                mb.kv(k, "a8g128");
                std::snprintf(k, sizeof k, "ktq.act.blk.%d.ffn_down.weight", l);
                mb.kv(k, "a8g128");
            }
        }
        mb.kp.clear();
        mb.vp.clear();
        for (size_t i = 0; i < mb.keys.size(); ++i) {
            mb.kp.push_back(mb.keys[i].c_str());
            mb.vp.push_back(mb.vals[i].c_str());
        }
        m->n_kv = (int)mb.keys.size();
        m->kv_key = mb.kp.data();
        m->kv_val = mb.vp.data();

        for (int rank : { 0, 1 }) {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(rank, 2, 512, 0);
            ctx.max_seqs = 32;
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);

            /* (d) Every ktqi_dense declaration must carry int8_verify == 1 via ktq_kernel_opts. */
            int n_dense = 0;
            for (const auto& op : b.ops) {
                if (op.op != "ktqi_dense") continue;
                ++n_dense;
                const RecParam* iv = rad_fake::param(&op, "int8_verify");
                assert(iv && iv->ival == 1);
            }
            assert(n_dense > 0);

            /* (b) L0..L1 dense MLP + L1/L2 KDA op_arn declared alongside AQ, and MoE producers
             * carry exact [2, 16] row bounds matching !nx.aq_in.takes(T). */
            const auto& mdl = bailing_ktq::g_model[rank];
            assert(mdl.layers[0].kda.op_arn_embed != 0 && mdl.layers[0].kda.aq_in.min_rows == KTQI_AQ_I8V_MIN_ROWS);
            assert(mdl.layers[0].mlp.op_arn != 0 && mdl.layers[0].mlp.aq_in.min_rows == KTQI_AQ_I8V_MIN_ROWS);
            assert(mdl.layers[1].kda.op_arn != 0 && mdl.layers[1].mlp.op_arn != 0);
            assert(mdl.layers[2].kda.op_arn != 0);
            for (size_t l = 2; l + 1 < mdl.layers.size(); ++l) {
                assert(mdl.layers[l].moe.ar_out);
                assert(mdl.layers[l].moe.ar_out_min_rows == KTQI_AQ_XB_ISSUE_ROWS + 1);
                assert(mdl.layers[l].moe.ar_out_max_rows == KTQI_AQ_I8V_MIN_ROWS - 1);
            }
            assert(mdl.layers.back().moe.ar_out &&
                   mdl.layers.back().moe.ar_out_min_rows == 0 &&
                   mdl.layers.back().moe.ar_out_max_rows == 0);

            auto dc1   = rad_fake::kit(b, { 1 }, {});
            auto ver4  = rad_fake::kit(b, { 4 }, {});
            auto ver16 = rad_fake::kit(b, { 16 }, {});
            auto ver17 = rad_fake::kit(b, { 17 }, {});
            auto ver32 = rad_fake::kit(b, { 32 }, {});
            auto pf64  = rad_fake::kit(b, {}, { 64 }, 64);
            auto pf512 = rad_fake::kit(b, {}, { 512 }, 512);
            auto v = rad_fake::run_passes(
                b, bailing_ktq::step,
                { dc1.get(), ver4.get(), ver16.get(), ver17.get(), ver32.get(),
                  pf64.get(), pf512.get() },
                rank, 2);
            CHECK_PASSES(b, v);

            /* T=1 (form=xb): 41 ar_rmsnorm (40 MoeNorm + 1 final) + 44 all_reduce == 85;
             * 46 ktqi_actq (42 attn + 2 dense MLP in + 2 dense MLP down), 0 standalone add. */
            assert(count_issued(b, v[0].get(), "ar_rmsnorm") == 41);
            assert(count_issued(b, v[0].get(), "all_reduce") == 44);
            assert(count_issued(b, v[0].get(), "ktqi_actq") == 46);
            assert(count_issued(b, v[0].get(), "add") == 0);

            /* T=4 and T=16 (!aq_in.takes(T)): all 85 collectives fuse into ar_rmsnorm, while
             * L0..L1 non-AR MlpKTQ::aq_down activates form="f16" (2 ktqi_actq). */
            for (int pi : { 1, 2 }) {
                assert(count_issued(b, v[(size_t)pi].get(), "ar_rmsnorm") == 85);
                assert(count_issued(b, v[(size_t)pi].get(), "all_reduce") == 0);
                assert(count_issued(b, v[(size_t)pi].get(), "ktqi_actq") == 2);
                assert(count_issued(b, v[(size_t)pi].get(), "add") == 0);
            }

            /* T=17, 32, 64, 512 (int8_verify / prefill): 41 ar_rmsnorm + 44 all_reduce == 85,
             * 46 ktqi_actq, 0 standalone add. */
            for (int pi : { 3, 4, 5, 6 }) {
                assert(count_issued(b, v[(size_t)pi].get(), "ar_rmsnorm") == 41);
                assert(count_issued(b, v[(size_t)pi].get(), "all_reduce") == 44);
                assert(count_issued(b, v[(size_t)pi].get(), "ktqi_actq") == 46);
                assert(count_issued(b, v[(size_t)pi].get(), "add") == 0);
            }
        }

        /* With aq_xb_off pin: T=1 no longer runs form=xb, so ar_out_min_rows == 0 and T=1 fuses
         * all 85 ar_rmsnorm cleanly while T=32 stays on 41 ar_rmsnorm + 44 all_reduce. */
        rad::ktq::ktq_test_pins().aq_xb_off = true;
        {
            RadBuilder bx{};
            undeclare_decomp(bx);
            RadBuildCtx ctx = make_ctx(0, 2, 128, 0);
            ctx.max_seqs = 32;
            assert(bailing_ktq::declare(&bx, m, &ctx) == RAD_OK);
            assert(bailing_ktq::g_model[0].layers[2].moe.ar_out_min_rows == 0);
            assert(bailing_ktq::g_model[0].layers[2].moe.ar_out_max_rows == KTQI_AQ_I8V_MIN_ROWS - 1);
            auto dc1 = rad_fake::kit(bx, { 1 }, {});
            auto ver32 = rad_fake::kit(bx, { 32 }, {});
            auto v = rad_fake::run_passes(bx, bailing_ktq::step, { dc1.get(), ver32.get() }, 0, 2);
            CHECK_PASSES(bx, v);
            assert(count_issued(bx, v[0].get(), "ar_rmsnorm") == 85);
            assert(count_issued(bx, v[0].get(), "all_reduce") == 0);
            assert(count_issued(bx, v[0].get(), "ktqi_actq") == 0);
            assert(count_issued(bx, v[1].get(), "ar_rmsnorm") == 41);
            assert(count_issued(bx, v[1].get(), "all_reduce") == 44);
            assert(count_issued(bx, v[1].get(), "ktqi_actq") == 46);
        }
        rad::ktq::ktq_test_pins().aq_xb_off = false;
    }

    /* (c) mow.aq (aq_sh_dn) when shared experts are KTQ a8g128: activates on all 32 unclamped
     * trunk MoE layers (L2..L33) plus MTP layer 42, while clamped layers (L34..L41) keep
     * swiglu_step. */
    {
        reg_ling_ktqi(42, true, true);
        for (int l = 2; l <= 42; ++l) {
            char nm[96];
            std::snprintf(nm, sizeof nm, "blk.%d.ffn_gate_up_shexp.weight", l);
            V3_ALL_NAMES.push_back(nm);
            V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 96, KTQI_CB_MAD, 1, 1536, 2560, 0 });
            std::snprintf(nm, sizeof nm, "blk.%d.ffn_down_shexp.weight", l);
            V3_ALL_NAMES.push_back(nm);
            V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 96, KTQI_CB_MAD, 0, 2560, 768, 0 });
        }
        V3_WEIGHTS = V3_ALL.data();
        N_V3 = (int)V3_ALL.size();

        MetaBuild mb;
        RadModelMeta* m = mb.finish(42, true, false);
        for (int l = 2; l <= 42; ++l) {
            char k[128];
            std::snprintf(k, sizeof k, "ktq.act.blk.%d.ffn_down_shexp.weight", l);
            mb.kv(k, "a8g128");
        }
        mb.kp.clear();
        mb.vp.clear();
        for (size_t i = 0; i < mb.keys.size(); ++i) {
            mb.kp.push_back(mb.keys[i].c_str());
            mb.vp.push_back(mb.vals[i].c_str());
        }
        m->n_kv = (int)mb.keys.size();
        m->kv_key = mb.kp.data();
        m->kv_val = mb.vp.data();

        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 2, 512, 3);
        ctx.max_seqs = 8;
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");

        const auto& mdl = bailing_ktq::g_model[0];
        for (int l = 2; l <= 33; ++l) {
            assert(mdl.layers[(size_t)l].moe.aq_sh_dn.op != 0);
            assert(mdl.layers[(size_t)l].moe.aq_sh_dn.op_xb != 0);
        }
        for (int l = 34; l <= 41; ++l) {
            assert(mdl.layers[(size_t)l].moe.aq_sh_dn.op == 0);
        }
        assert(mdl.draft.moe.aq_sh_dn.op != 0);
        assert(mdl.draft.moe.aq_sh_dn.op_xb != 0);

        auto dc1   = rad_fake::kit(b, { 1 }, {});
        auto ver4  = rad_fake::kit(b, { 4 }, {});
        auto ver32 = rad_fake::kit(b, { 32 }, {});
        auto pf512 = rad_fake::kit(b, {}, { 512 }, 512);
        auto r2_1  = rad_fake::round_pass(b, 1, 2);
        auto r2_3  = rad_fake::round_pass(b, 3, 2);
        auto v = rad_fake::run_passes(
            b, bailing_ktq::step,
            { dc1.get(), ver4.get(), ver32.get(), pf512.get(), r2_1.get(), r2_3.get() },
            0, 2);
        CHECK_PASSES(b, v);
        assert(count_issued(b, v[0].get(), "ktqi_actq") == 32);
        assert(count_issued(b, v[1].get(), "ktqi_actq") == 32);
        assert(count_issued(b, v[2].get(), "ktqi_actq") == 32);
        assert(count_issued(b, v[3].get(), "ktqi_actq") == 32);
        assert(count_issued(b, v[4].get(), "ktqi_actq") == 1);
        assert(count_issued(b, v[5].get(), "ktqi_actq") == 1);
    }

    /* (e) LingKdaKtq op_pf_out skips KTQ .record weights and clamps BF16 wt_output bytes to
     * kKdaOutPrefetchBytes (8 MiB) with sequence/mixed-batch gating (D <= 4, P == 0, T <= 32). */
    {
        reg_ling_ktqi(42, false, true);
        MetaBuild mb;
        RadModelMeta* m = mb.finish(42, false, false);
        RadBuilder b_ktq{};
        undeclare_decomp(b_ktq);
        RadBuildCtx ctx_ktq = make_ctx(0, 2, 128, 0);
        ctx_ktq.max_seqs = 8;
        assert(bailing_ktq::declare(&b_ktq, m, &ctx_ktq) == RAD_OK);
        assert(bailing_ktq::g_model[0].layers[0].kda.op_pf_out == 0);

        V3_WEIGHTS = nullptr;
        N_V3 = 0;
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 2, 128, 0);
        ctx.max_seqs = 8;
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);

        /* BF16 wt_output at E=2560, TP2 width=2048: 10 MiB clamped to 8 MiB (8388608 bytes). */
        const auto& kda0 = bailing_ktq::g_model[0].layers[0].kda;
        assert(kda0.op_pf_out != 0);
        const RecOp* pf0 = b.op_of(kda0.op_pf_out);
        assert(pf0 && pf0->op == "prefetch" && rad_fake::pint(pf0, "bytes") == 8388608LL);

        auto dc4s  = rad_fake::kit(b, { 1, 1, 1, 1 }, {});
        auto dc5s  = rad_fake::kit(b, { 1, 1, 1, 1, 1 }, {});
        auto mix   = rad_fake::kit(b, { 1 }, { 16 }, 32);
        auto preck = rad_fake::kit(b, {}, { 64 }, 0);
        int32_t ck_cu[3] = { 0, 32, 64 };
        preck->b.ckpt_cut = 32;
        preck->b.ckpt_cu = ck_cu;
        auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                      { dc4s.get(), dc5s.get(), mix.get(), preck.get() }, 0, 2);
        CHECK_PASSES(b, v);
        assert(count_issued(b, v[0].get(), "prefetch") == 35);
        assert(count_issued(b, v[1].get(), "prefetch") == 0);
        assert(count_issued(b, v[2].get(), "prefetch") == 0);
        assert(v[2]->snaps.empty());
        assert(v[3]->snaps.size() == 70);  /* 35 KDA layers * (state + history) */
        assert(count_issued(b, v[3].get(), "kda_update") == 70);
    }
    reg_ling_ktqi(42, true, true);
}

void test_issue_255_router_f16_adaptive_mla() {
    printf("[TEST] #255: grouped fused router+scatter, KDA f16 state, adaptive MLA c=8 slots...\n");
    auto cnt_op = [](const RadBuilder& b_, const RadCtx* c_, const char* name) {
        int n = 0;
        for (const auto& is : c_->issues)
            if (const auto* o = b_.op_of(is.op); o && o->op == name) ++n;
        return n;
    };
    reg_ling_ktqi(42, true, true);
    MetaBuild mb;
    RadModelMeta* m = mb.finish(42, true, false);

    /* 1. probe() advertises state_f16_ok = 1. */
    RadArchProbe pr{};
    assert(bailing_ktq::probe(m, &pr) == RAD_OK);
    assert(pr.state_f16_ok == 1);

    /* 2. KDA f16 state: kv_kda declares RAD_F16 and kda_update carries state_fp16=1;
     * invalid state_dtype (e.g. RAD_BF16) is refused cleanly. */
    {
        RadBuilder b_bad{};
        RadBuildCtx c_bad = make_ctx(0, 2, 128, 0);
        c_bad.state_dtype = RAD_BF16;
        assert(bailing_ktq::declare(&b_bad, m, &c_bad) == RAD_E_UNSUPPORTED);

        RadBuilder b_f16{};
        undeclare_decomp(b_f16);
        RadBuildCtx c_f16 = make_ctx(0, 2, 128, 0);
        c_f16.state_dtype = RAD_F16;
        assert(bailing_ktq::declare(&b_f16, m, &c_f16) == RAD_OK);
        bool saw_kv_f16 = false;
        for (const auto& kv : b_f16.kv_groups) {
            if (kv.name == "kv_kda") {
                assert(kv.d.dtype == (uint32_t)RAD_F16);
                saw_kv_f16 = true;
            }
        }
        assert(saw_kv_f16);
        int kda_ops = 0;
        for (const auto& op : b_f16.ops) {
            if (op.op == "kda_update") {
                assert(rad_fake::pint(&op, "state_fp16") == 1);
                ++kda_ops;
            }
        }
        assert(kda_ops == 70);  /* 35 KDA layers * (prefill + verify) */
    }

    /* 3. Fused grouped router fallback ladder across TP1 and TP2:
     * M <= 64 takes bailing_router_sigmoid_gemm_group_topk_scatter (0 gemm_nt_f32);
     * 65 <= M <= 128 takes gemm_nt_f32 + router_sigmoid_group_topk_scatter;
     * M = 256 (M*8 > 1024) and absent plugin fall back to router_sigmoid_group_topk + moe_scatter_inv. */
    for (int world : { 1, 2 }) {
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, world, 256, 3);
        ctx.max_seqs = 8;
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
        auto dc1   = rad_fake::kit(b, { 1 }, {});
        auto ver32 = rad_fake::kit(b, { 32 }, {});
        auto pf96  = rad_fake::kit(b, {}, { 96 }, 64);
        auto pf256 = rad_fake::kit(b, {}, { 256 }, 64);
        auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                      { dc1.get(), ver32.get(), pf96.get(), pf256.get() },
                                      0, world);
        CHECK_PASSES(b, v);
        /* T=1 and T=32 take fused GEMM + group top-k + scatter (40 routed layers). */
        for (int idx : { 0, 1 }) {
            assert(cnt_op(b, v[idx].get(), "bailing_router_sigmoid_gemm_group_topk_scatter") == 40);
            assert(cnt_op(b, v[idx].get(), "router_sigmoid_group_topk_scatter") == 0);
            assert(cnt_op(b, v[idx].get(), "gemm_nt_f32") == 0);
            assert(cnt_op(b, v[idx].get(), "router_sigmoid_group_topk") == 0);
            assert(cnt_op(b, v[idx].get(), "moe_scatter_inv") == 0);
            /* Both TP1 and TP2 use 1 external shared-one fill per step (shared_one_external=1). */
            assert(cnt_op(b, v[idx].get(), "fill") == 1);
        }
        /* T=96 exceeds M=64 GEMM fusion band -> falls back to gemm_nt_f32 + router_sigmoid_group_topk_scatter. */
        assert(cnt_op(b, v[2].get(), "bailing_router_sigmoid_gemm_group_topk_scatter") == 0);
        assert(cnt_op(b, v[2].get(), "router_sigmoid_group_topk_scatter") == 40);
        assert(cnt_op(b, v[2].get(), "gemm_nt_f32") == 40);
        assert(cnt_op(b, v[2].get(), "router_sigmoid_group_topk") == 0);
        assert(cnt_op(b, v[2].get(), "moe_scatter_inv") == 0);
        /* T=256 exceeds 1024 slots -> falls back to separate group router + moe_scatter_inv. */
        assert(cnt_op(b, v[3].get(), "bailing_router_sigmoid_gemm_group_topk_scatter") == 0);
        assert(cnt_op(b, v[3].get(), "router_sigmoid_group_topk_scatter") == 0);
        assert(cnt_op(b, v[3].get(), "router_sigmoid_group_topk") == 40);
        assert(cnt_op(b, v[3].get(), "moe_scatter_inv") == 40);
    }
    {
        RadBuilder b_nofuse{};
        undeclare_decomp(b_nofuse);
        b_nofuse.undeclared.insert("bailing_router_sigmoid_gemm_group_topk_scatter");
        b_nofuse.undeclared.insert("router_sigmoid_group_topk_scatter");
        RadBuildCtx ctx = make_ctx(0, 2, 128, 0);
        assert(bailing_ktq::declare(&b_nofuse, m, &ctx) == RAD_OK);
        auto dc1 = rad_fake::kit(b_nofuse, { 1 }, {});
        auto v = rad_fake::run_passes(b_nofuse, bailing_ktq::step, { dc1.get() }, 0, 2);
        CHECK_PASSES(b_nofuse, v);
        assert(cnt_op(b_nofuse, v[0].get(), "bailing_router_sigmoid_gemm_group_topk_scatter") == 0);
        assert(cnt_op(b_nofuse, v[0].get(), "router_sigmoid_group_topk_scatter") == 0);
        assert(cnt_op(b_nofuse, v[0].get(), "router_sigmoid_group_topk") == 40);
        assert(cnt_op(b_nofuse, v[0].get(), "moe_scatter_inv") == 40);
    }

    /* 4. Dual-view MLA prefill scratch geometry: max_seqs=4 -> 8192x4; max_seqs=8 -> declares
     * both 8192x4 (taken when S <= 4, including T = 8192) and 4096x8 (taken when 5 <= S <= 8)
     * over the same 2048-page (32768-row) mla_scratch buffer (zero extra VRAM). */
    {
        RadBuilder b4{}, b8{};
        RadBuildCtx c4 = make_ctx(0, 2, 8192, 0); c4.max_seqs = 4;
        RadBuildCtx c8 = make_ctx(0, 2, 8192, 0); c8.max_seqs = 8;
        assert(bailing_ktq::declare(&b4, m, &c4) == RAD_OK);
        assert(bailing_ktq::declare(&b8, m, &c8) == RAD_OK);
        int64_t pages4 = 0, pages8 = 0;
        for (const auto& buf : b4.bufs)
            if (buf.name == "blk.5.mla_scratch") pages4 = buf.d.shape[0];
        for (const auto& buf : b8.bufs)
            if (buf.name == "blk.5.mla_scratch") pages8 = buf.d.shape[0];
        assert(pages4 == 4 * (8192 / 16));
        assert(pages8 == 8 * (4096 / 16));
        assert(pages4 == pages8);
        assert(rad_fake::find_b(b4, "blk.5.mla_pages_wide") == nullptr);
        const RecBuf* pw8 = rad_fake::find_b(b8, "blk.5.mla_pages_wide");
        assert(pw8 && pw8->d.shape[0] == 8 && pw8->d.shape[1] == 2048);

        auto pf_s1_8k = rad_fake::kit(b8, {}, { 8192 }, 0);
        pf_s1_8k->table.resize(512, 0);
        for (int i = 0; i < 512; ++i) pf_s1_8k->table[(size_t)i] = i;
        for (auto& gb : pf_s1_8k->kv) {
            gb.block_table = pf_s1_8k->table.data();
            gb.block_table_pitch = 512;
            gb.max_blocks = 512;
        }
        auto pf_s5_2k = rad_fake::kit(b8, {}, { 512, 512, 512, 512, 512 }, 64);
        pf_s5_2k->table.resize(5 * 64, 0);
        for (int i = 0; i < 5 * 64; ++i) pf_s5_2k->table[(size_t)i] = i % 64;
        for (auto& gb : pf_s5_2k->kv) {
            gb.block_table = pf_s5_2k->table.data();
            gb.block_table_pitch = 64;
            gb.max_blocks = 64;
        }
        auto v8 = rad_fake::run_passes(b8, bailing_ktq::step,
                                       { pf_s1_8k.get(), pf_s5_2k.get() }, 0, 2);
        CHECK_PASSES(b8, v8);
        assert(cnt_op(b8, v8[0].get(), "mla_q_pack") == 7 &&
               cnt_op(b8, v8[0].get(), "mla_attn_paged") == 0);
        assert(cnt_op(b8, v8[1].get(), "mla_q_pack") == 7 &&
               cnt_op(b8, v8[1].get(), "mla_attn_paged") == 0);
    }

    /* 5. R16 output.weight decl_ktq_proj_span + all_gather on trunk and MTP (TP2 & TP4):
     * n_out <= 32 takes the per-rank vocab span + all_gather, n_out > 32 falls back to op_logits. */
    for (int world : { 2, 4 }) {
        for (int rank : { 0, world - 1 }) {
            RadBuilder b_sp{};
            undeclare_decomp(b_sp);
            RadBuildCtx c_sp = make_ctx(rank, world, 128, 3);
            c_sp.max_seqs = 32;
            assert(bailing_ktq::declare(&b_sp, m, &c_sp) == RAD_OK);
            const auto& mdl = bailing_ktq::g_model[rank];
            assert(mdl.op_logits_span != 0 && mdl.op_logits_gather != 0 && mdl.head_span_rows == 32);
            assert(mdl.mtp.op_head_span != 0 && mdl.mtp.op_head_gather != 0 &&
                   mdl.mtp.head_span_rows == 32);
            assert(mdl.mtp.logits_span == mdl.b_logits_span);

            auto dc4 = rad_fake::kit(b_sp, { 4 }, {});
            auto dc32 = rad_fake::kit(b_sp, { 32 }, {});
            auto his = rad_fake::history_pass(b_sp, *dc4);
            auto r2 = rad_fake::round_pass(b_sp, 2, 2);
            auto v = rad_fake::run_passes(b_sp, bailing_ktq::step,
                                          { dc4.get(), dc32.get(), his.get(), r2.get() },
                                          rank, world);
            CHECK_PASSES(b_sp, v);
            assert(cnt_op(b_sp, v[0].get(), "all_gather") == 1);
            assert(cnt_op(b_sp, v[1].get(), "all_gather") == 1);
            assert(cnt_op(b_sp, v[2].get(), "all_gather") == 1);
            assert(cnt_op(b_sp, v[3].get(), "all_gather") == 1);
        }
    }

    /* 6. ctx->span_pass_step widens mc.rows past 2048 so T=4096 prefill runs in 1 MoE pass/layer. */
    {
        RadBuilder b_w{};
        undeclare_decomp(b_w);
        RadBuildCtx c_w = make_ctx(0, 2, 4096, 0);
        c_w.span_pass_step = 4096;
        assert(bailing_ktq::declare(&b_w, m, &c_w) == RAD_OK);
        assert(bailing_ktq::g_model[0].layers[2].moe.c.rows == 4096);
        auto pf4k = rad_fake::kit(b_w, {}, { 4096 }, 64);
        auto v_w = rad_fake::run_passes(b_w, bailing_ktq::step, { pf4k.get() }, 0, 2);
        CHECK_PASSES(b_w, v_w);
        assert(cnt_op(b_w, v_w[0].get(), "moe_ktq_gate_up") == 40);
    }

    /* 7. MoeNorm 2-plane KtqAq when ffn_gate_up_shexp.weight is KTQ a8g128: fuses norm+actq on
     * TP1 / TP2 lossy wire / MTP history pass while preserving TP2 exact-wire ar_rmsnorm. */
    {
        struct OffPrefill {
            OffPrefill() { setenv("RADIANCE_KTQ_PREFILL", "off", 1); }
            ~OffPrefill() { unsetenv("RADIANCE_KTQ_PREFILL"); }
        } off_pf;
        reg_ling_ktqi(42, true, true);
        for (int l = 2; l <= 42; ++l) {
            char nm[96];
            std::snprintf(nm, sizeof nm, "blk.%d.ffn_gate_up_shexp.weight", l);
            V3_ALL_NAMES.push_back(nm);
            V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 96, KTQI_CB_MAD, 1, 1536, 2560, 0 });
            std::snprintf(nm, sizeof nm, "blk.%d.ffn_down_shexp.weight", l);
            V3_ALL_NAMES.push_back(nm);
            V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 96, KTQI_CB_MAD, 0, 2560, 768, 0 });
        }
        V3_WEIGHTS = V3_ALL.data();
        N_V3 = (int)V3_ALL.size();

        MetaBuild mb_sh;
        RadModelMeta* m_sh = mb_sh.finish(42, true, false);
        for (int l = 2; l <= 42; ++l) {
            char k[128];
            std::snprintf(k, sizeof k, "ktq.act.blk.%d.ffn_gate_up_shexp.weight", l);
            mb_sh.kv(k, "a8g128");
        }
        mb_sh.kp.clear();
        mb_sh.vp.clear();
        for (size_t i = 0; i < mb_sh.keys.size(); ++i) {
            mb_sh.kp.push_back(mb_sh.keys[i].c_str());
            mb_sh.vp.push_back(mb_sh.vals[i].c_str());
        }
        m_sh->n_kv = (int)mb_sh.keys.size();
        m_sh->kv_key = mb_sh.kp.data();
        m_sh->kv_val = mb_sh.vp.data();

        /* TP1: 40 trunk MoE layers + MTP use 2-plane MoeNorm KtqAq at T=1 and T=128 (down_gather). */
        {
            RadBuilder b1{};
            undeclare_decomp(b1);
            RadBuildCtx c1 = make_ctx(0, 1, 4096, 3);
            assert(bailing_ktq::declare(&b1, m_sh, &c1) == RAD_OK);
            assert(bailing_ktq::g_model[0].layers[2].op_sh_gu_aq != 0);
            assert(bailing_ktq::g_model[0].layers[2].moe_norm.aq_in.planes == 2);
            assert(bailing_ktq::g_model[0].draft.op_sh_gu_aq != 0);
            auto dc1 = rad_fake::kit(b1, { 1 }, {});
            auto pf128 = rad_fake::kit(b1, {}, { 128 }, 64);
            auto pf4k = rad_fake::kit(b1, {}, { 4096 }, 64);
            auto his = rad_fake::history_pass(b1, *dc1);
            auto r2 = rad_fake::round_pass(b1, 1, 2);
            auto v1 = rad_fake::run_passes(
                b1, bailing_ktq::step,
                { dc1.get(), pf128.get(), pf4k.get(), his.get(), r2.get() }, 0, 1);
            CHECK_PASSES(b1, v1);
            assert(cnt_op(b1, v1[0].get(), "ktqi_actq") == 40);
            assert(cnt_op(b1, v1[1].get(), "ktqi_actq") == 40);
            assert(cnt_op(b1, v1[1].get(), "moe_ktq_down_gather") == 40);
            assert(cnt_op(b1, v1[2].get(), "ktqi_actq") == 40);
            assert(cnt_op(b1, v1[3].get(), "ktqi_actq") == 1);
            assert(cnt_op(b1, v1[4].get(), "ktqi_actq") == 1);
        }

        /* TP2 lossy wire: exact wire (T=1) keeps all 85 ar_rmsnorm (0 ktqi_actq), while T=64
         * (> min_bytes) fuses all 40 MoeNorm add+rmsnorm+actq into ktqi_actq. */
        {
            RadBuilder b2{};
            undeclare_decomp(b2);
            RadBuildCtx c2 = make_ctx(0, 2, 128, 3);
            c2.tp_wire_lossy = 1;
            c2.tp_wire_min_bytes = 128 * 1024;
            assert(bailing_ktq::declare(&b2, m_sh, &c2) == RAD_OK);
            auto dc1 = rad_fake::kit(b2, { 1 }, {});
            auto pf64 = rad_fake::kit(b2, {}, { 64 }, 64);
            auto his = rad_fake::history_pass(b2, *dc1);
            auto r2 = rad_fake::round_pass(b2, 1, 2);
            auto v2 = rad_fake::run_passes(b2, bailing_ktq::step,
                                           { dc1.get(), pf64.get(), his.get(), r2.get() }, 0, 2);
            CHECK_PASSES(b2, v2);
            assert(cnt_op(b2, v2[0].get(), "ar_rmsnorm") == 85);
            assert(cnt_op(b2, v2[0].get(), "ktqi_actq") == 0);
            assert(cnt_op(b2, v2[1].get(), "ktqi_actq") == 40);
            assert(cnt_op(b2, v2[1].get(), "add_rmsnorm") == 8);
            assert(cnt_op(b2, v2[1].get(), "ktqi_nt_prep") == 39);
            assert(cnt_op(b2, v2[2].get(), "ktqi_actq") == 1);
            assert(cnt_op(b2, v2[3].get(), "ar_rmsnorm") == 2);
            assert(cnt_op(b2, v2[3].get(), "ktqi_actq") == 0);
        }
        reg_ling_ktqi(42, true, true);
    }
    printf("  -> OK\n");
}

void test_int8_records() {
    printf("[TEST] Per-tensor stock int8 (i8a8h) records across KDA/MLA/Dense/Shared/MTP (TP1/TP2 + refusals)...\n");
    EXPERTS_PLAIN = 0;
    HAS_VIT_WEIGHTS = 0;
    HAS_LINEAR_PROJ_WEIGHTS = 0;
    FORCE_BETA_KTQI = 0;
    FORCE_TOK_KTQI = 0;
    FORCE_TOK_TQ = 0;
    reg_ling_ktqi(6, /*mtp=*/true, /*with_head=*/false);

    /* Add shared experts for layer 5 (MoE MLA layer) into V3_ALL. */
    const int64_t E = 2560, SH = 768;
    auto push_i8 = [&](const char* name, int64_t rows, int64_t cols, int stacked) {
        V3_ALL_NAMES.push_back(name);
        V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 64, KTQI_CB_MAD, stacked, rows, cols, 0, 1 });
    };
    push_i8("blk.5.ffn_gate_up_shexp.weight", 2 * SH, E, 1);
    push_i8("blk.5.ffn_down_shexp.weight", E, SH, 0);
    /* Mark KDA layer 0 + dense MLP 0, MLA layer 5, and MTP eh_proj as rotated int8. */
    const char* i8_list[] = {
        "blk.0.attn_qkv.weight", "blk.0.attn_forget.weight", "blk.0.attn_gate.weight",
        "blk.0.attn_output.weight", "blk.0.ffn_gate_up.weight", "blk.0.ffn_down.weight",
        "blk.5.attn_q.weight", "blk.5.attn_output.weight",
        "mtp.eh_proj.weight",
    };
    for (auto& w : V3_ALL) {
        for (const char* n : i8_list)
            if (!std::strcmp(w.name, n)) w.i8 = 1;
    }
    V3_WEIGHTS = V3_ALL.data();
    N_V3 = (int)V3_ALL.size();

    MetaBuild mb;
    RadModelMeta* meta = mb.finish(6, /*mtp=*/true, /*vl=*/false);

    for (int world : { 1, 2 }) {
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, world, 128, 1);
        assert(bailing_ktq::declare(&b, meta, &ctx) == RAD_OK);

        int n_q = 0, n_gq = 0;
        for (const auto& op : b.ops) {
            if (op.op == "had_quant_act_i8g") ++n_q;
            if (op.op == "gemm_nt_q") {
                ++n_gq;
                bool is_i8a8h = false;
                for (const auto& p : op.p)
                    if (p.key == "dtype" && p.sval == "i8a8h") is_i8a8h = true;
                assert(is_i8a8h);
            }
        }
        /* 9 quantiser groups: L0(kda_in, kda_out, gu, dn), L5(mla_in, mla_out, sh_gu, sh_dn), MTP(eh); 11 GEMMs. */
        assert(n_q == 9 && n_gq == 11);

        const auto k_dec = rad_fake::kit(b, { 1 }, {});
        const auto k_pre = rad_fake::kit(b, {}, { 32 });
        const auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                            { k_dec.get(), k_pre.get() }, 0, world);
        assert(rad_fake::steps_ok(v) && report_lint(lint_step(b, rad_fake::view(v))) == 0);
        /* Trunk step issues the 8 trunk quantisers and 10 trunk GEMMs (MTP runs in draft()). */
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[0]), "had_quant_act_i8g") == 8);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[0]), "gemm_nt_q") == 10);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[1]), "had_quant_act_i8g") == 8);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[1]), "gemm_nt_q") == 10);
    }

    /* Mixed int8 + ktqi inside KDA layer 0 shared-input group -> refused. */
    for (auto& w : V3_ALL) if (!std::strcmp(w.name, "blk.0.attn_forget.weight")) w.i8 = 0;
    {
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 1);
        assert(bailing_ktq::declare(&b, meta, &ctx) == RAD_E_FORMAT);
    }
    for (auto& w : V3_ALL) if (!std::strcmp(w.name, "blk.0.attn_forget.weight")) w.i8 = 1;

    /* Rotated int8 LM head -> refused. */
    V3_ALL_NAMES.push_back("output.weight");
    V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 96, KTQI_CB_MAD, 0, 157184, E, 0, 1 });
    V3_WEIGHTS = V3_ALL.data();
    N_V3 = (int)V3_ALL.size();
    {
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 1);
        assert(bailing_ktq::declare(&b, meta, &ctx) == RAD_E_FORMAT);
    }
    V3_WEIGHTS = nullptr;
    N_V3 = 0;
    printf("  -> OK (bailing_ktq KDA/MLA/Dense/Shared/MTP i8a8h + TP1/TP2 + refusals)\n");
}

void test_issue_396_fused_group_router() {
    printf("[TEST] #396: fused grouped router GEMM + top-k scatter across Ling 3.0/3.1-VL/3.2/E256 and fallbacks...\n");
    EXPERTS_PLAIN = 0;
    FORCE_BETA_KTQI = 0;
    FORCE_TOK_KTQI = 0;
    FORCE_TOK_TQ = 0;
    FORCE_ROUTER_BF16 = 0;
    HAS_VIT_WEIGHTS = 0;
    HAS_LINEAR_PROJ_WEIGHTS = 0;

    auto cnt_op = [](const RadBuilder& b_, const RadCtx* c_, const char* name) {
        int n = 0;
        for (const auto& is : c_->issues)
            if (const auto* o = b_.op_of(is.op); o && o->op == name) ++n;
        return n;
    };

    /* 1. Ling-3.0-flash-Sante (E=512, n_group=8, topk_group=4, top_k=8, K=2560, MTP=1) with both
     * F32 and BF16 router weights across TP1 and TP2, verifying exact M=64/65/128/256 boundaries. */
    reg_ling_ktqi(42, /*mtp=*/true, /*with_head=*/true);
    {
        MetaBuild mb;
        RadModelMeta* m = mb.finish(42, /*mtp=*/true, /*vl=*/false);
        for (int router_bf16 : { 0, 1 }) {
            FORCE_ROUTER_BF16 = router_bf16;
            for (int world : { 1, 2 }) {
                RadBuilder b{};
                undeclare_decomp(b);
                RadBuildCtx ctx = make_ctx(0, world, 256, 3);
                ctx.max_seqs = 8;
                assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);

                const RecWeight* rw = rad_fake::find_w(b, "blk.2.glm_router.weight");
                assert(rw && rw->d.dtype == (uint32_t)(router_bf16 ? RAD_BF16 : RAD_F32));

                /* 40 trunk MoE layers + 1 MTP MoE layer declare the fused op. */
                assert(rad_fake::count_op(b, "bailing_router_sigmoid_gemm_group_topk_scatter") == 41);
                const RecOp* ro = rad_fake::find_op(b, "bailing_router_sigmoid_gemm_group_topk_scatter");
                assert(ro && ro->optional && ro->resolved);
                const RecParam* pm = rad_fake::param(ro, "M");
                assert(pm && pm->ival == 1 && pm->ihi == 64);
                assert(rad_fake::pint(ro, "K") == 2560);
                assert(rad_fake::pint(ro, "n_expert") == 512);
                assert(rad_fake::pint(ro, "n_local") == 512);
                assert(rad_fake::pint(ro, "top_k") == 8);
                assert(rad_fake::pint(ro, "n_group") == 8);
                assert(rad_fake::pint(ro, "topk_group") == 4);
                assert(rad_fake::pint(ro, "norm") == 1);
                assert(std::fabs(rad_fake::pflt(ro, "route_scale") - 2.5) < 1e-9);
                assert(rad_fake::pstr(ro, "dtype") == "bf16");
                assert(bailing_ktq::g_model[0].layers[2].moe.op_sigmoid_group_gemm_scatter != 0);
                assert(bailing_ktq::g_model[0].layers[2].moe.sigmoid_group_gemm_rows == 64);

                auto dc1   = rad_fake::kit(b, { 1 }, {});
                auto ver4  = rad_fake::kit(b, { 4 }, {});
                auto pf64  = rad_fake::kit(b, {}, { 64 }, 64);
                auto pf65  = rad_fake::kit(b, {}, { 65 }, 64);
                auto pf128 = rad_fake::kit(b, {}, { 128 }, 64);
                auto pf256 = rad_fake::kit(b, {}, { 256 }, 64);
                auto r2    = rad_fake::round_pass(b, 3, 2);
                auto v = rad_fake::run_passes(
                    b, bailing_ktq::step,
                    { dc1.get(), ver4.get(), pf64.get(), pf65.get(), pf128.get(), pf256.get(), r2.get() },
                    0, world);
                CHECK_PASSES(b, v);

                /* M = 1, 4, 64: 1-launch fused GEMM + group top-k + scatter. */
                for (int idx : { 0, 1, 2 }) {
                    assert(cnt_op(b, v[(size_t)idx].get(), "bailing_router_sigmoid_gemm_group_topk_scatter") == 40);
                    assert(cnt_op(b, v[(size_t)idx].get(), "router_sigmoid_group_topk_scatter") == 0);
                    assert(cnt_op(b, v[(size_t)idx].get(), "router_sigmoid_group_topk") == 0);
                    assert(cnt_op(b, v[(size_t)idx].get(), "gemm_nt_f32") == 0);
                    assert(cnt_op(b, v[(size_t)idx].get(), "moe_scatter_inv") == 0);
                }
                /* M = 65, 128: fall back cleanly to gemm_nt_f32 + router_sigmoid_group_topk_scatter. */
                for (int idx : { 3, 4 }) {
                    assert(cnt_op(b, v[(size_t)idx].get(), "bailing_router_sigmoid_gemm_group_topk_scatter") == 0);
                    assert(cnt_op(b, v[(size_t)idx].get(), "router_sigmoid_group_topk_scatter") == 40);
                    assert(cnt_op(b, v[(size_t)idx].get(), "gemm_nt_f32") == 40);
                    assert(cnt_op(b, v[(size_t)idx].get(), "moe_scatter_inv") == 0);
                }
                /* M = 256: fall back to separate router_sigmoid_group_topk + moe_scatter_inv. */
                assert(cnt_op(b, v[5].get(), "bailing_router_sigmoid_gemm_group_topk_scatter") == 0);
                assert(cnt_op(b, v[5].get(), "router_sigmoid_group_topk_scatter") == 0);
                assert(cnt_op(b, v[5].get(), "router_sigmoid_group_topk") == 40);
                assert(cnt_op(b, v[5].get(), "moe_scatter_inv") == 40);
                /* MTP draft round 2 (M=3): fused grouped router on MTP layer. */
                assert(cnt_op(b, v[6].get(), "bailing_router_sigmoid_gemm_group_topk_scatter") == 1);
                assert(cnt_op(b, v[6].get(), "router_sigmoid_group_topk_scatter") == 0);
                assert(cnt_op(b, v[6].get(), "gemm_nt_f32") == 0);
            }
        }
        FORCE_ROUTER_BF16 = 0;
    }

    /* 2. LingSante-3.1-air-VL (vl=true, mtp=false) and Ling-3.2-air (vl=true, mtp=true). */
    HAS_VIT_WEIGHTS = 1;
    HAS_LINEAR_PROJ_WEIGHTS = 1;
    for (bool mtp : { false, true }) {
        reg_ling_ktqi(42, mtp, /*with_head=*/true);
        MetaBuild mb;
        RadModelMeta* m = mb.finish(42, mtp, /*vl=*/true);
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 2, 128, mtp ? 3 : 0, 256);
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
        assert(b.encoder_name == "vision");
        assert(rad_fake::count_op(b, "bailing_router_sigmoid_gemm_group_topk_scatter") == (mtp ? 41 : 40));

        auto dc1  = rad_fake::kit(b, { 1 }, {});
        auto pf64 = rad_fake::kit(b, {}, { 64 }, 64);
        auto pf65 = rad_fake::kit(b, {}, { 65 }, 64);
        auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                      { dc1.get(), pf64.get(), pf65.get() }, 0, 2);
        CHECK_PASSES(b, v);
        assert(cnt_op(b, v[0].get(), "bailing_router_sigmoid_gemm_group_topk_scatter") == 40);
        assert(cnt_op(b, v[0].get(), "gemm_nt_f32") == 0);
        assert(cnt_op(b, v[1].get(), "bailing_router_sigmoid_gemm_group_topk_scatter") == 40);
        assert(cnt_op(b, v[1].get(), "gemm_nt_f32") == 0);
        assert(cnt_op(b, v[2].get(), "bailing_router_sigmoid_gemm_group_topk_scatter") == 0);
        assert(cnt_op(b, v[2].get(), "router_sigmoid_group_topk_scatter") == 40);
    }
    HAS_VIT_WEIGHTS = 0;
    HAS_LINEAR_PROJ_WEIGHTS = 0;

    /* 3. E=256 grouped MoE variant (n_group=8, topk_group=4, top_k=8). */
    reg_ling_ktqi(42, /*mtp=*/false, /*with_head=*/true);
    {
        MetaBuild mb;
        RadModelMeta* m = mb.finish(42, /*mtp=*/false, /*vl=*/false);
        rad_fake::MetaKV kv(*m);
        kv.m.n_expert = 256;
        kv.set("num_experts", "256");
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 2, 256, 0);
        assert(bailing_ktq::declare(&b, kv.meta(), &ctx) == RAD_OK);
        assert(rad_fake::count_op(b, "bailing_router_sigmoid_gemm_group_topk_scatter") == 40);
        const RecOp* ro = rad_fake::find_op(b, "bailing_router_sigmoid_gemm_group_topk_scatter");
        assert(ro && rad_fake::pint(ro, "n_expert") == 256);
        assert(rad_fake::pint(ro, "n_group") == 8 && rad_fake::pint(ro, "topk_group") == 4);
        assert(rad_fake::pint(ro, "top_k") == 8);

        auto dc1  = rad_fake::kit(b, { 1 }, {});
        auto pf64 = rad_fake::kit(b, {}, { 64 }, 64);
        auto pf65 = rad_fake::kit(b, {}, { 65 }, 64);
        auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                      { dc1.get(), pf64.get(), pf65.get() }, 0, 2);
        CHECK_PASSES(b, v);
        assert(cnt_op(b, v[0].get(), "bailing_router_sigmoid_gemm_group_topk_scatter") == 40);
        assert(cnt_op(b, v[0].get(), "gemm_nt_f32") == 0);
        assert(cnt_op(b, v[1].get(), "bailing_router_sigmoid_gemm_group_topk_scatter") == 40);
        assert(cnt_op(b, v[1].get(), "gemm_nt_f32") == 0);
        assert(cnt_op(b, v[2].get(), "bailing_router_sigmoid_gemm_group_topk_scatter") == 0);
        assert(cnt_op(b, v[2].get(), "router_sigmoid_group_topk_scatter") == 40);
    }

    /* 4. Fallback when the fused op is undeclared or refused at declare time. */
    {
        MetaBuild mb;
        RadModelMeta* m = mb.finish(42, /*mtp=*/false, /*vl=*/false);
        for (int mode : { 0, 1 }) {
            RadBuilder b{};
            undeclare_decomp(b);
            if (mode == 0)
                b.undeclared.insert("bailing_router_sigmoid_gemm_group_topk_scatter");
            else
                b.refuse.insert("bailing_router_sigmoid_gemm_group_topk_scatter");
            RadBuildCtx ctx = make_ctx(0, 2, 128, 0);
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
            assert(bailing_ktq::g_model[0].layers[2].moe.op_sigmoid_group_gemm_scatter == 0);
            auto dc1 = rad_fake::kit(b, { 1 }, {});
            auto v = rad_fake::run_passes(b, bailing_ktq::step, { dc1.get() }, 0, 2);
            CHECK_PASSES(b, v);
            assert(cnt_op(b, v[0].get(), "bailing_router_sigmoid_gemm_group_topk_scatter") == 0);
            assert(cnt_op(b, v[0].get(), "router_sigmoid_group_topk_scatter") == 40);
            assert(cnt_op(b, v[0].get(), "gemm_nt_f32") == 40);
        }
    }

    /* 5. Unsupported shape (non-grouped n_group=1, topk_group=1) must not declare the grouped op. */
    {
        MetaBuild mb;
        RadModelMeta* m = mb.finish(42, /*mtp=*/false, /*vl=*/false);
        rad_fake::MetaKV kv(*m);
        kv.set("n_group", "1");
        kv.set("topk_group", "1");
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 2, 128, 0);
        assert(bailing_ktq::declare(&b, kv.meta(), &ctx) == RAD_OK);
        assert(rad_fake::count_op(b, "bailing_router_sigmoid_gemm_group_topk_scatter") == 0);
        assert(bailing_ktq::g_model[0].layers[2].moe.op_sigmoid_group_gemm_scatter == 0);
    }

    reg_ling_ktqi(42, true, true);
    printf("  -> OK\n");
}

void test_v2130_ntprep_aq_f16_opts_calib() {
    struct OffPrefill {
        OffPrefill() { setenv("RADIANCE_KTQ_PREFILL", "off", 1); }
        ~OffPrefill() { unsetenv("RADIANCE_KTQ_PREFILL"); }
    } off_pf;
    printf("[TEST] v2.13.0 parity: ar_slots_bounded, plugin-options, KtqNtPrep, form=f16 AQ, calib_dir...\n");
    EXPERTS_PLAIN = 0;
    HAS_VIT_WEIGHTS = 0;
    HAS_LINEAR_PROJ_WEIGHTS = 0;
    FORCE_BETA_KTQI = 0;
    FORCE_TOK_KTQI = 0;
    FORCE_TOK_TQ = 0;
    FORCE_ROUTER_BF16 = 0;

    auto count_issued = [](const RadBuilder& b_, const RadCtx* c_, const char* name) {
        int n = 0;
        for (const auto& is : c_->issues)
            if (const auto* o = b_.op_of(is.op); o && o->op == name) ++n;
        return n;
    };

    /* 1. probe() ar_slots_bounded == 1 and RadOptionSpec table + plugin-options: int8-verify. */
    {
        MetaBuild mb;
        RadModelMeta* m_probe = mb.finish(42, true, false);
        RadArchProbe pr{};
        assert(bailing_ktq::probe(m_probe, &pr) == RAD_OK && pr.ar_slots_bounded == 1);
        assert(bailing_ktq::option_count() == 1);
        const RadOptionSpec* os = bailing_ktq::option_at(0);
        assert(os && os->key && std::strcmp(os->key, "int8-verify") == 0 &&
               os->type == RAD_OPT_ENUM && os->deflt && std::strcmp(os->deflt, "auto") == 0 &&
               os->n_values == 3 && os->help != nullptr);
        assert(bailing_ktq::option_at(-1) == nullptr && bailing_ktq::option_at(1) == nullptr);

        reg_ling_ktqi(42, false, true);
        MetaBuild mb_opt;
        RadModelMeta* m = mb_opt.finish(42, false, false);
        for (int l = 0; l < 42; ++l) {
            char k[128];
            if ((l + 1) % 6 == 0) {
                std::snprintf(k, sizeof k, "ktq.act.blk.%d.attn_q.weight", l);
                mb_opt.kv(k, "a8g128");
            } else {
                for (const char* sfx : { "attn_qkv", "attn_forget", "attn_gate" }) {
                    std::snprintf(k, sizeof k, "ktq.act.blk.%d.%s.weight", l, sfx);
                    mb_opt.kv(k, "a8g128");
                }
            }
            if (l < 2) {
                std::snprintf(k, sizeof k, "ktq.act.blk.%d.ffn_gate_up.weight", l);
                mb_opt.kv(k, "a8g128");
                std::snprintf(k, sizeof k, "ktq.act.blk.%d.ffn_down.weight", l);
                mb_opt.kv(k, "a8g128");
            }
        }
        mb_opt.kp.clear();
        mb_opt.vp.clear();
        for (size_t i = 0; i < mb_opt.keys.size(); ++i) {
            mb_opt.kp.push_back(mb_opt.keys[i].c_str());
            mb_opt.vp.push_back(mb_opt.vals[i].c_str());
        }
        m->n_kv = (int)mb_opt.keys.size();
        m->kv_key = mb_opt.kp.data();
        m->kv_val = mb_opt.vp.data();

        /* int8-verify=off lowers int8_verify to 0 and expands form=f16 band to M=2..128. */
        RadParam opt_off{};
        opt_off.key = "int8-verify";
        opt_off.kind = RAD_P_STR;
        opt_off.sval = "off";
        m->options = &opt_off;
        m->n_options = 1;
        {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(0, 1, 256, 0);
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
            for (const auto& op : b.ops) {
                if (op.op != "ktqi_dense") continue;
                const RecParam* iv = rad_fake::param(&op, "int8_verify");
                assert(iv && iv->ival == 0);
            }
            const auto& mdl = bailing_ktq::g_model[0];
            assert(mdl.layers[0].kda.aq_in.min_rows == KTQI_AQ_MIN_ROWS);
            assert(mdl.layers[0].kda.aq_in.op_f16 != 0 &&
                   mdl.layers[0].kda.aq_in.f16_max_rows == KTQI_AQ_MIN_ROWS - 1);
            assert(mdl.layers[0].mlp.aq_down.op_f16 != 0 &&
                   mdl.layers[0].mlp.aq_down.f16_max_rows == KTQI_AQ_MIN_ROWS - 1);
            auto pf64 = rad_fake::kit(b, {}, { 64 }, 64);
            auto v = rad_fake::run_passes(b, bailing_ktq::step, { pf64.get() }, 0, 1);
            CHECK_PASSES(b, v);
            assert(count_issued(b, v[0].get(), "ktqi_actq") == 46);
        }

        /* Invalid int8-verify option is rejected cleanly. */
        RadParam opt_bad{};
        opt_bad.key = "int8-verify";
        opt_bad.kind = RAD_P_STR;
        opt_bad.sval = "invalid";
        m->options = &opt_bad;
        m->n_options = 1;
        {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_E_INVAL);
        }
        m->options = nullptr;
        m->n_options = 0;
    }

    /* 2. KtqNtPrep across Mode::Unfused, Mode::Fg, MlpKTQ, and MoeQKTQ shared gate_up. */
    {
        reg_ling_ktqi(42, false, true);
        for (int l = 2; l < 42; ++l) {
            char nm[96];
            std::snprintf(nm, sizeof nm, "blk.%d.ffn_gate_up_shexp.weight", l);
            V3_ALL_NAMES.push_back(nm);
            V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 96, KTQI_CB_MAD, 1, 1536, 2560, 0 });
        }
        V3_WEIGHTS = V3_ALL.data();
        N_V3 = (int)V3_ALL.size();

        MetaBuild mb;
        RadModelMeta* m = mb.finish(42, false, false);

        /* 2a. TP1 Unfused KDA (35) + MlpKTQ in+down (4) + MoeQKTQ shared (40) = 79 ktqi_nt_prep ops. */
        {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
            ctx.max_seqs = 4;
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
            assert(bailing_ktq::g_model[0].layers[0].kda.prep_in.op != 0 &&
                   bailing_ktq::g_model[0].layers[0].kda.prep_in.planes == 3);
            assert(bailing_ktq::g_model[0].layers[0].mlp.prep_in.op != 0 &&
                   bailing_ktq::g_model[0].layers[0].mlp.prep_in.planes == 2);
            assert(bailing_ktq::g_model[0].layers[2].moe.prep_sh_gu.op != 0 &&
                   bailing_ktq::g_model[0].layers[2].moe.prep_sh_gu.planes == 2);
            auto dc1 = rad_fake::kit(b, { 1 }, {});
            auto ver4 = rad_fake::kit(b, { 4 }, {});
            auto pf32 = rad_fake::kit(b, {}, { 32 }, 32);
            auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                          { dc1.get(), ver4.get(), pf32.get() }, 0, 1);
            CHECK_PASSES(b, v);
            for (int pi : { 0, 1, 2 })
                assert(count_issued(b, v[(size_t)pi].get(), "ktqi_nt_prep") == 79);
        }

        /* 2b. TP2 exact wire keeps 85 ar_rmsnorm at T=4 and issues prep_in/prep_down (79). */
        {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(0, 2, 128, 0);
            ctx.max_seqs = 4;
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
            auto dc1 = rad_fake::kit(b, { 1 }, {});
            auto ver4 = rad_fake::kit(b, { 4 }, {});
            auto v = rad_fake::run_passes(b, bailing_ktq::step, { dc1.get(), ver4.get() }, 0, 2);
            CHECK_PASSES(b, v);
            assert(count_issued(b, v[0].get(), "ar_rmsnorm") == 85);
            assert(count_issued(b, v[0].get(), "ktqi_nt_prep") == 79);
            assert(count_issued(b, v[1].get(), "ar_rmsnorm") == 85);
            assert(count_issued(b, v[1].get(), "ktqi_nt_prep") == 79);
        }

        /* 2c. nt_prep_off test pin disables ktqi_nt_prep cleanly. */
        rad::ktq::ktq_test_pins().nt_prep_off = true;
        {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
            assert(rad_fake::count_op(b, "ktqi_nt_prep") == 0);
        }
        rad::ktq::ktq_test_pins().nt_prep_off = false;
    }

    /* 2d. Mode::Fg with a8g128 on TP2 exact: T=4 keeps 85 ar_rmsnorm + 35 ktqi_nt_prep plain. */
    {
        V3_ALL.clear();
        V3_ALL_NAMES.clear();
        V3_ALL_NAMES.reserve(256);
        V3_ALL.reserve(256);
        const int64_t E = 2560, W = 4096, QW = 6144, FF = 6144, V = 157184;
        auto add = [&](const char* fmt, int l, int64_t rows, int64_t cols, int stacked, int r16 = 0) {
            char nm[96];
            std::snprintf(nm, sizeof nm, fmt, l);
            V3_ALL_NAMES.push_back(nm);
            V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 64, KTQI_CB_MAD, stacked, rows, cols, r16 });
        };
        for (int l = 0; l < 42; ++l) {
            if ((l + 1) % 6 == 0) {
                add("blk.%d.attn_q.weight", l, QW, E, 0);
                add("blk.%d.attn_output.weight", l, E, W, 0);
            } else {
                add("blk.%d.attn_qkv.weight", l, 3 * W, E, 0);
                add("blk.%d.attn_fg.weight", l, 2 * W, E, 1);
                add("blk.%d.attn_output.weight", l, E, W, 0);
            }
            if (l < 2) {
                add("blk.%d.ffn_gate_up.weight", l, 2 * FF, E, 1);
                add("blk.%d.ffn_down.weight", l, E, FF, 0);
            }
        }
        V3_ALL_NAMES.push_back("output.weight");
        V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 96, KTQI_CB_MAD, 0, V, E, 1 });
        V3_WEIGHTS = V3_ALL.data();
        N_V3 = (int)V3_ALL.size();

        MetaBuild mb;
        RadModelMeta* m = mb.finish(42, false, false);
        for (int l = 0; l < 42; ++l) {
            char k[128];
            if ((l + 1) % 6 == 0) {
                std::snprintf(k, sizeof k, "ktq.act.blk.%d.attn_q.weight", l);
                mb.kv(k, "a8g128");
            } else {
                for (const char* sfx : { "attn_qkv", "attn_fg" }) {
                    std::snprintf(k, sizeof k, "ktq.act.blk.%d.%s.weight", l, sfx);
                    mb.kv(k, "a8g128");
                }
            }
        }
        mb.kp.clear();
        mb.vp.clear();
        for (size_t i = 0; i < mb.keys.size(); ++i) {
            mb.kp.push_back(mb.keys[i].c_str());
            mb.vp.push_back(mb.vals[i].c_str());
        }
        m->n_kv = (int)mb.keys.size();
        m->kv_key = mb.kp.data();
        m->kv_val = mb.vp.data();

        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 2, 128, 0);
        ctx.max_seqs = 32;
        assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
        assert(bailing_ktq::g_model[0].layers[0].kda.aq_in.op_f16 == 0);
        assert(bailing_ktq::g_model[0].layers[0].kda.prep_in.op != 0 &&
               bailing_ktq::g_model[0].layers[0].kda.prep_in.min_rows == 2 &&
               bailing_ktq::g_model[0].layers[0].kda.prep_in.max_rows == 16);
        auto dc1 = rad_fake::kit(b, { 1 }, {});
        auto ver4 = rad_fake::kit(b, { 4 }, {});
        auto ver32 = rad_fake::kit(b, { 32 }, {});
        auto v = rad_fake::run_passes(b, bailing_ktq::step,
                                      { dc1.get(), ver4.get(), ver32.get() }, 0, 2);
        CHECK_PASSES(b, v);
        assert(count_issued(b, v[0].get(), "ktqi_actq") == 42);
        assert(count_issued(b, v[0].get(), "ktqi_nt_prep") == 4);
        assert(count_issued(b, v[1].get(), "ar_rmsnorm") == 85);
        assert(count_issued(b, v[1].get(), "ktqi_nt_prep") == 39);
        assert(count_issued(b, v[1].get(), "ktqi_actq") == 0);
        assert(count_issued(b, v[2].get(), "ktqi_actq") == 42);
        assert(count_issued(b, v[2].get(), "ktqi_nt_prep") == 4);
    }

    /* 3. form="f16" AQ on TP1/TP4 (a8g128 + fp8g128/i8g128 + q_lora=256) and aq_f16_off pin. */
    {
        reg_ling_ktqi(6, false, true);
        V3_ALL.push_back({ "blk.5.attn_q_a.weight", 64, KTQI_CB_MAD, 0, 256, 2560, 0 });
        V3_ALL.push_back({ "blk.5.attn_q_b.weight", 64, KTQI_CB_MAD, 0, 6144, 256, 0 });
        V3_WEIGHTS = V3_ALL.data();
        N_V3 = (int)V3_ALL.size();

        MetaBuild mb;
        RadModelMeta* m = mb.finish(6, false, false);
        for (size_t i = 0; i < mb.keys.size(); ++i)
            if (mb.keys[i] == "q_lora_rank") mb.vals[i] = "256";
        mb.kv("ktq.act.blk.0.ffn_down.weight", "fp8g128");
        mb.kv("ktq.act.blk.1.ffn_down.weight", "i8g128");
        mb.kv("ktq.act.blk.5.attn_q_a.weight", "a8g128");
        mb.kv("ktq.act.blk.5.attn_q_b.weight", "fp8g128");
        mb.kp.clear();
        mb.vp.clear();
        for (size_t i = 0; i < mb.keys.size(); ++i) {
            mb.kp.push_back(mb.keys[i].c_str());
            mb.vp.push_back(mb.vals[i].c_str());
        }
        m->n_kv = (int)mb.keys.size();
        m->kv_key = mb.kp.data();
        m->kv_val = mb.vp.data();

        for (int world : { 1, 4 }) {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(0, world, 128, 0);
            ctx.max_seqs = 4;
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
            const auto& mdl = bailing_ktq::g_model[0];
            assert(mdl.layers[0].mlp.aq_down.op_f16 != 0);
            assert(mdl.layers[1].mlp.aq_down.op_f16 != 0);
            assert(mdl.layers[5].attn.aq_in.op_f16 != 0);
            assert(mdl.layers[5].attn.aq_qb.op_f16 != 0);
            auto ver4 = rad_fake::kit(b, { 4 }, {});
            auto v = rad_fake::run_passes(b, bailing_ktq::step, { ver4.get() }, 0, world);
            CHECK_PASSES(b, v);
            assert(count_issued(b, v[0].get(), "ktqi_actq") == 4);
        }

        rad::ktq::ktq_test_pins().aq_f16_off = true;
        {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
            assert(bailing_ktq::g_model[0].layers[0].mlp.aq_down.op_f16 == 0);
            assert(bailing_ktq::g_model[0].layers[5].attn.aq_in.op_f16 == 0);
        }
        rad::ktq::ktq_test_pins().aq_f16_off = false;
    }

    /* 4. RadBuildCtx::calib_dir / calib_layer_lo..hi / calib_tokens parity with BF16 experts. */
    {
        reg_ling_ktqi(42, false, true);
        MetaBuild mb;
        RadModelMeta* m = mb.finish(42, false, false);
        EXPERTS_PLAIN = 1;
        {
            EnvGuard ce("RADIANCE_CALIB_EXPERTS");
            setenv("RADIANCE_CALIB_EXPERTS", "0", 1);
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(0, 2, 128, 0);
            ctx.max_seqs = 4;
            ctx.calib_dir = "/tmp/bailing_calib_dir";
            ctx.calib_layer_lo = 2;
            ctx.calib_layer_hi = 4;
            ctx.calib_tokens = 256;
            assert(bailing_ktq::declare(&b, m, &ctx) == RAD_OK);
            const auto& mdl = bailing_ktq::g_model[0];
            /* calib_dir forces EP (whole experts per rank) instead of width-sharded. */
            assert(mdl.layers[2].moe.c.n_expert == 256);
            assert(mdl.layers[2].moe.c.n_ff_exp == 768);
            assert(mdl.layers[2].moe.op_gram_gu != 0 && mdl.layers[2].moe.op_gram_dn != 0);
            assert(mdl.layers[3].moe.op_gram_gu != 0 && mdl.layers[3].moe.op_gram_dn != 0);
            assert(mdl.layers[4].moe.op_gram_gu == 0 && mdl.layers[4].moe.op_gram_dn == 0);
            assert(mdl.layers[2].moe.c.calib_out_dir() &&
                   std::string(mdl.layers[2].moe.c.calib_out_dir()) == "/tmp/bailing_calib_dir");
            assert(mdl.layers[2].moe.c.calib_rows_goal() == 256);

            auto ver4 = rad_fake::kit(b, { 4 }, {});
            auto v = rad_fake::run_passes(b, bailing_ktq::step, { ver4.get() }, 0, 2);
            CHECK_PASSES(b, v);
            assert(count_issued(b, v[0].get(), "gram_accum") == 4);
        }
        EXPERTS_PLAIN = 0;
    }

    reg_ling_ktqi(42, true, true);
    printf("  -> OK\n");
}

}  /* namespace */

int main() {
    test_flash_probe_and_tp();
    test_mtp_history_gather_covers_the_prompt();
    test_decomp_prefill_conditional();
    test_vl_handling();
    test_tp2_prime_and_tp4_optimizations();
    test_refusals();
    test_shared_experts_ktq_and_fallback();
    test_kda_projection_fusion();
    test_control_vector();
    test_prefetch_beside();
    test_draft_coupling();
    test_m5_hardening_and_ling32();
    test_prefill_hardening();
    test_issue_255_router_f16_adaptive_mla();
    test_int8_records();
    test_issue_396_fused_group_router();
    test_v2130_ntprep_aq_f16_opts_calib();
    assert(radtest::failures().load() == 0);
    printf("bailing_ktq_test: all checks passed\n");
    return 0;
}
