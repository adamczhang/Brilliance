/* qwen4_ktq_test.cpp -- synthetic dummy integration tests for qwen4exp_ktq and
 * qwen4moe_ktq covering:
 *   1. Qwen4-MoE (huggingface/transformers#51678 defaults: 2048 hidden, 16Q/2KV, 512E x 512
 *      top-10, indexer_head_dim=256, hc_lowrank=320, layer_types="indexed_attention") on TP1/TP2/TP4.
 *   2. Qwen4-35B-A3B-1118 (sgl-amd-mono#227: 2048 hidden, 16Q/2KV, 256E x 512 top-8,
 *      indexer_head_dim=128, hc_lowrank=256, output_gate_type="sigmoid", PLE on layer 2, MTP head)
 *      on TP1/TP2/TP4.
 *   3. Qwen3.8-Flash-Next (2560 hidden, 24Q/2KV, 512E x 640 top-10, hc_lowrank=320) verifying
 *      expert-parallel fallback at TP2 when 640 does not divide evenly by 128 * world.
 *   4. Optional QSA disabled mode (dense kv_block=16).
 *   5. Refusal tests for invalid metadata and non-KTQ routed experts.
 */
#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include "ktqi_encoding.h"
#include "rad_test.h"

#include <cstring>
#include <string>
#include <vector>

namespace {

int     TEST_EXPERTS_PLAIN = 0;
int     TEST_MTP_PLAIN     = 0;
int     TEST_DENSE_KTQ    = 1;
int     TEST_SHARED_KTQ   = 0;
int     TEST_TRUNK_I8     = 0;   /* 1: w8h fused ssm_inz; 2: w8h split ssm_qkv/z */
int     TEST_PURE_SSM_AB  = 0;   /* 0: split ssm_a/b; 1: fused BF16 ssm_ab; 2: rad-convert (neither) */
int     TEST_HEAD_KTQ     = 0;
int     TEST_HEAD_I8      = 0;
int64_t TEST_N_EMBD        = 2048;
int64_t TEST_N_FF_EXP      = 512;
int64_t TEST_N_FF_SHEXP    = 512;
int64_t TEST_N_FF_DENSE    = 12288;
int64_t TEST_Q_DIM         = 4096;
int64_t TEST_KV_DIM        = 512;
int64_t TEST_GDN_CONV_DIM  = 8192;
int64_t TEST_GDN_V_DIM     = 4096;
int64_t TEST_GDN_NV        = 32;

int test_weight_encoding(RadBuilder* b, const char* source, RadEncoding* out,
                         int64_t* shape, uint32_t* rank) {
    if (!source) return rad_weight_encoding(b, source, out, shape, rank);
    if (std::strncmp(source, "dflash.", 7) == 0)
        return rad_weight_encoding(b, source, out, shape, rank);

    auto ret_ktq = [&](int64_t rows, int64_t cols, int stacked, int m) -> int {
        if (shape) { shape[0] = rows; shape[1] = cols; }
        if (rank) *rank = 2;
        return ktqi_encoding_make(m, KTQI_CB_MAD, stacked, rows, cols, out);
    };
    auto ret_bf16 = [&](int64_t rows, int64_t cols) -> int {
        *out = rad_enc_plain(RAD_BF16);
        if (shape) { shape[0] = rows; shape[1] = cols; }
        if (rank) *rank = 2;
        return RAD_OK;
    };
    auto ret_w8h = [&](int64_t rows, int64_t cols) -> int {
        *out = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
        std::strncpy(out->transform, "fwht128", RAD_ENC_STR - 1);
        if (shape) { shape[0] = rows; shape[1] = cols; }
        if (rank) *rank = 2;
        return RAD_OK;
    };
    auto ret_w8 = [&](int64_t rows, int64_t cols) -> int {
        *out = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
        if (shape) { shape[0] = rows; shape[1] = cols; }
        if (rank) *rank = 2;
        return RAD_OK;
    };
    auto ret_fp8 = [&](int64_t rows, int64_t cols, int64_t grp) -> int {
        *out = rad_enc_affine(RAD_F8E4M3, RAD_F32, 1, grp);
        if (shape) { shape[0] = rows; shape[1] = cols; }
        if (rank) *rank = 2;
        return RAD_OK;
    };

    const bool is_mtp_layer = TEST_MTP_PLAIN && std::strncmp(source, "blk.4.", 6) == 0;

    /* Routed experts: KTQ (format 15) unless refusal or BF16-MTP test asks for plain BF16. */
    if (std::strstr(source, ".ffn_gate_up_exps.")) {
        return (TEST_EXPERTS_PLAIN || is_mtp_layer)
                   ? ret_bf16(2 * TEST_N_FF_EXP, TEST_N_EMBD)
                   : ret_ktq(2 * TEST_N_FF_EXP, TEST_N_EMBD, 1, 56);
    }
    if (std::strstr(source, ".ffn_down_exps.")) {
        return (TEST_EXPERTS_PLAIN || is_mtp_layer)
                   ? ret_bf16(TEST_N_EMBD, TEST_N_FF_EXP)
                   : ret_ktq(TEST_N_EMBD, TEST_N_FF_EXP, 0, 64);
    }

    /* Hybrid rotated int8 trunk (TEST_TRUNK_I8 == 1 fused ssm_inz, 2 split ssm_qkv/z). */
    if (TEST_TRUNK_I8 && !is_mtp_layer) {
        if (std::strstr(source, "_hc_down.weight")) return ret_fp8(256, 4 * TEST_N_EMBD, 128);
        if (std::strstr(source, "_hc_up.weight"))   return ret_fp8(4 * TEST_N_EMBD, 256, 64);
        if (std::strstr(source, ".ple_key.weight"))   return ret_w8h(4 * TEST_N_EMBD, TEST_N_EMBD);
        if (std::strstr(source, ".ple_value.weight")) return ret_w8h(TEST_N_EMBD, TEST_N_EMBD);
        if (std::strstr(source, ".attn_qg.weight"))   return ret_w8h(2 * TEST_Q_DIM, TEST_N_EMBD);
        if (std::strstr(source, ".attn_k.weight") || std::strstr(source, ".attn_v.weight"))
            return ret_w8h(TEST_KV_DIM, TEST_N_EMBD);
        if (std::strstr(source, ".attn_output.weight")) return ret_w8h(TEST_N_EMBD, TEST_Q_DIM);
        if (std::strstr(source, ".ssm_inz.weight")) {
            if (TEST_TRUNK_I8 == 1)
                return ret_w8h(TEST_GDN_CONV_DIM + TEST_GDN_V_DIM, TEST_N_EMBD);
            return RAD_E_NOTFOUND;
        }
        if (std::strstr(source, ".ssm_qkv.weight")) {
            if (TEST_TRUNK_I8 == 2) return ret_w8h(TEST_GDN_CONV_DIM, TEST_N_EMBD);
            return RAD_E_NOTFOUND;
        }
        if (std::strstr(source, ".ssm_z.weight")) {
            if (TEST_TRUNK_I8 == 2) return ret_w8h(TEST_GDN_V_DIM, TEST_N_EMBD);
            return RAD_E_NOTFOUND;
        }
        if (std::strstr(source, ".ssm_ab.weight"))
            return ret_bf16(2 * TEST_GDN_NV, TEST_N_EMBD);
        if (std::strstr(source, ".ssm_out.weight"))
            return ret_w8h(TEST_N_EMBD, TEST_GDN_V_DIM);
        if (std::strstr(source, ".ffn_gate_up_shexp.weight"))
            return ret_w8h(2 * TEST_N_FF_SHEXP, TEST_N_EMBD);
        if (std::strstr(source, ".ffn_down_shexp.weight"))
            return ret_w8h(TEST_N_EMBD, TEST_N_FF_SHEXP);
        if (std::strstr(source, ".ffn_gate_shexp"))
            return ret_bf16(1, TEST_N_EMBD);
        if (std::strstr(source, ".qsa_qk.weight"))
            return ret_bf16(5 * 128, TEST_N_EMBD);
    }

    /* Shared expert: KTQ when TEST_SHARED_KTQ, else BF16. */
    if (std::strstr(source, ".ffn_gate_up_shexp"))
        return TEST_SHARED_KTQ ? ret_ktq(2 * TEST_N_FF_SHEXP, TEST_N_EMBD, 1, 64)
                               : ret_bf16(2 * TEST_N_FF_SHEXP, TEST_N_EMBD);
    if (std::strstr(source, ".ffn_down_shexp"))
        return TEST_SHARED_KTQ ? ret_ktq(TEST_N_EMBD, TEST_N_FF_SHEXP, 0, 64)
                               : ret_bf16(TEST_N_EMBD, TEST_N_FF_SHEXP);
    if (std::strstr(source, ".ffn_gate_shexp"))
        return ret_bf16(1, TEST_N_EMBD);

    /* Dense trunk projections: KTQ when TEST_DENSE_KTQ (except BF16 MTP test), else BF16. */
    if (TEST_DENSE_KTQ && !is_mtp_layer) {
        if (std::strstr(source, ".attn_qg.weight"))
            return ret_ktq(2 * TEST_Q_DIM, TEST_N_EMBD, 0, 80);
        if (std::strstr(source, ".attn_k.weight") || std::strstr(source, ".attn_v.weight"))
            return ret_ktq(TEST_KV_DIM, TEST_N_EMBD, 0, 80);
        if (std::strstr(source, ".attn_output.weight"))
            return ret_ktq(TEST_N_EMBD, TEST_Q_DIM, 0, 80);
        if (std::strstr(source, ".ssm_qkv.weight"))
            return ret_ktq(TEST_GDN_CONV_DIM, TEST_N_EMBD, 0, 80);
        if (std::strstr(source, ".ssm_z.weight"))
            return ret_ktq(TEST_GDN_V_DIM, TEST_N_EMBD, 0, 80);
        if (std::strstr(source, ".ssm_out.weight"))
            return ret_ktq(TEST_N_EMBD, TEST_GDN_V_DIM, 0, 80);
        if (std::strstr(source, ".ffn_gate_up.weight"))
            return ret_ktq(2 * TEST_N_FF_DENSE, TEST_N_EMBD, 1, 64);
        if (std::strstr(source, ".ffn_down.weight"))
            return ret_ktq(TEST_N_EMBD, TEST_N_FF_DENSE, 0, 64);
    }
    if (std::strstr(source, ".ssm_ab.weight")) {
        if (TEST_PURE_SSM_AB == 1)
            return ret_bf16(2 * TEST_GDN_NV, TEST_N_EMBD);
        return RAD_E_NOTFOUND;
    }
    if (std::strstr(source, ".ssm_a.") || std::strstr(source, ".ssm_b.")) {
        if (TEST_PURE_SSM_AB == 0)
            return ret_bf16(TEST_GDN_NV, TEST_N_EMBD);
        return RAD_E_NOTFOUND;
    }
    if (TEST_HEAD_KTQ && std::strcmp(source, "output.weight") == 0)
        return ret_ktq(248320, TEST_N_EMBD, 0, 128);
    if (TEST_HEAD_I8 && std::strcmp(source, "output.weight") == 0)
        return ret_w8(248320, TEST_N_EMBD);

    return rad_weight_encoding(b, source, out, shape, rank);
}

}  /* namespace */

#define rad_weight_encoding test_weight_encoding
#include "../qwen4_ktq.cpp"
#undef rad_weight_encoding

#undef QWEN4_KTQ_NS
#undef QWEN4_KTQ_ARCH_ID
#undef QWEN4_KTQ_META_PREFIX
#undef QWEN4_KTQ_DESC
#define rad_weight_encoding test_weight_encoding
#define QWEN4_KTQ_NS qwen4moe_ktq
#define QWEN4_KTQ_ARCH_ID "qwen4moe"
#define QWEN4_KTQ_META_PREFIX "qwen4moe"
#define QWEN4_KTQ_DESC "Qwen4-MoE test build"
#include "../qwen4_ktq.cpp"
#undef QWEN4_KTQ_DESC
#undef QWEN4_KTQ_META_PREFIX
#undef QWEN4_KTQ_ARCH_ID
#undef QWEN4_KTQ_NS
#undef rad_weight_encoding

#undef QWEN4_KTQ_DENSE
#define rad_weight_encoding test_weight_encoding
#define QWEN4_KTQ_DENSE 1
#define QWEN4_KTQ_NS qwen4_ktq
#define QWEN4_KTQ_ARCH_ID "qwen4"
#define QWEN4_KTQ_META_PREFIX "qwen4"
#define QWEN4_KTQ_DESC "Qwen4 dense test build"
#include "../qwen4_ktq.cpp"
#undef QWEN4_KTQ_DESC
#undef QWEN4_KTQ_META_PREFIX
#undef QWEN4_KTQ_ARCH_ID
#undef QWEN4_KTQ_NS
#undef QWEN4_KTQ_DENSE
#undef rad_weight_encoding

namespace {

struct MetaVec {
    std::vector<std::string> keys;
    std::vector<std::string> vals;
    std::vector<const char*> kptrs;
    std::vector<const char*> vptrs;

    void add(const char* k, const char* v) {
        keys.emplace_back(k);
        vals.emplace_back(v);
    }

    RadModelMeta build(const char* arch_id, int64_t n_layer, int64_t n_embd,
                       int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                       int64_t n_ff, int64_t n_vocab = 248320) {
        kptrs.clear();
        vptrs.clear();
        for (size_t i = 0; i < keys.size(); ++i) {
            kptrs.push_back(keys[i].c_str());
            vptrs.push_back(vals[i].c_str());
        }
        RadModelMeta m{};
        m.arch_id     = arch_id;
        m.quant       = "ktq";
        m.n_layers    = n_layer;
        m.n_embd      = n_embd;
        m.n_head      = n_head;
        m.n_head_kv   = n_head_kv;
        m.head_dim    = head_dim;
        m.n_ff        = n_ff;
        m.n_vocab     = n_vocab;
        m.rms_eps     = 1e-6f;
        m.rope_theta  = 10000000.0f;
        m.rope_scale  = 1.0f;
        m.n_kv        = (int)kptrs.size();
        m.kv_key      = kptrs.data();
        m.kv_val      = vptrs.data();
        return m;
    }
};

RadBuildCtx make_ctx(int rank = 0, int world = 1, int max_spec = 0) {
    RadBuildCtx c{};
    c.rank       = rank;
    c.world_size = world;
    c.max_tok    = 64;
    c.max_seqs   = 4;
    c.max_ctx    = 8192;
    c.max_spec   = max_spec;
    c.kv_dtype   = RAD_BF16;
    return c;
}

bool has_op(const RadBuilder& fb, const char* op_name) {
    for (const auto& o : fb.ops)
        if (o.op == op_name) return true;
    return false;
}

int count_op(const RadBuilder& fb, const char* op_name) {
    int n = 0;
    for (const auto& o : fb.ops)
        if (o.op == op_name) ++n;
    return n;
}

/* ktqi_dense declarations whose int8_verify parameter (ktq_kernel_opts.h: qwen4_ktq's default, on) is not `want` */
int count_ktqi_dense_int8_verify_not(const RadBuilder& fb, long long want) {
    int n = 0;
    for (const auto& o : fb.ops) {
        if (o.op != "ktqi_dense") continue;
        long long v = -1;
        for (const auto& p : o.p) if (p.key == "int8_verify") v = p.ival;
        n += v != want;
    }
    return n;
}

void run_dummy_step(RadBuilder& fb, int64_t n_tok, int phase, int max_ctx_len,
                    void (*step_fn)(RadCtx*, const RadBatch*),
                    uint64_t (*pk_fn)(RadCtx*, const RadBatch*, const int32_t*) = nullptr,
                    uint64_t* out_pk = nullptr) {
    RadCtx ctx{};
    ctx.b = &fb;
    ctx.rank = 0;
    ctx.world = 1;
    ctx.slot_base = 0;
    std::vector<int32_t> tok_ids((size_t)n_tok, 42);
    std::vector<int32_t> pos((size_t)n_tok);
    std::vector<int32_t> slots((size_t)n_tok);
    for (int64_t i = 0; i < n_tok; ++i) {
        pos[(size_t)i] = max_ctx_len + (int32_t)i;
        slots[(size_t)i] = (int32_t)i;
    }
    int32_t cu[2] = { 0, (int32_t)n_tok };
    int32_t ctx_lens[1] = { max_ctx_len };
    int32_t seqused[1] = { max_ctx_len + (int32_t)n_tok };
    int32_t btable[16] = { 0, 1, 2, 3 };
    int32_t sidx[1] = { 0 };
    int32_t num_acc[1] = { 1 };
    int32_t out_ids[1] = { (int32_t)(n_tok - 1) };

    std::vector<RadKVGroupBatch> kvb;
    std::vector<int32_t> used_max;
    for (size_t g = 0; g < fb.kv_groups.size(); ++g) {
        RadKVGroupBatch kb{};
        kb.group = (rad_kvgroup)(g + 1);
        kb.slot_mapping = slots.data();
        kb.block_table = btable;
        kb.block_table_pitch = 4;
        kb.seqused = seqused;
        kb.state_index = sidx;
        kb.state_index_pitch = 1;
        kvb.push_back(kb);
        used_max.push_back(seqused[0]);
    }

    RadBatch batch{};
    batch.n_tok        = n_tok;
    batch.n_seq        = 1;
    batch.n_out        = 1;
    batch.phase        = phase;
    batch.max_q_len    = (int32_t)n_tok;
    batch.max_ctx_len  = max_ctx_len;
    batch.token_ids    = tok_ids.data();
    batch.positions    = pos.data();
    batch.cu_seqlens   = cu;
    batch.ctx_lens     = ctx_lens;
    batch.num_accepted = num_acc;
    batch.out_ids      = out_ids;
    batch.kv           = kvb.data();
    batch.n_kv_groups  = (int)kvb.size();
    batch.kv_used_max_h = used_max.data();

    if (pk_fn && out_pk) *out_pk = pk_fn(&ctx, &batch, used_max.data());
    step_fn(&ctx, &batch);
}

}  /* namespace */

/* 1. Qwen4-MoE (huggingface/transformers#51678 defaults) across TP1, TP2, TP4. */
TEST(qwen4moe_pr51678_defaults_declare_and_step_tp1_tp2_tp4) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_DENSE_KTQ    = 1;
    TEST_N_EMBD        = 2048;
    TEST_N_FF_EXP      = 512;
    TEST_N_FF_SHEXP    = 512;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    MetaVec mv;
    mv.add("hc_count", "4");
    mv.add("hc_lowrank", "320");
    mv.add("partial_rotary_factor", "0.25");
    mv.add("layer_types",
           "[\"linear_attention\",\"linear_attention\",\"linear_attention\",\"indexed_attention\"]");
    mv.add("linear_num_key_heads", "16");
    mv.add("linear_num_value_heads", "32");
    mv.add("linear_key_head_dim", "128");
    mv.add("linear_value_head_dim", "128");
    mv.add("linear_conv_kernel_dim", "4");
    mv.add("output_gate_type", "sigmoid");
    mv.add("num_experts", "512");
    mv.add("num_experts_per_tok", "10");
    mv.add("shared_expert_intermediate_size", "512");
    mv.add("norm_topk_prob", "1");
    mv.add("indexer_n_heads", "4");
    mv.add("indexer_kv_heads", "1");
    mv.add("indexer_head_dim", "256");
    mv.add("indexer_budget", "2048");
    mv.add("indexer_compress_ratio", "4");

    const RadModelMeta meta = mv.build("qwen4moe", /*n_layer=*/4, 2048, 16, 2, 256, 512);

    for (int world : {1, 2, 4}) {
        RadBuilder fb;
        const RadBuildCtx ctx = make_ctx(0, world, 0);
        const int rc = qwen4moe_ktq::declare(&fb, &meta, &ctx);
        REQUIRE_EQ(rc, RAD_OK);

        /* Verify width-sharded TP on 512-wide KTQ experts: 512 / world per rank. */
        const auto& m = qwen4moe_ktq::g_model[0];
        CHECK_EQ(m.moecfg.n_expert, 512LL);
        CHECK_EQ(m.moecfg.n_ff_exp, 512LL / world);
        CHECK_EQ(m.moecfg.expert_base, 0LL);
        CHECK(m.has_qsa);
        CHECK_EQ(m.qsacfg.head_dim, 256LL);
        CHECK_EQ(m.g.gqa(), world == 4 ? 4LL : 8LL);

        CHECK(has_op(fb, "hc_enter"));
        CHECK(has_op(fb, "hc_read"));
        CHECK(has_op(fb, "hc_write"));
        CHECK(has_op(fb, "ktqi_dense"));
        CHECK_EQ(count_ktqi_dense_int8_verify_not(fb, 1), 0);   /* INT8 VERIFY on by default for Qwen4 */
        CHECK(has_op(fb, "moe_ktq_gate_up"));
        CHECK(has_op(fb, "moe_ktq_down"));
        CHECK(has_op(fb, "qsa_score"));
        CHECK(has_op(fb, "qsa_select"));
        CHECK(has_op(fb, "gdn_recurrent_update"));

        /* Step decode (below and above QSA exactness bound 2051) and prefill. */
        uint64_t pk_lo = 0, pk_hi = 0, pk_pre = 0;
        run_dummy_step(fb, 1, RAD_PHASE_DECODE, 64, qwen4moe_ktq::step,
                       qwen4moe_ktq::pass_key, &pk_lo);
        run_dummy_step(fb, 1, RAD_PHASE_DECODE, 4096, qwen4moe_ktq::step,
                       qwen4moe_ktq::pass_key, &pk_hi);
        run_dummy_step(fb, 8, RAD_PHASE_PREFILL, 0, qwen4moe_ktq::step,
                       qwen4moe_ktq::pass_key, &pk_pre);
        CHECK(pk_lo != 0);
        CHECK(pk_hi != 0);
        CHECK(pk_lo != pk_hi);   /* Exactness side bit toggles across budget + ratio - 1. */
        CHECK(pk_pre != 0);      /* Generalized pass_key accepts gqa=8 (TP1/2) and gqa=4 (TP4). */
    }
}

/* 2. Qwen4-35B-A3B-1118 (sgl-amd-mono#227) with PLE on layer 2 + MTP draft head. */
TEST(qwen4exp_pr227_35b_a3b_with_ple_and_mtp_tp1_tp2_tp4) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_DENSE_KTQ    = 1;
    TEST_N_EMBD        = 2048;
    TEST_N_FF_EXP      = 512;
    TEST_N_FF_SHEXP    = 512;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    MetaVec mv;
    mv.add("hc_count", "4");
    mv.add("hc_lowrank", "256");
    mv.add("partial_rotary_factor", "0.25");
    mv.add("full_attention_interval", "4");
    mv.add("linear_num_key_heads", "16");
    mv.add("linear_num_value_heads", "32");
    mv.add("linear_key_head_dim", "128");
    mv.add("linear_value_head_dim", "128");
    mv.add("linear_conv_kernel_dim", "4");
    mv.add("output_gate_type", "sigmoid");
    mv.add("num_experts", "256");
    mv.add("num_experts_per_tok", "8");
    mv.add("shared_expert_intermediate_size", "512");
    mv.add("indexer_n_heads", "4");
    mv.add("indexer_kv_heads", "1");
    mv.add("indexer_head_dim", "128");
    mv.add("indexer_budget", "2048");
    mv.add("indexer_compress_ratio", "4");
    mv.add("ple_layer_ids", "[2]");
    mv.add("ple_embed_dim", "2048");
    mv.add("ple_conv_kernel_size", "4");
    mv.add("ngram_size", "3");
    mv.add("heads_per_ngram", "8");
    mv.add("ngram_vocab_size_base", "1024");
    mv.add("make_ngram_vocab_size_divisible_by", "128");
    mv.add("split_ngram_parts", "4");
    mv.add("eos_token_id", "248044");
    mv.add("mtp_num_hidden_layers", "1");

    const RadModelMeta meta = mv.build("qwen4exp", /*n_layer=*/4, 2048, 16, 2, 256, 512);

    for (int world : {1, 2, 4}) {
        RadBuilder fb;
        const RadBuildCtx ctx = make_ctx(0, world, /*max_spec=*/3);
        const int rc = qwen4exp_ktq::declare(&fb, &meta, &ctx);
        REQUIRE_EQ(rc, RAD_OK);

        const auto& m = qwen4exp_ktq::g_model[0];
        CHECK_EQ(m.ples.size(), (size_t)1);
        CHECK_EQ(m.ples[0].layer, 1LL);   /* 1-indexed [2] -> 0-indexed layer 1 */
        CHECK(m.have_mtp);
        CHECK_EQ(m.qsacfg.head_dim, 128LL);
        CHECK(has_op(fb, "ngram_ids"));
        CHECK(has_op(fb, "ple_gate"));
        CHECK(has_op(fb, "ple_conv"));
        CHECK(has_op(fb, "mtp_enter"));

        run_dummy_step(fb, 1, RAD_PHASE_DECODE, 32, qwen4exp_ktq::step);
    }
}

/* 3. Qwen3.8-Flash-Next (2560 hidden, 24Q/2KV, 512E x 640 top-10): EP fallback at TP2. */
TEST(qwen4exp_flash_next_ep_fallback_at_tp2) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_DENSE_KTQ    = 1;
    TEST_N_EMBD        = 2560;
    TEST_N_FF_EXP      = 640;
    TEST_N_FF_SHEXP    = 640;
    TEST_Q_DIM         = 6144;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 10240;
    TEST_GDN_V_DIM     = 6144;
    TEST_GDN_NV        = 48;

    MetaVec mv;
    mv.add("hc_count", "4");
    mv.add("hc_lowrank", "320");
    mv.add("partial_rotary_factor", "0.25");
    mv.add("full_attention_interval", "4");
    mv.add("linear_num_key_heads", "16");
    mv.add("linear_num_value_heads", "48");
    mv.add("linear_key_head_dim", "128");
    mv.add("linear_value_head_dim", "128");
    mv.add("linear_conv_kernel_dim", "4");
    mv.add("output_gate_type", "sigmoid");
    mv.add("num_experts", "512");
    mv.add("num_experts_per_tok", "10");
    mv.add("shared_expert_intermediate_size", "640");
    mv.add("indexer_n_heads", "4");
    mv.add("indexer_kv_heads", "1");
    mv.add("indexer_head_dim", "128");
    mv.add("indexer_budget", "2048");
    mv.add("indexer_compress_ratio", "4");

    const RadModelMeta meta = mv.build("qwen4exp", /*n_layer=*/4, 2560, 24, 2, 256, 640);

    RadBuilder fb;
    const RadBuildCtx ctx = make_ctx(/*rank=*/1, /*world=*/2, 0);
    const int rc = qwen4exp_ktq::declare(&fb, &meta, &ctx);
    REQUIRE_EQ(rc, RAD_OK);

    const auto& m = qwen4exp_ktq::g_model[1];
    /* 640 % (128 * 2) != 0 -> automatic whole-expert EP: rank 1 owns [256, 512) at full 640. */
    CHECK_EQ(m.moecfg.n_expert, 256LL);
    CHECK_EQ(m.moecfg.expert_base, 256LL);
    CHECK_EQ(m.moecfg.n_ff_exp, 640LL);
    CHECK_EQ(m.g.gqa(), 12LL);

    /* RADIANCE_EXPERTS_WHOLE=1 forces whole-expert EP even when width divides 128 * world. */
    {
        TEST_N_FF_EXP = 512;
        TEST_N_FF_SHEXP = 512;
        MetaVec mv2;
        mv2.add("hc_count", "4");
        mv2.add("hc_lowrank", "320");
        mv2.add("partial_rotary_factor", "0.25");
        mv2.add("full_attention_interval", "4");
        mv2.add("linear_num_key_heads", "16");
        mv2.add("linear_num_value_heads", "48");
        mv2.add("linear_key_head_dim", "128");
        mv2.add("linear_value_head_dim", "128");
        mv2.add("linear_conv_kernel_dim", "4");
        mv2.add("output_gate_type", "sigmoid");
        mv2.add("num_experts", "16");
        mv2.add("num_experts_per_tok", "4");
        mv2.add("shared_expert_intermediate_size", "512");
        const RadModelMeta meta_w = mv2.build("qwen4exp", /*n_layer=*/4, 2560, 24, 2, 256, 512);
        setenv("RADIANCE_EXPERTS_WHOLE", "1", 1);
        RadBuilder fb_w;
        const int rc_w = qwen4exp_ktq::declare(&fb_w, &meta_w, &ctx);
        unsetenv("RADIANCE_EXPERTS_WHOLE");
        REQUIRE_EQ(rc_w, RAD_OK);
        const auto& mw = qwen4exp_ktq::g_model[1];
        CHECK_EQ(mw.moecfg.n_expert, 8LL);
        CHECK_EQ(mw.moecfg.expert_base, 8LL);
        CHECK_EQ(mw.moecfg.n_ff_exp, 512LL);
    }

    /* Odd experts per rank under EP is refused upfront with RAD_E_INVAL. */
    {
        TEST_N_FF_EXP = 640;
        TEST_N_FF_SHEXP = 640;
        MetaVec mv3;
        mv3.add("hc_count", "4");
        mv3.add("hc_lowrank", "320");
        mv3.add("partial_rotary_factor", "0.25");
        mv3.add("full_attention_interval", "4");
        mv3.add("linear_num_key_heads", "16");
        mv3.add("linear_num_value_heads", "48");
        mv3.add("linear_key_head_dim", "128");
        mv3.add("linear_value_head_dim", "128");
        mv3.add("linear_conv_kernel_dim", "4");
        mv3.add("output_gate_type", "sigmoid");
        mv3.add("num_experts", "6");
        mv3.add("num_experts_per_tok", "2");
        mv3.add("shared_expert_intermediate_size", "640");
        const RadModelMeta meta_odd = mv3.build("qwen4exp", /*n_layer=*/4, 2560, 24, 2, 256, 640);
        RadBuilder fb_odd;
        const int rc_odd = qwen4exp_ktq::declare(&fb_odd, &meta_odd, &ctx);
        CHECK_EQ(rc_odd, RAD_E_INVAL);
    }
}

/* 4. Qwen4-Exp with QSA fields omitted: dense attention with kv_block=16 and no QSA ops. */
TEST(qwen4exp_without_qsa_uses_dense_block_16) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_DENSE_KTQ    = 0;   /* Also verify BF16 dense trunk + KTQ routed experts mix. */
    TEST_N_EMBD        = 2048;
    TEST_N_FF_EXP      = 512;
    TEST_N_FF_SHEXP    = 512;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    MetaVec mv;
    mv.add("hc_count", "4");
    mv.add("hc_lowrank", "320");
    mv.add("partial_rotary_factor", "0.25");
    mv.add("full_attention_interval", "4");
    mv.add("linear_num_key_heads", "16");
    mv.add("linear_num_value_heads", "32");
    mv.add("linear_key_head_dim", "128");
    mv.add("linear_value_head_dim", "128");
    mv.add("linear_conv_kernel_dim", "4");
    mv.add("num_experts", "64");
    mv.add("num_experts_per_tok", "8");
    mv.add("shared_expert_intermediate_size", "512");

    const RadModelMeta meta = mv.build("qwen4exp", /*n_layer=*/4, 2048, 16, 2, 256, 512);
    RadBuilder fb;
    const RadBuildCtx ctx = make_ctx(0, 1, 0);
    const int rc = qwen4exp_ktq::declare(&fb, &meta, &ctx);
    REQUIRE_EQ(rc, RAD_OK);

    const auto& m = qwen4exp_ktq::g_model[0];
    CHECK(!m.has_qsa);
    CHECK_EQ(count_op(fb, "qsa_score"), 0);
    CHECK_EQ(m.layers[3].attn.kv_block, (int64_t)rad::arch::RAD_KV_BLOCK);
    CHECK(std::strcmp(m.gcfg.act, "silu") == 0);   /* output_gate_type omitted -> hidden_act silu */

    /* Non-QSA rotated i4r and i6r KV cache must select kv_block=4 (trunk + MTP) and validate gqa. */
    mv.add("mtp_num_hidden_layers", "1");
    const RadModelMeta meta_mtp = mv.build("qwen4exp", /*n_layer=*/4, 2048, 16, 2, 256, 512);
    for (uint32_t kdt : { (uint32_t)RAD_I4R, (uint32_t)RAD_I6R }) {
        RadBuilder rb;
        rb.kv_block = 4;
        RadBuildCtx rctx = make_ctx(0, 1, 2);
        rctx.kv_dtype = kdt;
        REQUIRE_EQ(qwen4exp_ktq::declare(&rb, &meta_mtp, &rctx), RAD_OK);
        const auto& rm = qwen4exp_ktq::g_model[0];
        CHECK(!rm.has_qsa);
        CHECK_EQ(rm.layers[3].attn.kv_block, 4LL);
        CHECK_EQ(rm.mtp.attn.kv_block, 4LL);
    }

    /* Unsupported gqa (e.g. 16Q/8KV -> gqa=2) must be refused for i4r and i6r. */
    const RadModelMeta meta_bad_gqa = mv.build("qwen4exp", /*n_layer=*/4, 2048, 16, 8, 256, 512);
    for (uint32_t kdt : { (uint32_t)RAD_I4R, (uint32_t)RAD_I6R }) {
        RadBuilder rb;
        RadBuildCtx rctx = make_ctx(0, 1, 0);
        rctx.kv_dtype = kdt;
        CHECK_EQ(qwen4exp_ktq::declare(&rb, &meta_bad_gqa, &rctx), RAD_E_UNSUPPORTED);
    }
}

/* 5. Refusal tests: invalid configs and non-KTQ routed experts are rejected cleanly. */
TEST(invalid_configs_and_plain_experts_are_refused) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_DENSE_KTQ    = 1;
    TEST_N_EMBD        = 2048;
    TEST_N_FF_EXP      = 512;
    TEST_N_FF_SHEXP    = 512;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    auto base_mv = []() {
        MetaVec mv;
        mv.add("hc_count", "4");
        mv.add("hc_lowrank", "320");
        mv.add("partial_rotary_factor", "0.25");
        mv.add("full_attention_interval", "4");
        mv.add("linear_num_key_heads", "16");
        mv.add("linear_num_value_heads", "32");
        mv.add("linear_key_head_dim", "128");
        mv.add("linear_value_head_dim", "128");
        mv.add("linear_conv_kernel_dim", "4");
        mv.add("num_experts", "64");
        mv.add("num_experts_per_tok", "8");
        mv.add("shared_expert_intermediate_size", "512");
        return mv;
    };

    const RadBuildCtx ctx = make_ctx(0, 1, 0);

    /* (a) hc_count <= 1 refused. */
    {
        MetaVec mv;
        mv.add("hc_count", "1");
        mv.add("hc_lowrank", "320");
        const RadModelMeta meta = mv.build("qwen4moe", 4, 2048, 16, 2, 256, 512);
        RadBuilder fb;
        CHECK_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx),
                 RAD_E_INVAL);
    }

    /* (b) Unsupported output_gate_type refused. */
    {
        MetaVec mv = base_mv();
        mv.add("output_gate_type", "gelu");
        const RadModelMeta meta = mv.build("qwen4moe", 4, 2048, 16, 2, 256, 512);
        RadBuilder fb;
        CHECK_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx),
                 RAD_E_INVAL);
    }

    /* (c) Unsupported layer_types entry refused. */
    {
        MetaVec mv = base_mv();
        mv.add("layer_types",
               "[\"linear_attention\",\"linear_attention\",\"linear_attention\",\"bogus_attn\"]");
        const RadModelMeta meta = mv.build("qwen4moe", 4, 2048, 16, 2, 256, 512);
        RadBuilder fb;
        CHECK_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx),
                 RAD_E_INVAL);
    }

    /* (d) QSA indexer_kv_heads != 1 refused. */
    {
        MetaVec mv = base_mv();
        mv.add("indexer_n_heads", "4");
        mv.add("indexer_kv_heads", "2");
        mv.add("indexer_head_dim", "256");
        mv.add("indexer_budget", "2048");
        mv.add("indexer_compress_ratio", "4");
        const RadModelMeta meta = mv.build("qwen4moe", 4, 2048, 16, 2, 256, 512);
        RadBuilder fb;
        CHECK_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx),
                 RAD_E_INVAL);
    }

    /* (e) PLE placed on a full/indexed attention layer (1-indexed layer 4) refused. */
    {
        MetaVec mv = base_mv();
        mv.add("ple_layer_ids", "[4]");
        const RadModelMeta meta = mv.build("qwen4moe", 4, 2048, 16, 2, 256, 512);
        RadBuilder fb;
        CHECK_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx),
                 RAD_E_INVAL);
    }

    /* (f) Non-KTQ (plain BF16) routed experts refused with RAD_E_DTYPE. */
    {
        TEST_EXPERTS_PLAIN = 1;
        MetaVec mv = base_mv();
        const RadModelMeta meta = mv.build("qwen4moe", 4, 2048, 16, 2, 256, 512);
        RadBuilder fb;
        CHECK_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx),
                 RAD_E_DTYPE);
        TEST_EXPERTS_PLAIN = 0;
    }
}

/* ----------------------------------------------------------------------------
 * Test 6: Qwen4 dense (huggingface/transformers#51678 Qwen4TextConfig defaults:
 * hidden=2048, intermediate=12288, 16Q/2KV, head_dim=256, indexer_n_heads=16,
 * indexer_head_dim=256, hc_count=4, hc_lowrank=320) on TP1/TP2/TP4 + MTP + refusals.
 * ---------------------------------------------------------------------------- */
TEST(qwen4_dense_pr51678_tp1_tp2_tp4_and_mtp) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_DENSE_KTQ    = 1;
    TEST_N_EMBD        = 2048;
    TEST_N_FF_DENSE    = 12288;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    for (int world : {1, 2, 4}) {
        MetaVec mv;
        mv.add("hc_count", "4");
        mv.add("hc_lowrank", "320");
        mv.add("partial_rotary_factor", "0.25");
        mv.add("layer_types",
               "[\"linear_attention\",\"linear_attention\",\"linear_attention\","
               "\"indexed_attention\"]");
        mv.add("linear_num_key_heads", "16");
        mv.add("linear_num_value_heads", "32");
        mv.add("linear_key_head_dim", "128");
        mv.add("linear_value_head_dim", "128");
        mv.add("linear_conv_kernel_dim", "4");
        mv.add("output_gate_type", "silu");
        mv.add("indexer_n_heads", "16");
        mv.add("indexer_kv_heads", "1");
        mv.add("indexer_head_dim", "256");
        mv.add("indexer_budget", "2048");
        mv.add("indexer_compress_ratio", "4");
        mv.add("mtp_num_hidden_layers", "1");

        const RadModelMeta meta = mv.build("qwen4", 4, 2048, 16, 2, 256, 12288);
        const RadBuildCtx ctx = make_ctx(0, world, 1);

        RadBuilder fb;
        REQUIRE_EQ(qwen4_ktq::declare(&fb, &meta, &ctx), RAD_OK);

        const auto& m = qwen4_ktq::g_model[0];
        CHECK_EQ(m.g.n_ff, 12288LL / world);
        CHECK_EQ(m.g.gqa(), world == 4 ? 4LL : 8LL);
        CHECK(m.has_qsa);
        CHECK_EQ(m.qsacfg.heads, 16LL);
        CHECK_EQ(m.qsacfg.head_dim, 256LL);
        CHECK(m.have_mtp);

        /* Dense SwiGLU MLP + trunk projections use ktqi_dense; zero routed MoE ops. */
        CHECK(count_op(fb, "ktqi_dense") > 0);
        CHECK_EQ(count_ktqi_dense_int8_verify_not(fb, 1), 0);
        CHECK_EQ(count_op(fb, "moe_ktq_gate_up"), 0);
        CHECK_EQ(count_op(fb, "moe_ktq_down"), 0);
        CHECK_EQ(count_op(fb, "silu_mul"), 5); /* 4 trunk layers + 1 MTP layer */
        CHECK_EQ(count_op(fb, "qsa_score"), 2); /* 1 trunk QSA layer + 1 MTP QSA layer */
        CHECK(has_op(fb, "hc_read"));
        CHECK(has_op(fb, "hc_write"));
        CHECK_EQ(count_op(fb, "mtp_enter"), 1);

        /* Exercise decode, prefill, pass_key, and MTP draft pass. */
        uint64_t pk_lo = 0, pk_hi = 0, pk_pre = 0;
        run_dummy_step(fb, 1, RAD_PHASE_DECODE, 64, qwen4_ktq::step,
                       qwen4_ktq::pass_key, &pk_lo);
        run_dummy_step(fb, 1, RAD_PHASE_DECODE, 4096, qwen4_ktq::step,
                       qwen4_ktq::pass_key, &pk_hi);
        run_dummy_step(fb, 8, RAD_PHASE_PREFILL, 0, qwen4_ktq::step,
                       qwen4_ktq::pass_key, &pk_pre);
        CHECK(pk_lo != 0);
        CHECK(pk_hi != 0);
        CHECK(pk_lo != pk_hi);
        CHECK(pk_pre != 0);

        RadCtx dc{};
        dc.b = &fb;
        dc.rank = 0;
        dc.world = world;
        dc.slot_base = 0;
        int32_t tok_ids[2] = {10, 20};
        int32_t out_ids[1] = {1};
        int32_t pos[2] = {0, 1};
        int32_t slots[2] = {0, 1};
        int32_t ctx_lens[1] = {2};
        int32_t seqused[1] = {4};
        int32_t btable[16] = {0, 1, 2, 3};
        int32_t sidx[1] = {0};
        int32_t cu[2] = {0, 2};
        std::vector<RadKVGroupBatch> kvs;
        for (size_t gi = 0; gi < fb.kv_groups.size(); ++gi) {
            RadKVGroupBatch kb{};
            kb.group = (rad_kvgroup)(gi + 1);
            kb.slot_mapping = slots;
            kb.block_table = btable;
            kb.block_table_pitch = 4;
            kb.seqused = seqused;
            kb.state_index = sidx;
            kb.state_index_pitch = 1;
            kvs.push_back(kb);
        }
        RadBatch bd{};
        bd.n_tok = 2;
        bd.n_seq = 1;
        bd.n_out = 2;
        bd.n_draft_out = 1;
        bd.phase = RAD_PHASE_DECODE;
        bd.draft_pass = -1;
        bd.max_q_len = 2;
        bd.max_ctx_len = 2;
        bd.token_ids = tok_ids;
        int32_t hist_out_ids[2] = {0, 1};
        bd.out_ids = hist_out_ids;
        bd.draft_out_ids = out_ids;
        bd.positions = pos;
        bd.ctx_lens = ctx_lens;
        bd.cu_seqlens = cu;
        bd.kv = kvs.data();
        bd.n_kv_groups = (int)kvs.size();
        qwen4_ktq::step(&dc, &bd);
        CHECK(!dc.issues.empty());
        CHECK(dc.step_fail.empty());
    }

    /* Dense Qwen4 refusals: routed experts and PLE tables must both be rejected. */
    const RadBuildCtx ctx = make_ctx(0, 1, 0);
    {
        MetaVec mv;
        mv.add("hc_count", "4");
        mv.add("hc_lowrank", "320");
        mv.add("partial_rotary_factor", "0.25");
        mv.add("full_attention_interval", "4");
        mv.add("linear_num_key_heads", "16");
        mv.add("linear_num_value_heads", "32");
        mv.add("linear_key_head_dim", "128");
        mv.add("linear_value_head_dim", "128");
        mv.add("linear_conv_kernel_dim", "4");
        mv.add("num_experts", "64");
        const RadModelMeta meta = mv.build("qwen4", 4, 2048, 16, 2, 256, 12288);
        RadBuilder fb;
        CHECK_EQ(qwen4_ktq::declare(&fb, &meta, &ctx), RAD_E_INVAL);
    }
    {
        MetaVec mv;
        mv.add("hc_count", "4");
        mv.add("hc_lowrank", "320");
        mv.add("partial_rotary_factor", "0.25");
        mv.add("full_attention_interval", "4");
        mv.add("linear_num_key_heads", "16");
        mv.add("linear_num_value_heads", "32");
        mv.add("linear_key_head_dim", "128");
        mv.add("linear_value_head_dim", "128");
        mv.add("linear_conv_kernel_dim", "4");
        mv.add("ple_layer_ids", "[2]");
        const RadModelMeta meta = mv.build("qwen4", 4, 2048, 16, 2, 256, 12288);
        RadBuilder fb;
        CHECK_EQ(qwen4_ktq::declare(&fb, &meta, &ctx), RAD_E_INVAL);
    }
}

/* ----------------------------------------------------------------------------
 * Test 7: Public Qwen/Qwen4-35B-A3B release contract (rev 849378c8):
 * - model_type=qwen4_moe, M-RoPE (mrope_section="11 11 10", mrope_interleaved=1)
 * - PLE layer 2 (0-indexed layer 1): ngram_vocab_size_base=10000000, divisor=512,
 *   128 shards -> exact 160,003,584 rows (128 x 1,250,028)
 * - QSA: 4 heads x 128 dim, ratio=4, budget=2048, 2D qsa_bpos [max_work, 3]
 * - MTP: mtp_enter ngroup=4, history-only fast path (n_draft_out=0), drafting
 *   history pass (draft_out_ids), round 2 carry, final round skip-carry,
 *   drafter name="mtp" and mask_token=-1
 * - Vision tower + MediaRows before embed all-reduce at TP2/TP4
 * - QSA qsa_use() tight-vs-rounded exactness boundary safety
 * ---------------------------------------------------------------------------- */
TEST(qwen4_35b_a3b_release_mrope_ple_qsa_mtp_tp1_tp2_tp4) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_DENSE_KTQ    = 1;
    TEST_N_EMBD        = 2048;
    TEST_N_FF_EXP      = 512;
    TEST_N_FF_SHEXP    = 512;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    MetaVec mv;
    mv.add("model_type", "qwen4_moe");
    mv.add("hc_count", "4");
    mv.add("hc_lowrank", "256");
    mv.add("partial_rotary_factor", "0.25");
    mv.add("rope_parameters.mrope_section", "11 11 10");
    mv.add("rope_parameters.mrope_interleaved", "1");
    mv.add("rope_parameters.partial_rotary_factor", "0.25");
    mv.add("rope_parameters.rope_theta", "10000000");
    mv.add("layer_types",
           "linear_attention linear_attention linear_attention full_attention");
    mv.add("linear_num_key_heads", "16");
    mv.add("linear_num_value_heads", "32");
    mv.add("linear_key_head_dim", "128");
    mv.add("linear_value_head_dim", "128");
    mv.add("linear_conv_kernel_dim", "4");
    mv.add("output_gate_type", "sigmoid");
    mv.add("num_experts", "256");
    mv.add("num_experts_per_tok", "8");
    mv.add("shared_expert_intermediate_size", "512");
    mv.add("indexer_n_heads", "4");
    mv.add("indexer_kv_heads", "1");
    mv.add("indexer_head_dim", "128");
    mv.add("indexer_budget", "2048");
    mv.add("indexer_compress_ratio", "4");
    mv.add("ple_layer_ids", "2");
    mv.add("ple_embed_dim", "2048");
    mv.add("ple_conv_kernel_size", "4");
    mv.add("ngram_size", "3");
    mv.add("heads_per_ngram", "8");
    mv.add("ngram_vocab_size_base", "10000000");
    mv.add("make_ngram_vocab_size_divisible_by", "512");
    mv.add("split_ngram_parts", "128");
    mv.add("eos_token_id", "248044");
    mv.add("mtp_num_hidden_layers", "1");
    mv.add("vision_config.depth", "2");
    mv.add("vision_config.hidden_size", "1152");
    mv.add("vision_config.num_heads", "16");
    mv.add("vision_config.intermediate_size", "4304");
    mv.add("vision_config.patch_size", "16");
    mv.add("vision_config.temporal_patch_size", "2");
    mv.add("vision_config.in_channels", "3");
    mv.add("vision_config.spatial_merge_size", "2");
    mv.add("vision_config.out_hidden_size", "2048");
    mv.add("vision_config.num_position_embeddings", "2304");
    mv.add("vision_config.hidden_act", "gelu_pytorch_tanh");

    const RadModelMeta meta = mv.build("qwen4moe", /*n_layer=*/4, 2048, 16, 2, 256, 512);

    for (int world : {1, 2, 4}) {
        RadBuilder fb;
        RadBuildCtx ctx = make_ctx(0, world, /*max_spec=*/3);
        ctx.max_enc_patches = 64;
        REQUIRE_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx), RAD_OK);

        const auto& m = qwen4moe_ktq::g_model[0];
        CHECK(m.g.rope_mc);
        CHECK_EQ(std::string(m.g.rope_mode), std::string("imrope"));
        CHECK_EQ(std::string(m.g.rope_sections), std::string("11 11 10"));
        CHECK(m.media);
        CHECK(m.have_mtp);
        /* Sampler requires FP32 logits even when lm_head is KTQ. */
        {
            const RecBuf* lb = nullptr;
            for (const auto& br : fb.bufs)
                if (br.name == "logits") { lb = &br; break; }
            REQUIRE(lb != nullptr);
            CHECK_EQ(lb->d.dtype, (uint32_t)RAD_F32);
        }
        CHECK_EQ(m.ples.size(), (size_t)1);
        CHECK_EQ(m.ples[0].layer, 1LL);
        CHECK_EQ(m.ples[0].ple.c.rows, 160003584LL);  /* 128 x 1,250,028 exact */
        CHECK_EQ(m.moecfg.n_ff_exp, 512LL / world);
        CHECK_EQ(m.moecfg.n_expert, 256LL);
        CHECK_EQ(m.qsaw.cos_sin, m.op_rope_cs ? m.b_rope_cs : (rad_buf)0);

        /* Verify M-RoPE 2D qsa_bpos [max_work, 3]. */
        const auto* bpos = [&]() -> const RecBuf* {
            for (const auto& br : fb.bufs)
                if (br.name == "qsa_bpos") return &br;
            return nullptr;
        }();
        REQUIRE(bpos != nullptr);
        CHECK_EQ(bpos->d.rank, 2);
        CHECK_EQ(bpos->d.shape[0], m.qsacfg.max_work);
        CHECK_EQ(bpos->d.shape[1], 3LL);

        /* Verify mtp_enter declares ngroup=4 (grouped RMSNorm across 4 HC streams). */
        auto op_pi = [](const RecOp& op, const char* key, long long def) -> long long {
            for (const auto& pp : op.p)
                if (pp.key == key) return pp.ival;
            return def;
        };
        bool saw_mtp_enter = false;
        for (const auto& op : fb.ops) {
            if (op.op == "mtp_enter") {
                saw_mtp_enter = true;
                CHECK_EQ(op_pi(op, "ngroup", -1), 4LL);
                CHECK_EQ(op_pi(op, "hc", -1), 4LL);
            }
        }
        CHECK(saw_mtp_enter);

        /* Verify drafter declaration fields (name="mtp", mask_token=-1). */
        CHECK_EQ(fb.drafter_name, std::string("mtp"));
        CHECK_EQ(fb.drafter.mask_token, -1);
        CHECK_EQ(fb.drafter.depth, 3);

        /* Verify QSA tight-vs-rounded exactness boundary: rounded reach > exact_to with tight <= exact_to
         * must return kQsaOnce (NOT kQsaUnread) so sparse attention never reads unwritten qsa_sel. */
        {
            const auto& full_attn = m.layers[3].attn;
            int32_t bt[4] = {0, 1, 2, 3};
            int32_t sq[1] = {1800};
            int32_t tight_h[1] = {1800};
            RadKVGroupBatch kvb{};
            kvb.group = m.kv_full;
            kvb.block_table = bt;
            kvb.seqused = sq;
            RadBatch qb{};
            qb.n_tok = 16;
            qb.n_seq = 1;
            qb.max_q_len = 16;
            qb.max_ctx_len = 2048;   /* reach = 2064 > 2051, tight = 1800 <= 2051 */
            qb.kv = &kvb;
            qb.n_kv_groups = 1;
            qb.kv_used_max_h = tight_h;
            CHECK_EQ(full_attn.qsa_use(&qb), rad::arch::kQsaOnce);
        }

        /* Verify MTP step paths: (a) history-only fast path (n_draft_out=0),
         * (b) drafting history pass (n_draft_out=1), (c) round 2 carry, (d) round 3 final. */
        auto make_mtp_batch = [&](int draft_pass, int64_t n_tok, int64_t n_out,
                                  int64_t n_draft_out, std::vector<RadKVGroupBatch>& kvs,
                                  int32_t* tok_ids, int32_t* out_ids, int32_t* draft_out_ids,
                                  int32_t* pos, int32_t* slots, int32_t* ctx_lens,
                                  int32_t* seqused, int32_t* btable, int32_t* sidx,
                                  int32_t* cu) {
            kvs.clear();
            for (size_t gi = 0; gi < fb.kv_groups.size(); ++gi) {
                RadKVGroupBatch kb{};
                kb.group = (rad_kvgroup)(gi + 1);
                kb.slot_mapping = slots;
                kb.block_table = btable;
                kb.block_table_pitch = 4;
                kb.seqused = seqused;
                kb.state_index = sidx;
                kb.state_index_pitch = 1;
                kvs.push_back(kb);
            }
            RadBatch bd{};
            bd.n_tok = n_tok;
            bd.n_seq = 1;
            bd.n_out = n_out;
            bd.n_draft_out = n_draft_out;
            bd.phase = RAD_PHASE_DECODE;
            bd.draft_pass = draft_pass;
            bd.max_q_len = (int32_t)n_tok;
            bd.max_ctx_len = 16;
            bd.token_ids = tok_ids;
            bd.out_ids = out_ids;
            bd.draft_out_ids = draft_out_ids;
            bd.positions = pos;
            bd.ctx_lens = ctx_lens;
            bd.cu_seqlens = cu;
            bd.kv = kvs.data();
            bd.n_kv_groups = (int)kvs.size();
            return bd;
        };

        int32_t tok_ids[4] = {10, 20, 30, 40};
        int32_t out_ids[4] = {0, 1, 2, 3};
        int32_t draft_out_ids[1] = {3};
        int32_t pos[4] = {0, 1, 2, 3};
        int32_t slots[4] = {0, 1, 2, 3};
        int32_t ctx_lens[1] = {4};
        int32_t seqused[1] = {8};
        int32_t btable[16] = {0, 1, 2, 3};
        int32_t sidx[1] = {0};
        int32_t cu4[2] = {0, 4};
        int32_t cu1[2] = {0, 1};
        std::vector<RadKVGroupBatch> kvs;

        /* (a) History-only chunk: stores KV + QSA tail, skips attn_paged and MoE. */
        {
            RadCtx dc{};
            dc.b = &fb; dc.rank = 0; dc.world = world; dc.slot_base = 0;
            RadBatch bd = make_mtp_batch(-1, 4, 4, 0, kvs, tok_ids, out_ids, nullptr,
                                         pos, slots, ctx_lens, seqused, btable, sidx, cu4);
            qwen4moe_ktq::step(&dc, &bd);
            CHECK(dc.step_fail.empty());
            bool saw_kv_store = false, saw_attn_paged = false, saw_moe = false;
            for (const auto& is : dc.issues) {
                const RecOp* ro = fb.op_of(is.op);
                if (!ro) continue;
                if (ro->op == "kv_store") saw_kv_store = true;
                if (ro->op == "attn_paged") saw_attn_paged = true;
                if (ro->op == "moe_ktq_gate_up") saw_moe = true;
            }
            CHECK(saw_kv_store);
            CHECK(!saw_attn_paged);
            CHECK(!saw_moe);
        }

        /* (b) Drafting history pass (n_draft_out=1): runs op_dsel/op_dback BEFORE MoE, plus carry. */
        {
            RadCtx dc{};
            dc.b = &fb; dc.rank = 0; dc.world = world; dc.slot_base = 0;
            RadBatch bd = make_mtp_batch(-1, 4, 4, 1, kvs, tok_ids, out_ids, draft_out_ids,
                                         pos, slots, ctx_lens, seqused, btable, sidx, cu4);
            qwen4moe_ktq::step(&dc, &bd);
            CHECK(dc.step_fail.empty());
            int idx_dsel = -1, idx_moe = -1, idx_carry = -1;
            for (int i = 0; i < (int)dc.issues.size(); ++i) {
                const RecOp* ro = fb.op_of(dc.issues[i].op);
                if (dc.issues[i].op == m.mtp.op_dsel) idx_dsel = i;
                if (ro && ro->op == "moe_ktq_gate_up" && idx_moe < 0) idx_moe = i;
                if (dc.issues[i].op == m.mtp.op_carry) idx_carry = i;
            }
            CHECK(idx_dsel >= 0);
            CHECK(idx_moe > idx_dsel);
            CHECK(idx_carry > idx_moe);
        }

        /* (c) Draft round 2 (r=2 < depth=3): runs op_carry. */
        {
            RadCtx dc{};
            dc.b = &fb; dc.rank = 0; dc.world = world; dc.slot_base = 0;
            RadBatch bd = make_mtp_batch(2, 1, 0, 0, kvs, tok_ids, nullptr, nullptr,
                                         pos, slots, ctx_lens, seqused, btable, sidx, cu1);
            qwen4moe_ktq::step(&dc, &bd);
            CHECK(dc.step_fail.empty());
            bool saw_carry = false;
            for (const auto& is : dc.issues)
                if (is.op == m.mtp.op_carry) saw_carry = true;
            CHECK(saw_carry);
        }

        /* (d) Final draft round (r=3 == depth=3): skips op_carry. */
        {
            RadCtx dc{};
            dc.b = &fb; dc.rank = 0; dc.world = world; dc.slot_base = 0;
            RadBatch bd = make_mtp_batch(3, 1, 0, 0, kvs, tok_ids, nullptr, nullptr,
                                         pos, slots, ctx_lens, seqused, btable, sidx, cu1);
            qwen4moe_ktq::step(&dc, &bd);
            CHECK(dc.step_fail.empty());
            bool saw_carry = false;
            for (const auto& is : dc.issues)
                if (is.op == m.mtp.op_carry) saw_carry = true;
            CHECK(!saw_carry);
        }

        /* (e) Invalid draft_pass=1 must fail cleanly via rad_step_fail. */
        {
            RadCtx dc{};
            dc.b = &fb; dc.rank = 0; dc.world = world; dc.slot_base = 0;
            RadBatch bd = make_mtp_batch(1, 1, 0, 0, kvs, tok_ids, nullptr, nullptr,
                                         pos, slots, ctx_lens, seqused, btable, sidx, cu1);
            qwen4moe_ktq::step(&dc, &bd);
            CHECK(!dc.step_fail.empty());
        }
    }
}

/* Verify BF16 MTP fallback (mtp_bits=0 levels such as K2) alongside KTQ trunk experts at TP1/TP2. */
TEST(qwen4_35b_a3b_bf16_mtp_fallback_tp1_tp2) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_MTP_PLAIN = 1;
    TEST_DENSE_KTQ = 1;
    TEST_N_EMBD = 2048;
    TEST_N_FF_EXP = 512;
    TEST_N_FF_SHEXP = 512;
    TEST_Q_DIM = 4096;
    TEST_KV_DIM = 512;
    TEST_GDN_CONV_DIM = 8192;
    TEST_GDN_V_DIM = 4096;
    TEST_GDN_NV = 32;

    MetaVec mv;
    mv.add("model_type", "qwen4_moe");
    mv.add("hc_count", "4");
    mv.add("hc_lowrank", "256");
    mv.add("partial_rotary_factor", "0.25");
    mv.add("layer_types",
           "linear_attention linear_attention linear_attention full_attention");
    mv.add("linear_num_key_heads", "16");
    mv.add("linear_num_value_heads", "32");
    mv.add("linear_key_head_dim", "128");
    mv.add("linear_value_head_dim", "128");
    mv.add("linear_conv_kernel_dim", "4");
    mv.add("output_gate_type", "sigmoid");
    mv.add("num_experts", "256");
    mv.add("num_experts_per_tok", "8");
    mv.add("shared_expert_intermediate_size", "512");
    mv.add("indexer_n_heads", "4");
    mv.add("indexer_kv_heads", "1");
    mv.add("indexer_head_dim", "128");
    mv.add("indexer_budget", "2048");
    mv.add("indexer_compress_ratio", "4");
    mv.add("mtp_num_hidden_layers", "1");
    const RadModelMeta meta = mv.build("qwen4moe", /*n_layer=*/4, 2048, 16, 2, 256, 512);

    for (int world : {1, 2}) {
        RadBuilder fb;
        RadBuildCtx ctx = make_ctx(0, world, /*max_spec=*/1);
        const int rc = qwen4moe_ktq::declare(&fb, &meta, &ctx);
        CHECK_EQ(rc, RAD_OK);
        const auto& m = qwen4moe_ktq::g_model[0];
        CHECK(m.have_mtp);
        CHECK_EQ(m.moecfg.expert_ktqi, 1);
        CHECK_EQ(m.moecfg.expert_bf16, 0);
        CHECK_EQ(m.mtp.mlp.c.expert_ktqi, 0);
        CHECK_EQ(m.mtp.mlp.c.expert_bf16, 1);
        CHECK(has_op(fb, "moe_ktq_gate_up"));
        CHECK(has_op(fb, "moe_gemm"));
    }
    TEST_MTP_PLAIN = 0;
}

TEST(qwen4_35b_a3b_dflash2_tp1_tp2) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_MTP_PLAIN     = 0;
    TEST_DENSE_KTQ    = 1;
    TEST_HEAD_KTQ     = 1;
    TEST_N_EMBD        = 2048;
    TEST_N_FF_EXP      = 512;
    TEST_N_FF_SHEXP    = 512;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    MetaVec mv;
    mv.add("model_type", "qwen4_moe");
    mv.add("hc_count", "4");
    mv.add("hc_lowrank", "256");
    mv.add("partial_rotary_factor", "0.25");
    mv.add("layer_types",
           "linear_attention linear_attention linear_attention full_attention");
    mv.add("linear_num_key_heads", "16");
    mv.add("linear_num_value_heads", "32");
    mv.add("linear_key_head_dim", "128");
    mv.add("linear_value_head_dim", "128");
    mv.add("linear_conv_kernel_dim", "4");
    mv.add("output_gate_type", "sigmoid");
    mv.add("num_experts", "256");
    mv.add("num_experts_per_tok", "8");
    mv.add("shared_expert_intermediate_size", "512");
    mv.add("indexer_n_heads", "4");
    mv.add("indexer_kv_heads", "1");
    mv.add("indexer_head_dim", "128");
    mv.add("indexer_budget", "2048");
    mv.add("indexer_compress_ratio", "4");
    mv.add("mtp_num_hidden_layers", "1");
    mv.add("draft.architectures", "DFlash2DraftModel");
    mv.add("draft.num_hidden_layers", "2");
    mv.add("draft.head_dim", "128");
    mv.add("draft.num_attention_heads", "16");
    mv.add("draft.num_key_value_heads", "2");
    mv.add("draft.intermediate_size", "6144");
    mv.add("draft.rms_norm_eps", "1e-06");
    mv.add("draft.rope_theta", "10000000");
    mv.add("draft.vocab_size", "248320");
    mv.add("draft.is_causal", "1");
    mv.add("draft.use_sliding_window", "1");
    mv.add("draft.sliding_window", "2048");
    mv.add("draft.dflash_config.target_layer_ids", "1 3");
    mv.add("draft.dflash_config.block_size", "8");
    mv.add("draft.dflash_config.mask_token_id", "248077");
    mv.add("draft.dflash_config.selector_rank", "256");
    mv.add("draft.dflash_config.selector_top_k", "16");
    mv.add("draft.dflash_config.conv_kernel_size", "2");
    mv.add("draft.dflash_config.conv_group_size", "16");
    const RadModelMeta meta = mv.build("qwen4moe", /*n_layer=*/4, 2048, 16, 2, 256, 512, 248320);

    /* Probe must report DFlash2 fixed depth 7, overriding MTP's 3. */
    RadArchProbe pr{};
    CHECK_EQ(qwen4moe_ktq::probe(&meta, &pr), RAD_OK);
    CHECK_EQ(pr.draft_depth, 7);
    CHECK_EQ(pr.draft_depth_fixed, 1);

    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
    for (int world : {1, 2}) {
        RadBuilder fb;
        fb.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, world, /*max_spec=*/7);
        const int rc = qwen4moe_ktq::declare(&fb, &meta, &ctx);
        CHECK_EQ(rc, RAD_OK);
        const auto& m = qwen4moe_ktq::g_model[0];
        CHECK(m.have_df);
        CHECK(!m.have_mtp);
        CHECK_EQ(m.n_taps, 2);
        CHECK_EQ(m.tap_layer[0], 1);
        CHECK_EQ(m.tap_layer[1], 3);
        CHECK(m.op_tap != 0);
        CHECK(m.df.op_rr_ext != 0);
        CHECK_EQ(fb.drafter.kind, RAD_DRAFT_BLOCK);
        CHECK_EQ(fb.drafter.depth, 7);
        CHECK_EQ(fb.drafter.block, 8);
        CHECK_EQ(fb.drafter.mask_token, 248077);
        CHECK(!has_op(fb, "mhc_contract"));
        CHECK(has_op(fb, "dflash_conv"));
        CHECK(has_op(fb, "dflash_select"));
        CHECK(has_op(fb, "ktqi_rerank"));

        /* Trunk pass must issue the cast tap once per tapped layer (layer id+1 hc_mix read
         * for id=1 -> layer 2, and final hyper_connection_mixer read for id=3 -> n_layer). */
        RadBatch b{};
        int32_t tids[8] = {10, 11, 12, 13, 14, 15, 16, 17};
        int32_t pos[8]  = {0, 1, 2, 3, 4, 5, 6, 7};
        int32_t sids[1] = {0};
        int32_t oids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        int32_t cu[2]   = {0, 8};
        int32_t used[1] = {8};
        int32_t pt[1]   = {0};
        int32_t sl[8]   = {0, 1, 2, 3, 4, 5, 6, 7};
        int32_t cl[1]   = {8};
        std::vector<RadKVGroupBatch> kvs;
        for (size_t gi = 0; gi < fb.kv_groups.size(); ++gi) {
            RadKVGroupBatch kb{};
            kb.group             = (rad_kvgroup)(gi + 1);
            kb.block_table       = pt;
            kb.block_table_pitch = 1;
            kb.slot_mapping      = sl;
            kb.seqused           = used;
            kb.state_index       = sids;
            kb.state_index_pitch = 1;
            kvs.push_back(kb);
        }
        b.phase = RAD_PHASE_DECODE;
        b.n_seq = 1; b.n_tok = 8; b.n_out = 8; b.n_spec = 7;
        b.n_seq_decode = 1; b.n_tok_decode = 8;
        b.token_ids = tids; b.positions = pos; b.seq_ids = sids; b.out_ids = oids;
        b.ctx_lens = cl; b.cu_seqlens = cu; b.max_q_len = 8; b.max_ctx_len = 16;
        b.kv = kvs.data(); b.n_kv_groups = (int)kvs.size();

        RadCtx rc_trunk{};
        rc_trunk.b = &fb; rc_trunk.rank = 0; rc_trunk.world = world; rc_trunk.slot_base = 0;
        qwen4moe_ktq::step(&rc_trunk, &b);
        CHECK(rc_trunk.step_fail.empty());
        int n_cast = 0;
        for (const auto& is : rc_trunk.issues) {
            const auto* op = fb.op_of(is.op);
            if (op && op->op == "cast") ++n_cast;
        }
        CHECK_EQ(n_cast, 2);

        /* Context pass (draft_pass < 0) and query pass (draft_pass > 0) must run cleanly. */
        RadBatch bc = b;
        bc.draft_pass = -1;
        RadCtx rc_ctx{};
        rc_ctx.b = &fb; rc_ctx.rank = 0; rc_ctx.world = world; rc_ctx.slot_base = 0;
        qwen4moe_ktq::step(&rc_ctx, &bc);
        CHECK(rc_ctx.step_fail.empty());
        CHECK(!rc_ctx.issues.empty());

        RadBatch bq = b;
        int32_t qids[8] = {17, 248077, 248077, 248077, 248077, 248077, 248077, 248077};
        bq.draft_pass = 1;
        bq.token_ids  = qids;
        bq.n_out      = 7;
        bq.out_ids    = oids + 1;
        RadCtx rc_q{};
        rc_q.b = &fb; rc_q.rank = 0; rc_q.world = world; rc_q.slot_base = 0;
        qwen4moe_ktq::step(&rc_q, &bq);
        CHECK(rc_q.step_fail.empty());
        CHECK(!rc_q.issues.empty());
    }
    TEST_HEAD_KTQ = 0;
}

TEST(qwen4_dflash2_w8h_tp4_repl_couple_statef16_sched) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_MTP_PLAIN     = 0;
    TEST_DENSE_KTQ     = 1;
    TEST_HEAD_KTQ      = 1;
    TEST_N_EMBD        = 2048;
    TEST_N_FF_EXP      = 512;
    TEST_N_FF_SHEXP    = 512;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    MetaVec mv;
    mv.add("model_type", "qwen4_moe");
    mv.add("hc_count", "4");
    mv.add("hc_lowrank", "256");
    mv.add("partial_rotary_factor", "0.25");
    mv.add("layer_types",
           "linear_attention linear_attention linear_attention full_attention");
    mv.add("linear_num_key_heads", "16");
    mv.add("linear_num_value_heads", "32");
    mv.add("linear_key_head_dim", "128");
    mv.add("linear_value_head_dim", "128");
    mv.add("linear_conv_kernel_dim", "4");
    mv.add("output_gate_type", "sigmoid");
    mv.add("num_experts", "256");
    mv.add("num_experts_per_tok", "8");
    mv.add("shared_expert_intermediate_size", "512");
    mv.add("indexer_n_heads", "4");
    mv.add("indexer_kv_heads", "1");
    mv.add("indexer_head_dim", "128");
    mv.add("indexer_budget", "2048");
    mv.add("indexer_compress_ratio", "4");
    mv.add("draft.architectures", "DFlash2DraftModel");
    mv.add("draft.num_hidden_layers", "2");
    mv.add("draft.head_dim", "128");
    mv.add("draft.num_attention_heads", "16");
    mv.add("draft.num_key_value_heads", "2");
    mv.add("draft.intermediate_size", "6144");
    mv.add("draft.rms_norm_eps", "1e-06");
    mv.add("draft.rope_theta", "10000000");
    mv.add("draft.vocab_size", "248320");
    mv.add("draft.is_causal", "1");
    mv.add("draft.use_sliding_window", "1");
    mv.add("draft.sliding_window", "2048");
    mv.add("draft.dflash_config.target_layer_ids", "1 3");
    mv.add("draft.dflash_config.block_size", "8");
    mv.add("draft.dflash_config.mask_token_id", "248077");
    mv.add("draft.dflash_config.selector_rank", "256");
    mv.add("draft.dflash_config.selector_top_k", "16");
    mv.add("draft.dflash_config.conv_kernel_size", "2");
    mv.add("draft.dflash_config.conv_group_size", "16");
    const RadModelMeta meta = mv.build("qwen4moe", /*n_layer=*/4, 2048, 16, 2, 256, 512, 248320);

    RadArchProbe pr{};
    CHECK_EQ(qwen4moe_ktq::probe(&meta, &pr), RAD_OK);
    CHECK_EQ(pr.state_f16_ok, 1);

    RadEncoding w8h = rad_enc_affine(RAD_I8, RAD_BF16, 1, rad::arch::RAD_SCALE_GROUP);
    std::strncpy(w8h.transform, "fwht128", RAD_ENC_STR - 1);

    /* 1. TP4 with RADIANCE_DF2_REPL=0 and w8h DFlash2 (#89): ranks 2..3 span [128, 256) on both
     *    weight and scale planes when world (4) > n_head_kv_all (2). */
    setenv("RADIANCE_DF2_REPL", "0", 1);
    {
        RadBuilder fb;
        fb.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", w8h } };
        RadBuildCtx ctx = make_ctx(/*rank=*/2, /*world=*/4, /*max_spec=*/7);
        CHECK_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx), RAD_OK);
        const auto& m = qwen4moe_ktq::g_model[2];
        CHECK(!m.df.cfg.repl_layers);
        CHECK(m.df.op_ar != 0);
        const RecWeight* kw = find_w(fb, "dflash.blk.0.attn_k.weight");
        const RecWeight* ks = find_w(fb, "dflash.blk.0.attn_k.scale");
        const RecWeight* vw = find_w(fb, "dflash.blk.0.attn_v.weight");
        const RecWeight* vs = find_w(fb, "dflash.blk.0.attn_v.scale");
        CHECK(kw && ks && vw && vs);
        CHECK(kw->span_set && kw->span_lo == 128 && kw->span_hi == 256);
        CHECK(ks->span_set && ks->span_lo == 128 && ks->span_hi == 256);
        CHECK(vw->span_set && vw->span_lo == 128 && vw->span_hi == 256);
        CHECK(vs->span_set && vs->span_lo == 128 && vs->span_hi == 256);
        CHECK_EQ(ks->d.shape[0], 128);
        CHECK_EQ(vs->d.shape[0], 128);
        bool draft_kv_replicated = true;
        for (const auto& kvg : fb.kv_groups)
            if (kvg.name == "kv_draft") draft_kv_replicated = kvg.replicated;
        CHECK(!draft_kv_replicated);
    }
    unsetenv("RADIANCE_DF2_REPL");

    /* 2. Default TP4 (repl_layers=true) + w8h fused ops + draft-coupling + state_dtype=RAD_F16
     *    + gu_trellis + verify-band prefetch + QSA SideOps deferral (#98, #105). */
    {
        RadBuilder fb;
        fb.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", w8h } };
        RadBuildCtx ctx = make_ctx(/*rank=*/2, /*world=*/4, /*max_spec=*/7);
        ctx.draft_coupling = 1;
        ctx.state_dtype    = RAD_F16;
        CHECK_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx), RAD_OK);
        const auto& m = qwen4moe_ktq::g_model[2];
        CHECK(m.df.cfg.repl_layers);
        CHECK_EQ(m.df.op_ar, (rad_op)0);
        CHECK(m.df.op_act_q != 0);
        CHECK(m.df.op_qkr[0] != 0);
        CHECK(m.df.op_couple != 0);
        CHECK(has_op(fb, "gated_had_quant_i8g"));
        CHECK(has_op(fb, "qkv_norm_rope_kv_store"));
        CHECK(has_op(fb, "dflash_couple_propose"));
        CHECK(find_b(fb, "mtp_couple_draws") != nullptr);
        CHECK(find_b(fb, "mtp_couple_state") != nullptr);
        const RecWeight* qw = find_w(fb, "dflash.blk.0.attn_q.weight");
        CHECK(qw && qw->d.shard == RAD_SHARD_NONE);
        CHECK(m.layers[0].mlp.gu_trellis);
        CHECK(m.layers[0].gdn.op_pf_out != 0 && m.layers[0].gdn.op_pf_out_v != 0);
        CHECK(m.layers[3].attn.op_pf_o != 0 && m.layers[3].attn.op_pf_o_v != 0);
        CHECK(m.layers[0].op_pf_router != 0 && m.layers[0].op_pf_router_v != 0);
        CHECK(m.qsa_defer);
        CHECK(fb.concurrent.size() >= 5);
        bool found_f16_state = false;
        bool draft_kv_replicated = false;
        for (const auto& kvg : fb.kv_groups) {
            if (kvg.name == "kv_gdn_state") {
                CHECK_EQ(kvg.d.dtype, RAD_F16);
                found_f16_state = true;
            }
            if (kvg.name == "kv_draft") draft_kv_replicated = kvg.replicated;
        }
        CHECK(found_f16_state);
        CHECK(draft_kv_replicated);
    }

    /* 2b. Replicated drafter layers bypass world-divisibility on draft heads/FFN before
     *     drafter_geom(), while RADIANCE_DF2_REPL=0 still refuses non-divisible draft heads. */
    {
        MetaVec mv_nd = mv;
        for (size_t i = 0; i < mv_nd.keys.size(); ++i) {
            if (mv_nd.keys[i] == "draft.num_attention_heads") mv_nd.vals[i] = "10";
            if (mv_nd.keys[i] == "draft.intermediate_size")   mv_nd.vals[i] = "6016";
        }
        const RadModelMeta meta_nd = mv_nd.build("qwen4moe", 4, 2048, 16, 2, 256, 512, 248320);
        RadBuilder fb;
        fb.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", w8h } };
        RadBuildCtx ctx = make_ctx(/*rank=*/2, /*world=*/4, /*max_spec=*/7);
        CHECK_EQ(qwen4moe_ktq::declare(&fb, &meta_nd, &ctx), RAD_OK);
        const auto& m = qwen4moe_ktq::g_model[2];
        CHECK(m.df.cfg.repl_layers);
        CHECK_EQ(m.df.g.n_head, 10LL);
        CHECK_EQ(m.df.g.n_ff, 6016LL);
        CHECK_EQ(m.df.g.world, 4);
        CHECK_EQ(m.df.g.rank, 2);

        setenv("RADIANCE_DF2_REPL", "0", 1);
        RadBuilder fb_sharded;
        fb_sharded.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", w8h } };
        CHECK(qwen4moe_ktq::declare(&fb_sharded, &meta_nd, &ctx) != RAD_OK);
        unsetenv("RADIANCE_DF2_REPL");
    }

    /* 3. TP1 enables GDN out_proj prefetch + verify-band prefetch and runs deferred QSA SideOps. */
    {
        RadBuilder fb;
        fb.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", w8h } };
        RadBuildCtx ctx = make_ctx(/*rank=*/0, /*world=*/1, /*max_spec=*/7);
        CHECK_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx), RAD_OK);
        const auto& m = qwen4moe_ktq::g_model[0];
        CHECK(m.layers[0].gdn.op_pf_out != 0);
        CHECK(m.layers[0].gdn.op_pf_out_v != 0);
        CHECK_EQ(m.layers[0].gdn.pf_out_v_rows, 2);

        RadBatch b{};
        int32_t tids[1] = {10}, pos[1] = {5}, sids[1] = {0}, oids[1] = {0};
        int32_t cu[2] = {0, 1}, used[1] = {6}, pt[1] = {0}, sl[1] = {5}, cl[1] = {5};
        std::vector<RadKVGroupBatch> kvs;
        for (size_t gi = 0; gi < fb.kv_groups.size(); ++gi) {
            RadKVGroupBatch kb{};
            kb.group = (rad_kvgroup)(gi + 1);
            kb.block_table = pt; kb.block_table_pitch = 1;
            kb.slot_mapping = sl; kb.seqused = used;
            kb.state_index = sids; kb.state_index_pitch = 1;
            kvs.push_back(kb);
        }
        b.phase = RAD_PHASE_DECODE;
        b.n_seq = 1; b.n_tok = 1; b.n_out = 1; b.n_spec = 0;
        b.n_seq_decode = 1; b.n_tok_decode = 1;
        b.token_ids = tids; b.positions = pos; b.seq_ids = sids; b.out_ids = oids;
        b.ctx_lens = cl; b.cu_seqlens = cu; b.max_q_len = 1; b.max_ctx_len = 5;
        b.kv = kvs.data(); b.n_kv_groups = (int)kvs.size();

        RadCtx rc{};
        rc.b = &fb; rc.rank = 0; rc.world = 1; rc.slot_base = 0;
        qwen4moe_ktq::step(&rc, &b);
        CHECK(rc.step_fail.empty());
        /* Under exactness bound (reach 6 <= 2051), fused QSA key op defers behind attention and
         * skips standalone qsa_tail_store at T = 1 (T - S = 0 <= ring - ratio). */
        int attn_idx = -1, qsa_wpt_idx = -1, qsa_tail_cnt = 0;
        for (int i = 0; i < (int)rc.issues.size(); ++i) {
            const auto* op = fb.op_of(rc.issues[i].op);
            if (!op) continue;
            if (op->op == "attn_paged") attn_idx = i;
            if (op->op == "qsa_work_bkey_tail") qsa_wpt_idx = i;
            if (op->op == "qsa_tail_store") ++qsa_tail_cnt;
        }
        CHECK(attn_idx >= 0 && qsa_wpt_idx > attn_idx);
        CHECK_EQ(qsa_tail_cnt, 0);

        /* Verify DFlash2 query pass issues fused dflash_conv_had_quant_i8g and
         * dflash_conv_add_rmsnorm when KTQ_FUSE_DFLASH_CONV is ON. */
        RadBatch dfb = b;
        int32_t dtids[8] = {1, 2, 3, 4, 5, 6, 7, 8}, dpos[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        int32_t dcu[2] = {0, 8}, droids[7] = {1, 2, 3, 4, 5, 6, 7};
        dfb.draft_pass = 1;
        dfb.n_seq = 1; dfb.n_tok = 8; dfb.n_out = 7; dfb.max_q_len = 8;
        dfb.token_ids = dtids; dfb.positions = dpos; dfb.cu_seqlens = dcu; dfb.out_ids = droids;
        RadCtx drc{};
        drc.b = &fb; drc.rank = 0; drc.world = 1; drc.slot_base = 0;
        qwen4moe_ktq::step(&drc, &dfb);
        CHECK(drc.step_fail.empty());
        int n_dfcq = 0, n_dfcan = 0, n_dfconv = 0, n_addnorm = 0;
        for (const auto& iss : drc.issues) {
            const auto* op = fb.op_of(iss.op);
            if (!op) continue;
            if (op->op == "dflash_conv_had_quant_i8g") ++n_dfcq;
            if (op->op == "dflash_conv_add_rmsnorm")   ++n_dfcan;
            if (op->op == "dflash_conv")               ++n_dfconv;
            if (op->op == "add_rmsnorm")               ++n_addnorm;
        }
        CHECK(n_dfcq > 0 && n_dfcan > 0);
        CHECK_EQ(n_dfconv, 0);
        CHECK_EQ(n_addnorm, 0);
    }

    /* 3b. A/B toggles KTQ_FUSE_QSA_WPT=0 and KTQ_FUSE_DFLASH_CONV=0 cleanly revert to unfused. */
    {
        setenv("KTQ_FUSE_QSA_WPT", "0", 1);
        setenv("KTQ_FUSE_DFLASH_CONV", "0", 1);
        RadBuilder fb;
        /* Brilliance: this tree's stock QsaIndexer fuses qsa_work_bkey_tail itself wherever the op is
         * declared (Radiance #892/#893, ported by draft-042), so KTQ_FUSE_QSA_WPT reverts only the
         * plugin's own copy; the unfused chain is what a tree without the op serves. */
        fb.undeclared.insert("qsa_work_bkey_tail");
        fb.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", w8h } };
        RadBuildCtx ctx = make_ctx(/*rank=*/0, /*world=*/1, /*max_spec=*/7);
        CHECK_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx), RAD_OK);

        RadBatch b{};
        int32_t tids[1] = {10}, pos[1] = {5}, sids[1] = {0}, oids[1] = {0};
        int32_t cu[2] = {0, 1}, used[1] = {6}, pt[1] = {0}, sl[1] = {5}, cl[1] = {5};
        std::vector<RadKVGroupBatch> kvs;
        for (size_t gi = 0; gi < fb.kv_groups.size(); ++gi) {
            RadKVGroupBatch kb{};
            kb.group = (rad_kvgroup)(gi + 1);
            kb.block_table = pt; kb.block_table_pitch = 1;
            kb.slot_mapping = sl; kb.seqused = used;
            kb.state_index = sids; kb.state_index_pitch = 1;
            kvs.push_back(kb);
        }
        b.phase = RAD_PHASE_DECODE;
        b.n_seq = 1; b.n_tok = 1; b.n_out = 1; b.n_spec = 0;
        b.n_seq_decode = 1; b.n_tok_decode = 1;
        b.token_ids = tids; b.positions = pos; b.seq_ids = sids; b.out_ids = oids;
        b.ctx_lens = cl; b.cu_seqlens = cu; b.max_q_len = 1; b.max_ctx_len = 5;
        b.kv = kvs.data(); b.n_kv_groups = (int)kvs.size();

        RadCtx rc{};
        rc.b = &fb; rc.rank = 0; rc.world = 1; rc.slot_base = 0;
        qwen4moe_ktq::step(&rc, &b);
        CHECK(rc.step_fail.empty());
        int attn_idx = -1, qsa_bkey_idx = -1, qsa_tail_idx = -1, qsa_wpt_cnt = 0;
        for (int i = 0; i < (int)rc.issues.size(); ++i) {
            const auto* op = fb.op_of(rc.issues[i].op);
            if (!op) continue;
            if (op->op == "attn_paged") attn_idx = i;
            if (op->op == "qsa_block_key") qsa_bkey_idx = i;
            if (op->op == "qsa_tail_store") qsa_tail_idx = i;
            if (op->op == "qsa_work_bkey_tail") ++qsa_wpt_cnt;
        }
        CHECK(attn_idx >= 0 && qsa_bkey_idx > attn_idx && qsa_tail_idx > qsa_bkey_idx);
        CHECK_EQ(qsa_wpt_cnt, 0);

        RadBatch dfb = b;
        int32_t dtids[8] = {1, 2, 3, 4, 5, 6, 7, 8}, dpos[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        int32_t dcu[2] = {0, 8}, droids[7] = {1, 2, 3, 4, 5, 6, 7};
        dfb.draft_pass = 1;
        dfb.n_seq = 1; dfb.n_tok = 8; dfb.n_out = 7; dfb.max_q_len = 8;
        dfb.token_ids = dtids; dfb.positions = dpos; dfb.cu_seqlens = dcu; dfb.out_ids = droids;
        RadCtx drc{};
        drc.b = &fb; drc.rank = 0; drc.world = 1; drc.slot_base = 0;
        qwen4moe_ktq::step(&drc, &dfb);
        CHECK(drc.step_fail.empty());
        int n_dfcq = 0, n_dfcan = 0, n_dfconv = 0;
        for (const auto& iss : drc.issues) {
            const auto* op = fb.op_of(iss.op);
            if (!op) continue;
            if (op->op == "dflash_conv_had_quant_i8g") ++n_dfcq;
            if (op->op == "dflash_conv_add_rmsnorm")   ++n_dfcan;
            if (op->op == "dflash_conv")               ++n_dfconv;
        }
        CHECK_EQ(n_dfcq, 0);
        CHECK_EQ(n_dfcan, 0);
        CHECK(n_dfconv > 0);
        unsetenv("KTQ_FUSE_QSA_WPT");
        unsetenv("KTQ_FUSE_DFLASH_CONV");
    }

    TEST_HEAD_KTQ = 0;
}

/* Verify hybrid rotated int8 (i8a8h) trunk + FP8 HyperConn + unrotated i8 output.weight +
 * KTQ routed experts + w8h DFlash2 across TP1, TP2, TP4 (both fused ssm_inz and split ssm_qkv/z). */
TEST(qwen4_hybrid_i8a8h_trunk_and_i8_head_tp1_tp2_tp4) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_MTP_PLAIN     = 0;
    TEST_DENSE_KTQ     = 0;
    TEST_SHARED_KTQ    = 0;
    TEST_TRUNK_I8      = 1;
    TEST_HEAD_KTQ      = 0;
    TEST_HEAD_I8       = 1;
    TEST_N_EMBD        = 2048;
    TEST_N_FF_EXP      = 512;
    TEST_N_FF_SHEXP    = 512;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    MetaVec mv;
    mv.add("model_type", "qwen4_moe");
    mv.add("hc_count", "4");
    mv.add("hc_lowrank", "256");
    mv.add("partial_rotary_factor", "0.25");
    mv.add("layer_types",
           "linear_attention linear_attention linear_attention full_attention");
    mv.add("linear_num_key_heads", "16");
    mv.add("linear_num_value_heads", "32");
    mv.add("linear_key_head_dim", "128");
    mv.add("linear_value_head_dim", "128");
    mv.add("linear_conv_kernel_dim", "4");
    mv.add("output_gate_type", "sigmoid");
    mv.add("num_experts", "256");
    mv.add("num_experts_per_tok", "8");
    mv.add("shared_expert_intermediate_size", "512");
    mv.add("indexer_n_heads", "4");
    mv.add("indexer_kv_heads", "1");
    mv.add("indexer_head_dim", "128");
    mv.add("indexer_budget", "2048");
    mv.add("indexer_compress_ratio", "4");
    mv.add("ple_layer_ids", "2");
    mv.add("ple_embed_dim", "2048");
    mv.add("ple_conv_kernel_size", "4");
    mv.add("ngram_size", "3");
    mv.add("heads_per_ngram", "8");
    mv.add("ngram_vocab_size_base", "1024");
    mv.add("make_ngram_vocab_size_divisible_by", "128");
    mv.add("split_ngram_parts", "4");
    mv.add("eos_token_id", "248044");
    mv.add("draft.architectures", "DFlash2DraftModel");
    mv.add("draft.num_hidden_layers", "2");
    mv.add("draft.head_dim", "128");
    mv.add("draft.num_attention_heads", "16");
    mv.add("draft.num_key_value_heads", "2");
    mv.add("draft.intermediate_size", "6144");
    mv.add("draft.rms_norm_eps", "1e-06");
    mv.add("draft.rope_theta", "10000000");
    mv.add("draft.vocab_size", "248320");
    mv.add("draft.is_causal", "1");
    mv.add("draft.use_sliding_window", "1");
    mv.add("draft.sliding_window", "2048");
    mv.add("draft.dflash_config.target_layer_ids", "1 3");
    mv.add("draft.dflash_config.block_size", "8");
    mv.add("draft.dflash_config.mask_token_id", "248077");
    mv.add("draft.dflash_config.selector_rank", "256");
    mv.add("draft.dflash_config.selector_top_k", "16");
    mv.add("draft.dflash_config.conv_kernel_size", "2");
    mv.add("draft.dflash_config.conv_group_size", "16");
    const RadModelMeta meta = mv.build("qwen4moe", /*n_layer=*/4, 2048, 16, 2, 256, 512, 248320);

    RadEncoding w8h = rad_enc_affine(RAD_I8, RAD_BF16, 1, rad::arch::RAD_SCALE_GROUP);
    std::strncpy(w8h.transform, "fwht128", RAD_ENC_STR - 1);

    /* 1. Fused ssm_inz + ssm_ab hybrid i8a8h across TP1, TP2, TP4. */
    for (int world : {1, 2, 4}) {
        RadBuilder fb;
        fb.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", w8h } };
        RadBuildCtx ctx = make_ctx(0, world, /*max_spec=*/7);
        REQUIRE_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx), RAD_OK);

        const auto& m = qwen4moe_ktq::g_model[0];
        CHECK(m.trunk_i8);
        CHECK(m.trunk_rot);
        CHECK(m.gcfg.trunk_i8);
        CHECK(m.gcfg.fused_inz);
        CHECK(!m.g.w_bf16);
        CHECK_EQ(m.hccfg.quant, 1);
        CHECK_EQ(m.hccfg.codes_i8, 1);
        CHECK(m.a_x.q8_fed && m.a_x.q8_rot && m.a_x.q8 != 0 && m.a_x.q == 0);
        CHECK(m.a_attn.q8_fed && m.a_attn.q8_rot && m.a_attn.q8 != 0 && m.a_attn.q == 0);
        CHECK(m.a_go.q8_fed && m.a_go.q8_rot && m.a_go.q8 != 0 && m.a_go.q == 0);
        CHECK(m.a_sff.q8_fed && m.a_sff.q8_rot && m.a_sff.q8 != 0 && m.a_sff.q == 0);

        CHECK(m.layers[0].hc_mix.mix_e4m3);
        CHECK(m.layers[0].hc_mix.xrot);
        CHECK(m.layers[0].gdn.in_lin.i8);
        CHECK(m.layers[0].gdn.out_lin.i8);
        CHECK(m.layers[0].gdn.cr_codes);
        CHECK(m.layers[3].attn.trunk_i8);
        CHECK(m.layers[3].attn.qg_lin.i8);
        CHECK(m.layers[3].attn.o_lin.i8);
        CHECK(m.layers[0].mlp.sh_gate_up.i8);
        CHECK(m.layers[0].mlp.sh_down.i8);
        CHECK(!m.layers[0].mlp.sh_gu_ktq);
        CHECK(!m.layers[0].mlp.sh_dn_ktq);
        REQUIRE_EQ(m.ples.size(), (size_t)1);
        CHECK(m.ples[0].ple.key.i8);
        CHECK(m.ples[0].ple.value.i8);

        /* Stock fused ops active alongside KTQ routed experts. */
        CHECK(has_op(fb, "gdn_conv_recurrent_update_had"));
        CHECK(has_op(fb, "attn_paged_gate_had_quant"));
        CHECK(has_op(fb, "gate_had_quant_i8g"));
        CHECK(has_op(fb, "gated_had_quant_i8g"));
        CHECK(has_op(fb, "moe_ktq_gate_up"));
        CHECK(has_op(fb, "moe_ktq_down"));
        CHECK_EQ(count_op(fb, "ktqi_dense"), 0);

        /* Unrotated i8 output.weight shared directly with DFlash2 logit_rerank. */
        CHECK(!m.wt_lm_head.is_ktq);
        CHECK_EQ(m.lm_head_dtype, (uint32_t)RAD_I8);
        CHECK_EQ(m.df.w_lm, m.wt_lm_head.w_bf16);
        CHECK_EQ(m.df.op_rr_ext, (rad_op)0);
        CHECK(has_op(fb, "logit_rerank"));
        CHECK(!has_op(fb, "ktqi_rerank"));

        /* Exercise decode, prefill, DFlash2 context, and DFlash2 query passes. */
        run_dummy_step(fb, 1, RAD_PHASE_DECODE, 64, qwen4moe_ktq::step);
        run_dummy_step(fb, 16, RAD_PHASE_PREFILL, 0, qwen4moe_ktq::step);

        RadBatch b{};
        int32_t tids[8] = {10, 11, 12, 13, 14, 15, 16, 17};
        int32_t pos[8]  = {0, 1, 2, 3, 4, 5, 6, 7};
        int32_t sids[1] = {0};
        int32_t oids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        int32_t cu[2]   = {0, 8};
        int32_t used[1] = {8};
        int32_t pt[1]   = {0};
        int32_t sl[8]   = {0, 1, 2, 3, 4, 5, 6, 7};
        int32_t cl[1]   = {8};
        std::vector<RadKVGroupBatch> kvs;
        for (size_t gi = 0; gi < fb.kv_groups.size(); ++gi) {
            RadKVGroupBatch kb{};
            kb.group = (rad_kvgroup)(gi + 1);
            kb.block_table = pt; kb.block_table_pitch = 1;
            kb.slot_mapping = sl; kb.seqused = used;
            kb.state_index = sids; kb.state_index_pitch = 1;
            kvs.push_back(kb);
        }
        b.phase = RAD_PHASE_DECODE;
        b.n_seq = 1; b.n_tok = 8; b.n_out = 8; b.n_spec = 7;
        b.n_seq_decode = 1; b.n_tok_decode = 8;
        b.token_ids = tids; b.positions = pos; b.seq_ids = sids; b.out_ids = oids;
        b.ctx_lens = cl; b.cu_seqlens = cu; b.max_q_len = 8; b.max_ctx_len = 16;
        b.kv = kvs.data(); b.n_kv_groups = (int)kvs.size();

        RadCtx rc_trunk{};
        rc_trunk.b = &fb; rc_trunk.rank = 0; rc_trunk.world = world; rc_trunk.slot_base = 0;
        qwen4moe_ktq::step(&rc_trunk, &b);
        CHECK(rc_trunk.step_fail.empty());

        RadBatch bc = b;
        bc.draft_pass = -1;
        RadCtx rc_ctx{};
        rc_ctx.b = &fb; rc_ctx.rank = 0; rc_ctx.world = world; rc_ctx.slot_base = 0;
        qwen4moe_ktq::step(&rc_ctx, &bc);
        CHECK(rc_ctx.step_fail.empty());

        RadBatch bq = b;
        int32_t qids[8] = {17, 248077, 248077, 248077, 248077, 248077, 248077, 248077};
        bq.draft_pass = 1; bq.token_ids = qids; bq.n_out = 7; bq.out_ids = oids + 1;
        RadCtx rc_q{};
        rc_q.b = &fb; rc_q.rank = 0; rc_q.world = world; rc_q.slot_base = 0;
        qwen4moe_ktq::step(&rc_q, &bq);
        CHECK(rc_q.step_fail.empty());
    }

    /* 2. Split ssm_qkv / ssm_z hybrid i8a8h fallback at TP2 when ssm_inz is absent. */
    TEST_TRUNK_I8 = 2;
    {
        RadBuilder fb;
        fb.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", w8h } };
        RadBuildCtx ctx = make_ctx(0, 2, /*max_spec=*/7);
        REQUIRE_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx), RAD_OK);
        const auto& m = qwen4moe_ktq::g_model[0];
        CHECK(m.trunk_i8);
        CHECK(!m.gcfg.fused_inz);
        CHECK(m.layers[0].gdn.in_lin.i8);
        CHECK(m.layers[0].gdn.z_lin.i8);
        CHECK(m.layers[0].gdn.out_lin.i8);
        run_dummy_step(fb, 1, RAD_PHASE_DECODE, 64, qwen4moe_ktq::step);
        run_dummy_step(fb, 16, RAD_PHASE_PREFILL, 0, qwen4moe_ktq::step);
    }

    TEST_TRUNK_I8 = 0;
    TEST_HEAD_I8  = 0;
    TEST_DENSE_KTQ = 1;
}

/* Verify KtqAq input sharing and PRE_SIGMOID_MUL / PRE_MUL / PRE_SILU_MUL fusion on pure-KTQ
 * containers with ktq.act.*=a8g128 metadata (#100). */
TEST(qwen4_pure_ktq_a8g128_aq_sharing_and_fusion) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_MTP_PLAIN     = 0;
    TEST_DENSE_KTQ     = 1;
    TEST_SHARED_KTQ    = 1;
    TEST_TRUNK_I8      = 0;
    TEST_HEAD_KTQ      = 1;
    TEST_HEAD_I8       = 0;
    TEST_N_EMBD        = 2048;
    TEST_N_FF_EXP      = 512;
    TEST_N_FF_SHEXP    = 512;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    MetaVec mv;
    mv.add("model_type", "qwen4_moe");
    mv.add("hc_count", "4");
    mv.add("hc_lowrank", "256");
    mv.add("partial_rotary_factor", "0.25");
    mv.add("layer_types",
           "linear_attention linear_attention linear_attention full_attention");
    mv.add("linear_num_key_heads", "16");
    mv.add("linear_num_value_heads", "32");
    mv.add("linear_key_head_dim", "128");
    mv.add("linear_value_head_dim", "128");
    mv.add("linear_conv_kernel_dim", "4");
    mv.add("output_gate_type", "sigmoid");
    mv.add("num_experts", "256");
    mv.add("num_experts_per_tok", "8");
    mv.add("shared_expert_intermediate_size", "512");
    mv.add("indexer_n_heads", "4");
    mv.add("indexer_kv_heads", "1");
    mv.add("indexer_head_dim", "128");
    mv.add("indexer_budget", "2048");
    mv.add("indexer_compress_ratio", "4");
    for (int l = 0; l < 4; ++l) {
        const std::string p = "ktq.act.blk." + std::to_string(l) + ".";
        mv.add((p + "ffn_gate_up_shexp.weight").c_str(), "a8g128");
        mv.add((p + "ffn_down_shexp.weight").c_str(), "a8g128");
        if (l == 3) {
            mv.add((p + "attn_qg.weight").c_str(), "a8g128");
            mv.add((p + "attn_k.weight").c_str(), "a8g128");
            mv.add((p + "attn_v.weight").c_str(), "a8g128");
            mv.add((p + "attn_output.weight").c_str(), "a8g128");
        } else {
            mv.add((p + "ssm_qkv.weight").c_str(), "a8g128");
            mv.add((p + "ssm_z.weight").c_str(), "a8g128");
            mv.add((p + "ssm_out.weight").c_str(), "a8g128");
        }
    }
    const RadModelMeta meta = mv.build("qwen4moe", /*n_layer=*/4, 2048, 16, 2, 256, 512, 248320);

    RadBuilder fb;
    RadBuildCtx ctx = make_ctx(0, 2, /*max_spec=*/0);
    ctx.max_tok = 256;
    REQUIRE_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx), RAD_OK);

    const auto& m = qwen4moe_ktq::g_model[0];
    CHECK(!m.trunk_i8);
    CHECK(m.layers[0].gdn.aq_in.op != 0);
    CHECK(m.layers[3].attn.aq_in.op != 0);
    CHECK(m.layers[3].attn.aq_o.op != 0);
    CHECK(m.layers[3].attn.aq_o_sig.op != 0);
    CHECK(m.layers[0].mlp.aq_sh_dn.op != 0);

    auto has_aq_pre = [&](const char* pre_val) -> bool {
        for (const auto& op : fb.ops) {
            if (op.op != KTQI_OP_ACTQ) continue;
            for (const auto& pp : op.p)
                if (pp.key == "pre" && pp.sval == pre_val) return true;
        }
        return false;
    };
    CHECK(has_aq_pre("none"));
    CHECK(has_aq_pre("mul"));
    CHECK(has_aq_pre("sigmoid_mul"));
    CHECK(has_aq_pre("silu_mul"));

    /* Decode (T=1 <= 64): attn uses aq_o_sig (sigmoid_mul, xb form) without standalone
     * sigmoid/mul; shared expert uses aq_sh_dn (silu_mul, xb form) without standalone silu_mul. */
    {
        RadCtx dc{};
        dc.b = &fb; dc.rank = 0; dc.world = 2; dc.slot_base = 0;
        int32_t tids[1] = {42}, pos[1] = {10}, slots[1] = {10}, cu[2] = {0, 1};
        int32_t cl[1] = {10}, sq[1] = {11}, bt[4] = {0, 1, 2, 3}, sidx[1] = {0};
        int32_t nacc[1] = {1}, oids[1] = {0};
        std::vector<RadKVGroupBatch> kvb;
        for (size_t gi = 0; gi < fb.kv_groups.size(); ++gi) {
            RadKVGroupBatch kb{};
            kb.group = (rad_kvgroup)(gi + 1);
            kb.slot_mapping = slots; kb.block_table = bt; kb.block_table_pitch = 4;
            kb.seqused = sq; kb.state_index = sidx; kb.state_index_pitch = 1;
            kvb.push_back(kb);
        }
        RadBatch b{};
        b.n_tok = 1; b.n_seq = 1; b.n_out = 1; b.phase = RAD_PHASE_DECODE;
        b.max_q_len = 1; b.max_ctx_len = 10;
        b.token_ids = tids; b.positions = pos; b.cu_seqlens = cu; b.ctx_lens = cl;
        b.num_accepted = nacc; b.out_ids = oids;
        b.kv = kvb.data(); b.n_kv_groups = (int)kvb.size();
        qwen4moe_ktq::step(&dc, &b);
        CHECK(dc.step_fail.empty());
        bool saw_aq_sig = false, saw_aq_silu = false, saw_attn_sigmoid = false;
        for (const auto& is : dc.issues) {
            if (is.op == m.layers[3].attn.aq_o_sig.op || is.op == m.layers[3].attn.aq_o_sig.op_xb)
                saw_aq_sig = true;
            if (is.op == m.layers[0].mlp.aq_sh_dn.op || is.op == m.layers[0].mlp.aq_sh_dn.op_xb)
                saw_aq_silu = true;
            if (is.op == m.layers[3].attn.op_sigmoid)
                saw_attn_sigmoid = true;
        }
        CHECK(saw_aq_sig);
        CHECK(saw_aq_silu);
        CHECK(!saw_attn_sigmoid);
    }

    /* Prefill (T=160 >= KTQI_AQ_MIN_ROWS=129 and > qk_rows=64): attn uses sigmoid + aq_o
     * (pre=mul) and skips standalone mul. */
    {
        RadCtx pc{};
        pc.b = &fb; pc.rank = 0; pc.world = 2; pc.slot_base = 0;
        const int64_t NT = 160;
        std::vector<int32_t> tids((size_t)NT, 42), pos((size_t)NT), slots((size_t)NT);
        for (int64_t i = 0; i < NT; ++i) { pos[(size_t)i] = (int32_t)i; slots[(size_t)i] = (int32_t)i; }
        int32_t cu[2] = {0, (int32_t)NT}, cl[1] = {0}, sq[1] = {(int32_t)NT};
        int32_t bt[64] = {}; for (int i = 0; i < 64; ++i) bt[i] = i;
        int32_t sidx[1] = {0}, nacc[1] = {1}, oids[1] = {(int32_t)(NT - 1)};
        std::vector<RadKVGroupBatch> kvb;
        for (size_t gi = 0; gi < fb.kv_groups.size(); ++gi) {
            RadKVGroupBatch kb{};
            kb.group = (rad_kvgroup)(gi + 1);
            kb.slot_mapping = slots.data(); kb.block_table = bt; kb.block_table_pitch = 64;
            kb.seqused = sq; kb.state_index = sidx; kb.state_index_pitch = 1;
            kvb.push_back(kb);
        }
        RadBatch b{};
        b.n_tok = NT; b.n_seq = 1; b.n_out = 1; b.phase = RAD_PHASE_PREFILL;
        b.max_q_len = (int32_t)NT; b.max_ctx_len = 0;
        b.token_ids = tids.data(); b.positions = pos.data(); b.cu_seqlens = cu; b.ctx_lens = cl;
        b.num_accepted = nacc; b.out_ids = oids;
        b.kv = kvb.data(); b.n_kv_groups = (int)kvb.size();
        qwen4moe_ktq::step(&pc, &b);
        CHECK(pc.step_fail.empty());
        bool saw_aq_mul = false, saw_attn_sigmoid = false, saw_attn_mul = false;
        for (const auto& is : pc.issues) {
            if (is.op == m.layers[3].attn.aq_o.op)    saw_aq_mul = true;
            if (is.op == m.layers[3].attn.op_sigmoid) saw_attn_sigmoid = true;
            if (is.op == m.layers[3].attn.op_gate)    saw_attn_mul = true;
        }
        CHECK(saw_aq_mul);
        CHECK(saw_attn_sigmoid);
        CHECK(!saw_attn_mul);
    }

    TEST_SHARED_KTQ = 0;
    TEST_HEAD_KTQ   = 0;
}

/* Verify sparse KV streaming (kv_stream_ok=1, --kv-resident): ring-addressed decode/verify
 * resolves selections via kv_resolve and stores via qk_norm_rope_gate_kv_store_streamed,
 * staged prefill skips kv_resolve and brackets attention with kv_stage_wait / kv_stage_next,
 * and non-QSA ring-bound batches fail cleanly via rad_step_fail (#99). */
TEST(qwen4_kv_stream_ok_ring_and_staged_prefill) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_MTP_PLAIN     = 0;
    TEST_DENSE_KTQ     = 1;
    TEST_SHARED_KTQ    = 0;
    TEST_TRUNK_I8      = 0;
    TEST_HEAD_KTQ      = 0;
    TEST_HEAD_I8       = 0;
    TEST_N_EMBD        = 2048;
    TEST_N_FF_EXP      = 512;
    TEST_N_FF_SHEXP    = 512;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    MetaVec mv;
    mv.add("model_type", "qwen4_moe");
    mv.add("hc_count", "4");
    mv.add("hc_lowrank", "256");
    mv.add("partial_rotary_factor", "0.25");
    mv.add("layer_types",
           "linear_attention linear_attention linear_attention full_attention");
    mv.add("linear_num_key_heads", "16");
    mv.add("linear_num_value_heads", "32");
    mv.add("linear_key_head_dim", "128");
    mv.add("linear_value_head_dim", "128");
    mv.add("linear_conv_kernel_dim", "4");
    mv.add("output_gate_type", "sigmoid");
    mv.add("num_experts", "256");
    mv.add("num_experts_per_tok", "8");
    mv.add("shared_expert_intermediate_size", "512");
    mv.add("indexer_n_heads", "4");
    mv.add("indexer_kv_heads", "1");
    mv.add("indexer_head_dim", "128");
    mv.add("indexer_budget", "2048");
    mv.add("indexer_compress_ratio", "4");
    const RadModelMeta meta = mv.build("qwen4moe", /*n_layer=*/4, 2048, 16, 2, 256, 512, 248320);

    RadArchProbe pr{};
    CHECK_EQ(qwen4moe_ktq::probe(&meta, &pr), RAD_OK);
    CHECK_EQ(pr.kv_stream_ok, 1);

    RadBuilder fb;
    fb.kv_block = 4;
    RadBuildCtx ctx = make_ctx(/*rank=*/0, /*world=*/1, /*max_spec=*/3);
    ctx.max_tok            = 128;
    ctx.kv_resident_blocks = 1024;
    ctx.kv_host_tokens     = 8192;
    REQUIRE_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx), RAD_OK);

    const auto& m = qwen4moe_ktq::g_model[0];
    const auto& fa = m.layers[3].attn;
    CHECK(fa.op_kv_stream != 0);
    CHECK(fa.op_qk_stream != 0);
    CHECK(fa.op_resolve != 0);
    CHECK(has_op(fb, "kv_store_streamed"));
    CHECK(has_op(fb, "qk_norm_rope_gate_kv_store_streamed"));
    CHECK(has_op(fb, "kv_resolve"));

    const int64_t bbytes = rad_kv_layer_bytes(&fb, m.kv_full);
    REQUIRE(bbytes > 0);
    const int64_t n_blocks = 2048;
    const int64_t n_slots  = 512;
    std::vector<uint8_t> host_buf((size_t)(4 * n_blocks * 16), 0);
    std::vector<int32_t> res_buf((size_t)(4 * n_blocks), -1);
    std::vector<int32_t> sb_buf((size_t)(4 * n_slots), -1);
    std::vector<int32_t> ss_buf((size_t)(4 * n_slots * 2), 0);
    int32_t ctl_buf[16] = {};
    RadKVStream st{};
    st.host              = host_buf.data();
    st.res               = res_buf.data();
    st.slot_block        = sb_buf.data();
    st.slot_state        = ss_buf.data();
    st.ctl               = ctl_buf;
    st.block_bytes       = bbytes;
    st.host_layer_stride = n_blocks * bbytes;
    st.slots             = n_slots;

    /* 1. Ring-addressed decode (T=1) and verify (T=8) under qsa_exact_to: must force sparse path,
     *    issue qk_norm_rope_gate_kv_store_streamed and kv_resolve before attn_paged. */
    for (int64_t NT : {1LL, 8LL}) {
        RadCtx dc{};
        dc.b = &fb; dc.rank = 0; dc.world = 1; dc.slot_base = 0;
        dc.stage_on = false;
        std::vector<int32_t> tids((size_t)NT, 42), pos((size_t)NT), slots((size_t)NT);
        for (int64_t i = 0; i < NT; ++i) { pos[(size_t)i] = 64 + (int32_t)i; slots[(size_t)i] = (int32_t)i; }
        int32_t cu[2] = {0, (int32_t)NT}, cl[1] = {64}, sq[1] = {64 + (int32_t)NT};
        int32_t bt[32] = {}; for (int i = 0; i < 32; ++i) bt[i] = i;
        int32_t sidx[1] = {0}, nacc[1] = {1}, oids[1] = {(int32_t)(NT - 1)};
        std::vector<RadKVGroupBatch> kvb;
        for (size_t gi = 0; gi < fb.kv_groups.size(); ++gi) {
            RadKVGroupBatch kb{};
            kb.group = (rad_kvgroup)(gi + 1);
            kb.slot_mapping = slots.data(); kb.block_table = bt; kb.block_table_pitch = 32;
            kb.seqused = sq; kb.state_index = sidx; kb.state_index_pitch = 1;
            if (kb.group == m.kv_full) kb.stream = &st;
            kvb.push_back(kb);
        }
        RadBatch b{};
        b.n_tok = NT; b.n_seq = 1; b.n_out = 1; b.phase = RAD_PHASE_DECODE;
        b.max_q_len = (int32_t)NT; b.max_ctx_len = 64;
        b.token_ids = tids.data(); b.positions = pos.data(); b.cu_seqlens = cu; b.ctx_lens = cl;
        b.num_accepted = nacc; b.out_ids = oids;
        b.kv = kvb.data(); b.n_kv_groups = (int)kvb.size();
        qwen4moe_ktq::step(&dc, &b);
        CHECK(dc.step_fail.empty());
        int idx_store = -1, idx_resolve = -1, idx_attn = -1;
        for (int i = 0; i < (int)dc.issues.size(); ++i) {
            if (dc.issues[i].op == fa.op_qk_stream) idx_store = i;
            if (dc.issues[i].op == fa.op_resolve)   idx_resolve = i;
            if (dc.issues[i].op == fa.op_attn)      idx_attn = i;
        }
        CHECK(idx_store >= 0);
        CHECK(idx_resolve > idx_store);
        CHECK(idx_attn > idx_resolve);
    }

    /* 2. Staged prefill (T=96 > qk_rows=64, stage_on=true): must stage layer before
     *    kv_store_streamed + identity kv_store, skip kv_resolve, and trigger kv_stage_next
     *    after attention. */
    {
        RadCtx pc{};
        pc.b = &fb; pc.rank = 0; pc.world = 1; pc.slot_base = 0;
        pc.stage_on = true;
        const int64_t NT = 96;
        std::vector<int32_t> tids((size_t)NT, 42), pos((size_t)NT), slots((size_t)NT);
        for (int64_t i = 0; i < NT; ++i) { pos[(size_t)i] = (int32_t)i; slots[(size_t)i] = (int32_t)i; }
        int32_t cu[2] = {0, (int32_t)NT}, cl[1] = {0}, sq[1] = {(int32_t)NT};
        int32_t bt[32] = {}; for (int i = 0; i < 32; ++i) bt[i] = i;
        int32_t sidx[1] = {0}, nacc[1] = {1}, oids[1] = {(int32_t)(NT - 1)};
        std::vector<RadKVGroupBatch> kvb;
        for (size_t gi = 0; gi < fb.kv_groups.size(); ++gi) {
            RadKVGroupBatch kb{};
            kb.group = (rad_kvgroup)(gi + 1);
            kb.slot_mapping = slots.data(); kb.block_table = bt; kb.block_table_pitch = 32;
            kb.seqused = sq; kb.state_index = sidx; kb.state_index_pitch = 1;
            if (kb.group == m.kv_full) kb.stream = &st;
            kvb.push_back(kb);
        }
        RadBatch b{};
        b.n_tok = NT; b.n_seq = 1; b.n_out = 1; b.phase = RAD_PHASE_PREFILL;
        b.max_q_len = (int32_t)NT; b.max_ctx_len = 0;
        b.token_ids = tids.data(); b.positions = pos.data(); b.cu_seqlens = cu; b.ctx_lens = cl;
        b.num_accepted = nacc; b.out_ids = oids;
        b.kv = kvb.data(); b.n_kv_groups = (int)kvb.size();
        qwen4moe_ktq::step(&pc, &b);
        CHECK(pc.step_fail.empty());
        int idx_stream = -1, idx_ident = -1, idx_resolve = -1, idx_attn = -1;
        for (int i = 0; i < (int)pc.issues.size(); ++i) {
            if (pc.issues[i].op == fa.op_kv_stream) idx_stream = i;
            if (pc.issues[i].op == fa.op_kv_store)  idx_ident = i;
            if (pc.issues[i].op == fa.op_resolve)   idx_resolve = i;
            if (pc.issues[i].op == fa.op_attn)      idx_attn = i;
        }
        CHECK(idx_stream >= 0);
        CHECK(idx_ident > idx_stream);
        CHECK_EQ(idx_resolve, -1);
        CHECK(idx_attn > idx_ident);
        REQUIRE_EQ(pc.stages.size(), (size_t)1);
        REQUIRE_EQ(pc.stages_next.size(), (size_t)1);
        CHECK(pc.stages[0].issue <= (size_t)idx_stream);
        CHECK(pc.stages_next[0].issue > (size_t)idx_attn);
    }

    /* 3. Ring-bound pass without QSA selection must fail cleanly via rad_step_fail. */
    {
        MetaVec mv_no_qsa;
        mv_no_qsa.add("model_type", "qwen4_moe");
        mv_no_qsa.add("hc_count", "4");
        mv_no_qsa.add("hc_lowrank", "256");
        mv_no_qsa.add("partial_rotary_factor", "0.25");
        mv_no_qsa.add("layer_types",
                      "linear_attention linear_attention linear_attention full_attention");
        mv_no_qsa.add("linear_num_key_heads", "16");
        mv_no_qsa.add("linear_num_value_heads", "32");
        mv_no_qsa.add("linear_key_head_dim", "128");
        mv_no_qsa.add("linear_value_head_dim", "128");
        mv_no_qsa.add("linear_conv_kernel_dim", "4");
        mv_no_qsa.add("output_gate_type", "sigmoid");
        mv_no_qsa.add("num_experts", "64");
        mv_no_qsa.add("num_experts_per_tok", "8");
        mv_no_qsa.add("shared_expert_intermediate_size", "512");
        const RadModelMeta meta_nq = mv_no_qsa.build("qwen4moe", 4, 2048, 16, 2, 256, 512);
        RadBuilder fb_nq;
        RadBuildCtx ctx_nq = make_ctx(0, 1, 0);
        REQUIRE_EQ(qwen4moe_ktq::declare(&fb_nq, &meta_nq, &ctx_nq), RAD_OK);
        const auto& m_nq = qwen4moe_ktq::g_model[0];
        RadCtx dc{};
        dc.b = &fb_nq; dc.rank = 0; dc.world = 1; dc.slot_base = 0;
        int32_t tids[1] = {42}, pos[1] = {10}, slots[1] = {10}, cu[2] = {0, 1};
        int32_t cl[1] = {10}, sq[1] = {11}, bt[4] = {0, 1, 2, 3}, sidx[1] = {0};
        int32_t nacc[1] = {1}, oids[1] = {0};
        std::vector<RadKVGroupBatch> kvb;
        for (size_t gi = 0; gi < fb_nq.kv_groups.size(); ++gi) {
            RadKVGroupBatch kb{};
            kb.group = (rad_kvgroup)(gi + 1);
            kb.slot_mapping = slots; kb.block_table = bt; kb.block_table_pitch = 4;
            kb.seqused = sq; kb.state_index = sidx; kb.state_index_pitch = 1;
            if (kb.group == m_nq.kv_full) kb.stream = &st;
            kvb.push_back(kb);
        }
        RadBatch b{};
        b.n_tok = 1; b.n_seq = 1; b.n_out = 1; b.phase = RAD_PHASE_DECODE;
        b.max_q_len = 1; b.max_ctx_len = 10;
        b.token_ids = tids; b.positions = pos; b.cu_seqlens = cu; b.ctx_lens = cl;
        b.num_accepted = nacc; b.out_ids = oids;
        b.kv = kvb.data(); b.n_kv_groups = (int)kvb.size();
        qwen4moe_ktq::step(&dc, &b);
        CHECK(!dc.step_fail.empty());
    }
}

/* Verify Wave 1 lossless stock-op fusions:
 * - DFlash2 context rmsnorm_had_quant_i8g / rmsnorm_quant_fp8 + refusal fallback.
 * - Stock gemm_nt_q_multi (M <= 16, plain i8a8h, group 128) in DFlash2 (context K+V, query Q+K+V)
 *   and AttnQsaKTQ (hybrid QG+K+V, including TP4 KV-spanned), M > 16 fallback, refusal fallback,
 *   and KTQ_FUSE_MULTI_GEMM=0 A/B toggle. */
TEST(qwen4_wave1_multi_gemm_and_dflash2_fusions) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_MTP_PLAIN     = 0;
    TEST_DENSE_KTQ     = 0;
    TEST_SHARED_KTQ    = 0;
    TEST_TRUNK_I8      = 1;
    TEST_PURE_SSM_AB   = 0;
    TEST_HEAD_KTQ      = 0;
    TEST_HEAD_I8       = 1;
    TEST_N_EMBD        = 2048;
    TEST_N_FF_EXP      = 512;
    TEST_N_FF_SHEXP    = 512;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    MetaVec mv;
    mv.add("model_type", "qwen4_moe");
    mv.add("hc_count", "4");
    mv.add("hc_lowrank", "256");
    mv.add("partial_rotary_factor", "0.25");
    mv.add("layer_types",
           "linear_attention linear_attention linear_attention full_attention");
    mv.add("linear_num_key_heads", "16");
    mv.add("linear_num_value_heads", "32");
    mv.add("linear_key_head_dim", "128");
    mv.add("linear_value_head_dim", "128");
    mv.add("linear_conv_kernel_dim", "4");
    mv.add("output_gate_type", "sigmoid");
    mv.add("num_experts", "256");
    mv.add("num_experts_per_tok", "8");
    mv.add("shared_expert_intermediate_size", "512");
    mv.add("indexer_n_heads", "4");
    mv.add("indexer_kv_heads", "1");
    mv.add("indexer_head_dim", "128");
    mv.add("indexer_budget", "2048");
    mv.add("indexer_compress_ratio", "4");
    mv.add("draft.architectures", "DFlash2DraftModel");
    mv.add("draft.num_hidden_layers", "2");
    mv.add("draft.head_dim", "128");
    mv.add("draft.num_attention_heads", "16");
    mv.add("draft.num_key_value_heads", "2");
    mv.add("draft.intermediate_size", "6144");
    mv.add("draft.rms_norm_eps", "1e-06");
    mv.add("draft.rope_theta", "10000000");
    mv.add("draft.vocab_size", "248320");
    mv.add("draft.is_causal", "1");
    mv.add("draft.use_sliding_window", "1");
    mv.add("draft.sliding_window", "2048");
    mv.add("draft.dflash_config.target_layer_ids", "1 2");
    mv.add("draft.dflash_config.block_size", "8");
    mv.add("draft.dflash_config.mask_token_id", "248077");
    mv.add("draft.dflash_config.selector_rank", "256");
    mv.add("draft.dflash_config.selector_top_k", "16");
    mv.add("draft.dflash_config.conv_kernel_size", "2");
    mv.add("draft.dflash_config.conv_group_size", "16");
    const RadModelMeta meta = mv.build("qwen4moe", /*n_layer=*/4, 2048, 16, 2, 256, 512, 248320);

    RadEncoding w8h = rad_enc_affine(RAD_I8, RAD_BF16, 1, rad::arch::RAD_SCALE_GROUP);
    std::strncpy(w8h.transform, "fwht128", RAD_ENC_STR - 1);

    auto count_issued_op = [](const RadCtx& rc, rad_op h) -> int {
        int n = 0;
        for (const auto& is : rc.issues)
            if (is.op == h) ++n;
        return n;
    };

    /* 1. Enabled by default across TP1, TP2, TP4 (TP4 exercises KV-spanned attn_k/v). */
    unsetenv("KTQ_FUSE_MULTI_GEMM");
    for (int world : {1, 2, 4}) {
        RadBuilder fb;
        fb.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", w8h } };
        RadBuildCtx ctx = make_ctx(0, world, /*max_spec=*/7);
        ctx.max_tok = 64;
        REQUIRE_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx), RAD_OK);

        const auto& m = qwen4moe_ktq::g_model[0];
        CHECK(m.df.op_cnorm_q != 0);
        CHECK_EQ(m.df.op_cnorm, (rad_op)0);
        CHECK_EQ(m.df.op_qc, (rad_op)0);
        CHECK(m.df.op_ckv_multi[0] != 0 && m.df.op_ckv_multi[1] != 0);
        CHECK(m.df.op_qkv_multi[0] != 0 && m.df.op_qkv_multi[1] != 0);
        CHECK(m.layers[3].attn.op_qkv_multi != 0);

        auto make_kv = [&](std::vector<int32_t>& sl, int32_t* bt, int32_t* sq, int32_t* sidx) {
            std::vector<RadKVGroupBatch> kvs;
            for (size_t gi = 0; gi < fb.kv_groups.size(); ++gi) {
                RadKVGroupBatch kb{};
                kb.group = (rad_kvgroup)(gi + 1);
                kb.block_table = bt; kb.block_table_pitch = 4;
                kb.slot_mapping = sl.data(); kb.seqused = sq;
                kb.state_index = sidx; kb.state_index_pitch = 1;
                kvs.push_back(kb);
            }
            return kvs;
        };

        /* Trunk verify T=8 <= 16: uses attn.op_qkv_multi (21 positional operands). */
        {
            std::vector<int32_t> tids(8, 10), pos(8), sl(8), oids(8);
            for (int i = 0; i < 8; ++i) { pos[i] = i; sl[i] = i; oids[i] = i; }
            int32_t cu[2] = {0, 8}, sids[1] = {0}, cl[1] = {8}, sq[1] = {8}, bt[4] = {0, 1, 2, 3};
            auto kvs = make_kv(sl, bt, sq, sids);
            RadBatch b{};
            b.phase = RAD_PHASE_DECODE; b.n_seq = 1; b.n_tok = 8; b.n_out = 8; b.n_spec = 7;
            b.n_seq_decode = 1; b.n_tok_decode = 8; b.max_q_len = 8; b.max_ctx_len = 16;
            b.token_ids = tids.data(); b.positions = pos.data(); b.seq_ids = sids;
            b.out_ids = oids.data(); b.ctx_lens = cl; b.cu_seqlens = cu;
            b.kv = kvs.data(); b.n_kv_groups = (int)kvs.size();

            RadCtx rc{};
            rc.b = &fb; rc.rank = 0; rc.world = world; rc.slot_base = 0;
            qwen4moe_ktq::step(&rc, &b);
            CHECK(rc.step_fail.empty());
            CHECK_EQ(count_issued_op(rc, m.layers[3].attn.op_qkv_multi), 1);
            CHECK_EQ(count_issued_op(rc, m.layers[3].attn.qg_lin.op), 0);
            CHECK_EQ(count_issued_op(rc, m.layers[3].attn.k_lin.op), 0);
            CHECK_EQ(count_issued_op(rc, m.layers[3].attn.v_lin.op), 0);
            for (const auto& is : rc.issues)
                if (is.op == m.layers[3].attn.op_qkv_multi)
                    CHECK_EQ(is.opd.size(), (size_t)21);

            /* DFlash2 context T=8 <= 16: fused rmsnorm_had_quant_i8g + 2x op_ckv_multi. */
            RadBatch bc = b; bc.draft_pass = -1;
            RadCtx rc_c{};
            rc_c.b = &fb; rc_c.rank = 0; rc_c.world = world; rc_c.slot_base = 0;
            qwen4moe_ktq::step(&rc_c, &bc);
            CHECK(rc_c.step_fail.empty());
            CHECK_EQ(count_issued_op(rc_c, m.df.op_cnorm_q), 1);
            CHECK_EQ(count_issued_op(rc_c, m.df.op_ckv_multi[0]), 1);
            CHECK_EQ(count_issued_op(rc_c, m.df.op_ckv_multi[1]), 1);
            CHECK_EQ(count_issued_op(rc_c, m.df.op_ck[0]), 0);
            CHECK_EQ(count_issued_op(rc_c, m.df.op_cv[0]), 0);
            for (const auto& is : rc_c.issues)
                if (is.op == m.df.op_ckv_multi[0]) CHECK_EQ(is.opd.size(), (size_t)21);

            /* DFlash2 query T=8 <= 16: 2x op_qkv_multi. */
            RadBatch bq = b; bq.draft_pass = 1; bq.n_out = 7; bq.out_ids = oids.data() + 1;
            RadCtx rc_q{};
            rc_q.b = &fb; rc_q.rank = 0; rc_q.world = world; rc_q.slot_base = 0;
            qwen4moe_ktq::step(&rc_q, &bq);
            CHECK(rc_q.step_fail.empty());
            CHECK_EQ(count_issued_op(rc_q, m.df.op_qkv_multi[0]), 1);
            CHECK_EQ(count_issued_op(rc_q, m.df.op_qkv_multi[1]), 1);
            CHECK_EQ(count_issued_op(rc_q, m.df.op_qp[0]), 0);
            CHECK_EQ(count_issued_op(rc_q, m.df.op_kp[0]), 0);
            CHECK_EQ(count_issued_op(rc_q, m.df.op_vp[0]), 0);
            for (const auto& is : rc_q.issues)
                if (is.op == m.df.op_qkv_multi[0]) CHECK_EQ(is.opd.size(), (size_t)21);
        }

        /* M > 16 fallback (T=24): trunk, DFlash2 context, and DFlash2 query all fall back cleanly. */
        {
            std::vector<int32_t> tids(24, 10), pos(24), sl(24), oids(21);
            for (int i = 0; i < 24; ++i) { pos[i] = i; sl[i] = i; }
            for (int i = 0; i < 21; ++i) oids[i] = i;
            int32_t cu[4] = {0, 8, 16, 24}, sids[3] = {0, 1, 2}, cl[3] = {8, 8, 8};
            int32_t sq[3] = {16, 16, 16}, bt[12] = {};
            auto kvs = make_kv(sl, bt, sq, sids);

            RadBatch bp{};
            bp.phase = RAD_PHASE_PREFILL; bp.n_seq = 1; bp.n_tok = 24; bp.n_out = 1;
            bp.max_q_len = 24; bp.max_ctx_len = 0;
            int32_t cu1[2] = {0, 24}, o1[1] = {23};
            bp.token_ids = tids.data(); bp.positions = pos.data(); bp.seq_ids = sids;
            bp.out_ids = o1; bp.ctx_lens = cl; bp.cu_seqlens = cu1;
            bp.kv = kvs.data(); bp.n_kv_groups = (int)kvs.size();

            RadCtx rc_p{};
            rc_p.b = &fb; rc_p.rank = 0; rc_p.world = world; rc_p.slot_base = 0;
            qwen4moe_ktq::step(&rc_p, &bp);
            CHECK(rc_p.step_fail.empty());
            CHECK_EQ(count_issued_op(rc_p, m.layers[3].attn.op_qkv_multi), 0);
            CHECK_EQ(count_issued_op(rc_p, m.layers[3].attn.qg_lin.op), 1);
            CHECK_EQ(count_issued_op(rc_p, m.layers[3].attn.k_lin.op), 1);
            CHECK_EQ(count_issued_op(rc_p, m.layers[3].attn.v_lin.op), 1);

            RadBatch bc = bp; bc.draft_pass = -1;
            RadCtx rc_c{};
            rc_c.b = &fb; rc_c.rank = 0; rc_c.world = world; rc_c.slot_base = 0;
            qwen4moe_ktq::step(&rc_c, &bc);
            CHECK(rc_c.step_fail.empty());
            CHECK_EQ(count_issued_op(rc_c, m.df.op_ckv_multi[0]), 0);
            CHECK_EQ(count_issued_op(rc_c, m.df.op_ck[0]), 1);
            CHECK_EQ(count_issued_op(rc_c, m.df.op_cv[0]), 1);

            RadBatch bq{};
            bq.phase = RAD_PHASE_DECODE; bq.draft_pass = 1; bq.n_seq = 3; bq.n_tok = 24;
            bq.n_out = 21; bq.max_q_len = 8; bq.max_ctx_len = 16;
            bq.token_ids = tids.data(); bq.positions = pos.data(); bq.seq_ids = sids;
            bq.out_ids = oids.data(); bq.ctx_lens = cl; bq.cu_seqlens = cu;
            bq.kv = kvs.data(); bq.n_kv_groups = (int)kvs.size();
            RadCtx rc_q{};
            rc_q.b = &fb; rc_q.rank = 0; rc_q.world = world; rc_q.slot_base = 0;
            qwen4moe_ktq::step(&rc_q, &bq);
            CHECK(rc_q.step_fail.empty());
            CHECK_EQ(count_issued_op(rc_q, m.df.op_qkv_multi[0]), 0);
            CHECK_EQ(count_issued_op(rc_q, m.df.op_qp[0]), 1);
            CHECK_EQ(count_issued_op(rc_q, m.df.op_kp[0]), 1);
            CHECK_EQ(count_issued_op(rc_q, m.df.op_vp[0]), 1);
        }
    }

    /* 2. KTQ_FUSE_MULTI_GEMM=0 A/B toggle disables gemm_nt_q_multi cleanly. */
    setenv("KTQ_FUSE_MULTI_GEMM", "0", 1);
    {
        RadBuilder fb;
        fb.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", w8h } };
        RadBuildCtx ctx = make_ctx(0, 2, /*max_spec=*/7);
        REQUIRE_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx), RAD_OK);
        const auto& m = qwen4moe_ktq::g_model[0];
        CHECK_EQ(m.layers[3].attn.op_qkv_multi, (rad_op)0);
        CHECK_EQ(m.df.op_ckv_multi[0], (rad_op)0);
        CHECK_EQ(m.df.op_qkv_multi[0], (rad_op)0);
        CHECK(!has_op(fb, "gemm_nt_q_multi"));
    }
    unsetenv("KTQ_FUSE_MULTI_GEMM");

    /* 3. Kernel refusal fallbacks restore unfused context norm+quant and separate GEMMs. */
    {
        RadBuilder fb;
        fb.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", w8h } };
        fb.refuse.insert("rmsnorm_had_quant_i8g");
        fb.refuse.insert("gemm_nt_q_multi");
        RadBuildCtx ctx = make_ctx(0, 2, /*max_spec=*/7);
        REQUIRE_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx), RAD_OK);
        const auto& m = qwen4moe_ktq::g_model[0];
        CHECK_EQ(m.df.op_cnorm_q, (rad_op)0);
        CHECK(m.df.op_cnorm != 0 && m.df.op_qc != 0);
        CHECK_EQ(m.df.op_ckv_multi[0], (rad_op)0);
        CHECK_EQ(m.df.op_qkv_multi[0], (rad_op)0);
        CHECK_EQ(m.layers[3].attn.op_qkv_multi, (rad_op)0);
    }

    /* 4. MXFP4 DFlash2: uses rmsnorm_quant_fp8 context fusion and skips gemm_nt_q_multi. */
    {
        const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
        RadBuilder fb;
        fb.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 2, /*max_spec=*/7);
        REQUIRE_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx), RAD_OK);
        const auto& m = qwen4moe_ktq::g_model[0];
        CHECK(!m.df.cfg.act_i8);
        CHECK(m.df.op_cnorm_q != 0);
        CHECK_EQ(fb.op_of(m.df.op_cnorm_q)->op, std::string("rmsnorm_quant_fp8"));
        CHECK_EQ(m.df.op_ckv_multi[0], (rad_op)0);
        CHECK_EQ(m.df.op_qkv_multi[0], (rad_op)0);
    }

    TEST_TRUNK_I8  = 0;
    TEST_HEAD_I8   = 0;
    TEST_DENSE_KTQ = 1;
}

/* Verify pure-KTQ BF16 ssm_ab concat (map_concat + row-sharded op_ab) and backward compatibility
 * with existing split ssm_a / ssm_b containers across TP1, TP2, and TP4. */
TEST(qwen4_wave1_pure_ktq_ssm_ab_compat_and_concat) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_MTP_PLAIN     = 0;
    TEST_DENSE_KTQ     = 1;
    TEST_SHARED_KTQ    = 0;
    TEST_TRUNK_I8      = 0;
    TEST_HEAD_KTQ      = 0;
    TEST_HEAD_I8       = 0;
    TEST_N_EMBD        = 2048;
    TEST_N_FF_EXP      = 512;
    TEST_N_FF_SHEXP    = 512;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    MetaVec mv;
    mv.add("model_type", "qwen4_moe");
    mv.add("hc_count", "4");
    mv.add("hc_lowrank", "256");
    mv.add("partial_rotary_factor", "0.25");
    mv.add("layer_types",
           "linear_attention linear_attention linear_attention full_attention");
    mv.add("linear_num_key_heads", "16");
    mv.add("linear_num_value_heads", "32");
    mv.add("linear_key_head_dim", "128");
    mv.add("linear_value_head_dim", "128");
    mv.add("linear_conv_kernel_dim", "4");
    mv.add("output_gate_type", "sigmoid");
    mv.add("num_experts", "256");
    mv.add("num_experts_per_tok", "8");
    mv.add("shared_expert_intermediate_size", "512");
    const RadModelMeta meta = mv.build("qwen4moe", /*n_layer=*/4, 2048, 16, 2, 256, 512, 248320);

    /* 1. Existing split container (blk.*.ssm_a/b): stays split for backward compatibility. */
    TEST_PURE_SSM_AB = 0;
    {
        RadBuilder fb;
        RadBuildCtx ctx = make_ctx(0, 2, 0);
        REQUIRE_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx), RAD_OK);
        const auto& m = qwen4moe_ktq::g_model[0];
        CHECK(!m.gcfg.fused_ab_bf16);
        CHECK_EQ(m.layers[0].gdn.op_ab, (rad_op)0);
        CHECK(m.layers[0].gdn.op_a != 0 && m.layers[0].gdn.op_b != 0);
        run_dummy_step(fb, 1, RAD_PHASE_DECODE, 32, qwen4moe_ktq::step);
    }

    /* 2. Fused BF16 ssm_ab container (mode 1) and fresh rad-convert (mode 2) on TP1/TP2/TP4. */
    for (int mode : {1, 2}) {
        TEST_PURE_SSM_AB = mode;
        for (int world : {1, 2, 4}) {
            RadBuilder fb;
            RadBuildCtx ctx = make_ctx(world > 1 ? 1 : 0, world, 0);
            REQUIRE_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx), RAD_OK);
            const auto& m = qwen4moe_ktq::g_model[ctx.rank];
            CHECK(!m.trunk_i8);
            CHECK(m.gcfg.fused_ab_bf16);
            CHECK(m.layers[0].gdn.op_ab != 0);
            CHECK_EQ(m.layers[0].gdn.op_a, (rad_op)0);
            CHECK_EQ(m.layers[0].gdn.op_b, (rad_op)0);

            bool found_concat = false;
            for (const auto& mp : fb.maps) {
                if (mp.declared == "blk.0.ssm_ab.weight" && mp.mode == RAD_MAP_CONCAT &&
                    mp.src.size() == 2)
                    found_concat = true;
            }
            CHECK(found_concat);

            /* Verify step issues op_ab and uses rank-local column offsets 0 and a_rows on w.ab. */
            RadCtx rc{};
            rc.b = &fb; rc.rank = ctx.rank; rc.world = world; rc.slot_base = 0;
            int32_t tids[1] = {42}, pos[1] = {10}, slots[1] = {10}, cu[2] = {0, 1};
            int32_t cl[1] = {10}, sq[1] = {11}, bt[4] = {0, 1, 2, 3}, sidx[1] = {0};
            int32_t nacc[1] = {1}, oids[1] = {0};
            std::vector<RadKVGroupBatch> kvb;
            for (size_t gi = 0; gi < fb.kv_groups.size(); ++gi) {
                RadKVGroupBatch kb{};
                kb.group = (rad_kvgroup)(gi + 1);
                kb.slot_mapping = slots; kb.block_table = bt; kb.block_table_pitch = 4;
                kb.seqused = sq; kb.state_index = sidx; kb.state_index_pitch = 1;
                kvb.push_back(kb);
            }
            RadBatch b{};
            b.n_tok = 1; b.n_seq = 1; b.n_out = 1; b.phase = RAD_PHASE_DECODE;
            b.max_q_len = 1; b.max_ctx_len = 10;
            b.token_ids = tids; b.positions = pos; b.cu_seqlens = cu; b.ctx_lens = cl;
            b.num_accepted = nacc; b.out_ids = oids;
            b.kv = kvb.data(); b.n_kv_groups = (int)kvb.size();
            qwen4moe_ktq::step(&rc, &b);
            CHECK(rc.step_fail.empty());
            int ab_count = 0;
            for (const auto& is : rc.issues) {
                if (is.op == m.layers[0].gdn.op_ab) ++ab_count;
                if (is.op == m.layers[0].gdn.op_cr) {
                    /* Operands 5 and 6 are a and b column slices of w.ab: offsets 0 and a_rows. */
                    CHECK_EQ(is.opd[5].offset, (int64_t)0);
                    CHECK_EQ(is.opd[6].offset, m.gcfg.a_rows);
                }
            }
            CHECK_EQ(ab_count, 1);
        }
    }

    TEST_PURE_SSM_AB = 0;
}

/* Verify tail op_gather identity bypass on decode/verify (n_out == T), output_hc skip on
 * zero-output prefill chunks (n_out == 0), sparse prefill gather_h + output_hc(n_out), and
 * full output_hc preservation when a DFlash2 tap reads the final layer. */
TEST(qwen4_wave1_tail_identity_and_sparse_output_hc) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_MTP_PLAIN     = 0;
    TEST_DENSE_KTQ     = 1;
    TEST_SHARED_KTQ    = 0;
    TEST_TRUNK_I8      = 0;
    TEST_PURE_SSM_AB   = 0;
    TEST_HEAD_KTQ      = 0;
    TEST_HEAD_I8       = 0;
    TEST_N_EMBD        = 2048;
    TEST_N_FF_EXP      = 512;
    TEST_N_FF_SHEXP    = 512;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    auto build_meta = [&](const char* tap_ids) {
        MetaVec mv;
        mv.add("model_type", "qwen4_moe");
        mv.add("hc_count", "4");
        mv.add("hc_lowrank", "256");
        mv.add("partial_rotary_factor", "0.25");
        mv.add("layer_types",
               "linear_attention linear_attention linear_attention full_attention");
        mv.add("linear_num_key_heads", "16");
        mv.add("linear_num_value_heads", "32");
        mv.add("linear_key_head_dim", "128");
        mv.add("linear_value_head_dim", "128");
        mv.add("linear_conv_kernel_dim", "4");
        mv.add("output_gate_type", "sigmoid");
        mv.add("num_experts", "256");
        mv.add("num_experts_per_tok", "8");
        mv.add("shared_expert_intermediate_size", "512");
        if (tap_ids) {
            mv.add("draft.architectures", "DFlash2DraftModel");
            mv.add("draft.num_hidden_layers", "1");
            mv.add("draft.head_dim", "128");
            mv.add("draft.num_attention_heads", "16");
            mv.add("draft.num_key_value_heads", "2");
            mv.add("draft.intermediate_size", "6144");
            mv.add("draft.rms_norm_eps", "1e-06");
            mv.add("draft.rope_theta", "10000000");
            mv.add("draft.vocab_size", "248320");
            mv.add("draft.is_causal", "1");
            mv.add("draft.dflash_config.target_layer_ids", tap_ids);
            mv.add("draft.dflash_config.block_size", "8");
            mv.add("draft.dflash_config.mask_token_id", "248077");
            mv.add("draft.dflash_config.selector_rank", "256");
            mv.add("draft.dflash_config.selector_top_k", "16");
            mv.add("draft.dflash_config.conv_kernel_size", "2");
            mv.add("draft.dflash_config.conv_group_size", "16");
        }
        return mv;
    };

    auto run_step = [&](RadBuilder& fb, int64_t n_tok, int64_t n_out, int phase) {
        RadCtx rc{};
        rc.b = &fb; rc.rank = 0; rc.world = 1; rc.slot_base = 0;
        std::vector<int32_t> tids((size_t)n_tok, 42), pos((size_t)n_tok), sl((size_t)n_tok);
        for (int64_t i = 0; i < n_tok; ++i) { pos[(size_t)i] = (int32_t)i; sl[(size_t)i] = (int32_t)i; }
        std::vector<int32_t> oids((size_t)(n_out > 0 ? n_out : 1), (int32_t)(n_tok - 1));
        for (int64_t i = 0; i < n_out; ++i) oids[(size_t)i] = (int32_t)(n_tok - n_out + i);
        int32_t cu[2] = {0, (int32_t)n_tok}, cl[1] = {0}, sq[1] = {(int32_t)n_tok};
        int32_t bt[16] = {}, sidx[1] = {0}, nacc[1] = {1};
        std::vector<RadKVGroupBatch> kvb;
        for (size_t gi = 0; gi < fb.kv_groups.size(); ++gi) {
            RadKVGroupBatch kb{};
            kb.group = (rad_kvgroup)(gi + 1);
            kb.slot_mapping = sl.data(); kb.block_table = bt; kb.block_table_pitch = 16;
            kb.seqused = sq; kb.state_index = sidx; kb.state_index_pitch = 1;
            kvb.push_back(kb);
        }
        RadBatch b{};
        b.phase = phase; b.n_seq = 1; b.n_tok = n_tok; b.n_out = n_out;
        b.max_q_len = (int32_t)n_tok; b.max_ctx_len = 0;
        b.token_ids = tids.data(); b.positions = pos.data(); b.cu_seqlens = cu; b.ctx_lens = cl;
        b.num_accepted = nacc; b.out_ids = n_out > 0 ? oids.data() : nullptr;
        b.kv = kvb.data(); b.n_kv_groups = (int)kvb.size();
        qwen4moe_ktq::step(&rc, &b);
        CHECK(rc.step_fail.empty());
        return rc;
    };

    /* 1. No tail tap: identity bypass on decode/verify, skip on n_out==0, sparse gather_h on prefill. */
    {
        MetaVec mv = build_meta(nullptr);
        const RadModelMeta meta = mv.build("qwen4moe", 4, 2048, 16, 2, 256, 512, 248320);
        RadBuilder fb;
        RadBuildCtx ctx = make_ctx(0, 1, 0);
        REQUIRE_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx), RAD_OK);
        const auto& m = qwen4moe_ktq::g_model[0];
        CHECK(!m.has_tail_tap);
        CHECK(m.op_gather_h != 0);

        /* Decode verify T=8, n_out=8: gathers m.a_x.x into declared m.b_hout before op_logits
         * so core consumers reading prog_.logits_hidden_buf always observe live hidden rows.
         * Final output_hc is either standalone m.mixer.op_read or fused into layers.back().op_ffn_to_next. */
        RadCtx rc_dec = run_step(fb, 8, 8, RAD_PHASE_DECODE);
        int n_mix = 0, n_gh = 0, n_g = 0, n_log = 0;
        rad_buf log_buf = 0;
        for (const auto& is : rc_dec.issues) {
            if (is.op == m.mixer.op_read ||
                (m.layers.back().op_ffn_to_next && is.op == m.layers.back().op_ffn_to_next)) ++n_mix;
            if (is.op == m.op_gather_h)   ++n_gh;
            if (is.op == m.op_gather)     ++n_g;
            if (is.op == m.op_logits) { ++n_log; log_buf = is.opd[0].handle; }
        }
        CHECK_EQ(n_mix, 1);
        CHECK_EQ(n_gh, 0);
        CHECK_EQ(n_g, 1);
        CHECK_EQ(n_log, 1);
        CHECK_EQ(log_buf, m.b_hout);

        /* Middle prefill chunk T=32, n_out=0: skips output_hc, op_gather_h, op_gather, op_logits. */
        RadCtx rc_mid = run_step(fb, 32, 0, RAD_PHASE_PREFILL);
        n_mix = n_gh = n_g = n_log = 0;
        for (const auto& is : rc_mid.issues) {
            if (is.op == m.mixer.op_read ||
                (m.layers.back().op_ffn_to_next && is.op == m.layers.back().op_ffn_to_next)) ++n_mix;
            if (is.op == m.op_gather_h)   ++n_gh;
            if (is.op == m.op_gather)     ++n_g;
            if (is.op == m.op_logits)     ++n_log;
        }
        CHECK_EQ(n_mix, 0);
        CHECK_EQ(n_gh, 0);
        CHECK_EQ(n_g, 0);
        CHECK_EQ(n_log, 0);

        /* Final prefill chunk T=32, n_out=1: gathers 1 row of b_h, runs 1-row output_hc into b_hout. */
        RadCtx rc_fin = run_step(fb, 32, 1, RAD_PHASE_PREFILL);
        n_mix = n_gh = n_g = n_log = 0;
        int64_t mix_n = 0;
        rad_buf mix_in = 0, mix_out = 0;
        log_buf = 0;
        for (const auto& is : rc_fin.issues) {
            if (is.op == m.op_gather_h) ++n_gh;
            if (is.op == m.mixer.op_read) {
                ++n_mix; mix_n = is.n; mix_in = is.opd[0].handle; mix_out = is.opd[5].handle;
            }
            if (is.op == m.op_gather) ++n_g;
            if (is.op == m.op_logits) { ++n_log; log_buf = is.opd[0].handle; }
        }
        CHECK_EQ(n_gh, 1);
        CHECK_EQ(n_mix, 1);
        CHECK_EQ(mix_n, (int64_t)1);
        CHECK_EQ(mix_in, m.b_h_out);
        CHECK_EQ(mix_out, m.b_hout);
        CHECK_EQ(n_g, 0);
        CHECK_EQ(n_log, 1);
        CHECK_EQ(log_buf, m.b_hout);

        /* Prefill with n_out == T > 1 (non-decode): keeps safe op_gather fallback. */
        RadCtx rc_all = run_step(fb, 8, 8, RAD_PHASE_PREFILL);
        n_mix = n_gh = n_g = n_log = 0;
        log_buf = 0;
        for (const auto& is : rc_all.issues) {
            if (is.op == m.mixer.op_read ||
                (m.layers.back().op_ffn_to_next && is.op == m.layers.back().op_ffn_to_next)) ++n_mix;
            if (is.op == m.op_gather_h)   ++n_gh;
            if (is.op == m.op_gather)     ++n_g;
            if (is.op == m.op_logits) { ++n_log; log_buf = is.opd[0].handle; }
        }
        CHECK_EQ(n_mix, 1);
        CHECK_EQ(n_gh, 0);
        CHECK_EQ(n_g, 1);
        CHECK_EQ(n_log, 1);
        CHECK_EQ(log_buf, m.b_hout);
    }

    /* 2. Tail DFlash2 tap at layer n_layer - 1: preserves full output_hc on prefill. */
    {
        MetaVec mv = build_meta("1 3");
        const RadModelMeta meta = mv.build("qwen4moe", 4, 2048, 16, 2, 256, 512, 248320);
        RadEncoding w8h = rad_enc_affine(RAD_I8, RAD_BF16, 1, rad::arch::RAD_SCALE_GROUP);
        std::strncpy(w8h.transform, "fwht128", RAD_ENC_STR - 1);
        RadBuilder fb;
        fb.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", w8h } };
        RadBuildCtx ctx = make_ctx(0, 1, 7);
        REQUIRE_EQ(qwen4moe_ktq::declare(&fb, &meta, &ctx), RAD_OK);
        const auto& m = qwen4moe_ktq::g_model[0];
        CHECK(m.has_tail_tap);
        CHECK_EQ(m.op_gather_h, (rad_op)0);

        RadCtx rc_pre = run_step(fb, 16, 1, RAD_PHASE_PREFILL);
        int n_mix = 0, n_g = 0;
        int64_t mix_n = 0;
        for (const auto& is : rc_pre.issues) {
            if (is.op == m.mixer.op_read ||
                (m.layers.back().op_ffn_to_next && is.op == m.layers.back().op_ffn_to_next)) {
                ++n_mix; mix_n = is.n;
            }
            if (is.op == m.op_gather)     ++n_g;
        }
        CHECK_EQ(n_mix, 1);
        CHECK_EQ(mix_n, (int64_t)16);
        CHECK_EQ(n_g, 1);
    }
}

TEST(qwen4exp_bf16_hc_junction_tp1_tp2_ple_cvec_and_toggle) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_DENSE_KTQ     = 1;
    TEST_N_EMBD        = 2048;
    TEST_N_FF_EXP      = 512;
    TEST_N_FF_SHEXP    = 512;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    MetaVec mv;
    mv.add("hc_count", "4");
    mv.add("hc_lowrank", "320");
    mv.add("partial_rotary_factor", "0.25");
    mv.add("full_attention_interval", "4");
    mv.add("linear_num_key_heads", "16");
    mv.add("linear_num_value_heads", "32");
    mv.add("linear_key_head_dim", "128");
    mv.add("linear_value_head_dim", "128");
    mv.add("linear_conv_kernel_dim", "4");
    mv.add("output_gate_type", "sigmoid");
    mv.add("num_experts", "256");
    mv.add("num_experts_per_tok", "8");
    mv.add("shared_expert_intermediate_size", "512");
    mv.add("indexer_n_heads", "4");
    mv.add("indexer_kv_heads", "1");
    mv.add("indexer_head_dim", "128");
    mv.add("indexer_budget", "2048");
    mv.add("indexer_compress_ratio", "4");
    mv.add("ple_layer_ids", "[2]");
    mv.add("ple_embed_dim", "2048");
    mv.add("eos_token_id", "151645");
    mv.add("ngram_size", "3");
    mv.add("heads_per_ngram", "8");
    mv.add("split_ngram_parts", "512");
    mv.add("ple_conv_kernel_size", "4");

    const RadModelMeta meta = mv.build("qwen4exp", /*n_layer=*/4, 2048, 16, 2, 256, 512);

    auto count_issued = [](const RadCtx& c, const RadBuilder& fb, const char* op) {
        int n = 0;
        for (const auto& rec : c.issues) {
            if (rec.op >= 1 && rec.op <= fb.ops.size() && fb.ops[rec.op - 1].op == op) ++n;
        }
        return n;
    };

    /* TP1: hc_write_read, gather_hc_write (layer 0 before PLE), gather_hc_write_read (layers 1..3). */
    {
        unsetenv("KTQ_FUSE_HC_JUNCTION");
        RadBuilder fb;
        RadBuildCtx ctx = make_ctx(0, 1, 0);
        ctx.max_tok = 128;
        REQUIRE_EQ(qwen4exp_ktq::declare(&fb, &meta, &ctx), RAD_OK);
        const auto& m = qwen4exp_ktq::g_model[0];
        CHECK(m.layers[0].op_mix_to_ffn != 0);
        CHECK(m.layers[0].op_gather_write != 0);
        CHECK(m.layers[0].op_ffn_to_next == 0);   /* PLE on layer 1 blocks fusion across 0 -> 1 */
        CHECK(m.layers[1].op_ffn_to_next != 0);
        CHECK(m.layers[2].op_ffn_to_next != 0);
        CHECK(m.layers[3].op_ffn_to_next != 0);   /* fuses into output_hc */

        auto run_t = [&](int T, int phase, int cvec) {
            RadCtx dc{};
            dc.b = &fb;
            dc.rank = 0;
            dc.world = 1;
            dc.slot_base = 0;
            std::vector<int32_t> tids((size_t)T, 1), pos((size_t)T, 0), slots((size_t)T, 0);
            for (int i = 0; i < T; ++i) { pos[i] = i; slots[i] = i; }
            int32_t cu[2] = { 0, T }, cl[1] = { T }, sq[1] = { T };
            int32_t bt[16] = { 0 }, sidx[1] = { 0 }, oids[1] = { T - 1 }, nacc[1] = { 0 };
            std::vector<RadKVGroupBatch> kvb;
            for (size_t i = 0; i < fb.kv_groups.size(); ++i) {
                RadKVGroupBatch kb{};
                kb.group = (rad_kvgroup)(i + 1);
                kb.slot_mapping = slots.data();
                kb.block_table = bt;
                kb.block_table_pitch = 16;
                kb.seqused = sq;
                kb.state_index = sidx;
                kb.state_index_pitch = 1;
                kvb.push_back(kb);
            }
            RadBatch b{};
            b.phase = phase; b.n_tok = T; b.n_seq = 1; b.n_out = 1;
            b.max_q_len = T; b.max_ctx_len = T;
            b.control_vector = cvec;
            b.token_ids = tids.data(); b.positions = pos.data();
            b.cu_seqlens = cu; b.ctx_lens = cl; b.num_accepted = nacc; b.out_ids = oids;
            b.kv = kvb.data(); b.n_kv_groups = (int)kvb.size();
            qwen4exp_ktq::step(&dc, &b);
            CHECK(dc.step_fail.empty());
            return dc;
        };

        const RadCtx c_dec = run_t(1, RAD_PHASE_DECODE, 0);
        CHECK_EQ(count_issued(c_dec, fb, "hc_write_read"), 4);
        CHECK_EQ(count_issued(c_dec, fb, "gather_hc_write"), 1);
        CHECK_EQ(count_issued(c_dec, fb, "gather_hc_write_read"), 3);
        /* Verify hc_write_read issues exact 12-operand v2.6.0 kRadSo_295 layout. */
        for (const auto& rec : c_dec.issues) {
            if (rec.op >= 1 && rec.op <= fb.ops.size() && fb.ops[rec.op - 1].op == "hc_write_read")
                CHECK_EQ((int)rec.opd.size(), 12);
        }

        /* Control vector active: FFN -> next layer falls back to gather_hc_write + hc_read. */
        const RadCtx c_cv = run_t(1, RAD_PHASE_DECODE, 1);
        CHECK_EQ(count_issued(c_cv, fb, "hc_write_read"), 4);
        CHECK_EQ(count_issued(c_cv, fb, "gather_hc_write"), 4);
        CHECK_EQ(count_issued(c_cv, fb, "gather_hc_write_read"), 0);

        /* Verify T = 64 <= 64: junctions still active (WMMA tiled path). */
        const RadCtx c_v64 = run_t(64, RAD_PHASE_DECODE, 0);
        CHECK_EQ(count_issued(c_v64, fb, "hc_write_read"), 4);

        /* Prefill T = 128 > 64: zero junctions issued (falls back to stock prefill). */
        const RadCtx c_pf = run_t(128, RAD_PHASE_PREFILL, 0);
        CHECK_EQ(count_issued(c_pf, fb, "hc_write_read"), 0);
        CHECK_EQ(count_issued(c_pf, fb, "gather_hc_write"), 0);
        CHECK_EQ(count_issued(c_pf, fb, "gather_hc_write_read"), 0);
    }

    /* TP2: ar_hc_write_read + ar_gather_hc_write_read (skipping layer 0 -> 1 across PLE). */
    {
        RadBuilder fb;
        const RadBuildCtx ctx = make_ctx(0, 2, 0);
        REQUIRE_EQ(qwen4exp_ktq::declare(&fb, &meta, &ctx), RAD_OK);
        const auto& m = qwen4exp_ktq::g_model[0];
        CHECK(m.layers[0].op_mix_to_ffn != 0 && m.layers[0].mix_ffn_ar);
        CHECK(m.layers[0].op_ffn_to_next == 0);
        CHECK(m.layers[1].op_ffn_to_next != 0 && m.layers[1].ffn_next_ar &&
              m.layers[1].ffn_next_gather);
        CHECK(has_op(fb, "ar_hc_write_read"));
        CHECK(has_op(fb, "ar_gather_hc_write_read"));
    }

    /* KTQ_FUSE_HC_JUNCTION=0 disables all fused HyperConn junctions cleanly. */
    {
        setenv("KTQ_FUSE_HC_JUNCTION", "0", 1);
        RadBuilder fb;
        RadBuildCtx ctx = make_ctx(0, 1, 0);
        ctx.max_tok = 128;
        REQUIRE_EQ(qwen4exp_ktq::declare(&fb, &meta, &ctx), RAD_OK);
        CHECK(!has_op(fb, "hc_write_read"));
        CHECK(!has_op(fb, "gather_hc_write"));
        CHECK(!has_op(fb, "gather_hc_write_read"));
        unsetenv("KTQ_FUSE_HC_JUNCTION");
    }
}

RAD_TEST_MAIN()
