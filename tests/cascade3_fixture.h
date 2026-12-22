/* cascade3_fixture.h -- Nemotron-Labs-Cascade-3-30B-A3B's metadata, for the two plugins that serve it
 * (nemotronh_test, nemotronnano_test). It is the whole config as rad-info prints it from
 * cascade3-iq6r.rad and nmcasc-iq4r-v4.rad, which differ only in the architecture id. */
#ifndef CASCADE3_FIXTURE_H
#define CASCADE3_FIXTURE_H

#include "arch_fakes.h"

#include <cstring>

/* The block order, one character a block. */
inline const char* const k_cascade_order = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";

/* `kinds`, when given, is a shorter order for a step. */
inline MetaKV cascade_meta(const char* kinds = k_cascade_order, const char* arch = "nemotronh") {
    RadModelMeta m{};
    m.arch_id     = arch;
    m.name        = arch;
    m.quant       = "";
    m.n_layers    = (int)std::strlen(kinds);
    m.n_embd      = 2688;
    m.n_head      = 32;
    m.n_head_kv   = 2;
    m.head_dim    = 128;
    m.n_ff        = 1856;
    m.n_vocab     = 131072;
    m.n_ctx_train = 1048576;
    m.rms_eps     = 1e-5f;
    m.rope_theta  = 10000.0f;
    m.rope_scale  = 1.0f;
    MetaKV kv(m);
    for (const auto& [k, v] : std::initializer_list<std::pair<const char*, const char*>>{
             { "architectures", "NemotronHForCausalLM" }, { "attention_bias", "0" },
             { "conv_kernel", "4" }, { "expand", "2" }, { "hidden_size", "2688" },
             { "hybrid_override_pattern", kinds }, { "intermediate_size", "1856" },
             { "mamba_head_dim", "64" }, { "mamba_hidden_act", "silu" },
             { "mamba_num_heads", "64" }, { "mamba_proj_bias", "0" }, { "mlp_bias", "0" },
             { "mlp_hidden_act", "relu2" }, { "model_type", "nemotron_h" },
             { "moe_intermediate_size", "1856" },
             { "moe_shared_expert_intermediate_size", "3712" }, { "n_group", "1" },
             { "n_groups", "8" }, { "n_routed_experts", "128" }, { "n_shared_experts", "1" },
             { "norm_topk_prob", "1" }, { "num_experts_per_tok", "6" },
             { "residual_in_fp32", "0" }, { "routed_scaling_factor", "2.5" },
             { "ssm_state_size", "128" }, { "tie_word_embeddings", "0" }, { "topk_group", "1" },
             { "use_bias", "0" }, { "use_conv_bias", "1" } })
        kv.set(k, v);
    return kv;
}

#endif
