<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright 2026 keptn42 -->
# museglimmer_ktq

Output plugin: `architectures/museglimmer_ktq.so` (Plugin ABI 53, Radiance `v2.13.0`).

This plugin provides KTQ (`mad` codebook) support for Meta Muse Glimmer 1.0 and 1.5 30B dense models. It registers `("museglimmer", "ktq")` and legacy `("museglimmer", "exl3")` with `RAD_ARCH_CLAIM_NO_IMPORTS`, so it never shadows stock `museglimmer.so`.

- **Tier 2:** Meta Muse Glimmer 1.5 30B and Muse Glimmer 1.0 30B (`52` layers, `hidden_size=6656`, `intermediate_size=19968`, `vocab_size=202048`, `32` Q heads / `2` KV heads x `128`, repeating `[sliding(2048, RoPE 500k), sliding, sliding, full(NoPE)]`, gated attention, Gemma-2 centered norms, BF16 vision tower, and official DFlash-2 drafter).

## Capabilities

- **KTQ trunk linears:** Serves all eight dense linears per layer (`q_proj`, `gate_proj`, `k_proj`, `v_proj`, `o_proj`, stacked `mlp.gate_proj|up_proj`, and `mlp.down_proj`) through `ktqi_dense` at any 1/8-bit rate on codebook `mad`. Uses producer-fused `KtqAq` activation quantization and automatic `int8_verify` up to `5.1` bpw, with per-linear fallback to rotated int8 (`i8a8h` via `KtqI8In`) or BF16.
- **Exact Muse Glimmer text math:** Preserves weightless embedding RMSNorm (`1e-5`), four Gemma-2 centered RMSNorms per layer (`1e-5` pre / `1e-8` post), weightless Q/K RMSNorms (`qk_scale_factor=3.87`), sigmoid output gate (`self_attn.gate_proj`), alternating sliding/full layers, plain final RMSNorm with `output_multiplier`, `final_logit_softcapping=20.0`, `bf16`/`i8` KV cache, and `chain_pays = RAD_CHAIN_ALWAYS`.
- **RDNA 4 fusions and prefill optimizations:** Wires optional `libr4d_museglimmer` ops (`muse_rope_table`, `muse_qk_norm_rope_kv`, `muse_sigmoid_mul`, `muse_post_norm_add`, `muse_sandwich_norm`, `muse_sandwich_norm_rot`, `muse_attn_paged_gate`, `muse_attn_paged_gate_rot`, `muse_attn_paged_gate_tree`, `muse_attn_paged_gate_tree_rot`, `attn_paged_qrow_tree`, `muse_logits_gemm_softcap`, and TP2/TP4 P2P and `_host` `muse_ar_post_norm_add`, `muse_ar_sandwich_norm`, `muse_ar_sandwich_norm_rot`). Supports `RADIANCE_MUSE_FVA3` and `RADIANCE_MUSE_PREFILL_PIPE`; see [Environment](../../docs/ENVIRONMENT.md) for all toggles.
- **Tensor parallelism (TP1 / TP2 / TP4):** Row-shards `q`, `gate`, `k`, `v`, and `ffn_gate_up`; column-shards `attn_output` and `ffn_down`. When `world > n_head_kv_all` (TP4 over `2` KV heads), it replicates each KV head across rank pairs via `decl_ktq_weight_span` and `rad_kv_group_head_span`.
- **Hybrid vocabulary edges:** Supports BF16 (`embed_lookup`), host-table (`KtqHostTable` `i8` or `ktq_hpack`), `embed_ktqi`, and `embed_tq` embeddings with exact TP > 1 media scatter. Supports BF16, stock `i8`, or `ktqi` `lm_head` (including R16 span `all_gather`, `ktqi_rerank`, and 128-row padded `ktqi` heads via `--set ktq.head_pad=1` or `ktq.head_pad_rows` at convert time, auto-detected at serve time).
- **Complete BF16 vision tower:** Keeps the full 50-layer BF16 vision tower (`rad_block_museglimmer_vision_ktq.h`), including `use_ij_pos_encoding=true` and `video_compression_ratio=4` via stock `pixtral_merge` and `pool_cols`.
- **Speculation and chat format:** Supports DFlash-2 (`rad_block_dflash2_ktq.h`, `target_layer_ids=[1, 13, 25, 37, 49]`, `--draft-tree` 16-node verify, row-sharded rotated int8 `dflash.fc.weight`, raw embed input, unscaled draft logits) and DFlash-1 fallback. Exposes the Muse ATEM chat format (`rad_museglimmer_chat_ktq.h`).

## Upstream Reference

`museglimmer_ktq.cpp`, `rad_block_museglimmer_vision_ktq.h`, and `rad_museglimmer_chat_ktq.h` derive from upstream Radiance `arch/museglimmer` (`v2.10.1` / `v2.11.0`). Port upstream `arch/museglimmer` fixes into `plugins/museglimmer_ktq/` on ABI updates.

## Build and Test

See the [Build Guide](../../docs/BUILD.md) for SDK setup, configure flags, and GPU gates. Build and run host tests for this plugin with targets `museglimmer_ktq`, `museglimmer_ktq_test`, and `museglimmer_ktq_claim_test` (`ctest -R '^museglimmer_ktq' -L host`).

## See Also

- [libr4d_museglimmer](../libr4d_museglimmer/README.md) | [Serving Examples](../../examples/README.md) | [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
