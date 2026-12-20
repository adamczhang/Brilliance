# museglimmer_ktq

Output plugin: `architectures/museglimmer_ktq.so` (Plugin ABI 51, stock Radiance `v2.10.1`).

KTQ architecture plugin (`mad` codebook) for Meta's Muse Glimmer 1.0 and 1.5 30B dense family. Registers `("museglimmer", "ktq")` and legacy `("museglimmer", "exl3")` with `RAD_ARCH_CLAIM_NO_IMPORTS` (never shadows stock `museglimmer.so`).

- **Tier 4 (WIP):** Meta Muse Glimmer 1.5 30B and Muse Glimmer 1.0 30B (`52` layers, `hidden_size=6656`, `intermediate_size=19968`, `vocab_size=202048`, `32` Q heads / `2` KV heads x `128`, repeating `[sliding(2048, RoPE 500k), sliding, sliding, full(NoPE)]`, gated attention, Gemma-2 double centered norms, BF16 vision tower, and official DFlash-2 drafter).

## Capabilities

- **KTQ trunk linears:** Serves all eight dense linears per layer (`q_proj`, `gate_proj`, `k_proj`, `v_proj`, `o_proj`, stacked `mlp.gate_proj|up_proj`, and `mlp.down_proj`) through `ktqi_dense` (`common/ktq_arch/ktq_dense_op.h`) at any 1/8-bit rate on codebook `mad`, with producer-fused `KtqAq` activation quantization and automatic `int8_verify` up to `5.1` bpw (`ktq_kernel_opts.h`). Per-linear fallback to stock rotated int8 (`i8a8h` via `KtqI8In`) or BF16 is supported in mixed containers.
- **Exact Muse Glimmer 1.5 text math:** Preserves the weightless embedding RMSNorm (`1e-5`), four Gemma-2 centered RMSNorms per layer (`1e-5` pre / `1e-8` post), weightless Q/K RMSNorms with `qk_scale_factor=3.87`, sigmoid output gate (`self_attn.gate_proj`), alternating `[sliding(2048, RoPE 500k), sliding, sliding, full(NoPE)]`, plain final RMSNorm carrying `output_multiplier`, `final_logit_softcapping=20.0`, `bf16` and `i8` KV cache, and `chain_pays = RAD_CHAIN_ALWAYS`.
- **Tensor parallelism (TP1 / TP2 / TP4):** Row-shards `q`, `gate`, `k`, `v`, and stacked `ffn_gate_up`; column-shards `attn_output` and `ffn_down`. When `world > n_head_kv_all` (for example TP4 over `2` KV heads), replicates each KV head cleanly across rank pairs via `decl_ktq_weight_span` and `rad_kv_group_head_span`.
- **Hybrid vocabulary edges:** Supports plain BF16 (`embed_lookup`), host-table (`KtqHostTable` `i8` or `ktq_hpack`), `embed_ktqi`, and `embed_tq` token embeddings (with exact TP > 1 media scatter semantics), plus BF16, stock `i8`, or `ktqi` `lm_head` (including R16 span `all_gather` and `ktqi_rerank`).
- **Complete BF16 vision tower:** Keeps the full 50-layer BF16 InternViT-shaped vision tower (`rad_block_museglimmer_vision_ktq.h`), supporting Muse Glimmer 1.5 `use_ij_pos_encoding=true` and `video_compression_ratio=4` (`2x2` spatial average pooling via `pixtral_pool_merge` when available in Radiance core; images and text work out of the box on stock `v2.10.1`, while compressed video passes fail cleanly if `pixtral_pool_merge` is absent).
- **Speculation and chat format:** Supports Muse Glimmer 1.5's official DFlash-2 drafter (`DFlash2DraftModel` via `rad_block_dflash2_ktq.h`, `target_layer_ids=[1, 13, 25, 37, 49]`, raw embed input, unscaled draft logits) and DFlash-1 fallback for 1.0 compatibility. Exposes the Muse ATEM chat format (`rad_museglimmer_chat_ktq.h`), populating `commentary_open` automatically when built against a Radiance SDK that carries it.

## Upstream Reference

`museglimmer_ktq.cpp`, `rad_block_museglimmer_vision_ktq.h`, and `rad_museglimmer_chat_ktq.h` derive from upstream Radiance `arch/museglimmer` (`v2.10.1`). Port upstream `arch/museglimmer` fixes into `plugins/museglimmer_ktq/` on ABI updates.

## Build and Test

```bash
cmake -S . -B build-museglimmer-ktq -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.10.1-sdk> \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-museglimmer-ktq --target museglimmer_ktq museglimmer_ktq_test museglimmer_ktq_claim_test -j
ctest --test-dir build-museglimmer-ktq -R '^museglimmer_ktq' -L host --output-on-failure
```

## See Also

- [Serving Examples](../../examples/README.md) | [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
