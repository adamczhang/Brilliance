# bailing_ktq

Output plugin: `architectures/bailing_ktq.so` (Plugin ABI 53, stock Radiance `v2.13.0`).

KTQ architecture plugin (`mad` codebook) for inclusionAI Bailing and Ling hybrid MoE models (`BailingMoeV3` / `bailinghybrid`).
It registers canonical `("bailinghybrid", "ktq")` and legacy `("bailinghybrid", "exl3")`.

| Model | Context | Vision / Video Tower | Native 1-Layer MTP (`blk.42`) |
|---|---|---|---|
| `inclusionAI/Ling-3.0-flash-Sante` | 262,144 | No (text-only) | Yes |
| `inclusionAI/LingSante-3.1-air-VL` | 131,072 | Yes (27-layer `qwen3_moe_vit`) | No (use `--spec-ngram`) |
| `inclusionAI/Ling-3.2-air` | 262,144 | Yes (27-layer `qwen3_moe_vit`) | Yes |

## Architecture

- **Hybrid 42-layer trunk:** Runs 35 Kimi Delta Attention (KDA) layers and 7 Multi-Head Latent Attention (MLA) layers (`layer_group_size = 6`, `hidden_size = 2560`, `vocab_size = 157184`).
- **Dense and 512-expert MoE FFN:** Layers `L0..L1` use dense SwiGLU (`intermediate_size = 6144`). Layers `L2..L41` use 512 routed KTQ experts (`top_k = 8`, 8-group `topk_group = 4` sigmoid router) and 1 ungated shared expert.
- **Mixed weight formats:** Serves KTQ weights alongside stock rotated int8 (`i8a8h`) and BF16 tensors.
- **Serial MTP draft head:** Runs virtual layer `blk.42` when `num_nextn_predict_layers = 1`.
- **Vision and video tower:** Serves full BF16 `qwen3_moe_vit` blocks and falls back to text-only serving when vision weights are absent.
- **Tensor parallelism:** Supports TP1, TP2 (width-sharded experts, `384/rank`), and TP4 (expert-parallel, `128` experts/rank). Set `RADIANCE_EXPERTS_WHOLE=1` to force expert parallelism on TP2. See [Environment](../../docs/ENVIRONMENT.md) for runtime variables.

## Key Optimizations

- Enables `a8g128` dense trunk prefill and `int8_verify` across TP1, TP2, and TP4.
- Fuses TP2 exact-wire collectives with RMSNorm across trunk and MTP boundaries.
- Uses `libr4d_bailing` fused group router GEMM and scatter kernels for `M <= 128`, plus a single external `fill` across 40 trunk MoE layers and 1 optional MTP layer.
- Routes long non-speculative prefill batches (`T >= 64`, `S <= 8`) through stock Radiance `v2.13.0` decompressed BF16 WMMA MLA kernels.
- Skips unused MTP attention on intermediate history prefill chunks.

## Serving

Start from [`examples/ling-air-vl-tp2.yaml`](../../examples/ling-air-vl-tp2.yaml) for TP2 serving.
Use `max-num-batched-tokens: 2048`, `max-num-seqs: 8`, `tp-wire: exact`, `p2p: on`, and `kv-cache-dtype: bf16`.
Enable native MTP on Ling-3.0 and Ling-3.2, or `--spec-ngram` on LingSante-3.1-air-VL.

## Known Limitations

- Batches with more than 8 concurrent prefill sequences (`S > 8`) fall back to absorbed MLA attention.
- Vision models with TP > 1 require BF16 `token_embd.weight` to broadcast scattered vision rows.
- MLA RoPE uses 1-D `gptj` positions because stock `libr4d` lacks Bailing contiguous 3-D `mrope_section = [8, 12, 12]`.
- Fused group routing requires `libr4d_bailing` and falls back to separate ops when `M * top_k > 1024`.

## Build and Test

See [docs/BUILD.md](../../docs/BUILD.md) for SDK setup and full build options.

```bash
cmake -S . -B build-bailing -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.13.0-sdk> \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-bailing --target bailing_ktq bailing_ktq_test bailing_ktq_claim_test -j
ctest --test-dir build-bailing -R '^bailing_ktq' -L host --output-on-failure
```

The host suite runs `bailing_ktq_test` and `bailing_ktq_claim_test`.

## See Also

- [`libr4d_bailing`](../libr4d_bailing/README.md) | [Serving Example](../../examples/ling-air-vl-tp2.yaml) | [Recipes](../ktquant/recipes/README.md) | [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
