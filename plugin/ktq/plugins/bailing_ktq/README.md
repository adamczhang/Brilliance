# bailing_ktq

Output plugin: `architectures/bailing_ktq.so` (Plugin ABI 52, stock Radiance `v2.11.0`).

KTQ architecture plugin (`mad` codebook) for inclusionAI Bailing / Ling hybrid MoE models (`BailingMoeV3` / `bailinghybrid`, Tier 2 Second Lane). Registers canonical `("bailinghybrid", "ktq")` and legacy `("bailinghybrid", "exl3")`:

| Model | Context | Vision / Video Tower | Native 1-Layer MTP (`blk.42`) |
|---|---|---|---|
| `inclusionAI/Ling-3.0-flash-Sante` | 262,144 | No (text-only) | Yes |
| `inclusionAI/LingSante-3.1-air-VL` | 131,072 | Yes (27-layer `qwen3_moe_vit` + `linear_proj.{0,2}`) | No (use `--spec-ngram`) |
| `inclusionAI/Ling-3.2-air` | 262,144 | Yes (27-layer `qwen3_moe_vit` + `linear_proj.{0,2}`) | Yes |

## Architecture

- **Hybrid 42-layer trunk (`layer_group_size = 6`):** 35 Kimi Delta Attention (KDA) linear-attention layers (`L0..L4`, `L6..L10`, ..., `L36..L40`) and 7 Multi-Head Latent Attention (MLA) layers (`L5, L11, L17, L23, L29, L35, L41`), with `hidden_size = 2560`, `num_attention_heads = 32`, `head_dim = 128`, `kv_lora_rank = 512`, `qk_nope_head_dim = 128`, `qk_rope_head_dim = 64`, `v_head_dim = 128`, and `vocab_size = 157184`.
- **Dense + 512-expert MoE FFN:** Layers `L0..L1` run dense SwiGLU `MlpKTQ` (`intermediate_size = 6144`). Layers `L2..L41` run `MoeQKTQ` with 512 routed KTQ experts (`top_k = 8`, `moe_intermediate_size = 768`, 8-group `topk_group = 4` sigmoid router with F32 correction bias) and 1 ungated shared expert (`768`, BF16, KTQ, or rotated int8 `i8a8h`), plus per-layer SwiGLU clamps (`L35..L41` routed `4.0`; `L34..L39` shared `5.0`, `L40..L41` shared `7.0`).
- **Per-tensor rotated int8 (`i8a8h`):** Serves stock rotated int8 (`i8a8h`) weights per tensor across KDA, MLA, dense MLP, shared experts, and MTP `eh_proj` alongside KTQ weights.
- **Serial MTP draft head (`BailingMtpKtq`):** Virtual layer `blk.42` (MLA + 512-expert MoE) when `num_nextn_predict_layers = 1`, with R16-safe `lm_head` span gather, `--draft-coupling` (`row_topk`, `all_gather`, `row_topk_merge`, `mtp_couple_propose`), and KL-mode `max_out_rows > max_tok` support. `final_hidden` is omitted when MTP is disabled.
- **Vision and video tower (`rad_block_bailing_vit.h`):** Full BF16 `qwen3_moe_vit` (27 blocks) plus `linear_proj.{0,2}` when `vision_config.disable_merger_proj` is true, or standard `VisionTower` when `out_hidden_size == hidden_size`. Falls back to text-only serving when vision weights are absent.
- **Engine contracts:** `RAD_ARCH_MULTI_INSTANCE`, `shape_probe_ok = 1`, `ckpt_snap_ok = 1` (`--prefill-tail-snapshot`), `state_f16_ok = 1` (`--state-cache-dtype f32|f16`), `control_vector_ok = 1` (per-layer `HcProject`), `chain_pays = RAD_CHAIN_ALWAYS`, and TP1 / TP2 / TP4.

## Tensor Parallelism: TP2 Width-Sharded vs TP4 EP

- **TP2 (`2x RDNA 4`):** `moe_intermediate_size = 768` divides `2 * 128 = 256`, so `bailing_ktq` width-shards every routed expert across both ranks (`ff_exp = 384/rank`, `n_expert = 512/rank`) with zero routing imbalance.
- **TP4 (`4x RDNA 4`):** `768` does not divide `4 * 128 = 512`, so `bailing_ktq` switches to Expert Parallelism (`128` whole experts per rank, `ff_exp = 768`) with uneven shared-expert column slices (`256 / 256 / 128 / 128`).
- **Override:** Set `RADIANCE_EXPERTS_WHOLE=1` to force EP (`256` whole experts per rank) on TP2.

## Prefill and Decode Optimizations

1. **`a8g128` dense trunk stamping and `int8_verify`:** Stamp `--set ktq.act.<weight>=a8g128` on all KTQ dense trunk projections (keeping shared-input groups consistent). `bailing_ktq` enables `int8_verify = 1` in `common/ktq_arch/ktq_kernel_opts.h`, routing 17..128 rows through `nt_pass_i8` and `M = 1` through packed `form=xb` MAD GEMV. KTQ shared experts fuse `MoeNorm` + `a8g128` (`op_sh_gu_aq`) and unclamped `silu_mul` + `a8g128` (`aq_sh_dn`).
2. **TP2 `ar_rmsnorm` and `a8g128` coexistence:** On TP2 with `tp-wire: exact` and P2P, `bailing_ktq` fuses collectives into `ar_rmsnorm` across trunk and MTP boundaries whenever `aq_in` does not consume the row (`T = 2..16` across all boundaries, plus non-AQ boundaries at `T = 1` and `T >= 17`).
3. **Skip dead MTP prefill attention (`kv_only`):** On intermediate history prefill chunks (`draft_pass < 0 && n_draft_out <= 0`), `draft_pass()` runs only `op_norm -> w_kv_a -> op_kv_norm -> op_k_rope -> op_store` into the latent KV cache instead of running absorbed `mla_attn_paged` and discarding the output.
4. **Fused group router GEMM + scatter, `moe_ktq_down_gather`, and `shared_one_external`:** Uses `libr4d_bailing` `bailing_router_sigmoid_gemm_group_topk_scatter` for `M <= 64` (fusing the BF16/F32 router GEMM, 8-group sigmoid top-k, and stable scatter into one chained launch), falls back to `router_sigmoid_group_topk_scatter` for `65 <= M <= 128` (`M * top_k <= 1024`), wires `declare_ktqi_down_gather()` on trunk and MTP MoE layers (eliminating 40 `moe_gather_inv` launches on prefill), and uses `shared_one_external = 1` across TP1/TP2/TP4 (eliminating 41 unchained `fill_bf16` chain breaks per decode step).
5. **KDA fusion (`attn_qkvfg`) and prefetch overlap:** Auto-detects 3-way `attn_qkvfg` (`5 * W`, eliminating 70 extra dense GEMMs per step), 2-way `attn_qkv` + `attn_fg`, or unfused projections. Prefetches non-KTQ weights via `op_pf_out` (clamped to `min(8 MiB, weight_bytes)`) and `prefetch_beside` while skipping KTQ weights (nontemporal loads bypass L2). Overlaps `sh_down_first` on TP2/TP4 decode and verify steps.
6. **Dual-view decompressed MLA prefill:** Routes non-speculative prefill batches (`T >= 64`) through decompressed MLA attention (`mla_expand_paged` / `mla_expand_rows`, served natively as BF16 WMMA kernels by stock Radiance `v2.11.0` `libr4d.so`). Over one bounded 32,768-row scratch buffer, uses an `8192 x 4` view for `S <= 4` and a `4096 x 8` view for `5 <= S <= 8`.

## Serving and Tuning Guide

See [`examples/ling-air-vl-tp2.yaml`](../../examples/ling-air-vl-tp2.yaml) for a ready-to-use TP2 configuration:

- **Use `max-num-batched-tokens: 2048` (not `4096`):** Keeps `mla_run` + `mla_blk` inside R9700's 64 MiB L2/Infinity Cache while matching `MoeQKTQ`'s 2048-token pass slice (+6% to +27% on long-context prefill).
- **Set `max-num-seqs: 8`:** Keeps KV cache headroom and matches the dual-view `4096 x 8` MLA scratch view.
- **Set `tp-wire: exact` and `p2p: on` on TP2:** Enables fused `ar_rmsnorm` across trunk and MTP boundaries.
- **Set `kv-cache-dtype: bf16`:** Required for MLA latent and KDA caches. Set `--state-cache-dtype f16` to halve KDA recurrent state VRAM.
- **Speculation:** Use native serial MTP on Ling-3.0 and Ling-3.2 (`num-speculative-tokens: 3`, `draft-window: adaptive`, `draft-coupling: on`). On LingSante-3.1-air-VL (no MTP), use `--spec-ngram`.

## Known Limitations

- Batches with more than 8 concurrent prefill sequences (`S > 8`) fall back from decompressed MLA prefill to absorbed `mla_attn_paged`.
- Vision models served at TP > 1 require BF16 `token_embd.weight` so the embedding all-reduce broadcasts scattered vision rows across ranks.
- MLA RoPE uses 1-D `gptj` positions (exact for text; contiguous 3-D `mrope_section = [8, 12, 12]` with interleaved `gptj` pairs is not yet in stock `libr4d`).
- 8-group sigmoid routing (`n_group = 8`, `topk_group = 4`) runs fused `bailing_router_sigmoid_gemm_group_topk_scatter` for `M <= 64`, `glm_router` + `router_sigmoid_group_topk_scatter` for `65 <= M <= 128`, and separate `glm_router`, `router_sigmoid_group_topk`, and `moe_scatter_inv` ops when `M * top_k > 1024` or when `libr4d_bailing` is not loaded.

## Build and Test

```bash
cmake -S . -B build-bailing -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.11.0-sdk> \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-bailing --target bailing_ktq bailing_ktq_test bailing_ktq_claim_test -j
ctest --test-dir build-bailing -R '^bailing_ktq' -L host --output-on-failure
```

The host suite runs `bailing_ktq_test` and `bailing_ktq_claim_test`.

## See Also

- [`libr4d_bailing`](../libr4d_bailing/README.md) | [Serving Example](../../examples/ling-air-vl-tp2.yaml) | [Recipes](../ktquant/recipes/README.md) | [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
