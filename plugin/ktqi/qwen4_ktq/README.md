# qwen4_ktq (qwen4exp, qwen4moe, and qwen4)

Out-of-tree Radiance ABI 48 multi-claim KTQ architecture plugin (`architectures/qwen4_ktq.so`) for the Qwen4 family:

- `("qwen4exp", "ktq")`: `model_type: "qwen4_exp"` (Qwen3.8-Flash-Next and Qwen4-35B-A3B-1118 from sgl-amd-mono#227).
- `("qwen4moe", "ktq")`: `model_type: "qwen4_moe"` (Qwen4 MoE from huggingface/transformers#51678).
- `("qwen4", "ktq")`: `model_type: "qwen4"` (Qwen4 dense from huggingface/transformers#51678, e.g. Qwen4-27B).

## Architecture coverage

- Hybrid decoder: Gated DeltaNet (`linear_attention`, `output_gate_type` in `{"sigmoid", "silu"}`) interleaved with gated GQA and optional QSA sparse block selection (`full_attention`, `qwen_sparse_attention`, or `indexed_attention`).
- Wide GatedResidual (HyperConn): `hc_count` parallel residual streams, low-rank read mixer (`hc_lowrank`), per-stream inject write with fused TP all-reduce, and final `hyper_connection_mixer`. HyperConn emits BF16 directly (`quant = 0`) for KTQ projections.
- Per-Layer Embedding (PLE, MoE builds only): supports zero, one, or multiple 1-indexed `ple_layer_ids` on `linear_attention` layers. Dense `qwen4_ktq` rejects PLE tables.
- QSA indexer: supports `indexer_head_dim` 128 and 256, `indexer_n_heads` up to 16 (with `qsa_score_bf16_h16` in `libr4d_qwen4moe.so` covering 9..16 heads), `indexer_kv_heads = 1`, `indexer_compress_ratio = 4`, and exactness switching at `indexer_budget + indexer_compress_ratio - 1`.
- Feed-forward:
  - Routed MoE (`MoeQKTQ`, format 15) for `qwen4exp_ktq` and `qwen4moe_ktq`: width-sharded TP when `moe_intermediate_size % (128 * world) == 0`, whole-expert EP when `num_experts % world == 0`.
  - Dense SwiGLU MLP (`MlpHcKTQ`) for `qwen4_ktq`: stacked KTQ or BF16 `gate_proj | up_proj` and `down_proj` with optional fused `silu_mul` activation quantization (`KtqAq`) and fused TP all-reduce in `HyperConn::write`.
- Multimodal and speculation: preserves the BF16 vision/video tower (`VisionTower`) and supports both the 1-layer QSA MTP draft head (`MtpHcKTQ` for MoE, `MtpHcDenseKTQ` for dense) and DFlash2 block-diffusion drafters (`Dflash2` tapping `layers[id + 1].hc_mix.read_pieces` with `ktqi_rerank` at TP1/TP2/TP4, e.g. `RadixArk/Qwen4-35B-A3B-Dflash2`).

## Qwen/Qwen4-35B-A3B conversion note

`Qwen/Qwen4-35B-A3B` ships `tiktoken.model` at the repository root and places the HuggingFace-compatible tokenizer and Jinja template under `tokenizer-compat/`. Pass both paths explicitly to `rad-convert`:

```bash
rad-convert <checkpoint> \
  --recipe plugins/ktqquant/recipes/qwen4-35b-a3b-ktq.recipe \
  --tokenizer <checkpoint>/tokenizer-compat/tokenizer.json \
  --chat-template <checkpoint>/tokenizer-compat/chat_template.jinja \
  --set quantization_config.quant_method=ktq \
  -o qwen4-35b-a3b-ktq.rad
```

To pack `RadixArk/Qwen4-35B-A3B-Dflash2` in place of native MTP (MXFP4 draft linears + 2-bit draft head + `ktqi_rerank`), pass `--draft-model <dflash2-checkpoint>` with `plugins/ktqquant/recipes/qwen4-35b-a3b-ktq-df2.recipe` (and optionally `--reuse <existing.rad>` to copy trunk/PLE/vision weights without re-quantizing).

For the v2 hybrid layout (KTQ `mad` routed MoE experts + rotated `i8` `fwht128` dense trunk, PLE key/value, and DFlash2 layers + unrotated `i8` `output.weight` for direct stock `logit_rerank` + 100% BF16 HyperConn + FP8 E4M3 PLE + BF16 vision tower), use `plugins/ktqquant/recipes/qwen4-35b-a3b-ktq-hybrid-df2.recipe`. This activates stock `libr4d` fused `i8a8h` ops while keeping KTQ routed experts.

## Serving notes (`Qwen/Qwen4-35B-A3B`)

See [`examples/qwen4-35b-a3b-tp2.yaml`](../../examples/qwen4-35b-a3b-tp2.yaml) for a ready-to-use serving config:

- **Kernel order:** Prepend `libr4d_qwen4moe` ahead of `libr4d` (`"libr4d_qwen4moe,libr4d,libavx,ktqi,spechub"`) to enable OOT Qwen4 lossless fusions (BF16-HC, DFlash2, QSA) and 16-head QSA dense support (`qsa_score_bf16_h16`) while falling back to stock Radiance `v2.6.0` `libr4d.so` for all other ops.
- **PLE n-gram table:** The shipped recipes quantize `blk.*.ple_ngram.weight` to FP8 E4M3 (`19.07 GiB`, fixed Alibaba global scale `0.005126953125`, lossless on full-vocab KL), so `ngram-placement: ram` stays resident in pinned host RAM without HDD page faults. For BF16 PLE containers (`38.15 GiB`), set `ngram-placement: disk` when co-hosting another model or on hosts with `< 128 GiB` free TTM/pinned RAM.
- **DFlash2 layer replication (`RADIANCE_DF2_REPL`) and short-block drafting (`draft-short-from`):** On multi-GPU runs (`world > 1`) with `n_embd <= 2048`, DFlash2 drafter layers replicate across ranks by default (`repl_layers`, removing per-layer all-reduces). Set `RADIANCE_DF2_REPL=0` to disable replication and shard drafter layers across ranks instead. In `examples/qwen4-35b-a3b-tp2.yaml`, `draft-short-from: 4` shortens the DFlash2 block under `c >= 4` load.
- **GDN recurrent state cache (`state_f16`):** Pass `--state-cache-dtype f16` (or `state-cache-dtype: f16` in YAML) to halve GDN recurrent state cache VRAM compared to `f32` (`out->state_f16_ok = 1`).
- **Sparse KV streaming (`kv_stream_ok`):** Pass `--kv-resident` (or `kv-resident:` in YAML) to enable QSA sparse KV streaming (`out->kv_stream_ok = 1`; requires QSA attention).
- **TP wire:** Use `tp-wire: exact` (fuses P2P all-reduce into HyperConn write; faster than `wht6` at `n_embd=2048`).
- **Docker flags:** Pass `--ulimit memlock=-1 --security-opt seccomp=unconfined` so pinned host pools lock cleanly and `libavx` uses `io_uring` instead of synchronous `pread`.

## Status

- **Maturity tier:** `Beta / WIP` for `Qwen/Qwen4-35B-A3B` (`qwen4moe`); `Early Preview` for `qwen4exp` and `qwen4` (all served by `qwen4_ktq.so`; see [Plugin and Model Maturity Policy](../../CONTRIBUTING.md#plugin-and-model-maturity-policy)).
- **Radiance `v2.5.0` (2026-12-04, `exl3-2.5.0-r0.5.1`):** Live 2x R9700 TP2 smoke on unmodified `stilldeadcode/radiance:2.5.0` with `Qwen/Qwen4-35B-A3B` EXL3-V3 K5.5 + DFlash2 + FP8 E4M3 PLE (`ngram-placement: ram`, `kv-cache-dtype: i8`, `tp-wire: exact`, stock `"libr4d,libavx,ktqi,spechub"`): `0` warnings, `chained launches: on`, `537.7 tok/s` Code, `585.2 tok/s` Math, and `238.8 tok/s` OpenAI tool call PASS.
- **Radiance `v2.4.1` baseline (2026-12-04, `exl3-2.4.1-r0.5.0`):** Verified live on R9700 (`gfx1201`) against unmodified stock `stilldeadcode/radiance:2.4.1` with converted `Qwen/Qwen4-35B-A3B` EXL3-V3 K4 `.rad` containers (`kv-cache-dtype: i8`, `tp-wire: exact`, `chained launches: on`):
  - Native MTP (`blk.40` K4): TP1 (`19.70 GiB` VRAM), TP2 (`11.56 GiB/card`, `229-247 tok/s` at 230 W), QSA 5.8K long-context needle, OpenAI tool calls, and 27-block BF16 vision tower + M-RoPE (`mrope_section=[11,11,10]`).
  - DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`, `num-speculative-tokens: 7`, `draft-coupling: on`, INT8 VERIFY on -- the default for Qwen4 since the kernel options, configurable through radiance plugin-options once they land): TP1 (`20.54 GiB` VRAM) and TP2 (`AL = 5.24`, `92.1%` pos-0 acceptance, `320.7 tok/s` code and `374.2 tok/s` GSM8K thinking at 230 W), Vision (`red`), and OpenAI tool calls.
  - FP8 E4M3 PLE (`19.07 GiB` PLE, `38.39 GiB` total `.rad`, `ngram-placement: ram`): `-0.00031` mean KL delta vs BF16 PLE across 204K `gen+asst` positions (`0.03426` vs `0.03457`).
