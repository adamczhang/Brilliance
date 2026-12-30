<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright 2026 keptn42 -->
# nemochonk_ktq

Output plugin: `architectures/nemochonk_ktq.so` (Plugin ABI 53, Radiance `v2.13.0`).

KTQ architecture plugin (`cub` and `mad` KTQ codebooks, Trellis W8H, and native OCP MXFP4 or HEPH routed experts) for Mistral Large 5 (`mistrallarge5` arch ID: `NemoChonk-Nano-95B-A7B-Preview` and `NemoChonk-Flash-422B`). Registers `("mistrallarge5", "ktq")` and legacy `("mistrallarge5", "exl3")` with `RAD_ARCH_CLAIM_NO_IMPORTS` so stock `mistrallarge5.so` remains unaffected.

## Capabilities

- **Hybrid schedules:** Supports Nano-95B (72 sublayers / 40 blocks: 32 GDP `M`, 8 SDSA `*`, 4 dense `-`, 28 MoE `E`) and Flash-422B (92 sublayers / 52 blocks: 40 GDP `M`, 12 SDSA `*`, 4 dense `-`, 36 MoE `E`) wired across a 3-stream wide residual (`rad_block_wide_resid.h`).
- **Mixed precision and ragged experts:** Runs trunk and MTP dense linears (`ffn_up`, `ffn_down`, `ffn_up_shexp`, `ffn_down_shexp`, `ffn_latent_in`, `ffn_latent_out`, `gdp_in`, `gdp_out`, `attn_qkv`, `attn_idx_wq_b`, `attn_output`, `mtp.eh_proj`) in KTQ-v1 (`ktqi_dense` and `KtqNtPrep`, supporting `cub` `K4.5..K8.0` with `fp8g128`/`f16` and `mad` `K0.125..K8.0` with `a8g128`/`fp8g128`/`f16`), rotated INT8 (`IQ8R` group 128 or 256), Trellis W8H (`IQR` `gemm_nt_q`), or BF16. Runs natural row-sharded or R16 `ktqi` LM heads with `ktqi_rerank` support. Serves trunk and MTP (`mtp.blk.<n_sub>.*`) routed experts (uniform or per-layer pruned widths) in KTQ-v1 (`ktqi` width-split WS2/WS4/WS8, whole-expert EP, or ragged), OCP MXFP4 (`mxfp4a8`), or BF16.
- **HEPH experts:** Serves routed experts stored as `heph.d1` records (MXFP4 weights as trellis labels, [`common/heph/heph_record.h`](../../common/heph/heph_record.h)) through [`ktqi_heph`](../ktqi_heph/README.md), one rate an expert and projection. Two or four ranks take a width slice of each expert (`expert-split: experts` gives them whole ones), eight ranks whole experts. A `kernels:` list has to name `ktqi_heph`; without it the model stops at load and says so.
- **Tensor parallelism (TP1 / TP2 / TP4 / TP8):** Splits GDP and SDSA query heads across ranks, supports expert-parallel or width-split MoE, shards dense and shared FFNs, and fuses wide-residual all-reduces with `libr4d_nemochonk`.
- **Long context and FP8 KV:** Supports BF16 and 528-byte FP8 (`fp8_ds`) core KV caches, tiered SDSA score planes, and exact short-context dense bypass (`<= 2048` keys) with full index-cache maintenance.
- **Speculation and vision:** Supports external DFlash-2 drafters (`DFlash2`), sequential/coupled MTP draft heads (`mtp_layers.0.*`, optional 2-bit `DraftHeadQ2` with frequency shortlist and `logit_rerank`), the BF16 Pixtral vision tower, and Tekken v15 chat format (`[THINK]`, `[TOOL_CALLS]`).

## Plugin Options (`plugin-options:`)

`nemochonk_ktq.so` exports five `RadOptionSpec` options. See [Environment](../../docs/ENVIRONMENT.md) for all `RADIANCE_NEMO_*` tuning variables.

| Option | Type | Default | Description |
|---|---|---|---|
| `expert-split` | enum | `auto` | TP expert sharding (`auto` checks `RADIANCE_NEMO_WIDTH_SPLIT`, `experts` keeps whole experts, `width` slices experts). |
| `mtp-kv-fp8` | bool | `false` | Share the trunk FP8 SDSA core KV cache with MTP even when `mtp.dsa.fp8_kv_cache = 0`. |
| `mtp-draft-head-q2` | enum | `on` | Use 2-bit MTP draft head (`on`, `auto` skips when unreranked at `world > 1`, `off` uses `lm_head`). |
| `draft-vocab` | string | `""` | Path to frequency-ordered token ID list for coupled MTP shortlist drafting. |
| `draft-vocab-rows` | int | `49152` | Number of `draft-vocab` rows used by the MTP head (split evenly across ranks). |

## Upstream Reference

`nemochonk_ktq.cpp` and its block headers derive from upstream Radiance `mistrallarge5` ([radiance-ro](https://git.stilldeadco.de/radiance/radiance-ro) PR `#1394` by hazyumps), adapted for KTQ-v1, Trellis W8H, MXFP4, DFlash-2, and `libr4d_nemochonk` fusions.

## Build and Test

```bash
cmake -S . -B build-nemochonk-ktq -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.13.0-sdk> \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-nemochonk-ktq --target nemochonk_ktq nemochonk_ktq_test nemochonk_ktq_claim_test -j
ctest --test-dir build-nemochonk-ktq -R '^nemochonk_ktq' -L host --output-on-failure
```

## See Also

- [libr4d_nemochonk](../libr4d_nemochonk/README.md) | [Serving Examples](../../examples/README.md) | [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
