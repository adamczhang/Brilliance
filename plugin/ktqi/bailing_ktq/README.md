# bailing_ktq

Output plugin: `architectures/bailing_ktq.so` (Plugin ABI 48, registers `(bailinghybrid, ktq)`).

Out-of-tree Radiance architecture plugin for Ling-3.0, LingSante-3.1-air-VL, and Ling-3.2-air (`bailinghybrid`) KTQ containers.

## Architecture

- Hybrid trunk: 5 KDA linear-attention layers + 1 dense MLA layer per group (e.g. 42 layers: 35 KDA + 7 MLA).
- First `first_k_dense_replace` layers use dense `MlpKTQ`; remaining layers use expert-parallel `MoeQKTQ` (`moe_ktq_gate_up` / `moe_ktq_down`, SwiGLU limits, KTQ or BF16 shared expert, `moe_scatter_inv`/`moe_gather_inv`, width-sharded TP2 when `ff_exp` divides `128 * world` and EP on TP4 or `RADIANCE_EXPERTS_WHOLE=1`, TP2/TP4 `sh_down_first`, TP1 `shared_one_external`).
- Fused KDA projections (`attn_qkvfg` 3-way, `attn_fg` 2-way, or unfused `attn_qkv` + `attn_forget` + `attn_gate`) with 3-plane `ktqi_actq` under `a8g128` and ABI 48 kernel chaining (`RAD_CHAIN_ALWAYS`).
- TP2-prime exact-wire `ar_rmsnorm` fusion across all six collective boundaries (81 trunk + 2 MTP fused collectives) with clean fallback on non-P2P, lossy wire, and AQ-active sites; per-layer `HcProject` control-vector steering so unsteered layers preserve `defer_add`, `add_rmsnorm`, and TP2 `ar_rmsnorm`; pre-AR `prefetch_beside` overlap with dead-op pruning on TP2 exact-wire `ar_rmsnorm`.
- Conditional decompressed MLA prefill chain capped at 4 slots and 8192 rows (`shape_probe`-invariant op graph).
- Serial MTP draft head (`BailingMtpKtq`) with R16-safe `lm_head`, `--draft-coupling` (`row_topk`, `all_gather`, `row_topk_merge`, `mtp_couple_propose`), and KL-mode `max_out_rows > max_tok` height bounds (`final_hidden` omitted when MTP is disabled).
- Full BF16 vision/video tower (`rad_block_bailing_vit.h`: `qwen3_moe_vit` + `linear_proj.{0,2}` for LingSante-3.1-air-VL and Ling-3.2-air VL+MTP, plus standard `VisionTower` when `out_hidden_size == hidden_size`).
- Supports multi-instance (`rad_arch_multi_instance == 1`), `shape_probe_ok == 1`, `control_vector_ok == 1`, and TP 1/2/4.

## Building

Build from the monorepo root against an installed Radiance ABI 48 SDK prefix:

```bash
cmake -S . -B build-bailing -G Ninja \
  -DCMAKE_PREFIX_PATH=<sdk-prefix> \
  -DKTQ_BUILD_KERNELS=OFF -DKTQ_BUILD_QUANT=OFF -DKTQ_BUILD_QWEN4=OFF \
  -DKTQ_BUILD_QWEN35=OFF -DKTQ_BUILD_GEMMA4=OFF \
  -DKTQ_BUILD_NEMOTRONH=OFF -DKTQ_BUILD_HY4=OFF \
  -DKTQ_BUILD_RICURSIVE=OFF -DKTQ_BUILD_BAILING=ON
cmake --build build-bailing
ctest --test-dir build-bailing -L host --output-on-failure
```
