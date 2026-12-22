<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright 2026 keptn42 -->
# libr4d_nemochonk

RDNA 4 (`gfx1201`) out-of-tree delta kernel library for Mistral Large 5 (NemoChonk-Nano-95B-A7B-Preview) KTQ + MXFP4 models on Radiance `v2.11.0` (Plugin ABI 52).

Output plugin: `kernels/libr4d_nemochonk.so` (28 op schemas, 65 kernels: 50 base rows plus 15 non-P2P host-mailbox collective twins). Enforces a KFD `gfx12xx` topology check in `rad_plugin_open()`.

## Exported Kernel Groups

All decode and verify kernels (`61` of `65`) export level-2 ABI kernel chaining (`r4dchain` wrappers, zero scalar loads behind acquire). Every TP2 collective kernel provides both a P2P word-handshake row (`RAD_FACT_P2P == 1`) and a pinned host-mailbox twin (`_host`, `RAD_FACT_P2P == 0`).

- **Wide-residual and TP2 collective junctions (`r4d_wres_fused.hip`, `r4d_ar_wres_write.hip`):** Single- and dual-port `wres_read[2]_norm_had_quant_i8g`, `ar_wres_write`, fused `ar_wres_write_read[2]_norm_had_quant_i8g`, `ar_wres_write_readout_rmsnorm`, and `ar_moe_gather_rmsnorm_had_quant_i8g`.
- **GDP linear attention (`r4d_ple_conv_w4_bf16.hip`, `r4d_gdp_update_rsplit.hip`, `r4d_gdp_post_i8g.hip`):** Vectorized 4-tap `ple_conv`, row-split chained `nemo_gdp_update_rsplit` with occupancy-gated fused anchor replay, and 4-in-1 `gdp_post_had_quant_i8g`.
- **SDSA sparse attention (`r4d_sdsa_fused.hip`, `r4d_layernorm_bf16.hip`, `r4d_mqa_sparse_pair_h256.hip`):** Chained `sdsa_dense_prep`, `sdsa_dense_slots`, `sdsa_idx_k_store_gate`, `layernorm_had_quant_i8g`, short-batch `layernorm`, and optional `nemo_mqa_attn_sparse` prefill fallback.
- **Latent MoE and activations (`r4d_router_sigmoid_fused.hip`, `r4d_moe_mxfp4_decode.hip`, `r4d_relu2_quant.hip`, `r4d_gemm_f32_wmma.hip`):** Fused `nemo_router_sigmoid_gemm_topk_scatter`, persistent direct-dot `moe_mxfp4_up_relu2_fp8` and `moe_mxfp4_down_decode`, fused `relu2_clamped_had_quant_i8g` and `relu2_clamped_quant_fp8`, and prefill WMMA `gemm_nt_f32`.
- **MTP draft head and upstream ports (`r4d_mtp_fused.hip`, `r4d_draft_ids_remap.hip`, `r4d_upstream_tamas.hip`):** Chained MTP junction and TP2 AR fusions, single-pass `rmsnorm_had_quant_i8g` (`n=3072`), `draft_ids_remap`, plus C_Tamas upstream ports (`verify_had_rows`, `dsp8_merge`, `proposal_wave`).

## Build and Test

```bash
cmake -S . -B build-libr4d-nemochonk -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.11.0-sdk> \
  -DKTQ_BUILD_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build-libr4d-nemochonk \
  --target libr4d_nemochonk libr4d_nemochonk_claim_test libr4d_nemochonk_gpu_test -j
ctest --test-dir build-libr4d-nemochonk -R '^libr4d_nemochonk' --output-on-failure
```

## See Also

- [nemochonk_ktq](../nemochonk_ktq/README.md) | [Build Guide](../../docs/BUILD.md)
