<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright 2026 keptn42 -->
# libr4d_nemochonk

RDNA 4 (`gfx1201`) out-of-tree delta kernel library for Mistral Large 5 (`NemoChonk-Nano-95B-A7B-Preview` and `NemoChonk-Flash-422B`) KTQ and MXFP4 models on Radiance `v2.13.0` (Plugin ABI 53).

Output plugin: `kernels/libr4d_nemochonk.so` (48 op schemas, 284 kernels: 193 base rows plus 91 `_host` twins; 275 with `RADIANCE_NEMO_I8KPAR2_IQ8R=0`). `rad_plugin_open()` enforces a KFD `gfx12xx` topology check.

## Exported Kernel Groups

Decode and verify kernels export level-2 ABI kernel chaining (`r4dchain` wrappers). Every TP2, TP4, and TP8 collective kernel provides a P2P row (`RAD_FACT_P2P == 1`) and a pinned host-mailbox twin (`_host`, `RAD_FACT_P2P == 0`).

- **Wide-residual and TP2/TP4/TP8 collectives (`r4d_wres_fused.hip`, `r4d_ar_wres_write.hip`, `r4d_ar_wres_wht6.hip`, `r4d_ar_wres_nrank.hip`, `r4d_ar_wres_wht6_nrank.hip`):** Single- and dual-port `wres_read[2]_norm_had_quant_i8g`, exact-wire and WHT6 TP2/TP4/TP8 `ar_wres_write*`, `ar_wres_write_read[2]*`, `ar_wres_write_readout*`, and `ar_moe_gather_rmsnorm_had_quant_i8g`.
- **GDP linear attention (`r4d_ple_conv_w4_bf16.hip`, `r4d_gdp_update_rsplit.hip`, `r4d_gdp_chunk_nemo.hip`, `r4d_gdp_post_i8g.hip`):** Vectorized 4-tap `ple_conv`, row-split chained `nemo_gdp_update_rsplit` with anchor replay, prefill `nemo_gdp_chunk`, and 4-in-1 `gdp_post_had_quant_i8g`.
- **SDSA sparse attention (`r4d_sdsa_fused.hip`, `r4d_layernorm_bf16.hip`, `r4d_dsa_score_prefill.hip`, `r4d_mqa_sparse_pair_h256.hip`):** Chained `sdsa_dense_prep`, `sdsa_dense_slots`, `sdsa_idx_k_store_gate`, `sdsa_sparse_prep`, `sdsa_tp_q_exchange`, `sdsa_tp_o_exchange_i8g`, `layernorm_had_quant_i8g`, short-batch `layernorm`, `dsa_token_score` prefill (`r4d_dsa_score_prefill`), and `nemo_mqa_attn_sparse`.
- **INT8 and F32 GEMMs (`r4d_gemm_i8a8_nemo.hip`, `r4d_gemm_f32_wmma.hip`):** Chained `kpar2` INT8 WMMA decode GEMMs (group 128 and IQ8R group 256), fused `gemm_nt_q_relu2_had_i8g`, prefill INT8 GEMMs, and prefill WMMA `gemm_nt_f32`.
- **Latent MoE and activations (`r4d_router_sigmoid_fused.hip`, `r4d_moe_mxfp4_decode.hip`, `r4d_relu2_quant.hip`):** Fused `nemo_router_sigmoid_topk`, `nemo_router_sigmoid_topk_scatter`, `nemo_router_sigmoid_gemm_topk_scatter`, persistent `moe_mxfp4_up_relu2_fp8` and `moe_mxfp4_down_decode`, `relu2_clamped_had_quant_i8g`, and `rmsnorm_had_quant_i8g`.
- **MTP draft head and upstream ports (`r4d_mtp_fused.hip`, `r4d_draft_ids_remap.hip`, `r4d_upstream_tamas.hip`):** Chained MTP junction and TP2/N-rank AR fusions, `draft_ids_remap`, plus C_Tamas upstream ports (`verify_had_rows`).

See [Environment](../../docs/ENVIRONMENT.md) for all runtime toggles (`RADIANCE_NEMO_*`).

## Build and Test

```bash
cmake -S . -B build-libr4d-nemochonk -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.13.0-sdk> \
  -DKTQ_BUILD_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build-libr4d-nemochonk \
  --target libr4d_nemochonk libr4d_nemochonk_claim_test libr4d_nemochonk_gpu_test -j
ctest --test-dir build-libr4d-nemochonk -R '^libr4d_nemochonk' --output-on-failure
```

## See Also

- [nemochonk_ktq](../nemochonk_ktq/README.md) | [Build Guide](../../docs/BUILD.md) | [Environment](../../docs/ENVIRONMENT.md)
