# ktqi

Output plugin: `kernels/ktqi.so` (Plugin ABI 53, Radiance `v2.13.0`, dense interface version `10` in [ktqi_abi.h](../../common/ktqimport/include/ktqi_abi.h), MoE interface version `8` in [ktqi_moe_abi.h](../../common/ktqimport/include/ktqi_moe_abi.h)).

Codebook: **mad** (computed 16-bit hash codebook on the int8 grid, no lookup table).

`ktqi.so` is the RDNA 4 (`gfx12`) kernel plugin for KTQ (Knapsack Trellis Quant) weights. It keeps dual-read compatibility for legacy `exl3i` containers. GPU kernels decode trellis weights in 1/8-bit steps (`0.125` to `8.0` bits per weight). Device code targets `gfx12` (`gfx1201`, `gfx1200`, or `gfx12-generic`). Host code and host unit tests build and run without a GPU.

## Exported Ops and Kernel Rows

`ktqi.so` exports **18 op schemas** and **29 kernel rows** (`17` device rows, `2` host serving rows, and `10` host reference rows).

### Dense, Activation Quantization, Rerank, and Embeddings

| Kernel Row | Op | Domain | Role |
|---|---|---|---|
| `ktqi_gemm_nt` | `ktqi_dense` | device | FP16 WMMA linear. Runs single-pass below 512 rows and two-pass prefill (`T2`) from 512 rows upward. |
| `ktqi_gemm_nt_a8` | `ktqi_dense` | device | A8 path (`a8t`, `a8g128`..`a8g1024`) from 129 rows. Below 129 rows, runs `ktqi_gemm_nt`, `nt_pass_i8` (`int8_verify`), or the byte-sum GEMV at 1 to 8 rows (`mad` + `a8g128`). |
| `ktqi_actq` | `ktqi_actq` | device | Shared A8 activation quantizer (interface version 10) for up to 6 consumers of one `x`. Supports pre-stages, residual add, sandwich norm, and `psplit` head split. |
| `ktqi_rerank` | `ktqi_rerank` | device | Rescores drafter candidate logits (up to 256 per row) against a KTQ `lm_head` across TP1, TP2, and TP4. |
| `ktqi_nt_prep` | `ktqi_nt_prep` | device | Single-read multi-`suh` FP16 input rotation for up to 6 `ktqi_dense` consumers sharing one `x`. |
| `embed_ktqi_gather` / `ref_embed_ktqi` | `embed_ktqi` | device / host | Gathers token embeddings from a KTQ trellis table (natural or R16 row order). |
| `embed_tq_gather` / `ref_embed_tq` | `embed_tq` | device / host | Gathers token embeddings from a table-quantized `fwht128` table. |
| `host_embed_lookup_packed` | `embed_lookup_packed` | host | Serves lossless Huffman-packed host lookup tables (`ktq_hpack`: `i8`/`fp8_e4m3` + scale or bit-exact `bf16`) with zero VRAM. |
| `host_embed_lookup_eblock` | `embed_lookup_eblock` | host | Serves lossless block-packed BF16 host tables (`ktq_eblock`) in place from the mapped container with zero VRAM. |

- **INT8 VERIFY (`int8_verify`):** Architecture plugins set per-model defaults in [ktq_kernel_opts.h](../../common/ktq_arch/ktq_kernel_opts.h). When enabled on `mad` + `a8g128` launches of 17 to 128 rows, `ktqi_dense` runs `nt_pass_i8` over `ktqi_actq` planes.
- **Codebook and activation validation:** `ktqi.so` accepts only codebook `mad`. Per-weight activation modes follow `ktq.act.<weight>` in [ktq_act.h](../../common/ktqimport/include/ktq_act.h) (`f16`, `a8t`, `a8g<N>` with `N` a multiple of 128). `rows.c` enforces `K >= 128`, `N >= 128` (`N >= 256` on `gate_up`), 16-byte AQ padding, and 2 GiB `buffer_rsrc` bounds.
- **Not in this plugin:** The int4-activation (A4) path and V1/V2 FP16 kernels.

### Routed MoE (`moe_ktq_*`)

The routed MoE ops read the same KTQ weight records (`suh`, `suh.1`, `svh`) and fractional rates as dense linears. The contracts live in [ktqi_moe_abi.h](../../common/ktqimport/include/ktqi_moe_abi.h) (interface version 8) and [ktqi_ragged_abi.h](../../common/ktqimport/include/ktqi_ragged_abi.h). They support 2-class and 4-class (`_mod4`) parity tables, `h_rot`, `codebook = mad`, `a_rot = 0`, and `bi = xring = 0`.

| Kernel Row | Op | Domain | Role |
|---|---|---|---|
| `ktqi_moe_gate_up` | `moe_ktq_gate_up` | device | Gated routed projection (`silu` or `gelu_tanh`, optional `limit` and `h_rot = 1`). |
| `ktqi_moe_up` | `moe_ktq_up` | device | Ungated routed projection (`relu2`, optional `h_rot = 1`). |
| `ktqi_moe_down` | `moe_ktq_down` | device | Down projection over sorted `h` rows (direct read when `h_rot = 1`), writing BF16 `y`. |
| `ktqi_moe_gate_up_mod4` / `ktqi_moe_down_mod4` | `moe_ktq_gate_up_mod4` / `moe_ktq_down_mod4` | device | 4-class parity-table variants for 4-way ETP layouts. |
| `ktqi_moe_up_mod4` | `moe_ktq_up_mod4` | device | 4-class parity-table variant of `ktqi_moe_up`. |
| `ktqi_moe_down_gather` | `moe_ktq_down_gather` | device | Fused down projection and deterministic int32 scatter-gather with optional shared/HyperConn write (`rad_kernel_chain == 0`). |
| `ktqi_moe_up_ragged` | `moe_ktq_up_ragged` | device | Ragged ungated up projection over up to 8 U8 chunk blobs with per-expert widths. |
| `ktqi_moe_down_ragged` | `moe_ktq_down_ragged` | device | Ragged down projection over up to 8 U8 chunk blobs. |
| `ktqi_moe_down_ragged_gather` | `moe_ktq_down_ragged_gather` | device | Ragged down projection fused with deterministic int32 gather (`rad_kernel_chain == 0`). |
| `ref_moe_ktqi_gate_up`, `ref_moe_ktqi_down`, `ref_moe_ktqi_up`, `ref_moe_ktqi_gate_up_mod4`, `ref_moe_ktqi_down_mod4`, `ref_moe_ktqi_up_mod4`, `ref_moe_ktqi_up_ragged`, `ref_moe_ktqi_down_ragged` | matching ops | host | Bit-exact host references (`moe_ref.c`) against the C99 oracle decoder. |

Key MoE behaviors:

- **Automatic dispatch (`moe_auto_pick`):** Selects `f16`, `dot`, or `i8` from layer shape, token count, and expert count, independent of rate `m`.
- **Density-aware prefill and ragged worklists:** Prefill and ragged kernels use compact tile worklists with persistent work-stealing to skip empty experts and pruned columns. High-expert decode (`E >= 256`, `T <= 64`) builds one active-expert unit table per launch.
- **Shared-`suh` prefill fast path (`moe-shared-suh`):** Detects bitwise-equal `suh`/`suh1` across experts on I8 prefill and rotates each token once.
- **Decode K-split:** Splits K on low-workgroup decode launches, including narrow-`N` and sparse-EP `moe_ktq_down` and `moe_ktq_down_ragged`.
- **Units and numerics:** `ktqi_moe_units_kernel` clamps `expert_offset` to `[0, T]` and zeros unowned rows. Device outputs match the host reference within 1 BF16 ulp (`max |ref| / 128`).
- **Tensor parallelism and shared wiring:** [ktqi_moe_bank.h](../../common/ktq_arch/ktqi_moe_bank.h) and [rad_block_moe_q_ktq.h](../../common/ktq_arch/rad_block_moe_q_ktq.h) drive all routed KTQ MoE plugins. They shard by width when divisible (`moe_intermediate_size % (128 * world) == 0`) or fall back to whole-expert EP (`RADIANCE_EXPERTS_WHOLE=1`).
- **Not in this plugin:** `a_rot = 1`, fused `moe_ktq_gate_up_down`, and nonzero `bi`/`xring`.

## Plugin Options (ABI 53)

`ktqi.so` exports `rad_plugin_option_count` and `rad_plugin_option_at` (`rows.c`) for per-model YAML `plugin-options:` settings. Each option falls back to its environment variable when set to `auto`.

| Option | Type | Default | Values | Env Fallback | Description |
|---|---|---|---|---|---|
| `moe-mode` | enum | `auto` | `auto`, `f16`, `dot`, `i8` | `KTQI_MOE_MODE` | Override MoE matmul backend (`auto` uses `moe_auto_pick`). |
| `moe-h-a8` | enum | `auto` | `auto`, `on`, `off` | `KTQI_MOE_H_A8` | Fuse `a8g128` quantization into I8 prefill `h_rot = 1` epilogues so down ops skip `moe_prep` (default `on`). |
| `moe-i8-wide-mult` | int | `16` | `0..1024` | `KTQI_MOE_I8_WIDE` | Enable wide prefill `I8` tiles at `T >= mult * n_expert` (`0` disables). |
| `moe-ksn` | enum | `auto` | `auto`, `1`, `2`, `4`, `8` | `KTQI_MOE_KSN` | Force MoE decode K-split slice count (`1` disables K-split). |
| `moe-shared-suh` | enum | `auto` | `auto`, `on`, `off` | `KTQI_MOE_SHARED_SUH` | Auto-detect layer-shared `suh == suh1` on MoE I8 prefill. |
| `engram-placement` | enum | `auto` | `auto`, `disk` | `RADIANCE_KTQ_EBLOCK_PLACEMENT` | Windows reads packed Engram blocks from the mapped container. Whole-table locking is refused to keep pinned memory within the engine budget. |

See [docs/ENVIRONMENT.md](../../docs/ENVIRONMENT.md) for process-level tuning environment variables such as `KTQI_MOE_FORM` and `KTQI_MOE_BM128_MULT`.

## Kernel Chaining and Load Guard (ABI 53)

- **Kernel chaining (`rad_kernel_chain`):** Returns `2` for 15 of the 17 device rows (`0` for `ktqi_moe_down_gather`, `ktqi_moe_down_ragged_gather`, the 2 host serving rows, and all 10 host reference rows). Chained `r4dchain` forms run at `M <= 128` for `ktqi_gemm_nt`, `ktqi_gemm_nt_a8`, `ktqi_actq`, `ktqi_rerank`, `ktqi_nt_prep`, and `embed_tq_gather`, and at `M <= 64` for `embed_ktqi_gather` and chained MoE kernels. Larger launches run unchained.
- **Load guard (`rad_plugin_open`):** Checks `/sys/class/kfd/kfd/topology/nodes/*/properties` at load time. Loads when no KFD GPU node exists or at least one `gfx12` node (`120000..129999`) is present. Returns `RAD_E_UNSUPPORTED` when KFD lists only non-`gfx12` GPUs.

## Adding a New Codebook

1. **`common/ktqimport/common/ktqi_decode.{h,c}`:** Add `KTQI_CB_<NAME>`, register its name in `ktqi_codebook_name` and `ktqi_codebook_from_name`, and implement `ktqi_codebook_value`.
2. **`plugins/ktqi/ktqi_rate.hip.h`:** Add the codebook arm to `ktqi_fin16<CB>` and `ktqi_hash4<CB>`.
3. **Dispatch and registration:** Add `ktqi_moe_<name>_{int,frac}.hip`, wire the switch case in `moe.c`, and allow `<name>` in `rows.c`.

`tests/ktqi_gpu_test.hip` checks the device decode policy bit-for-bit against the C99 oracle across all 64 rates.

## Files

- `rows.c`: Op schemas, kernel rows, ABI 53 `plugin-options:`, `rad_plugin_open()`, and constraint checks.
- `nt.c`, `ktqi_dev.h`, `ktqr4d_dev.h`, `ktqr4d_gemm_fields.h`, `ktqr4d_common.hip.h`: Host dispatch, kernel argument structs, and shared device helpers.
- `ktqdense.h`, `ktqdense_device.hip.h`, `ktqi_chain.hip.h`, `ktqi_slot_table.h`, `ktqi_pin.h`, `pin.c`: Dense kernel declarations, `r4dchain` wrappers, counter slots, and test pins.
- `ktqi_nt.hip.h`, `ktqi_nt_mad_int.hip`, `ktqi_nt_mad_frac.hip`, `ktqi_rate.hip.h`, `ktqi_plan*.h`: Dense WMMA kernels and rate decode policies.
- `ktqi_a8*.hip`, `ktqi_8a8.hip.h`, `ktqi_a8*.h`, `ktqi_mad.hip.h`: A8 activation quantization, `wdec8`, and byte-sum MAD GEMV.
- `ktqi_rerank.hip`, `ktqi_rerank_dev.h`, `rerank.c`, `rerank_ref.c`: Candidate logit reranking and host reference.
- `embed_ktqi.*`, `embed_tq.*`, `embed_packed.*`, `embed_eblock.*`: Trellis, table-quantized, Huffman-packed, and block-packed token embedding ops.
- `moe.c`, `moe_ref.c`, `ktqi_moe*.{h,hip,hip.h}`: Routed MoE host dispatch, host references, and device kernels.
- `common/ktqimport/common/ktqi_decode.c` and `common/ktqimport/include/ktqi_encoding.h`: C99 reference oracle and encoding tags.

## Build and Test

```bash
cmake -S . -B build-ktqi -G Ninja -DCMAKE_PREFIX_PATH=<radiance-v2.13.0-sdk>
cmake --build build-ktqi -j --target ktqi
```

Build `ktqi.so` and GPU tests on hosts with HIP and a `gfx12` target (`gfx1201`, `gfx1200`, or `gfx12-generic`). Host tests build and run without HIP. Pass `-DKTQI_BUILD_ID=<id>` to override the reported build ID. Run `cmake --install build-ktqi` to install `${RAD_PLUGIN_INSTALL_HOME}/kernels/ktqi.so`.

- **Host CTests (no GPU):** Run `ctest --test-dir build-ktqi -L host --output-on-failure` to run `ktqi_plan_test`, `ktqi_plan_tab_test`, `ktqi_slot_test`, `ktqi_twopass_host_test`, `ktqi_rerank_host_test`, `embed_ktqi_test`, `embed_packed_test`, `embed_eblock_test`, `ktqi_moe_host_test`, `ktqi_moe_schema_test`, `ktqi_moe_cohort_arch_test`, and `ktqi_nt_prep_arch_test`.
- **GPU CTests (`gfx12` GPU):** Run `ctest --test-dir build-ktqi -L gpu --output-on-failure` to run `ktqi_gpu_test`, `ktqi_twopass`, `ktqi_twopass_nofuse`, `ktqi_ks`, `ktqi_r16`, `ktqi_aq`, `ktqi_rerank`, `embed_ktqi_gpu_test`, and `ktqi_moe`.
- **Audits:** Run `python3 tools/spill_audit_oot.py --check --check-scratch --check-waterfall <build>/radiance_home/kernels/ktqi.so` and `python3 tools/chain_scalar_audit_oot.py <build> <out-dir> --check`.
- **Microbench drivers:** Run `bench_twopass <path/to/ktqi.so> --rate 4 --codebook mad --modes f16,a8,a8x,phases` and `test_moe <path/to/ktqi.so> --bench`.

Device tests and benchmarks can pin internal dispatch paths through `ktqi_pin.h` (`ktqi_test_pin` via `dlsym`). A served engine never sets test pins.

## See Also

- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md) | [Environment (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md) | [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
