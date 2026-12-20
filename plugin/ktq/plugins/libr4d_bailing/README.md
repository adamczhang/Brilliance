# libr4d_bailing

Output plugin: `kernels/libr4d_bailing.so` (Plugin ABI 50, stock Radiance `v2.9.0`).

RDNA 4 (`gfx1201`) out-of-tree delta kernel plugin for Bailing / Ling models on Radiance `v2.9.0` (plugin ABI 50).

## Role

Stock Radiance `v2.9.0` `libr4d.so` natively ships the BF16 WMMA `mla_expand_paged` and `mla_expand_rows` prefill kernels, so those two rows are retired from `libr4d_bailing`.
`libr4d_bailing.so` exports only the ops absent from stock `v2.9.0`, with zero stock kernel overrides and level-2 ABI kernel chaining (`rad_kernel_chain == 2`).

## Implemented Ops

| Kernel Row | Op | Priority | Role |
|---|---|---|---|
| `router_sigmoid_group_topk_scatter_f32` | `router_sigmoid_group_topk_scatter` | `200` | Fuses group-limited sigmoid routing (`router_sigmoid_group_topk`), single-workgroup stable counting sort (`moe_scatter` / `moe_scatter_inv`), and optional ungated shared-arm gate fill (`1.0` bf16) into one chained launch for `M * top_k <= 1024`, `n_expert <= 512`, `n_group <= 32`. |

All exported rows are stateless (`rad_kernel_concurrent == 1`) and non-collective (`rad_kernel_collective == 0`).

## Usage

Load `libr4d_bailing` alongside stock `libr4d`, `libgeneric`, `libavx`, `ktqi`, and `spechub`:

```yaml
server:
  kernels: "libr4d_bailing,libr4d,libgeneric,libavx,ktqi,spechub"
```

## Build and Test

```bash
cmake -S . -B build-bailing-kernels -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.9.0-sdk> \
  -DKTQ_BUILD_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DKTQ_BUILD_BAILING_KERNELS=ON
cmake --build build-bailing-kernels --target libr4d_bailing libr4d_bailing_host_test libr4d_bailing_claim_test libr4d_bailing_gpu_test -j
ctest --test-dir build-bailing-kernels -R libr4d_bailing -L host --output-on-failure
ctest --test-dir build-bailing-kernels -R libr4d_bailing_gpu_test --output-on-failure
```

## See Also

- [Bailing Architecture Plugin (`plugins/bailing_ktq/README.md`)](../bailing_ktq/README.md)
- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
