# libr4d_bailing

Output plugin: `kernels/libr4d_bailing.so` (Plugin ABI 53, stock Radiance `v2.13.0`).

RDNA 4 (`gfx1201`) out-of-tree delta kernel plugin for Bailing and Ling models.

## Role

Stock Radiance `v2.13.0` ships BF16 WMMA `mla_expand_paged` and `mla_expand_rows` kernels in `libr4d.so`.
This plugin exports only ops absent from stock Radiance, with zero stock overrides and level-2 ABI chaining (`rad_kernel_chain == 2`).

## Implemented Ops

| Kernel Row | Op | Priority | Role |
|---|---|---|---|
| `router_sigmoid_group_topk_scatter_f32` | `router_sigmoid_group_topk_scatter` | `200` | Fuses group sigmoid routing, stable counting sort, and optional shared gate fill for `M * top_k <= 1024`, `n_expert <= 512`, `n_group <= 32`. |
| `bailing_router_sigmoid_gemm_group_topk_scatter_bf16` | `bailing_router_sigmoid_gemm_group_topk_scatter` | `200` | Fuses BF16/F32 router GEMM, group sigmoid routing, and stable scatter for `M <= 64`, `K % 16 == 0`, `n_expert <= 512`, `n_group <= 32`, `M * top_k <= 1024`. |

Both rows are concurrent-safe and non-collective.

## Usage

Omit `server.kernels:` in your YAML configuration so Radiance auto-loads `libr4d_bailing` alongside stock libraries.
See [`examples/ling-air-vl-tp2.yaml`](../../examples/ling-air-vl-tp2.yaml) for a full TP2 configuration.

## Build and Test

See [docs/BUILD.md](../../docs/BUILD.md) for SDK setup and full build options.

```bash
cmake -S . -B build-bailing-kernels -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.13.0-sdk> \
  -DKTQ_BUILD_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DKTQ_BUILD_BAILING_KERNELS=ON
cmake --build build-bailing-kernels --target libr4d_bailing libr4d_bailing_host_test libr4d_bailing_claim_test libr4d_bailing_gpu_test -j
ctest --test-dir build-bailing-kernels -R libr4d_bailing -L host --output-on-failure
ctest --test-dir build-bailing-kernels -R libr4d_bailing_gpu_test --output-on-failure
```

## See Also

- [`bailing_ktq`](../bailing_ktq/README.md) | [Serving Example](../../examples/ling-air-vl-tp2.yaml) | [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
