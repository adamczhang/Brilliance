# Hy4 Flash KTQ kernels on Windows

Radiance 2.13 loads `libr4d_hy4flash.dll` beside `libr4d` and `ktqi` for
the packed Hy4.1 model. It registers five operations. The default kernel
search includes this library so the multi-model Sandbox can serve the
same file. Keep the library free of overrides for unrelated models.

| Operation | Purpose |
|---|---|
| `dsa_query_i8` | Quantize the sparse index queries |
| `hy4_kv_store` | Store latent KV in INT8 with rotary positions |
| `hy4_kv_store_streamed` | Store those rows in a streamed cache |
| `hy4_qsa_select` | Select sparse pages, including the current block when needed |
| `cast_row_topk` | Round scores to BF16 during top-k selection |

All five work on local tensors. The architecture uses the core all-reduce
and then the iHC junction, including when each card has its own process.
The host test checks the exported rows and the device test compares
their results with CPU references. See [the source map](../../UPSTREAM.md)
for the base and Windows changes.
