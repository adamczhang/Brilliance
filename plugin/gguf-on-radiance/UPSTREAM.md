# Flash-Next Coder GGUF

[zzpanic/gguf-on-radiance](https://github.com/zzpanic/gguf-on-radiance/tree/621c09f1c4c5efcd3fb9c84874faab1214d135af)
v0.1.1, commit `621c09f1c4c5efcd3fb9c84874faab1214d135af`, Radiance 2.10.1,
ABI 51 and Windows SDK epoch 2. Apache-2.0. The included LICENSE, NOTICE,
NOTICE.radiance, LICENSE.llama-cpp and THIRD_PARTY.md document the sources,
including MIT-licensed ggml code. The upstream module version strings can differ
from the tag.

## Radiance 2.11.0 rebuild, 2026-12-19

Brilliance now builds these plugins against Radiance 2.11.0 (ABI 52, SDK epoch 2), and the
standalone CMake asks for `radiance 52`. One Windows-side fix is pending upstream:
`plugins/qwen4exp_gguf/rad_block_mtp_hc.h` sets the MTP pre-fc norm's `ngroup` to 1, a flat
norm over the whole `[hc*n]` row. This is Radiance 2.11.0's correction to its own copy of the
header, which vLLM and SGLang define the same way. Upstream `621c09f1` still groups it per
sub-stream. Per-op checks pass either way; only the draft acceptance rate tells the two apart.

## Windows file map

* `plugins/ggufimport` reads the original blocks and validates mapped files,
  row ranges and output planes on Windows. `vendor/libquant` supplies the
  private extended block codec. Its enum includes Q2_0 at 42.
* `plugins/qwen4exp_gguf` declares only the `qwen4exp` and `gguf` pair.
  Its local block headers precede the SDK headers. The Linux page lock and
  chained submissions are disabled. Stock Qwen4, Looper and KTQ keep their claims.
* `plugins/q4g_kernels` contains exact HIP decode, WMMA, expert, rerank,
  regroup and optional HC rows. The Windows build uses 64-bit offsets and
  ordinary HIP streams with FP contraction off. The experimental int8 expert
  requantization and AQL chains used for upstream timings are excluded.
  The launcher prepends the private kernel directory only for the Coder preset.
  `core/plugin/loader.cpp` also ignores this DLL in automatic discovery.
* `plugins/q4g_ref` is built only for tests. `tests/stub_kernels.cpp` supplies
  host-only layout declarations for the CPU packer and refuses every launch.
  Neither DLL goes into a serving directory.
* `tools/pack_windows.py` replaces the containerized pack script. It uses the
  adapted skeleton, tokenizer, vision, drafter and GGUF readers beside it.
  See [the Windows instructions](../../docs/GGUF-CODER.md).
* `tests` covers synthetic imports, reranking, layout transforms and device
  checks. Build `q4g_device_test` explicitly. Pass the paths in its generated
  `q4g-plugins-RelWithDebInfo.txt` file to the executable in order.

For an update, compare the upstream release, packing assumptions and schema
tables against these paths. Check both the stock and explicit plugin searches,
the private codec and all four profile settings for KV, context, MTP and coupling.
Keep unverified model behavior separate from synthetic results.
