# Flash-Next Coder GGUF

[zzpanic/gguf-on-radiance](https://github.com/zzpanic/gguf-on-radiance/tree/5c1c150f6d1cac50ea624f7ad30ebc045aac07ab)
v0.1.4, commit `5c1c150f6d1cac50ea624f7ad30ebc045aac07ab`, Radiance 2.10.1,
ABI 51 upstream. Windows uses Radiance 2.13.0, ABI 53 and SDK epoch 2. Apache-2.0. The included LICENSE, NOTICE,
NOTICE.radiance, LICENSE.llama-cpp and THIRD_PARTY.md document the sources,
including MIT-licensed ggml code. The upstream module version strings can differ
from the tag.

Windows keeps the stock Qwen4 prefill ordering checks in `qwen4exp_gguf.cpp`.
Use serial prefill for an interior checkpoint. A failed lane change or join
fails the step. Keep `tests/qwen4_gguf_pipeline_test.cpp` when updating the port.

## Windows intake, 2026-12-20

The v0.1.4 delta adds Q2_0, IQ2_XS and IQ3_XXS Flash-Next pack support.
The importer and private codec now cover Q5_0, Q3_K, IQ2_XXS, IQ2_XS and IQ1_M.
The exact HIP paths add dense and expert decoders, prompt tiles, IQ4_XS logits
and Q5_K and IQ4_XS draft rescoring. Stock rows still serve IQ3_XXS and IQ2_XXS
expert steps. The new codebook header uses the existing ggml MIT attribution.
The Windows overlay retains 64-bit indexing, ordinary HIP streams, strict FP
and the flat MTP norm. It excludes experimental Q4G_I8 and the Linux scripts.
The offline packer accepts one shard pair. For Q2_0 the caller supplies the
original BF16 PLE key locally. No network helper or new serving preset is included.
Synthetic checks do not establish full model quality, fit or throughput.

## Radiance 2.11.0 rebuild, 2026-12-19

Brilliance now builds these plugins against Radiance 2.11.0 (ABI 52, SDK epoch 2), and the
standalone CMake asks for `radiance 52`. One Windows-side fix is pending upstream:
`plugins/qwen4exp_gguf/rad_block_mtp_hc.h` sets the MTP pre-fc norm's `ngroup` to 1, a flat
norm over the whole `[hc*n]` row. This is Radiance 2.11.0's correction to its own copy of the
header, which vLLM and SGLang define the same way. Upstream `621c09f1` still groups it per
sub-stream. Per-op checks pass either way; only the draft acceptance rate tells the two apart.

## Pack tool changes from v0.1.2 and v0.1.3, 2026-12-20

Before v0.1.4 the plugin code stayed at v0.1.1. Upstream's v0.1.2 (`a22db3e0`) and v0.1.3
(`326952066145d20161433e8d2863beae1b16bcc2`) change only docs, tools and serve
configs. From them Windows takes:

* `tools/check_pack.py`, byte for byte v0.1.3's. `pack_windows.py` runs it on the
  finished pack before hashing and publishing, so a pack with an all-zero weight is
  refused.
* v0.1.2's rule for a donor that was itself packed from a GGUF (its header says
  `source quant gguf`): its norm gains already hold the +1, so they are copied as
  they are, as `--mtp-as-is` does.
* v0.1.2's default `reasoning-effort: medium` in the Coder preset
  (`win/profiles/experimental/flashnext-coder-gguf-1card.yaml`); the template treats
  unset as xhigh.

v0.1.3's main fix, `pack.sh` reusing only the head's quantised weights from the
donor, was already in `pack_windows.py` (`--changed` from the checked plan, and the
reuse count). The rest stays out: `fetch_mtp_head.py` (a download), the Linux
container settings, the prefill-scheduling, prefix-cache and checkpoint-slot changes
to the default config (sized for upstream's 512K two-session setup; the Windows
preset is one 32K session), and the unpruned IQ3_S config.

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
  adapted skeleton, tokenizer, vision, drafter and GGUF readers beside it, and
  upstream's unchanged `check_pack.py`.
  See [the Windows instructions](../../docs/GGUF-CODER.md).
* `tests` covers synthetic imports, reranking, layout transforms and device
  checks. Build `q4g_device_test` explicitly. Pass the paths in its generated
  `q4g-plugins-RelWithDebInfo.txt` file to the executable in order.

For an update, compare the upstream release, packing assumptions and schema
tables against these paths. Check both the stock and explicit plugin searches,
the private codec and all four profile settings for KV, context, MTP and coupling.
Keep unverified model behavior separate from synthetic results.
