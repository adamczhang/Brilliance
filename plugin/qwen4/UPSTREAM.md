# plugin/qwen4: RadianceQwen4

## Current Windows intake, 2026-12-16

Source revision `7ccd5c4f8c1443404ada20cecf75f5e9c3b86052`. Updated the mapped hyper-connection kernel with Windows 64-bit indices. Regenerated the 23 private rows from the 2.10 stock table. Changes to the fork's engine and other stock libraries are outside this overlay.

## Radiance 2.14 integration

Qwen4 keeps the fork's single `r4d_hc_bf16.hip` with its own tiled kernels. The stock split
header and tiled unit stay out of this overlay. Both private int8 GEMM prefill launchers use
a flat grid because the shared `r4d_gemm_8a8_prefill.h` tile now reads only `blockIdx.x`.

Rebuild Windows plugins with the matching [Brilliance SDK ABI 2](../../win/PLUGINS.md) on Radiance ABI 54.

## Prior port notes

Brilliance's port of Code000-211's Qwen4-35B-A3B work for RDNA4, kept as the fork keeps it so the next
commit of the fork can be taken as a near drop-in (`win/PLUGINS.md`, section 5, "Rules for a new port").

## Read this first

**What runs on Windows is less than what the fork's README describes.** Two facts:

1. **Our Qwen4 DFlash2 container has fp8 mixers, not bf16.** The fork's headline change lets the
   hyper-connection read (`hc_read`) take its fused Forms G, S and B3 on **bf16** `attn_hc_down` and
   `attn_hc_up` mixers. The fork's README says `qwen4-35b-a3b-iq4r-v4-df2.rad` stores them in BF16.
   - Our copy (`davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2`, revision `7cec5d62`) does not. Its
     tensor table has `blk.0.attn_hc_down.weight rtn codes=fp8_e4m3,group=128,scale=f32` and
     `blk.0.attn_hc_up.weight codes=fp8_e4m3,group=64,scale=f32`.
   - Upstream's recipe agrees: `data/recipes/qwen4-35b-a3b-iqr-v4.recipe`, lines 26-27, use E4M3 for both.
   - With E4M3 mixers `hc_read` already took Forms G, S and B3 before the fork (the `f8` branch, which
     the fork leaves byte for byte as it was). So on that container the bf16 work never runs.
   - Containers with bf16 mixers: keptn's `qwen4-35b-a3b-ktq-v1-m464-dflash2.rad` (with the ktq
     plugins) and eniga's `qwen4-35b-a3b-iq8r-gptq-hcbf16-mtp.rad`.
   - On the DFlash2 container the change that does run is the int8 GEMM's: the drafter's linears are
     int8, so `gemm_i8a8_nt_m16` and `gemm_i8a8_multi_m16` reach it.
2. **Windows never chains launches.** `win/device/hipnative.cpp`'s `chains()` returns 0, and
   `core/plugin/select.cpp` marks a row chained only when `rad_dev_chain_enabled()`, which is true only for
   the Linux AQL backend. Every `r4dchain` form the fork adds builds here and never runs. That covers the
   DFlash2 drafter's "59 -> 99% chained", the chained trunk PassTape, the `kChained` additions and the
   `s_dcache_inv` before the record read. The fork's per-draft-step saving from chaining cannot apply on
   Windows.

## Upstream

- **Repository:** https://github.com/Code000-211/RadianceQwen4 (Apache-2.0; `NOTICE` records it).
- **Branch:** `main`.
- **Commit taken:** `bcb1674030363dc88dd8c9ac1092af6157deefa9` (2026-12-12): "perf(rdna4,qwen4): lossless
  0-ULP BF16 WMMA HyperConn Form G/S/B3, r4dchain DFlash2, 23/23 Z3 proofs & R9700 configs". It changes
  31 files (+2213/-317).
- **Base:** `67b9bd4f812dde6bc8bd355c4227886d4f1fcc94`, "base Radiance 2.9.0". Its tree (`fca1afa9`) is
  the tree of upstream `acd90986`, which is an ancestor of Brilliance's `main`.
- **Radiance version and ABI:** 2.9.0, `RAD_ABI_VERSION` 50 at the original port.

## What this folder holds

```
plugin/qwen4/
  UPSTREAM.md            this file
  merge_upstream.py      takes a newer fork commit (below)
  make_rows.py           writes libr4d_qwen4/r4d_qwen4_rows.cpp from main's libr4d/r4d_rows.cpp
  overlay.tsv            reviewed build inputs, roles and reasons (not package contents)
  overlay_test.py        isolated staging and dependency-review fixtures
  libr4d/                the fork's libr4d files that differ from Brilliance's (overrides)
  libr4d_qwen4/          the kernel library libr4d_qwen4: its CMake and its rows file
```

The fork changes libr4d in place. Brilliance keeps `libr4d/` as it was, byte for byte, and builds the
fork's changed units as a separate kernel library, `libr4d_qwen4`, the way `plugin/ernie55` builds
RadianceErnie55's `libr4d_ernie55`.
- At configure time `brl_stage_overlay` checks [the map](overlay.tsv) and stages only the declared
  files in `<build>/plugin/qwen4/libr4d_qwen4/libr4d`. Each `base` keeps its stock name, an `override`
  replaces the same-named stock input, and `rows` is the generated table. Both sides of a replacement
  need review, but the compiler sees just the private copy. There is no stock include fallback.
  `dependency` inputs (including shared headers, SIMD flags, SDK wiring and generators) are reviewed
  in place, not copied. Reconfiguration removes stale files only in this private directory.
- It compiles only the two units the fork changed for Qwen4, `r4d_hc_bf16.hip` and `r4d_gemm_i8a8.hip`, plus
  main's unchanged `r4d_keyed.hip`: the int8 split finisher keeps its arrival counters in keyed blocks, and
  the unit gives the DLL its own `rad_plugin_freed` (libr4d_ernie55 builds it for the same reason).
- It is a **delta library**: each of its 23 rows is libr4d's row of the same name, op and priority.
  Selection stops at the first plugin with a matching row (the hierarchy is absolute). So a call either
  takes the plugin's build of the row libr4d would have offered, or falls through to libr4d.
  `tests/shipped_plugins_test.cpp` checks this.
- It builds into `<build>/radiance_home_qwen4` and installs to `share/radiance-qwen4`, a plugin home of its
  own, gfx12 only. `win/serve.ps1` puts that home first only for a profile whose `kernels:` list names
  `libr4d_qwen4`. Other profiles serve stock libr4d.
- It declares no collective. All-reduce stays libr4d's, whose DLL core finds by name.

## File map (fork path -> Brilliance path)

| Fork | Brilliance | State |
|---|---|---|
| `libr4d/r4d_hc_bf16.hip` | `plugin/qwen4/libr4d/r4d_hc_bf16.hip` | three-way merge onto main's, LLP64 sweep |
| `libr4d/r4d_gemm_i8a8.hip` | `plugin/qwen4/libr4d/r4d_gemm_i8a8.hip` | three-way merge, LLP64 sweep; one conflict, Brilliance's side kept (below) |
| `libr4d/r4d_common.h` | `plugin/qwen4/libr4d/r4d_common.h` | three-way merge |
| `libr4d/r4d_emit.h` | `plugin/qwen4/libr4d/r4d_emit.h` | three-way merge |
| `libr4d/r4d_chain.h` | `plugin/qwen4/libr4d/r4d_chain.h` | three-way merge; one conflict, Brilliance's side kept (below) |
| `libr4d/r4d_rows.cpp` | `plugin/qwen4/libr4d_qwen4/r4d_qwen4_rows.cpp` | generated by `make_rows.py` (below) |
| `libr4d/r4d_selftest.cpp` | `libr4d/r4d_selftest.cpp` | the fork's one-line change, in place (below) |
| `configs/qwen4_35b_a3b_*.yaml` | none shipped; the test machine's own profiles (`qwen4-35b-*-{ctl,q4p}`, not in the source or the package) | not taken: the plugin's output differs from libr4d's ("Measured on Windows") |

`merge_upstream.py` holds this map (`OVERRIDES`, `IN_PLACE`).

## What the fork changes, and what Brilliance takes

- **`r4d_hc_bf16.hip`, Forms G/S/B3 on bf16 mixers.** An `F8` template parameter on the
  `hc_read_g_down`, `hc_read_s_down` and `hc_up_w` bodies lets the fused forms read bf16 mixers.
  - The fused read now runs when `(f8 || (RADIANCE_HC_BF16_G on && down/up 16-byte aligned)) && hc == 4 &&
    (n == 2560 || (Form G on && n == 2048))`.
  - Forms G and S also need `!f8 && rows > 1` for the bf16 case. The tiled threshold is unchanged
    (fused up to 8 rows, decode form from 9).
  - `RADIANCE_HC_BF16_G=0` turns the bf16 path off. The default is on.
  - It runs only for bf16 mixers. E4M3 mixers take the old path unchanged.
- **`r4d_hc_bf16.hip`, `hc_lds_barrier`:** `s_wait_dscnt 0` before `s_barrier` on gfx12 (below, "The
  gfx12 barrier fix").
- **`r4d_gemm_i8a8.hip`, the int8 GEMMs:**
  - `gemm_i8a8_nt_m16` gains a KW=8 one-tile form when M <= 16, N <= 2048 and the group count is 8 or more.
  - `gemm_i8a8_multi` takes M up to 64 (1 to 4 tiles), with KW=8 when M <= 16, blocks <= 128 and groups
    >= 8. The rows file opens it: `cGemmNtQMultiI8` M <= 16 becomes M <= 64.
  - A K-split over 8 waves sums in another order, so its bits can differ from libr4d's KW=4 forms. The
    named `r4d_selftest` cases check it against the reference.
  - The kpar kernels' chained wait changes from `r4d_chain_wait_vec` to `r4d_chain_wait` (inert here).
- **`r4d_common.h`:** `lds_barrier` gains the gfx12 `s_wait_dscnt 0`, and its host pass uses
  `__syncthreads`. Only the plugin's two units compile against it.
- **`r4d_emit.h`:** `__builtin_clear_padding` on kernel arguments. It matters only to PassTape record
  compares, which Windows does not run. Taken for fidelity.
- **`r4d_chain.h`:** `r4d_chain_flush_scalar` (`s_dcache_inv`) in the chained wait. Inert here.
- **`r4d_selftest.cpp`:** `hc_bf16_wread_and_chain` accepts a fused output of 2 or 3 dimensions, as long
  as both fused outputs agree. Without it the selftest reports a false `fused-nd` failure against the
  plugin. Test only, taken in place as its own commit.

## Files Brilliance changed, and why

- **The LLP64 sweep** (both `.hip` files): `long` is 32 bits on Windows, so the fork's `long` offsets and
  strides become `long long` (`win/tools/llp64_sweep.py`; `win/PLUGINS.md` section 7). The sweep was
  applied to the fork's base and new sides before the three-way merge, which left two conflicts:
  - `r4d_gemm_i8a8.hip`: Brilliance's `gemm_i8_kpar_kernel` uses its chained body
    (`gemm_i8_kpar_body<KW, SB, NT, CH>`), which issues the weight's first unit before the acquire. Kept.
  - `r4d_chain.h`: both sides added the same `#if !defined(__HIP__)` block. Brilliance's closing comment
    (`#endif  /* __HIP__ */`) kept.
- **`libr4d_qwen4/CMakeLists.txt`** is Brilliance's, modelled on `plugin/ernie55`'s. The fork has no plugin
  of its own.
  - It overlays `plugin/qwen4/libr4d` on Brilliance's `libr4d`.
  - It builds the two units and the declaration files: the rows file, the layouts, shapes, fuse and host
    SIMD tables.
  - Its targets come from `rad_plugin_gpu_targets` with gfx12 only.
- **`libr4d_qwen4/r4d_qwen4_rows.cpp`** is generated by `make_rows.py` from Brilliance's own
  `libr4d/r4d_rows.cpp`, so it carries Brilliance's rows and their LLP64 sweep.
  - A row is kept only when every launcher it names (other than the weight layout hooks) is defined in
    the two units: 23 rows kept, 417 blanked, line numbers kept.
  - The fork's one row edit is applied: `cGemmNtQMultiI8` M <= 64.
  - The plugin's description is renamed to `libr4d_qwen4`.
  - `rad_plugin_open` does not call `r4d_ar_env_read`, since libr4d reads the collectives' switches.
  - `host_init_for` returns no host init, and `rad_kernel_collective` answers 0.
  - `r4d_rad_gemm_nt_multi` answers `RAD_E_UNSUPPORTED`, as its bf16 GEMM unit is not built here.
  - `make_rows.py --check` fails when main's `r4d_rows.cpp` has moved on without the rows file being
    regenerated.
- **The fork's `kChained` additions** (h128 decode, mxfp4a8 gemv, `rmsnorm_quant_fp8`) name rows this
  library does not carry and change nothing on Windows. They are not applied.

## The gfx12 barrier fix (a list, not applied to shared code)

The fork adds `s_wait_dscnt 0` before `s_barrier` in six places. On gfx12 the LDS counter is `dscnt`, and
a barrier does not wait for outstanding LDS operations by itself. Only the two inside this plugin are
taken (`r4d_common.h`'s `lds_barrier` and `hc_bf16`'s `hc_lds_barrier`, plugin build only). The rest stay
as Brilliance has them, pending a decision on shared code:

| Place | File | Who it would change |
|---|---|---|
| `lds_barrier` | `libr4d/r4d_common.h` | every libr4d kernel using it |
| `r4d_ar_seq_take`, `r4d_lds_barrier` | `libr4d/r4d_ar_seq.h` | all-reduce kernels of every TP model |
| the post barrier | `libr4d/r4d_ar_mhc_pcn.hip` | DeepSeek-V4.1 and ERNIE 4-rank `ar_mhc_post` |
| `hc_lds_barrier` | `libr4d/r4d_hc_bf16.hip` | every hyper-connection model |
| `lds_barrier` | `libgeneric/gen_attn_res.hip` | attention-residual models |

## Measured on Windows (2026-12-13)

Runs on the test machine at -20% / -50 mV / 2518 MHz, greedy, draft depth fixed at 7, a golden set of 9 prompts (each run
twice). "ctl" names the same `kernels:` list as "q4p" without `libr4d_qwen4`, so the pair differs only in the
plugin.

- **The plugin's output is not libr4d's.** davetha IQ4R-V4-DFlash2, one card (bus 3) and two (buses 3+9):
  stock and ctl agree on 18 of 18 runs (tokens, logprobs, text); q4p agrees with neither on any run, while
  repeating itself exactly. The first divergence comes between token 1 and token 148. The text stays coherent
  and its answers correct; the wording changes.
- **What moved:** the selection tables differ only in which library serves a row of the same name:
  `gemm_nt_q` (42 questions at one card, 36 at two), `gemm_nt_q_multi` (2), and `hc_enter`, `hc_read`,
  `hc_write`, `hc_write_read` (1-2 each). With E4M3 mixers the hc rows take the `f8` branch, which the fork
  leaves as it was, so the int8 GEMMs are the likely source: the fork says its KW=8 K-split "sums in another
  order", and with per-group scales the partial sums are floating point.
- **Draft acceptance** (DFlash2): one card 0.3011 (stock, ctl) and 0.2958 (q4p); two cards 0.2873 and 0.2816.
- **On bf16 mixers** (keptn's ktq m464-dflash2, one card, bus 6, against `experimental/qwen4-35b-1card-ktq-m464.yaml`):
  the same picture, 0 of 18 identical, first divergence between token 6 and token 84, coherent text; draft
  acceptance 0.2803 -> 0.3056. Here the bf16 Forms G/S/B3 can run (`hc_read` moves to the plugin).
- **The kernels against the reference:** `r4d_selftest` needs a whole libr4d (its pin hooks and companion rows
  such as `quant_act_i8g`), so it cannot load the delta library. A test-only build of the fork's whole libr4d
  (Brilliance's libr4d with this folder's five files and the row edit, never shipped) passes every named case
  that has a smoke case, with the same checks as stock: `hc_write`, `hc_project`, `hc_read` (bf16, E4M3),
  `hc_write_read` (bf16), `gemm_i8a8_nt_m16`, `_tiled`, `_row`, `_rb8_tiled`, `_rb32_tiled`, `gemm_iq8r_nt_m16`,
  `_tiled`. Its i8a8h cases at M 1 and 16, N 256, K 1024 meet the KW=8 condition (M <= 16, N <= 2048, 8 groups).
  The other 11 rows, `gemm_i8a8_multi_m16` (the M <= 64 widening) among them, have no smoke case.
- **So no shipped profile names the plugin.** The q4p profiles would ship only on a bit-identical greedy
  compare (the port's acceptance rule); `libr4d_qwen4.dll` is built and packaged, and loads only for a
  profile that names it.
- **The barrier fix:** ROCm 10.2's clang already puts `s_wait_dscnt 0x0` before every `s_barrier_signal` that
  follows LDS traffic. Scanned over every gfx1201 code object: libr4d 58,831 barriers, libgeneric 3,771 and
  libr4d_qwen4 5,168, with no LDS write outstanding at any barrier on any path. The fork's asm doubles the
  wait in 50 places in the plugin and changes nothing else. The six places listed above need no change on
  this compiler.

## Not ported

- **`r4d_ar_seq.h`, `r4d_ar_mhc_pcn.hip`** (the barrier fix, the 4-rank `ar_mhc_post_wide` up to M 64,
  `RADIANCE_AR_MHC_TAIL_MIN_M`, the tail block cap by WGP): collectives stay in libr4d. These change
  DeepSeek-V4.1's and ERNIE's default 4-rank paths. Qwen4 never calls `ar_mhc_post`.
- **`r4d_gemm_mxfp4a8_gemv.hip`, `r4d_hca.hip`, `r4d_ernie_dsa.hip`:** chain forms and padding fields only,
  for models other than Qwen4. `plugin/ernie55` carries its own `r4d_hca.hip` and `r4d_ernie_dsa.hip`.
- **libgeneric** (`gen_model_bf16.hip`, `gen_encoder_bf16.hip`, `gen_chain.h`, `gen_common.h`,
  `gen_rows.cpp`): chained forms and kernel-argument padding, inert on Windows. `gen_model_bf16.hip`
  would also conflict five times with Brilliance's own chained `embed_lookup_q` (M <= 1024 for the n-gram
  heads) and the Windows `hipMemcpy2DAsync` fallback in `cast`.
- **`gen_attn_res.hip`** (the barrier fix): on the list above.
- **`gen_mhc.hip`** (`InX.chunks` int to long): GLM-5.3 and DeepSeek-V4.1 mHC; it does not change bits, as
  the products stay far below 2^31.
- **`core/device/aql_blit.hip`, `core/device/chain_kernel.h`:** the AQL backend (Linux). Windows' backend is
  hipnative.
- **`tests/CMakeLists.txt`** (`-ffp-contract=off` on two ABI tests) and **`tests/mem_test.cpp`** (a
  low-RAM CI fallback): CI hygiene for the fork's 16 GiB runners.
- **`.github/workflows/*`, `scripts/ci/*`:** the fork's Linux CI (radmath, radisa).
- **`README.md`:** the fork's own.

## The fork's configs and claims

The fork's three configs name `kernels: libr4d,libavx,libgeneric,spechub` (it changes libr4d in place).
- TP1 comes with bf16 KV, plus an int8-KV variant. TP2 adds `ngram-placement: ram` and `tp-wire: exact`.
- All three set `max-model-len 32768`, `max-num-seqs 1`, `draft-verify: traversal`, `draft-depth: adaptive`,
  `draft-depth-stop 0.55`, `draft-hybrid on`, `weight-prefetch off` and `prefill-span 4`.
- Brilliance ships no profile naming `libr4d_qwen4` ("Measured on Windows"). The test machine's own profiles
  (`qwen4-35b-*-q4p`, not in the source or the package) name `kernels: libr4d_qwen4,libr4d,...`.

**Claims from the fork's README, not measured by Brilliance:**
- TP1 deterministic decode median 170.68 -> 244.10 tok/s (int8 KV);
- TP2 production median 212.81 -> 308.82 tok/s;
- draft acceptance 0.232 -> 0.378;
- the bf16 forms 0-ULP against the reference, 23 of 23 Z3 proofs.

The README also lists avx_ngram, a batched asynchronous KV checkpoint copy, a per-device AQL `host_epoch`
and coalesced PassTape replay. **None of these is in `bcb16740`.**

## Taking a newer fork commit

```
git -C <fork clone> fetch origin
python plugin/qwen4/merge_upstream.py --fork <fork clone> --new <commit>          # dry run: a report
python plugin/qwen4/merge_upstream.py --fork <fork clone> --new <commit> --write  # merge in place
```

The script three-way merges each mapped file the fork changed since the base, with the LLP64 sweep applied
to both fork sides first. It leaves conflicts marked `<<<<<<< brilliance` and lists two kinds of file to
check by hand:
- files the fork changed that this port does not map, to take as an override, a new mapped file, or
  leave out;
- a change to the fork's `libr4d/r4d_rows.cpp`, which `make_rows.py`'s `FORK_EDITS` must carry.

Afterwards, or when a shared input changes:
1. Review the changes for Qwen4, including any change to the stock peer of an override. Update this
   record, `merge_upstream.py` and `overlay.tsv` together when the mapping changes. Run
   `python plugin/qwen4/make_rows.py` after a row or generator change. Configure runs `--check`,
   never regenerates sources. Check edited C++ with `cxx-check.ps1`.
2. Record reviewed inputs in [the pairs ledger](../../win/upstream/upstream-pairs.tsv). Each row holds
   the reviewed **blob** IDs on both sides: `git rev-parse <pin>:<path>` (`-` if the pin lacks the
   file) and `git rev-parse :<path>` for the staged file. Review the named counterpart even on a clean
   merge, regenerate the affected rows and run the rule's tests first; never regenerate the ledger
   blindly. Stage the changes and run `python -I win/tools/upstream_inventory.py --index`. Builds also
   check the actual bytes without Git.
3. Rebuild against the matching Brilliance SDK, including for standalone builds. Check the compiler's
   `ninja -t deps` for **all** Qwen4 objects against the map, including the host SIMD levels. Add any
   new transitive dependencies before accepting the change. The target's `overlay-toolchain.txt` records
   CMake, Python, compiler versions, global flags and targets; use `compile_commands.json` for each unit.
4. Run `upstream_inventory_test`, `shipped_plugins_test`, package and SDK checks. Compare named Qwen4
   kernel selections and greedy output to the **same variant's** frozen result, and run stock separately.
   The private variant already disagrees with stock. It is not a parity oracle or selected by any
   packaged profile. The stock selftest entry points are not exported by this delta DLL.

## Licence

Apache-2.0, as Radiance (the fork's `LICENSE`). The fork's `NOTICE` is Radiance 2.9.0's, unchanged, and
Brilliance's `NOTICE` already carries it. Brilliance's `NOTICE` also credits Code000-211's RadianceQwen4.
