# Brilliance's plugin projects

How Brilliance keeps the plugin projects it takes from other repositories, how the engine finds and
chooses plugins, and how to update a project from its upstream. Section 6 is the short guide for users;
the package carries it as SUPPORT.md's "Plugins" section.

## Provider ownership

Full and Server ship the same engine, inference providers, profiles and model downloads.
Server retains the shared Python runtime and plugin selection helpers. Desktop integrations,
model conversion tools and recipes, and advanced validators are Full-only. Either edition serves
the resulting supported `.rad` files.

A model has one inference provider. Radiance Core owns the native readers and Windows runtime,
including GLM, SpecHub and Relic. A supported GGUF converted to a native `.rad` layout
uses Radiance Core. KTQ owns KTQ, HEPH and legacy EXL3. Keep upstream IDs stable across layout changes.
The manifest maps these providers to components and pins their engine compatibility. Only the
external updater replaces the complete installation. Updates, repair and rollback stay within
the installed edition. The [December 27 portable upgrade](SERVER.md#update) targets Full only.

The model catalog records the provider, required and optional extensions, and experimental modes
per profile. Sandbox members retain their individual assignments. Mesh and TP4-Lab are alternate
NemoChonk graphs. NemoSand depends on KTQ and NemoChonk. OpenCast and Looper are opt-in features.
PP2xTP2 is an execution mode. Companion tools and Desktop integrations stay outside inference.

### Provider builds and compatibility

Run `win/build.ps1 -Flavor hip -Provider ktq -StageDir <empty-directory>` from the
repository root to inspect KTQ. Use `-Provider engine` with a separate empty destination
for Radiance Core. The corresponding build targets are `brl-ktq` and `brl-engine`.
Host builds omit device kernels. Package a complete GPU build with `win/package.ps1`.
Choose `-Edition Full` (default) or `-Edition Server` for one ZIP, or `-Edition Both` for the pair.

The stock home is `share/radiance`. KTQ adds `share/radiance-ktq` ahead of stock.
Explicit home lists remain authoritative. Older combined layouts remain readable.
Sandbox uses one shared registry for KTQ and stock models.

Component schema 2 records provider versions separately from the app date. Radiance
2.14.0 (ABI 54, Brilliance plugin ABI 2) and KTQ 2.14.0-r0.7.17 form the reviewed set.
Review pins and file ownership in `win/engine/components.py`.
Run `python -I -B win/tools/update_policy.py --write` to refresh the updater's embedded
copy. Packaging checks both copies so repair can work with a damaged Python runtime.
Adjacent app builds may use this set.
Every dependency still pins the exact packaged build. A candidate cannot declare
its own compatibility. The replacement and interruption exercises in
`tests/components_test.py` use temporary synthetic files only.

### Admission and retirement

Prefer a native implementation or a narrow upstream fix. Add a provider only for a missing format
or capability shared across models or essential to an important use case. Name its maintainer,
interface, version, dependencies and retirement conditions. Require an isolated build, ownership
audit, compatibility checks, functional tests and regressions. A performance-only fork needs a
repeatable gain of at least 10% on a supported workload or a material capacity gain, with no
unexplained correctness changes or material losses elsewhere. Record shared changes in the
project's port map. Compare with the pinned upstream again at each upgrade.

Before replacing a shipped path, verify real generation, tool arguments, vision where supported,
memory, throughput and one-process-per-card behavior. Include long prompt processing for prefill
optimizations. Keep explicit presets working until their replacement passes. A matching
architecture name or successful registration alone is insufficient.

The Windows package uses `win/cmake/package.tsv` to assign files to
plugin families. KTQ ships as a matched set. OpenCast and Looper have
their own plugin homes. Looper's shadow architecture must match its base
architecture. The Qwen4 and ERNIE 5.5 kernel overlays depend on the
corresponding engine build. The package audit checks those boundaries.
Use the complete Brilliance update to change versions. Replacing individual
DLLs can break the dependencies recorded in `MANIFEST.json`.

**Brilliance lists these plugin projects:**

| # | Project | Upstream | What Brilliance has | In the source |
|---|---|---|---|---|
| 1 | radiance-ktq (keptn42) | https://git.stilldeadco.de/ktquant/radiance-ktq | KTQI and HEPH, the Hy4.1 Flash KTQ and NemoChonk architectures and RDNA4 companions, and the `qwen4_ktq` and `bailing_ktq` architecture plugins | `plugin/ktq` |
| 2 | RadianceErnie55 (Code000) | https://github.com/Code000-211/RadianceErnie55 | ERNIE-5.5's kernel library, `libr4d_ernie55`, in a plugin home of its own | `plugin/ernie55` |
| 3 | Radiance-Looper (adamczhang) | https://github.com/adamczhang/Radiance-Looper | Preview on RDNA4 | `plugin/looper` |
| 4 | PP2xTP2 (hugypufy) | https://codeberg.org/hugypufy/radiance, branch `pp2xtp2` | the experimental two-stage pipeline, in the engine at upstream's paths | `plugin/pp2xtp2` (the record) |
| 5 | GPU-RAID0 (adamczhang) | https://github.com/adamczhang/GPU-RAID0 | nothing shipped: a record of the project | `plugin/gpu-raid0` (the record) |
| 6 | RadianceQwen4 (Code000) | https://github.com/Code000-211/RadianceQwen4 | its Qwen4-35B-A3B hyper-connection and int8 GEMM units as the kernel library `libr4d_qwen4`, in a plugin home of its own | `plugin/qwen4` |
| 7 | RadianceOpenCast (Code000) | https://github.com/Code000-211/RadianceOpenCast | OpenCast 7.0.0, opt-in GPU steering | `plugin/opencast` |
| 8 | NemoChonk Nano (hazyumps) | https://codeberg.org/hazyumps/radiance/src/branch/mistrallarge5 | `mistrallarge5` architecture and `nano_r4d` device rows for [experimental text inference](../docs/NEMOCHONK.md) | `plugin/nemochonk` |
| 9 | RadianceDeepSeek41 (Pearcenator) | https://github.com/Pearcenator/RadianceDeepSeek41 | Experimental RDNA4 prefill for DeepSeek 1214 DSpark | [Port map](../plugin/pearcenator/UPSTREAM.md) |
| 10 | DeepSeek Computer Use | https://api-docs.deepseek.com/guides/computer_use/ | Retired Desktop integration | [MCP contract](../plugin/deepseek-computer-use/UPSTREAM.md) |
| 11 | nemotronnano (freqmodn) | https://huggingface.co/freqmodn/Cascade-3-30B-A3B-rad-iq4r-v4 | `nemotronnano` architecture for freqmodn's Nemotron Cascade 3 container, on one card | [Port map](../plugin/nemotronnano/UPSTREAM.md) |
| 12 | RadianceTP4-Lab (Pearcenator) | https://github.com/Pearcenator/RadianceTP4-Lab | Experimental `mistrallarge5` architecture for the NemoChonk Flash 422B IQ3R-S container on four cards, in a plugin home of its own | [Port map](../plugin/tp4lab/UPSTREAM.md) |
| 13 | NemoSand (RNA4219) | https://github.com/RNA4219/NemoSand | `nemosand` architecture and `sand_mem` kernels for NemoSand Nano on two or four cards, under MITNC-1.0 | [Port map](../plugin/nemosand/UPSTREAM.md) |
| 14 | radiance-mesh (constantix) | https://github.com/constantix/radiance-mesh | Experimental `mistrallarge5` architecture and `libr4d_mesh` kernels for NemoChonk Flash 422B on four cards, expert widths per layer included, in a plugin home of its own | [Port map](../plugin/radiance-mesh/UPSTREAM.md) |

Everything else Brilliance took from forks and pull requests (Hy4-Flash, DeepSeek-V4.1, GLM, SpecHub and
upstream fixes) is part of the base engine and tracks upstream Radiance (section 3).

## 1. How Radiance finds plugins

- **Plugin homes.** The engine reads a radiance-home path: `RADIANCE_HOME` or `--radiance-home`, several
  homes separated by `;` on Windows (`core/build/startup.cpp`, `rad_home_dirs`). Each home may have
  `kernels\`, `architectures\` and `quantizers\`. The package's own home is `share\radiance`.
- **Shadowing.** A plugin file name an earlier home already supplied is shadowed: the earlier one is
  loaded and the later one is not (`core/plugin/loader.cpp`, `load_dirs`; the log line "plugin X is
  shadowed by Y, which comes first on the search path"). The name compared is the file's stem without
  `lib` and `.dll`.
- **Kernel ranking.** `--kernels`, `RADIANCE_KERNELS` or a profile's `server.kernels:` line ranks the
  kernel libraries; a library on the path that the list doesn't name is left out (logged). With no list,
  libraries load in file-name order, and the first one with a row for an op serves it.
- **Architecture choice.** An architecture plugin is chosen by its claim, `(arch_id, quant)`. A claim with
  `RAD_ARCH_CLAIM_NO_IMPORTS` serves only containers already written for it.
- **ABI.** Radiance ABI 54 is the source baseline (`RAD_ABI_VERSION` in `abi/rad_abi.h`). Windows
  requires Brilliance SDK ABI 2 as well (`BRL_PLUGIN_ABI_VERSION` in `abi/brl_plugin_sdk.h`):
  `brl_plugin_sdk_v1` identifies the SDK and checks three extended record sizes before the full
  layout fingerprint and metadata. Even a change in padding can change the fingerprint without
  changing a record's size. `RAD_PLUGIN_ABI_LAYOUT_EXPORT` supplies both exports in C and C++.
- **One set a process.** The plugin set loads once, before the first engine starts, and every model in
  the process shares it.
- **Windows.** A plugin is a `.dll` that imports the host ABI from `brilliance_host.dll`, bound to the
  running executable by a delay-load hook (`win/cmake/rad_delayload_hook.cpp`). A Linux `.so` never loads.
- **Collectives live in libr4d.** After the plugin set loads, core binds the collective hooks once from
  it (`win/device/transport.cpp`): the all-reduce gates, the host mailbox, its fault records and
  diagnostics come from the loaded `libr4d.dll`, the host abort from `libref.dll`. A plugin's all-reduce
  rows therefore stay out of its Windows build, and libr4d serves the collectives for every model.

**Separate plugin homes.** A patch can shadow a stock DLL or add a kernel library.
`serve.ps1` puts the selected patch's `share\radiance-<id>` home first. Its selection
applies to a single GPU-backed model and comes from an explicit choice, a profile
directive, a profile kernel list or automatic matching, in that order. See
[Local model loading](SUPPORT.md#plugins) for examples.

## 2. The plugin projects

### 2.1 radiance-ktq (keptn42)

- **What it is.** An out-of-tree plugin pack for stock Radiance on gfx1201: KTQ (Knapsack Trellis Quant,
  the successor of EXL3-V3) kernels, a quantiser importer, architecture plugins, and "delta" kernel
  libraries that add only ops stock libr4d lacks. Apache-2.0, plus exllamav3's MIT for the trellis decode.
- **Upstream's layout:** `plugins/<name>/` for each plugin; `common/ktqimport/` (wire format and C99
  reference decoder), `common/ktq_arch/` (shared architecture blocks), `common/tests/`,
  `common/r4d_chain.h`; a root `CMakeLists.txt`; `radiance-target.json` (the Radiance version and ABI).
  Upstream's releases are Linux builds, so Brilliance builds from source.
- **Brilliance's layout:** `plugin/ktq/` follows the upstream layout with the Windows HEPH name. It includes `plugins/ktqi/`,
  `plugins/qwen4_ktq/`, `plugins/bailing_ktq/`, `plugins/nemochonk_ktq/`, `plugins/libr4d_nemochonk/`,
  `plugins/libr4d_heph/`, `common/heph/`, `plugins/libr4d_bailing/`, `plugins/museglimmer_ktq/`, `plugins/libr4d_museglimmer/`, `common/ktqimport/`,
  `common/ktq_arch/`, `common/tests/`, `common/r4d/` and `common/r4d_chain.h`. Brilliance's `plugin/ktq/CMakeLists.txt` stands in for
  upstream's root `CMakeLists.txt`. The Windows bundle includes `share\radiance-ktq\kernels\ktqi.dll`,
  `libr4d_heph.dll`, `libr4d_nemochonk.dll`, `libr4d_bailing.dll` and `libr4d_museglimmer.dll`, `architectures\qwen4_ktq.dll`, `bailing_ktq.dll`,
  `nemochonk_ktq.dll` and `museglimmer_ktq.dll`.
- **Taken and not taken.** `ktqi`, `qwen4_ktq`, `bailing_ktq`, `nemochonk_ktq`, `libr4d_nemochonk`,
  `libr4d_bailing`, `museglimmer_ktq` and `libr4d_museglimmer` are taken, every one from
  `ktq-2.14.0-r0.7.17`. The bundle includes the `nemotron35_embed_ktq` and `gemma4_ktq` readers for Nemotron 3.5 Embed and Bolt E4B. The same tag includes HEPH. Windows retains the
  `libr4d_heph` name for profile compatibility. Put it first for M382. Keep the Hy4.1 Flash
  KTQ architecture and `libr4d_hy4flash` alongside these plugins. Each delta library loads with its model
  (`win/engine/model_plugins.py`, `KTQ_DELTAS`, and the profiles that list their kernels).
  Automatic selection puts the model's delta first, then `nano_r4d` for NemoChonk,
  then `ktqi` and the stock kernels. An explicit kernel list keeps its order.
  Use standalone profiles for NemoChonk Nano KTQ, NemoSand Nano and Muse Glimmer KTQ.
  Sandbox shares one kernel list across models and cannot load their opt-in libraries.
  `libr4d_qwen4moe` and `libr4d_qwen4_prefill` are not taken: they serve only a separate profile.
  Upstream's other architecture plugins, its quantiser and its other delta kernel libraries are not
  taken; `plugin/ktq/UPSTREAM.md` records what was left out and why. keptn's own PP2xTP2 relay left
  upstream's main at r0.7.0, and is gone from `plugin/ktq` too.
- **Shared code, with reasons:**
  - `plugin/ktq/sdk.cmake` pins the four public header inputs compiled into Core and the graph
    consumed by the NemoSand generator. Review changes against both consumers before repinning.
  - `arch/common/rad_block_moe_q.h` serves KTQ routed experts in Brilliance's own architectures. It
    includes `plugin/ktq/common/ktqimport/include/ktqi_moe_abi.h` and
    `plugin/ktq/common/ktq_arch/ktqi_moe_bank.h`. Reason: the in-tree `arch/hyv4flash` serves keptn's
    Hy4-flash EXL3 containers itself. The native architecture also handles Hy4.1 INT4.
  - For Dyluhn's Hy4.1 Flash KTQ M350, `plugins/hyv4flash_ktq` has a distinct name and
    claims only the KTQ variant. The engine recognizes its packed first Engram table
    when source quantization is absent. `ktqi` reads the packed tables on the host,
    `plugins/libr4d_hy4flash` supplies the extra GPU kernels and the architecture
    drives DFly2.1. See the [source and integration notes](../plugin/ktq/UPSTREAM.md).

### 2.2 RadianceErnie55 (Code000)

- **What it is.** A fork of the whole engine, branched from Radiance 2.9.0's tree (ABI 50), with Code000's
  ERNIE-5.5 work and Pearcenator's pull requests: fused HCA and DSA kernels, WMMA prefill forms, a faster
  router, the coupled DSpark walk, a pipelined prefill, a per-layer scratch arena and
  `--draft-expert-placement vram`. Its one plugin is the kernel library `libr4d_ernie55`, which the fork
  builds from its own copy of libr4d with a row table of its own.
- **The base** (`plugin/ernie55/UPSTREAM.md`, "Upstream"): the fork's `main` at `872fcbaf` with the heads of
  pull requests #8, #10, #11 and #13 merged in that order. That merge is not a commit on GitHub; the file
  says how to recreate it. Pull requests #7, #9 and #12 are not taken.
- **Brilliance's layout** (`plugin/ernie55/`, the fork's own layout):
  - `libr4d/`: the ten fork files that differ from Brilliance's libr4d, as overrides (the HCA, DSA, MLA
    and DSpark-walk kernels, the latent attention WMMA header and the int8 GEMM);
  - `libr4d_ernie55/CMakeLists.txt`: at configure time it copies Brilliance's `libr4d/` into the build
    folder and lays `plugin/ernie55/libr4d/` over it, so every unit and include resolves as in the fork's
    single folder; it builds 23 of the fork's 33 units, leaving out the all-reduce and gather units;
  - `libr4d_ernie55/r4d_ernie55_rows.cpp`: the fork's row table with its 41 all-reduce rows blanked (line
    numbers kept);
  - `UPSTREAM.md`, with the file map and every change and its reason, and `merge_upstream.py`, which
    three-way merges a newer fork commit (section 7).
  - Brilliance's own `libr4d/` is unchanged by the port. The architecture (`arch/ernie55`) and the other
    shared files the fork changed stay at the fork's paths, each a three-way merge listed in the file map.
- **What ships:** the library builds into `<build>/radiance_home_ernie55` and ships as
  `share\radiance-ernie55\kernels\libr4d_ernie55.dll`, a plugin home of its own (the Looper's pattern,
  section 1). The ERNIE-5.5 profiles name it first (`kernels: libr4d_ernie55,libr4d`; the u21 profile adds
  `spechub`). The launcher also selects this home for an ERNIE patch chosen by the user
  or detected from a compatible container. Stock `libr4d.dll` serves the collectives.
  Different plugin sets require separate server processes.
- **Deviations from the fork, with reasons:**
  - the all-reduce units and rows are left out of `libr4d_ernie55` (section 1, collectives);
  - the fork's wire-changing all-reduce codecs are not ported: they write peers directly and bypass
    Brilliance's acknowledged resend exchange over the host mailbox;
  - the next-layer expert prefetch stream is not ported: Windows' HIP backend has no stream for it;
  - the pipelined prefill (`RADIANCE_ERNIE_PIPE=1`) and the WMMA form of `mla_project`
    (`RADIANCE_MLA_PROJECT_WMMA=1`) are opt-ins, since they change bits;
  - the fork's speed edits to shared libr4d kernels are not taken, so other models' kernels stay as they
    were;
  - a fix of Brilliance's own keeps a multi-pass MoE layer's input live under the per-layer arena.
  The full list is in `UPSTREAM.md` and in `win/SUPPORT.md`, "ERNIE-5.5: the RadianceErnie55 port".

### 2.3 Radiance-Looper (adamczhang)

[Radiance Looper](../docs/LOOP.md) installs its own `qwen4exp_fp8.dll` and `loopk.dll` under
`share/radiance-looper`. The launcher searches that folder first only for profiles with Looper
options. Select a Flash-Next Looper preset for two or four cards, or the single-card
[HC-Cascade preset](../docs/HC-CASCADE.md) for Qwen4. Each needs its own adapter. The standard
profiles keep their usual plugin selection.

### 2.4 PP2xTP2 (hugypufy)

- **What it is.** A two-stage pipeline: two TP2 processes on two card pairs, one copy of the weights,
  rows handed forward through shared memory, tokens back, and a proxy in front. It is an engine fork, not
  a plugin: it changes the engine, the scheduler and the device layer, which no Radiance plugin type can
  carry.
- **In Brilliance.** The code stays at hugypufy's own paths in core and arch, and every block of it in a
  shared file carries a `PP2XTP2` comment tag (`git grep -n PP2XTP2 -- core arch abi win/device`).
  `plugin/pp2xtp2/UPSTREAM.md` holds the base commit, the three-way merge list and the Windows changes.
  The launcher and proxy ship as `tools\serve-pipe.ps1` and `tools\pipe_proxy.py`.
- keptn42's radiance-ktq carried a pipeline relay of its own until r0.7.0, which archived it to a branch;
  `plugin/ktq` no longer has it.

### 2.5 GPU-RAID0 (adamczhang)

- **What it is.** A Python router that serves a single-card (TP1) Radiance model as side-by-side replicas
  behind one OpenAI-compatible API. Its README calls it "an out-of-tree companion to Radiance, not a
  Radiance engine plugin". Apache-2.0. Its CLI is Linux-only (systemd user services, `/sys/class/kfd`).
- **In Brilliance:** nothing is vendored, built, packaged or launched. `plugin/gpu-raid0/UPSTREAM.md`
  records the project; the folder has no `CMakeLists.txt`, so CMake and `tests/oot_plugins.sh` don't see
  it. The only other mention is `docs/HC-CASCADE.md`, where the Looper's benchmark used GPU-RAID0
  replicas on Linux.

### 2.6 RadianceQwen4 (Code000)

- **What it is.** A fork of the whole engine at Radiance 2.9.0 (ABI 50) with updates through `7ccd5c4f` for
  Qwen4-35B-A3B on R9700s: the hyper-connection read's fused Forms G, S and B3 on bf16 mixers, KW=8 int8
  GEMM forms and a several-weight int8 GEMM up to M 64, chained launches for the DFlash2 drafter, a gfx12
  barrier fix and R9700 configs. The fork changes libr4d in place; it has no plugin of its own.
- **What runs on Windows** (`plugin/qwen4/UPSTREAM.md`, "Read this first"):
  - the bf16 forms run only on containers with bf16 mixers. The fork's own DFlash2 container
    (davetha's IQ4R-V4-DFlash2) has E4M3 mixers, which took Forms G, S and B3 already;
  - the int8 GEMM forms reach that container's drafter, whose linears are int8;
  - none of the chained forms runs, because Windows never chains launches.
- **Brilliance's layout** (`plugin/qwen4/`, as a delta library on the ERNIE pattern):
  - `libr4d/`: the fork's five changed libr4d files (`r4d_hc_bf16.hip`, `r4d_gemm_i8a8.hip`,
    `r4d_common.h`, `r4d_emit.h`, `r4d_chain.h`), each merged onto Brilliance's with the LLP64 sweep;
  - `libr4d_qwen4/CMakeLists.txt`: the overlay build of section 2.2, compiling only the two units (and
    main's unchanged `r4d_keyed.hip`, which the int8 split finisher needs);
  - `libr4d_qwen4/r4d_qwen4_rows.cpp`: written by `make_rows.py` from Brilliance's own `r4d_rows.cpp`. It
    keeps the 23 rows the two units launch, each the same name, op and priority as libr4d's, with the
    fork's one row edit;
  - `UPSTREAM.md` and `merge_upstream.py`.
  - Brilliance's own `libr4d/` is unchanged. The fork's one-line `r4d_selftest.cpp` change is taken in place
    (test only).
- **What ships:** `share\radiance-qwen4\kernels\libr4d_qwen4.dll`. Brilliance puts
  this library first only when explicitly selected by a profile or user. Stock `libr4d` serves collectives.
  The library can change greedy text on both IQ4R-V4-DFlash2 layouts. Compare the fixed
  CTL and Q4P variants in separate processes.
- **Not taken:** the fork's all-reduce changes (collectives stay in libr4d), its libgeneric chained forms,
  the AQL backend and its CI. The gfx12 barrier fix is taken only inside the plugin; the other places it
  touches are listed in `UPSTREAM.md` for a decision on shared code.

### 2.7 RadianceOpenCast (Code000)

OpenCast 7.0.0 supplies opt-in CAST routing, steering, token-gate and PID kernels.
A bundle can now use a token gate at an earlier layer to inform the router's decision.
No packaged profile enables OpenCast. Use a separate GPU server with a model that
schedules CAST, such as Qwen4-35B-A3B, and a trusted `.ocast` v1 or v2 bundle for that model.
For a CAST v3 GGUF/JSON pair, use the bundle tool's `from-gguf` command to create the
`.ocast` file first. Brilliance does not supply trained bundles.

1. From the unpacked package, set the bundle path, verify it and emit a shim (Python 3.10 or
   newer, standard library only). The shim writer needs F32 for tensors copied to GGUF.

   ```powershell
   $env:OPENCAST_BUNDLE = 'C:\vectors\model.ocast'
   $cli = '.\share\radiance-opencast\python\ocast_cli.py'
   python $cli verify $env:OPENCAST_BUNDLE
   python $cli emit-shim $env:OPENCAST_BUNDLE -o C:\vectors\model.shim.gguf
   ```

2. In a copy of the model's profile, put `opencast` first in `server.kernels`, keeping the
   other libraries (for example `kernels: opencast,libr4d,libavx,libgeneric,libref,spechub`). Under
   the model, set `control-vector: on` and `control-vector-file: C:/vectors/model.shim.gguf`.
   Keep `model.shim.json` beside the GGUF. Recreate both from the same bundle after changes.
3. Start that profile with `serve.ps1` from the same shell. It adds `share\radiance-opencast`
   to the search path. The engine uses the shim to schedule the ops. The DLL reads the full
   bundle. Check the log for `opencast: loaded bundle` and `opencast: uploaded .ocast to GPU`.
   Loading the DLL alone does not prove the model selected its kernels.

`OPENCAST_PROFILE` optionally names a profile in the bundle. Selection happens when the plugin
opens. Restart to change profiles or bundles. Use one matching model per process.
Keep this custom profile outside the Sandbox and omit model patch selectors.

Windows includes the bundle tool and host and HIP kernels. Protocol v4 Tap and
`.ocrv` router packs are unsupported. The upstream TTC gateway and proxy depend
on POSIX sockets and are excluded. See [port details](../plugin/opencast/UPSTREAM.md).

### 2.8 NemoChonk Nano (hazyumps)

The `mistrallarge5` architecture and `nano_r4d` kernel DLLs share the normal plugin
home. The architecture uses the shared RDNA4 library for standard rows. Its own
kernels handle gated DeltaProduct, sparse attention, wide residuals and clamped
squared ReLU. [Plugin provenance](../plugin/nemochonk/UPSTREAM.md) covers the
shared converter, tokenizer, reference and AVX changes.

### 2.9 RadianceDeepSeek41 (Pearcenator)

The standard 1214 V2 preset uses native prefill. Select `-Plugin pearcenator` to compare.
The tuned and legacy Pearcenator prefill profiles put `pearce_r4d` before `libr4d`
and keep the bound Windows DSpark supervisor. The [port map](../plugin/pearcenator/UPSTREAM.md)
lists the optimized operations and the shared fallback code.

### 2.10 DeepSeek Computer Use

The Goose integration was retired. Desktop uses µPi for local chat and read-only
workspace access. The [former MCP contract](../plugin/deepseek-computer-use/UPSTREAM.md) remains for reference.

### 2.11 nemotronnano (freqmodn)

The `nemotronnano` architecture DLL is in the normal plugin home and uses the stock kernels. It
loads only for a container that names it. Other Cascade 3 containers use the base engine's
`nemotronh`. [Port map](../plugin/nemotronnano/UPSTREAM.md).

### 2.12 RadianceTP4-Lab (Pearcenator)

The `tp4lab` plugin is the NemoChonk architecture (section 2.8) plus the parts of Pearcenator's fork
that the Flash 422B IQ3R-S container needs. Its `mistrallarge5` DLL has a separate home,
`share\radiance-tp4lab`, and loads only for a profile that names it or with `-Plugin tp4lab`. It uses
the stock kernels. [Port map](../plugin/tp4lab/UPSTREAM.md) and [status](../plugin/tp4lab/STATUS.md).

### 2.13 NemoSand (RNA4219)

The `nemosand` architecture and `sand_mem` kernel DLLs share the normal plugin home and serve
[NemoSand Nano](SUPPORT.md#nemosand-nano-h385-q8_0). The architecture is built from the KTQ NemoChonk
sources (section 2.1), so update the two together. The [MITNC-1.0 notice and
exclusion](licenses/NemoSand.LICENSE) apply to it. [Port map](../plugin/nemosand/UPSTREAM.md).

### 2.14 radiance-mesh (constantix)

The `mesh` plugin is a second NemoChonk Flash 422B architecture with its own kernel library, for
containers whose expert width varies by layer. Its `mistrallarge5` and `libr4d_mesh` DLLs have a separate
home, `share\radiance-mesh`, and load only for a profile that names it or with `-Plugin mesh`. Flash and Nano DFlash2 presets use this path. [Port map](../plugin/radiance-mesh/UPSTREAM.md) and
[status](../plugin/radiance-mesh/STATUS.md).

## 3. Base engine, not plugins

These came from forks or upstream pull requests and now track upstream Radiance:

- **Hy4-Flash.** First ported from Code000's RadianceHy4Flash; upstream Radiance took Hy4-Flash in-tree at
  v2.7.0 (`arch/hyv4flash`, libr4d), and Brilliance follows upstream's. It serves keptn's Hy4-flash EXL3
  containers through the KTQ expert path (section 2.1).
- **DeepSeek-V4.1.** Upstream's own `arch/deepseek41`.
- **GLM and SpecHub** (`plugin/glm`, `plugin/spechub`) are upstream Radiance's own in-tree plugins and
  stay at upstream's paths, beside the external plugin folders.
- **Upstream pull requests** that later landed in upstream tags are upstream's own files now.
- **Brilliance's own work in shared code:** libr4d's host-mailbox collectives (the acknowledged resend
  exchange, mailboxes for one process a card, fault records), process per card (`core/ppc/`,
  `core/engine_ppc.cpp`), the n-gram prefetch (`libavx/avx_ngram_pf.h`) and Mistral Medium 3.5
  (`arch/mistral3`).

## 4. The folder layout

One folder per plugin project under `plugin/`, each keeping the upstream's internal names and layout, each
with an `UPSTREAM.md`:

```
plugin/
  glm/            upstream Radiance's own
  spechub/        upstream Radiance's own
  ktq/            radiance-ktq, keptn42's layout
    CMakeLists.txt  stands in for keptn42's root CMakeLists.txt
    UPSTREAM.md
    LICENSE  NOTICE  LICENSES/
    plugins/ktqi/  plugins/qwen4_ktq/  plugins/bailing_ktq/
    common/ktqimport/  common/ktq_arch/  common/tests/
  ernie55/        RadianceErnie55's kernel library
    UPSTREAM.md  merge_upstream.py
    libr4d/          the ten fork files that differ from libr4d (overrides)
    libr4d_ernie55/  CMakeLists.txt (the overlay build)  r4d_ernie55_rows.cpp
  looper/         Radiance-Looper's plugin home
    CMakeLists.txt
    UPSTREAM.md
    loopk/
  pp2xtp2/        PP2xTP2: the record and merge list; the code is in core and arch, tagged PP2XTP2
    UPSTREAM.md
  gpu-raid0/      GPU-RAID0: the record only
    UPSTREAM.md
  qwen4/          RadianceQwen4's libr4d units as the kernel library libr4d_qwen4
    UPSTREAM.md  merge_upstream.py  make_rows.py
    libr4d/          the five fork files that differ from libr4d (overrides)
    libr4d_qwen4/    CMakeLists.txt (the overlay build)  r4d_qwen4_rows.cpp (generated)
  opencast/       RadianceOpenCast kernels and bundle tool
    CMakeLists.txt  UPSTREAM.md  src/  python/  tests/
```

## 5. Rules for a new port

1. **One folder per plugin project:** `plugin/<project>/`, named for the project. Inside, the upstream's
   own paths and file names, unchanged.
2. **Plugin names are the upstream's.** The DLL stem decides shadowing and the `kernels:` list, so never
   rename one. A plugin whose name matches a stock plugin shadows it: ship it only in a home of its own
   (`share\radiance-<project>`), as the Looper does.
3. **`UPSTREAM.md` in every project folder:**
   - the URL, branch or tag, the full base commit, and its Radiance version and ABI;
   - the file map (upstream path -> path here);
   - files taken unchanged;
   - files Brilliance changed, one line each with the reason;
   - files not taken, and why;
   - the three-way merge list (every shared file the port touched);
   - the licence files kept (LICENSE, NOTICE, third-party texts).
4. **Own copies of shared files the fork changed.** Keep the fork's copy inside the plugin folder at its
   path and list it in `UPSTREAM.md`; don't edit the shared one to match. When a shared file must change
   (a hook, an additive export), keep it additive, guard it so the stock build compiles to the old text
   (the Looper's `RAD_LOOP` pattern), tag each hunk with the project's comment tag, and add a test that
   proves the stock build unchanged.
5. **Collectives stay in libr4d** (section 1). Peer-to-peer-only and AQL-chained paths are noted as inert
   on Windows.
6. **ABI.** Build against this tree's `abi/`: `RAD_ABI_VERSION` in `abi/rad_abi.h` and
   `BRL_PLUGIN_ABI_VERSION` in `abi/brl_plugin_sdk.h` (the current numbers in this guide are checked
   against those headers by `docs_check_known_issues_test`). A fork on another ABI is adapted with
   additive host functions (`abi/rad_reasoning_rows.h` is the pattern), never by changing the layout
   table. `abi_layout_test`, the loader's version check and the plugin's own claim tests must pass.
7. **Both RDNA4 chips.** Build device code for gfx1201 and gfx1200 (`rad_plugin_gpu_targets(<VAR>
   "^gfx12")` and `rad_add_plugin(... GPU_TARGETS ...)`, as `plugin/glm` and `plugin/looper/loopk` do).
   Host reference rows use `-ffp-contract=off`.
8. **Windows source fixes** go in `UPSTREAM.md`'s changed-file list: `long` to `long long` where Windows'
   LLP64 model needs it (`win/tools/llp64_sweep.py`), POSIX shims, enum narrowing.
9. **Packaging and checks.** The plugin lands in `share\radiance\<kind>\` or in its own home;
   `win/package.ps1` copies a separate home and `serve.ps1` knows when to put it first; device kernel
   libraries are audited by `win/tools/package_audit.py`; `tests/oot_plugins.sh` builds each CMake
   plugin out of tree; `shipped_plugins_test` covers it; `NOTICE` and `win/licenses/` carry its credits
   and licences.

## 6. Swapping plugins, for users

- **Plugins are chosen when the server starts.** To use a different plugin, stop the server and start it
  again. Nothing is swapped while it runs.
- **A plugin must match your Brilliance.** Use the DLLs shipped with your engine and device code for
  your card (gfx1201 or gfx1200). Do not mix packages: old engines with new DLLs are unsupported.
  A refusal names the DLL. `lacks brl_plugin_sdk_v1` means an older or non-Brilliance build, even
  at Radiance ABI 54. Wrong epoch, record size or layout means incompatible headers or build settings.
  Remove the named DLL or rebuild it; a bad earlier home shadows later copies, with no fallback.
  Restart the process after correcting the first such home in the `;`-separated search path.
- **Rebuilding.** Install your engine build with `cmake --install build-win/hip --prefix C:/brl-sdk`
  into an empty prefix. Configure the plugin in a fresh directory with `-DSDK_PREFIX=C:/brl-sdk`
  and the [SDK checks](../docs/PLUGIN.md#13-building-installing-and-the-search-path), then build
  and install it into the intended home. For an existing upstream build pass `-Dradiance_DIR=`
  with the directory containing that prefix's `radiance-config.cmake`. Never reuse old objects.
- **One set of plugins per server.** Every model a server process loads uses the same plugins. Two models
  that need different builds of the same plugin need two servers. ERNIE-5.5, RadianceQwen4 and OpenCast
  profiles run as separate servers and are left out of the Sandbox.
- **Where Brilliance looks.** It searches the plugin homes in `RADIANCE_HOME`, separated by `;`, in order.
  The package's own home is `share\radiance`. When two homes have a plugin with the same file name, the
  first one wins and the other is skipped (the log says which). `serve.ps1` selects the extra homes
  for ERNIE-5.5, RadianceQwen4 and OpenCast.
- **Which kernel libraries are used.** A profile's `server.kernels:` line lists them in order (for example
  `kernels: libr4d,libref`). The launcher can override that list for a selected patch.
  Without an effective list the engine loads all available libraries in file-name order.
- **Checking what loaded.** Set `server.log: debug` in the profile (or start `radiance.exe` with `-v`).
  The log then has one line per plugin: `plugin <n>: <name> <version> (<path>) -- <kernels> kernels,
  <schemas> schemas, ..., <target>`. At the normal level it also says which plugins were shadowed, which
  declined this machine and which the `kernels:` list left out.

### Register a developer patch

Install only trusted Windows DLLs built for the current Brilliance SDK and GPU target. A patch is native code with the same access as the server. The launcher looks for a descriptor inside each separately installed `share/radiance-<id>` home. It never imports code from a model folder. For example, place `brilliance-plugin.json` and `kernels/example_fast.dll` inside `share/radiance-example`.

```json
{"id":"example","label":"Example developer / Qwen4","arch":"qwen4exp","quant":"","model_type":"qwen4_moe","n_layers":40,"n_embd":2048,"kernel":"example_fast"}
```

Use lowercase IDs beginning with a letter and up to 48 letters, digits, underscores or hyphens. The home suffix must equal the ID. Match `arch` and `quant` exactly. Optional `model_type`, `n_layers` and `n_embd` narrow that match. Supply a `kernel` DLL stem, an `architecture` DLL stem, or both. An architecture replacement goes under `architectures` with the same DLL stem as the implementation it shadows. Two different stems claiming the same architecture and quantization are rejected by the engine. Keep each patch in its own home with only the DLLs it requires.

The Windows launcher and Desktop resolve these descriptors. The underlying `radiance.exe` reads a configuration and the resolved plugin homes. A direct engine invocation must provide the configuration and plugin search order itself. CPU, service and multi-model launches retain their existing configuration paths.

## 7. Updating a plugin from upstream

Each plugin project is updated from its own upstream, alongside an upstream Radiance update:

1. **Survey.** Fetch the upstream read-only. Note the new tag or head, its Radiance version and ABI
   (`radiance-target.json` for radiance-ktq), and diff it against `UPSTREAM.md`'s base commit, limited to
   the paths in the file map. List new and removed plugins.
2. **ABI check.** Even at ABI 54, check the source contracts and rebuild with the Windows SDK.
   On another ABI, plan the additive adaptation first
   (section 5, rule 6).
3. **Take the files.** For each file taken unchanged, copy the upstream's new bytes over ours. For each
   file Brilliance changed, three-way merge with the old upstream file as the base:

   ```sh
   git merge-file ours.cpp base.cpp theirs.cpp
   ```

   For C++ that needed the LLP64 fixes, run `win/tools/llp64_sweep.py` over the old and new upstream
   files first, so the merge sees only real changes. For a project mirrored one to one (`plugin/ktq`'s
   `plugins` and `common`), `git diff old..new -- plugins common` applied with
   `git apply --directory=plugin/ktq -3` does the same. `plugin/ernie55/merge_upstream.py` does it for
   RadianceErnie55, and `plugin/qwen4/merge_upstream.py` for RadianceQwen4.
4. **Shared files** on the merge list (hooks, core, arch): merge as an upstream Radiance merge would,
   keeping the project's comment tags.
5. **Update `UPSTREAM.md`:** the base commit, the map, the changed-file list and the merge list.
6. **Build and test:** the plugin's own tests, `oot_plugins`, `shipped_plugins_test`, the stock-unchanged
   tests (`loop_*` for the Looper), and a device-code comparison for the libraries that should not have
   changed (`win/tools/devcode_compare.py`).
7. **Check on the cards:** load each profile the project serves and send a short prompt.
