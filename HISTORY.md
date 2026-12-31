# Brilliance release history

[Back to Brilliance](README.md)

## What's new in 2026.12.31

Built-in profiles now use your model folder for local models and companion
files. Desktop also distinguishes missing Looper files from a later load
failure. Thanks to the [reporter of #72](https://github.com/adamczhang/Brilliance/issues/72).
The browser dashboard requires a session key. Desktop can recover from a failed
close and keeps the selected Server's settings separate from its own preferences.

The Windows launcher verifies the engine, service and diagnostics DLLs beside it.
Keep these files together when installing Full or Server. Windows source builds
also recognize the RX 7650 GRE. Thanks to [satorill](https://github.com/adamczhang/Brilliance/pull/73)
for the card detection and setup guidance.

Full no longer includes the `rad-drafter` conversion utility. Mistral Medium 3.5
profiles can still fetch a ready-made EAGLE companion or use a model that
already contains the draft weights.

## What's new in 2026.12.30

**Radiance 2.14.0 and New Baseline Project Structure**

- [Full and Server](README.md#choose-an-edition) share the same inference engine.
  Choose Full for Desktop, BetterBench and model conversion. Server runs the API
  without Desktop. Both use the bundled Python for management commands.
- [Desktop](README.md#first-chat-in-desktop) opens on Models. Chat and Agent use µPi.
  Agent can read supported files in a folder you choose. Keep your old installation
  for Goose conversations. Back up user files and older versions before
  [moving from Brilliance 2](win/TROUBLESHOOTING.md#move-from-the-december-27-portable-release).
  Activating the migration bootstrap removes older rollback history.
- [Desktop chat](win/DASHBOARD.md#chat) asks before a change of mode or working
  folder starts a new conversation. Browse for a local engine in Settings and
  choose **Select installation** to save it. Only **Clear selection** removes it.
- Desktop separates [expert offloading and dynamic expert caching](win/DASHBOARD.md#expert-offloading-and-dynamic-expert-caching).
  If Windows cannot pin enough memory, try [Stream from RAM](win/SUPPORT.md#optional-expert-streaming).
  Extra transfers can slow replies. Automatic selection keeps the original profiles.
  [Check per-card placement and transfers](win/SUPPORT.md#check-which-tiers-ran) after a request.
- [Windows GPU memory](win/SUPPORT.md#windows-device-memory) for inference work
  is now reserved before the large weight and cache pools. William (win-host)
  isolated a slowdown on a display-connected GPU and contributed the original
  Apache-2.0 patch. A new warning flags possible use of shared memory.
- [RX 7800 XT](win/SUPPORT.md#windows-and-gpu-requirements) owners can try an
  experimental single-card source build. Thanks to [jazzatar](https://github.com/adamczhang/Brilliance/pull/69)
  for the setup changes, hardware testing and the optional two-request
  [Qwen4 preset](win/SUPPORT.md#qwen4-with-a-15-gib-gpu-budget). The Windows ZIPs still target RDNA4.
- [Radiance 2.14.0](win/SUPPORT.md#plugins) can load a local
  [Qwen2.5-0.5B-Instruct BF16 folder](win/SUPPORT.md#local-dense-qwen2-checkpoints).
  KTQ r0.7.17 reads [Muse Glimmer M595 v2.3](win/SUPPORT.md#muse-glimmer-15-30b-ktquant-v23-m595).
  The GGUF Coder profile has been removed.
- [Muse Glimmer 1.5 QAD IQ4R-V4](win/SUPPORT.md#muse-glimmer-15-30b-qad-iq4r-v4)
  runs through standard Radiance. Meta trained the INT4 model with quantization-aware
  distillation and supplied the assistant. magiccodingman converted both to `.rad`.
  On one R9700, Full and Server answered a 4,799-token prompt, reused 4,096 tokens
  on the repeat and identified two PNG colors. Full context and long sessions remain untested.
- [OpenCast 7.0.0](REFERENCE.md#radianceopencast) adds an optional early probe for
  custom GPU profiles using a matching `.ocast` bundle and shim. Windows omits the
  Protocol v4 tap.
- [Qwen4 startup](win/SUPPORT.md#qwen4-startup-and-the-first-reply) can warm the
  disk lookup table before the first reply. [DeepSeek 1214 V2](win/SUPPORT.md#v2-on-four-cards)
  uses native prefill on the standard four-card V2 profile.
- [Large model downloads](README.md#fetching-with-the-launcher) handle progress
  estimates beyond the old 32-bit limit. [Streaming tool calls](win/SUPPORT.md#tool-calls-and-reasoning-limits)
  keep required arguments together.
- Full drops three developer utilities and their replay data. **Help → Tools by task** in Desktop
  shows how to check a GPU, inspect or convert a model, measure speed, diagnose a stall
  and [prepare a local report](REFERENCE.md#managepy-support-for-diagnostic-reports)
  for review before sharing.

## Release history

These records describe older builds. Their download names, commands, model choices
and measurements belong to the versions shown. Use [Installation](README.md#installation)
for the two editions.

<details>
<summary>December 27 and earlier releases</summary>

## What's new in 2026.12.27

**DeepSeek and Glimmer Maintenance Patch**

- **[Muse Glimmer 1.5](REFERENCE.md#mixed-kv-precision-on-muse-glimmer)** can keep
  recent tokens in BF16 while global attention and DFlash2 stay at INT8.
  Select **Advanced → BF16 sliding-window KV** on an eligible INT8 profile.
  This costs more VRAM and pinned RAM. The default is unchanged.
- **[DeepSeek 1214 V2](win/SUPPORT.md#deepseek-v41-flash-1214-iqr-v4-u2fast)**
  has two optional four-card profiles for concurrent text. Choose `-equal`
  for similar or unknown PCIe links. Choose `-uneven` when the first and
  last GPUs have slower links than the middle pair. For pictures or a
  single chat, keep the standard V2 profile.
- **[Expert placement](win/SUPPORT.md#windows-memory-budget)** can now move frequently used experts
  into VRAM on more profiles. Explicit fixed placement still takes priority.
- **Hy4.1 Flash** processes long prompts faster on the recommended two-card KTQ
  and four-card IQR profiles. Both retain their existing input support.
- **Serving fixes** cover Glimmer's two-card output scoring, NemoChonk Nano's
  draft limits and router prefetch, and incomplete tool responses.
- **Recommended models** now lists 27 active profiles. The previous DeepSeek
  TP2, Hy4.0, Ling Sante, ChatY2K and GLM 5.3 choices remain available in
  [the support guide](win/SUPPORT.md).

**[Download 2026.12.27](https://github.com/adamczhang/Brilliance/releases/tag/v2026.12.27)**
(`Brilliance-2026.12.27-<sha>-win64.zip`) and [check the SHA-256](README.md#2-get-the-package).

## What's new in 2026.12.25

**Hy4.1 and Significant Backend Fixes**

- **[Hy4.1 Flash](win/SUPPORT.md#hy41-flash-iqr-v4)** supports text, tools, pictures and video.
  We recommend Dyluhn's KTQ M350 (`hy41-ktq-2card`) on two cards and
  Pearcenator's IQR-V4 **V2** (`hy41-iqr-4card`) on four. Both use DFly2.1.
  V2 reuses the V1 filename. [Check the SHA-256](win/SUPPORT.md#hy41-flash-iqr-v4)
  before reusing a local file.
- **[NemoChonk Nano](docs/NEMOCHONK.md#nano-ktq-v1-next-m382)** now uses KTQ V1-Next M382
  as the two-card recommendation (`nemochonk-nano-ktq-next-m382-2card`).
  Choose Daniel's IQ2R-XL with DFlash2 on one card. The package includes HEPH
  for both the two-card and four-card M382 profiles.
- **[DeepSeek 1214 V2](win/SUPPORT.md#deepseek-v41-flash-1214-iqr-v4-u2fast)** on four cards
  now adjusts the number of draft tokens it verifies for sampled requests. Greedy
  requests verify up to three tokens with `deepseek41-4card-pearcenator-v2`.
- **Tool calls** now accept JSON Schema's bare `true` for arguments that can hold any
  JSON value. In a `oneOf` with `true`, the other alternatives exclude matching values.
  Brilliance reports an error if it cannot express that exclusion in the grammar.
- **Long conversations and pictures** benefit from fixes to prefix restoration,
  draft depth and the vision cache. Thanks to [Roberto Franchetti](README.md#contributors)
  for testing [Flash startup and follow-up questions](docs/NEMOCHONK.md#flash-startup-and-picture-follow-ups).
- **Windows memory management** now counts each worker's pinned memory during admission.
  Desktop includes per-card errors when a model fails to start. This build also fixes
  cleanup of failed memory mappings, service settings and multi-card plugin behavior.

**[Download 2026.12.25](https://github.com/adamczhang/Brilliance/releases/tag/v2026.12.25)**
(`Brilliance-2026.12.25-<sha>-win64.zip`) and [check the SHA-256](README.md#2-get-the-package).

## What's new in 2026.12.24

**Radiance 2.13.0 and Memory Management Upgrade**

All built-in profiles now appear together in Models. **Recommended** highlights
the best measured choice for each model and card count. Existing launcher
commands with the old folder prefix still work.

- **Radiance 2.13.0** included KTQ r0.7.12 in that Windows build. Rebuild external
  DLLs with [Brilliance SDK ABI 2 and Radiance ABI 54](docs/PLUGIN.md).
  [Browser WebSocket clients](win/SUPPORT.md#radiance-v2140-on-windows) need an API key
  even when their origin is allowed.
- **Multi-card servers** choose [one process per card](win/SUPPORT.md#one-process-a-card-process-per-card)
  when a single process cannot pin enough host memory. Use `-Advise` to compare the
  memory plans before loading weights. The report checks how much expert data
  would come from the drive or ordinary RAM. [Choose the pools](win/SUPPORT.md#one-process-a-card-process-per-card)
  separately from the process layout.
- **Qwen4 35B IQ4R** with adaptive DFlash2 on two cards now preloads its lookup
  table when RAM allows. Set `ngram-warm: false` for a shorter start.
  The Nano H385 MTP profile now adapts its window up to four drafts.
- **Pictures and video** work on [Hy4.1 Flash IQR-V4, KTQ and INT4](win/SUPPORT.md#hy41-flash-iqr-v4) and Hy4 EXL3. [NemoChonk Nano](docs/NEMOCHONK.md#pictures-on-nano)
  accepts pictures with Pixtral in system RAM or VRAM. The
  [pruned Flash profile](docs/NEMOCHONK.md#pruned-flash-422b-with-pictures) uses four cards.
  Check [which inputs each model accepts](win/SUPPORT.md#choosing-a-model-for-media).
- **[Muse Glimmer 1.5 v2.2 M595](win/SUPPORT.md#muse-glimmer-15-30b-ktquant-v22-m595)** is recommended on one or two 32 GiB cards.
  For [M595 v2.3](win/SUPPORT.md#muse-glimmer-15-30b-ktquant-v23-m595), select the profile ending in `-m595-v23`. Both revisions can stay installed.
  Each revision has one 26.68 GiB file for both card counts, with DFlash2, images and video. One-card profiles keep vision in system RAM.
  [Glimmer screenshot reuse](https://github.com/adamczhang/Brilliance/issues/62) covers partial prefix hits.
  Windows stages large vision matrices on the GPU when the tower lives in RAM. Thanks to **mat82429** for the report.
- **More choices** include [DeepSeek 1214 V2](win/SUPPORT.md#deepseek-v41-flash-1214-iqr-v4-u2fast),
  M555 and [longer chats or four cards for NemoSand Nano](win/SUPPORT.md#nemosand-nano-h385-q8_0).
  Two-card Flash-Next uses adaptive draft depth and two-card Ling Sante uses depth two.
  DeepSeek 1214 V2 and pruned Flash let experts move according to use. Set
  `deterministic: true` for fixed placement. This can change the generated text.
  See [recommended models](README.md#recommended-models) for the profile names and alternatives.

- **Long prompts.** The recommendations show single-request decode speeds after
  5,000 input tokens. The pruned Flash profiles use larger prefill batches and
  can reuse matching text. For the four-card model, start with IQ3R-S.
  DeepSeek 1214 V2 keeps more experts resident by reserving fewer slots for
  swaps. See the [memory and drafting settings](win/SUPPORT.md#deepseek-v41-flash-1214-iqr-v4-u2fast).
- **Desktop and launcher.** Existing profiles keep working after the folder change.
  The launcher explains when a profile needs more available RAM. LoRA metadata
  warnings now show the full path on Windows. The
  [RX 7900 source build](README.md#rx-7900-source-build) includes the build fixes and a
  community DeepSeek-V4-Pro-Qwen3.5-9B profile for the RX 7900 XT.
- **Upgrading.** See the [Windows upgrade guide](win/SUPPORT.md#radiance-v2140-on-windows).

**[Download 2026.12.24](https://github.com/adamczhang/Brilliance/releases/tag/v2026.12.24)**
(`Brilliance-2026.12.24-<sha>-win64.zip`) and [check the SHA-256](README.md#2-get-the-package).

## What's new in 2026.12.22

**Radiance 2.12.0 + NemoSand + Security Update**

- **Radiance 2.12.0.** This build is based on Radiance `v2.12.0`. With several requests at once, admission
  now puts throughput first, and a request that has waited two minutes goes ahead of others of its priority
  (`sched-max-wait-ms`). The next decode step can also be prepared while other requests wait. Prompt copies
  beside a draft head (`draft-hybrid`) are on by default. A custom profile that sets `sched-policy` must drop
  it, and plugin DLLs built for an earlier Brilliance must be rebuilt.
  [Radiance v2.12.0 on Windows](win/SUPPORT.md#radiance-v2120-on-windows)
- **NemoSand Nano** combines the G128 H385 backbone with a Q8_0 Engram table.
  [Join the 25 parts](https://huggingface.co/dad-vibes/NemoSand-Nano-KTQ_H385-Q8_0-Radiance)
  and open the resulting file with `nemosand-nano-2card` on two 32 GB cards.
  The [setup guide](win/SUPPORT.md#nemosand-nano-h385-q8_0) covers memory and MTP3.
  [Separate terms](win/licenses/NemoSand.LICENSE) apply to this component.
- **Desktop** improved first-run model selection, idle behavior and recovery after an
  interrupted update. The model list retries and shows the wait or the error.
- **One card:** Try Nemotron Cascade 3 30B with `nemotron-cascade-3-30b-iq6r-1card`
  for text and tools. The [IQ4R-V4 alternative](win/SUPPORT.md#nemotron-cascade-3-30b)
  uses less VRAM.
- **Two cards:** The rebuilt 55.15 GiB [NemoChonk Nano](docs/NEMOCHONK.md) file keeps its
  original filename. The plugin now reads its int8 draft projections and also accepts
  older BF16 projections. Muse Glimmer 1.5 gains the `muse-glimmer-1.5-30b-ktq-2card-h700`
  preset with radiance-ktq r0.7.4.
- **radiance-ktq r0.7.4.** The bundled KTQ plugins move to keptn42's `ktq-2.12.0-r0.7.4` for
  Radiance 2.12.0. Existing KTQ-v1 and EXL3 files, including Hy4-flash and Ling Sante, load unchanged.
  The `nemochonk-nano-ktq-2card` profiles now use a newer, 50.93 GiB file, which is a
  separate download.
- **Four cards:** A router correction fixes wrong answers from NemoChonk Flash.
  The IQ3R-S profile uses BF16 KV with drafting off.
- **Speed:** Compare [short, 1,000-token and 10,000-token requests](win/PERFORMANCE.md#one--and-two-card-prompt-lengths)
  across 28 profiles, including time to first token.
- **API:** Fleet can count templated chat prompts and tools before loading weights.
  Muse Glimmer keeps tool headers out of streamed text. Expired history and stale
  adapter lists are released.
- **Windows:** Updates and service installation now check download integrity and file
  permissions more strictly. See [access and upgrade notes](win/SUPPORT.md#access-and-upgrade-notes)
  before using a browser client, reverse proxy or Windows service.
- **Fixes:** PowerShell 7 launches clear stale GPU selection variables. Elevated
  servers can reopen their saved prefix caches. Windows `rad-convert` releases
  mapped checkpoint pages as it finishes converting weights.

- **Model fixes** cover BF16 sparse attention, tiled MiniMax H3 images and Muse
  Glimmer tool calls with missing recipients, repeated message markers or
  damaged headers. A declared tool name such as `read` can also be recovered from
  `read.read` when the dotted name is absent from the request's tool list, and the
  server log now shows both names.
- **Thinking off:** The Muse Glimmer 1.5 KTQ and U5 templates always reason. A request that asks
  for no thinking now gets the lowest level, and without tools the answer follows at once.
  [What each request gets](win/SUPPORT.md#muse-glimmer-15-30b-ktq-v1-m500-and-h650-keptns)
- **KV cache hint:** When a model refuses `kv-cache-dtype: fp8`, the message names only the
  cache types its plugin serves.

**[Download 2026.12.22](https://github.com/adamczhang/Brilliance/releases/tag/v2026.12.22)**
(`Brilliance-2026.12.22-<sha>-win64.zip`) and [check the SHA-256](README.md#2-get-the-package).

## What's new in 2026.12.20

**Radiance 2.11.0, Glimmer 1.5, Bug Fixes**

- **Radiance 2.11.0.** This build is based on Radiance `v2.11.0`. The plugin interface moves to
  Radiance ABI 52 (Brilliance SDK ABI 2): rebuild out-of-tree plugin DLLs with this SDK, as ABI 51
  DLLs are refused. Stock Radiance now includes NemoChonk and Relic-Y2K; the bundled Windows NemoChonk
  plugin stays in use. DeepSeek-V4.1 takes upstream's distributed index gather, and the checkpoint
  reader accepts split GGUF files. Upstream's two-frontier expert pool stays off on Windows.
  [Radiance on Windows](win/SUPPORT.md#radiance-v2120-on-windows)
- **Muse Glimmer 1.5 30B** added support for keptn's KTQ-v1 files, each with the BF16 vision tower and
  the DFlash2 drafter. `muse-glimmer-1.5-30b-ktq-1card` serves the m500 file (25.19 GiB) on one 32 GB
  card with int8 KV. `muse-glimmer-1.5-30b-ktq-2card` serves the h650 file (30.82 GiB) on two.
  Text, tools, pictures and video on both, thinking at `high` by default.
  [Muse Glimmer 1.5 KTQ notes](win/SUPPORT.md#muse-glimmer-15-30b-ktq-v1-m500-and-h650-keptns)
- **Two more Muse Glimmer 1.5 Preview profiles.** `muse-glimmer-1.5-30b-2card` serves the IQ8R file on two
  32 GB cards: text, tools, pictures and video. `muse-glimmer-1.5-30b-u5-1card` serves the U5 file on one
  32 GB card: text, tools and pictures, and it always thinks first. Both are supported but not recommended.
  [IQ8R notes](win/SUPPORT.md#muse-glimmer-15-30b-iq8r-with-its-dflash2-drafter)
- **radiance-ktq r0.7.0.** The bundled KTQ plugins move to keptn42's `ktq-2.11.0-r0.7.0`, adding the
  `museglimmer_ktq` architecture plugin and its `libr4d_museglimmer` kernels. The NemoChonk KTQ plugins
  move to the same release, and Ling's KTQ files gain the `libr4d_bailing` router kernel. [Muse Glimmer 1.5 KTQ notes](win/SUPPORT.md#muse-glimmer-15-30b-ktq-v1-m500-and-h650-keptns)
- **OpenCast 6.5.0** returns as an opt-in kernel plugin with its bundle tool, for custom GPU profiles
  with a matching bundle. The TTC gateway is not included on Windows.
  [OpenCast](REFERENCE.md#radianceopencast)
- **Windows runtime fixes** from an independent review: a second Ctrl-C or Ctrl-Break no longer ends a
  draining server ([stopping a server](win/SUPPORT.md#stopping-a-multi-card-server)), process-per-card
  ranks inherit only their standard handles, and a model load under another Windows account reads as busy.
- **Answers keep their last letters with tools on.** A reply that ended in the first letters of Muse's
  tool-call opener lost them ("Light rai").
- **A refused start names other programs' VRAM.** When host admission refuses a start, the message lists
  the other programs holding VRAM on each serving card, as context.
  [Reading a host memory refusal](win/SUPPORT.md#reading-a-host-memory-refusal)
- **Qwen4's QSA attention kernels** launch one-dimensional grids, following upstream's change for the
  same kernels. Output was unchanged in our comparison.
- **DeepSeek and Nano profiles.** The `deepseek41-4card-bakon3` profile runs bakon3's DeepSeek 1214
  container with DSpark on four cards. Nano KTQ profiles select the `libr4d_nemochonk` kernels first.
- **Two-card fused norms stop instead of hanging.** On `qwen27-iq8r-2card`, `qwen36-35b-2card` and the
  Ling EXL3 two-card profiles, a lost host-memory write in the fused norm's exchange now ends the
  server with a fault record and exit status 70, instead of leaving the card waiting.
  [Known issues](win/TROUBLESHOOTING.md#known-issues)
- **Converting NemoChonk Nano yourself:** the package adds `bin\tekken-to-hf.cmd`, which makes the
  `tokenizer.json` a Mistral release lacks. `rad-convert` now warns when `--max-spec 2` is missing,
  since drafting profiles need the MTP head it keeps. An IQ8R Nano file serves on one or two cards;
  convert natively for four.
  [Converting a Nano release yourself](docs/NEMOCHONK.md#converting-a-nano-release-yourself)
- **RX 7900 source build:** a guard for [#44](https://github.com/adamczhang/Brilliance/issues/44)'s
  first-token collapse is in the [source build](README.md#rx-7900-source-build), and the reporter
  [confirmed it on an RX 7900 XT](https://github.com/adamczhang/Brilliance/issues/44#issuecomment-7874807350).

[#37](https://github.com/adamczhang/Brilliance/issues/37) was closed after a run at the reporter's
settings found no fault. See the [known issues](win/TROUBLESHOOTING.md#known-issues).

## What's new in 2026.12.18-r2

**Deepseek 1214, NemoChonk Nano, ChatY2K model optimization and 9060/7900 GPU**

- **NemoChonk Nano** supports text, tools and pictures. Choose `nemochonk-nano-iq2r-xl-df2-1card`
  on one 32 GB card or `nemochonk-nano-ktq-next-m382-2card` on two.
  The [Pixtral encoder](docs/NEMOCHONK.md#pictures-on-nano) stays in system RAM by default.
- **Nano KTQ and Flash** have [profiles](docs/NEMOCHONK.md#profiles).
  For pictures on four 32 GB cards, choose `nemochonk-flash-pruned-4card`.
  It needs gostar77’s pruned IQ3R-S file and 100 GiB of available host RAM.
- **ChatY2K** runs on one 32 GB card. Choose `relic-y2k-20b-iq8r-v4-1card`
  and allow 2,048 output tokens so the model has room to finish reasoning.
  Brilliance selects the `relicy2k` plugin automatically.
- **Windows memory** now accounts for pending allocations across GPU processes
  when sizing checkpoints. Leave the host pool at its default when all routed
  experts fit in VRAM. An explicit pool reserves RAM even if no experts use it.
- **Qwen4 on a Windows desktop** can return expert memory to other apps and
  load the vision tower only when an image needs encoding. You can also set
  `thinking_temperature` separately from the answer temperature.
  [Enable these options](docs/GUIDE-BRILLIANCE.md#sharing-a-windows-desktop-with-qwen4)
- **Desktop** added a review of pending model changes and a way to transfer
  the model selection to BetterBench 26.12.2.2.
- **Looper** returns as a separate preview plugin for Flash-Next and Qwen4.
  Use the [Looper](docs/LOOP.md) and [HC-Cascade](docs/HC-CASCADE.md) profiles.
- **Radeon support** includes RX 9060 preview code in the Windows ZIP.
  The [RX 7900 source build](README.md#rx-7900-source-build) adds experimental attention
  kernels contributed by [a935027590](https://github.com/adamczhang/Brilliance/pull/40).
  Validation of the integrated changes on RX 7900 XT hardware is pending.

For DeepSeek-V4.1-Flash-1214 on four 32 GB cards, the December 18 release recommended **`deepseek41-4card-wave4`**.
That release used five-token DSpark, FP8 KV and a 44 GiB pinned pool. The current profile uses 52 GiB. Start with at least
90 GiB of available system RAM. For prose, choose **`deepseek41-4card-heat36`**
with BF16 KV, drafting off, 42 GiB pinned and 80 GiB available. Both use Pearcenator's expert
recording. The 16 GiB DeepSeek pool profiles have been retired.

In the earlier four-R9700 tests, DSpark reached **51.8 tok/s** on a coding prompt versus 34.4 with
BF16. On a prose prompt, BF16 reached **35.1 tok/s** versus 18.9 with DSpark.
[Workloads, settings and measurements](win/SUPPORT.md#deepseek-v41-flash-1214-iqr-v4-u2fast)

For DeepSeek 1214, Pearcenator's RDNA4 prefill profiles support two or four cards.

Windows now records startup phases in redirected logs and includes the response
ID in checkpoint failure reports. The [known issues](win/TROUBLESHOOTING.md#known-issues)
cover the remaining checkpoint and sustained-load failures.

## What's new in 2026.12.17

**Radiance 2.10.1 and Windows Native Runtime Preview**

**Local files and model patches.** Open a local `.rad` directly from Desktop or with
`serve.ps1 -Model`. Brilliance reads the container to find compatible patches. Keep the
profile default, select a developer, or turn patches off. [Local model guide](win/SUPPORT.md#plugins)

**Brilliance Runtime** is the only runtime on Windows. It powers Desktop, the API server,
the command line and services. The same ZIP contains GPU code for both gfx1201
(Radeon AI PRO R9700) and gfx1200 (Radeon RX 9060 series).

For process-per-card profiles, `radiance.exe` starts as a CPU-only supervisor with one rank
process for each card. Each rank runs the same GPU executable used for single-card and threaded
launches, and the ranks check at start that they opened the same model, plugin and template files.

- **DeepSeek 1214** replaces 1017. Use `deepseek41-2card` or
  `deepseek41-4card-wave4` and switch both the model and chat template to the
  [1214 files](README.md#3-get-a-model). Each profile is configured for one 32K session. Both process-per-card profiles completed text generation on Windows.
- **Upstream updates.** This build uses Radiance 2.10.1, updated KTQ and Qwen4 plugins
  and Brilliance SDK ABI 2 (Radiance ABI 51). Rebuild external plugins with this SDK.
  Radiance Looper is available through opt-in RDNA4 profiles. OpenCast 6.5.0 supports custom GPU profiles.
- **Sharing a GPU.** When other programs use VRAM, eligible one-card profiles with the default
  `placement: auto` get the same memory adjustments as `expert_tiered`. If the engine enables the file
  tier, it tries to keep the initial overflow in RAM while leaving at least 6 GiB free. Later evictions
  can still cause disk reads. Set `expert-ram-mib: 0` to skip the automatic store.
  [16 GB cards](README.md#16-gb-cards)
- **Startup failures.** Only a shortage of GPU memory prompts a suggestion to close GPU apps.
  If a multi-card start runs out of memory while setting up communication, the other cards can
  stop waiting immediately. [Windows memory budget](win/SUPPORT.md#windows-memory-budget)
- **First launch.** If startup stays quiet for 20 seconds after unpacking, Desktop and
  `serve.ps1` explain that Windows Security may still be checking files.
  [Known limits](win/TROUBLESHOOTING.md#known-issues)
- **Qwen Image Edit Plus.** We tested 512 × 512 edits from one or two reference images on two
  and four R9700 cards with the bf16 container. [Settings and limits](win/SUPPORT.md#qwen-image-edit-2511-bf16)
- **Hermes tool calls.** With automatic tool choice, a call already in progress can finish when
  reasoning reaches its limit. The reasoning count excludes the call even if the model omits
  `</think>`. [Tool calls and reasoning](win/SUPPORT.md#tool-calls-and-reasoning-limits)
- **Encoder memory.** With `vision-tower-placement: ram`, models and ranks in the same process
  can share a single pinned copy of identical encoder weights.
  [Memory settings](REFERENCE.md#memory-and-where-weights-live)

## What's new in 2026.12.14

**Brilliance 2026.12.14: Windows Core Restructure + Desktop Polish**

**Four clear parts.** Brilliance's source is now organised as the Windows Desktop App, Plugins,
Windows Core and Radiance Core, and every difference from upstream Radiance is recorded and checked.
Nothing changes in how you install, start or use Brilliance: the same profiles and commands work.
[How it's built](README.md#how-its-built) and [Windows Core](docs/WINDOWS-CORE.md) show which files serve a
request, in order.

**Model downloads.** The download review added size, estimated time and
destination. Built-in downloads use fixed revisions. The two
archived Gemma 4 profiles still load local files, but Desktop no longer offers to download them and
`-Fetch` refuses the archived sources. [Model files](win/SUPPORT.md#find-your-model-file)

**Starting and stopping.** Desktop explains a slow first start and stays in **Stopping** until the
engine exits. Editing the API key reference or toggling **Enable local API** clears an old key error.
If the package, profile or log path contains `!` or `%`, a background start now stops
with instructions to move or rename the folder. [Installation](README.md#installation)

**One Windows memory budget.** The launcher, Fleet, one process per card, `-Advise` and live requests
to pin RAM use the same budget rules. A zero pin limit means no room. Desktop uses the engine's
machine report for fit hints and checks the replacement's estimated RAM before **Switch** stops the
current model. If a check fails, the current model stays available. Plans now also count the pinned
staging a step needs (and a media model's host copies) before the pools are allocated, once per layout
rather than once per card. [Memory checks](REFERENCE.md)

**Loading several models (Fleet).** If the client that asked for a load disconnects or times out,
the load is dropped or stopped at a safe point, unless another request still needs that model. An
explicit unload also cancels a load in progress. A prefetch (`load?wait=0`) no longer pushes out busy
models, and earlier requests get host memory first. A load that can never fit is refused before
other models are unloaded. [Multiple models](docs/MULTIMODEL.md)

**Sharing a card with other programs (issue #28).** On an eligible one-card profile, Brilliance
tries fewer parallel requests, then a shorter context, before it gives up. Qwen4 and Inkling can
also read experts from the model file, which can be much slower. Check Desktop's ready message or
the server log for the limits actually loaded. [16 GB cards](README.md#16-gb-cards)

**Tool search (issue #26).** `/v1/messages` accepts `tool_reference` in a `tool_result`. Mark tools
`defer_loading: true` to keep them out of the prompt and grammar until selected. For large tool lists,
`grammar-mask-limit` sets the mask budget in MiB. [Messages and tool search](win/SUPPORT.md#messages-and-tool-search)

**Tool calls and reasoning limits.** Chat Completions and Messages now accept models whose template
writes Hermes-style calls, `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`. A streamed call
is reported only once it is complete. Reasoning limits (`reasoning.min_tokens`, `max_tokens`,
`thinking_token_budget`) and the reasoning-token count now also work when the model's closing tag,
such as `</think>`, is up to eight tokens long. Before, a request that set a limit on a model whose
closing tag was more than one token got HTTP 400; past eight tokens it still does.
[Tool calls and reasoning](win/SUPPORT.md#tool-calls-and-reasoning-limits)

**Longer ERNIE chats.** `ernie55-4card-iq3rs-ppc-dspark` now takes one request of up to 32,768
tokens, up from 16,384. The single-process variant stays at 16,384. [Profiles](win/SUPPORT.md#models-and-card-counts)

**Plugins and pipelines.** The experimental PP2×TP2 pipeline moves to its Radiance 2.9.0 base and fixes
first-stage calibration. Run it in PowerShell with `tools\serve-pipe.ps1`.
The KTQ plugins include the upstream changes since `ktq-2.9.0-r0.6.10`. RadianceQwen4's
`libr4d_qwen4` is a separate, opt-in kernel library. No packaged profile selects it: its greedy text
can differ from the standard kernels'. [Plugins](win/SUPPORT.md#plugins)

**Radiance Looper (Preview).** Look for `looper` profiles for Flash-Next on two or
four GPUs, or `hc-cascade` for Qwen4 on one GPU. The profiles use a separate RDNA4 plugin and
download the adapter and its JSON file separately from the model. To turn looping off, switch
back to the standard profile. [Looper guide](docs/LOOP.md) · [HC-Cascade guide](docs/HC-CASCADE.md)

**Qwen Image Edit Plus on two cards.** Its tensor-parallel graph used a collective that the
schema check refuses; it now uses the common one. This was checked on the host only: no Edit Plus
model was available to run on cards, and no profile ships for it.

**Plugin authors:** rebuild older DLLs with this engine's Windows SDK, even if they report Radiance
ABI 51. Brilliance now checks **Brilliance SDK ABI 2** as well as Radiance ABI 51 and the layout
fingerprint before reading plugin metadata. A kernel's `scratch` size is now worked out with the same
resolved options its `init` sees, and a negative size refuses the request. The Looper's sources moved
to `plugin/looper/`, and [How it's built](README.md#how-its-built) maps every part to its folder. The bundled
plugins need no setup. [Plugin SDK](docs/PLUGIN.md)

## What's new in 2026.12.13

**Maintenance Update + Version Control** introduced date versions, saved Desktop profile settings,
BetterBench 26.12.1.1 and automatic plugin selection. It corrected display-card VRAM accounting and
16 GB profiles on 32 GB PCs, and fixed short prompts on four cards and Sandbox context for DeepSeek-V4.1.
[Full changes](https://github.com/adamczhang/Brilliance/releases/tag/v2026.12.13)

## What's new in 0.4.6

The previous release, **Brilliance 0.4.6: Plug-In Support + 9060/9070 Call for Testers**, uses Radiance
2.9.0 and ROCm 10.2.0, with the plugin SDK at ABI 50.

- **Plug-in support.** Each plugin project Brilliance takes from another repository is a separate plugin
  in the upstream's own layout: radiance-ktq, RadianceErnie55, the Radiance Looper, PP2xTP2 and GPU-RAID0
  (recorded only). A plugin that replaces stock code ships in its own plugin home, put first only for the
  profiles that ask for it. [Feature parity](README.md#feature-parity)
- **RX 9060 and RX 9070: call for testers.** The RX 9070 series became a **Preview** beside the RX 9060
  series, with `-16g` profiles for 16 GB cards and the validation kit `docs\VALIDATE-RDNA4.md`.
  [16 GB cards](README.md#16-gb-cards) · [Call for testers](https://github.com/adamczhang/Brilliance/discussions/21)
- **ERNIE-5.5-Flash on the RadianceErnie55 port,** with its kernels in their own plugin, and a two-card
  profile for Changlang1's u21 container, `ernie55-u21-2card`.
  [The RadianceErnie55 port](win/SUPPORT.md#ernie-55-the-radianceernie55-port)
- **Desktop** added fit hints, load progress, plain-language load failures and switch checks.
- **Radiance Looper (Preview)** and fixes for packages unzipped from a downloaded ZIP (issue #22),
  `rad-convert` paths and integrated graphics. [Radiance Looper](docs/LOOP.md)

**Download** `Brilliance-0.4.6-<sha>-win64.zip` from the
[v0.4.6 release page](https://github.com/adamczhang/Brilliance/releases/tag/v0.4.6).

## What's new in 0.4.5

The previous release, **Brilliance 0.4.5: RX 9060 / GFX 1200 Preview**, uses Radiance 2.9.0 and
ROCm 10.2.0.

- **RX 9060 / gfx1200 preview, in the same package.** The package carries GPU code for both `gfx1201`
  and `gfx1200`, and the engine loads the code for the card it finds; the R9700's code is unchanged.
  An RX 9060 XT passed the validation kit with the released package
  ([#20](https://github.com/adamczhang/Brilliance/issues/20)). [Support status](win/SUPPORT.md#not-supported-and-refused)
- **Desktop fixes.** Desktop recovers from a WebView2 page or browser failure without touching a
  running model.
- **Speed card.** The recommended-model speeds were measured again with Brilliance 0.4.5 on Radiance
  2.9.0. [Recommended models](README.md#recommended-models)

**Download** `Brilliance-0.4.5-<sha>-win64.zip` from the
[v0.4.5 release page](https://github.com/adamczhang/Brilliance/releases/tag/v0.4.5).

## What's new in 0.4.4

The previous release, **Brilliance 0.4.4: Radiance 2.9 Rebase and Desktop App Preview 3**, uses
Radiance 2.9.0 and ROCm 10.2.0.

- **Radiance 2.9.** Fleet pool spill and load progress, ModernBERT encoders and classifiers, and new
  image and media operators. Windows retains POST `/ping` with model selection, configurable Fleet drain
  on Ctrl-Break, and the Hy4-flash EXL3-V3 graph and its static steering. The plugin SDK uses ABI 50.
  [Windows support matrix](win/SUPPORT.md#radiance-v2120-on-windows)
- **Ideogram 4.6 Dev** generates and edits images on one R9700 with Adam Zhang's calibrated IQ8R-V4
  container (`dad-vibes`). [Ideogram setup and licence](win/SUPPORT.md#ideogram-46-dev-iq8r-v4)
- **Desktop App Preview 3.** Choose scan folders, review model downloads, switch between detected
  models, and estimate GPU memory for supported one-card profiles before loading. [Desktop guide](win/DASHBOARD.md)

**Download** `Brilliance-0.4.4-<sha>-win64.zip` from the
[v0.4.4 release page](https://github.com/adamczhang/Brilliance/releases/tag/v0.4.4).

## What's new in 0.4.3

The previous release, **Brilliance 0.4.3**, uses Radiance 2.8.0 and ROCm 10.2.0.

- **Radiance 2.8.** The Windows build includes upstream cache and checkpoint changes and opt-in UTF-8
  document parts. The PDF reader is unavailable on Windows. A missing device kernel for card-resident
  weights is reported at model load with the affected operation and reason.
- **Hy4 steering.** The m300 and m410 EXL3 profiles support opt-in static Project and Add control vectors.
  See the [Hy4 profile notes](win/SUPPORT.md#hy4-flash-exl3-v3-m300-and-m410).
- **Desktop fixes.** The first window opens at a usable size on high-DPI displays.

**Download** `Brilliance-0.4.3-<sha>-win64.zip` from the
[v0.4.3 release page](https://github.com/adamczhang/Brilliance/releases/tag/v0.4.3).

## Highlights from 0.4.2

The speed figures below were measured before the Radiance 2.8 merge under the [speed-card conditions](README.md#recommended-models).

- **Two ways in.** The Desktop preview supported model loading and BetterBench.
  `Brilliance Server.cmd` launched the API server for clients.
- **One card.** Inkling 2 Mini IQ4R-V4 with DFlash2 joins the recommendations at
  139.7 tok/s for one request and 518.7 total at 8 streams. Its profile leaves hybrid drafting off.
- **Two-card Qwen4.** In 0.4.2, the recommended Qwen4-35B-A3B container on two cards was
  Gostar77's IQ6R with MTP. It measured 228.9 tok/s for one request and 1,373.9 total at 16 streams.
  The original download has since been removed. [Local copies and historical results](win/SUPPORT.md#qwen4-35b-a3b-iq6r-with-mtp-gostar77s)
- **New model previews.** Ornith 1.5 9B and 35B-A3B run on one card, and 122B on four. Nemotron 3.5
  Bolt E4B runs on one card, and 74B-A9B on two. Ling 3.0 Flash Sante EXL3-V3 m300 gives
  169.1 tok/s for one request and 380.7 total at 4 streams on two cards.
  The W4A8 profile gives 202.2 tok/s for one request and 714.9 total at 8 streams on four.
  See the speed-card conditions below.
- **Install and update.** `serve.ps1 -Setup` saves your settings. `serve.ps1 -Update` verifies the new
  package, installs it beside the current version and supports rollback. ERNIE profiles can use the
  chat template beside the model file. [Updating](README.md#updating)
- **Stability and compatibility.** This release brings in fixes from Radiance and its forks for
  request cancellation, cache and paging lifetimes, multimodal inputs and tool-call parsing.
  The source SDK uses ABI 49. Rebuild plugins compiled against Brilliance 0.4.1's ABI 48 SDK.
- **Mistral Medium vision.** Its picture profile uses the Pixtral sidecar and separate EAGLE drafter
  by default. `-Draft off` keeps pictures and disables drafting.
- **Four-card previews.** GPT-OSS 120B IQ4R-V4 serves text, reasoning and Harmony tools. GLM-5.3-Flash
  now recommends the native MTP profile for generation, with a fix for greedy output parity.
  See [Supported models](README.md#supported-models).
- **Experimental pipeline.** Run Flash-Next or Qwen4 IQ8R on four cards as two TP2 stages.
  See the [pipeline setup](win/SUPPORT.md#qwen38-flash-next-iqr-v4-on-pp2tp2).
- **Support reports.** `tools\support-report.ps1 -Prepare` makes a local bundle you can review before
  attaching it to a report. [Support report guide](win/TROUBLESHOOTING.md)

</details>

<details>
<summary>Earlier prompt, placement and Qwen4 comparisons</summary>

### Other profiles

These profiles use the same timing method where a result is available.
Use the original file if you prefer its answers or need a different context size.

| Model | Profile | Cards | Decode tok/s |
|---|---|---:|---:|
| DeepSeek 1214 u2fast, no draft | `deepseek41-4card-pool36` | 4 | 49.16 |
| DeepSeek 1214 u2fast, recorded experts, no draft | `deepseek41-4card-heat36` | 4 | 48.55 |
| DeepSeek 1214 Wave 4 | `deepseek41-4card-wave4` | 4 | 40.20 |
| DeepSeek 1214 u2fast with Pearcenator | `deepseek41-4card-pearcenator` | 4 | 40.19 |
| Hy4 IQR-V4 u4 | `hy4-4card-dfly-u4` | 4 | 142.59 |
| Hy4 EXL3 M300, 4,096-token batches | `hy4-2card-m300` | 2 | 114.63 |
| Qwen4 IQ4R with DFlash2 | `qwen4-35b-2card-df2` | 2 | 260.88 |
| NemoSand Nano H385 Q8_0 | `nemosand-nano-2card` | 2 | Unmeasured |
| NemoChonk Nano IQ2R-XL DFlash2 | `nemochonk-nano-iq2r-xl-df2-2card` | 2 | 151.29 |
| NemoChonk Flash pruned IQ3R GPTQ | `nemochonk-flash-pruned-iq3r-gptq-4card` | 4 | 63.95 |
| NemoChonk Nano IQ8R | `nemochonk-nano-2card` | 2 | 143.26 |
| ERNIE-5.5 Flash U21, single request | `ernie55-u21-2card` | 2 | 10.86 |
| Muse Glimmer 1.5 H650 | `muse-glimmer-1.5-30b-ktq-2card` | 2 | 97.26 |
| Qwen4-35B-A3B IQ4R with MTP | `qwen4-35b-1card-mtp` | 1 | 203.05 |
| Qwen3.8-Flash-Next, 512K context | `flashnext-2card-512k` | 2 | 162.94 |
| Ling 3.0 Flash Sante W4A8, single request | `ling-sante-w4a8-2card` | 2 | 115.81 |
| Ling 3.0 Flash Sante EXL3 M300 | `ling-sante-exl3-m300-4card` | 4 | 134.72 |

**What changed decode speed?** In a fixed-placement comparison with
5,000-token prompts, switching to PPC with the same pools barely changed
decode. PPC made room for a larger pinned pool that roughly doubled it.

| Model | One process, staged from RAM | One process per card, staged from RAM | One process per card, pinned |
|---|---:|---:|---:|
| DeepSeek 1214 V2 | 14.50 | 14.49 | 29.88 |
| NemoChonk Flash pruned IQ3R-S | 28.32 | 28.38 | 56.28 |

Rates are decode tokens/s. Each model produced identical output across the
three placements for each prompt. The smaller pools staged about 15 GiB of
DeepSeek experts or 39 GiB of Flash experts. No routed experts came from disk.

**With the settings used then**, the three-prompt medians were 73.09 tok/s
for DeepSeek V2 and 84.66 for pruned Flash IQ3R-S. DeepSeek verifies three
of five draft tokens for greedy requests. With sampling it verifies one to five
according to draft confidence. Both Flash files use 2,048-token
batches, split each expert across four cards and reuse matching text for drafts.
IQ3R-S finished the first request in 8.21 seconds at 69.70 tok/s. GPTQ reached
63.95 tok/s. Five-pass BetterBench gave 111.7 and 109.7 tok/s respectively.

**Further alternatives.** Speeds below come from earlier tests. See
[win/SUPPORT.md, "Recommended quant"](win/SUPPORT.md#recommended-quant-one-per-model-family).

| Model | Instead of the recommended | Why |
|---|---|---|
| ERNIE-5.5 | MXFP4 file, `ernie55-4card-ppc` | Original MXFP4 experts, DSpark, 61.92 tok/s on the 5K prompt. Allow 91 GiB available RAM |
| ERNIE-5.5 | `ernie55-4card` | MXFP4 in one process, drafting off, 30.73 tok/s on the 5K prompt |
| ERNIE-5.5 | `ernie55-4card-iq3rs-dspark` | The same file in one process, 78.29 tok/s on the 5K prompt |
| GLM-5.3-Flash | `glm53-flash-4card-ppc-decode` | Smaller download than MTP (158.94 vs 162.60 GiB), 31.91 tok/s with the vision tower in RAM |
| GLM-5.3-Flash | `glm53-flash-4card-ppc` | Stages experts during prefill, 30.24 tok/s with the vision tower in RAM |
| GLM-5.3-Flash | `glm53-flash-4card` | One process for the Sandbox, vision on the cards, 10.51 tok/s |
| DeepSeek-V4.1 | `deepseek41-2card-oneproc` | For machines that cannot run one process a card |
| Hy4-flash | IQR-V4 u4, `hy4-4card-dfly-u4` | IQR weights with the vision tower in RAM. Accepts pictures and video |
| Hy4-flash | IQR-V4 u3, `hy4-2card` | Slightly closer to the original model; about 57 tok/s |
| Ling 3.0 Flash Sante | `ling-sante-exl3-m300-4card` (4) | Smaller download for four cards |
| Mistral Medium 3.5 | Q4_K_S with the draft model inside, `mistral-medium-35-4card-q4ks-eagle` | One download, about the same speed on the test machine (28.7 tok/s at one stream, 39.6 total at two on the earlier comparison build) |
| Mistral Medium 3.5 | `mistral-medium-35-4card-vision` | Pictures with EAGLE drafting by default. Use `-Draft off` for plain decoding |
| Qwen4-35B-A3B | `qwen4-35b-1card-df2-fixed` | Greedy answers repeat exactly |
| Qwen3.8-27B | IQ8R-V4, `qwen27-iq8r-1card` | Higher precision, not speed |
| Muse Glimmer 1.5 30B | IQ8R, `muse-glimmer-1.5-30b-2card` (2) | Faster on the speed card: 110.3 tok/s, 360.2 total at eight streams. A 3.2 GiB larger download than h650 |
| Muse Glimmer 1.5 30B | U5, `muse-glimmer-1.5-30b-u5-1card` (1) | Sixteen sessions on one card and more total speed: 72.3 tok/s, 300.7 total at eight streams. Always thinks first |
| Muse Glimmer 1.5 30B | KTQ-v1 h700, `muse-glimmer-1.5-30b-ktq-2card-h700` (2) | keptn's most accurate file for two 32 GB cards, a 1.46 GiB larger download than h650. No speed card yet |
| Nemotron Cascade 3 30B | IQ4R-V4, `nemotron-cascade-3-30b-iq4r-1card` (1) | A 5.71 GiB smaller download than IQ6R, and a peak of 21.74 GiB of VRAM instead of 30.52 GiB. Slower on the speed card: 109.1 tok/s, 305.0 total at four streams |

| Model | 1 x 16 GB | 2 x 16 GB | Profile |
|---|---|---|---|
| MiniCPM5-2B, the first test | Yes, and on 8 GB cards: held to 6.5 GiB it peaked at 5.6 GiB | One card is enough | `minicpm5-2b-1card` |
| Qwen4-35B-A3B, **the recommended model** after the MiniCPM5-2B test | Yes, **tiered**: 7.7 GiB of experts in RAM; peak 13.2 GiB; pins 10.9 GiB of RAM, so a PC with 32 GB or more | One card is enough | `qwen4-35b-1card-16g` |
| Ornith 1.5 35B-A3B | Yes, **tiered**: 8.2 GiB of experts in RAM; peak 13.2 GiB; pins 10.8 GiB of RAM, so a PC with 32 GB or more | One card is enough | `ornith-1.5-35b-1card-16g` |
| Inkling 2 Mini | Yes, **tiered**: 3.2 GiB of experts in RAM; peak 13.1 GiB; pins 8.0 GiB of RAM | One card is enough | `inkling2-mini-iqr-v4-1card-16g` |
| Nemotron 3.5 Bolt E4B | Yes: peak 8.9 GiB; pins 7.7 GiB of RAM (its embeddings and picture tower) | One card is enough | `nemotron-bolt-e4b-i8g-1card-16g` |
| Ornith 1.5 9B | Yes: peak 12.3 GiB; pins 2.8 GiB of RAM | One card is enough | `ornith-1.5-9b-1card-16g` |
| Qwen3.8-27B | No: 17.4 GiB of weights | Not offered: fits on paper (about 8.7 GiB a card), not run | — |
| Relic-Y2K-20B-Chat | No, 18.70 GiB of weights in VRAM | The IQ8R-V4 layout requires one 32 GiB card | — |
| NemoChonk Nano 95B-A7B Preview | No | No 16 GB profile. Use one 32 GiB card for Daniel's IQ2R-XL or two for KTQ V1-Next M382. | — |
| Nemotron 3.5 Bolt 74B-A9B, Ling 3.0 Flash Sante | No | No: 43 GiB and more of weights | — |
| Mistral Medium 3.5, ERNIE-5.5, GLM-5.3, DeepSeek-V4.1, Hy4, Qwen3.8-Flash-Next, Ornith 1.5 122B | No | No: 64 GiB and more of weights | — |

### Qwen4-35B speed comparison

This historical comparison includes Gostar77's IQ6R + MTP, whose original download has since been removed.

All rates are tokens per second. Weighted c1 pools decode tokens over decode time across three story requests. Unweighted c1 averages the three per-request rates. Both omit the first token from each request's decode count. Concurrent rates are totals from the earliest first token to the latest last token. Prefill is the engine's rate for 65,536 raw prompt tokens with no prefix-cache hits.

| Arm | TP | Weighted c1 | Unweighted c1 | 4-way | 8-way | Cold 64K prefill |
|---|---|---:|---:|---:|---:|---:|
| IQ8R + DFlash2 | 2 | 213.6 | 213.6 | 518.7 | 764.8 | 10,281.5 |
| IQ8R + DFlash2 | 4 | 252.3 | 253.1 | 618.9 | 898.1 | 6,911.9 |
| IQ6R + MTP | 2 | 228.9 | 230.1 | 572.8 | 876.6 | 9,976.4 |
| IQ6R + MTP | 4 | 235.1 | 235.5 | 636.8 | 971.3 | 6,716.7 |

Stock Linux reference figures were reported on four R9700s at 210 W and −100 mV, with a Threadripper PRO 3975WX, 256 GB DDR4-3200 and likely full Gen4 x16 links on all cards. TP4 is that host's usual layout. The Windows test machine uses a Ryzen 9 9950X3D, 125.5 GiB usable RAM, R9700s at a 240 W board power limit and −50 mV, and 2518 MHz VRAM. Its TP2 uses two Gen5 x8 links. Its TP4 includes the x4 link on bus 32. The host, interconnect, runtime and workload settings can all affect the comparison.

| Stock Linux reference | Weighted c1 | Unweighted c1 | 4-way | 8-way | 64K prefill |
|---|---:|---:|---:|---:|---:|
| IQ8R + DFlash2 | 475.4 | 490.1 | 904.2 | 1,132.8 | 12,923.5 |
| IQ6R + MTP | 391.3 | 399.9 | 819.6 | 1,135.7 | 12,422.1 |

</details>
