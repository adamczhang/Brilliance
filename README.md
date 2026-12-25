![Brilliance](docs/img/banner.png)

<p align="center">
  <a href="#contributors"><img src="docs/img/contributors.svg" alt="THANK YOU CONTRIBUTORS" width="264" height="36"></a>
  <a href="#radiance-and-plugin-developers"><img src="docs/img/radiance-devs.svg" alt="THANK YOU RADIANCE DEVS" width="268" height="36"></a>
</p>

# Brilliance

A native Windows 11 build of [Radiance](https://codeberg.org/StillDeadcode/radiance), the C++/HIP LLM
inference engine, for AMD Radeon AI PRO R9700 cards (RDNA4, `gfx1201`): no WSL, no Linux, no Docker. It
serves OpenAI-style Chat Completions and Responses and Anthropic-style Messages, so any client that lets you
set its base URL and model name can use it ([Connect a client](#connect-a-client)).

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
- **[Desktop](win/DASHBOARD.md)** runs scheduled recipes, Memory and Tutorial with the
  bundled tools. You no longer need the Goose CLI. Workspace access, tool approvals,
  History and shutdown have also been fixed.
- **Long conversations and pictures** benefit from fixes to prefix restoration,
  draft depth and the vision cache. Thanks to [Roberto Franchetti](#contributors)
  for testing [Flash startup and follow-up questions](docs/NEMOCHONK.md#flash-startup-and-picture-follow-ups).
- **Windows memory management** now counts each worker's pinned memory during admission.
  Desktop includes per-card errors when a model fails to start. This build also fixes
  cleanup of failed memory mappings, service settings and multi-card plugin behavior.

**Download** `Brilliance-2026.12.25-<sha>-win64.zip` and [check the SHA-256](#2-get-the-package).

## What's new in 2026.12.24

**Radiance 2.13.0 and Memory Management Upgrade**

All built-in profiles now appear together in Models. **Recommended** highlights
the best measured choice for each model and card count. Existing launcher
commands with the old folder prefix still work.

- **Radiance 2.13.0** includes KTQ r0.7.8 in this Windows build. Rebuild external
  DLLs with [Brilliance SDK ABI 2 and Radiance ABI 53](docs/PLUGIN.md).
  [Browser WebSocket clients](win/SUPPORT.md#radiance-v2130-on-windows) need an API key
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
  Both profiles use the same 26.68 GiB file with DFlash2, images and video. The one-card profile keeps vision in system RAM.
  [Glimmer screenshot reuse](https://github.com/adamczhang/Brilliance/issues/62) covers partial prefix hits.
  Windows stages large vision matrices on the GPU when the tower lives in RAM. Thanks to **mat82429** for the report.
- **More choices** include [DeepSeek 1214 V2](win/SUPPORT.md#deepseek-v41-flash-1214-iqr-v4-u2fast),
  M555 and [longer chats or four cards for NemoSand Nano](win/SUPPORT.md#nemosand-nano-h385-q8_0).
  Two-card Flash-Next uses adaptive draft depth and two-card Ling Sante uses depth two.
  DeepSeek 1214 V2 and pruned Flash let experts move according to use. Set
  `deterministic: true` for fixed placement. This can change the generated text.
  See [recommended models](#recommended-models) for the profile names and alternatives.

- **Long prompts.** The recommendations show single-request decode speeds after
  5,000 input tokens. The pruned Flash profiles use larger prefill batches and
  can reuse matching text. For the four-card model, start with IQ3R-S.
  DeepSeek 1214 V2 keeps more experts resident by reserving fewer slots for
  swaps. See the [memory and drafting settings](win/SUPPORT.md#deepseek-v41-flash-1214-iqr-v4-u2fast).
- **Desktop and launcher.** Existing profiles keep working after the folder change.
  The launcher explains when a profile needs more available RAM. LoRA metadata
  warnings now show the full path on Windows. The
  [RX 7900 source build](#rx-7900-source-build) includes the build fixes and a
  community DeepSeek-V4-Pro-Qwen3.5-9B profile for the RX 7900 XT.
- **Upgrading.** See the [Windows upgrade guide](win/SUPPORT.md#radiance-v2130-on-windows).
  On RX 9070 XT, avoid `qwen4-35b-1card-16g`. The reported startup crash has
  no verified fix.

**Download** `Brilliance-2026.12.24-<sha>-win64.zip` and [check the SHA-256](#2-get-the-package).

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
- **Desktop** improves first-run model selection, idle behavior and recovery after an
  interrupted update. Local Models and Sandbox show clearer steps for starting a chat.
  On a first start the model list keeps trying and shows the wait or the error.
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
- **Flash-Next conversion:** The [GGUF v0.1.4 packer](docs/GGUF-CODER.md) accepts
  IQ3_XXS, IQ2_XS and Q2_0 inputs. These variants still need real-model verification.
- **Speed:** Compare [short, 1,000-token and 10,000-token requests](win/SUPPORT.md#one--and-two-card-prompt-lengths)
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

**Download** `Brilliance-2026.12.22-<sha>-win64.zip` and check its SHA-256 using the
[installation steps](#2-get-the-package).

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
  [Reading a host memory refusal](win/MEMORY.md#reading-a-host-memory-refusal)
- **Qwen4's QSA attention kernels** launch one-dimensional grids, following upstream's change for the
  same kernels. Output was unchanged in our comparison.
- **More profiles:** [Flash-Next Coder IQ1_M](docs/GGUF-CODER.md) on one card through zzpanic's
  GGUF plugins, and `deepseek41-4card-bakon3` for bakon3's DeepSeek 1214 container with
  DSpark on four cards. The Nano KTQ profiles select the `libr4d_nemochonk` kernels first.
- **Two-card fused norms stop instead of hanging.** On `qwen27-iq8r-2card`, `qwen36-35b-2card` and the
  Ling EXL3 two-card profiles, a lost host-memory write in the fused norm's exchange now ends the
  server with a fault record and exit status 70, instead of leaving the card waiting.
  [Known issues](win/SUPPORT.md#known-issues)
- **Converting NemoChonk Nano yourself:** the package adds `bin\tekken-to-hf.cmd`, which makes the
  `tokenizer.json` a Mistral release lacks. `rad-convert` now warns when `--max-spec 2` is missing,
  since drafting profiles need the MTP head it keeps. An IQ8R Nano file serves on one or two cards;
  convert natively for four.
  [Converting a Nano release yourself](docs/NEMOCHONK.md#converting-a-nano-release-yourself)
- **RX 7900 source build:** a guard for [#44](https://github.com/adamczhang/Brilliance/issues/44)'s
  first-token collapse is in the [source build](#rx-7900-source-build), and the reporter
  [confirmed it on an RX 7900 XT](https://github.com/adamczhang/Brilliance/issues/44#issuecomment-7874807350).

**RX 9070 XT owners** should still avoid `qwen4-35b-1card-16g` while
[#39](https://github.com/adamczhang/Brilliance/issues/39) remains unresolved.
[#37](https://github.com/adamczhang/Brilliance/issues/37) was closed after a run at the reporter's
settings found no fault. See the [known issues](win/SUPPORT.md#known-issues).

## What's new in 2026.12.18-r2

**Manual download.** Get [the r2 Windows ZIP](https://github.com/adamczhang/Brilliance/releases/tag/v2026.12.18-r2) and extract it into a new folder. Copy your own profiles into `user/profiles/`. Keep your existing installation for rollback. The December 17 DeepSeek Hotfix stays on the stable channel. Its updater will skip r2.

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
- **Desktop** starts with your local model files. Review pending changes before
  reloading, copy a selection to BetterBench 26.12.2.2 and opt into release alerts.
  [Desktop guide](win/DASHBOARD.md)
- **Looper** returns as a separate preview plugin for Flash-Next and Qwen4.
  Use the [Looper](docs/LOOP.md) and [HC-Cascade](docs/HC-CASCADE.md) profiles.
- **Radeon support** includes RX 9060 preview code in the Windows ZIP.
  The [RX 7900 source build](#rx-7900-source-build) adds experimental attention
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

Two independent options are available for DeepSeek 1214. In Models, choose Pearcenator's RDNA4 prefill profiles on two or four cards.
In an Agent chat, open **Extensions** to connect
[DeepSeek Computer Use](docs/DEEPSEEK-COMPUTER-USE.md) for that chat.
It requires DeepSeek Harness and can share approved windows with your model provider.

**RX 9070 XT owners** should avoid loading Qwen4 with `qwen4-35b-1card-16g`
while we investigate [a Windows blue screen during startup](https://github.com/adamczhang/Brilliance/issues/39)
reported on 2026.12.17. The crash remains unresolved.

Windows now records startup phases in redirected logs and includes the response
ID in checkpoint failure reports. The [known issues](win/SUPPORT.md#known-issues)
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
  [1214 files](#3-get-a-model). Each profile is configured for one 32K session. Both process-per-card profiles completed text generation on Windows.
- **Upstream updates.** This build uses Radiance 2.10.1, updated KTQ and Qwen4 plugins
  and Brilliance SDK ABI 2 (Radiance ABI 51). Rebuild external plugins with this SDK.
  Radiance Looper is available through opt-in RDNA4 profiles. OpenCast 6.5.0 supports custom GPU profiles.
- **Sharing a GPU.** When other programs use VRAM, eligible one-card profiles with the default
  `placement: auto` get the same memory adjustments as `expert_tiered`. If the engine enables the file
  tier, it tries to keep the initial overflow in RAM while leaving at least 6 GiB free. Later evictions
  can still cause disk reads. Set `expert-ram-mib: 0` to skip the automatic store.
  [16 GB cards](#16-gb-cards)
- **Startup failures.** Only a shortage of GPU memory prompts a suggestion to close GPU apps.
  If a multi-card start runs out of memory while setting up communication, the other cards can
  stop waiting immediately. [Windows memory budget](win/SUPPORT.md#windows-memory-budget)
- **First launch.** If startup stays quiet for 20 seconds after unpacking, Desktop and
  `serve.ps1` explain that Windows Security may still be checking files.
  [Known limits](win/PREVIEW.md#known-limits)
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
[How it's built](#how-its-built) and [Windows Core](docs/WINDOWS-CORE.md) show which files serve a
request, in order.

**Chat first, tools when you want them.** New Sandbox chats start in **Chat**, with Goose's four
default extensions off. Choose **Agent** beside **New chat** for tools, subagents and extensions.
Switch while the chat is idle to keep the conversation; the next message uses the new mode. History
remembers the choice. If context is short, **Open Local Models** takes you to **Advanced** for the
loaded profile. A turn that won't fit tells you whether to start a new chat or raise **Context tokens**
and reload. [Desktop guide](win/DASHBOARD.md)

**Local Models and downloads.** Browse **All** by model family and variant. The shorter labels in
Local Models and Sandbox leave more space for the model list and chat. Download review shows the
size, estimated time and where the files will go. Built-in downloads use fixed revisions. The two
archived Gemma 4 profiles still load local files, but Desktop no longer offers to download them and
`-Fetch` refuses the archived sources. [Model files](win/SUPPORT.md#find-your-model-file)

**Starting and stopping.** Desktop explains a slow first start and stays in **Stopping** until the
engine exits. Editing the API key reference or toggling **Enable local API** clears an old key error.
If the package, profile or log path contains `!` or `%`, a background start now stops
with instructions to move or rename the folder. [Installation](#installation)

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
the server log for the limits actually loaded. [16 GB cards](#16-gb-cards)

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
tokens, up from 16,384. The single-process variant stays at 16,384. [Profiles](win/PREVIEW.md#the-profiles)

**Plugins and pipelines.** The experimental PP2×TP2 pipeline moves to its Radiance 2.9.0 base and fixes
first-stage calibration. Select it in Local Models and use **Copy command** to run it in PowerShell.
The KTQ plugins include the upstream changes since `ktq-2.9.0-r0.6.10`. RadianceQwen4's
`libr4d_qwen4` is a separate, opt-in kernel library. No packaged profile selects it: its greedy text
can differ from the standard kernels'. [Plugins](win/SUPPORT.md#plugins)

**Radiance Looper (Preview).** In **Models → All**, search for `looper` for Flash-Next on two or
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
to `plugin/looper/`, and [How it's built](#how-its-built) maps every part to its folder. The bundled
plugins need no setup. [Plugin SDK](docs/PLUGIN.md)

**Download** `Brilliance-2026.12.20-<sha>-win64.zip` and check its SHA-256 using the
[installation steps](#2-get-the-package). It is the same download for R9700, RX 9070 and RX 9060 cards.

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
  profiles that ask for it. [Feature parity](#feature-parity)
- **RX 9060 and RX 9070: call for testers.** The RX 9070 series became a **Preview** beside the RX 9060
  series, with `-16g` profiles for 16 GB cards and the validation kit `docs\VALIDATE-RDNA4.md`.
  [16 GB cards](#16-gb-cards) · [Call for testers](https://github.com/adamczhang/Brilliance/discussions/21)
- **ERNIE-5.5-Flash on the RadianceErnie55 port,** with its kernels in their own plugin, and a two-card
  profile for Changlang1's u21 container, `ernie55-u21-2card`.
  [The RadianceErnie55 port](win/SUPPORT.md#ernie-55-the-radianceernie55-port)
- **Desktop:** **Get started** and a suggested first model, Discover on Hugging Face, fit hints, load
  progress, plain-language load failures and switch checks. [Desktop guide](win/DASHBOARD.md)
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
  running model; Sandbox History and Local Models keep their state through quick changes.
- **Speed card.** The recommended-model speeds were measured again with Brilliance 0.4.5 on Radiance
  2.9.0. [Recommended models](#recommended-models)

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

- **Desktop App Preview 2.** Search and transfer chats, fork a conversation or edit an earlier message
  with a recovery copy, and switch models within the same chat. Use the Sandbox context meter, Compact,
  workspace references and draft queue to manage longer conversations.
- **Goose tools and recipes.** Manage extensions and providers in Goose settings, review tool calls in
  the chat, and create, share or run recipes. Desktop schedules recipes with the bundled Goose ACP
  and can use a loaded Radiance model without another download. The [Desktop guide](win/DASHBOARD.md) covers these workflows and their limits.
- **Radiance 2.8.** The Windows build includes upstream cache and checkpoint changes and opt-in UTF-8
  document parts. The PDF reader is unavailable on Windows. A missing device kernel for card-resident
  weights is reported at model load with the affected operation and reason.
- **Hy4 steering.** The m300 and m410 EXL3 profiles support opt-in static Project and Add control vectors.
  See the [Hy4 profile notes](win/SUPPORT.md#hy4-flash-exl3-v3-m300-and-m410).
- **Desktop fixes.** Brilliance chat exports reimport with Goose 1.62, extension settings save through an
  in-page review, a queued steer can redirect an active reply, and the first window opens at a usable
  size on high-DPI displays.

**Download** `Brilliance-0.4.3-<sha>-win64.zip` from the
[v0.4.3 release page](https://github.com/adamczhang/Brilliance/releases/tag/v0.4.3).

## Highlights from 0.4.2

The speed figures below were measured before the Radiance 2.8 merge under the [speed-card conditions](#recommended-models).

- **Two ways in.** Open `Brilliance Desktop.exe` to try the desktop app preview, load models, chat
  with Goose in the Sandbox, run BetterBench and manage updates. Use `Brilliance Server.cmd` to
  launch the API server for your clients. [Desktop guide](win/DASHBOARD.md) · [Server command sheet](win/SERVER.md)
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
  chat template beside the model file. [Updating](#updating)
- **Stability and compatibility.** This release brings in fixes from Radiance and its forks for
  request cancellation, cache and paging lifetimes, multimodal inputs and tool-call parsing.
  The source SDK uses ABI 49. Rebuild plugins compiled against Brilliance 0.4.1's ABI 48 SDK.
- **Mistral Medium vision.** Its picture profile uses the Pixtral sidecar and separate EAGLE drafter
  by default. `-Draft off` keeps pictures and disables drafting.
- **Four-card previews.** GPT-OSS 120B IQ4R-V4 serves text, reasoning and Harmony tools. GLM-5.3-Flash
  now recommends the native MTP profile for generation, with a fix for greedy output parity.
  See [Supported models](#supported-models).
- **Experimental pipeline.** Run Flash-Next or Qwen4 IQ8R on four cards as two TP2 stages.
  See the [pipeline setup](win/SUPPORT.md#qwen38-flash-next-iqr-v4-on-pp2tp2).
- **Support reports.** `tools\support-report.ps1 -Prepare` makes a local bundle you can review before
  attaching it to a report. [Support report guide](win/SUPPORT-UPLOADS.md)

## Recommended models

Each rate is **decode tokens per second for one request after 5,000 input tokens**.
The server counted the prompt after templating, with zero cached input tokens.
Each profile generated 256 tokens at temperature zero, including reasoning.
Some models spent the entire budget on reasoning. Separate prompts checked the
answers and media inputs. These are individual measurements, so small differences
may vary between runs. Prompt processing time is excluded.

The Windows source build used Radiance 2.13.0 on 32 GiB Radeon AI PRO R9700s
at 225 W (−25% board power), −25 mV, −400 MHz core offset and 2518 MHz VRAM.
Hy4.1 Flash, Nano M382 and DeepSeek 1214 V2 used 255 W (−15% board power), −50 mV, −400 MHz core offset and 2700 MHz VRAM.
Four-card tests reserved extra VRAM on the fourth card or, with one process per card, on all four. The 16 GB profile ran
on an R9700 with a 14 GiB limit. **Avoid this Qwen4 profile on RX 9070 XT**
while [the startup crash](https://github.com/adamczhang/Brilliance/issues/39) remains unresolved.

A dash means there is no recommendation for that card count.
[Get the model](#3-get-a-model), [start the profile](#4-start-a-server) or
[check media support](win/SUPPORT.md#choosing-a-model-for-media).

For each model and card count, **Recommended** marks the fastest profile on
this prompt that passed the input checks. The 16 GB layout is a separate
memory budget. Different quantizations can change answers. Other profiles
remain available in Models and through the launcher.

| Model | Download | Profile | 1 card | 2 cards | 4 cards |
|---|---|---|---|---|---|
| ERNIE-5.5-Flash-Preview | 4 cards: [gostar77's IQ3R-S](https://huggingface.co/gostar77/ernie-5.5-flash-iq8r-dspark-radiance), `ernie55-iq3rs-iq8r-h8-dspark-experimental.rad`; 2 cards: [eniga's IQR-V4](https://huggingface.co/eniga/ernie-5.5-flash-iqr-v4) | `ernie55-4card-iq3rs-ppc-dspark` (4), `ernie55-2card-iqr` (2, preview); its own server, not in the Sandbox | — | 12.38 | 92.21 |
| DeepSeek-V4.1-Flash-1214 | 2 cards — [IQR-V4 u2fast](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD), 4 cards — [V2 with DSpark](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-IQR-V4-1.83bpw-RAD/tree/50f2f4ff3e0e54f6613e276d434c31243bd34371) | `deepseek41-2card` (2), `deepseek41-4card-pearcenator-v2` (4) | — | 5.06 | 57.95 |
| Hy4.1 Flash | 2 cards — [Dyluhn's KTQ M350](https://huggingface.co/Dyluhn/Hy4.1-flash-KTQ-3.5bpw-radiance), 4 cards — [Pearcenator's IQR-V4 4.66 bpw V2](https://huggingface.co/Pearcenator/Hy4.1-flash-IQR-V4-4.66bpw-RAD/tree/3a006e789ba65bf03668cd455ec4e477ed02da71) | `hy41-ktq-2card` (2), `hy41-iqr-4card` (4) | — | 87.04 | 144.85 |
| Hy4-flash | [keptn's EXL3](https://huggingface.co/keptn/hy4-flash-exl3): `hy4-flash-exl3-v3-m410.rad` (4 cards), `hy4-flash-exl3-v3-m300.rad` (2 cards) | `hy4-4card-m410` (4), `hy4-2card-m300-batch2048` (2) | — | 117.96 | 143.52 |
| Qwen3.8-Flash-Next | [IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) | `flashnext-4card` (4), `flashnext-2card` (2) | — | 171.60 | 216.65 |
| Qwen4-35B-A3B | 1 card — [davetha's IQ4R-V4 + DFlash2](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2), 2 cards — [IQ8R + DFlash2](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn) | `qwen4-35b-1card-df2` (1), `qwen4-35b-iq8r-df2-2card` (2) | 218.81 | 269.25 | — |
| Qwen4-35B-A3B, 16 GB cards | davetha's IQ4R-V4 + DFlash2 | `qwen4-35b-1card-16g` (1) | 128.39 | — | — |
| Qwen3.8-27B | [IQ4R-L-V4](https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4) on one card, IQ8R-V4 on two | `qwen27-preview` (1), `qwen27-iq8r-2card` (2) | 76.94 | 103.93 | — |
| Inkling 2 Mini | [StillDeadcode's IQ4R-V4 + DFlash2](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4) | `inkling2-mini-iqr-v4-1card` | 118.57 | — | — |
| Nemotron 3.5 Bolt E4B | [keptn's I8G + DFlash](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-i8g) | `nemotron-bolt-e4b-i8g-1card` | 170.40 | — | — |
| Nemotron 3.5 Bolt 74B-A9B | [keptn's W4A8 + LiLiCorr](https://huggingface.co/keptn/nemotron-3.5-bolt-74b-a9b-w4a8) | `nemotron-bolt-74b-2card` | — | 145.86 | — |
| Nemotron Cascade 3 30B | [kr4ckhe4d's IQ6R](https://huggingface.co/kr4ckhe4d/Nemotron-Labs-Cascade-3-30B-A3B-Radiance-IQ6R) | `nemotron-cascade-3-30b-iq6r-1card` | 131.05 | — | — |
| Ornith 1.5 9B | [keptn's IQ8R](https://huggingface.co/keptn/ornith-1.5-9b-iq8r) | `ornith-1.5-9b-1card` | 117.01 | — | — |
| Ornith 1.5 35B-A3B | [keptn's W4A8](https://huggingface.co/keptn/ornith-1.5-35b-a3b-w4a8) | `ornith-1.5-35b-1card` | 166.76 | — | — |
| Ornith 1.5 122B | [keptn's W4A8 + DFlash2](https://huggingface.co/keptn/ornith-1.5-122b-w4a8-dflash2) | `ornith-1.5-122b-4card` | — | — | 162.92 |
| Relic-Y2K-20B-Chat (ChatY2K) | [IQ8R-V4](https://huggingface.co/dad-vibes/ChatY2K-IQ8R-V4-Radiance/tree/bfd2e2d36329f412dee3700325c81f053902ef8d) | `relic-y2k-20b-iq8r-v4-1card` (1) | 28.78 | — | — |
| NemoChonk Nano 95B-A7B | [Daniel’s IQ2R-XL + DFlash2](https://huggingface.co/danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance/tree/11bc838b60d36f8c5e60165e7e9f05cba9570017) (1), [KTQ V1-Next M382 + MTP](https://huggingface.co/ktquant/nemochonk-nano-95B-a7b-preview-ktq/tree/9974d467bb246b76f7f2783e1abf1f70a88e7268/v1-next) | `nemochonk-nano-iq2r-xl-df2-1card` (1), `nemochonk-nano-ktq-next-m382-2card` (2) | 110.94 | 219.71 | — |
| NemoChonk Flash 422B | [Pruned IQ3R-S](https://huggingface.co/gostar77/NemoChonk-Flash-422B-IQ3R-Pruned-RAD/tree/a9a26d7b790a1c94ff9f315a5e392419c22c1d29) | `nemochonk-flash-pruned-4card` (4) | — | — | 69.70 |
| Ling 3.0 Flash Sante | 2 cards: [EXL3-V3 m300](https://huggingface.co/keptn/ling-3.0-flash-sante-exl3). 4 cards: [W4A8](https://huggingface.co/keptn/ling-3.0-flash-sante-w4a8) | `ling-sante-exl3-m300-2card` (2), `ling-sante-w4a8-4card` (4) | — | 175.08 | 166.21 |
| Muse Glimmer 30B | [StillDeadcode/muse-glimmer-30b-iq8r-dflash](https://huggingface.co/StillDeadcode/muse-glimmer-30b-iq8r-dflash) | `muse-glimmer-30b-2card` | — | 67.84 | — |
| Muse Glimmer 1.5 30B | [KTQuant v2.2 M595](https://huggingface.co/ktquant/muse-glimmer-1.5-30b-ktq): `muse-glimmer-1.5-30b-ktq-v1-m595-dflash2.rad` | `muse-glimmer-1.5-30b-ktq-1card-m595` (1), `muse-glimmer-1.5-30b-ktq-2card-m595` (2) | 71.92 | 118.64 | — |
| Qwen3.6-35B-A3B | [StillDeadcode/qwen3.6-35b-a3b-iq8r](https://huggingface.co/StillDeadcode/qwen3.6-35b-a3b-iq8r) | `qwen36-35b-2card` | — | 234.35 | — |
| GLM-5.3-Flash | [IQR-V4 with native MTP](https://huggingface.co/AustinM731/glm-5.3-flash-iqr-v4-mtp) | `glm53-flash-4card-ppc-decode-mtp` | — | — | 41.72 |
| GPT-OSS 120B | [IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-120b-iq4r-v4) | `gpt-oss-120b-iq4r-v4-4card` | — | — | 121.60 |

**Relic-Y2K** runs on one 32 GiB RDNA4 card. Allow 2,048 output tokens for
longer replies. Its [reasoning and answer](win/SUPPORT.md#relic-y2k-20b-chat)
share the same limit. The speed figure includes reasoning tokens.

**NemoSand Nano** requires the 245.65 GiB joined file, which was unavailable
for this measurement. [Join all 25 parts](https://huggingface.co/dad-vibes/NemoSand-Nano-KTQ_H385-Q8_0-Radiance)
before starting. See [setup](win/SUPPORT.md#nemosand-nano-h385-q8_0) and
[licence terms](win/licenses/NemoSand.LICENSE).

**NemoChonk Nano** uses system RAM for the image encoder by default.
See the [RAM and VRAM options](docs/NEMOCHONK.md#pictures-on-nano).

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

### Choosing a profile

**Pinning and streaming.** One process per card (PPC) can give Windows more
room to pin weights. It leaves the configured pool size unchanged. With either
layout, the model can require pinned overflow, stage from ordinary RAM or
read from the file. Use `-Advise` to compare plans and check each rank after
loading. See [settings and limits](win/MEMORY.md#4-one-process-a-card).

DeepSeek 1214 V2 and both pruned NemoChonk Flash profiles use four card processes
and dynamic placement. Their pinned pools total 32 GiB for DeepSeek, 54 GiB for
Flash GPTQ and 52 GiB for Flash IQ3R-S. All three keep routed experts in VRAM
or pinned RAM. DeepSeek's lookup table
still reads from disk. The two-card DeepSeek 1214 profile also uses PPC, with a
40 GiB pinned pool, up to 24 GiB of ordinary RAM and file fallback.

**Four-card expert placement.** In a separate comparison with three 5,000-token
prompts, keeping off-card experts pinned roughly doubled median decode with
fixed placement. Both profiles now use dynamic placement.
A single process could only start with a smaller pool. With the same smaller
pool, changing process layout made little difference.

| Model | One process, staged from RAM | One process per card, staged from RAM | One process per card, pinned |
|---|---:|---:|---:|
| DeepSeek 1214 V2 | 14.50 | 14.49 | 29.88 |
| NemoChonk Flash pruned IQ3R-S | 28.32 | 28.38 | 56.28 |

Rates are decode tokens/s. Each model produced identical output across the
three placements for each prompt. The smaller pools staged about 15 GiB of
DeepSeek experts or 39 GiB of Flash experts. No routed experts came from disk.

**With the current settings**, the three-prompt medians were 73.09 tok/s
for DeepSeek V2 and 84.66 for pruned Flash IQ3R-S. DeepSeek verifies three
of five draft tokens for greedy requests. With sampling it verifies one to five
according to draft confidence. Both Flash files use 2,048-token
batches, split each expert across four cards and reuse matching text for drafts.
IQ3R-S finished the first request in 8.21 seconds at 69.70 tok/s. GPTQ reached
63.95 tok/s. Five-pass BetterBench gave 111.7 and 109.7 tok/s respectively.

TP2 uses two cards. MTP uses the model’s own draft head.
The two-card Qwen4 IQ4R profile uses adaptive verification. For a fixed window use
`qwen4-35b-2card-df2-fixed`. Its `-ctl` and `-q4p` variants compare the standard and
RadianceQwen4 kernels on separate servers. The [support guide](win/SUPPORT.md) lists the controls.

The recommended Hy4 EXL3 profiles accept pictures and video. They keep the vision
tower in host RAM. See the [memory and startup notes](win/SUPPORT.md#hy4-flash-exl3-v3-m300-and-m410).

Two-card Flash-Next now uses adaptive drafting without a depth-two cap. Both two-card
Ling Sante profiles use two draft tokens. The older Flash-Next `-depth3` and Ling
`-depth2` names still work with the same settings as their respective defaults.
For the two Nemotron Bolt defaults, append `-fixed` for the original verification
window. For Ornith 35B, append `-depth3` for the original MTP depth.

**Additional throughput options.** These keep the same model, context and request limits.
Changing the draft length can change greedy output.

- `hy4-2card-m300-verify3` uses three verification tokens for greedy requests.
- `hy4-2card-m300-batch2048-verify3` uses three verification tokens for greedy requests.
- `ernie55-u21-2card-verify3` uses three verification tokens for greedy requests.

For older short-prompt tests and concurrent throughput, see the
[historical speed card](win/SUPPORT.md#speed-card-measurements). Its prompts,
profile settings and power limits differ from the measurements above.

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

**GLM-5.3-Flash** accepts pictures, text and tools on all four profiles.
The profiles with one process per card use host RAM for the vision tower.
Allow 94 GiB of available memory with native MTP or 86 GiB without it.

**Muse Glimmer 1.5 30B**'s IQ8R and U5 profiles are supported (**Preview**) but are no longer in the
recommended list: keptn's KTQ-v1 files take their place. Their figures come from the December 18 and 19
speed cards. keptn's KTQ-v1 h700 file has a two-card profile of its own (**Preview**), checked for
function but not yet on the speed card. The KTQ-v1 and U5 chat templates have no switch to turn thinking
off. `reasoning_effort: low` gives shorter reasoning, and a request without tools that asks for no
thinking is answered at once ([details](win/SUPPORT.md#muse-glimmer-15-30b-ktq-v1-m500-and-h650-keptns)).

**Nemotron Cascade 3 30B** (NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B, **Preview**) runs on one 32 GB card: text and tools,
no drafter. kr4ckhe4d's IQ6R file, `nemotron-cascade-3-30b-iq6r-1card`, is the recommended one for one card.
An earlier speed card measured 322.4 tok/s across four requests. The file was calibrated on chats from HuggingFaceH4/no_robots (CC-BY-NC-4.0), as [its model card](https://huggingface.co/kr4ckhe4d/Nemotron-Labs-Cascade-3-30B-A3B-Radiance-IQ6R) says. [Nemotron Cascade 3 notes](win/SUPPORT.md#nemotron-cascade-3-30b)

**Mistral Medium 3.5** is supported (**Preview**, four cards) but is not in the recommended list. It was not
retested for this release; its figures come from earlier releases' checks. Its Q4_K_M profile with the
EAGLE drafter, `mistral-medium-35-4card` (27.1 tok/s, 36.9 total at two streams), is the one its rows above
compare with.

### 16 GB cards

The Radeon RX 9070 series and the RX 9060 XT 16 GB are a **Preview** ([Requirements](#1-requirements)).
Each `-16g` profile holds the card to 14 GiB (`gpu-memory-mib: 14336`), counting what the driver and the
desktop already hold on it, and requests two slots at a shorter context than the 32 GB profile. The
figures below were measured on the test machine's R9700s held to 14 GiB by the profile itself, not on a 16 GB
card. **Tiered** profiles keep the routed experts that don't fit on the card in a pinned host pool and
read them over PCIe, so they need that system RAM free and generate more slowly than on a 32 GB card.
Every profile pins some system RAM; the PC needs that much free beyond Windows and its other programs.
Windows lets one process pin about half of RAM less 2.75 GiB, and a load keeps 1 GiB of that, so a
32 GB PC (31.1-31.9 GiB usable) leaves 11.8-12.2 GiB: every `-16g` profile stays under it. With 48 GB
or more, a larger `host-pool-mib` and a `prefix-cache-mib` in your own copy of a tiered profile keep more
experts off the drive when the desktop holds part of the card.

Desktop prefers the matching `-16g` variant on a 16 GB card. When other programs hold VRAM, eligible
one-card profiles with tiered experts (`placement: expert_tiered`, or the default `auto`) try fewer
requests at the full context first, then one request at a shorter context, down to 16,384 tokens (or the requested length if smaller). On eligible Qwen4
and Inkling models, Brilliance can then use the original `.rad` file for experts that still do
not fit. It tries to keep that entire overflow in ordinary RAM if at least 6 GiB will stay free.
Otherwise it reads the experts from disk as needed, which can be much slower. Even with the RAM
store, experts evicted from the pinned pool can cause more reads. Set `expert-ram-mib: 0` to skip
the automatic store or `weights-disk-tier: false` to rule out this fallback entirely. If there
still isn't room, close GPU-heavy apps and try again. The profile isn't rewritten.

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

On an 8 GB RX 9060, `minicpm5-2b-1card` is the option; Qwen4-35B is out of scope for 8 GB cards.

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

## About this fork

- **Brilliance is based on Radiance `v2.13.0`** with its own
  native Windows device backend and platform layer. It keeps upstream's
  YAML configuration and model implementations; some upstream features work differently on Windows or not at
  all ([Feature parity](#feature-parity)). Plugins are built for Windows from a source build's SDK.
- **Home:** [github.com/adamczhang/Brilliance](https://github.com/adamczhang/Brilliance). Brilliance 0.2.2, a
  different code base, is archived at [codeberg.org/Dad_Vibes/Brilliance](https://codeberg.org/Dad_Vibes/Brilliance);
  its `.rad` containers do not load here ([From Brilliance 0.2.2](#from-brilliance-022)).
- **Stable** means the release gates passed on the tested hardware. It does not make every model or feature
  qualified: each one's status is in [Supported models](#supported-models) and [win/SUPPORT.md](win/SUPPORT.md).
  0.3.0-alpha.1 was the first public release, 0.3.0 the first stable one.
- Upstream's own README is kept unchanged as [RADIANCE-README.md](RADIANCE-README.md).

## How it's built

### From a request to the hardware

Radiance Core decides **what to compute**. The Brilliance Windows Runtime manages **how that
work runs on Windows**.

```text
┌───────────────────────────────────────────────┐
│         Brilliance Desktop · CLI · API        │
│        Start a model or send a request        │
├───────────────────────────────────────────────┤
│                 Radiance Core                 │
│    Model execution · Scheduling · Sampling    │
│              Speculative decoding             │
├───────────────────────────────────────────────┤
│           Brilliance Windows Runtime          │
│     Memory budgets · Placement · Transfers    │
│          GPU coordination · Recovery          │
├───────────────────────────────────────────────┤
│             HIP · Windows drivers             │
├───────────────────────────────────────────────┤
│                    Hardware                   │
│          GPU · VRAM · CPU · RAM · SSD         │
└───────────────────────────────────────────────┘
```

For example, when Radiance selects an expert for the next token, the runtime coordinates
getting its weights into VRAM if needed. HIP and the driver submit the work to the GPU.
Radiance uses the result to generate the response.

### Where the code lives

The runtime is part of **Windows Core**, which also includes the launcher, services and
packaging. The four parts below group files by who maintains them.

| Part | What it is | Where |
| --- | --- | --- |
| **Windows Desktop App** | The desktop window: finding, loading and switching models, Sandbox chat, Goose agents and BetterBench. It reads what the engine and launcher report and starts models through the same launcher as the command line. It sets no policy of its own. | `win/app/`, `win/dashboard/` |
| **Plugins** | Separate projects, each in its own folder with the upstream's own layout and an `UPSTREAM.md` naming its source and base. They are DLL plugins (such as KTQ), private source overlays that replace internal kernels (ERNIE, Qwen4), or static extensions (the PP2×TP2 pipeline). A plugin uses the plugin SDK or its declared overlay, never another plugin. | `plugin/<project>/` |
| **Windows Core** | Everything Brilliance owns on Windows: the platform layer, the HIP device backend, the multi-card collective transport, the host and pinned-memory budget, one process per card, client behaviour in the API server, the plugin SDK check (Brilliance SDK ABI beside Radiance's), the launcher, profiles, packaging, and build wiring. [Windows Core](docs/WINDOWS-CORE.md) | `win/`, `core/ppc/`, `abi/brl_plugin_sdk.h`, parts of `libr4d/` and `core/server/` |
| **Radiance Core** | Upstream Radiance's portable engine, model architectures, kernels and the Sandbox web client, on upstream's own paths. Windows changes to these files are kept small, and each has a reason and a test. | `core/`, `arch/`, `kernelcommon/`, `lib*/`, `dashboard/` |

### Components by part

| Component | Part | Where |
| --- | --- | --- |
| Desktop window (native shell, model discovery, loading, switching, Updates) | Windows Desktop App | `win/app/` |
| Desktop companion (Sandbox chat, Goose agents, BetterBench, support reports) and its default settings | Windows Desktop App | `win/dashboard/` |
| KTQ quantization plugins | Plugins (DLL) | `plugin/ktq/` |
| Radiance Looper and HC-Cascade (Preview) | Plugins | `plugin/looper/` |
| OpenCast steering (opt-in) | Plugins (DLL) | `plugin/opencast/` |
| ERNIE 5.5 kernels | Plugins (private overlay) | `plugin/ernie55/` |
| RadianceQwen4 kernels (selectable with `-Plugin qwen4`) | Plugins (private overlay) | `plugin/qwen4/` |
| PP2×TP2 two-stage pipeline (experimental) | Plugins (static extension) | `plugin/pp2xtp2/` |
| GPU-RAID0 replica router (record only; the project lives outside this tree) | Plugins (external) | `plugin/gpu-raid0/` |
| GLM and SpecHub plugins | Plugins (from upstream Radiance) | `plugin/glm/`, `plugin/spechub/` |
| Windows platform layer (files, processes, services, GPU and system queries) | Windows Core | `win/os/`, `win/compat/`, `win/diag/` |
| HIP device backend (streams, events, copies and fills, pinned memory, GPU-memory accounting, stall watch, transport binding) | Windows Core | `win/device/` |
| Multi-card collective transport (host mailbox, resend, setup and binding) | Windows Core | `libr4d/r4d_ar_wide_*`, `libr4d/r4d_ar_seq.h`, `libr4d/r4d_ar_entry.hip`, `libr4d/r4d_mbsec.h` |
| Host and pinned-memory budget (limits, reservations, refusals) | Windows Core | `win/os/host_budget*`, `win/os/host_probe.h`, `core/device/host_budget.h`, `core/place/host_admit.h`, `win/device/pin_ledger.h` |
| One process per card (ranks, jobs, recovery, `-Advise`) | Windows Core | `core/ppc/`, `core/engine_ppc.cpp` |
| Client adapters (Anthropic and OpenAI translation, tool search, limits, shutdown) | Windows Core | seams in `core/server/` |
| Plugin SDK check (Brilliance SDK ABI 2 beside Radiance ABI 53) | Windows Core | `abi/brl_plugin_sdk.h`, `core/plugin/plugin_abi_check.h`, `win/cmake/RadWindowsPlugin.cmake` |
| Launcher, downloads and updates | Windows Core | `win/serve.ps1`, `win/app/Brilliance Server.cmd`, `win/libexec/` |
| Profiles | Windows Core | `win/profiles/` |
| Build, setup and packaging | Windows Core | `win/cmake/`, `win/build.ps1`, `win/setup.ps1`, `win/package.ps1` |
| Windows tests and checks | Windows Core | `win/tests/`, `win/tools/` |
| Engine runtime (scheduler, memory, placement, sampling, text, formats, API server) | Radiance Core | `core/` |
| Model architectures | Radiance Core | `arch/` |
| GPU and CPU kernel libraries (RDNA 4 in `libr4d`, apart from the collective transport) | Radiance Core | `kernelcommon/`, `lib*/` |
| Operator and data contracts | Radiance Core | `abi/` |
| Sandbox web client | Radiance Core | `dashboard/` |

Taking a new upstream release means replacing upstream's files and each plugin's mapped files, then checking
Brilliance's small adaptations. A Windows speed or behaviour change goes into one Windows Core component
behind a tested contract. [Plugins](win/SUPPORT.md#plugins) · [Plugin SDK](docs/PLUGIN.md) ·
[Memory checks](REFERENCE.md) · [Desktop guide](win/DASHBOARD.md)

## How you use it

- **Brilliance Desktop App.** Double-click `Brilliance Desktop.exe` to load a model, chat with Goose agents,
  or run BetterBench. Windows 11 supplies WebView2. Python, Goose ACP and BetterBench 26.12.2.2 come in the ZIP.
  Memory, Tutorial and scheduled recipes work offline with the included tools and a loaded local model. [Desktop guide](win/DASHBOARD.md)
- **Agent-driven.** The Desktop welcome screen prepares a prompt with the install path, operating
  guide and task for a local coding agent. [Agent instructions](win/AGENT-INSTRUCTIONS.md)
- **Brilliance Server.** Run `".\Brilliance Server.cmd" <profile>` in Command Prompt from the install folder,
  or `& ".\Brilliance Server.cmd" <profile>` in PowerShell. Double-click the launcher for recommended
  profile names. Then connect Open WebUI, OpenCode or your own client on this PC or the LAN.
  Use `http://<host>:<port>/v1` for the OpenAI-compatible
  API and `http://<host>:<port>` for the Anthropic-compatible API. [Server command sheet](win/SERVER.md)
- **The dashboard** at `http://<host>:<port>/` shows each model's speed, requests and sessions. A model's
  **Sandbox** tab loads it (Start), unloads it (Stop) and has a plain chat box for a quick check; Start and
  Stop work from the server's own machine.
- **For everyday chat, use Open WebUI; for coding, OpenCode** ([Connect a client](#connect-a-client)).

## Status

This guide covers Brilliance 2026.12.25. Each model's status word (Qualified, Soak-clean, Supported, Preview, Runs, Qualification pending, Not run) is in
[Supported models](#supported-models); what each word means, and every known issue, is in
[win/SUPPORT.md](win/SUPPORT.md#known-issues). The ones you are most likely to meet:

| Issue | What to do |
|---|---|
| Flash-Next on two cards loses a host-memory write now and then. It is re-sent (about 4% of single-stream decode); one that cannot be recovered stops the server with exit status 70 | Use `flashnext-2card`, the safe profile ([known issue 1](win/SUPPORT.md#known-issues)) |
| Flash-Next's output can change when requests share a step (rounding, as upstream documents for batched requests) | Compare repeats of one request from the same cache state |
| AMD AMF encoding (`h264_amf`) is not qualified for LTX-2.5 | Set `BRILLIANCE_H264_ENCODER=h264_mf`, the qualified path |
| The Sandbox fleet is preview: switching to LTX on one card produced a VRAM-admission 503 | Load LTX first in a fresh Sandbox |
| Speech synthesis (TTS) and music generation are not served: `/v1/audio/speech` answers 501 | - |

A request for something the loaded model does not do answers 501 with the reason; a path the server does not
have answers 404; a missing key or malformed request is refused before any model sees it.

## Installation

### 1. Requirements

| Your hardware | What this package does |
|---|---|
| AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB) | The card it is built for and tested on ([Supported models](#supported-models)) |
| AMD Radeon RX 9070 family (`gfx1201`, 16 GB) | **Preview:** shares the `gfx1201` target with the R9700; not run by the maintainers on a 9070; community reports wanted. An RX 9070 XT passed the validation kit with 2026.12.20 and `minicpm5-2b-1card` ([#51](https://github.com/adamczhang/Brilliance/issues/51)). Avoid `qwen4-35b-1card-16g` on an RX 9070 XT because the startup crash in [#39](https://github.com/adamczhang/Brilliance/issues/39) has no verified fix. Which models fit: [16 GB cards](#16-gb-cards). `docs\VALIDATE-RDNA4.md` is a ten-minute check whose report you can file with the **RX 9070 validation** issue form |
| AMD Radeon RX 9060 family (`gfx1200`, 16 GB or less) | **Preview, in this package:** it carries `gfx1200` code beside `gfx1201`. Community-tested on an RX 9060 XT: the released 0.4.5 package passed the validation kit ([#20](https://github.com/adamczhang/Brilliance/issues/20)), and so did 2026.12.18-r2 with `qwen4-35b-1card-16g` included ([#47](https://github.com/adamczhang/Brilliance/issues/47)). Not run by the maintainers. Which models fit: [16 GB cards](#16-gb-cards); an 8 GB card runs `minicpm5-2b-1card` only. `docs\VALIDATE-RDNA4.md` is a ten-minute check whose report you can file with the **gfx1200 validation** issue form |
| Radeon RX 7900 series (`gfx1100`) | [Experimental single-card source build](#rx-7900-source-build). The Windows ZIP contains only the two RDNA4 targets. |
| Other AMD GPUs, NVIDIA, Intel | Unsupported on Windows. Upstream Radiance serves several other AMD targets on Linux. |
| No usable GPU | `.\serve.ps1 <profile> -Cpu` serves a small model on the CPU ([Serving on the CPU](#serving-on-the-cpu)) |

- **Windows 11** and **the AMD Adrenalin driver 32.0.32029.2010** (Adrenalin 26.11.2), the tested version.
  Later drivers have not been checked; report one that misbehaves ([Getting help](#getting-help)).
- **Host memory.** Models larger than the cards keep some experts in pinned host memory: `flashnext-1card`
  needs about 80 GiB available, and the four-card ERNIE-5.5 and GLM-5.3 profiles take tens of
  GiB while they serve (the test machine has 128 GB). Each model's figure, and what fits with less RAM:
  [win/SUPPORT.md, "At a glance"](win/SUPPORT.md#at-a-glance). `.\serve.ps1 <profile> -Advise` plans a profile
  on your machine. A process can pin about the shared-memory budget (half of RAM or more), divided by the
  cards it sees, less 2 GiB; multi-card exchanges go through that pinned memory.
- **Disk** for the models you serve, on the fastest drive you have: DeepSeek 1214 reads n-grams
  and overflow experts from the model file.
- **Recommended: an integrated GPU or another card for the desktop.** The engine never runs a model on an
  integrated GPU beside a discrete card; `serve.ps1` hides it from HIP, since a visible one divides the pin limit and turns HIP
  virtual memory off.

### 2. Get the package

The 2026.12.25 release package is `Brilliance-2026.12.25-<sha>-win64.zip`. For a copy from the
[v2026.12.25 release page](https://github.com/adamczhang/Brilliance/releases/tag/v2026.12.25), compare
`Get-FileHash <zip>` with the `.sha256` beside the ZIP. Unzip it into a short writable folder
(146 characters maximum, including drive and parents; avoid `!` and `%`). Nothing else is
installed: no ROCm, no VC++ redistributable. A CPU-only package (`-win64-cpu.zip`) can be
[built from source](#building-from-source); it is not published.

| In the package | What it is |
|---|---|
| `bin\` | `radiance.exe`, the `rad-*` tools, the HIP runtime, FFmpeg, the VC++ runtime; `brl-stacks.exe` for reading a hung server |
| `share\radiance\` | the plugins (kernels, architectures, quantizers) and the conversion recipes |
| `share\doc\radiance\` | `LICENSE`, `NOTICE`, and the third-party licences under `third_party\` |
| `profiles\` | YAML profiles ([Supported models](#supported-models)) |
| `libexec\brilliance\` | `hfget.ps1`, the Hugging Face fetcher, and `repo-aliases.json`, the renamed repositories it knows; `update.ps1` and `settings.ps1`, which `serve.ps1 -Update` and `-Setup` run |
| `tools\` | Server start and stop scripts, the experimental pipeline launcher, support reports, and `STACKS.md` |
| `Brilliance Server.cmd` | production API launcher and recommended profile list |
| `serve.ps1` | PowerShell entry for scripting, setup, updates and advanced use |
| `Brilliance Desktop.exe`, `README.txt` | desktop sandbox and offline quick start |
| `tools\dashboard.ps1` | optional browser launcher |
| `docs/` | quick start, desktop guide, support, settings reference, memory, service and terms |
| `MANIFEST.json` | the source commit, toolchain, HIP runtime and build-machine driver, and the SHA-256 of every other file |

**Open PowerShell in the unzipped folder** (type `powershell` in File Explorer's address bar) and allow the
package's scripts for that window only; repeat in each new window:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force   # this PowerShell window only; nothing is changed for good
```

If your organisation's policy overrides it, the scripts cannot run until its administrator allows them.

#### Save your settings once: `-Setup`

```powershell
.\serve.ps1 -Setup          # asks each question; Enter keeps the value shown
.\serve.ps1 -Setup -Show    # what applies now, and where each value comes from
```

`-Setup` lists your cards (PCI bus, name, memory) and asks for:

- **the model folder** `-Fetch` downloads into. It must be writable, and the free space is shown.
- **the card order:** a one-card profile takes the first card, a two-card profile the first two, and so on.
- **the port**, and whether to listen on **this machine only** (`local`) or **the local network** (`lan`).
- **the API key policy:** `off`, `env:NAME` (an environment variable holds the key) or `file:PATH` (a file
  holds only the key). The key itself is never written down.
- **the update channel** (`stable` or `prerelease`) and **the once-a-day update check** ([Updating](#updating)).

It saves the answers in `user\settings.json`. Then it names a quick first test and the recommended profile
for your cards, with its download size. The suggestion uses the highest single-request
decode rate in the [recommended table](#recommended-models) for your card count. Run it again to change a value; the current one is offered.

- **What wins:** a switch on the command line, then an environment variable (`BRILLIANCE_HF_CACHE`,
  `HIP_VISIBLE_DEVICES`), then `user\settings.json`, then the built-in default. Each start prints one line
  naming the values that came from the file or the environment.
- **Your own profiles** go in `user\profiles\`, which is searched before the packaged `profiles\`.
- **Every key** is in [REFERENCE.md, "`user\settings.json`"](REFERENCE.md#usersettingsjson-saved-settings).
- **For scripts:** `.\serve.ps1 -Setup -NoPrompt -ModelDir D:\models -Bus 3,9 -Port 8000 -Listen local -ApiKey off`
  asks nothing.
- **The first start without settings** offers `-Setup` in one line. Press Enter to go on with the
  defaults; it is not asked again.

### 3. Get a model

Two ways in, each on one card:

- **A small first run:** MiniCPM5-2B IQ8R (`minicpm5-2b-1card`, 3.04 GiB, text only, loads in seconds;
  [below](#a-small-first-run-minicpm5-2b)).
- **The full example:** Qwen3.8-27B IQ4R-L-V4 (`qwen27-preview`, 17.42 GiB, tools, pictures and video), used
  in steps 4 to 6.

Use the repository listed for your container. Archived sources require a local copy.

| Container file | Repository | Size | Profiles |
|---|---|---|---|
| `minicpm5-2b-iq8r.rad` | [`StillDeadcode/minicpm5-2b-iq8r`](https://huggingface.co/StillDeadcode/minicpm5-2b-iq8r) | 3.04 GiB | `minicpm5-2b-1card` |
| `inkling-2-mini-iq4r-v4.rad` | [`StillDeadcode/inkling-2-mini-iq4r-v4`](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4) | 14.43 GiB | `inkling2-mini-iqr-v4-1card`, `inkling2-mini-iqr-v4-1card-16g` |
| `qwen3.8-27b-iq4r-l-v4.rad` | [`StillDeadcode/qwen3.8-27b-iqr-v4`](https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4) | 17.42 GiB | `qwen27-preview` |
| `qwen3.8-27b-iq8r-v4.rad` | the same repository | 27.58 GiB | `qwen27-iq8r-1card`, `qwen27-iq8r-2card` |
| `gemma4-31b-a4.rad` | [`keptn/gemma4-31b-a4`](https://huggingface.co/keptn/gemma4-31b-a4) (archived; use a local copy) | 19.95 GiB | `gemma4-31b-1card` |
| `gemma4-12b-i8g.rad` | [`keptn/gemma4-12b-i8g`](https://huggingface.co/keptn/gemma4-12b-i8g) (archived; use a local copy) | 13.79 GiB | `gemma4-12b-1card` |
| `qwen3.6-35b-a3b-iq8r.rad` | [`StillDeadcode/qwen3.6-35b-a3b-iq8r`](https://huggingface.co/StillDeadcode/qwen3.6-35b-a3b-iq8r) | 35.04 GiB | `qwen36-35b-2card` |
| `nemotron-3.5-bolt-e4b-i8g.rad` (drafter included) | [`keptn/nemotron-3.5-bolt-e4b-i8g`](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-i8g) | 12.85 GiB | `nemotron-bolt-e4b-i8g-1card`, `nemotron-bolt-e4b-i8g-1card-16g`, `nemotron-bolt-e4b-i8g-1card-fixed` |
| `nemotron-3.5-bolt-e4b-a4.rad` (drafter included) | [`keptn/nemotron-3.5-bolt-e4b-a4`](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-a4) | 11.52 GiB | `nemotron-bolt-e4b-a4-1card` |
| `nemotron-3.5-bolt-74b-a9b-w4a8.rad` (drafter included) | [`keptn/nemotron-3.5-bolt-74b-a9b-w4a8`](https://huggingface.co/keptn/nemotron-3.5-bolt-74b-a9b-w4a8) | 43.10 GiB | `nemotron-bolt-74b-2card`, `nemotron-bolt-74b-2card-fixed` |
| `cascade3-iq6r.rad` | [`kr4ckhe4d/Nemotron-Labs-Cascade-3-30B-A3B-Radiance-IQ6R`](https://huggingface.co/kr4ckhe4d/Nemotron-Labs-Cascade-3-30B-A3B-Radiance-IQ6R) | 24.39 GiB | `nemotron-cascade-3-30b-iq6r-1card` |
| `nmcasc-iq4r-v4.rad` | [`freqmodn/Cascade-3-30B-A3B-rad-iq4r-v4`](https://huggingface.co/freqmodn/Cascade-3-30B-A3B-rad-iq4r-v4) | 18.68 GiB | `nemotron-cascade-3-30b-iq4r-1card` |
| `ornith-1.5-9b-iq8r.rad` | [`keptn/ornith-1.5-9b-iq8r`](https://huggingface.co/keptn/ornith-1.5-9b-iq8r) | 10.71 GiB | `ornith-1.5-9b-1card`, `ornith-1.5-9b-1card-16g` |
| `ornith-1.5-35b-a3b-w4a8.rad` | [`keptn/ornith-1.5-35b-a3b-w4a8`](https://huggingface.co/keptn/ornith-1.5-35b-a3b-w4a8) | 19.75 GiB | `ornith-1.5-35b-1card`, `ornith-1.5-35b-1card-16g`, `ornith-1.5-35b-1card-depth3` |
| `ornith-1.5-122b-w4a8-dflash2.rad` (drafter included) | [`keptn/ornith-1.5-122b-w4a8-dflash2`](https://huggingface.co/keptn/ornith-1.5-122b-w4a8-dflash2) | 64.02 GiB | `ornith-1.5-122b-4card` |
| `relic-y2k-20b-chat-iq8r-v4.rad` | [`dad-vibes/ChatY2K-IQ8R-V4-Radiance`](https://huggingface.co/dad-vibes/ChatY2K-IQ8R-V4-Radiance/tree/bfd2e2d36329f412dee3700325c81f053902ef8d) | 19.80 GiB | `relic-y2k-20b-iq8r-v4-1card` |
| `NemoSand-Nano-KTQ_H385-Q8_0-Radiance.rad` (join 25 parts) | [`dad-vibes/NemoSand-Nano-KTQ_H385-Q8_0-Radiance`](https://huggingface.co/dad-vibes/NemoSand-Nano-KTQ_H385-Q8_0-Radiance) | 245.65 GiB | `nemosand-nano-2card`, `nemosand-nano-4card` |
| `nemochonk-nano-iq2r-xl-df2.rad` | [`danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance`](https://huggingface.co/danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance/tree/11bc838b60d36f8c5e60165e7e9f05cba9570017) | 34.34 GiB | `nemochonk-nano-iq2r-xl-df2-1card`, `nemochonk-nano-iq2r-xl-df2-2card` |
| `nemochonk-flash-422b-pruned-iq3r-gptq.rad` | [`Pearcenator/NemoChonk-Flash-422B-Pruned-IQ3R-GPTQ-RAD`](https://huggingface.co/Pearcenator/NemoChonk-Flash-422B-Pruned-IQ3R-GPTQ-RAD/tree/6e0e1ad31e24051eb59482c971890188511fae0e) | 165.72 GiB | `nemochonk-flash-pruned-iq3r-gptq-4card` |
| `v1-next/nemochonk-nano-95b-a7b-preview-ktq-v1-next-m382.rad` | [`ktquant/nemochonk-nano-95B-a7b-preview-ktq`](https://huggingface.co/ktquant/nemochonk-nano-95B-a7b-preview-ktq/tree/9974d467bb246b76f7f2783e1abf1f70a88e7268/v1-next) | 50.56 GiB | `nemochonk-nano-ktq-next-m382-2card` |
| `nemochonk-flash-422b-iq3r-s-pruned.rad` | [`gostar77/NemoChonk-Flash-422B-IQ3R-Pruned-RAD`](https://huggingface.co/gostar77/NemoChonk-Flash-422B-IQ3R-Pruned-RAD/tree/a9a26d7b790a1c94ff9f315a5e392419c22c1d29) | 160.46 GiB | `nemochonk-flash-pruned-4card` |
| `deepseek-v4.1-flash-1214-tp4-phaseb-b5-mxfp4.rad` (use the matching `deepseek41-1214-minja.jinja`) | [`Pearcenator/DeepSeek-V4.1-Flash-1214-IQR-V4-1.83bpw-RAD`](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-IQR-V4-1.83bpw-RAD/tree/50f2f4ff3e0e54f6613e276d434c31243bd34371) | 236.20 GiB | `deepseek41-4card-pearcenator-v2` |
| `nemochonk-nano-iq8r.rad` (MTP included) | [`1337Hero/nemochonk-nano-native-radiance`](https://huggingface.co/1337Hero/nemochonk-nano-native-radiance/tree/a917529abc0e5ae385d600b3dcab8bd0980ad584) | 55.15 GiB | `nemochonk-nano-2card` |
| `ling-3.0-flash-sante-w4a8.rad` (drafter included) | [`keptn/ling-3.0-flash-sante-w4a8`](https://huggingface.co/keptn/ling-3.0-flash-sante-w4a8/tree/6bd26bf59df74389c47b48657397e662d76006e9) | 64.10 GiB | `ling-sante-w4a8-2card`, `ling-sante-w4a8-4card`, `ling-sante-w4a8-2card-depth2` |
| `ling-3.0-flash-sante-exl3-v3-m300.rad` (drafter included) | [`keptn/ling-3.0-flash-sante-exl3`](https://huggingface.co/keptn/ling-3.0-flash-sante-exl3/tree/c9dea325a01067f48c0dfb976fccee93a09f2fb2) | 47.70 GiB | `ling-sante-exl3-m300-2card`, `ling-sante-exl3-m300-4card`, `ling-sante-exl3-m300-2card-depth2` |
| `qwen4-35b-a3b-iq4r-v4-df2.rad` | [`davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2`](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2) | 39.85 GiB | `qwen4-35b-1card-df2`, `qwen4-35b-1card-df2-fixed`, `qwen4-35b-1card-16g`, `qwen4-35b-2card-df2`, `qwen4-35b-2card-df2-fixed`, `qwen4-35b-2card-df2-fixed-ctl`, `qwen4-35b-2card-df2-fixed-q4p` |
| `qwen4-35b-a3b-iq4r-v4.rad` | [`davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4`](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4) | 39.80 GiB | `qwen4-35b-1card-mtp` |
| `qwen4-35b-a3b-iq8r.rad` | [`davetha/Qwen4-35B-A3B-Radiance-IQ8R`](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ8R) | 54.52 GiB | `qwen4-35b-iq8r-2card` |
| `qwen4-35b-a3b-iq8r-df2.rad` | [`StillDeadcode/qwen4-35b-a3b-iq8r-rtn`](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn) | 54.20 GiB | `qwen4-35b-iq8r-df2-2card` |
| `qwen4-35b-a3b-iq4r-v4.rad` (rkcth's) | [`rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4) | 40.50 GiB | `qwen4-35b-iq4r-2card` |
| `muse-glimmer-30b-iq8r-dflash.rad` | [`StillDeadcode/muse-glimmer-30b-iq8r-dflash`](https://huggingface.co/StillDeadcode/muse-glimmer-30b-iq8r-dflash) | 35.66 GiB | `muse-glimmer-30b-2card` |
| `Muse-Glimmer-1.5-30B-IQ8R.rad` | [`Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance`](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance) | 34.04 GiB | `muse-glimmer-1.5-30b-2card` |
| `muse-glimmer-1.5-30b-ktq-v1-m500-tp1.rad` (drafter included) | [`keptn/muse-glimmer-1.5-30b-ktq`](https://huggingface.co/keptn/muse-glimmer-1.5-30b-ktq/tree/57cac2124833a088fb6e4de0622145b111113d46) | 25.19 GiB | `muse-glimmer-1.5-30b-ktq-1card` |
| `muse-glimmer-1.5-30b-ktq-v1-h650-tp2.rad` (drafter included) | [`keptn/muse-glimmer-1.5-30b-ktq`](https://huggingface.co/keptn/muse-glimmer-1.5-30b-ktq/tree/57cac2124833a088fb6e4de0622145b111113d46) | 30.82 GiB | `muse-glimmer-1.5-30b-ktq-2card` |
| `muse-glimmer-1.5-30b-ktq-v1-h700-tp2.rad` (drafter included) | [`keptn/muse-glimmer-1.5-30b-ktq`](https://huggingface.co/keptn/muse-glimmer-1.5-30b-ktq/tree/bf2c21ea870f4a6e978609d59a2ce56e47d50bdc) | 32.28 GiB | `muse-glimmer-1.5-30b-ktq-2card-h700` |
| `muse-glimmer-1.5-30b-ktq-v1-m555-dflash2.rad` (drafter included) | [`keptn/muse-glimmer-1.5-30b-ktq`](https://huggingface.co/keptn/muse-glimmer-1.5-30b-ktq/tree/16fc920c6f5c94c0a53bae26ee6de13d23841b5d) | 25.58 GiB | `muse-glimmer-1.5-30b-ktq-2card-m555` |
| `muse-glimmer-1.5-30b-ktq-v1-m595-dflash2.rad` (drafter included) | [`ktquant/muse-glimmer-1.5-30b-ktq`](https://huggingface.co/ktquant/muse-glimmer-1.5-30b-ktq/tree/a2ace7fe31e40f991c7fb1d3c4606fa56e6c86c4) | 26.68 GiB | `muse-glimmer-1.5-30b-ktq-1card-m595`, `muse-glimmer-1.5-30b-ktq-2card-m595` |
| `muse15-u5.rad` (drafter included) | [`Tangenius/Muse-Glimmer-1.5-30B-U5-DFlash2-Radiance`](https://huggingface.co/Tangenius/Muse-Glimmer-1.5-30B-U5-DFlash2-Radiance) | 25.73 GiB | `muse-glimmer-1.5-30b-u5-1card` |
| `flux-3-klein-iq8r.rad` | [`StillDeadcode/radiance-flux-3-klein-iq8r`](https://huggingface.co/StillDeadcode/radiance-flux-3-klein-iq8r) (gated: accept its licence with your own account) | 9.35 GiB | `flux3-klein-1card` |
| `krea-2-turbo-iq8r.rad` | [`StillDeadcode/krea-2-turbo-radiance-iq8r`](https://huggingface.co/StillDeadcode/krea-2-turbo-radiance-iq8r) (gated: accept its licence with your own account) | 16.37 GiB | `krea2-turbo-1card` |
| `qwen-image-2.1-iq8r.rad` | [`StillDeadcode/radiance-qwen-image-2.1-iq8r`](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-iq8r) | 16.13 GiB | `qwen-image-1card` |
| `ideogram-4.6-dev-iq8r-v4-radiance-2.9.rad` | [`dad-vibes/Ideogram-4.6-dev-IQ8R-V4-Radiance`](https://huggingface.co/dad-vibes/Ideogram-4.6-dev-IQ8R-V4-Radiance/tree/5c5cf6a783a116b7b74f184b01c2113699e29f17) | 23.61 GiB | `ideogram-46-dev-iq8r-v4-1card` |
| `ltx-2.5-distilled-iq8r.rad` | [`StillDeadcode/radiance-ltx-2.5-distilled-iq8r`](https://huggingface.co/StillDeadcode/radiance-ltx-2.5-distilled-iq8r) (gated: accept its licence with your own account) | 36.86 GiB | `ltx-2.5-1card` |
| `qwen3.8-next-flash-iqr-v4.rad` | [`StillDeadcode/qwen3.8-next-flash-iqr-v4`](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) | 113.32 GiB | `flashnext-4card`, `flashnext-2card`, `flashnext-2card-512k` |
| `deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad` (requires `deepseek41-1214-minja.jinja`) | [`Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD`](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD) | 251.94 GiB | `deepseek41-4card-wave4` (4), `deepseek41-4card-heat36` (4), `deepseek41-4card-pool36` (4), `deepseek41-2card` (2), `deepseek41-2card-oneproc` |
| `Hy4.1-Flash-INT4-W4A8-FP8-Radiance-DFLY2.rad` (21 parts, `-Fetch` joins them) | [`dad-vibes/Hy4.1-Flash-INT4-W4A8-FP8-rad-DFLY2`](https://huggingface.co/dad-vibes/Hy4.1-Flash-INT4-W4A8-FP8-rad-DFLY2/tree/33ce285c5efb83f2dd819afb6ad4d589d76ae9ff) | 200.61 GiB | `hy41-4card` |
| `hy41-flash-iqr-v4-4.66bpw.rad` | [`Pearcenator/Hy4.1-flash-IQR-V4-4.66bpw-RAD`](https://huggingface.co/Pearcenator/Hy4.1-flash-IQR-V4-4.66bpw-RAD/tree/3a006e789ba65bf03668cd455ec4e477ed02da71) | 153.51 GiB | `hy41-iqr-4card` |
| `hy41-flash-ktq-m350.rad` | [`Dyluhn/Hy4.1-flash-KTQ-3.5bpw-radiance`](https://huggingface.co/Dyluhn/Hy4.1-flash-KTQ-3.5bpw-radiance) | 150.47 GiB | `hy41-ktq-2card`, `hy41-ktq-4card` |
| `hy4-flash-exl3-v3-m300.rad` | [`keptn/hy4-flash-exl3`](https://huggingface.co/keptn/hy4-flash-exl3) | 120.89 GiB | `hy4-2card-m300`, `hy4-2card-m300-batch2048`, `hy4-2card-m300-verify3`, `hy4-2card-m300-batch2048-verify3` |
| `hy4-flash-exl3-v3-m410.rad` | [`keptn/hy4-flash-exl3`](https://huggingface.co/keptn/hy4-flash-exl3) | 139.88 GiB | `hy4-4card-m410` |
| `hy4-flash-iqr-v4-u3.rad` | [`keptn/hy4-flash-iqr`](https://huggingface.co/keptn/hy4-flash-iqr) | 128.61 GiB | `hy4-2card` |
| `hy4-flash-iqr-v4-np.rad` (u4) | [`keptn/hy4-flash-iqr`](https://huggingface.co/keptn/hy4-flash-iqr) | 140.11 GiB | `hy4-4card-dfly-u4` |
| `ernie55-iq8r-dspark.rad` (with `ernie55-chat-template.jinja`, which the profile needs) | [`gostar77/ernie-5.5-flash-iq8r-dspark-radiance`](https://huggingface.co/gostar77/ernie-5.5-flash-iq8r-dspark-radiance) | 154.62 GiB | `ernie55-4card`, `ernie55-4card-ppc` |
| `ernie55-iq3rs-iq8r-h8-dspark-experimental.rad` (with `ernie55-chat-template.jinja`; marked experimental by its author) | [`gostar77/ernie-5.5-flash-iq8r-dspark-radiance`](https://huggingface.co/gostar77/ernie-5.5-flash-iq8r-dspark-radiance) | 120.12 GiB | `ernie55-4card-iq3rs-ppc-dspark`, `ernie55-4card-iq3rs-dspark` |
| `ernie55-iqr-v4-u3.rad` (requires eniga's `ernie55-chat-template.jinja` from the same repository) | [`eniga/ernie-5.5-flash-iqr-v4`](https://huggingface.co/eniga/ernie-5.5-flash-iqr-v4) | 127.0 GiB | `ernie55-2card-iqr` |
| `ernie55-u21.rad` (with eniga's `ernie55-chat-template.jinja`, which the profiles fetch) | [`Changlang1/ernie55-u21`](https://huggingface.co/Changlang1/ernie55-u21) | 121.44 GiB | `ernie55-u21-2card`, `ernie55-u21-2card-verify3` |
| `mistral-medium-3.5-128b-q4_k_m.rad` (eight parts; `-Fetch` joins them) | [`dad-vibes/Mistral-Medium-3.5-128B-Q4_K_M-rad`](https://huggingface.co/dad-vibes/Mistral-Medium-3.5-128B-Q4_K_M-rad) | 73.02 GiB | `mistral-medium-35-4card`, `mistral-medium-35-4card-eagle`, `mistral-medium-35-4card-vision` |
| `medium-eagle-q8_0.rad`, Mistral's EAGLE drafter, a file of its own | [`dad-vibes/Mistral-Medium-3.5-128B-EAGLE-rad`](https://huggingface.co/dad-vibes/Mistral-Medium-3.5-128B-EAGLE-rad) | 3.04 GiB | `mistral-medium-35-4card`, `mistral-medium-35-4card-eagle`, `mistral-medium-35-4card-vision` ([A drafter of its own](#a-drafter-of-its-own)) |
| `mistral-medium-3.5-pixtral-sidecar.rad`, the picture tower, a sidecar of its own | [`dad-vibes/Mistral-Medium-3.5-128B-vision-rad`](https://huggingface.co/dad-vibes/Mistral-Medium-3.5-128B-vision-rad) | 4.99 GiB | `mistral-medium-35-4card-vision` |
| `mistral-medium-3.5-128b-q4_k_s-eagle.rad` (eight parts; the drafter inside) | [`dad-vibes/Mistral-Medium-3.5-128B-Q4_K_S-EAGLE-rad`](https://huggingface.co/dad-vibes/Mistral-Medium-3.5-128B-Q4_K_S-EAGLE-rad) | 71.05 GiB | `mistral-medium-35-4card-q4ks-eagle` |
| `glm53-flash-iqr-v4.rad` | [`animusnull/glm-5.3-flash-iqr-v4`](https://huggingface.co/animusnull/glm-5.3-flash-iqr-v4) | 158.94 GiB | `glm53-flash-4card-ppc-decode`, `glm53-flash-4card-ppc`, `glm53-flash-4card` |
| `glm53-flash-iqr-v4-mtp.rad` | [`AustinM731/glm-5.3-flash-iqr-v4-mtp`](https://huggingface.co/AustinM731/glm-5.3-flash-iqr-v4-mtp) | 162.60 GiB | `glm53-flash-4card-ppc-decode-mtp` |
| `gpt-oss-120b-iq4r-v4.rad` | [`AustinM731/gpt-oss-120b-iq4r-v4`](https://huggingface.co/AustinM731/gpt-oss-120b-iq4r-v4) | 64.31 GiB | `gpt-oss-120b-iq4r-v4-4card` |

Some profiles list a SHA-256 in the comments. For DeepSeek 1214, use the model and template from the
same [pinned revision](win/SUPPORT.md#deepseek-v41-flash-1214-iqr-v4-u2fast).
It accepts a whole-number reasoning effort from 1 to 100, sent as `"chat_template_kwargs": {"reasoning_effort": 40}`.
See the [local Qwen4 IQ6R profile notes](win/SUPPORT.md#qwen4-35b-a3b-iq6r-with-mtp-gostar77s)
if you already have that container. **Nemotron 3.5 Rerank 8B is not a container:** `nemotron-rerank-1card` serves
NVIDIA's [`nvidia/Nemotron-3.5-Rerank-8B-BF16`](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16)
safetensors folder as it ships (16.78 GB); `-Fetch` fetches the whole folder
([PREVIEW.md, "Reranking"](win/PREVIEW.md#reranking-nemotron-35-rerank-8b)).

#### Fetching with serve.ps1

Use `-Fetch` to download the model and any required template listed in the profile, then start
the server without editing the profile.

```powershell
.\serve.ps1 qwen27-preview -Fetch -Bus 3
.\serve.ps1 qwen27-preview -Fetch -Bus 3 -WhatIf   # the plan only: nothing is fetched or started
```

- It prints the repository, revision, resolved commit, destination and each file's size before a byte moves.
- Built-in model downloads use a fixed commit, not the repository's changing `main` branch. This includes
  the MiniCPM5 first test.
- A `# brilliance-fetch:` line ending in `[archived]` records the original source for a local-only model.
  Desktop offers no download and `-Fetch` stops before contacting the Hub. Use **Load** with a detected
  copy or pass the file with `-Model` instead.
- The destination is `<dir>\<owner>\<repo>`: `<dir>` is `-ModelDir`, else `BRILLIANCE_HF_CACHE`, else
  `%LOCALAPPDATA%\radiance\hf`.
- Transfers resume, each file is checked against its SHA-256, and a complete copy is reused (also offline).
- A renamed repository is recognized under both names (`libexec\brilliance\repo-aliases.json`; Danielkgr's
  Muse Glimmer 1.5 IQ8R, formerly `Danielkgr/Muse-Glimmer-1.5-30B-Radiance`, and ChatY2K, formerly
  `dad-vibes/Relic-Y2K-20B-Chat-IQ8R-V4-rad`). A copy already in the old
  name's folder is checked and used where it is, and a new download goes to the new name's folder.
- `-Model <path>` serves a file you fetched yourself; `-ModelName` picks the model in a multi-model profile.

**By hand.** Download the model and any required chat template from the revisions named in the profile.
Keep the template beside the model. Use the repository's Files page or the package's fetcher (resumable,
SHA-256 checked; `HF_TOKEN` authenticates a gated repository):

```powershell
# .\libexec\brilliance\hfget.ps1 <repo-id> <dest-dir> <revision> <file>
.\libexec\brilliance\hfget.ps1 StillDeadcode/qwen3.8-27b-iqr-v4 D:\models\hf\StillDeadcode\qwen3.8-27b-iqr-v4 e5f1b3ef70741d705a64a28b852acf3fcefcead7 qwen3.8-27b-iq4r-l-v4.rad
```

The usual profile path is `D:\models\hf\<owner>\<repo>\<file>`. Elsewhere, edit the profile's `model:` line to the
full path (forward slashes; quote a path with spaces), or start with `-Model <path>`. The server serves the file
where it is; nothing is copied. A profile can also name a repository (`model: owner/name`) for the server to
fetch at load; REFERENCE.md has the rules.

#### A drafter of its own

Most containers carry their drafter (speculative decoding) inside. A profile that names a separate drafter
file (`draft-model:`), such as `mistral-medium-35-4card`, needs that file too. If it is missing,
`serve.ps1` says so before the server starts and, in a PowerShell window, offers to download it (resumable,
SHA-256 checked); **No** serves the model without speculation.

```powershell
.\serve.ps1 mistral-medium-35-4card             # warns, then asks
.\serve.ps1 mistral-medium-35-4card -NoPrompt   # warns, serves without it
```

- **`-Fetch`** fetches a declared drafter with the model; once fetched it is used without asking.
- **`-Draft off`** serves without the drafter; **`-Draft <file>`** uses one you have elsewhere.
- With nothing to ask in (`-NoPrompt`, a redirected script, a service, `-WhatIf`) it serves without speculation
  and says how to fetch the drafter. `radiance.exe` itself refuses a missing `draft-model:` file by name.

#### A small first run: MiniCPM5-2B

MiniCPM5-2B IQ8R answers text only, loads in about 4 s and holds about 9 GiB of the card; thinking is off, so
the answer arrives at once. In the PowerShell window from [step 2](#2-get-the-package):

1. **Fetch and start it** on the card's PCI bus ([step 4](#4-start-a-server) shows how to find it), or with
   `-Cpu` in place of `-Bus 3` without a card. It is ready at `server: listening on http://127.0.0.1:8000`.

   ```powershell
   & ".\Brilliance Server.cmd" minicpm5-2b-1card -Fetch -Bus 3
   ```

2. **Ask it something** from a second PowerShell window; the reply should name Paris:

   ```powershell
   $body = '{"model":"minicpm5-2b","messages":[{"role":"user","content":"What is the capital of France? One sentence."}],"max_tokens":64,"temperature":0}'
   Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/chat/completions -ContentType application/json -Body $body |
     ForEach-Object { $_.choices[0].message.content }
   ```

3. **Stop it** with Ctrl-C in its window ([step 6](#6-stop-it)).

### 4. Start a server

**Find the card's PCI bus.** In Device Manager, "Display adapters", the R9700's General tab, "Location":
`PCI bus 3, device 0, function 0` is bus 3. Or list every adapter:

```powershell
Get-PnpDevice -Class Display -PresentOnly | ForEach-Object { '{0}: {1}' -f $_.FriendlyName, (Get-PnpDeviceProperty -InstanceId $_.InstanceId -KeyName DEVPKEY_Device_LocationInfo).Data }
```

**Check the profile, then start it:**

```powershell
.\serve.ps1 qwen27-preview -Check     # prints "model qwen3.8-27b = <path>, tp 1" and exits 0
& ".\Brilliance Server.cmd" qwen27-preview -Bus 3  # serve on the card at PCI bus 3
```

- It is ready at `server: listening on http://127.0.0.1:8000`. Lines starting `I ` are the log, not errors
  (`W ` warning, `E ` error). Leave the window open and send requests from a second one.
- **`-Bus`** takes one or several buses (`-Bus 3,9`), decimal or hex (`0x20`); a machine with one discrete card
  can leave it out. Give it for multi-card profiles so the server sees exactly the cards it uses.
- **`-Background`** starts it without a window: `$server = .\serve.ps1 qwen27-preview -Bus 3 -Background`
  returns its process ID; the log is `radiance-<profile>.log` (or `-Log <file>`).
- **`-WhatIf`** prints what a start would do and starts nothing. `-Env NAME=VALUE` sets a runtime variable for
  one start.
- **Profiles:** every profile's context, requests at once, speculation and KV cache are in
  [PREVIEW.md, "The profiles"](win/PREVIEW.md#the-profiles); every setting is in [REFERENCE.md](REFERENCE.md).
  Context and requests at once share one KV cache, so not every request can be full length at once; the
  startup log gives the real figure (`kv cache ... tokens`).
- **Leave `p2p:` at `auto`** in your own profiles: Windows gives these cards no peer-to-peer access, and
  `p2p: on` refuses to start.
- The dashboard is at `http://127.0.0.1:8000/`, the terms of use at `/terms`.

### 5. Send a first request

From a second PowerShell window, for `qwen27-preview` (another profile: use the name `/v1/models` lists):

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health                 # status ok, the model resident
(Invoke-RestMethod http://127.0.0.1:8000/v1/models).data.id    # the model's name in the API: qwen3.8-27b
$body = @{
  model = 'qwen3.8-27b'
  messages = @(@{ role = 'user'; content = 'Say hello in five words.' })
  enable_thinking = $false
  max_tokens = 64
} | ConvertTo-Json -Depth 10
(Invoke-RestMethod http://127.0.0.1:8000/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

- **Qwen3.8 thinks first** unless told not to (`enable_thinking = $false`), and the reasoning counts against
  `max_tokens`: too small a limit returns an empty answer with `finish_reason` `length`.
- **Streamed:** use `curl.exe` (in Windows PowerShell `curl` is `Invoke-WebRequest`, which cannot stream):

  ```powershell
  $body = @{ model = 'qwen3.8-27b'; messages = @(@{ role = 'user'; content = 'Count from one to ten.' }); stream = $true; enable_thinking = $false; max_tokens = 100 } | ConvertTo-Json -Depth 10
  $body | curl.exe -sN http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" --data-binary "@-"
  ```

- **A tool call, round trip:** the model asks for a tool, you run it, and send the result back with the call's `id`:

  ```powershell
  $tools = @(@{ type = 'function'; function = @{
    name = 'get_time'; description = 'The current time in a city'
    parameters = @{ type = 'object'; properties = @{ city = @{ type = 'string' } }; required = @('city') } } })
  $req = @{ model = 'qwen3.8-27b'; tools = $tools; enable_thinking = $false; max_tokens = 300
            messages = @(@{ role = 'user'; content = 'What time is it in Paris? Use get_time.' }) }
  $r = Invoke-RestMethod http://127.0.0.1:8000/v1/chat/completions -Method Post -ContentType 'application/json' -Body ($req | ConvertTo-Json -Depth 10)
  $call = $r.choices[0].message.tool_calls[0]
  $call.function.name; $call.function.arguments                              # get_time {"city":"Paris"}
  $req.messages += $r.choices[0].message                                     # the assistant's tool call
  $req.messages += @{ role = 'tool'; tool_call_id = $call.id; content = '14:05' }   # the tool's result
  (Invoke-RestMethod http://127.0.0.1:8000/v1/chat/completions -Method Post -ContentType 'application/json' -Body ($req | ConvertTo-Json -Depth 10)).choices[0].message.content
  ```

- **Pictures and video** go in Chat Completions as `image_url` and `video_url` content parts.

#### Connect a client

| Setting | Value |
|---|---|
| OpenAI-style base URL (OpenAI SDKs, Open WebUI, OpenCode and most agents) | `http://127.0.0.1:8000/v1` |
| Anthropic-style base URL (the Anthropic SDK, and clients that add `/v1/messages` themselves) | `http://127.0.0.1:8000` |
| Model | the name `/v1/models` lists: `qwen3.8-27b` for the Qwen3.8-27B profiles |
| API key | none, unless the server was started with one ([step 7](#7-serve-the-local-network)); a client that insists on a key can be given any text, such as `none` |

The routes are `/v1/chat/completions`, `/v1/responses` and `/v1/messages`. A Messages client given the
OpenAI-style base sends to `/v1/v1/messages`, which answers 404. **Open WebUI** connects as an OpenAI API
connection. **OpenCode** was checked with this `opencode.json` in the project folder:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "brilliance/qwen3.8-27b",
  "provider": {
    "brilliance": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Brilliance",
      "options": { "baseURL": "http://127.0.0.1:8000/v1", "apiKey": "none" },
      "models": {
        "qwen3.8-27b": { "name": "Qwen3.8-27B IQ4R-L-V4", "tool_call": true, "reasoning": true,
                         "limit": { "context": 32768, "output": 4096 } }
      }
    }
  }
}
```

Other clients have not been checked; any that lets you set the base URL and model name may work.

### 6. Stop it

- **Ctrl-C** in its window: the server stops taking requests, lets those in flight finish (30 s by default,
  `drain-timeout:` under `scheduler:`), releases the card and exits.
- **A background server:** `.\tools\stop-server.ps1 -ProcessId $server` sends Ctrl-Break, the same drain.
- **Never end it from Task Manager** while it works: a GPU process killed mid-work has taken the driver down.
  A server that stops making progress can be read with `bin\brl-stacks.exe` (`tools\STACKS.md`).
- A four-card stop mid-prefill takes up to the drain time and one step; a request still open then gets 429
  ([known issue 12](win/SUPPORT.md#known-issues)).
- **Reload the YAML** without a restart: `tools\reload-server.ps1 -ProcessId <pid>` or `POST /admin/reload` (with the
  API key or the operator key).
  Model changes reload; a change to `server:` or `cards:` needs a restart.

### 7. Serve the local network

The shipped profiles listen on loopback (http://127.0.0.1:8000) with no key. To serve the network, use `-Listen` (or
`host:` under `server:`):

```powershell
$env:MY_KEY = Read-Host 'API key'                                 # set the key in this window first
.\serve.ps1 qwen27-preview -Listen 0.0.0.0 -ApiKey env:MY_KEY   # every IPv4 interface; requires the key MY_KEY holds
.\serve.ps1 qwen27-preview -Listen 0.0.0.0 -ApiKey off          # every IPv4 interface, no key
```

- **`-ApiKey`** takes `off` or `env:NAME`; a key itself is refused on the command line. Requests carry it as
  `Authorization: Bearer <key>` or `X-Api-Key: <key>`. Health probes, the dashboard page and the terms stay
  open without it.
- **The key is one secret for every role:** whoever holds it is the operator (model loads, `/admin/reload`,
  `/diagnostics`, the fleet view, resets, file paths). Give it only to people you would let run the server.
- **Without a key, anyone who can reach the port** can run every model in the profile (loading it if needed),
  read the telemetry (`/metrics`, `/stats`, `/sessions` and the like) and use the Sandbox chat. The server
  warns about this at startup.
- **Guarded reads and changes require credentials even on loopback.** For diagnostics, paths, loads and unloads (the
  Sandbox's Start and Stop), reloads, cache resets, LoRA and control vectors, set an API key or configure an operator key
  with `operator-key-env:` under `server:`. Give the environment variable name, keeping its value private.
- **A web page on another origin** needs its origin listed under `server:`, for example
  `cors-origin: [http://127.0.0.1:3000]`. Without a key, pages on any other site are refused.
  A listed page that opens a WebSocket (`/v1/realtime`, `/v1/audio/speech/stream`) also needs an API key.
  The dashboard and programs that are no browser are not affected.
- **The firewall rule is yours to add:** inbound TCP for the port, from the local subnet, on the Private
  profile only.
- **Behind a reverse proxy, set a key,** and have the proxy pass the client's `Host` header unchanged (nginx:
  `proxy_set_header Host $host;`); otherwise a remote client can look local and read the fleet status and file
  paths. TLS belongs at the proxy.
  [docs/GUIDE-BRILLIANCE.md](docs/GUIDE-BRILLIANCE.md#security-the-api-key-guide-66) ("Security") has the
  details.
- **Adopt terms of use before serving other people.** Some model licences (LTX-2.5's, SDXL's) require you to
  pass their use restrictions on. The server shows [win/TERMS-OF-USE.md](win/TERMS-OF-USE.md) at `/terms`, a
  template carrying them: copy it, make it yours, and set `terms-file:` under `server:` to your copy. It is
  not legal advice.

### 8. Optional: run as a Windows service

The LocalSystem service is a **preview**: setup, dry runs and console-mode checks are tested; an
elevated install, graceful stop, boot and recovery are not yet verified. Unpack into a folder only
administrators can change (such as `C:\Program Files\Brilliance`; `-Install` refuses others), review
`.\serve.ps1 <profile> -Install -WhatIf`, then run `-Install` in an elevated PowerShell. Use full model paths:
the service works from its YAML copy under `%ProgramData%\Brilliance`. Steps and limits:
[SERVICE.md](win/SERVICE.md).

### Updating

```powershell
.\serve.ps1 -Update -WhatIf      # what an update would do; nothing is downloaded or changed
.\serve.ps1 -Update              # the newest release on your channel (stable unless you chose otherwise)
.\serve.ps1 -Update -Rollback    # back to the version you had before (again: forward)
```

**Stop every server from this folder first**, the service too if `-Install` made one. `-Update` refuses while
one runs; it never stops one for you.

**How it updates:**

1. It fetches the release's ZIP and the `.sha256` published beside it from GitHub and checks the ZIP against
   it before anything is unpacked. An elevated update also requires a matching SHA-256 digest
   from GitHub's release API and ignores test feed overrides. A failed check leaves the install unchanged.
2. It unpacks the new version beside the one you run, in `versions\<version>\`, and checks every file
   against the package's `MANIFEST.json`.
3. It switches the `current` link to the new version.

If it is interrupted at any point, the version you had keeps running; run `-Update` again. Your models are
not in this folder and are never touched. The active and the previous version are kept, and older ones
are deleted.

**Version names.** Releases after 0.4.6 are named by the day they ship, `YYYY.MM.DD` (for example
`2026.12.14`, tag `v2026.12.14`, `Brilliance-2026.12.14-<sha>-win64.zip`). `-Update`, the launch notice and
the desktop app's Updates page, in 0.4.6 too, rank every such release above 0.4.6 and offer it as newer.

**The folder after an update.** Keep opening the desktop or server launcher from the same folder.

| In the folder | What it is |
|---|---|
| `versions\<version>\` | each kept version, whole, as its ZIP unpacks |
| `current` | a link to the active version |
| `Brilliance Desktop.exe` and `Brilliance Server.cmd` | stable desktop and API launchers that follow the active version |
| `serve.ps1` | a small script that runs `current\serve.ps1` with your arguments |
| `bin\`, `tools\`, `libexec\brilliance\`, `share\radiance\` | reached through links: the bin, tools, libexec and share folders link into `current`, so `tools\stop-server.ps1` and the rest work as before |
| `user\` | yours: `profiles\` and `settings.json`, kept across updates |

**The first update of an unzipped folder** turns it into that layout:

- Your profiles, new or edited, are copied to `user\profiles\`. An edited one keeps being used instead of the
  packaged profile of that name; delete it there to use the new version's.
- The package's files are copied to `versions\<this version>\` (for `-Rollback`), and the new version is
  fetched and checked.
- Up to the switch, the folder works exactly as before. After it, the package files you did not change are
  deleted from the folder. A file you changed is kept and named in the output, and an edited `serve.ps1`
  is kept as `serve.ps1.yours`. Anything else you keep in the folder (logs, notes) stays where it is.

**From 0.4.1 or older:** those versions have no `-Update`. Unzip the new version into a new folder as in
[step 2](#2-get-the-package), copy your `user\` folder if you have one, and put any other custom
profiles into the new `user\profiles\`. Run `-Setup` in the new folder to save settings such as
your model folder and port. Keep the old folder if you want to switch back to it. From then on,
`-Update` updates the new install.

**The notice.** When a newer release is on your channel, a start prints one line:
`Brilliance <version> is available: serve.ps1 -Update`.

- The check asks GitHub at most once a day, in the background while a server starts. It never delays a
  start, it is silent offline, and it never downloads anything.
- To turn it off, set `BRILLIANCE_NO_UPDATE_CHECK=1`, or run `.\serve.ps1 -Setup -NoPrompt -UpdateCheck off`.

**Pre-releases:** `-Update -Prerelease` takes one this once, and `-Update -Channel prerelease` saves the
channel. The notice names a pre-release only on that channel.

**Moving the folder:** the links hold full paths. After moving the folder, run
`.\versions\<version>\serve.ps1 -Update` once to repair them.

**Scoop:** each release also produces a Scoop manifest (`scoop update brilliance` updates a Scoop install, and
`-Update` refuses there). The bucket is not published yet.

### Serving on the CPU

```powershell
& ".\Brilliance Server.cmd" minicpm5-2b-1card -Cpu
```

`-Cpu` serves with no GPU, changing nothing in the profile: the host backend only, the CPU kernels
(`libavx,libref`) and no speculative decoding. It takes neither `-Bus` nor `-Device`, and a multi-model
profile keeps only its one-card models. Without `-Cpu`, a start that would leave the server no card is refused.
MiniCPM5-2B IQ8R is **preview** on the CPU, at a fraction of a card's speed; EmbeddingGemma 2 also runs there
([known issues 4 and 10](win/SUPPORT.md#known-issues)).

### Getting help

- **Issues:** [github.com/adamczhang/Brilliance/issues](https://github.com/adamczhang/Brilliance/issues);
  check [win/SUPPORT.md](win/SUPPORT.md)'s known issues first.
- **Include:** the release (version or `MANIFEST.json` commit), the Adrenalin driver version, the cards
  and `-Bus`, the profile and your changes to it, the exact command (key removed), and the server's log.
- **A server that stopped making progress:** run `bin\brl-stacks.exe` on it before stopping it
  (`tools\STACKS.md`) and attach the output.
- **Upstream Radiance** ([codeberg.org/StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance))
  is for problems that also happen on its Linux build.

## Supported models

The [recommended models table](#recommended-models) gives the 5,000-token decode rates and R9700 test settings.
See [win/SUPPORT.md](win/SUPPORT.md) for status definitions. Each model’s memory, limits and measured speed are listed in
[win/SUPPORT.md, "At a glance"](win/SUPPORT.md#at-a-glance) and
[Models and card counts](win/SUPPORT.md#models-and-card-counts); what is refused:
[Not supported and refused](win/SUPPORT.md#not-supported-and-refused). "One process a card" is
[process per card](win/SUPPORT.md#one-process-a-card-process-per-card). It can help when a larger pinned pool avoids streaming.

| Model | Status | Profiles (cards) |
|---|---|---|
| MiniCPM5-2B IQ8R | **Qualified**; **Preview** on the CPU | `minicpm5-2b-1card` (1) |
| Qwen3.8-27B IQ4R-L-V4 | **Qualified** | `qwen27-preview` (1, recommended) |
| Qwen3.8-27B IQ8R-V4 | **Soak-clean** | `qwen27-iq8r-1card` (1), `qwen27-iq8r-2card` (2, recommended) |
| Qwen3.8-Flash-Next IQR-V4 | **Supported** on 2 and 4; **Runs**: 512K; **Preview** on 1 | `flashnext-2card` (2, recommended), `flashnext-4card` (4, recommended), `flashnext-2card-512k` (2), `flashnext-1card` (1) |
| Inkling 2 Mini IQ4R-V4 | **Preview** | `inkling2-mini-iqr-v4-1card` (1, recommended); `inkling2-mini-iqr-v4-1card-16g` (1, 16 GB cards) |
| Gemma 4 31B a4, Gemma 4 12B i8g | **Qualified** | `gemma4-31b-1card`, `gemma4-12b-1card` (1) |
| Qwen3.6-35B-A3B IQ8R | **Qualified** | `qwen36-35b-2card` (2, recommended) |
| Nemotron 3.5 Bolt E4B I8G and A4 | **Preview** | `nemotron-bolt-e4b-i8g-1card` (1, recommended), `nemotron-bolt-e4b-a4-1card` (1); `nemotron-bolt-e4b-i8g-1card-16g` (1, 16 GB cards) |
| Nemotron 3.5 Bolt 74B-A9B W4A8 | **Preview** | `nemotron-bolt-74b-2card` (2, recommended) |
| Nemotron Cascade 3 30B IQ6R and IQ4R-V4 (new) | **Preview** | `nemotron-cascade-3-30b-iq6r-1card` (1, recommended), `nemotron-cascade-3-30b-iq4r-1card` (1) |
| Ornith 1.5 9B IQ8R | **Preview** | `ornith-1.5-9b-1card` (1, recommended); `ornith-1.5-9b-1card-16g` (1, 16 GB cards) |
| Ornith 1.5 35B-A3B W4A8 | **Preview** | `ornith-1.5-35b-1card` (1, recommended); `ornith-1.5-35b-1card-16g` (1, 16 GB cards) |
| Ornith 1.5 122B W4A8 + DFlash2 | **Preview** | `ornith-1.5-122b-4card` (4, recommended) |
| Relic-Y2K-20B-Chat (ChatY2K) | **Preview** | `relic-y2k-20b-iq8r-v4-1card` (1, recommended), [IQ8R-V4 setup](win/SUPPORT.md#relic-y2k-20b-chat) |
| NemoSand Nano H385 Q8_0 | **Preview** | `nemosand-nano-2card` (2), joined file, fixed MTP3 and eight text slots; `nemosand-nano-2card-long` (2) for long prompts; `nemosand-nano-4card` (4) |
| NemoChonk Flash pruned IQ3R GPTQ | **Preview** | `nemochonk-flash-pruned-iq3r-gptq-4card` (4), text, tools and pictures |
| NemoChonk Flash pruned IQ3R-S | **Preview** | `nemochonk-flash-pruned-4card` (4, recommended), text, tools and pictures |
| DeepSeek 1214 V2 | **Preview** | `deepseek41-4card-pearcenator-v2` (4, recommended), text and pictures |
| NemoChonk Nano 95B-A7B Preview | **Preview** | `nemochonk-nano-iq2r-xl-df2-1card` (1, recommended), `nemochonk-nano-iq2r-xl-df2-2card` (2), `nemochonk-nano-ktq-2card-mtp` (2), [M382](docs/NEMOCHONK.md#nano-ktq-v1-next-m382) `nemochonk-nano-ktq-next-m382-2card` (2, recommended), `nemochonk-nano-ktq-next-m382-4card` (4), `nemochonk-nano-2card` (2), [IQ8R text, pictures and MTP](docs/NEMOCHONK.md) |
| Ling 3.0 Flash Sante W4A8 | **Preview** | `ling-sante-w4a8-2card` (2), `ling-sante-w4a8-4card` (4, recommended) |
| Ling 3.0 Flash Sante EXL3-V3 m300 | **Preview** | `ling-sante-exl3-m300-2card` (2, recommended), `ling-sante-exl3-m300-4card` (4) |
| Qwen4-35B-A3B (IQ4R-V4, IQ8R) | **Preview** | `qwen4-35b-1card-df2` (1, recommended), `qwen4-35b-1card-df2-fixed`, `qwen4-35b-1card-mtp`, `qwen4-35b-1card-16g` (1, recommended for 16 GB cards); `qwen4-35b-2card-df2`, `qwen4-35b-2card-df2-fixed`, `qwen4-35b-2card-df2-fixed-ctl`, `qwen4-35b-2card-df2-fixed-q4p`, `qwen4-35b-iq8r-2card`, `qwen4-35b-iq8r-df2-2card` (2, recommended), `qwen4-35b-iq4r-2card` (2) |
| EmbeddingGemma 2, Qwen3-ASR 1.7B, Nemotron 3.5 Rerank 8B | **Qualified** | `embeddinggemma2-1card`, `qwen3-asr-1card`, `nemotron-rerank-1card` (1) |
| SDXL base 1.0, Qwen-Image 2.1 IQ8R | **Qualified** for generation | `sdxl-1card`, `qwen-image-1card` (1) |
| Ideogram 4.6 Dev IQ8R-V4 | **Qualified** for generation and one-reference editing | `ideogram-46-dev-iq8r-v4-1card` (1) |
| FLUX.3 [klein] IQ8R, Krea 2 Turbo IQ8R (new in 0.4.0) | **Preview** | `flux3-klein-1card`, `krea2-turbo-1card` (1) |
| Muse Glimmer 30B IQ8R + DFlash (new in 0.4.0) | **Preview** | `muse-glimmer-30b-2card` (2, recommended) |
| Muse Glimmer 1.5 30B KTQ-v1 m500 and h650 + DFlash2 (new) | **Preview** | `muse-glimmer-1.5-30b-ktq-1card` (1), `muse-glimmer-1.5-30b-ktq-2card` (2) |
| Muse Glimmer 1.5 30B KTQ-v1 h700 + DFlash2 (new) | **Preview** | `muse-glimmer-1.5-30b-ktq-2card-h700` (2) |
| Muse Glimmer 1.5 30B KTQ-v1 M555 + DFlash2 | **Preview** | `muse-glimmer-1.5-30b-ktq-2card-m555` (2) |
| Muse Glimmer 1.5 30B KTQuant v2.2 M595 + DFlash2 | **Preview** | `muse-glimmer-1.5-30b-ktq-1card-m595` (1, recommended), `muse-glimmer-1.5-30b-ktq-2card-m595` (2, recommended) |
| Muse Glimmer 1.5 30B IQ8R + DFlash2 (new) | **Preview** | `muse-glimmer-1.5-30b-2card` (2) |
| Muse Glimmer 1.5 30B U5 + DFlash2 (new) | **Preview** | `muse-glimmer-1.5-30b-u5-1card` (1) |
| LTX-2.5 distilled IQ8R | **Qualified** for standalone jobs with `h264_mf` | `ltx-2.5-1card` (1) |
| DeepSeek-V4.1-Flash-1214 (IQR-V4 u2fast) | **Runs** with one process per card. [TP4 settings and measurements](win/SUPPORT.md#deepseek-v41-flash-1214-iqr-v4-u2fast). Threaded profile unverified | `deepseek41-4card-wave4` (4), `deepseek41-4card-heat36` (4), `deepseek41-4card-pool36` (4), `deepseek41-2card` (2, recommended), `deepseek41-2card-oneproc` (2) |
| Hy4.1 Flash INT4 with DFly2.1 | **Preview** | `hy41-4card` (4) |
| [Hy4.1 Flash IQR-V4 4.66 bpw V2](win/SUPPORT.md#hy41-flash-iqr-v4) | **Preview** | `hy41-iqr-4card` (4, recommended) |
| Hy4.1 Flash KTQ M350 | **Preview** | `hy41-ktq-2card` (2, recommended), `hy41-ktq-4card` (4) |
| Hy4-flash EXL3-V3 m410 and m300 (new in 0.4.1) | **Preview** | `hy4-4card-m410` (4, recommended); `hy4-2card-m300` (2), `hy4-2card-m300-batch2048` (2, recommended, smaller prefill batches) |
| Hy4-flash IQR-V4 u3 and u4 | **Preview** | `hy4-4card-dfly-u4` (4); `hy4-2card` (2) |
| ERNIE-5.5-Flash-Preview | **Preview**, four cards only | `ernie55-4card-ppc` (4, one process a card, faster), `ernie55-4card` (4); runs as its own server, not in the Sandbox |
| ERNIE-5.5-Flash-Preview IQ3R-S + DSpark (new in 0.4.1) | **Preview**, four cards only | `ernie55-4card-iq3rs-ppc-dspark` (4, one process a card, recommended), `ernie55-4card-iq3rs-dspark` (4, one process); runs as its own server, not in the Sandbox |
| ERNIE-5.5-Flash-Preview, eniga's IQR-V4 (new in 0.4.1) | **Preview**, two cards | `ernie55-2card-iqr` (2, one process, DSpark on, recommended). Requires eniga's `ernie55-chat-template.jinja`. Use a separate server outside the Sandbox |
| ERNIE-5.5-Flash-Preview, Changlang1's u21 (new in 0.4.6) | **Preview**, two cards | `ernie55-u21-2card` (2, one process, DSpark on); runs as its own server, not in the Sandbox |
| GLM-5.3-Flash IQR-V4 | **Preview**, four cards only | `glm53-flash-4card-ppc-decode-mtp` (4, recommended, native MTP and pictures), `glm53-flash-4card-ppc-decode` and `glm53-flash-4card-ppc` (4, pictures in RAM), `glm53-flash-4card` (4, vision on the cards) |
| GPT-OSS 120B IQ4R-V4 | **Preview** on four cards | `gpt-oss-120b-iq4r-v4-4card` (4, recommended, 32K context and Harmony tools) |
| Mistral Medium 3.5 128B Q4_K_M and Q4_K_S + EAGLE (new in 0.4.1) | **Preview**, four cards only | `mistral-medium-35-4card`, `mistral-medium-35-4card-eagle`, `mistral-medium-35-4card-q4ks-eagle`, `mistral-medium-35-4card-vision` (4) |
| Ministral 3 3B Instruct bf16 (converted yourself) | **Runs** | `ministral3-3b-1card` (1) |
| Swift-1.5-Qwen3.8-Flash-Next (frank8465's `-tier-l`, `-tier-s`) | **Not run**: not yet tested on Windows | none |
| Other upstream models | **Not run** | none |

Four community conversions (uncensored or abliterated; no shipped profiles) were loaded and checked on Windows:
[Community containers tested on Windows](win/SUPPORT.md#community-containers-tested-on-windows).

## Deprecated and unsupported models

Use the replacements in the last column for these deprecated or unsupported files and profiles (no
conversion needed). `serve.ps1` recognises unsupported models by file name, repository or header before loading
anything, and names the replacement; a removed profile name gets the same answer, and `-Fetch` refuses them
before any download.

| What you have | Not served since | Use instead |
|---|---|---|
| Inkling 2 Mini IQ8R: `inkling-2-mini-iq8r.rad` from `StillDeadcode/inkling-2-mini-iq8r` (int8 experts). 0.3.1's profile `inkling2-mini-1card` | 0.3.2 (Radiance 2.3) | `inkling-2-mini-iq4r-v4.rad` (14.43 GiB) from [`StillDeadcode/inkling-2-mini-iq4r-v4`](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4), profile `inkling2-mini-iqr-v4-1card`: `.\serve.ps1 inkling2-mini-iqr-v4-1card -Fetch -Bus <bus>` fetches, checks and serves it |
| Inkling 2 Mini with DSpark: `inkling2-mini-i8-vl-dspark.rad` from `gostar77/inkling2-mini-i8-dspark-radiance` (NVFP4 experts and the release's DSpark drafter). 0.3.1's profile `inkling2-mini-dspark-1card` | 0.3.2 (Radiance 2.3) | The same IQ4R-V4 file and profile |
| Any other Inkling 2 container that carries the release's DSpark drafter (`draft.model_type inkling2_dspark` in what `rad-info` prints) | 0.3.2 (Radiance 2.3) | The same IQ4R-V4 file and profile |
| Brilliance 0.2.2's Qwen3.8-27B containers: `qwen3.8-27b-exl3-6.00bpw-plain.rad` (EXL3), `qwen3.8-27b-fp8.rad` (FP8). 0.2.2's profiles `qwen3.8-27b-exl3`, `qwen3.8-27b-fp8`, `qwen3.8-27b-iq8r` | 0.3.0 | [`StillDeadcode/qwen3.8-27b-iqr-v4`](https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4): `qwen3.8-27b-iq4r-l-v4.rad` (17.42 GiB) with `qwen27-preview`, or `qwen3.8-27b-iq8r-v4.rad` (27.58 GiB) with `qwen27-iq8r-1card` or `qwen27-iq8r-2card` |
| Qwen's block-FP8 checkpoint `Qwen/Qwen3.8-27B-FP8`, and any other checkpoint folder whose `config.json` says `quant_method: fp8` with 128 x 128 blocks | 0.3.0 | For Qwen3.8-27B, the containers in the row above. For another model, its published IQ8R or IQR-V4 `.rad`, or a conversion with an IQ8R recipe (`bin\rad-convert.exe`, CPU only on Windows) |
| Brilliance 0.2.2's Qwen3.8-Flash-Next containers: `qwen3.8-next-flash-fp8-iq4r-moe.rad` and `qwen3.8-next-flash-uncensored-fp8-iq4r-moe.rad`. 0.2.2's profiles `flashnext`, `flashnext-standard`, `flashnext-uncensored`, `flashnext-tp4`, `flashnext-tp2x2` | 0.3.0 | `qwen3.8-next-flash-iqr-v4.rad` (113.32 GiB) from [`StillDeadcode/qwen3.8-next-flash-iqr-v4`](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4), profile `flashnext-2card` (two cards) or `flashnext-4card` (four) |
| Brilliance 0.2.2's DeepSeek-V4.1 profiles `deepseek41`, `deepseek41-tp4`, `deepseek41-tp2x2` | 0.3.0 | Use `deepseek41-4card-wave4` (4), `deepseek41-2card` (2) with `deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad` and its matching template. |
| Brilliance 0.2.2's GLM-5.3-Flash MXFP4 container `glm-5.3-flash-mxfp4.rad`. 0.2.2's profile `glm53-flash-tp4` | 0.3.0 | `glm53-flash-iqr-v4.rad` (158.94 GiB) from [`animusnull/glm-5.3-flash-iqr-v4`](https://huggingface.co/animusnull/glm-5.3-flash-iqr-v4) with `glm53-flash-4card-ppc` or `glm53-flash-4card` (four cards) |
| Brilliance 0.2.2's Gemma 4 26B-A4B FP8 container `gemma4-26b-a4b-dflash-fp8.rad`. 0.2.2's profile `gemma4-26b-a4b-fp8` | 0.3.0 | No Gemma 4 26B-A4B profile. The profiled Gemma 4 models are `gemma4-31b-a4.rad` (`gemma4-31b-1card`) and `gemma4-12b-i8g.rad` (`gemma4-12b-1card`) |
| A `.rad` of an older format version (from Radiance before 2.x) | 0.3.0 | The model's current container from its repository |
| DeepSeek-V4.1-Flash-1017 UD-IQ1_S | Deprecated in 2026.12.17 | Use `deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad` and `deepseek41-1214-minja.jinja` from `Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD` with `deepseek41-2card` or `deepseek41-4card-wave4`. |
| mikoskinen's EXL3 DeepSeek-V4.1-Flash-1017 container: `deepseek-v4.1-flash-1017-exl3-2.25bpw.rad` from `mikoskinen/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw-rad` | 0.3.3 (Radiance 2.4) | Use the current 1214 model and template listed above. Radiance removed format-14 support. |

Radiance also refuses any container whose weights are block FP8, MXFP4, M2XFP4 or ParoQuant
([win/SUPPORT.md](win/SUPPORT.md#find-your-model-file)), except ERNIE-5.5's MXFP4 routed experts and the MXFP4
in the published DFlash2 drafters. GGUF files and other engines' formats are not served. Layouts that do not
fit, such as ERNIE-5.5 and GLM-5.3 on two cards: [Not supported and refused](win/SUPPORT.md#not-supported-and-refused).

## Feature parity

For Radiance v2.13.0 feature coverage on Windows, see [win/SUPPORT.md, "Upstream features"](win/SUPPORT.md#upstream-features).

| Radiance feature | On Windows |
|---|---|
| Chat Completions, Responses, Messages; streaming; tools; reasoning | **Yes**: qualified on Qwen3.8-27B; Open WebUI and OpenCode tool round trips pass |
| Grammars and structured output (`response_format`); `/v1/completions`, `/completion`, `/infill` | **Yes**, not qualified. GBNF on chat is refused on Qwen3.8 (use `response_format`) |
| Pictures and video in requests | **Yes**, through the bundled FFmpeg ([H.264](#h264)) |
| Audio in requests; transcription and realtime | **Yes**: EmbeddingGemma 2; Qwen3-ASR 1.7B |
| Embeddings; rerank | **Yes**: EmbeddingGemma 2 (also on the CPU); Nemotron 3.5 Rerank 8B |
| Image generation | **Yes**: SDXL base 1.0, Qwen-Image 2.1 and Ideogram 4.6 Dev (qualified). FLUX.3 [klein] and Krea 2 Turbo (preview) |
| Video generation | **Qualified with `h264_mf`** (LTX-2.5 distilled); `h264_amf` not yet. MP4s are marked AI-generated |
| Speech synthesis (TTS), music generation | **Not supported**: `/v1/audio/speech` answers 501 |
| Multi-model fleet, routing, reload, model switching | **Yes**; the Sandbox fleet is preview. A fleet on more than one card needs `gpu-memory-mib` on each model |
| Parking (HIP virtual memory) | **Partial**: on with exactly one device visible |
| Prefix cache, checkpoint snapshots, agent replay | **Yes** |
| Speculation (DFlash2, MTP) and drafting options | **Yes**; `draft-suffix` can change greedy text at near-ties |
| Control vectors | **Yes**, not qualified |
| Tensor parallel, 2 and 4 cards | **Partial**: per model in [Supported models](#supported-models) |
| Peer-to-peer between cards | **Not on Windows**: collectives go through pinned host memory (`p2p: auto`) |
| Dashboard; diagnose mode | **Yes**; card load and power need AMD ADL |
| `rad-convert` | **Partial**: CPU only, `--gpus` refused |
| `rad-export` (finetune to container) | **Yes**, with Python 3 ([What you need to run it](#what-you-need-to-run-it)) |
| Model fetch by repository id | **Yes** (`hfget.ps1`) |
| Windows service (LocalSystem) | **Preview** ([SERVICE.md](win/SERVICE.md)) |
| `--ngram-placement ram=DIR` | **Partial**: device tests pass; not run end to end |
| Plugin SDK, out-of-tree plugins | **Partial**. A source build provides [Brilliance SDK ABI 2](docs/PLUGIN.md) (Radiance ABI 53). Rebuild external DLLs with this SDK. |
| [Radiance Looper](docs/LOOP.md) | **Preview on RDNA4**. Flash-Next repeats layers 16–31. [HC-Cascade](docs/HC-CASCADE.md) adds a second expert hop during Qwen4 reasoning. |
| [OpenCast](REFERENCE.md#radianceopencast) | Custom GPU profiles require a matching bundle and shim. The TTC gateway is excluded. |
| New in Radiance 2.4 and 2.6 (rotated 4- and 6-bit KV caches, `kv-host-tokens`, `pool`, Raon-1 mini, disaggregated prefill, `checkpoint-dir`, `prefix-cache-save` and more) | **Built, not run** on Windows cards |
| New in Radiance 2.12 (MiniCPM5-15B-A2.5B MoE, `prefix-cache-ttl-stop`, `prefill-tail-64`, `park: weights`, `edit-lora`) | **Built, not run** on Windows cards |
| Tensor parallel on 3 and 8 cards ([docs/TP3.md](docs/TP3.md)) | **Not run**: no three-card profile; the test machine has four cards |
| Streaming KV ([docs/KV-STREAMING.md](docs/KV-STREAMING.md)), LoRA adapters beside the base model, decisions (`/v1/systemone`, `/v1/decisions`), 3-D shapes | **Not run on Windows** |
| Linux `scripts/` | See `win/tools` for Windows tools. The ZIP targets `gfx1201` and `gfx1200`. The [RX 7900 source build](#rx-7900-source-build) targets `gfx1100`. |

[RADIANCE-README.md](RADIANCE-README.md) and upstream's guide ([docs/GUIDE.md](docs/GUIDE.md)) are upstream's,
measured on Linux. A feature they describe that this table does not list has not been run on Windows.

## From Brilliance 0.2.2

- **Models:** 0.2.2's containers do not load ([Deprecated and unsupported models](#deprecated-and-unsupported-models)
  names each one's replacement).
- **Configuration:** a YAML file (`--config`), as upstream's; `serve.ps1 <profile>` replaces 0.2.2's launcher
  flags, and `--check` validates a file without loading it.
- **Service (preview):** `serve.ps1 -Install` uses a YAML profile ([SERVICE.md](win/SERVICE.md)).
- **Stopping:** Ctrl-C / Ctrl-Break drain, as before; never end a working server from Task Manager.

## Dependencies

### What the package bundles

The [third-party index](win/licenses/THIRD-PARTY.md) lists each DLL, the libraries built into it, its licence
and its source; the engine's own third-party code (cpp-httplib, yyjson, llama.cpp and the rest) is in
[NOTICE](NOTICE).

| In `bin\` | What it is | Licence |
|---|---|---|
| `amdhip64_7.dll`, `amd_comgr.dll`, `rocm_kpack.dll` | AMD's HIP runtime (HIP 7.17.26434), code-object manager and kernel-pack reader, from AMD's ROCm SDK 10.2.0 wheel | [Component licences and Windows HIP distribution terms](#licence-and-credits) |
| `avcodec-62.dll`, `avformat-62.dll`, `avutil-60.dll`, `swresample-6.dll`, `swscale-9.dll` | FFmpeg 8.1.3, Brilliance's own LGPL shared build (vcpkg, [win/ffmpeg](win/ffmpeg/)): picture, video and audio decoding, picture encoding, and H.264 only through the `h264_amf` and `h264_mf` wrappers over AMD's and Windows' encoders; no H.264 encoder implementation ships ([H.264](#h264)) | LGPL-2.1-or-later, linked dynamically |
| `libomp.dll` | LLVM's OpenMP runtime | Apache-2.0 WITH LLVM-exception AND NCSA |
| `vcruntime140*.dll`, `msvcp140*.dll`, `concrt140.dll`, `vccorlib140.dll` | Microsoft's Visual C++ runtime, app-local | Visual Studio Distributable Code |

### What you need to run it

- **The AMD Adrenalin driver** 32.0.32029.2010 (Adrenalin 26.11.2), the tested version.
- **Standard profiles need no Python.** Python 3 is needed for the experimental PP2×TP2 proxy,
  `rad-export` (`bin\rad-export.cmd`, turning a finetune
  into a container with the package's `rad-convert` and recipes; torch and safetensors to fold in a LoRA
  adapter) and for `resolve-stacks.py` (`tools\STACKS.md`). `.\bin\rad-export.cmd --list-recipes` lists the
  recipes.
- `hfget.ps1` uses the `curl.exe` and PowerShell that Windows ships.

### RX 7900 source build

Use a separate checkout for a single Radeon RX 7900 (`gfx1100`). The [build prerequisites](#what-you-need-to-build-from-source)
apply. From the repository root in PowerShell, run

```powershell
.\win\setup.ps1 -GpuTarget gfx1100
.\win\build.ps1 -Flavor hip -GpuTargets gfx1100
```

Setup remembers the target. A fresh setup without a target uses the two RDNA4 chips.
Keep the HIP build folders separate when changing GPU families. Old kernel DLLs can
otherwise remain in the discovery path. This build uses `libr3d` and `libgeneric`.
The RDNA4 model patches and the prebuilt Windows package require RDNA4.

For the Swift IQ8R example below, place the matching
container in your model folder or pass its path with `-Model`. The optional CPU tail
uses AVX-512 VNNI or AVX-VNNI. These settings reproduce the contributor's thread selection
on a 32-thread host. Leave `RADIANCE_CPU_TAIL_CPU0` unset.

```powershell
$env:RADIANCE_CPU_TAIL = '1'
$env:RADIANCE_CPU_TAIL_THREADS = '24'
.\win\serve.ps1 .\win\rdna3\swift-iq8r-512k-c4096.yaml
```

[a935027590](https://github.com/adamczhang/Brilliance/pull/32) reported Qwen4 DFlash2
text generation on a 20 GB RX 7900 XT using an earlier build. Their
[RDNA3 follow-up](https://github.com/adamczhang/Brilliance/pull/40) adds attention
kernels and shares reads of overlapping QSA pages across query rows during prefill.
The contributor compared individual operators on an RX 7900 XT, then built the published
2026.12.18-r2 source for `gfx1100` without patches: all four RDNA3 device tests passed and a short
Qwen4-35B-A3B IQ3R-V4 + DFlash2 generation worked on one card
([report](https://github.com/adamczhang/Brilliance/pull/40#issuecomment-7860402983)).
Multi-card operation remains unverified.

A guard for [#44](https://github.com/adamczhang/Brilliance/issues/44)'s first-token collapse with
Qwen4 IQ3R-S keeps every value slot any query in a sparse QSA row can see, and zeros the unused ones
before the matrix multiply. Host and device tests pass, and the change builds for `gfx1100`.
The reporter [confirmed the fix on an RX 7900 XT](https://github.com/adamczhang/Brilliance/issues/44#issuecomment-7874807350).
The R9700 build does not include `libr3d`.

### What you need to build from source

- **Git.**
- **Visual Studio Build Tools with the C++ workload:** an MSVC toolset and the Windows SDK 10.0.26100.0.
  MSVC 14.51 is the tested toolset; without it `setup.ps1` takes the newest 14.x after it and warns.
- **Everything else is pinned and fetched by [`win\setup.ps1`](win/setup.ps1)** into `.toolchain\`, each
  archive checked against the SHA-256 in the script, and recorded in `.toolchain\toolchain.json`:

| `.toolchain\` | Version |
|---|---|
| `rocm-venv` | ROCm 10.2.0 (TheRock wheels: ROCm's clang, the SDK, and the `gfx1201` and `gfx1200` device libraries) |
| `cmake` | CMake 4.4.5 |
| `ninja` | Ninja 1.13.2 |
| `ffmpeg` | FFmpeg 8.1.3, Brilliance's LGPL shared build ([win/ffmpeg](win/ffmpeg/)), pinned by the zip's SHA-256 |
| `python` | CPython 3.13.18, used only to hold the ROCm wheels |
| `downloads` | the archives themselves, kept so a reinstall needs no network |

## Building from source

From PowerShell, with the build prerequisites [above](#what-you-need-to-build-from-source):

```powershell
git clone https://github.com/adamczhang/Brilliance.git
cd Brilliance
powershell -NoProfile -ExecutionPolicy Bypass -File win\setup.ps1                     # check the machine; fetch the pinned toolchain
powershell -NoProfile -ExecutionPolicy Bypass -File win\build.ps1 -Flavor hip -Test   # the GPU build and its tests
powershell -NoProfile -ExecutionPolicy Bypass -File win\package.ps1                   # build-win\hip -> dist\Brilliance-<version>-<sha>-win64.zip
```

- `setup.ps1 -CheckOnly` reports and changes nothing.
- `build.ps1 -Flavor host` (the default) builds everything that needs no card; `-Flavor hip` the GPU build;
  `-Test` runs the test gate.
- A new GPU build tree compiles a kernel file's two chips side by side, which shortens a full build. A tree
  you already have keeps its old flags until `build.ps1 -Flavor hip -Reconfigure`, which recompiles every
  kernel file once.
- `package.ps1` packages a current build; it does not build. `-BuildDir build-win\host` makes the CPU package.

## Documentation

| | |
|---|---|
| [REFERENCE.md](REFERENCE.md) | every setting: profile YAML keys, script parameters, tool flags and environment variables, with defaults |
| [win/SUPPORT.md](win/SUPPORT.md) | models and card counts, upstream's features on Windows, the known issues, and what changes from 0.2.2 |
| [win/PREVIEW.md](win/PREVIEW.md) | the package's quick start, first requests, client settings, every profile and known limits |
| [win/DASHBOARD.md](win/DASHBOARD.md) | Brilliance Desktop setup, local model management, and the Sandbox |
| [win/SERVICE.md](win/SERVICE.md) | the Windows service preview |
| [win/TERMS-OF-USE.md](win/TERMS-OF-USE.md) | the terms-of-use template the server shows at `/terms` |
| [win/licenses/THIRD-PARTY.md](win/licenses/THIRD-PARTY.md) | every third-party DLL and library in the package, its licence and source |
| [tools/STACKS.md](win/tools/stacks/README.md) | reading a server that stopped making progress (`brl-stacks`) |
| [RADIANCE-README.md](RADIANCE-README.md), [docs/](docs/) | upstream Radiance's README and documentation, unchanged, written for its Linux build. Use [docs/GUIDE.md](docs/GUIDE.md) for the YAML keys and request fields, within the Windows limits in [win/SUPPORT.md](win/SUPPORT.md); in PowerShell, send bodies as in [step 5](#5-send-a-first-request) |

## Licence and credits

Brilliance is a fork of [Radiance](https://codeberg.org/StillDeadcode/radiance), the C++/HIP inference engine
by **Deadcode and the radiance contributors**. The engine, its kernels, its model plugins and the `.rad` format
are theirs; Brilliance adds the Windows port. To support the development of Radiance:
[Patreon](https://patreon.com/StillDeadCode).

- **Licence:** [Apache-2.0](LICENSE), as upstream's. Keep [NOTICE](NOTICE) with any copy or derivative: it
  credits Radiance's authors and lists the third-party code the engine includes.
- **The package's third-party components** carry their own licences. Their texts are in
  [win/licenses](win/licenses/) (in the package, `share\doc\radiance\third_party`), indexed by
  [THIRD-PARTY.md](win/licenses/THIRD-PARTY.md). FFmpeg is under the LGPL (2.1 or later) and linked
  dynamically.
- **AMD's Windows HIP runtime.** The package includes AMD's `amdhip64_7.dll` from the ROCm Core SDK.
  It carries the Windows interop EULA and the open-source component notices. The distribution basis
  for the complete AMD Windows HIP runtime DLL remains unresolved. See
  [AMD's Windows HIP distribution terms](win/licenses/THIRD-PARTY.md#amds-windows-hip-distribution-terms).
- **H.264:** what ships and what does not is in [H.264](#h264) below.
- **Model weights** are not covered by these licences: each keeps the licence of the model it was converted
  from. [PREVIEW.md](win/PREVIEW.md), "What is in this package", lists the served models' licences.
  - **LTX-2.5 (video)** is under Lightricks' LTX-2.x Community License Agreement. Its Hugging Face repository
    is gated: each user accepts the licence there with their own account.
  - Entities with US$10M or more a year in revenue need a paid licence from Lightricks for any use other than
    a Non-Commercial Purpose.
  - Its use restrictions (section 4 and Attachment A) cover the videos too, and must be passed on to anyone
    you serve.
  - Generated videos must be disclosed as machine generated. Brilliance marks each MP4 so in its metadata;
    keep that marking.
  - [win/TERMS-OF-USE.md](win/TERMS-OF-USE.md), the template the server shows at `/terms`, carries the use
    restrictions to pass on ([Serve the local network](#7-serve-the-local-network)).
  - **Hy4-flash** is under Tencent's Hy License 1.0, derived from Apache 2.0: a Model-as-a-Service business
    with more than US$50 million a year in revenue, or a product with more than 100 million monthly active
    users, needs a separate licence from Tencent first; use solely for internal purposes is excepted.
  - **Mistral Medium 3.5** is under Mistral AI's Modified MIT License: a company whose monthly revenue
    (or that of the user's employer) exceeded US$20 million in the preceding month gets no rights to the
    model or its derivatives, and needs a commercial licence from Mistral AI. Copies keep the attribution
    and permission notices. The published containers are imports of bartowski's GGUF files, not Mistral AI
    releases.
- **The Hy4-flash port** (its architecture, kernels and the scheduler, placement and drafting work that came
  with it) comes from [Code000-211/RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash), a
  radiance fork by Code000 and its contributors, under Apache-2.0; [NOTICE](NOTICE) records it.
- **The ERNIE-5.5 engine work** (0.4.6: its kernel library `libr4d_ernie55` with the fused HCA and DSA kernels, the coupled DSpark walk, the pipelined
  prefill (an opt-in here) and `--draft-expert-placement vram`) comes from
  [Code000-211/RadianceErnie55](https://github.com/Code000-211/RadianceErnie55), a radiance fork by Code000
  and its contributors, with pull requests by **Pearcenator**, under Apache-2.0; [NOTICE](NOTICE) records
  it. The `ernie55-u21` container is **Changlang1**'s.
- **The optional Qwen4 kernels** come from [Code000-211/RadianceQwen4](https://github.com/Code000-211/RadianceQwen4)
  (Apache-2.0). [NOTICE](NOTICE) records the changes in `libr4d_qwen4`.
- **The optional OpenCast steering plugin** (`opencast` and `ocast_cli.py`) comes from
  [Code000-211/RadianceOpenCast](https://github.com/Code000-211/RadianceOpenCast) (Apache-2.0, ported
  from commit `4e0b5bf0`). [NOTICE](NOTICE) records the Windows changes.
- **The Radiance Looper** comes from [adamczhang/Radiance-Looper](https://github.com/adamczhang/Radiance-Looper)
  (Apache-2.0, ported from commit `51df99a0`), built on Radiance by **StillDeadcode and the radiance
  contributors**. Its adapters are their authors': **alesha-pro**'s
  [Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) (MIT) and
  **0xBakeer**'s [HC-Cascade v4.0](https://huggingface.co/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B) (Apache-2.0).
  The Qwen4 profile's DFlash2 drafter is **RadixArk**'s. [NOTICE](NOTICE) records them.
- **The KTQ kernels and architecture plugins** (`ktqi`, `qwen4_ktq`, `bailing_ktq`, `museglimmer_ktq`,
  `nemochonk_ktq`, `libr4d_museglimmer`, `libr4d_nemochonk`, `libr4d_bailing`) come from
  [ktquant/radiance-ktq](https://git.radiance.stilldeadco.de/ktquant/radiance-ktq) (Apache-2.0) by **keptn42** and **Hero422**, including V1-Next HEPH, built on
  **Hero422**'s EXL3-V3 quantisation stack and RDNA4 dense kernels; its trellis decode implements
  exllamav3's format (MIT). [NOTICE](NOTICE) records it.
- **The experimental PP2×TP2 pipeline** comes from **hugypufy**'s radiance fork, branch `pp2xtp2`
  ([codeberg.org/hugypufy/radiance](https://codeberg.org/hugypufy/radiance), Apache-2.0).
- **NemoSand** adapts [RNA4219's M4-Sparse adapter](https://github.com/RNA4219/NemoSand)
  using keptn42's KTQ Nano backbone and the DeepSeek 1214 Q8_0 table from Unsloth.
  The [MITNC-1.0 notice and exclusion](win/licenses/NemoSand.LICENSE) apply to NemoSand.
  See the [combined model terms](win/PREVIEW.md#model-licences) and `/terms/licenses/nemosand`.
- **The NemoChonk Nano plugin** comes from **hazyumps**'s radiance fork, branch `mistrallarge5`
  ([codeberg.org/hazyumps/radiance](https://codeberg.org/hazyumps/radiance), Apache-2.0).
  [NOTICE](NOTICE) records it.
- **Nemotron Cascade 3 in the `nemotronh` architecture** comes from **kr4ckhe4d**'s radiance fork, branch
  `cascade3-nemotronh` ([github.com/kr4ckhe4d/radiance](https://github.com/kr4ckhe4d/radiance/tree/cascade3-nemotronh),
  Apache-2.0). [NOTICE](NOTICE) records it.
- **The optional DeepSeek 1214 prefill plugin** (`pearce_r4d`) adapts **Pearcenator**'s
  [RadianceDeepSeek41](https://github.com/Pearcenator/RadianceDeepSeek41) kernels (Apache-2.0).
  [NOTICE](NOTICE) records it.
- **The experimental NemoChonk Flash 422B IQ3R plugin** (`tp4lab`) adapts **Pearcenator**'s
  [RadianceTP4-Lab](https://github.com/Pearcenator/RadianceTP4-Lab) (Apache-2.0, ported from commit
  `871d5a10`). The core also adapts the expert swap controls from
  [revision f616a54b](https://github.com/Pearcenator/RadianceTP4-Lab/tree/f616a54bfd90550b3a5f205cbee4af0cbcc7a4f6).
  [NOTICE](NOTICE) records both.
- **The second experimental NemoChonk Flash 422B plugin** (`mesh`) is ported from **constantix**'s
  [radiance-mesh](https://github.com/constantix/radiance-mesh) (Apache-2.0, commit `5a03e2d0`), with work by
  **gostar**, **Pearcenator**, **Nunze** and **vick2djax**. [NOTICE](NOTICE) records it.
- **The experimental Flash-Next Coder GGUF plugins** adapt **zzpanic**'s
  [gguf-on-radiance](https://github.com/zzpanic/gguf-on-radiance) v0.1.4 (Apache-2.0). Their notices are in
  [win/licenses](win/licenses/) and [NOTICE](NOTICE) records them. The Muse Glimmer 1.5 containers are
  **KTQuant**'s (v2.2 M595), **keptn**'s (KTQ-v1 m500, M555 and h650), **Danielkgr**'s (IQ8R) and **Tangenius**'s (U5).

### H.264

What ships for H.264 ([THIRD-PARTY.md, "H.264"](win/licenses/THIRD-PARTY.md#h264), has the whole of it):

- **No H.264 encoder implementation ships in this package.** OpenH264 and x264 are not included.
- **The bundled FFmpeg keeps exactly two H.264 encoders**, both thin wrappers over encoders their makers
  license:
  - `h264_amf`: AMD's hardware encoder, through AMF, whose runtime comes with the AMD driver;
  - `h264_mf`: Windows' Media Foundation encoder. Windows "N" editions lack it unless Microsoft's Media
    Feature Pack is installed.

  Any H.264 output goes only through these two, AMD's first. The encoder vendors' licences are what cover
  H.264 output through their encoders; this is not legal advice from the project.
- **Video generation** writes H.264 only through AMD's (`h264_amf`), else Windows' (`h264_mf`) licensed
  encoders, and so does image to video's first-frame round trip. It works on one card and is not yet
  qualified. `h264_amf` encodes on the first display adapter Windows lists: on a machine with an AMD
  integrated GPU, the integrated GPU, not the card that runs the model.
- **Speech synthesis (TTS) is not supported** on Windows. Its endpoint answers 501. Music
  generation, which shares that endpoint, is not served either (no model yet); it writes WAV
  or raw PCM and needs no encoder.
- **Decoding H.264 input** (video sent in requests) uses FFmpeg's built-in decoder. H.264 decoding is
  patent-encumbered, and no H.264 patent licence is supplied.
- **The LGPL source** of the bundled FFmpeg is the recipe in [win/ffmpeg](win/ffmpeg/) plus two assets of the
  [v0.3.0-alpha.1 release](https://github.com/adamczhang/Brilliance/releases/tag/v0.3.0-alpha.1): the FFmpeg
  zip, pinned by its SHA-256, whose `source\` folder holds the recipe and patches, and FFmpeg's own `n8.1.3`
  source archive.

The Muse Glimmer tool framing changes incorporate [60k41p's Radiance patch](https://codeberg.org/StillDeadcode/radiance/pulls/1562).
The [cold token counts](https://codeberg.org/StillDeadcode/radiance/pulls/1409) and
[history and adapter cleanup](https://codeberg.org/StillDeadcode/radiance/pulls/1544) come from Maxexcloo.

## Radiance and plugin developers

Thank you to the developers whose Radiance engine and plugin projects Brilliance brings to Windows.
[Licence and credits](#licence-and-credits) has the details and licences.

| Developer | Project |
| --- | --- |
| <a href="https://codeberg.org/StillDeadcode"><img src="https://codeberg.org/StillDeadcode.png" width="40" height="40" alt=""><br>StillDeadcode</a> | Created [Radiance](https://codeberg.org/StillDeadcode/radiance), the engine, kernels, model plugins and `.rad` format Brilliance is built on. [Support Radiance on Patreon](https://patreon.com/StillDeadCode). |
| <a href="https://github.com/Code000-211"><img src="https://github.com/Code000-211.png?size=80" width="40" height="40" alt=""><br>Code000-211</a> | [RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash), [RadianceErnie55](https://github.com/Code000-211/RadianceErnie55), [RadianceQwen4](https://github.com/Code000-211/RadianceQwen4) and [RadianceOpenCast](https://github.com/Code000-211/RadianceOpenCast). |
| <a href="https://codeberg.org/hazyumps"><img src="https://codeberg.org/hazyumps.png" width="40" height="40" alt=""><br>hazyumps</a> | [radiance, branch `mistrallarge5`](https://codeberg.org/hazyumps/radiance/src/branch/mistrallarge5): the NemoChonk plugin's kernels. |
| <a href="https://codeberg.org/hugypufy"><img src="https://codeberg.org/hugypufy.png" width="40" height="40" alt=""><br>hugypufy</a> | [radiance, branch `pp2xtp2`](https://codeberg.org/hugypufy/radiance): the PP2×TP2 pipeline. |
| <a href="https://codeberg.org/keptn42"><img src="https://codeberg.org/keptn42.png" width="40" height="40" alt=""><br>keptn42</a> | [radiance-ktq](https://git.radiance.stilldeadco.de/ktquant/radiance-ktq): the KTQ kernels and architecture plugins. |
| <a href="https://github.com/Pearcenator"><img src="https://github.com/Pearcenator.png?size=80" width="40" height="40" alt=""><br>Pearcenator</a> | [RadianceDeepSeek41](https://github.com/Pearcenator/RadianceDeepSeek41): the DeepSeek V4.1 RDNA4 prefill kernels. [RadianceTP4-Lab](https://github.com/Pearcenator/RadianceTP4-Lab): the NemoChonk Flash 422B IQ3R plugin and expert swap controls. |
| <a href="https://github.com/zzpanic"><img src="https://github.com/zzpanic.png?size=80" width="40" height="40" alt=""><br>zzpanic</a> | [gguf-on-radiance](https://github.com/zzpanic/gguf-on-radiance): the Flash-Next Coder GGUF plugins. |

## Contributors

Thank you to everyone who helped bring Brilliance to Windows. Our release snapshots capture only part of that work.

### Patches and ports

| Contributor | Contribution |
| --- | --- |
| <a href="https://github.com/randyjtw"><img src="https://github.com/randyjtw.png?size=80" width="40" height="40" alt=""><br>randyjtw</a> | Fixed tool requests that failed when a JSON Schema used bare `true` to allow any value. [PR #60](https://github.com/adamczhang/Brilliance/pull/60) |
| <a href="https://github.com/Spizzerp"><img src="https://github.com/Spizzerp.png?size=80" width="40" height="40" alt=""><br>Spizzerp</a> | Published the [Muse Glimmer parser patches](https://github.com/Spizzerp/muse-glimmer-1.5-r9700-radiance/tree/60c3f51bdf233ab77c4d7ac6362233e4d373e0af/patches) used here for missing recipients and repeated message markers. |
| <a href="https://github.com/a935027590"><img src="https://github.com/a935027590.png?size=80" width="40" height="40" alt=""><br>a935027590</a> | Contributed experimental RX 7900 builds, Qwen4 DFlash2 kernels, RDNA3 attention optimizations and RX 7900 XT operator tests. Validated the integrated RDNA3 kernels on the published 2026.12.18-r2 source. [PR #32](https://github.com/adamczhang/Brilliance/pull/32) · [PR #40](https://github.com/adamczhang/Brilliance/pull/40) · [r2 check](https://github.com/adamczhang/Brilliance/pull/40#issuecomment-7860402983) |
| <a href="https://github.com/brianfu9"><img src="https://github.com/brianfu9.png?size=80" width="40" height="40" alt=""><br>brianfu9</a> | Added a newer MSVC 14.x fallback for missing 14.51 (0.3.1). [PR #2](https://github.com/adamczhang/Brilliance/pull/2) |
| <a href="https://github.com/coldslaw1"><img src="https://github.com/coldslaw1.png?size=80" width="40" height="40" alt=""><br>coldslaw1</a> | Added the RX 9060 target and validated it on a 9060 XT (0.4.5). [#18](https://github.com/adamczhang/Brilliance/issues/18) · [PR #19](https://github.com/adamczhang/Brilliance/pull/19) · [#20](https://github.com/adamczhang/Brilliance/issues/20) |
| <a href="https://github.com/ldissing"><img src="https://github.com/ldissing.png?size=80" width="40" height="40" alt=""><br>ldissing</a> | Weighted dashboard mean speed by output tokens (0.3.2). [PR #3](https://github.com/adamczhang/Brilliance/pull/3) |
| <a href="https://github.com/Rico1911"><img src="https://github.com/Rico1911.png?size=80" width="40" height="40" alt=""><br>Rico1911</a> | Tested Qwen4 on two R9700s and ported memory and DFlash2 fixes adopted from upstream [#917](https://codeberg.org/StillDeadcode/radiance/pulls/917) and [#882](https://codeberg.org/StillDeadcode/radiance/pulls/882). Proposed async vision and IQ8R docs. [#8](https://github.com/adamczhang/Brilliance/issues/8) · [PR #9](https://github.com/adamczhang/Brilliance/pull/9) · [PR #10](https://github.com/adamczhang/Brilliance/pull/10) · [PR #11](https://github.com/adamczhang/Brilliance/pull/11) · [PR #12](https://github.com/adamczhang/Brilliance/pull/12) |

### Hardware testing and benchmarks

| Contributor | Contribution |
| --- | --- |
| <a href="https://github.com/aresstokrat"><img src="https://github.com/aresstokrat.png?size=80" width="40" height="40" alt=""><br>aresstokrat</a> | Helped shape Flash-Next 512K (0.3.1), KV staging and host link checks (0.4.0). Reported TP2 restore failures. [#1](https://github.com/adamczhang/Brilliance/issues/1) · [#4](https://github.com/adamczhang/Brilliance/issues/4) · [#5](https://github.com/adamczhang/Brilliance/issues/5) · [#37](https://github.com/adamczhang/Brilliance/issues/37) |
| <a href="https://github.com/HeXDeMoN"><img src="https://github.com/HeXDeMoN.png?size=80" width="40" height="40" alt=""><br>HeXDeMoN</a> | Distinguished Qwen4 RAM limits from Inkling placement failures on RX 9070 XT. [#28](https://github.com/adamczhang/Brilliance/issues/28) |
| <a href="https://github.com/huytrang90"><img src="https://github.com/huytrang90.png?size=80" width="40" height="40" alt=""><br>huytrang90</a> | Benchmarked dual-R9700 Flash-Next, compared Qwen4 quants and the [two-card kernel patch](https://github.com/adamczhang/Brilliance/discussions/41), reported coding loops and shared setup and display tips. [#1](https://github.com/adamczhang/Brilliance/issues/1) · [Discussion #15](https://github.com/adamczhang/Brilliance/discussions/15) · [Discussion #16](https://github.com/adamczhang/Brilliance/discussions/16) · [Discussion #17](https://github.com/adamczhang/Brilliance/discussions/17) · [Discussion #25](https://github.com/adamczhang/Brilliance/discussions/25) |
| <a href="https://github.com/jasyuiop"><img src="https://github.com/jasyuiop.png?size=80" width="40" height="40" alt=""><br>jasyuiop</a> | Measured prefill across 11 Qwen4 IQ4R-S-V4 configurations on RX 9070 XT. [#35](https://github.com/adamczhang/Brilliance/issues/35) |
| <a href="https://github.com/JunchaoLi"><img src="https://github.com/JunchaoLi.png?size=80" width="40" height="40" alt=""><br>JunchaoLi</a> | Benchmarked Qwen4 on RX 9070 XT and shared a 256K streamed KV setup. [#36](https://github.com/adamczhang/Brilliance/issues/36) |
| <a href="https://github.com/negbie"><img src="https://github.com/negbie.png?size=80" width="40" height="40" alt=""><br>negbie</a> | Measured display VRAM use on two RX 9070 XTs and confirmed a loading workaround. [#22](https://github.com/adamczhang/Brilliance/issues/22) |
| <a href="https://github.com/sreerag8710"><img src="https://github.com/sreerag8710.png?size=80" width="40" height="40" alt=""><br>sreerag8710</a> | Retested RX 9070 XT releases and shared a stable 153,600-token workaround. [#23](https://github.com/adamczhang/Brilliance/issues/23) · [#24](https://github.com/adamczhang/Brilliance/issues/24) · [#27](https://github.com/adamczhang/Brilliance/issues/27) · [#29](https://github.com/adamczhang/Brilliance/issues/29) |
| <a href="https://github.com/ssenthilanand"><img src="https://github.com/ssenthilanand.png?size=80" width="40" height="40" alt=""><br>ssenthilanand</a> | Validated 2026.12.18-r2 on an RX 9060 XT, including Qwen4-35B with the 16 GB profile. [#47](https://github.com/adamczhang/Brilliance/issues/47) |
| <a href="https://github.com/kaczy44"><img src="https://github.com/kaczy44.png?size=80" width="40" height="40" alt=""><br>kaczy44</a> | Identified the unused Pixtral encoder in NemoChonk Nano IQ8R and requested picture support in [#54](https://github.com/adamczhang/Brilliance/issues/54). |
| <a href="https://github.com/satorill"><img src="https://github.com/satorill.png?size=80" width="40" height="40" alt=""><br>satorill</a> | Shared Qwen4 IQ8R benchmarks and memory limits on RX 9070 XT in [Discussion #55](https://github.com/adamczhang/Brilliance/discussions/55). |
| <a href="https://github.com/leo-3889"><img src="https://github.com/leo-3889.png?size=80" width="40" height="40" alt=""><br>leo-3889</a> | Proposed a KTQ r0.7.5 update in [#56](https://github.com/adamczhang/Brilliance/pull/56). This release integrates r0.7.8 separately. |
| <a href="https://github.com/timharry"><img src="https://github.com/timharry.png?size=80" width="40" height="40" alt=""><br>timharry</a> | Validated 2026.12.20 on an RX 9070 XT that also drives the display. [#51](https://github.com/adamczhang/Brilliance/issues/51) |
| <a href="https://github.com/bulletenator"><img src="https://github.com/bulletenator.png?size=80" width="40" height="40" alt=""><br>bulletenator</a> | Reported the Bailing plugin target mismatch on an RX 9060 XT and helped improve the device test report. [#58](https://github.com/adamczhang/Brilliance/issues/58) |
| <a href="https://github.com/nijikadeer"><img src="https://github.com/nijikadeer.png?size=80" width="40" height="40" alt=""><br>nijikadeer</a> | Documented a Microsoft Defender quarantine during the 2026.12.24 update. [#59](https://github.com/adamczhang/Brilliance/issues/59) |
| <a href="https://github.com/Phoenix1x"><img src="https://github.com/Phoenix1x.png?size=80" width="40" height="40" alt=""><br>Phoenix1x</a> | Reported that greedy DFlash2 decoding verified only one draft token at a time on an RX 7900 GRE. [#61](https://github.com/adamczhang/Brilliance/pull/61) |
| **[freqmodn](https://huggingface.co/freqmodn)** | Provided the [`nemotronnano` architecture patch](https://huggingface.co/freqmodn/Cascade-3-30B-A3B-rad-iq4r-v4/blob/c855816b5f35db4e4b1f42df4000122fa40307c3/0001-Adjustments-to-run-nvidia-Nemotron-Labs-Cascade-3-30.patch) and the [IQ4R-V4 conversion](https://huggingface.co/freqmodn/Cascade-3-30B-A3B-rad-iq4r-v4/tree/c855816b5f35db4e4b1f42df4000122fa40307c3) used for Nemotron Cascade 3 on Windows. |
| **[Pearcenator](https://huggingface.co/Pearcenator)** | Provided the [1214 model, expert recording and Wave 4 patch](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD/tree/cd73f9f5c06d1c2306aa2d1e39595fd897af76db) used for the Windows DeepSeek port and the [RDNA4 prefill kernels](https://github.com/Pearcenator/RadianceDeepSeek41). |
| **[Roberto Franchetti](https://www.linkedin.com/in/roberto-franchetti-3a442135)** | Has tested Brilliance on four R9700s since the first release. His [NemoChonk Flash tests](docs/NEMOCHONK.md#flash-startup-and-picture-follow-ups) showed how Windows commit headroom affected 512K startup. His comparison of `exact` and `nearest` with the same picture and questions led to a fix that lets `nearest` reuse more pictures on follow-up turns. His earlier runs found the per-process pinned-memory rule behind Brilliance's memory budget: one process pinned 120 GiB with one card, 72 with two and 36 with four. They also helped trace a pinned-memory limit to the iGPU (0.2). Tested DeepSeek 1214 pool sizes on four cards and reviewed the Windows port for 2026.12.18. His tests showed that the 36 GiB pool with heat keeps routed experts in VRAM or pinned RAM. Reported the refused start that now names other programs' VRAM, and reran bakon1 and Muse Glimmer 1.5. Converted Muse Glimmer 1.5 and NemoChonk Nano on Windows with rad-convert, which found three Nano gaps fixed in 2026.12.20: the `--max-spec 2` needed to keep the MTP head, the tokenizer converter missing from the Windows package, and IQ8R files limited to one or two cards. |

### Bug reports and diagnostics

| Contributor | Contribution |
| --- | --- |
| <a href="https://github.com/FasterDEV"><img src="https://github.com/FasterDEV.png?size=80" width="40" height="40" alt=""><br>FasterDEV</a> | Reported that turning thinking off gave Muse Glimmer 1.5 KTQ its most reasoning, with a seven-row measurement table, in [#50](https://github.com/adamczhang/Brilliance/issues/50). [Retested the fix](https://github.com/adamczhang/Brilliance/issues/50#issuecomment-7984400814) in 2026.12.22. |
| <a href="https://github.com/Astorot"><img src="https://github.com/Astorot.png?size=80" width="40" height="40" alt=""><br>Astorot</a> | Reported repeated Glimmer tool names and supplied a redacted example of a dropped parallel call in [#49](https://github.com/adamczhang/Brilliance/issues/49). |
| <a href="https://github.com/mat82429"><img src="https://github.com/mat82429.png?size=80" width="40" height="40" alt=""><br>mat82429</a> | Reported a Nano MTP load failure with a stock Radiance conversion in [#48](https://github.com/adamczhang/Brilliance/issues/48). |
| <a href="https://github.com/765pro72"><img src="https://github.com/765pro72.png?size=80" width="40" height="40" alt=""><br>765pro72</a> | Reproduced the elevated cache ownership failure and independently supplied a fix for [#46](https://github.com/adamczhang/Brilliance/issues/46). Proposed HIP copy, KV residency and eviction fixes for RX 9070 XT memory pressure. Requested adaptive VRAM, on-demand vision and separate reasoning temperature. [#34](https://github.com/adamczhang/Brilliance/issues/34) · [#42](https://github.com/adamczhang/Brilliance/issues/42) |
| <a href="https://github.com/codeon89"><img src="https://github.com/codeon89.png?size=80" width="40" height="40" alt=""><br>codeon89</a> | Narrowed down a VRAM accounting regression across R9700 releases and [confirmed the fix with the original configuration](https://github.com/adamczhang/Brilliance/issues/30#issuecomment-7836338298). [#30](https://github.com/adamczhang/Brilliance/issues/30) |
| <a href="https://github.com/driftingkiwi"><img src="https://github.com/driftingkiwi.png?size=80" width="40" height="40" alt=""><br>driftingkiwi</a> | Flagged missing i4r and i6r KV docs and shared Windows i4r results. [#14](https://github.com/adamczhang/Brilliance/issues/14) |
| <a href="https://github.com/gpe3169"><img src="https://github.com/gpe3169.png?size=80" width="40" height="40" alt=""><br>gpe3169</a> | Documented Qwen4 failures under sustained load and a separate Windows startup crash on RX 9070 XT. [#38](https://github.com/adamczhang/Brilliance/issues/38) · [#39](https://github.com/adamczhang/Brilliance/issues/39) |
| <a href="https://github.com/murillojndem"><img src="https://github.com/murillojndem.png?size=80" width="40" height="40" alt=""><br>murillojndem</a> | Reported the Windows conversion memory growth in [Discussion #21](https://github.com/adamczhang/Brilliance/discussions/21#discussioncomment-20577552). Reported and measured a Qwen4 IQ3R-S first-token collapse on RX 7900 XT, leading to the RDNA3 QSA value guard, and confirmed the guard on that card. Tested it there (BF16, i8 and i4r non-finite at context 3001 before it and passing with it, 78,125 mask cases, collapses from 18 of 48 to 0 of 48, 63 clean OpenCode requests) and sent the same change as PR #45, which is included. Found why the RX 7900 source build had failed since 2026.12.20 and fixed it in PR #52, which is included, with a head-ratio limit on the RDNA3 fp8 attention rows and two RDNA3 test fixes (all 107 sampler cases pass on their RX 7900 XT). Contributed the RX 7900 XT profile `ds-v4-pro-qwen35-9b-heretic-1card` with its container and measurements in PR #53, which is included. [#44](https://github.com/adamczhang/Brilliance/issues/44) · [confirmation](https://github.com/adamczhang/Brilliance/issues/44#issuecomment-7874807350) · [#45](https://github.com/adamczhang/Brilliance/pull/45) · [#52](https://github.com/adamczhang/Brilliance/pull/52) · [#53](https://github.com/adamczhang/Brilliance/pull/53) |
| <a href="https://github.com/pppetroff"><img src="https://github.com/pppetroff.png?size=80" width="40" height="40" alt=""><br>pppetroff</a> | Compared antivirus scans and submitted the ZIP detection to Elastic. [#7](https://github.com/adamczhang/Brilliance/issues/7) |
| <a href="https://github.com/TANGyAAAA"><img src="https://github.com/TANGyAAAA.png?size=80" width="40" height="40" alt=""><br>TANGyAAAA</a> | Traced Claude Code failures to tool references and grammar masks. Verified fixes in 2026.12.14. [#23](https://github.com/adamczhang/Brilliance/issues/23#issuecomment-7677404265) · [#26](https://github.com/adamczhang/Brilliance/issues/26) |

### Feature requests and community feedback

| Contributor | Contribution |
| --- | --- |
| <a href="https://github.com/AlexBar"><img src="https://github.com/AlexBar.png?size=80" width="40" height="40" alt=""><br>AlexBar</a> | Requested Qwen4-35B-A3B and identified Windows port requirements. [#6](https://github.com/adamczhang/Brilliance/issues/6) |
| <a href="https://github.com/felikcat"><img src="https://github.com/felikcat.png?size=80" width="40" height="40" alt=""><br>felikcat</a> | Proposed the Desktop profile picker for unmatched local models. [#31](https://github.com/adamczhang/Brilliance/issues/31) |
| <a href="https://github.com/huangguanguan2021"><img src="https://github.com/huangguanguan2021.png?size=80" width="40" height="40" alt=""><br>huangguanguan2021</a> | Requested RX 7900 XT support. [Discussion #21](https://github.com/adamczhang/Brilliance/discussions/21#discussioncomment-20359619) |
| <a href="https://github.com/imniko"><img src="https://github.com/imniko.png?size=80" width="40" height="40" alt=""><br>imniko</a> | Shared RX 9070 gaming GPU feedback on Windows. [#18](https://github.com/adamczhang/Brilliance/issues/18#issuecomment-7617282305) |

For the people and projects behind Radiance, the plugins, models and tools, see [Licence and credits](#licence-and-credits).

[Back to the top](#brilliance)
