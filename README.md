![Brilliance](docs/img/banner.png)

# Brilliance

A native Windows 11 build of [Radiance](https://codeberg.org/StillDeadcode/radiance), the C++/HIP LLM
inference engine, for AMD Radeon AI PRO R9700 cards (RDNA4, `gfx1201`): no WSL, no Linux, no Docker. It
serves OpenAI-style Chat Completions and Responses and Anthropic-style Messages, so any client that lets you
set its base URL and model name can use it ([Connect a client](#connect-a-client)).

## What's new in 0.4.5

**Brilliance 0.4.5: RX 9060 / GFX 1200 Preview**

Brilliance 0.4.5 keeps Radiance 2.9.0 and ROCm 10.2.0, and the plugin SDK stays at ABI 50.

**RX 9060 / gfx1200 preview, in the same package.** The one package now carries GPU code for both
`gfx1201` (Radeon AI PRO R9700, RX 9070 series) and `gfx1200` (Radeon RX 9060 series), and the engine
loads the code for the card it finds. The R9700's code is byte for byte what a `gfx1201`-only build
makes. `gfx1200` is a preview: it was community-tested on an RX 9060 XT with MiniCPM5-2B and has not
been run by the maintainers, who have no `gfx1200` card. RX 9060 cards have 16 GB or less, so they fit
small models only. `docs\VALIDATE-GFX1200.md` in the package is a short functional check of your card
whose report you can file with the **gfx1200 validation** issue form.
[Requirements](#1-requirements) · [Support status](win/SUPPORT.md#not-supported-and-refused)

**Desktop fixes.** After a WebView2 page or browser failure, Desktop reloads the page and leaves any
running model untouched. If Windows recreates the taskbar and the notification-area icon cannot come back,
**Keep running when closed** turns off and Desktop says so. In Sandbox History, choosing another saved
chat clears the previous one at once. Local Models keeps a finished GPU memory estimate when you change
the engine port or API settings. [Desktop guide](win/DASHBOARD.md)

**Speed card.** The recommended-model speeds were measured again with Brilliance 0.4.5 on Radiance
2.9.0. [Recommended models](#recommended-models)

**Download** `Brilliance-0.4.5-<sha>-win64.zip` and check its SHA-256 using the [installation steps](#2-get-the-package).
It is the same download for R9700, RX 9070 and RX 9060 cards.

## What's new in 0.4.4

The previous release, **Brilliance 0.4.4: Radiance 2.9 Rebase and Desktop App Preview 3**, uses
Radiance 2.9.0 and ROCm 10.2.0.

- **Radiance 2.9.** Fleet pool spill and load progress, ModernBERT encoders and classifiers, and new
  image and media operators. Windows retains POST `/ping` with model selection, configurable Fleet drain
  on Ctrl-Break, and the Hy4-flash EXL3-V3 graph and its static steering. The plugin SDK uses ABI 50.
  [Windows support matrix](win/SUPPORT.md#radiance-29-on-windows)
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
  the chat, and create, share or run recipes. Schedules run through the bundled Goose server and can use
  a local Radiance model. The [Desktop guide](win/DASHBOARD.md) covers these workflows and their limits.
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

One row per model family: the file to download, the profile to start it with, and its generation speed in
tok/s on each card count: one request, then the best total for several requests at once. A dash marks
a card count without a recommendation. Get the file ([step 3](#3-get-a-model)),
then start the profile ([step 4](#4-start-a-server)).

| Model | Download | Profile | 1 card | 2 cards | 4 cards |
|---|---|---|---|---|---|
| Mistral Medium 3.5 128B | [Q4_K_M](https://huggingface.co/dad-vibes/Mistral-Medium-3.5-128B-Q4_K_M-rad) and its [EAGLE draft model](https://huggingface.co/dad-vibes/Mistral-Medium-3.5-128B-EAGLE-rad) | `mistral-medium-35-4card` | — | — | 27.8 · 4 streams†: 42.4 total |
| ERNIE-5.5-Flash-Preview | 4 cards: [gostar77's IQ3R-S](https://huggingface.co/gostar77/ernie-5.5-flash-iq8r-dspark-radiance), `ernie55-iq3rs-iq8r-h8-dspark-experimental.rad`; 2 cards: [eniga's IQR-V4](https://huggingface.co/eniga/ernie-5.5-flash-iqr-v4) | `ernie55-4card-iq3rs-ppc-dspark` (4), `ernie55-2card-iqr` (2, preview) | — | 12.4 · 2 streams: 15.5 total | 69.4 · 4 streams†: 126.7 total |
| GLM-5.3-Flash | [AustinM731's IQR-V4 + native MTP](https://huggingface.co/AustinM731/glm-5.3-flash-iqr-v4-mtp) | `glm53-flash-4card-ppc-decode-mtp` | — | — | 41.4 · 4 streams†: 59.8 total |
| DeepSeek-V4.1-Flash-1017 | [UD-IQ1_S](https://huggingface.co/dad-vibes/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-rad), in parts to join | `deepseek41-4card` (4), `deepseek41-2card` (2) | — | 40.7 · 4 streams†: 74.1 total | 74.5 · 4 streams†: 165.3 total |
| Hy4-flash | [keptn's EXL3](https://huggingface.co/keptn/hy4-flash-exl3): `hy4-flash-exl3-v3-m410.rad` (4 cards), `hy4-flash-exl3-v3-m300.rad` (2 cards) | `hy4-4card-m410` (4), `hy4-2card-m300` (2) | — | 56.0 · 4 streams†: 141.6 total | 71.9 · 8 streams: 308.3 total |
| Qwen3.8-Flash-Next | [IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) | `flashnext-4card` (4), `flashnext-2card` (2) | — | 180.8 · 16 streams†: 759.0 total | 221.5 · 16 streams†: 825.4 total |
| Qwen4-35B-A3B | [davetha's IQ4R-V4 + DFlash2](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2) | `qwen4-35b-1card-df2` (1) | 187.6 · 32 streams†: 1,296.1 total | — | — |
| Qwen3.8-27B | [IQ4R-L-V4](https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4), `qwen3.8-27b-iq4r-l-v4.rad` | `qwen27-preview` | 66.5 · 8 streams†: 309.3 total | — | — |
| Inkling 2 Mini | [StillDeadcode's IQ4R-V4 + DFlash2](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4) | `inkling2-mini-iqr-v4-1card` | 142.5 · 8 streams†: 520.0 total | — | — |
| Nemotron 3.5 Bolt E4B | [keptn's I8G + DFlash](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-i8g) | `nemotron-bolt-e4b-i8g-1card` | 153.3 · 8 streams: 899.3 total | — | — |
| Nemotron 3.5 Bolt 74B-A9B | [keptn's W4A8 + LiLiCorr](https://huggingface.co/keptn/nemotron-3.5-bolt-74b-a9b-w4a8) | `nemotron-bolt-74b-2card` | — | 129.6 · 4 streams: 277.4 total | — |
| Ornith 1.5 9B | [keptn's IQ8R](https://huggingface.co/keptn/ornith-1.5-9b-iq8r) | `ornith-1.5-9b-1card` | 98.7 · 8 streams: 624.8 total | — | — |
| Ornith 1.5 35B-A3B | [keptn's W4A8](https://huggingface.co/keptn/ornith-1.5-35b-a3b-w4a8) | `ornith-1.5-35b-1card` | 158.3 · 8 streams: 597.7 total | — | — |
| Ornith 1.5 122B | [keptn's W4A8 + DFlash2](https://huggingface.co/keptn/ornith-1.5-122b-w4a8-dflash2) | `ornith-1.5-122b-4card` | — | — | 120.3 · 8 streams: 448.0 total |
| Ling 3.0 Flash Sante | 2 cards: [EXL3-V3 m300](https://huggingface.co/keptn/ling-3.0-flash-sante-exl3). 4 cards: [W4A8](https://huggingface.co/keptn/ling-3.0-flash-sante-w4a8) | `ling-sante-exl3-m300-2card` (2), `ling-sante-w4a8-4card` (4) | — | 169.1 · 4 streams: 381.6 total | 204.0 · 8 streams: 705.3 total |

The speed card measures generation on story prompts with 256 greedy tokens, using the test
machine's R9700s at −20% board power, −50 mV and 2518 MHz VRAM. These figures were measured on
2026-12-11 with Brilliance 0.4.5 on Radiance 2.9.0.
Four-card tests reserved extra VRAM on the test machine's fourth card. † marks a total measured
on a copy of the profile with more request slots than it ships with (the speed card's "override, not
shipped"); the shipped profile serves fewer requests at once. Drafters can run
faster on code or repetitive text.

**Alternatives.** Each is supported; the longer notes are in
[win/SUPPORT.md, "Recommended quant"](win/SUPPORT.md#recommended-quant-one-per-model-family).

| Model | Instead of the recommended | Why |
|---|---|---|
| ERNIE-5.5 | MXFP4 file, `ernie55-4card-ppc` | Closer to the original model; about 49 tok/s with its draft model (on since 0.4.2) |
| ERNIE-5.5 | `ernie55-4card-iq3rs-dspark` | The same file in one process; about 77 tok/s |
| GLM-5.3-Flash | `glm53-flash-4card-ppc-decode` | Faster prompts and a smaller download (158.9 vs 162.6 GiB) |
| GLM-5.3-Flash | `glm53-flash-4card-ppc` | Prompts about 25% faster; about 38 tok/s |
| GLM-5.3-Flash | `glm53-flash-4card` | Takes pictures; about 10.5 tok/s |
| DeepSeek-V4.1 | `deepseek41-2card-oneproc` | For machines that cannot run one process a card |
| Hy4-flash | IQR-V4 u4, `hy4-4card-dfly-u4` | About 6% faster generation on four cards; slower prompts |
| Hy4-flash | IQR-V4 u3, `hy4-2card` | Slightly closer to the original model; about 57 tok/s |
| Ling 3.0 Flash Sante | `ling-sante-w4a8-2card` (2), `ling-sante-exl3-m300-4card` (4) | W4A8 gives 120.0 tok/s on two cards. The smaller m300 gives 543.4 tok/s total at eight streams on four cards |
| Mistral Medium 3.5 | Q4_K_S with the draft model inside, `mistral-medium-35-4card-q4ks-eagle` | One download, about the same speed on the test machine (28.7 tok/s at one stream, 39.6 total at two on the earlier comparison build) |
| Mistral Medium 3.5 | `mistral-medium-35-4card-vision` | Pictures with EAGLE drafting by default. Use `-Draft off` for plain decoding |
| Qwen3.8-Flash-Next | `flashnext-2card-512k` | 512K context on two cards |
| Qwen4-35B-A3B | `qwen4-35b-1card-df2-fixed` | Greedy answers repeat exactly |
| Qwen4-35B-A3B | `qwen4-35b-1card-mtp` | The model's own MTP head as draft model; about 238 tok/s |
| Qwen3.8-27B | IQ8R-V4, `qwen27-iq8r-1card` | Higher precision, not speed |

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

- **Based on Radiance 2.9:** upstream's `v2.9.0` (`acd90986`), with Brilliance's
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

## How you use it

- **Brilliance Desktop App.** Double-click `Brilliance Desktop.exe` to load a model, chat with Goose agents,
  or run BetterBench. Windows 11 supplies WebView2. Python, Goose and BetterBench come in the ZIP. [Desktop guide](win/DASHBOARD.md)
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

This guide covers Brilliance 0.4.5. Each model's status word (Qualified, Soak-clean, Supported, Preview, Runs, Not run) is in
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
| AMD Radeon RX 9070 family (`gfx1201`) | Same GPU code target, so it can start, but **Not run**. 16 GB or less: the 17.42 GiB starter model does not fit one card |
| AMD Radeon RX 9060 family (`gfx1200`, 16 GB or less) | **Preview, in this package:** it carries `gfx1200` code beside `gfx1201`. Community-tested on an RX 9060 XT, not run by the maintainers. 16 GB or less fits small models only (start with `minicpm5-2b-1card`). `docs\VALIDATE-GFX1200.md` is a ten-minute check whose report you can file as an issue |
| Other AMD GPUs (RDNA3 `gfx11xx`, Strix Halo `gfx1151`, older), NVIDIA, Intel | **Not supported**: GPU code for `gfx1201` and `gfx1200` only. Upstream Radiance serves several of these AMD targets on Linux |
| No usable GPU | `.\serve.ps1 <profile> -Cpu` serves a small model on the CPU ([Serving on the CPU](#serving-on-the-cpu)) |

- **Windows 11** and **the AMD Adrenalin driver 32.0.32029.2010** (Adrenalin 26.11.2), the tested version.
  Later drivers have not been checked; report one that misbehaves ([Getting help](#getting-help)).
- **Host memory.** Models larger than the cards keep some experts in pinned host memory: `flashnext-1card` and
  `deepseek41-2card` need about 80 GiB available, and the four-card ERNIE-5.5 and GLM-5.3 profiles take tens of
  GiB while they serve (the test machine has 128 GB). Each model's figure, and what fits with less RAM:
  [win/SUPPORT.md, "At a glance"](win/SUPPORT.md#at-a-glance). `.\serve.ps1 <profile> -Advise` plans a profile
  on your machine. A process can pin about the shared-memory budget (half of RAM or more), divided by the
  cards it sees, less 2 GiB; multi-card exchanges go through that pinned memory.
- **Disk** for the models you serve, on the fastest drive you have: DeepSeek-V4.1 reads its 103 GiB Engram
  table from the file.
- **Recommended: an integrated GPU or another card for the desktop.** The engine never runs a model on an
  integrated GPU beside a discrete card; `serve.ps1` hides it from HIP, since a visible one divides the pin limit and turns HIP
  virtual memory off.

### 2. Get the package

The 0.4.5 release package is `Brilliance-0.4.5-<sha>-win64.zip`. For a copy from the
[v0.4.5 release page](https://github.com/adamczhang/Brilliance/releases/tag/v0.4.5), compare
`Get-FileHash <zip>` with the `.sha256` beside the ZIP. Unzip it into a short writable folder
(146 characters maximum, including drive and parents). Nothing else is
installed: no ROCm, no VC++ redistributable. A CPU-only package (`-win64-cpu.zip`) can be
[built from source](#building-from-source); it is not published.

| In the package | What it is |
|---|---|
| `bin\` | `radiance.exe`, the `rad-*` tools, the HIP runtime, FFmpeg, the VC++ runtime; `brl-stacks.exe` for reading a hung server |
| `share\radiance\` | the plugins (kernels, architectures, quantizers) and the conversion recipes |
| `share\doc\radiance\` | `LICENSE`, `NOTICE`, and the third-party licences under `third_party\` |
| `profiles\` | YAML profiles ([Supported models](#supported-models)) |
| `libexec\brilliance\` | `hfget.ps1`, the Hugging Face fetcher; `update.ps1` and `settings.ps1`, which `serve.ps1 -Update` and `-Setup` run |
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
for your cards, with its download size. Run it again to change a value; the current one is offered.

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

Every container is on Hugging Face:

| Container file | Repository | Size | Profiles |
|---|---|---|---|
| `minicpm5-2b-iq8r.rad` | [`StillDeadcode/minicpm5-2b-iq8r`](https://huggingface.co/StillDeadcode/minicpm5-2b-iq8r) | 3.04 GiB | `minicpm5-2b-1card` |
| `inkling-2-mini-iq4r-v4.rad` | [`StillDeadcode/inkling-2-mini-iq4r-v4`](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4) | 14.43 GiB | `inkling2-mini-iqr-v4-1card` |
| `qwen3.8-27b-iq4r-l-v4.rad` | [`StillDeadcode/qwen3.8-27b-iqr-v4`](https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4) | 17.42 GiB | `qwen27-preview` |
| `qwen3.8-27b-iq8r-v4.rad` | the same repository | 27.58 GiB | `qwen27-iq8r-1card`, `qwen27-iq8r-2card` |
| `qwen3.8-next-flash-iqr-v4.rad` | [`StillDeadcode/qwen3.8-next-flash-iqr-v4`](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) | 113.32 GiB | `flashnext-4card`, `flashnext-2card`, `flashnext-2card-512k` |
| `gemma4-31b-a4.rad` | [`keptn/gemma4-31b-a4`](https://huggingface.co/keptn/gemma4-31b-a4) | 19.95 GiB | `gemma4-31b-1card` |
| `gemma4-12b-i8g.rad` | [`keptn/gemma4-12b-i8g`](https://huggingface.co/keptn/gemma4-12b-i8g) | 13.79 GiB | `gemma4-12b-1card` |
| `qwen3.6-35b-a3b-iq8r.rad` | [`StillDeadcode/qwen3.6-35b-a3b-iq8r`](https://huggingface.co/StillDeadcode/qwen3.6-35b-a3b-iq8r) | 35.04 GiB | `qwen36-35b-2card` |
| `nemotron-3.5-bolt-e4b-i8g.rad` (drafter included) | [`keptn/nemotron-3.5-bolt-e4b-i8g`](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-i8g) | 12.85 GiB | `nemotron-bolt-e4b-i8g-1card` |
| `nemotron-3.5-bolt-e4b-a4.rad` (drafter included) | [`keptn/nemotron-3.5-bolt-e4b-a4`](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-a4) | 11.52 GiB | `nemotron-bolt-e4b-a4-1card` |
| `nemotron-3.5-bolt-74b-a9b-w4a8.rad` (drafter included) | [`keptn/nemotron-3.5-bolt-74b-a9b-w4a8`](https://huggingface.co/keptn/nemotron-3.5-bolt-74b-a9b-w4a8) | 43.10 GiB | `nemotron-bolt-74b-2card` |
| `ornith-1.5-9b-iq8r.rad` | [`keptn/ornith-1.5-9b-iq8r`](https://huggingface.co/keptn/ornith-1.5-9b-iq8r) | 10.71 GiB | `ornith-1.5-9b-1card` |
| `ornith-1.5-35b-a3b-w4a8.rad` | [`keptn/ornith-1.5-35b-a3b-w4a8`](https://huggingface.co/keptn/ornith-1.5-35b-a3b-w4a8) | 19.75 GiB | `ornith-1.5-35b-1card` |
| `ornith-1.5-122b-w4a8-dflash2.rad` (drafter included) | [`keptn/ornith-1.5-122b-w4a8-dflash2`](https://huggingface.co/keptn/ornith-1.5-122b-w4a8-dflash2) | 64.02 GiB | `ornith-1.5-122b-4card` |
| `ling-3.0-flash-sante-w4a8.rad` (drafter included) | [`keptn/ling-3.0-flash-sante-w4a8`](https://huggingface.co/keptn/ling-3.0-flash-sante-w4a8/tree/6bd26bf59df74389c47b48657397e662d76006e9) | 64.10 GiB | `ling-sante-w4a8-2card`, `ling-sante-w4a8-4card` |
| `ling-3.0-flash-sante-exl3-v3-m300.rad` (drafter included) | [`keptn/ling-3.0-flash-sante-exl3`](https://huggingface.co/keptn/ling-3.0-flash-sante-exl3/tree/c9dea325a01067f48c0dfb976fccee93a09f2fb2) | 47.70 GiB | `ling-sante-exl3-m300-2card`, `ling-sante-exl3-m300-4card` |
| `qwen4-35b-a3b-iq4r-v4-df2.rad` | [`davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2`](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2) | 39.85 GiB | `qwen4-35b-1card-df2`, `qwen4-35b-1card-df2-fixed` |
| `qwen4-35b-a3b-iq4r-v4.rad` | [`davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4`](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4) | 39.80 GiB | `qwen4-35b-1card-mtp` |
| `qwen4-35b-a3b-iq8r.rad` | [`davetha/Qwen4-35B-A3B-Radiance-IQ8R`](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ8R) | 54.52 GiB | `qwen4-35b-iq8r-2card` |
| `qwen4-35b-a3b-iq8r-df2.rad` | [`StillDeadcode/qwen4-35b-a3b-iq8r-rtn`](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn) | 54.20 GiB | `qwen4-35b-iq8r-df2-2card` |
| `qwen4-35b-a3b-iq4r-v4.rad` (rkcth's) | [`rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4) | 40.50 GiB | `qwen4-35b-iq4r-2card` |
| `muse-glimmer-30b-iq8r-dflash.rad` | [`StillDeadcode/muse-glimmer-30b-iq8r-dflash`](https://huggingface.co/StillDeadcode/muse-glimmer-30b-iq8r-dflash) | 35.66 GiB | `muse-glimmer-30b-2card` |
| `flux-3-klein-iq8r.rad` | [`StillDeadcode/radiance-flux-3-klein-iq8r`](https://huggingface.co/StillDeadcode/radiance-flux-3-klein-iq8r) (gated: accept its licence with your own account) | 9.35 GiB | `flux3-klein-1card` |
| `krea-2-turbo-iq8r.rad` | [`StillDeadcode/krea-2-turbo-radiance-iq8r`](https://huggingface.co/StillDeadcode/krea-2-turbo-radiance-iq8r) (gated: accept its licence with your own account) | 16.37 GiB | `krea2-turbo-1card` |
| `qwen-image-2.1-iq8r.rad` | [`StillDeadcode/radiance-qwen-image-2.1-iq8r`](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-iq8r) | 16.13 GiB | `qwen-image-1card` |
| `ideogram-4.6-dev-iq8r-v4-radiance-2.9.rad` | [`dad-vibes/Ideogram-4.6-dev-IQ8R-V4-Radiance`](https://huggingface.co/dad-vibes/Ideogram-4.6-dev-IQ8R-V4-Radiance/tree/5c5cf6a783a116b7b74f184b01c2113699e29f17) | 23.61 GiB | `ideogram-46-dev-iq8r-v4-1card` |
| `ltx-2.5-distilled-iq8r.rad` | [`StillDeadcode/radiance-ltx-2.5-distilled-iq8r`](https://huggingface.co/StillDeadcode/radiance-ltx-2.5-distilled-iq8r) (gated: accept its licence with your own account) | 36.86 GiB | `ltx-2.5-1card` |
| `deepseek-v4.1-flash-1017-ud-iq1_s-dspark-q8_0.rad` | [`dad-vibes/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-rad`](https://huggingface.co/dad-vibes/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-rad) (26 parts to join, as its README says; `-Fetch` does not join them; bakon3's uncensored `deepseek-v4.1-flash-1017-uncensored.rad`, which has the same trunk, also serves) | 257.85 GiB | `deepseek41-4card`, `deepseek41-2card`, `deepseek41-2card-oneproc` |
| `hy4-flash-exl3-v3-m300.rad` | [`keptn/hy4-flash-exl3`](https://huggingface.co/keptn/hy4-flash-exl3) | 120.89 GiB | `hy4-2card-m300` |
| `hy4-flash-exl3-v3-m410.rad` | [`keptn/hy4-flash-exl3`](https://huggingface.co/keptn/hy4-flash-exl3) | 139.88 GiB | `hy4-4card-m410` |
| `hy4-flash-iqr-v4-u3.rad` | [`keptn/hy4-flash-iqr`](https://huggingface.co/keptn/hy4-flash-iqr) | 128.61 GiB | `hy4-2card` |
| `hy4-flash-iqr-v4-np.rad` (u4) | [`keptn/hy4-flash-iqr`](https://huggingface.co/keptn/hy4-flash-iqr) | 140.11 GiB | `hy4-4card-dfly-u4` |
| `ernie55-iq8r-dspark.rad` (with `ernie55-chat-template.jinja`, which the profile needs) | [`gostar77/ernie-5.5-flash-iq8r-dspark-radiance`](https://huggingface.co/gostar77/ernie-5.5-flash-iq8r-dspark-radiance) | 154.62 GiB | `ernie55-4card`, `ernie55-4card-ppc` |
| `ernie55-iq3rs-iq8r-h8-dspark-experimental.rad` (with `ernie55-chat-template.jinja`; marked experimental by its author) | [`gostar77/ernie-5.5-flash-iq8r-dspark-radiance`](https://huggingface.co/gostar77/ernie-5.5-flash-iq8r-dspark-radiance) | 120.12 GiB | `ernie55-4card-iq3rs-ppc-dspark`, `ernie55-4card-iq3rs-dspark` |
| `ernie55-iqr-v4-u3.rad` | [`eniga/ernie-5.5-flash-iqr-v4`](https://huggingface.co/eniga/ernie-5.5-flash-iqr-v4) | 127.0 GiB | `ernie55-2card-iqr` |
| `mistral-medium-3.5-128b-q4_k_m.rad` (eight parts; `-Fetch` joins them) | [`dad-vibes/Mistral-Medium-3.5-128B-Q4_K_M-rad`](https://huggingface.co/dad-vibes/Mistral-Medium-3.5-128B-Q4_K_M-rad) | 73.02 GiB | `mistral-medium-35-4card`, `mistral-medium-35-4card-eagle`, `mistral-medium-35-4card-vision` |
| `medium-eagle-q8_0.rad`, Mistral's EAGLE drafter, a file of its own | [`dad-vibes/Mistral-Medium-3.5-128B-EAGLE-rad`](https://huggingface.co/dad-vibes/Mistral-Medium-3.5-128B-EAGLE-rad) | 3.04 GiB | `mistral-medium-35-4card`, `mistral-medium-35-4card-eagle`, `mistral-medium-35-4card-vision` ([A drafter of its own](#a-drafter-of-its-own)) |
| `mistral-medium-3.5-pixtral-sidecar.rad`, the picture tower, a sidecar of its own | [`dad-vibes/Mistral-Medium-3.5-128B-vision-rad`](https://huggingface.co/dad-vibes/Mistral-Medium-3.5-128B-vision-rad) | 4.99 GiB | `mistral-medium-35-4card-vision` |
| `mistral-medium-3.5-128b-q4_k_s-eagle.rad` (eight parts; the drafter inside) | [`dad-vibes/Mistral-Medium-3.5-128B-Q4_K_S-EAGLE-rad`](https://huggingface.co/dad-vibes/Mistral-Medium-3.5-128B-Q4_K_S-EAGLE-rad) | 71.05 GiB | `mistral-medium-35-4card-q4ks-eagle` |
| `glm53-flash-iqr-v4.rad` | [`animusnull/glm-5.3-flash-iqr-v4`](https://huggingface.co/animusnull/glm-5.3-flash-iqr-v4) | 158.94 GiB | `glm53-flash-4card-ppc-decode`, `glm53-flash-4card-ppc`, `glm53-flash-4card` |
| `glm53-flash-iqr-v4-mtp.rad` | [`AustinM731/glm-5.3-flash-iqr-v4-mtp`](https://huggingface.co/AustinM731/glm-5.3-flash-iqr-v4-mtp) | 162.60 GiB | `glm53-flash-4card-ppc-decode-mtp` |
| `gpt-oss-120b-iq4r-v4.rad` | [`AustinM731/gpt-oss-120b-iq4r-v4`](https://huggingface.co/AustinM731/gpt-oss-120b-iq4r-v4) | 64.31 GiB | `gpt-oss-120b-iq4r-v4-4card` |

Each profile's comment has its file's SHA-256. See the [local Qwen4 IQ6R profile notes](win/SUPPORT.md#qwen4-35b-a3b-iq6r-with-mtp-gostar77s)
if you already have that container. **Nemotron 3.5 Rerank 8B is not a container:** `nemotron-rerank-1card` serves
NVIDIA's [`nvidia/Nemotron-3.5-Rerank-8B-BF16`](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16)
safetensors folder as it ships (16.78 GB); `-Fetch` fetches the whole folder
([PREVIEW.md, "Reranking"](win/PREVIEW.md#reranking-nemotron-35-rerank-8b)).

#### Fetching with serve.ps1

The simplest way: `-Fetch` downloads the file a profile names in its `# brilliance-fetch:` line, then serves
it, with no edit to the profile.

```powershell
.\serve.ps1 qwen27-preview -Fetch -Bus 3
.\serve.ps1 qwen27-preview -Fetch -Bus 3 -WhatIf   # the plan only: nothing is fetched or started
```

- It prints the repository, revision, resolved commit, destination and each file's size before a byte moves.
- The destination is `<dir>\<owner>\<repo>`: `<dir>` is `-ModelDir`, else `BRILLIANCE_HF_CACHE`, else
  `%LOCALAPPDATA%\radiance\hf`.
- Transfers resume, each file is checked against its SHA-256, and a complete copy is reused (also offline).
- `-Model <path>` serves a file you fetched yourself; `-ModelName` picks the model in a multi-model profile.

**By hand:** download the one file from the repository's "Files" page or with the package's fetcher (resumable,
SHA-256 checked; `HF_TOKEN` authenticates a gated repository):

```powershell
# .\libexec\brilliance\hfget.ps1 <repo-id> <dest-dir> <revision> <file>
.\libexec\brilliance\hfget.ps1 StillDeadcode/qwen3.8-27b-iqr-v4 D:\models\hf\StillDeadcode\qwen3.8-27b-iqr-v4 main qwen3.8-27b-iq4r-l-v4.rad
```

Every profile expects `D:\models\hf\<owner>\<repo>\<file>`. Elsewhere, edit the profile's `model:` line to the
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
- **Reload the YAML** without a restart: `tools\reload-server.ps1 -ProcessId <pid>` or `POST /admin/reload`.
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
  read the telemetry (`/metrics`, `/stats`, `/sessions` and the like) and use the Sandbox chat. Only the
  server's own machine gets the admin routes. The server warns about this at startup.
- **The firewall rule is yours to add:** inbound TCP for the port, from the local subnet, on the Private
  profile only.
- **Behind a reverse proxy, set a key,** and have the proxy pass the client's `Host` header unchanged (nginx:
  `proxy_set_header Host $host;`); otherwise every remote client looks local. TLS belongs at the proxy.
  [docs/GUIDE-BRILLIANCE.md](docs/GUIDE-BRILLIANCE.md#security-the-api-key-guide-66) ("Security") has the
  details.
- **Adopt terms of use before serving other people.** Some model licences (LTX-2.5's, SDXL's) require you to
  pass their use restrictions on. The server shows [win/TERMS-OF-USE.md](win/TERMS-OF-USE.md) at `/terms`, a
  template carrying them: copy it, make it yours, and set `terms-file:` under `server:` to your copy. It is
  not legal advice.

### 8. Optional: run as a Windows service

The LocalSystem service is a **preview in 0.4.1**: setup, dry runs and console-mode checks are tested; an
elevated install, graceful stop, boot and recovery are not yet verified. Unpack into a folder only
administrators can change (such as `C:\Program Files\Brilliance`), review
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
   it before anything is unpacked. A missing or different checksum is refused, and nothing changes.
2. It unpacks the new version beside the one you run, in `versions\<version>\`, and checks every file
   against the package's `MANIFEST.json`.
3. It switches the `current` link to the new version.

If it is interrupted at any point, the version you had keeps running; run `-Update` again. Your models are
not in this folder and are never touched. The active and the previous version are kept, and older ones
are deleted.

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
- **Include:** the release (`0.4.5`, or the `MANIFEST.json` commit), the Adrenalin driver version, the cards
  and `-Bus`, the profile and your changes to it, the exact command (key removed), and the server's log.
- **A server that stopped making progress:** run `bin\brl-stacks.exe` on it before stopping it
  (`tools\STACKS.md`) and attach the output.
- **Upstream Radiance** ([codeberg.org/StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance))
  is for problems that also happen on its Linux build.

## Supported models

Status words as [win/SUPPORT.md](win/SUPPORT.md) records them, measured on four R9700s at -20% board power
(240 W), -50 mV and the stock VRAM clock (2518 MHz). Each model's memory, limits and measured speed:
[win/SUPPORT.md, "At a glance"](win/SUPPORT.md#at-a-glance) and
[Models and card counts](win/SUPPORT.md#models-and-card-counts); what is refused:
[Not supported and refused](win/SUPPORT.md#not-supported-and-refused). "One process a card" is
[process per card](win/SUPPORT.md#one-process-a-card-process-per-card): faster for the big four-card models,
text only.

| Model | Status | Profiles (cards) |
|---|---|---|
| MiniCPM5-2B IQ8R | **Qualified**; **Preview** on the CPU | `minicpm5-2b-1card` (1) |
| Qwen3.8-27B IQ4R-L-V4 | **Qualified** | `qwen27-preview` (1) |
| Qwen3.8-27B IQ8R-V4 | **Soak-clean** | `qwen27-iq8r-1card` (1), `qwen27-iq8r-2card` (2) |
| Qwen3.8-Flash-Next IQR-V4 | **Supported** on 2 and 4; **Runs**: 512K; **Preview** on 1 | `flashnext-2card` (2, recommended), `flashnext-4card` (4), `flashnext-2card-512k` (2), `flashnext-1card` (1) |
| Inkling 2 Mini IQ4R-V4 | **Preview** | `inkling2-mini-iqr-v4-1card` (1) |
| Gemma 4 31B a4, Gemma 4 12B i8g | **Qualified** | `gemma4-31b-1card`, `gemma4-12b-1card` (1) |
| Qwen3.6-35B-A3B IQ8R | **Qualified** | `qwen36-35b-2card` (2) |
| Nemotron 3.5 Bolt E4B I8G and A4 | **Preview** | `nemotron-bolt-e4b-i8g-1card`, `nemotron-bolt-e4b-a4-1card` (1) |
| Nemotron 3.5 Bolt 74B-A9B W4A8 | **Preview** | `nemotron-bolt-74b-2card` (2) |
| Ornith 1.5 9B IQ8R | **Preview** | `ornith-1.5-9b-1card` (1) |
| Ornith 1.5 35B-A3B W4A8 | **Preview** | `ornith-1.5-35b-1card` (1) |
| Ornith 1.5 122B W4A8 + DFlash2 | **Preview** | `ornith-1.5-122b-4card` (4) |
| Ling 3.0 Flash Sante W4A8 | **Preview** | `ling-sante-w4a8-2card` (2), `ling-sante-w4a8-4card` (4) |
| Ling 3.0 Flash Sante EXL3-V3 m300 | **Preview** | `ling-sante-exl3-m300-2card` (2), `ling-sante-exl3-m300-4card` (4) |
| Qwen4-35B-A3B (IQ4R-V4, IQ8R) | **Preview** | `qwen4-35b-1card-df2`, `qwen4-35b-1card-df2-fixed`, `qwen4-35b-1card-mtp` (1); `qwen4-35b-iq8r-2card`, `qwen4-35b-iq8r-df2-2card`, `qwen4-35b-iq4r-2card` (2) |
| EmbeddingGemma 2, Qwen3-ASR 1.7B, Nemotron 3.5 Rerank 8B | **Qualified** | `embeddinggemma2-1card`, `qwen3-asr-1card`, `nemotron-rerank-1card` (1) |
| SDXL base 1.0, Qwen-Image 2.1 IQ8R | **Qualified** for generation | `sdxl-1card`, `qwen-image-1card` (1) |
| Ideogram 4.6 Dev IQ8R-V4 | **Qualified** for generation and one-reference editing | `ideogram-46-dev-iq8r-v4-1card` (1) |
| FLUX.3 [klein] IQ8R, Krea 2 Turbo IQ8R (new in 0.4.0) | **Preview** | `flux3-klein-1card`, `krea2-turbo-1card` (1) |
| Muse Glimmer 30B IQ8R + DFlash (new in 0.4.0) | **Preview** | `muse-glimmer-30b-2card` (2) |
| LTX-2.5 distilled IQ8R | **Qualified** for standalone jobs with `h264_mf` | `ltx-2.5-1card` (1) |
| DeepSeek-V4.1-Flash-1017 (stock UD-IQ1_S) | **Runs, not yet qualified** (preview) | `deepseek41-4card` (4, fastest), `deepseek41-2card` (2, one process a card, faster), `deepseek41-2card-oneproc` (2) |
| Hy4-flash EXL3-V3 m410 and m300 (new in 0.4.1) | **Preview** | `hy4-4card-m410` (4, recommended); `hy4-2card-m300` (2, recommended) |
| Hy4-flash IQR-V4 u3 and u4 | **Preview** | `hy4-4card-dfly-u4` (4); `hy4-2card` (2) |
| ERNIE-5.5-Flash-Preview | **Preview**, four cards only | `ernie55-4card-ppc` (4, one process a card, faster), `ernie55-4card` (4) |
| ERNIE-5.5-Flash-Preview IQ3R-S + DSpark (new in 0.4.1, experimental) | **Preview**, four cards only | `ernie55-4card-iq3rs-ppc-dspark` (4, one process a card, recommended), `ernie55-4card-iq3rs-dspark` (4, one process) |
| ERNIE-5.5-Flash-Preview, eniga's IQR-V4 (new in 0.4.1) | **Preview**, two cards | `ernie55-2card-iqr` (2, one process, DSpark on) |
| GLM-5.3-Flash IQR-V4 | **Preview**, four cards only | `glm53-flash-4card-ppc-decode-mtp` (4, native MTP, recommended), `glm53-flash-4card-ppc-decode` and `glm53-flash-4card-ppc` (4, faster prompts), `glm53-flash-4card` (4, also pictures) |
| GPT-OSS 120B IQ4R-V4 | **Preview** on four cards | `gpt-oss-120b-iq4r-v4-4card` (4 cards, 32K context, text and Harmony tools) |
| Mistral Medium 3.5 128B Q4_K_M and Q4_K_S + EAGLE (new in 0.4.1) | **Preview**, four cards only | `mistral-medium-35-4card`, `mistral-medium-35-4card-eagle`, `mistral-medium-35-4card-q4ks-eagle`, `mistral-medium-35-4card-vision` (4) |
| Ministral 3 3B Instruct bf16 (converted yourself) | **Runs** | `ministral3-3b-1card` (1) |
| Swift-1.5-Qwen3.8-Flash-Next (frank8465's `-tier-l`, `-tier-s`) | **Not run**: not yet tested on Windows | none |
| Other upstream models | **Not run** | none |

Four community conversions (uncensored or abliterated; no shipped profiles) were loaded and checked on Windows:
[Community containers tested on Windows](win/SUPPORT.md#community-containers-tested-on-windows).

## Deprecated and unsupported models

These files and profiles do not load in Brilliance 0.4.1; download the file in the last column instead (no
conversion needed). `serve.ps1` recognises each one by file name, repository or header before loading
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
| Brilliance 0.2.2's DeepSeek-V4.1 profiles `deepseek41`, `deepseek41-tp4`, `deepseek41-tp2x2` | 0.3.0 | `deepseek41-2card` or `deepseek41-4card`, with `deepseek-v4.1-flash-1017-ud-iq1_s-dspark-q8_0.rad` from [`dad-vibes/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-rad`](https://huggingface.co/dad-vibes/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-rad). 0.2.2's DeepSeek-V4.1 containers are not read. `serve.ps1` answers only these profile names here: 0.2.2's DeepSeek file has the same name and repository as bakon3's current uncensored one, so it cannot be told apart by name, and `radiance.exe` refuses it with its own reason |
| Brilliance 0.2.2's GLM-5.3-Flash MXFP4 container `glm-5.3-flash-mxfp4.rad`. 0.2.2's profile `glm53-flash-tp4` | 0.3.0 | `glm53-flash-iqr-v4.rad` (158.94 GiB) from [`animusnull/glm-5.3-flash-iqr-v4`](https://huggingface.co/animusnull/glm-5.3-flash-iqr-v4) with `glm53-flash-4card-ppc` or `glm53-flash-4card` (four cards) |
| Brilliance 0.2.2's Gemma 4 26B-A4B FP8 container `gemma4-26b-a4b-dflash-fp8.rad`. 0.2.2's profile `gemma4-26b-a4b-fp8` | 0.3.0 | No Gemma 4 26B-A4B profile. The profiled Gemma 4 models are `gemma4-31b-a4.rad` (`gemma4-31b-1card`) and `gemma4-12b-i8g.rad` (`gemma4-12b-1card`) |
| A `.rad` of an older format version (from Radiance before 2.x) | 0.3.0 | The model's current container from its repository |
| mikoskinen's EXL3 DeepSeek-V4.1-Flash-1017 container: `deepseek-v4.1-flash-1017-exl3-2.25bpw.rad` from `mikoskinen/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw-rad` | 0.3.3 (Radiance 2.4) | `deepseek-v4.1-flash-1017-uncensored.rad` from [`bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad`](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad) with `deepseek41-2card` or `deepseek41-4card`. Its routed experts use radiance-exl3's format-14 encoding, which Radiance 2.4 removed. The EXL3 Gemma 4 files use the current EXL3-V3 encoding and are not run on Windows cards yet |

Radiance also refuses any container whose weights are block FP8, MXFP4, M2XFP4 or ParoQuant
([win/SUPPORT.md](win/SUPPORT.md#find-your-model-file)), except ERNIE-5.5's MXFP4 routed experts and the MXFP4
in the published DFlash2 drafters. GGUF files and other engines' formats are not served. Layouts that do not
fit, such as ERNIE-5.5 and GLM-5.3 on two cards: [Not supported and refused](win/SUPPORT.md#not-supported-and-refused).

## Feature parity

Radiance 2.9 features on Windows. Details: [win/SUPPORT.md, "Upstream features"](win/SUPPORT.md#upstream-features).

| Radiance feature | On Windows |
|---|---|
| Chat Completions, Responses, Messages; streaming; tools; reasoning | **Yes**: qualified on Qwen3.8-27B; Open WebUI and OpenCode tool round trips pass |
| Grammars and structured output (`response_format`); `/v1/completions`, `/completion`, `/infill` | **Yes**, not qualified. GBNF on chat is refused on Qwen3.8 (use `response_format`) |
| Pictures and video in requests | **Yes**, through the bundled FFmpeg ([H.264](#h264)) |
| Audio in requests; transcription and realtime | **Yes**: EmbeddingGemma 2; Qwen3-ASR 1.7B |
| Embeddings; rerank | **Yes**: EmbeddingGemma 2 (also on the CPU); Nemotron 3.5 Rerank 8B |
| Image generation | **Yes**: SDXL base 1.0, Qwen-Image 2.1 and Ideogram 4.6 Dev (qualified). FLUX.3 [klein] and Krea 2 Turbo (preview) |
| Video generation | **Qualified with `h264_mf`** (LTX-2.5 distilled); `h264_amf` not yet. MP4s are marked AI-generated |
| Speech synthesis (TTS), music generation | **Not supported in 0.4.1**: `/v1/audio/speech` answers 501 |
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
| Windows service (LocalSystem) | **Preview in 0.4.1** ([SERVICE.md](win/SERVICE.md)) |
| `--ngram-placement ram=DIR` | **Partial**: device tests pass; not run end to end |
| Plugin SDK, out-of-tree plugins | **Partial**. The ABI 50 SDK is available from a source build. Rebuild plugins compiled against older SDKs. |
| New in Radiance 2.4 and 2.6 (rotated 4- and 6-bit KV caches, `kv-host-tokens`, `pool`, Raon-1 mini, disaggregated prefill, `checkpoint-dir`, `prefix-cache-save`, the throughput policy and more) | **Built, not run** on Windows cards |
| Tensor parallel on 3 and 8 cards ([docs/TP3.md](docs/TP3.md)) | **Not run**: no three-card profile; the test machine has four cards |
| Streaming KV ([docs/KV-STREAMING.md](docs/KV-STREAMING.md)), LoRA adapters beside the base model, decisions (`/v1/systemone`, `/v1/decisions`), 3-D shapes | **Not run on Windows** |
| Linux `scripts/`; cards other than `gfx1201` | **Not on Windows**; `win/tools` has the Windows tools |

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

### What you need to build from source

- **Git.**
- **Visual Studio Build Tools with the C++ workload:** an MSVC toolset and the Windows SDK 10.0.26100.0.
  MSVC 14.51 is the tested toolset; without it `setup.ps1` takes the newest 14.x after it and warns.
- **Everything else is pinned and fetched by [`win\setup.ps1`](win/setup.ps1)** into `.toolchain\`, each
  archive checked against the SHA-256 in the script, and recorded in `.toolchain\toolchain.json`:

| `.toolchain\` | Version |
|---|---|
| `rocm-venv` | ROCm 10.2.0 (TheRock wheels: ROCm's clang, the SDK, and the `gfx1201` device libraries) |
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

Thanks to **Roberto Franchetti** for one-to-one testing of Brilliance 0.2 on a four-R9700 machine of their
own. Those runs traced the earlier port's pinned-memory limit to the integrated GPU left visible to the
runtime.

Brilliance's public history has one commit per release, so contributors' names don't appear in it.
Thanks to the people who contributed through GitHub:

- **aresstokrat**: issue #1, which led to the 512K two-card Flash-Next profile (0.3.1); issue #4, the
  fix for KV tier transfer staging running out of memory on two cards (0.4.0); and issue #5, which led to
  the startup host-link check, `link-probe` (0.4.0).
- **brianfu9**: the fallback to a newer MSVC 14.x toolset when 14.51 is not installed (PR #2, in 0.3.1).
- **huytrang90**: measurements and two setup pitfalls for the two-card Flash-Next profile (issue #1, 0.3.1).
- **ldissing**: the dashboard's Mean speed weighted by output tokens (PR #3, in 0.3.2).
- **Rico1911**: PRs #9 and #10, ports of upstream Radiance fixes
  [#917](https://codeberg.org/StillDeadcode/radiance/pulls/917) and
  [#882](https://codeberg.org/StillDeadcode/radiance/pulls/882), which Brilliance took in from upstream.

### H.264

What ships for H.264 ([THIRD-PARTY.md, "H.264"](win/licenses/THIRD-PARTY.md#h264), has the whole of it):

- **No H.264 encoder implementation ships in Brilliance 0.4.1.** OpenH264 and x264 are not included.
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
- **Speech synthesis (TTS) is not supported** in 0.4.1; its endpoint answers 501. Music
  generation, which shares that endpoint, is not served either (no model yet); it writes WAV
  or raw PCM and needs no encoder.
- **Decoding H.264 input** (video sent in requests) uses FFmpeg's built-in decoder. H.264 decoding is
  patent-encumbered, and no H.264 patent licence is supplied.
- **The LGPL source** of the bundled FFmpeg is the recipe in [win/ffmpeg](win/ffmpeg/) plus two assets of the
  [v0.3.0-alpha.1 release](https://github.com/adamczhang/Brilliance/releases/tag/v0.3.0-alpha.1): the FFmpeg
  zip, pinned by its SHA-256, whose `source\` folder holds the recipe and patches, and FFmpeg's own `n8.1.3`
  source archive.
