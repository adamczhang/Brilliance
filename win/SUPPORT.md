# Models

Start with `minicpm5-2b-1card` for a first text reply. For a larger model,
match the task and GPU count, check the exact file, then plan memory with
the cards you intend to use. A **profile** is a YAML file that specifies
the model, card layout and serving settings. Download the weights separately.

| What you want to do | Where to start |
|---|---|
| Check your PC | [Windows and GPU requirements](#windows-and-gpu-requirements) · [16 GB cards](#16-gb-cards-rx-9070-series-rx-9060-xt-16-gb) · [RAM by card count](#5-sizing-ram-and-cards) |
| Choose a profile | [Read a profile name](#how-to-read-a-profile-name) · [Setup recommendations](#recommended-quant-one-per-model-family) · [Models by task and card count](#models-and-card-counts) · [Media inputs](#choosing-a-model-for-media) |
| Match an existing file | [File names and revisions](#find-your-model-file) · [Plugins](#plugins) · [Retired profiles](#deprecated-and-unsupported-models) |
| Check whether it fits | [Plan before loading](#check-a-profile-before-loading) · [Context and slots](#context-slots-and-the-kv-cache) · [One process per card](#4-one-process-a-card) |
| Verify support | [Status labels](#at-a-glance) · [Profile coverage](#profile-coverage) · [Qualification evidence](#qualification-evidence) |
| Understand a refusal | [Memory limits](#windows-memory-budget) · [Unsupported layouts](#not-supported-and-refused) · [Known issues](TROUBLESHOOTING.md#known-issues) |

Use [Server](SERVER.md) to start a profile and [Performance](PERFORMANCE.md)
to compare speeds and tune a workload.

## How to read a profile name

[Search offline](SERVER.md#find-a-profile-offline) with `-ListProfiles qwen4`.
The canonical name puts the details in this order, omitting parts that
do not apply.

`model-quant-hardware-features-offload-cache`

For example, `qwen4-35b-1card-16g-brad` is an alias for
`qwen4-35b-iq4r-v4-1x16g-df2-cap15g-pinned-dynamic`.

| Part | Meaning |
|---|---|
| `qwen4-35b` | Model family and size |
| `iq4r-v4` | Quantization, the format used to encode the weights |
| `1x16g` | One 16 GB GPU |
| `df2-cap15g` | DFlash2 drafting and a 15 GiB GPU budget, including existing use |
| `pinned` | Off-card experts use page-locked system RAM |
| `dynamic` | The engine can move eligible experts into VRAM as demand changes |

The [streaming companion](#qwen4-with-a-15-gib-gpu-budget) ends in
`stream-dynamic`. Both allow dynamic caching. They differ in where
off-card experts can live. Use `-ProfileInfo` with either name to check
the built-in settings. For a custom file, read the YAML at the reported
path. Earlier commands still work and YAML filenames are unchanged.
The recommendation and measurement tables keep the original names.
In older names, `fixed` can refer to the drafting window, as in
`qwen4-35b-1card-df2-fixed`.

## Windows editions

**Server** and **Full** include the same 253 profiles, provider libraries,
[model downloader](SERVER.md#fetching-with-the-launcher), [API and Fleet dashboard](SERVER.md), [service support](SERVER.md#windows-service-preview),
FFmpeg, Python management runtime, [support reports](TROUBLESHOOTING.md#diagnostics-and-support-reports)
and [stack capture](TROUBLESHOOTING.md#stalls-and-crashes).

**Full** adds Desktop with µPi, BetterBench, inspection and conversion tools,
stack resolution, hardware validation and self-tests. For Desktop, open
`docs\DASHBOARD.md` in Full ([online guide](https://github.com/adamczhang/Brilliance/blob/main/win/DASHBOARD.md))
or [check startup problems](TROUBLESHOOTING.md#desktop-will-not-open-or-connect).
To change editions, [install in a fresh folder](TROUBLESHOOTING.md#install-in-a-fresh-folder-or-change-editions).

### Windows and GPU requirements

For [RDNA 3 on Windows](https://github.com/adamczhang/Brilliance/blob/v2026.12.31/README.md#rdna-3-on-windows), use a separate source build for one
supported desktop card. The Full and Server ZIPs ship RDNA 4 GPU kernels only.

Use a writable folder on **Windows 11 x64**. Desktop also needs Microsoft Edge
WebView2. Both packages include the serving runtime and GPU code for `gfx1201`
and `gfx1200`. The engine selects the matching code for each card. The tested
AMD driver is Adrenalin 26.11.2 (32.0.32029.2010). Later drivers are unverified.
The maintainers tested R9700s. Contributors supplied the RX results.

| Hardware | Support and evidence |
|---|---|
| Radeon AI PRO R9700 (`gfx1201`, 32 GB) | Tested on one, two and four cards. Check the [profile evidence](#profile-coverage) for the exact combination. |
| RX 9060 series (`gfx1200`, up to 16 GB) | **Preview** in both editions. Start with `minicpm5-2b-1card`, the only choice here for 8 GB. An RX 9060 XT passed `device_test`, named self-tests, MiniCPM5-2B load and reply, and a clean Ctrl-Break stop on 0.4.5 ([#20](https://github.com/adamczhang/Brilliance/issues/20), AMD 32.0.32029.2010, Windows 11 build 26300). The 2026.12.18-r2 kit also passed with `qwen4-35b-1card-16g` ([#47](https://github.com/adamczhang/Brilliance/issues/47)). |
| RX 9070 series (`gfx1201`, 16 GB) | **Preview**. These cards share the R9700's code and have half the memory. An RX 9070 XT passed the 2026.12.20 validation kit with `minicpm5-2b-1card` ([#51](https://github.com/adamczhang/Brilliance/issues/51)). Most 16 GB profiles budget 14 GiB. [Qwen4 also offers a 15 GiB budget](#qwen4-with-a-15-gib-gpu-budget). |
| RX 7900 series (`gfx1100`) | Experimental single-card source build only. [Earlier RX 7900 XT testing](https://github.com/adamczhang/Brilliance/pull/32) covered Qwen4 DFlash2 text. The [2026.12.18-r2 source](https://github.com/adamczhang/Brilliance/pull/40#issuecomment-7860402983) passed four RDNA3 device tests and a short one-card generation. Multi-card use remains unverified. See “RX 7900 source build” in the repository README. |
| RX 7800 XT (`gfx1101`, 16 GB) | Experimental single-card [source build](https://github.com/adamczhang/Brilliance/blob/main/docs/WINDOWS-CORE.md#rx-7800-xt-source-build) only. [jazzatar](https://github.com/adamczhang/Brilliance/pull/69) contributed the setup changes and reported testing on this card. The integrated build remains unverified on this hardware. |
| RX 7700 XT (`gfx1101`) and RX 7600 / 7600 XT (`gfx1102`) | Experimental single-card source builds only. Windows compilation checked. Native operation on these cards remains unverified. |
| RX 7650 GRE (`gfx1102`, 8 GB) | Experimental source build. [satorill reported](https://github.com/adamczhang/Brilliance/pull/73) MiniCPM5-2B IQ8R loading and replying on Windows with an exact-chip build and `gpu-memory-mib: 6656`. A 2026.12.31 `gfx1102` source build served the same model with that budget and matched the 2026.12.27 build; see [the validation note](https://github.com/adamczhang/Brilliance/blob/main/win/rdna3/rx7650gre-validation.md) and [the example profile](https://github.com/adamczhang/Brilliance/blob/main/win/rdna3/minicpm5-2b-1card-gfx1102-8g.yaml). The default preset, generic build and packaged operation remain unverified on this card. |
| Other GPU architectures or Windows before 11 | Outside package support. |

Full includes `docs\VALIDATE-RDNA4.md`. You can file its short functional report as a GitHub
issue. For a 9070, use the RX 9070 validation form.

Without a usable GPU, add `-Cpu` to the [server command](SERVER.md#start-a-profile).
MiniCPM5-2B on the CPU is a slower preview with drafting disabled. A GPU
launch never switches to the CPU automatically.

Allow disk space for the ZIP, extraction, weights and temporary download
parts. Keep at least 6 GiB of system RAM available after the load. Large
models can use tens of GiB of host memory across several cards. Check
[RAM by card count](#5-sizing-ram-and-cards) and the [16 GB presets](#16-gb-cards-rx-9070-series-rx-9060-xt-16-gb)
before downloading.

## At a glance

Check [GPU requirements](#windows-and-gpu-requirements) and [RAM by card count](#5-sizing-ram-and-cards)
first. The status column describes which checks a model passed. Use the host
memory column to estimate fit. Performance figures in this compatibility table come from earlier
tests. For current results see [December 29 measurements](PERFORMANCE.md#speed-card-measurements).
For new configurations see [Hy4.1](#hy41-flash-iqr-v4), [NemoChonk](../docs/NEMOCHONK.md),
[DeepSeek 1214 V2](#deepseek-v41-flash-1214-iqr-v4-u2fast) and [Muse Glimmer M595](#muse-glimmer-15-30b-ktquant-v22-m595).

| Word | Meaning |
|---|---|
| **Qualified** | Passed Brilliance's qualification checks on Windows for the APIs and inputs named |
| **Soak-clean** | Ran a long soak at its settings without a fault |
| **Supported** | The recommended layout, with its known issues handled and documented; long-run stability may be unproven, and the row says so |
| **Preview** | Loads and serves within the documented scope (smoke, API and consistency checks); not soaked or fully qualified |
| **Runs** | Loads and passed the functional checks named, fewer than a preview's. |
| **Qualification pending** | Profiles are listed for setup. Windows checks have yet to establish support for this container. |
| **Not run** | No Windows evidence either way |
| **Not supported** | A known boundary of this build: no profile, a layout that does not fit, or a missing feature |
| **Refused** | The launcher or engine stops before loading, says what it found and what to use instead ([Not supported and refused](#not-supported-and-refused)) |

<details>
<summary>Earlier model checks, memory needs and throughput</summary>

| Model (container size) | Status | Profiles (cards) | Host memory | Main limits | Speed, tok/s |
|---|---|---|---|---|---|
| MiniCPM5-2B IQ8R (3.04 GiB) | **Qualified** on 1 card; **Preview** on the CPU | `minicpm5-2b-1card` (1) | 510 MiB pinned | Cancelling an active decode is unverified. CPU: drafting off (issue 10) | - |
| Qwen3.8-27B IQ4R-L-V4 (17.42 GiB) | **Qualified** | `qwen27-preview` (1) | None beyond the card | 2 and 4 cards not run | 66.8 · 4 streams: 223.2 total. About 30 with DFlash2 off (A/B benchmark, not on the speed card) |
| Qwen3.8-27B IQ8R-V4 (27.58 GiB) | **Soak-clean** | `qwen27-iq8r-1card` (1), `qwen27-iq8r-2card` (2) | None beyond the cards | On 1 card about 3 GiB is left for the KV cache | `qwen27-iq8r-2card` 85.4 · 4 streams: 272.1 total |
| Flash-Next IQR-V4 with Looper | **Preview** | `flashnext-2card-looper` (2), `flashnext-4card-looper` (4) | 16 GiB host pool on 2 cards. All experts on GPU on 4 cards | Two passes, 32K context, 4 slots | Unmeasured |
| Qwen4 IQ4R-V4 with DFlash2 and HC-Cascade | **Preview** | `qwen4-35b-1card-df2-hc-cascade` (1) | Same base model as `qwen4-35b-1card-df2` | Reasoning only, 200K context, 4 slots | Unmeasured |
| Qwen3.8-Flash-Next IQR-V4 (113.32 GiB) | **Supported** on 2 and 4 cards; **Runs** at 512K; **Preview** on 1 card | `flashnext-4card` (4), `flashnext-2card` (2), `flashnext-2card-512k` (2), `flashnext-1card` (1) | 4 cards: none. 2 cards: 16 GiB pinned. 1 card: 43,000 MiB pinned, about 80 GiB free needed | 2 cards: a lost write is re-sent (issue 1). Output can vary when requests share a step (issue 8). Long-run stability unproven. 1 card: no faster with more requests | `flashnext-4card` 220.1 · 8 streams: 639.0 total / `flashnext-2card` 168.8 · 8 streams: 616.0 total / `flashnext-2card-512k` 177.5 · 2 streams: 280.4 total. Prefill about 6,050 at 32K on 4 cards (separate benchmark). 1 card: about 63 (A/B benchmark, not on the speed card) |
| Inkling 2 Mini IQ4R-V4 + DFlash2 (14.43 GiB) | **Preview** | `inkling2-mini-iqr-v4-1card` (1), `inkling2-mini-iqr-v4-1card-16g` (1, 16 GB cards) | None beyond the card | Not soaked; 2 cards not run | 147.8 · 4 streams: 332.4 total |
| Gemma 4 31B a4 (19.95 GiB) | **Qualified** | `gemma4-31b-1card` (1) | None beyond the card | Audio is refused (501) | - |
| Gemma 4 12B i8g (13.79 GiB) | **Qualified** | `gemma4-12b-1card` (1) | None beyond the card | - | - |
| Qwen3.6-35B-A3B IQ8R (35.04 GiB) | **Qualified** | `qwen36-35b-2card` (2) | None beyond the cards | Audio is refused (501). Thinks first by default. A required tool call can repeat | 209.8 · 4 streams: 571.1 total |
| Nemotron 3.5 Bolt E4B I8G (12.85 GiB) | **Preview** | `nemotron-bolt-e4b-i8g-1card` (1), `nemotron-bolt-e4b-i8g-1card-16g` (1, 16 GB cards) | 8.74 GiB pinned | Text, tools, pictures, video and audio. Eight 65,536-token sessions | 159.7 · 8 streams: 940.0 total |
| Nemotron 3.5 Bolt E4B A4 (11.52 GiB) | **Preview** | `nemotron-bolt-e4b-a4-1card` (1) | 8.07 GiB pinned | Text, tools, pictures, video and audio. Four 65,536-token sessions | Screen: 183.0 for one request, 476.1 total at four |
| Nemotron 3.5 Bolt 74B-A9B W4A8 (43.10 GiB) | **Preview** | `nemotron-bolt-74b-2card` (2) | 6.41 GiB pinned | Text, tools, pictures and video. Four 40,960-token sessions. Peak 30.88 GiB per R9700 | 137.3 · 4 streams: 302.8 total |
| Nemotron Cascade 3 30B IQ6R (24.39 GiB) | **Preview** | `nemotron-cascade-3-30b-iq6r-1card` (1) | 6.55 GiB pinned | Text and tools. Four 262,144-token sessions. Peak 30.52 GiB on the R9700. Not soaked. The file was calibrated on chats from HuggingFaceH4/no_robots (CC-BY-NC-4.0), as [its model card](https://huggingface.co/kr4ckhe4d/Nemotron-Labs-Cascade-3-30B-A3B-Radiance-IQ6R) says | 135.0 · 4 streams: 322.4 total |
| Nemotron Cascade 3 30B IQ4R-V4 (18.68 GiB) | **Preview** | `nemotron-cascade-3-30b-iq4r-1card` (1) | 6.55 GiB pinned | Text and tools. Four 262,144-token sessions. Peak 21.74 GiB on the R9700. Not soaked | 109.1 · 4 streams: 305.0 total |
| Ornith 1.5 9B IQ8R (10.71 GiB) | **Preview** | `ornith-1.5-9b-1card` (1), `ornith-1.5-9b-1card-16g` (1, 16 GB cards) | 5.56 GiB pinned | Text, tools, pictures and video on the recommended profile. Eight 128K sessions | 95.4 · 8 streams: 628.8 total |
| Ornith 1.5 35B-A3B W4A8 (19.75 GiB) | **Preview** | `ornith-1.5-35b-1card` (1), `ornith-1.5-35b-1card-16g` (1, 16 GB cards) | 5.47 GiB pinned | Text, tools, pictures and video on the recommended profile. Eight 96K sessions | 165.2 · 8 streams: 625.3 total |
| Ornith 1.5 122B W4A8 + DFlash2 (64.02 GiB) | **Preview** | `ornith-1.5-122b-4card` (4) | 13.52 GiB pinned | Text, tools, pictures and video on the recommended profile. Eight 224K sessions. The fourth card peaked at 28.93 GiB with extra VRAM reserved | 119.7 · 8 streams: 430.9 total |
| Relic-Y2K-20B-Chat IQ8R-V4 (19.80 GiB) | **Preview** | `relic-y2k-20b-iq8r-v4-1card` (1) | 2.21 GiB pinned | Text, one 32,768-token session | 29.6 |
| NemoSand Nano H385 Q8_0 (245.65 GiB) | **Preview** | `nemosand-nano-2card` (2), `nemosand-nano-4card` (4) | 8 GiB host pool and mapped table | Text, fixed MTP3, eight 4,096-token slots, or two of 131,072 with the prefix cache (`nemosand-nano-2card-long`) | See BetterBench below |
| NemoChonk Nano IQ2R-XL (34.34 GiB) | **Preview** | `nemochonk-nano-iq2r-xl-df2-1card` (1), `nemochonk-nano-iq2r-xl-df2-2card` (2) | 4.61 GiB pinned | Text, tools and pictures. DFlash2, one 32K session, Pixtral in RAM | See [Setup recommendations](#recommended-quant-one-per-model-family) |
| NemoChonk Flash pruned IQ3R-S (160.46 GiB) | **Preview** | `nemochonk-flash-pruned-4card` (4) | 52 GiB host pool. Allow 100 GiB available | Text, tools and pictures. MTP, one 32K session, Pixtral in RAM | See [Setup recommendations](#recommended-quant-one-per-model-family) |
| NemoChonk Flash pruned GPTQ (165.72 GiB) | **Preview** | `nemochonk-flash-pruned-iq3r-gptq-4card` (4) | 54 GiB host pool. Allow 102 GiB available | Text, tools and pictures. MTP, one 32K session, Pixtral in RAM | See the [memory check](#when-a-stock-profile-exceeds-host-memory) |
| NemoChonk Nano 95B-A7B Preview (55.15 GiB) | **Preview** | `nemochonk-nano-2card` (2) | 8 GiB host pool plus encoder and runtime memory | Text, pictures, tools, MTP depth 2, one 32,768-token session | 138.4 |
| Ling 3.0 Flash Sante W4A8 (64.10 GiB) | **Preview** | `ling-sante-w4a8-2card` (2) | Available RAM fell by 20.05 GiB | Text and tools. 1 full 65,536-token session | 117.2 |
| Ling 3.0 Flash Sante W4A8 (64.10 GiB) | **Preview** | `ling-sante-w4a8-4card` (4) | Available RAM fell by 8.73 GiB | Text, tools and reasoning. 8 full 65,536-token sessions | 166.21 at 5K, MTP depth 2 |
| Ling 3.0 Flash Sante EXL3-V3 m300 (47.70 GiB) | **Preview** | `ling-sante-exl3-m300-2card` (2) | Available RAM fell by 5.29 GiB | Text and tools. 4 full 98,304-token sessions | 186.7 · 4 streams: 418.4 total |
| Ling 3.0 Flash Sante EXL3-V3 m300 (47.70 GiB) | **Preview** | `ling-sante-exl3-m300-4card` (4) | Available RAM fell by 7.68 GiB | Text measured. 8 full 65,536-token sessions | 125.8 · 8 streams: 543.4 total |
| Qwen4-35B-A3B IQ4R-V4, with DFlash2 (39.85 GiB) or MTP (39.80 GiB) | **Preview** | `qwen4-35b-1card-df2` (1), `qwen4-35b-2card-df2` (2), `qwen4-35b-1card-df2-fixed` (1), `qwen4-35b-1card-mtp` (1), `qwen4-35b-1card-16g` (1, 16 GB cards) | About 7 GiB, plus up to 19 GiB in Windows' file cache. 26.1 GiB with the n-gram table pinned (`ngram-placement: ram`) | Text and tools. Recommended profiles accept pictures and video. Not soaked. The adaptive draft window can change greedy text between runs; `qwen4-35b-1card-df2-fixed` repeats exactly, including JSON-schema and tool replies | `qwen4-35b-1card-df2` 192.1 · 4 streams: 493.2 total / `qwen4-35b-2card-df2` 261.3 · 8 streams: 977.3 total / `qwen4-35b-1card-mtp` 203.7 · 4 streams: 507.5 total / `qwen4-35b-1card-16g` 182.1 · 2 streams: 283.0 total |
| Qwen4-35B-A3B IQ8R (54.52 GiB), IQ8R + DFlash2 (54.20 GiB), rkcth's IQ4R-v4 (40.50 GiB) | **Preview** | `qwen4-35b-iq8r-2card`, `qwen4-35b-iq8r-df2-2card` (2), `qwen4-35b-iq4r-2card` (2) | Available falls 3.6-5.4 GiB at start. Windows' commit charge reads both cards' VRAM plus about 5 GiB | Text and tools. Recommended profiles accept pictures and video. Not soaked | `qwen4-35b-iq8r-df2-2card` 233.8 · 8 streams: 834.4 total |
| Muse Glimmer 30B IQ8R + DFlash (35.66 GiB) | **Preview** | `muse-glimmer-30b-2card` (2) | Available falls about 5-11 GiB at start | Thinks first. Pictures and video checked. No soak yet | 112.1 · 4 streams: 234.9 total |
| Muse Glimmer 1.5 30B KTQ-v1 m500 + DFlash2 (25.19 GiB) | **Preview** | `muse-glimmer-1.5-30b-ktq-1card` (1) | 11.64 GiB pinned: the 2.50 GiB token embedding, the 3.24 GiB vision tower and checkpoints | Thinks first, also on media requests; asking for no thinking stops it, or with tools gives the least. Give pictures and video a few thousand tokens. Text, tools, pictures and video. Eight 1,048,576-token sessions share 9.76 GiB of int8 KV. Peak 31.05 GiB on the R9700. Not soaked | 86.9 · 8 streams: 222.1 total |
| Muse Glimmer 1.5 30B KTQ-v1 h650 + DFlash2 (30.82 GiB) | **Preview** | `muse-glimmer-1.5-30b-ktq-2card` (2) | 10.23 GiB pinned; the cards exchange through host memory | Thinks first, also on media requests; asking for no thinking stops it, or with tools gives the least. Text, tools, pictures and video. Eight 1,048,576-token sessions share 13.01 GiB of BF16 KV a card. Peak 30.99 GiB per R9700. Not soaked | 86.8 · 8 streams: 195.2 total |
| Muse Glimmer 1.5 30B KTQ-v1 h700 + DFlash2 (32.28 GiB) | **Preview** | `muse-glimmer-1.5-30b-ktq-2card-h700` (2) | The cards exchange through host memory | Thinks first, also on media requests; asking for no thinking stops it, or with tools gives the least. Text, tools, pictures and video. Eight 1,048,576-token sessions, BF16 KV. Peak 30.98 GiB per R9700. Not soaked | - |
| Muse Glimmer 1.5 30B KTQ-v1 M555 + DFlash2 (25.58 GiB) | **Preview** | `muse-glimmer-1.5-30b-ktq-2card-m555` (2) | The cards exchange through host memory | Text, tools, pictures and video. Eight slots share the BF16 KV cache. | See below |
| Muse Glimmer 1.5 30B KTQuant v2.2 M595 + DFlash2 (26.68 GiB) | **Preview** | `muse-glimmer-1.5-30b-ktq-1card-m595` (1), `muse-glimmer-1.5-30b-ktq-2card-m595` (2) | Vision in host memory on one card, on the GPUs with two | Text, tools, pictures and video. Eight slots share the cache. | [Measurements](#muse-glimmer-15-30b-ktquant-v22-m595) |
| Muse Glimmer 1.5 30B KTQuant v2.3 M595 + DFlash2 (26.68 GiB) | **Preview** | `muse-glimmer-1.5-30b-ktq-1card-m595-v23` (1), `muse-glimmer-1.5-30b-ktq-2card-m595-v23` (2) | Same placement as v2.2 | Keep the v2.3 file in its own folder. | [File and profiles](#muse-glimmer-15-30b-ktquant-v23-m595) |
| Muse Glimmer 1.5 30B IQ8R + DFlash2 (34.04 GiB) | **Preview** | `muse-glimmer-1.5-30b-2card` (2) | Available fell about 12 GiB at start | Thinks first. Text, tools, pictures and video. Eight 262,144-token sessions. Peak 26.3 GiB per R9700. Not soaked | 110.3 · 8 streams: 360.2 total |
| Muse Glimmer 1.5 30B U5 + DFlash2 (25.73 GiB) | **Preview** | `muse-glimmer-1.5-30b-u5-1card` (1) | 2.50 GiB token embedding pinned; Available fell about 9.3 GiB at start | Thinks first; asking for no thinking stops it, or with tools gives the least. Text, tools and pictures. Sixteen 262,144-token sessions share 767,104 tokens of KV. Peak 31.0 GiB on the R9700. Not soaked | 72.3 · 8 streams: 300.7 total (7 drafts; 15 drafts 74.6 / 303.6) |
| FLUX.3 [klein] IQ8R (9.35 GiB) | **Preview** | `flux3-klein-1card` (1) | None beyond the card | Non-commercial licence; gated | - |
| Krea 2 Turbo IQ8R (16.37 GiB) | **Preview** | `krea2-turbo-1card` (1) | None beyond the card | Generation only (edits answer 501). With `n` above 1, pictures differ from the same seeds made one at a time: use `n: 1` to reproduce. Gated | - |
| EmbeddingGemma 2 bf16 (1.40 GiB) | **Qualified** on 1 card and the CPU | `embeddinggemma2-1card` (1) | 286 MiB pinned | Inputs over 8,192 tokens are refused | - |
| Qwen3-ASR 1.7B bf16 (4.09 GB) | **Qualified** | `qwen3-asr-1card` (1) | None beyond the card | - | Realtime transcript about 0.075 s after the commit |
| Nemotron 3.5 Rerank 8B BF16 (16.78 GB) | **Qualified** | `nemotron-rerank-1card` (1) | 1.00 GiB pinned | Pairs over 32,768 tokens are refused | - |
| SDXL base 1.0 bf16 (6.39 GiB) | **Qualified** for generation | `sdxl-1card` (1) | None beyond the card | Edits answer 501; pictures come back as base64 | About 5.4 s per 1024x1024 picture at 28 steps |
| Ideogram 4.6 Dev IQ8R-V4 (23.61 GiB) | **Qualified** for generation and one-reference editing | `ideogram-46-dev-iq8r-v4-1card` (1) | 26.46 GiB peak VRAM in the Windows check | One image per request and up to 1,048,576 output pixels. [Setup and licence](#ideogram-46-dev-iq8r-v4) | - |
| Qwen-Image 2.1 IQ8R (16.13 GiB) | **Qualified** for generation | `qwen-image-1card` (1) | None beyond the card | Some edits come out with colour noise (issue 13). Non-commercial licence | - |
| LTX-2.5 distilled IQ8R (36.86 GiB) | **Qualified** for standalone jobs with `h264_mf` | `ltx-2.5-1card` (1) | About 15.9 GiB pinned | AMD AMF encoding unverified. At most 161 frames (6.7 s) | - |
| DeepSeek-V4.1-Flash-1214, IQR-V4 u2fast (251.94 GiB) | **Runs** with one process per card | `deepseek41-4card-wave4` (4), `deepseek41-4card-heat36` (4), `deepseek41-4card-pool36` (4), `deepseek41-2card` (2), `deepseek41-2card-oneproc` (2) | TP4 DSpark 52 GiB pinned pool, TP4 BF16 42 GiB pinned, TP2 40 + 24 GiB, plus startup overhead | Requires `deepseek41-1214-minja.jinja`. One 32K session. These profiles accept still images | At 5K, BF16 49.16 without the recording or 48.55 with it, Wave 4 40.20 · TP2 5.2 on the earlier speed card |
| Hy4-flash EXL3-V3 m410 (139.88 GiB), new in 0.4.1 | **Preview** | `hy4-4card-m410` (4) | About 15 GiB of available RAM, plus optional file cache | Text, tools, pictures and video. No soak yet. Drafting changes greedy text; `BRILLIANCE_EXACT_VERIFY=1` makes it match drafting off (issue 5). Mean KL 0.0073 against bf16 | 75.2 · 8 streams: 307.3 total. Prefill 3,344 at 8K (separate benchmark) |
| Hy4-flash EXL3-V3 m300 (120.89 GiB), new in 0.4.1 | **Preview** | `hy4-2card-m300` (2), `hy4-2card-m300-batch2048` (2) | 17,408 MiB expert pool and a pinned vision tower. Allow about 28 GiB, plus optional file cache | Text, tools, pictures and video. No soak yet. Drafting changes greedy text, also with `BRILLIANCE_EXACT_VERIFY=1`; `-Draft off` for plain decoding's text (issue 5). Mean KL 0.0239 against bf16 (u3: 0.0178) | `hy4-2card-m300` 74.5 · 2 streams: 97.2 total / `hy4-2card-m300-batch2048` 82.2 · 2 streams: 114.5 total. Prefill 2,817 at 8K (separate benchmark) |
| Hy4-flash IQR-V4 u3 (128.61 GiB) | **Preview** | `hy4-2card` (2) | 17,408 MiB pinned | Text and tools. Not soaked. No drafting | Decode about 57 |
| Hy4-flash IQR-V4 u4 (140.11 GiB) | **Preview** | `hy4-4card-dfly-u4` (4) | Vision in RAM, optional 60.24 GiB table cache | Text, tools, pictures and video. Drafting changes greedy text. `BRILLIANCE_EXACT_VERIFY=1` makes it match drafting off (issue 5) | 142.59 at 5K |
| ERNIE-5.5-Flash-Preview IQ3R-S + DSpark (120.12 GiB, experimental) | **Preview** on 4 cards | `ernie55-4card-iq3rs-ppc-dspark` (4, one process a card), `ernie55-4card-iq3rs-dspark` (4) | Nearly every expert on the cards; Available falls about 26 GiB | Text and tools. One request at a time. Not soaked. Lossier than the MXFP4 container, but every checkable answer was correct on both. Runs as its own server; not in the Sandbox. One process a card starts in about 80 s: since 0.4.6 the experts are split by width, so each rank reads about half the container. `expert-split: 128,128,128,128` starts in about 26 s but decodes about 9% slower (2026-12-13). | 5K prompt, one process per card 92.21, one process 78.29 |
| ERNIE-5.5-Flash-Preview, eniga's IQR-V4 (127.0 GiB) | **Preview** on 2 cards | `ernie55-2card-iqr` (2) | 40 GiB pinned plus 36 GiB of RAM; start with about 95 GiB available | Text and tools. About 1.45 GiB a card is read from the drive. Lossier than MXFP4. Not soaked. Runs as its own server; not in the Sandbox. | 14.5 · 2 streams: 17.4 total |
| ERNIE-5.5-Flash-Preview, Changlang1's u21 (121.44 GiB) | **Preview** on 2 cards | `ernie55-u21-2card` (2) | 40 GiB pinned plus 36 GiB of RAM, the memory shape of `ernie55-2card-iqr` | Text and tools; 199,936-token context. Mixed u3/u4 experts. Not soaked. Runs as its own server; not in the Sandbox. | 10.9 |
| ERNIE-5.5-Flash-Preview IQ8R trunk, MXFP4 experts (154.62 GiB) | **Preview** on 4 cards | `ernie55-4card-ppc` (4, one process per card), `ernie55-4card` (4, one process) | With one process per card allow 91 GiB available, 57 GiB pinned pool. One process uses 18 GiB pinned and up to 48 GiB in ordinary RAM | Text, reasoning and tools. DSpark with one process per card, drafting off in one process. One request at a time, outside the Sandbox | 61.92 and 30.73 at 5K |
| GLM-5.3-Flash IQR-V4 + native MTP (162.60 GiB) | **Preview** on 4 cards | `glm53-flash-4card-ppc-decode-mtp` (4) | 56 GiB expert pool. Allow 94 GiB available | Text, tools, reasoning, pictures. Native MTP depth 2 | 41.72 at 5K |
| GLM-5.3-Flash IQR-V4 (158.94 GiB) | **Preview** on 4 cards | `glm53-flash-4card-ppc-decode` (4), `glm53-flash-4card-ppc` (4), `glm53-flash-4card` (4) | Allow 86 GiB available for one process per card. One process uses an 18 GiB pool and 40 GiB RAM store | Text, pictures, tools and reasoning. No drafting | At 5K, 31.91, 30.24 and 10.51 respectively |
| GPT-OSS 120B IQ4R-V4 (64.31 GiB, Apache-2.0) | **Preview** on 4 cards | `gpt-oss-120b-iq4r-v4-4card` (4) | Routed experts in VRAM. Peak about 17.6 GiB per card on four R9700s | 32K context, BF16 KV, text, reasoning and Harmony tools. Four concurrent requests passed | 121.60 at 5K |
| Mistral Medium 3.5 128B Q4_K_M (73.02 GiB) and Q4_K_S + EAGLE (71.05 GiB) | **Preview** on 4 cards; not in the recommended list | `mistral-medium-35-4card` (4), `mistral-medium-35-4card-eagle`, `mistral-medium-35-4card-q4ks-eagle` (4) | Available falls about 5 GiB | 32K, two requests at once. Not soaked. Licence: no rights above US$20 million monthly revenue. Not retested for this release | 27.1 · 2 streams: 36.9 total (an earlier release's check; local fused conversion with EAGLE). On the 0.4.2 test machine Q4_K_S gave 28.7 and 39.6 at two. Earlier A/B gave about 22 tok/s with EAGLE off |
| Mistral Medium 3.5 128B Q4_K_M with Pixtral and EAGLE | **Preview** on 4 cards | `mistral-medium-35-4card-vision` (4) | Available fell about 14–16 GiB on the test system | One 32K request at a time. EAGLE is on by default. `-Draft off` keeps pictures and disables drafting. Greedy text matched drafting off on 7 of 8 prompts, with one near-tie at token 50. All 6 picture answers matched | About 50–51% of picture-prompt draft tokens accepted. Bus 32 peaked at about 28.86 GiB |
| Ministral 3 3B Instruct bf16 (7.9 GiB, converted yourself) | **Runs** | `ministral3-3b-1card` (1) | None beyond the card | Validation model for Mistral Medium 3.5; no published container | - |
| Swift-1.5 Qwen3.8-Flash-Next (frank8465's `-tier-l` and `-tier-s`) | **Not run** | No profile | - | - | - |
| Community conversions ([three checked once](#community-containers-tested-on-windows)) | No status word | No profile | - | Uncensored or abliterated by their authors | - |
| Other upstream models | **Not run** | No profile | - | No other model or modality has run on Windows | - |

</details>

### Recommended quant (one per model family)

Choose the row for your model family, then match the profile to your card
count. A recommendation can still be in Preview. Check the [status](#at-a-glance)
and [context and slots](#context-slots-and-the-kv-cache) for your workload.
Use `-ProfileInfo` for an offline review. `-Fetch -WhatIf` can contact
the repository. To [save a default](SERVER.md#choose-cards-and-save-defaults),
use `-Setup -Profile <name>` with the chosen profile.

**Download availability.** Keep a matching local copy for the two-card ERNIE
IQR and Bolt E4B recommendations. Anonymous access to their original sources
failed, as it did for the pinned Ling Sante W4A8 and EXL3 revisions. Use the
exact files and any required templates. Gemma 4 downloads are archived.

Setup uses the fastest measured single-request profile for each family and
card count that passed the input checks. The comparison used 5,000 uncached
tokens after templating and 256 greedy output tokens including reasoning.
Rates exclude prompt processing. Small differences can vary between runs.
These figures predate Brilliance 3 and remain separate from the short prompts
in the [speed card](PERFORMANCE.md#speed-card-measurements).

The Windows source build used Radiance 2.13.0 on 32 GiB Radeon AI PRO R9700s
at 225 W (−25% board power), −25 mV, −400 MHz core offset and 2518 MHz VRAM.
Hy4.1 Flash, Nano M382 and DeepSeek 1214 V2 used 255 W (−15% board power), −50 mV, −400 MHz core offset and 2700 MHz VRAM.
Four-card runs reserved extra VRAM on the fourth card. The 16 GB profile ran
on an R9700 with a 14 GiB limit.
The two-card ERNIE IQR and Ling W4A8 measurements used fixed expert placement.
Both profiles now allow dynamic promotion. See [how experts move](#how-experts-move-during-a-session).

| Family | Profile (cards) | Container | Decode, tok/s | Notes |
|---|---|---|---|---|
| ERNIE-5.5-Flash-Preview | `ernie55-4card-iq3rs-ppc-dspark` (4), `ernie55-2card-iqr` (2, preview); its own server, not in the Sandbox | 4 cards: [gostar77's IQ3R-S](https://huggingface.co/gostar77/ernie-5.5-flash-iq8r-dspark-radiance), `ernie55-iq3rs-iq8r-h8-dspark-experimental.rad`; 2 cards: eniga's IQR-V4 (local copy) | 2 cards — 12.38 · 4 cards — 92.21 | The MXFP4 container (`ernie55-4card-ppc`, `ernie55-4card`): higher fidelity. See the earlier measurements in [At a glance](#at-a-glance). IQ3R-S's greedy text matched MXFP4 on 4 of 20 prompts; every checkable answer was correct on both |
| DeepSeek-V4.1-Flash-1214 | `deepseek41-4card-pearcenator-v2` (4) | [V2 with DSpark](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-IQR-V4-1.83bpw-RAD/tree/50f2f4ff3e0e54f6613e276d434c31243bd34371) | 4 cards — 57.95 | Allow 78 GiB available RAM and use the V2 chat template from the same revision. |
| Hy4.1 Flash | `hy41-ktq-2card` (2), `hy41-iqr-4card` (4) | 2 cards — [Dyluhn's KTQ M350](https://huggingface.co/Dyluhn/Hy4.1-flash-KTQ-3.5bpw-radiance), 4 cards — [Pearcenator's IQR-V4 4.66 bpw V2](https://huggingface.co/Pearcenator/Hy4.1-flash-IQR-V4-4.66bpw-RAD/tree/3a006e789ba65bf03668cd455ec4e477ed02da71) | 2 cards — 87.04 · 4 cards — 144.85 | [DFly2.1, pictures and video](#hy41-flash-iqr-v4). |
| Qwen3.8-Flash-Next | `flashnext-4card` (4), `flashnext-2card` (2) | [IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) | 2 cards — 171.60 · 4 cards — 216.65 | Swift-1.5 `-tier-l` and `-tier-s`: not run, no profile |
| Qwen4-35B-A3B | `qwen4-35b-1card-df2` (1), `qwen4-35b-iq8r-df2-2card` (2) | 1 card — [davetha's IQ4R-V4 + DFlash2](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2), 2 cards — [IQ8R + DFlash2](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn) | 1 card — 218.81 · 2 cards — 269.25 | For two cards the smaller IQ4R also supports a fixed draft window. Its adaptive profile preloads the lookup table when RAM allows. |
| Qwen4-35B-A3B, 16 GB cards | `qwen4-35b-1card-16g` (1) | davetha's IQ4R-V4 + DFlash2 | 1 card — 128.39 | R9700 limited to 14 GiB. |
| Qwen3.8-27B | `qwen27-preview` (1), `qwen27-iq8r-2card` (2) | [IQ4R-L-V4](https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4) on one card, IQ8R-V4 on two | 1 card — 76.94 · 2 cards — 103.93 | The two-card file uses IQ8R for higher precision. |
| Inkling 2 Mini | `inkling2-mini-iqr-v4-1card` | [StillDeadcode's IQ4R-V4 + DFlash2](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4) | 1 card — 118.57 | Radiance 2.3 and later refuse the older IQ8R and DSpark files |
| Nemotron 3.5 Bolt E4B | `nemotron-bolt-e4b-i8g-1card` | keptn's I8G + DFlash (local copy) | 1 card — 170.40 | A4 is 1.33 GiB smaller and faster at one stream in the screen. I8G is closer to BF16 and has higher total throughput at four streams |
| Nemotron 3.5 Bolt 74B-A9B | `nemotron-bolt-74b-2card` | [keptn's W4A8 + LiLiCorr](https://huggingface.co/keptn/nemotron-3.5-bolt-74b-a9b-w4a8) | 2 cards — 145.86 | An earlier 65,536-token layout backed three full sessions and reached 232.4 tok/s total in the screen |
| Nemotron Cascade 3 30B | `nemotron-cascade-3-30b-iq6r-1card` | [kr4ckhe4d's IQ6R](https://huggingface.co/kr4ckhe4d/Nemotron-Labs-Cascade-3-30B-A3B-Radiance-IQ6R) | 1 card — 131.05 | IQ4R-V4 (`nemotron-cascade-3-30b-iq4r-1card`) is 5.71 GiB smaller and peaks at 21.74 GiB of VRAM instead of 30.52 GiB, and was slower on the speed card: 109.1 tok/s, 305.0 total at four streams. The file was calibrated on chats from HuggingFaceH4/no_robots (CC-BY-NC-4.0), as [its model card](https://huggingface.co/kr4ckhe4d/Nemotron-Labs-Cascade-3-30B-A3B-Radiance-IQ6R) says |
| Ornith 1.5 9B | `ornith-1.5-9b-1card` | [keptn's IQ8R](https://huggingface.co/keptn/ornith-1.5-9b-iq8r) | 1 card — 117.01 | Earlier test with 256K context and four slots. The shipped profile uses 128K and eight slots. |
| Ornith 1.5 35B-A3B | `ornith-1.5-35b-1card` | [keptn's W4A8](https://huggingface.co/keptn/ornith-1.5-35b-a3b-w4a8) | 1 card — 166.76 | Earlier test with 192K context and four slots. The shipped profile uses 96K and eight slots. |
| Ornith 1.5 122B | `ornith-1.5-122b-4card` | [keptn's W4A8 + DFlash2](https://huggingface.co/keptn/ornith-1.5-122b-w4a8-dflash2) | 4 cards — 162.92 | 224K context and eight slots. |
| NemoChonk Nano 95B-A7B | `nemochonk-nano-iq2r-xl-df2-1card` (1), `nemochonk-nano-ktq-next-m382-2card` (2) | [IQ2R-XL + DFlash2](https://huggingface.co/danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance/tree/11bc838b60d36f8c5e60165e7e9f05cba9570017) (1), [KTQ V1-Next M382 + MTP](https://huggingface.co/ktquant/nemochonk-nano-95B-a7b-preview-ktq/tree/9974d467bb246b76f7f2783e1abf1f70a88e7268/v1-next) | 1 card — 110.94, 2 cards — 219.71 | M382 uses HEPH, WHT6 transfers and Pixtral in RAM. IQ8R with two drafts remains available. |
| NemoChonk Flash 422B | `nemochonk-flash-pruned-4card` (4) | [Pruned IQ3R-S](https://huggingface.co/gostar77/NemoChonk-Flash-422B-IQ3R-Pruned-RAD/tree/a9a26d7b790a1c94ff9f315a5e392419c22c1d29) | 4 cards — 69.70 | Allow 100 GiB available RAM. The profile splits experts by width and uses the bundled routing recording. Pixtral runs from RAM. |
| Muse Glimmer 30B | `muse-glimmer-30b-2card` | [StillDeadcode/muse-glimmer-30b-iq8r-dflash](https://huggingface.co/StillDeadcode/muse-glimmer-30b-iq8r-dflash) | 2 cards — 67.84 | See the profile settings below. |
| Muse Glimmer 1.5 30B | `muse-glimmer-1.5-30b-ktq-1card-m595` (1), `muse-glimmer-1.5-30b-ktq-2card-m595` (2) | [KTQuant v2.2 M595](https://huggingface.co/ktquant/muse-glimmer-1.5-30b-ktq): `muse-glimmer-1.5-30b-ktq-v1-m595-dflash2.rad` | 1 card — 71.92 · 2 cards — 118.64 | One file for both layouts. Vision uses system RAM on one card. |
| Qwen3.6-35B-A3B | `qwen36-35b-2card` | [StillDeadcode/qwen3.6-35b-a3b-iq8r](https://huggingface.co/StillDeadcode/qwen3.6-35b-a3b-iq8r) | 2 cards — 234.35 | See the profile settings below. |
| GPT-OSS 120B | `gpt-oss-120b-iq4r-v4-4card` (4) | [IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-120b-iq4r-v4) | 4 cards — 121.60 | 32K context, reasoning and Harmony tools. |

[Mistral Medium 3.5 128B Q4_K_M](#mistral-medium-35-128b-q4_k_m) remains in Preview.
Its weights were unavailable for this comparison.

### Speed card measurements

Compare [single and concurrent requests](PERFORMANCE.md#speed-card-measurements)
and [repeat checks for throughput declines](PERFORMANCE.md#where-throughput-fell).

### One- and two-card prompt lengths

See [time to first token and decode rates](PERFORMANCE.md#one--and-two-card-prompt-lengths)
for short, 1,000-token and 10,000-token prompts.

## Choosing a model for media

Send a question alongside the media in a user message. For example, use
`image_url` with a PNG data URL or `video_url` with a short MP4. The file must
contain the matching encoder or have the required companion file. A profile
setting alone cannot add a missing encoder.

| Input in addition to text | Profiles to try | What to check |
|---|---|---|
| Still images | [NemoChonk Nano](../docs/NEMOCHONK.md#pictures-on-nano), pruned NemoChonk Flash, [DeepSeek 1214](#deepseek-v41-flash-1214-iqr-v4-u2fast), Inkling 2 Mini | Nano IQ2R-XL, M382, H385 and rebuilt IQ8R accept pictures. IQ2R-XL and pruned Flash need the mesh plugin and Desktop or the console. Match the DeepSeek template to the model. |
| Still images and video | [Hy4.1 IQR-V4](#hy41-flash-iqr-v4), [KTQ](#hy41-flash-ktq-m350) and [INT4](#hy41-flash-int4-with-dfly21), [Hy4 EXL3 M300 and M410](#hy4-flash-exl3-v3-m300-and-m410), Ornith 1.5, Muse Glimmer 1.5 KTQ M500, M555, M595 or H650, Qwen4 35B IQ4R with MTP or DFlash2, Qwen4 35B IQ8R with DFlash2, Qwen3.8 Flash-Next, Qwen3.8 27B, Qwen3.6 35B, Muse Glimmer 30B, Bolt 74B | Use the corresponding vision-enabled profile. For Hy4, keep the 4,096-patch budget. |
| Still images, video and audio | `nemotron-bolt-e4b-i8g-1card` | Use Bolt E4B for spoken input. Bolt 74B does not offer the same audio input. |

With `vision-tower-placement: ram`, the encoder weights use pinned system memory
and the GPU still encodes the input. The Nano and Hy4 EXL3 profiles
use this setting. A copy of the Nano profile can use `vram` instead. Setting
`mm-max-patches: 0` disables vision. Keep the profile's own patch budget to
enable it. See [Upstream features](#upstream-features) for decoder and format limits.

### Local dense Qwen2 checkpoints

For a local Qwen2.5-0.5B-Instruct BF16 folder, run
`& ".\Brilliance Server.cmd" -Model D:\m\Qwen2.5-0.5B-Instruct` from the Brilliance folder.
Keep the configuration, tokenizer and safetensors together. The one-card default serves
one request at a time at up to 8192 tokens. Radiance's dense decoder handles the Q, K and V
biases. Chat and a structured tool call were checked on this checkpoint. Other Qwen2
variants and quantizations are unverified.

## Find your model file

1. Open the package's `profiles\` folder. Match the YAML's `model:` entry and
   `# brilliance-fetch:` source and revision where present. Bring along any
   template, drafter, expert recording or sidecar the profile names.
2. Use `-Fetch` where offered or `-Model` with the exact local file. Keep
   davetha's and rkcth's same-named Qwen4 IQ4R files separate. For Gostar77's
   removed IQ6R download, see the [local profile notes](#qwen4-35b-a3b-iq6r-with-mtp-gostar77s).
3. Review the model's [terms of use](TERMS-OF-USE.md) before serving it.
   Use [Models and card counts](#models-and-card-counts) for status and settings.
   “Not run” means there is no Windows evidence for the listed combination.

### Files that load directly

Point `model:` at the `.rad` or a supported checkpoint folder at its native precision.
This selection includes older conversions.

| File or folder | From | Run on Windows | APIs checked |
|---|---|---|---|
| `qwen3.8-27b-iq4r-l-v4.rad` | `StillDeadcode/qwen3.8-27b-iqr-v4` | 1 card — **Qualified**. Profile `qwen27-preview` | Chat Completions, Responses, Messages, streaming, tools, reasoning, pictures and video in, grammars, `/v1/completions`, `/completion`, `/infill` |
| `qwen3.8-27b-iq8r-v4.rad` | `StillDeadcode/qwen3.8-27b-iqr-v4` | 1 and 2 cards — **Soak-clean**. Profiles `qwen27-iq8r-1card`, `qwen27-iq8r-2card` | Chat, streaming |
| The repository's other sizes (`qwen3.8-27b-iq2r-v4.rad` and the rest) | `StillDeadcode/qwen3.8-27b-iqr-v4` | Not run | - |
| `qwen3.8-next-flash-iqr-v4.rad` | `StillDeadcode/qwen3.8-next-flash-iqr-v4` | **Supported** on `flashnext-2card` (safe) and `flashnext-4card`. **Runs** on `flashnext-2card-512k` (512K, static YaRN). 1 card — **Preview** on `flashnext-1card` | Chat, streaming, upstream 2.2's drafting options and control vectors |
| `minicpm5-2b-iq8r.rad` | `StillDeadcode/minicpm5-2b-iq8r` | 1 card **Qualified** for the local first run and tested text and tool APIs. CPU kernels **Preview** with drafting off (`-Cpu`). Profile `minicpm5-2b-1card`. [Qualification evidence](#qualification-evidence) | Chat Completions, Responses, Messages, streaming and tools. Cancelling an active decode is unverified |
| `ltx-2.5-distilled-iq8r.rad` | `StillDeadcode/radiance-ltx-2.5-distilled-iq8r` | 1 card **Qualified** with Windows Media Foundation H.264 (`h264_mf`). AMD AMF encoding is not yet qualified. Profile `ltx-2.5-1card`. [Qualification evidence](#qualification-evidence) | Standalone `/v1/videos` text and image-reference jobs, including in-progress cancellation |
| `deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad` | [`Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD`](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD) (MIT) with `deepseek41-1214-minja.jinja` | **Runs** on `deepseek41-4card-wave4` (4), `deepseek41-2card` (2), `deepseek41-2card-oneproc` (2, unverified) | 1214 text generation checked on TP2 and TP4 with one process per card |
| `inkling-2-mini-iq4r-v4.rad` | `StillDeadcode/inkling-2-mini-iq4r-v4` | 1 card — **Preview**, with its DFlash2 drafter. Profile `inkling2-mini-iqr-v4-1card` | Chat Completions, Responses, Messages, streaming, tools, pictures in |
| `Hy4.1-Flash-INT4-W4A8-FP8-Radiance-DFLY2.rad` | `dad-vibes/Hy4.1-Flash-INT4-W4A8-FP8-rad-DFLY2` | **Preview**. `hy41-4card` (4) | Chat Completions, streaming, tools, pictures and video |
| `hy41-flash-iqr-v4-4.66bpw.rad` | `Pearcenator/Hy4.1-flash-IQR-V4-4.66bpw-RAD` | **Preview**. `hy41-iqr-4card` (4, recommended) | Chat Completions, streaming, tools, pictures and video |
| `hy41-flash-ktq-m350.rad` | `Dyluhn/Hy4.1-flash-KTQ-3.5bpw-radiance` | **Preview**. `hy41-ktq-2card` (2, recommended), `hy41-ktq-4card` (4) | Chat Completions, streaming, tools, pictures and video |
| `hy4-flash-exl3-v3-m410.rad` | `keptn/hy4-flash-exl3` | 4 cards — **Preview**, recommended. Profiles `hy4-4card-m410`. 2 cards — not run | Chat Completions, streaming, tools |
| `hy4-flash-exl3-v3-m300.rad` | `keptn/hy4-flash-exl3` | 2 cards — **Preview**, recommended. Profiles `hy4-2card-m300` and `hy4-2card-m300-batch2048`. 4 cards — not run | Chat Completions, streaming, tools |
| `hy4-flash-exl3-v3-m350.rad`, `hy4-flash-exl3-v3-m450.rad` | `keptn/hy4-flash-exl3` | Not run (no profile) | - |
| `hy4-flash-iqr-v4-u3.rad` | `keptn/hy4-flash-iqr` | 2 and 4 cards — **Preview**. Profile `hy4-2card`, on 4 cards `hy4-4card-dfly-u4` with `-Model`. 1 card — not run | Chat Completions, Messages, streaming, tools |
| `hy4-flash-iqr-v4-np.rad` (u4) | `keptn/hy4-flash-iqr` | 2 and 4 cards — **Preview**. Profile `hy4-4card-dfly-u4`. 1 card — not run | Chat Completions, Responses, Messages, streaming, tools, pictures, video |
| `ernie55-iqr-v4-u3.rad` (requires `ernie55-chat-template.jinja`) | `eniga/ernie-5.5-flash-iqr-v4` | 2 cards, one process, **Preview**. Profile `ernie55-2card-iqr` | Text and tools |
| `ernie55-iq8r-dspark.rad` (with `ernie55-chat-template.jinja`) | `gostar77/ernie-5.5-flash-iq8r-dspark-radiance` | 4 cards — **Preview**. Profile `ernie55-4card`, one process per card with `ernie55-4card-ppc` (faster decode and prefill). 3 cards — loads, but its start warns (no profile). 2 cards — no profile, one process is refused at plan ([Not supported and refused](#not-supported-and-refused)). 1 card — not run | Chat Completions, streaming, tools, `/v1/completions` |
| `glm53-flash-iqr-v4.rad` | `animusnull/glm-5.3-flash-iqr-v4` | 4 cards — **Preview**. Profiles `glm53-flash-4card-ppc` and `glm53-flash-4card-ppc-decode` (one process per card), and `glm53-flash-4card` (one process). 2 cards — refused at plan on a 128 GB machine ([Not supported and refused](#not-supported-and-refused)). 1 card — not run | Chat Completions, streaming, tools, pictures, `/v1/completions` |
| `gemma4-31b-a4.rad`, `gemma4-12b-i8g.rad` | Sources archived. Desktop hides Download and `-Fetch` refuses. Select a local copy or pass `-Model`. | 1 card — **Qualified**. Profiles `gemma4-31b-1card`, `gemma4-12b-1card` | Chat Completions, Responses, Messages, streaming, tools, pictures and video. Audio on 12B only |
| `qwen3.6-35b-a3b-iq8r.rad`, `qwen-image-2.1-iq8r.rad` | the repositories in "Models and card counts" | See each model's row there | See each model's row there |
| `qwen4-35b-a3b-iq4r-v4-df2.rad`, `qwen4-35b-a3b-iq4r-v4.rad` (davetha's and rkcth's), `qwen4-35b-a3b-iq8r.rad`, `qwen4-35b-a3b-iq8r-df2.rad` | `davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2`, `davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4`, `davetha/Qwen4-35B-A3B-Radiance-IQ8R`, `StillDeadcode/qwen4-35b-a3b-iq8r-rtn`, `rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4` | 1 card (davetha's IQ4R-V4 containers) and 2 cards (davetha's IQ4R-V4 with DFlash2, the IQ8R containers and rkcth's) — **Preview**. Profiles `qwen4-35b-*` | Chat Completions, Messages, streaming, tools |
| `ornith-1.5-9b-iq8r.rad`, `ornith-1.5-35b-a3b-w4a8.rad`, `ornith-1.5-122b-w4a8-dflash2.rad` | `keptn/ornith-1.5-9b-iq8r`, `keptn/ornith-1.5-35b-a3b-w4a8`, `keptn/ornith-1.5-122b-w4a8-dflash2` | **Preview**. 9B and 35B-A3B on one card, 122B on four | Chat Completions, streaming, tools, pictures |
| `nemotron-3.5-bolt-e4b-i8g.rad`, `nemotron-3.5-bolt-e4b-a4.rad` | `keptn/nemotron-3.5-bolt-e4b-i8g`, `keptn/nemotron-3.5-bolt-e4b-a4` | **Preview** on one card | Chat Completions, streaming text, tools, pictures, video, audio |
| `nemotron-3.5-bolt-74b-a9b-w4a8.rad` | `keptn/nemotron-3.5-bolt-74b-a9b-w4a8` | **Preview** on two cards | Chat Completions, streaming text, tools, pictures, video |
| `cascade3-iq6r.rad`, `nmcasc-iq4r-v4.rad` | `kr4ckhe4d/Nemotron-Labs-Cascade-3-30B-A3B-Radiance-IQ6R`, `freqmodn/Cascade-3-30B-A3B-rad-iq4r-v4` | **Preview** on one card | Chat Completions, Responses, Messages, streaming, tools |
| `muse-glimmer-30b-iq8r-dflash.rad`, `flux-3-klein-iq8r.rad`, `krea-2-turbo-iq8r.rad` | `StillDeadcode/muse-glimmer-30b-iq8r-dflash`, `StillDeadcode/radiance-flux-3-klein-iq8r`, `StillDeadcode/krea-2-turbo-radiance-iq8r` | **Preview** for Muse Glimmer on 2 cards, FLUX.3 [klein] and Krea 2 Turbo on 1. Profiles `muse-glimmer-30b-2card`, `flux3-klein-1card`, `krea2-turbo-1card` | Chat Completions, Messages, streaming, a picture in (Muse Glimmer), `/v1/images/generations` (both), `/v1/images/edits` (FLUX.3) |
| The folder `Qwen3-ASR-1.7B-hf` | `Qwen/Qwen3-ASR-1.7B-hf`, as it ships | 1 card — **Qualified**. Profile `qwen3-asr-1card` | `/v1/audio/transcriptions`, `/v1/realtime` |
| The folder `Nemotron-3.5-Rerank-8B-BF16` | `nvidia/Nemotron-3.5-Rerank-8B-BF16` @ f88f8d91, as it ships. `-Fetch` fetches the folder | 1 card — **Qualified**. Profile `nemotron-rerank-1card` | `/rerank`, `/v1/rerank` |
| `qwen4exp-swift15-rad2-l.rad` and the `-tier-s` repository's container (Swift-1.5-Qwen3.8-Flash-Next) | `frank8465/Swift-1.5-Qwen3.8-Flash-Next-radiance2-tier-l`, `frank8465/Swift-1.5-Qwen3.8-Flash-Next-radiance2-tier-s` | No Windows run or profile | - |
| Any other upstream container or checkpoint | upstream's model list | Not run | - |

### Files that need conversion

Use Full's `bin\rad-convert.exe` on the CPU. Either edition can serve the resulting
`.rad` through `model:`.

| Input | Converted to | Run on Windows | APIs checked |
|---|---|---|---|
| The folder `google/embeddinggemma-2` (its `model.safetensors`), no recipe | `embeddinggemma2-bf16.rad`, 1.40 GiB | 1 card and the CPU kernels — **Qualified**. Profile `embeddinggemma2-1card` | `/v1/embeddings` |
| `sd_xl_base_1.0.safetensors` (`stabilityai/stable-diffusion-xl-base-1.0`), with the recipe `share\radiance\recipes\sdxl-bf16.recipe` and CLIP's `tokenizer.json` (`--tokenizer`) | a bf16 `.rad`, 6.39 GiB | 1 card — **Qualified**. Profile `sdxl-1card` | `/v1/images/generations` |

### Check a file before loading

Full includes `rad-info`. It reads the header without loading weights or using a GPU.

```powershell
.\bin\rad-info.exe D:\models\hf\StillDeadcode\minicpm5-2b-iq8r\minicpm5-2b-iq8r.rad
```

Check the architecture, `model`, `created by` and other metadata. Use `--recipe`
to see the conversion recipe and `-v` to list weights and encodings. Header inspection
cannot establish compatibility. Compare against [refused formats](#not-supported-and-refused),
then validate the YAML with `& ".\Brilliance Server.cmd" <profile> -Check`.

Radiance 2.2 reported the first unsupported block FP8, MXFP4, M2XFP4 or ParoQuant
weight at startup. Use a supported INT8 or BF16 conversion where available.
Dedicated readers include ERNIE-5.5's MXFP4 experts since Radiance 2.4 and MXFP4
in published DFlash2 drafters. [Older 0.2.2 containers need replacement](#deprecated-and-unsupported-models).

## Community containers tested on Windows

These conversions have no shipped profile or support label. To use one, copy
the named profile, change `model:` and apply the listed settings. Each author
removed safety tuning. Noct-Q generates adult content. Each file retains its own licence.

The checks used R9700s at −20% board power, −50 mV and stock VRAM clock.
Each file was loaded once for the listed endpoints. No benchmarks, soaks or
stops under load were performed.

| Container | Layout and settings that matter | Result | Known limit | Licence |
|---|---|---|---|---|
| Qwen3.8-Flash-Next uncensored IQR-V4 ([`davetha/qwen3.8-flash-next-uncensored-iqr-v4`](https://huggingface.co/davetha/qwen3.8-flash-next-uncensored-iqr-v4), `qwen3.8-flash-next-uncensored-iqr-v4.rad`, 112.85 GiB) | 2 cards — `flashnext-2card`'s settings, model swapped. 4 cards — `flashnext-4card`'s settings, model swapped (30.2 GiB of each card) | Both passed chat, Responses, Messages, streamed and whole, tools, malformed requests, on four cards a picture too. Greedy text agrees between two and four cards except on open-ended prose | As Flash-Next's own (known issues 1 and 8) | Qwen Community Licence 1.0 |
| Noct-Q V4 uncensored IQ8R, a Qwen-Image 2.1 fine-tune ([`StillDeadcode/radiance-noctq-v4-uncensored-iq8r`](https://huggingface.co/StillDeadcode/radiance-noctq-v4-uncensored-iq8r), `noctq-v4-uncensored-iq8r.rad`, 16.13 GiB) | 1 card — `qwen-image-1card`'s settings with `max-model-len: 8192`. Follow the model card and send `num_inference_steps` 25, `true_cfg_scale` 3 and a `negative_prompt` | `/v1/images/generations` passed for PNG, JPEG, WebP, sizes and `n`. Equal seeds reproduced identical bytes. 1024×1024 took about 25 s and 2048×2048 about 146 s. `/v1/images/edits` passed with a reference picture alone and with a mask. Long prompts are accepted (a 1,400-word prompt, which SDXL refuses) | Adult content. Known issue 13's colour noise was not seen in the edits tried | Qwen Research Licence, non-commercial |
| Huihui Gemma 4 31B it abliterated W4A8 ([`rkcth/Huihui-Gemma-4-31B-it-Abliterated-Radiance-W4A8`](https://huggingface.co/rkcth/Huihui-Gemma-4-31B-it-Abliterated-Radiance-W4A8), `huihui-gemma4-31b-it-w4a8.rad`, 20.40 GiB) | 1 card — `gemma4-31b-1card`'s settings (32K x 2, thinking off) with `num-speculative-tokens: 0` because the file has no MTP head. Its card names a Radiance fork. This build's own Gemma 4 support loads it | Whole and streamed Chat, Responses and Messages passed, including all tool checks, typed arguments and tool round trips. A picture and a video passed. Audio returned 501. | The weights write a tool's array argument as JSON text (`"[\"vegan\", \"gluten-free\"]"`) where Gemma 4 writes a list. Since 0.3.2 the Gemma 4 reply parser decodes such text when the tool's schema declares an array or an object, so the argument arrives as a list. The log warns at load that the file's embedded chat template is outdated. This is harmless, and the stock Gemma 4 template (`override-chat-template`) silences it | Apache License 2.0 |

## Windows memory budget

To plan a load, [check your profile](#check-a-profile-before-loading) or
[estimate RAM by card count](#5-sizing-ram-and-cards). For a failed launch,
match the first error to the table or [look up a refusal code](#reading-a-host-memory-refusal).
For slow replies, [check where the experts landed](#how-to-read-the-evidence).

| Message or symptom | What to check |
|---|---|
| Host admission refused | Check **Available** in Task Manager. Planning preserves at least 6 GiB of RAM. Fleet reserves 8 GiB for loading and parking. Count staging, ordinary RAM and process overhead as well as pinned pools. Freeing VRAM alone may leave the same shortfall. |
| Pinned pool too large | Compare the request with the per-process limit after staging for visible cards. A zero cap permits no pins. A missing reading cannot establish a fit. See [one process per card](#one-process-a-card-process-per-card). |
| Windows error 1455 | Check **Committed** against the system limit. [Page file and commit](#windows-commit-and-the-page-file) explains why a load can fail with RAM available. |
| GPU memory exhausted | Read the startup list of other programs holding VRAM. Move them off the serving GPU or adjust that card's reserve. Host shortages, failed pins and cancelled Fleet loads require separate action. |
| Fewer slots or a shorter context | Read the live limits in `/v1/models` and the [KV cache report](#context-slots-and-the-kv-cache). Check the [16 GB fallback rules](#16-gb-cards-rx-9070-series-rx-9060-xt-16-gb). |

The launcher, `-Advise`, Fleet and process-per-card jobs use the same Windows host rules.
Live pins recheck available memory. Desktop's **Switch** checks the replacement's
estimated RAM before stopping the current model. Desktop marks estimates if the
machine report is missing or unusable. Estimates reserve no memory. See the package's
`docs/REFERENCE.md` for `--machine-report --json` and refusal reasons.

If multi-card communication runs out of memory during setup, the engine releases its
exchange resources and tells the other cards to stop waiting. Fleet retries if another
load was in progress.

### 1. In short

Close games and other applications that occupy the selected GPUs. Run
`-Check` first. For a multi-card profile, follow with `-Advise` to compare
layouts without loading weights.

#### Check a profile before loading

In Full or Server, open PowerShell in the package folder. Use a profile
whose model files are already local. Replace the profile and PCI bus
numbers with your own.

```powershell
& ".\Brilliance Server.cmd" nemochonk-nano-ktq-next-m382-2card -Bus 3,9 -Check
& ".\Brilliance Server.cmd" nemochonk-nano-ktq-next-m382-2card -Bus 3,9 -Advise
```

1. **Check the machine.** `-Check` reads the configuration and reports the
   machine's memory limits.
2. **Check the model.** For multi-card profiles, `-Advise` plans on the
   selected cards without loading weights. Compare one process with [one process per card](#4-one-process-a-card).
   Look at the **busiest card**, total pins, host peak and remaining RAM.
   The launcher saves logs and `advice.json` under
   `%LOCALAPPDATA%\Brilliance\advise\<profile>`. Use `-AdviseDir` to keep
   separate results.
3. **Start with the same cards.** Omit both switches. Read the startup
   report again. Another application can take memory after planning.
   Start independent GPU servers one at a time. Brilliance reserves startup
   across Windows sessions, so a second load may ask you to retry. Once
   both fit, they can serve together. Allow space for later cache growth.

| Check | Where to look | What uses it |
|---|---|---|
| VRAM on each card | Startup budget per GPU | Weights, context cache, working buffers, display and driver reserves |
| Pinned RAM per process | `this process may pin` | Page-locked buffers the GPU can access, including the pinned expert pool |
| Physical RAM for the whole PC | Task Manager → Performance → Memory → Available | Windows, applications, pinned and ordinary server memory |
| Windows commit | Task Manager → Performance → Memory → Committed | System-wide allocation commitments, including some GPU pools |

A larger page file can help with commit. It cannot increase the amount
Windows lets a process pin or give a GPU more VRAM.

### 2. Where a model's weights can live

For each token, a mixture-of-experts model selects a few groups of weights
at each routed layer. These groups are **experts**. A frequently selected
expert is **hot**. Where each expert lives determines the work needed to
use it.

| Location | How the GPU gets the weights | What controls the space |
|---|---|---|
| VRAM | Reads them locally | GPU budget after the rest of the model, cache, buffers and reserves |
| Pinned RAM | Reads across PCIe or copies them to VRAM | `host-pool-mib` and the [Windows pin limit](#3-the-budget-windows-gives-pinned-memory) |
| Ordinary RAM | Copies selected experts through small pinned buffers | `expert-ram-mib` and available RAM |
| Original model file | Reads missing weights on demand and stages them for the GPU | `weights-disk-tier`, Windows file cache and drive speed |

**Expert offloading** controls where experts can live outside VRAM.
**Dynamic expert caching** controls whether the engine can change which
experts stay in VRAM as requests run. These settings are independent of
the conversation's [KV cache](#context-slots-and-the-kv-cache).

| Offloading policy | What to expect |
|---|---|
| VRAM (`vram`) | The profile targets GPU memory for all routed experts. Other weights or buffers may still need host RAM. |
| Pinned (`pinned`) | The GPU can read off-card experts directly from pinned RAM over PCIe. Windows limits how much RAM a process can pin. |
| Streaming (`stream`) | The engine can stage experts from ordinary RAM through pinned buffers. Missing experts can come from the model file. Keep the file available. |
| Model file fallback (`disk`) | The disk tier is enabled. With `expert-ram-mib: 0`, overflow comes directly from the model file. Reads can block a request, though Windows may serve them from its file cache. |

[Choose an overflow policy](#choose-where-overflow-goes) based on how much
RAM you can spare and whether you can tolerate file reads. Disk placement
for an n-gram table is a separate setting.

#### How experts move during a session

- **At load**, the planner fills available VRAM. An `expert-profile` ranks
  the experts for initial placement. `expert-pin-top` protects a fraction
  of eligible hot residents from eviction. You can also [learn a starting
  order](#what-the-engine-remembers) from earlier sessions.
- **While reading a prompt**, the engine can stage pooled weights in a
  temporary GPU buffer for the next layer. It reuses that space as the
  prompt advances. Prompt routing can also influence live placement.
- **While generating**, dynamic placement can promote a frequently selected
  expert from pinned RAM to VRAM and demote a colder one. Reuse saves
  transfers. If the workload changes often, the cost of those moves can
  outweigh the benefit.
- **As context grows**, the engine can reclaim space that experts borrowed
  from idle key/value (KV) cache blocks or activation buffers. A longer
  conversation or another request can trigger a recall.

**Dynamic** (`deterministic: false`, the engine default) permits promotion
and borrowing when eligible. **Fixed** (`deterministic: true`) keeps
placement stable and disables borrowing. Both modes allow streaming and
`prefill-stage: on` can still make temporary copies. Changing `deterministic`
can also change scheduling and numerical results. Batching and drafting
can change the answer even with fixed placement.

#### Windows device memory

Brilliance reserves each card's working memory (the arena) before its large
weight and cache pools on normal Windows starts. William (win-host) isolated
a slowdown on a display-connected GPU and contributed the original fix.
Windows can back a GPU allocation with system memory even when the card
reports enough free space.

For a native device allocation of 512 MiB or more, Brilliance can warn if
Windows reports an increase in shared memory without a corresponding
increase in local GPU memory. Counters can lag or be unavailable. A warning
is a clue, and extra free VRAM alone does not establish where an allocation
resides. Intentionally pinned experts and unused space in a split can also
affect the figures. Keep the startup log and compare dedicated and shared
GPU memory for the same process in Task Manager.

#### Check which tiers ran

The profile gives the configured limits. A plan estimates the starting
placement. Only the running server and logs show what actually happened.
Before loading, expand the memory estimate in Desktop to see **Expert
placement**. If the plan puts experts on the drive, try a shorter context
or fewer parallel requests and estimate again. This leaves more VRAM for
experts at the cost of conversation length or concurrency.

After loading, open **Startup log and expert streaming**. Each rank lists
its initial placement in routed units. Compare [live promotion counters](#how-to-read-the-evidence)
across requests to see whether experts moved. Check again after a clean stop for
the actual transfers. A model can read the file even if its initial drive
count was zero. File reads can hit the Windows cache. Direct GPU reads
from pinned RAM do not count as copies from the ordinary RAM store.

To inspect a saved log, run this in the Brilliance folder. It prepares
local report files and prints the figures without sending anything.

```powershell
.\tools\support-report.ps1 -Prepare -Log .\server.log
```

Desktop matches logs from the same process-per-card job. The command
reads one log at a time. For another rank, give its log (for example,
`server.rank1.log`) and a fresh `-OutputDirectory`. A reported zero is a
measured count. **Unknown** means the corresponding record was missing,
as can happen with older engines or a long log. Desktop reads only the
last 256 KiB of each log. Staging window wait measures time spent waiting
for buffers to become available, one part of the total request time.

#### What the engine remembers

**Expert history is opt-in and in Preview.** Set `expert-history: on` under
a model or `defaults:` and reload. This helps when some experts live off
the GPUs and you return to similar tasks. A session spent writing code,
for example, can influence which experts start in VRAM next time.

On clean shutdown after at least 32 decode tokens with routing data, the
engine halves the previous counts and adds the new ones. It saves aggregate
counts per layer and expert. Prompts, token sequences, replies, prefill,
mixed steps and draft heads are excluded. A missing or invalid file gives
the usual starting placement.

- Fixed placement, an explicit `expert-profile`, positive `expert-pin-top`
  or an `expert-stats` recording bypasses automatic history. Dense models
  and fully resident experts have no placement to learn.
- Set `expert-history: off` (the default) on a model and reload to stop
  reading and updating counts. Live promotion remains available.
- To reset history, unload the models and remove the saved counts under
  `%LOCALAPPDATA%\Brilliance\expert-history`. If you set
  `BRILLIANCE_EXPERT_HISTORY_DIR`, look there instead.

#### How the pinned pool is read

Short prompts and decode can read pooled experts directly. Longer prompts
can benefit from prefill staging. Native HIP also supports faster direct
reads from a fixed, read-only pool with `host-pool-noncoherent: on`
(the default). This requires static placement, `copyless-residents: false`
and no file-backed weights or ordinary expert store. Check the startup
line `host pool:`. Dynamic pools and GPU-written buffers stay coherent.

#### How to read the evidence

Read `routed experts` for **each rank** (one GPU's share of the model).
It reports starting bytes in VRAM, pinned RAM, ordinary RAM and on the
drive. A dynamic plan can later evict a cold pooled expert to the file
tier. Even a rank that started with `drive 0 B` can then block on a read.

For a local server on the default port, run these commands before and
after several requests. The expert counters appear on routed models.

```powershell
$server = 'http://127.0.0.1:8000'
(Invoke-RestMethod "$server/server_info").engine.process_per_card
$stats = Invoke-RestMethod "$server/stats"
$stats.experts.per_rank | Format-Table rank,fresh,promotions,demotions,lent_bytes,loan_recalls_kv,loan_recalls_arena
$stats.experts.readmits
```

| Signal | Interpretation |
|---|---|
| `heat engine: ... movable units` or `placement is static` | Candidates exist, or the profile fixed placement. `slots can be lent` gives potential borrowing capacity. |
| `fresh` is false | Sample that rank again before comparing counters. |
| Rising `promotions` and `demotions` | Experts changed tiers. `readmits` counts previously demoted experts that returned across the model. |
| `lent_bytes` and `loan_recalls_kv` or `loan_recalls_arena` | Current borrowing in bytes and how often each kind of memory was reclaimed |
| `file tier: ... demand reads` at shutdown | Reads that blocked work. Their logical byte count includes reads Windows could satisfy from cache. |

Compare time to first token, decode rate and total request time on the same
prompts. Include the first request and later turns. Keep concurrency,
drafting, context and cache conditions equal. If moves and demand reads
rise together, try fixed placement and compare again.

#### When other programs use VRAM

Close unnecessary GPU applications first. Windows can charge the same
allocation to several processes. When a matching adapter total is available,
Brilliance bounds the charge for other programs by dedicated memory in use
less its own usage, allowing 64 MiB for sampling differences. Missing or
inconsistent readings keep the conservative per-process estimate.

On a single discrete card, an eligible tiered profile can try fewer slots,
then a shorter context for one request. This applies to `placement: expert_tiered` or eligible `auto` layouts. It keeps at least 16,384 tokens
or your requested length if smaller. Desktop prefers a matching `-16g`
layout on a 16 GB card. The launcher leaves your profile unchanged.

If that still fails, eligible Qwen4-35B and Inkling 2 Mini loads can retry
one slot at the longest context with overflow from the original `.rad`.
The GPU reads these experts through bounded buffers in the existing host pool.
Brilliance tries to hold the initial overflow in ordinary RAM. If either
memory check refuses the automatic store, requests can read from disk.
Disk reads can slow generation considerably.
An explicit `expert-ram-mib` wins, including zero to skip the store.
Set `weights-disk-tier: false` to disallow file fallback.

Check the log, Desktop or `/v1/models` for the result. `max_model_len`
gives the actual context. On an adjusted load, `capabilities.max_num_seqs`
and `capabilities.vram_fit_notice` describe what changed.

#### Media and checkpoint limits

| Symptom | Limit and next action |
|---|---|
| A media request waits or returns HTTP 429 | Decoders share 4 GiB of estimated working space per process and can wait up to 60 seconds. Prepared chat media, filter images and transcription samples share another 8 GiB. Retry when idle or reduce an oversized input. These allowances cover only those operations. |
| A video exceeds a decode limit | Trim or downsample. The first limit reached applies across 216,000 frames, 274,877,906,944 decoded pixels, 3,456,000 packets across both passes and 2 GiB of sampled RGB frames. |
| A checkpoint reader skips an ONNX sidecar | Decoded limits are 256 MiB per initializer and 512 MiB across sidecars. Check the warning if a plugin needs those tensors. Main safetensors weights are separate. |

### 3. The budget Windows gives pinned memory

Windows charges a process for every GPU it can see. Even if only one GPU
uses a buffer, the full pin counts on every visible card. Select just the
cards you intend to serve with `-Bus`. The launcher uses `HIP_VISIBLE_DEVICES`
to hide unselected cards and integrated graphics. In one earlier test,
leaving integrated graphics visible reduced a two-card limit from about
50 GiB to 32 GiB.

Brilliance takes the smallest shared-memory budget reported by the visible
adapters, divides by their count and subtracts a **2 GiB safety margin**.
It reserves another **1 GiB for loader staging** when planning. Include
host embeddings, pinned vision towers, prefix cache, checkpoint slots and
host activation buffers when reading the estimate.

For example, with a 99.67 GiB budget and four visible cards, one process
can pin 22.92 GiB. That leaves about 21.92 GiB after the staging reserve.
With only two visible cards the process limit is 47.83 GiB. With one,
it is 97.67 GiB. `BRILLIANCE_PIN_LIMIT_GIB` can only lower that limit.
Larger values are clamped with a warning. Zero available capacity means
even a small pinned pool can fail.

#### Reading a host memory refusal

Save the main log and all rank logs before retrying. Look for the first
specific refusal. An out-of-memory message alone can refer to several
different resources.

| Code or symptom | What to check first | What to change |
|---|---|---|
| `proc-cap` or `pin-override` | One process's pinned allocations and visible card count | Hide unused cards, reduce `host-pool-mib` or compare process layouts. A zero pool still leaves other pins. |
| `job-limit` | Combined pins across workers, including shared registrations | Reduce the total pool or other pinned allocations. Check the [job budget](#check-the-job-budget). |
| `host-floor` | Projected Windows Available after the load | Free RAM, reduce the ordinary expert store or prefix cache, or try automatic checkpoint sizing. |
| `physical-now` | Actual physical RAM at pin time | Close memory-heavy applications and retry with a smaller load. |
| `commit` or Windows error 1455 | [Remaining system commit](#windows-commit-and-the-page-file) | Check page file growth, context length and concurrency. |
| `job-object` | The launching program's Windows job memory limit | Check the limit and private commit reading. If the reading failed, the engine could not confirm a fit. |
| `unknown-ram` or `unknown-budget` | Missing Windows memory readings | Check memory reporting. The planner needs enough information to verify the load. |
| `no-devices` | Selected buses and visible GPUs | Check card selection before resizing memory pools. |

**After `hipError 719`, “unspecified launch failure” or a driver timeout
and reset, stop GPU work, save your files and reboot.** A pin can succeed
beyond the Windows budget and the next operation can hang or fail. Keep
the safety margin in place.

#### Leave enough physical RAM

Use **Available**, which includes reclaimable standby pages. The engine
requires at least **6 GiB** after its planned peak. `--host-headroom-mib`
can raise the reserve. Fleet keeps **8 GiB** for loads and parking. Its
soft budget defaults to 75% of host RAM or uses `memory.host-mib`, subject
to the process pin cap. A forced load still respects the cap and floor.

The engine checks before pinning pools, again after loading weights with
outstanding allocations included, and before serving. A RAM checkpoint
store needs a full snapshot per slot. A disk store needs a pinned staging
ring. `checkpoint-slots: auto` can reduce the slot count to zero. An explicit
count that cannot fit stops the load. Try lowering `prefix-cache-mib` if
you need to preserve more slots.

A separate live check keeps 1 GiB of physical RAM in reserve at pin time.
If the shared-memory budget is unavailable, a live pin can proceed with
a warning and the remaining checks. An unreadable Available value stops
the pin. Other programs and later cache growth can change the readings.

#### Windows commit and the page file

Subtract the first **Committed** figure from the second. This is the
additional memory Windows can commit. The page file contributes to the
limit even if its usage counter shows zero. Allow room for startup
temporaries and other applications.

With one process per card, compare the remaining commit with `planned
Windows commit` in the log. The total includes host pools, stores, shared
tables, loading costs and ordinary `hipMalloc` device pools. HIP virtual
memory pools avoid that device charge. Count the reported total once.
A plan checks a snapshot and cannot reserve future commit.

For example, a custom four-card NemoChonk Flash load pinned 123.40 GiB
and used 29.95 GiB per card. Committed rose by about 243 GB. If your
system is close to its limit, close other applications, shorten context,
reduce simultaneous requests or let Windows grow the page file on a drive
with free space. Check physical RAM separately if a staging pin fails.

### 4. One process a card

**One process per card (PPC)** gives each GPU its own worker. Each worker
sees one device and gets the single-card pin limit. All workers share
the PC's physical RAM and Windows commit. Choose PPC when your requested
pins exceed the single-process budget. It leaves the configured pool sizes
unchanged. Both layouts can promote experts and stream overflow.

#### Select the layout

| Goal | Setting |
|---|---|
| Let the engine decide | Under `server` leave `process-per-card: auto`. It chooses by pin capacity, using one process when that fits. |
| Request a worker per GPU | `process-per-card: true`, or `-Ppc` for one launch. `BRILLIANCE_PPC=1` also selects PPC. |
| Use one process | `process-per-card: false` or `BRILLIANCE_PPC=0` |
| Confirm the choice | Read `engine.process_per_card.on` and `why` in `/server_info` or check startup messages. |

The advisor compares the configured plans. Among plans that fit it favors
less file-backed overflow, then less total unpinned overflow. It can
suggest a new pool size. Edit a copy and run `-Advise` again. Neither
automatic selection nor the advisor measures performance.

PPC uses two to eight cards. A single card runs in one process. See
[startup and compatibility](#one-process-a-card-process-per-card) for
multi-model restrictions and [Performance](PERFORMANCE.md#how-to-compare-pinning-streaming-and-promotion)
to compare pinning, streaming and promotion.

#### Choose where overflow goes

For `placement: expert_tiered`, set the following under the model.
`host-pool-mib` and `expert-ram-mib` are **totals across ranks**.
For example, a 14,336 MiB pool on two equal ranks gives each 7,168 MiB.

| Goal | `weights-disk-tier` | `expert-ram-mib` | Consequence |
|---|---|---|---|
| Keep experts in VRAM or pinned RAM | `false` | `0` | The load fails if these tiers are too small. |
| Keep overflow in ordinary RAM first | `true` | Positive size in MiB | Staged copies cost time. Any remainder can come from the file. |
| Save host RAM | `true` | `0` | Missing experts come directly from the model file. Blocking reads can greatly slow generation. |

For either pruned NemoChonk Flash profile, copy the YAML beside
`nemochonk-flash-expert-profile.json`. Change the split to **whole experts**
when enabling disk reads. Streaming with `expert-split: width` fails at
startup. Replace the corresponding settings in the copy and leave the
recording and other settings in place.

```yaml
    host-pool-mib: 38912
    expert-ram-mib: 0
    weights-disk-tier: true
    plugin-options: {mistrallarge5: {expert-split: experts}}
```

With this 38 GiB pool, the [Brilliance 3 speed card](PERFORMANCE.md#speed-card-measurements) measured the IQ3R-S
copy. The GPTQ copy passed planning only. An earlier, separate check with
`host-pool-mib: 30720` and the same streaming settings served text, tools
and pictures on both files with four 32 GiB R9700s. Smaller pools can
increase storage traffic. Check demand reads on your workload.

#### Examples from shipped profiles

Use these as configuration examples. A profile's presence does not
guarantee a fit on your PC.

| Profile | Where experts start | What can change |
|---|---|---|
| Nano KTQ V1-Next M382 on two or four cards | All experts in VRAM. Pixtral uses host RAM and the two-card preset also keeps embeddings there. | No off-card experts to promote. |
| `deepseek41-4card-pearcenator-v2` | VRAM and a 32 GiB pinned pool across four workers. The n-gram table uses disk. | Experts can move between VRAM and pinned RAM. |
| DeepSeek 1214 V2 `-equal` and `-uneven` | Same 32 GiB pool with the image encoder in pinned RAM and 16 slots. | Each worker can promote experts within its assignment. Choose `-equal` for comparable or unknown links. The opt-in `-uneven` split is 92,100,100,92 in slow/fast/fast/slow rank order. |
| `deepseek41-2card` | VRAM, 40 GiB pinned, up to 24 GiB ordinary RAM and file fallback | Dynamic promotion and streaming can both occur. |
| Pruned NemoChonk Flash on four cards | VRAM plus 52 GiB pinned for IQ3R-S or 54 GiB for GPTQ | Both allow promotion with file streaming disabled. |
| `glm53-flash-4card` | VRAM, 18 GiB pinned and up to 40 GiB ordinary RAM | Fixed placement avoids evicting pooled experts to the file tier. Prefill can still stage copies. |

For GLM 5.3, `glm53-flash-4card-ppc` uses a fixed 48 GiB pool layout for
time to first token. `glm53-flash-4card-ppc-decode-mtp` uses fixed placement
and 56 GiB for total request time. `glm53-flash-4card-ppc-decode` uses
dynamic placement with 48 GiB for sustained decode. The GLM files and the
two-card DeepSeek file were unavailable for the Brilliance 3 profile review.

#### Check the job budget

Each worker must fit its own pin limit. The job also checks combined
pins against the sum of worker limits and the RAM available above the
floor after other costs. `server.ppc-pin-limit-gib` and
`BRILLIANCE_PPC_PIN_LIMIT_GIB` can only lower the job limit. The lower
value wins. `BRILLIANCE_PPC_RAM_FLOOR_GIB` can raise the RAM floor.

The host peak includes pools, other pins, ordinary expert stores, loading
costs and allowances of 8 GiB for the leader and 2 GiB per follower.
The first load can credit memory already used from those allowances.
Later loads may have less room. Check whether a refusal quotes the
largest equal pool **per rank** before entering a **total** in YAML.

A vision tower in RAM can cost one copy per worker. A large shared n-gram
table occupies physical RAM once, but each worker that registers it uses
pin capacity. Leave space for communication buffers too. Some mailbox
registrations fall outside the reported job total.

### 5. Sizing RAM and cards

Use these rough estimates when choosing hardware. The single-process
figures precede the staging reserve. The last column simply subtracts
about 14 GiB for Windows and applications and the 6 GiB floor from usable
RAM. Your workers, ordinary stores and staging still need space within it.

| Installed RAM | Estimated budget per card | Single-process pin cap with 1 / 2 / 4 visible cards | Approximate RAM left for the job |
|---|---:|---:|---:|
| 32 GB | 15 GiB | 13 / 5.5 / 1.7 GiB | 12 GiB |
| 64 GB | 48 GiB | 46 / 22 / 10 GiB | 44 GiB |
| 96 GB | 77 GiB | 75 / 36 / 17 GiB | 76 GiB |
| 128 GB | 100 GiB | 98 / 48 / 23 GiB | 106 GiB |
| 256 GB | 205 GiB | 203 / 100 / 49 GiB | 236 GiB |

On 32 GB, start with models that fit in VRAM. On 64 GB, two cards can
often use a modest pinned pool. Choose the pair with the widest PCIe
links. At 96 GB or more, compare PPC with a single process and a ranking
that keeps hot experts on the cards. Even 256 GB can run short with a
large context, several requests or other applications.

If adapters supply no budget, Brilliance estimates it using the Windows
Display Driver Model (WDDM) rule `min(0.8 × RAM, max(RAM − 16 GiB, RAM / 2))`.
Actual readings can be lower. Two PCs reported 99.67 versus 100.42 GiB
and 15.20 versus 15.95 GiB ([issue #23](https://github.com/adamczhang/Brilliance/issues/23)).
A 32 GB PC with 31.1–31.9 GiB usable typically leaves 11.8–12.2 GiB for
planned pins on one GPU. The `-16g` profiles checked against that range
kept at least 0.75 GiB below its low end.

### 6. Settings

For a complete YAML example and the controls for each tier, see “Expert
placement on Windows” in `REFERENCE.md` (in the `docs` folder in either
package). Change one setting at a time in a profile copy and repeat the
[fit check](#check-a-profile-before-loading).

See [earlier pin limits and staging measurements](PERFORMANCE.md#earlier-measurements)
for the hardware and driver evidence behind these estimates.

### When a stock profile exceeds host memory

In the December 29 review, five stock layouts exceeded the test host's available
budget. Keep the shipped settings where they fit. These are changes to private
copies. Keep each relative expert JSON beside the copy.

| Profiles | Observed limit | Alternative checked |
|---|---|---|
| `ernie55-2card-iqr` and both two-card U21 variants | With about 89 GiB available, a 36 GiB ordinary expert store would breach the 6 GiB floor. | Reduce `expert-ram-mib` from `36864` to `28672`. All three planned. Only IQR was timed. |
| `nemochonk-flash-pruned-4card` and `nemochonk-flash-pruned-iq3r-gptq-4card` | Requested pins of 79.40 and 81.40 GiB exceeded limits of 69.25 and 69.22 GiB. | Set `host-pool-mib: 38912`, `weights-disk-tier: true` and `expert-split: experts`. Both planned. Only the base pruned layout was timed. |

These changes can increase disk reads. The NemoChonk copies also distribute
whole experts in place of splitting them by width. See the [NemoChonk configuration](#choose-where-overflow-goes). The measured variants
`-ram28` and `-pool38` are local copies.

## Context, slots and the KV cache

Read `kv: the cache can grow to` in the startup log. Divide that token count by
`max-model-len` to estimate how many full sessions fit. The context limit includes
both prompt and reply. `max-num-seqs` limits simultaneous requests. All slots
share the KV memory left after loading the model.

With one visible GPU, HIP virtual memory lets the cache grow on demand
and allows models to be parked. With multiple visible GPUs in one process,
the engine sizes the cache at startup and switching models may require a
reload from disk. Check the startup report for the active mode.

### Context and slots by profile

These are the shipped limits for the first run and the Setup recommendations.
A slot can hold one active request. The cache may hold fewer full conversations
than there are slots. Check the live limits after loading.

| GPUs | Profile | Tokens per request | Slots |
|---:|---|---:|---:|
| 1 | `inkling2-mini-iqr-v4-1card` | 131,072 | 4 |
| 1 | `minicpm5-2b-1card` | 32,768 | 8 |
| 1 | `muse-glimmer-1.5-30b-ktq-1card-m595` | 1,048,576 | 8 |
| 1 | `nemochonk-nano-iq2r-xl-df2-1card` | 32,768 | 1 |
| 1 | `nemotron-bolt-e4b-i8g-1card` | 65,536 | 8 |
| 1 | `nemotron-cascade-3-30b-iq6r-1card` | 262,144 | 4 |
| 1 | `ornith-1.5-35b-1card` | 98,304 | 8 |
| 1 | `ornith-1.5-9b-1card` | 131,072 | 8 |
| 1 | `qwen27-preview` | 32,768 | 5 |
| 1 | `qwen4-35b-1card-16g` | 65,536 | 2 |
| 1 | `qwen4-35b-1card-16g-brad` | 65,536 | 2 |
| 1 | `qwen4-35b-1card-df2` | 200,000 | 4 |
| 2 | `ernie55-2card-iqr` | 131,072 | 4 |
| 2 | `flashnext-2card` | 262,144 | 8 |
| 2 | `hy41-ktq-2card` | 65,536 | 8 |
| 2 | `muse-glimmer-1.5-30b-ktq-2card-m595` | 1,048,576 | 8 |
| 2 | `muse-glimmer-30b-2card` | 32,768 | 4 |
| 2 | `nemochonk-nano-ktq-next-m382-2card` | 32,768 | 8 |
| 2 | `nemotron-bolt-74b-2card` | 40,960 | 4 |
| 2 | `qwen27-iq8r-2card` | 32,768 | 4 |
| 2 | `qwen36-35b-2card` | 32,768 | 4 |
| 2 | `qwen4-35b-iq8r-df2-2card` | 200,000 | 8 |
| 4 | `deepseek41-4card-pearcenator-v2` | 32,768 | 1 |
| 4 | `ernie55-4card-iq3rs-ppc-dspark` | 32,768 | 1 |
| 4 | `flashnext-4card` | 262,144 | 8 |
| 4 | `gpt-oss-120b-iq4r-v4-4card` | 32,768 | 4 |
| 4 | `hy41-iqr-4card` | 65,536 | 16 |
| 4 | `nemochonk-flash-pruned-4card` | 32,768 | 1 |
| 4 | `ornith-1.5-122b-4card` | 229,376 | 8 |

### Estimate full-length sessions

**Historical capacity examples.** The following counts came from the 0.3.0-alpha.3
package on 32 GiB cards. Current profiles and available VRAM can change them.

| Profile | Requests x context | KV cache, a card | Full-length contexts it holds |
|---|---|---|---|
| `qwen27-preview` (1 card) | 4 x 32K | 131,072 tokens | 4.0 |
| `qwen27-iq8r-1card` | 4 x 16K | 55,616 tokens | 3.4 |
| `flashnext-2card` | 8 x 256K | 262,120 tokens | 1.0 |
| `flashnext-2card-512k` | 2 x 512K | 524,384 tokens | 1.0 |
| `flashnext-4card` | 8 x 256K | 919,452 tokens | 3.5 |

In the two-card Flash-Next example, eight shorter conversations can share roughly
262K tokens. One full 256K request fills the cache. New requests wait for space.
By default a partially processed prompt can be set back and computed again.
Since 0.3.1 the cache holds at least one full context. Fixing the 24-token rounding
loss raised the example from 262,120 to 262,260 tokens for a 262,144-token limit.

### Flash-Next at 512K

Use `flashnext-2card-512k` (**Runs**) for a long conversation. Static
[YaRN (online only)](https://github.com/adamczhang/Brilliance/blob/main/docs/YARN.md)
(`rope-scaling: yarn:2`) extends 262,144 trained positions to `max-model-len: 524288`.
Two slots share a cache large enough for one full request. Allow a 9 GiB host pool
per rank and an 8 GiB host prefix tier.

The following historical retrieval checks used two R9700s at −20% board power, −50 mV
and 2518 MHz VRAM with 125.5 GiB of RAM.

- **Startup.** Loaded in 17.8 s, holding 30.32 GiB a card. The cache holds 524,384 tokens (3.90
  GiB a card), one full 512K conversation. About 1.8 GiB of routed experts a card moved to the
  host pool (7.74 GiB a rank there, against 5.93 at 256K), 30.00 GiB pinned, against 24.10.
- **Retrieval.** Three six-digit codes hidden at 10%, 50% and 90% of seeded prose, asked for in
  order with thinking off. The model returned all three, in order, at 8K, 32K, 250K, 500K and 520K tokens.
- **Speed.** Prefill 5,611 tok/s at 250K (5,673 on `flashnext-2card`), 5,147 tok/s at 500K (97 s)
  and 5,181 tok/s at 520K (100 s). A second turn on the same 500K prompt hit the prefix cache for
  499,712 tokens and answered in 0.24 s. Decode of 1,024 tokens behind 500K reached 227.8 tok/s with the
  MTP drafting stack (a continuation of the same prose, where drafts are accepted often).
- **Host memory.** At least 56.7 GiB stayed available through the 500K and 520K requests. The
  server committed 87.8 GiB (WDDM charges its VRAM to commit). The n-gram table's 47.68 GiB is page
  cache that memory pressure can reclaim.

Static YaRN changes output slightly even for short requests. Use `flashnext-2card`
for everyday chats. The retrieval run needed no streamed KV (`kv-resident`).
Maintainer coverage of streamed KV remains open. If one GPU drives a display,
increase only its `memory.card-headroom-mib: {CARD: MiB}` so the other keeps room for
experts. See [startup messages (online only)](https://github.com/adamczhang/Brilliance/blob/main/docs/GUIDE-BRILLIANCE.md#messages-and-what-they-mean-guide-72).

## One process a card (process-per-card)

### When to use one process per card

Use [one worker per GPU](#4-one-process-a-card) if the whole model needs
more pinned memory than one process can use. The gain is largest with four
cards. With two cards a single process already gets about half the Windows
budget.

Use the shipped profile first. PPC helps most when a larger pool lets the
GPU read more experts directly from pinned RAM. A model that already fits
in VRAM usually gains little. PPC also costs host memory for extra workers.

### What happens at startup

1. **Select GPUs.** `-Bus` selects the cards. Each part of the model that
   runs on a GPU is called a rank. With PPC, a supervisor starts the workers
   without loading the GPU runtime. Rank 0 serves HTTP. Look for each
   worker's `.rank<r>.log` beside the main server log.
2. **Choose a process layout.** With `process-per-card: auto` under `server:`,
   Brilliance first checks whether one process can pin what the model asks
   for. This includes the weight pool, prefix cache, snapshots and other pins.
   If the settings leave the answer uncertain, it can plan on the selected
   cards without loading weights. If one process cannot pin enough and PPC
   is supported, the same launch can switch to PPC before pinning the pool.
3. **Check the whole job.** Each worker and the [combined job](#check-the-job-budget)
   must fit their limits. Live pins are checked again.
4. **Confirm the result.** The startup log and `/server_info`
   (`engine.process_per_card`) report the layout. Look at `routed experts`
   for each rank to see where its weights actually landed.

Automatic selection keeps one process for a single GPU, an unsupported
PPC configuration, a split with no extra pin capacity, or an unresolved
multi-model plan. See [layout settings](#select-the-layout) to override the choice.

Brilliance saves planning figures in `%LOCALAPPDATA%\Brilliance\plans`
for matching profiles, local model files, engine settings, RAM and cards.
The startup log and `/server_info` show the plan date. If remembered figures
would rule out a load, Brilliance checks again with a fresh plan. Set
`BRILLIANCE_PPC_PLANS=0` to ignore stored figures. Models specified by
repository do not use stored plans.

An admitted `--plan-only` process-per-card job exits with code 0 and reports
`plan-only: every rank planned and stopped before loading`.

### Memory limits and compatibility

**Windows commit.** A four-card load can fit in physical RAM and still hit
the system commit limit. Check **Task Manager → Performance → Memory → Committed**
and the log's `planned Windows commit`. See [page file sizing and error 1455](#windows-commit-and-the-page-file)
and [Flash startup and picture follow-ups](../docs/NEMOCHONK.md#flash-startup-and-picture-follow-ups).

**Startup refusals**

The launcher names each incompatible setting and what to change.

- `p2p: on` fails because a card's process cannot reach another card's memory. `auto` and `off` work.
- LoRA adapters on an image, video or audio model.
- Different activation arena levels across ranks.
- Several models that share no card, or a model with more `cards` than its `tp` (see below).
- `BRILLIANCE_MAILBOX_SECTIONS=0`, and the pipeline profiles (`pp2tp2`), which split the cards their own way.

A model can use up to eight cards. Sandbox runs in one process and excludes
profiles that explicitly require PPC. Start those profiles separately.

**Image, audio, video, embedding, reranking and readout models** serve as in one process. Each process
of a generating model pins a staging buffer of its own. `tp-wire: wht6` is carried too. The four-card checks covered still images on DeepSeek V2 and pruned Flash.
Other model classes need their own hardware checks.

**Pictures, adapters and scores.** Pictures, video and audio, LoRA adapters, control vectors, decision
models, an n-gram table in RAM or on the card, and the KL, calibration and diagnose modes work as in one
process. Each process keeps its own copy of the vision tower, which for Flash-Next with Looper pins about
2.5 GiB more for each card after the first. `--autodiagnose` checks the first card's operations only. The two-card Qwen4 PPC checks covered pictures and timed video.
The host checks for other features do not establish hardware coverage.

**Several models in one file.** They load, unload and reload as in one process, and the rank processes
stay up between loads. Two limits remain. Give each model exactly as many `cards` as
its `tp`, and let all models share at least one card. A reload that needs a card the job did not start
with asks for a restart. Checked with small test models on the CPU only, not yet on cards.

**A model named by its Hugging Face repository** is checked and downloaded once, before the rank processes
start. If that fails, the message names the repository and no rank starts.

**On the CPU.** `& ".\Brilliance Server.cmd" <profile> -Cpu` has no cards to divide, so it serves in one process and says so.

**Drafting and per-card settings.** Drafting works as in one process. Options include the model's own drafter,
tree drafters, draft coupling with each verify, `draft-suffix` and prompt lookup (`spec-ngram`), beside a
drafter or alone. `cards` and `card-headroom-mib` keep the numbers one process uses. Each process applies
its own card's reserve and logs it. Tree drafters, prompt lookup and coupling outside DeepSeek are checked
with small test models on the CPU only, not yet on cards.

**Stopping and faults**

- Use [normal shutdown](#stopping-a-multi-card-server) with the supervisor PID
  printed by `-Background -Ppc`. Rank 0 drains for up to `drain-timeout` (30 s
  by default), then signals all other ranks. On `ernie55-4card-ppc` shutdown
  took about 8 s mid-prefill, 33 s mid-decode and 3 s idle.
- A failed rank aborts the job. All ranks see the abort. The supervisor names
  the rank and step (for example `rank 2 failed at step 200`). Exit status is 1.
  The loaded `ernie55-4card-ppc` check took about 3 s to exit.
- After 40 s on stop or abort (`BRILLIANCE_PPC_STOP_GRACE_MS` and
  `BRILLIANCE_PPC_ABORT_GRACE_MS`), the supervisor captures a remaining rank's
  stacks with `brl-stacks` to `<log base>.rank<r>.stacks.txt`, ends the rank
  and exits with status 3. All models and launchers use this behavior. Check
  card power and clocks and `device_test` on that card. If either looks wrong,
  reboot before measuring.
- Set `BRILLIANCE_PPC_LAST_RESORT=off` before startup to report a stuck rank
  and leave it holding its card. The separate rank exit guard for an abort or
  missing supervisor saves stacks and exits after 45 s (`BRILLIANCE_PPC_EXIT_GRACE_MS`).
  Never end a GPU process in Task Manager.

## Profile coverage

Both editions use **Radiance** for the standard path and **KTQ** for KTQ, HEPH
and legacy EXL3 layouts. The 253 profiles include 252 individual presets and
[Sandbox](#models-and-card-counts). Its 147 routes share the files and terms of
their individual presets. The [40 streaming options](#optional-expert-streaming)
and [67 additional placement options](#expert-placement-and-caching) keep the
model files of their originals.

In the December 29 review of the original 134 profiles, all 85 individual
profiles with local inputs resolved as declared
(70 Radiance, 15 KTQ). A reader, kernel patch or process layout can change how
a model runs within a provider. It does not add another provider.

All 134 YAML files in that review passed native configuration checks. The launcher handled 133. A missing NemoChonk Flash IQ3R file
prevented patch selection for one, so the native parser checked it directly.
The following results apply to **this check**. A missing file here can have
earlier functional evidence elsewhere in this guide.

| Profiles | Result | What it establishes |
|---:|---|---|
| 25 | Served and timed | [Short text generation](PERFORMANCE.md#speed-card-measurements) with the shipped settings |
| 53 | Planned | The native memory plan passed. No requests in this check. |
| 2 | Pipeline stages planned | Both stages planned separately. Relay and end-to-end inference remain untested here. |
| 5 | Host memory refusal | The default RAM or pin requirement exceeded the available budget. See the [two measured alternatives](#when-a-stock-profile-exceeds-host-memory). |
| 48 | Missing inputs | A required local weight was absent. Other missing files are listed in the inventory. |
| 1 | Sandbox parsed | One and four visible cards. The 83 entries included 52 local files, two local model directories, 28 missing paths and one GPT-OSS Hub ID. No joint residency, switching or concurrency test. |

The Desktop verified list records separate tests. A successful text response covers
the tested file and configuration. Check the specific evidence before assuming
support for a different quantization, media input or card count.

<details>
<summary>Look up results for the 134 profiles in the original review</summary>

| Profile | Provider | Result | Missing file or additional check |
|---|---|---|---|
| `deepseek41-2card` | Radiance | Missing input | deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad, deepseek41-1214-minja.jinja |
| `deepseek41-2card-oneproc` | Radiance | Missing input | deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad, deepseek41-1214-minja.jinja |
| `deepseek41-2card-pearcenator` | Radiance | Missing input | deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad, deepseek41-1214-minja.jinja |
| `deepseek41-2card-wave4` | Radiance | Missing input | deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad, deepseek41-1214-minja.jinja |
| `deepseek41-4card-bakon3` | Radiance | Missing input | deepseek-v4.1-flash-1214-uncensored.rad |
| `deepseek41-4card-heat36` | Radiance | Missing input | deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad, deepseek41-1214-minja.jinja |
| `deepseek41-4card-pearcenator` | Radiance | Missing input | deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad, deepseek41-1214-minja.jinja |
| `deepseek41-4card-pearcenator-v2` | Radiance | Timed | - |
| `deepseek41-4card-pearcenator-v2-equal` | Radiance | Planned | - |
| `deepseek41-4card-pearcenator-v2-uneven` | Radiance | Planned | - |
| `deepseek41-4card-pool36` | Radiance | Missing input | deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad, deepseek41-1214-minja.jinja |
| `deepseek41-4card-wave4` | Radiance | Missing input | deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad, deepseek41-1214-minja.jinja |
| `ds-v4-pro-qwen35-9b-heretic-1card` | Radiance | Missing input | ds-v4-pro-qwen35-9b-heretic-iq4r-l-v4.rad |
| `embeddinggemma2-1card` | Radiance | Planned | - |
| `ernie55-2card-iqr` | Radiance | RAM limit | 28 GiB alternative served |
| `ernie55-4card` | Radiance | Missing input | ernie55-iq8r-dspark.rad |
| `ernie55-4card-iq3rs-dspark` | Radiance | Planned | - |
| `ernie55-4card-iq3rs-ppc-dspark` | Radiance | Timed | - |
| `ernie55-4card-ppc` | Radiance | Missing input | ernie55-iq8r-dspark.rad |
| `ernie55-u21-2card` | Radiance | RAM limit | 28 GiB alternative planned |
| `ernie55-u21-2card-verify3` | Radiance | RAM limit | 28 GiB alternative planned |
| `flashnext-1card` | Radiance | Planned | - |
| `flashnext-2card` | Radiance | Timed | - |
| `flashnext-2card-512k` | Radiance | Planned | - |
| `flashnext-2card-depth3` | Radiance | Planned | - |
| `flashnext-2card-looper` | Radiance | Planned | - |
| `flashnext-4card` | Radiance | Timed | - |
| `flashnext-4card-looper` | Radiance | Planned | - |
| `flashnext-pp2tp2` | Radiance | Stages planned | - |
| `flux3-klein-1card` | Radiance | Planned | - |
| `gemma4-12b-1card` | Radiance | Planned | - |
| `gemma4-31b-1card` | Radiance | Planned | - |
| `glm53-flash-4card` | Radiance | Missing input | glm53-flash-iqr-v4.rad |
| `glm53-flash-4card-ppc` | Radiance | Missing input | glm53-flash-iqr-v4.rad |
| `glm53-flash-4card-ppc-decode` | Radiance | Missing input | glm53-flash-iqr-v4.rad |
| `glm53-flash-4card-ppc-decode-mtp` | Radiance | Missing input | glm53-flash-iqr-v4-mtp.rad |
| `gpt-oss-120b-iq4r-v4-4card` | Radiance | Timed | - |
| `hy4-2card` | Radiance | Missing input | hy4-flash-iqr-v4-u3.rad |
| `hy4-2card-m300` | KTQ | Missing input | hy4-flash-exl3-v3-m300.rad |
| `hy4-2card-m300-batch2048` | KTQ | Missing input | hy4-flash-exl3-v3-m300.rad |
| `hy4-2card-m300-batch2048-legacy` | KTQ | Missing input | hy4-flash-exl3-v3-m300.rad |
| `hy4-2card-m300-batch2048-verify3` | KTQ | Missing input | hy4-flash-exl3-v3-m300.rad |
| `hy4-2card-m300-verify3` | KTQ | Missing input | hy4-flash-exl3-v3-m300.rad |
| `hy4-4card-dfly-u4` | Radiance | Missing input | hy4-flash-iqr-v4-u4.rad |
| `hy4-4card-m410` | KTQ | Missing input | hy4-flash-exl3-v3-m410.rad |
| `hy41-4card` | Radiance | Missing input | Hy4.1-Flash-INT4-W4A8-FP8-Radiance-DFLY2.rad |
| `hy41-iqr-4card` | Radiance | Timed | - |
| `hy41-ktq-2card` | KTQ | Timed | - |
| `hy41-ktq-4card` | KTQ | Planned | - |
| `ideogram-46-dev-iq8r-v4-1card` | Radiance | Planned | - |
| `inkling2-mini-iqr-v4-1card` | Radiance | Timed | - |
| `inkling2-mini-iqr-v4-1card-16g` | Radiance | Planned | - |
| `krea2-turbo-1card` | Radiance | Planned | - |
| `ling-sante-exl3-m300-2card` | KTQ | Missing input | ling-3.0-flash-sante-exl3-v3-m300.rad |
| `ling-sante-exl3-m300-2card-depth2` | KTQ | Missing input | ling-3.0-flash-sante-exl3-v3-m300.rad |
| `ling-sante-exl3-m300-4card` | KTQ | Missing input | ling-3.0-flash-sante-exl3-v3-m300.rad |
| `ling-sante-w4a8-2card` | Radiance | Missing input | ling-3.0-flash-sante-w4a8.rad |
| `ling-sante-w4a8-2card-depth2` | Radiance | Missing input | ling-3.0-flash-sante-w4a8.rad |
| `ling-sante-w4a8-4card` | Radiance | Missing input | ling-3.0-flash-sante-w4a8.rad |
| `ltx-2.5-1card` | Radiance | Planned | - |
| `minicpm5-2b-1card` | Radiance | Planned | - |
| `ministral3-3b-1card` | Radiance | Planned | - |
| `mistral-medium-35-4card` | Radiance | Missing input | mistral-medium-3.5-128b-q4_k_m.rad, medium-eagle-q8_0.rad |
| `mistral-medium-35-4card-eagle` | Radiance | Missing input | mistral-medium-3.5-128b-q4_k_m.rad, medium-eagle-q8_0.rad |
| `mistral-medium-35-4card-q4ks-eagle` | Radiance | Missing input | mistral-medium-3.5-128b-q4_k_s-eagle.rad |
| `mistral-medium-35-4card-vision` | Radiance | Missing input | mistral-medium-3.5-128b-q4_k_m.rad, medium-eagle-q8_0.rad, mistral-medium-3.5-pixtral-sidecar.rad |
| `muse-glimmer-1.5-30b-2card` | Radiance | Planned | - |
| `muse-glimmer-1.5-30b-ktq-1card` | KTQ | Planned | - |
| `muse-glimmer-1.5-30b-ktq-1card-m595` | KTQ | Timed | - |
| `muse-glimmer-1.5-30b-ktq-1card-m595-v23` | KTQ | Planned | - |
| `muse-glimmer-1.5-30b-ktq-2card` | KTQ | Planned | - |
| `muse-glimmer-1.5-30b-ktq-2card-h700` | KTQ | Planned | - |
| `muse-glimmer-1.5-30b-ktq-2card-m555` | KTQ | Planned | - |
| `muse-glimmer-1.5-30b-ktq-2card-m595` | KTQ | Timed | - |
| `muse-glimmer-1.5-30b-ktq-2card-m595-v23` | KTQ | Planned | - |
| `muse-glimmer-1.5-30b-u5-1card` | Radiance | Missing input | muse15-u5.rad |
| `muse-glimmer-30b-2card` | Radiance | Timed | - |
| `nemochonk-flash-4card` | Radiance | Planned | - |
| `nemochonk-flash-4card-mtp` | Radiance | Planned | - |
| `nemochonk-flash-iq3r-4card` | Radiance | Missing input | nemochonk-flash-422b-iq3r-s.rad |
| `nemochonk-flash-pruned-4card` | Radiance | Pin limit | 38 GiB alternative served |
| `nemochonk-flash-pruned-iq3r-gptq-4card` | Radiance | Pin limit | 38 GiB alternative planned |
| `nemochonk-nano-2card` | Radiance | Planned | - |
| `nemochonk-nano-iq2r-xl-df2-1card` | Radiance | Timed | - |
| `nemochonk-nano-iq2r-xl-df2-2card` | Radiance | Planned | - |
| `nemochonk-nano-ktq-2card` | KTQ | Planned | - |
| `nemochonk-nano-ktq-2card-mtp` | KTQ | Planned | - |
| `nemochonk-nano-ktq-next-m382-2card` | KTQ | Timed | - |
| `nemochonk-nano-ktq-next-m382-4card` | KTQ | Planned | - |
| `nemosand-nano-2card` | KTQ | Missing input | NemoSand-Nano-KTQ_H385-Q8_0-Radiance.rad |
| `nemosand-nano-2card-long` | KTQ | Missing input | NemoSand-Nano-KTQ_H385-Q8_0-Radiance.rad |
| `nemosand-nano-2card-no-draft` | KTQ | Missing input | NemoSand-Nano-KTQ_H385-Q8_0-Radiance.rad |
| `nemosand-nano-4card` | KTQ | Missing input | NemoSand-Nano-KTQ_H385-Q8_0-Radiance.rad |
| `nemosand-nano-4card-no-draft` | KTQ | Missing input | NemoSand-Nano-KTQ_H385-Q8_0-Radiance.rad |
| `nemotron-bolt-74b-2card` | Radiance | Timed | - |
| `nemotron-bolt-74b-2card-fixed` | Radiance | Planned | - |
| `nemotron-bolt-e4b-a4-1card` | Radiance | Planned | - |
| `nemotron-bolt-e4b-i8g-1card` | Radiance | Timed | - |
| `nemotron-bolt-e4b-i8g-1card-16g` | Radiance | Planned | - |
| `nemotron-bolt-e4b-i8g-1card-fixed` | Radiance | Planned | - |
| `nemotron-cascade-3-30b-iq4r-1card` | Radiance | Missing input | nmcasc-iq4r-v4.rad |
| `nemotron-cascade-3-30b-iq6r-1card` | Radiance | Timed | - |
| `nemotron-rerank-1card` | Radiance | Planned | - |
| `ornith-1.5-122b-4card` | Radiance | Timed | - |
| `ornith-1.5-35b-1card` | Radiance | Timed | - |
| `ornith-1.5-35b-1card-16g` | Radiance | Planned | - |
| `ornith-1.5-35b-1card-depth3` | Radiance | Planned | - |
| `ornith-1.5-9b-1card` | Radiance | Timed | - |
| `ornith-1.5-9b-1card-16g` | Radiance | Planned | - |
| `qwen-image-1card` | Radiance | Planned | - |
| `qwen27-iq8r-1card` | Radiance | Planned | - |
| `qwen27-iq8r-2card` | Radiance | Timed | - |
| `qwen27-preview` | Radiance | Timed | - |
| `qwen3-asr-1card` | Radiance | Planned | - |
| `qwen36-35b-2card` | Radiance | Timed | - |
| `qwen4-35b-1card-16g` | Radiance | Timed | - |
| `qwen4-35b-1card-df2` | Radiance | Timed | - |
| `qwen4-35b-1card-df2-fixed` | Radiance | Planned | - |
| `qwen4-35b-1card-df2-hc-cascade` | Radiance | Planned | - |
| `qwen4-35b-1card-ktq-m464` | KTQ | Planned | - |
| `qwen4-35b-1card-mtp` | Radiance | Planned | - |
| `qwen4-35b-2card-df2` | Radiance | Planned | - |
| `qwen4-35b-2card-df2-fixed` | Radiance | Planned | - |
| `qwen4-35b-2card-df2-fixed-ctl` | Radiance | Planned | - |
| `qwen4-35b-2card-df2-fixed-q4p` | Radiance | Planned | - |
| `qwen4-35b-iq4r-2card` | Radiance | Missing input | qwen4-35b-a3b-iq4r-v4.rad |
| `qwen4-35b-iq6r-1card-mtp` | Radiance | Missing input | qwen4-35b-a3b-iq6r-mtp.rad |
| `qwen4-35b-iq6r-2card-mtp` | Radiance | Missing input | qwen4-35b-a3b-iq6r-mtp.rad |
| `qwen4-35b-iq8r-2card` | Radiance | Missing input | qwen4-35b-a3b-iq8r.rad |
| `qwen4-35b-iq8r-df2-2card` | Radiance | Timed | - |
| `qwen4-35b-pp2tp2` | Radiance | Stages planned | - |
| `relic-y2k-20b-iq8r-v4-1card` | Radiance | Missing input | relic-y2k-20b-chat-iq8r-v4.rad |
| `sandbox` | Radiance | Parsed | 83 entries |
| `sdxl-1card` | Radiance | Planned | - |

</details>

## Qualification evidence

### What the December 29 profile review established

The [profile inventory](#profile-coverage) distinguishes the original 133 individual
profiles from Sandbox. Only the 25 stock profiles marked **Timed** served
requests in that comparison. Two additional [modified copies](#when-a-stock-profile-exceeds-host-memory)
were timed separately. See the individual model notes for earlier checks.

Compared with the December 27 package, the first review found two new Glimmer
M595 v2.3 profiles, native prefill for the standard four-card DeepSeek 1214 V2
profile and 131 unchanged files. The final review included the subsequent
[Qwen4 warm-up changes](#qwen4-startup-and-the-first-reply) and regenerated Sandbox.

### Earlier packaged qualification

The checks below used `Brilliance-0.3.0-alpha.5-88bd8fc-win64`.
The labels apply to the specific workflows checked on that package.

- **MiniCPM5-2B IQ8R on one card is qualified** for the first run from a local container and the
  tested Chat Completions, Responses and Messages text and tool APIs. The checks covered whole
  and streamed replies, typed and multiple tool calls, tool round trips, malformed inputs,
  client-close recovery and tested context limits. The stream ended naturally before the planned
  decode interruption, so cancelling an active decode is unverified. Fetching the model was
  outside this run.
- **LTX-2.5 distilled IQ8R on one card is qualified** for standalone text and image-reference video
  jobs with Windows Media Foundation H.264 (`h264_mf`). The checks covered job polling, MP4 and
  thumbnail retrieval, in-progress cancellation and a subsequent job. AMD AMF encoding is not yet
  qualified. Set `BRILLIANCE_H264_ENCODER=h264_mf` to select the tested encoder.
- **MiniCPM5-2B IQ8R on the CPU kernels is preview.** A local first-run request passed with
  `-Cpu`, which selects `libavx,libref` and turns drafting off.
- **The Sandbox fleet is preview.** Seven entries served in sequence on one card. Switching to LTX
  then returned a VRAM-admission 503 with the other entries cold. LTX served a video when loaded
  first in a fresh Sandbox. Browser workflows and the multi-card entries were outside this run.

## Models and card counts

Start with the [recommended file for your card count](#recommended-quant-one-per-model-family).
Use the notes below when you need a different context, input type or draft setting.
An unlisted card count has no preset. [At a glance](#at-a-glance) explains the support labels.

| What you need | Where to start |
|---|---|
| A local first reply or a smaller card | [MiniCPM5-2B](#minicpm5-2b-iq8r) or the [16 GB profiles](#16-gb-cards-rx-9070-series-rx-9060-xt-16-gb) |
| Chat, tools or long prompts | [Qwen3.8](#qwen38-27b-iq4r-l-v4), [Flash-Next](#qwen38-flash-next-iqr-v4) or [Qwen4](#qwen4-35b-a3b-iq4r-v4--dflash2) |
| Pictures or video in a conversation | [Media support](#choosing-a-model-for-media), [Glimmer](#muse-glimmer-15-30b-ktquant-v22-m595) or [Hy4.1](#hy41-flash-iqr-v4) |
| Search or transcription | [Embeddings](#embeddinggemma-2-bf16), [reranking](#nemotron-35-rerank-8b-bf16) or [speech recognition](#qwen3-asr-17b-bf16) |
| Generate or edit media | [SDXL](#sdxl-base-10-bf16), [Ideogram](#ideogram-46-dev-iq8r-v4), [Qwen-Image](#qwen-image-21-iq8r) or [LTX video](#ltx-25-distilled-iq8r) |
| Place a large model across cards | [DeepSeek](#deepseek-v41-flash-1214-iqr-v4-u2fast), [NemoChonk](#nemochonk-nano-95b-a7b-preview), [ERNIE](#ernie-55-flash-preview-iq3r-s-experts--dspark) or [GLM](#glm-53-flash-iqr-v4) |

**Reading the measurements.** The [speed card](PERFORMANCE.md#speed-card-measurements) compares the
current build with its predecessor. Model notes preserve earlier runs, including old
defaults, different prompts, custom memory limits and profiles that have since changed.
A slot count limits simultaneous requests. [Shared KV capacity](#context-slots-and-the-kv-cache)
determines how many long requests can run together.

**Draft settings.** A drafter proposes tokens for the model to verify. Two-card Ling Sante now drafts two tokens for both EXL3 and W4A8.
The `-depth2` names still work. Earlier throughput runs used three tokens.
On `hy4-2card-m300`, `hy4-2card-m300-batch2048` and `ernie55-u21-2card`, append
`-verify3` to verify three drafts for greedy decoding. These variants change the
verification length and can change the answer.

### Qwen4 with a 15 GiB GPU budget

**Preview** · Profiles: `qwen4-35b-1card-16g-brad`

The canonical name is `qwen4-35b-iq4r-v4-1x16g-df2-cap15g-pinned-dynamic`.
Run `.\serve.ps1 qwen4-35b-1card-16g-brad -Advise` first. This optional
preset adapts [jazzatar's RX 7800 XT settings](https://github.com/adamczhang/Brilliance/pull/69)
for the same Qwen4-35B-A3B IQ4R-V4 DFlash2 file as `qwen4-35b-1card-16g`.
It allows two requests of up to 65,536 tokens each and keeps four checkpoints.
The host prefix cache is off. The n-gram table stays on disk.

The 15 GiB budget includes existing GPU use. On a 16 GB display card the
usual 14 GiB preset leaves more room for the desktop. Allow for a 12 GiB
pinned expert pool plus embeddings, vision, checkpoints and temporary
allocations. Prefer at least 48 GB of system RAM. Its companion,
`qwen4-35b-iq4r-v4-1x16g-df2-cap15g-stream-dynamic` (alias
`qwen4-35b-1card-16g-brad-stream`), reduces the pinned pool to 4 GiB
and can use 8 GiB of ordinary RAM before falling back to the file.

Both options passed two overlapping requests and prefix reuse on a
budget-limited R9700. The integrated presets remain unverified on native
16 GB hardware. The RX 7800 XT needs the experimental single-card source build.

### Optional expert streaming

Try the original preset first for speed. If Windows cannot pin enough
memory, select **Stream from RAM** under **Expert offloading** in Desktop or use one
of the aliases below on the command line. For example, run
`.\serve.ps1 qwen4-35b-1card-16g-stream`. Check **Dynamic expert caching**
separately. Desktop offers only combinations available for that preset.

A streaming preset uses a smaller pinned pool. It copies selected experts from
ordinary RAM to the GPU as needed and can read the remaining weights from the
model file. These reads can slow both prompt processing and generation. Keep
the model file available. A smaller pinned pool can still require substantial
total RAM. [Check which tiers ran](#check-which-tiers-ran) after a request.

The Nano options also cap GPU memory at 20 GiB per card on two cards and
10 GiB per card on four. Some multi-card options distribute whole experts
instead of splitting each expert across cards. This can change the output.
The original preset's speed and qualification results apply only to that preset.

**Preview** · deepseek41 · Profiles: `deepseek41-4card-heat36-stream`, `deepseek41-4card-pearcenator-stream`, `deepseek41-4card-pearcenator-v2-equal-stream`, `deepseek41-4card-pearcenator-v2-stream`, `deepseek41-4card-pearcenator-v2-uneven-stream`, `deepseek41-4card-pool36-stream`, `deepseek41-4card-wave4-stream`

**Preview** · ernie55 · Profiles: `ernie55-4card-iq3rs-ppc-dspark-stream`, `ernie55-4card-ppc-stream`

**Preview** · flashnext · Profiles: `flashnext-1card-stream`, `flashnext-2card-512k-stream`, `flashnext-2card-depth3-stream`, `flashnext-2card-looper-stream`, `flashnext-2card-stream`

**Preview** · glm53 · Profiles: `glm53-flash-4card-ppc-decode-mtp-stream`, `glm53-flash-4card-ppc-decode-stream`, `glm53-flash-4card-ppc-stream`

**Preview** · hy4 · Profiles: `hy4-2card-m300-batch2048-legacy-stream`, `hy4-2card-m300-batch2048-stream`, `hy4-2card-m300-batch2048-verify3-stream`, `hy4-2card-m300-stream`, `hy4-2card-m300-verify3-stream`, `hy4-2card-stream`

**Preview** · hy41 · Profiles: `hy41-ktq-2card-stream`

**Preview** · inkling2 · Profiles: `inkling2-mini-iqr-v4-1card-16g-stream`

**Preview** · ling · Profiles: `ling-sante-w4a8-2card-depth2-stream`, `ling-sante-w4a8-2card-stream`

**Preview** · nemochonk · Profiles: `nemochonk-flash-pruned-4card-stream`, `nemochonk-flash-pruned-iq3r-gptq-4card-stream`, `nemochonk-nano-2card-stream`, `nemochonk-nano-ktq-2card-mtp-stream`, `nemochonk-nano-ktq-2card-stream`

**Preview** · nemosand · Profiles: `nemosand-nano-2card-long-stream`, `nemosand-nano-2card-no-draft-stream`, `nemosand-nano-2card-stream`, `nemosand-nano-4card-no-draft-stream`, `nemosand-nano-4card-stream`

**Preview** · ornith · Profiles: `ornith-1.5-35b-1card-16g-stream`

**Preview** · qwen4 · Profiles: `qwen4-35b-1card-16g-stream`, `qwen4-35b-1card-16g-brad-stream`

### Expert placement and caching

Use `-disk` to read overflow from the model file after VRAM and pinned RAM fill.
File reads can slow replies. The operating system may cache them. With `-stream-fixed`,
the server uses ordinary RAM before falling back to the file. With `-pinned-fixed`,
the model must fit in VRAM and the pinned pool or the server refuses to load it.
All three `-fixed` choices disable live expert promotion and cache lending.
They leave the draft policy in place.

The two Qwen4 budgets below each passed four chats per preset, including prefix
reuse and overlapping requests, on a memory-limited R9700. Native 16 GB cards,
sustained load and full context remain unverified. The other placement presets
have no separate inference claim. A memory plan alone cannot establish that a
preset serves requests.

| Model and layout | Status and profiles |
|---|---|
| DeepSeek 1214 U2Fast | **Qualification pending** Profiles: `deepseek41-2card-disk`, `deepseek41-4card-heat36-disk` |
| DeepSeek 1214 V2 | **Qualification pending** Profiles: `deepseek41-4card-pearcenator-v2-disk`, `deepseek41-4card-pearcenator-v2-disk-fixed`, `deepseek41-4card-pearcenator-v2-pinned-fixed`, `deepseek41-4card-pearcenator-v2-stream-fixed` |
| ERNIE 5.5 IQR | **Qualification pending** Profiles: `ernie55-2card-iqr-disk`, `ernie55-2card-iqr-disk-fixed`, `ernie55-2card-iqr-stream-fixed` |
| ERNIE 5.5 U21 | **Qualification pending** Profiles: `ernie55-u21-2card-disk`, `ernie55-u21-2card-disk-fixed`, `ernie55-u21-2card-stream-fixed` |
| ERNIE 5.5 IQ3R-S with DSpark | **Qualification pending** Profiles: `ernie55-4card-iq3rs-ppc-dspark-disk`, `ernie55-4card-iq3rs-ppc-dspark-disk-fixed`, `ernie55-4card-iq3rs-ppc-dspark-pinned-fixed`, `ernie55-4card-iq3rs-ppc-dspark-stream-fixed` |
| ERNIE 5.5 IQ8R trunk | **Qualification pending** Profiles: `ernie55-4card-ppc-disk`, `ernie55-4card-ppc-stream-fixed` |
| Flash-Next, one card | **Qualification pending** Profiles: `flashnext-1card-disk`, `flashnext-1card-stream-fixed` |
| Flash-Next, two cards | **Qualification pending** Profiles: `flashnext-2card-disk`, `flashnext-2card-disk-fixed`, `flashnext-2card-pinned-fixed`, `flashnext-2card-stream-fixed` |
| Flash-Next, long context or adapter | **Qualification pending** Profiles: `flashnext-2card-512k-disk`, `flashnext-2card-looper-disk` |
| GLM 5.3 Flash | **Qualification pending** Profiles: `glm53-flash-4card-ppc-decode-disk`, `glm53-flash-4card-ppc-decode-mtp-disk-fixed`, `glm53-flash-4card-ppc-disk-fixed` |
| Hy4 Flash | **Qualification pending** Profiles: `hy4-2card-disk`, `hy4-2card-m300-disk`, `hy4-2card-m300-stream-fixed` |
| Hy4.1 Flash KTQ | **Qualification pending** Profiles: `hy41-ktq-2card-disk`, `hy41-ktq-2card-disk-fixed`, `hy41-ktq-2card-pinned-fixed`, `hy41-ktq-2card-stream-fixed` |
| Inkling 2 Mini | **Qualification pending** Profiles: `inkling2-mini-iqr-v4-1card-16g-disk`, `inkling2-mini-iqr-v4-1card-16g-disk-fixed`, `inkling2-mini-iqr-v4-1card-16g-pinned-fixed`, `inkling2-mini-iqr-v4-1card-16g-stream-fixed` |
| Ling Sante W4A8 | **Qualification pending** Profiles: `ling-sante-w4a8-2card-disk`, `ling-sante-w4a8-2card-stream-fixed` |
| NemoChonk Flash | **Qualification pending** Profiles: `nemochonk-flash-4card-disk`, `nemochonk-flash-iq3r-4card-disk`, `nemochonk-flash-pruned-iq3r-gptq-4card-disk` |
| NemoChonk Flash pruned | **Qualification pending** Profiles: `nemochonk-flash-pruned-4card-disk`, `nemochonk-flash-pruned-4card-disk-fixed`, `nemochonk-flash-pruned-4card-pinned-fixed`, `nemochonk-flash-pruned-4card-stream-fixed` |
| NemoChonk Nano | **Qualification pending** Profiles: `nemochonk-nano-2card-disk`, `nemochonk-nano-2card-stream-fixed`, `nemochonk-nano-ktq-2card-disk`, `nemochonk-nano-ktq-2card-stream-fixed` |
| NemoSand Nano | **Qualification pending** Profiles: `nemosand-nano-2card-disk`, `nemosand-nano-4card-disk` |
| Ornith 1.5 35B | **Qualification pending** Profiles: `ornith-1.5-35b-1card-16g-disk`, `ornith-1.5-35b-1card-16g-disk-fixed`, `ornith-1.5-35b-1card-16g-pinned-fixed`, `ornith-1.5-35b-1card-16g-stream-fixed` |
| Qwen4 35B IQ4R, 14 GiB | **Runs** Profiles: `qwen4-35b-1card-16g-disk`, `qwen4-35b-1card-16g-disk-fixed`, `qwen4-35b-1card-16g-pinned-fixed`, `qwen4-35b-1card-16g-stream-fixed` |
| Qwen4 35B IQ4R, 15 GiB | **Runs** Profiles: `qwen4-35b-1card-16g-brad-disk`, `qwen4-35b-1card-16g-brad-disk-fixed`, `qwen4-35b-1card-16g-brad-pinned-fixed`, `qwen4-35b-1card-16g-brad-stream-fixed` |

### Additional model files and card counts

Earlier checks used custom settings, a different file in an existing profile
or a different card count. The labels below refer to these exact presets.
They do not change the [recommended files](#recommended-quant-one-per-model-family).

| Model | Status and profile | What to check |
|---|---|---|
| Llama 3.1 Nemotron Safety Guard 8B v3 | **Qualification pending** Profile: `llama-3.1-nemotron-safety-guard-8b-v3-1card` | **Built with Llama**. Content classification only. Supply your own local checkpoint. Review the [model terms](TERMS-OF-USE.md#llama-31-nemotron-safety-guard-8b-v3) before use. |
| Muse Glimmer 1.5 30B | **Qualification pending** Profiles: `muse-glimmer-1.5-30b-iq4r-2card`, `muse-glimmer-1.5-30b-ktq-1card-m450` | Use Danielkgr's IQ4R on two cards or keptn's M450 on one. Meta's usage policy applies to both. |
| Nemotron 3.5 Bolt E4B | **Qualification pending** Profile: `nemotron-3.5-bolt-e4b-exl3-6.0bpw-1card` | Use the EXL3 6.0 bpw file with seven fixed drafts. |
| Nemotron 3.5 Embed | **Qualification pending** Profiles: `nemotron-3.5-embed-1b-bf16-1card`, `nemotron-3.5-embed-8b-ktq-v1-m488-1card` | Embeddings only. Use the appropriate query and document prefixes. |
| Nemotron Cascade 3 30B IQ6R | **Qualification pending** Profiles: `nemotron-cascade-3-30b-iq6r-2card`, `nemotron-cascade-3-30b-iq6r-4card` | Same IQ6R file and [calibration note](#at-a-glance) as the one-card preset. |
| Qwen2.5 0.5B Instruct | **Qualification pending** Profile: `qwen2.5-0.5b-instruct-1card` | Supply the local BF16 checkpoint folder. |
| Qwen4 35B IQ2R | **Qualification pending** Profile: `qwen4-35b-1card-df2-iq2r-1215` | Use StillDeadcode's IQ2R V4 with the 1215 DFlash2 update. |

### Profile files and requirements

Match the provider, revision and any companion files before starting. Some publishers
reuse a filename across revisions. [Find your model file](#find-your-model-file) lists
the sources, conversions and checks.

| Model | Status and profile | Requirements |
|---|---|---|
| DeepSeek 1214 V2 | **Preview** Profiles: `deepseek41-4card-pearcenator-v2`, `deepseek41-4card-pearcenator-v2-equal`, `deepseek41-4card-pearcenator-v2-uneven` | Four cards, V2 template and DSpark. Choose the expert split for concurrent text by PCIe link speed. |
| DeepSeek 1214 prefill and placement | **Preview** Profiles: `deepseek41-2card-pearcenator`, `deepseek41-2card-wave4`, `deepseek41-4card-pearcenator`, `deepseek41-4card-pool36` | Use the original u2fast file. |
| DeepSeek 1214 bakon3 | **Preview** Profiles: `deepseek41-4card-bakon3` | Uses the bakon3 file with an embedded template. |
| DeepSeek V4 Pro Qwen 9B | **Preview** Profiles: `ds-v4-pro-qwen35-9b-heretic-1card` | Contributor layout for an RX 7900 XT source build. |
| Two-stage pipelines | **Preview** Profiles: `flashnext-pp2tp2`, `qwen4-35b-pp2tp2` | Four cards. Start with `.\runtime\python\python.exe -I -B engine\manage.py pipeline`. |
| Hy4.1 Flash | **Preview** Profiles: `hy41-ktq-2card`, `hy41-ktq-4card`, `hy41-iqr-4card`, `hy41-4card` | [KTQ, IQR-V4 and INT4](#hy41-flash-iqr-v4) with DFly2.1, pictures and video. |
| Hy4 M300 legacy | **Preview** Profiles: `hy4-2card-m300-batch2048-legacy` | Text only. Use the current M300 profile for media. |
| NemoChonk Flash | **Preview** Profiles: `nemochonk-flash-4card`, `nemochonk-flash-4card-mtp`, `nemochonk-flash-iq3r-4card`, `nemochonk-flash-pruned-4card`, `nemochonk-flash-pruned-iq3r-gptq-4card` | Four cards. Both pruned files accept pictures. |
| NemoChonk Nano IQ2R-XL | **Preview** Profiles: `nemochonk-nano-iq2r-xl-df2-1card`, `nemochonk-nano-iq2r-xl-df2-2card` | One or two cards with DFlash2 and pictures. |
| NemoChonk Nano KTQ V1-Next M382 | **Preview** Profiles: `nemochonk-nano-ktq-next-m382-2card`, `nemochonk-nano-ktq-next-m382-4card` | [HEPH experts and MTP](../docs/NEMOCHONK.md#nano-ktq-v1-next-m382), pictures in RAM, eight slots. |
| NemoChonk Nano H385 | **Preview** Profiles: `nemochonk-nano-ktq-2card`, `nemochonk-nano-ktq-2card-mtp` | Two cards with pictures. The MTP profile uses adaptive drafting. |
| Qwen4 35B | **Preview** Profiles: `qwen4-35b-1card-ktq-m464`, `qwen4-35b-iq6r-1card-mtp` | One card. Check the file and draft head before starting. |

### Qwen3.8-27B IQ4R-L-V4

**Qualified** on one card. Profile: `qwen27-preview`

Use `StillDeadcode/qwen3.8-27b-iqr-v4` for text, tools, pictures and video.
The recommended file includes a vision tower. Audio needs an encoder and returns HTTP 501 here.
The profile allows five requests at 32K. Qualification covered four requests at 8K and 32K
with DFlash2 or `-Draft off` and BF16 or INT8 KV. Five slots became available in 0.4.1,
up to the speed card's limit. Five-way stability and two- or four-card operation remain untested.

In the 0.4.2 follow-up, five fresh starts of each package alternated on one R9700.
Relative to 0.4.1, paired median changes were −0.7% for one request, −2.6% for four
and +0.1% for cold 8K prefill. All stayed within the 3% cutoff. The initial
single-request slowdown did not recur.

### Qwen3.8-Flash-Next IQR-V4

`StillDeadcode/qwen3.8-next-flash-iqr-v4`, 113 GiB.

For video questions, ask about specific moments or transitions. On the two-card profile, a prompt
asking for the start and end colours identified both colours in order. A broader greedy request to
list the colours in the same clip could repeat the first colour until the generation limit, with
drafting on or off.

The IQR-V4 container has no audio encoder. Audio requests return HTTP 501 on all layouts.

**Supported** on two cards. Profiles: `flashnext-2card`, `flashnext-2card-depth3`

Choose `flashnext-2card` for general use. Both names use the exact wire, eight slots,
256K context, INT8 KV, a prefix cache and host-tiered experts. One full conversation
uses the shared 262K-token cache. MTP allows up to five rounds with a three-round
greedy fallback for single requests. Resending lost writes costs about 4% of single-stream
decode. Resend and stop checks covered 6,144-token prefill steps.

**Supported** on four cards. Profile: `flashnext-4card`

All experts stay on the GPUs (`placement: all_vram`). Eight slots share about 919K
tokens of BF16 KV, or 3.5 full 256K contexts. With unequal PCIe links,
`BRILLIANCE_AR4_SHARD_WEIGHTS` defaults to `auto`. Large reductions assign more work
to the faster links and preserve the bits of an even split.

Earlier stability testing covered 32K × 8, INT8 KV and MTP before four-card resend and
stop handling. The 256K settings with 6,144-token prefill steps passed fault injection,
serving and limited stop checks. Adaptive MTP up to depth five came later. On four R9700s
it improved single-stream decode by about 13% over fixed depth three with unchanged
prefill and identical greedy output on the checked prompts. Long runs remain unverified on
both current multi-card layouts. Four-card stops stayed bounded with idle CPUs. See
[issues 1, 8 and 12](TROUBLESHOOTING.md#evidence-notes-for-numbered-issues) before stopping under load.

**Preview** on two or four cards. Profiles: `flashnext-2card-looper`, `flashnext-4card-looper`

[Looper](../docs/LOOP.md) repeats layers 16–31 with separate state for each pass.

**Preview** on one card. Profile: `flashnext-1card`

Use four 200K slots, INT8 KV, MTP 3, a 1 GiB prefix cache (about 75K tokens) and
4,096-token prefill steps. Upstream's 43,000 MiB pinned expert pool fits the measured
97.7 GiB Windows pin limit with `ngram-placement: disk`. Pools pinned 43.2 GiB,
including about 42 GiB of host-resident experts. A warm start took about 20 s,
used 30.4 GiB of VRAM and reduced available RAM by about 50 GiB.
Allow about 80 GiB of available system RAM at startup.

Earlier checks passed Chat, Responses, Messages, streaming, tools and a picture.
Single-stream decode averaged about 63 tok/s across categories (57–76). The link to
host experts limited total decode to about 56 tok/s at one and four requests
(about 15 per stream at four). Prefill streamed the same experts at about 825 tok/s
for 1K, 990 for 2K and 1,910–2,040 for 4K–6K. Time to first token was about 0.8 s.
Soak, stop under load and concurrency qualification remain open.

#### Optional two-card transfers

Keep the exact wire for ordinary use. See [Flash-Next transfer settings](PERFORMANCE.md#optional-two-card-transfers)
for pipelined prefill and the accuracy trade-off with compression.

### Qwen3.8-Flash-Next IQR-V4 on PP2×TP2

`profiles/flashnext-pp2tp2.yaml` splits the 48 layers between two
TP2 pairs. The first pair reads the n-gram table from the container. The second pair samples the
output tokens. The profile uses int8 KV, up to 16 requests and a 131,072-token limit per request.
It starts with drafting off. For native MTP, set `num-speculative-tokens: 3` in a copy of the profile.

The pipeline proxy uses bundled Python unless you pass `-Python <path>`. With the Flash-Next
container already on disk, run these commands from the active package folder. Replace the two bus lists with those on your machine and put the second stage on
the faster pair.

```powershell
.\runtime\python\python.exe -I -B engine\manage.py pipeline -Profile flashnext-pp2tp2 -First '6,32' -Last '3,9' -Model 'C:\models\flashnext.rad'
.\runtime\python\python.exe -I -B engine\manage.py pipeline -Stop
```

The API listens on loopback port 8000 by default and uses the next two ports for the stages.
Disconnecting a client leaves its request running to completion. Use `max_tokens` to bound it.
On the four-R9700 test machine, greedy text, tools, token IDs and logprobs matched TP2 on all
18 golden requests at each tested draft setting. Pictures, both video orders and four overlapping
requests passed. Requests with malformed video returned HTTP 400.

For long prompts or a larger KV pool, use this layout. On the test machine, both
layouts used the same container, int8 KV, a disk-mapped n-gram table, drafting off and a cold
prefix cache for prefill.

| Measure | Matched TP4 | PP2×TP2 |
|---|---:|---:|
| 8K / 32K / 64K prefill, tok/s | 4,721 / 4,678 / 4,632 | 6,722 / 9,037 / 9,518 |
| 8K / 32K / 64K time to first token, s | 1.75 / 7.02 / 14.17 | 1.25 / 3.66 / 6.92 |
| Decode at 1 / 4 / 16 streams, total tok/s | 126 / 383 / 881 | 98 / 357 / 830 |
| Shared KV pool, tokens | 1,294,832 | 2,097,288 |

The four-card `flashnext-4card` profile remains the general-purpose choice for generation.

### Qwen3.8-Flash-Next IQR-V4, 512K context

**Runs** on two cards. Profile: `flashnext-2card-512k`

Static YaRN extends the context to 512K with two slots, INT8 KV and MTP. Retrieval
passed at 500K and 520K. There is room for [one full-length session](#context-slots-and-the-kv-cache).

### MiniCPM5-2B IQ8R

`StillDeadcode/minicpm5-2b-iq8r`.

**Qualified** on one card. Profile: `minicpm5-2b-1card`

Use this for a first run with a local file. [Qualification](#qualification-evidence)
covered the text and tool APIs at four slots. Active decode cancellation remains
unverified. Since 0.4.2 the profile allows eight 32K requests. The earlier 0.4.1
comparison reached 1,669 tok/s total at eight and 982 at four. The cache held
eight full contexts and peak VRAM was about 14.8 GiB. All eight golden prompts
matched the four-slot profile on the 0.4.1 package (2026-12-07). Eight slots have
no soak coverage. CPU operation with `-Cpu` disables drafting and remains **Preview**
([issue 10](TROUBLESHOOTING.md#evidence-notes-for-numbered-issues)).

### Inkling 2 Mini IQ4R-V4 + DFlash2

`StillDeadcode/inkling-2-mini-iq4r-v4`, `inkling-2-mini-iq4r-v4.rad`, 14.43 GiB.

**Preview** on one card. Profile: `inkling2-mini-iqr-v4-1card`

Allow at least 2,000 output tokens for a 150-word explanation. Even with reasoning
effort `none`, a 400-token limit can leave the answer blank. On 2026-12-13 reasoning
used about 30 tokens for a short sum and 290–760 for an explanation. Its length
varied with drafting and repeated exactly with `-Draft off` (issue 5).

Radiance 2.3.0 accepts IQR-V4 experts and incoai's DFlash2 drafter. It refuses
`inkling-2-mini-iq8r.rad` and `inkling2-mini-i8-vl-dspark.rad` by name.
The profile uses 128K × 4, INT8 KV and adaptive drafting up to seven tokens.
Since 0.4.2 a prefix hit restores the draft window (`checkpoint-draft-window: true`).
Checks covered whole and streamed Chat, Responses and Anthropic Messages, typed
and multiple tool calls, round trips, a picture and malformed requests. No soak.

The 0.4.2 comparison found 137.6 tok/s at one request with prompt copies
(`draft-hybrid: on`), 3.4% below 0.4.1. Turning copies off restored 142.5.
On 2026-12-11 the speed card recorded 142.5 at one, 355.4 total at four and
520.0 at eight on a copy with `max-num-seqs: 8`.

Not run on 2 cards.

### Qwen3.8-27B IQ8R-V4

**Soak-clean** on one card. Profile: `qwen27-iq8r-1card`

**Soak-clean** on two cards. Profile: `qwen27-iq8r-2card`

Both use DFlash2 with `StillDeadcode/qwen3.8-27b-iqr-v4`,
`qwen3.8-27b-iq8r-v4.rad` (27.58 GiB). Choose two cards for 32K × 4.
One card allows 16K × 4. Its 26.67 GiB of weights left about 3 GiB for
55,616 tokens of INT8 KV, or 3.4 full contexts. Four cards remain untested.

### EmbeddingGemma 2 bf16

`google/embeddinggemma-2`, converted with `rad-convert`, 1.40 GiB.

**Qualified** on one card. Profile: `embeddinggemma2-1card`

Send text, pictures, video or audio to `/v1/embeddings`. The limits are 8,192 tokens
per input and 64 sequences. On 17 vectors the minimum cosine similarity between
CPU and GPU results was 0.999866. Expect small numerical differences.

### Qwen3-ASR 1.7B bf16

`Qwen/Qwen3-ASR-1.7B-hf` as it ships, 4.09 GB.

**Qualified** on one card. Profile: `qwen3-asr-1card`

Use `/v1/audio/transcriptions` for uploads or `/v1/realtime` for streaming.
Checks covered five formats and four response forms. Audio over 30 seconds splits
at pauses. The profile allows 16 sequences.

### Nemotron 3.5 Rerank 8B BF16

`nvidia/Nemotron-3.5-Rerank-8B-BF16` @ f88f8d91 as it ships, 16.78 GB.

**Qualified** on one card. Profile: `nemotron-rerank-1card`

`-Fetch` downloads the whole checkpoint folder. Serve it directly at `/rerank`
or `/v1/rerank`. Text and picture documents allow 32,768 tokens per pair.

### SDXL base 1.0 bf16

`stabilityai/stable-diffusion-xl-base-1.0`, the single-file checkpoint converted with `rad-convert`, 6.39 GiB.

**Qualified** on one card. Profile: `sdxl-1card`

Use `/v1/images/generations`. Repeating the seed reproduced the image byte for byte.
`/v1/images/edits` returns HTTP 501.

### Ideogram 4.6 Dev IQ8R-V4

Adam Zhang (`dad-vibes`) calibrated the IQ8R-V4 denoiser projections. The Radiance 2.9
container preserves all 136 calibrated code and scale pairs and includes the reference-image
projection and VAE encoder from Ideogram, Inc.'s source checkpoint.

**Qualified** on 1 R9700 for generation and single-reference editing. Profile: `ideogram-46-dev-iq8r-v4-1card`

The Windows checks used 1024 × 1024 text-to-image via `/v1/images/generations` and a
512 × 512 single-reference edit via `/v1/images/edits`. The profile allows one image per
request, up to 1,048,576 output pixels and one reference image.

The profile fetches `ideogram-4.6-dev-iq8r-v4-radiance-2.9.rad` (23.61 GiB,
25,348,116,480 bytes) from the public Hugging Face repository at revision
`5c5cf6a783a116b7b74f184b01c2113699e29f17`. The file's SHA-256 is
`e0ec5c774286a0f48921e0fc611666b17bfb59c8d67ce1017a9a5f2f6a085916`.
[Pinned Hugging Face revision](https://huggingface.co/dad-vibes/Ideogram-4.6-dev-IQ8R-V4-Radiance/tree/5c5cf6a783a116b7b74f184b01c2113699e29f17)

From the Brilliance folder, fetch and start the profile with the PCI bus number of your R9700.

```powershell
& ".\Brilliance Server.cmd" ideogram-46-dev-iq8r-v4-1card -Fetch -Bus 3
```

If you already have the Radiance 2.9 file, pass its full path with `-Model`.

```powershell
& ".\Brilliance Server.cmd" ideogram-46-dev-iq8r-v4-1card -Model 'C:\models\ideogram-4.6-dev-iq8r-v4-radiance-2.9.rad' -Bus 3
```

In Desktop, choose **Models → Open .rad…** for a local copy, then select the
`ideogram-46-dev-iq8r-v4-1card` preset. Where **Verified models** offers a
download, review the source and destination before confirming. See “Load a model”
in Full's `DASHBOARD.md`.

The earlier Radiance 2.8 container uses the matching experimental plugin and HIP kernels.
The Ideogram Non-Commercial Model Agreement and Acceptable Use Policy apply to both containers.
[Model terms and modification notice](TERMS-OF-USE.md#ideogram-46-dev-pictures)

### LTX-2.5 distilled IQ8R

`StillDeadcode/radiance-ltx-2.5-distilled-iq8r`, `ltx-2.5-distilled-iq8r.rad`, 36.86 GiB, gated, LTX-2.x Community License.

**Qualified** on one card. Profile: `ltx-2.5-1card`

Use `/v1/videos` for standalone text or image-reference jobs. [Qualification](#qualification-evidence)
included cancellation during generation with Windows Media Foundation H.264 (`h264_mf`).
AMD AMF encoding remains unqualified. The DiT and activation arena fill the GPU, so the
Gemma text encoder (14.00 GiB) and embedding (1.88 GiB) use pinned host RAM. If a custom
profile omits `vision-tower-placement: ram`, the engine moves the encoder and logs the decision.

### Gemma 4 31B a4

`keptn/gemma4-31b-a4`, `gemma4-31b-a4.rad`, 19.95 GiB.

**Qualified** on one card. Profile: `gemma4-31b-1card`

Use a local copy. The archived source is unavailable through `-Fetch`. The profile uses
32K × 2, BF16 KV and MTP. Thinking defaults to off and can be enabled per request.
Checks covered whole and streamed Chat, Responses and Anthropic Messages, tools,
pictures and video. Audio returns HTTP 501. Speed remains unmeasured.

Not run on 2 or 4 cards.

### Gemma 4 12B i8g

`keptn/gemma4-12b-i8g`, `gemma4-12b-i8g.rad`, 13.79 GiB.

**Qualified** on one card. Profile: `gemma4-12b-1card`

Use a local copy. The archived source is unavailable through `-Fetch`. The profile uses
32K × 4, BF16 KV and MTP. Thinking defaults to off and can be enabled per request.
Checks covered whole and streamed Chat, Responses and Anthropic Messages, tools,
pictures, audio and video. Speed remains unmeasured.

### Qwen-Image 2.1 IQ8R

`StillDeadcode/radiance-qwen-image-2.1-iq8r`, `qwen-image-2.1-iq8r.rad`, 16.13 GiB, Qwen's research licence, non-commercial.

**Qualified** for generation on one card. Profile: `qwen-image-1card`

`/v1/images/generations` returns PNG, JPEG or WebP. Size ranges from 512×512 to
the default 2048×2048 and rounds down to the model's grid. Repeating a seed
reproduced the same bytes. `n` uses consecutive seeds starting at the supplied value.
`response_format: url` returns HTTP 400. For noisy results from `/v1/images/edits`,
[try a different seed](TROUBLESHOOTING.md#evidence-notes-for-numbered-issues) (issue 13).

Not run on 2 cards.

### Qwen-Image-Edit-2511 bf16

Tested on two and four Radeon AI PRO R9700 cards with the same 52.58 GiB container. We converted
`Qwen/Qwen-Image-Edit-2511` on the CPU with a one-line recipe, `vae.* cast dtype=bf16`, to store
the VAE convolution taps. No profile ships for this model.

On each layout, `/v1/images/edits` returned 512 × 512 PNGs for one and two reference images.
Repeating the single-image request with seed 42 reproduced the same PNG on that layout.
Across layouts the images differed slightly. The mean absolute difference per RGB channel
was 4.03 out of 255 for the one-image edit and 1.92 for the two-image edit. Both runs unloaded
cleanly.
We used 28 steps, `true_cfg_scale: 4`, `max-model-len: 8192`,
`max-num-seqs: 2` for the two guidance branches, `image-gen-max-pixels: 1048576` and
`image-gen-max-refs: 2`.

These measurements predate shared encoder weights. On two cards, automatic placement
pinned the embedding and encoder towers in host RAM
(16.95 GiB pinned in total). Forcing both into VRAM failed at planning with 33.84 GiB of
static weights per card. With `gpu-headroom-mib: 2304` on four cards, the towers fit in VRAM
and the process pinned 4.09 GiB.
We did not run a one-card edit or a quantised Edit Plus container.

### Qwen3.6-35B-A3B IQ8R

`StillDeadcode/qwen3.6-35b-a3b-iq8r`, `qwen3.6-35b-a3b-iq8r.rad`, 35.04 GiB.

**Qualified** on two cards. Profile: `qwen36-35b-2card`

Allow room for reasoning in the output budget. For a single mandatory tool call,
pair `tool_choice: "required"` with `parallel_tool_calls: false` to avoid repeats.
The profile uses 32K × 4, INT8 KV and MTP with all experts on the cards. Checks
covered whole and streamed Chat, Responses and Anthropic Messages, tools, pictures
and video. Audio returns HTTP 501. See [single-request speed](#recommended-quant-one-per-model-family).

Not run on 4 cards.

### Nemotron 3.5 Bolt

**Preview** on one card. Profiles: `nemotron-bolt-e4b-i8g-1card`, `nemotron-bolt-e4b-i8g-1card-fixed`, `nemotron-bolt-e4b-a4-1card`

Both E4B variants use bf16 KV. I8G verifies an adaptive prefix of seven drafts. The fixed control and A4 verify the full block.
`nemotron-bolt-e4b-i8g-1card` backs eight full 65,536-token sessions with 524,304 KV tokens.
`nemotron-bolt-e4b-a4-1card` backs four with 262,160 KV tokens. Peak VRAM on an R9700 was
24.85 GiB for I8G and 14.38 GiB for A4. The Windows checks covered fixed greedy replies, a tool
round trip, pictures, video and audio. The publisher's mean KL against BF16 was 0.00275 for I8G
and 0.0537 for A4. The E4B I8G source was unavailable to anonymous readers.

**Preview** on two cards. Profiles: `nemotron-bolt-74b-2card`, `nemotron-bolt-74b-2card-fixed`

The 74B-A9B W4A8 profile uses adaptive LiLiCorr verification with a seven-token ceiling and bf16 KV. The fixed control verifies the full block. The 163,840-token pool
backs four full 40,960-token sessions. Peak VRAM
was 30.88 GiB per card on two R9700s in PCIe x8 slots. At 65,536 tokens the two- and
three-session layouts backed all slots and reached 196.8 and 232.4 tok/s total in the 128-token
screen. The recommended four-session layout reached 290.8 in the same screen, 25.1% above the
three-session layout. Windows checks covered fixed greedy replies, a tool round trip, pictures
and video.

Thinking is off by default. To enable it on a request, send
`"chat_template_kwargs": {"enable_thinking": true}`. The completion token budget includes
reasoning. Leave room for the final answer when thinking is enabled.

### Nemotron Cascade 3 30B

NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B, a 52-layer hybrid of Mamba-2, attention and mixture-of-experts layers, under the OpenMDW License Agreement 1.1. Text and tools, no drafter.

**Preview** on one card. Profiles: `nemotron-cascade-3-30b-iq6r-1card`, `nemotron-cascade-3-30b-iq4r-1card`

- **`nemotron-cascade-3-30b-iq6r-1card`** (recommended for one card) serves [kr4ckhe4d's IQ6R](https://huggingface.co/kr4ckhe4d/Nemotron-Labs-Cascade-3-30B-A3B-Radiance-IQ6R), `cascade3-iq6r.rad`, 24.39 GiB, with the built-in `nemotronh` architecture. It uses 6-bit experts, INT8 linears and BF16 KV. The file was calibrated on chats from HuggingFaceH4/no_robots (CC-BY-NC-4.0), as [its model card](https://huggingface.co/kr4ckhe4d/Nemotron-Labs-Cascade-3-30B-A3B-Radiance-IQ6R) says. The weights take 23.37 GiB of VRAM and the KV cache 6.18 GiB for 1,048,704 tokens, four full 262,144-token sessions. Peak VRAM was 30.52 GiB, and the process pinned 6.55 GiB of host memory.
- **`nemotron-cascade-3-30b-iq4r-1card`** serves [freqmodn's IQ4R-V4](https://huggingface.co/freqmodn/Cascade-3-30B-A3B-rad-iq4r-v4), `nmcasc-iq4r-v4.rad`, 18.68 GiB, with freqmodn's `nemotronnano` plugin, which runs on one card only. It uses 4-bit experts, BF16 elsewhere and INT8 KV. The weights take 17.65 GiB of VRAM and the KV cache 3.23 GiB for 1,048,832 tokens, four full 262,144-token sessions. Peak VRAM was 21.74 GiB, and the process pinned 6.55 GiB of host memory.

On 2026-12-20, both profiles loaded in under 11 s on one R9700 (−20% power,
−20 mV, 2518 MHz VRAM). Checks passed for whole and streamed Chat Completions,
Responses and Messages, thinking, typed tool calls, a tool round trip, four
simultaneous requests and a clean stop.

| Earlier speed card, same tuning | One stream, tok/s | Two total | Four total |
|---|---:|---:|---:|
| IQ6R | 135.5 | 208.6 | 322.4 |
| IQ4R-V4 | 109.1 | 183.0 | 305.0 |

The IQ6R file also loaded and passed the same checks on two and on four R9700s, with copies of its profile that change only `tp`. No multi-card profile is shipped, and no multi-card speed was measured. Long prompts and soaks remain untested. The model has no picture input.

Thinking is off by default. To enable it on a request, send
`"chat_template_kwargs": {"enable_thinking": true}`. The completion token budget includes
the reasoning. The template has no reasoning levels.

### Relic-Y2K-20B-Chat

**Preview** on 1 card with 32 GiB VRAM. Profile: `relic-y2k-20b-iq8r-v4-1card`

Select **Relic-Y2K-20B-Chat** in Desktop or run this command in the package
folder to download the [19.80 GiB IQ8R-V4 conversion](https://huggingface.co/dad-vibes/ChatY2K-IQ8R-V4-Radiance/tree/bfd2e2d36329f412dee3700325c81f053902ef8d) and start the server.

```powershell
& ".\Brilliance Server.cmd" relic-y2k-20b-iq8r-v4-1card -Fetch
```

Already have `relic-y2k-20b-chat-iq8r-v4.rad`? Select it in Desktop or replace
`-Fetch` with `-Model 'C:\models\relic-y2k-20b-chat-iq8r-v4.rad'`.
This conversion of the [General Reasoning checkpoint](https://huggingface.co/GeneralReasoning/Relic-Y2K-20B-Chat/tree/cbaa70b4916569483293b65ea74b383b87b7364f)
uses the `relicy2k` plugin, BF16 KV cache and no drafter. The repository was
`dad-vibes/Relic-Y2K-20B-Chat-IQ8R-V4-rad` before. A copy fetched under that name is found and used where it is,
with no new download.

Reasoning counts toward the reply limit. Start with `max_tokens` of 2,048
for longer answers. A 331-word story took 1,914 tokens, including 1,467 for
reasoning. All three 256-token story prompts used the entire allowance for reasoning. The 30.0 tok/s figure measures decoding, including reasoning,
on one R9700 at −20% board power, −20 mV and 2518 MHz. The local test file
and the published file have identical weights and differ in conversion metadata.

Use one GPU. Each down projection has 175 quantization groups, so an equal
two-card split would divide a group. The plugin uses 40 sliding layers and
10 global layers. A one-card R9700 check recalled a codeword across the
1,024-token sliding window in a 1,392-token prompt. Full-context generation
and tool calls remain unverified.

### NemoSand Nano H385 Q8_0

**Preview** on two or four 32 GiB RDNA4 cards. Profiles: `nemosand-nano-2card`, `nemosand-nano-2card-long`, `nemosand-nano-2card-no-draft`, `nemosand-nano-4card`, `nemosand-nano-4card-no-draft`

Download the 25 parts from [dad-vibes on Hugging Face](https://huggingface.co/dad-vibes/NemoSand-Nano-KTQ_H385-Q8_0-Radiance).
Follow the model card to verify and join them. Allow space for the parts and the
245.65 GiB assembled file. Select that file in Models or use the server command
below, replacing the path. Never point a profile at an individual part.

```powershell
& ".\Brilliance Server.cmd" nemosand-nano-2card -Model "D:\models\NemoSand-Nano-KTQ_H385-Q8_0-Radiance.rad"
```

The joined file has 263,769,780,560 bytes. SHA-256
`4aaa3a0face14fc710a5811d09198007b748df032f70adfe1a2ff3e42b39e896`.
The plugin reads Q8_0 rows from the mapped table. Keep it on fast local
storage. The 8 GiB host pool is separate from the mapped file and its cache.
Use one process, exact transfers and BF16 KV. In `nemosand-nano-2card` up to eight text
requests share a 512-token batch limit with 4,096 tokens per slot and no prefix cache.
`nemosand-nano-2card-no-draft` is the same without drafting. Vision and tools are unqualified.

For long prompts and multi-turn chats use `nemosand-nano-2card-long` with two slots of 131,072
tokens with the prefix cache on. It was checked with one prompt of 128,606 tokens and with two
76,300-token prompts at once, using 26.94 GiB on each card at most. Later turns of those chats
reused the cached part of the prompt. Recall was checked with one planted code per prompt.
Quality on long prompts was not evaluated.
Releases up to 2026.12.22 refuse more than 32,768 tokens per slot and any prefix cache.

`nemosand-nano-4card` and `nemosand-nano-4card-no-draft` keep the two-card settings on four cards. The
backbone file carries no four-card draft shortlist, so four cards draft without the shortlist
rerank that two cards use. The check prompts got the same final answers on two and four cards. Reasoning
text can differ between them at near-ties, as it does for the stock model. Peak VRAM was 13.0 GiB on three
cards and 13.8 GiB on the fourth with MTP3. No speed was measured on four cards.
Releases up to 2026.12.22 refuse this file on four cards.

BetterBench 26.12.2.2 measured 211.6 and 564.6 aggregate tokens/s at concurrency
1 and 8 with MTP3, versus 132.6 and 480.0 without drafting. Native Nano H385 G128
reached 222.6 and 606.5 with MTP3. Each setting used 48 greedy requests at each
level, seed 608, no nonce, on two R9700s at 240 W (-20%), -20 mV and 2518 MHz
while an upload ran. These are measurements of a development build on Radiance 2.11.0. No quality advantage is established.
The model terms at `/terms/licenses/nemosand` include Mistral 5 Ecosystem, DeepSeek MIT
and RNA4219's MITNC-1.0. The package includes `share/doc/radiance/third_party/NemoSand.LICENSE`.

### NemoChonk Nano 95B-A7B Preview

`nemochonk-nano-iq8r.rad`, 55.15 GiB, from [`1337Hero/nemochonk-nano-native-radiance`](https://huggingface.co/1337Hero/nemochonk-nano-native-radiance/tree/a917529abc0e5ae385d600b3dcab8bd0980ad584).

**Preview** on 2 cards with one 32,768-token session. Profile: `nemochonk-nano-2card`

The Windows plugin uses the native three-position draft head. The recommended
setting drafts 2 tokens per step. The 55.15 GiB file measured 140.8 tok/s on Radiance 2.11.0.
The earlier 56.11 GiB file measured 101.7 tok/s for one
stream on two R9700s at −20% board power, −20 mV and 2518 MHz. The run used three
greedy story requests with 256 output tokens each, including reasoning. The
short checks covered exact answers, streaming, recall and a complete story.
The current profile keeps Pixtral in RAM and reached 138.4 tok/s on two R9700s
(−25% power, −25 mV, −400 MHz core, 2518 MHz VRAM).
[Both encoder placements](../docs/NEMOCHONK.md#pictures-on-nano) passed image and text checks.
Full-context inference and long-run stability remain unverified.

An IQ8R Nano file, including one you convert with Full's IQ8R recipes, runs on
one or two cards only. Four cards refuse its `gdp_out` split. Convert natively for four cards.
In Full, pass `--max-spec 2` to `rad-convert` to keep the MTP draft head that drafting profiles need.
`bin\tekken-to-hf.cmd` makes the `tokenizer.json` a Mistral release lacks. See
[Converting a Nano release yourself](../docs/NEMOCHONK.md#converting-a-nano-release-yourself).

For the current two-card recommendation, use [Nano M382](../docs/NEMOCHONK.md#nano-ktq-v1-next-m382).
In the earlier speed card, `nemochonk-nano-ktq-2card-mtp`
reached 196.0 tok/s with the encoder in RAM at the same tuning. H385 and IQ8R
use different quantizations, so their answers may differ.

For the pruned Flash file with pictures, use [the four-card mesh profile](../docs/NEMOCHONK.md#pruned-flash-422b-with-pictures).
`nemochonk-nano-ktq-2card`
loads the 50.93 GiB H385 hybrid on two cards. `nemochonk-flash-4card` uses
four cards and reads some experts from the 229.75 GiB file on demand.
Both use 32 GiB RDNA4 cards. Append `-mtp` to either profile name for
drafting with the same file. H385 adapts up to four tokens and Flash uses two. The base profiles disable drafting.
See `docs/NEMOCHONK.md` for the files and memory settings.

### Ling 3.0 Flash Sante

`ling-3.0-flash-sante-w4a8.rad`, 64.10 GiB, from `keptn/ling-3.0-flash-sante-w4a8` at `6bd26bf59df74389c47b48657397e662d76006e9` (local copy).

**Preview** on 2 cards with one full 65,536-token session. Profiles: `ling-sante-w4a8-2card`, `ling-sante-w4a8-2card-depth2`

Experts outside VRAM use a 16 GiB pinned pool. Peak VRAM was 29.53 GiB per card. Decode reached
120.0 tok/s. Cold prefill reached 5,002 tok/s at 2K and 4,108 at 8K.

**Preview** on 4 cards with eight full 65,536-token sessions. Profiles: `ling-sante-w4a8-4card`

All routed experts stay in VRAM. Depth two beat depth three on all three 5,000-token
prompts. Median decode rose from 160.77 to 167.14 tok/s, with identical output on each pair.
The fourth card peaked at 21.78 GiB. The earlier eight-request results used depth three.

`ling-3.0-flash-sante-exl3-v3-m300.rad`, 47.70 GiB, from `keptn/ling-3.0-flash-sante-exl3` at `c9dea325a01067f48c0dfb976fccee93a09f2fb2` (local copy).

**Preview** on 2 cards with four full 98,304-token sessions. Profiles: `ling-sante-exl3-m300-2card`, `ling-sante-exl3-m300-2card-depth2`

All routed experts are resident in VRAM. Peak VRAM was 29.02 GiB per card. Decode reached
185.8 tok/s for one request and 418.6 tok/s total at four (the 2026-12-13 speed card, radiance-ktq 2.9.0). Cold prefill reached 5,425 tok/s at 2K
and 4,308 at 8K.

**Preview** on 4 cards with eight full 65,536-token sessions. Profiles: `ling-sante-exl3-m300-4card`

All routed experts are resident in VRAM. The reduced-memory variant peaked at 18.05 GiB on the fourth
card. Decode reached 125.8 tok/s for one request and 543.4 tok/s total at eight. Cold prefill reached
4,909 tok/s at 2K and 4,336 at 8K.

Both formats use native MTP, BF16 KV and exact host collectives. The two-card profiles and four-card W4A8 use depth two. Four-card EXL3 uses depth three.
On two cards each passed eight golden prompts twice with identical repeats, including the Berlin
weather tool call. With thinking enabled, W4A8 returned 1267 in the visible answer on the arithmetic
prompt. EXL3 reached 1267 in its reasoning and spent the 256-token budget there. The publisher's
quantization quality figures use different reference corpora. Four-card text generation was measured
with the reduced-memory variants. Long-run qualification is pending.

### Ornith 1.5

**Preview** on one card, IQ8R with fixed MTP depth 3. Profile: `ornith-1.5-9b-1card`

**Preview** on one card, IQ8R trunk with four-bit routed experts and MTP depth two by default. The depth-three control retains the previous setting. Profiles: `ornith-1.5-35b-1card`, `ornith-1.5-35b-1card-depth3`

**Preview** on four cards, IQ8R trunk with four-bit routed experts and an embedded DFlash2 head at fixed depth 7. Profiles: `ornith-1.5-122b-4card`

The three profiles use an int8 KV cache. On the test system, the cache backed eight full-length
sessions at 131,072, 98,304 and 229,376 tokens respectively. Peak VRAM was 28.83 GiB on the 9B,
29.01 GiB on the 35B-A3B, and 28.91–28.93 GiB per card on the 122B with extra VRAM reserved. The 122B retains
a 2 GiB reserve on the fourth visible card in that variant. It uses tensor parallelism across all
four cards. Its drafter is in the model file.

All three sizes handled chat, tools, pictures and short videos. They identified the order of colors
in two clips played in opposite order. All three use the model's sampling defaults for ordinary requests. To turn off
thinking for a request, send `"chat_template_kwargs": {"enable_thinking": false}`.

### Qwen4-35B-A3B IQ4R-V4 + DFlash2

Use davetha's `qwen4-35b-a3b-iq4r-v4-df2.rad` (39.85 GiB) from
`davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2`. It includes RadixArk's DFlash2 drafter.

**Preview** on one card. Profiles: `qwen4-35b-1card-df2`, `qwen4-35b-1card-df2-fixed`

Choose the adaptive profile for general use or the fixed seven-token window for
repeatable greedy text. Both allow four 200K requests with INT8 KV, a 2 GiB prefix
cache, prompt copies (`draft-hybrid: on`) and 32 checkpoints that retain the draft
window. For 16 GB use [the capped profile](#16-gb-cards-rx-9070-series-rx-9060-xt-16-gb).

**Preview** on one card. Profile: `qwen4-35b-1card-df2-hc-cascade`

[HC-Cascade](../docs/HC-CASCADE.md) adds an expert hop during reasoning. Prefill
and the final answer follow the standard graph.

**Preview** on two cards. Profiles: `qwen4-35b-2card-df2`, `qwen4-35b-2card-df2-fixed`, `qwen4-35b-2card-df2-fixed-ctl`, `qwen4-35b-2card-df2-fixed-q4p`

These allow eight 200K requests. Start with adaptive verification. Use `-fixed` for
a seven-token window. Compare native kernels with RadianceQwen4 using `-fixed-ctl`
and `-fixed-q4p`. The plugin profile needs a separate server. For four cards use the
[2xTP2 pipeline](#qwen4-35b-a3b-iq4r-v4--dflash2-as-a-2xtp2-pipeline) available since 2026.12.13.

#### Qwen4 startup and the first reply

Leave `ngram-placement: disk` in place. Four profiles set `ngram-warm: true`.
The two one-card entries also carry the setting in Sandbox.

| Profile | Slots | Startup behavior |
|---|---:|---|
| `qwen4-35b-1card-df2` | 4 | Native kernels and table warm-up |
| `qwen4-35b-1card-16g` | 2 | Same warm-up with a 14 GiB GPU budget and 65,536-token limit |
| `qwen4-35b-2card-df2` and `qwen4-35b-2card-df2-fixed` | 8 | Same warm-up. An earlier read took 7.7 s on storage with slow uncached reads. |

Before listening, the engine reads the 19.07 GiB lookup table into reclaimable Windows
file cache. Available RAM must cover the table plus the larger of 6 GiB and configured
host headroom. Look for `--ngram-warm` in the startup log. If the engine skips the read,
first replies can pause for disk access. Windows can evict those pages later.
For a short session with a cached file, set `ngram-warm: false` in a copy to skip the read.
The one-card `-fixed` profile leaves warm-up off.

In the December 29 comparison the first explicit warm-up increased time to listen
from 10.2 to 15.3 s on the standard profile and from 10.5 to 12.9 s with the cap.
Total prefetch time across each load fell from 3,169 to 54 ms and from 1,954 to 33 ms
respectively. File cache was left intact between runs. The [speed card](PERFORMANCE.md#speed-card-measurements)
uses warmed native kernels for both builds. A warm start does not guarantee the same
throughput after cache eviction.

#### Earlier Qwen4 checks

- On Radiance 2.13 the one-card default selected RadianceQwen4 and handled four
  simultaneous requests. Two cards used native kernels for eight. Both identified
  two pictures, followed reversed color sequences in two videos and called tools.
- With the table cached, one request on the second pass reached 195.7 tok/s on one
  R9700 and 274.3 on two (−25% power, −25 mV, −400 MHz core, 2518 MHz VRAM).
  Pinning the table on two cards reached 265.0 and added 8.3 s to startup.
- Earlier one-card checks peaked at about 28.7 GiB. Greedy text and log-probabilities
  matched bit for bit across two cards tested separately and across file and pinned
  RAM placement. Radiance 2.6 accepted about 42–47% of drafts with the adaptive window
  and about 30% at fixed depth seven. The adaptive window follows measured step cost,
  so greedy text can vary. The fixed window repeated JSON-schema, tool and text
  replies token for token over two passes on each of two fresh servers.
- Prompt copies became standard on the one-card fixed profile in 0.4.2. All eight
  greedy answers matched the previous profile on the 0.4.1 package (2026-12-07).

### Qwen4-35B-A3B IQ4R-V4 with MTP

`davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4`, `qwen4-35b-a3b-iq4r-v4.rad`, 39.80 GiB, the same base weights as the DFlash2 container.

**Preview** on one card. Profile: `qwen4-35b-1card-mtp`

The one-card layout uses MTP depth two. Earlier checks accepted about 64% of drafts
and peaked at about 29.4 GiB. Prompt copies (`draft-hybrid: on`) became standard in
0.4.2. On 2026-12-07, six of eight golden prompts matched the 0.4.1 profile token for
token on its package. One diverged at token 248 of 256 at an adaptive near-tie.
Both answers to that prompt were correct.

Not run on 2 or 4 cards.

### Qwen4-35B-A3B IQ8R

`davetha/Qwen4-35B-A3B-Radiance-IQ8R`, `qwen4-35b-a3b-iq8r.rad`, 54.52 GiB.

**Preview** on two cards. Profile: `qwen4-35b-iq8r-2card`

Use 200K × 8, INT8 KV and MTP 3. The profile added 32 checkpoints on 2026-12-05
(the publisher's README specifies zero) and prompt copies (`draft-hybrid: on`)
in 0.4.2. All eight greedy checks matched the older profile on the 0.4.1 package
on 2026-12-07. The run used about 29.1 GiB per card.

Not run on 4 cards.

### Qwen4-35B-A3B IQ8R + DFlash2

`StillDeadcode/qwen4-35b-a3b-iq8r-rtn`, `qwen4-35b-a3b-iq8r-df2.rad`, 54.20 GiB.

**Preview** on two cards. Profile: `qwen4-35b-iq8r-df2-2card`

This layout allows 200K × 8 with INT8 KV, 32 checkpoints and adaptive DFlash2.
Earlier runs used about 28.3 GiB per card. With drafting disabled, greedy output
matched davetha's IQ8R bit for bit.

Prompt copies (`draft-hybrid: on`) became standard in 0.4.2. Seven of eight golden
prompts matched the 0.4.1 profile on its package on 2026-12-07. One summary diverged
at token six on a near-tie. Both were correct. The 0.4.2 run reached 755 tok/s total
at eight requests, 4.7% below 0.4.1. Disabling copies did not restore throughput.
The four-card pipeline used this file through 0.4.6. Since 2026.12.13 it uses
davetha's IQ4R-V4 + DFlash2.

### Qwen4-35B-A3B IQ4R-V4 + DFlash2 as a 2xTP2 pipeline

Use this layout for long prompts and concurrent requests. Hugypufy's Apache-2.0
pp2xtp2 design runs two processes with one copy of the weights. The first GPU
pair handles layers 0–19. The second runs layers 20–39, the head and DFlash2.
The Windows proxy sends each request to both stages and returns the second reply.

The profile uses davetha's 39.85 GiB IQ4R-V4 file with RadixArk's DFlash2,
the same file as `qwen4-35b-1card-df2`. Through 0.4.6 it used StillDeadcode's
54.20 GiB IQ8R + DFlash2. Both drafters tap layers 19–35, so the cut remains at layer 20.

**Preview** on four cards with 16 slots of 140,000 tokens, INT8 KV and fixed-depth DFlash2.

From the package, replace the bus lists and path. Put the second stage on the
fastest-linked pair. The bundled Python proxy defaults to loopback unless you set `-Listen`.

```powershell
.\runtime\python\python.exe -I -B engine\manage.py pipeline -Profile qwen4-35b-pp2tp2 -First '6,32' -Last '3,9' -Model 'C:\models\qwen4-35b-a3b-iq4r-v4-df2.rad'
.\runtime\python\python.exe -I -B engine\manage.py pipeline -Stop
```

On 2026-12-13 both stages started with the profile's own path, answered with
drafting on and stopped cleanly. An earlier `-Model` run that day returned two
identical greedy answers and split four concurrent requests. Memory per card
was about 13.7 GiB for IQ4R-V4 and 17.6 GiB for IQ8R. In 0.4.2, IQ8R matched
`qwen4-35b-iq8r-df2-2card` on all 18 golden requests at matching settings,
including tokens, logprobs, text and tool calls. IQ4R-V4 still needs that comparison.

**Historical comparison with IQ8R.** For long prompts or many users, the earlier
pipeline gained throughput. These 0.4.2 results used StillDeadcode's IQ8R file
on R9700s at −20% power and −50 mV. The current IQ4R-V4 pipeline has no matching
measurements. Rates are tokens per second.

| Measure | Two-stage pipeline (4 cards) | Two-card stock (`qwen4-35b-iq8r-df2-2card`, same settings) |
|---|---|---|
| Prompt, 8K / 32K / 128K tokens | 13,199 / 15,201 / 15,293 | 9,941 / 10,603 / 10,262 |
| First token of a 128K prompt | 8.6 s | 12.8 s |
| Generation, 1 / 4 / 16 streams (total) | 168.7 / 536 / 1,155 | 189.4 / 468 / 911 |

Prefer two cards for a single chat. Each pipeline step crosses between stages twice,
and one IQ8R stream ran about 11% slower. On the same prompts, one card with davetha's
IQ4R-V4 (`qwen4-35b-1card-df2`) measured 9,038 / 8,950 / 8,680 for prefill and
188 / 454 / 975 for decode at 1 / 4 / 16 streams.

**Pipeline limits**

- A disconnected request keeps running up to its `max_tokens` limit.
- Start and stop both stages together. A single stage is refused.
- It runs with neither one process a card nor `--chunk-slices`.
- A stage still running 45 s after it stopped serving saves its stacks and stays for the operator (`BRILLIANCE_PIPE_LAST_RESORT`, off).

### Qwen4-35B-A3B IQ4R-v4, rkcth's

`rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4`, `qwen4-35b-a3b-iq4r-v4.rad`, 40.50 GiB.

**Preview** on 2 cards with 200K x 12, int8 KV, MTP 3 with prompt copies (`draft-hybrid: on`), 32 checkpoint slots (the container's README has none), about 21.7 GiB a card at eight requests. Compared with the 0.4.1 profile, greedy text matched, but prompt copies can change log-probabilities slightly because verification rounds differently with a different row count. The KV cache held twelve full-length (200K) sessions on the test machine. Profile: `qwen4-35b-iq4r-2card`

Not run on 4 cards.

### Qwen4-35B-A3B KTQ-v1 m464, keptn's

`keptn/qwen4-35b-a3b-ktq` revision f23af8e6, `qwen4-35b-a3b-ktq-v1-m464-dflash2.rad`, 41.65 GiB with 4.64-bpw EXL3-V3 trellis routed experts, a rotated int8 trunk, an int8 DFlash2 drafter, Apache-2.0. Served by the `qwen4_ktq` architecture and the ktqi kernels (keptn42's radiance-ktq), new in 0.4.2.

**Preview** on one card. The earlier comparison found lower KL and slower throughput. Settings as `qwen4-35b-1card-df2` (200K x 4, int8 KV, 2 GiB prefix cache, 32 checkpoint slots) with keptn's DFlash2 at a fixed depth 7, coupled, traversal verify. It loads in about 11 s and every greedy check answered correctly. The comparison used one R9700 and davetha's IQ4R-V4 with `qwen4-35b-1card-df2`.
- **Accuracy** — KL against davetha's IQ8R, served with a bf16 KV cache, over 28,241 positions of 12 documents, drafting off, both files at int8 KV. Mean 0.0228 against 0.0303, p99 0.271 against 0.356, top-1 agreement 94.03% against 93.46%.
- **Decode** — 26% slower for one request and 25% slower at four. With the recommended profile's own drafting settings it is no faster. The trellis experts cost more a step.
- **Prefill** — 8-9% slower at 8K and 30K tokens.
- **VRAM** — the card peaked at 30.4 GiB. Allow a full 32 GiB card.

Not soaked. The repository's other KTQ files (m325 to m614) were not checked. The recommended Qwen4 profile is unchanged. Profile: `profiles\qwen4-35b-1card-ktq-m464.yaml`

Not run on 2 or 4 cards.

### Qwen4-35B-A3B IQ6R with MTP, gostar77's

The original download was removed, so the IQ6R profile was skipped in 0.4.4 validation. If you
already have the container, use its existing profile with `-Model <path>` to point to your local copy.

The historical file came from `gostar77/qwen4-35b-a3b-iq6r-radiance` revision 48c810d6, `qwen4-35b-a3b-iq6r-mtp.rad`, 67.53 GiB. It used about 6-bit GPTQ trellis routed experts (38 outlier experts kept BF16), a rotated int8 trunk, BF16 hyper-connections and router, the full BF16 n-gram table (38.15 GiB, read from host memory), the vision tower and Qwen's 12-07 MTP weights, Apache-2.0. It was introduced in 0.4.2. The repository's `-df2` file (the same weights with a DFlash2 drafter) was not checked.

**Preview** on 2 cards in 0.4.2. Profile: `qwen4-35b-iq6r-2card-mtp`. The container loaded in about 10 s and every greedy check answered correctly on both layouts. With `num-speculative-tokens: 2` and `draft-window: fixed` greedy text repeated exactly. The profiles' adaptive window can change it between runs. Measured 2026-12-07 on R9700s at 240 W:
- **Accuracy** — KL against davetha's IQ8R, served with a bf16 KV cache, over 28,241 positions of 12 documents, drafting off. Mean 0.0189 at int8 KV and at bf16 KV, against 0.0303 for the recommended IQ4R-V4 file and 0.0228 for KTQ m464. p99 0.219 against 0.356. Top-1 agreement 94.4% against 93.5%.
- **1 card** (`qwen4-35b-iq6r-1card-mtp`) used 40K x 4, int8 KV, MTP up to 4 drafts with the adaptive window, the vision tower pinned in host memory. The card peaked at 29.8 GiB. 32 requests at 8K do not fit. The baseline was `qwen4-35b-1card-df2` on the same card.
  - Decode is 6% slower for one request on code (239-242 tok/s) and 12% slower on stories. At four requests it is 11% slower.
  - Prefill is 4-5% slower.
  - The MTP head accepts more drafts, but each step is longer, because the 6-bit experts are 24 GiB against 16.4.
- **2 cards** (`qwen4-35b-iq6r-2card-mtp`) used 128K x 16, int8 KV, 6,144 batched tokens. Each card peaked at 30.0 GiB. The baseline was `qwen4-35b-1card-df2` on one card.
  - Decode for one request is 26% faster on code (318) and 13% faster on stories.
  - Prefill is 17-23% faster (about 10,000 tok/s at 8K and 32K).
  - In all it reaches 1,364 tok/s at 16 requests and 1,835 at 32 requests of 8K. It uses twice the cards.
- **Drafting settings measured on 1 card** — MTP 2 fixed, MTP 3 fixed, MTP 6 with `draft-depth: adaptive`, coupling off, and prompt copies (`draft-hybrid: on`). None was faster than the profile's setting.
- **N-gram table** — `ngram-placement: ram` locks a 38 GiB copy. It measured about 5% faster at an 8K prefill, with the same decode.

The two-card layout was the 0.4.2 recommendation. At eight simultaneous requests in the earlier
comparison, IQ6R was 28% faster than IQ8R MTP and 16% faster than IQ8R DFlash2 on two cards.
The one-card IQ6R variant is `qwen4-35b-iq6r-1card-mtp`. The checks covered text and
tools on one and two cards. They omitted pictures, soaks and four-card runs.

For the 0.4.4 rebase, Eniga's separate Qwen4-35B-A3B GPTQ IQ8R container passed a native MTP
functional check on two cards with an 8K context and explicit model override.

### Muse Glimmer 30B IQ8R with its DFlash drafter

`StillDeadcode/muse-glimmer-30b-iq8r-dflash`, `muse-glimmer-30b-iq8r-dflash.rad`, 35.66 GiB, Apache 2.0 and Meta's usage policy.

**Preview** on two cards. Profile: `muse-glimmer-30b-2card`

Since 0.4.0 this layout supports picture questions with 32K × 4, INT8 KV and DFlash.
It used about 20.6 GiB per card. Prompt copies (`draft-hybrid: on`) became standard
in 0.4.2. All eight greedy answers matched the 0.4.1 profile on that package on 2026-12-07.

Not run on 4 cards.

### Muse Glimmer 1.5 30B KTQuant v2.3 M595

**Preview** on one or two 32 GiB cards. Profiles: `muse-glimmer-1.5-30b-ktq-1card-m595-v23`, `muse-glimmer-1.5-30b-ktq-2card-m595-v23`.
Both profiles passed two text turns and two image requests on R9700s.
The two-card profile passed in one process and with one worker per card.
An earlier build reported HIP error 719 on an image request. The error
did not recur in the rebuilt bundle, and its cause is unknown.
Both profiles use the
[same v2.3 file](https://huggingface.co/ktquant/muse-glimmer-1.5-30b-ktq/tree/e2166990a64c2cd77a291304dcf4b59078b74210)
with DFlash2. The bundled KTQ plugins read its `cub` output weights.
No separate plugin installation is needed.

The filename is identical to v2.2. Save the new file in a local
`v2.3` subfolder so both profiles find the intended revision. The new
file is 28,646,641,664 bytes. The v2.2 recommendations and measurements
below apply to the earlier file. Apache 2.0 and Meta's Muse Glimmer Usage
Policy apply to both revisions.

### Muse Glimmer 1.5 30B KTQuant v2.2 M595

**Preview** and recommended on one or two 32 GiB cards. Profiles: `muse-glimmer-1.5-30b-ktq-1card-m595`, `muse-glimmer-1.5-30b-ktq-2card-m595`. Both use the [same 26.68 GiB file](https://huggingface.co/ktquant/muse-glimmer-1.5-30b-ktq/tree/a2ace7fe31e40f991c7fb1d3c4606fa56e6c86c4). The filename still says `ktq-v1`. Revision 2.2 uses a padded output head that requires radiance-ktq r0.7.8 or later. The file includes DFlash2 and a BF16 image and video encoder. Apache 2.0 and Meta's Muse Glimmer Usage Policy apply.

On one card the encoder runs in system RAM and the KV cache uses int8. On two cards the encoder stays in VRAM, the cache uses BF16 and the cards exchange data through host memory. Both profiles default to high reasoning effort. Eight slots share the available cache, with a limit of 1,048,576 tokens per request.

**Optional BF16 sliding window.** In Desktop, select **Advanced → BF16
sliding-window KV** on the one-card M595 profile. For a custom INT8 KTQ profile,
add `plugin-options: {museglimmer_ktq: {swa-kv-bf16: true}}` under the model.
Only the main model's sliding layers switch to BF16. Global attention and DFlash2 keep
INT8 KV. The option is off by default. The two-card M595 profile already
uses BF16 throughout. A quality benefit has yet to be established.

With the one-card M595 profile, the 2,048-token sliding window grew from
361 to 712 MiB across all eight slots and shared work space. That uses
about 350 MiB more of the GPU cache budget, or about 46 MB per configured
slot on average. In our test the shared global cache held 1,222,752 tokens
with the option on and 1,279,872 with it off. Available VRAM at startup
also affects that count. The 32 checkpoints grew from 1.89 to 3.10 GiB
of pinned system RAM. Allow an extra 1.21 GiB of available RAM for them.

**Repeated screenshots.** Glimmer can reuse the encoded rows of an unchanged still image even when the prefix cache ends inside that image. Keep the same HTTP connection or use a stable, distinct session ID per conversation. Reuse requires matching request identity, image data and layout. A changed image, a new anonymous connection or an evicted entry can require a fresh encode. Video follows its usual path. The cache can hold up to 256 MiB per engine by default. Set `RADIANCE_DS41_VISION_MIB=0` to disable it. This budget is separate from the prefix cache.

With vision in RAM, Windows reserves a 32 MiB device buffer per card to stage eligible Glimmer matrices during encoding. Use VRAM when the whole tower fits. Thanks to [mat82429](https://github.com/adamczhang/Brilliance/issues/62) for reporting the stalls and comparing both placements.

Both layouts passed Chat Completions, Responses and Messages, including streaming and tool round trips. They also passed reasoning, an image and both video colour orders. Audio input returns HTTP 501 because this file has no audio encoder.

These measurements predate the 32 MiB staging buffer. One-card KV capacity can now be slightly lower. Measured on Radeon AI PRO R9700 cards at −15% board power, −50 mV, −400 MHz core offset and 2700 MHz VRAM. The recommended table uses median decode after 5,000 input tokens. BetterBench 0.6.1 uses a mix of eight categories. Its eight-user figure combines all streams.

| Cards | 5,000-token decode (tok/s) | BetterBench decode (tok/s) | Eight users (tok/s) | Shared KV tokens | Peak VRAM per card |
|---|---:|---:|---:|---:|---:|
| 1 | 71.92 | 95.59 | 235.26 | 1,284,832 | 31.09 GiB |
| 2 | 118.64 | 153.89 | 322.31 | 2,358,128 | 31.01 GiB |

### Muse Glimmer 1.5 30B KTQ-v1 m500 and h650, keptn's

`keptn/muse-glimmer-1.5-30b-ktq` (revision `57cac21`), Apache 2.0 and Meta's usage policy. Use `muse-glimmer-1.5-30b-ktq-v1-m500-tp1.rad` (25.19 GiB) for one card and `muse-glimmer-1.5-30b-ktq-v1-h650-tp2.rad` (30.82 GiB) for two. Keptn's KTQ-v1 (EXL3-V3) conversions of Meta's Muse Glimmer 1.5 30B, each file keeps the BF16 vision and video tower, the DFlash2 assistant and a chat template. They need the bundled radiance-ktq plugins, r0.7.0 or newer (`museglimmer_ktq`, `libr4d_museglimmer`, `ktqi`), which ship in the package. Keptn's card scores h650 at 0.0010 mean KLD against BF16 on wikitext-2 (IQ8R 0.0009) and m500 at 0.0047.

**Preview** on one or two cards. Profiles: `muse-glimmer-1.5-30b-ktq-1card`, `muse-glimmer-1.5-30b-ktq-2card`

For the current recommendation see [M595](#muse-glimmer-15-30b-ktquant-v22-m595).
Both older profiles follow keptn's examples with eight slots up to 1,048,576 tokens,
2,048-token batches and DFlash2. M500 keeps vision in host RAM. H650 keeps it on
the GPUs and exchanges data through host memory (`p2p: off`).

| Earlier check | M500 on one card | H650 on two cards |
|---|---:|---:|
| VRAM peak per card | 31.05 GiB | 30.99 GiB |
| KV per card | 9.76 GiB INT8, about 1.5 full sessions | 13.01 GiB BF16, about 2 full sessions |
| Pinned host RAM | 11.64 GiB including 2.50 GiB embedding, 3.24 GiB vision and checkpoints | 10.23 GiB |
| Ready / drafts accepted on check prompts | 9.3 s / 44% | 10.3 s / 33% |
| Total decode at 1 / 2 / 4 / 8 streams, tok/s | 79.0 / 142.2 / 192.1 / 222.1 | 82.1 / 135.6 / 177.5 / 195.2 |
| Per stream at eight / drafts accepted on stories | 29.1 tok/s / 18% | 26.2 tok/s / 12% |

On 2026-12-19 both passed whole and streamed Chat Completions, Responses and Messages,
typed tool calls and round trips on all three APIs, a picture, both video color orders,
a system role, `high` and `low` thinking, eight concurrent requests and a clean stop.
Audio returned 501. R9700s ran at −20% power, −20 mV and 2518 MHz VRAM on bus 3
or buses 3 and 9. The speed card used default thinking, `ktqi` and `libr4d_museglimmer`.
On the same prompts IQ8R reached 110.3 and 360.2 tok/s at one and eight streams.
U5 reached 72.3 and 300.7, ahead of both KTQ variants above one stream.

#### Glimmer reasoning and tools

Allow a few thousand tokens of `max_tokens` for reasoning. These templates always start
with reasoning. Profiles default to `reasoning-effort: high`. Request `reasoning_effort: low`
for shorter reasoning or `max` for the template default `xhigh`.

- To disable thinking, use `enable_thinking: false` at the top level or inside
  `chat_template_kwargs`, `reasoning_effort: none` or `minimal`, Responses
  `reasoning.effort: none` or Messages `thinking.type: disabled`. These select
  `low` and, without tools, a zero budget. An explicit `thinking_token_budget` wins.
  Version 2026.12.20 selected the highest level instead ([#50](https://github.com/adamczhang/Brilliance/issues/50)).
- With tools, the same switches keep `low` reasoning. Avoid `thinking_token_budget: 0`.
  Closing reasoning immediately starts the user reply and loses the call.

On 2026-12-21, greedy H650 on two R9700s (buses 3 and 9, −20% power, −20 mV,
2518 MHz VRAM) used 11 output tokens for a one-word question with each off setting
and 215 at default. All three tool requests worked, including two parallel calls.
Reasoning took 44–45 tokens versus 91–297 at default. An explicit zero budget
produced plain text on all three. Across three 120-word stories, disabling reasoning
reduced draft acceptance from 39% to 7% and decode from about 195 to 60 tok/s.
Each story still finished sooner. M500, H700 and U5 share these levels and were
outside this check.

#### Other two-card KTQ files

**Preview** on two cards. Profile: `muse-glimmer-1.5-30b-ktq-2card-m555`

M555 and H650 are also available. On two R9700s (core −400 MHz, board power −25%, −25 mV, VRAM 2518 MHz), eight sequential stories averaged 106.8 tok/s on M555 and 98.6 on H650. Median time to the first token was 142 ms and 157 ms respectively. Both passed image, video order, tool and reasoning checks. These are different quantizations. Keep H650 if you prefer its answers. The M555 file is 25.58 GiB. Eight slots share 2,446,656 tokens of cache in the measured setup, with a limit of 1,048,576 per request.

**Preview** on two cards. Profile: `muse-glimmer-1.5-30b-ktq-2card-h700`

**keptn's h700 file** (`muse-glimmer-1.5-30b-ktq-v1-h700-tp2.rad`, 32.28 GiB, revision `bf2c21e`, which keptn calls his most accurate file for two 32 GB cards) uses the same two-card settings as h650. It needs radiance-ktq r0.7.1 or newer (see [Bundled plugins](#bundled-plugins) for the installed version). Checks on two R9700s (2026-12-20, buses 3 and 9, -20% / -20 mV / 2518 MHz, radiance-ktq r0.7.2) covered the release kit's text, tools, thinking, picture and video checks, a system role, thinking at `high`, `low` and `xhigh`, DFlash2 drafting and a clean stop. Peak 30.98 GiB per card, the KV cache filling the profile's budget as with h650. Host-memory exchange between the cards resolves to `libr4d_museglimmer`'s host-mailbox all-reduce kernels. No speed card yet.

Not run on 4 cards.

### Muse Glimmer 1.5 30B IQ8R with its DFlash2 drafter

`Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance`, `Muse-Glimmer-1.5-30B-IQ8R.rad`, 34.04 GiB, Apache 2.0 and Meta's usage policy. A community conversion of Meta's Muse Glimmer 1.5 30B with its DFlash2 assistant and BF16 vision tower in one file. The repository was `Danielkgr/Muse-Glimmer-1.5-30B-Radiance` until 2026-12-20, a copy fetched under that name is found and used where it is, with no new download.

**Preview** on 2 cards with 262,144 tokens x 8, int8 KV, up to 15 drafted tokens, 2,048-token batches, as the conversion was tested. Profile: `muse-glimmer-1.5-30b-2card`. Checks on two R9700s (2026-12-18) covered Chat Completions, Responses and Messages, whole and streamed, typed tool calls and round trips, a picture, a red-then-blue video, thinking, eight requests at once. Peak 26.3 GiB per card, a clean stop. Speed card (2026-12-18, buses 3 and 9, -20% / -20 mV / 2518 MHz, thinking at the profile's default) recorded 110.3 tok/s for one request, 204.0 total at 2, 300.7 at 4 and 360.2 at 8 (52.4 a stream). 18% of drafted tokens accepted on its story prompts.

The model thinks before it answers unless the request sends `chat_template_kwargs: {enable_thinking: false}` and no tools. The profile sets `reasoning-effort: high`, so a request that names no effort thinks at `high`. The template's own default, `xhigh`, is still there for a request that asks for it (`xhigh` or `max`). Give a thinking request a few thousand tokens of `max_tokens`. The file has no Muse 1.5 spatial video pooling, so video is sampled as for Muse Glimmer 30B.

**Optional BF16 sliding window.** In Desktop, select **Advanced → BF16
sliding-window KV**. In YAML, set `swa-kv-bf16: true` under
`plugin-options` → `museglimmer` in this model entry. On two R9700s,
the eight-slot profile used an extra 175 MiB per card for the sliding
layers. The 32 checkpoints used an extra 1.21 GiB of pinned RAM in total.
Both settings restored 4,096 tokens and returned the same answer on a
4,799-token recall test. This verified cache reuse. A quality benefit
has yet to be established.

Tested on two cards. For the recommended one- and two-card profiles, see
[KTQuant M595](#muse-glimmer-15-30b-ktquant-v22-m595).

### Muse Glimmer 1.5 30B QAD IQ4R-V4

**Runs** on one 32 GB card. Profile: `muse-glimmer-1.5-30b-qad-iq4r-1card`.
The full profile name is `muse-glimmer-1-5-30b-qad-iq4r-v4-1x32g-df2`.
The profile configures `muse-glimmer-1.5` for one 32,768-token session with
int8 KV, seven DFlash2 draft tokens and vision enabled. We still recommend
[KTQuant v2.2 M595](#muse-glimmer-15-30b-ktquant-v22-m595).

Use `Muse-Glimmer-1.5-30B-INT4-QAD-IQ4R-V4-DFlash2-Vision.rad` (18.97 GiB)
from [magiccodingman's conversion, revision `c35045ed934d625d2cd12712ba92fff1dea16952`](https://huggingface.co/magiccodingman/Muse-Glimmer-1.5-30B-INT4-QAD-IQR-V4/tree/c35045ed934d625d2cd12712ba92fff1dea16952).
Danielkgr's two-card IQ4R profile uses a different file.

On one R9700, the Full and Server packages answered a 4,799-token prompt,
reused 4,096 tokens on the repeat and identified two PNG colors. In a separate
source build, all four final answers matched with drafting on and off.
The reasoning text differed on one image. These checks covered short chats
and images. The full context limit and long sessions remain untested.

Meta trained the INT4 model with quantization-aware distillation (QAD) and
provided the assistant. The conversion preserves the trained
four-bit vocabulary weights in the token embedding and output head, with
a scale and offset per group of 256 values. Brilliance reads these packed
weights with its own implementation, without the publisher's plugins. Apache 2.0 and
[Meta's Muse Glimmer Usage Policy](TERMS-OF-USE.md#muse-glimmer-30b-and-15-30b) apply.

### Muse Glimmer 1.5 30B U5 with its DFlash2 drafter

`Tangenius/Muse-Glimmer-1.5-30B-U5-DFlash2-Radiance`, `muse15-u5.rad`, 25.73 GiB, Apache 2.0 and Meta's usage policy. A community conversion of Meta's Muse Glimmer 1.5 30B with a 5-bit trunk (128-weight groups), an int8 head, the DFlash2 drafter and the BF16 vision tower in one file. The profile uses the template inside the file, which is Meta's, its `is not sameas false` test compiles since Radiance PR #1433. The repository's `muse15.jinja` (the same template with that test written `is sameas(false)`, which earlier profiles used) still works as an `override-chat-template`. `-Fetch` downloads the file.

**Preview** on 1 card with 262,144 tokens x 16 sharing 767,104 tokens of int8 KV (with a 4 GiB host tier), 4,096-token batches, 7 drafted tokens with an adaptive window, as the uploader set it. Profile: `muse-glimmer-1.5-30b-u5-1card`. Checks on one R9700 (bus 3, 2026-12-19, -20% / -20 mV / 2518 MHz) covered Chat Completions, Responses and Messages, whole and streamed, typed tool calls and round trips on all three APIs, a picture, thinking at the default and at `xhigh`, four requests at once. Weights take 23.41 GiB of VRAM and the token embedding 2.50 GiB of pinned host memory. The card peaked at 31.0 GiB and Available host RAM fell about 9.3 GiB at start. 58% of drafted tokens were accepted on the check prompts. Speed card on the same card (2026-12-19, 256 greedy tokens of the card's story prompt, one pass per level) recorded 72.3 tok/s for one request and 300.7 total at 8 with the shipped 7 drafts, 74.6 and 303.6 with 15 drafts, a tie within one pass's noise. The uploader reports 93.9 tok/s for one request and 318.6 total at 16 with 15 drafts from a text-only setup and other prompts, and 7 drafts 11-22% faster at 20K-60K-token prompts, which the speed card does not test.

Follow [Glimmer reasoning and tools](#glimmer-reasoning-and-tools) for the `high`
default, shorter reasoning and the effect of a zero budget on tools. For text only,
`mm-max-patches: 0` in a profile copy would free the vision tower's 3.24 GiB for KV.

Checks covered pictures on one card. Video and two- or four-card use remain untested. For one card we recommend [M595](#muse-glimmer-15-30b-ktquant-v22-m595).

### FLUX.3 [klein] IQ8R

`StillDeadcode/radiance-flux-3-klein-iq8r`, `flux-3-klein-iq8r.rad`, 9.35 GiB, gated, FLUX Kommunity License.

**Preview** on 1 card with `/v1/images/generations` and `/v1/images/edits`, 16 unguided steps, to 2048x2048. New in 0.4.0. Profile: `flux3-klein-1card`

### Krea 2 Turbo IQ8R

`StillDeadcode/krea-2-turbo-radiance-iq8r`, `krea-2-turbo-iq8r.rad`, 16.37 GiB, gated, Krea 2 Community License.

**Preview** on 1 card with `/v1/images/generations`, 8 unguided steps, to 2048x2048. Edits answer 501. New in 0.4.0. Profile: `krea2-turbo-1card`

Not run on 2 cards.

### DeepSeek-V4.1-Flash-1214, IQR-V4 u2fast

Choose the file before the layout. The standard V2 profile targets one chat.
The equal and uneven variants target concurrent text. Original u2fast profiles
require a different model and template.

#### V2 on four cards

For single chat on four 32 GiB RDNA4 cards, we recommend
`deepseek41-4card-pearcenator-v2`. Use the [V2 model and matching
template](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-IQR-V4-1.83bpw-RAD/tree/50f2f4ff3e0e54f6613e276d434c31243bd34371).
V2 uses mixed-rate experts including one-bit weights. Keep the V1 file if you
prefer its answers. Both processed still images, called tools and passed the
eight short answer checks on four R9700s (−25% power,
−25 mV, −400 MHz core, 2518 MHz VRAM). With the same 32K settings, V2 decoded
at 22.91 tok/s against 18.47 for V1 on the speed card, and 28.60 against 22.87
on held-out prompts. These runs do not establish quality parity.

The standard V2 profile uses native Radiance prefill. Its name identifies the model publisher.
For the previous prefill kernels, select Pearcenator in Advanced or use
`& ".\Brilliance Server.cmd" deepseek41-4card-pearcenator-v2 -Plugin pearcenator`.
The equal and uneven concurrent profiles keep their original kernel list.

The V2 profile uses a 32 GiB host pool. Allow 78 GiB available RAM.
It keeps the DSpark experts in VRAM and lets the engine move other experts
according to use. It reserves 768 MiB of GPU headroom and refuses to spill routed
experts to disk. Keep the separate 103 GiB n-gram table on a local SSD.

DSpark proposes five tokens. At temperature zero the engine verifies three
without waiting for confidence scores. With sampling it verifies one to five
using a 0.55 confidence threshold. Median greedy decode on three 5K prompts
was 73.09 tok/s with 1,024-token batches. The profile reuses matching text
for drafts and reserves four slots per size class for moving experts, with a
floor of eight free slots when borrowing cache space. This keeps more experts
resident but can delay moves. To restore the usual reserves, remove
`place-shadow-slots` and `place-turnover-floor`. Generated text can change. Set
`deterministic: true` to freeze expert placement.

For **concurrent text** on four matching cards, choose by PCIe link speed.

- `deepseek41-4card-pearcenator-v2-equal` gives each card 96 experts per
  layer. Start here for similar or unknown links, including four slow links.
- `deepseek41-4card-pearcenator-v2-uneven` assigns 92/100/100/92 experts
  per layer in rank order. Check the startup log for slower links on ranks
  0 and 3 and faster links on ranks 1 and 2. If they pair differently,
  use the equal profile.

Both allow 16 active requests and up to six draft lanes.
The vision encoder runs from pinned RAM to leave more VRAM for experts.
Keep the recommended single-chat profile when fast image processing matters.
Each worker keeps a private pool and can promote busy experts to VRAM.
For the tested 0.35 confidence threshold, put the matching V2
`dspark-conf.bin` beside the model. The launcher verifies the file before
use. If it is missing or mismatched, the launcher warns and uses built-in
confidence. This optional file is not part of the model fetch.

#### Original u2fast on two or four cards

Use `Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD`, `deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad` (251.94 GiB) and `deepseek41-1214-minja.jinja` from revision `cd73f9f5c06d1c2306aa2d1e39595fd897af76db`.

**Runs** on two or four cards with one process per card. Profiles: `deepseek41-2card`, `deepseek41-4card-heat36`, `deepseek41-4card-wave4`.

**Not run** on 1214 in a single process. Profile: `deepseek41-2card-oneproc`.
For the original u2fast file on four 32 GB cards, use **`deepseek41-4card-wave4`** with at least 90 GiB
available system RAM. It uses FP8 KV, five coupled DSpark proposals, traversal
verification and a 52 GiB pinned pool. DSpark stays in VRAM. Other experts can
move according to use. The host plan peaked at 82.33 GiB before the 6 GiB
safety floor. Median decode on three 5,000-token requests reached 45.04 tok/s,
up from 37.19 with 44 GiB pinned and 8 GiB in ordinary RAM. For fixed placement
set `deterministic: true`. Changing placement can change the generated text.

For prose, try **`deepseek41-4card-heat36`** with 80 GiB available. Like Wave 4,
it uses a 43-layer expert recording. For the same BF16 settings without that
recording, use `deepseek41-4card-pool36`. The names retain the old pool size.
Both now use 42 GiB pinned with drafting off. The plan peaked at 72.33 GiB
before the floor. Experts move between VRAM and pinned RAM. N-grams stay
on SSD. Median decode with the recording rose from 33.43 to 55.24 tok/s.
Without it, the median rose from 31.16 to 55.68.

The 1214 profiles default to temperature 1.0, top-p 0.95 and top-k 20.
Builds after 2026.12.22 accept a whole-number reasoning effort from 1 to 100.
For example, send `"chat_template_kwargs": {"reasoning_effort": 40}`.
The recommended two-card profile uses BF16 KV with drafting off.

**TP4 speed tests.** On four R9700s at −20% power, −20 mV, 2518 MHz and 1,536 MiB
headroom, the hotfix development build ran three 256-token greedy story prompts per
setting after warmup. Rates count decode time after the first token. The timed
streams spent their output budget on reasoning. The earlier pool comparison
measures decode only. It cannot predict time to a finished story. See the
[speed card](PERFORMANCE.md#speed-card-measurements) for current coverage. The original two-card
u2fast input and matching template were unavailable for the December 29 comparison.

| Recorded expert activity, TP4 | Routed experts in ordinary RAM | Decode tok/s |
| --- | ---: | ---: |
| BF16 KV, 36 GiB pool, drafting off | 0 | 35.1 |
| FP8 KV, 36 GiB pool, DSpark 5 | 7.00 GiB | 9.5 |
| FP8 KV, 44 GiB pool, DSpark 5 | 0 | 18.3 |

No routed experts were placed on disk. DSpark accepted 209 of 2,780 proposals
at each pool size. The larger pool eliminated staging on these cards. Acceptance
depends on the prompt. Roberto's four-card tests also found that the 36 GiB
pool with heat kept routed experts in VRAM or pinned RAM.

With the profile sampling defaults and thinking off, DSpark accepted 33.1% of
proposals across six short prompts (seed 42, up to 256 tokens each). The two
profiles measured 33.9 tok/s with DSpark and 34.5 with BF16 overall. On one
coding prompt DSpark reached 51.8 versus 34.4 with BF16. On one prose prompt
it reached 18.9 versus 35.1 with BF16. These examples illustrate how the
workload changes the result.

**Other profiles.** `deepseek41-2card-wave4` uses a separate two-card
DSpark layout.

For example, run `& ".\Brilliance Server.cmd" deepseek41-4card-wave4` from the
Windows package. Profiles that use the expert recording require the packaged
supervisor and cannot be installed as a Windows service. Keep the bundled
`ds41-1214-live-expert-profile-43l.json` in `profiles`. The supervisor checks its
SHA-256 and all ranks must agree on the
same recording and kernel files. Use the matching supervisor and workers together.
The recording and Wave 4 changes come from [Pearcenator's 1214 repository](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD/tree/cd73f9f5c06d1c2306aa2d1e39595fd897af76db).

**Optional RDNA4 prefill.** Choose `deepseek41-2card-pearcenator` or
`deepseek41-4card-pearcenator` in Models. Both use DSpark, the 1214 template
and recorded expert heat. They keep their Wave 4 memory budgets. Each selects
`pearce_r4d` for eligible mixing operations from 64 rows and rotary operations
from 128 rows. Select the corresponding Wave 4 profile to switch back. Kernel tests
do not establish a full-model speedup or qualify either profile.

Windows uses checked host exchange in place of Linux chained launches.

Check the specific 1214 profile before sizing RAM and storage. The 1017 measurements do not apply.

| Profile | Context tokens | Batch tokens | Disk tier |
|---|---:|---:|---|
| `deepseek41-4card-pearcenator-v2` | 32,768 | 1,024 | Off |
| `deepseek41-4card-pearcenator-v2-equal` | 32,768 | 1,024 | Off |
| `deepseek41-4card-pearcenator-v2-uneven` | 32,768 | 1,024 | Off |
| `deepseek41-4card-bakon3` | 8,192 | 512 | On |

For TP2 on a host with at least 104 GiB **available before launch**, try setting
`expert-ram-mib: 38912` in a copy of the profile. On the test machine this raised
single-request speed from 5.4 to 7.5 tok/s. Both ranks together used a larger ordinary
RAM store, leaving 22.94 GiB available at the low point. The 40 GiB pinned pool stayed
unchanged. Keep the default 24 GiB store on machines with less available RAM.
A 48 GiB store exceeded the combined startup budget on the same 128 GiB host.

### Hy4-flash IQR-V4 u3

`keptn/hy4-flash-iqr`, `hy4-flash-iqr-v4-u3.rad`, 128.61 GiB, trellis u3 and w4nl64 routed experts, a u5 trellis trunk, 60.24 GiB of E4M3 Engram tables, the IQ8R DFly2 drafter, Tencent Hy License 1.0.

**Preview** on two cards. Profile: `hy4-2card`

For text and tools use 8K × 1, BF16 KV, exact transfers and drafting off. Engram
tables stay file-backed. Since 0.4.2 keptn's `expert-profile: hy4-expert-profile.json`
puts the busiest experts first, as in `hy4-2card-m300`. On 2026-12-07 all eight
greedy answers matched the 0.4.1 profile on its package with the same 25.54 GiB
of experts per card. The gain from reordering alone is unmeasured.

Earlier runs kept about 25.5 GiB of experts per card and 3.8 GiB in the 17,408 MiB
pinned pool. A warm load took about 16 s and used 30.5 GiB per card. Smoke checks
passed. Decode reached about 48 tok/s. Greedy text agreed with four cards except
at near-ties. No soak or stop check under load.

The former `hy4-2card-dfly` used 32K × 2 and coupled, adaptive DFly2. It reached
52 tok/s combined against 47 without drafting. JSON and summaries gained speed.
Prose (43 against 48) and reasoning slowed because verification read more pooled
experts. Greedy answers matched except at near-ties. Since its removal in 0.4.1,
use `hy4-2card-m300` for two-card drafting.

**Preview** on four cards with `hy4-4card-dfly-u4` and `-Model` pointing to u3.

The earlier `hy4-4card-dfly`, removed as a duplicate in 0.4.1, ran text and tools
at 64K × 8 with BF16 KV, all experts resident, exact transfers and coupled DFly2
(five positions, adaptive depth, SuffixDecoding). A warm load took about 18 s and
used 28.6 GiB per GPU. Smoke checks passed. Greedy answers matched drafting off
except at near-ties. Three planted facts were found at 16K and 56K.

In 0.3.3 pipelined prefill (`RADIANCE_HY4_JUNCTION`, `RADIANCE_HY4_PIPE` and
`RADIANCE_HY4_PIPE_ATTN`) split each 4,096-row chunk in two. Together with the
four-card reduction fix this raised 32K prefill from 3,380 tok/s in 0.3.2 to
4,492 (+33%, with +32–33% at 16K–64K). Decode held steady. Near-ties could
change greedy text. All planted facts stayed correct. No soak or stop check under load.

Not run on 1 card.

### Hy4-flash IQR-V4 u4

`keptn/hy4-flash-iqr`, `hy4-flash-iqr-v4-np.rad`, 140.11 GiB, trellis u4 and w4nl64 routed experts, the model card's lowest-KL file, otherwise as u3.

**Preview** on two cards in the former `hy4-2card-u4` profile, removed in 0.4.1.

Choose u3 for faster two-card text and tools. U4 needed a 21,504 MiB pinned pool
with the other `hy4-2card` settings unchanged. Its experts were about 11.5 GiB
larger, so the 17,408 MiB plan failed. Each rank read about 9.5 GiB of pooled
experts over PCIe each step. Warm startup took about 18 s at 30.5 GiB per card.
Smoke, Chat, Responses, Messages, streaming and tools passed. Greedy answers agreed
with four cards except at near-ties.

Earlier single-sequence decode averaged 28.7 tok/s (28–29 across categories)
against 47.3 for u3 at matching settings. Four requests took turns at about 28
tok/s total. Prefill reached about 795 at 1K and 1,320–1,450 at 2K–6K.
No soak or stop check under load.

**Preview** on four cards. Profile: `hy4-4card-dfly-u4`

Use U4 for text, tools, pictures and video. Vision pinned 890 MiB per rank.
The test host read the 60.24 GiB n-gram table into file cache in 13.1 s and
served after 39.5 s. Startup skips that read if available RAM cannot cover the
table and at least 6 GiB of headroom.

Earlier text-only checks used 64K × 8, DFly2 and all experts in VRAM. A warm
load took about 20 s at 30.1 GiB per card. Smoke and API checks passed. Combined
decode reached about 157 tok/s (126 for prose to 185 for summaries), matching
u3's `hy4-4card-dfly`. Four requests reached about 339 total versus 360 on u3.
Prefill reached about 2,680 at 1K and 3,180–3,200 at 2K–6K. Pipelining in 0.3.3
raised 32K prefill to 4,551 from 3,390 in 0.3.2 (+34%, with +33–37% at 16K–64K).
Decode held steady. Greedy text varied at near-ties and planted facts stayed
correct. No soak or stop check under load.

For lower VRAM use, set `kv-cache-dtype: i8`, `max-num-batched-tokens: 4096`
and `prefill-span: 1` together. On the test machine the fourth card peaked
at 27.20 GiB instead of 30.00. First-request decode fell from 142.59 to
135.72 tok/s. Three-prompt median decode rose from 128.94 to 131.88.
Both layouts passed the image and two video-order checks.

Not run on 1 card.

### Hy4.1 Flash IQR-V4

**Four cards** — choose `hy41-iqr-4card` for Pearcenator's IQR-V4 4.66 bpw V2.
**Two cards** — choose [KTQ M350](#hy41-flash-ktq-m350) with `hy41-ktq-2card`.
Both support chat, reasoning, tools, pictures and video.

Run `& ".\Brilliance Server.cmd" hy41-iqr-4card -Fetch` for [Pearcenator's 4.66 bpw GPTQ conversion](https://huggingface.co/Pearcenator/Hy4.1-flash-IQR-V4-4.66bpw-RAD/tree/3a006e789ba65bf03668cd455ec4e477ed02da71).
V2 uses the same filename as V1. Before you omit `-Fetch`, verify the file
with `Get-FileHash`. The 153.51 GiB V2 file has SHA-256
`b8ebcbfe3d47ad499c1ecef85afc82fa1b91dd325a7987030508d4e677a98338`.
Use a build with support for the rotated INT8 output layer. The built-in
Hy4 plugin uses the DFly2.1 drafter in the same file.

For short Hy4.1 requests with a strict token budget, set
`"reasoning_effort": "no_think"` in the chat request. This applies to
both IQR and KTQ. Otherwise the model can spend the entire budget thinking.
When a tool call is mandatory, also set `"tool_choice": "required"` and
supply the tool schema. With automatic selection the model can answer in
text instead of returning a structured call.

The profile admits up to 16 active requests with a 64K limit per request.
They share the I8 KV cache. Check the startup report for how many full
contexts fit. A four-card test with 32 GiB R9700s and extra display
headroom backed about six full contexts. Shorter prompts can run together
in all 16 slots. The 4,096-token prefill batch runs in two pieces when
eligible. FP8 index scoring and split prefill can change token choices.
Use `-Env RADIANCE_HY4_INDEXER=exact,RADIANCE_HY4_PIPE=0` to disable both.

The four-card IQR profile also speeds up long prompts by sharing attention
probabilities across GPU waves during prefill. This leaves decoding and
draft verification unchanged. Use `-Env RADIANCE_HY41_MLA_PREFILL=0` to
restore the original prefill kernel independently of the two settings above.

All routed experts stay in VRAM. The vision tower runs from system RAM
for pictures and video. The 60.24 GiB
of FP8 Engram tables stay file-backed. At startup Brilliance reads them
into the Windows file cache when enough RAM is free. Windows can reclaim
those pages under pressure. Keep the model on a fast local SSD.

### Hy4.1 Flash INT4 with DFly2.1

The [dad-vibes INT4 conversion](https://huggingface.co/dad-vibes/Hy4.1-Flash-INT4-W4A8-FP8-rad-DFLY2/tree/33ce285c5efb83f2dd819afb6ad4d589d76ae9ff) remains available for four cards.
Run `& ".\Brilliance Server.cmd" hy41-4card -Fetch` to download and verify the 21 parts.
Allow about 402 GiB free during assembly. The joined 200.61 GiB file,
`Hy4.1-Flash-INT4-W4A8-FP8-Radiance-DFLY2.rad`, includes the drafter.
The earlier INT4 file lacks its weights. Use a Brilliance build with native
Hy4.1 INT4 DFly2.1 support. This profile needs no KTQ plugin.

All experts stay on the four GPUs. The vision tower runs in system RAM
and the 118 GiB of BF16 Engram tables stay on a fast local SSD. The profile
uses BF16 KV, a 32K context limit, up to eight active requests and four
adaptive draft tokens. Tests covered short concurrent requests and separate
5K prompts. For 64K context on four cards, use `hy41-ktq-4card` or
[`hy41-iqr-4card`](#hy41-flash-iqr-v4).

### Hy4.1 Flash KTQ M350

Use [Dyluhn's KTQ M350](https://huggingface.co/Dyluhn/Hy4.1-flash-KTQ-3.5bpw-radiance), `hy41-flash-ktq-m350.rad` (150.47 GiB, revision `bbfe74f8`). Brilliance includes the packed
table reader, kernels and DFly2.1 support. Both profiles accept text, tools,
images and video. The vision tower runs in system RAM. The four losslessly
packed tables use 81.15 GiB of the file and are read on demand. Use a fast
local SSD. The plugin controls this with `ktqi`'s `engram-placement: disk`.
Windows supports disk placement for these tables. The default works without any plugin options.

- `hy41-ktq-2card` keeps frequently used experts on the cards and streams
  the rest from a 24 GiB pinned pool. Eight requests share enough KV memory
  for about 1.3 full 65,536-token sessions on the tested pair.
  This profile uses the same prefill optimization as four-card IQR.
  Use `-Env RADIANCE_HY41_MLA_PREFILL=0` to disable it.
- `hy41-ktq-4card` holds all experts in VRAM. The plan fits eight full
  sessions. Tests used short concurrent requests and separate 5K inputs.

Both use INT8 KV, exact transfers and up to four draft tokens. Adaptive
verification can change greedy answers. Use `-Ppc` to run one process per
card if needed. The INT4 conversion without draft weights cannot use this preset.

### Hy4-flash EXL3-V3 m300 and m410

`keptn/hy4-flash-exl3`, `hy4-flash-exl3-v3-m300.rad` 120.89 GiB and `hy4-flash-exl3-v3-m410.rad` 139.88 GiB, revision 39c05295, EXL3-V3 `mad` trellis routed experts at 3.00 and 4.10 bits a weight, the IQR files' trunk, Engram tables and DFly2 drafter, served by the ktqi kernels from keptn42's radiance-ktq, Tencent Hy License 1.0, new in 0.4.1.

**Preview** on two cards. Profiles: `hy4-2card-m300`, `hy4-2card-m300-verify3`

Choose `hy4-2card-m300-batch2048` for the fastest earlier decode result.
M300 was unavailable for the December 29 speed card. Current profiles handle text,
tools, pictures and video. The legacy variant handles text only. They use 32K × 2,
BF16 KV, DFly2 and a 17,408 MiB pinned pool. With keptn's expert recording,
22.5 GiB of the busiest experts stayed on each card and 3.7 GiB in the pool.
Each GPU peaked at 30.98 GiB.

Before table warming, a cached load took about 20 s. Greedy text repeated, but
drafting changed it even with `BRILLIANCE_EXACT_VERIFY=1` (issue 5). One stream
decoded at 89.6 tok/s against 58.3 on u3 and 65.3 against 57.0 without drafting.
Prefill reached 3,033 at 2K and 2,817 at 8K. Keptn reports mean KL 0.0239 against
0.0178 on u3. No soak.

**Preview** on two cards with a smaller 2,048-token prefill batch. Profiles: `hy4-2card-m300-batch2048`, `hy4-2card-m300-batch2048-verify3`

**Preview** on four cards. Profile: `hy4-4card-m410`

M410 is the recommended four-card Hy4-flash layout. It handles text, tools, pictures
and video at 64K × 8 with DFly2 and all experts resident (17.94 GiB per card), as
in `hy4-4card-dfly-u4`. A cached start before table warming took about 27 s.
Greedy replies repeated. On 2026-12-13 drafting changed the text unless
`BRILLIANCE_EXACT_VERIFY=1` was set (issue 5).

With extra VRAM reserved, one stream reached 131.1 tok/s against 139.4 for u4.
Prefill reached 2,823 at 2K and 3,344 at 8K (u4 reached 2,777 at 8K).
keptn reports mean KL 0.0073. No soak.

The EXL3 profiles keep the vision tower in pinned host RAM (about 890 MiB once per
process). Each pass accepts up to 4,096 patches. A still picture can use up to
1,048,576 pixels. We tested a red picture and two short clips with opposite color
orders on M410 and both M300 batch sizes.

The server reads the 60.24 GiB n-gram table into the Windows file cache at startup
when enough memory is available. That added about 10 to 12 seconds on the test
machine and improved the first replies on M410. Windows can reclaim this cache.
Set `ngram-warm: false` to skip the read. For text only, set `mm-max-patches: 0`
and remove `vision-tower-placement: ram` together.

**Opt-in control vectors** on m300 TP2 and m410 TP4. Set `control-vector-file` to a compatible
Hy4 GGUF with its JSON sidecar alongside it and set `control-vector: off` to make steering a
per-request opt-in. Project and Add use `"control_vector": true`. The prefix cache keeps steered and
unsteered requests separate. Loading a vector selects serial prefill, including on the four-card
profile. Hy4 rejects live slots, CAST and token gates. See the [configuration example (online only)](https://github.com/adamczhang/Brilliance/blob/main/docs/GUIDE.md#hy4-flash-control-vectors-on-windows).

**Experimental**, on any Hy4-flash file. `kv-cache-dtype: i8` (new in 0.4.2, ported from RadianceHy4Flash) stores the sparse layers' latent cache as a rotated int8 row, 656 bytes a token and layer against 1,152 at bf16 (43% less. The sliding, indexer and n-gram caches stay as they are). This setting is optional. No shipped Hy4-flash profile enables it, and every bf16 profile gives byte-identical output to 0.4.1 (m300 on 2 cards, 18 of 18 golden answers, token ids and logprobs). Its cost was measured on m300, 2 cards, against the same file with bf16 KV over 26,459 positions of 12 documents. The results were mean KL 0.054 (median 0.003), top-1 agreement 94.0%, perplexity +0.75%. per-document means 0.007 to 0.137. Answers stay fluent but differ from bf16 KV after a few dozen tokens, and repeated requests are identical. This misses the bar the upstream design set for an opt-in (mean KL at most 0.01, top-1 at least 97%), so it stays experimental.

Not run on 1 card.

### ERNIE-5.5-Flash-Preview, IQ8R trunk + DSpark

`gostar77/ernie-5.5-flash-iq8r-dspark-radiance`, `ernie55-iq8r-dspark.rad`, 154.62 GiB, Baidu's MXFP4 routed experts byte for byte, an IQ8R trunk, the bundled DSpark drafter, Apache-2.0.

**Preview** on four cards. Profile: `ernie55-4card`

Use one process for 16K × 1 text and tools with BF16 KV and exact transfers.
Every rank runs attention and holds 128 of each layer's 512 experts. The profile
sets an 18 GiB pinned pool and up to 48 GiB of ordinary RAM (`expert-ram-mib`).
Drafting is off. The drafter's own experts added about 8 GiB and exceeded
the earlier host budget without disk reads. For DSpark use
[one process per card](#ernie-55-flash-preview-one-process-a-card).

**Earlier placement checks.** Each GPU held about 19 GiB of experts and used
about 30.7 GiB in total. The pool held 3.2 GiB of experts per rank. Ordinary
RAM held 44.95 GiB (11.24 GiB per rank). Serving required no file reads.
Available RAM fell from about 110 to 42 GiB. The startup check preserves
6 GiB. A warm load took about 32 s. Chat with and without thinking, raw
completions, a tool call and streaming passed. Greedy text repeated exactly.
No soak or stop check under load.

The bundled `expert-profile: ernie55-expert-profile.json` places frequently used experts first.
`expert-stats` recorded routing over 12,108 decode tokens from 40 held-out chat,
code, maths, Chinese and tool prompts. On eight other greedy prompts, tokens and
log-probabilities matched index order bit for bit. Server timings suggested
18.6 tok/s decode versus 9.5 in index order and about 460–470 tok/s prefill
at 2K, 8K and 16K.

**Staging.** Above 1,024 tokens, `prefill-stage: on` copies each layer's pooled
experts ahead of use through a 679 MiB ring per GPU. The pool held 697 experts
per rank versus 518 with staging off. None needed disk. On the same boot,
2K / 8K prefill reached about 753 / 761 tok/s versus 464 / 468. Decode stayed
near 18.45–18.53 versus 18.31–18.63 with identical greedy text and log-probabilities.

**Historical variants.** A single-process DSpark variant required a 16 GiB RAM
store per rank and about 99 GiB available. It decoded at 24.4 tok/s versus
28.9 with drafting off. Output matched byte for byte with `shard-trunk` and
`shard-attn` pinned on. Automatic sharding followed the drafter and changed
text. The variant was removed in 0.4.1.

Upstream's three-card `expert-split: 204,204,104` left the third rank with experts
only. Without KV on that rank the host prefix tiers were disabled. The evenly
divided RAM store and former 24 GiB floor left about 7.3 GiB per rank on disk.
See [two- and three-card limits](#not-supported-and-refused) for the resulting
speed and the untested two-card plan.

### ERNIE-5.5-Flash-Preview, IQ3R-S experts + DSpark

`gostar77/ernie-5.5-flash-iq8r-dspark-radiance` revision c5ed006b, `ernie55-iq3rs-iq8r-h8-dspark-experimental.rad`, 120.12 GiB, IQ3R-S routed experts marked experimental by its author, the IQ8R trunk, the bundled DSpark drafter, Apache-2.0.

**Preview** on four cards (TP4). Profiles: `ernie55-4card-iq3rs-ppc-dspark`, `ernie55-4card-iq3rs-dspark`.

Both profiles now move experts according to use. On three uncached 5,000-token
prompts, median decode rose from 81.98 to 107.20 tok/s with one process per card
and from 68.53 to 96.37 tok/s with one process. The first requests reached 92.21
and 78.29 tok/s respectively. Placement can change wording. Set `deterministic: true`
to keep experts in fixed locations. The [older speed cards](PERFORMANCE.md#earlier-speed-cards)
use different prompts.
Text and tools, one request at a time, bf16 KV and the exact wire.
The recommended `ernie55-4card-iq3rs-ppc-dspark` runs one process per card and now serves 32K
instead of 16K. The extra KV cache takes about 125 MiB per card from the experts' share. It pins
about 33.5 GiB of host RAM. `ernie55-4card-iq3rs-dspark` runs in one process and keeps a 16K context.

The recommended profile splits each routed expert by width across four ranks. Each rank reads about
62.7 GiB at startup because it needs the whole `down` matrix. For a shorter start at the cost of
slower decoding, set `expert-split: 128,128,128,128` in a copy of the profile to assign whole experts
instead. IQ3R-S is lossier than the MXFP4 container. See [At a glance](#at-a-glance) for the trade-off.

#### ERNIE drafting results

Compare [DSpark enabled and disabled](PERFORMANCE.md#ernie-drafting-results)
on the earlier four-card layouts, including changes to greedy output.

### ERNIE-5.5-Flash-Preview, eniga's IQR-V4

`eniga/ernie-5.5-flash-iqr-v4` revision 4bc4c697, `ernie55-iqr-v4-u3.rad`, 127.0 GiB, IQR-V4 3-bit routed experts, Baidu's block-FP8 trunk, the bundled DSpark drafter, Apache-2.0.

The container has no chat template. `ernie55-2card-iqr` requires `ernie55-chat-template.jinja` from the same eniga revision. Place the matching template beside the `.rad` file. The original repository was unavailable to anonymous readers.

**Preview** on two cards. Profile: `ernie55-2card-iqr`

One process serves text and tools with four 131,072-token slots, INT8 KV, adaptive
DSpark up to seven drafts and exact transfers. The pinned pool is 40 GiB.
The measured two-card pin cap of 47.8 GiB ruled out eniga's 84 GiB pool.

In an earlier run, each GPU held about 17.9 GiB of routed experts and peaked at
30.7 GiB. Each rank used an 18 GiB RAM store and read about 1.45 GiB from disk.
Startup took about 33 s on buses 3 and 9. Available RAM fell from about 105 to
20 GiB. The [memory notes](#windows-memory-budget) explain the smaller store
used in the recent comparison.

All 20 prompts received answers across chat, code, GSM8K-style problems, tools,
French and Chinese. Three greedy answers matched MXFP4. Every checkable answer
was correct and the tool call matched. Drafting changed greedy text even with
`BRILLIANCE_EXACT_VERIFY=1`. The adaptive window can vary early replies even with
`deterministic: true` (issue 5). No soak.

### ERNIE-5.5-Flash-Preview, Changlang1's u21

`Changlang1/ernie55-u21` revision 458a41567d, `ernie55-u21.rad`, 121.44 GiB, mixed-rate routed experts (21% of their weights GPTQ u4, the rest u3, two rates inside a layer), the router and output head IQR8, the attention compression projection bf16, the rest of the trunk i8, the bundled DSpark drafter, the original ERNIE-5.5 licence. Its author reports a KL divergence of 0.067 and 93.57% top-1 agreement against the original model. Neither the container nor the repository carries a chat template, and Baidu defines the format in Python (`encoding_ernie.py`) with no Jinja file. The profiles use eniga's `ernie55-chat-template.jinja` (keep a local copy if the original source is unavailable), byte-identical to Radiance's own ERNIE template, which renders the same text as Baidu's encoder on ten test conversations (system, thinking on, off and low, tools, tool calls and results, history with reasoning, Chinese) when the tool JSON keeps the caller's key order.

**Preview** on two cards. Profiles: `ernie55-u21-2card`, `ernie55-u21-2card-verify3`

One process serves text and tools with one 199,936-token context ending on a
complete HCA block, BF16 KV, adaptive DSpark up to seven drafts and exact transfers.
The Windows adaptation of RadianceErnie55's settings uses 8,192-token prefill steps
in two chunks (`prefill-span: 2`), a 40 GiB pinned pool, a 36 GiB ordinary RAM store
and the embedding table in RAM. The `-verify3` variant limits greedy verification.
Two four-card attempts stalled in HIP after loading weights. There is no four-card
profile for this file. See [Known issues](TROUBLESHOOTING.md#known-issues).

The 0.4.6 check on 2026-12-12 used the original settings with pipelined prefill off.
Startup took about 34 s and each card peaked at about 31.0 GiB. Arithmetic, a word
problem, Chinese, a tool call and a lookup in a 9,240-token document all passed.
DSpark accepted 23 of 49 drafts. That day's speed card recorded 7.2 tok/s for one
request and 8.7 total at two on a modified layout. Acceptance on stories was about
20% versus 43% for `ernie55-2card-iqr`. No soak.

### ERNIE-5.5: the RadianceErnie55 port

Brilliance 0.4.6 integrated Code000-211's [RadianceErnie55](https://github.com/Code000-211/RadianceErnie55)
(commit 872fcbaf) and Pearcenator's pull requests #8, #10, #11 and the DSpark
part of #13. These contributed fused HCA and DSA kernels, WMMA prefill variants,
a 512-thread direct-BF16 router, INT8 HCA window cache, the coupled DSpark walk
(`dspark_walk_topk`), optional two-piece pipelined prefill, a per-layer scratch
arena and `--draft-expert-placement vram`. Shared kernels retain their earlier
behavior for other models unless explicitly enabled. The engine reads these
switches once at startup. See `docs\REFERENCE.md` ([settings online](https://github.com/adamczhang/Brilliance/blob/main/REFERENCE.md)).

| Switch | Default | What it does |
|---|---|---|
| `RADIANCE_ERNIE_PIPE` | off (opt-in, on at two and four cards in RadianceErnie55) | `1` splits each prefill step over two pieces so one card's experts run while the other's attention does. On the test machine (u21 container, two cards, 2026-12-12) its greedy output was bit-identical to the unpiped path on prompts of 996 to 5,576 tokens and answered every lookup correctly, but on a 9,240-token prompt the first token's log-probability differed by 7.5e-6 and the reply left the unpiped one at its 29th token (both answers correct). It stays an opt-in until it matches token for token |
| `RADIANCE_ERNIE_DSA_ONLY_I8` | off (opt-in, PR #10) | With `kv-cache-dtype: i8`, keeps the HCA window and the drafter's window in bf16 and only the DSA latent cache at int8 |
| `RADIANCE_ERNIE_PART_BF16` | off (opt-in, PR #11) | Exchanges the attention partials in bf16 on the exact wire. Changes the bits |
| `RADIANCE_MLA_PROJECT_WMMA` | off (opt-in, Brilliance) | The fork's WMMA prefill form of `mla_project` (16 rows and up), in ERNIE's kernel library only. It sums in another order, so it changes bits and is not batch-invariant. Off, ERNIE keeps the row kernels. Other models never load that library |
| `--draft-expert-placement vram` | `auto` | Keeps every drafter expert resident on the cards (a VRAM floor a rank). `auto` and `host` are unchanged |

**Long prompts.** With `RADIANCE_ERNIE_ARENA_PACK` enabled by default, the routed
expert pass handles 1,024 rows unless `prefill-span` raises that limit. In the
fork, larger unpipelined steps could reuse quantized input storage for two later
buffers before the final chunk read it. Unpipelined prompts beyond about 1,000
tokens gave wrong lookups. Short prompts and the fork's default piped 1,024-row
pieces were unaffected. The same risk exists for unpiped steps on one card or
when a checkpoint cuts a step.

Brilliance keeps the input live through the last layer operation. Host planning
found no overlap for one, two or four cards, with and without pipelining and
`prefill-span`, for IQR and MXFP4 over 1,023–8,192 rows.

ERNIE-5.5's card kernels are RadianceErnie55's own kernel library, `libr4d_ernie55`, kept apart as the fork keeps it (in Brilliance's source, `plugin/ernie55`). The package carries it in a plugin home of its own, `share\radiance-ernie55`, and the launcher puts that home first when a profile names `libr4d_ernie55` or the model patch selection resolves to `ernie55`. `libr4d` is unchanged and still serves ERNIE's collectives, and no other model loads the ERNIE library. For the same reason the ERNIE-5.5 profiles run as their own server and are not in the Sandbox.

**Differences from the fork**

- Windows retains acknowledged host-mailbox resend for two and four ranks.
  This excludes coded_u4, wht12, push-first `ar_mhc_post` and `ar_rmsnorm_had_quant`
  and PR #7's windowed exchange.
- Windows HIP lacks the next-layer expert prefetch stream (`RADIANCE_ERNIE_XP`)
  and does not use AQL chaining.
- The port excludes mHC WMMA kernels shared with GLM-5.3 and DeepSeek-V4.1
  and performance changes to common kernels (Y-fastest IQR MoE dispatch,
  zero-flat `moe_iqr`, `moe_gather10`, vec8 binary operations, the wide BF16 GEMM
  split-K target and the eight-wave INT8 GEMM).
- The fork's TTC server, kernel hot reload, KV compactor, arena ring and
  Linux PCIe power fix remain outside the Windows port.

### DeepSeek-V4.1-Flash-1214, one process a card

`deepseek41-4card-wave4` (4), `deepseek41-2card` (2) use the Brilliance Runtime supervisor. The threaded two-card alternative is `deepseek41-2card-oneproc`. Stop the current process before switching.

### ERNIE-5.5-Flash-Preview, one process a card

Use the [IQ8R trunk with MXFP4 experts](#ernie-55-flash-preview-iq8r-trunk--dspark) and [one process per card](#one-process-a-card-process-per-card).

**Preview** on four cards. Profile: `ernie55-4card-ppc`. It runs a supervisor and one process per
card, each seeing only its own card. Text and tools, 16K x 1, bf16 KV, the exact wire, no host prefix tier.
The bundled DSpark drafter is on, with seven drafts on an adaptive window. Keep `shard-trunk: on`
and `shard-attn: on` with the drafter. The 57 GiB pool leaves all off-card experts pinned. Allow
91 GiB available for a peak plan of 84.59 GiB plus the reserve. A decode step reads the
pinned experts in place. For a prompt step over 1,024 tokens, `prefill-stage: on` copies each layer's
pinned experts to the card ahead of that layer.

The four-card MXFP4 profile adjusts expert placement to demand. The
three-prompt median rose from 50.51 to 84.62 tok/s with the same pool.
Set `deterministic: true` for fixed placement. The first request used
the 5,000-token input from the [Setup comparison](#recommended-quant-one-per-model-family) and reached 61.92 tok/s.

### GLM-5.3-Flash IQR-V4

**Preview** on four cards. Profile: `glm53-flash-4card-ppc-decode-mtp`. [AustinM731's IQR-V4 + native MTP](https://huggingface.co/AustinM731/glm-5.3-flash-iqr-v4-mtp), `glm53-flash-iqr-v4-mtp.rad`, 162.60 GiB, keeps the base layers and vision tower and adds an MTP head. The profile uses one process per card and native MTP depth 2, with 64K context and one request at a time. It passed text, tools, thinking and a picture request at 4,096 patches. Each rank keeps its vision tower in host RAM. The test plan pinned 73.39 GiB in total and projected an 87.44 GiB peak. Allow 94 GiB available including the reserve.

On the test machine's R9700s at −20% board power, −50 mV and 2518 MHz VRAM, the profile with extra VRAM reserved measured 41.4 tok/s at one stream and 59.8 tok/s total at four with a 16K context and four-slot override (the 2026-12-11 speed card). Cold 2K prefill was 1,193 tok/s, compared with 1,258 tok/s with drafting off on the same container and layout. Drafting matched all nine full greedy token sequences. The base container is a smaller download (158.94 GiB) with drafting off.

`animusnull/glm-5.3-flash-iqr-v4`, `glm53-flash-iqr-v4.rad`, 158.94 GiB, IQR-V4 routed experts, an IQ8R trunk, the vision tower, no MTP layer, MIT.

**Preview** on four cards. Profiles: `glm53-flash-4card-ppc-decode`, `glm53-flash-4card-ppc`, `glm53-flash-4card`. All three serve text, tools, reasoning
and pictures. They use one 64K session, an int8 latent cache and no drafts.
Keep `kernels: glm,libr4d,libavx,libref` in that order. The templates
always think. Use `reasoning_effort: low` for the shortest reasoning.

- With [one process per card](#one-process-a-card-process-per-card), each
  card holds a quarter of each expert. The profiles share a 48 GiB pinned
  pool and keep the vision tower in host RAM. Allow 86 GiB available.
  `glm53-flash-4card-ppc-decode` uses dynamic placement. It reached
  31.91 tok/s on the first 5K request and 38.39 across three by median,
  up from 31.30 with fixed placement. `glm53-flash-4card-ppc` keeps placement fixed and stages experts
  for prefill. It decoded at 30.24 tok/s with the first token at 4.15 s.
- For the Sandbox, `glm53-flash-4card` uses one process and keeps vision
  on the cards. Each rank holds 72 whole experts per layer. Experts outside
  VRAM use 18 GiB pinned and up to 40 GiB of ordinary RAM in total. The
  profile keeps the expert order fixed and stages experts for prefill.
  In a comparison with extra VRAM reserved on one card, median decode
  was 10.23 tok/s fixed and 3.88 tok/s dynamic. With dynamic placement,
  evictions from the pinned pool triggered blocking file reads on all four
  cards. Fixed placement avoided those reads.
  Switching between the two expert splits can change the text.

### GPT-OSS 120B IQ4R-V4

**Preview** on four cards. Profile: `gpt-oss-120b-iq4r-v4-4card`. [AustinM731's IQ4R-V4 container](https://huggingface.co/AustinM731/gpt-oss-120b-iq4r-v4) serves text, reasoning and Harmony tool calls with a 32K context and up to four concurrent requests.

### Mistral Medium 3.5 128B Q4_K_M

The figures below come from earlier releases. Mistral Medium 3.5 was outside the recent retest and the [recommended list](#recommended-quant-one-per-model-family).

`dad-vibes/Mistral-Medium-3.5-128B-Q4_K_M-rad`, `mistral-medium-3.5-128b-q4_k_m.rad`, 73.02 GiB in eight parts that `-Fetch` joins, bartowski's GGUF imported bit for bit, Q4_K, Q5_K and Q6_K as it holds them, Mistral AI's Modified MIT.

**Preview** on four cards. Profiles: `mistral-medium-35-4card`, `mistral-medium-35-4card-eagle`

Use TP4 for chat, tools and thinking (`[THINK]`, `reasoning_effort` through
`chat-template-kwargs`). All weights fit on the cards. The plain 32K × 2 layout
used BF16 KV and about 24.8 GiB per card. Greedy answers matched llama.cpp's CPU
run of the same GGUF with identical prompts and token IDs. The earlier 0.4.1
build reached about 22 tok/s for one stream, 74 total at eight and about 510
for 2K and 8K prefill. A 68K variant answered a 64K prompt.

`mistral-medium-35-4card` enables Mistral's separate EAGLE drafter by default
(`dad-vibes/Mistral-Medium-3.5-128B-EAGLE-rad`, `medium-eagle-q8_0.rad`, 3.04 GiB).
Use `-Draft off` for plain decoding. The drafted run used about 26.05 GiB per
GPU and matched the same checks byte for byte. On 2026-12-11 the speed card
recorded 27.8 tok/s for one stream, 39.8 total at two and 42.4 at four on a
copy with four request slots. No soak.

**Preview** on four cards. Profile: `mistral-medium-35-4card-vision`. It uses the Pixtral sidecar and EAGLE by default. The sidecar was written with `rad-sidecar` from bartowski's bf16 mmproj (`dad-vibes/Mistral-Medium-3.5-128B-vision-rad`, `mistral-medium-3.5-pixtral-sidecar.rad`, 4.99 GiB). `-Fetch` gets both files with the model. The tower stays in VRAM and serves one 32K request at a time. Use `-Draft off` to keep pictures and disable drafting. Greedy text matched drafting off on 7 of 8 golden prompts, with one near-tie at token 50. All six picture answers matched in token IDs and text. EAGLE accepted 50.2–51.0% of picture-prompt draft tokens across two runs. Bus 32 peaked at about 28.86 GiB with all four Radeon AI PRO R9700s at −20% power, −50 mV, and stock 2518 MHz VRAM.

### Mistral Medium 3.5 128B Q4_K_S with the EAGLE drafter

`dad-vibes/Mistral-Medium-3.5-128B-Q4_K_S-EAGLE-rad`, `mistral-medium-3.5-128b-q4_k_s-eagle.rad`, 71.05 GiB in eight parts, bartowski's Q4_K_S with the drafter appended by `rad-drafter --into`, Mistral AI's Modified MIT.

**Preview** on four cards using the Q4_K_M settings for text and tools, three EAGLE drafts from the same file, about 24.8 GiB a card. The 0.4.2 test machine measured 28.7 tok/s for one stream and 39.6 total at two. In the earlier A/B, output was byte-identical with the drafter on and off. Its greedy answers agree with llama.cpp's CPU run of the Q4_K_S GGUF except where two tokens nearly tie. Profile: `mistral-medium-35-4card-q4ks-eagle`

### Ministral 3 3B Instruct 2512 bf16

`mistralai/Ministral-3-3B-Instruct-2512-BF16` converted with `rad-convert --arch ministral3` with the Pixtral tower, 7.9 GiB, Apache 2.0, text and pictures.

**Runs** on one card. Profile: `ministral3-3b-1card`

Convert the file on the CPU. No published container is available. The validation run
for Mistral Medium 3.5's decoder and pictures used 32K × 4 and BF16 KV. Chat, a tool
call and pictures passed. Next-token distributions were close to Hugging Face
Transformers' FP32 reference.

### Other upstream models

An architecture plugin alone gives no evidence for a particular file, card count or
input type. Treat combinations outside [the file list](#find-your-model-file) and
the model notes as unqualified. [Speech synthesis and music](#upstream-features)
are unavailable on Windows.

**Preview** for the Sandbox fleet. Profile: `sandbox`.
On one card, switching to LTX produced a VRAM-admission 503. LTX served a video when it was
the first model loaded in a fresh Sandbox. [Qualification evidence](#qualification-evidence)

### 16 GB cards (RX 9070 series, RX 9060 XT 16 GB)

Look for `1x16g` in the profile name (earlier names use `-16g`). For 8 GB
start with [MiniCPM5-2B](#minicpm5-2b-iq8r). The usual 16 GB presets use
the same container as their 32 GB counterparts and budget 14 GiB including
driver and desktop use. [Qwen4's optional 15 GiB presets](#qwen4-with-a-15-gib-gpu-budget)
leave less room for other applications. Qwen4, Ornith 35B and Inkling
offer [streaming alternatives](#optional-expert-streaming) to their
original pinned pools.

Desktop prefers the matching `-16g` profile. If other programs hold VRAM,
[check the fallback rules](#when-other-programs-use-vram) and read the live
limits in `/v1/models`. See [RAM estimates](#5-sizing-ram-and-cards) for
the Windows pin budget.

**Long contexts on Qwen4.** Start with `qwen4-35b-1card-16g`. For one request at a time,
a [community report](https://github.com/adamczhang/Brilliance/issues/29) confirmed 153,600
tokens with int8 KV, 16 checkpoint slots, an 11,264 MiB host pool, no prefix cache, adaptive
drafting and 1,024 MiB of GPU headroom on the December 14 build. These are custom settings.
Check the resolved context and the expert tier line after loading. If it shows zero experts
on the drive, leave `expert-ram-mib` unset. Extra ordinary RAM can exceed the host startup
budget. Disk-backed n-grams can still cause reads.

**RX 9070 XT reports.** [IQ4R-S-V4](https://github.com/adamczhang/Brilliance/issues/35)
and [IQ4R-V4](https://github.com/adamczhang/Brilliance/issues/36) are different quantizations.
The latter report includes a custom single-request 262,144-token configuration with streamed KV
and no spare VRAM in one reading. Keep the shipped 16 GB settings as the starting point.
Increasing the batch budget can shrink the served context and leave no room for the prefill
staging ring. Compare the running limits with the request after loading.

**Startup refusals.** A host-floor refusal means available system RAM cannot cover the planned
peak while preserving the floor. The pinned pool is only part of the peak. A full host pool
with disk offload disabled is a separate limit. For Inkling on a 16 GB card, check that the
profile is `inkling2-mini-iqr-v4-1card-16g` before changing its memory settings. BetterBench
lists single-model profiles saved under `user/profiles` as **Custom** in **Model profile**.

**Preview** on one 16 GB card. Measurements here use R9700s capped at 14 GiB. Physical 16 GB performance remains unverified. Profiles: `qwen4-35b-1card-16g`, `ornith-1.5-35b-1card-16g`, `inkling2-mini-iqr-v4-1card-16g`, `nemotron-bolt-e4b-i8g-1card-16g`, `ornith-1.5-9b-1card-16g`

## Not supported and refused

If a model fails before it loads, match the file and the card count first. A
[profile](#models-and-card-counts) specifies a particular conversion, draft head and layout.
A memory refusal depends on what is free at launch. See [Windows memory budget](#windows-memory-budget).

| What you tried | Why it stops | What to use |
|---|---|---|
| Speech or music generation | Windows returns HTTP 501 for `/v1/audio/speech` on every model. [Endpoint details](#upstream-features) | This build has no speech or music generator. |
| A 0.2.2 profile or container, either 0.3.1 Inkling 2 file, mikoskinen's EXL3 DeepSeek-V4.1 or an older `.rad` format | The loader recognizes obsolete weights and drafters before loading. | [Find the replacement by filename](#deprecated-and-unsupported-models). |
| Unsupported block FP8, MXFP4, M2XFP4 or ParoQuant weights | The loader names the first weight without a compatible matrix kernel. Some layouts have dedicated support, including ERNIE-5.5's MXFP4 routed experts and MXFP4 in bundled DFlash2 drafters. | Choose an IQ8R or IQR-V4 `.rad` or [convert a supported input](#find-your-model-file). |
| A GGUF or a file for another engine | The server reads `.rad` and supported native checkpoint folders. The GGUF Coder provider has been removed. | Full's `rad-convert` can import GGUF when an architecture plugin accepts it, including Mistral Medium 3.5 Q4_K_M and Q4_K_S. Serve the resulting `.rad`. |
| Gemma 4 26B-A4B | No profile. The 0.2.2 FP8 file is refused. | Use a local model with `gemma4-31b-1card` or `gemma4-12b-1card`. |
| ERNIE-5.5-Flash-Preview on one card, or IQ8R/MXFP4 or IQ3R-S on two | No supported profile. On two cards one process could pin about 47.8 GiB for about 80 GiB of pools. One process per card passed planning only with about 11.4 GiB of experts per rank on disk. That layout has no run evidence. | Choose eniga's `ernie55-2card-iqr` (Preview) or use four cards with `ernie55-4card-ppc` or `ernie55-4card`. |
| ERNIE on three cards | Upstream's split loaded with about 7.3 GiB of experts per rank on disk and decoded at about 6–7 tok/s. No profile ships. | Use a four-card profile. |
| GLM-5.3-Flash on one or two cards with 128 GB RAM | Its routed experts cannot stream from disk. Two cards would need about 106 GiB pinned. The observed limits were about 90 GiB with one process per card and 47.8 GiB with a single process. | Use `glm53-flash-4card-ppc` or `glm53-flash-4card`. |

## Deprecated and unsupported models

Choose the replacement in the last column. No conversion is needed for a direct
replacement. The launcher checks filenames, repository names, renamed `.rad` headers
and checkpoint `config.json` files before loading. It identifies the obsolete input,
when support ended and what to use. Removed profile names also return guidance.
`-Fetch` rejects incompatible inputs before transfer. Starting `bin\radiance.exe`
directly also reports a refusal.

| What you have | Not served since | Use instead |
|---|---|---|
| Inkling 2 Mini IQ8R, `inkling-2-mini-iq8r.rad` (`StillDeadcode/inkling-2-mini-iq8r`), 0.3.1's profile `inkling2-mini-1card` | 0.3.2 (Radiance 2.3) | `inkling-2-mini-iq4r-v4.rad`, 14.43 GiB (`StillDeadcode/inkling-2-mini-iq4r-v4`), profile `inkling2-mini-iqr-v4-1card`. Run `& ".\Brilliance Server.cmd" inkling2-mini-iqr-v4-1card -Fetch -Bus <bus>` |
| Inkling 2 Mini with DSpark, `inkling2-mini-i8-vl-dspark.rad` (`gostar77/inkling2-mini-i8-dspark-radiance`), 0.3.1's profile `inkling2-mini-dspark-1card` | 0.3.2 (Radiance 2.3) | The same |
| Any Inkling 2 container with the release's DSpark drafter (`draft.model_type inkling2_dspark`) | 0.3.2 (Radiance 2.3) | The same |
| 0.2.2's `qwen3.8-27b-exl3-6.00bpw-plain.rad` and `qwen3.8-27b-fp8.rad`, 0.2.2's profiles `qwen3.8-27b-exl3`, `qwen3.8-27b-fp8`, `qwen3.8-27b-iq8r` | 0.3.0 | `StillDeadcode/qwen3.8-27b-iqr-v4` offers `qwen3.8-27b-iq4r-l-v4.rad` with `qwen27-preview`, or `qwen3.8-27b-iq8r-v4.rad` with `qwen27-iq8r-1card` / `qwen27-iq8r-2card` |
| A block-FP8 checkpoint folder (`quant_method: fp8`, 128 x 128 blocks), such as `Qwen/Qwen3.8-27B-FP8` | 0.3.0 | Its published IQ8R or IQR-V4 `.rad` (for Qwen3.8-27B, the row above), or a conversion with an IQ8R recipe |
| 0.2.2's `qwen3.8-next-flash-fp8-iq4r-moe.rad` and `qwen3.8-next-flash-uncensored-fp8-iq4r-moe.rad`, 0.2.2's profiles `flashnext`, `flashnext-standard`, `flashnext-uncensored`, `flashnext-tp4`, `flashnext-tp2x2` | 0.3.0 | `qwen3.8-next-flash-iqr-v4.rad` (`StillDeadcode/qwen3.8-next-flash-iqr-v4`) with `flashnext-2card` or `flashnext-4card` |
| 0.2.2's profiles `deepseek41`, `deepseek41-tp4`, `deepseek41-tp2x2` | 0.3.0 | Use `deepseek41-4card-wave4` (4), `deepseek41-2card` (2) with `deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad` and its matching template. |
| 0.2.2's `glm-5.3-flash-mxfp4.rad`, profile `glm53-flash-tp4` | 0.3.0 | `glm53-flash-iqr-v4.rad` (`animusnull/glm-5.3-flash-iqr-v4`) with `glm53-flash-4card-ppc` or `glm53-flash-4card` |
| 0.2.2's `gemma4-26b-a4b-dflash-fp8.rad`, profile `gemma4-26b-a4b-fp8` | 0.3.0 | No 26B-A4B profile, `gemma4-31b-1card` or `gemma4-12b-1card` |
| A `.rad` of an older format version | 0.3.0 | The model's current container |
| DeepSeek 1214 TP4 with a 16 GiB host pool | 2026.12.18-r2 | Choose `deepseek41-4card-wave4` for DSpark or `deepseek41-4card-heat36` for BF16. Check available system RAM before switching. |
| DeepSeek-V4.1-Flash-1017 UD-IQ1_S | Deprecated in 2026.12.17 | Use `deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad` and `deepseek41-1214-minja.jinja` from `Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD` with `deepseek41-2card` or `deepseek41-4card-wave4`. |
| mikoskinen's EXL3 DeepSeek-V4.1-Flash-1017 container, `deepseek-v4.1-flash-1017-exl3-2.25bpw.rad` (`mikoskinen/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw-rad`) | 0.3.3 (Radiance 2.4) | Use the current 1214 model and template listed above. Radiance removed format-14 support. |

### Profiles removed in 0.4.1

These duplicate or measurement profiles were retired. The models still load.
The launcher names the replacement when you use an old profile name.

| Removed profile | Use instead |
|---|---|
| `qwen27-8k-plain` | `qwen27-preview` with `-Draft off` |
| `qwen4-35b-1card-df2-nodraft` | `qwen4-35b-1card-df2` with `-Draft off` |
| `qwen4-35b-1card-df2-ngram-ram` | `qwen4-35b-1card-df2`. For a pinned n-gram table, set `ngram-placement: ram` in a copy |
| `flashnext-2card-fast` | `flashnext-2card`. For the lossy wire, set `tp-wire: wht6` in a copy |
| `hy4-4card-dfly` | `hy4-4card-m410`, or `hy4-4card-dfly-u4` with `-Model` naming the u3 file |
| `hy4-2card-u4` | `hy4-2card-m300`, or `hy4-2card` (u3, faster than u4 on two cards) |
| `hy4-2card-dfly` | `hy4-2card-m300` (the EXL3 m300 file with the DFly2 drafter, faster), or `hy4-2card` (u3, drafting off) |
| `ernie55-4card-iq3rs` | `ernie55-4card-iq3rs-ppc-dspark` or `ernie55-4card-iq3rs-dspark`, with `-Draft off` for no drafting |
| `ministral3-3b-1card-vision` | `ministral3-3b-1card`, which reads pictures too |

## Radiance v2.14.0 on Windows

For retrieval with Nemotron 3.5 Embed, send separate `/v1/embeddings` requests
using `"prompt_name": "query"` for searches and `"prompt_name": "document"`
for indexed passages. Keep the same model on both sides. BF16 1B returns
2,048 dimensions and KTQ M488 8B returns 4,096 by default.

The default `server.process-per-card: auto` lets the planner choose the
process layout. On different-sized GPUs with an uneven expert split, opt in
to `per-card-budget: on` to use individual capacities. Check the
[rank plan](#one-process-a-card-process-per-card) on your machine.

Browser clients need credentials on `/v1/realtime` and `/v1/audio/speech/stream`
WebSockets even with an allowed origin. Endpoint availability still depends on
the model and the Windows build.

## Access and upgrade notes

When migrating a profile from before December 22, review these access rules.

- **Server access.** For keyless inference with protected administrative routes,
  set `server.operator-key-env` to the name of an environment variable containing
  the operator key. A loopback relay alone no longer grants access to protected
  reads or changes. The explicit trusted-LAN read exception covers reads only.
  Set `server.cors-origin` for browser clients.
- **Windows services and updates.** LocalSystem registration checks ownership,
  permissions and links along the executable and dependency paths. Keep models
  and custom logs in administrator-controlled locations. Elevated updates use
  the official GitHub feed and verify both the asset digest and checksum file.
- **Integrations.** Add nondefault servers to `RADIANCE_SERVERS` on the ComfyUI host.
  Pipeline clients must supply a content length for POST requests. Large media
  requests can be refused when processing limits are reached.
- **Token counts.** Send the model, messages and tools to
  `POST /v1/chat/completions/input_tokens`. For an eligible unloaded chat model,
  Fleet uses its tokenizer and template without loading weights. Virtual pools
  and unsupported requests can still take the normal loading path.

## Radiance v2.12.0 on Windows

Brilliance Runtime is the only runtime for Desktop, the API server, command-line launches and Windows services.

**Defaults that changed with 2.12.0.** The shipped profiles need no edits. A custom profile that relied on
an old default can set it by name.

| Setting | Now | Before, and how to go back |
|---|---|---|
| Admission order | Throughput first: the waiting request with the least prompt left to process starts next. A request that has waited `sched-max-wait-ms` (120000) goes ahead of every request of its priority | `sched-policy` was removed: a profile that sets it is refused at start, so delete that line |
| `prefill-interleave` | `auto:0.25`: prompts prefill faster while others decode, and running answers slow more meanwhile | `prefill-interleave: auto:1` |
| `draft-hybrid` | `on` beside a draft head that drafts chains: a long prompt match is copied instead of drafted. Same output. The DeepSeek DSpark profiles set it `off`. Your own DeepSeek 1214 drafting profile with one process a card now has it on when it does not name it, as in one process; until now it was kept off there, and `on` was refused | `draft-hybrid: off` |
| `prefill-span-pass`, `prefill-span-first` | `step` and `on`. They act only with `prefill-span` above 1. Output can differ at near-ties | `prefill-span-pass: piece`, `prefill-span-first: off` |

| Area | Windows support |
|---|---|
| Fleet and probes | Fleet includes virtual-pool spill, load phases and host-read metrics. A load whose caller disconnects or times out is dropped or stopped at a safe point unless another request, pin or hold still needs the model; an explicit unload cancels a load in progress; a prefetch (`load?wait=0`) does not displace busy models; earlier waits get host memory first; and a load that can never fit the host budget is refused before anything is unloaded ([multi-model guide, online only](https://github.com/adamczhang/Brilliance/blob/main/docs/MULTIMODEL.md)). POST `/ping` still accepts JSON, form and query selection. An unauthenticated probe receives redacted status. Ctrl-Break keeps the configured `scheduler.drain-timeout` before the server closes. |
| Plugin ABI | Brilliance SDK ABI 2 on Radiance ABI 52. 2.12.0 keeps both numbers and extends the interface's layout, so a DLL built for 2.11.0 is refused by its layout fingerprint. Rebuild out-of-tree plugins with the matching Windows SDK. [Plugins](#plugins) |
| KTQ and int8 | Bailing and Qwen4 KTQ can use stock int8 and KTQ records in the same container. The separate float32 residual extension is outside the Windows package. |
| GPU kernels | The RDNA4 library includes fused int8 gate and quantization paths and paired BF16 QSA decoding. The runtime selects these by operator geometry. Private Qwen4 and ERNIE kernels remain separate. |
| Encoders and classifiers | The ModernBERT plugin supplies embeddings and classification. Use a container declaring the appropriate task. There is no recommended downloadable Windows profile for it. |
| Media | Native Windows uses the AMD or Media Foundation H.264 encoder. The image and video restoration code, including AAC passthrough, is built with FFmpeg. Specific restoration models have no Windows profile qualification yet. |
| Speech synthesis | The Windows server still refuses speech synthesis requests. Ming-3.0-TTS and the voice-clone API have no supported Windows profile. ONNX weight reading for conversion uses the native Windows file mapping layer. |
| PDF and device backends | UTF-8 document parts remain available. The PDF helper, Linux AQL chaining and the dedicated XP staging stream are unavailable in the Windows native HIP backend. The shipped GPU code targets both gfx1201 and gfx1200. |
| CPU tail | The CPU supports ISA auto-selection between AVX-512 VNNI, AVX-VNNI and plain AVX2. Windows uses WaitOnAddress and native thread affinity. The Intel core-type split that reads Linux sysfs is Linux-only. |

## Plugins

Start with automatic selection. Desktop shows **Radiance Core** or **KTQ**
for the chosen file. An additional plugin may supply optimized kernels.
The included KTQ release is `ktq-2.14.0-r0.7.17`, with `nemotron35_embed_ktq`
and `gemma4_ktq` readers. Rebuild custom DLLs against Brilliance SDK ABI 2
and Radiance ABI 54. Use only libraries from trusted sources.

**Radiance Looper (Preview, RDNA4)** uses its own plugin folder. Choose the matching preset for your file in **Models**.
The Flash-Next presets `flashnext-2card-looper` and `flashnext-4card-looper` use two passes.
For Qwen4 with DFlash2, `qwen4-35b-1card-df2-hc-cascade` adds an expert hop during reasoning.
Review the adapter and matching JSON file in the download list. Switch to a standard preset to
disable Looper.

### Load a local container with or without a preset

In **Models → Installed**, select a file and use automatic selection without a preset for a one-GPU start, or choose a preset for its card layout, context, drafting and companion files. A start without a preset uses one sequence, 8,192 tokens and drafting off. It uses the standard memory limits and placement planner. Use a preset for multi-card layouts or a model that needs a separate template or drafter.

```powershell
& ".\Brilliance Server.cmd" -Model "C:\Models\example.rad" -Bus 3
& ".\Brilliance Server.cmd" -Model "C:\Models\example.rad" -Bus 3 -Plugin off
& ".\Brilliance Server.cmd" qwen4-35b-1card-df2 -Model "C:\Models\variant.rad" -Bus 3 -Plugin auto
```

The **Advanced** patch control and `-Plugin` in PowerShell apply to one start.
Use `-Plugin radiance` or `-Plugin ktq` to request a compatible provider.
Required libraries stay active. In automatic mode a profile's
`# brilliance-plugin:` directive and explicit `server.kernels` list take precedence.
Choose an ID if several developer patches match. **Off** disables optional patches.

Brilliance reads the container’s architecture, quantization, model metadata and encoding records. Renaming a file does not select a different patch. A match is a candidate. The engine checks the actual architecture claims, SDK and tensor support at load time. Each server process has one plugin set. Switching patches restarts the server.

For a custom patch, see [Register a developer patch](#register-a-developer-patch).

### Profile defaults

The standard Qwen4 IQ4R DFlash2 one-card profiles use native Radiance
with guarded n-gram warm-up. Select the Q4P comparison profile only when
you want to compare kernels. It can change greedy output. The standard
two-card profiles use native kernels too. A fixed drafting window and a
kernel change are separate choices.

Keep KTQ enabled for KTQ and EXL3 files, GLM for GLM-5.3-Flash and RadianceErnie55
for ERNIE-5.5. ERNIE can appear ready and then reject generation without its attention
kernel. Hy4 traversal verification also needs SpecHub. Off leaves support libraries such
as SpecHub available. PP2×TP2 remains an explicit pipeline launch.

### Bundled plugins

Both editions load the plugins a profile needs automatically. Start the profile with
`Brilliance Server.cmd` or, in Full, from Desktop.

| Plugin | Profiles | Where it is |
|---|---|---|
| Relic-Y2K-20B-Chat (`relicy2k`) | `relic-y2k-20b-iq8r-v4-1card`, IQ8R-V4 | `share\radiance`, RDNA4 |
| radiance-mesh (`mistrallarge5`, `libr4d_mesh`) | Nano IQ2R-XL DFlash2 and pruned Flash IQ3R-S or GPTQ | `share\radiance-mesh` plus stock kernels, RDNA4 |
| NemoChonk Nano (`mistrallarge5`, `nano_r4d`) | `nemochonk-nano-2card`, IQ8R trunk and MXFP4 experts with MTP | `share\radiance`, RDNA4 |
| Dyluhn’s additions to radiance-ktq, `hyv4flash_ktq`, `libr4d_hy4flash` and the packed table reader in `ktqi` | Hy4.1 Flash KTQ M350 | Same plugin home as radiance-ktq |
| radiance-ktq (`ktq-2.14.0-r0.7.17`): `ktqi` kernels, `qwen4_ktq`, `bailing_ktq` with `libr4d_bailing`, `nemochonk_ktq` with `libr4d_nemochonk` and `libr4d_heph`, `museglimmer_ktq` with `libr4d_museglimmer` | Hy4-flash EXL3 (`hy4-2card-m300`, `hy4-2card-m300-batch2048`, `hy4-4card-m410`), Ling 3.0 Flash Sante EXL3, Muse Glimmer 1.5 30B KTQ, NemoChonk Nano KTQ and Qwen4-35B KTQ | `share\radiance-ktq` |
| `libr4d_ernie55` (RadianceErnie55) | every `ernie55-*` profile | `share\radiance-ernie55`, first when selected for ERNIE-5.5 |
| `opencast` (RadianceOpenCast 7.0.0) | Custom GPU profiles only. Supply a matching `.ocast` v1 or v2 bundle and its GGUF/JSON shim. Protocol v4 Tap is unavailable. See "RadianceOpenCast" in the package's `docs/REFERENCE.md`. | `share\radiance-opencast`, added by the launcher when `kernels:` names `opencast` |
| `libr4d_qwen4` (RadianceQwen4) | `qwen4-35b-2card-df2-fixed-q4p` selects it for comparison with `qwen4-35b-2card-df2-fixed-ctl`. Its greedy output can differ from the standard kernels. | `share\radiance-qwen4`, first when selected for a compatible Qwen4 model |
| `glm`, `spechub` | GLM-5.3-Flash; the profiles whose `kernels:` list names `spechub` | `share\radiance` |
| NemoSand (`nemosand`, `sand_mem`) | NemoSand Nano | `share\radiance` |
| `nemotronnano` | Nemotron Cascade 3 30B IQ4R-V4 | `share\radiance` |
| `pearce_r4d` | DeepSeek 1214 Pearcenator profiles | `share\radiance` |
| TP4 Lab (`mistrallarge5`) | `nemochonk-flash-iq3r-4card` | `share\radiance-tp4lab` |
| Looper (`loopk`, `qwen4exp_fp8`) | [Looper profiles](../docs/LOOP.md) | `share\radiance-looper` |
| PP2xTP2 | `*-pp2tp2` | not a plugin: started with `.\runtime\python\python.exe -I -B engine\manage.py pipeline`, not from the Desktop app |

- **If a plugin is missing,** the start stops and names it, and the Desktop app says which plugin is missing. Extract the whole ZIP again into a new folder: security software can remove a plugin file.
- **A plugin must match this Brilliance.** Use the bundled Windows DLLs for your card (gfx1201 or gfx1200), not Linux `.so` files. Before reading metadata, Brilliance checks Radiance ABI 54, the Brilliance SDK ABI 2 descriptor and the layout fingerprint. A refusal identifies the DLL. Rebuild it against the matching Windows SDK or remove it from the search path.
- **`RADIANCE_HOME`** replaces the package's own plugin home. If you set it for another Radiance, clear it: the launcher warns when it points outside the package, and the Desktop app ignores it.
- **What loaded:** with `server.log: debug` in the profile, the log has one line per plugin (name, version, path, kernels). At the normal level it says which plugins were shadowed, which declined this machine and which the `kernels:` list left out.

The KTQ kernels and architectures include upstream changes since `ktq-2.9.0-r0.6.10`; existing profiles
need no edits. The experimental PP2×TP2 pipeline retains
the first-stage calibration fix from the Radiance 2.9.0 fork. Start a pipeline with `.\runtime\python\python.exe -I -B engine\manage.py pipeline` from PowerShell.

### Register a developer patch

Install only trusted Windows DLLs built for the current Brilliance SDK and GPU target. A patch is native code with the same access as the server. The launcher looks for a descriptor inside each separately installed `share/radiance-<id>` home. It never imports code from a model folder. For example, place `brilliance-plugin.json` and `kernels/example_fast.dll` inside a folder you create named `radiance-example` under the package’s share directory.

```json
{"id":"example","label":"Example developer / Qwen4","arch":"qwen4exp","quant":"","model_type":"qwen4_moe","n_layers":40,"n_embd":2048,"kernel":"example_fast"}
```

Use lowercase IDs beginning with a letter and up to 48 letters, digits, underscores or hyphens. The home suffix must equal the ID. Match `arch` and `quant` exactly. Optional `model_type`, `n_layers` and `n_embd` narrow that match. Supply a `kernel` DLL stem, an `architecture` DLL stem, or both. An architecture replacement goes under `architectures` with the same DLL stem as the implementation it shadows. Two different stems claiming the same architecture and quantization are rejected by the engine. Keep each patch in its own home with only the DLLs it requires.

The Windows launcher and Desktop resolve these descriptors. The underlying `radiance.exe` reads a configuration and the resolved plugin homes. A direct engine invocation must provide the configuration and plugin search order itself. CPU, service and multi-model launches retain their existing configuration paths.

## Messages and tool search

On `/v1/messages`, declare each tool in `tools`. A `tool_result` can return
`{"type":"tool_reference","tool_name":"lookup"}`. This renders a note naming
the tool. A missing name returns HTTP 400.

Set `defer_loading: true` for tools you can leave out of the initial prompt and
call grammar. Keep at least one active or the request returns 400. A deferred tool
becomes active when a result in submitted history references it or `tool_choice`
forces it by name. Replay that reference on later turns.

If a 400 response names `grammar-mask-limit`, defer unused tools to reduce mask
compilation. The default budget is 64 MiB and the maximum is 256 MiB.

## Tool calls and reasoning limits

For Hermes-style Chat Completions and Messages, the template can emit
`<tool_call>{"name":"read","arguments":{"path":"/a"}}</tool_call>`.
The grammar requires a declared name and a JSON object. Validate individual
arguments against the tool schema in your client. In a stream, wait for the
closing tag. Incomplete or malformed calls fall back to text and start no tool.
Without a tool declaration the tags are ordinary text.

On one Radeon AI PRO R9700, Qwen3-VL-4B-Thinking (bf16, text only) used its own template for
streamed and non-streamed Chat Completions. Both kept reasoning separate from the call, even when
the model went straight to `<tool_call>` without writing `</think>`. Returning the tool result produced
a final text answer. Chat without tools also worked. This check did not cover the Messages endpoint.

**Reading usage.** If the model goes straight from reasoning to a Hermes call and never writes
`</think>`, `usage.completion_tokens_details.reasoning_tokens` stops before `<tool_call>`.
The call still counts toward `completion_tokens`. If the model quotes a call inside a thought and
then closes the thought, the example and the closing tag count as reasoning.

With automatic tool choice, a reasoning maximum lets a pending Hermes call finish and the model
end its turn. If the model resumes prose, the maximum applies again. The overall output limit
still applies throughout.

Reasoning limits (`reasoning.min_tokens`, `reasoning.max_tokens`, `thinking_token_budget`,
`reasoning-effort-budgets`) and the reasoning-token count in `usage` work when the model's reasoning
tags are up to eight tokens each. The limits exclude the tags themselves. A request that
sets a limit on a model whose tag is longer, or that has no reasoning block, gets HTTP 400. Card checks
covered Qwen3.8-27B and Qwen3-VL-4B-Thinking, both with single-token tags. Reasoning tags that
span multiple tokens have only been checked in host tests.

## Upstream features

### Requests and media

| Feature | On Windows |
|---|---|
| Chat Completions, Responses, Messages, streaming, tools and reasoning | Qualified on Qwen3.8-27B. MiniCPM5-2B IQ8R qualification covers one-card text and tools including streaming. Active decode cancellation remains unverified. [Qualification evidence](#qualification-evidence) |
| Grammars and structured output | One-card Qwen3.8-27B IQ4R-L-V4 checks covered `response_format` with `json_object` or `json_schema`, llama-server `json_schema`, tool parameter schemas, `/v1/completions`, `/completion`, `/completions` and `/infill`. Qualification remains open. GBNF works on `/v1/completions` and `/completion`. Qwen3.8's chat template rejects `grammar` with HTTP 400. Use `response_format` for chat. Upstream has no regex constraint. [Tool search and mask limits](#messages-and-tool-search) |
| Infill | Use a model with fill-in-the-middle tokens such as Qwen3.8 or MiniCPM5. Cut `content` at `<\|file_sep\|>` if it appears. Upstream can emit this separator as text where llama-server would end generation. |
| Pictures and video (`image_url`, `video_url`) | Bundled FFmpeg 8.1 (LGPL) includes an H.264 decoder. H.264 is patent-encumbered and Brilliance supplies no patent licence. See “H.264” in `share/doc/radiance/third_party/THIRD-PARTY.md`. FFmpeg lacks libjxl. JPEG XL bytes or `image/jxl` data URLs return HTTP 400. Send PNG, JPEG or WebP. [Choose a media model](#choosing-a-model-for-media). |
| Audio, `/v1/audio/transcriptions` and `/v1/realtime` | FFmpeg decoded audio for EmbeddingGemma 2. One-card Qwen3-ASR 1.7B returned matching WAV, MP3, FLAC, OGG and M4A transcripts in JSON, text, verbose JSON and streaming responses. OpenAI WebSocket realtime stabilized words during streaming and matched the upload transcript about 0.075 s after commit. The engine resamples 24 kHz audio. A missing endpoint returned 501 with a reason. |
| `/v1/images/generations` | On one card, SDXL base 1.0 BF16 took about 5.4 s for 1024×1024 at 28 steps. CPU conversion from Stability's checkpoint and CLIP's `tokenizer.json` wrote 6.39 GiB in 9.6 s. FFmpeg returned PNG, JPEG and WebP as `b64_json`. URL output returned 400. Equal seeds reproduced identical bytes, `n` from 1 to 8 used consecutive seeds and 1000×700 rounded down to 992×672. SDXL edits return 501. Qwen-Image 2.1 IQ8R generation also qualified on one card. See issue 13 for its edits. |
| Video generation | Standalone text and image-reference jobs (`input_reference`) and in-progress cancellation are **qualified** on one card with LTX-2.5 distilled IQ8R and Windows Media Foundation H.264 (`h264_mf`). AMD AMF encoding (`h264_amf`) is not yet qualified. Videos are MP4 (H.264 and AAC), at most 161 frames (6.7 s) on Windows. Upstream allows 321 on Linux, but the larger activation arena it reserves does not fit beside LTX-2.5 on a 32 GB card. The default order is `h264_amf`, then `h264_mf`. `BRILLIANCE_H264_ENCODER` accepts a comma-separated list of those names and can restrict them or change their order. `h264_amf` needs the AMD driver's AMF runtime (`amfrt64.dll`, installed with the driver) and opens its device on Windows' default display adapter. On the test machine it encoded on the AMD integrated GPU. `h264_mf` needs Windows Media Foundation's H.264 encoder, which Windows "N" editions lack until Microsoft's Media Feature Pack is installed. With neither, a video fails with the reason. Every MP4 says it is AI-generated in its metadata (`comment` contains `ai_generated=true; model=...`, and `description`), without a visible watermark. No H.264 encoder implementation ships in 0.3.1 (`share/doc/radiance/third_party/THIRD-PARTY.md`, "H.264"). [Qualification evidence](#qualification-evidence) |
| Speech synthesis (TTS) | `/v1/audio/speech` and `/audio/speech` POST requests return 501 (`not_implemented_error`, “not supported in this build”) on every model. The `/v1/audio/speech/stream` WebSocket sends an error event and closes with 1008. |
| Music generation | MiniMax-Music3 needs the same unavailable speech route and has no Windows run. |
| Embeddings | EmbeddingGemma 2 supports `/v1/embeddings` on one GPU or CPU. Checks covered text, pictures, audio, video, batches, `dimensions`, base64 and separate vectors for concurrent requests. Inputs over 8,192 tokens return 400. |
| Rerank | One-card Nemotron 3.5 Rerank 8B supports `/rerank` and `/v1/rerank` for text and pictures with `top_n` and `return_documents`. Reordering or rebatching preserved scores bit for bit. Pairs over 32,768 tokens return 400 without truncation. Other models returned 501 with a reason. |

### Fleet and document handling

| Feature | On Windows |
|---|---|
| Multi-model fleet, routing, reload | Yes. The Sandbox fleet is **preview**. Switching to LTX on one card produced a VRAM-admission 503. Reload by `POST /admin/reload` or `.\runtime\python\python.exe -I -B engine\manage.py reload -ProcessId <pid>` (Windows' SIGHUP). The server rereads the profile used by the launcher or the service's copy under `%ProgramData%\Brilliance`, with `-Listen`, `-Port` and `-ApiKey` still applied. [Qualification evidence](#qualification-evidence) |
| Model switching | One visible GPU enables HIP virtual memory and parking. The engine unmaps weights and reloads them from the file without a RAM copy. Multiple visible cards require unload and reload. Set `gpu-memory-mib` for each model (issue 2). The default `GPU_RESOURCE_CACHE_SIZE=0` disables PAL resource caching unless overridden. Reloads recovered the original VRAM budget (previously up to 4 GiB less per GPU). Parking took 0.06–0.33 s. |
| Earlier two-card switching check | Forty alternating requests switched between Flash-Next (about 17 s) and Qwen3.8-27B IQ8R (about 6 s), both TP2. Free VRAM and pinned RAM stayed steady. Queued requests shared one load. When a pinned model prevented admission it kept serving and the other request got 503 (“out of memory”). Check the log for the cause. Qualification remains open. |
| Prefix cache, checkpoint snapshots, agent replay | Yes. Radiance 2.8 gives idle prefix tails back in root groups. Foreground sweeps check the 32,768-hash threshold after each group, so one large group can exceed it. |
| Document parts | Opt-in with `documents: true` for UTF-8 text files in chat. The Windows build reports the PDF reader unavailable. |

### Drafting, steering and card transfers

| Feature | On Windows |
|---|---|
| DFlash2 and MTP speculation | Yes |
| Upstream 2.2 drafting options including `draft-coupling`, `draft-verify` (token, block, traversal), `draft-depth: adaptive` with `draft-depth-load`, `draft-suffix` | Yes on Qwen3.8-Flash-Next, two cards. Not qualified. Each serves. `draft-suffix` can change greedy text at near-ties (known issue 5, rechecked), the others matched the uncoupled base on the probe. Coupling and the traversal verify also work on Qwen3.8-27B's DFlash2. Where a model cannot take an option, the start is refused, naming why |
| `RADIANCE_DF2_LAWLESS=<n>` (upstream #898, opt-in) with `draft-depth: adaptive` on a block drafter (DFlash2, DFly2), a greedy row verifies n drafts instead of the whole block | The environment override is optional. Some profiles set `draft-depth-lawless` in YAML. The target verifies greedy output at each depth. Measured on Qwen4-35B-A3B IQ4R-V4 + DFlash2, one card, greedy, a trial profile with `draft-depth: adaptive`, n = 4 against unset. The change was -9.5% at one stream (349 to 316 tok/s), +12% at four (473 to 531), +8% at eight (607 to 657). It helps several greedy streams and costs one. Shipped Qwen4 profiles use `draft-window` instead and ignore it |
| Control vectors (upstream 2.2, more architectures in 2.3) | Yes on Qwen3.8-Flash-Next with its upstream vector, two cards, and on Inkling 2 Mini IQ4R-V4 with the upstream Inkling 2 vector, one card, not qualified. No vectors are bundled. Published vectors are available from [StillDeadcode/radiance-vectors](https://huggingface.co/StillDeadcode/radiance-vectors). The per-request field, the `MODEL:NAME` variant and `/admin/control-vector`, on Inkling 2 with speculation off, `off` and `"control_vector": false` gave the same greedy text as no vector. Gemma 4's architecture also applies control vectors (since Radiance 2.3). On Windows its settings start and refuse as documented, but no Gemma 4 vector ships, so steering on it is not checked. Qwen3.8-27B refuses the key at start, naming why |
| Tensor parallel | 2 cards — soak-clean when the weights fit the cards, supported when experts are read from host memory (known issue 1), on the exact wire (the default). Flash-Next's lossy `tp-wire: wht6` is opt-in. 4 cards — Flash-Next supported with every expert on the cards, soaked at 32K on its earlier settings before the same re-send and stop were added (known issue 1). Long-run stability is unproven on the current Flash-Next TP2 and TP4 profiles. TP4 stops are bounded without CPU load beside them. A stop beside a large build is untested (known issue 12). Hy4-flash, ERNIE-5.5-Flash-Preview and GLM-5.3-Flash are previews at four cards, ERNIE and GLM also [one process a card](#one-process-a-card-process-per-card). Hy4-flash and ERNIE-5.5 IQR-V4 are also previews at two. DeepSeek 1214 completed text generation on two and four cards. Full qualification is pending. 3 cards — ERNIE-5.5 loaded with warnings (experts read from the drive), no profile. 8 cards have not been run |
| Peer-to-peer | Windows collectives use pinned host memory. |
| Two-card register all-reduce, coded and staged coded wire (upstream `3deabdae`) | These require peer-to-peer. Windows uses plain host-memory kernels. |
| Upstream 2.2's launch-path speed-ups in the AQL backend including chained launches without the packet processor's acquire, the host data path flushed before each doorbell, the scalar cache emptied behind a chained wait, kept queues handed out oldest first, the expert prefetch stream's argument ring | No. Windows runs the native HIP backend, which has no AQL queues and does not chain launches. Upstream's two-card decode times for 2.2 (Flash-Next at tp 2, 11.2 ms a step at one stream, 12.4 in 2.1) come partly from these and from the peer-to-peer forms above, so they do not carry over to Windows as they are |
| Runtime LoRA on a rotated int8 trunk (`plugin/lora_plain`, upstream 2.2) | No. Upstream builds the library by hand, the Windows build does not make it, and its source loads `libr4d.so` by name |
| `rad-convert`'s GPTQ step through OpenBLAS (upstream 2.2) | No. The Windows build has no OpenBLAS, so `libquant`'s GPTQ factorisations take upstream's single-threaded reference loops (upstream's own path without OpenBLAS, slower conversions, same method) |

### Serving, conversion and installation

| Feature | On Windows |
|---|---|
| Fleet web dashboard (both editions) | Shows GFX activity and board power per card through AMD ADL (`atiadlxx.dll`). Temperature uses the junction sensor when available, then the adapter sensor. Without ADL, load and power are unavailable. Each model has Monitoring and Sandbox tabs. Sandbox chat streams through `/v1/chat/completions`. Start and Stop use `/admin/models/NAME/{load,unload}` and require an API or operator key, even on loopback. Start sets `?hold=1`. Until Stop, a request that would evict the held model gets HTTP 503. See [access rules](SERVER.md#serve-a-private-network). Checked with a stand-in and one card. |
| Operator terms | `GET /terms` is public without an API key and linked from the dashboard. Operators serving others must adopt the [shipped terms](TERMS-OF-USE.md) or specify their own `terms-file:` under `server:`. Preserve required pass-through restrictions, including LTX-2.5 and SDXL. `/terms/licenses` serves the full listed licences from `share/doc/radiance/model-licenses` without a key or waking a model. See [network service](SERVER.md#serve-a-private-network). |
| Diagnose mode | Runs. The busy-host warning reads the CPUs' load over a quarter second |
| `rad-convert` (Full) | Windows uses the CPU and refuses `--gpus`. SDXL conversion took 9.6 s. |
| `rad-export` (Full, finetune to container) | Yes. `bin\rad-export.cmd` uses bundled Python for recipes and merged checkpoints. It runs the package's `rad-convert` beside it and finds the recipes in `share\radiance\recipes`. `--rad-convert PATH` chooses another converter. From the unpacked folder, `.\bin\rad-export.cmd --list-recipes` lists them, and `.\bin\rad-export.cmd <checkpoint folder> -o <name>.rad` exports. Its exit status is rad-export's. Folding a LoRA adapter needs a separate Python environment with torch and safetensors. See `docs/REFERENCE.md` in the package to choose an interpreter. |
| Fetch by repository ID | Bundled Python runs `manage.py hfget`. Select an individual file when a repository has several containers or the download is refused. `& ".\Brilliance Server.cmd" <profile> -Fetch` verifies the model and required template, then serves them without editing YAML. After a repository rename, the launcher reuses an existing old path and downloads new copies to the current path. |
| Windows service (LocalSystem) | **Preview.** Host and dry-run setup checks cover the YAML, environment, key handling and recovery settings. Host tests also cover simulated service controls and console-mode health, API-key and stop checks. Elevated Service Control Manager (SCM) install, key ACL, graceful stop and detachment, boot and preshutdown, reinstall, and one-restart recovery remain unverified. The launcher's no-card guard blocks the no-GPU recovery drill when HIP enumeration succeeds. Review `-Install -WhatIf` before installing and check readiness after starting. See [Windows service](SERVER.md#windows-service-preview). |
| Updating (`& ".\Brilliance Server.cmd" -Update`, `-Rollback`) | Stop all servers in the installation first. The updater checks the [edition](#windows-editions), ZIP `.sha256` and GitHub digest, then verifies extracted files against `MANIFEST.json`. Each complete version lives in `versions\<version>`. The `current` link switches between them. The first update preserves user profiles and files. Versions through 0.4.1 lack `-Update`. |
| Update notices and earlier checks | `Updater.exe -Notice` checks at most daily. Server starts skip the check. Set `BRILLIANCE_NO_UPDATE_CHECK=1` to disable notices. The 0.4.2 host checks used simulated file releases for fresh folders, first update, unchanged refusals, pruning, rollback, interrupted switching, channels and notices. Those checks did not download from GitHub. |
| Saved settings (`user\settings.json`, `& ".\Brilliance Server.cmd" -Setup`) | Since 0.4.2, Brilliance saves the model folder, the cards by card count, the port, local or network, the key policy (never the key itself), the update channel and check, a default profile and log folder. A switch wins, then the environment, then the file, then the default. The listener and the key take no environment layer. `-Install` puts the values in the service's environment. Checked by host tests with a stand-in radiance and card table |
| Scoop | A manifest is generated for each release (`extract_to`, `persist` of `user\`, a `brilliance` command, `checkver` and `autoupdate`). No bucket is published yet |

### Monitoring and lookup tables

| Feature | On Windows |
|---|---|
| Stall detection | Windows times blocked host waits. After 5 s without a completed wait or progress beacon the log names the stall. A stream updates its beacon every 64 operations. After 60 s stalled, `/health` returns 503 with `"status": "stuck"`. A stall without a blocked host wait can escape detection. A real Windows hang has yet to verify the 503 response. |
| Stall recovery | Linux monitors queues and can exit via `scheduler.stuck-exit`. Windows HIP does not expose that progress. The setting has no effect and SCM cannot restart a process that remains alive. [Save stacks](TROUBLESHOOTING.md#stalls-and-crashes), then [stop with Ctrl-Break](#stopping-a-multi-card-server). A blocked drain can keep waiting. |
| `--ngram-placement ram=DIR` | The CPU engine can share one table between engines. Device checks covered the native HIP mapping of the shared file. End-to-end GPU coverage remains open. The original Flash-Next check required two cards. |
| `ngram-warm: true` | Selected Hy4, Hy4.1 (including `hy41-iqr-4card`) and [Qwen4 profiles](#qwen4-startup-and-the-first-reply) preload mapped `ngram-placement: disk` tables into reclaimable file cache. The engine skips direct I/O, separate `disk=DIR` files, non-disk placement and unreadable or insufficient available RAM. It leaves at least 6 GiB or the configured host margin, whichever is larger. The startup log explains skips. Evicted rows require fresh disk reads. |
| Flash-Next prefetch | Since 0.3.1, `flashnext-2card` and `flashnext-4card` leave warming off. The Windows gather prefetches rows and reads ahead (`BRILLIANCE_NGRAM_PREFETCH`). From cold cache, decode, eight-stream throughput and prefill differed by only about 1–2% on two and four cards. Warming added about 9 s per load. |
| Earlier Flash-Next warm-up comparison | Reading 47.68 GiB without pinning added 18.9–21.0 s cold or 6.0 s partially cached on two cards and 11.0 s in one four-card start. On two cards with cold file cache, fresh 6K, 24K and 47K prompts prefilled 5.0–5.6× faster with warming. Single-request outputs at a common seed matched. That comparison did not measure four-card throughput. |

### Source builds and platform coverage

| Feature | On Windows |
|---|---|
| Plugin SDK, out-of-tree plugins | The source build installs Brilliance SDK ABI 2 headers (Radiance ABI 54). Use `RAD_PLUGIN_ABI_LAYOUT_EXPORT` to export the layout and the Brilliance SDK ABI 2 descriptor. Rebuild older DLLs with this SDK. A kernel's `scratch` hook is sized with the same resolved plugin options (defaults, server settings, model overrides) that its `init` sees. A negative size refuses the request. Plugins that support `draft-hybrid-max` read the DFlash2 head depth from `brilliance.draft_head_spec`. |
| Radiance 2.4 — the rotated 4- and 6-bit KV caches (`i4r`, `i6r`), `kv-host-tokens`, a live `max-in-flight`, fleet virtual model ids (`pool`) | Built, not run on Windows cards by the maintainers. Community evidence (2026-12-08, [issue #14](https://github.com/adamczhang/Brilliance/issues/14#issuecomment-7506316132)) covers `i4r` on stock 0.4.0 (2f85cca), one R9700, `qwen4-35b-a3b-iq4r-v4-df2.rad`, five cold boots at 3x and 4x 262K with the `*_i4r` kernels. KV 6.22 GiB a card at 4x262,144 slots (5.70 KiB a token). No misses attributable to `i4r` in an i8 vs i4r A/B. `i6r` was not run. See the streaming KV issue for `kv-host-tokens`. ERNIE-5.5-Flash-Preview, also new in 2.4, is a preview on four cards (`ernie55-4card`, `ernie55-4card-ppc`, "Models and card counts") |
| Radiance 2.6 — GPT-OSS | GPT-OSS 120B IQ4R-V4 is a four-card **Preview**. See [At a glance](#at-a-glance). |
| Desktop model switching (Full) | **Models** checks the profile, files, API key reference, port and estimated host RAM before stopping a managed server. This does not reserve memory or guarantee GPU placement. |
| Desktop verified models (Full) | The selected installation supplies an offline list. Review a download only where its profile still matches the recorded source, revision, file and card count. Local overrides and conversions can have evidence without a download. Desktop does no live discovery. |
| Radiance 2.6 — Raon-1 mini, disaggregated prefill (`prefill-model`, handoff parcels), a disk-backed checkpoint store (`checkpoint-dir`), `prefix-cache-save`, copyless residents, a dense layer stager, trunk and attention sharding (`shard-trunk`, `shard-attn`), the CPU tail (`RADIANCE_CPU_TAIL`) | Built, not run on Windows cards. The Windows ports of their file, process and wait calls are built. 2.6's bounded all-reduce scratch is not used on Windows, where the collectives run through Brilliance's host-memory path. libv20 and libcdna (kernel libraries for gfx906 and gfx908) are not built for this package |
| Radiance 2.12 — MiniCPM5-15B-A2.5B MoE (`minicpm5moe`), `prefix-cache-ttl-stop`, `prefill-tail-64`, `park: weights`, an image model's `edit-lora` | Built, not run on Windows cards. No Windows profile uses them. `pinned-numa-policy` has no effect on Windows |
| Linux `scripts/` (measurement, traces, Docker) | Not ported. `win/tools` has the Windows tools (serve, stop, reload, soak, package check, stacks) |
| gfx1200 (Radeon RX 9060 series) | Preview in both editions. `win\setup.ps1` sets up the device libraries of both gfx1201 and gfx1200 by default and every GPU module is built for both (`-GpuTarget gfx1201` or `win\build.ps1 -GpuTargets gfx1201` makes a one-chip developer build, which `win\package.ps1` refuses). Community-tested on an RX 9060 XT (the released 0.4.5 package passed the validation kit, [#20](https://github.com/adamczhang/Brilliance/issues/20), and 2026.12.18-r2 passed it with `qwen4-35b-1card-16g` included, [#47](https://github.com/adamczhang/Brilliance/issues/47)). Not run by the maintainers |
| gfx1100 (RX 7900 series) | Source only. Run `win\setup.ps1 -GpuTarget gfx1100` and build HIP in a clean checkout. The ZIP and bundled RDNA4 patches target gfx1201 and gfx1200 only. |
| gfx1101 (RX 7800 XT and RX 7700 XT) | Experimental source build only. Run `win\setup.ps1 -GpuTarget gfx1101` and build HIP in a clean checkout separate from RDNA4. |
| gfx1102 (RX 7600, RX 7600 XT and RX 7650 GRE) | Experimental source build only. Run `win\setup.ps1 -GpuTarget gfx1102` in a clean checkout separate from RDNA4. Build HIP for the exact chip or specify `-GpuTargets gfx11-generic` for the discrete RDNA3 baseline. |
| Other GPU architectures | No Windows build support |

## Known issues

See [Known issues in Troubleshooting](TROUBLESHOOTING.md#known-issues)
for numbered issues, evidence and workarounds.

## Stopping a multi-card server

Send **one** Ctrl-C or Ctrl-Break at the console, use the Windows service stop,
or run `.\runtime\python\python.exe -I -B engine\manage.py stop -ProcessId <pid>`.
Use the supervisor PID for one process per card. Leave the console open.
Closing it gives Windows only a few seconds to finish. Never end a working server
in Task Manager.

On four cards, wait for a long prefill to finish if a large build is running.
See [issue 12](TROUBLESHOOTING.md#evidence-notes-for-numbered-issues) for the earlier hard lock.

| Server state | What to expect |
|---|---|
| Idle | With no open response, the step loop returns immediately. Teardown takes a few seconds on four cards. |
| Decoding | The server stops accepting requests. Open responses can finish within `drain-timeout` (30 s by default). It ends the rest and completes the current step. |
| Prefilling | The same drain applies. All ranks finish the current chunk before leaving. Allow up to the drain time plus one chunk. |

A request cut short during shutdown gets HTTP 429 `server_overloaded`. Retry
when the server is back. A second signal reports that shutdown is in progress
and leaves the drain running. Earlier versions could exit immediately on that
signal with work still in flight.

**Earlier four-card checks.** With nothing else running, `flashnext-4card` passed
stops while idle, mid-decode, mid-prefill with the request finishing inside the drain
(prompts up to 200K tokens), and mid-prefill with the drain running out and ending the request
(a 250K-token prompt). Each was bounded, with every rank leaving at the same step and exit status
0, in about 35 s at the longest. A stop with a large build or test run beside the server is
untested (known issue 12).

**Reading the stop journal.** These bounds describe healthy stops. A missed
bound creates a journal entry. The separate five-minute limits below and the
[supervisor's rank timeouts](#memory-limits-and-compatibility) govern process exit.

| # | Step | Bound | What it waits for |
|---|---|---|---|
| 1 | The fleet sees the stop | 1 s | its loop's 100 ms tick |
| 2 | History thread joined | 2 s | its 200 ms tick |
| 3 | A model load or restore in progress gives up | 60 s | the load's next check of the stop |
| 4 | Each model's drain | `drain-timeout` (30 s) | the open responses. Past it they are ended |
| 5 | The step loop returns | 10 s | the step in flight, at most one prefill chunk or one decode step, issued and finished by every rank |
| 6 | Every rank thread leaves its loop | 10 s | each card's thread finishing what it issued |
| 7 | The listener closes | 5 s | open connections |
| 8 | Each model's teardown, in reverse load order | 60 s each | steps 8a-8h |
| 8a | Each rank's streams checked for drained work | 2 s a rank | observation only, no additional wait |
| 8b | Transfer streams synced, expert tiering quiesced | 10 s | copies into the activation arena |
| 8c | Each rank's context shut down, rank by rank | 10 s each | the rank's compute streams, then its device and pinned host arenas are freed |
| 8d | The cards unclaimed | 10 s | |
| 8e | KV stream mirrors and step state freed (pinned host memory) | 10 s | |
| 8f | The scheduler's staging freed | 10 s | |
| 8g | Each rank's program, pools and kernel instances freed | 10 s | the collectives' host mailboxes are freed here, after every rank's streams were synced in 8c |
| 8h | Host-mapped tables freed, plugins released | 10 s | |
| 9 | Remaining buffers swept | 10 s | |
| 10 | The process returns. The runtime libraries unload | | the HIP runtime's own teardown |

### Why shutdown can wait

A collective needs every rank. The engine makes one decision for the whole group
between steps. It releases no new step once stopping begins. Every rank completes
any step already released, even if the stop arrives before the last thread wakes.
Earlier per-rank decisions could leave peers waiting. Host checks now cover this
race at two and four ranks. A `SPLIT` journal entry flags a thread that left after
release without issuing the step.

A rank can free its arenas only after synchronizing its streams. The shared host
mailboxes remain until all ranks synchronize. Steps 8b and 8c can wait indefinitely
for unfinished GPU work, including a collective missing a peer. The journal identifies
the step and card. The server reports `radiance: fatal:` and exits if the step loop
has not returned five minutes after stop or responses remain held five minutes
after being ended. A supervisor can then restart it.

### Record a stop

Set `BRILLIANCE_STOP_LOG` before launch to a file or existing directory. A directory
receives `radiance-stop-<pid>.log`. The server opens the journal at startup and
leaves it idle during service.

During shutdown each line is flushed before proceeding. Look for the reason,
model phase, prompt lengths and progress, step start and end times, rank exits,
stream drains and resource releases. Overruns appear while the step is running
at 1×, 2×, 4× and successive multiples of its bound. If the machine stops responding,
the last completed line and open steps show where to investigate.

From a source checkout run `python win/tools/stop_log_check.py JOURNAL`.

| Result | Interpretation |
|---|---|
| `BOUNDED` | All recorded steps met their bounds. A drain that expires and retires open responses is expected. |
| `UNBOUNDED` | A step exceeded its bound, a rank skipped work or a stream failed to drain. |
| `TRUNCATED` | No closing entry. Check the last line and the open steps for an interrupted process or machine. |

## From Brilliance 0.2.2

1. [Replace old containers](#deprecated-and-unsupported-models). Files from 0.2.2 cannot load.
2. Move launcher settings into an upstream-style YAML file (`--config`).
   Use `--check` to validate it without loading. Launch with `& ".\Brilliance Server.cmd" <profile>`.
3. For the preview Windows service, `& ".\Brilliance Server.cmd" <profile> -Install`
   reads the YAML profile. The installer is designed to protect the API key in a file
   and pass only its path on the command line. See [service verification](SERVER.md#windows-service-preview).
4. Keep using Ctrl-C or Ctrl-Break to drain. Never end a working server in Task Manager.

[Back to the top](#models) · [All guides](https://github.com/adamczhang/Brilliance#documentation) · Offline, open `README.txt`.
